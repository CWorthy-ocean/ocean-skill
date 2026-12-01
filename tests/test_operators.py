"""Tests for variable combination and dimension reduction.

The design claim these defend is that adding an operator costs no code: reductions
dispatch to xarray methods, combination to the stdlib ``operator`` module. So the
tests exercise a *spread* of reductions that were never individually implemented —
if the dispatch is right they all work, and if it isn't, several break at once.

The other theme is refusing to produce a plausible wrong number: summing fields with
mismatched units, or a partial sum when a component is missing.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ocean_metrics import units
from ocean_metrics.operators import (
    DEFAULT_SEASONS,
    DERIVED,
    SPREAD_COORD,
    TIME_GROUPBY_ATTR,
    TIME_RESAMPLE_ATTR,
    aggregate,
    combine,
    is_time_fold_coord,
    point_in_spec,
    register_reducer,
    resolve_variable,
    select,
    time_axis_dim,
)

CHL = "mass_concentration_of_chlorophyll_a_in_sea_water"


@pytest.fixture
def marbl():
    """MARBL-shaped chlorophyll: three phytoplankton components, monthly."""
    time = xr.date_range("2012-01-01", periods=12, freq="MS")

    def field(value):
        return (
            ("time", "lat", "lon"),
            np.full((12, 2, 3), value),
            {"units": "mg/m^3"},
        )

    return xr.Dataset(
        {"spChl": field(1.0), "diatChl": field(2.0), "diazChl": field(0.5)},
        coords={"time": time, "lat": [1.0, 2.0], "lon": [1.0, 2.0, 3.0]},
    )


# -- combining variables ------------------------------------------------------


def test_sums_a_list_of_variables(marbl):
    total = resolve_variable(marbl, {"sum": ["spChl", "diatChl", "diazChl"]})
    assert float(total.isel(time=0, lat=0, lon=0)) == pytest.approx(3.5)


def test_combination_keeps_units(marbl):
    """Arithmetic drops attrs in xarray; the units are the whole point of checking."""
    total = resolve_variable(marbl, {"sum": ["spChl", "diatChl"]})
    assert total.attrs["units"] == "mg/m^3"


def test_combination_can_name_its_result(marbl):
    total = resolve_variable(
        marbl, {"sum": ["spChl", "diatChl", "diazChl"], "standard_name": CHL}
    )
    assert total.name == CHL and total.attrs["standard_name"] == CHL


def test_a_named_spec_resolves_by_name(marbl):
    """DERIVED entries mean a recurring combination is written once, then reused."""
    assert DERIVED["total_chlorophyll"]["sum"] == ["spChl", "diatChl", "diazChl"]
    assert float(
        resolve_variable(marbl, "total_chlorophyll").isel(time=0, lat=0, lon=0)
    ) == pytest.approx(3.5)


@pytest.mark.parametrize(
    ("how", "expected"),
    [("sum", 3.0), ("difference", -1.0), ("product", 2.0), ("ratio", 0.5)],
)
def test_every_combiner_works(marbl, how, expected):
    got = resolve_variable(marbl, {how: ["spChl", "diatChl"]})
    assert float(got.isel(time=0, lat=0, lon=0)) == pytest.approx(expected)


def test_mismatched_units_refuse_to_combine(marbl):
    """Xarray would happily add mg/m3 to mmol/m3 and label the result neither."""
    marbl["diatChl"].attrs["units"] = "mmol/m^3"
    with pytest.raises(ValueError, match="different units"):
        resolve_variable(marbl, {"sum": ["spChl", "diatChl"]})


def test_a_missing_component_yields_nothing_not_a_partial_sum(marbl):
    """Three-quarters of a total is not a smaller total, it is a wrong one."""
    assert resolve_variable(marbl, {"sum": ["spChl", "not_present"]}) is None


def test_unknown_combiner_is_rejected(marbl):
    with pytest.raises(KeyError, match="unknown combiner"):
        combine([marbl["spChl"]], "convolve")


# -- reductions ---------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        "mean",
        "max",
        "min",
        "sum",
        "std",
        "median",
        "var",
        {"reduce": "mean"},
        {"reduce": "quantile", "q": 0.9},
    ],
)
def test_any_xarray_reduction_works_without_being_registered(marbl, spec):
    """None of these were implemented individually — the dispatch is the feature."""
    out = aggregate(marbl["spChl"], {"time": spec})
    assert "time" not in out.dims
    # reductions drop attrs, so units must survive -- as the *statistic's* units: the
    # variance of mg/m^3 is not mg/m^3 (units.for_statistic)
    name = spec if isinstance(spec, str) else spec["reduce"]
    assert out.attrs["units"] == units.for_statistic("mg/m^3", name)


@pytest.mark.parametrize(("group", "size"), [("month", 12), ("season", 4)])
def test_groupby_gives_a_climatology(marbl, group, size):
    out = aggregate(marbl["spChl"], {"time": {"groupby": group, "reduce": "mean"}})
    assert out.sizes[group] == size
    assert "time" not in out.dims


# -- the time-groupby marker (feeds Field.plot's family routing) --------------


def test_a_time_dt_groupby_marks_its_new_dim(marbl):
    """A ``month``/``year`` groupby's surviving dim is marked as time's stand-in
    (see :func:`~ocean_metrics.field.Field._time_axis_dim`), so :func:`plot()
    <ocean_metrics.field.Field.plot>` can still find "time" once the aggregate has
    renamed it.
    """
    out = aggregate(marbl["spChl"], {"time": {"groupby": "month", "reduce": "mean"}})
    assert out["month"].attrs[TIME_GROUPBY_ATTR] == "time"
    assert time_axis_dim(out) == "month"


def test_a_season_groupby_is_never_marked(marbl):
    """Season stays the profile family's own fan, never a plottable axis (see
    :mod:`ocean_metrics.plot.profile`), whatever attrs the source time coordinate
    carried -- see :func:`test_season_groupby_attrs_do_not_leak_a_time_axis`.
    """
    out = aggregate(marbl["spChl"], {"time": {"groupby": "season", "reduce": "mean"}})
    assert out["season"].attrs == {}
    assert time_axis_dim(out) is None


def test_season_groupby_attrs_do_not_leak_a_time_axis(marbl):
    """A CF-tagged time coordinate must not make ``season`` resolve as a time
    axis by accident.

    Before this normalization, ``xarray.groupers.SeasonGrouper`` copied the
    *source* time coordinate's attrs onto ``season`` verbatim -- so a
    CF-tagged source's seasonal climatology would route to the ``time_depth``
    family (see :attr:`ocean_metrics.field.Field.is_time_depth`) while an
    otherwise-identical, untagged source's routed to the tested ``profile``
    fan instead. Same input shape, same spec, different family, for a reason
    the caller never asked for.
    """
    tagged = marbl.copy()
    tagged["time"].attrs = {"axis": "T", "standard_name": "time"}
    out = aggregate(tagged["spChl"], {"time": {"groupby": "season", "reduce": "mean"}})
    assert out["season"].attrs == {}
    assert time_axis_dim(out) is None


def test_the_marker_survives_a_scalar_select_and_a_spread_ride_along(marbl):
    out = aggregate(
        marbl["spChl"],
        {"time": {"groupby": "month", "reduce": "mean", "spread": "std"}},
    )
    assert SPREAD_COORD in out.coords
    narrowed = out.sel(month=3)
    assert narrowed["month"].attrs[TIME_GROUPBY_ATTR] == "time"
    assert SPREAD_COORD in narrowed.coords


def test_a_renamed_time_axis_is_still_marked():
    """A ROMS-style ``ocean_time`` axis resolves to "time" through
    :func:`~ocean_metrics.operators.resolve_dim`'s name fallback just as well as a
    literal ``time`` dim does, so its own month groupby is marked the same way.
    """
    time = xr.date_range("2012-01-01", periods=12, freq="MS")
    da = xr.DataArray(
        np.arange(12, dtype="float64"),
        dims="ocean_time",
        coords={"ocean_time": time},
        attrs={"units": "mg/m^3"},
    )
    out = aggregate(da, {"ocean_time": {"groupby": "month", "reduce": "mean"}})
    assert out["month"].attrs[TIME_GROUPBY_ATTR] == "ocean_time"
    assert time_axis_dim(out) == "month"


# -- the time-resample marker (feeds fan_season's period fan) -----------------


def test_a_resample_marks_its_kept_time_dim(marbl):
    """Unlike groupby, resample keeps the dim named ``time`` -- already
    resolvable by :func:`time_axis_dim` with no marker needed -- so the mark
    exists only to tell this legitimate fold apart from an ordinary, un-reduced
    ``time`` axis (see :func:`~ocean_metrics.operators.is_time_fold_coord`), not
    to help anything *find* it.
    """
    out = aggregate(marbl["spChl"], {"time": {"resample": "1MS", "reduce": "mean"}})
    assert "time" in out.dims  # not renamed, unlike groupby
    assert out["time"].attrs[TIME_RESAMPLE_ATTR] == "1MS"
    assert time_axis_dim(out) == "time"  # already found by name, marker unneeded


def test_groupby_and_resample_stamp_only_their_own_marker(marbl):
    """A groupby result never carries the resample marker, and vice versa --
    the two are distinct folds (climatology vs. consecutive period), not
    interchangeable spellings of one mark.
    """
    gb = aggregate(marbl["spChl"], {"time": {"groupby": "month", "reduce": "mean"}})
    rs = aggregate(marbl["spChl"], {"time": {"resample": "1MS", "reduce": "mean"}})
    assert TIME_RESAMPLE_ATTR not in gb["month"].attrs
    assert TIME_GROUPBY_ATTR not in rs["time"].attrs


def test_is_time_fold_coord_recognizes_either_marker(marbl):
    gb = aggregate(marbl["spChl"], {"time": {"groupby": "month", "reduce": "mean"}})
    rs = aggregate(marbl["spChl"], {"time": {"resample": "1MS", "reduce": "mean"}})
    assert is_time_fold_coord(gb.coords["month"])
    assert is_time_fold_coord(rs.coords["time"])
    assert not is_time_fold_coord(marbl.coords["time"])  # the raw, un-reduced axis
    assert not is_time_fold_coord(None)


def test_the_resample_marker_survives_a_selection_and_a_spread_rides_along(marbl):
    out = aggregate(
        marbl["spChl"],
        {"time": {"resample": "1MS", "reduce": "mean", "spread": "std"}},
    )
    assert SPREAD_COORD in out.coords
    narrowed = out.isel(time=0)
    assert narrowed["time"].attrs[TIME_RESAMPLE_ATTR] == "1MS"


# -- season groupby and spread -------------------------------------------------


def test_season_groupby_defaults_to_calendar_order(marbl):
    """Xarray's own ``groupby("time.season")`` sorts alphabetically (DJF, JJA, MAM,
    SON); routing through ``SeasonGrouper`` with :data:`DEFAULT_SEASONS` fixes that.
    """
    out = aggregate(marbl["spChl"], {"time": {"groupby": "season", "reduce": "mean"}})
    assert list(out.season.values) == list(DEFAULT_SEASONS)


def test_custom_seasons_group_their_own_months(marbl):
    out = aggregate(
        marbl["spChl"],
        {
            "time": {
                "groupby": "season",
                "seasons": ["JFMA", "MJJA", "SOND"],
                "reduce": "mean",
            }
        },
    )
    assert list(out.season.values) == ["JFMA", "MJJA", "SOND"]


@pytest.mark.parametrize("bad", ["XYZ", "JFD", "J", "", "a" * 13])
def test_invalid_season_string_is_refused_with_a_clear_error(marbl, bad):
    with pytest.raises(ValueError):
        aggregate(
            marbl["spChl"],
            {"time": {"groupby": "season", "seasons": [bad], "reduce": "mean"}},
        )


def test_duplicate_seasons_are_refused(marbl):
    with pytest.raises(ValueError, match="repeats"):
        aggregate(
            marbl["spChl"],
            {
                "time": {
                    "groupby": "season",
                    "seasons": ["DJF", "DJF"],
                    "reduce": "mean",
                }
            },
        )


def test_seasons_key_requires_groupby_season(marbl):
    with pytest.raises(ValueError, match="'seasons'"):
        aggregate(
            marbl["spChl"],
            {"time": {"groupby": "month", "seasons": ["DJF"], "reduce": "mean"}},
        )


def test_a_season_with_no_data_is_dropped_with_a_warning():
    """The verified xarray crash this works around: SeasonGrouper raises
    CoordinateValidationError if a requested season has zero months present.
    """
    time = xr.date_range("2000-06-01", "2000-08-31", freq="D")
    da = xr.DataArray(np.ones(len(time)), coords={"time": time}, dims="time")
    with pytest.warns(UserWarning, match="have no data"):
        out = aggregate(da, {"time": {"groupby": "season", "reduce": "mean"}})
    assert list(out.season.values) == ["JJA"]


def test_all_requested_seasons_missing_raises_keyerror():
    time = xr.date_range("2000-06-01", "2000-08-31", freq="D")
    da = xr.DataArray(np.ones(len(time)), coords={"time": time}, dims="time")
    with pytest.raises(KeyError, match="none of the requested seasons"):
        aggregate(
            da, {"time": {"groupby": "season", "seasons": ["DJF"], "reduce": "mean"}}
        )


def test_an_incomplete_season_warns_naming_the_missing_month():
    time = xr.date_range("2000-01-01", "2000-02-28", freq="D")  # Jan + Feb, no Dec
    da = xr.DataArray(np.ones(len(time)), coords={"time": time}, dims="time")
    with pytest.warns(UserWarning, match="missing December"):
        out = aggregate(
            da, {"time": {"groupby": "season", "seasons": ["DJF"], "reduce": "mean"}}
        )
    assert list(out.season.values) == ["DJF"]


def test_a_cftime_axis_groups_by_season():
    time = xr.date_range("2012-01-01", periods=12, freq="MS", use_cftime=True)
    da = xr.DataArray(np.arange(12, dtype=float), coords={"time": time}, dims="time")
    out = aggregate(da, {"time": {"groupby": "season", "reduce": "mean"}})
    assert list(out.season.values) == list(DEFAULT_SEASONS)


def test_an_undecoded_time_axis_gives_a_decode_times_error():
    da = xr.DataArray(np.arange(5.0), coords={"time": np.arange(5.0)}, dims="time")
    with pytest.raises(ValueError, match="decode_times=False"):
        aggregate(da, {"time": {"groupby": "season", "reduce": "mean"}})


def test_spread_rides_as_a_coordinate(marbl):
    out = aggregate(
        marbl["spChl"],
        {"time": {"groupby": "season", "reduce": "mean", "spread": "std"}},
    )
    assert SPREAD_COORD in out.coords
    assert out.coords[SPREAD_COORD].dims == out.dims
    assert out.coords[SPREAD_COORD].attrs["statistic"] == "std"
    assert out.coords[SPREAD_COORD].attrs.get("units") == "mg/m^3"
    from xarray.groupers import SeasonGrouper

    expected = (
        marbl["spChl"]
        .groupby({"time": SeasonGrouper(list(DEFAULT_SEASONS))})
        .std("time")
    )
    assert np.allclose(out.coords[SPREAD_COORD].values, expected.values)


def test_spread_survives_selecting_one_season(marbl):
    out = aggregate(
        marbl["spChl"],
        {"time": {"groupby": "season", "reduce": "mean", "spread": "std"}},
    )
    one = out.sel(season="JJA")
    assert SPREAD_COORD in one.coords
    assert one.coords[SPREAD_COORD].ndim == one.ndim


def test_spread_with_an_unknown_statistic_is_refused(marbl):
    with pytest.raises(KeyError, match="unknown 'spread' reduction"):
        aggregate(
            marbl["spChl"],
            {"time": {"groupby": "season", "reduce": "mean", "spread": "bogus"}},
        )


def test_spread_works_with_resample_and_plain_reduce(marbl):
    resampled = aggregate(
        marbl["spChl"], {"time": {"resample": "3MS", "reduce": "mean", "spread": "std"}}
    )
    assert SPREAD_COORD in resampled.coords
    plain = aggregate(marbl["spChl"], {"time": {"reduce": "mean", "spread": "std"}})
    assert SPREAD_COORD in plain.coords


def test_quantile_is_not_broken_by_positional_dispatch(marbl):
    """``quantile``'s first positional argument is ``q``, not ``dim``.

    Passing the dimension positionally silently lands it in ``q``; this is why the
    dispatch reads the signature instead.
    """
    out = aggregate(marbl["spChl"], {"time": {"reduce": "quantile", "q": 0.5}})
    assert float(out.isel(lat=0, lon=0)) == pytest.approx(1.0)


def test_integrate_uses_its_own_coord_keyword(marbl):
    """``integrate`` names the dimension ``coord``, unlike every other reduction."""
    da = xr.DataArray(
        np.ones((4, 2)),
        dims=("depth", "lat"),
        coords={"depth": [0.0, 10.0, 20.0, 30.0], "lat": [1.0, 2.0]},
    )
    out = aggregate(da, {"depth": {"reduce": "integrate"}})
    assert "depth" not in out.dims
    assert float(out.isel(lat=0)) == pytest.approx(30.0)


def test_reducing_several_dimensions_at_once(marbl):
    out = aggregate(marbl["spChl"], {"time": "mean", "lon": "mean"})
    assert set(out.dims) == {"lat"}


def test_an_absent_dimension_is_skipped_not_an_error(marbl):
    """One spec is shared across variables; not all of them have a depth axis."""
    out = aggregate(marbl["spChl"], {"depth": "mean"})
    assert out.sizes["time"] == 12


def test_empty_spec_is_a_no_op(marbl):
    assert aggregate(marbl["spChl"], None).equals(marbl["spChl"])


def test_unknown_reduction_is_rejected(marbl):
    with pytest.raises(KeyError, match="unknown reduction"):
        aggregate(marbl["spChl"], {"time": "definitely_not_a_method"})


def test_a_spec_without_a_reduction_is_rejected(marbl):
    with pytest.raises(ValueError, match="needs a 'reduce'"):
        aggregate(marbl["spChl"], {"time": {"groupby": "month"}})


def test_a_custom_reducer_can_be_registered(marbl):
    """The escape hatch for the rare reduction xarray has no method for."""

    @register_reducer("spread_width")
    def _width(da, dim, **kw):
        return da.max(dim) - da.min(dim)

    try:
        out = aggregate(marbl["spChl"], {"time": "spread_width"})
        assert float(out.isel(lat=0, lon=0)) == pytest.approx(0.0)
    finally:
        from ocean_metrics.operators import REDUCERS

        REDUCERS.pop("spread_width", None)


# -- end to end through the compare layer -------------------------------------


def test_prepare_combines_then_aggregates(marbl):
    """The case that motivated this: sum components, then reduce in time."""
    from ocean_metrics.comparison import _prepare

    da, _ = _prepare(
        marbl,
        {},  # non-model source
        {"sum": ["spChl", "diatChl", "diazChl"], "standard_name": CHL},
        {},
        {"time": "mean"},
    )
    assert "time" not in da.dims
    assert float(da.isel(lat=0, lon=0)) == pytest.approx(3.5)


def test_prepare_honours_a_climatology_spec(marbl):
    from ocean_metrics.comparison import _prepare

    da, _ = _prepare(
        marbl, {}, "spChl", {}, {"time": {"groupby": "month", "reduce": "mean"}}
    )
    assert da.sizes["month"] == 12


# -- one spec, two storage conventions ----------------------------------------


@pytest.fixture
def modis_style():
    """Build a source carrying the *total*, spelled as MODIS's catalog does."""
    return xr.Dataset(
        {
            "mass_concentration_of_chlorophyll_in_sea_water": (
                ("lat", "lon"),
                np.full((2, 3), 3.0),
                {"units": "mg/m^3"},
            )
        },
        coords={"lat": [1.0, 2.0], "lon": [1.0, 2.0, 3.0]},
    )


SPEC = {"sum": ["spChl", "diatChl", "diazChl"], "standard_name": CHL}


def test_a_combination_falls_back_to_its_standard_name(modis_style):
    """One spec must serve both lanes: MARBL splits chlorophyll, MODIS ships a total.

    Regression: this returned ``None`` for the observational side, so a
    model-vs-MODIS chlorophyll comparison could not be expressed at all.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = resolve_variable(modis_style, SPEC)
    assert got is not None
    assert float(got.mean()) == pytest.approx(3.0)


def test_the_same_spec_still_sums_where_components_exist(marbl):
    assert float(
        resolve_variable(marbl, SPEC).isel(time=0, lat=0, lon=0)
    ) == pytest.approx(3.5)


def test_partially_present_components_warn_loudly(marbl):
    """Some-but-not-all is a typo or truncated output, not a storage convention."""
    marbl["mass_concentration_of_chlorophyll_in_sea_water"] = marbl["spChl"]
    with pytest.warns(UserWarning, match="missing but"):
        resolve_variable(marbl, {"sum": ["spChl", "diatChlTYPO"], "standard_name": CHL})


def test_spec_names_lists_both_ways_to_satisfy_a_combination():
    from ocean_metrics.operators import spec_names

    options = spec_names(SPEC)
    assert ["spChl", "diatChl", "diazChl"] in options
    assert [CHL] in options


def test_spec_names_handles_a_plain_name_and_a_derived_key():
    from ocean_metrics.operators import spec_names

    assert spec_names("nitrate") == [["nitrate"]]
    assert ["spChl", "diatChl", "diazChl"] in spec_names("total_chlorophyll")


def test_compare_can_filter_sources_by_a_combination_spec():
    """Regression: `_offers` called `.lower()` on the spec and raised AttributeError."""
    from unittest import mock

    from ocean_metrics import comparison

    entry = mock.Mock(metadata={"variables": [CHL]})
    with mock.patch("ocean_metrics.catalog.resolve", lambda name: entry):
        result = comparison.compare(
            reference=["modis"], test="model", variables=[SPEC], skip_missing=True
        )
    # The reference was *considered* (no AttributeError); alignment is mocked away.
    assert isinstance(result, comparison.ComparisonSet)


# -- selection (distinct from aggregation) ------------------------------------


@pytest.fixture
def two_months():
    """Sixty daily values, so a month-selection is visibly different from the whole."""
    time = xr.date_range("2012-01-01", periods=60, freq="D")
    return xr.DataArray(
        np.arange(60.0)[:, None, None] * np.ones((1, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [1.0, 2.0], "lon": [1.0, 2.0]},
        attrs={"units": "m"},
    )


def test_select_narrows_an_axis_without_collapsing_it(two_months):
    """Selection is not aggregation: the dimension survives, just shorter."""
    got = select(two_months, {"time": "2012-01"})
    assert got.sizes["time"] == 31
    assert "time" in got.dims


def test_select_accepts_a_partial_date_string(two_months):
    assert select(two_months, {"time": "2012-01"}).sizes["time"] == 31


def test_select_accepts_a_slice(two_months):
    got = select(two_months, {"time": slice("2012-01-01", "2012-01-10")})
    assert got.sizes["time"] == 10


def test_select_accepts_a_yaml_friendly_min_max_dict(two_months):
    """YAML has no slice literal, so a suite has to spell ranges as a mapping."""
    got = select(two_months, {"lat": {"min": 1.0, "max": 1.0}})
    assert got.sizes["lat"] == 1


def test_select_falls_back_to_nearest_for_an_inexact_scalar(two_months):
    """A float coordinate almost never matches exactly; failing on that is unhelpful."""
    assert float(select(two_months, {"lat": 1.4}).lat) == 1.0


def test_select_snaps_a_full_timestamp_to_the_nearest_step(two_months):
    """An instant behaves like a scalar: output is stamped at offsets the caller
    cannot be expected to know, so 02:00 on midnight-stamped data means the
    nearest step, not a KeyError.
    """
    got = select(two_months, {"time": "2012-01-30T02:00:00"})
    assert pd.Timestamp(got.time.values) == pd.Timestamp("2012-01-30")


def test_select_snaps_a_missing_day_on_daily_data(two_months):
    """A date at the axis's own resolution is one step's worth of time — an
    instant — even without the clock part; five-daily output between steps.
    """
    gappy = two_months.isel(time=slice(None, None, 5))  # Jan 1, 6, 11, ...
    got = select(gappy, {"time": "2012-01-04"})
    assert pd.Timestamp(got.time.values) == pd.Timestamp("2012-01-06")


def test_select_still_refuses_an_empty_period(two_months):
    """'2013-01' is a period, not an instant: its nearest neighbour would be
    data from a month the caller did not name.
    """
    with pytest.raises(KeyError, match="no data within '2013-01'"):
        select(two_months, {"time": "2013-01"})


# -- selection by index, alongside selection by coordinate value --------------


@pytest.fixture
def bare_dim():
    """A ROMS-shaped field: ``s_rho`` carries no coordinate, only a size."""
    return xr.DataArray(
        np.arange(5.0)[:, None, None] * np.ones((1, 2, 2)),
        dims=("s_rho", "lat", "lon"),
        coords={"lat": [1.0, 2.0], "lon": [1.0, 2.0]},
    )


@pytest.fixture
def curvilinear():
    """A ROMS-shaped grid: 2-D lon_rho/lat_rho riding on (eta_rho, xi_rho)."""
    nx, ny, lon0, lat0 = 6, 5, -150.5, 45.5
    lon_2d, lat_2d = np.meshgrid(np.arange(lon0, lon0 + nx), np.arange(lat0, lat0 + ny))
    return xr.DataArray(
        np.arange(ny * nx, dtype=float).reshape(ny, nx),
        dims=("eta_rho", "xi_rho"),
        coords={
            "lon_rho": (("eta_rho", "xi_rho"), lon_2d),
            "lat_rho": (("eta_rho", "xi_rho"), lat_2d),
        },
    )


def test_select_by_index_range_on_a_bare_dim(bare_dim):
    """The case a coordinate range refuses -- see the next test -- now has an
    in-spec answer: an explicit ``{"index": ...}`` says positions are meant.
    """
    got = select(bare_dim, {"s_rho": {"index": {"min": 0, "max": 3}}})
    assert got.sizes["s_rho"] == 3
    assert list(got.isel(lat=0, lon=0).values) == [0.0, 1.0, 2.0]


def test_select_by_index_scalar_on_a_bare_dim(bare_dim):
    got = select(bare_dim, {"s_rho": {"index": 1}})
    assert "s_rho" not in got.dims
    assert float(got.isel(lat=0, lon=0)) == 1.0


def test_select_by_index_list_on_a_bare_dim(bare_dim):
    got = select(bare_dim, {"s_rho": {"index": [0, 2, 4]}})
    assert got.sizes["s_rho"] == 3


def test_a_coordinate_range_on_a_bare_dim_is_still_refused(bare_dim):
    """The guardrail this feature grew out of stays in force: a coordinate-value
    range against a dimension with no coordinate is still a wrong-answer risk,
    not something the new ``{"index": ...}`` spelling silently reinterprets.
    """
    with pytest.raises(ValueError, match="no coordinate values"):
        select(bare_dim, {"s_rho": {"min": 0, "max": 3}})


def test_select_by_index_range_on_a_curvilinear_grid_dim(curvilinear):
    """A curvilinear grid's own dimensions (not its 2-D lon/lat) index cleanly,
    with no interaction with the point/box lon-lat routing.
    """
    got = select(
        curvilinear,
        {
            "eta_rho": {"index": {"min": 0, "max": 3}},
            "xi_rho": {"index": {"min": 0, "max": 4}},
        },
    )
    assert got.sizes == {"eta_rho": 3, "xi_rho": 4}


def test_select_mixes_index_and_coordinate_axes_in_one_spec(two_months):
    """Index and coordinate selection are chosen per axis, so one spec can use
    either spelling on different dimensions of the same object.
    """
    got = select(
        two_months, {"time": "2012-01", "lat": {"index": {"min": 0, "max": 1}}}
    )
    assert got.sizes["time"] == 31
    assert got.sizes["lat"] == 1


def test_select_by_index_skips_a_dimension_the_field_does_not_have(two_months):
    """Shared-spec behavior is unchanged: an ``{"index": ...}`` key naming an axis
    this object lacks is skipped, not an error.
    """
    got = select(two_months, {"depth": {"index": {"min": 0, "max": 1}}})
    assert got.sizes == two_months.sizes


def test_a_day_of_hourly_data_is_a_period_not_an_instant():
    """On hourly data a bare date names twenty-four steps; when the record skips
    the day entirely, snapping to a neighbouring day would misrepresent.
    """
    time = xr.date_range("2012-01-01", periods=48, freq="h")
    hourly = xr.DataArray(np.arange(48.0), dims="time", coords={"time": time})
    with pytest.raises(KeyError, match="no data within '2012-01-05'"):
        select(hourly, {"time": "2012-01-05"})


@pytest.fixture
def climatology():
    """Twelve months, undecoded — WOA's own shape: a numeric ``time``, not a calendar.

    ``build._decode_times`` deliberately leaves a "months since ..." axis this way,
    since the unit describes no fixed-length span; the raw values are just positions
    1..12, kept as the axis's own coordinate.
    """
    da = xr.DataArray(
        np.arange(12.0)[:, None, None] * np.ones((1, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(1.0, 13.0), "lat": [1.0, 2.0], "lon": [1.0, 2.0]},
        attrs={"units": "m"},
    )
    da["time"].attrs["units"] = "months since 1955-01-01"
    return da


def test_a_date_string_cannot_address_an_undecoded_axis(climatology):
    """The WOA case: a date string against a numeric axis is refused, not misread.

    Refused in select's own vocabulary — the axis, the subject, and the pair-spec cure
    — rather than pandas' bare "could not convert string to float", which names none
    of those.
    """
    with pytest.raises(ValueError) as excinfo:
        select(climatology, {"time": "2010-01"}, subject="woa23_nitrate_month01")
    message = str(excinfo.value)
    assert "woa23_nitrate_month01" in message, "the failing lane has to be named"
    assert "months since 1955-01-01" in message, "the undecoded units are the tell"
    assert '"reference": {}' in message, "the pair-spec cure"
    assert isinstance(excinfo.value.__cause__, ValueError), "chains pandas' own error"


def test_a_non_date_string_keeps_the_raw_error(climatology):
    """A typo, not a date, against the same axis: nothing here can be sure it's ours."""
    with pytest.raises(ValueError, match="could not convert string to float"):
        select(climatology, {"time": "banana"})


def test_a_method_key_warns_instead_of_vanishing(two_months):
    """Xarray's own KeyError advises method='nearest'; a caller who follows that
    advice into the spec should hear why it is not a key here — and still get
    the selection they meant, since nearest is automatic.
    """
    with pytest.warns(UserWarning, match="Nearest matching is automatic"):
        got = select(two_months, {"time": "2012-01-30T02:00:00", "method": "nearest"})
    assert pd.Timestamp(got.time.values) == pd.Timestamp("2012-01-30")


def test_select_skips_dimensions_the_field_does_not_have(two_months):
    assert select(two_months, {"depth": 100}).sizes == two_months.sizes


def test_select_then_aggregate_is_the_abigale_ordering(two_months):
    """January's mean is select-then-reduce; reversing it averages everything."""
    whole = aggregate(two_months, {"time": "mean"})
    january = aggregate(select(two_months, {"time": "2012-01"}), {"time": "mean"})
    assert float(whole.mean()) == pytest.approx(29.5)
    assert float(january.mean()) == pytest.approx(15.0)


def test_prepare_applies_selection_before_aggregation(two_months):
    """Regression: `select` was accepted but only `depth` was ever read from it."""
    from ocean_metrics.comparison import _prepare

    ds = two_months.to_dataset(name="x")
    everything, _ = _prepare(ds, {}, "x", {}, {"time": "mean"})
    january, _ = _prepare(ds, {}, "x", {"time": "2012-01"}, {"time": "mean"})
    assert float(everything.mean()) == pytest.approx(29.5)
    assert float(january.mean()) == pytest.approx(15.0)


def test_a_leftover_dimension_explains_itself(two_months):
    """A groupby against a single-field reference should say so, not fail in xesmf."""
    from ocean_metrics import align as _align

    monthly = aggregate(two_months, {"time": {"groupby": "month", "reduce": "mean"}})
    with pytest.raises(ValueError, match="not a single map"):
        _align.align(monthly, monthly, method="bilinear")


@pytest.mark.parametrize(
    ("dim", "suggests_depths"), [("depth", True), ("s_rho", True), ("time", False)]
)
def test_a_leftover_vertical_axis_points_at_depths(dim, suggests_depths):
    """select={"depth": [a, b]} keeps both levels as one axis; depths=[a, b] maps each.

    The refusal used to list select/aggregate/over only, none of which is the
    one-map-per-depth spelling a caller passing a depth list usually wanted.
    """
    from ocean_metrics.comparison import _require_reduced

    da = xr.DataArray(
        np.zeros((2, 3, 4)),
        dims=(dim, "lat", "lon"),
        coords={dim: [0.0, 200.0], "lat": [0.0, 1.0, 2.0], "lon": [0.0, 1.0, 2.0, 3.0]},
    )
    with pytest.raises(ValueError, match="not a single map") as err:
        _require_reduced(da, "test", "woa")
    assert ("depths=[...]" in str(err.value)) is suggests_depths
    assert "over= gives a map per metric" in str(err.value)


def test_a_derived_key_reports_its_cf_standard_name():
    """Otherwise colormaps, plot labels and the metrics table see the key itself."""
    from ocean_metrics.comparison import Comparison

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        comparison = Comparison(reference="r", test="t", variable="total_chlorophyll")
    assert comparison.standard_name == CHL


# -- how much needs registering -----------------------------------------------


@pytest.fixture
def abc():
    coords = {"lat": [1.0, 2.0], "lon": [1.0, 2.0]}
    field = lambda v: (  # noqa: E731
        ("lat", "lon"),
        np.full((2, 2), v),
        {"units": "mg/m^3"},
    )
    return xr.Dataset(
        {"a": field(1.0), "b": field(2.0), "c": field(4.0)}, coords=coords
    )


def test_an_inline_combination_needs_no_registration(abc):
    """Registration is for naming and reuse, never a precondition."""
    assert float(resolve_variable(abc, {"sum": ["a", "b"]}).mean()) == 3.0


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({"ratio": [{"sum": ["a", "b"]}, "c"]}, 0.75),  # (a+b)/c
        ({"difference": [{"sum": ["a", "b"]}, "c"]}, -1.0),  # (a+b)-c
        ({"sum": ["a", {"product": ["b", "c"]}]}, 9.0),  # a+(b*c)
    ],
)
def test_combinations_nest(abc, spec, expected):
    """Compound arithmetic should not require dropping to a registered function."""
    assert float(resolve_variable(abc, spec).mean()) == pytest.approx(expected)


def test_a_missing_leaf_in_a_nested_spec_is_caught(abc):
    with pytest.warns(UserWarning, match="missing"):
        assert resolve_variable(abc, {"ratio": [{"sum": ["a", "nope"]}, "c"]}) is None


def test_spec_names_flattens_a_nested_spec_to_its_leaves():
    """A catalog can only be checked against real variable names."""
    from ocean_metrics.operators import spec_names

    assert spec_names({"ratio": [{"sum": ["a", "b"]}, "c"]}) == [["a", "b", "c"]]


def test_an_unregistered_formula_still_needs_registering(abc):
    """Arithmetic is data; a real formula (MLD, EKE) is code and says so."""
    with pytest.raises(NotImplementedError, match="register a calculator"):
        resolve_variable(abc, {"calculate": "eke"})


def test_mld_is_registered_and_dispatches_by_method():
    """The formula this whole mechanism was designed for is no longer a stub.

    Exercised through resolve_variable rather than against `abc` (2-D, no vertical
    axis): a real calculator needs the water column ocean_metrics.mld.mld.py's own
    tests build, so this only checks that {"calculate": "mld"} reaches
    ocean_metrics.mld.calculate_mld rather than raising -- see tests/test_mld.py for
    the formula itself.
    """
    import ocean_metrics.mld  # noqa: F401  (registers CALCULATORS["mld"])
    from ocean_metrics.operators import CALCULATORS

    assert "mld" in CALCULATORS
    # calculate_mld raises before ever touching `ds` when method is missing, so
    # None stands in for "a dataset" here -- the water-column fixture this formula
    # actually needs lives in tests/test_mld.py.
    with pytest.raises(KeyError, match="mld needs method"):
        resolve_variable(None, {"calculate": "mld"})


def test_compare_pairs_each_variable_with_the_stream_that_has_it():
    """A ROMS run writes physics and BGC separately, on different time axes.

    They cannot be one source (GOM_his is 15-minute, GOM_bgc daily), so both are
    passed as `test=` and each variable must find the stream carrying it. Tests used
    to be exempt from this filtering while references were not, so half the
    cross-product was attempted and failed at read time.
    """
    from unittest import mock

    from ocean_metrics import comparison

    temp = "sea_water_potential_temperature"
    nitrate = "mole_concentration_of_nitrate_in_sea_water"
    declared = {
        "GOM_his": {"variables": [temp]},
        "GOM_bgc": {"variables": [nitrate]},
        "woa_t": {"variables": [temp]},
        "woa_n": {"variables": [nitrate]},
    }
    formed = []

    def record(self, refresh=False):
        formed.append((self.test_name, self.reference_name, self.variable))

    with (
        mock.patch(
            "ocean_metrics.catalog.resolve",
            lambda n: mock.Mock(metadata=declared[n]),
        ),
        mock.patch.object(comparison.Comparison, "align", record),
    ):
        comparison.compare(
            reference=["woa_t", "woa_n"],
            test=["GOM_his", "GOM_bgc"],
            variables=[temp, nitrate],
        )

    assert ("GOM_his", "woa_t", temp) in formed
    assert ("GOM_bgc", "woa_n", nitrate) in formed
    assert len(formed) == 2, f"expected no mismatched pairs, got {formed}"


def test_a_combination_over_raw_names_is_never_filtered_out():
    """Catalogs index CF standard_names, so they cannot speak to `spChl` at all.

    Regression: filtering tests by declared variables silently dropped every
    chlorophyll comparison, because ROMS' component chlorophylls are deliberately
    unmapped and so never appear in a catalog's `variables` list. "Absent" and
    "unknowable" have to be different answers.
    """
    from unittest import mock

    from ocean_metrics import comparison

    nitrate = "mole_concentration_of_nitrate_in_sea_water"
    declared = {
        "GOM_bgc": {"variables": [nitrate]},  # no chlorophyll listed at all
        "modis": {"variables": ["mass_concentration_of_chlorophyll_in_sea_water"]},
    }
    formed = []
    with (
        mock.patch(
            "ocean_metrics.catalog.resolve",
            lambda n: mock.Mock(metadata=declared[n]),
        ),
        mock.patch.object(
            comparison.Comparison,
            "align",
            lambda self, refresh=False: formed.append(self.test_name),
        ),
    ):
        comparison.compare(
            reference=["modis"],
            test=["GOM_bgc"],
            variables=[{"sum": ["spChl", "diatChl"], "standard_name": CHL}],
        )
    assert formed == ["GOM_bgc"], "a raw-name combination must reach the read"


def test_a_plain_cf_name_the_source_lacks_is_still_filtered():
    """The conservative rule must not disable filtering for names catalogs do index."""
    from unittest import mock

    from ocean_metrics import comparison

    nitrate = "mole_concentration_of_nitrate_in_sea_water"
    declared = {
        "modis": {"variables": ["mass_concentration_of_chlorophyll_a_in_sea_water"]}
    }
    formed = []
    with (
        mock.patch(
            "ocean_metrics.catalog.resolve",
            lambda n: mock.Mock(metadata=declared[n]),
        ),
        mock.patch.object(
            comparison.Comparison,
            "align",
            lambda self, refresh=False: formed.append(self.test_name),
        ),
    ):
        comparison.compare(reference=["modis"], test=["modis"], variables=[nitrate])
    assert formed == []


# --------------------------------------------------------- ranges on a descending axis
#
# ``.sel`` with a slice follows the coordinate's *stored* order, so a range written
# low-to-high against a north-to-south axis selects nothing — silently. Satellite L3
# products are all stored that way (MODIS latitude runs 89.979 to -89.979), so this was
# not an edge case: every `select={"lat": ...}` against one came back empty.


def _gridded(lat, lon=(-98.0, -96.0, -94.0, -92.0)):
    """Build a field on the given latitude order, letting a test pick the direction."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    return xr.DataArray(
        np.arange(lat.size * lon.size, dtype=float).reshape(lat.size, lon.size),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )


NORTH_TO_SOUTH = np.arange(40.0, 9.0, -5.0)  # 40, 35, 30, 25, 20, 15, 10
SOUTH_TO_NORTH = NORTH_TO_SOUTH[::-1]


@pytest.mark.parametrize(
    "spec",
    [{"min": 20, "max": 30}, slice(20, 30)],
    ids=["dict", "slice"],
)
@pytest.mark.parametrize(
    ("order", "name"),
    [(NORTH_TO_SOUTH, "descending"), (SOUTH_TO_NORTH, "ascending")],
    ids=["descending", "ascending"],
)
def test_a_range_selects_the_same_band_whichever_way_the_axis_runs(spec, order, name):
    picked = select(_gridded(order), {"lat": spec})
    assert sorted(picked["lat"].values) == [20.0, 25.0, 30.0], name


def test_bounds_written_backwards_keep_working_on_a_descending_axis():
    """The workaround people already had for this must not become the new bug.

    Anyone who discovered the empty result and reversed their bounds to fix it had
    working code; normalizing the range rather than blindly flipping it keeps both
    spellings meaning the same thing.
    """
    picked = select(_gridded(NORTH_TO_SOUTH), {"lat": slice(30, 20)})
    assert sorted(picked["lat"].values) == [20.0, 25.0, 30.0]


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({"min": 30}, [30.0, 35.0, 40.0]),
        ({"max": 20}, [10.0, 15.0, 20.0]),
    ],
    ids=["min-only", "max-only"],
)
def test_a_one_sided_bound_flips_too(spec, expected):
    picked = select(_gridded(NORTH_TO_SOUTH), {"lat": spec})
    assert sorted(picked["lat"].values) == expected


def test_a_descending_time_axis_is_handled_the_same_way():
    """Not only latitude: some products are written newest-first.

    Note the bounds here are timestamps rather than the partial-date strings
    ``select`` accepts elsewhere. Partial-string slicing goes through pandas, which
    refuses it outright on a decreasing DatetimeIndex — a limitation upstream of this
    orientation fix, not something it can reach.
    """
    times = xr.date_range("2012-01-01", periods=10, freq="D")[::-1]
    field = xr.DataArray(
        np.arange(10, dtype=float), dims=("time",), coords={"time": times}
    )
    picked = select(field, {"time": {"min": times[6], "max": times[4]}})
    assert picked.sizes["time"] == 3


def test_a_range_against_a_dimension_with_no_coordinate_is_refused():
    """``.sel`` would fall back to positional indexing and answer a different question.

    ROMS is what makes this reachable: it ships no coordinate variables, so ``s_rho``
    and an undecoded ``time`` are bare dimensions. Asking for 0-50 m and getting cells
    0 and 1 is a wrong answer that looks like a right one.
    """
    field = xr.DataArray(np.zeros((3, 40)), dims=("time", "s_rho"))
    with pytest.raises(ValueError) as excinfo:
        select(field, {"s_rho": {"min": 0, "max": 50}})
    message = str(excinfo.value)
    assert "no coordinate values" in message
    assert "positional" in message, "say what would have happened instead"
    assert ".isel()" in message, "and how to ask for positions on purpose"


def test_a_scalar_against_a_bare_dimension_is_still_allowed():
    """Only ranges are refused: "the first level" is how xarray reads a scalar."""
    field = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("time", "s_rho"))
    assert select(field, {"s_rho": 0}).sizes == {"time": 3}


def test_a_single_valued_axis_has_no_direction_to_get_wrong():
    field = _gridded([25.0])
    assert select(field, {"lat": {"min": 20, "max": 30}}).sizes["lat"] == 1


# -- a scalar lon+lat pair is a point, not two independent nearest selects -----


def _curvilinear(nx: int = 11, ny: int = 10):
    """A ROMS-shaped field: 2-D lon_rho/lat_rho riding on (eta_rho, xi_rho)."""
    lon_1d = np.arange(-150.5, -150.5 + nx)
    lat_1d = np.arange(45.5, 45.5 + ny)
    lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)
    return xr.DataArray(
        np.arange(ny * nx, dtype=float).reshape(ny, nx),
        dims=("eta_rho", "xi_rho"),
        coords={
            "lon_rho": (("eta_rho", "xi_rho"), lon_2d),
            "lat_rho": (("eta_rho", "xi_rho"), lat_2d),
        },
        attrs={"units": "degC"},
    )


def test_point_in_spec_needs_both_axes_as_real_scalars():
    assert point_in_spec({"lon": -95.5, "lat": 21.0}) == ("lon", "lat", -95.5, 21.0)
    assert point_in_spec({"lon": -95.5}) is None, "a lone lon is a slice, not a point"
    assert point_in_spec({"lon": slice(1, 2), "lat": 3}) is None
    assert point_in_spec({"lon": -95.5, "lat": True}) is None, "a bool is not a value"
    assert point_in_spec({}) is None
    assert point_in_spec(None) is None


def test_a_scalar_lon_and_lat_together_route_through_sample_at():
    """Both horizontal axes as scalars is a point, sampled rather than sliced twice."""
    grid = _gridded([10.0, 20.0, 30.0])
    direct = grid.sel(lat=20.0, lon=-96.0)
    out = select(grid, {"lon": -95.5, "lat": 21.0})
    assert out.dims == ()
    assert float(out) == float(direct)
    assert float(out["lon"]) == -96.0
    assert float(out["lat"]) == 20.0
    # sample_at's own bookkeeping rides along -- the point branch really is sample_at,
    # not a second implementation of "nearest" that happens to agree with it.
    assert out.attrs["point_method"] == "nearest"
    assert "nearest_distance_km" in out.attrs and "cell_km" in out.attrs


def test_a_lone_lon_keeps_its_meridional_slice_behavior():
    """Without a lat alongside it, a lon key is an ordinary axis select, not a point."""
    grid = _gridded([10.0, 20.0, 30.0])
    out = select(grid, {"lon": -95.5})
    assert "lon" not in out.dims  # narrowed to the nearest column...
    assert "lat" in out.dims  # ...but lat is untouched, not also collapsed
    assert out.sizes["lat"] == 3
    assert "point_method" not in out.attrs


def test_a_0_360_grid_no_longer_snaps_to_the_wrong_edge_column():
    """The bug this exists to fix: a -95.5 request against a 0-360 grid.

    Before routing through sample_at, ``.sel(lon=-95.5, method="nearest")`` against
    an axis running 262-268 snapped to the westernmost column (262, i.e. true -98) --
    ~2.5 degrees off in the wrong direction, silently.
    """
    grid = _gridded([10.0, 20.0, 30.0])
    shifted = grid.assign_coords(lon=(grid.lon % 360)).sortby("lon")
    out = select(shifted, {"lon": -95.5, "lat": 21.0})
    assert float(out) == float(grid.sel(lat=20.0, lon=-96.0))


def test_a_dateline_straddling_grid_wraps_the_request_to_match():
    """A domain contiguous in 0-360 (the ``pac_dt_ramp``-style stress case)."""
    lon = np.arange(170.0, 191.0, 2.0)  # 170..190, contiguous in 0-360, split in ±180
    lat = np.array([10.0, 20.0, 30.0])
    grid = xr.DataArray(
        np.arange(lat.size * lon.size, dtype=float).reshape(lat.size, lon.size),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )
    out = select(grid, {"lon": -170.0, "lat": 21.0})  # -170 == 190 east of the seam
    assert float(out["lon"]) % 360 == pytest.approx(190.0)


def test_a_curvilinear_point_select_works_with_no_matched_no_axis_warning():
    """resolve_dim alone can't see a 2-D lon_rho/lat_rho; the point branch can."""
    grid = _curvilinear()
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        out = select(grid, {"lon_rho": -144.245, "lat_rho": 49.98})
    assert out.dims == ()
    assert float(out["lon_rho"]) == -144.5
    assert float(out["lat_rho"]) == 49.5
    assert not log


def test_a_lone_scalar_lon_on_a_curvilinear_grid_raises_loudly():
    """The trap select's own lone-lon reading (see the test above it) can't fix:
    a curvilinear lon_rho/lat_rho has no dimension to narrow, so this used to
    resolve to nothing and silently vanish. Now it names the transect grammar.
    """
    grid = _curvilinear()
    with pytest.raises(ValueError, match="select={'transect': {'lon_rho'"):
        select(grid, {"lon_rho": -144.0})


def test_a_lone_scalar_lat_on_a_curvilinear_grid_raises_loudly():
    grid = _curvilinear()
    with pytest.raises(ValueError, match="select={'transect': {'lat_rho'"):
        select(grid, {"lat_rho": 49.0})


def test_a_scalar_lon_paired_with_a_range_lat_raises_too():
    """The bounded-line spelling -- one axis fixed, the other a range -- is the
    identical trap: the fixed axis still has no dimension to narrow.
    """
    grid = _curvilinear()
    with pytest.raises(ValueError, match="curvilinear"):
        select(grid, {"lon_rho": -144.0, "lat_rho": {"min": 45.0, "max": 50.0}})


def test_the_curvilinear_line_error_reaches_through_prepare_too():
    """The second call site: comparison._select_horizontal_then_aggregate, which
    hits this before operators.select ever runs -- the key would otherwise die
    silently in its own deferred/still_unmatched fallback (a generic warning
    naming nothing about *why*).
    """
    from ocean_metrics.comparison import _select_horizontal_then_aggregate

    grid = _curvilinear()
    with pytest.raises(ValueError, match="select={'transect': {'lon_rho'"):
        _select_horizontal_then_aggregate(
            grid, {"lon_rho": -144.0}, None, "the test lane"
        )


def test_a_curvilinear_point_select_does_not_trip_the_line_error():
    """A genuine point (both axes scalar) is unaffected -- point_in_spec already
    claims it before the line check ever gets a look.
    """
    grid = _curvilinear()
    out = select(grid, {"lon_rho": -144.245, "lat_rho": 49.98})  # must not raise
    assert out.dims == ()


def test_a_curvilinear_box_select_does_not_trip_the_line_error():
    """Nor a genuine box (both axes ranges) -- the box branch consumes its keys
    before the line check ever sees them.
    """
    grid = _curvilinear()
    out = select(
        grid, {"lon_rho": {"min": -152, "max": -148}, "lat_rho": {"min": 46, "max": 49}}
    )
    assert "eta_rho" in out.dims and "xi_rho" in out.dims


def test_the_curvilinear_line_error_leaves_rectilinear_and_trajectories_alone():
    """A 1-D lon (rectilinear, or a trajectory's lon(time)) has no 2-D coordinate
    to trip the check -- both keep whatever select= already did for them.
    """
    grid = _gridded([10.0, 20.0, 30.0])
    select(grid, {"lon": -95.5})  # rectilinear: must not raise (pinned above too)

    trajectory = xr.DataArray(
        [1.0, 2.0, 3.0],
        dims="time",
        coords={"lon": ("time", [-95.0, -94.0, -93.0]), "lat": ("time", [25.0] * 3)},
    )
    select(trajectory, {"lon": -94.0})  # must not raise either


def test_a_masked_point_raises_rather_than_returning_nan():
    grid = _gridded([10.0, 20.0, 30.0])
    masked = grid.where((grid.lon > -96) | (grid.lat > 25))
    with pytest.raises(ValueError, match="no valid data"):
        select(masked, {"lon": -97.0, "lat": 10.0})


def test_a_dataset_is_left_to_the_ordinary_per_axis_loop():
    """The point branch is DataArray-only; a Dataset still narrows, just not as one."""
    grid = _gridded([10.0, 20.0, 30.0])
    ds = xr.Dataset({"sst": grid})
    out = select(ds, {"lon": -95.5, "lat": 21.0})
    assert dict(out.sizes) == {}
    assert float(out["sst"]) == float(grid.sel(lat=20.0, lon=-96.0))


def test_a_trajectory_s_lon_lat_are_left_alone():
    """lon(time)/lat(time) name no dimension of their own -- select skips both keys."""
    time = np.arange(5)
    traj = xr.DataArray(
        np.arange(5.0),
        dims="time",
        coords={
            "time": time,
            "lon": ("time", np.array([-98.0, -97.0, -96.0, -95.0, -94.0])),
            "lat": ("time", np.array([10.0, 11.0, 12.0, 13.0, 14.0])),
        },
    )
    out = select(traj, {"lon": -96.0, "lat": 12.0})
    xr.testing.assert_identical(out, traj)


# -- bbox longitude conventions -----------------------------------------------


def _lonlat_grid(lons, lats):
    import numpy as np
    import xarray as xr

    return xr.Dataset(
        {"sst": (("latitude", "longitude"), np.zeros((len(lats), len(lons))))},
        coords={"latitude": lats, "longitude": lons},
    )


def test_a_0_360_bbox_crops_a_180_reference():
    """A global reference must not read as "no overlap" against a 0-360 test.

    MUR is on +/-180 and a North Pacific model on 0-360; cropping the first to the
    second's box asked for longitudes 190-250 on an axis stopping at 180, and the
    empty slice was reported as the two sources not overlapping.
    """
    import numpy as np

    from ocean_metrics.align import subset_to_bbox

    ref = _lonlat_grid(np.arange(-180, 181, 1.0), np.arange(-90, 91, 1.0))
    out = subset_to_bbox(ref, (190.268, 13.2256, 250.771, 65.8473))
    assert out.sizes["longitude"] > 0
    assert out.longitude.min() < -100 and out.longitude.max() < 0


def test_a_180_bbox_crops_a_0_360_reference():
    import numpy as np

    from ocean_metrics.align import subset_to_bbox

    ref = _lonlat_grid(np.arange(0, 360, 1.0), np.arange(-90, 91, 1.0))
    out = subset_to_bbox(ref, (-169.7, 13.2, -109.2, 65.8))
    assert out.longitude.min() >= 180


def test_a_bbox_already_in_the_same_convention_is_untouched():
    import numpy as np

    from ocean_metrics.align import subset_to_bbox

    ref = _lonlat_grid(np.arange(-180, 181, 1.0), np.arange(-90, 91, 1.0))
    out = subset_to_bbox(ref, (10.0, -5.0, 50.0, 20.0))  # valid in both conventions
    assert float(out.longitude.min()) == 9.0
    assert float(out.longitude.max()) == 51.0


def test_a_bbox_straddling_the_seam_crops_the_contiguous_band():
    """Contiguous in the box's convention, split in the reference's.

    Slicing either half would quietly compare against a fragment of the region, so
    the reference is re-expressed in the box's convention and cropped whole — the
    Pacific-domain case (a 0-360 model straddling the antimeridian against a ±180
    climatology), which used to raise instead of cropping.
    """
    import numpy as np

    from ocean_metrics.align import subset_to_bbox

    ref = _lonlat_grid(np.arange(-179.5, 180, 1.0), np.arange(-90, 91, 1.0))
    out = subset_to_bbox(ref, (170.0, -5.0, 190.0, 5.0))
    assert float(out.longitude.min()) == 169.5
    assert float(out.longitude.max()) == 190.5
    # both sides of the seam survive, in one contiguous slice
    assert out.sizes["longitude"] == 22
    assert bool(np.all(np.diff(out.longitude) > 0))


# -- cropping the reference to the test's time window -------------------------


def _daily_maps(start, periods, freq="D"):
    import numpy as np
    import pandas as pd
    import xarray as xr

    return xr.DataArray(
        np.zeros((periods, 4, 5)),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": pd.date_range(start, periods=periods, freq=freq),
            "latitude": np.arange(4.0),
            "longitude": np.arange(5.0),
        },
    )


def test_the_reference_is_cropped_to_the_test_window():
    """Cropping the region but not the window still reads the whole record.

    MUR over a regional model's footprint is a workable map per step, and 2.2 TB
    across its 8838 daily ones.
    """
    from ocean_metrics.align import subset_to_time, time_span_of

    ref = _daily_maps("2012-01-01", 1096)
    test = _daily_maps("2013-06-15", 3, freq="MS")
    out = subset_to_time(ref, time_span_of(test))
    assert out.sizes["time"] < 200  # a season, not three years
    assert out.time.values[0] < test.time.values[0]  # padded on both sides
    assert out.time.values[-1] > test.time.values[-1]


def test_a_single_time_test_gets_no_pad():
    """There is no step to measure, so the span is the instant itself."""
    from ocean_metrics.align import time_span_of

    lo, hi = time_span_of(_daily_maps("2013-06-15", 3, freq="MS").isel(time=[0]))
    assert lo == hi


def test_a_source_with_no_time_axis_is_left_alone():
    import numpy as np
    import xarray as xr

    from ocean_metrics.align import subset_to_time, time_span_of

    static = xr.DataArray(
        np.zeros((4, 5)),
        dims=("latitude", "longitude"),
        coords={"latitude": np.arange(4.0), "longitude": np.arange(5.0)},
    )
    assert time_span_of(static) is None
    window = time_span_of(_daily_maps("2013-06-15", 3, freq="MS"))
    assert subset_to_time(static, window).shape == static.shape


def test_a_reference_sharing_no_span_is_kept_not_emptied():
    """A climatology legitimately shares no calendar span with the test.

    Unlike the bbox crop this is not an error: the comparison's own time handling
    reports it far more precisely than a crop can.
    """
    from ocean_metrics.align import subset_to_time, time_span_of

    clim = _daily_maps("1990-01-01", 10)
    window = time_span_of(_daily_maps("2013-06-15", 3, freq="MS"))
    assert subset_to_time(clim, window).sizes["time"] == 10


# -- pruning to the nearest step per cast, not the whole span in between ---------


def test_targets_prune_to_one_step_per_cast_not_the_whole_span():
    """A sparse, gap-y set of casts keeps only their nearest steps.

    The whole point of :func:`subset_to_time_targets`: a contiguous crop
    (:func:`subset_to_time`) over the same casts would keep all 1096 days; this
    keeps only the handful actually paired.
    """
    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 1096)  # ~3 years, daily
    casts = pd.to_datetime(["2012-03-01", "2012-06-15", "2013-01-10", "2014-11-30"])
    out = subset_to_time_targets(test, casts)
    assert out.sizes["time"] == len(casts)
    for cast, kept in zip(sorted(casts), sorted(pd.to_datetime(out.time.values))):
        assert abs((kept - cast).total_seconds()) <= 12 * 3600  # within half a day


def test_targets_deduplicate_when_two_casts_share_a_nearest_step():
    """Two casts landing on the same step keep it once, not twice."""
    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 30)
    casts = pd.to_datetime(["2012-01-15T01:00", "2012-01-15T03:00"])
    out = subset_to_time_targets(test, casts)
    assert out.sizes["time"] == 1


def test_targets_is_a_superset_never_stricter_than_a_tolerance_match():
    """No tolerance is applied here -- a far-off cast still keeps its one nearest
    step; :func:`ocean_metrics.align.match_axis`'s own tolerance decides afterward
    whether that step counts as a real match (with its own warning), not this.
    """
    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 5)
    far_off_cast = pd.to_datetime(["1990-01-01"])
    out = subset_to_time_targets(test, far_off_cast)
    assert out.sizes["time"] == 1


def test_no_targets_or_no_time_axis_leaves_the_object_alone():
    import numpy as np
    import xarray as xr

    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 30)
    assert subset_to_time_targets(test, []).sizes["time"] == 30
    assert subset_to_time_targets(test, None).sizes["time"] == 30

    static = xr.DataArray(
        np.zeros((4, 5)),
        dims=("latitude", "longitude"),
        coords={"latitude": np.arange(4.0), "longitude": np.arange(5.0)},
    )
    out = subset_to_time_targets(static, pd.to_datetime(["2012-01-01"]))
    assert out.shape == static.shape


def test_targets_covering_every_step_returns_the_object_unpruned():
    """A target per step (a dense reference) selects everything -- no narrowing,
    same as if this feature did not exist.
    """
    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 5)
    out = subset_to_time_targets(test, pd.to_datetime(test.time.values))
    assert out.sizes["time"] == 5


# -- method="interp": bracketing steps + a linear blend, not the nearest one -----


def test_interp_lands_exactly_on_the_target_time_with_the_linear_blend():
    """Unlike ``"nearest"``, ``"interp"`` keeps only the bracketing steps and
    lands the object precisely on the cast time, at the linearly-interpolated
    value -- not whichever real step happened to be closest.
    """
    from ocean_metrics.align import subset_to_time_targets

    time = pd.date_range("2012-01-01", periods=10, freq="D")
    test = xr.DataArray(
        np.arange(10, dtype="float64"), dims="time", coords={"time": time}
    )
    target = pd.to_datetime(["2012-01-04T18:00"])  # 3/4 of the way from day 4 to day 5
    out = subset_to_time_targets(test, target, method="interp")
    assert out.sizes["time"] == 1
    assert pd.Timestamp(out.time.values[0]) == target[0]
    assert np.isclose(float(out.isel(time=0)), 3.75)  # day index 3 + 0.75*(4-3)


def test_interp_keeps_only_the_bracketing_steps_not_the_whole_span():
    """The read/interpolation win: only the step before and after each target
    is kept, not a contiguous crop across the whole set.
    """
    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 365)
    targets = pd.to_datetime(["2012-03-01T12:00", "2012-11-15T06:00"])
    out = subset_to_time_targets(test, targets, method="interp")
    assert out.sizes["time"] == 2
    for t, kept in zip(targets, sorted(pd.to_datetime(out.time.values))):
        assert kept == t


def test_interp_drops_out_of_span_targets_with_a_warning():
    """A target with no step on one side has nothing to interpolate between --
    dropped, never extrapolated (mirrors ``_match_vertical``/``roms.to_depth``).
    """
    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 10)
    targets = pd.to_datetime(
        ["2012-01-05T12:00:00", "1990-01-01T00:00:00"]  # one in, one far out
    )
    with pytest.warns(UserWarning, match="outside"):
        out = subset_to_time_targets(test, targets, method="interp")
    assert out.sizes["time"] == 1
    assert pd.Timestamp(out.time.values[0]) == targets[0]


def test_interp_all_targets_out_of_span_leaves_the_object_alone():
    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 10)
    with pytest.warns(UserWarning, match="outside"):
        out = subset_to_time_targets(
            test, pd.to_datetime(["1990-01-01"]), method="interp"
        )
    assert out.sizes["time"] == 10  # unchanged, fail open


def test_interp_single_step_object_returns_unchanged():
    """No bracket possible with one step -- the same guard ``"nearest"`` has."""
    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 1)
    out = subset_to_time_targets(test, pd.to_datetime(["2012-06-01"]), method="interp")
    assert out.sizes["time"] == 1


def test_interp_still_lands_exactly_even_when_every_target_is_covered():
    """Unlike "nearest"'s own "covers everything, leave unpruned" shortcut,
    interp must still land exactly on the targets, not merely somewhere close
    to all of them -- there is no dense-coverage shortcut to take here.
    """
    from ocean_metrics.align import subset_to_time_targets

    test = _daily_maps("2012-01-01", 5)
    targets = pd.to_datetime(["2012-01-02T12:00", "2012-01-03T12:00"])
    out = subset_to_time_targets(test, targets, method="interp")
    assert out.sizes["time"] == 2
    assert list(pd.to_datetime(out.time.values)) == list(targets)


def test_lon_lat_shorthand_reduces_a_longitude_named_grid():
    """``{"lon": "mean"}`` reduces a ``longitude`` dim (GLORYS's spelling), not skips it.

    A slab spec is written in the ``lon``/``lat`` shorthand; before the fallback a
    product without a ``lon`` dim or coordinate left it standing, so the slab kept
    every longitude and the comparison refused the leftover axis.
    """
    from ocean_metrics.operators import resolve_dim

    lon = xr.DataArray(
        np.arange(180.0, 184.0),
        dims="longitude",
        attrs={"units": "degrees_east", "standard_name": "longitude"},
    )
    lat = xr.DataArray(
        np.arange(-1.0, 2.0),
        dims="latitude",
        attrs={"units": "degrees_north", "standard_name": "latitude"},
    )
    da = xr.DataArray(
        np.ones((3, 4)),
        dims=("latitude", "longitude"),
        coords={"longitude": lon, "latitude": lat},
    )
    assert resolve_dim(da, "lon") == "longitude"
    assert resolve_dim(da, "lat") == "latitude"
    assert aggregate(da, {"lon": "mean"}).dims == ("latitude",)
    # a source that does carry a `lon` dimension resolves exactly as before
    assert resolve_dim(da.rename(longitude="lon"), "lon") == "lon"


# -- a month mask on a time select: every sample of a season, not its mean ---------


@pytest.fixture
def three_years_monthly():
    """Thirty-six month-start values 2010-2012, valued by their position."""
    time = xr.date_range("2010-01-01", periods=36, freq="MS")
    return xr.DataArray(np.arange(36.0), dims=("time",), coords={"time": time})


def _months_of(da):
    return sorted({int(m) for m in da["time"].dt.month.values})


def test_a_season_mask_keeps_every_sample_of_that_season(three_years_monthly):
    """Three years of MAM is nine samples on a time axis, not three means."""
    got = select(three_years_monthly, {"time": {"season": "MAM"}})
    assert got.sizes["time"] == 9
    assert _months_of(got) == [3, 4, 5]
    assert "time" in got.dims


def test_a_months_mask_is_the_same_as_the_season_naming_them(three_years_monthly):
    by_season = select(three_years_monthly, {"time": {"season": "MAM"}})
    by_months = select(three_years_monthly, {"time": {"months": [3, 4, 5]}})
    xr.testing.assert_identical(by_season, by_months)


def test_a_mask_accepts_the_t_axis_spelling(three_years_monthly):
    got = select(three_years_monthly, {"T": {"months": [7]}})
    assert got.sizes["time"] == 3


def test_a_window_applies_before_the_mask(three_years_monthly):
    got = select(
        three_years_monthly,
        {"time": {"season": "MAM", "min": "2011-01-01", "max": "2011-12-31"}},
    )
    assert list(pd.to_datetime(got.time.values).year) == [2011] * 3
    assert _months_of(got) == [3, 4, 5]


def test_a_window_only_one_sided_still_masks(three_years_monthly):
    got = select(three_years_monthly, {"time": {"months": [1], "min": "2011-01-01"}})
    assert list(pd.to_datetime(got.time.values).year) == [2011, 2012]


def test_djf_runs_across_the_year_boundary(three_years_monthly):
    """December of one year and January/February of the next are one season's months.

    The mask is by month, so it keeps all of them (Dec 2010 .. Dec 2012).
    """
    got = select(three_years_monthly, {"time": {"season": "DJF"}})
    assert _months_of(got) == [1, 2, 12]
    assert got.sizes["time"] == 9  # Jan, Feb, Dec in each of three years


def test_a_wraparound_season_that_is_not_a_standard_one(three_years_monthly):
    got = select(three_years_monthly, {"time": {"season": "NDJ"}})
    assert _months_of(got) == [1, 11, 12]


def test_a_mask_works_on_a_cftime_calendar():
    """A 360-day or no-leap model calendar has no pandas twin; its months read fine."""
    for calendar in ("360_day", "noleap"):
        time = xr.date_range(
            "2010-01-01", periods=24, freq="MS", calendar=calendar, use_cftime=True
        )
        da = xr.DataArray(np.arange(24.0), dims=("time",), coords={"time": time})
        got = select(da, {"time": {"season": "JJA"}})
        assert got.sizes["time"] == 6, calendar
        assert _months_of(got) == [6, 7, 8], calendar
        windowed = select(
            da, {"time": {"season": "JJA", "min": "2011-01-01", "max": "2011-12-30"}}
        )
        assert windowed.sizes["time"] == 3, calendar


def test_a_mask_on_a_dataset_masks_every_variable(three_years_monthly):
    ds = xr.Dataset({"a": three_years_monthly, "b": three_years_monthly * 2})
    got = select(ds, {"time": {"months": [6, 7]}})
    assert got.sizes["time"] == 6
    assert (got["b"] == got["a"] * 2).all()


def test_a_mask_with_no_samples_is_an_error_naming_what_was_asked(three_years_monthly):
    with pytest.raises(KeyError, match="no data in months"):
        select(three_years_monthly, {"time": {"season": "JJA", "max": "2010-03-01"}})
    with pytest.raises(KeyError, match=r"months present are \[1, 2, 3\]"):
        select(three_years_monthly.isel(time=slice(0, 3)), {"time": {"months": [8]}})


def test_a_bad_season_is_refused_with_the_season_named(three_years_monthly):
    with pytest.raises(ValueError, match="'DJQ'"):
        select(three_years_monthly, {"time": {"season": "DJQ"}})


@pytest.mark.parametrize(
    "months", [[0], [13], [], [3, 3], [3.5], ["Mar"], 3, [True]], ids=str
)
def test_bad_months_are_refused(three_years_monthly, months):
    with pytest.raises(ValueError, match="months"):
        select(three_years_monthly, {"time": {"months": months}})


def test_season_and_months_together_are_refused(three_years_monthly):
    with pytest.raises(ValueError, match="either 'season' or 'months'"):
        select(three_years_monthly, {"time": {"season": "MAM", "months": [3]}})


def test_an_unknown_key_in_a_mask_is_refused_by_name(three_years_monthly):
    with pytest.raises(ValueError, match=r"\['step'\]"):
        select(three_years_monthly, {"time": {"season": "MAM", "step": 2}})


def test_a_mask_on_an_undecoded_axis_says_why():
    da = xr.DataArray(np.arange(5.0), coords={"time": np.arange(5.0)}, dims="time")
    with pytest.raises(ValueError, match="not a decoded calendar"):
        select(da, {"time": {"season": "MAM"}})


def test_the_top_level_season_key_is_still_a_group_pick_not_a_mask(three_years_monthly):
    """``select={"season": ...}`` names a group of an aggregated season axis.

    It is skipped where no such axis exists, exactly as before the time entry grew a
    mask.
    """
    assert select(three_years_monthly, {"season": "MAM"}).sizes["time"] == 36
    seasonal = aggregate(
        three_years_monthly, {"time": {"groupby": "season", "reduce": "mean"}}
    )
    picked = select(seasonal, {"season": "MAM"})
    assert picked.ndim == 0
    assert str(picked["season"].values) == "MAM"
    assert float(picked) == pytest.approx(
        float(select(three_years_monthly, {"time": {"season": "MAM"}}).mean())
    )


def test_time_mask_helpers_split_and_classify():
    from ocean_metrics.operators import _split_time_mask, _time_mask_months

    assert _time_mask_months({"season": "DJF"}) == (12, 1, 2)
    assert _time_mask_months({"months": [5, 3, 4]}) == (5, 3, 4)
    for not_a_mask in (
        "2012-01",
        slice("2012", "2013"),
        {"min": 1, "max": 2},
        {"index": 3},
        [1, 2],
        5,
        None,
    ):
        assert _time_mask_months(not_a_mask) is None
        assert _split_time_mask(not_a_mask) == (not_a_mask, None)
    assert _split_time_mask({"season": "MAM"}) == (None, (3, 4, 5))
    window, months = _split_time_mask(
        {"season": "MAM", "min": "2024-01-01", "max": "2024-12-31"}
    )
    assert window == {"min": "2024-01-01", "max": "2024-12-31"}
    assert months == (3, 4, 5)
