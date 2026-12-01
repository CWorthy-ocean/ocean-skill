"""Tests for pint-backed unit handling.

Three things matter here. Real CF/UDUNITS spellings must parse — the parametrized
list is taken from the actual WOA/GLODAP/MODIS/OOI catalogs, and pint's default
registry manages only a third of it unaided. Conversions must be right, including
the per-mass/per-volume one that needs seawater density. And mismatched units must
stop a comparison rather than quietly producing a difference that looks plausible.
"""

from __future__ import annotations

import importlib.resources
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from ocean_metrics import align as _align
from ocean_metrics import units as u

#: Every unit spelling seen in the project's real catalogs and data files.
REAL_SPELLINGS = [
    "micro-mol kg-1",  # GLODAP
    "micromoles_per_kilogram",  # WOA
    "umol kg-1",
    "umol/kg",
    "mmol/m^3",  # ROMS/MARBL
    "mmol m-3",
    "mmol/m3",
    "meq/m^3",  # alkalinity
    "meq m-3",
    "mg m-3",  # chlorophyll
    "mg/m^3",
    "microg.L-1",  # OOI fluorometer
    "Celsius",
    "degrees celcius",  # sic, real misspelling
    "degrees_celsius",
    "degC",
    "PSU",
    "practical salinity units",
    "1e-3",  # WOA salinity
    "1",
    "m",
    "",
]


@pytest.mark.parametrize("spelling", REAL_SPELLINGS)
def test_every_real_spelling_parses(spelling):
    """Pint alone handles 7 of these; the rest is what normalize() is for."""
    assert u.parse(spelling) is not None, f"{spelling!r} did not parse"


def test_unparseable_units_return_none_rather_than_raising():
    """A spelling problem should degrade to "cannot check", not abort a comparison."""
    assert u.parse("not a unit at all $$") is None


def test_missing_units_are_not_dimensionless():
    """A variable that never recorded ``units`` (``None``) is unknown, not "".

    ``normalize(None)`` collapses to ``""`` -> "dimensionless", which used to make
    a units-less field parse as a real, empty unit -- indistinguishable from a
    variable that genuinely declared itself dimensionless.
    """
    assert u.parse(None) is None


# -- compatibility ------------------------------------------------------------


def test_per_mass_and_per_volume_are_compatible_through_density():
    """The conversion this module exists for; density makes them interconvertible."""
    assert u.compatible("umol/kg", "mmol/m^3") is True


def test_different_quantities_are_incompatible():
    """Mass concentration is not amount concentration, whatever the prefixes."""
    assert u.compatible("mg/m^3", "mmol/m^3") is False


def test_unknown_units_report_unknown_not_incompatible():
    """Three-valued on purpose: blocking on a spelling problem would be wrong."""
    assert u.compatible("$$", "mmol/m^3") is None


def test_a_missing_units_attr_also_reports_unknown():
    """Regression: a units-less to_depth() result made compatible(None, ...) return
    a hard False (via normalize(None) -> "dimensionless"), which made align()
    refuse a comparison it should have warned and proceeded with instead.
    """
    assert u.compatible(None, "mmol/m^3") is None


@pytest.mark.parametrize(
    ("spelling", "equivalent"),
    [
        ("micro-mol kg-1", "umol/kg"),
        ("micromoles_per_kilogram", "umol/kg"),
        ("mmol m-3", "mmol/m^3"),
        ("mmol/m3", "mmol/m^3"),
        ("mg m-3", "mg/m^3"),
    ],
)
def test_spellings_of_the_same_unit_agree(spelling, equivalent):
    assert u.parse(spelling) == u.parse(equivalent)


# -- conversion ---------------------------------------------------------------


def _field(value, units):
    return xr.DataArray(
        np.full((2, 2), value),
        dims=("lat", "lon"),
        coords={"lat": [1.0, 2.0], "lon": [1.0, 2.0]},
        attrs={"units": units},
    )


def test_per_mass_converts_to_per_volume_using_density():
    out = u.convert_units(_field(1.0, "micromoles_per_kilogram"))
    assert float(out.mean()) == pytest.approx(u.RHO_SEAWATER / 1000.0)
    assert out.attrs["units"] == "mmol/m^3"


def test_conversion_records_what_it_did():
    out = u.convert_units(_field(1.0, "umol/kg"))
    assert "unit_conversion" in out.attrs


def test_an_already_matching_unit_is_untouched():
    out = u.convert_units(_field(5.0, "mmol/m^3"))
    assert float(out.mean()) == 5.0


@pytest.mark.parametrize("units", ["mg m-3", "degC", "PSU", "m"])
def test_other_quantities_pass_through_silently(units):
    """Not being a nutrient is the normal case, not something to warn about.

    The string-matching version warned "unrecognized units" on every chlorophyll
    comparison, which trains people to ignore the warning that matters.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = u.convert_units(_field(1.0, units))
    assert not caught
    assert out.attrs["units"] == units


def test_to_units_leaves_unrelated_quantities_alone():
    out = u.to_units(_field(1.0, "degC"), "mmol/m^3")
    assert out.attrs["units"] == "degC"


@pytest.mark.parametrize(
    ("value", "src", "tgt", "expected"),
    [
        (10.0, "degC", "K", 283.15),
        (283.15, "K", "degC", 10.0),
        (10.0, "degC", "degF", 50.0),
        (50.0, "degF", "degC", 10.0),
    ],
)
def test_offset_units_convert_by_value_not_by_factor(value, src, tgt, expected):
    """10 degC is 283.15 K; a scale factor alone would say 2741.5."""
    out = u.to_units(_field(value, src), tgt)
    assert np.allclose(out.values, expected)
    assert out.attrs["units"] == tgt
    assert out.attrs["unit_conversion"] == f"{src} -> {tgt} (offset)"


def test_multiplicative_conversion_record_is_unchanged():
    out = u.to_units(_field(1.0, "umol/kg"), "mmol/m^3")
    assert out.attrs["unit_conversion"].endswith("(x1.025)")


def test_offset_conversion_stays_lazy():
    """A dask-backed field must not be computed by the conversion."""
    import dask.array

    out = u.to_units(_field(10.0, "degC").chunk(1), "K")
    assert isinstance(out.data, dask.array.Array)
    assert out.values == pytest.approx(283.15)


# -- dissolved oxygen: a CTD's mL/L against a model's molar mmol/m3 -----------


@pytest.mark.parametrize(
    "spelling",
    [
        "mL/L",
        "ml/l",
        "ML/L",
        "ml.l-1",
        "ml*l-1",
        "ml l-1",
        "ml_per_l",
        "milliliter/liter",
        "milliliters per liter",
    ],
)
def test_oxygen_volume_spellings_are_recognized(spelling):
    assert u.compatible(spelling, "mmol/m^3") is True


def test_oxygen_ml_per_l_converts_at_the_unesco_molar_volume():
    out = u.convert_units(_field(1.0, "mL/L"))
    assert float(out.mean()) == pytest.approx(u.O2_MMOL_PER_ML, rel=1e-6)
    assert out.attrs["units"] == "mmol/m^3"


def test_oxygen_ml_per_l_also_converts_to_per_mass_through_both_contexts():
    """mL/L -> umol/kg composes the new oxygen unit with the existing seawater
    density context -- the round trip a CTD-vs-WOA oxygen comparison needs.
    """
    out = u.convert_units(_field(1.0, "mL/L"), target="umol/kg")
    expected = u.O2_MMOL_PER_ML * 1000.0 / u.RHO_SEAWATER  # mmol/m3 -> umol/kg
    assert float(out.mean()) == pytest.approx(expected, rel=1e-6)


def test_oxygen_volume_stays_isolated_from_salinity():
    """The collision this feature has to avoid: PSU is *also* bare dimensionless
    to pint, so a generic "any dimensionless quantity is a convertible oxygen
    reading" rule would wrongly treat a salinity field as compatible too.
    """
    assert u.compatible("PSU", "mmol/m^3") is False
    assert u.compatible("mL/L", "PSU") is False
    assert u.compatible("psu", "mL/L") is False


def test_align_converts_ctd_oxygen_against_a_molar_model():
    """Regression: before this feature, a CTD's mL/L oxygen against a model's
    molar mmol/m3 either raised "not the same physical quantity" (if the exact
    recorded spellings genuinely parsed to incompatible pint dimensions) or, if
    a units check upstream never ran at all, differenced the raw numbers
    unconverted -- the ~349 "bias" a real mL/L-vs-mmol/m3 comparison showed
    before this fix, an artifact of the ~44.6x scale mismatch, not a real
    skill difference. The honest difference is small, at this factor.
    """
    test, reference = _pair("mmol/m^3", "mL/L", value=1.0)
    # test lane: 1.0 mL/L equivalent already in the model's own molar units,
    # reference lane: a real CTD reading of 1.0 mL/L -- byte-identical readings,
    # so the honest converted difference is ~0.
    test = xr.full_like(test, u.O2_MMOL_PER_ML)
    out = _align.align(test, reference, method="bilinear")
    assert float(out["difference"].mean()) == pytest.approx(0.0, abs=1e-6)


# -- the align() gap ----------------------------------------------------------


def _pair(test_units, reference_units, value=100.0):
    coords = {"lat": np.linspace(10, 20, 4), "lon": np.linspace(-100, -90, 5)}
    make = lambda unit: xr.DataArray(  # noqa: E731
        np.full((4, 5), value),
        dims=("lat", "lon"),
        coords=coords,
        attrs={"units": unit},
    )
    return make(test_units), make(reference_units)


def test_align_refuses_to_difference_different_quantities():
    test, reference = _pair("umol/kg", "mg/m^3")
    with pytest.raises(ValueError, match="not the same physical quantity"):
        _align.align(test, reference, method="bilinear")


def test_align_converts_before_differencing():
    """Regression: 100 umol/kg minus 100 mmol/m3 used to report a difference of 0.0.

    They differ by the density factor, so the honest answer is ~2.5 mmol/m3. The old
    code subtracted the raw arrays and labelled the result with the reference's
    units — silent, plausible, wrong.
    """
    test, reference = _pair("umol/kg", "mmol/m^3")
    out = _align.align(test, reference, method="bilinear")
    expected = 100.0 * u.RHO_SEAWATER / 1000.0 - 100.0
    assert float(out["difference"].mean()) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    ("test_value", "test_units", "ref_value", "ref_units"),
    [(285.15, "K", 10.0, "degC"), (12.0, "degC", 283.15, "K")],
)
def test_align_differences_kelvin_against_celsius(
    test_value, test_units, ref_value, ref_units
):
    """Regression: a K model against degC obs used to come out ~274x wrong.

    The conversion multiplied by the 274.15 scale factor instead of shifting the
    zero, with no warning. Both directions should now give a 2 degree difference.
    """
    test, reference = _pair(test_units, ref_units)
    test = xr.full_like(test, test_value)
    reference = xr.full_like(reference, ref_value)
    out = _align.align(test, reference, method="bilinear")
    assert float(out["difference"].mean()) == pytest.approx(2.0, abs=1e-6)


def test_align_warns_but_proceeds_when_units_are_unknown():
    test, reference = _pair("$$unparseable", "mmol/m^3")
    with pytest.warns(UserWarning, match="cannot verify units"):
        _align.align(test, reference, method="bilinear")


def test_align_warns_but_proceeds_when_units_are_missing_entirely():
    """Same as above, but the test lane never had a ``units`` attr at all -- the
    shape of the failure a units-dropping vertical transform (e.g. to_depth
    before it copied per-variable attrs) actually produces.
    """
    test, reference = _pair("$$unparseable", "mmol/m^3")
    del test.attrs["units"]
    with pytest.warns(UserWarning, match="cannot verify units"):
        _align.align(test, reference, method="bilinear")


def test_matching_units_need_no_conversion():
    test, reference = _pair("mmol/m^3", "mmol/m^3")
    out = _align.align(test, reference, method="bilinear")
    assert float(out["difference"].mean()) == pytest.approx(0.0, abs=1e-9)


# -- one registry across pandas and xarray ------------------------------------


def test_pandas_and_xarray_share_one_registry():
    """Mixing registries raises in pint, so timeseries and gridded must share one."""
    import pandas as pd
    import pint_pandas  # noqa: F401  (registers the pint dtype)

    series = pd.Series([1.0, 2.0], dtype="pint[umol/kg]")
    quantity = u.registry().Quantity(1.0, "mmol/m^3")
    assert series.pint.quantity._REGISTRY is quantity._REGISTRY


def test_a_dataframe_column_converts_with_the_same_density_context():
    import pandas as pd
    import pint_pandas  # noqa: F401

    series = pd.Series([1.0], dtype="pint[umol/kg]")
    with u.registry().context("seawater"):
        converted = series.pint.to("mmol/m^3")
    assert float(converted.iloc[0].magnitude) == pytest.approx(u.RHO_SEAWATER / 1000.0)


# -- the registry is cf-xarray's, extended from vocab/units.txt ---------------------


def test_the_registry_is_cf_xarrays_and_the_application_registry():
    """One registry, however it is reached: ours, cf-xarray's, pint's application one.

    cf-xarray installs its own registry as pint's application registry when
    ``cf_xarray.units`` is imported, which is what pint-pandas and pint-xarray read --
    so sharing it is what keeps a DataFrame column, a Dataset variable and a bare
    ``cf_xarray.units.units.Quantity`` mutually comparable.
    """
    import cf_xarray.units
    import pint

    ureg = u.registry()
    assert ureg is cf_xarray.units.units
    assert pint.get_application_registry().get() is ureg
    # ...and the ocean additions are in that shared registry, not a private copy.
    assert "oxygen_ml_per_l" in ureg
    assert "eq" in ureg


#: How the registry first gets touched, in a fresh interpreter each time: pint's
#: behavior here depends on import order, which the test process's module cache hides.
_ORDERINGS = {
    "cf_xarray.units first": """
import cf_xarray.units as cu
from_cf = cu.units.Quantity(2.0, "mmol/m^3")
from ocean_metrics import units as u
ours = u.registry().Quantity(1.0, "mmol/m^3")
""",
    "ocean-metrics first": """
from ocean_metrics import units as u
ours = u.registry().Quantity(1.0, "mmol/m^3")
import cf_xarray.units as cu
from_cf = cu.units.Quantity(2.0, "mmol/m^3")
""",
    "pint-pandas and pint-xarray first": """
import pint_pandas, pint_xarray
from ocean_metrics import units as u
ours = u.registry().Quantity(1.0, "mmol/m^3")
import cf_xarray.units as cu
from_cf = cu.units.Quantity(2.0, "mmol/m^3")
""",
}

_ORDERING_CHECK = """
import logging

import pint

app = pint.get_application_registry().Quantity(4.0, "mmol/m^3")
# Quantities from the three routes combine only if they share one registry.
assert float((ours + from_cf + app).magnitude) == 7.0
assert u.registry() is cu.units and pint.get_application_registry().get() is cu.units
# The definitions landed in cf-xarray's registry, and loading them into it was quiet.
assert "oxygen_ml_per_l" in cu.units and "eq" in cu.units
assert float(cu.units.Quantity(1.0, "oxygen_ml_per_l").to("mmol/m^3").magnitude) > 44
# (cf-xarray's own import logs "Redefining ..." for the pint units it overrides, so
# only records about what units.txt defines count.)
MINE = (
    "equivalent", "'eq'", "oxygen_ml_per_l", "degrees_celsius", "degrees_C", "seawater"
)
ours_logged = [m for m in LOGGED if any(name in m for name in MINE)]
assert not ours_logged, ours_logged
"""

_LOG_CAPTURE = """
import logging

LOGGED = []


class _Capture(logging.Handler):
    def emit(self, record):
        LOGGED.append(record.getMessage())


logging.getLogger().addHandler(_Capture())
"""


@pytest.mark.parametrize("ordering", list(_ORDERINGS))
def test_quantities_combine_whichever_package_touches_the_registry_first(
    ordering, tmp_path
):
    """Regression: ocean-metrics used to extend pint's application registry itself.

    Importing ``cf_xarray.units`` afterwards replaced the application registry, leaving
    those definitions behind on an orphan and pint refusing to mix the two. Using
    cf-xarray's registry directly takes the ordering out of it. A subprocess per case,
    so nothing is hidden by modules this process already imported.
    """
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), *filter(None, [env.get("PYTHONPATH")])]
    )
    env["OCEAN_METRICS_DIR"] = str(tmp_path)  # importing must not touch the real cache
    result = subprocess.run(
        [sys.executable, "-c", _LOG_CAPTURE + _ORDERINGS[ordering] + _ORDERING_CHECK],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def _bare_pint_registry():
    import pint

    return pint.UnitRegistry()


def test_loading_the_definitions_again_is_quiet(caplog):
    """The file is loaded once per registry: a second loader must not complain.

    pint answers a repeated load with "Redefining ..." *log* records, not Python
    warnings, so both are checked. Done on a scratch registry (and on the shared one
    through :func:`registry`) so the test does not redefine the shared one itself.
    """
    path = importlib.resources.files("ocean_metrics") / "vocab" / "units.txt"
    fresh = _bare_pint_registry()
    with caplog.at_level(logging.WARNING):
        u._load_definitions(fresh)  # the first load is quiet too
    assert "oxygen_ml_per_l" in fresh
    assert not caplog.records

    with warnings.catch_warnings(), caplog.at_level(logging.WARNING):
        warnings.simplefilter("error")
        u._load_definitions(fresh)
        u._load_definitions(u.registry())
    assert not caplog.records

    # The premise: loading the file twice *without* the guard is what gets noisy.
    with caplog.at_level(logging.WARNING), importlib.resources.as_file(path) as real:
        fresh.load_definitions(real)
    assert any("Redefining" in r.getMessage() for r in caplog.records)


def test_a_second_registry_call_after_a_reset_adds_nothing(monkeypatch, caplog):
    """Another package, or a test, clearing the cached registry must not reload it."""
    first = u.registry()
    monkeypatch.setattr(u, "_registry", None)
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING):
        warnings.simplefilter("error")
        assert u.registry() is first
    assert not caplog.records


def test_oxygen_unit_in_the_file_equals_the_python_constant():
    """``vocab/units.txt`` and :data:`O2_MMOL_PER_ML` are the same number, twice."""
    ureg = u.registry()
    got = float(ureg.Quantity(1.0, "oxygen_ml_per_l").to("mmol/m^3").magnitude)
    assert got == pytest.approx(u.O2_MMOL_PER_ML, rel=1e-12)


def test_equivalents_are_moles_of_charge():
    """Alkalinity's ``meq``: 1 eq = 1 mol, defined in the file rather than in code."""
    ureg = u.registry()
    one = ureg.Quantity(1.0, u.normalize("meq/m^3")).to("mmol/m^3")
    assert float(one.magnitude) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "spelling", ["degrees_celsius", "degrees_C", "Celsius", "degC"]
)
def test_celsius_spellings_are_one_unit(spelling):
    assert u.parse(spelling) == u.parse("degC")


# -- the seawater context's density is a parameter ------------------------------------


def test_the_contexts_default_density_is_the_modules():
    """A bare ``context("seawater")`` (tests, other packages) agrees with RHO_SEAWATER.

    The default lives in ``units.txt`` and the constant here; this is what notices one
    being edited without the other.
    """
    ureg = u.registry()
    quantity = ureg.Quantity(1.0, "umol/kg")
    with ureg.context("seawater"):
        bare = float(quantity.to("mmol/m^3").magnitude)
    with ureg.context("seawater", rho=u.RHO_SEAWATER):
        explicit = float(quantity.to("mmol/m^3").magnitude)
    assert bare == explicit == pytest.approx(u.RHO_SEAWATER / 1000.0)


@pytest.mark.parametrize("rho", [1000.0, 1030.0])
def test_a_density_passed_to_the_context_converts_both_ways(rho):
    ureg = u.registry()
    with ureg.context("seawater", rho=rho):
        per_volume = ureg.Quantity(1.0, "umol/kg").to("mmol/m^3")
        per_mass = ureg.Quantity(1.0, "mmol/m^3").to("umol/kg")
    assert float(per_volume.magnitude) == pytest.approx(rho / 1000.0, rel=1e-12)
    assert float(per_mass.magnitude) == pytest.approx(1000.0 / rho, rel=1e-12)


@pytest.mark.parametrize("rho", [1000.0, 1030.0])
def test_convert_units_with_another_density_gives_the_same_numbers_as_before(
    monkeypatch, rho
):
    """``convert_units(rho=)`` gives the factors it always did.

    It used to rebuild the registry around the new constant; it now feeds the context's
    ``rho``. A density once given still governs the later calls that do not repeat it
    (``compatible``/``to_units``).
    """
    monkeypatch.setattr(u, "RHO_SEAWATER", u.RHO_SEAWATER)  # rebound below; undone
    ureg = u.registry()

    out = u.convert_units(_field(1.0, "umol/kg"), rho=rho)
    assert float(out.mean()) == pytest.approx(rho / 1000.0, rel=1e-12)
    assert u.RHO_SEAWATER == rho
    assert u.registry() is ureg and u._registry is ureg  # nothing was rebuilt

    back = u.to_units(_field(1.0, "mmol/m^3"), "umol/kg")
    assert float(back.mean()) == pytest.approx(1000.0 / rho, rel=1e-12)
    assert u.compatible("umol/kg", "mmol/m^3") is True

    # through oxygen's own unit as well: mL/L -> umol/kg composes both definitions
    oxygen = u.to_units(_field(1.0, "mL/L"), "umol/kg")
    assert float(oxygen.mean()) == pytest.approx(u.O2_MMOL_PER_ML * 1000.0 / rho)


def test_unit_conversion_records_a_plain_float_factor():
    """cf-xarray's registry yields 0-d arrays; the recorded factor must not show it."""
    out = u.convert_units(_field(1.0, "umol/kg"))
    assert out.attrs["unit_conversion"] == "umol/kg -> mmol/m^3 (x1.025)"


# -- coordinate ordering ------------------------------------------------------


def _global_grid(lat):
    return xr.DataArray(
        np.ones((len(lat), 361)),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": np.linspace(-180, 180, 361)},
        attrs={"units": "mg/m^3"},
    )


def _gom_curvilinear():
    ny, nx = 20, 24
    lon = np.linspace(-100, -79, nx)[None, :] * np.ones((ny, 1))
    lat = np.linspace(16, 32, ny)[:, None] * np.ones((1, nx))
    return xr.DataArray(
        np.ones((ny, nx)),
        dims=("eta", "xi"),
        coords={"lon": (("eta", "xi"), lon), "lat": (("eta", "xi"), lat)},
        attrs={"units": "mg/m^3"},
    )


@pytest.mark.parametrize("descending", [False, True])
def test_bbox_subset_honours_coordinate_direction(descending):
    """`.sel` with a slice follows the stored order, so a descending axis got nothing.

    Satellite L3 products are stored north-to-south (MODIS runs 89.979 to -89.979),
    so this was the common case: the subset came back empty and the failure surfaced
    much later as an IndexError inside cell-corner derivation.
    """
    from ocean_metrics.align import subset_to_bbox

    lat = np.linspace(90, -90, 181) if descending else np.linspace(-90, 90, 181)
    got = subset_to_bbox(_global_grid(lat), (-100.0, 16.0, -79.0, 32.0))
    assert got.sizes["lat"] == 19


def test_align_works_against_a_descending_latitude_reference():
    """Regression: model-vs-MODIS raised IndexError from an empty corner array."""
    out = _align.align(
        _gom_curvilinear(),
        _global_grid(np.linspace(90, -90, 181)),
        method="conservative_normed",
    )
    assert out["difference"].size > 0


def test_genuinely_disjoint_sources_say_so():
    """Empty overlap is a real condition and should be named, not crash downstream."""
    far_north = _global_grid(np.linspace(90, -90, 181)).sel(lat=slice(80, 70))
    with pytest.raises(ValueError, match="no overlap"):
        _align.align(_gom_curvilinear(), far_north, method="bilinear")


# -- salinity spellings ----------------------------------------------------------------


@pytest.mark.parametrize("spelling", ["ppt", "PPT", "ppth", "psu", "PSU"])
def test_parts_per_thousand_spellings_are_salinity_not_pico_pints(spelling):
    """``ppt`` parses as *pico-pint* in pint — a real unit, dimensionally wrong.

    Silently so: ``compatible("1e-3", "ppt")`` came back ``False``, which made a
    mooring-versus-product salinity comparison refuse to run rather than convert.
    OceanSODA-ETHZ writes ``ppt``; the OOI CTDs write ``1e-3``.
    """
    assert u.parse(spelling).dimensionality == u.parse("1").dimensionality
    assert u.compatible("1e-3", spelling) is True
    assert u.compatible(spelling, "g/kg") is True


# -- QC flags are never the measurement ------------------------------------------------


def _flagged(name: str, standard_name: str = "sea_water_potential_temperature"):
    """Build a dataset whose only variable is a flag *claiming* a data standard_name.

    Not a straw man: this is how the cf-xarray path is reached, since it matches on the
    ``standard_name`` attribute rather than the variable's name, so no anchored name
    pattern closes it. Verified to match without the guard below.
    """
    return xr.Dataset(
        {name: (("time",), np.ones(3), {"standard_name": standard_name})},
        coords={"time": [1, 2, 3]},
    )


@pytest.mark.parametrize(
    "name",
    [
        "sea_water_temperature_qc_agg",
        "sea_water_temperature_qc_tests",
        "temperature_qc",
        "qc_temperature",
        "sea_water_temperature_qartod",
        "sea_water_temperature_flag",
    ],
)
def test_a_qc_flag_never_satisfies_a_request_for_the_measurement(name):
    with pytest.warns(UserWarning, match="QC flag"):
        assert u.find_variable(_flagged(name), "temperature") is None


def test_a_flag_named_after_the_variable_is_no_match_either():
    """The other route in, closed already by the vocabulary's anchored patterns.

    Kept as a test because the two protections are independent: this one works on the
    *name*, the guard above on a claimed ``standard_name`` attribute.
    """
    ds = xr.Dataset(
        {"sea_water_temperature_qc_agg": (("time",), np.ones(3))},
        coords={"time": [1, 2, 3]},
    )
    assert u.find_variable(ds, "temperature") is None


def test_asking_for_a_flag_by_name_still_finds_it():
    """The rule is about *substituting* a flag, not about hiding one."""
    ds = _flagged("sea_water_temperature_qc_agg", "sea_water_temperature_qc_agg")
    found = u.find_variable(ds, "sea_water_temperature_qc_agg")
    assert found is not None and found.name == "sea_water_temperature_qc_agg"


def test_a_name_merely_containing_the_letters_qc_is_not_a_flag():
    """Tokens, not substrings — otherwise a legitimate name is caught too."""
    assert not u.is_qc_name("qcm_index")
    assert not u.is_qc_name("sea_water_qcx")
    assert u.is_qc_name("sea_water_temperature_qc_agg")


def test_the_real_variable_still_wins_when_both_are_present():
    ds = _flagged("sea_water_temperature_qc_agg")
    ds["sea_water_temperature"] = ds["sea_water_temperature_qc_agg"] * 2
    assert u.find_variable(ds, "temperature").name == "sea_water_temperature"
