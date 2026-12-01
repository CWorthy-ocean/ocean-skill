"""Tests for the ``series`` family, in both renderers.

The standing rule for this package is that a plot change lands in the static *and* the
interactive renderer, and that a test asserts the two **agree** rather than that each
runs. So the first test here compares the drawn lines one by one, and the rest pin the
policy (:mod:`ocean_metrics.plot.style`) independently of either backend — the two drifted
apart once before, on a legend that had been fixed in one of them.

Items are built by hand, exactly as ``tests/test_renderers.py`` does, so a renderer is
tested without going through ``compare()``.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ocean_metrics.plot import series as _series
from ocean_metrics.plot import style as _style
from ocean_metrics.plot.registry import render
from ocean_metrics.plot.spec import PlotSpec

TEMPERATURE = "sea_water_temperature"
SALINITY = "sea_water_practical_salinity"


def _item(
    variable: str = TEMPERATURE,
    *,
    test: str = "oceansoda_ethz",
    reference: str = "ooi-papa-ctd",
    units: str = "degC",
    offset: float = 0.6,
    depth: float | None = 8.0,
    depth_band: str | None = None,
    n: int = 36,
) -> dict:
    """One comparison item, shaped exactly as ``Comparison.as_item()`` builds it.

    ``depth_band`` mirrors ``as_item()``'s own ``item["depth_band"]`` -- a band's
    range label ("0-5 m"), set instead of (not alongside) ``depth``: a real band
    request has no realized single depth for ``depth``/``actual_depth`` to carry
    (see ``ocean_metrics.plot.series._depth_channel``), and a pooled ``.average()``
    of several stations' bands drops ``actual_depth`` entirely, which is exactly
    what a bare aligned pair with neither set reproduces here.
    """
    time = pd.date_range("2015-01-01", periods=n, freq="MS")
    values = 8.0 + 4.0 * np.sin(np.arange(n) / 1.9)
    reference_da = xr.DataArray(
        values, coords={"time": time}, dims="time", attrs={"units": units}
    ).assign_coords(lon=-144.245, lat=49.978)
    if depth is not None and depth_band is None:
        reference_da = reference_da.assign_coords(depth=depth)
    aligned = xr.Dataset(
        {
            "reference": reference_da,
            "test": reference_da + offset,
            "difference": reference_da * 0 + offset,
        }
    )
    aligned["reference"].attrs["units"] = units
    return {
        "aligned": aligned,
        "metrics": {
            "bias": offset,
            "rmse": abs(offset) + 0.1,
            "corr": 0.97,
            "n": n,
            "std_test": 2.8,
            "std_reference": 2.8,
            "crmsd": 0.1,
            "sigma_ratio": 1.0,
            "variable": variable,
        },
        "units": units,
        "standard_name": variable,
        "label": None,
        "labels": (test, reference),
        "depth_band": depth_band,
    }


def _single_item(
    *,
    source: str = "run_new",
    variable: str = TEMPERATURE,
    units: str = "degC",
    depth: float | None = None,
    lon: float = -144.245,
    lat: float = 49.978,
    lon_name: str = "lon",
    lat_name: str = "lat",
    n: int = 12,
) -> dict:
    """One single-source series item, shaped as ``Field._series_items`` builds it.

    No reference, no residual, no metrics -- one lone value, at a place, over time.
    """
    time = pd.date_range("2015-01-01", periods=n, freq="MS")
    values = 8.0 + 4.0 * np.sin(np.arange(n) / 1.9)
    da = xr.DataArray(
        values, coords={"time": time}, dims="time", attrs={"units": units}
    ).assign_coords(**{lon_name: lon, lat_name: lat})
    aligned = xr.Dataset({"value": da})
    if depth is not None:
        aligned.attrs["actual_depth"] = depth
    return {
        "aligned": aligned,
        "metrics": None,
        "units": units,
        "standard_name": variable,
        "label": source,
        "labels": (source,),
    }


def _spec(items, **options) -> PlotSpec:
    return PlotSpec(
        family="series",
        items=items if isinstance(items, list) else [items],
        options=options,
    )


def _matplotlib_lines(fig):
    """``[(label, colour, linestyle, marker), ...]`` in drawing order."""
    out = []
    for ax in fig.axes:
        for line in ax.get_lines():
            label = line.get_label()
            if label.startswith("_"):  # the residual strip's zero line
                continue
            out.append(
                (label, line.get_color(), line.get_linestyle(), line.get_marker())
            )
    return out


def _holoviews_lines(obj):
    """Return the same tuples from the interactive object, dashes translated back."""
    import holoviews as hv

    inverse = {v: k for k, v in _style.BOKEH_DASHES.items()}
    out = []
    for curve in obj.traverse(lambda x: x, [hv.Curve]):
        kwargs = curve.opts.get("style").kwargs
        if not curve.label:
            continue
        out.append(
            (
                curve.label,
                kwargs.get("color"),
                inverse.get(kwargs.get("line_dash"), kwargs.get("line_dash")),
                None,
            )
        )
    return out


def _holoviews_titles(obj):
    import holoviews as hv

    return [
        element.opts.get("plot").kwargs.get("title")
        for element in obj.traverse(lambda x: x, [hv.Overlay])
        if element.opts.get("plot").kwargs.get("title")
    ]


def _matplotlib_titles(fig):
    return [ax.get_title() for ax in fig.axes if ax.get_title()]


# -- the standing rule -----------------------------------------------------------------


def test_both_renderers_draw_the_same_lines_in_the_same_order():
    """The one test the whole two-module split exists to make possible."""
    items = [_item(), _item(SALINITY, units="1e-3", offset=-0.2)]
    static = _matplotlib_lines(render(_spec(items), renderer="matplotlib"))
    interactive = _holoviews_lines(render(_spec(items), renderer="holoviews"))
    assert [(a, b, c) for a, b, c, _ in static] == [
        (a, b, c) for a, b, c, _ in interactive
    ]


def test_panel_titles_agree_and_carry_identity_only():
    """The title says what the panel is; the numbers live in their own box."""
    items = [_item(), _item(SALINITY, units="1e-3")]
    static = _matplotlib_titles(
        render(_spec(items, secondary_y=False), renderer="matplotlib")
    )
    interactive = _holoviews_titles(
        render(_spec(items, secondary_y=False), renderer="holoviews")
    )
    assert static == interactive
    assert static and all("bias" not in t and "rmse" not in t for t in static)


def test_titles_overrides_one_panel_and_keeps_the_other_auto():
    """``titles=`` is per-panel, and ``None`` keeps that panel's own title."""
    items = [_item(), _item(SALINITY, units="1e-3")]
    auto = _matplotlib_titles(
        render(_spec(items, secondary_y=False), renderer="matplotlib")
    )
    override = [None, "My Salinity Panel"]
    static = _matplotlib_titles(
        render(_spec(items, secondary_y=False, titles=override), renderer="matplotlib")
    )
    interactive = _holoviews_titles(
        render(_spec(items, secondary_y=False, titles=override), renderer="holoviews")
    )
    assert static == interactive == [auto[0], "My Salinity Panel"]


def test_titles_wrong_length_lists_the_current_titles_to_copy():
    items = [_item(), _item(SALINITY, units="1e-3")]
    with pytest.raises(ValueError, match="needs one entry per panel"):
        render(
            _spec(items, secondary_y=False, titles=["only one"]), renderer="matplotlib"
        )


def test_axis_labels_carry_the_units_identically():
    """``hv.Dimension(unit=..)`` prints ``(degC)``; matplotlib prints ``[degC]``."""
    import holoviews as hv

    fig = render(_spec([_item()]), renderer="matplotlib")
    obj = render(_spec([_item()]), renderer="holoviews")
    curve = obj.traverse(lambda x: x, [hv.Curve])[0]
    assert fig.axes[0].get_ylabel() == curve.vdims[0].label == "temperature [°C]"


# -- the role -> style policy ----------------------------------------------------------


def test_the_reference_is_solid_and_the_test_is_dashed():
    assert _style.linestyle_for("reference") == "-"
    assert _style.linestyle_for("test") == "--"
    lines = _matplotlib_lines(render(_spec([_item()]), renderer="matplotlib"))
    styles = {label: dash for label, _, dash, _ in lines}
    assert styles["ooi-papa-ctd"] == "-"
    assert styles["oceansoda_ethz"] == "--"


def test_model_versus_model_is_symmetric():
    """Role decides, not the source name — so swapping the roles swaps the dashes."""
    forward = _matplotlib_lines(
        render(_spec([_item(test="runB", reference="runA")]), renderer="matplotlib")
    )
    reverse = _matplotlib_lines(
        render(_spec([_item(test="runA", reference="runB")]), renderer="matplotlib")
    )
    assert dict((label, dash) for label, _, dash, _ in forward) == {
        "runA": "-",
        "runB": "--",
    }
    assert dict((label, dash) for label, _, dash, _ in reverse) == {
        "runA": "--",
        "runB": "-",
    }


def test_a_pair_of_one_variable_shares_one_colour():
    lines = _matplotlib_lines(render(_spec([_item()]), renderer="matplotlib"))
    assert len({colour for _, colour, _, _ in lines}) == 1


def test_two_variables_get_two_colours_and_keep_their_dashes():
    items = [_item(), _item(SALINITY, units="1e-3")]
    lines = _matplotlib_lines(render(_spec(items), renderer="matplotlib"))
    assert len({colour for _, colour, _, _ in lines}) == 2
    assert sorted(dash for _, _, dash, _ in lines) == ["-", "-", "--", "--"]


def test_a_second_source_takes_the_next_dash_not_the_next_colour():
    items = [_item(test="modelA"), _item(test="modelB")]
    lines = _matplotlib_lines(render(_spec(items), renderer="matplotlib"))
    dashes = {label: dash for label, _, dash, _ in lines}
    assert dashes["ooi-papa-ctd"] == "-"
    assert {dashes["modelA"], dashes["modelB"]} == {"--", ":"}


def test_encode_can_move_a_channel_but_not_the_role():
    specs = [
        _style.LineSpec(role="reference", source="obs", variable="a", depth=1.0),
        _style.LineSpec(role="test", source="model", variable="a", depth=1.0),
    ]
    resolved = _style.resolve(specs, encode={"linestyle": None})
    assert [line.linestyle for line in resolved] == ["-", "--"]
    with pytest.raises(ValueError, match="not a channel"):
        _style.resolve(specs, encode={"dash": "source"})


def test_the_colour_cycle_is_tab20_darks_then_lights():
    """20 colours, not 10, so a Taylor/Target diagram with >10 series stops repeating.

    ``summary._group_styles`` and the interactive Target both index this same cycle by
    level, so a series panel's colours stay identical to a Taylor diagram's for one
    comparison. The first 10 must stay exactly tab10 so existing plots with <=10 series
    are unaffected; matplotlib is now a core dependency (pyproject.toml), so the cycle is
    derived from the colormap rather than hand-transcribed.
    """
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    assert len(_style.COLOR_CYCLE) == 20
    assert len(set(_style.COLOR_CYCLE)) == 20
    assert _style.COLOR_CYCLE[:10] == tuple(
        to_hex(colormaps["tab10"](i)) for i in range(10)
    )
    assert _style.COLOR_CYCLE == tuple(
        to_hex(colormaps["tab20"](i)) for i in (*range(0, 20, 2), *range(1, 20, 2))
    )


def test_markers_are_subsampled_the_same_way_for_both_renderers():
    """Bokeh has no ``markevery``, so the indices are shared, not reinvented."""
    assert _style.markevery_indices(4) == [0, 1, 2, 3]
    assert len(_style.markevery_indices(3000)) <= 21
    assert _style.markevery_indices(3000)[:2] == [0, 150]


def test_a_varying_depth_earns_markers_and_a_constant_one_does_not():
    same = _style.resolve(
        [
            _style.LineSpec(role="reference", source="obs", variable="a", depth=8.0),
            _style.LineSpec(role="test", source="model", variable="a", depth=8.0),
        ]
    )
    assert [line.marker for line in same] == [None, None]
    varied = _style.resolve(
        [
            _style.LineSpec(role="reference", source="obs", variable="a", depth=8.0),
            _style.LineSpec(role="reference", source="obs", variable="a", depth=30.0),
        ]
    )
    assert all(line.marker is not None for line in varied)


def test_legend_entries_spell_levels_through_pretty_level():
    items = [_item(), _item(SALINITY, units="1e-3")]
    labels = {
        label
        for label, _, _, _ in _matplotlib_lines(
            render(_spec(items), renderer="matplotlib")
        )
    }
    assert any(label.endswith("temperature") for label in labels)
    assert not any("sea_water_temperature" in label for label in labels)


# -- depth bands -------------------------------------------------------------------------


def _band_item(band: str, *, offset: float = 0.6) -> dict:
    """A band item as ``.average()`` pooling leaves it: no realized ``actual_depth``."""
    return _item(depth=None, depth_band=band, offset=offset)


def test_a_band_has_no_realized_depth_to_fall_back_on():
    """The exact gap this closes: ``_depth_of`` alone would lose every band's identity
    (a pooled ``.average()`` drops ``actual_depth``, and a band never had one for two
    of three bands to begin with) -- ``_depth_channel`` reads the range instead.
    """
    item = _band_item("0-5 m")
    assert _series._depth_of(item["aligned"]) is None
    assert _series._depth_channel(item) == "0-5 m"


def test_a_scalar_depth_keeps_its_realized_numeric_channel():
    """The fix is band-only -- a plain level still reports its realized number, not
    a label, since the two can genuinely differ (nearest standard level vs. asked-for
    depth).
    """
    item = _item(depth=48.0)
    assert item.get("depth_band") is None
    assert _series._depth_channel(item) == 48.0


def test_depth_group_key_reads_the_band_range():
    items = [_band_item("0-5 m"), _band_item("10-15 m")]
    assert [_series._group_key(item, "depth", i) for i, item in enumerate(items)] == [
        "0-5 m",
        "10-15 m",
    ]


def test_three_depth_bands_share_colour_within_a_band_and_differ_across_bands():
    """Mirrors ``compare(depths=[...bands]).average(by=["variable", "depth"]).plot(
    encode={"color": "depth"})``: three bands, each pooled across stations, none
    carrying a realized ``actual_depth`` any more.
    """
    bands = ["0-5 m", "10-15 m", "30-40 m"]
    items = [_band_item(b, offset=0.3 * (i + 1)) for i, b in enumerate(bands)]
    lines = _matplotlib_lines(
        render(_spec(items, encode={"color": "depth"}), renderer="matplotlib")
    )
    labels = {label for label, _, _, _ in lines}
    assert all(any(band in label for label in labels) for band in bands)
    colours_by_band = {}
    for band in bands:
        band_colours = {colour for label, colour, _, _ in lines if band in label}
        assert len(band_colours) == 1  # reference and test share one colour
        colours_by_band[band] = next(iter(band_colours))
    assert len(set(colours_by_band.values())) == 3  # three bands, three colours


# -- composition -----------------------------------------------------------------------


def test_two_variables_go_to_a_secondary_axis_by_default():
    items = [_item(), _item(SALINITY, units="1e-3")]
    fig = render(_spec(items), renderer="matplotlib")
    assert len(fig.axes) == 2  # one panel plus its twin
    assert len(_matplotlib_titles(fig)) == 1

    obj = render(_spec(items), renderer="holoviews")
    assert len(_holoviews_titles(obj)) == 1


def test_secondary_y_false_stacks_them_instead():
    items = [_item(), _item(SALINITY, units="1e-3")]
    fig = render(_spec(items, secondary_y=False), renderer="matplotlib")
    assert len(_matplotlib_titles(fig)) == 2


# -- axis label colour ------------------------------------------------------------------


def test_a_twin_panel_records_its_axis_label_colours():
    """Each label's colour is read off its own axis's lines, not the other's."""
    items = [_item(), _item(SALINITY, units="1e-3")]
    layout = _series.compose(items)
    panel = layout.panels[0]
    assert panel.ylabel_color == panel.lines[0].color
    assert panel.secondary_ylabel_color == panel.secondary[0].color
    assert panel.ylabel_color != panel.secondary_ylabel_color


def test_an_axis_carrying_two_colours_leaves_its_label_uncoloured():
    items = [_item(), _item(SALINITY, units="1e-3")]
    layout = _series.compose(items, encode={"color": "source"})
    assert layout.panels[0].ylabel_color is None
    assert layout.panels[0].secondary_ylabel_color is None


def test_a_lone_panel_keeps_its_label_uncoloured():
    """No twin axis means no ambiguity to resolve -- the label stays default."""
    layout = _series.compose([_item()])
    assert layout.panels[0].ylabel_color is None


def test_twin_axis_label_colours_match_their_lines_in_both_renderers():
    import holoviews as hv

    items = [_item(), _item(SALINITY, units="1e-3", offset=-0.2)]
    fig = render(_spec(items), renderer="matplotlib")
    primary, twin = fig.axes  # per test_two_variables_go_to_a_secondary_axis_by_default
    static = {
        primary.get_ylabel(): primary.yaxis.label.get_color(),
        twin.get_ylabel(): twin.yaxis.label.get_color(),
    }

    obj = render(_spec(items), renderer="holoviews")
    overlay = obj.traverse(lambda x: x, [hv.Overlay])[0]
    bokeh_fig = hv.render(overlay, backend="bokeh")  # runs the finalize hook
    # The metrics box is an hv.Text with its own default "y" dimension, which under
    # multi_y earns bokeh a third, unrelated axis (pre-existing, nothing to do with
    # colour) -- restrict the comparison to the two real data axes.
    interactive = {
        axis.axis_label: axis.axis_label_text_color
        for axis in bokeh_fig.yaxis
        if axis.axis_label in static
    }

    assert static == interactive
    assert set(static.values()) == {_style.COLOR_CYCLE[0], _style.COLOR_CYCLE[1]}

    # the tick numbers take the same colour as their label, in both renderers
    assert primary.yaxis.get_ticklabels()[0].get_color() == static[primary.get_ylabel()]
    assert twin.yaxis.get_ticklabels()[0].get_color() == static[twin.get_ylabel()]
    for axis in bokeh_fig.yaxis:
        if axis.axis_label in interactive:
            assert axis.major_label_text_color == interactive[axis.axis_label]


def test_a_single_axis_label_is_not_coloured():
    import holoviews as hv

    fig = render(_spec([_item()]), renderer="matplotlib")
    assert fig.axes[0].yaxis.label.get_color() not in _style.COLOR_CYCLE

    obj = render(_spec([_item()]), renderer="holoviews")
    overlay = obj.traverse(lambda x: x, [hv.Overlay])[0]
    bokeh_fig = hv.render(overlay, backend="bokeh")
    assert all(
        axis.axis_label_text_color not in _style.COLOR_CYCLE for axis in bokeh_fig.yaxis
    )


def test_three_variables_become_three_rows():
    items = [
        _item(),
        _item(SALINITY, units="1e-3"),
        _item("mass_concentration_of_chlorophyll_in_sea_water", units="mg m-3"),
    ]
    fig = render(_spec(items), renderer="matplotlib")
    assert len(_matplotlib_titles(fig)) == 3
    assert len(_holoviews_titles(render(_spec(items), renderer="holoviews"))) == 3


def test_faceting_on_an_unknown_field_says_what_is_allowed():
    with pytest.raises(ValueError, match="expected one of variable"):
        render(_spec([_item()], rows="platform"), renderer="matplotlib")


# -- a genuine 2-D rows=x cols= grid: variable x source ---------------------------------


def test_rows_variable_cols_source_builds_the_full_grid_in_both_renderers():
    items = [
        _item(TEMPERATURE, test="modelA"),
        _item(TEMPERATURE, test="modelB"),
        _item(SALINITY, units="1e-3", test="modelA"),
        _item(SALINITY, units="1e-3", test="modelB"),
    ]
    static = render(_spec(items, rows="variable", cols="source"), renderer="matplotlib")
    interactive = render(
        _spec(items, rows="variable", cols="source"), renderer="holoviews"
    )
    assert len(static.axes) == 4
    assert all(ax.get_visible() for ax in static.axes)
    titles = _matplotlib_titles(static)
    assert titles == _holoviews_titles(interactive)
    # Row-major: cell (r, c) at index r*ncols + c holds variable r, source c.
    ncols = 2
    for r, variable in enumerate((TEMPERATURE, SALINITY)):
        for c in range(ncols):
            title = titles[r * ncols + c]
            assert ("temperature" if variable == TEMPERATURE else "salinity") in title


def test_two_facet_ncols_is_refused():
    with pytest.raises(ValueError, match="already fix the grid's shape"):
        render(
            _spec([_item()], rows="variable", cols="source", ncols=2),
            renderer="matplotlib",
        )


def test_a_ragged_series_grid_renders_a_hidden_blank():
    """A source missing one of the variables another one has draws a hidden
    blank panel in that cell, rather than shifting every later cell out of
    place.
    """
    items = [
        _item(TEMPERATURE, test="modelA"),
        _item(TEMPERATURE, test="modelB"),
        _item(SALINITY, units="1e-3", test="modelA"),
        # no modelB salinity
    ]
    static = render(_spec(items, rows="variable", cols="source"), renderer="matplotlib")
    interactive = render(
        _spec(items, rows="variable", cols="source"), renderer="holoviews"
    )
    assert len(static.axes) == 4  # the full grid shape, blank cell included
    ncols = 2
    blank_index = 1 * ncols + 1  # row=salinity (index 1), col=modelB (index 1)
    for i, ax in enumerate(static.axes):
        assert ax.get_visible() == (i != blank_index)
    import holoviews as hv

    hv_elements = list(interactive)
    assert isinstance(hv_elements[blank_index], hv.Empty)


def test_two_facet_variable_axis_drops_variable_from_legend_entries():
    items = [
        _item(TEMPERATURE, test="modelA"),
        _item(TEMPERATURE, test="modelB"),
        _item(SALINITY, units="1e-3", test="modelA"),
        _item(SALINITY, units="1e-3", test="modelB"),
    ]
    static = render(_spec(items, rows="variable", cols="source"), renderer="matplotlib")
    interactive = render(
        _spec(items, rows="variable", cols="source"), renderer="holoviews"
    )
    static_labels = {label for label, *_ in _matplotlib_lines(static)}
    interactive_labels = {label for label, *_ in _holoviews_lines(interactive)}
    assert static_labels == interactive_labels
    for label in static_labels:
        assert "temperature" not in label.lower()
        assert "salinity" not in label.lower()


def test_residual_with_two_facets_is_refused():
    with pytest.raises(ValueError, match="only lays out in a single column"):
        render(
            _spec(
                [_item(TEMPERATURE, test="modelA"), _item(SALINITY, units="1e-3")],
                rows="variable",
                cols="source",
                residual=True,
            ),
            renderer="matplotlib",
        )


def test_a_blank_bottom_cell_still_dates_the_panel_above():
    """A blank cell in the bottom row must not leave the panel above it with
    sharex=True's inner tick labels hidden -- the same "is there a panel
    below me?" rule field_facet and profile already apply, extended to an
    interior blank.
    """
    items = [
        _item(TEMPERATURE, test="modelA"),
        _item(TEMPERATURE, test="modelB"),
        _item(SALINITY, units="1e-3", test="modelA"),
        # no modelB salinity -- the bottom-right cell is blank
    ]
    static = render(_spec(items, rows="variable", cols="source"), renderer="matplotlib")
    ncols = 2
    above_blank_index = 0 * ncols + 1  # row=temperature, col=modelB
    ax = static.axes[above_blank_index]
    assert ax.get_xlabel() or any(
        label.get_visible() for label in ax.get_xticklabels()
    )


# -- the statistics box ----------------------------------------------------------------


def test_the_metrics_appear_off_the_title_in_both_renderers():
    import holoviews as hv

    fig = render(_spec([_item()]), renderer="matplotlib")
    static = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert any("bias=" in t for t in static)

    obj = render(_spec([_item()]), renderer="holoviews")
    interactive = [t.text for t in obj.traverse(lambda x: x, [hv.Text])]
    assert any("bias=" in t for t in interactive)


def test_the_box_and_the_legend_never_take_the_same_corner():
    """``loc="best"`` knows about the data and nothing about the box; it collided."""
    layout = _series.compose([_item()], metric_keys=("bias",))
    panel = layout.panels[0]
    assert panel.metrics_corner != panel.legend_corner


def test_the_emptiest_corner_is_chosen_from_the_data():
    """A rising line leaves the upper left and lower right empty."""
    rising = _item()
    rising["aligned"]["reference"].values[:] = np.linspace(0, 10, 36)
    rising["aligned"]["test"].values[:] = np.linspace(0, 10, 36)
    corner = _series.compose([rising], metric_keys=("bias",)).panels[0].metrics_corner
    assert corner in ("upper left", "lower right")


def test_a_total_tie_breaks_toward_the_corner_with_the_most_real_room():
    """All four corners are technically ``empty`` by the coarse count.

    But one sits right next to a point. The old fixed order (``upper left``
    always wins a tie) would put the box exactly where that point is closest;
    clearance correctly prefers whichever corner has the most real room instead.
    """
    x = np.array([0.3, 0.5])
    y = np.array([0.95, 0.5])
    ranked = _series._rank_corners(x, y)
    assert ranked[0] == "lower left"
    assert ranked[-1] == "upper left"  # nearest point of any corner, so the worst pick


def test_spread_does_not_move_the_box_series_draws_no_band_for_it():
    """A series ``LineSpec`` can carry a ``spread`` envelope, same as profile's.

    (See ``test_series_specs_carry_spread_and_season_fields_but_draw_unchanged``.)
    Nothing is drawn for it yet, though, so unlike profile the box must not
    move to dodge something the reader never sees.
    """
    item = _item()
    item["aligned"]["reference_spread"] = item["aligned"]["reference"] * 0 + 5.0
    item["aligned"]["test_spread"] = item["aligned"]["test"] * 0 + 5.0
    with_spread = _series.compose([item], metric_keys=("bias",)).panels[0]
    without = _series.compose([_item()], metric_keys=("bias",)).panels[0]
    assert with_spread.metrics_corner == without.metrics_corner


def test_too_many_comparisons_in_one_panel_drop_the_box_with_a_warning():
    items = [_item(test=f"model{i}") for i in range(4)]
    with pytest.warns(UserWarning, match="metrics CSV"):
        layout = _series.compose(items, metric_keys=("bias",))
    assert layout.panels[0].metrics_text == ""


def test_no_sample_counts_are_drawn_on_the_figure():
    """Data caveats are warnings, never annotations — the standing rule."""
    fig = render(_spec([_item()]), renderer="matplotlib")
    drawn = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert not [t for t in drawn if "n=" in t]


# -- metrics-box prefix: name what varies, and metrics_labels= override -----------------


def test_the_box_prefixes_by_depth_when_only_depth_varies():
    """The exact case this feature closes: three depth bands sharing one panel (one
    variable, no facet) used to prefix every row with the one shared variable, which
    said nothing the panel title didn't already -- the depth band is what actually
    tells the rows apart, so that is what the prefix should say instead.
    """
    bands = ["0-5 m", "10-15 m", "30-40 m"]
    items = [_band_item(b, offset=0.3 * (i + 1)) for i, b in enumerate(bands)]
    layout = _series.compose(items, metric_keys=("bias",))
    lines = layout.panels[0].metrics_text.split("\n")
    assert len(lines) == 3
    assert [line.split(":")[0] for line in lines] == bands
    assert "temperature" not in layout.panels[0].metrics_text


def test_the_box_still_prefixes_by_variable_when_only_variable_varies():
    """Regression guard: today's behaviour is unchanged when variable is what
    actually distinguishes the rows (the common case -- two variables sharing one
    twin-axis panel, say).
    """
    items = [_item(), _item(SALINITY, units="1e-3")]
    layout = _series.compose(items, metric_keys=("bias",))
    lines = layout.panels[0].metrics_text.split("\n")
    assert len(lines) == 2
    assert {line.split(":")[0] for line in lines} == {"temperature", "salinity"}


def test_the_box_joins_variable_and_depth_when_both_vary():
    items = [
        _band_item("0-5 m"),
        _item(SALINITY, units="1e-3", depth=None, depth_band="10-15 m", offset=-0.2),
    ]
    layout = _series.compose(items, metric_keys=("bias",))
    lines = layout.panels[0].metrics_text.split("\n")
    assert len(lines) == 2
    assert {line.split(":")[0] for line in lines} == {
        "temperature · 0-5 m",
        "salinity · 10-15 m",
    }


def test_a_single_comparisons_box_still_draws_no_prefix():
    """Nothing to distinguish with only one row -- unchanged from before this
    feature (``prefix=len(group) > 1`` still gates it off).
    """
    layout = _series.compose([_item()], metric_keys=("bias",))
    box = layout.panels[0].metrics_text
    assert box.count("\n") == 0
    assert ":" not in box or "bias" in box.split(":")[0]


def test_metrics_labels_overrides_the_prefix_in_both_renderers():
    bands = ["0-5 m", "10-15 m", "30-40 m"]
    items = [_band_item(b, offset=0.3 * (i + 1)) for i, b in enumerate(bands)]
    custom = ["shallow", "mid-depth", "deep"]

    static = render(
        _spec(items, metric_keys=("bias",), metrics_labels=custom),
        renderer="matplotlib",
    )
    static_text = " ".join(t.get_text() for ax in static.axes for t in ax.texts)
    assert all(label in static_text for label in custom)

    import holoviews as hv

    interactive = render(
        _spec(items, metric_keys=("bias",), metrics_labels=custom),
        renderer="holoviews",
    )
    interactive_text = " ".join(
        t.text for t in interactive.traverse(lambda x: x, [hv.Text])
    )
    assert all(label in interactive_text for label in custom)


def test_metrics_labels_wrong_length_lists_the_current_labels_to_copy():
    bands = ["0-5 m", "10-15 m", "30-40 m"]
    items = [_band_item(b, offset=0.3 * (i + 1)) for i, b in enumerate(bands)]
    with pytest.raises(
        ValueError, match="needs one label per metrics-box row"
    ) as exc:
        render(
            _spec(items, metric_keys=("bias",), metrics_labels=["only one"]),
            renderer="matplotlib",
        )
    for band in bands:
        assert repr(band) in str(exc.value)


def test_metrics_labels_none_is_the_default_and_changes_nothing():
    items = [_item(), _item(SALINITY, units="1e-3")]
    with_none = _series.compose(items, metric_keys=("bias",)).panels[0].metrics_text
    explicit_none = (
        _series.compose(items, metric_keys=("bias",), metrics_labels=None)
        .panels[0]
        .metrics_text
    )
    assert with_none == explicit_none


# -- legend placement and custom labels --------------------------------------------


def test_faceting_on_variable_drops_it_from_the_legend_and_shares_it():
    """The one thing that made a real figure never qualify for the combined key."""
    items = [_item(), _item(SALINITY, units="1e-3")]
    layout = _series.compose(items, rows="variable")
    labels = {line.label for panel in layout.panels for line in panel.lines}
    assert not any("temperature" in label or "salinity" in label for label in labels)
    assert layout.shared_legend
    fig = render(_spec(items, rows="variable"), renderer="matplotlib")
    assert len(fig.legends) == 1
    assert all(ax.get_legend() is None for ax in fig.axes)


def test_faceting_on_something_else_leaves_the_legend_alone():
    """Only ``variable`` is named anywhere else (the panel title) -- nothing else is."""
    items = [_item(test="modelA", depth=3.0), _item(test="modelB", depth=3.0)]
    unfaceted = {
        line.label
        for panel in _series.compose(items).panels
        for line in panel.lines
    }
    faceted = {
        line.label
        for panel in _series.compose(items, rows="source").panels
        for line in panel.lines
    }
    assert faceted == unfaceted  # nothing dropped, unlike the "variable" facet


def test_line_labels_overrides_the_text_in_both_renderers():
    items = [_item(depth=3.0), _item(depth=12.5)]
    layout = _series.compose(items, rows="variable")
    current = [line.label for panel in layout.panels for line in panel.lines]
    custom = [f"custom {i}" for i in range(len(current))]

    static = _matplotlib_lines(
        render(_spec(items, rows="variable", line_labels=custom), renderer="matplotlib")
    )
    interactive = _holoviews_lines(
        render(_spec(items, rows="variable", line_labels=custom), renderer="holoviews")
    )
    assert {label for label, *_ in static} == set(custom)
    assert {label for label, *_ in interactive} == set(custom)


def test_line_labels_wrong_length_lists_the_current_labels_to_copy():
    items = [_item(depth=3.0), _item(depth=12.5)]
    with pytest.raises(ValueError, match="needs one label per legend entry") as exc:
        render(
            _spec(items, rows="variable", line_labels=["only one"]),
            renderer="matplotlib",
        )
    # Every current auto label is quoted in the message, ready to copy and edit.
    layout = _series.compose(items, rows="variable")
    for panel in layout.panels:
        for line in panel.lines:
            assert repr(line.label) in str(exc.value)


def test_legend_below_combines_even_when_the_panels_disagree():
    items = [_item(test="modelA"), _item(test="modelB")]
    fig = render(_spec(items, rows="source", legend="below"), renderer="matplotlib")
    assert len(fig.legends) == 1
    assert all(ax.get_legend() is None for ax in fig.axes)


def test_legend_right_combines_outside_the_axes():
    items = [_item(test="modelA"), _item(test="modelB")]
    fig = render(_spec(items, rows="source", legend="right"), renderer="matplotlib")
    assert len(fig.legends) == 1
    assert fig.legends[0].get_bbox_to_anchor()._bbox.x0 == pytest.approx(1.0)
    assert all(ax.get_legend() is None for ax in fig.axes)


def test_legend_off_draws_nothing():
    items = [_item(), _item(SALINITY, units="1e-3")]
    fig = render(_spec(items, rows="variable", legend=False), renderer="matplotlib")
    assert not fig.legends
    assert all(ax.get_legend() is None for ax in fig.axes)


def test_legend_corner_forces_every_panel_even_when_labels_are_shared():
    """A forced corner must not fall into "auto"'s own combine-when-shared rule."""
    items = [_item(), _item(SALINITY, units="1e-3")]
    fig = render(
        _spec(items, rows="variable", legend="upper right"), renderer="matplotlib"
    )
    assert not fig.legends
    assert all(ax.get_legend() is not None for ax in fig.axes)
    assert all(ax.get_legend()._get_loc() == 1 for ax in fig.axes)  # 1 = "upper right"


def test_an_unknown_legend_placement_names_the_valid_ones():
    with pytest.raises(ValueError, match="'below', 'right', or a corner"):
        render(_spec([_item()], legend="sideways"), renderer="matplotlib")


def test_legend_below_and_right_still_move_bokehs_key_outside_the_frame():
    """Bokeh's per-panel divergence: pushed to the edge, not truly combined."""
    import holoviews as hv
    from bokeh.models import Legend

    for side in ("below", "right"):
        obj = render(_spec([_item()], legend=side), renderer="holoviews")
        overlay = obj.traverse(lambda x: x, [hv.Overlay])[0]
        bokeh_fig = hv.render(overlay, backend="bokeh")
        assert any(isinstance(r, Legend) for r in getattr(bokeh_fig, side))


# -- a single source, no comparison ------------------------------------------------


def test_a_single_source_item_draws_one_solid_line_in_both_renderers():
    item = _single_item()
    static = _matplotlib_lines(render(_spec([item]), renderer="matplotlib"))
    interactive = _holoviews_lines(render(_spec([item]), renderer="holoviews"))
    assert [(a, b, c) for a, b, c, _ in static] == [
        (a, b, c) for a, b, c, _ in interactive
    ]
    (label, _, dash, _), = static
    assert label == "run_new"
    assert dash == "-"


def test_linestyle_for_the_value_role_is_solid():
    assert _style.linestyle_for("value") == "-"


def test_a_single_source_item_has_no_statistics_box_in_either_renderer():
    import holoviews as hv

    fig = render(_spec([_single_item()]), renderer="matplotlib")
    static = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert not static

    obj = render(_spec([_single_item()]), renderer="holoviews")
    assert not obj.traverse(lambda x: x, [hv.Text])


def test_residual_is_refused_for_a_single_source_item_in_both_renderers():
    """There is no reference to difference against — the same refusal either way."""
    with pytest.raises(ValueError, match="needs a reference"):
        render(_spec([_single_item()], residual=True), renderer="matplotlib")
    with pytest.raises(ValueError, match="needs a reference"):
        render(_spec([_single_item()], residual=True), renderer="holoviews")


def test_faceting_a_single_source_item_by_reference_is_refused():
    items = [_single_item(), _single_item(source="run_other")]
    with pytest.raises(ValueError, match="no reference side"):
        render(_spec(items, rows="reference"), renderer="matplotlib")


def test_panel_title_reads_a_curvilinear_scalar_position():
    """A ROMS point (scalar lon_rho/lat_rho, not lon/lat) still titles its place."""
    item = _single_item(lon_name="lon_rho", lat_name="lat_rho")
    static = _matplotlib_titles(render(_spec([item]), renderer="matplotlib"))
    interactive = _holoviews_titles(render(_spec([item]), renderer="holoviews"))
    assert static == interactive
    assert any("144.2°W" in t and "50.0°N" in t for t in static)


def test_a_box_mean_comparison_reads_mean_over_the_region_not_a_place():
    """A box-mean lands on the box midpoint -- the same scalar-coord machinery a
    station's point sample uses (see ocean_metrics.operators._horizontal_mean) -- but
    the title must say what it actually is, not claim a station that isn't there.
    """
    from ocean_metrics.comparison import _region_label

    item = _item()
    region = [-149.0, 47.0, -142.0, 53.0]
    for name in ("reference", "test", "difference"):
        item["aligned"][name].attrs["region"] = region
    static = _matplotlib_titles(render(_spec([item]), renderer="matplotlib"))
    interactive = _holoviews_titles(render(_spec([item]), renderer="holoviews"))
    assert static == interactive
    expected = f"mean over {_region_label(region)}"
    assert any(expected in t for t in static)
    assert not any("°N " in t and "mean over" not in t for t in static)


def test_a_box_mean_single_source_item_reads_mean_over_the_region_too():
    from ocean_metrics.comparison import _region_label

    item = _single_item()
    region = [-149.0, 47.0, -142.0, 53.0]
    item["aligned"]["value"].attrs["region"] = region
    static = _matplotlib_titles(render(_spec([item]), renderer="matplotlib"))
    interactive = _holoviews_titles(render(_spec([item]), renderer="holoviews"))
    assert static == interactive
    expected = f"mean over {_region_label(region)}"
    assert any(expected in t for t in static)


def test_a_list_region_attr_formats_too():
    """A zarr round trip turns the tuple region attr into a list -- must still format."""
    from ocean_metrics.comparison import _region_label

    item = _item()
    region = [-149.0, 47.0, -142.0, 53.0]  # list, as a lane cache round-trip gives it
    item["aligned"]["reference"].attrs["region"] = region
    static = _matplotlib_titles(render(_spec([item]), renderer="matplotlib"))
    assert any(f"mean over {_region_label(region)}" in t for t in static)


def test_lonlat_label_spells_a_position_the_way_a_station_title_does():
    """The one spelling shared by panel titles and an extremum's default title."""
    assert _series.lonlat_label(-144.245, 49.978) == "50.0°N 144.2°W"
    assert _series.lonlat_label(97.6, -16.1) == "16.1°S 97.6°E"
    item = _single_item()
    assert _series._place_of(item["aligned"]["value"]) == "50.0°N 144.2°W"


def test_a_whole_domain_mean_reads_domain_mean_not_its_midpoint():
    """``spatial_mean`` without a ``region`` is a mean of the whole domain.

    ``_horizontal_mean`` parks its scalar lon/lat at the domain's bounding-box
    midpoint (here a spot well off any data); printing that as a station's place is
    exactly the misreading this title exists to prevent.
    """
    item = _single_item(lon=-166.0, lat=10.0)
    item["aligned"]["value"].attrs["spatial_mean"] = "area-weighted mean (cell_area)"
    static = _matplotlib_titles(render(_spec([item]), renderer="matplotlib"))
    interactive = _holoviews_titles(render(_spec([item]), renderer="holoviews"))
    assert static == interactive
    assert any("domain mean" in t for t in static)
    assert not any("166" in t or "°N" in t for t in static)


def test_a_box_mean_beats_domain_mean_when_both_attrs_are_present():
    """A select box drove this mean: ``region`` is the more specific statement."""
    from ocean_metrics.comparison import _region_label

    item = _single_item()
    region = [-149.0, 47.0, -142.0, 53.0]
    item["aligned"]["value"].attrs["spatial_mean"] = "area-weighted mean (cell_area)"
    item["aligned"]["value"].attrs["region"] = region
    static = _matplotlib_titles(render(_spec([item]), renderer="matplotlib"))
    assert any(f"mean over {_region_label(region)}" in t for t in static)
    assert not any("domain mean" in t for t in static)


def test_a_depth_label_replaces_the_realized_depth_in_the_legend_and_channels():
    """``item["depth_label"]`` ("surface" at a numeric z = 0) is what the legend reads.

    The labels are strings like a band's, so colour and marker still key on distinct
    levels, in the order the items were given, and both renderers agree.
    """
    items = []
    for depth, label in ((0.0, "surface"), (100.0, "100 m"), (200.0, "200 m")):
        item = _single_item(depth=depth)
        item["depth_label"] = label
        items.append(item)
    assert [_series._depth_channel(i) for i in items] == ["surface", "100 m", "200 m"]

    static = _matplotlib_lines(render(_spec(items), renderer="matplotlib"))
    interactive = _holoviews_lines(render(_spec(items), renderer="holoviews"))
    assert [row[0] for row in static] == ["surface", "100 m", "200 m"]
    assert [row[:3] for row in static] == [row[:3] for row in interactive]
    assert len({marker for *_, marker in static}) == 3, "depth still marks levels"

    # Without the label the same items read their numbers, as they always did.
    plain = [_single_item(depth=d) for d in (0.0, 100.0, 200.0)]
    drawn = _matplotlib_lines(render(_spec(plain), renderer="matplotlib"))
    assert [row[0] for row in drawn] == ["0 m", "100 m", "200 m"]


def test_a_band_label_still_wins_over_a_depth_label():
    item = _band_item("0-5 m")
    item["depth_label"] = "surface"
    assert _series._depth_channel(item) == "0-5 m"


def test_depth_fanned_single_source_items_get_markers_and_depth_labels():
    """One Field, several levels -- markers and legend labels tell them apart."""
    items = [_single_item(depth=10.0), _single_item(depth=50.0)]
    lines = _matplotlib_lines(render(_spec(items), renderer="matplotlib"))
    labels = {label for label, _, _, _ in lines}
    assert any("10" in label for label in labels)
    assert any("50" in label for label in labels)
    markers = {marker for _, _, _, marker in lines}
    assert markers != {None}, "depth varies, so the marker channel should engage"


def test_two_single_source_variables_agree_across_renderers():
    """The same composition rule single-source items get, not just comparisons'."""
    items = [_single_item(), _single_item(variable=SALINITY, units="1e-3")]
    static = _matplotlib_lines(render(_spec(items), renderer="matplotlib"))
    interactive = _holoviews_lines(render(_spec(items), renderer="holoviews"))
    assert [(a, b, c) for a, b, c, _ in static] == [
        (a, b, c) for a, b, c, _ in interactive
    ]
    fig = render(_spec(items), renderer="matplotlib")
    assert len(fig.axes) == 2  # one panel plus its twin
    assert len(_matplotlib_titles(fig)) == 1

    stacked = render(_spec(items, secondary_y=False), renderer="matplotlib")
    assert len(_matplotlib_titles(stacked)) == 2


# -- residual --------------------------------------------------------------------------


def test_residual_is_opt_in_and_adds_one_panel_in_both_renderers():
    plain = render(_spec([_item()]), renderer="matplotlib")
    with_strip = render(_spec([_item()], residual=True), renderer="matplotlib")
    assert len(with_strip.axes) == len(plain.axes) + 1
    labels = [ax.get_ylabel() for ax in with_strip.axes]
    assert any("test − reference" in label for label in labels)
    assert not any("test − reference" in ax.get_ylabel() for ax in plain.axes)

    interactive = render(_spec([_item()], residual=True), renderer="holoviews")
    assert len(interactive) == 2


# -- ncols=/nrows= grid control --------------------------------------------------------


def test_ncols_wraps_facet_panels_into_a_grid_in_both_renderers():
    items = [_item(test=f"run{i}") for i in range(4)]
    static = render(_spec(items, cols="comparison", ncols=2), renderer="matplotlib")
    visible = [ax for ax in static.axes if ax.get_visible()]
    assert len(visible) == 4
    rows = {round(ax.get_subplotspec().rowspan.start) for ax in visible}
    cols = {round(ax.get_subplotspec().colspan.start) for ax in visible}
    assert len(rows) == 2
    assert len(cols) == 2

    interactive = render(
        _spec(items, cols="comparison", ncols=2), renderer="holoviews"
    )
    assert interactive._max_cols == 2


def test_a_wrapped_grid_hides_its_blank_cells():
    items = [_item(test=f"run{i}") for i in range(3)]
    fig = render(_spec(items, cols="comparison", ncols=2), renderer="matplotlib")
    visible = [ax for ax in fig.axes if ax.get_visible()]
    hidden = [ax for ax in fig.axes if not ax.get_visible()]
    assert len(visible) == 3
    assert len(hidden) == 1


def test_a_wrapped_grid_labels_only_its_ragged_bottom_edge():
    items = [_item(test=f"run{i}") for i in range(5)]
    fig = render(_spec(items, cols="comparison", ncols=2), renderer="matplotlib")
    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible) == 5
    # row-major fill of a 2-column grid: panels 3 and 4 have no panel below them.
    labelled = {i for i, ax in enumerate(visible) if ax.get_xlabel()}
    assert labelled == {3, 4}
    for i, ax in enumerate(visible):
        if i in labelled:
            assert any(t.get_visible() for t in ax.get_xticklabels())


def test_nrows_alone_derives_ncols_from_the_panel_count():
    items = [_item(test=f"run{i}") for i in range(5)]
    fig = render(_spec(items, cols="comparison", nrows=2), renderer="matplotlib")
    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible) == 5
    cols = {round(ax.get_subplotspec().colspan.start) for ax in visible}
    assert len(cols) == 3  # ceil(5/2) columns needed, rows then recomputed to 2


def test_ncols_and_nrows_together_must_cover_every_panel():
    items = [_item(test=f"run{i}") for i in range(5)]
    with pytest.raises(ValueError, match=r"ncols=2 x nrows=2 holds 4 panels"):
        render(
            _spec(items, cols="comparison", ncols=2, nrows=2), renderer="matplotlib"
        )
    with pytest.raises(ValueError, match=r"ncols=2 x nrows=2 holds 4 panels"):
        render(
            _spec(items, cols="comparison", ncols=2, nrows=2), renderer="holoviews"
        )


def test_residual_and_a_multi_column_grid_are_refused_in_both_renderers():
    items = [_item(test=f"run{i}") for i in range(4)]
    with pytest.raises(ValueError, match="residual"):
        render(
            _spec(items, cols="comparison", residual=True, ncols=2),
            renderer="matplotlib",
        )
    with pytest.raises(ValueError, match="residual"):
        render(
            _spec(items, cols="comparison", residual=True, ncols=2),
            renderer="holoviews",
        )


def test_residual_still_works_with_ncols_explicitly_1():
    items = [_item(test=f"run{i}") for i in range(2)]
    fig = render(
        _spec(items, cols="comparison", residual=True, ncols=1), renderer="matplotlib"
    )
    assert len(fig.axes) == 4  # 2 panels x (line panel + residual strip)


def test_leaving_ncols_and_nrows_unset_reproduces_todays_layout():
    """The byte-identity guarantee: unset kwargs must not perturb the default."""
    items = [_item(test=f"run{i}") for i in range(4)]
    with_none = render(_spec(items, cols="comparison"), renderer="matplotlib")
    explicit_none = render(
        _spec(items, cols="comparison", ncols=None, nrows=None), renderer="matplotlib"
    )
    assert len(with_none.axes) == len(explicit_none.axes) == 4
    assert _matplotlib_titles(with_none) == _matplotlib_titles(explicit_none)


# -- sharex=/sharey= axis linking ------------------------------------------------------


def _bokeh_ranges(obj):
    import holoviews as hv
    from bokeh.plotting import figure

    figs = list(hv.render(obj, backend="bokeh").select({"type": figure}))
    return [f.x_range for f in figs], [f.y_range for f in figs]


def test_sharex_defaults_true_and_gives_every_panel_the_same_time_range():
    items = [_item(test=f"run{i}", n=n) for i, n in enumerate([12, 36])]
    fig = render(_spec(items, cols="comparison"), renderer="matplotlib")
    xlims = {ax.get_xlim() for ax in fig.axes if ax.get_visible()}
    assert len(xlims) == 1

    interactive = render(_spec(items, cols="comparison"), renderer="holoviews")
    x_ranges, _ = _bokeh_ranges(interactive)
    assert len({(r.start, r.end) for r in x_ranges}) == 1


def test_sharex_false_lets_each_panel_autoscale_its_own_time_range():
    items = [_item(test=f"run{i}", n=n) for i, n in enumerate([12, 36])]
    fig = render(_spec(items, cols="comparison", sharex=False), renderer="matplotlib")
    xlims = {ax.get_xlim() for ax in fig.axes if ax.get_visible()}
    assert len(xlims) == 2

    interactive = render(
        _spec(items, cols="comparison", sharex=False), renderer="holoviews"
    )
    x_ranges, _ = _bokeh_ranges(interactive)
    assert len({id(r) for r in x_ranges}) == 2


def test_sharey_defaults_false_and_leaves_the_value_axis_per_panel():
    items = [_item(test=f"run{i}", offset=o) for i, o in enumerate([0.6, 100.0])]
    fig = render(_spec(items, cols="comparison"), renderer="matplotlib")
    ylims = {ax.get_ylim() for ax in fig.axes if ax.get_visible()}
    assert len(ylims) == 2

    interactive = render(_spec(items, cols="comparison"), renderer="holoviews")
    _, y_ranges = _bokeh_ranges(interactive)
    assert len({id(r) for r in y_ranges}) == 2


def test_sharey_true_links_the_value_axis_across_panels():
    items = [_item(test=f"run{i}", offset=o) for i, o in enumerate([0.6, 100.0])]
    fig = render(_spec(items, cols="comparison", sharey=True), renderer="matplotlib")
    ylims = {ax.get_ylim() for ax in fig.axes if ax.get_visible()}
    assert len(ylims) == 1

    interactive = render(
        _spec(items, cols="comparison", sharey=True), renderer="holoviews"
    )
    _, y_ranges = _bokeh_ranges(interactive)
    assert len({(r.start, r.end) for r in y_ranges}) == 1


def test_residual_and_sharey_are_refused_in_both_renderers():
    items = [_item(test=f"run{i}") for i in range(2)]
    with pytest.raises(ValueError, match="residual"):
        render(_spec(items, residual=True, sharey=True), renderer="matplotlib")
    with pytest.raises(ValueError, match="residual"):
        render(_spec(items, residual=True, sharey=True), renderer="holoviews")


def test_shared_axis_labels_is_no_longer_a_series_option():
    """Replaced outright by sharex= -- no alias, since nothing used it yet."""
    with pytest.raises(TypeError, match="series"):
        render(
            _spec([_item()], shared_axis_labels=False),
            renderer="matplotlib",
        )


# -- wspace=/hspace= subplot spacing (static-only) -------------------------------------


def test_wspace_and_hspace_set_the_layout_engine():
    items = [_item(test=f"run{i}") for i in range(2)]
    fig = render(
        _spec(items, cols="comparison", wspace=0.5, hspace=0.3), renderer="matplotlib"
    )
    values = fig.get_layout_engine().get()
    assert values["wspace"] == 0.5
    assert values["hspace"] == 0.3


def test_leaving_wspace_and_hspace_unset_reproduces_todays_layout():
    default = render(_spec([_item()]), renderer="matplotlib").get_layout_engine().get()
    explicit_none = (
        render(_spec([_item()], wspace=None, hspace=None), renderer="matplotlib")
        .get_layout_engine()
        .get()
    )
    assert default["wspace"] == explicit_none["wspace"] == 0.02
    assert default["hspace"] == explicit_none["hspace"] == 0.02


def test_the_interactive_renderer_warns_for_wspace_and_hspace():
    """No equivalent gutter exists on an ``hv.Layout`` in the installed holoviews.

    Checked directly -- ``hv.opts.Layout`` raises "unexpected option" for both.
    """
    with pytest.warns(UserWarning, match="only affect the static"):
        render(_spec([_item()], wspace=0.3), renderer="holoviews")


# -- colors= line colour control -----------------------------------------------------


def test_colors_dict_pins_named_levels_in_both_renderers():
    items = [_item(test=f"run{i}") for i in range(2)]
    spec = _spec(
        items, cols="comparison", encode={"color": "source"}, colors={"run0": "red"}
    )
    static = {label: color for label, color, *_ in _matplotlib_lines(
        render(spec, renderer="matplotlib")
    )}
    assert static["run0"] == "red"

    interactive = {label: color for label, color, *_ in _holoviews_lines(
        render(spec, renderer="holoviews")
    )}
    assert interactive["run0"] == "red"


def test_colors_list_assigns_a_palette_in_first_appearance_order():
    items = [_item(SALINITY, units="1e-3"), _item()]
    lines = _matplotlib_lines(
        render(
            _spec(items, encode={"color": "variable"}, colors=["grey", "orange"]),
            renderer="matplotlib",
        )
    )
    # first-appearance order across all_specs: salinity's pair comes first
    colors_seen = [color for _, color, *_ in lines]
    assert colors_seen[0] == "grey"
    assert colors_seen[-1] == "orange"


def test_colors_str_broadcasts_to_every_line():
    items = [_item(SALINITY, units="1e-3"), _item()]
    lines = _matplotlib_lines(
        render(_spec(items, colors="black"), renderer="matplotlib")
    )
    assert all(color == "black" for _, color, *_ in lines)


def test_colors_unknown_level_names_the_field_and_its_levels():
    items = [_item(test=f"run{i}") for i in range(2)]
    with pytest.raises(ValueError, match="source"):
        render(
            _spec(items, encode={"color": "source"}, colors={"not-a-source": "red"}),
            renderer="matplotlib",
        )


def test_colors_none_reproduces_todays_cycle():
    items = [_item(test=f"run{i}") for i in range(2)]
    spec_default = _spec(items, cols="comparison")
    spec_explicit_none = _spec(items, cols="comparison", colors=None)
    with_none = _matplotlib_lines(render(spec_default, renderer="matplotlib"))
    explicit_none = _matplotlib_lines(render(spec_explicit_none, renderer="matplotlib"))
    assert with_none == explicit_none


def test_a_gridded_only_option_raises_statically():
    with pytest.raises(TypeError, match="series"):
        render(
            _spec([_item()], domain=(-150.0, 45.0, -140.0, 55.0)),
            renderer="matplotlib",
        )


def test_a_nested_option_passed_too_high_is_named_not_swallowed():
    with pytest.raises(TypeError, match="legend_kwargs"):
        render(_spec([_item()], fontsize=8), renderer="matplotlib")


def test_the_interactive_renderer_warns_for_static_only_line_styling():
    with pytest.warns(UserWarning, match="only affect the static"):
        render(_spec([_item()], line_kwargs={"linewidth": 3}), renderer="holoviews")


def test_mark_reaches_both_renderers_rather_than_being_dropped():
    """``mark`` was dropped for every family; a line family honours it.

    The interactive functions take ``**_``, so a dropped option is accepted and ignored
    in silence — the failure this whole test module exists to prevent.
    """
    import holoviews as hv

    fig = render(_spec([_item()], mark="line+marker"), renderer="matplotlib")
    assert any(
        line.get_marker() not in ("", "None", None) for line in fig.axes[0].lines
    )

    obj = render(_spec([_item()], mark="line+marker"), renderer="holoviews")
    assert obj.traverse(lambda x: x, [hv.Scatter])


# -- season/spread plumbing lands, but series drawing is deliberately unchanged ---------


def test_series_specs_carry_spread_and_season_fields_but_draw_unchanged():
    """A pin for the deferred scope: ``line_specs`` already reads a scalar
    ``season`` coordinate and a ``spread`` coordinate off aligned data (the same
    readers :mod:`ocean_metrics.plot.profile` uses), but neither a season facet
    nor an envelope is drawn for a series yet -- that plumbing landed once,
    for both families, ahead of the series-specific drawing work it is there
    to support later.
    """
    item = _item()
    item["aligned"]["reference"] = item["aligned"]["reference"].assign_coords(
        season="JJA"
    )
    item["aligned"]["test"] = item["aligned"]["test"].assign_coords(season="JJA")
    item["aligned"]["reference_spread"] = item["aligned"]["reference"] * 0 + 0.3
    item["aligned"]["test_spread"] = item["aligned"]["test"] * 0 + 0.4

    specs = _series.line_specs(item)
    by_role = {s.role: s for s in specs}
    assert by_role["reference"].season == "JJA"
    assert by_role["test"].season == "JJA"
    assert np.allclose(by_role["reference"].spread, 0.3)
    assert np.allclose(by_role["test"].spread, 0.4)

    # Drawing is unaffected: no band, no season-keyed colour default -- a series
    # figure looks exactly as it did before either field existed.
    fig = render(PlotSpec(family="series", items=[item]), renderer="matplotlib")
    assert len(fig.axes[0].collections) == 0
    assert len(fig.axes[0].lines) == 2


def test_series_accepts_no_kwargs_catch_all():
    """A ``**kwargs`` in the signature would silently disable option validation."""
    import inspect

    from ocean_metrics.plot.matplotlib_renderer import series

    kinds = [p.kind for p in inspect.signature(series).parameters.values()]
    assert inspect.Parameter.VAR_KEYWORD not in kinds


def test_series_is_registered_everywhere_it_has_to_be():
    from ocean_metrics.plot.matplotlib_renderer import _top_level_options
    from ocean_metrics.plot.spec import FAMILIES

    assert "series" in FAMILIES
    for option in (
        "residual",
        "ylim",
        "panel_aspect",
        "legend",
        "encode",
        "ncols",
        "nrows",
        "sharex",
        "sharey",
        "wspace",
        "hspace",
        "colors",
        "metrics_labels",
    ):
        assert option in _top_level_options(), option


# -- the summary families --------------------------------------------------------------


def test_taylor_and_target_accept_series_items_unchanged():
    """They read metric records, which are geometry-agnostic — asserted, not assumed."""
    items = [_item(), _item(SALINITY, units="1e-3")]
    for family in ("taylor", "target"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig = render(PlotSpec(family=family, items=items), renderer="matplotlib")
        assert fig is not None


# -- highlight=: shaded, labelled stretches of the time axis --------------------------


def _dated_item(
    variable: str = TEMPERATURE,
    *,
    start: str = "2024-04-01",
    periods: int = 8,
    freq: str = "MS",
    **kwargs,
) -> dict:
    """``_item`` on a chosen time axis (it always starts in January 2015)."""
    item = _item(variable, n=periods, **kwargs)
    item["aligned"] = item["aligned"].assign_coords(
        time=pd.date_range(start, periods=periods, freq=freq)
    )
    return item


def _highlight_layout(items, highlight):
    return _series.compose(items, highlight=highlight)


def _covered(spans, times):
    """Return the ``times`` falling inside any of ``spans``."""
    times = np.asarray(times, dtype="datetime64[ns]")
    inside = np.zeros(len(times), dtype=bool)
    for span in spans:
        inside |= (times >= span.start) & (times < span.end)
    return times[inside]


MONTH_STARTS = pd.date_range("2024-04-01", periods=8, freq="MS").values  # Apr..Nov


def test_highlight_edges_are_midpoints_so_monthly_points_sit_inside_their_band():
    highlights = _series.normalize_highlight({"summer": {"months": [6, 7, 8]}})
    (span,) = _series.highlight_spans(MONTH_STARTS, highlights)
    # halfway between May 1 and Jun 1 (31 days apart), and between Aug 1 and Sep 1
    assert span.start == np.datetime64("2024-05-16T12:00:00")
    assert span.end == np.datetime64("2024-08-16T12:00:00")
    assert span.label == "summer"
    assert np.datetime64("2024-06-01") > span.start
    assert np.datetime64("2024-08-01") < span.end


def test_highlight_ends_of_the_record_extend_half_a_step():
    highlights = _series.normalize_highlight({"all": {"months": list(range(1, 13))}})
    (span,) = _series.highlight_spans(MONTH_STARTS, highlights)
    # half of the Apr 1 -> May 1 step (30 d) before the first point, and half of the
    # Oct 1 -> Nov 1 step (31 d) after the last
    assert span.start == np.datetime64("2024-03-17T00:00:00")
    assert span.end == np.datetime64("2024-11-16T12:00:00")
    (lone,) = _series.highlight_spans(
        MONTH_STARTS[:1], _series.normalize_highlight({"a": {"months": [4]}})
    )
    assert lone.end - lone.start == np.timedelta64(24, "h")


@pytest.mark.parametrize(
    "form",
    [
        "2024-06",
        slice("2024-05-10", "2024-07-20"),
        {"min": "2024-05-01", "max": "2024-06-30"},
        ["2024-04-01", "2024-09-01"],
    ],
)
def test_highlight_time_forms_select_the_points_select_would(form):
    from ocean_metrics import operators

    probe = xr.DataArray(np.arange(8), coords={"time": MONTH_STARTS}, dims="time")
    expected = operators.select(probe, {"time": form}).time.values
    spans = _series.highlight_spans(
        MONTH_STARTS, _series.normalize_highlight({"x": form})
    )
    assert list(_covered(spans, MONTH_STARTS)) == list(expected)
    # ...and the keyed spelling means the same thing
    keyed = _series.highlight_spans(
        MONTH_STARTS, _series.normalize_highlight({"x": {"time": form}})
    )
    assert keyed == spans


def test_highlight_djf_wraps_the_year_end_and_a_two_year_season_gives_two_bands():
    times = pd.date_range("2023-10-01", "2025-03-01", freq="MS").values
    (first, second) = _series.highlight_spans(
        times, _series.normalize_highlight({"DJF": {"season": "DJF"}})
    )
    assert first.label == second.label == "DJF"
    # Dec 2023, Jan 2024 and Feb 2024 are one band across the year end
    assert list(_covered([first], times)) == list(
        pd.to_datetime(["2023-12-01", "2024-01-01", "2024-02-01"]).values
    )
    assert second.start > first.end
    assert list(_covered([second], times)) == list(
        pd.to_datetime(["2024-12-01", "2025-01-01", "2025-02-01"]).values
    )


def test_highlight_seasons_shorthand_names_and_orders_the_default_seasons():
    assert [h.label for h in _series.normalize_highlight("seasons")] == [
        "DJF", "MAM", "JJA", "SON"
    ]
    custom = _series.normalize_highlight({"seasons": ["AMJ", "JAS", "ON"]})
    assert [h.label for h in custom] == ["AMJ", "JAS", "ON"]
    assert custom[2].months == (10, 11)


def test_highlight_seasons_shorthand_refuses_overlapping_seasons():
    with pytest.raises(ValueError, match=r"'AMJ' and 'JJA'.*June"):
        _series.normalize_highlight({"seasons": ["AMJ", "JJA"]})
    # generic highlights may overlap: the fills just stack
    spans = _series.highlight_spans(
        MONTH_STARTS,
        _series.normalize_highlight(
            {"a": {"season": "AMJ"}, "b": {"season": "JJA"}}
        ),
    )
    assert [s.label for s in spans] == ["a", "b"]


def test_highlight_seasons_must_be_the_only_key():
    with pytest.raises(ValueError, match="only key"):
        _series.normalize_highlight({"seasons": ["DJF"], "storm": "2024-09"})


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"x": {"season": "AMJ", "colour": "red"}}, "colour"),
        ({"x": {"months": [4], "foo": 1, "bar": 2}}, r"\['bar', 'foo'\]"),
        ({"x": {"min": "2024-05", "max": "2024-06", "extra": 1}}, "extra"),
        ({"x": {"season": "AMJ", "months": [4]}}, "exactly one"),
        ({"x": {"color": "red"}}, "exactly one"),
        ({"x": {"months": [0, 13]}}, "1-12"),
        ({"x": {"months": [4.5]}}, "1-12"),
        ({"x": {"months": []}}, "1-12"),
        ({"x": {"season": "XYZ"}}, "XYZ"),
        ("winter", "shorthand"),
        ({}, "non-empty"),
    ],
)
def test_highlight_spec_errors_name_the_problem(bad, match):
    with pytest.raises(ValueError, match=match):
        _series.normalize_highlight(bad)


def test_highlight_none_is_no_highlights_and_no_change():
    assert _series.normalize_highlight(None) == ()
    layout = _highlight_layout([_item()], None)
    assert all(panel.highlight_spans == () for panel in layout.panels)


def test_highlight_default_colours_alternate_and_a_colour_override_is_honoured():
    spans = _series.highlight_spans(
        MONTH_STARTS,
        _series.normalize_highlight(
            {
                "a": {"season": "AMJ"},
                "b": {"season": "JAS", "color": "tab:green"},
                "c": {"time": slice("2024-10", "2024-11")},
            }
        ),
    )
    assert [s.color for s in spans] == [
        _series.HIGHLIGHT_COLORS[0], "tab:green", _series.HIGHLIGHT_COLORS[0]
    ]


def test_highlight_needs_a_real_date_axis():
    item = _dated_item()
    item["aligned"] = item["aligned"].groupby("time.month").mean()
    for renderer in ("matplotlib", "holoviews"):
        with pytest.raises(ValueError, match="real-date"):
            render(_spec([item], highlight="seasons"), renderer=renderer)


def test_highlight_selecting_nothing_warns_once_per_label_and_is_skipped():
    items = [_dated_item(), _dated_item(SALINITY, units="1e-3"), _dated_item("x_var")]
    highlight = {
        "nothing": "2030",
        "summer": {"season": "JJA"},
        "never": {"months": [1]},
    }
    with pytest.warns(UserWarning) as record:
        layout = _highlight_layout(items, highlight)
    messages = [str(w.message) for w in record if "selects none" in str(w.message)]
    assert len(layout.panels) == 3, "three variables, three panels"
    assert len([m for m in messages if "'nothing'" in m]) == 1
    assert len([m for m in messages if "'never'" in m]) == 1
    assert not [m for m in messages if "'summer'" in m]
    for panel in layout.panels:
        assert {s.label for s in panel.highlight_spans} == {"summer"}


def test_highlight_is_resolved_per_panel_against_that_panels_own_times():
    early = _dated_item(start="2024-01-01", periods=6)
    late = _dated_item(SALINITY, start="2024-07-01", periods=6, units="1e-3")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        layout = _series.compose(
            [early, late], rows="variable", highlight={"q": {"months": [3, 4, 8]}}
        )
    first, second = (p.highlight_spans for p in layout.panels)
    assert len(first) == 1 and first[0].start < np.datetime64("2024-03-01")
    assert len(second) == 1 and second[0].start > np.datetime64("2024-07-01")


def _spans_per_axes(fig):
    return [len(ax.patches) for ax in fig.axes]


def _vspans(obj):
    import holoviews as hv

    return obj.traverse(lambda x: x, [hv.VSpan])


def test_highlight_draws_the_same_bands_in_both_renderers():
    import holoviews as hv

    items = [
        _dated_item(),
        _dated_item(SALINITY, units="1e-3"),
        _dated_item("third_var"),
    ]
    highlight = {
        "spring": {"season": "AMJ", "color": "tab:green"},
        "summer": {"season": "JAS"},
        "storm": slice("2024-09", "2024-10"),
    }
    layout = _highlight_layout(items, highlight)
    expected = [len(p.highlight_spans) for p in layout.panels]
    assert expected == [3, 3, 3]

    fig = render(_spec(items, highlight=highlight), renderer="matplotlib")
    assert _spans_per_axes(fig) == expected
    first = [p for p in fig.axes[0].patches]
    import matplotlib.colors as mcolors

    assert mcolors.to_rgb(first[0].get_facecolor()) == mcolors.to_rgb("tab:green")
    assert first[0].get_alpha() == _series.HIGHLIGHT_ALPHA

    obj = render(_spec(items, highlight=highlight), renderer="holoviews")
    assert len(_vspans(obj)) == sum(expected)
    colours = [v.opts.get("style").kwargs.get("color") for v in _vspans(obj)]
    assert colours[0] == "tab:green"
    # curves still come out as before, one per role
    assert len(obj.traverse(lambda x: x, [hv.Curve])) == 6


def test_highlight_seasons_shorthand_skips_absent_seasons_silently():
    # DJF on an Apr-Nov record is expected for the bare shorthand, not a mistake;
    # a list the caller spelled out still warns (see the test above).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layout = _highlight_layout([_dated_item()], "seasons")
    assert {s.label for s in layout.panels[0].highlight_spans} == {"MAM", "JJA", "SON"}
    with pytest.warns(UserWarning, match="'DJF' selects none"):
        _highlight_layout([_dated_item()], {"seasons": ["DJF", "MAM"]})


def test_highlight_labels_the_top_row_only_in_both_renderers():
    import holoviews as hv

    items = [
        _dated_item(),
        _dated_item(SALINITY, units="1e-3"),
        _dated_item("third_var"),
    ]
    base = render(_spec(items), renderer="matplotlib")
    fig = render(_spec(items, highlight="seasons"), renderer="matplotlib")
    n = len(_highlight_layout(items, "seasons").panels[0].highlight_spans)
    assert n == 3  # MAM, JJA, SON; DJF has no data in Apr-Nov
    extra = [
        len(a.texts) - len(b.texts) for a, b in zip(fig.axes, base.axes, strict=True)
    ]
    assert extra == [n, 0, 0]
    seasons = ("MAM", "JJA", "SON")
    labels = [t.get_text() for t in fig.axes[0].texts if t.get_text() in seasons]
    assert labels == ["MAM", "JJA", "SON"]

    obj = render(_spec(items, highlight="seasons"), renderer="holoviews")
    drawn = [t.data[2] for t in obj.traverse(lambda x: x, [hv.Text])]
    assert sorted(t for t in drawn if t in seasons) == ["JJA", "MAM", "SON"]


def test_highlight_also_shades_the_residual_strip():
    item = _dated_item()
    n = len(_highlight_layout([item], "seasons").panels[0].highlight_spans)
    spec = _spec([item], highlight="seasons", residual=True)
    fig = render(spec, renderer="matplotlib")
    assert [len(ax.patches) for ax in fig.axes] == [n, n]
    obj = render(spec, renderer="holoviews")
    assert len(_vspans(obj)) == 2 * n


def test_highlight_none_changes_nothing_in_either_renderer():
    items = [_dated_item(), _dated_item(SALINITY, units="1e-3")]
    fig = render(_spec(items, highlight=None), renderer="matplotlib")
    base = render(_spec(items), renderer="matplotlib")
    assert _spans_per_axes(fig) == [0] * len(fig.axes)
    assert [len(a.texts) for a in fig.axes] == [len(a.texts) for a in base.axes]
    assert _vspans(render(_spec(items, highlight=None), renderer="holoviews")) == []


def test_highlight_is_a_declared_option_of_both_renderers():
    import inspect

    from ocean_metrics.plot.matplotlib_renderer import _top_level_options, series

    assert "highlight" in _top_level_options()
    assert "highlight" in inspect.signature(series).parameters


# -- strip mean titles, residual strips per variable, room for the overlays ------------


def test_a_mean_along_a_strip_does_not_read_domain_mean():
    """lon/lat on one shared dimension (a boundary strip) is a line, not the domain."""
    item = _single_item(lon=-166.0, lat=10.0)
    attrs = item["aligned"]["value"].attrs
    attrs["spatial_mean"] = "area-weighted mean (cell_area)"
    attrs["spatial_mean_extent"] = "along-transect"
    static = _matplotlib_titles(render(_spec([item]), renderer="matplotlib"))
    interactive = _holoviews_titles(render(_spec([item]), renderer="holoviews"))
    assert static == interactive
    assert any("along-transect mean" in t for t in static)
    assert not any("domain mean" in t for t in static)


def test_horizontal_mean_over_one_shared_dimension_is_marked_along_transect():
    from ocean_metrics.operators import _horizontal_mean

    n = 6
    strip = xr.DataArray(
        np.arange(n, dtype=float),
        dims="s",
        coords={
            "lon": ("s", np.linspace(140.0, 150.0, n)),
            "lat": ("s", np.linspace(50.0, 40.0, n)),
        },
        attrs={"units": "degC"},
    )
    grid = xr.DataArray(
        np.ones((3, 4)),
        dims=("lat", "lon"),
        coords={"lat": [10.0, 20.0, 30.0], "lon": [0.0, 1.0, 2.0, 3.0]},
        attrs={"units": "degC"},
    )
    assert _horizontal_mean(strip).attrs["spatial_mean_extent"] == "along-transect"
    assert "spatial_mean_extent" not in _horizontal_mean(grid).attrs


def test_residual_gives_each_variable_its_own_panel_and_strip():
    """Twin axes would share one strip, drawn in one variable's units."""
    items = [_item(TEMPERATURE), _item(SALINITY, units="PSU")]
    layout = _series.compose(items, residual=True)
    assert [len(p.lines) for p in layout.panels] == [2, 2]
    assert all(not p.secondary and p.residual for p in layout.panels)
    # without a strip they still share one panel on twin axes, as before
    assert len(_series.compose(items).panels) == 1

    fig = render(_spec(items, residual=True), renderer="matplotlib")
    strips = [
        ax.get_ylabel() for ax in fig.axes if "test − reference" in ax.get_ylabel()
    ]
    assert len(strips) == 2
    assert "[°C]" in strips[0] and "[PSU]" in strips[1]

    assert len(render(_spec(items, residual=True), renderer="holoviews")) == 4


def test_a_residual_panels_unit_goes_on_its_own_line_clear_of_the_strip_label():
    fig = render(_spec([_item()], residual=True), renderer="matplotlib")
    panel = fig.axes[0]
    assert "\n[°C]" in panel.get_ylabel()


def test_the_interactive_residual_strip_spells_its_units_like_the_static_one():
    import holoviews as hv

    items = [_item()]
    static = render(_spec(items, residual=True), renderer="matplotlib")
    strip_label = next(
        ax.get_ylabel() for ax in static.axes if "test − reference" in ax.get_ylabel()
    )
    obj = render(_spec(items, residual=True), renderer="holoviews")
    labels = [
        hv.render(plot, backend="bokeh").yaxis[0].axis_label for plot in obj.values()
    ]
    assert len(labels) == 2
    assert labels[1] == strip_label == "test − reference\n[°C]"
    # the panel above keeps its one-line label: bokeh's panel is not shortened by the
    # strip, which is a plot of its own
    assert "\n" not in labels[0] and "[°C]" in labels[0]


def _data_and_overlays_overlap(fig) -> bool:
    """Whether the box or key of any panel in ``fig`` sits on a curve's drawn points."""
    fig.canvas.draw()
    for ax in fig.axes:
        boxes = []
        text = getattr(ax, "_om_metrics_text", None)
        if text is not None:
            boxes.append(text.get_window_extent())
        if ax.get_legend() is not None:
            boxes.append(ax.get_legend().get_window_extent())
        for line in ax.get_lines():
            if line.get_label().startswith("_"):
                continue
            x = np.asarray(line.get_xdata(), dtype=float)
            xy = ax.transData.transform(np.column_stack([x, line.get_ydata()]))
            # sample along each segment too: a curve can cross a box between two points
            for a, b in itertools.pairwise(xy):
                for t in np.linspace(0, 1, 12):
                    point = a + t * (b - a)
                    if any(box.contains(*point) for box in boxes):
                        return True
    return False


def test_the_box_and_key_are_kept_off_the_curves_in_the_static_renderer():
    """A panel the curves fill is stretched upward and both go in the clear band."""
    items = [_item(), _item(test="other", offset=-0.4)]
    layout = _series.compose(items, metric_keys=("bias", "rmse", "corr"))
    assert layout.panels[0].headroom > 0
    fig = render(
        _spec(items, metric_keys=("bias", "rmse", "corr")), renderer="matplotlib"
    )
    assert not _data_and_overlays_overlap(fig)


def test_a_key_too_wide_to_share_the_stretched_band_leaves_the_axes():
    """Box (~0.4 wide) + key (up to 0.9) cannot sit side by side in the top band."""
    lines = _series.compose(
        [_item(), _item(test="other", offset=-0.4)], metric_keys=("bias",)
    ).panels[0].lines
    corner, legend_at, extra = _series.overlay_plan(
        lines, box=(0.4, 0.2), key=(0.9, 0.3)
    )
    assert (corner, legend_at) == ("upper left", _series.KEY_OUTSIDE)
    assert extra > 0
    # a narrow key still goes beside the box, inside the axes
    _, legend_at, _ = _series.overlay_plan(lines, box=(0.4, 0.2), key=(0.3, 0.3))
    assert legend_at in _series.CORNERS


def test_a_wide_key_becomes_the_combined_key_in_both_renderers():
    long_a = "a very long model source label for the regional run, v2"
    long_b = "another quite long reference label for the mooring record"
    items = [_item(test=long_a), _item(test=long_b, offset=-0.4)]
    opts = {"metric_keys": ("bias", "rmse", "corr")}
    layout = _series.compose(items, **opts)
    assert layout.legend_placement == "below"
    assert layout.panels[0].headroom > 0

    fig = render(_spec(items, **opts), renderer="matplotlib")
    # one key for the figure, none inside the axes, so nothing to overlap the box
    assert all(ax.get_legend() is None for ax in fig.axes)
    assert fig.legends
    assert not _data_and_overlays_overlap(fig)

    import holoviews as hv

    obj = render(_spec(items, **opts), renderer="holoviews")
    assert hv.render(obj.values()[0], backend="bokeh") is not None
    # a forced corner is the caller's choice and is never moved
    forced = _series.compose(items, legend="upper right", **opts)
    assert forced.legend_placement == "corner"


def test_an_unobstructed_panel_is_not_stretched():
    """Corners clear of the data take the box and key; nothing is added."""
    item = _item(n=36)
    values = np.zeros(36)
    values[18] = 10.0  # one spike mid-panel: all four corners are clear
    for name in ("reference", "test"):
        item["aligned"][name] = item["aligned"][name] * 0 + values
    layout = _series.compose([item], metric_keys=("bias",))
    assert layout.panels[0].headroom == 0.0


def test_the_stretch_is_left_out_when_the_value_axis_is_fixed():
    items = [_item()]
    fixed = _series.compose(items, metric_keys=("bias",), headroom=False)
    assert fixed.panels[0].headroom == 0.0
    fig = render(_spec(items, ylim=(0.0, 20.0)), renderer="matplotlib")
    assert fig.axes[0].get_ylim() == (0.0, 20.0)


def test_both_renderers_make_room_for_the_overlays():
    items = [_item(), _item(test="other", offset=-0.4)]
    opts = {"metric_keys": ("bias", "rmse", "corr")}
    headroom = _series.compose(items, **opts).panels[0].headroom
    assert headroom > 0

    import holoviews as hv

    obj = render(_spec(items, **opts), renderer="holoviews")
    curves = obj.traverse(lambda x: x, [hv.Curve])
    values = np.concatenate(
        [np.asarray(c.dimension_values(1), dtype=float) for c in curves]
    )
    low, high = float(values.min()), float(values.max())
    # bokeh's own 10% each side, plus the headroom above the data
    figure = hv.render(obj.values()[0], backend="bokeh")
    assert figure.y_range.end == pytest.approx(
        high + (0.1 + headroom) * (high - low), rel=1e-6
    )
    assert figure.y_range.start == pytest.approx(low - 0.1 * (high - low), rel=1e-6)
    text = obj.traverse(lambda x: x, [hv.Text])[0]
    # the box hangs from the top of the clear band
    assert text.y == pytest.approx(figure.y_range.end)
    # and nothing is stretched when the caller fixed the axis
    fixed = render(_spec(items, ylim=(0.0, 20.0), **opts), renderer="holoviews")
    assert not any(
        "padding" in e.opts.get("plot").kwargs
        for e in fixed.traverse(lambda x: x, [hv.Curve])
    )


def test_a_residual_figure_names_each_variable_once_not_in_every_legend_entry():
    """A panel per variable already titles it, so the key reads as sources only.

    Being the same in every panel, it is then drawn once for the figure.
    """
    items = [_item(TEMPERATURE), _item(SALINITY, units="PSU")]
    layout = _series.compose(items, residual=True)
    assert [line.label for line in layout.panels[0].lines] == [
        "ooi-papa-ctd",
        "oceansoda_ethz",
    ]
    assert layout.shared_legend
    fig = render(_spec(items, residual=True), renderer="matplotlib")
    assert all(ax.get_legend() is None for ax in fig.axes)
    assert len(fig.legends) == 1
    # on shared twin axes the variable is what tells the lines apart: it stays
    twin = _series.compose(items).panels[0]
    assert any("temperature" in line.label for line in twin.lines)
