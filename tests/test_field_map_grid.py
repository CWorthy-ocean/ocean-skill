"""Tests for ``field_map_grid``: several *variables* drawn as maps beside each other.

Mirrors ``tests/test_field_time_depth.py``'s grid section (the reference-free,
multi-member, per-panel-scale precedent this family follows) and
``tests/test_renderers.py``'s ``skill_map`` colorbar tests (the per-quantity
colorbar convention this family borrows) -- but for
:class:`~ocean_metrics.field.FieldSet`'s own map composition
(:meth:`ocean_metrics.field.Field._map_item`), not a comparison.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

NITRATE = "nitrate"
SILICATE = "silicate"


def _map(name: str, value: float, *, units: str = "mmol m-3"):
    """A single-instant map -- already the one panel a map member draws."""
    lat = np.linspace(20.0, 30.0, 8)
    lon = np.linspace(-100.0, -90.0, 10)
    return xr.DataArray(
        np.full((8, 10), value),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name=name,
        attrs={"units": units},
    )


def _gridded_map(nt: int = 3):
    """An ordinary map with a surviving time facet -- not yet a single map."""
    import pandas as pd

    time = pd.date_range("2012-01-01", periods=nt, freq="MS")
    return xr.DataArray(
        np.random.default_rng(0).normal(5.0, 1.0, (nt, 8, 10)),
        dims=("time", "lat", "lon"),
        coords={
            "time": time,
            "lat": np.linspace(20, 30, 8),
            "lon": np.linspace(-100, -90, 10),
        },
        name=NITRATE,
        attrs={"units": "mmol m-3"},
    )


@pytest.fixture
def stub_by_variable(monkeypatch):
    """Return a setter mapping each variable's own field, keyed by a marker
    substring in the resolved standard_name/variable spec -- unlike
    ``test_field_series.py``'s ``stub`` fixture, which hands every member the
    same field, several of these tests need distinct values/units per member
    to tell "each panel has its own colour scale" apart at all.
    """
    from ocean_metrics import comparison

    def use(by_marker: dict[str, xr.DataArray]):
        def fake(source, variable, *a, **k):
            for marker, da in by_marker.items():
                if marker in str(variable):
                    return da, None
            raise AssertionError(f"no stub field for variable={variable!r}")

        monkeypatch.setattr(comparison, "prepare_source", fake)

    return use


def _make_set(variables, **kwargs):
    from ocean_metrics.field import field as make_field

    return make_field("stub", variables, **kwargs)


# -- composition: several maps become a grid, one panel per variable --------------------


def test_two_map_variables_draw_as_two_panels_each_its_own_colorbar(stub_by_variable):
    stub_by_variable(
        {"nitrate": _map("nitrate", 5.0), "silicate": _map("silicate", 20.0)}
    )
    fig = _make_set([NITRATE, SILICATE]).plot()
    from matplotlib.collections import QuadMesh

    # panel axes are created (and registered in fig.axes) before any colorbar's
    # own axes, the same ordering tests/test_field_time_depth.py relies on --
    # so the first two are the panels themselves.
    panels = fig.axes[:2]
    assert all(
        any(isinstance(c, QuadMesh) for c in ax.collections) for ax in panels
    )
    # two panels, each with its own colorbar axes (four axes total)
    assert len(fig.axes) == 4

    obj = _make_set([NITRATE, SILICATE]).plot(renderer="holoviews")
    import holoviews as hv

    assert len(obj.traverse(lambda x: x, [hv.QuadMesh])) == 2


def test_a_one_element_list_of_maps_draws_a_single_clean_map(stub_by_variable):
    """A one-variable map list routes through ``field_facet`` itself, the same
    one-element shortcut a line ``FieldSet`` takes -- one map, one colorbar.
    """
    from ocean_metrics.field import FieldSet

    stub_by_variable({"nitrate": _map("nitrate", 5.0)})
    fs = _make_set([NITRATE])
    assert isinstance(fs, FieldSet)
    assert len(fs) == 1
    fig = fs.plot()
    assert len(fig.axes) == 2  # one map panel, one colorbar

    obj = fs.plot(renderer="holoviews")
    import holoviews as hv

    assert len(obj.traverse(lambda x: x, [hv.QuadMesh])) == 1


def test_no_two_map_panels_share_a_colour_scale(stub_by_variable):
    stub_by_variable(
        {"nitrate": _map("nitrate", 5.0), "silicate": _map("silicate", 20.0)}
    )
    fig = _make_set([NITRATE, SILICATE]).plot()
    from matplotlib.collections import QuadMesh

    norms = []
    for ax in fig.axes[:2]:  # panel axes only -- see the ordering note above
        mesh = next(c for c in ax.collections if isinstance(c, QuadMesh))
        norms.append((mesh.norm.vmin, mesh.norm.vmax))
    assert len(norms) == 2
    assert norms[0] != norms[1]


def test_each_panel_is_titled_by_its_own_variable(stub_by_variable):
    stub_by_variable(
        {"nitrate": _map("nitrate", 5.0), "silicate": _map("silicate", 20.0)}
    )
    fig = _make_set([NITRATE, SILICATE]).plot()
    titles = {ax.get_title() for ax in fig.axes if ax.get_title()}
    assert "nitrate" in titles
    assert "silicate" in titles


def test_titles_overrides_one_panel_and_keeps_the_other_auto(stub_by_variable):
    stub_by_variable(
        {"nitrate": _map("nitrate", 5.0), "silicate": _map("silicate", 20.0)}
    )
    override = [None, "My Silicate Panel"]
    fig = _make_set([NITRATE, SILICATE]).plot(titles=override)
    titles = {ax.get_title() for ax in fig.axes if ax.get_title()}
    assert titles == {"nitrate", "My Silicate Panel"}

    obj = _make_set([NITRATE, SILICATE]).plot(renderer="holoviews", titles=override)
    import holoviews as hv

    hv_titles = {
        el.opts.get("plot").kwargs.get("title")
        for el in obj.traverse(lambda x: x, [hv.QuadMesh])
    }
    assert hv_titles == {"nitrate", "My Silicate Panel"}


def test_titles_wrong_length_lists_the_current_titles_to_copy(stub_by_variable):
    stub_by_variable(
        {"nitrate": _map("nitrate", 5.0), "silicate": _map("silicate", 20.0)}
    )
    with pytest.raises(ValueError, match="needs one entry per panel"):
        _make_set([NITRATE, SILICATE]).plot(titles=["only one"])


def test_suptitle_carries_only_what_the_set_shares_not_the_variable(stub_by_variable):
    """The variable rides on each panel's own title -- the suptitle carries only
    what every member shares (here, the ``depth`` a common ``select`` narrowed
    to), the same split ``grid_suptitle`` already gives ``time_depth_grid``.
    """
    stub_by_variable(
        {"nitrate": _map("nitrate", 5.0), "silicate": _map("silicate", 20.0)}
    )
    fig = _make_set([NITRATE, SILICATE], select={"depth": "surface"}).plot()
    assert fig._suptitle.get_text() == "surface"


def test_ncols_wraps_the_panels(stub_by_variable):
    stub_by_variable(
        {
            "nitrate": _map("nitrate", 5.0),
            "silicate": _map("silicate", 20.0),
            "oxygen": _map("oxygen", 200.0),
        }
    )
    fig = _make_set([NITRATE, SILICATE, "oxygen"]).plot(ncols=1)
    from matplotlib.collections import QuadMesh

    panels = fig.axes[:3]
    assert all(
        any(isinstance(c, QuadMesh) for c in ax.collections) for ax in panels
    )
    assert fig.axes[0].get_gridspec().ncols == 1


# -- rows=/cols= facet the grid on variable x source -------------------------------------


def _map_item(source, variable, value, *, units="mmol m-3", time=None):
    return {
        "field": _map(variable, value, units=units),
        "units": units,
        "standard_name": variable,
        "label": source,
        "time": time,
    }


def _spec(items, **options):
    from ocean_metrics.plot.spec import PlotSpec

    return PlotSpec(family="field_map_grid", items=items, options=options)


def test_rows_variable_cols_source_builds_the_grid_in_both_renderers():
    from ocean_metrics.plot.registry import render

    items = [
        _map_item("run_a", NITRATE, 5.0),
        _map_item("run_b", NITRATE, 6.0),
        _map_item("run_a", SILICATE, 20.0),
        _map_item("run_b", SILICATE, 21.0),
    ]
    static = render(_spec(items, cols="variable"), renderer="matplotlib")
    gridspec = static.axes[0].get_gridspec()
    assert (gridspec.nrows, gridspec.ncols) == (2, 2)
    static_titles = [ax.get_title() for ax in static.axes[:4]]

    import holoviews as hv

    interactive = render(_spec(items, cols="variable"), renderer="holoviews")
    hv_titles = [
        el.opts.get("plot").kwargs.get("title")
        for el in interactive.traverse(lambda x: x, [hv.QuadMesh])
    ]
    assert static_titles == hv_titles
    # Row-major: cell (r, c) at index r*2+c holds source r, variable c -- the
    # top row heads each column with its variable, the left column heads each
    # row with its source.
    assert "nitrate" in static_titles[0] and "run_a" in static_titles[0]
    assert static_titles[1] == "silicate"
    assert "run_b" in static_titles[2]
    assert static_titles[3] == ""


def test_transposing_rows_and_cols_transposes_the_grid():
    from ocean_metrics.plot.registry import render

    items = [
        _map_item("run_a", NITRATE, 5.0),
        _map_item("run_b", NITRATE, 6.0),
        _map_item("run_a", SILICATE, 20.0),
        _map_item("run_b", SILICATE, 21.0),
    ]
    by_variable = render(_spec(items, cols="variable"), renderer="matplotlib")
    by_source = render(_spec(items, cols="source"), renderer="matplotlib")
    titles_a = [ax.get_title() for ax in by_variable.axes[:4]]
    titles_b = [ax.get_title() for ax in by_source.axes[:4]]
    assert "run_a" in titles_b[0] and "nitrate" in titles_b[0]
    assert "run_b" in titles_b[1]
    assert "silicate" in titles_b[2]
    assert titles_a != titles_b


def test_a_sparse_variable_source_product_hides_the_missing_cell():
    from ocean_metrics.plot.registry import render

    items = [
        _map_item("run_a", NITRATE, 5.0),
        _map_item("run_a", SILICATE, 20.0),
        _map_item("run_b", NITRATE, 6.0),
        # no run_b silicate
    ]
    static = render(_spec(items, cols="variable"), renderer="matplotlib")
    # 4 panel axes (the blank one included) + one colorbar per drawn panel.
    assert len(static.axes) == 4 + 3
    panel_axes = static.axes[:4]
    blank_index = 1 * 2 + 1  # row=run_b (index 1), col=silicate (index 1)
    for i, ax in enumerate(panel_axes):
        assert ax.get_visible() == (i != blank_index)

    import holoviews as hv

    interactive = render(_spec(items, cols="variable"), renderer="holoviews")
    hv_elements = list(interactive)
    assert isinstance(hv_elements[blank_index], hv.Empty)


def test_a_single_facet_stacks_one_row_per_variable():
    """``rows="variable"`` alone implies ``cols="source"`` -- a set with
    uneven member counts per variable pads the ragged row with a hidden
    blank, and each drawn cell titles by its own source.
    """
    from ocean_metrics.plot.registry import render

    items = [
        _map_item("run_a", NITRATE, 5.0),
        _map_item("run_b", NITRATE, 6.0),
        _map_item("run_a", SILICATE, 20.0),
    ]
    static = render(_spec(items, rows="variable"), renderer="matplotlib")
    gridspec = static.axes[0].get_gridspec()
    assert (gridspec.nrows, gridspec.ncols) == (2, 2)
    titles = [ax.get_title() for ax in static.axes[:4]]
    assert "run_a" in titles[0]
    assert "run_b" in titles[1]
    assert "silicate" in titles[2]


def test_ncols_with_a_facet_is_refused():
    from ocean_metrics.plot.registry import render

    items = [
        _map_item("run_a", NITRATE, 5.0),
        _map_item("run_b", SILICATE, 20.0),
    ]
    with pytest.raises(ValueError, match="already fix this grid's shape"):
        render(_spec(items, cols="variable", ncols=2), renderer="matplotlib")


def test_faceting_a_map_grid_by_an_unknown_key_says_what_is_allowed():
    from ocean_metrics.plot.registry import render

    items = [
        _map_item("run_a", NITRATE, 5.0),
        _map_item("run_b", SILICATE, 20.0),
    ]
    with pytest.raises(ValueError, match="expected one of variable, source"):
        render(_spec(items, cols="platform"), renderer="matplotlib")


def test_a_duplicate_variable_source_pair_in_a_map_grid_is_refused():
    from ocean_metrics.plot.matplotlib_renderer import field_map_grid

    item = _map_item("run_a", NITRATE, 5.0)
    with pytest.raises(ValueError, match="land in the same cell"):
        field_map_grid([item, item], cols="variable")


def test_the_shared_instant_lifts_to_the_suptitle():
    """Every member drawn at the same instant carries it in the suptitle.

    The :class:`~ocean_metrics.field.FieldSet` counterpart of a single
    :class:`~ocean_metrics.field.Field`'s own ``variable · depth · time`` (see
    ``tests/test_facet.py``'s ``test_a_collapsed_single_map_also_carries_when``),
    now that :func:`~ocean_metrics.field.Field._map_item` fills in the item's own
    ``"time"`` key rather than leaving it unset.
    """
    from ocean_metrics.plot.registry import render

    items = [
        {**_map_item("stub", NITRATE, 5.0, time="2012-03-01"), "depth": "surface"},
        {**_map_item("stub", SILICATE, 20.0, time="2012-03-01"), "depth": "surface"},
    ]
    static = render(_spec(items), renderer="matplotlib")
    assert static._suptitle.get_text() == "surface · 2012-03-01"

    obj = render(_spec(items), renderer="holoviews")
    assert obj.opts.get("plot").kwargs.get("title") == "surface · 2012-03-01"


def test_members_at_different_instants_carry_no_time_in_the_suptitle():
    from ocean_metrics.plot.registry import render

    items = [
        {**_map_item("stub", NITRATE, 5.0, time="2012-01-01"), "depth": "surface"},
        {**_map_item("stub", SILICATE, 20.0, time="2012-02-01"), "depth": "surface"},
    ]
    static = render(_spec(items), renderer="matplotlib")
    assert static._suptitle.get_text() == "surface"


def test_a_collapsing_mean_over_a_window_names_its_span_in_the_suptitle(
    stub_by_variable,
):
    """A plain collapsing ``aggregate`` names its window in the suptitle.

    ``aggregate={"time": "mean"}`` drops the coordinate entirely -- verified
    empirically, ``xr.DataArray.mean("time")`` leaves no scalar coordinate
    behind at all -- so the window has to come from ``select``/``aggregate``
    themselves (:func:`~ocean_metrics.field._map_time_label`) rather than from
    anything left standing on the data.
    """
    stub_by_variable(
        {"nitrate": _map("nitrate", 5.0), "silicate": _map("silicate", 20.0)}
    )
    fig = _make_set(
        [NITRATE, SILICATE],
        select={"depth": "surface", "time": {"min": "2012-01-01", "max": "2012-03-31"}},
        aggregate={"time": "mean"},
    ).plot()
    assert fig._suptitle.get_text() == "surface · mean over 2012-01-01–2012-03-31"

    obj = _make_set(
        [NITRATE, SILICATE],
        select={"depth": "surface", "time": {"min": "2012-01-01", "max": "2012-03-31"}},
        aggregate={"time": "mean"},
    ).plot(renderer="holoviews")
    assert (
        obj.opts.get("plot").kwargs.get("title")
        == "surface · mean over 2012-01-01–2012-03-31"
    )


def test_a_one_element_monthly_list_draws_one_panel_per_month(stub_by_variable):
    """A one-variable ``variables:`` list used to be refused outright.

    :meth:`~ocean_metrics.field.Field._map_item` used to raise on the standing
    monthly axis before :class:`~ocean_metrics.field.FieldSet.plot`'s own
    one-member shortcut ever got a chance to run. Now the shortcut hands a lone
    member straight to its own :meth:`~ocean_metrics.field.Field.plot`, which
    facets the months exactly as a bare ``Field`` already does
    (``docs/guide/suites.md``'s own monthly-means suite page: one variable per page,
    several months per page).
    """
    stub_by_variable({"nitrate": _gridded_map(nt=3)})
    aggregate = {"time": {"resample": "1MS", "reduce": "mean"}}
    fig = _make_set([NITRATE], aggregate=aggregate).plot()
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles == ["Jan 2012", "Feb 2012", "Mar 2012"]

    obj = _make_set([NITRATE], aggregate=aggregate).plot(renderer="holoviews")
    import holoviews as hv

    hv_titles = [
        el.opts.get("plot").kwargs.get("title")
        for el in obj.traverse(lambda x: x, [hv.QuadMesh])
    ]
    assert hv_titles == ["Jan 2012", "Feb 2012", "Mar 2012"]


def test_shared_depth_still_lifts_to_the_suptitle_when_faceted():
    from ocean_metrics.plot.registry import render

    items = [
        {**_map_item("run_a", NITRATE, 5.0), "depth": "surface"},
        {**_map_item("run_b", NITRATE, 6.0), "depth": "surface"},
        {**_map_item("run_a", SILICATE, 20.0), "depth": "surface"},
        {**_map_item("run_b", SILICATE, 21.0), "depth": "surface"},
    ]
    static = render(_spec(items, cols="variable"), renderer="matplotlib")
    assert static._suptitle.get_text() == "surface"


# -- a member still faceted over time refuses -------------------------------------------


def test_a_member_still_faceted_over_time_refuses(stub_by_variable):
    stub_by_variable(
        {"nitrate": _gridded_map(nt=3), "silicate": _map("silicate", 20.0)}
    )
    with pytest.raises(ValueError, match="no single default"):
        _make_set([NITRATE, SILICATE]).plot()


def test_a_member_still_faceted_over_depth_refuses(stub_by_variable):
    depth = np.array([0.0, 50.0, 100.0])
    lat = np.linspace(20, 30, 8)
    lon = np.linspace(-100, -90, 10)
    faceted = xr.DataArray(
        np.random.default_rng(0).normal(5.0, 1.0, (3, 8, 10)),
        dims=("depth", "lat", "lon"),
        coords={"depth": depth, "lat": lat, "lon": lon},
        name="nitrate",
        attrs={"units": "mmol m-3"},
    )
    stub_by_variable({"nitrate": faceted, "silicate": _map("silicate", 20.0)})
    with pytest.raises(ValueError, match="'depth'=3 standing"):
        _make_set([NITRATE, SILICATE], select={"depth": [0.0, 50.0, 100.0]}).plot()


def test_a_size_one_facet_axis_is_not_a_refusal(stub_by_variable):
    """A bare, unsqueezed size-one time axis (a WOA climatology's own shape) is
    not a standing choice -- it draws fine, the same as a solo ``Field.plot()``
    already treats it (see ``NO_AGGREGATION``'s own docstring).
    """
    stub_by_variable(
        {"nitrate": _gridded_map(nt=1), "silicate": _gridded_map(nt=1)}
    )
    fig = _make_set([NITRATE, SILICATE]).plot()
    from matplotlib.collections import QuadMesh

    panels = fig.axes[:2]
    assert all(
        any(isinstance(c, QuadMesh) for c in ax.collections) for ax in panels
    )


# -- tiles: a web basemap per panel, on by default (see _field_map_grid) ---------------


def test_gets_a_basemap_on_every_panel_by_default_interactively():
    from ocean_metrics.plot.registry import render

    items = [_map_item("run_a", NITRATE, 5.0), _map_item("run_a", SILICATE, 20.0)]
    obj = render(_spec(items), renderer="holoviews")
    kinds = [type(n).__name__ for n in obj.traverse()]
    assert kinds.count("WMTS") == 2, kinds
    assert "Feature" not in kinds, "a redundant offline coastline was also drawn"
    assert "Path" not in kinds, "a redundant offline coastline was also drawn"


def test_tiles_false_is_the_offline_coastline_interactively():
    """Both panels overlay the one coastline ``Path`` the figure built, by identity."""
    from ocean_metrics.plot.registry import render

    items = [_map_item("run_a", NITRATE, 5.0), _map_item("run_a", SILICATE, 20.0)]
    obj = render(_spec(items, tiles=False), renderer="holoviews")
    kinds = [type(n).__name__ for n in obj.traverse()]
    assert "WMTS" not in kinds, kinds
    assert "Feature" not in kinds, kinds
    paths = [n for n in obj.traverse() if type(n).__name__ == "Path"]  # no domain ring
    assert len(paths) == 2, kinds
    assert paths[0] is paths[1], "panels rebuilt the coastline"


def test_static_accepts_tiles_with_a_warning():
    from ocean_metrics.plot.registry import render

    items = [_map_item("run_a", NITRATE, 5.0)]
    with pytest.warns(UserWarning, match="only affect the interactive renderer"):
        render(_spec(items, tiles=True), renderer="matplotlib")


# -- movie() refuses, map-aware ----------------------------------------------------------


def test_movie_refuses_a_map_set_with_a_map_aware_message(stub_by_variable):
    stub_by_variable(
        {"nitrate": _map("nitrate", 5.0), "silicate": _map("silicate", 20.0)}
    )
    with pytest.raises(ValueError, match="nothing to play"):
        _make_set([NITRATE, SILICATE]).movie()


# -- save() -------------------------------------------------------------------------------


def test_fieldset_save_writes_one_figure_for_a_map_set(tmp_path, stub_by_variable):
    from ocean_metrics import outputs

    outputs.set_base(tmp_path)
    try:
        stub_by_variable(
            {"nitrate": _map("nitrate", 5.0), "silicate": _map("silicate", 20.0)}
        )
        paths = _make_set([NITRATE, SILICATE]).save("proj")
        assert paths["figure"].exists()
    finally:
        outputs.set_base(None)


# -- spec registration ---------------------------------------------------------------------


def test_field_map_grid_is_a_registered_family():
    from ocean_metrics.plot.spec import FAMILIES

    assert "field_map_grid" in FAMILIES
