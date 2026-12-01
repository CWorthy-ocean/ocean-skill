"""Tests that the two renderers agree where they claim to.

``renderer="holoviews"`` is documented as the same plot, drawn interactively — so
anything both renderers are supposed to honor (``title``, ``metric_keys``, and
crucially each row's *own* source labels) has to actually reach the output, not
just be accepted and dropped. The per-row labelling case is a regression guard:
the static renderer was fixed for it and the interactive one silently was not, so
every row in an interactive grid carried the *first* row's reference name.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import xarray as xr

from ocean_metrics.plot.registry import render
from ocean_metrics.plot.spec import PlotSpec

# Every test here draws a real figure through one or both renderers -- by far the
# heaviest file in the suite (~120s). Skipped by default (`pytest.ini`'s
# `-m "not slow"`); run explicitly with `pytest -m slow` or `pytest -m ""`.
pytestmark = pytest.mark.slow


def _field(offset: float = 0.0) -> xr.DataArray:
    return xr.DataArray(
        5.0 + offset + np.linspace(0, 1, 80).reshape(8, 10),
        dims=("lat", "lon"),
        coords={"lat": np.linspace(18, 26, 8), "lon": np.linspace(260, 270, 10)},
    )


def _item(standard_name: str, reference: str, row_label: str) -> dict:
    """One spec item shaped exactly as ``Comparison.as_item()`` builds it."""
    test, ref = _field(1.0), _field(0.0)
    return {
        "aligned": {"test": test, "reference": ref, "difference": test - ref},
        "units": "mmol m-3",
        "standard_name": standard_name,
        "metrics": {"bias": 0.125, "rmse": 0.5, "corr": 0.98},
        "labels": ("GOM_bgc", reference),
        "row_label": row_label,
    }


@pytest.fixture
def two_rows():
    """Two rows from *different* reference sources — a real compare() fan-out.

    WOA ships one dataset per variable, so a multi-variable comparison pairs each
    variable with its own reference entry; the rows do not share a label pair.
    """
    return [
        _item("mole_concentration_of_nitrate_in_sea_water", "woa23_nitrate", "nitrate"),
        _item(
            "mole_concentration_of_phosphate_in_sea_water",
            "woa23_phosphate",
            "phosphate",
        ),
    ]


def _holoviews_panel_titles(obj) -> list[str]:
    """Every rendered bokeh figure title, in document order."""
    import holoviews as hv
    from bokeh.plotting import figure

    return [
        f.title.text for f in hv.render(obj, backend="bokeh").select({"type": figure})
    ]


def _matplotlib_panel_titles(fig) -> list[str]:
    return [ax.get_title() for ax in fig.axes if ax.get_title()]


# No top-level ``labels``: ComparisonSet.plot() no longer injects row 0's pair for a
# stacked set, so each row titles itself from its own sources, as a real set does.
_TOP_LEVEL = {"title": "GOM vs WOA"}


def test_the_static_grid(two_rows):
    """Everything one render of a two-row static grid has to get right at once.

    Six claims, all against the same figure — merged into one render because each
    used to build and throw away an identical grid just to check a different part of
    it. Kept as one function, not one assertion, so a failure still says which claim
    broke. The redraw claim goes last: it is the only one that draws the figure again.
    """
    fig = render(
        PlotSpec(family="field_grid", items=two_rows, options=dict(_TOP_LEVEL)),
        renderer="matplotlib",
    )
    # Where the colorbars sit as ``render`` returns the figure, for the redraw claim.
    before = [cax.get_position().frozen() for cax, _ in _colorbar_axes(fig)]
    renderer = fig.canvas.get_renderer()

    # Each row is labelled from its own source, not the first row's.
    titles = _matplotlib_panel_titles(fig)
    assert "woa23_nitrate" in titles
    assert "woa23_phosphate" in titles

    # The left labels stay on the canvas.
    assert _leftmost_label_x(fig) >= 0

    # No axes may report a non-finite tight bbox. One that does is dropped from the
    # *figure's* tight bbox, and then ``bbox_inches="tight"`` — our own ``save=``, and
    # Jupyter's inline backend — crops it out of the picture entirely. That is how a
    # whole column of maps went missing on matplotlib 3.11 while every panel was still
    # being drawn correctly: automatic title placement over a gridline-labelled
    # GeoAxes put the title at y=inf, so its extent was NaN and it poisoned the axes
    # bbox containing it.
    for ax in fig.axes:
        bbox = ax.get_tightbbox(renderer)
        assert np.isfinite([bbox.x0, bbox.y0, bbox.x1, bbox.y1]).all(), (
            f"non-finite tight bbox for the {ax.get_title()!r} panel: {bbox}"
        )
    figure_bbox = fig.get_tightbbox(renderer)
    leftmost = min(ax.get_position().x0 for ax in fig.axes) * fig.get_size_inches()[0]
    assert figure_bbox.x0 <= leftmost, "the tight bbox starts right of the first column"

    # The bar's long axis matches the *maps*, not the cell holding their labelling.
    # ``fig.colorbar(im, ax=...)`` sizes the bar to the gridspec cell, which also holds
    # the title above and the longitude labels below — and a cartopy GeoAxes shrinks
    # itself inside its own slot to keep its aspect on top of that. So the bar overshot
    # the map at both ends, which reads badly for something that is the map's own ruler.
    bars = _colorbar_axes(fig)
    assert len(bars) == 4  # two rows x (shared scale, difference)
    for cax, parents in bars:
        bar, boxes = cax.get_position(), [p.get_position() for p in parents]
        assert bar.y0 == pytest.approx(min(b.y0 for b in boxes), abs=1e-6)
        assert bar.y1 == pytest.approx(max(b.y1 for b in boxes), abs=1e-6)

    # ``pad`` is a fraction of the parent's own width, so it has to be levelled too. A
    # grid row's shared-scale bar is padded off a two-panel span and its difference bar
    # off one panel, which left the far-right bar with roughly half the gap.
    gaps = {
        round(cax.get_position().x0 - max(p.get_position().x1 for p in parents), 9)
        for cax, parents in bars
    }
    assert len(gaps) == 1
    assert gaps.pop() > 0

    # A later draw must not hand placement back to the layout engine. ``savefig`` and
    # Jupyter's inline backend both draw again after we return the figure; with
    # constrained_layout still live, that recomputes the positions and silently undoes
    # the refit.
    fig.canvas.draw()
    after = [cax.get_position().frozen() for cax, _ in _colorbar_axes(fig)]
    for b, a in zip(before, after, strict=True):
        assert (a.y0, a.y1) == pytest.approx((b.y0, b.y1), abs=1e-6)


def test_the_holoviews_grid(two_rows):
    """Everything one render of a two-row interactive grid has to get right at once.

    Five claims, all against the same figure — merged into one render because each
    used to build and throw away an identical grid just to check a different part of
    it. Kept as one function, not one assertion, so a failure still says which claim
    broke.
    """
    import holoviews as hv
    from bokeh.models import Div
    from bokeh.plotting import figure

    out = render(
        PlotSpec(family="field_grid", items=two_rows, options=dict(_TOP_LEVEL)),
        renderer="holoviews",
    )
    titles = _holoviews_panel_titles(out)

    # Regression: row 2 used to inherit row 1's reference name.
    assert any("woa23_nitrate" in t for t in titles)
    assert any("woa23_phosphate" in t for t in titles), (
        f"row 2 lost its own reference label; got {titles}"
    )

    # The static renderer's rotated row label has to survive in some form.
    assert any("nitrate" in t for t in titles)
    assert any("phosphate" in t for t in titles)

    # Metrics reach the interactive title too.
    assert any("bias=0.125" in t for t in titles)

    # The overall title, both renderers.
    divs = list(hv.render(out, backend="bokeh").select({"type": Div}))
    assert any("GOM vs WOA" in (d.text or "") for d in divs)

    # Shared zoom means one shared bokeh Range object, not merely an option set.
    figs = list(hv.render(out, backend="bokeh").select({"type": figure}))
    assert len(figs) == 6
    assert len({id(f.x_range) for f in figs}) == 1
    assert len({id(f.y_range) for f in figs}) == 1


def test_holoviews_metric_keys_selects_which_metrics(two_rows):
    out = render(
        PlotSpec(
            family="field_grid",
            items=two_rows,
            options={**_TOP_LEVEL, "metric_keys": ("corr",)},
        ),
        renderer="holoviews",
    )
    titles = _holoviews_panel_titles(out)
    assert any("corr=0.98" in t for t in titles)
    assert not any("bias" in t for t in titles)


def _grid_item(standard_name, depth, time, reference):
    """A grid row carrying the depth/time an as_item() would, for title tests."""
    it = _item(standard_name, reference, standard_name)
    return {**it, "depth": depth, "time": time}


def test_grid_suptitle_composes_only_what_every_row_shares():
    """The variable/depth/time common to all rows makes the top title; whatever the fan
    varied is already the row label, so it is left out — no duplication, no stray part.
    """
    from ocean_metrics.plot.matplotlib_renderer import grid_suptitle

    n = "mole_concentration_of_nitrate_in_sea_water"
    p = "mole_concentration_of_phosphate_in_sea_water"
    # one row: everything shared
    assert (
        grid_suptitle([_grid_item("chlorophyll", "0-10 m", "2010-01-22", "chl")])
        == "chlorophyll a · 0-10 m · 2010-01-22"
    )
    # variable fan-out: vars differ (they are the row labels), depth+time shared
    assert (
        grid_suptitle(
            [
                _grid_item(n, "surface", "2010-01", "woa_n"),
                _grid_item(p, "surface", "2010-01", "woa_p"),
            ]
        )
        == "surface · 2010-01"
    )
    # depth fan-out: one variable, depths differ (the row labels), time shared
    assert (
        grid_suptitle(
            [
                _grid_item(n, "surface", "2010-01", "woa"),
                _grid_item(n, "50 m", "2010-01", "woa"),
            ]
        )
        == "nitrate · 2010-01"
    )
    # nothing in common → no title at all
    assert (
        grid_suptitle([_grid_item(n, None, None, "a"), _grid_item(p, None, None, "b")])
        == ""
    )
    # a shared region joins depth+time, exactly like them
    region = "45–55°N, 165°E–155°W"
    rows = [
        {**_grid_item(n, "surface", "2010-01", "woa_n"), "region": region},
        {**_grid_item(p, "surface", "2010-01", "woa_p"), "region": region},
    ]
    assert grid_suptitle(rows) == f"surface · 2010-01 · {region}"


def test_a_stacked_grid_draws_the_shared_title_in_both_renderers():
    """A shared depth/time reaches the drawn figure as a suptitle, both renderers."""
    import holoviews as hv
    from bokeh.models import Div

    n = "mole_concentration_of_nitrate_in_sea_water"
    p = "mole_concentration_of_phosphate_in_sea_water"
    items = [
        _grid_item(n, "surface", "2010-01", "woa_n"),
        _grid_item(p, "surface", "2010-01", "woa_p"),
    ]

    fig = render(PlotSpec(family="field_grid", items=items, options={}))
    assert fig._suptitle.get_text() == "surface · 2010-01"

    out = render(
        PlotSpec(family="field_grid", items=items, options={}), renderer="holoviews"
    )
    divs = list(hv.render(out, backend="bokeh").select({"type": Div}))
    assert any("surface · 2010-01" in (d.text or "") for d in divs)


def test_a_grid_with_nothing_shared_still_draws_no_suptitle(two_rows):
    """The default must not invent a title where the rows have no common identity —
    two_rows are different variables with no depth/time, so the grid stays untitled.
    """
    fig = render(PlotSpec(family="field_grid", items=two_rows, options={}))
    assert fig._suptitle is None


def test_a_one_comparison_set_plots_as_a_single_row_not_a_grid(monkeypatch):
    """``compare()`` always returns a set, even of one. A lone comparison should draw as
    a single ``field_row`` — with its ``variable · depth · time`` suptitle — not a
    one-row grid whose only identity is a rotated left-edge label; two or more still
    stack as a grid.
    """
    from ocean_metrics.comparison import ComparisonSet

    class _C:
        family = "field_row"

        def _require_drawable(self):  # ComparisonSet.plot asks each comparison
            pass

        def __init__(self, reference, label):
            self.test_name, self.reference_name, self.label = (
                "second_2wks",
                reference,
                label,
            )

        def metrics(self):  # _flatten keeps only objects with metrics + as_item
            return {"bias": 0.1}

        def as_item(self):
            t, r = _field(1.0), _field(0.0)
            return {
                "aligned": {"test": t, "reference": r, "difference": t - r},
                "standard_name": "chlorophyll",
                "depth": "0-10 m",
                "time": "2010-01-22",
                "units": "milligram m-3",
                "metrics": {"bias": 0.1},
                "labels": (self.test_name, self.reference_name),
            }

    captured = {}

    def fake_render(spec, **_):
        captured["family"] = spec.family
        return spec

    monkeypatch.setattr("ocean_metrics.plot.registry.render", fake_render, raising=True)

    ComparisonSet([_C("chl_gapfree", "chlorophyll a")]).plot(domain=None)
    assert captured["family"] == "field_row"

    ComparisonSet([_C("woa_n", "nitrate"), _C("woa_p", "phosphate")]).plot(domain=None)
    assert captured["family"] == "field_grid"


class _StackedC:
    """A stub comparison for a stacked ``ComparisonSet``: its own reference pair."""

    family = "field_row"
    family_reason = "field"

    def _require_drawable(self):  # ComparisonSet.plot asks each comparison
        pass

    def __init__(self, reference, label):
        self.test_name, self.reference_name, self.label = "GOM_bgc", reference, label

    def metrics(self):  # _flatten keeps only objects with metrics + as_item
        return {"bias": 0.1}

    def as_item(self):
        return _item(
            "mole_concentration_of_nitrate_in_sea_water",
            self.reference_name,
            self.label,
        )


def _stacked_set():
    from ocean_metrics.comparison import ComparisonSet

    return ComparisonSet(
        [
            _StackedC("woa23_nitrate", "nitrate"),
            _StackedC("woa23_phosphate", "phosphate"),
        ]
    )


@pytest.mark.parametrize("renderer", ["matplotlib", "holoviews"])
def test_a_stacked_set_titles_every_row_from_an_explicit_labels(renderer):
    """An explicit ``ComparisonSet.plot(labels=...)`` titles every stacked row.

    It used to be silently ignored on a stacked grid: every item carries its own
    pair, and the renderers preferred it over the top level.
    """
    out = _stacked_set().plot(labels=("A", "B"), domain=None, renderer=renderer)
    titles = (
        _matplotlib_panel_titles(out)
        if renderer == "matplotlib"
        else _holoviews_panel_titles(out)
    )
    assert sum(t == "B" for t in titles) == 2, titles
    assert sum(t.endswith("A") for t in titles) == 2, titles
    assert not any("woa23_" in t for t in titles)


@pytest.mark.parametrize("renderer", ["matplotlib", "holoviews"])
def test_a_stacked_set_without_labels_keeps_each_rows_own_sources(renderer):
    out = _stacked_set().plot(domain=None, renderer=renderer)
    titles = (
        _matplotlib_panel_titles(out)
        if renderer == "matplotlib"
        else _holoviews_panel_titles(out)
    )
    assert any(t == "woa23_nitrate" for t in titles), titles
    assert any(t == "woa23_phosphate" for t in titles), titles


def test_holoviews_grid_can_unlink_pan_and_zoom(two_rows):
    import holoviews as hv
    from bokeh.plotting import figure

    out = render(
        PlotSpec(
            family="field_grid",
            items=two_rows,
            options={**_TOP_LEVEL, "shared_axes": False},
        ),
        renderer="holoviews",
    )
    figs = list(hv.render(out, backend="bokeh").select({"type": figure}))
    assert len({id(f.x_range) for f in figs}) > 1


def test_holoviews_warns_on_static_only_styling(two_rows):
    """Silently absorbing a matplotlib-only kwarg would look like it had applied."""
    with pytest.warns(UserWarning, match="static"):
        render(
            PlotSpec(
                family="field_grid",
                items=two_rows,
                options={**_TOP_LEVEL, "title_kwargs": {"fontsize": 20}},
            ),
            renderer="holoviews",
        )


# ---------------------------------------------------------------- row label placement


def _row_label_gap(fig) -> float:
    """Smallest horizontal gap (px) between a row label and its latitude labels.

    Negative means they overlap. Cartopy's gridline labels are free artists hanging off
    the Gridliner rather than the axes' ytick labels, so they have to be reached through
    ``ax.artists`` — which is also exactly why matplotlib's own label placement cannot
    see them.
    """
    renderer = fig.canvas.get_renderer()
    gaps = []
    for ax in fig.axes:
        label = getattr(ax, "_om_row_label", None)
        if label is None:
            continue
        lefts = [
            text.get_window_extent(renderer).x0
            for artist in ax.artists
            for text in getattr(artist, "left_label_artists", []) or []
            if text.get_visible() and text.get_text()
        ]
        if lefts:
            gaps.append(min(lefts) - label.get_window_extent(renderer).x1)
    return min(gaps) if gaps else float("nan")


@pytest.mark.parametrize("width", [8.5, 3.5])
def test_row_labels_never_overlap_the_latitude_labels(two_rows, width):
    """At *any* figure width — the bug was an offset in axes fraction.

    ``x=-0.18`` is a share of the panel width, but the latitude labels it must clear
    are a fixed text width, so the two scaled differently: the label overlapped by 4px
    at 8.5in and 31px at 3.5in. The offset scales with width and the text does not, so
    the overlap only grows as the figure narrows: those two widths bracket every width
    between them.
    """
    fig = render(
        PlotSpec(family="field_grid", items=two_rows, options={"figsize": (width, 4.4)})
    )
    assert _row_label_gap(fig) > 0


def _leftmost_label_x(fig) -> float:
    """Display x of the leftmost thing drawn beside the maps; < 0 means clipped."""
    from ocean_metrics.plot.matplotlib_renderer import _left_label_artists

    renderer = fig.canvas.get_renderer()
    return min(
        text.get_window_extent(renderer).x0
        for ax in fig.axes
        for text in _left_label_artists(ax)
    )


def test_left_margin_is_refitted_when_the_layout_reserves_none(two_rows):
    """Backstop: recover a left margin too narrow for the labels hanging off it.

    Not reachable through the public API now that the NaN title bbox behind the
    matplotlib 3.11 clipping is fixed at the source (see ``DEFAULT_TITLE_KWARGS``),
    which is why the clipped state has to be staged here by shifting ``rect`` off the
    left edge. Kept because the failure it recovers from is invisible in the numbers
    the renderer reports — the panels are all drawn, and only the labels outboard of
    the leftmost axes go missing.

    ``align_colorbars=False`` only because the colorbar refit stands the layout engine
    down when it is done (see ``_align_colorbars``), and staging this needs an engine
    whose ``rect`` can still be pushed around.
    """
    from ocean_metrics.plot.matplotlib_renderer import _fit_left_margin

    fig = render(
        PlotSpec(
            family="field_grid",
            items=two_rows,
            options={**dict(_TOP_LEVEL), "align_colorbars": False},
        )
    )
    fig.get_layout_engine().set(rect=(-0.08, 0, 1.08, 1))
    fig.canvas.draw()
    assert _leftmost_label_x(fig) < 0, "failed to stage the clipped layout"

    _fit_left_margin(fig)
    assert _leftmost_label_x(fig) >= 0
    assert _row_label_gap(fig) > 0, "the refit must not push labels into each other"


def _colorbar_axes(fig):
    """Every colorbar axes, paired with the panels it describes."""
    return [
        (ax, parents)
        for ax in fig.axes
        if (parents := getattr(ax, "_om_cbar_parents", None))
    ]


def test_row_colorbars_span_their_panels_and_share_one_thickness():
    """The horizontal case: left/right edges, and no fat-bar-next-to-thin-bar.

    A field row pairs one bar over two panels with one over a single panel; sizing
    each one's thickness from its own length and ``aspect`` made the first two and a
    half times fatter than the second.
    """
    test, ref = _field(1.0), _field(0.0)
    aligned = {"test": test, "reference": ref, "difference": test - ref}
    fig = render(
        PlotSpec(
            family="field_row",
            items=[{"aligned": aligned}],
            options={"title": "row", "colorbar_kwargs": {"orientation": "horizontal"}},
        )
    )
    bars = _colorbar_axes(fig)
    assert len(bars) == 2
    for cax, parents in bars:
        bar, boxes = cax.get_position(), [p.get_position() for p in parents]
        assert bar.x0 == pytest.approx(min(b.x0 for b in boxes), abs=1e-6)
        assert bar.x1 == pytest.approx(max(b.x1 for b in boxes), abs=1e-6)
    heights = {round(cax.get_position().height, 9) for cax, _ in bars}
    assert len(heights) == 1


def _row_item(**over):
    """A single-comparison field_row item, shaped as ``Comparison.as_item()`` builds it."""
    test, ref = _field(1.0), _field(0.0)
    return {
        "aligned": {"test": test, "reference": ref, "difference": test - ref},
        "units": "mmol m-3",
        "standard_name": "chlorophyll",
        "depth": "0-10 m",
        "time": "2010-01-22",
        "labels": ("second_2wks", "chl_gapfree"),
        **over,
    }


def _mpl_row(**over):
    item = _row_item(**over)
    return render(PlotSpec(family="field_row", items=[item], options={}))


def _hv_row_title(**over):
    import holoviews as hv
    from bokeh.models import Div

    item = _row_item(**over)
    out = render(
        PlotSpec(family="field_row", items=[item], options={}), renderer="holoviews"
    )
    divs = list(hv.render(out, backend="bokeh").select({"type": Div}))
    return " ".join(d.text or "" for d in divs)


def test_a_single_comparison_row_titles_itself_from_variable_depth_time():
    """A lone row has no left-edge row label (that is field_grid's), so nothing said
    *what* — only which two sources. The suptitle now names variable · depth · time,
    the same spelling a one-field figure gets from field_suptitle, in both renderers.
    """
    expected = "chlorophyll a · 0-10 m · 2010-01-22"
    assert _mpl_row()._suptitle.get_text() == expected
    assert expected in _hv_row_title()


def test_a_box_select_names_the_region_in_the_title_in_both_renderers():
    """A mapview box carries its own label into the suptitle, both renderers."""
    region = "45–55°N, 165°E–155°W"
    expected = f"chlorophyll a · 0-10 m · 2010-01-22 · {region}"
    assert _mpl_row(region=region)._suptitle.get_text() == expected
    assert expected in _hv_row_title(region=region)


def test_an_explicit_row_title_wins_and_an_empty_one_drops_it():
    """The default only fills in when the caller named none — a string still overrides,
    and ``title=""`` suppresses the suptitle outright, in both renderers.
    """
    import holoviews as hv
    from bokeh.models import Div

    item = _row_item()
    spec = PlotSpec(family="field_row", items=[item], options={"title": "my run"})
    assert render(spec)._suptitle.get_text() == "my run"

    dropped = PlotSpec(family="field_row", items=[item], options={"title": ""})
    assert render(dropped)._suptitle is None

    out = render(spec, renderer="holoviews")
    divs = list(hv.render(out, backend="bokeh").select({"type": Div}))
    assert any("my run" in (d.text or "") for d in divs)


def test_a_row_with_no_depth_or_time_titles_from_the_variable_alone():
    """A pair nothing narrowed vertically or in time (or a diagnostic with no vertical
    axis, whose depth as_item drops) still gets the variable, with no stray separator.
    """
    assert _mpl_row(depth=None, time=None)._suptitle.get_text() == "chlorophyll a"


def test_field_row_titles_overrides_by_hand_test_reference_difference():
    """``titles=`` is test/reference/difference, in order; ``None`` keeps the auto one."""
    item = _row_item()
    override = [None, "My Reference", "My Diff"]
    static = _matplotlib_panel_titles(
        render(PlotSpec(family="field_row", items=[item], options={"titles": override}))
    )
    interactive = _holoviews_panel_titles(
        render(
            PlotSpec(family="field_row", items=[item], options={"titles": override}),
            renderer="holoviews",
        )
    )
    assert static == ["test", "My Reference", "My Diff"]
    assert set(interactive) == {"test", "My Reference", "My Diff"}


def test_field_row_titles_wrong_length_lists_the_current_titles_to_copy():
    item = _row_item()
    with pytest.raises(ValueError, match="needs one entry per panel"):
        render(
            PlotSpec(family="field_row", items=[item], options={"titles": ["only one"]})
        )


def test_field_grid_titles_overrides_by_row_major_flat_list(two_rows):
    """A grid of ``n`` rows takes ``3 * n`` entries, row 0's three then row 1's."""
    override = [None, "My Nitrate Ref", None, None, "My Phosphate Ref", None]
    static = _matplotlib_panel_titles(
        render(
            PlotSpec(family="field_grid", items=two_rows, options={"titles": override})
        )
    )
    interactive = _holoviews_panel_titles(
        render(
            PlotSpec(family="field_grid", items=two_rows, options={"titles": override}),
            renderer="holoviews",
        )
    )
    assert static == [
        "GOM_bgc",
        "My Nitrate Ref",
        "difference",
        "GOM_bgc",
        "My Phosphate Ref",
        "difference",
    ]
    assert any(t == "My Nitrate Ref" for t in interactive)
    assert any(t == "My Phosphate Ref" for t in interactive)
    assert not any("woa23_nitrate" in t or "woa23_phosphate" in t for t in interactive)
    # untouched slots keep their own auto title (row_label folded in, interactively)
    assert any("nitrate — GOM_bgc" in t for t in interactive)
    assert any("phosphate — GOM_bgc" in t for t in interactive)


def test_field_grid_titles_wrong_length_lists_the_current_titles_to_copy(two_rows):
    with pytest.raises(ValueError, match="needs one entry per panel"):
        render(
            PlotSpec(
                family="field_grid", items=two_rows, options={"titles": ["only one"]}
            )
        )


def test_a_grid_does_not_borrow_the_single_rows_auto_title(two_rows):
    """The auto suptitle is the *single* row's: a grid names its variable down each
    row's left edge and carries one title up top, so per-row titling must not leak in.
    Only the one overall title the caller passed should appear, once.
    """
    import holoviews as hv
    from bokeh.models import Div

    out = render(
        PlotSpec(family="field_grid", items=two_rows, options=dict(_TOP_LEVEL)),
        renderer="holoviews",
    )
    texts = [
        d.text or "" for d in hv.render(out, backend="bokeh").select({"type": Div})
    ]
    assert sum("GOM vs WOA" in t for t in texts) == 1
    assert not any("·" in t for t in texts), "no row grew its own variable·depth title"


def test_colorbar_alignment_can_be_turned_off(two_rows):
    """``row_height`` is staged loose on purpose, and that is worth explaining.

    ``fig.colorbar(ax=...)`` sizes a bar to the gridspec *cell*, so the overshoot this
    checks for exists only insofar as the cell is taller than the panel inside it. Rows
    used to carry ~0.9in of slack each (a miscalibrated ``ROW_OVERHEAD`` -- see
    ``typography``), which is where that headroom came from. With rows sized to what
    they need, an un-refitted bar lands flush and the overshoot measures exactly zero.

    So the loose row is what makes the *absence* of the refit observable. The refit
    still matters at any row height: it equalises bar thickness across a row, and
    follows the way a fixed-aspect GeoAxes shrinks inside its own slot.
    """
    fig = render(
        PlotSpec(
            family="field_grid",
            items=two_rows,
            options={**dict(_TOP_LEVEL), "align_colorbars": False, "row_height": 2.6},
        )
    )
    bars = _colorbar_axes(fig)
    assert bars, "the parent bookkeeping is recorded either way"
    assert any(
        cax.get_position().y1 > max(p.get_position().y1 for p in parents) + 1e-3
        for cax, parents in bars
    ), "without the refit the bar should still overshoot its panels"


def test_row_labels_are_not_bold(two_rows):
    fig = render(PlotSpec(family="field_grid", items=two_rows, options={}))
    labels = [
        ax._om_row_label
        for ax in fig.axes
        if getattr(ax, "_om_row_label", None) is not None
    ]
    assert labels
    assert all(lbl.get_weight() == "normal" for lbl in labels)


def test_row_label_styling_is_still_overridable(two_rows):
    fig = render(
        PlotSpec(
            family="field_grid",
            items=two_rows,
            options={"row_label_kwargs": {"weight": "bold", "fontsize": 11}},
        )
    )
    label = next(
        ax._om_row_label
        for ax in fig.axes
        if getattr(ax, "_om_row_label", None) is not None
    )
    assert label.get_weight() == "bold"
    assert label.get_fontsize() == 11
    assert _row_label_gap(fig) > 0, "a bigger label must still clear the ticks"


# --- skill_map: one panel per metric, in both renderers ------------------------------
#
# Structurally the opposite of a facet grid on the one point that matters: those panels
# share a colour scale because they are one quantity at different times, while these
# cannot, being different quantities entirely. So the assertions below are the mirror
# images of test_facet.py's — one bar per panel, no two panels on one scale.

_SKILL_METRICS = ("bias", "crmsd", "corr", "sigma_ratio")


def _skill_dataset(names=_SKILL_METRICS, offset: float = 0.0) -> xr.Dataset:
    """One 2-D map per metric, with the sign and range each metric really has."""
    shape = (8, 10)
    ramp = np.linspace(0, 1, 80).reshape(shape)
    values = {
        # genuinely signed, or the symmetric-limits assertion cannot fail
        "bias": (ramp - 0.5) * 2.0 + offset,
        "crmsd": ramp * 1.5 + 0.1,  # strictly positive
        "corr": 0.6 + 0.35 * ramp,  # a realistic band well inside (-1, 1)
        "sigma_ratio": 0.7 + 0.6 * ramp,
        "rmse": ramp * 2.0 + 0.2,
        "n": np.round(ramp * 20 + 4),
    }
    units = {"bias": "mmol m-3", "crmsd": "mmol m-3", "rmse": "mmol m-3", "n": "count"}
    return xr.Dataset(
        {
            name: _field(0.0)
            .copy(data=values[name])
            .assign_attrs(units=units.get(name, ""))
            for name in names
        }
    )


def _skill_item(row_label: str = "nitrate", offset: float = 0.0) -> dict:
    """One spec item shaped as ``Comparison.as_item()`` builds it for a scored pair."""
    return {
        "skill": _skill_dataset(offset=offset),
        "metric_names": _SKILL_METRICS,
        "metrics": {
            "bias": 0.125,
            "crmsd": 0.5,
            "corr": 0.98,
            "sigma_ratio": 1.1,
            "weighted": True,
        },
        "units": "mmol m-3",
        "standard_name": "mole_concentration_of_nitrate_in_sea_water",
        "labels": ("GOM_bgc", "modis_chl"),
        "row_label": row_label,
    }


@pytest.fixture
def skill_item():
    return _skill_item()


def _skill_spec(items, **options):
    return PlotSpec(
        family="skill_map",
        items=items if isinstance(items, list) else [items],
        options=options,
    )


def test_skill_map_draws_the_same_panels_in_both_renderers(skill_item):
    """The parity contract: same panels, same titles, whichever backend drew them.

    Compared as sets because bokeh's document order is its own business (see
    ``test_facet.py``); the *count* and the *names* are what both renderers owe.
    """
    static = _matplotlib_panel_titles(render(_skill_spec(skill_item)))
    interactive = _holoviews_panel_titles(
        render(_skill_spec(skill_item), renderer="holoviews")
    )
    assert static == list(_SKILL_METRICS)
    assert len(interactive) == len(_SKILL_METRICS)
    assert {title.split(" (")[0] for title in interactive} == set(_SKILL_METRICS)


def test_skill_map_draws_a_single_metric_panel(skill_item):
    """One item, one requested metric collapses ``_skill_map`` to a single panel.

    Same underlying bug as the single-map facet case: with exactly one panel,
    ``layout`` stays a bare Overlay rather than becoming a Layout, and ``.cols()``
    / ``hv.opts.Layout`` only apply to the latter.
    """
    interactive = _holoviews_panel_titles(
        render(
            _skill_spec(skill_item, metric_names=("bias",)),
            renderer="holoviews",
        )
    )
    assert len(interactive) == 1


def test_skill_map_titles_overrides_one_metric_and_keeps_others(skill_item):
    """One item titles every panel, so ``titles=`` covers all of ``_SKILL_METRICS``."""
    override = [None, "My CRMSD", None, None]
    static = _matplotlib_panel_titles(render(_skill_spec(skill_item, titles=override)))
    interactive = _holoviews_panel_titles(
        render(_skill_spec(skill_item, titles=override), renderer="holoviews")
    )
    assert static == ["bias", "My CRMSD", "corr", "sigma_ratio"]
    assert "My CRMSD" in interactive
    assert any(t.startswith("bias (") for t in interactive), "untouched slots keep auto"


def test_skill_map_titles_wrong_length_lists_the_current_titles_to_copy(skill_item):
    with pytest.raises(ValueError, match="needs one entry per panel"):
        render(_skill_spec(skill_item, titles=["only one"]))


def _holoviews_suptitle(obj) -> str:
    return obj.opts.get("plot").kwargs.get("title", "")


def test_skill_map_names_the_variable_in_its_suptitle_in_both_renderers(skill_item):
    """Panels name the metrics, rows the depth; nothing said which variable."""
    spec = _skill_spec(skill_item)
    assert render(spec)._suptitle.get_text() == "nitrate"
    assert _holoviews_suptitle(render(spec, renderer="holoviews")) == "nitrate"

    stacked = _skill_spec([_skill_item("surface"), _skill_item("200 m", offset=0.4)])
    assert render(stacked)._suptitle.get_text() == "nitrate"
    assert _holoviews_suptitle(render(stacked, renderer="holoviews")) == "nitrate"


def test_skill_map_suptitle_adds_the_depth_only_for_a_lone_comparison():
    item = _skill_item()
    item["depth"] = "200 m"
    spec = _skill_spec(item)
    assert render(spec)._suptitle.get_text() == "nitrate · 200 m"
    assert _holoviews_suptitle(render(spec, renderer="holoviews")) == "nitrate · 200 m"


def test_skill_map_suptitle_is_left_off_for_mixed_variables_and_an_explicit_title():
    other = _skill_item("oxygen")
    other["standard_name"] = (
        "mole_concentration_of_dissolved_molecular_oxygen_in_sea_water"
    )
    mixed = _skill_spec([_skill_item(), other])
    assert render(mixed)._suptitle is None
    assert _holoviews_suptitle(render(mixed, renderer="holoviews")) == ""
    for title in ("", "My title"):
        spec = _skill_spec(_skill_item(), title=title)
        assert (getattr(render(spec)._suptitle, "get_text", lambda: "")()) == title
        assert _holoviews_suptitle(render(spec, renderer="holoviews")) == title


def test_the_overall_value_reaches_the_static_corner_box(skill_item):
    """The map and the single number are one statistic at two resolutions."""
    fig = render(_skill_spec(skill_item))
    boxes = {
        ax.get_title(): ax._om_metrics_text.get_text()
        for ax in fig.axes
        if getattr(ax, "_om_metrics_text", None) is not None
    }
    assert boxes["bias"] == "bias=0.125"
    assert boxes["corr"] == "corr=0.98"
    assert len(boxes) == len(_SKILL_METRICS), "every panel is annotated"


def test_the_overall_value_reaches_the_interactive_title(skill_item):
    titles = _holoviews_panel_titles(
        render(_skill_spec(skill_item), renderer="holoviews")
    )
    assert "bias (0.125)" in titles
    assert "corr (0.98)" in titles


def test_the_weighted_flag_is_never_rendered_as_a_number(skill_item):
    """``isinstance(True, int)`` is True, so a naive numeric test would print it."""
    item = {**skill_item, "metric_names": ("bias", "weighted")}
    with pytest.raises(ValueError, match="no pointwise map"):
        render(_skill_spec(item, metric_names=("bias", "weighted")))


def test_skill_map_draws_one_colorbar_per_panel(skill_item):
    """The inverse of ``field_facet``'s single shared bar, and the reason why.

    Bias in mmol m-3 and a dimensionless correlation have no shared scale to have, so
    each panel carries its own — and each bar describes exactly one panel.
    """
    fig = render(_skill_spec(skill_item))
    bars = _colorbar_axes(fig)
    assert len(bars) == len(_SKILL_METRICS)
    assert all(len(parents) == 1 for _, parents in bars)


def test_no_two_metric_panels_share_a_colour_scale(skill_item):
    """And each metric's limits are its own: pinned, symmetric or fixed as it needs."""
    from matplotlib.collections import QuadMesh

    fig = render(_skill_spec(skill_item))
    norms = {}
    for ax in fig.axes:
        if not ax.get_title():
            continue
        mesh = next(c for c in ax.collections if isinstance(c, QuadMesh))
        norms[ax.get_title()] = (mesh.norm.vmin, mesh.norm.vmax)
    assert len(norms) == len(_SKILL_METRICS), "one scale per metric panel"
    # Each scale follows its own metric's rule, checked below. Two can still coincide
    # in value now that automatic limits read round -- this bias spans about ±0.98,
    # which reads ±1, correlation's own fixed scale -- without sharing anything.
    from ocean_metrics.plot._colorbar import round_limits

    bias = np.asarray(_skill_dataset()["bias"])
    spread = float(np.percentile(np.abs(bias), 98))
    rounded = round_limits(-spread, spread, log=False)[1]
    assert norms["bias"][1] == pytest.approx(rounded)
    assert norms["crmsd"][0] == 0.0, "a magnitude's zero is pinned"
    assert norms["bias"][0] == pytest.approx(-norms["bias"][1]), "bias is symmetric"
    assert norms["corr"] == (-1.0, 1.0), "correlation has an absolute scale"
    assert sum(norms["sigma_ratio"]) == pytest.approx(2.0), "the ratio centres on 1"


def test_units_go_on_each_panels_own_colorbar_not_its_title(skill_item):
    fig = render(_skill_spec(skill_item))
    labels = {}
    for cax, parents in _colorbar_axes(fig):
        labels[parents[0].get_title()] = cax.get_ylabel() or cax.get_xlabel()
    assert labels["bias"] == "[mmol/m³]"
    assert labels["corr"] == "", "a correlation has no units to print"
    assert all("mmol" not in title for title in labels), "and no title repeats them"


@pytest.mark.parametrize("renderer", ["matplotlib", "holoviews"])
def test_metric_names_selects_and_orders_the_panels(skill_item, renderer):
    spec = _skill_spec(skill_item, metric_names=("corr", "bias"))
    drawn = render(spec, renderer=renderer)
    titles = (
        _matplotlib_panel_titles(drawn)
        if renderer == "matplotlib"
        else [t.split(" (")[0] for t in _holoviews_panel_titles(drawn)]
    )
    assert len(titles) == 2
    assert set(titles) == {"corr", "bias"}


@pytest.mark.parametrize("renderer", ["matplotlib", "holoviews"])
def test_a_metric_that_was_never_computed_is_refused(skill_item, renderer):
    """Dropping the panel would be invisible: three maps look like three maps."""
    with pytest.raises(ValueError) as excinfo:
        render(_skill_spec(skill_item, metric_names=("bias", "mae")), renderer=renderer)
    message = str(excinfo.value)
    assert "mae" in message
    assert "metrics=" in message, "the data-layer knob has to be named"


def test_metric_keys_is_not_a_skill_map_option(skill_item):
    """One metric per panel leaves nothing for the corner box to select."""
    with pytest.raises(TypeError) as excinfo:
        render(_skill_spec(skill_item, metric_keys=("bias",)))
    assert "metric_names" in str(excinfo.value), "and the right option is named"


def test_several_comparisons_become_rows_of_metrics(skill_item):
    items = [_skill_item("nitrate"), _skill_item("phosphate", offset=0.4)]
    fig = render(_skill_spec(items))
    titles = _matplotlib_panel_titles(fig)
    assert titles == list(_SKILL_METRICS), "titled once, on the top row"
    labels = [
        ax._om_row_label.get_text()
        for ax in fig.axes
        if getattr(ax, "_om_row_label", None) is not None
    ]
    assert labels == ["nitrate", "phosphate"]
    assert len(_colorbar_axes(fig)) == 2 * len(_SKILL_METRICS)


# --- skill_map: shared_limits and layout='columns' ------------------------------------


def test_shared_limits_pools_one_scale_per_metric_across_rows():
    """Two rows of the *same* metric drawn on one scale, unlike the unshared default.

    ``offset`` on the second item shifts its bias values well outside the first
    item's own range, so an independent-per-row scale (the default) would give the
    two rows different limits — the property this test would otherwise miss.
    """
    from matplotlib.collections import QuadMesh

    items = [_skill_item("nitrate"), _skill_item("phosphate", offset=5.0)]
    fig = render(_skill_spec(items, shared_limits=True))
    norms_by_title = {}
    for ax in fig.axes:
        if not ax.get_title():
            continue
        mesh = next(c for c in ax.collections if isinstance(c, QuadMesh))
        norms_by_title.setdefault(ax.get_title(), set()).add(
            (mesh.norm.vmin, mesh.norm.vmax)
        )
    for title, norms in norms_by_title.items():
        assert len(norms) == 1, f"{title!r} rows must share one scale, got {norms}"
    # one bar per metric (spanning both rows), not one per panel
    assert len(_colorbar_axes(fig)) == len(_SKILL_METRICS)
    assert all(len(parents) == 2 for _, parents in _colorbar_axes(fig))


def test_shared_limits_defaults_to_off_and_leaves_a_single_item_unaffected(skill_item):
    """The default (independent scales) is exactly ``test_several_comparisons_...``'s
    behaviour; a single item has no other row to share with either way.
    """
    fig = render(_skill_spec(skill_item, shared_limits=True))
    assert len(_colorbar_axes(fig)) == len(_SKILL_METRICS)
    assert all(len(parents) == 1 for _, parents in _colorbar_axes(fig))


def test_layout_columns_transposes_comparisons_and_metrics_static():
    """``layout='columns'`` puts comparisons across, metrics down (matplotlib)."""
    items = [_skill_item("nitrate"), _skill_item("phosphate", offset=0.4)]
    spec = _skill_spec(items, metric_names=("bias", "corr"), layout="columns")
    fig = render(spec)
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles == ["nitrate", "phosphate"], (
        "the comparison label titles only the top row (bias); the second row "
        "(corr) repeats no title, exactly as a metric title repeats no row "
        "label in the default 'rows' layout"
    )
    row_labels = [
        ax._om_row_label.get_text()
        for ax in fig.axes
        if getattr(ax, "_om_row_label", None) is not None
    ]
    assert row_labels == ["bias", "corr"], "metrics now label the left edge"


def test_layout_columns_transposes_comparisons_and_metrics_interactive():
    """The interactive twin: same transpose, checked on the ``hv.Layout`` itself.

    Bokeh's own rendered figure order is not a contract this package makes (see
    ``test_skill_map_draws_the_same_panels_in_both_renderers``, compared as sets for
    exactly that reason) — but the ``hv.Layout``'s own append order is, since
    ``.cols()`` groups it into rows of that length in the order panels were combined.
    Calling ``_skill_map`` directly (rather than through the full ``render()``
    dispatch) reaches that object before anything discards the order.
    """
    import holoviews as hv

    from ocean_metrics.plot.holoviews_renderer import _skill_map

    items = [_skill_item("nitrate"), _skill_item("phosphate", offset=0.4)]
    result = _skill_map(items, metric_names=("bias", "corr"), layout="columns")
    titles = []
    for k in result.keys():
        el = result[k]
        # geo=True (the default) always wraps the mesh in a coastline Overlay, even
        # with no domain outline of its own -- unwrap to the mesh for its title.
        mesh = (
            next(v for v in el if isinstance(v, hv.QuadMesh))
            if isinstance(el, hv.Overlay)
            else el
        )
        titles.append(mesh.opts.get(group="plot").kwargs["title"])
    # comparisons vary fastest: nitrate-bias, phosphate-bias, nitrate-corr, phosphate-corr
    assert [t.split(" (")[0] for t in titles] == [
        "nitrate — bias",
        "phosphate — bias",
        "nitrate — corr",
        "phosphate — corr",
    ]


def test_layout_rejects_an_unknown_value(skill_item):
    with pytest.raises(ValueError, match="layout="):
        render(_skill_spec(skill_item, layout="diagonal"))


def test_ncols_disagreeing_with_layout_columns_is_refused():
    items = [_skill_item("nitrate"), _skill_item("phosphate")]
    with pytest.raises(ValueError, match="layout='columns'"):
        render(_skill_spec(items, layout="columns", ncols=5))


def test_skill_map_panels_are_not_squeezed(skill_item):
    """Catches the one sizing mistake nothing else here would notice.

    ``facet_figsize`` defaults to ``FACET_PANEL_W_FRACTION`` (0.88), the allowance for
    a grid whose panels *share* one colorbar and so have nothing beside them. A bar in
    every cell needs ``PANEL_W_FRACTION`` (0.72), and every other assertion in this file
    passes either way — the maps are simply smaller.
    """
    from ocean_metrics.plot.typography import PANEL_W_FRACTION

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # _warn_if_cramped must not fire
        # ...but a library's own deprecation is not what this checks: cmocean 3.0.3,
        # imported lazily on this first draw, trips matplotlib 3.11's ListedColormap(N=)
        # deprecation.
        warnings.simplefilter("ignore", DeprecationWarning)
        fig = render(_skill_spec(skill_item))
    fig.canvas.draw()
    fig_w = fig.get_size_inches()[0]
    panels = [ax for ax in fig.axes if ax.get_title()]
    ncols = len({round(ax.get_position().x0, 3) for ax in panels})
    widest = max(ax.get_position().width for ax in panels) * fig_w
    assert widest >= 0.9 * PANEL_W_FRACTION * fig_w / ncols


# ------------------------------------------------------- misplaced styling options


def test_a_nested_styling_key_at_the_top_level_says_where_it_belongs(two_rows):
    """``label_size`` is a real colorbar key, so "unexpected keyword" is not enough.

    Python's own message names the key and stops, which leaves the user guessing that
    the option is valid but one level down.
    """
    with pytest.raises(TypeError, match=r"colorbar_kwargs"):
        render(PlotSpec(family="field_grid", items=two_rows, options={"label_size": 9}))


def test_an_option_with_no_home_is_still_rejected_clearly(two_rows):
    with pytest.raises(TypeError, match=r"not an option of field_grid"):
        render(PlotSpec(family="field_grid", items=two_rows, options={"colour": "red"}))


def test_the_error_lists_what_is_accepted(two_rows):
    with pytest.raises(TypeError, match=r"accepts:.*colorbar_kwargs"):
        render(PlotSpec(family="field_grid", items=two_rows, options={"label_size": 9}))


def test_correctly_nested_options_are_accepted(two_rows):
    """The fix the error suggests has to actually work."""
    fig = render(
        PlotSpec(
            family="field_grid",
            items=two_rows,
            options={"colorbar_kwargs": {"label_size": 9, "pad": 0.05}},
        )
    )
    assert fig is not None


def test_the_interactive_renderer_warns_instead_of_swallowing(two_rows):
    """It takes **_, so the same typo would error statically and vanish here."""
    with pytest.warns(UserWarning, match=r"colorbar_kwargs"):
        render(
            PlotSpec(family="field_grid", items=two_rows, options={"label_size": 9}),
            renderer="holoviews",
        )


# --- size= / zoom= reach the interactive renderer too --------------------------------
#
# ``size``/``zoom`` are inches statically, which bokeh has no notion of, so they arrive
# as a ratio against the page and scale the frame in pixels (``_canvas_factor``). Every
# interactive family takes ``**_``, so one that simply forgot to name them absorbed them
# in silence and drew the default size — accepted, dropped, no warning, no clue.


def _hv_frame_widths(obj) -> list[int]:
    """Every rendered bokeh figure's frame width, in CSS pixels.

    ``getattr(obj, "object", obj)`` unwraps the ``pn.pane.HoloViews`` the movie families
    return for their widget (see ``tests/test_movie.py::_hv``); every other family hands
    back the bare holoviews object already.
    """
    import holoviews as hv
    from bokeh.plotting import figure

    plot = hv.render(getattr(obj, "object", obj), backend="bokeh")
    return [f.frame_width for f in plot.select({"type": figure}) if f.frame_width]


def _facet_field() -> xr.DataArray:
    """Build a four-period field: the payload the facet families take."""
    times = xr.date_range("2012-01-01", periods=4, freq="MS")
    base = _field(0.0)
    return xr.concat([base + i for i in range(4)], dim="time").assign_coords(time=times)


def _section_field() -> xr.DataArray:
    """Build a small fixed-depth section: the payload the section family takes."""
    n_along, n_z = 12, 6
    along = np.linspace(0.0, 220.0, n_along)
    lon = np.linspace(260.0, 262.0, n_along)
    lat = np.linspace(20.0, 21.0, n_along)
    z = -np.array([0, 10, 25, 50, 100, 200], dtype="float64")  # negative-down
    values = 5.0 + np.linspace(0, 1, n_z * n_along).reshape(n_z, n_along)
    return xr.DataArray(
        values,
        dims=("z", "along"),
        coords={
            "z": ("z", z),
            "along": ("along", along),
            "lon": ("along", lon),
            "lat": ("along", lat),
        },
    )


def _time_depth_field() -> xr.DataArray:
    """Build a small, dense (time, depth) point field -- the payload the
    time_depth family takes; dense enough that default_mark picks "pcolormesh",
    the mesh path shared with every other geographic family via _quadmesh.
    """
    time = xr.date_range("2020-01-01", periods=5, freq="MS")
    depth = np.array([0.0, 10.0, 25.0])
    values = 5.0 + np.linspace(0, 1, time.size * depth.size).reshape(
        time.size, depth.size
    )
    return xr.DataArray(
        values,
        dims=("time", "depth"),
        coords={"time": time, "depth": depth, "lon": -144.0, "lat": 50.0},
        name="nitrate",
        attrs={"units": "mmol m-3"},
    )


def _section_row_item() -> dict:
    """One section_row spec item: what a section comparison's ``as_item()`` builds.

    Reuses :func:`_section_field`'s fixed-depth (z, along) shape for all three
    lanes -- a comparison section is always fixed-z (see
    :func:`ocean_metrics.plot.section.prepare_section_row`), the same shape the
    model-only ``section`` family's own item carries under ``"field"`` instead of
    a test/reference/difference trio under ``"aligned"``.
    """
    test = _section_field()
    reference = test + 0.5
    return {
        "aligned": {
            "test": test,
            "reference": reference,
            "difference": test - reference,
        },
        "units": "mmol m-3",
        "standard_name": None,
        "depth": None,
        "time": None,
        "metrics": {"bias": 0.125, "rmse": 0.5, "corr": 0.98},
        "labels": ("GOM_bgc", "woa23"),
    }


def _time_depth_row_item(
    reference: str = "woa23", row_label: str | None = None
) -> dict:
    """One time_depth_row spec item: what a pooled ``timeSeriesProfile``
    comparison's own ``as_item()`` builds (see
    ``Comparison.is_time_depth``/``Comparison.plot``).

    Reuses :func:`_time_depth_field`'s dense (time, depth) point shape for all
    three lanes -- a real comparison's own pair keeps whatever raggedness the
    station has, but a small dense fixture here is enough to draw all three
    panels (and :func:`~ocean_metrics.plot.time_depth.default_mark`'s own
    "pcolormesh" choice) without also exercising the scatter branch, which the
    dedicated ``tests/test_tsp_end_to_end.py`` plotting tests already check
    against a genuinely ragged station.

    ``reference``/``row_label`` are overridable so a two-item grid (see
    ``two_time_depth_rows``) can build rows a test can tell apart -- a real
    ``compare()`` fan-out across stations pairs each with its own reference name
    and row label the same way :func:`_item` does for ``field_grid``'s rows.
    """
    test = _time_depth_field()
    ref = test + 0.5
    return {
        "aligned": {"test": test, "reference": ref, "difference": test - ref},
        "units": "mmol m-3",
        "standard_name": "mole_concentration_of_nitrate_in_sea_water",
        "depth": None,
        "time": None,
        "metrics": {"bias": 0.125, "rmse": 0.5, "corr": 0.98},
        "labels": ("GOM_bgc", reference),
        "row_label": row_label,
    }


def _xy_items() -> list[dict]:
    """Build the items of one XY panel: a model cloud and a profile.

    Hand-made in the shape ``XY._items()`` builds (see ``PlotSpec``); ``density`` stays
    off wherever this is used, since ``hv.Contours`` is an ``hv.Path`` and the
    no-domain checks below count those.
    """
    from tests.test_xy_holoviews import _ts_items

    return _ts_items(members=("ROMS", "WOA23"))


@pytest.fixture
def two_time_depth_rows():
    """Two time_depth_row rows from *different* stations -- a real compare()
    fan-out's shape (see ``two_rows``, the ``field_grid`` analogue).
    """
    return [
        _time_depth_row_item("station_hv1", "HV1"),
        _time_depth_row_item("station_hv2", "HV2"),
    ]


def test_matplotlib_time_depth_grid_labels_each_row_from_its_own_source(
    two_time_depth_rows,
):
    fig = render(
        PlotSpec(family="time_depth_row", items=two_time_depth_rows, options={}),
    )
    titles = _matplotlib_panel_titles(fig)
    assert "station_hv1" in titles
    assert "station_hv2" in titles


def test_the_holoviews_time_depth_grid(two_time_depth_rows):
    """The ``time_depth_row`` analogue of ``test_the_holoviews_grid``: per-row
    reference names, row labels and metrics all have to survive stacking, the
    same claims that regression guard makes for ``field_grid``.
    """
    import holoviews as hv
    from bokeh.plotting import figure

    out = render(
        PlotSpec(family="time_depth_row", items=two_time_depth_rows, options={}),
        renderer="holoviews",
    )
    titles = _holoviews_panel_titles(out)

    assert any("station_hv1" in t for t in titles)
    assert any("station_hv2" in t for t in titles), (
        f"row 2 lost its own reference label; got {titles}"
    )
    assert any("HV1" in t for t in titles)
    assert any("HV2" in t for t in titles)
    assert any("bias=0.125" in t for t in titles)

    figs = list(hv.render(out, backend="bokeh").select({"type": figure}))
    assert len(figs) == 6


def test_matplotlib_stacked_section_row_labels_each_row_from_its_own_source():
    """The ``section_row`` analogue of the ``time_depth_row`` grid test above."""
    items = [
        {**_section_row_item(), "labels": ("GOM_bgc", ref), "row_label": row}
        for ref, row in (("woa_a", "A"), ("woa_b", "B"))
    ]
    fig = render(PlotSpec(family="section_row", items=items, options={}))
    titles = _matplotlib_panel_titles(fig)
    assert "woa_a" in titles
    assert "woa_b" in titles
    row_labels = {
        ax._om_row_label.get_text() for ax in fig.axes if hasattr(ax, "_om_row_label")
    }
    assert row_labels == {"A", "B"}


def test_the_holoviews_stacked_section_row_keeps_each_rows_labels_and_metrics():
    import holoviews as hv
    from bokeh.plotting import figure

    items = [
        {**_section_row_item(), "labels": ("GOM_bgc", ref), "row_label": row}
        for ref, row in (("woa_a", "A"), ("woa_b", "B"))
    ]
    out = render(
        PlotSpec(family="section_row", items=items, options={}), renderer="holoviews"
    )
    titles = _holoviews_panel_titles(out)
    assert any("woa_a" in t for t in titles)
    assert any("woa_b" in t for t in titles)
    assert any(t.startswith("A — ") for t in titles)
    assert any(t.startswith("B — ") for t in titles)
    assert any("bias=0.125" in t for t in titles)
    figs = list(hv.render(out, backend="bokeh").select({"type": figure}))
    assert len(figs) == 6


@pytest.mark.parametrize("renderer", ["matplotlib", "holoviews"])
@pytest.mark.parametrize("family", ["time_depth_row", "section_row"])
def test_an_explicit_labels_overrides_every_stacked_rows_own_pair(
    family, renderer, two_time_depth_rows
):
    """The top-level ``labels=`` beats the pair each stacked row carries.

    Both stacked row families, both renderers; the per-row pair is only the default.
    """
    if family == "time_depth_row":
        items = two_time_depth_rows
    else:
        items = [
            {**_section_row_item(), "labels": ("GOM_bgc", ref), "row_label": row}
            for ref, row in (("woa_a", "A"), ("woa_b", "B"))
        ]
    out = render(
        PlotSpec(family=family, items=items, options={"labels": ("X", "Y")}),
        renderer=renderer,
    )
    titles = (
        _matplotlib_panel_titles(out)
        if renderer == "matplotlib"
        else _holoviews_panel_titles(out)
    )
    assert sum(t == "Y" for t in titles) == 2, titles
    assert sum(t.endswith("X") for t in titles) == 2, titles
    assert not any(("station_hv" in t) or ("woa_" in t) for t in titles)


_INTERACTIVE_FAMILIES = {
    "field_row": lambda: [
        _item("mole_concentration_of_nitrate_in_sea_water", "woa", "n")
    ],
    "field_grid": lambda: [
        _item("mole_concentration_of_nitrate_in_sea_water", "woa", "n")
    ],
    "skill_map": lambda: [_skill_item()],
    "section": lambda: [
        {
            "field": _section_field(),
            "units": "mmol m-3",
            "standard_name": None,
            "depth": None,
            "label": "GOM_bgc",
        }
    ],
    "section_row": lambda: [_section_row_item()],
    # A stacked form is a different code path from the single one (a grid function
    # of its own in each renderer), so it gets its own entry: "family[stacked]" is the
    # family "family" given several items, see _family_of.
    "section[stacked]": lambda: [
        {
            "field": _section_field(),
            "units": "mmol m-3",
            "standard_name": None,
            "depth": None,
            "label": label,
        }
        for label in ("GOM_bgc", "GOM_other")
    ],
    "section_row[stacked]": lambda: [
        {**_section_row_item(), "row_label": label} for label in ("A", "B")
    ],
    "field_facet": lambda: [
        {
            "field": _facet_field(),
            "facet_dim": "time",
            "units": "mmol m-3",
            "standard_name": None,
        }
    ],
    "facet_movie": lambda: [
        {
            "field": _facet_field(),
            "facet_dim": "time",
            "units": "mmol m-3",
            "standard_name": None,
        }
    ],
    "field_movie": lambda: [
        {
            **_item("mole_concentration_of_nitrate_in_sea_water", "woa", "n"),
            "frame_label": "Jan 2012",
        },
        {
            **_item("mole_concentration_of_nitrate_in_sea_water", "woa", "n"),
            "frame_label": "Feb 2012",
        },
    ],
    "time_depth": lambda: [
        {
            "field": _time_depth_field(),
            "units": "mmol m-3",
            "standard_name": "mole_concentration_of_nitrate_in_sea_water",
            "label": "GOM_bgc",
        }
    ],
    "time_depth_row": lambda: [_time_depth_row_item()],
    "XY": _xy_items,
}


def _family_of(key: str) -> str:
    """Return the family a ``_INTERACTIVE_FAMILIES`` key stands for.

    ``"section[stacked]"`` is the ``section`` family handed several items.
    """
    return key.split("[")[0]


@pytest.mark.parametrize("family", sorted(_INTERACTIVE_FAMILIES))
def test_zoom_grows_the_interactive_frame_in_every_family(family):
    """A family that forgets to name ``zoom`` absorbs it into ``**_``, silently."""
    items = _INTERACTIVE_FAMILIES[family]()
    family = _family_of(family)
    plain = _hv_frame_widths(
        render(PlotSpec(family=family, items=items), renderer="holoviews")
    )
    zoomed = _hv_frame_widths(
        render(
            PlotSpec(family=family, items=items, options={"zoom": 2.0}),
            renderer="holoviews",
        )
    )
    assert plain and len(zoomed) == len(plain), family
    assert all(z > p for z, p in zip(zoomed, plain, strict=True)), (
        f"{family}: zoom= was accepted and dropped ({plain} -> {zoomed})"
    )


@pytest.mark.parametrize("family", sorted(_INTERACTIVE_FAMILIES))
def test_a_named_canvas_reaches_the_interactive_frame_too(family):
    items = _INTERACTIVE_FAMILIES[family]()
    family = _family_of(family)
    page = _hv_frame_widths(
        render(
            PlotSpec(family=family, items=items, options={"size": "page"}),
            renderer="holoviews",
        )
    )
    column = _hv_frame_widths(
        render(
            PlotSpec(family=family, items=items, options={"size": "column"}),
            renderer="holoviews",
        )
    )
    assert all(c < p for c, p in zip(column, page, strict=True)), family


# --- domain= draws the model-domain outline in both renderers ------------------------
#
# ``domain`` has always taken a ``(lon_min, lat_min, lon_max, lat_max)`` bbox; it now
# also takes an (N, 2) vertex ring — a curvilinear source's true, possibly rotated,
# perimeter (see ``ocean_metrics.align.perimeter_of``) — and the interactive renderer
# used to drop the option outright (it sat in holoviews_renderer.render's ``drops``).

_DOMAIN_RING = [[261.0, 19.0], [269.0, 20.0], [268.0, 25.0], [262.0, 24.0]]
_DOMAIN_BBOX = (261.0, 19.0, 269.0, 25.0)

#: Families with no map to outline, so ``domain=`` is not a real option of theirs --
#: the exclusion :func:`test_domain_reaches_every_interactive_family` needs, and the
#: positive case :func:`test_domain_warns_and_is_dropped_for_a_domainless_family`
#: covers instead: warned and dropped, same as any other unusable option.
_NO_DOMAIN_FAMILIES = {
    "section",
    "section[stacked]",
    "section_row",
    "section_row[stacked]",
    "time_depth",
    "time_depth_row",
    "XY",
}


def _hv_paths(obj) -> list:
    """Every ``hv.Path`` element in ``obj``, unwrapping a movie's widget pane."""
    import holoviews as hv

    return getattr(obj, "object", obj).traverse(lambda x: x, [hv.Path])


def test_domain_draws_the_shape_it_was_given(two_rows):
    """One deep check, on ``field_grid``: ring, bbox, and ``None`` each draw right.

    Every family funnels a ``domain`` through the same ``_domain_overlay``/``mesh *
    outline`` composition, so the shape itself only needs proving once; the
    parametrized smoke test below is what catches a family that forgot to wire the
    option through at all.
    """
    ring_out = render(
        PlotSpec(family="field_grid", items=two_rows, options={"domain": _DOMAIN_RING}),
        renderer="holoviews",
    )
    assert len(_hv_paths(ring_out)) == 6  # 2 rows x 3 panels

    bbox_out = render(
        PlotSpec(family="field_grid", items=two_rows, options={"domain": _DOMAIN_BBOX}),
        renderer="holoviews",
    )
    assert len(_hv_paths(bbox_out)) == 6

    none_out = render(
        PlotSpec(family="field_grid", items=two_rows, options={"domain": None}),
        renderer="holoviews",
    )
    assert not _hv_paths(none_out)


@pytest.mark.parametrize(
    "family", sorted(_INTERACTIVE_FAMILIES.keys() - _NO_DOMAIN_FAMILIES)
)
def test_domain_reaches_every_interactive_family(family):
    """Every family takes ``**_``, so one that forgot to name ``domain`` absorbs it.

    Same failure mode as the zoom=/size= checks above.
    """
    items = _INTERACTIVE_FAMILIES[family]()
    out = render(
        PlotSpec(
            family=_family_of(family), items=items, options={"domain": _DOMAIN_RING}
        ),
        renderer="holoviews",
    )
    assert _hv_paths(out), f"{family}: domain= was accepted and dropped"


@pytest.mark.parametrize("family", sorted(_NO_DOMAIN_FAMILIES))
def test_domain_warns_and_is_dropped_for_a_domainless_family(family):
    """A section has no map to outline: domain= warns and is dropped, not silently."""
    items = _INTERACTIVE_FAMILIES[family]()
    with pytest.warns(UserWarning, match="not an option"):
        out = render(
            PlotSpec(
                family=_family_of(family), items=items, options={"domain": _DOMAIN_RING}
            ),
            renderer="holoviews",
        )
    assert not _hv_paths(out)


def _matplotlib_dashed_lines(fig):
    return [
        line
        for ax in fig.axes
        for line in ax.get_lines()
        if line.get_linestyle() == "--"
    ]


def test_matplotlib_draws_the_domain_ring_on_every_panel(two_rows):
    fig = render(
        PlotSpec(family="field_grid", items=two_rows, options={"domain": _DOMAIN_RING}),
        renderer="matplotlib",
    )
    dashed = _matplotlib_dashed_lines(fig)
    # 2 rows x 3 panels (test | reference | difference) = 6 outlines
    assert len(dashed) == 6
    expected = np.asarray([*_DOMAIN_RING, _DOMAIN_RING[0]])
    for line in dashed:
        assert np.allclose(line.get_xydata(), expected)


def test_matplotlib_domain_bbox_still_draws_a_rectangle(two_rows):
    fig = render(
        PlotSpec(family="field_grid", items=two_rows, options={"domain": _DOMAIN_BBOX}),
        renderer="matplotlib",
    )
    dashed = _matplotlib_dashed_lines(fig)
    assert len(dashed) == 6
    lo0, la0, lo1, la1 = _DOMAIN_BBOX
    expected = np.asarray([[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]])
    for line in dashed:
        assert np.allclose(line.get_xydata(), expected)


def test_matplotlib_axes_frame_the_field_not_a_much_larger_domain_ring():
    """A field_row's axes must stay framed on the (small) field, not autoscale out
    to a much larger domain outline drawn only for context -- the ring is drawn
    via ax.add_artist rather than ax.plot for exactly this reason (see the
    add_artist fix in ocean_metrics.plot.matplotlib_renderer._draw_map).
    """
    item = _row_item()  # a field spanning lon 260-270, lat 18-26
    huge_domain = (0.0, -80.0, 360.0, 80.0)  # a near-global ring for contrast
    fig = render(
        PlotSpec(family="field_row", items=[item], options={"domain": huge_domain}),
        renderer="matplotlib",
    )
    geo_axes = [ax for ax in fig.axes if hasattr(ax, "get_extent")]
    assert geo_axes, "expected at least one GeoAxes panel"
    for ax in geo_axes:
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        assert xlim[1] - xlim[0] < 50, (
            f"lon span {xlim} framed on the domain, not the field"
        )
        assert ylim[1] - ylim[0] < 50, (
            f"lat span {ylim} framed on the domain, not the field"
        )


def test_matplotlib_domain_none_draws_nothing(two_rows):
    fig = render(
        PlotSpec(family="field_grid", items=two_rows, options={"domain": None}),
        renderer="matplotlib",
    )
    assert _matplotlib_dashed_lines(fig) == []


# --- rasterize/hover: the fix for a large interactive mesh hanging for minutes -------
#
# _field_row used to always draw the raw mesh with hover on. Once geoviews projects a
# curvilinear grid to 2-D coordinates, that forces holoviews into a pure-Python loop
# over every cell — fine at 80 cells, minutes at the size a real comparison's aligned
# grid actually is. RASTERIZE_ABOVE_CELLS/_should_rasterize already existed for the
# movie families (see tests/test_movie.py); these guard the still ones too.


def _big_row_item(shape=(400, 550), **over) -> dict:
    """Build a field_row item whose panels are past RASTERIZE_ABOVE_CELLS."""
    ny, nx = shape
    rng = np.random.default_rng(0)
    coords = {"lat": np.linspace(18, 31, ny), "lon": np.linspace(260, 280, nx)}
    test = xr.DataArray(rng.normal(5.0, 1.0, shape), dims=("lat", "lon"), coords=coords)
    ref = xr.DataArray(rng.normal(5.0, 1.0, shape), dims=("lat", "lon"), coords=coords)
    return {
        "aligned": {"test": test, "reference": ref, "difference": test - ref},
        "units": "mmol m-3",
        "standard_name": "chlorophyll",
        **over,
    }


def _hv_row(item, **options):
    return render(
        PlotSpec(family="field_row", items=[item], options=options),
        renderer="holoviews",
    )


def _element_kinds(obj) -> list[str]:
    return [type(n).__name__ for n in obj.traverse()]


def test_a_big_field_row_mesh_is_rasterized_and_a_small_one_is_not():
    from ocean_metrics.plot.holoviews_renderer import RASTERIZE_ABOVE_CELLS

    small, big = (8, 10), (400, 550)
    assert small[0] * small[1] < RASTERIZE_ABOVE_CELLS < big[0] * big[1]

    assert "QuadMesh" in _element_kinds(_hv_row(_big_row_item(small)))
    big_kinds = _element_kinds(_hv_row(_big_row_item(big)))
    assert "Image" in big_kinds, "a large mesh was not rasterized"
    assert "QuadMesh" not in big_kinds


def test_a_rasterized_field_row_renders_without_raising():
    """Regression: hvplot's rasterize=True is lazy.

    A still figure cannot hold that any better than a movie's HoloMap can (see
    test_rasterizing_does_not_nest_two_dynamic_maps in test_movie.py) -- eager
    aggregation has to survive for a still too.
    """
    import holoviews as hv

    row = _hv_row(_big_row_item((400, 550)))
    for panel in row:
        hv.render(panel, backend="bokeh")  # must not raise


def test_field_row_rasterize_false_opts_out():
    """A field small enough to zoom into sharply can still ask for the raw mesh."""
    row = _hv_row(_big_row_item((400, 550)), rasterize=False)
    kinds = _element_kinds(row)
    assert "QuadMesh" in kinds
    assert "Image" not in kinds


def test_field_row_hover_is_on_by_default_and_can_be_turned_off():
    def tools(**options):
        row = _hv_row(_row_item(), **options)
        mesh = next(n for n in row.traverse() if getattr(n, "vdims", None))
        return mesh.opts.get("plot").kwargs.get("tools", [])

    assert "hover" in tools()
    assert "hover" not in tools(hover=False)


def test_static_field_row_accepts_rasterize_and_hover_with_a_warning():
    """Check that renderer='both' can hand one option set to each renderer.

    Same precedent as ``tiles=`` in ``matplotlib_renderer.locations`` -- the static
    side must not raise on options that are only the interactive renderer's.
    """
    spec = PlotSpec(
        family="field_row", items=[_row_item()], options={"rasterize": False}
    )
    with pytest.warns(UserWarning, match="only affect the interactive renderer"):
        render(spec, renderer="matplotlib")


# ---------------------------------------------------------------------------
# coastline_resolution: see ocean_metrics.plot.coastline. "auto" (the default)
# scales Natural Earth to the panel's own extent -- the small domain _field_row()
# items use (8 x 10 degrees) is well under both AdaptiveScaler thresholds, so it
# resolves to "10m" in both renderers. That holds only under the
# ``adaptive_coastline`` marker: everywhere else conftest's ``coarse_auto_coastlines``
# pins the scaler to its coarsest scale, so the tests that assert the adaptive choice
# itself carry the marker. The GSHHS test seeds cartopy's geometry cache rather than
# read the full-resolution shapefile (30s+, and a download on a fresh machine) just to
# check which feature class ``render()`` added.
# ---------------------------------------------------------------------------


def _land_features(fig):
    """Every cartopy ``Feature`` drawn on ``fig``'s axes, static renderer only."""
    from cartopy.mpl.feature_artist import FeatureArtist

    return [
        a._feature
        for ax in fig.axes
        for a in ax.get_children()
        if isinstance(a, FeatureArtist)
    ]


def test_coastline_resolution_defaults_to_auto_natural_earth():
    """No option given draws Natural Earth, adaptively -- never a GSHHS download."""
    import cartopy.feature as cfeature

    fig = render(PlotSpec(family="field_row", items=[_row_item()], options={}))
    features = _land_features(fig)
    assert features, "expected at least one land/coastline feature"
    assert all(isinstance(f, cfeature.NaturalEarthFeature) for f in features)
    assert not any(isinstance(f, cfeature.GSHHSFeature) for f in features)


def test_coastline_resolution_accepts_a_fixed_natural_earth_scale():
    spec = PlotSpec(
        family="field_row",
        items=[_row_item()],
        options={"coastline_resolution": "10m"},
    )
    fig = render(spec)
    features = _land_features(fig)
    assert features and all(f.scale == "10m" for f in features)


def test_coastline_resolution_gshhs_draws_from_gshhs(monkeypatch):
    """An explicit GSHHS scale -- finer than Natural Earth's own limit -- draws GSHHS.

    ``render`` draws the figure itself while it fits the layout, so the feature would
    read the full-resolution shapefile (30s+) just to have its class checked. Seeding
    cartopy's own geometry cache with an empty coastline skips that read and leaves
    every other line of the draw path as it runs in production.
    """
    import cartopy.feature as cfeature

    monkeypatch.setitem(cfeature.GSHHSFeature._geometries_cache, ("f", 1), ())
    spec = PlotSpec(
        family="field_row",
        items=[_row_item()],
        options={"coastline_resolution": "full"},
    )
    fig = render(spec)
    features = _land_features(fig)
    assert features and all(isinstance(f, cfeature.GSHHSFeature) for f in features)


def test_coastline_resolution_rejects_an_unknown_value():
    spec = PlotSpec(
        family="field_row",
        items=[_row_item()],
        options={"coastline_resolution": "extra-crispy"},
    )
    with pytest.raises(ValueError, match="coastline_resolution"):
        render(spec)


@pytest.fixture
def coastline_scales(monkeypatch):
    """The Natural Earth scale of every coastline built while the test runs.

    The interactive renderer no longer hands hvplot a ``Feature`` to inspect: each
    untiled figure builds one ``hv.Path`` from a cartopy ``NaturalEarthFeature`` (see
    ``_offline_coastline``), so the scale it *built* is the observable. Recording
    subclass rather than a function so ``isinstance`` checks on the class (the static
    renderer's, and ``_land_features`` above) keep working while the fixture is live.
    """
    import cartopy.feature as cfeature

    built: list[str] = []

    class _Recording(cfeature.NaturalEarthFeature):
        def __init__(self, category, name, scale, *args, **kwargs):
            if name == "coastline":
                built.append(scale)
            super().__init__(category, name, scale, *args, **kwargs)

    monkeypatch.setattr(cfeature, "NaturalEarthFeature", _Recording)
    return built


def _coast_paths(obj) -> list:
    """Every ``Path`` in ``obj``, one entry per panel that overlays it.

    Specs here carry no ``domain``, stations or locations, so a ``Path`` in a map
    figure can only be the offline coastline -- the tests below rely on that.
    """
    return [n for n in obj.traverse() if type(n).__name__ == "Path"]


@pytest.mark.adaptive_coastline
def test_coastline_resolution_auto_resolves_by_extent_interactively(coastline_scales):
    """``"auto"`` reaches the interactive renderer too, not just the static one.

    ``tiles=False``: tiles are on by default now and draw the coast themselves
    (see :func:`_quadmesh`), which would leave no offline coastline to build. One
    entry for a three-panel row also proves the row builds it once, not per panel.
    """
    _hv_row(_row_item(), tiles=False)  # 8x10 deg: under both NE thresholds
    assert coastline_scales == ["10m"]


def test_coastline_resolution_accepts_a_fixed_natural_earth_scale_interactively(
    coastline_scales,
):
    _hv_row(_row_item(), coastline_resolution="50m", tiles=False)
    assert coastline_scales == ["50m"]


def test_coastline_resolution_gshhs_falls_back_to_natural_earth_interactively(
    coastline_scales,
):
    """GSHHS has no interactive renderer support, so it degrades -- loudly."""
    with pytest.warns(UserWarning, match="GSHHS"):
        _hv_row(_row_item(), coastline_resolution="full", tiles=False)
    assert coastline_scales == ["10m"]


# ---------------------------------------------------------------------------
# land: the grey fill _basemap paints over the field, which can hide data hugging
# or crossing the coastline (see ocean_metrics.plot.matplotlib_renderer._basemap).
# True (default) is today's opaque fill, a float in [0, 1] fades it while keeping
# the coastline outline, and False draws neither -- a completely bare map.
# ---------------------------------------------------------------------------


def test_land_defaults_to_grey_fill_with_coastline():
    fig = render(PlotSpec(family="field_row", items=[_row_item()], options={}))
    names = {f.name for f in _land_features(fig)}
    assert "land" in names
    assert "coastline" in names


def test_land_false_is_bare():
    spec = PlotSpec(family="field_row", items=[_row_item()], options={"land": False})
    fig = render(spec)
    names = {f.name for f in _land_features(fig)}
    assert "land" not in names
    assert "coastline" not in names


def test_land_zero_float_keeps_coastline_without_fill():
    """``land=0.0`` (a float) is not ``land=False``: the outline still shows."""
    spec = PlotSpec(family="field_row", items=[_row_item()], options={"land": 0.0})
    fig = render(spec)
    names = {f.name for f in _land_features(fig)}
    assert "land" not in names
    assert "coastline" in names


def test_land_opacity_sets_fill_alpha():
    from cartopy.mpl.feature_artist import FeatureArtist

    spec = PlotSpec(family="field_row", items=[_row_item()], options={"land": 0.4})
    fig = render(spec)
    artists = [
        a
        for ax in fig.axes
        for a in ax.get_children()
        if isinstance(a, FeatureArtist) and a._feature.name == "land"
    ]
    assert artists and all(
        a._kwargs.get("alpha") == pytest.approx(0.4) for a in artists
    )


@pytest.mark.parametrize("bad", [-0.1, 1.5, "half"])
def test_land_invalid_raises(bad):
    spec = PlotSpec(family="field_row", items=[_row_item()], options={"land": bad})
    with pytest.raises(ValueError, match="land"):
        render(spec)


@pytest.mark.parametrize(
    "family, build_spec",
    [
        ("field_row", lambda: PlotSpec(family="field_row", items=[_row_item()])),
        ("field_grid", lambda: PlotSpec(family="field_grid", items=[_row_item()])),
        (
            "locations",
            lambda: PlotSpec(
                family="locations",
                items=[
                    {
                        "kind": "point",
                        "featureType": "timeSeries",
                        "lon": -122.0,
                        "lat": 37.0,
                    }
                ],
            ),
        ),
    ],
)
def test_land_accepted_by_every_map_family(family, build_spec):
    """``land`` must reach every map family's signature, not just field_row's.

    ``locations`` is the odd one out: it calls ``_basemap`` directly rather than
    through ``_draw_map``, so it is the case most likely to be missed.
    """
    render(build_spec(), renderer="matplotlib", land=False)


def test_land_false_drops_the_coastline_interactively(coastline_scales):
    """Interactively there is no fill to hide -- ``land=False`` drops the outline too.

    ``tiles=False``: with tiles on (the default) there would be no coastline
    either way, which would pass for the wrong reason -- see :func:`_quadmesh`.
    Nothing was even *built*: ``_offline_coastline`` returns before it constructs a
    Natural Earth feature.
    """
    row = _hv_row(_row_item(), land=False, tiles=False)
    kinds = _element_kinds(row)
    assert "Feature" not in kinds, kinds
    assert _coast_paths(row) == []
    assert coastline_scales == []


@pytest.mark.adaptive_coastline
def test_land_true_keeps_the_coastline_interactively(coastline_scales):
    row = _hv_row(_row_item(), tiles=False)
    assert coastline_scales == ["10m"]
    assert len(_coast_paths(row)) == 3, "every panel should carry the coastline"


# ---------------------------------------------------------------------------
# tiles: a web basemap under a still map, on by default here as it already is
# for a movie (see test_movie.py's own basemap tests) -- see _quadmesh/_tiles_for
# for the antimeridian downgrade and _check_tiles for source validation.
# ---------------------------------------------------------------------------


def test_field_row_gets_a_basemap_by_default_interactively(coastline_scales):
    row = _hv_row(_row_item())
    kinds = _element_kinds(row)
    assert kinds.count("WMTS") == 3, kinds  # test, reference, difference
    assert "Feature" not in kinds, "a redundant offline coastline was also drawn"
    assert "Path" not in kinds, "a redundant offline coastline was also drawn"
    assert coastline_scales == [], "tiles draw the coast; none should have been built"


def test_field_row_named_tile_source_interactively():
    row = _hv_row(_row_item(), tiles="EsriTerrain")
    tile = next(n for n in row.traverse() if type(n).__name__ == "WMTS")
    assert "arcgisonline" in tile.data, tile.data


def test_field_row_tiles_false_is_the_offline_coastline_interactively():
    """One coastline ``Path`` built once for the row and overlaid on all three panels.

    Shared by identity, not merely equal: per-panel copies are what bokeh had to
    re-project from scratch each time, roughly nine seconds for a four-panel map.
    """
    row = _hv_row(_row_item(), tiles=False)
    kinds = _element_kinds(row)
    assert "WMTS" not in kinds, kinds
    assert "Feature" not in kinds, kinds
    paths = _coast_paths(row)
    assert len(paths) == 3, kinds  # test, reference, difference
    assert all(p is paths[0] for p in paths), "panels rebuilt the coastline"


def test_static_field_row_accepts_tiles_with_a_warning():
    """``renderer="both"`` can hand ``tiles=`` to each renderer.

    The static side must not raise, since it is a real option there too, just not
    this one's.
    """
    spec = PlotSpec(family="field_row", items=[_row_item()], options={"tiles": True})
    with pytest.warns(UserWarning, match="only affect the interactive renderer"):
        render(spec, renderer="matplotlib")


def test_static_field_row_tiles_false_is_the_default_and_silent():
    """``tiles=False`` (the default) must not warn, unlike a truthy ``tiles``.

    It asked for exactly the offline coastline this renderer already draws.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = PlotSpec(family="field_row", items=[_row_item()])
        render(spec, renderer="matplotlib")
    msg = "only affect the interactive renderer"
    assert not any(msg in str(w.message) for w in caught)


def test_field_grid_gets_a_basemap_on_every_row_by_default_interactively():
    two_rows = [_row_item(), _row_item()]
    grid = render(PlotSpec(family="field_grid", items=two_rows), renderer="holoviews")
    kinds = [type(n).__name__ for n in grid.traverse()]
    assert kinds.count("WMTS") == 6, kinds  # 2 rows x 3 panels


def test_static_field_grid_accepts_tiles_with_a_warning():
    two_rows = [_row_item(), _row_item()]
    spec = PlotSpec(family="field_grid", items=two_rows, options={"tiles": True})
    with pytest.warns(UserWarning, match="only affect the interactive renderer"):
        render(spec, renderer="matplotlib")


def test_skill_map_gets_a_basemap_by_default_interactively():
    """Every skill-metric panel carries a basemap, like the other map families.

    Without one, each panel drew its own offline coastline, which bokeh re-projects
    from scratch per panel -- roughly nine seconds for a four-panel map.
    """
    layout = render(_skill_spec(_skill_item()), renderer="holoviews")
    kinds = _element_kinds(layout)
    assert kinds.count("WMTS") == len(_SKILL_METRICS), kinds  # one per metric panel
    assert "Feature" not in kinds, "a redundant offline coastline was also drawn"
    assert "Path" not in kinds, "a redundant offline coastline was also drawn"


def test_skill_map_tiles_false_is_the_offline_coastline_interactively():
    """One coastline ``Path`` shared by every metric panel, not one per panel."""
    layout = render(_skill_spec(_skill_item(), tiles=False), renderer="holoviews")
    kinds = _element_kinds(layout)
    assert "WMTS" not in kinds, kinds
    assert "Feature" not in kinds, kinds
    paths = _coast_paths(layout)  # no ``domain`` option, so no ring among them
    assert len(paths) == len(_SKILL_METRICS), kinds
    assert all(p is paths[0] for p in paths), "panels rebuilt the coastline"


def test_static_skill_map_accepts_tiles_with_a_warning():
    """``renderer="both"`` can hand ``tiles=`` to each renderer.

    The static side must not raise, since it is a real option there too, just not
    this one's.
    """
    spec = _skill_spec(_skill_item(), tiles=True)
    with pytest.warns(UserWarning, match="only affect the interactive renderer"):
        render(spec, renderer="matplotlib")


# --- round colourbar ticks: the same values and text in both renderers ---------------


def _static_bar_labels(fig) -> set[tuple[str, ...]]:
    """Return each static colourbar's tick labels, as the reader sees them."""
    fig.canvas.draw()
    bars = set()
    for cax, _ in _colorbar_axes(fig):
        axis = cax.xaxis if getattr(cax, "_om_cbar_horizontal", False) else cax.yaxis
        bars.add(tuple(t.get_text() for t in axis.get_ticklabels() if t.get_text()))
    return bars


def _interactive_bar_labels(obj) -> set[tuple[str, ...]]:
    """Return each bokeh colour bar's labels: its fixed ticks, spelled by overrides."""
    import holoviews as hv
    from bokeh.models import ColorBar

    hv.extension("bokeh")
    bars = set()
    for bar in hv.render(obj, backend="bokeh").select({"type": ColorBar}):
        overrides = bar.major_label_overrides
        bars.add(tuple(overrides[t] for t in bar.ticker.ticks))
    return bars


@pytest.mark.parametrize(
    ("family", "item"),
    [
        (
            "field_row",
            lambda: _item("mole_concentration_of_nitrate_in_sea_water", "woa", "n"),
        ),
        ("section_row", _section_row_item),
    ],
)
def test_both_renderers_tick_every_colourbar_at_the_same_round_labels(family, item):
    """One rule (``plot._colorbar``) for both, so a bar reads the same either way."""
    import matplotlib.pyplot as plt

    spec = PlotSpec(family=family, items=[item()], options={})
    fig = render(spec)
    static = _static_bar_labels(fig)
    plt.close(fig)
    interactive = _interactive_bar_labels(render(spec, renderer="holoviews"))

    assert static == interactive
    for labels in static:
        assert labels, "every bar should carry round ticks"
        # round: on these ranges of a unit or two, no label needs a second decimal
        decimals = {len(text.partition(".")[2]) for text in labels}
        assert decimals <= {0, 1}


CHL = "mass_concentration_of_chlorophyll_a_in_sea_water"


def _chl_items(key: str) -> list[dict]:
    """Chlorophyll items for ``key``: the usual builder, its standard name swapped."""
    if key == "field_map_grid":
        return [
            {"field": _field(o), "units": "mg m-3", "standard_name": CHL}
            for o in (0.0, 1.0)
        ]
    return [{**i, "standard_name": CHL} for i in _INTERACTIVE_FAMILIES[key]()]


@pytest.mark.parametrize(
    "key",
    [
        "field_row",
        "field_grid[stacked]",
        "field_map_grid",
        "section_row",
        "section_row[stacked]",
        "time_depth_row",
        "field_movie",
        "field_facet",
        "section",
        "time_depth",
    ],
)
def test_vmin_vmax_pin_a_declared_log_range_the_same_way_in_both_renderers(key):
    """The user's pin beats chlorophyll's 0.01-10 log range, and the bars agree."""
    import holoviews as hv
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    from tests.test_colorbar_clipping import _mappables

    items = _chl_items(_family_of(key)) * (2 if "[stacked]" in key else 1)
    spec = PlotSpec(family=_family_of(key), items=items)
    movie = spec.family == "field_movie"

    fig = render(spec, vmin=1, vmax=20)
    static_fig = fig._fig if movie else fig
    norms = [m.norm for m in _mappables(static_fig)]
    # the difference panel keeps its own plain, symmetric scale; everything else is log
    sequential = [n for n in norms if (n.vmin, n.vmax) == pytest.approx((1.0, 20.0))]
    assert len(sequential) == len([n for n in norms if n.vmin >= 0]) > 0
    assert all(isinstance(n, LogNorm) for n in sequential)
    static_labels = _static_bar_labels(static_fig)
    plt.close(static_fig)

    obj = render(spec, renderer="holoviews", vmin=1, vmax=20)
    hv.extension("bokeh")
    drawn = obj
    if movie:
        # one HoloMap per panel; lay their first frames side by side
        maps = [
            el
            for el in getattr(obj, "object", obj).traverse()
            if isinstance(el, hv.HoloMap)
        ]
        drawn = hv.Layout([m[m.kdims[0].values[0]] for m in maps])
    meshes = drawn.traverse(lambda x: x, [hv.QuadMesh, hv.Image])
    assert meshes
    for mesh in meshes:
        lo, hi = mesh.range(mesh.vdims[0].name)
        if lo == -hi:  # the difference panel, symmetric about zero
            continue
        assert mesh.opts.get().kwargs.get("logz")
        assert (lo, hi) == pytest.approx((1.0, 20.0))
    assert sum(m.opts.get().kwargs.get("logz", False) for m in meshes) >= 1
    assert _interactive_bar_labels(drawn) == static_labels


def test_the_interactive_renderer_loads_bokeh_even_after_a_bare_hvplot_import():
    """``import hvplot`` registers bokeh's renderer but leaves ``hv.opts`` empty.

    The renderer used to take a registered renderer as "loaded" and skip the extension,
    so any family reaching for ``hv.opts.Curve`` first then raised -- whichever test
    happened to import hvplot first decided whether a later one passed.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    # this checkout's ocean_metrics, not whichever one is installed
    root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": root}
    code = (
        "import hvplot, holoviews as hv\n"
        "assert hv.Store.renderers.get('bokeh') and not hasattr(hv.opts, 'Curve')\n"
        "from ocean_metrics.plot.holoviews_renderer import _extension\n"
        "_extension()\n"
        "assert hasattr(hv.opts, 'Curve')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
