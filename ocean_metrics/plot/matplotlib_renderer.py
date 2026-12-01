"""Static matplotlib renderer (PNG/JPG/PDF, and mp4/gif via FuncAnimation).

Currently implements the **field row**: ``test | reference | difference`` maps for a
gridded comparison. Test and reference share one colour scale (so they are visually
comparable) taken from the full range of the pair by default, or its 10th–90th
percentile with ``robust=True``; the difference panel uses a diverging map centred on
zero. Metrics go in a corner box, leaving the title for identity. Registers itself
under ``"matplotlib"``.

Every family here draws its panels through :func:`_draw_map`, and the two movie
families are the two static map families played rather than laid out:
:func:`field_movie` animates :func:`field_grid`'s comparison rows, :func:`facet_movie`
animates :func:`field_facet`'s facet axis. So a frame of a movie is the still it would
have been.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ocean_metrics import _stacklevel
from ocean_metrics.colormaps import cmaps_for, is_log, norm_for
from ocean_metrics.plot import _titles
from ocean_metrics.plot._colorbar import (
    ROBUST_FRACTION,
    colorbar_ticks,
    difference_limit,
    resolve_diff_quantile,
    round_limits,
)
from ocean_metrics.plot._numbers import format_value
from ocean_metrics.plot._statistic import bracketed_units, statistic_of, units_text
from ocean_metrics.plot.coastline import (
    DEFAULT_COASTLINE_RESOLUTION,
    is_gshhs,
    normalize_coastline_resolution,
)
from ocean_metrics.plot.registry import register_renderer
from ocean_metrics.plot.spec import UnusableOptions
from ocean_metrics.plot.typography import (
    FACET_PANEL_W_FRACTION,
    MIN_PT,
    PAGE_H,
    PAGE_W,
    PANEL_W_FRACTION,
    PANEL_W_FRACTION_HORIZONTAL_CBAR,
    REFERENCE_GRID,
    ROW_OVERHEAD,
    ROW_OVERHEAD_HORIZONTAL_CBAR,
    SUPTITLE_ALLOWANCE,
    Canvas,
    auto_figsize,
    colorbar_is_horizontal,
    reference_scale,
    resolve_canvas,
    type_scale,
)

# aliased: field_grid already has a row_height *parameter*, which is the caller's
# override of exactly this
from ocean_metrics.plot.typography import row_height as _typographic_row_height

if TYPE_CHECKING:
    import xarray as xr

__all__ = [
    "cross",
    "facet_labels",
    "field_facet",
    "field_grid",
    "field_map_grid",
    "field_row",
    "locations",
    "metric_panel_titles",
    "metric_panels",
    "metric_value_text",
    "profile",
    "render",
    "section",
    "section_row",
    "series",
    "skill_map",
    "time_depth",
    "time_depth_grid",
    "xy",
]

# PAGE_W/PAGE_H (the portrait page every figure has to fit) now live in typography,
# which is where they are used to decide sizes; re-exported under their old names.
__all__ += ["PAGE_H", "PAGE_W"]


def _limits(
    *arrays,
    log: bool,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    snap: bool = True,
) -> tuple[float, float]:
    """Shared colour limits across all arrays, snapped outward to round values.

    Default is the full finite range (min, max), so nothing is clipped unless asked
    for: a colourbar's top is what :meth:`~ocean_metrics.field.Field.extremum` and
    ``.series()`` report at the same cell *rounded up to the next round value*
    (2.987 reads 3.0), never short of it. ``robust=True`` clips to the 10th/90th
    percentile instead (the classic xarray-style "robust to outliers" scaling); a
    float ``q`` in ``(0, 1)`` clips to the central fraction ``q`` of the data
    (``q=0.8`` is the same as ``robust=True``).

    ``vmin``/``vmax`` pin either end exactly, overriding whatever ``robust`` would
    otherwise compute for that end — pass one to pin just that end, or both for an
    exact range regardless of the data. A pinned end is never moved by the snap.

    ``log`` says whether the scale is logarithmic (``is_log(standard_name,
    statistic)`` for a variable's colour scale), which decides how the ends round --
    to one significant digit on a log scale, to a fifth of a tick step on a linear
    one; see :func:`ocean_metrics.plot._colorbar.round_limits`. Required, so a caller
    has to say. ``snap=False`` returns the raw limits instead, for a caller whose
    range is not a colour scale. Empty data returns ``(0.0, 1.0)``, unsnapped.
    """
    if vmin is not None and vmax is not None and vmin >= vmax:
        raise ValueError(f"vmin={vmin!r} must be less than vmax={vmax!r}")
    vals = np.concatenate([np.asarray(a).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    derived = vals.size > 0
    if vals.size == 0:
        lo, hi = 0.0, 1.0
    elif robust is False or robust is None:
        lo, hi = float(np.min(vals)), float(np.max(vals))
    else:
        q = ROBUST_FRACTION if robust is True else float(robust)
        if not 0.0 < q < 1.0:
            raise ValueError(
                f"robust={robust!r} is not True/False or a central fraction in (0, 1) "
                "— pass the fraction itself (robust=0.8 for the 10th-90th percentile, "
                "same as robust=True), or robust=False for the plain min/max."
            )
        lo_pct, hi_pct = (1 - q) / 2 * 100, (1 + q) / 2 * 100
        lo, hi = float(np.percentile(vals, lo_pct)), float(np.percentile(vals, hi_pct))
    lo, hi = (vmin if vmin is not None else lo), (vmax if vmax is not None else hi)
    if snap and derived and (vmin is None or vmax is None):
        new_lo, new_hi = round_limits(
            lo, hi, log=log, keep_lo=vmin is not None, keep_hi=vmax is not None
        )
        # a pinned end stays the caller's own object, not a float() of it
        lo = lo if vmin is not None else new_lo
        hi = hi if vmax is not None else new_hi
    return lo, hi


def _data_range(*arrays, log: bool = False) -> tuple[float, float] | None:
    """Finite ``(min, max)`` over ``arrays``, or ``None`` when nothing is finite.

    Under ``log`` only positive values count: a ``LogNorm`` masks anything ``<= 0`` as
    bad rather than clipping it to the low end, so it never reaches the colour scale
    and cannot be what an extension arrow is pointing at.
    """
    lo, hi = np.inf, -np.inf
    for a in arrays:  # one array at a time: a movie passes every frame
        vals = np.asarray(a, dtype=float).ravel()
        vals = vals[np.isfinite(vals)]
        if log:
            vals = vals[vals > 0]
        if vals.size:
            lo, hi = min(lo, float(vals.min())), max(hi, float(vals.max()))
    return (lo, hi) if lo <= hi else None


def _extend(lo: float, hi: float, data_range: tuple[float, float] | None) -> str:
    """Which ends of a colour bar have data beyond them: matplotlib's ``extend=``.

    One rule for both renderers, so the static arrow and the interactive ``≥``/``≤``
    end label can only ever appear together. ``"neither"`` when the range is unknown.

    Data past an end by no more than float noise (a millionth of the bar's span) does
    not count: a limit snapped to a round value (:func:`ocean_metrics.plot._colorbar.
    round_limits`) can sit a rounding error inside data it was meant to cover --
    3.0 against 3.0000000000000004 -- and that is not clipping anything a reader
    could see.
    """
    if data_range is None:
        return "neither"
    tol = 1e-6 * abs(hi - lo)
    below, above = data_range[0] < lo - tol, data_range[1] > hi + tol
    return (
        "both" if below and above else "min" if below else "max" if above else "neither"
    )


def _clip_text(end: str, value: float) -> str:
    """``"max 29.9"`` / ``"min −1.8"``: the true extreme a clipped bar end hides."""
    return f"{end} {format_value(value)}".replace("-", "\N{MINUS SIGN}")


def _with_range(norm, *arrays):
    """Remember on ``norm`` the finite data range it was built to display.

    The norm is the one object that travels from where the limits are chosen to where
    the colour bar is drawn, so it carries the answer to "is anything beyond the ends?"
    for :func:`_draw_colorbar` to turn into an arrow -- the same reason the colourbar's
    own bookkeeping is stashed on its axes as ``_om_*`` attributes. Returned so a call
    site can wrap the ``norm_for(...)`` it already has.
    """
    import matplotlib.colors as mcolors

    norm._om_data_range = _data_range(*arrays, log=isinstance(norm, mcolors.LogNorm))
    return norm


def _extend_of(norm) -> str:
    """``extend=`` for a colour bar drawn from ``norm`` (``"neither"`` if unknown)."""
    return _extend(norm.vmin, norm.vmax, getattr(norm, "_om_data_range", None))


def _contour_kw(norm, n: Any = 21) -> dict[str, Any]:
    """``contourf`` keywords matching ``norm``: its band edges, and the ends left open.

    ``contourf`` fills only between its first and last level, so on a clipped scale the
    data past either end would be bare holes -- unlike ``pcolormesh``, which saturates
    it to the end colour. ``extend`` fills those regions and is also what the colour
    bar reads its arrows from.

    ``n`` is how many bands to cut the scale into -- see :func:`_contour_levels`.
    """
    return {"levels": _contour_levels(norm, n), "extend": _extend_of(norm)}


def _contour_levels(norm, n: Any = 21):
    """Band edges matching ``norm``: round values, geometric under a ``LogNorm``.

    :func:`ocean_metrics.plot.section.fill_edges` decides them, so every round tick of the
    colour bar (:func:`ocean_metrics.plot._colorbar.colorbar_ticks`) sits on a band edge
    rather than between two. ``n`` is its ``fill_levels``: about that many bands (21 for
    a map or a movie, whatever the caller asked for in a section), ``None`` the section
    default, or a list of exact edges.
    """
    import matplotlib.colors as mcolors

    from ocean_metrics.plot.section import fill_edges

    return fill_edges(
        norm.vmin,
        norm.vmax,
        log=isinstance(norm, mcolors.LogNorm),
        fill_levels=n,
    )


#: Metric keys shown in the corner box by default — the first three of the set
#: metrics.compute() returns. Pass metric_keys=(...) to show a different subset/order.
DEFAULT_METRIC_KEYS = ("bias", "rmse", "corr")

# Every *_kwargs parameter below merges with these defaults rather than replacing them
# wholesale — passing e.g. title_kwargs={"fontsize": 10} doesn't require also
# supplying every other title property. Each maps onto exactly one matplotlib/cartopy
# call, so any kwarg that call accepts works, not just a hand-picked subset.
#
# Font *sizes* are deliberately absent from these dicts: they come from
# ocean_metrics.plot.typography, which derives all of them from the figure's own geometry
# so that changing figsize (or the row count) does not silently leave eleven hand-tuned
# point sizes wrong. _style_defaults() below folds the two together. Everything that is
# genuinely a fixed choice — a colour, a line width, a colorbar's orientation — stays
# here as a literal.
#: ``y`` is pinned rather than left to matplotlib's automatic title placement, which
#: is broken over a cartopy GeoAxES carrying gridline labels: matplotlib 3.11 places
#: the title above the union of the axes' children's bboxes, cartopy contributes an
#: empty ``(inf, inf, -inf, -inf)`` one, and the title's y comes out infinite. Its
#: window extent is then NaN, which makes the whole *axes* report a NaN tight bbox,
#: which drops that axes out of the figure's tight bbox — so ``bbox_inches="tight"``,
#: used both by our own ``save=`` and by Jupyter's inline backend, silently crops the
#: leftmost column out of the figure. Supplying any explicit ``y`` skips the automatic
#: placement that computes the infinity. Identical output on 3.10, where it is a no-op.
DEFAULT_TITLE_KWARGS: dict[str, Any] = {"y": 1.0}
DEFAULT_GRIDLINE_KWARGS: dict[str, Any] = {
    "linewidth": 0.2,
    "color": "0.6",
    "alpha": 0.6,
}
DEFAULT_TICK_LABEL_KWARGS: dict[str, Any] = {}
DEFAULT_ROW_LABEL_KWARGS: dict[str, Any] = {
    "rotation": 90,
    "va": "center",
    "ha": "center",
    "weight": "normal",
}
DEFAULT_METRICS_KWARGS: dict[str, Any] = {
    "va": "bottom",
    "ha": "left",
    "bbox": {
        "facecolor": "white",
        "alpha": 0.75,
        "pad": 2,
        "edgecolor": "0.6",
        "linewidth": 0.4,
    },
}
#: The movie families only: the per-frame label (usually a timestamp), drawn in the
#: top-left of the panel — mirroring the metrics box in the bottom-left of the
#: difference panel, and the same box styling so the two read as one figure's notes.
#: ``monospace`` deliberately: a proportional font makes a counting timestamp jitter
#: sideways from frame to frame, which is distracting in a way it never is on a still.
DEFAULT_FRAME_LABEL_KWARGS: dict[str, Any] = {
    "va": "top",
    "ha": "left",
    "family": "monospace",
    "bbox": dict(DEFAULT_METRICS_KWARGS["bbox"]),
}
#: A series panel's lines and its legend. Separate dicts so ``line_kwargs`` can carry
#: anything ``Axes.plot`` takes without colliding with the legend's own keys.
DEFAULT_LINE_KWARGS: dict[str, Any] = {"linewidth": 1.2}
DEFAULT_LEGEND_KWARGS: dict[str, Any] = {"frameon": False}

#: field_row draws one row per figure (page-width) and field_grid stacks several; both
#: put vertical bars beside the panels by default, so a one-row comparison reads like
#: one row of a grid. The ROW dict is what ``colorbar_kwargs={"orientation":
#: "horizontal"}`` (or a very wide map) gets: bars below.
#: ``shrink`` is 1.0 in both because :func:`_align_colorbars` re-fits each bar to the
#: panels it belongs to after the layout settles; a shrink below 1 now means "this
#: fraction of the panels' own extent", not of the grid cell they sit in.
DEFAULT_COLORBAR_KWARGS_ROW: dict[str, Any] = {
    "orientation": "horizontal",
    "pad": 0.04,
    "shrink": 1.0,
    "aspect": 30,
}
DEFAULT_COLORBAR_KWARGS_GRID: dict[str, Any] = {
    "orientation": "vertical",
    "pad": 0.015,
    "shrink": 1.0,
    "aspect": 15,
}
DEFAULT_SUPTITLE_KWARGS_ROW: dict[str, Any] = {}
DEFAULT_SUPTITLE_KWARGS_GRID: dict[str, Any] = {}

#: Colorbar aspect (length/thickness) for ``field_facet``'s single shared bar.
#: Both dicts above describe a bar spanning one row, and :func:`_align_colorbars`
#: derives thickness from the bar's own length — so a bar re-fitted to span *every*
#: row of a facet grid comes out as many times fatter as there are rows, and a 0.6in
#: slab down the side of the page reads as a second figure rather than as a scale.
#: Roughly the per-row aspect times the row count these grids typically have.
FACET_COLORBAR_ASPECT = 40

#: Reference sizes, i.e. what a default page-width ``field_row`` gets. There is no
#: literal default dict to point at any more, so this is what the docs quote and what
#: :func:`_nested_owner` matches option names against.
REFERENCE_SCALE: dict[str, float] = reference_scale()

#: Which nested ``*_kwargs`` dict each styling key belongs to, so an option passed one
#: level too high can be pointed at its home rather than just rejected. Built from the
#: non-font defaults plus the font keys, since neither alone lists every valid key.
_NESTED_KWARGS: dict[str, dict[str, Any]] = {
    "colorbar_kwargs": {
        **DEFAULT_COLORBAR_KWARGS_ROW,
        **DEFAULT_COLORBAR_KWARGS_GRID,
        "label_size": REFERENCE_SCALE["colorbar_label"],
        "tick_labelsize": REFERENCE_SCALE["colorbar_tick"],
    },
    "title_kwargs": {**DEFAULT_TITLE_KWARGS, "fontsize": REFERENCE_SCALE["title"]},
    "gridline_kwargs": DEFAULT_GRIDLINE_KWARGS,
    "tick_label_kwargs": {"size": REFERENCE_SCALE["tick_label"]},
    "row_label_kwargs": {
        **DEFAULT_ROW_LABEL_KWARGS,
        "fontsize": REFERENCE_SCALE["row_label"],
    },
    "metrics_kwargs": {
        **DEFAULT_METRICS_KWARGS,
        "fontsize": REFERENCE_SCALE["metrics"],
    },
    "frame_label_kwargs": {
        **DEFAULT_FRAME_LABEL_KWARGS,
        "fontsize": REFERENCE_SCALE["frame_label"],
    },
    "suptitle_kwargs": {"fontsize": REFERENCE_SCALE["suptitle"]},
    # Last deliberately: _nested_owner takes the first dict claiming a key, and these
    # two share several with the map families' dicts (`color`, `alpha` and `linewidth`
    # are gridline options too). At the end they answer only for keys nothing else has.
    "legend_kwargs": {**DEFAULT_LEGEND_KWARGS, "fontsize": REFERENCE_SCALE["legend"]},
    "line_kwargs": dict(DEFAULT_LINE_KWARGS),
}


def _scale_for(
    figsize: tuple[float, float], *, nrows: int = 1, font_scale: float = 1.0
) -> dict[str, float]:
    """Type scale for a figure of ``figsize`` holding ``nrows`` rows of three maps."""
    return type_scale(figsize, ncols=3, nrows=nrows, font_scale=font_scale)


#: Which key inside each ``*_kwargs`` dict carries a font size. Used to tell a size the
#: caller chose from one the type scale chose — see :func:`_pinned`.
_SIZE_KEYS: dict[str, tuple[str, ...]] = {
    "title_kwargs": ("fontsize", "size"),
    "tick_label_kwargs": ("size", "fontsize"),
    "row_label_kwargs": ("fontsize", "size"),
    "metrics_kwargs": ("fontsize", "size"),
    "suptitle_kwargs": ("fontsize", "size"),
    "colorbar_kwargs": ("label_size",),
    "legend_kwargs": ("fontsize", "size"),
    "line_kwargs": (),
}


def _pinned(kwargs: dict[str, Any] | None, which: str) -> bool:
    """Report whether the caller set a font size in this ``*_kwargs`` dict.

    An explicit size has to survive :func:`_fit_text_widths`, which otherwise shrinks
    anything that overflows its box — including a size that was asked for. Automatic
    sizing is a better default, not a new constraint, so the two are distinguished here
    and the fitting pass leaves the caller's choices alone.
    """
    return bool(kwargs) and any(key in kwargs for key in _SIZE_KEYS[which])


def _style_defaults(
    scale: dict[str, float], *, horizontal_colorbar: bool
) -> dict[str, dict[str, Any]]:
    """Build the seven ``*_kwargs`` defaults: fixed choices plus figure-sized type.

    Returned rather than held at module level because half of each dict now depends on
    the figure being drawn. The caller's own ``*_kwargs`` merge on top of these, so an
    explicit ``title_kwargs={"fontsize": 11}`` still wins outright — automatic sizing is
    a better *default*, not a new constraint.
    """
    cbar = dict(
        DEFAULT_COLORBAR_KWARGS_ROW
        if horizontal_colorbar
        else DEFAULT_COLORBAR_KWARGS_GRID
    )
    # tick_labelsize joins label_size here rather than in the literal defaults because
    # it was previously absent altogether: the bar's tick labels fell back to rcParams'
    # 10pt while every other size in the figure was 5-9, which read as a different
    # figure's colorbar pasted on. Every text size in the figure now comes from one
    # scale, so that cannot recur silently.
    cbar["label_size"] = scale["colorbar_label"]
    cbar["tick_labelsize"] = scale["colorbar_tick"]
    return {
        "colorbar_kwargs": cbar,
        "title_kwargs": {**DEFAULT_TITLE_KWARGS, "fontsize": scale["title"]},
        "gridline_kwargs": dict(DEFAULT_GRIDLINE_KWARGS),
        "tick_label_kwargs": {
            **DEFAULT_TICK_LABEL_KWARGS,
            "size": scale["tick_label"],
        },
        "row_label_kwargs": {
            **DEFAULT_ROW_LABEL_KWARGS,
            "fontsize": scale["row_label"],
        },
        "metrics_kwargs": {**DEFAULT_METRICS_KWARGS, "fontsize": scale["metrics"]},
        "frame_label_kwargs": {
            **DEFAULT_FRAME_LABEL_KWARGS,
            "fontsize": scale["frame_label"],
        },
        "suptitle_kwargs": {"fontsize": scale["suptitle"]},
        "legend_kwargs": dict(DEFAULT_LEGEND_KWARGS),
        "line_kwargs": dict(DEFAULT_LINE_KWARGS),
    }


def _merged(
    defaults: dict[str, Any], overrides: dict[str, Any] | None
) -> dict[str, Any]:
    """Shallow-merge a ``*_kwargs`` override onto its defaults.

    ``overrides=None`` returns the defaults unchanged.
    """
    return {**defaults, **(overrides or {})}


def _apply_subplot_spacing(fig, *, wspace: float | None, hspace: float | None) -> None:
    """Override ``constrained_layout``'s panel gutter -- ``None`` leaves it alone.

    ``wspace``/``hspace`` are matplotlib's own :class:`.ConstrainedLayoutEngine`
    names (the fraction of a panel's own width/height reserved as a gutter,
    default ``0.02`` each) -- exposed as-is rather than translated, so a value
    a caller already knows from ``plt.subplots_adjust`` carries over unchanged.
    """
    if wspace is None and hspace is None:
        return
    engine = fig.get_layout_engine()
    kwargs = {}
    if wspace is not None:
        kwargs["wspace"] = wspace
    if hspace is not None:
        kwargs["hspace"] = hspace
    engine.set(**kwargs)


def _label_clipped_ends(cbar, norm, *, size: float) -> None:
    """Write the true data extreme at the tip of each extension arrow.

    ``max 29.9`` beyond the top (right) tip, ``min −1.8`` beyond the bottom (left)
    one, only on an end that actually has an arrow. Placed with an offset in points
    from the tip, in the bar's own axes coordinates, so :func:`_align_colorbars`
    moving or resizing the bar moves the text with it. The tip is read off the bar's
    outline rather than assumed, because the arrow's length is matplotlib's to choose.
    """
    data_range = getattr(norm, "_om_data_range", None)
    if data_range is None:
        return
    xy = cbar.outline.get_path().vertices
    horizontal = cbar.orientation == "horizontal"
    # the long axis is x for a horizontal bar, y for a vertical one
    long_axis = xy[:, 0] if horizontal else xy[:, 1]
    ends = (
        (
            "min",
            data_range[0],
            float(long_axis.min()),
            -1,
            cbar.extend in ("min", "both"),
        ),
        (
            "max",
            data_range[1],
            float(long_axis.max()),
            1,
            cbar.extend in ("max", "both"),
        ),
    )
    for end, value, tip, sign, extended in ends:
        if not extended:
            continue
        at = (tip, 0.5) if horizontal else (0.5, tip)
        offset = (3.0 * sign, 0.0) if horizontal else (0.0, 3.0 * sign)
        cbar.ax.annotate(
            _clip_text(end, value),
            xy=at,
            xycoords="axes fraction",
            xytext=offset,
            textcoords="offset points",
            ha=("left" if sign > 0 else "right") if horizontal else "center",
            va="center" if horizontal else ("bottom" if sign > 0 else "top"),
            fontsize=size,
            annotation_clip=False,
        )


def _takes_round_ticks(norm) -> bool:
    """Report whether ``norm`` is a plain linear or log scale a bar can tick by value.

    A ``Normalize``, ``LogNorm`` (or the two-sided ``TwoSlopeNorm``/``CenteredNorm``)
    puts a number on the bar at the place that number sits on the scale, which is what
    round ticks assume. Anything else keeps the ticks it already has: a
    ``BoundaryNorm`` is bands rather than a scale, ``NoNorm`` ticks category indices,
    and a ``PowerNorm`` or ``SymLogNorm`` is not spaced linearly or by decades. Exact
    ``Normalize`` rather than ``isinstance``, since every one of those subclasses it.
    """
    import matplotlib.colors as mcolors

    return type(norm) is mcolors.Normalize or isinstance(
        norm, mcolors.LogNorm | mcolors.TwoSlopeNorm | mcolors.CenteredNorm
    )


def _round_ticks(cbar, norm) -> None:
    """Tick ``cbar`` at round values, spelled as :func:`colorbar_ticks` spells them.

    The one place a static bar's ticks are decided, so every family's bar reads the
    same -- ``0.0, 0.5, 1.0`` rather than a filled-contour bar's ``0.466, 0.911`` band
    edges, a log bar's plain ``0.01, 0.1, 1, 10`` rather than ``10⁻²``, and a true
    minus sign rather than a hyphen. The labels are set verbatim with the ticks, so
    nothing downstream reformats them. A range with nothing to tick leaves the bar's
    own ticks alone.

    Minor tick *labels* go: a log bar spanning less than a few decades otherwise prints
    ``2×10⁻¹`` between the round ones. The minor tick marks themselves may stay.
    """
    import matplotlib.colors as mcolors
    from matplotlib.ticker import NullFormatter

    ticks = colorbar_ticks(norm.vmin, norm.vmax, log=isinstance(norm, mcolors.LogNorm))
    if not ticks.values:
        return
    cbar.set_ticks(list(ticks.values), labels=list(ticks.labels))
    # the bar's long axis is x for a horizontal bar, y for a vertical one
    axis = cbar.ax.xaxis if cbar.orientation == "horizontal" else cbar.ax.yaxis
    axis.set_minor_formatter(NullFormatter())


def _draw_colorbar(
    fig,
    im,
    ax,
    label,
    colorbar_kwargs: dict[str, Any] | None,
    defaults,
    *,
    label_clipped: bool = False,
    round_ticks: bool = True,
):
    """Draw one colorbar from a single merged kwargs dict, split by key prefix.

    ``label_*`` keys go to ``.set_label()``, ``tick_*`` keys go to
    ``.ax.tick_params()``, everything else goes to ``fig.colorbar()`` itself — one
    parameter for the caller, still three separate matplotlib calls underneath,
    since that's genuinely three different methods with non-overlapping kwargs.

    The bar gets an extension arrow at each end that has data beyond it (see
    :func:`_extend_of`), so a clipped scale -- ``robust``, a pinned ``vmin``/``vmax``,
    a difference panel's 98th-percentile range -- says so rather than looking like the
    whole story. An ``extend`` in ``colorbar_kwargs`` wins, ``"neither"`` included.
    ``label_clipped=True`` also writes the true extreme at each arrow's tip.

    The bar is ticked at round values (:func:`_round_ticks`), the same ones the
    interactive bar carries. A ``ticks`` or ``format`` in ``colorbar_kwargs`` wins
    outright, a norm that is not a plain linear or log scale
    (:func:`_takes_round_ticks`) keeps its own ticks, and ``round_ticks=False`` leaves
    the bar for a caller that ticks it itself -- the dates on ``color_by="time"``.
    """
    merged = _merged(defaults, colorbar_kwargs)
    cbar_kw, label_kw, tick_kw = {}, {}, {}
    for k, v in merged.items():
        if k.startswith("label_"):
            label_kw[k.removeprefix("label_")] = v
        elif k.startswith("tick_"):
            tick_kw[k.removeprefix("tick_")] = v
        else:
            cbar_kw[k] = v
    cbar_kw.setdefault("extend", _extend_of(im.norm))
    cbar = fig.colorbar(im, ax=ax, **cbar_kw)
    if (
        round_ticks
        and cbar_kw.get("ticks") is None
        and cbar_kw.get("format") is None
        and _takes_round_ticks(im.norm)
    ):
        _round_ticks(cbar, im.norm)
    if label_clipped:
        _label_clipped_ends(cbar, im.norm, size=tick_kw.get("labelsize", 8))
    if label:
        cbar.set_label(label, **label_kw)
        # an explicitly requested label_size must survive _fit_text_widths
        pinned = _pinned(colorbar_kwargs, "colorbar_kwargs")
        for axis in (cbar.ax.xaxis, cbar.ax.yaxis):
            axis.label._om_size_pinned = pinned
    if tick_kw:
        cbar.ax.tick_params(**tick_kw)
    # Remember which panels this bar belongs to (and how it is oriented) so
    # _align_colorbars can re-fit it to them once the layout is final.
    cbar.ax._om_cbar_parents = list(np.atleast_1d(ax).ravel())
    cbar.ax._om_cbar_horizontal = cbar_kw.get("orientation") == "horizontal"
    cbar.ax._om_cbar_shrink = float(cbar_kw.get("shrink", 1.0))
    cbar.ax._om_cbar_aspect = float(cbar_kw.get("aspect", 20))
    return cbar


@contextlib.contextmanager
def _meshes_hidden(fig):
    """Hide the data artists that cannot affect layout, for the length of the block.

    A map's ``pcolormesh`` is the expensive part of a measuring draw even when nothing
    is painted: ``draw_without_rendering`` still runs its coordinate and path
    transforms, 1858x962 cells per panel. Matplotlib already leaves an artist that is
    clipped to exactly its axes out of the tight bounding box
    (:meth:`~matplotlib.artist.Artist._fully_clipped_to_axes`), since ink inside the
    axes cannot move anything outside it, so such an artist is not worth drawing here
    either. Visibility is put back in ``finally``, so a failed measurement leaves the
    figure as it was. That method is private: should a matplotlib release drop it,
    nothing is hidden and the measuring draw is merely slower.
    """
    from matplotlib.collections import Collection
    from matplotlib.image import AxesImage

    def clipped(artist) -> bool:
        check = getattr(artist, "_fully_clipped_to_axes", None)
        return bool(check()) if callable(check) else False

    hidden = [
        artist
        for ax in fig.axes
        for artist in (*ax.collections, *ax.images)
        if isinstance(artist, Collection | AxesImage)
        and artist.get_visible()
        and clipped(artist)
    ]
    for artist in hidden:
        artist.set_visible(False)
    try:
        yield
    finally:
        for artist in hidden:
            artist.set_visible(True)


def _layout_is_live(fig) -> bool:
    """Whether a layout engine would recompute the axes' positions on the next draw.

    ``fig.set_layout_engine("none")`` on a figure that had an engine leaves matplotlib's
    ``PlaceHolderLayoutEngine`` behind, which is an engine object and moves nothing;
    only a real one (constrained, tight) is live.
    """
    from matplotlib.layout_engine import PlaceHolderLayoutEngine

    engine = fig.get_layout_engine()
    return engine is not None and not isinstance(engine, PlaceHolderLayoutEngine)


def _measure(fig) -> None:
    """Draw ``fig`` to settle its layout and text extents, painting nothing.

    Every layout pass that only needs to know where things ended up goes through here
    rather than ``fig.canvas.draw()``: no pixels are needed, and a map page would
    otherwise rasterize every panel on every pass. The cached Agg renderer
    (``fig.canvas.get_renderer()``) is still valid afterwards.
    """
    with _meshes_hidden(fig):
        fig.draw_without_rendering()


def _align_colorbars(fig, renderer=None) -> None:
    """Re-fit every colorbar to the drawn extent of the panels it describes.

    ``fig.colorbar(im, ax=...)`` under constrained_layout sizes the bar to the
    *gridspec cell*, which is taller (or wider) than the map inside it: the cell also
    holds the title above and the longitude labels below, and a cartopy GeoAxes has a
    fixed aspect, so the map shrinks inside its own slot as well. A vertical bar then
    overshoots the map at both ends — visibly so, since it is the map's own colour
    scale and reads as its ruler.

    Nothing in the layout engine expresses "match that box", so the fix is to measure
    the panels after the layout has settled and set the bar's long axis to their union:
    top to top, bottom to bottom, ignoring the title and axis labelling. ``shrink``
    still applies, now as a fraction of *that* extent, centred.

    Thickness then comes from ``aspect`` — but from the *shortest* bar's new length, one
    value for every bar of the same orientation in the figure, rather than each bar's
    own. A field row pairs one bar spanning two panels with one spanning a single panel,
    and length/aspect applied bar-by-bar makes the long one two and a half times
    fatter than its neighbour.

    The gap to the panels is levelled the same way, and for the same reason: ``pad`` is
    a fraction of the parent's *own* size along the direction the bar is stolen from, so
    the two-panel bar in a field grid is padded off a span twice as wide as the
    difference bar beside it and ends up with twice the gap. One gap in inches, the
    widest of the group, is used for every bar of that orientation.

    The layout engine is stood down first, otherwise the next draw — including the one
    inside ``savefig`` and Jupyter's inline backend — recomputes the positions and
    undoes this.
    """
    caxes = [ax for ax in fig.axes if getattr(ax, "_om_cbar_parents", None)]
    if not caxes:
        return
    if renderer is None:
        _measure(fig)
    fig_w, fig_h = fig.get_size_inches()
    # get_position() is the *active* position, so it reflects the shrinking a
    # fixed-aspect GeoAxes does to itself — but only once a draw has applied it.
    fitted = {}
    for cax in caxes:
        boxes = [p.get_position() for p in cax._om_cbar_parents]
        pos = cax.get_position()
        if cax._om_cbar_horizontal:
            lo, hi = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
            # both families draw a horizontal bar *below* its panels and a vertical one
            # to their right, so the near edge and the sign of the gap are known
            gap_in = (min(b.y0 for b in boxes) - pos.y1) * fig_h
            near = min(b.y0 for b in boxes)
        else:
            lo, hi = min(b.y0 for b in boxes), max(b.y1 for b in boxes)
            gap_in = (pos.x0 - max(b.x1 for b in boxes)) * fig_w
            near = max(b.x1 for b in boxes)
        mid, half = (lo + hi) / 2.0, (hi - lo) * cax._om_cbar_shrink / 2.0
        fitted[cax] = (mid - half, mid + half, near, max(gap_in, 0.0))

    # one thickness and one gap (both in inches) per orientation: the thickness of the
    # shortest bar in the group, the gap of the most generously padded
    thickness, gap = {}, {}
    for cax, (lo, hi, _near, gap_in) in fitted.items():
        horiz = cax._om_cbar_horizontal
        length_in = (hi - lo) * (fig_w if horiz else fig_h)
        thick_in = length_in / max(cax._om_cbar_aspect, 1e-6)
        thickness[horiz] = min(thickness.get(horiz, thick_in), thick_in)
        gap[horiz] = max(gap.get(horiz, gap_in), gap_in)

    fig.set_layout_engine("none")
    for cax, (lo, hi, near, _gap_in) in fitted.items():
        # fig.colorbar() expresses `aspect` as a *box aspect* on the bar's axes, which
        # would shrink the box we set back down to that ratio (the long axis with it,
        # which is the one thing that must not move). We size both axes here, so the
        # constraint has nothing left to do.
        cax.set_box_aspect(None)
        # A bar with extension arrows draws through matplotlib's _ColorbarAxesLocator,
        # which shrinks the body to make room for the arrows *and re-imposes the
        # original aspect as a box aspect on every draw* -- undoing the line above and
        # leaving the bar a fraction of the panels' width. The stored value is what it
        # reads, so clear that; the shrink for the arrows themselves stays, which is
        # what keeps their tips level with the panels' edges.
        if isinstance(getattr(cax, "_colorbar_info", None), dict):
            cax._colorbar_info["aspect"] = None
        if cax._om_cbar_horizontal:
            height = thickness[True] / fig_h
            top = near - gap[True] / fig_h
            cax.set_position([lo, top - height, hi - lo, height])
        else:
            width = thickness[False] / fig_w
            cax.set_position([near + gap[False] / fig_w, lo, width, hi - lo])


#: Air (display points) kept between a colorbar's labelling and the panel beside it.
_CBAR_CLEARANCE = 2.0

#: The smallest a colorbar's label or ticks are shrunk to when they cannot otherwise
#: clear a neighboring panel (points) -- the floor the rest of the figure's text keeps.
_CBAR_TYPE_FLOOR = 6.0

#: Air kept between two tick labels on one colorbar, as a multiple of the type's size.
_TICK_LABEL_GAP = 0.3


def _thin_colorbar_ticks(fig, renderer) -> bool:
    """Drop every second tick of a colorbar whose tick labels run into each other.

    A bar ticks at round values whatever its length (:func:`_round_ticks`), which is
    right for a bar the width of a page and runs ``−15−10 −5`` together on the 1.5-inch
    bar under a narrow map. Measured after the layout has settled, when the bar's length
    is known; only a bar whose labels actually crowd is touched, and the surviving ticks
    keep their round values. Returns whether any bar was thinned, so the caller measures
    again.
    """
    from matplotlib.ticker import FixedLocator

    changed = False
    for cax in fig.axes:
        if not getattr(cax, "_om_cbar_parents", None):
            continue
        horizontal = cax._om_cbar_horizontal
        axis = cax.xaxis if horizontal else cax.yaxis
        if not isinstance(axis.get_major_locator(), FixedLocator):
            continue  # a bar that ticks itself (the dates of a time bar) is left to it
        labels = [t for t in axis.get_ticklabels() if t.get_visible() and t.get_text()]
        if len(labels) < 3:
            continue
        boxes = [t.get_window_extent(renderer) for t in labels]
        size_px = labels[0].get_fontsize() * fig.dpi / 72.0
        # the clear space between two boxes on one line, whichever way the axis runs
        gaps = [
            max(b.x0 - a.x1, a.x0 - b.x1)
            if horizontal
            else max(b.y0 - a.y1, a.y0 - b.y1)
            for a, b in pairwise(boxes)
        ]
        if min(gaps) >= _TICK_LABEL_GAP * size_px:
            continue
        ticks = list(axis.get_ticklocs())
        texts = [t.get_text() for t in axis.get_ticklabels()]
        if len(ticks) != len(texts):  # pragma: no cover - a locator with no fixed ticks
            continue
        # every second tick, starting so that zero (a difference bar's anchor) survives
        zero = next((i for i, t in enumerate(ticks) if t == 0), 0)
        keep = slice(zero % 2, None, 2)
        set_ticks = cax.set_xticks if horizontal else cax.set_yticks
        set_ticks(ticks[keep], labels=texts[keep])
        changed = True
    return changed


def _clear_colorbar_labels(fig, renderer) -> bool:
    """Pull a colorbar's labelling back from any panel it has run into.

    A bar sits in the gutter between two columns of maps, and what is drawn beside it --
    tick labels, then the axis label (``[PSU]``, ``test − reference [mmol/m³]``) -- is
    as wide as its text, not as wide as the gutter: four-character ticks and a label
    that has not been shortened leave the label on top of the next map's frame. Measured
    after the layout and the bars' own alignment have settled, since that is when the
    gutter's width is known.

    For each bar whose labelling reaches into another panel, the label is first moved
    closer to the ticks (down to a point of padding), then the bar is moved toward its
    own panel (by at most half the gap between them), and what is left is taken out of
    the bar's own thickness, never below half of it. Bars that already clear their
    neighbours are not touched. Returns whether anything moved, so the caller measures
    again.

    A bar is only moved once the layout engine has been stood down (see
    :func:`_align_colorbars`); under a live one the move would be undone on the next
    draw, so there is nothing to do.
    """
    if _layout_is_live(fig):
        return False
    caxes = [ax for ax in fig.axes if getattr(ax, "_om_cbar_parents", None)]
    if not caxes:
        return False
    panels = [
        ax
        for ax in fig.axes
        if ax.get_visible() and not getattr(ax, "_om_cbar_parents", None)
    ]
    # display pixels, like every extent measured below (not inches)
    fig_w, fig_h = fig.bbox.width, fig.bbox.height
    px_per_pt = fig.dpi / 72.0
    changed = False
    moved: dict = {}  # bar -> pixels it was brought toward its own panel
    for cax in caxes:
        horizontal = cax._om_cbar_horizontal
        axis = cax.xaxis if horizontal else cax.yaxis
        ticks = cax.get_xticklabels() if horizontal else cax.get_yticklabels()
        texts = [t for t in (axis.label, *ticks) if t.get_visible() and t.get_text()]
        if not texts:
            continue
        boxes = [t.get_window_extent(renderer) for t in texts]
        bar = cax.get_window_extent(renderer)
        owned = set(cax._om_cbar_parents)
        clearance = _CBAR_CLEARANCE * px_per_pt
        if horizontal:
            # a bar below its panels: its labelling reaches *down* into the next row
            reach = min(b.y0 for b in boxes)
            hit = [
                p.get_window_extent(renderer).y1
                for p in panels
                if p not in owned
                and (b := p.get_window_extent(renderer)).x1 > bar.x0
                and b.x0 < bar.x1
                and b.y1 <= bar.y0
                and b.y1 > reach - clearance
            ]
            overlap = max(hit) - reach + clearance if hit else 0.0
        else:
            # a bar beside its panels: its labelling reaches *right*, into the next one
            reach = max(b.x1 for b in boxes)
            hit = [
                b.x0
                for p in panels
                if p not in owned
                and (b := p.get_window_extent(renderer)).y1 > bar.y0
                and b.y0 < bar.y1
                and b.x0 >= bar.x0
                and b.x0 < reach + clearance
            ]
            # the figure's own right edge stops a last column's labelling just as a
            # neighbor's map stops the others'
            if reach + clearance > fig_w:
                hit.append(fig_w)
            overlap = reach + clearance - min(hit) if hit else 0.0
        if overlap <= 0:
            continue
        # first closer to the ticks (the label's padding), then a thinner bar
        pad = float(axis.labelpad)
        taken = min(max(pad - 1.0, 0.0), overlap / px_per_pt)
        if taken > 0:
            axis.labelpad = pad - taken
            overlap -= taken * px_per_pt
        parents = [p.get_window_extent(renderer) for p in cax._om_cbar_parents]
        if overlap > 0:
            # then toward its own panel, by at most half the gap between them
            pos = cax.get_position()
            if horizontal:
                room = max((min(b.y0 for b in parents) - bar.y1) / 2.0, 0.0)
                move = min(room, overlap)
                cax.set_position([pos.x0, pos.y0 + move / fig_h, pos.width, pos.height])
            else:
                room = max((bar.x0 - max(b.x1 for b in parents)) / 2.0, 0.0)
                move = min(room, overlap)
                cax.set_position([pos.x0 - move / fig_w, pos.y0, pos.width, pos.height])
            overlap -= move
            moved[cax] = move
        if overlap > 0:
            # and what is left out of the bar's own thickness, never below half of it
            pos = cax.get_position()
            if horizontal:
                thinner = max(pos.height - overlap / fig_h, pos.height * 0.5)
                top = pos.y0 + pos.height
                cax.set_position([pos.x0, top - thinner, pos.width, thinner])
            else:
                thinner = max(pos.width - overlap / fig_w, pos.width * 0.5)
                cax.set_position([pos.x0, pos.y0, thinner, pos.height])
        if overlap > 0:
            # last, the type itself: the label first, then the ticks, each only as far
            # as the overlap needs and never past the floor the rest of the figure's
            # text is held to. Along the bar a label's thickness is its own size, so
            # the shrink is proportional.
            for group in ([axis.label], [t for t in ticks if t.get_text()]):
                group = [
                    t
                    for t in group
                    if t.get_visible()
                    and t.get_text()
                    and not getattr(t, "_om_size_pinned", False)
                ]
                if overlap <= 0 or not group:
                    continue
                thickness = max(
                    t.get_window_extent(renderer).height
                    if horizontal
                    else t.get_window_extent(renderer).width
                    for t in group
                )
                size = max(t.get_fontsize() for t in group)
                floor = min(size, _CBAR_TYPE_FLOOR)
                new_size = max(size * (1.0 - overlap / max(thickness, 1e-6)), floor)
                overlap -= thickness * (1.0 - new_size / size)
                for t in group:
                    t.set_fontsize(min(t.get_fontsize(), new_size))
        changed = True
    _level_moved_colorbars(fig, moved)
    return changed


def _level_moved_colorbars(fig, moved: dict) -> None:
    """Give every bar of an orientation the same gap after some of them were moved.

    :func:`_align_colorbars` levels the gap between each bar and its panels, one value
    per orientation; moving only the bars whose labelling ran into a neighbor would
    leave the others with a different one (a field grid's far-right bar, which has the
    figure's edge to clear, ends up with half the gap of the bars beside it). The rest
    follow by the same distance -- toward their own panel, so their clearance only
    grows.
    """
    for horizontal in (True, False):
        group = [c for c in fig.axes if getattr(c, "_om_cbar_parents", None)]
        group = [c for c in group if c._om_cbar_horizontal is horizontal]
        target = max((moved.get(c, 0.0) for c in group), default=0.0)
        if target <= 0:
            continue
        fig_w, fig_h = fig.bbox.width, fig.bbox.height
        for cax in group:
            extra = target - moved.get(cax, 0.0)
            if extra <= 0:
                continue
            pos = cax.get_position()
            if horizontal:
                cax.set_position(
                    [pos.x0, pos.y0 + extra / fig_h, pos.width, pos.height]
                )
            else:
                cax.set_position(
                    [pos.x0 - extra / fig_w, pos.y0, pos.width, pos.height]
                )


def _level_row_gaps(fig, axes) -> None:
    """Space a stacked grid's rows evenly, whatever each row's decorations were.

    Constrained layout reserves room around every row for whatever sticks out of it, and
    a colorbar's extension arrows do: a row whose bars have arrows is given a few more
    pixels than one whose bars are closed, so the gaps between rows come out unequal
    for a reason nothing on the page explains. Once the layout has settled, the first
    and last rows are kept where they are and every row between is moved to the evenly
    spaced position, together with its colorbars. The layout engine is stood down, as
    :func:`_align_colorbars` does next and for the same reason (a later draw would
    recompute the positions and undo this).

    ``axes`` is the 2-D grid of panel axes, one row per entry; a grid of fewer than
    three rows has no inner row to move and is left alone.
    """
    rows = [list(np.atleast_1d(row).ravel()) for row in axes]
    if len(rows) < 3:
        return
    _measure(fig)
    tops = [max(ax.get_position().y1 for ax in row) for row in rows]
    first, last = tops[0], tops[-1]
    fig.set_layout_engine("none")
    for i, row in enumerate(rows[1:-1], start=1):
        dy = (first + (last - first) * i / (len(rows) - 1)) - tops[i]
        members = set(row)
        for ax in fig.axes:
            parents = getattr(ax, "_om_cbar_parents", None)
            if ax in members or (parents and members.intersection(parents)):
                ax.set_position(ax.get_position(original=True).translated(0.0, dy))


def _add_row_label(ax, text: str, row_label_kwargs: dict[str, Any]) -> None:
    """Write a rotated label at the left edge of the row ``ax`` starts.

    The x here is provisional; :func:`_clear_row_labels` moves it once the layout is
    final and the latitude labels it must clear have a measurable width. Deliberately
    NOT ``set_ylabel``: constrained_layout does not see cartopy's gridline labels (they
    are free artists, not ytick labels), so it packs the axes against the ylabel alone
    and the latitude labels land on top of it no matter how large a labelpad is set. A
    free text artist takes no part in the layout, so it can be placed after the fact
    without the layout shifting back underneath it.
    """
    ax._om_row_label = ax.text(
        -0.18, 0.5, text, transform=ax.transAxes, **row_label_kwargs
    )
    label = ax._om_row_label
    plain = label.get_tightbbox

    def tightbbox(renderer=None):
        """Count the label's width in the layout, but not its overhang in height.

        ``Axes.get_tightbbox`` counts every child text, so a label longer than its
        row (rotated, "chlorophyll a std of monthly means" is ~1.5in of type against
        a ~0.9in panel) had its overhang reserved above and below the axes by
        constrained_layout, crushing the maps to slivers. Its room on the left is
        still reserved; its length is brought within the row by
        :func:`_wrap_row_labels`.
        """
        from matplotlib.transforms import Bbox

        box = plain(renderer)
        if box is None or renderer is None:
            return box
        rows = ax.get_window_extent(renderer)
        return Bbox.from_extents(
            box.x0, max(box.y0, rows.y0), box.x1, min(box.y1, rows.y1)
        )

    label.get_tightbbox = tightbbox


def _basemap(
    ax,
    *,
    gridline_kwargs: dict[str, Any],
    tick_label_kwargs: dict[str, Any],
    left_labels: bool | None = None,
    bottom_labels: bool | None = None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
):
    """Land fill, coastlines and labelled gridlines — what every map panel shares.

    Extracted from :func:`_draw_map` so a family with no field to draw (the
    ``locations`` map) still gets exactly this package's basemap rather than a
    near-copy that drifts. Returns the gridliner.

    ``coastline_resolution`` (see :mod:`ocean_metrics.plot.coastline`) picks the
    dataset: ``"auto"`` (the default) leaves cartopy's own ``AdaptiveScaler`` to pick
    a Natural Earth scale from the panel's extent, a fixed ``"110m"``/``"50m"``/
    ``"10m"`` pins one, and a GSHHS scale (``"coarse"``..``"full"``) draws from that
    finer dataset instead — GSHHS ``levels=[1]`` is land, drawn twice (a filled
    polygon, then its edge) since :class:`~cartopy.feature.GSHHSFeature` has no
    separate coastline-only feature the way Natural Earth does.

    ``land`` controls the grey land fill, which otherwise paints over any data drawn
    underneath it: ``True`` (the default) is today's opaque ``"0.85"`` fill, a float
    in ``[0, 1]`` fades that fill to the given opacity (data shows through) while
    still drawing the coastline outline, and ``False`` draws neither fill nor
    outline — a completely bare map.
    """
    import cartopy.feature as cfeature

    if land is not True and land is not False:
        if not isinstance(land, (int, float)) or not 0.0 <= land <= 1.0:
            raise ValueError("land must be True, False, or a number in [0, 1]")
    resolution = normalize_coastline_resolution(coastline_resolution)
    if land is not False:
        fill_alpha = 1.0 if land is True else float(land)
        if is_gshhs(resolution):
            land_feature = cfeature.GSHHSFeature(scale=resolution, levels=[1])
            if fill_alpha > 0:
                ax.add_feature(
                    land_feature,
                    facecolor="0.85",
                    edgecolor="none",
                    alpha=fill_alpha,
                    zorder=2,
                )
            ax.add_feature(
                land_feature,
                facecolor="none",
                edgecolor="black",
                linewidth=0.4,
                zorder=3,
            )
        else:
            land_feature = (
                cfeature.LAND
                if resolution == "auto"
                else cfeature.LAND.with_scale(resolution)
            )
            if fill_alpha > 0:
                ax.add_feature(
                    land_feature, facecolor="0.85", alpha=fill_alpha, zorder=2
                )
            ax.coastlines(resolution=resolution, linewidth=0.4, zorder=3)
    gl = ax.gridlines(draw_labels=True, **gridline_kwargs)
    gl.top_labels = gl.right_labels = False
    if left_labels is not None:
        gl.left_labels = left_labels
    if bottom_labels is not None:
        gl.bottom_labels = bottom_labels
    gl.xlabel_style = gl.ylabel_style = dict(tick_label_kwargs)
    return gl


#: Latitude (degrees) a domain's mid-latitude is held to when stretching it: 1/cos
#: blows up at the pole, and a map up there is a polar projection's job, not this one's.
_STRETCH_LAT_CAP = 80.0


def _lat_stretch(lat_lo: float, lat_hi: float) -> float:
    """How much longer a degree of latitude is drawn than a degree of longitude.

    PlateCarree spends the same length on both, which is true only at the equator: a
    degree of longitude is ``cos(lat)`` as long as one of latitude, so at Cook Inlet
    (~60N) every map came out about twice too wide. ``1 / cos(lat0)``, ``lat0`` being
    the middle of ``[lat_lo, lat_hi]``, is the data aspect that undoes it -- the axes'
    own aspect here, and what :func:`_aspect_of` divides the degree shape by so every
    panel is *sized* to the shape it will be drawn at. ``1`` on an equatorial domain.
    """
    lat0 = np.clip((lat_lo + lat_hi) / 2.0, -_STRETCH_LAT_CAP, _STRETCH_LAT_CAP)
    return float(1.0 / np.cos(np.radians(lat0)))


def _stretch_of(da) -> float:
    """:func:`_lat_stretch` of one field's own latitudes (``1`` when it has none)."""
    try:
        lat = np.asarray(da["lat"], dtype="float64")
        return _lat_stretch(float(np.nanmin(lat)), float(np.nanmax(lat)))
    except Exception:  # pragma: no cover - unlabelled coords; draw in plain degrees
        return 1.0


def _true_shape(ax, stretch: float) -> None:
    """Give a map's axes the data aspect that draws its domain in true shape.

    Cartopy sets ``"equal"`` (one degree is as long either way); ``stretch`` replaces
    it. ``adjustable="box"`` so the *box* takes the shape and the view keeps the extent
    it was given. It is the axes' own data aspect, so the 180-centred frame a dateline
    straddler gets (:func:`_map_projection`) needs nothing special: both are degrees.
    """
    ax.set_aspect(stretch, adjustable="box")


def _map_projection(*fields):
    """Return a PlateCarree centred so every field's longitudes stay contiguous.

    A lane straddling the antimeridian (a 0-360 domain, as a Pacific model has)
    splits at the edges of the default ``central_longitude=0`` frame — the basin torn
    across both edges with a blank Atlantic between — so centring the frame on 180 puts
    the seam back outside the data. Only the *axes* projection moves; the ``transform=``
    handed to pcolormesh stays plain :class:`~cartopy.crs.PlateCarree`, because the
    coordinates are geographic degrees wherever the frame is centred.

    Straddling is decided by :func:`~ocean_metrics.align.natural_convention`, the same
    span-based test ``align`` uses — not by ``lon.max() > 180``, which only sees a
    straddle when the coordinates happen to be *stored* in 0-360. A pair aligned onto a
    ±180 reference grid keeps a straddling Pacific domain's longitudes in ±180
    (``lon.max() <= 180``) while it still straddles, and the raw-value test missed
    exactly that case.
    """
    import cartopy.crs as ccrs

    from ocean_metrics.align import natural_convention
    from ocean_metrics.plot.proj_check import warn_projection_skew

    # Every geo panel drawn here goes through cartopy, so this is the one place to
    # catch a broken cartopy/PROJ pairing (see ocean_metrics.plot.proj_check) for the
    # whole static family — cheap, since the check itself is cached per process.
    warn_projection_skew()
    for field in fields:
        if field is None or "lon" not in getattr(field, "coords", ()):
            continue
        if natural_convention(field) == "0-360":
            return ccrs.PlateCarree(central_longitude=180.0)
    return ccrs.PlateCarree()


def domain_ring(domain) -> np.ndarray | None:
    """Normalize a ``domain`` plot option to a closed ``(N, 2)`` ``[lon, lat]`` ring.

    Accepts either spelling the option is documented to take: the ``(lon_min,
    lat_min, lon_max, lat_max)`` bbox every family has always drawn, or the ``(N, 2)``
    vertex ring :func:`ocean_metrics.comparison._outline_of` hands back for a
    curvilinear source's true (possibly rotated) grid shape. ``None`` stays ``None``
    (no outline drawn). Shared with :mod:`ocean_metrics.plot.holoviews_renderer` so the
    two renderers agree on what the option means.
    """
    if domain is None:
        return None
    arr = np.asarray(domain, dtype="float64")
    if arr.shape == (4,):
        lo0, la0, lo1, la1 = arr
        return np.array([[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]])
    if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] >= 3:
        if not np.allclose(arr[0], arr[-1]):
            arr = np.vstack([arr, arr[:1]])
        return arr
    raise ValueError(
        "domain must be a (lon_min, lat_min, lon_max, lat_max) bbox or an (N, 2) "
        f"[lon, lat] ring, got an array of shape {arr.shape}."
    )


#: Where a map's overlay lines sit: over the fill (matplotlib's default of 1) and the
#: land (2), under the coastline (3) and the domain ring (4). A section's overlay shares
#: the land's level (:data:`_OVERLAY_ZORDER`) since a section has no land to tie with.
_MAP_OVERLAY_ZORDER = 2.5


def _lanes(aligned, test_name: str, reference_name: str) -> dict[str, Any]:
    """Return a comparison row's ``{"test", "reference"}`` maps, by whatever names."""
    return {"test": aligned[test_name], "reference": aligned[reference_name]}


def _map_overlays(raws, panels, spec) -> tuple[list[Any], tuple[float, ...]]:
    """Prepare every map panel's overlay, and pick the figure's one set of levels.

    The map counterpart of :func:`_section_overlays`. ``raws`` and ``panels`` are the
    figure's items' raw overlays and the maps they are drawn over, in the same order:
    a raw overlay is ``None`` (no lines), one DataArray over a panel that is one
    DataArray, or a ``{"test", "reference"}`` pair over a panel that is a dict of the
    same two lanes (a comparison row -- the difference lane never gets lines; a lane
    that is ``None`` draws none). Each overlay is checked against its panel
    (:func:`ocean_metrics.plot.map_contours.check_map_overlay`) and turned into the
    ``(lon, lat, values)`` a contour takes
    (:func:`~ocean_metrics.plot.map_contours.map_contour_arrays`); unlike a section's it
    is never regridded onto the panel, since a line lives in longitude and latitude.

    The levels are decided once over every ``values`` array pooled
    (:func:`_pooled_levels`), so every panel of every row shows the same lines.
    Everything is prepared before anything is drawn, so a refused overlay fails before
    a figure exists.
    """
    from ocean_metrics.plot.map_contours import prepare_map_overlay

    def prepare(raw, panel):
        return None if raw is None else prepare_map_overlay(raw, panel)

    overlays: list[Any] = []
    for raw, panel in zip(raws, panels, strict=True):
        if raw is None:
            overlays.append(None)
        elif isinstance(raw, Mapping):
            overlays.append(
                {
                    lane: prepare(raw.get(lane), panel[lane])
                    for lane in ("test", "reference")
                }
            )
        else:
            overlays.append(prepare(raw, panel))
    arrays = [
        found[2]
        for overlay in overlays
        if overlay is not None
        for found in (overlay.values() if isinstance(overlay, dict) else (overlay,))
        if found is not None
    ]
    return overlays, _pooled_levels(arrays, spec)


def _draw_map_overlay(
    ax,
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    levels: Sequence[float],
    contour_kwargs: Mapping[str, Any] | None,
    *,
    fontsize: float,
) -> None:
    """Draw one map panel's overlay contour lines at ``levels``.

    ``arrays`` is :func:`~ocean_metrics.plot.map_contours.map_contour_arrays`' return:
    the overlay's own longitudes and latitudes (in the convention the panel is
    contiguous in) and values, handed to ``ax.contour`` with the same
    ``transform=PlateCarree()`` the fill uses, so cartopy puts the lines wherever the
    axes' own frame (centred on 180 for a dateline-straddling domain) puts the fill.
    Styled exactly as a section's lines are (:func:`_overlay_style`), at
    :data:`_MAP_OVERLAY_ZORDER`; a panel with no finite value, or a flat one, draws
    nothing. The labels wait for :func:`_label_overlays`, as a section's do.

    A global overlay over a regional panel is already cut to the panel's own
    extent (``map_contour_arrays``), but with half a degree of slack, which
    matplotlib would fold into the data limits and so widen the panel. The view
    the fill has set is read before the lines are drawn and pinned after, so lines are
    context the view does not frame itself around -- as the domain ring is.
    """
    import cartopy.crs as ccrs

    style, fmt, labelled = _overlay_style(contour_kwargs, _MAP_OVERLAY_ZORDER)
    x, y, z = arrays
    z = np.ma.masked_invalid(z)
    finite = z.compressed()
    if finite.size == 0 or not finite.min() < finite.max():
        return
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    lines = ax.contour(
        x, y, z, levels=list(levels), transform=ccrs.PlateCarree(), **style
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    _stash_labels(ax, lines, fmt, labelled, fontsize)


def _draw_map(
    ax,
    da,
    *,
    label: str | None,
    cmap,
    norm,
    mark: str,
    domain: tuple[float, float, float, float] | np.ndarray | None,
    gridline_kwargs: dict[str, Any],
    tick_label_kwargs: dict[str, Any],
    title_kwargs: dict[str, Any],
    left_labels: bool | None = None,
    bottom_labels: bool | None = None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    overlay: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    levels: Sequence[float] = (),
    contour_kwargs: Mapping[str, Any] | None = None,
    contour_fontsize: float = 8.0,
):
    """Draw one map panel into ``ax`` and return its mappable.

    Everything every map in this module has in common: the field, the land mask,
    coastlines, gridlines, the optional model-domain outline and the title. Shared by
    :func:`_draw_row` and :func:`field_facet` so that the two families cannot drift
    apart on what a map of this package looks like — a change to the coastline weight
    or the land grey should not be a change to only half the figures.

    ``left_labels``/``bottom_labels`` of ``None`` leave cartopy's ``draw_labels=True``
    default standing, i.e. every panel labels its own axes; ``True``/``False`` set them
    explicitly, which is how a grid shows each axis once.

    ``coastline_resolution``/``land`` are forwarded to :func:`_basemap` — see there.

    ``overlay`` is :func:`_map_overlays`' ``(lon, lat, values)`` for this panel, or
    ``None`` for no lines; ``levels``/``contour_kwargs``/``contour_fontsize`` are the
    figure's (see :func:`_draw_map_overlay`). The lines go over the fill, the land and
    the grid but under the coastline, and wait for :func:`_label_overlays` to be
    labelled.
    """
    import cartopy.crs as ccrs

    proj = ccrs.PlateCarree()
    draw = getattr(ax, "contourf" if mark == "contourf" else "pcolormesh")
    kw = _contour_kw(norm) if mark == "contourf" else {}
    im = draw(da["lon"], da["lat"], da, transform=proj, cmap=cmap, norm=norm, **kw)
    if overlay is not None and len(levels):
        _draw_map_overlay(
            ax, overlay, levels, contour_kwargs, fontsize=contour_fontsize
        )
    # the one place every field/skill/movie map passes through, so the one place that
    # draws them all in true shape rather than in equal-length degrees
    _true_shape(ax, _stretch_of(da))
    _basemap(
        ax,
        gridline_kwargs=gridline_kwargs,
        tick_label_kwargs=tick_label_kwargs,
        left_labels=left_labels,
        bottom_labels=bottom_labels,
        coastline_resolution=coastline_resolution,
        land=land,
    )
    ring = domain_ring(domain)
    if ring is not None:
        from matplotlib.lines import Line2D

        # add_artist rather than ax.plot: the ring is context, not data the view
        # should frame itself around -- ax.plot folds it into dataLim, so a small
        # spatial subset's axes would autoscale out to the whole model domain the
        # moment its (much larger) outline is drawn. add_artist skips that update
        # while still leaving the ring itself drawn and enumerable (ax.get_lines()
        # still finds it) -- the matplotlib equivalent of holoviews'
        # apply_ranges=False on the same overlay
        # (ocean_metrics.plot.holoviews_renderer._domain_overlay).
        ax.add_artist(
            Line2D(
                ring[:, 0],
                ring[:, 1],
                transform=proj._as_mpl_transform(ax),
                color="k",
                lw=0.6,
                ls="--",
                zorder=4,
            )
        )
    # Always set_title, even to "": the point is not the text but the explicit ``y`` in
    # title_kwargs, which clears matplotlib's ``_autotitlepos`` and so skips the
    # automatic placement that goes infinite over a cartopy GeoAxes (see
    # DEFAULT_TITLE_KWARGS). An axes that never had set_title called keeps automatic
    # placement, reports a NaN tight bbox on matplotlib 3.11, and is dropped from
    # ``bbox_inches="tight"`` -- which is every panel below the top row of a two-axis
    # facet grid, where the label is deliberately None.
    ax.set_title(label or "", **title_kwargs)
    return im


def _draw_row(
    axes,
    aligned,
    *,
    test_name: str,
    reference_name: str,
    labels: tuple[str, str],
    units: str | None,
    standard_name: str | None,
    metrics: dict[str, Any] | None,
    mark: str,
    domain: tuple[float, float, float, float] | np.ndarray | None,
    row_label: str | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    row_label_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    seq_norm: Any = None,
    div_norm: Any = None,
    shared_axis_labels: bool = True,
    is_bottom_row: bool = True,
    defaults: dict[str, dict[str, Any]] | None = None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    statistic: str | None = None,
    overlays: Mapping[str, Any] | None = None,
    levels: Sequence[float] = (),
    contour_kwargs: Mapping[str, Any] | None = None,
    contour_fontsize: float = 8.0,
):
    """Draw one test|reference|difference row into three existing cartopy axes.

    ``seq_norm``/``div_norm``, if given, override the row's own colour limits —
    how :func:`field_grid`'s ``shared_limits=True`` makes every row share one
    scale instead of each computing its own. ``robust`` means what it does in
    :func:`_limits`, and is ignored once ``seq_norm`` is given; ``vmin``/``vmax`` pin
    the test/reference scale likewise (the difference panel keeps its own).

    ``titles=`` overrides this row's three panel titles by hand -- test,
    reference, difference, in that order -- with ``None`` at a position
    keeping that panel's own (``labels``-derived, or ``"difference"``) title;
    see :func:`ocean_metrics.plot._titles.resolve_titles`.

    ``shared_axis_labels=True`` (the default) draws grid lines on every panel but
    only draws coordinate *labels* on the leftmost panel (latitude) and, if
    ``is_bottom_row``, every panel (longitude) — the usual convention for a grid of
    maps sharing axes, since three side-by-side copies of the same latitude labels
    say nothing three copies didn't already say once. Set ``False`` to label every
    panel's axes independently, as every version before this one did.

    ``defaults`` is the caller's :func:`_style_defaults` — the font sizes it derived
    from the figure's geometry, merged with the fixed style choices. Passed in rather
    than recomputed because the sizes belong to the whole figure, and a row cannot see
    how many other rows are sharing the page with it.

    ``diff_quantile`` is the share of ``|difference|`` the difference panel's symmetric
    range spans (default the 98th percentile; ``robust`` sets it too when this is
    ``None`` -- see :func:`~ocean_metrics.plot._colorbar.resolve_diff_quantile`); it is
    ignored once ``div_norm`` is given.

    ``statistic`` is the reduction the row's fields are the result of, if they are one
    (:func:`ocean_metrics.plot._statistic.statistic_of`): a spread has no pinned range or
    log scale, and its units are printed readably (``°C²``) on the colour bars.

    ``overlays`` is this row's :func:`_map_overlays` entry -- a ``{"test",
    "reference"}`` pair of contour arrays (a lane may be ``None``), or ``None`` for no
    lines. The test lines go over the test panel and the reference lines over the
    reference panel; the difference panel never gets any. ``levels``,
    ``contour_kwargs`` and ``contour_fontsize`` are the figure's, as in
    :func:`_draw_map`.
    """
    import matplotlib.colors as mcolors

    defaults = defaults or _style_defaults(reference_scale(), horizontal_colorbar=True)
    title_pinned = _pinned(title_kwargs, "title_kwargs")
    row_label_pinned = _pinned(row_label_kwargs, "row_label_kwargs")
    title_kwargs = _merged(defaults["title_kwargs"], title_kwargs)
    gridline_kwargs = _merged(defaults["gridline_kwargs"], gridline_kwargs)
    tick_label_kwargs = _merged(defaults["tick_label_kwargs"], tick_label_kwargs)
    row_label_kwargs = _merged(defaults["row_label_kwargs"], row_label_kwargs)
    metrics_kwargs = _merged(defaults["metrics_kwargs"], metrics_kwargs)

    t, r, d = aligned[test_name], aligned[reference_name], aligned["difference"]
    tl, rl = labels
    seq, div = cmaps_for(standard_name, statistic=statistic)
    if seq_norm is None:
        lo, hi = _limits(
            t,
            r,
            log=is_log(standard_name, statistic),
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        seq_norm = _with_range(
            norm_for(
                standard_name,
                lo,
                hi,
                user_vmin=vmin,
                user_vmax=vmax,
                statistic=statistic,
            ),
            t,
            r,
        )
    if div_norm is None:
        dmax = difference_limit(d, resolve_diff_quantile(diff_quantile, robust))
        div_norm = _with_range(mcolors.Normalize(vmin=-dmax, vmax=dmax), d)

    resolved_titles = _titles.resolve_titles([tl, rl, "difference"], titles)
    panels = [
        (t, resolved_titles[0], seq, seq_norm),
        (r, resolved_titles[1], seq, seq_norm),
        (d, resolved_titles[2], div, div_norm),
    ]
    lane_overlays = (
        (overlays or {}).get("test"),
        (overlays or {}).get("reference"),
        None,  # a difference has no isolines of its own
    )
    ims = []
    for j, (ax, (da, lab, cmap, norm)) in enumerate(zip(axes, panels, strict=True)):
        # None leaves every panel labelling its own axes, as every version before
        # shared_axis_labels existed did.
        ims.append(
            _draw_map(
                ax,
                da,
                label=lab,
                cmap=cmap,
                norm=norm,
                mark=mark,
                domain=domain,
                gridline_kwargs=gridline_kwargs,
                tick_label_kwargs=tick_label_kwargs,
                title_kwargs=title_kwargs,
                left_labels=(j == 0) if shared_axis_labels else None,
                bottom_labels=is_bottom_row if shared_axis_labels else None,
                coastline_resolution=coastline_resolution,
                land=land,
                overlay=lane_overlays[j],
                levels=levels,
                contour_kwargs=contour_kwargs,
                contour_fontsize=contour_fontsize,
            )
        )
        ax.title._om_size_pinned = title_pinned

    if row_label:
        _add_row_label(axes[0], row_label, row_label_kwargs)
        axes[0]._om_row_label._om_size_pinned = row_label_pinned
    if metrics:
        # stashed on the axes, as the row label is, so that field_movie can retext it
        # per frame rather than re-deriving where the box was put
        axes[2]._om_metrics_text = axes[2].text(
            0.02,
            0.02,
            _metrics_text(metrics, metric_keys),
            transform=axes[2].transAxes,
            zorder=5,
            **metrics_kwargs,
        )
    return ims, bracketed_units(units, statistic)


def _draw_section_row(
    axes,
    values: dict[str, Any],
    geometry,
    *,
    labels: tuple[str, str],
    units: str | None,
    standard_name: str | None,
    metrics: dict[str, Any] | None,
    mark: str,
    row_label: str | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    title_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    row_label_kwargs: dict[str, Any] | None = None,
    seq_norm: Any = None,
    div_norm: Any = None,
    shared_axis_labels: bool = True,
    scale: dict[str, float],
    defaults: dict[str, dict[str, Any]],
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    statistic: str | None = None,
    fill_levels: Any = None,
    overlays: Mapping[str, Any] | None = None,
    levels: Sequence[float] = (),
    contour_kwargs: Mapping[str, Any] | None = None,
    seafloor: tuple[np.ndarray, np.ndarray] | None = None,
    casts: Sequence[Any] | None = None,
    ylim_bottom: float | None = None,
    seafloor_kwargs: Mapping[str, Any] | None = None,
    cast_kwargs: Mapping[str, Any] | None = None,
):
    """Draw one test|reference|difference section row into three existing axes.

    The section counterpart of :func:`_draw_row`: the same shared/symmetric colour
    norms and corner metrics box, but drawn as :func:`section` draws its one panel
    (grey facecolor for below-bathymetry/off-domain cells, positive-down depth with
    the y-axis inverted) rather than as a map — these are plain Cartesian axes, not
    cartopy ``GeoAxes``, so there is no gridliner, no coastline, no domain ring.

    ``values``/``geometry`` are :func:`ocean_metrics.plot.section.prepare_section_row`'s
    own return, unpacked by the caller so this function stays a pure drawing step.
    ``robust`` means what it does in :func:`_limits`, and is ignored once ``seq_norm``
    is given; so are ``vmin``/``vmax``. ``titles=`` overrides this row's three panel
    titles by hand -- test, reference, difference, in that order -- with ``None`` at a
    position keeping that panel's own title; see
    :func:`ocean_metrics.plot._titles.resolve_titles`.

    ``seq_norm``/``div_norm``, if given, override this row's own colour limits -- how
    :func:`section_row_grid`'s ``shared_limits=True`` makes every row share one scale
    instead of each computing its own, the same convention
    :func:`_draw_time_depth_row` uses. ``row_label``/``row_label_kwargs``, if given,
    draw a rotated label down the leftmost panel's edge -- a stacked grid's per-row
    identity, unused by the single-row caller.

    The x label is read off ``geometry`` (this row's own), never assumed: in a stacked
    grid one row can run along a transect (kilometres) and the next along a meridian
    (degrees of latitude), and nothing here links their x axes.

    ``diff_quantile`` is :func:`_draw_row`'s: the share of ``|difference|`` the
    difference panel's symmetric range spans, ignored once ``div_norm`` is given.

    ``statistic`` is the reduction the row's fields are the result of, if they are one
    (:func:`ocean_metrics.plot._statistic.statistic_of`): a spread has no pinned range or
    log scale, and its units are printed readably (``°C²``) on the colour bars.

    ``fill_levels`` cuts every panel's ``contourf`` fill, the difference panel's too,
    into bands (see :func:`_draw_section`). ``overlays`` is the row's prepared lines
    (:func:`_prepare_overlay`'s ``{"test": ..., "reference": ...}``, or ``None``),
    drawn at ``levels`` over those two panels only: a difference of two fields has no
    isotherm of its own to draw. The caller labels them (:func:`_label_overlays`) once
    the figure is laid out.

    ``seafloor``/``casts``/``ylim_bottom`` are :func:`_section_cast_geometry`'s, worked
    out once for the row by the caller and drawn on all three panels alike, the
    difference panel included, so the three keep one y axis and one set of cast names;
    ``seafloor_kwargs``/``cast_kwargs`` style them (see :func:`_draw_seafloor`,
    :func:`_draw_casts`).
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.section import difference_fill_levels

    title_pinned = _pinned(title_kwargs, "title_kwargs")
    row_label_pinned = _pinned(row_label_kwargs, "row_label_kwargs")
    title_kwargs = _merged(defaults["title_kwargs"], title_kwargs)
    row_label_kwargs = _merged(defaults["row_label_kwargs"], row_label_kwargs)
    metrics_kwargs = _merged(defaults["metrics_kwargs"], metrics_kwargs)

    t, r, d = values["test"], values["reference"], values["difference"]
    tl, rl = labels
    seq, div = cmaps_for(standard_name, statistic=statistic)
    if seq_norm is None:
        lo, hi = _limits(
            t,
            r,
            log=is_log(standard_name, statistic),
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        seq_norm = _with_range(
            norm_for(
                standard_name,
                lo,
                hi,
                user_vmin=vmin,
                user_vmax=vmax,
                statistic=statistic,
            ),
            t,
            r,
        )
    if div_norm is None:
        dmax = difference_limit(d, resolve_diff_quantile(diff_quantile, robust))
        div_norm = _with_range(mcolors.Normalize(vmin=-dmax, vmax=dmax), d)

    # A secondary axis's tick labels are not something matplotlib clears a title for, so
    # lift the titles above the cast names by their height (a title_kwargs pad wins).
    title_pad: dict[str, float] = {}
    name_em = _cast_label_height_em(casts, cast_kwargs)
    if name_em:
        title_pad["pad"] = (
            plt.rcParams["axes.titlepad"]
            + (name_em - 0.3) * _CAST_LABEL_SIZE * scale["tick_label"]
        )

    resolved_titles = _titles.resolve_titles([tl, rl, "difference"], titles)
    panels = [
        ("test", t, resolved_titles[0], seq, seq_norm),
        ("reference", r, resolved_titles[1], seq, seq_norm),
        ("difference", d, resolved_titles[2], div, div_norm),
    ]
    ims = []
    for j, (ax, (lane, da, lab, cmap, norm)) in enumerate(
        zip(axes, panels, strict=True)
    ):
        # Only the leftmost panel labels depth -- the other two share the same axis,
        # the same convention _draw_row uses for latitude on a row of maps.
        im = _draw_section(
            ax,
            da,
            geometry,
            cmap=cmap,
            norm=norm,
            mark=mark,
            scale=scale,
            ylabel=not shared_axis_labels or j == 0,
            fill_levels=(
                difference_fill_levels(fill_levels)
                if lane == "difference"
                else fill_levels
            ),
            overlay=(overlays or {}).get(lane),
            levels=levels,
            contour_kwargs=contour_kwargs,
            seafloor=seafloor,
            casts=casts,
            ylim_bottom=ylim_bottom,
            seafloor_kwargs=seafloor_kwargs,
            cast_kwargs=cast_kwargs,
        )
        if shared_axis_labels and j != 0:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(lab, **{**title_pad, **title_kwargs})
        ax.title._om_size_pinned = title_pinned
        ims.append(im)

    if row_label:
        _add_row_label(axes[0], row_label, row_label_kwargs)
        axes[0]._om_row_label._om_size_pinned = row_label_pinned
    if metrics:
        axes[2]._om_metrics_text = axes[2].text(
            0.02,
            0.02,
            _metrics_text(metrics, metric_keys),
            transform=axes[2].transAxes,
            zorder=5,
            **metrics_kwargs,
        )
    return ims, bracketed_units(units, statistic)


def metric_value_text(metrics: dict[str, Any] | None, name: str) -> str:
    """Return one metric's value formatted for a label, or ``""`` if there isn't one.

    Bools are excluded rather than formatted: ``isinstance(True, int)`` is ``True`` in
    Python, so a naive numeric test renders the metric record's ``weighted`` flag as
    ``1`` — a plausible-looking number that is not a metric at all.

    Shared with the interactive renderer, which puts the same value in a panel title
    instead of a box, so the two cannot disagree about what a metric reads as.
    """
    value = (metrics or {}).get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return ""
    return format_value(value)


#: Where a statistics box sits inside its corner, in axes coordinates.
_CORNER_XY = {
    "upper left": (0.02, 0.98, "left", "top"),
    "upper right": (0.98, 0.98, "right", "top"),
    "lower left": (0.02, 0.02, "left", "bottom"),
    "lower right": (0.98, 0.02, "right", "bottom"),
}


def _x_axis(
    ax,
    scale: dict[str, float],
    tick_label_kwargs,
    *,
    date: bool = True,
    ticks: tuple[tuple[float, str], ...] | None = None,
) -> None:
    """Label a series/``time_depth`` panel's x axis: date, fixed groupby ticks, or plain.

    ``date=True`` (a real time axis, the ordinary case) installs
    ``ConciseDateFormatter`` so a date axis does not need the 45-degree tilt --
    ``fig.autofmt_xdate()``, the usual reflex, both rotates *and* hides all but
    the bottom axes in a way that fights an explicit ``sharex``.

    ``date=False`` is a time groupby's surviving axis instead (see
    :func:`ocean_metrics.operators.time_axis_dim`) -- a bare integer index, not a
    date, so ``AutoDateLocator`` would read a month ``3`` as days since 1970.
    ``ticks`` -- ``((position, label), ...)`` from
    :func:`ocean_metrics.plot.series.groupby_ticks` -- installs those exact
    labels (a ``month`` axis's ``Jan``..``Dec``) via a fixed locator/formatter
    pair; with no ``ticks`` (``year``, ``hour``, ...), a plain integer locator
    with no thousands-style offset keeps a year reading as ``2012`` rather
    than an axis-wide ``+2.012e3`` label.
    """
    import matplotlib.dates as mdates
    import matplotlib.ticker as mticker

    if date:
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    elif ticks:
        ax.xaxis.set_major_locator(mticker.FixedLocator([pos for pos, _ in ticks]))
        ax.xaxis.set_major_formatter(
            mticker.FixedFormatter([label for _, label in ticks])
        )
    else:
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.ticklabel_format(axis="x", useOffset=False, style="plain")
    ax.tick_params(axis="both", labelsize=scale["tick_label"])
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        if tick_label_kwargs:
            label.set(**tick_label_kwargs)


#: How a series panel draws a line. ``mark`` is a family-independent concept here (a map
#: family's marks are "pcolormesh"/"contourf"/"scatter"), which is why this family is
#: named `series` rather than `line`.
SERIES_MARKS = ("line", "line+marker", "marker", "step")


def _draw_series_lines(
    ax, lines, line_kwargs: dict[str, Any], *, mark: str = "line"
) -> list:
    """Draw one panel's lines, marking a subsample rather than every point."""
    from ocean_metrics.plot.series import time_values
    from ocean_metrics.plot.style import markevery_indices

    drawn = []
    for line in lines:
        values = line.spec.values
        kwargs: dict[str, Any] = {}
        wants_marker = mark in ("line+marker", "marker") or line.marker is not None
        if wants_marker:
            # Every sample marked is a filled band rather than a line, so a subsample is
            # marked -- the same indices bokeh gets, having no `markevery` of its own.
            kwargs = {
                "marker": line.marker or "o",
                "markevery": markevery_indices(int(values.sizes[values.dims[0]])),
                "markersize": 4,
            }
        if mark == "marker":
            kwargs["linestyle"] = "none"
        (artist,) = ax.plot(
            time_values(values),
            np.asarray(values.values, dtype="float64"),
            color=line.color,
            label=line.label,
            drawstyle="steps-mid" if mark == "step" else "default",
            **{"linestyle": line.linestyle, **kwargs},
            **line_kwargs,
        )
        drawn.append(artist)
    return drawn


#: Colour of a ``highlight=`` band's label, and its size as a fraction of the tick
#: label.
_HIGHLIGHT_LABEL_COLOR = "0.35"
_HIGHLIGHT_LABEL_SCALE = 0.9


def _draw_highlights(ax, spans, *, label_size: float | None = None) -> None:
    """Shade ``spans`` behind ``ax``'s lines; with ``label_size``, label each band too.

    ``spans`` come from :func:`ocean_metrics.plot.series.highlight_spans`; a label is
    centred on its band just above the axes.

    ``zorder=0`` puts a band under every line and gridline regardless of when it is
    drawn. The label is a blended transform -- x in data, y in axes fractions -- so it
    sits on the frame's top edge however the y range turns out; the caller clears the
    title's way for it (see the pad in :func:`series`). Only the top row carries labels,
    the same way a shared time axis only carries its dates on the bottom.
    """
    import matplotlib.dates as mdates

    from ocean_metrics.plot.series import HIGHLIGHT_ALPHA

    for span in spans:
        ax.axvspan(
            span.start,
            span.end,
            color=span.color,
            alpha=HIGHLIGHT_ALPHA,
            linewidth=0,
            zorder=0,
        )
        if label_size is not None:
            centre = mdates.date2num(span.start) / 2 + mdates.date2num(span.end) / 2
            ax.text(
                centre,
                1.0,
                span.label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=label_size,
                color=_HIGHLIGHT_LABEL_COLOR,
                clip_on=False,
            )


def _add_headroom(ax, headroom: float) -> None:
    """Stretch ``ax``'s value axis upward by ``headroom`` of its own span.

    Leaves a clear band across the top of the panel for the statistics box and the key
    (:func:`ocean_metrics.plot.series.overlay_plan`) instead of laying them over the
    curves. Read off the axis as autoscaled, so the data keeps its own margins.
    """
    if not headroom:
        return
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + headroom * (high - low))


def _metrics_box(ax, panel, metrics_kwargs: dict[str, Any]) -> None:
    """Put the statistics box in the corner :mod:`ocean_metrics.plot.series` measured."""
    if not panel.metrics_text:
        return
    x, y, ha, va = _CORNER_XY.get(panel.metrics_corner, _CORNER_XY["upper left"])
    kwargs = {**metrics_kwargs, "ha": ha, "va": va}
    ax._om_metrics_text = ax.text(
        x, y, panel.metrics_text, transform=ax.transAxes, zorder=5, **kwargs
    )


def _warn_if_overplotted(layout, canvas: Canvas | None) -> None:
    """Say so before drawing when a figure is being asked for more than it can show.

    Before rather than after, unlike :func:`_warn_if_cramped`: the counts are known from
    the layout, so there is no reason to spend the render first. Both still draw — the
    caller may be exporting at ``size="free"`` and know exactly what they asked for.
    """
    import warnings

    height = getattr(canvas, "max_height", None)
    if height is None or len(layout.panels) <= 1:
        return
    # Rows, not panel count: a wrapped grid stacks its rows vertically, so that is
    # what divides the canvas height. A single row falls back to the panel count,
    # matching today's (admittedly loose) per-panel budget for that shape.
    rows = layout.nrows if layout.nrows > 1 else len(layout.panels)
    per_panel = (height - SUPTITLE_ALLOWANCE) / rows
    if per_panel < 1.0:
        warnings.warn(
            f"{len(layout.panels)} panels on a canvas capped at {height:.1f}in leaves "
            f"{per_panel:.2f}in each, less than the labeling needs. Drawing anyway; "
            'size="free" lets the figure grow instead.',
            stacklevel=_stacklevel.find(),
        )


def series(
    items,
    *,
    title: str | None = None,
    rows: str | None = None,
    cols: str | None = None,
    secondary_y: bool = True,
    encode: dict[str, str | None] | None = None,
    residual: bool = False,
    metrics_loc: str = "auto",
    metrics_labels: Sequence[str] | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    mark: str = "line",
    legend: bool | str = True,
    line_labels: Sequence[str] | None = None,
    titles: Sequence[str | None] | None = None,
    colors=None,
    ylim: tuple[float, float] | None = None,
    panel_aspect: float | None = None,
    labels: tuple[str, str] | None = None,
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    font_scale: float = 1.0,
    fit_text: bool = True,
    sharex: bool = True,
    sharey: bool = False,
    ncols: int | None = None,
    nrows: int | None = None,
    wspace: float | None = None,
    hspace: float | None = None,
    title_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    legend_kwargs: dict[str, Any] | None = None,
    line_kwargs: dict[str, Any] | None = None,
    highlight=None,
):
    """Draw time series: one panel per group, both lanes of each comparison overlaid.

    The line counterpart of :func:`field_grid`, and the family a comparison whose lanes
    reduce to one time axis gets by default. ``reference`` is drawn solid and ``test``
    dashed — by *role*, so model-versus-model works the same way and reverses when the
    roles do — with colour carrying the variable and markers a varying depth. See
    :mod:`ocean_metrics.plot.style` for the whole policy and ``encode=`` for overriding a
    channel.

    Composition follows the defaults in :func:`ocean_metrics.plot.series.compose`: one
    variable overlays in a single panel, two put the second on a right-hand y axis
    (``secondary_y=False`` to stack them instead), three or more become one row each.
    ``rows=``/``cols=`` facet on ``variable``/``source``/``depth``/``comparison``
    instead -- either alone, or both together for a genuine grid, one panel per
    (row, column) combination, with any combination nothing matched left as a hidden
    blank panel. Faceting on ``variable`` also drops it from every legend entry --
    the panel title already says it. ``ncols=``/``nrows=`` wrap the panels into a
    rectangular grid instead of the default single row/column -- orthogonal to a
    single facet, but refused together with two facets at once (the grid's shape is
    already fixed by how many distinct rows/columns exist) and with
    ``residual=True``, whose strip only ever stacks in a single column.

    ``legend=`` is ``True``/``False`` for the usual auto/off, or a string for something
    more specific: ``"below"``/``"right"`` force one combined key outside the axes
    (deduplicated across every panel, whether or not they agree), and a corner name
    (``"upper left"``, ...) forces every panel's own key into that corner. ``"auto"``
    (the ``True`` default) draws the combined key below only when every panel's labels
    already agree, and otherwise one key per panel in whichever corner the data leaves
    emptiest. ``line_labels=`` overrides the legend text itself, one string per unique
    line in first-appearance order -- pass the wrong count and the ``ValueError`` lists
    the current labels, ready to copy and edit. ``titles=`` overrides each panel's own
    title the same way, one string per panel with ``None`` keeping that panel's auto
    title. ``colors=`` pins the auto colour cycle to specific values instead; see
    :func:`ocean_metrics.plot.style.resolve`.

    Each panel's statistics box prefixes its rows automatically with whichever
    field(s) actually distinguish them -- the variable when a panel holds several,
    else depth/source/season/time when a panel's rows share one variable but differ
    some other way (three depth bands in one panel, say). ``metrics_labels=``
    overrides that prefix by hand, one string per metrics-box row figure-wide, panel
    by panel -- same wrong-count-lists-the-current-labels UX as ``line_labels=``; see
    :func:`ocean_metrics.plot.series._resolve_metrics_labels`.

    ``residual=True`` adds a short ``test − reference`` strip under each panel, sharing
    its time axis. It is off by default: a difference *map* needs a panel of its own
    because it needs its own colour scale, while a difference *series* is a note on the
    panel above it, and drawing it always would double the axes on every figure.

    ``sharex=True`` (the default) links every panel's time axis, dropping inner tick
    labels the way a grid's shared edge normally does; ``sharey=False`` (the default)
    leaves each panel's value axis to its own data, since two panels are rarely the
    same quantity on the same scale the way a shared time axis is. Pass ``sharey=True``
    to line them up when they are (:func:`ocean_metrics.plot.profile`'s twin, depth,
    defaults the other way -- shared, since every panel there reads the same axis).

    ``wspace``/``hspace`` tighten or loosen the gap between panels -- the fraction
    of a panel's own width/height ``constrained_layout`` reserves as a gutter
    (matplotlib's own names; default ``0.02`` each, left alone when unset).

    ``highlight=`` shades labelled stretches of the time axis behind the lines --
    ``"seasons"`` for DJF/MAM/JJA/SON, ``{"seasons": [...]}`` for your own, or a
    ``{label: spec}`` dict where a spec is anything ``select={"time": ...}`` takes, or
    ``{"season": "AMJ"}`` / ``{"months": [4, 5, 6]}``, plus an optional ``"color"``. The
    bands are grey by default (colour already means *variable* here); each is labelled
    above the top row of panels. Needs a real date axis. See
    :func:`ocean_metrics.plot.series.normalize_highlight` and
    :func:`ocean_metrics.plot.series.highlight_spans` (where the edges fall).

    Sized like every other family — ``size``/``zoom``/``figsize``, type from geometry
    (:mod:`ocean_metrics.plot.typography`) — with the statistics box placed in whichever
    corner the data leaves emptiest, since a line panel, unlike a map, does not fill
    its axes.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot import series as _series_layout
    from ocean_metrics.plot.typography import (
        RESIDUAL_FRACTION,
        SERIES_ASPECT,
        SERIES_OVERHEAD,
        SERIES_PANEL_W_FRACTION,
    )

    if mark not in SERIES_MARKS:
        raise ValueError(
            f"mark={mark!r} is not a series mark; expected one of {SERIES_MARKS}. "
            '(A map family\'s marks -- "pcolormesh", "contourf", "scatter" -- draw a '
            "field, not a line.)"
        )
    if residual and sharey:
        raise ValueError(
            "sharey=True would share one y-axis between each panel's own value "
            "range and its residual strip's difference range below it -- not the "
            "same quantity. Drop residual=True, or leave sharey at its default."
        )
    layout = _series_layout.compose(
        items,
        rows=rows,
        cols=cols,
        secondary_y=secondary_y,
        encode=encode,
        residual=residual,
        metric_keys=metric_keys,
        metrics_loc=metrics_loc,
        metrics_labels=metrics_labels,
        legend=legend,
        line_labels=line_labels,
        titles=titles,
        colors=colors,
        ncols=ncols,
        nrows=nrows,
        highlight=highlight,
        # a fixed or shared value axis cannot be stretched to make room for the box/key
        headroom=ylim is None and not sharey,
    )
    canvas = resolve_canvas(size, zoom)
    _warn_if_overplotted(layout, canvas)
    aspect = panel_aspect or SERIES_ASPECT
    figsize = figsize or auto_figsize(
        aspect,
        nrows=layout.nrows,
        ncols=layout.ncols,
        canvas=canvas,
        font_scale=font_scale,
        panel_w_fraction=SERIES_PANEL_W_FRACTION,
        overhead=SERIES_OVERHEAD,
    )
    # figure_ncols pins the *suptitle* to the reference grid: a one-column figure asking
    # for the figure base off its own cell gets a 17pt suptitle where every other figure
    # in the same report has 9. Same fix field_facet carries.
    scale = type_scale(
        figsize,
        ncols=layout.ncols,
        nrows=layout.nrows,
        font_scale=font_scale,
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=False)
    title_kwargs = _merged(defaults["title_kwargs"], title_kwargs)
    tick_label_kwargs = _merged(defaults["tick_label_kwargs"], tick_label_kwargs)
    metrics_kwargs = _merged(defaults["metrics_kwargs"], metrics_kwargs)
    suptitle_kwargs = _merged(defaults["suptitle_kwargs"], suptitle_kwargs)
    legend_kwargs = _merged(defaults["legend_kwargs"], legend_kwargs)
    line_kwargs = _merged(defaults["line_kwargs"], line_kwargs)

    if residual:
        # compose() refuses residual=True with more than one column, so this is
        # always a single stacked column with a short strip under every panel.
        heights = []
        for _ in layout.panels:
            heights.append(1.0)
            heights.append(RESIDUAL_FRACTION)
        fig, axes = plt.subplots(
            nrows=len(heights),
            ncols=1,
            figsize=figsize,
            sharex=sharex,
            sharey=sharey,
            squeeze=False,
            gridspec_kw={"height_ratios": heights},
            layout="constrained",
        )
    else:
        fig, axes = plt.subplots(
            nrows=layout.nrows,
            ncols=layout.ncols,
            figsize=figsize,
            sharex=sharex,
            sharey=sharey,
            squeeze=False,
            layout="constrained",
        )
    _apply_subplot_spacing(fig, wspace=wspace, hspace=hspace)
    flat = list(axes.ravel())

    labelled_panels = set(_series_layout.top_row_panels(layout))
    label_size = scale["tick_label"] * _HIGHLIGHT_LABEL_SCALE
    per_panel: list[tuple[Any, list]] = []
    for index, panel in enumerate(layout.panels):
        ax = flat[index * (2 if residual else 1)]
        if panel.blank:
            # An empty cell in a two-axis rows=/cols= grid (see Panel.blank) --
            # hidden exactly like a trailing cell past the panel count below,
            # just interior rather than trailing. residual=True is refused
            # together with two facets (compose()), so this index*2 stride
            # never has to coexist with a blank cell.
            ax.set_visible(False)
            per_panel.append((ax, []))
            continue
        title_pad: dict[str, float] = {}
        if panel.highlight_spans:
            labelled = index in labelled_panels
            _draw_highlights(
                ax, panel.highlight_spans, label_size=label_size if labelled else None
            )
            if labelled:
                # The band labels sit on the frame's top edge, exactly where a title
                # at the default pad would go: lift the title by their height (a
                # title_kwargs pad wins, as with the cast names on a section).
                title_pad["pad"] = plt.rcParams["axes.titlepad"] + 1.4 * label_size
        handles = _draw_series_lines(ax, panel.lines, line_kwargs, mark=mark)
        per_panel.append((ax, handles))
        ax.set_title(
            panel.title,
            fontsize=scale["title"],
            **{**title_pad, **_without_font(title_kwargs)},
        )
        ylabel = panel.ylabel
        if panel.residual and " [" in ylabel:
            # A panel with a strip under it is short: a rotated "alkalinity [mmol/m³]"
            # is taller than its axes and runs into the strip's own label below. Units
            # go on a second line, the way the strip's label spells them.
            ylabel = ylabel.replace(" [", "\n[", 1)
        ax.set_ylabel(ylabel, fontsize=scale["axes_label"])
        if panel.ylabel_color:
            ax.yaxis.label.set_color(panel.ylabel_color)
            ax.tick_params(axis="y", labelcolor=panel.ylabel_color)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if panel.secondary:
            twin = ax.twinx()
            handles += _draw_series_lines(twin, panel.secondary, line_kwargs, mark=mark)
            per_panel[-1] = (ax, handles)
            twin.set_ylabel(panel.secondary_ylabel or "", fontsize=scale["axes_label"])
            twin.tick_params(labelsize=scale["tick_label"])
            if panel.secondary_ylabel_color:
                twin.yaxis.label.set_color(panel.secondary_ylabel_color)
                twin.tick_params(axis="y", labelcolor=panel.secondary_ylabel_color)
            _add_headroom(twin, panel.headroom)
        _add_headroom(ax, panel.headroom)
        _metrics_box(ax, panel, metrics_kwargs)
        _x_axis(
            ax, scale, tick_label_kwargs, date=layout.date_axis, ticks=layout.xticks
        )
        if panel.residual:
            strip = flat[index * 2 + 1]
            _draw_highlights(strip, panel.highlight_spans)
            _draw_series_lines(strip, panel.residual, line_kwargs, mark=mark)
            strip.axhline(0.0, color="0.7", linewidth=0.7, zorder=1)
            # Spelled exactly as field_grid labels its difference colorbar, so the two
            # families name the same quantity the same way.
            units = panel.ylabel.partition("[")[2].rstrip("]")
            # Wrapped, not one line: the strip is a third of a panel high, and a rotated
            # label of this length on it is either shrunk to nothing or clipped.
            strip.set_ylabel(
                "test − reference" + (f"\n[{units}]" if units else ""),
                fontsize=scale["axes_label"],
            )
            _x_axis(
                strip,
                scale,
                tick_label_kwargs,
                date=layout.date_axis,
                ticks=layout.xticks,
            )

    n_panels = len(layout.panels)
    if layout.ncols == 1 or (layout.nrows == 1 and layout.ncols == n_panels):
        flat[-1].set_xlabel(layout.xlabel, fontsize=scale["axes_label"])
    else:
        # A wrapped grid's bottom row is ragged when n_panels does not fill it, so
        # "is there a panel below me?" is the question, not "am I in the last
        # row?" -- field_facet's own rule for the same situation, extended here to
        # an *interior* blank too (a two-axis rows=/cols= grid's own hidden cell,
        # see Panel.blank): sharex=True otherwise hides tick labels on every row
        # but the last, which would leave a panel sitting above a hidden blank
        # cell with no dates at all.
        for index, panel in enumerate(layout.panels):
            if panel.blank:
                continue
            below = index + layout.ncols
            if below >= n_panels or layout.panels[below].blank:
                flat[index].set_xlabel(layout.xlabel, fontsize=scale["axes_label"])
                flat[index].xaxis.set_tick_params(labelbottom=True)
        for ax in flat[n_panels:]:
            ax.set_visible(False)
    if title:
        fig.suptitle(title, **suptitle_kwargs)
    if layout.legend_placement != "off":
        _series_legend(fig, per_panel, layout, scale, legend_kwargs)
    _warn_if_cramped(
        fig,
        ncols=layout.ncols,
        canvas=canvas,
        nrows=layout.nrows,
        panels=[ax for ax in flat if ax.lines],
    )
    if fit_text:
        _fit_text_widths(fig)
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig


#: How a profile panel draws a line. No ``"step"`` -- unlike a time axis (whose
#: instantaneous or period-mean values a step honestly represents as holding until
#: the next sample), a profile's levels are irregularly spaced model or instrument
#: depths with nothing between them the value legitimately holds at.
PROFILE_MARKS = ("line", "line+marker", "marker")


def _draw_profile_lines(
    ax,
    lines,
    line_kwargs: dict[str, Any],
    *,
    mark: str = "line",
    band_legend: bool = False,
) -> list:
    """Draw one panel's lines: value on x, depth on y -- the transpose of
    :func:`_draw_series_lines`, marking the same subsample the same way.

    A mean±spread envelope, when a line carries one, draws first in its own
    pass -- a horizontal fill (:func:`~matplotlib.axes.Axes.fill_betweenx`,
    value on x, depth on y, matching the panel's own orientation) in every
    line's own colour, split into :func:`~ocean_metrics.plot.style.band_runs`'
    contiguous finite runs. By default a band earns no legend entry of its
    own (unlabeled, and matplotlib's default z-order -- collections below
    lines -- already puts it beneath every line regardless); ``band_legend=
    True`` labels each run ``f"{line.label} spread"`` and appends the
    collection to the returned handles instead, so :func:`_series_legend`'s
    own label-dedup collapses several runs of one line into the one row a
    reader expects. A line with no legend-worthy label of its own (blank, or
    the auto station-title's dropped source) gets no band entry either --
    there is nothing to attach "spread" to.
    """
    from ocean_metrics.plot.profile import vertical_values
    from ocean_metrics.plot.style import BAND_ALPHA, band_runs, markevery_indices

    band_handles = []
    for line in lines:
        if line.spec.spread is None:
            continue
        depth = vertical_values(line.spec.values)
        values = np.asarray(line.spec.values.values, dtype="float64")
        labelled = band_legend and line.label and not line.label.startswith("_")
        for axis, lo, hi in band_runs(depth, values, line.spec.spread):
            collection = ax.fill_betweenx(
                axis, lo, hi, color=line.color, alpha=BAND_ALPHA, linewidth=0
            )
            if labelled:
                collection.set_label(f"{line.label} spread")
                band_handles.append(collection)

    drawn = []
    for line in lines:
        values = line.spec.values
        depth = vertical_values(values)
        kwargs: dict[str, Any] = {}
        finite = np.isfinite(np.asarray(values.values, dtype="float64")) & np.isfinite(
            depth
        )
        wants_marker = (
            mark in ("line+marker", "marker")
            or line.marker is not None
            # A single-depth cast (a ragged timeSeriesProfile station's own
            # single-bottle visit, or an already-collapsed profile) has nothing
            # for a *line* to connect -- one point under the default mark="line"
            # draws a zero-length segment, invisible. Marked regardless of `mark`
            # so the cast is not silently dropped from the panel.
            or int(np.count_nonzero(finite)) < 2
        )
        if wants_marker:
            kwargs = {
                "marker": line.marker or "o",
                "markevery": markevery_indices(depth.size),
                "markersize": 4,
            }
        if mark == "marker":
            kwargs["linestyle"] = "none"
        (artist,) = ax.plot(
            np.asarray(values.values, dtype="float64"),
            depth,
            color=line.color,
            label=line.label,
            **{"linestyle": line.linestyle, **kwargs},
            **line_kwargs,
        )
        drawn.append(artist)
    return drawn + band_handles


def profile(
    items,
    *,
    title: str | None = None,
    rows: str | None = None,
    cols: str | None = None,
    secondary_x: bool = True,
    encode: dict[str, str | None] | None = None,
    metrics_loc: str = "auto",
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    metrics_stacked: bool = False,
    metrics_labels: Sequence[str] | None = None,
    colors=None,
    mark: str = "line",
    legend: bool | str = True,
    line_labels: Sequence[str] | None = None,
    band_legend: bool = False,
    titles: Sequence[str] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    panel_aspect: float | None = None,
    labels: tuple[str, str] | None = None,
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    font_scale: float = 1.0,
    fit_text: bool = True,
    sharex: bool = False,
    sharey: bool = True,
    ncols: int | None = None,
    nrows: int | None = None,
    wspace: float | None = None,
    hspace: float | None = None,
    title_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    legend_kwargs: dict[str, Any] | None = None,
    line_kwargs: dict[str, Any] | None = None,
):
    """Draw vertical profiles: value on x, depth on y, surface at the top.

    The vertical counterpart of :func:`series` — a station's compared value read
    down the water column rather than through time — built from the same
    :mod:`ocean_metrics.plot.style` policy: ``reference`` solid, ``test`` dashed by
    *role*, colour carrying the variable, and now a varying *cast* (``marker <-
    time``) where ``series`` marks a varying depth, since here depth is the axis
    itself rather than something to distinguish lines by. See
    :mod:`ocean_metrics.plot.profile` for the whole policy and ``encode=`` for
    overriding a channel (``depth`` is refused there: it names the axis, not a
    channel).

    Composition follows :func:`ocean_metrics.plot.profile.compose`'s defaults: one
    variable overlays every source/cast in a single panel; two variables merge
    onto that one panel too, the second drawn against a *top* x axis
    (``secondary_x`` — the profile twin of :func:`series`' ``secondary_y``,
    transposed because a profile's value axis is x rather than y);
    ``secondary_x=False`` gives each variable its own column instead, sharing
    the one depth axis (the standard CTD layout); three or more variables always
    fall back to one column each. ``rows=``/``cols=`` facet on
    ``variable``/``source``/``reference``/``time``/``comparison`` instead of the
    default; one or the other, not both, and a facet wins over ``secondary_x``.
    ``ncols=``/``nrows=`` wrap the resulting panels into a rectangular grid
    instead of the default single row/column -- orthogonal to the facet choice,
    which only decides what goes in each panel.

    ``legend=``/``line_labels=`` match :func:`series` exactly: ``True``/``False``
    for the usual auto/off, ``"below"``/``"right"`` for one combined key, a corner
    name to force every panel's own key there, and ``line_labels=`` to override the
    legend text itself -- see :func:`series`' own docstring for the full rule.
    ``band_legend=True`` gives each line's mean±spread envelope its own entry too
    (``f"{label} spread"``), off by default since most figures do not want the
    legend to double in length -- ``series`` has no equivalent: it carries the same
    ``spread`` plumbing but draws no band yet, so there is nothing there to name.

    A ``cols="comparison"``/``rows="comparison"`` facet (one panel per station)
    auto-promotes the station into its panel's title and drops it from that
    line's legend entry, since the title now already says it; ``titles=``
    overrides the result by hand afterward, one string per panel in panel
    order -- see :func:`ocean_metrics.plot.profile.compose`.

    ``xlim`` bounds the (primary) value axis; with ``secondary_x`` merging a
    second variable in, it bounds only the bottom axis, the same rule ``ylim``
    follows for :func:`series`' twin. ``ylim`` bounds depth in the same
    positive-down metres every profile draws in — ``(shallow, deep)``, e.g.
    ``(0, 200)`` — not axes order, since the axis is always inverted regardless
    of what is passed.

    ``sharey=True`` (the default) reads every panel down the same depth range,
    since a grid of casts is usually meant to compare like-for-like; pass
    ``sharey=False`` to let each panel autoscale to its own deepest sample --
    a shallow station no longer inherits a deep neighbour's mostly-empty axis.
    ``sharex=False`` (the default) leaves the value axis per-panel, the same as
    :func:`series`' value axis; pass ``sharex=True`` to line panels up on it
    when they share the one quantity.

    ``metrics_stacked=True`` draws the statistics box narrow-and-tall (one metric
    per line) instead of the default single wide line -- fits a narrow, portrait
    panel that a page-wide box would otherwise overrun into its neighbours; see
    :func:`ocean_metrics.plot.series._metrics_text`. ``metrics_labels=`` overrides
    each row's automatic prefix by hand, matching :func:`series` exactly -- see
    :func:`ocean_metrics.plot.series._resolve_metrics_labels`. Panel width itself is not the
    box's doing either way -- it comes from ``panel_aspect``/``figsize`` divided
    across ``ncols``, the same as any other panel dimension; ``panel_aspect``
    only ever solves for figure *height* (this renderer sets no axes aspect), so
    raising it will not widen a cramped grid.

    ``wspace``/``hspace`` tighten or loosen the gap between panels -- the fraction
    of a panel's own width/height ``constrained_layout`` reserves as a gutter
    (matplotlib's own names; default ``0.02`` each, left alone when unset). A
    ``sharey=False`` grid draws its own depth tick numbers on every panel, which
    already sets a floor under how tight ``wspace`` can pull columns together.

    ``colors=`` pins the auto colour cycle to specific values instead; see
    :func:`ocean_metrics.plot.style.resolve`. A band's fill follows for free.

    Sized like every other line family — ``size``/``zoom``/``figsize``, type from
    geometry (:mod:`ocean_metrics.plot.typography`) — with the statistics box placed
    in whichever corner the data leaves emptiest, since a profile panel, unlike a
    map, does not fill its axes.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot import profile as _profile_layout
    from ocean_metrics.plot.typography import (
        PROFILE_ASPECT,
        SERIES_OVERHEAD,
        SERIES_PANEL_W_FRACTION,
    )

    if mark not in PROFILE_MARKS:
        raise ValueError(
            f"mark={mark!r} is not a profile mark; expected one of {PROFILE_MARKS}. "
            '("step" belongs to a value that holds between samples, which a '
            "profile's irregularly spaced levels are not.)"
        )
    layout = _profile_layout.compose(
        items,
        rows=rows,
        cols=cols,
        secondary_x=secondary_x,
        encode=encode,
        metric_keys=metric_keys,
        metrics_loc=metrics_loc,
        metrics_stacked=metrics_stacked,
        metrics_labels=metrics_labels,
        colors=colors,
        legend=legend,
        line_labels=line_labels,
        titles=titles,
        ncols=ncols,
        nrows=nrows,
    )
    canvas = resolve_canvas(size, zoom)
    _warn_if_overplotted(layout, canvas)
    aspect = panel_aspect or PROFILE_ASPECT
    figsize = figsize or auto_figsize(
        aspect,
        nrows=layout.nrows,
        ncols=layout.ncols,
        canvas=canvas,
        font_scale=font_scale,
        panel_w_fraction=SERIES_PANEL_W_FRACTION,
        overhead=SERIES_OVERHEAD,
    )
    scale = type_scale(
        figsize,
        ncols=layout.ncols,
        nrows=layout.nrows,
        font_scale=font_scale,
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=False)
    title_kwargs = _merged(defaults["title_kwargs"], title_kwargs)
    tick_label_kwargs = _merged(defaults["tick_label_kwargs"], tick_label_kwargs)
    metrics_kwargs = _merged(defaults["metrics_kwargs"], metrics_kwargs)
    suptitle_kwargs = _merged(defaults["suptitle_kwargs"], suptitle_kwargs)
    legend_kwargs = _merged(defaults["legend_kwargs"], legend_kwargs)
    line_kwargs = _merged(defaults["line_kwargs"], line_kwargs)

    fig, axes = plt.subplots(
        nrows=layout.nrows,
        ncols=layout.ncols,
        figsize=figsize,
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        layout="constrained",
    )
    _apply_subplot_spacing(fig, wspace=wspace, hspace=hspace)
    flat = list(axes.ravel())

    # One depth range for the whole figure when sharey -- explicit set_ylim on
    # every axis rather than relying on invert_yaxis()'s toggle state, which
    # sharey=True would otherwise flip twice on every axis but the first. With
    # sharey=False each panel instead gets its own range from its own lines,
    # inside the loop below.
    shared_depth = None
    if sharey:
        all_lines = [
            line for panel in layout.panels for line in panel.lines + panel.secondary
        ]
        shared_depth = _profile_layout.depth_range(all_lines, ylim=ylim)

    per_panel: list[tuple[Any, list]] = []
    for index, panel in enumerate(layout.panels):
        ax = flat[index]
        if panel.blank:
            # An empty cell in a two-axis rows=/cols= grid (see Panel.blank) --
            # hidden exactly like a trailing cell past the panel count below,
            # just interior rather than trailing.
            ax.set_visible(False)
            per_panel.append((ax, []))
            continue
        handles = _draw_profile_lines(
            ax, panel.lines, line_kwargs, mark=mark, band_legend=band_legend
        )
        per_panel.append((ax, handles))
        panel_title_kwargs = _without_font(title_kwargs)
        if panel.secondary and "pad" not in panel_title_kwargs:
            # A twin's own ticks and axis label are about to be drawn above the
            # shared top spine -- exactly where the title's default pad would
            # otherwise land it. Clear them by the twin's own vertical extent
            # (tick length + tick labels + axis label, in points) before the
            # constrained-layout engine ever measures either.
            panel_title_kwargs = {
                **panel_title_kwargs,
                "pad": 17 + 1.2 * (scale["tick_label"] + scale["axes_label"]),
            }
        ax.set_title(panel.title, fontsize=scale["title"], **panel_title_kwargs)
        # The label reads the same on every panel ("salinity", "Depth [m]") --
        # only the grid's outer edge needs to say so once. "Is there a panel
        # directly below/left of me?" is the question (a wrapped grid's last
        # row can be ragged), not "am I in the last row/first column?" -- the
        # same rule field_facet and series() already use for this. Tick
        # *numbers* are a different thing and stay on every panel regardless.
        if index + layout.ncols >= len(layout.panels):
            ax.set_xlabel(panel.xlabel or "", fontsize=scale["axes_label"])
        if panel.xlabel_color:
            ax.xaxis.label.set_color(panel.xlabel_color)
            ax.tick_params(axis="x", labelcolor=panel.xlabel_color)
        if layout.ncols == 1 or index % layout.ncols == 0:
            ax.set_ylabel(panel.ylabel, fontsize=scale["axes_label"])
        if xlim is not None:
            ax.set_xlim(*xlim)
        y_bottom, y_top = shared_depth or _profile_layout.depth_range(
            panel.lines + panel.secondary, ylim=ylim
        )
        ax.set_ylim(y_bottom, y_top)
        ax.tick_params(axis="both", labelsize=scale["tick_label"])
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            if tick_label_kwargs:
                label.set(**tick_label_kwargs)
        if panel.secondary:
            # A top x axis, not twinx()'s right-hand y: a profile's value axis is
            # x, so its twin grows the same way series' grows a twin y -- placed
            # after set_ylim. With sharey=True the twin inherits (y_bottom, y_top)
            # by sharing the parent's y axis; with sharey=False there is no shared
            # axis to inherit from, so it is set explicitly instead.
            twin = ax.twiny()
            handles += _draw_profile_lines(
                twin, panel.secondary, line_kwargs, mark=mark, band_legend=band_legend
            )
            per_panel[-1] = (ax, handles)
            if not sharey:
                twin.set_ylim(y_bottom, y_top)
            twin.set_xlabel(panel.secondary_xlabel or "", fontsize=scale["axes_label"])
            twin.tick_params(labelsize=scale["tick_label"])
            if panel.secondary_xlabel_color:
                twin.xaxis.label.set_color(panel.secondary_xlabel_color)
                twin.tick_params(axis="x", labelcolor=panel.secondary_xlabel_color)
        _metrics_box(ax, panel, metrics_kwargs)

    # A grid wider or taller than there are panels leaves trailing cells blank --
    # hidden rather than removed, so the rest of the grid keeps the shape it was
    # sized for (field_facet's own rule for the same situation).
    for ax in flat[len(layout.panels) :]:
        ax.set_visible(False)

    if title:
        fig.suptitle(title, **suptitle_kwargs)
    if layout.legend_placement != "off":
        _series_legend(fig, per_panel, layout, scale, legend_kwargs)
    _warn_if_cramped(
        fig,
        ncols=layout.ncols,
        canvas=canvas,
        nrows=layout.nrows,
        panels=[ax for ax in flat if ax.lines],
    )
    if fit_text:
        _fit_text_widths(fig)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig


def xy(
    items,
    *,
    title: str | None = None,
    annotations: dict[str, Any] | None = None,
    density: bool | int | Sequence[float] = False,
    color_by: str | None = None,
    cmap=None,
    vmin=None,
    vmax=None,
    colorbar: bool = True,
    colors=None,
    legend: bool | str = True,
    titles: Sequence[str | None] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    sharex: bool = False,
    sharey: bool = False,
    marker_size: float = 2.0,
    alpha: float = 0.5,
    panel_aspect: float | None = None,
    ncols: int | None = None,
    nrows: int | None = None,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    font_scale: float = 1.0,
    figsize: tuple[float, float] | None = None,
    save: str | Path | None = None,
    fit_text: bool = True,
    wspace: float | None = None,
    hspace: float | None = None,
    title_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    legend_kwargs: dict[str, Any] | None = None,
    line_kwargs: dict[str, Any] | None = None,
    annot_kwargs: dict[str, Any] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
):
    r"""Draw one variable against another, a panel per region (T-S, N-P, ...).

    Each item is one data source in one region (see
    :class:`~ocean_metrics.plot.spec.PlotSpec`, family ``XY``). A source whose two
    variables sit at a single position and vary only with depth draws as a **line**
    (a profile, ordered by depth); anything else -- a model's every cell, level and
    time step in a box -- draws as **dots**: ``marker_size`` (the scatter ``s``, in
    points squared) and ``alpha``, rasterized so a PDF stays small. Dots are drawn
    under lines. Everything about layout is decided by
    :func:`ocean_metrics.plot.xy.compose`, which the interactive renderer shares.

    The first dots source is black and every other source takes the next colour of
    the usual cycle; ``colors=`` pins them (a string, a list in source order, or a
    dict keyed by label). Dots only change marker when several sources are dots.
    ``color_by="depth"`` or ``"time"`` colours the dots instead, on one scale and
    one figure-level colour bar shared by every panel (``cmap=`` picks the map,
    ``colorbar=False`` drops the bar); lines keep their solid colours, and a source
    without the array warns and stays solid. ``vmin=``/``vmax=`` pin either end of that
    scale -- metres for depth, a date such as ``"2012-06-01"`` for time -- with the
    other end still the data's own: a dot beyond a pinned end takes the end colour, and
    the bar gets an arrow there. They need ``color_by``.

    ``density=True`` (or a line count, or a list of levels) draws grey sigma-0
    contours with their values -- potential density from TEOS-10 via ``gsw``, on
    whichever axis is salinity and whichever is temperature; every temperature is
    treated as potential. Any other pair of axes raises. It is off by default here,
    and on for ``TS``.

    ``annotations`` puts text at data positions: ``{text: (x, y)}`` on every panel,
    or ``{region: {text: (x, y)}}`` on each region's own (centred, ``\n`` allowed;
    ``annot_kwargs`` styles it). Positions widen the automatic axis limits, so a
    label placed outside the data is not clipped.

    One panel per region, ``ncols`` defaulting to 3 once there are more than three.
    Limits are per panel unless ``sharex``/``sharey``; ``xlim``/``ylim`` pin them.
    Axis labels (variable and units) go on the outer edges only, and the legend
    follows :func:`series`' ``legend=`` rule: one combined key below the figure when
    the panels agree, else one per panel -- with dot and line swatches, since a
    plotted dot is too small to read in a key.

    Sized like every other line family -- ``size``/``zoom``/``figsize``, type from
    geometry (:mod:`ocean_metrics.plot.typography`). ``title`` is the figure's
    suptitle; ``titles`` overrides the panel titles, one per panel.
    """
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D

    from ocean_metrics.plot import xy as _xy_layout
    from ocean_metrics.plot.typography import (
        SERIES_OVERHEAD,
        SERIES_PANEL_W_FRACTION,
        XY_ASPECT,
        XY_PANEL_W_FRACTION_COLORBAR,
    )

    layout = _xy_layout.compose(
        items,
        annotations=annotations,
        density=density,
        color_by=color_by,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        colorbar=colorbar,
        colors=colors,
        legend=legend,
        titles=titles,
        xlim=xlim,
        ylim=ylim,
        sharex=sharex,
        sharey=sharey,
        ncols=ncols,
        nrows=nrows,
    )
    scale_bar = layout.colorbar if layout.colorbar and layout.colorbar.show else None
    # one norm for the dots and the bar; a range is its own two ends, so this is the
    # data range _draw_colorbar turns into an arrow wherever a pinned end cuts it off
    norm = (
        _with_range(layout.colorbar.norm, layout.colorbar.data_range)
        if layout.colorbar
        else None
    )
    canvas = resolve_canvas(size, zoom)
    figsize = figsize or auto_figsize(
        panel_aspect or XY_ASPECT,
        nrows=layout.nrows,
        ncols=layout.ncols,
        canvas=canvas,
        font_scale=font_scale,
        panel_w_fraction=(
            XY_PANEL_W_FRACTION_COLORBAR if scale_bar else SERIES_PANEL_W_FRACTION
        ),
        overhead=SERIES_OVERHEAD,
    )
    scale = type_scale(
        figsize,
        ncols=layout.ncols,
        nrows=layout.nrows,
        font_scale=font_scale,
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=False)
    # an explicit size must survive _fit_text_widths, so remember it before merging
    title_pinned = _pinned(title_kwargs, "title_kwargs")
    suptitle_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    title_kwargs = _merged(defaults["title_kwargs"], title_kwargs)
    tick_label_kwargs = _merged(defaults["tick_label_kwargs"], tick_label_kwargs)
    suptitle_kwargs = _merged(defaults["suptitle_kwargs"], suptitle_kwargs)
    legend_kwargs = _merged(defaults["legend_kwargs"], legend_kwargs)
    line_kwargs = _merged(defaults["line_kwargs"], line_kwargs)
    annot_kwargs = _merged(
        {"ha": "center", "va": "center", "fontsize": scale["annotation"]},
        annot_kwargs,
    )

    fig, axes = plt.subplots(
        nrows=layout.nrows,
        ncols=layout.ncols,
        figsize=figsize,
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        layout="constrained",
    )
    _apply_subplot_spacing(fig, wspace=wspace, hspace=hspace)
    flat = list(axes.ravel())
    n_panels = len(layout.panels)

    per_panel: list[tuple[Any, list]] = []
    for index, panel in enumerate(layout.panels):
        ax = flat[index]
        if panel.blank:
            ax.set_visible(False)
            per_panel.append((ax, []))
            continue
        if panel.density is not None and panel.density.levels:
            grid = panel.density
            contours = ax.contour(
                grid.x,
                grid.y,
                grid.sigma,
                levels=list(grid.levels),
                colors="0.6",
                linewidths=0.6,
                zorder=0.5,
            )
            ax.clabel(contours, fmt="%g", fontsize=scale["contour_label"])
        # dots first, then lines: a profile reads over the cloud it is compared to
        for member in sorted(panel.items, key=lambda m: m.mark == "line"):
            if member.mark == "line":
                ax.plot(
                    member.x,
                    member.y,
                    color=member.color,
                    **{"linestyle": member.linestyle, **line_kwargs},
                )
                continue
            coloured = member.color_values is not None and layout.colorbar is not None
            ax.scatter(
                member.x,
                member.y,
                s=marker_size,
                alpha=alpha,
                linewidths=0,
                rasterized=True,
                marker=member.marker,
                **(
                    {
                        "c": member.color_values,
                        "cmap": layout.colorbar.cmap,
                        "norm": norm,
                    }
                    if coloured
                    else {"color": member.color}
                ),
            )
        for text, x, y in panel.annotations:
            ax.text(x, y, text, **annot_kwargs)
        ax.set_xlim(*panel.xlim)
        ax.set_ylim(*panel.ylim)
        ax.set_title(panel.title, **title_kwargs)
        ax.title._om_size_pinned = title_pinned
        # Axis labels on the outer edges only, by the same rule profile() uses: is
        # there a panel directly below/left of me (a ragged last row is not "the last
        # row"). Tick numbers stay on every panel -- except where sharex/sharey would
        # hide them from a panel whose neighbour below is an empty cell.
        has_below = index + layout.ncols < n_panels
        if not has_below:
            ax.set_xlabel(layout.xlabel, fontsize=scale["axes_label"])
            if sharex:
                ax.tick_params(axis="x", labelbottom=True)
        if layout.ncols == 1 or index % layout.ncols == 0:
            ax.set_ylabel(layout.ylabel, fontsize=scale["axes_label"])
        ax.tick_params(axis="both", labelsize=scale["tick_label"])
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            if tick_label_kwargs:
                label.set(**tick_label_kwargs)
        # proxies, not the plotted artists: a dot at marker_size is invisible in a key
        handles = [
            Line2D(
                [],
                [],
                label=entry.label,
                color=entry.color,
                **(
                    {
                        "linestyle": "",
                        "marker": entry.marker or "o",
                        "markersize": 0.7 * scale["legend"],
                    }
                    if entry.mark == "points"
                    else {
                        "linestyle": entry.linestyle,
                        "linewidth": line_kwargs.get("linewidth", 1.2),
                    }
                ),
            )
            for entry in panel.legend
        ]
        per_panel.append((ax, handles))

    # trailing cells past the panel count are hidden, not removed, so the rest of the
    # grid keeps the shape it was sized for (the same rule profile() follows)
    for ax in flat[n_panels:]:
        ax.set_visible(False)

    if scale_bar is not None:
        mappable = ScalarMappable(norm=norm, cmap=scale_bar.cmap)
        used = [ax for ax, p in zip(flat, layout.panels, strict=False) if not p.blank]
        cbar = _draw_colorbar(
            fig,
            mappable,
            used,
            scale_bar.label,
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            # a time bar is in days since 1970 and reads as dates, ticked just below
            round_ticks=not scale_bar.is_time,
        )
        long_axis = cbar.ax.xaxis if cbar.orientation == "horizontal" else cbar.ax.yaxis
        if scale_bar.is_time:
            import matplotlib.dates as mdates

            locator = mdates.AutoDateLocator()
            long_axis.set_major_locator(locator)
            long_axis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        elif scale_bar.inverted and cbar.orientation == "vertical":
            cbar.ax.invert_yaxis()

    if title:
        sup = fig.suptitle(title, **suptitle_kwargs)
        sup._om_size_pinned = suptitle_pinned
    if layout.legend_placement != "off":
        _series_legend(fig, per_panel, layout, scale, legend_kwargs)
    _warn_if_cramped(
        fig,
        ncols=layout.ncols,
        canvas=canvas,
        nrows=layout.nrows,
        panels=[ax for ax in flat[:n_panels] if ax.get_visible()],
    )
    if scale_bar is not None:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    if scale_bar is not None:
        _centre_suptitle(fig)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig


def _without_font(kwargs: dict[str, Any]) -> dict[str, Any]:
    """``kwargs`` without its font-size key, which is passed explicitly."""
    return {k: v for k, v in kwargs.items() if k not in ("fontsize", "size")}


def _series_legend(fig, per_panel, layout, scale, legend_kwargs) -> None:
    """Draw the key(s) ``layout.legend_placement`` asks for.

    ``"below"``/``"right"`` (forced, or "auto" once every panel's labels happen to
    agree) draw one combined key outside the axes; a shared key is also the one thing
    bokeh cannot do (it has no figure-level legend) — the stated divergence for this
    family. The *entries* are identical in both renderers either way; only their
    placement is not.

    Anything else draws one key per panel, in ``panel.legend_corner`` — a forced
    corner is already baked in there by :func:`ocean_metrics.plot.series.compose`, so
    this function does not need to know the difference. Per-panel keys carry that
    panel's own lines, not the figure's: with one variable per panel, a shared key
    would list every variable under each of them.

    A blank or underscore-prefixed label (:mod:`ocean_metrics.plot.profile`'s own
    auto station-title drops a line's label entirely once its identity moved to
    the panel title) is left out here too, matching matplotlib's own "don't
    legend this" convention -- unlike :meth:`Axes.legend`'s *implicit* handle
    discovery, an *explicit* ``(handles, labels)`` call like this one draws
    whatever it is given, blank rows included, so the filter has to be explicit.
    """
    from ocean_metrics.plot.summary import _legend_below, _legend_right

    def _labelled(handle) -> bool:
        label = handle.get_label()
        return bool(label) and not label.startswith("_")

    auto_shared = layout.shared_legend and len(layout.panels) > 1
    combined = layout.legend_placement == "below" or (
        layout.legend_placement == "auto" and auto_shared
    )
    if combined or layout.legend_placement == "right":
        seen: dict[str, Any] = {}
        for _, handles in per_panel:
            for handle in filter(_labelled, handles):
                seen.setdefault(handle.get_label(), handle)
        if seen:
            right = layout.legend_placement == "right"
            draw = _legend_right if right else _legend_below
            draw(fig, list(seen.values()), scale["legend"])
        return
    for (ax, handles), panel in zip(per_panel, layout.panels, strict=True):
        handles = list(filter(_labelled, handles))
        if not handles:
            continue
        seen = {}
        for handle in handles:
            seen.setdefault(handle.get_label(), handle)
        # An explicit corner, not loc="best": "best" minimises overlap with the *data*
        # and knows nothing about the statistics box, which is how the two came to be
        # drawn on top of each other. compose() ranks the corners and hands out two.
        ax.legend(
            list(seen.values()),
            list(seen.keys()),
            loc=panel.legend_corner,
            fontsize=scale["legend"],
            **legend_kwargs,
        )


def _metrics_text(metrics: dict[str, Any] | None, metric_keys) -> str:
    """Return the corner box's text: one ``key=value`` line per requested metric.

    Its own function because :func:`field_movie` rewrites the box every frame and the
    two spellings of "what the box says" must not drift apart.
    """
    if not metrics:
        return ""
    return "\n".join(
        f"{key}={text}"
        for key in metric_keys
        if (text := metric_value_text(metrics, key))
    )


def _warn_if_interactive_only(rasterize, hover, tiles=None) -> None:
    """Warn that ``rasterize``/``hover``/``tiles`` are the interactive renderer's.

    Accepted here only so ``renderer="both"`` can pass one option set to each
    renderer. Bokeh needs ``rasterize`` to avoid a per-cell Python loop on a large
    curvilinear mesh and ``hover`` to draw a readout tool; matplotlib's
    ``pcolormesh`` is vectorized regardless of mesh size and has no interactive
    readout to switch on, so neither option has anything to do here. To shrink a
    static figure's draw time, thin the data itself (``every=``, a coarser
    ``aggregate=``) rather than the mesh's rendering.

    ``tiles`` only warns when truthy — ``tiles=False`` (the default for every
    caller here) asked for exactly the offline coastline this renderer always
    draws, so there is nothing to say; ``rasterize``/``hover`` warn on any
    explicit value, ``False`` included, since that is still a real interactive
    choice with no equivalent here. This is the one accommodation :func:`locations`
    has always made for ``tiles``, folded in here rather than duplicated once
    :func:`field_facet`/:func:`field_row`/:func:`field_grid`/:func:`field_map_grid`
    needed the same warning for it.
    """
    import warnings

    given = (("rasterize", rasterize), ("hover", hover))
    passed = [name for name, value in given if value is not None]
    if tiles:
        passed.append("tiles")
    if passed:
        warnings.warn(
            f"{passed} only affect the interactive renderer and have no effect here "
            "— pass renderer='holoviews' for them to apply.",
            stacklevel=_stacklevel.find(),
        )


def field_row(
    aligned,
    *,
    test_name: str = "test",
    reference_name: str = "reference",
    labels: tuple[str, str] | None = None,
    title: str | None = None,
    units: str | None = None,
    standard_name: str | None = None,
    depth: str | None = None,
    time: str | None = None,
    region: str | None = None,
    metrics: dict[str, Any] | None = None,
    mark: str = "pcolormesh",
    save: str | Path | None = None,
    domain: tuple[float, float, float, float] | np.ndarray | None = None,
    figsize: tuple[float, float] | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    tiles: str | bool | None = None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    contour: Mapping[str, Any] | None = None,
    contour_levels: bool | int | Sequence[float] | None = None,
    contour_kwargs: dict[str, Any] | None = None,
):
    """Draw one ``test | reference | difference`` row for a gridded comparison.

    Sized automatically: ``size`` names the canvas the figure has to fit (``"page"`` by
    default — see :data:`~ocean_metrics.plot.typography.CANVASES` for ``"slide"``,
    ``"free"``, ``"column"``, or pass a width in inches / a ``(width, max_height)``
    pair), and ``zoom`` multiplies it. The height then follows the maps' own aspect
    ratio plus the room the type needs, so ``zoom=1.5`` gives a figure half again as
    large with panels and type to match rather than a ``figsize`` you had to work out.
    ``figsize``
    overrides both outright. ``metric_keys`` picks which of ``metrics.compute()``'s
    values appear in the corner box (default ``bias``/``rmse``/``corr``) — any
    subset/order, e.g. ``metric_keys=("corr", "sigma_ratio")``.

    Every font size — panel titles, the suptitle, latitude/longitude labels, the
    colorbars' labels and their tick labels, the metrics box — is derived from the
    figure's geometry by :func:`~ocean_metrics.plot.typography.type_scale`, so a canvas
    half the default gets type to match rather than three maps crushed to a third of an
    inch by titles that no longer fit. ``font_scale`` multiplies all of them together
    (``font_scale=1.2`` for "the same figure, larger type", as against ``zoom``, which
    grows the figure and lets type follow); a size passed explicitly in a ``*_kwargs``
    dict overrides outright, and is exempt from the ``fit_text`` pass below.

    ``fit_text=True`` (the default) measures the drawn labels and shrinks any *single*
    one still too long for the box it labels — a 50-character CF standard name in a
    2-inch panel, which no choice of scale can accommodate. Sizes you set yourself are
    never shrunk. Set ``False`` to leave every label at its nominal size and let long
    ones overhang.

    ``shared_axis_labels=True`` (the default) draws grid lines on every panel but
    only labels the leftmost panel's latitude axis, since the other two show the
    same latitudes — longitude is labelled on all three either way, this being the
    only (and so also the bottom) row. Set ``False`` to label every panel fully.

    The ``*_kwargs`` parameters each merge onto their current defaults and map
    straight onto one matplotlib/cartopy call: ``colorbar_kwargs`` ->
    ``fig.colorbar()`` (``label_*``/``tick_*``-prefixed keys split off to
    ``.set_label()``/``.ax.tick_params()`` instead — e.g.
    ``colorbar_kwargs={"shrink": 1.0, "label_size": 9}``), ``title_kwargs`` ->
    ``ax.set_title()``, ``gridline_kwargs`` -> ``ax.gridlines()``,
    ``tick_label_kwargs`` -> the gridliner's ``xlabel_style``/``ylabel_style``,
    ``suptitle_kwargs`` -> ``fig.suptitle()``.

    ``align_colorbars=True`` (the default) re-fits each colorbar to the drawn extent
    of the panels it belongs to once the layout is final, so a horizontal bar spans
    exactly its panels' left and right edges rather than the wider grid cell that also
    holds their titles and axis labels (see :func:`_align_colorbars`). ``shrink`` then
    means a fraction of that extent. Set ``False`` to leave placement entirely to
    ``constrained_layout``.

    ``title`` defaults, when not given, to the variable this comparison names followed
    by the depth, time and region a ``select=`` has collapsed to one map —
    ``chlorophyll · 0–10 m · 2010-01-22 · 45–55°N, 165°E–155°W`` — built through the
    same :func:`suptitle_text` a one-field figure uses (:func:`field_suptitle`), so a
    comparison and a plain field name the same quantity the same way. A single row has
    no left-edge row label to carry the variable (that is :func:`field_grid`'s doing,
    and only when it stacks several), so without this the figure said only *which
    sources*, never *what*. Pass ``title=""`` to drop it, or any string to replace it.

    ``titles=`` overrides the three panel titles by hand -- test, reference,
    difference, in that order -- with ``None`` at a position keeping that panel's
    own (``labels=``-derived, or ``"difference"``) title; the wrong count raises a
    copy-pasteable ``ValueError`` listing the current titles. This is a different
    knob from ``title``: ``title``/``suptitle_kwargs`` set the one figure-wide
    suptitle above the row, ``titles=`` sets the three panels' own.

    ``rasterize``/``hover``/``tiles`` are accepted only so ``renderer="both"`` can
    pass one option set to each renderer (see :func:`_warn_if_interactive_only`) —
    ``rasterize``/``hover`` are the interactive renderer's fix for a large mesh, and
    a web basemap (``tiles``) is drawn only there too; this renderer always draws
    the offline coastline instead, so a truthy ``tiles`` warns.

    ``coastline_resolution`` (see :mod:`ocean_metrics.plot.coastline`) picks the
    coastline/land dataset — ``"auto"`` (the default) scales Natural Earth to each
    panel's extent, ``"110m"``/``"50m"``/``"10m"`` pin a Natural Earth scale, and
    ``"coarse"``..``"full"`` draw from GSHHS, finer than Natural Earth's own limit but
    a one-time download the first time a given scale is used.

    ``land`` controls the grey land fill, which otherwise paints over any data drawn
    under it — the usual reason to reach for this is data hugging or crossing the
    coastline. ``True`` (the default) is today's opaque fill, a float in ``[0, 1]``
    fades it to that opacity while keeping the coastline outline, and ``False`` draws
    neither fill nor outline.

    ``robust`` means what it does in :func:`_limits`: the sequential colour scale
    (test/reference) spans the full range of the pair by default, or its 10th–90th
    percentile with ``robust=True`` — useful when a few outlier cells would
    otherwise crush the rest of the map against one end of the bar.

    ``vmin``/``vmax`` pin the test/reference colour scale as in :func:`field_facet`;
    the difference panel keeps its own, symmetric about zero and spanning
    ``diff_quantile`` of ``|difference|`` -- a fraction, 0.98 (the 98th percentile) by
    default. With ``robust`` set and no ``diff_quantile`` the difference panel follows
    ``robust`` too (``True`` is 0.8, ``robust=q`` is ``q``); ``diff_quantile=1`` spans
    the largest difference.

    ``contour`` is the row's overlay, ``{"test", "reference"}`` maps (each may sit on
    a grid of its own -- lines live in longitude and latitude), drawn as contour lines
    over the test and reference panels; the difference panel gets none.
    ``contour_levels`` picks which values get a line (``None``/``True``: about six
    round ones, decided once over both maps; an ``int``; or a list) and
    ``contour_kwargs`` restyles them (``colors``, ``linewidths``, ``linestyles``, ...
    plus ``fmt=`` and ``labels=`` for the labels) exactly as on a section row. Either
    without ``contour`` is refused.
    """
    import matplotlib.pyplot as plt

    _check_map_contours(
        contour is not None,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
    )
    _warn_if_interactive_only(rasterize, hover, tiles)
    (overlay,), levels = _map_overlays(
        [contour], [_lanes(aligned, test_name, reference_name)], contour_levels
    )
    if title is None:
        title = suptitle_text(standard_name, (depth, time, region))

    # Horizontal bars sit below the maps and so come out of the row's height; vertical
    # ones sit beside and come out of its width. Which it is has to be settled before
    # sizing, not after, and the same answer used for both the allowance and the bars.
    aspect = _map_aspect([{"aligned": aligned}], reference_name)
    horizontal = colorbar_is_horizontal(
        aspect,
        default_horizontal=False,  # one row reads like a row of a grid: bars beside
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    explicit_size = figsize is not None
    canvas = resolve_canvas(size, zoom)
    figsize = figsize or auto_figsize(
        aspect,
        nrows=1,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
    )
    scale = _scale_for(figsize, nrows=1, font_scale=font_scale)
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=figsize,
        subplot_kw={"projection": _map_projection(aligned)},
        constrained_layout=True,
    )
    ims, lab = _draw_row(
        axes,
        aligned,
        test_name=test_name,
        reference_name=reference_name,
        labels=labels or ("test", "reference"),
        units=units,
        standard_name=standard_name,
        metrics=metrics,
        mark=mark,
        domain=domain,
        metric_keys=metric_keys,
        title_kwargs=title_kwargs,
        gridline_kwargs=gridline_kwargs,
        tick_label_kwargs=tick_label_kwargs,
        metrics_kwargs=metrics_kwargs,
        shared_axis_labels=shared_axis_labels,
        is_bottom_row=True,
        defaults=defaults,
        coastline_resolution=coastline_resolution,
        land=land,
        robust=robust,
        diff_quantile=diff_quantile,
        vmin=vmin,
        vmax=vmax,
        titles=titles,
        statistic=statistic_of(aligned),
        overlays=overlay,
        levels=levels,
        contour_kwargs=contour_kwargs,
        contour_fontsize=scale["contour_label"],
    )
    _draw_colorbar(
        fig,
        ims[1],
        axes[:2],
        lab,
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )
    _draw_colorbar(
        fig,
        ims[2],
        axes[2],
        f"difference {lab}".strip(),
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )

    # after the suptitle, so the margin is fitted to the layout the figure ends with
    if title:
        sup = fig.suptitle(
            title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs)
        )
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    _settle_layout(fig, explicit_size=explicit_size, canvas=canvas)
    if align_colorbars:
        _align_colorbars(fig)
    # after alignment, which is what finally decides how long each colorbar is
    if fit_text:
        _fit_text_widths(fig)
        # a shrunken row label is a *narrower* one, and its placement was measured
        # against the old width — re-place it against what is actually drawn now
        _clear_row_labels(fig)
    _label_overlays(fig)
    _warn_if_cramped(fig, canvas=canvas, nrows=1)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


#: Air (display points) left between a row label and the latitude labels it clears.
_ROW_LABEL_PAD = 4.0

#: Air (display points) left between the leftmost label and the canvas edge, once
#: :func:`_fit_left_margin` has had to make room.
_LEFT_MARGIN_PAD = 3.0


def _left_label_artists(ax):
    """Every text artist drawn to the left of ``ax``: latitude labels, row label.

    Cartopy exposes a gridliner's labels through ``left_label_artists``; the row
    label is our own free text. Both are what a too-tight left margin eats.
    """
    for artist in ax.artists:
        yield from (
            text
            for text in getattr(artist, "left_label_artists", []) or []
            if text.get_visible() and text.get_text()
        )
    if (label := getattr(ax, "_om_row_label", None)) is not None:
        yield label


def _clear_row_labels(fig, renderer=None) -> None:
    """Move each row label just left of its own latitude labels.

    The offset cannot be a constant. It was ``x=-0.18`` in *axes fraction*, i.e. a
    share of the panel width, while the latitude labels it has to clear are a fixed
    text width — so it overlapped at every figure size (-4px at 8.5in, worsening to
    -31px at 3.5in). Nor can it be a labelpad on the axes' own ylabel: cartopy draws
    gridline labels as free artists rather than ytick labels, so constrained_layout
    never accounts for them and simply re-packs the axes, preserving the collision.

    Measuring after the layout has settled avoids both traps, and a free text artist
    takes no part in the layout, so nothing shifts back underneath it.
    """
    if renderer is None:
        _measure(fig)
        renderer = fig.canvas.get_renderer()
    _wrap_row_labels(fig, renderer)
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
        if not lefts:
            # A plain Cartesian panel (a section or time_depth row) has no cartopy
            # gridliner labels: what the row label has to clear is the axes' own tick
            # labels and y label, which constrained_layout *does* reserve room for --
            # so, unlike the map case, they are drawn exactly where they are measured.
            lefts = [
                text.get_window_extent(renderer).x0
                for text in (*ax.get_yticklabels(), ax.yaxis.label)
                if text.get_visible() and text.get_text()
            ]
        if not lefts:
            continue
        pad_px = _ROW_LABEL_PAD * fig.dpi / 72.0
        # the label is rotated 90°, so its *width* is what intrudes horizontally
        half_width = label.get_window_extent(renderer).width / 2.0
        x_display = min(lefts) - pad_px - half_width
        x_axes = ax.transAxes.inverted().transform((x_display, 0))[0]
        label.set_position((x_axes, 0.5))


def _wrap_row_labels(fig, renderer) -> None:
    """Break a row label that is longer than its row onto more lines.

    A row label runs up the left edge, so its *height* is its length and the panel's
    height is its budget. A long one ("chlorophyll a std of monthly means") overruns
    that budget before any shrinking can help -- the type is already at its floor -- and
    spilled into the next row's label. Splitting it at word boundaries into as many
    balanced lines as the overrun calls for keeps it beside the row it names, trading
    length for the width the left margin (:func:`_fit_left_margin`) already measures.

    Runs from :func:`_clear_row_labels`, i.e. after the layout, when the panel's height
    is known. A label the caller wrote with its own line breaks, or whose size they
    pinned, is theirs and left alone; one that still does not fit on a single word's
    length is left to :func:`_fit_text_widths` to shrink.
    """
    import math
    import textwrap

    for ax in fig.axes:
        label = getattr(ax, "_om_row_label", None)
        if label is None or getattr(label, "_om_size_pinned", False):
            continue
        text = label.get_text()
        if not text or "\n" in text or " " not in text.strip():
            continue
        limit = ax.get_window_extent(renderer).height * _TEXT_FIT_FRACTION
        length = label.get_window_extent(renderer).height
        if limit <= 0 or length <= limit:
            continue
        lines = min(math.ceil(length / limit), 3, len(text.split()))
        # wrap a little under an even share so the last line is not a stray word
        width = math.ceil(len(text) / lines * 1.1)
        wrapped = textwrap.wrap(text, width=width, break_long_words=False)
        label.set_text("\n".join(wrapped))


def _fit_left_margin(fig, *, passes: int = 3) -> bool:
    """Place the row labels, then widen the left margin until nothing spills off-canvas.

    Whether the left margin is wide enough is not something the layout engine can be
    trusted to know: what hangs off the left of the leftmost panel is cartopy's
    latitude labels and our own row label, neither of which the engine reliably
    counts as taking up room. When it reserves nothing, both are drawn at a negative
    x and clipped off the canvas, leaving the maps themselves looking intact.

    This is a backstop rather than the cure for any particular bug — the matplotlib
    3.11 clipping that prompted it is fixed at its source in ``DEFAULT_TITLE_KWARGS``
    — and it costs nothing when the margin is already adequate, which is the usual
    case: the first pass measures and returns.

    ``bbox_inches="tight"`` is not the escape hatch it looks like: cartopy's gridline
    labels are not in the tight bbox either, so the saved PNG loses them too.

    Measuring the drawn result and pushing constrained_layout's ``rect`` in from the
    left settles it in the one way that holds on either cartopy. Each pass re-places
    the row labels first, since they are positioned relative to the latitude labels
    and so move with the axes; two passes normally converge, and ``passes`` bounds it
    either way.

    Returns whether the layout the figure ends with may differ from the one it was
    handed: a row label was placed (which the layout counts the width of) or the margin
    had to be pushed in.
    """
    engine = fig.get_layout_engine()
    moved = any(getattr(ax, "_om_row_label", None) is not None for ax in fig.axes)
    for _ in range(passes):
        _measure(fig)
        renderer = fig.canvas.get_renderer()
        _clear_row_labels(fig, renderer)
        lefts = [
            text.get_window_extent(renderer).x0
            for ax in fig.axes
            for text in _left_label_artists(ax)
        ]
        pad_px = _LEFT_MARGIN_PAD * fig.dpi / 72.0
        if not lefts or min(lefts) >= pad_px:
            return moved
        if engine is None or not hasattr(engine, "get"):
            return moved  # no constrained layout to push on; leave the figure as drawn
        rect = tuple(engine.get().get("rect", (0, 0, 1, 1)))
        gutter = (pad_px - min(lefts)) / (fig.get_size_inches()[0] * fig.dpi)
        # rect is (left, bottom, width, height): take the space off the width too, or
        # the right-hand colorbar labels walk off the other edge instead.
        engine.set(rect=(rect[0] + gutter, rect[1], rect[2] - gutter, rect[3]))
        moved = True
    return moved


#: Share of its own box one line of text may fill before :func:`_fit_text_widths`
#: shrinks it. Not 1.0, because a title that reaches exactly to the panel's edges reads
#: as overflowing even when it technically doesn't.
_TEXT_FIT_FRACTION = 0.98


def _shrink_to_fit(text, limit_px: float, renderer, *, along: str = "width") -> None:
    """Reduce ``text``'s font size until it fits ``limit_px``, no further than MIN_PT.

    One shot rather than a loop: a font size is a linear scaling of the glyphs, so the
    rendered extent is very nearly proportional to it and the first correction lands.

    A size the caller set explicitly is left alone (see :func:`_pinned`): they asked for
    18pt, and quietly serving 5pt because the string is long would make ``*_kwargs`` an
    advisory rather than an override.
    """
    if getattr(text, "_om_size_pinned", False):
        return
    if not text.get_text() or limit_px <= 0:
        return
    extent = getattr(text.get_window_extent(renderer), along)
    if extent <= limit_px or extent <= 0:
        return
    size = text.get_fontsize()
    shrunk = max(size * limit_px / extent, MIN_PT)
    if shrunk < size - 0.05:
        text.set_fontsize(shrunk)


#: Clear space left between two longitude labels, as a multiple of one label's width
#: (``"170°W"``): ``1.5`` is half a label of air between neighbours.
_LON_LABEL_SPACING = 1.5

#: The steps a re-spaced longitude axis may take, as multiples of a power of ten: 10,
#: 15, 20, 30, 50, 60 or 90 degrees (or 0.5, 1.5, ... for a small domain), rather than
#: the 25 or 100 a plain decimal ladder offers.
_LON_STEPS = (1, 1.5, 2, 3, 5, 6, 9)


def _longitude_step(span: float, count: int) -> float:
    """Return the smallest round step that puts at most ``count`` ticks on ``span``."""
    need = span / max(count, 1)
    decade = 10.0 ** np.floor(np.log10(need))
    return float(
        min(
            step * scale
            for scale in (decade / 10.0, decade, decade * 10.0)
            for step in _LON_STEPS
            if step * scale >= need * (1 - 1e-9)
        )
    )


def _thin_longitude_gridlines(fig, renderer) -> bool:
    """Space each map's longitude gridlines so their labels fit the panel's width.

    Cartopy picks about eight meridians whatever the panel's size, which is right for a
    page-wide map and runs the labels of a narrow one together (``170°W160°W150°W``) --
    the shape every tall, narrow-in-longitude domain is drawn at, and every panel in a
    three-column row. The tick count here comes from the panel's *physical* width
    instead: as many labels as fit with half a label of air between them, the spacing
    then rounded to a round step by the locator.

    Measured after the layout has settled, when each panel's width is known. A gridliner
    whose labels already clear each other is left alone (cartopy's own choice stands),
    and every panel of one width gets the same spacing, so a grid's meridians line up
    whether or not a panel prints its labels. Returns whether anything was re-spaced,
    in which case the caller measures again.
    """
    from cartopy.mpl.ticker import LongitudeLocator
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import MultipleLocator

    changed = False
    for ax in fig.axes:
        width_px = ax.get_window_extent(renderer).width
        for gl in (a for a in ax.artists if hasattr(a, "xlocator")):
            style = getattr(gl, "xlabel_style", None) or {}
            size = style.get("size", style.get("fontsize", 8))
            label_px, _, _ = renderer.get_text_width_height_descent(
                "170°W", FontProperties(size=size), ismath=False
            )
            fit = int(width_px // (label_px * _LON_LABEL_SPACING))
            # leave a locator the caller set (a Fixed/explicit one) alone: only the
            # automatic one has a tick count to bring down
            locator = gl.xlocator
            if not isinstance(locator, LongitudeLocator) or fit < 1:
                continue
            # the span is all the step choice reads, so the axes' own x range (in the
            # projection's coordinates, which a 180-centred frame offsets) counts the
            # meridians cartopy is about to draw
            lo, hi = sorted(ax.get_xlim())
            drawn = [t for t in locator.tick_values(lo, hi) if lo <= t <= hi]
            if len(drawn) <= fit:
                continue
            gl.xlocator = MultipleLocator(_longitude_step(hi - lo, fit))
            changed = True
    return changed


def _fit_text_widths(fig, renderer=None) -> None:
    """Shrink any single label still too long for the thing it labels.

    The type scale sizes text against the *space* available (see
    :mod:`ocean_metrics.plot.typography`), which is the right default but cannot know how
    many characters the caller will put in it. Ocean variable names and units are long
    -- a difference bar labelled ``test − reference [mmol m-3]`` under a 2-inch panel,
    or a CF standard name as a panel title -- and no choice of base size fixes that,
    because the problem is one particular string rather than the scale.

    So this measures the drawn result and shrinks only what actually overflows, leaving
    everything else at the size the scale chose. Same draw-measure-adjust shape as
    :func:`_fit_left_margin` and :func:`_align_colorbars`, and safe in the same way:
    text can only get smaller here, which only ever frees layout space.

    Runs **after** :func:`_align_colorbars`, and that ordering is the point rather
    than a detail. Alignment shortens each bar to the panels it describes, so measuring
    a vertical bar's rotated label before that happens compares it against a box it will
    not end up in: the label came out too big for the final bar and was clipped by the
    figure edge, which is exactly what raising the type level made visible.
    """
    if renderer is None:
        _measure(fig)
        renderer = fig.canvas.get_renderer()
    if _thin_longitude_gridlines(fig, renderer):
        # new meridians, so new labels: measured again before anything reads them
        _measure(fig)
    fig_w_px = fig.get_size_inches()[0] * fig.dpi

    if (suptitle := getattr(fig, "_suptitle", None)) is not None:
        _shrink_to_fit(suptitle, fig_w_px * _TEXT_FIT_FRACTION, renderer)

    for ax in fig.axes:
        box = ax.get_window_extent(renderer)
        if getattr(ax, "_om_cbar_parents", None):
            # the bar's label runs along the bar, so it is the bar's own length that
            # bounds it -- and for a vertical bar the label is rotated, which makes its
            # *height* the dimension that has to fit
            horizontal = ax._om_cbar_horizontal
            label = (ax.xaxis if horizontal else ax.yaxis).label
            limit = (box.width if horizontal else box.height) * _TEXT_FIT_FRACTION
            along = "width" if horizontal else "height"
            if (
                not horizontal
                and not getattr(label, "_om_size_pinned", False)
                and label.get_text().count(" [") == 1
                and getattr(label.get_window_extent(renderer), along) > limit
            ):
                # a rotated label longer than its bar runs into the next row's bar
                # label; stacking the units under the words halves its length before
                # any shrinking, which only has to deal with what is left
                words, units = label.get_text().split(" [")
                label.set_text(f"{words}\n[{units}")
            _shrink_to_fit(label, limit, renderer, along=along)
            continue
        _shrink_to_fit(ax.title, box.width * _TEXT_FIT_FRACTION, renderer)
        # axis labels run along their own axis; the y label is rotated, so its height
        # is its length. Summary diagrams are where these bite -- a target diagram's
        # "signed centred RMSD / σ_ref" label is longer than its own axes.
        _shrink_to_fit(ax.xaxis.label, box.width * _TEXT_FIT_FRACTION, renderer)
        _shrink_to_fit(
            ax.yaxis.label, box.height * _TEXT_FIT_FRACTION, renderer, along="height"
        )
        if (row_label := getattr(ax, "_om_row_label", None)) is not None:
            # rotated 90 degrees up the left edge of the row: its height is its length
            _shrink_to_fit(
                row_label, box.height * _TEXT_FIT_FRACTION, renderer, along="height"
            )
    # last, once every label is the size and shape it will be drawn at
    if any(getattr(ax, "_om_cbar_parents", None) for ax in fig.axes):
        _measure(fig)
        if _thin_colorbar_ticks(fig, fig.canvas.get_renderer()):
            _measure(fig)
        if not _layout_is_live(fig):
            _clear_colorbar_labels(fig, fig.canvas.get_renderer())


def _centre_suptitle(fig, renderer=None) -> None:
    """Centre the suptitle over the panels rather than over the canvas.

    matplotlib centres a suptitle on the *figure*, which is the same thing as centring
    it over the panels only when the panels fill the figure's width. A tall facet grid
    is where they do not: one narrow column of maps beside a vertical colorbar on a
    page-width canvas leaves the drawn block well right of centre, and a title at
    ``x=0.5`` sits off in the margin to the left of everything it names.

    Measured after the layout has settled, since that is when the panels are where they
    will be drawn. Colorbar axes are left out of the span deliberately — the title names
    the field, and the bar is scenery beside it — and a figure whose panels *are*
    centred lands back on 0.5, so this costs the common case nothing but a measurement.
    """
    sup = getattr(fig, "_suptitle", None)
    if sup is None or not sup.get_text():
        return
    if renderer is None:
        _measure(fig)
        renderer = fig.canvas.get_renderer()
    boxes = [
        ax.get_window_extent(renderer)
        for ax in fig.axes
        if ax.get_visible() and not getattr(ax, "_om_cbar_parents", None)
    ]
    if not boxes:  # pragma: no cover - a figure with nothing but a colorbar
        return
    width = fig.get_size_inches()[0] * fig.dpi
    centre = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2 / width
    if np.isfinite(centre):
        sup.set_x(float(centre))


def _aspect_of(da) -> float:
    """Return one field's width / height as drawn -- the shape a panel wants to be.

    ``lon_span / lat_span`` is the shape in degrees; a degree of longitude is
    shorter than one of latitude away from the equator, so it is divided by
    :func:`_lat_stretch` to give the shape the domain actually has. The axes are drawn
    at that same stretch (:func:`_true_shape`), so a panel sized to this fills its slot
    rather than being letterboxed inside one made for the wrong shape.
    """
    try:
        lon_span = float(np.ptp(np.asarray(da["lon"])))
        lat_span = float(np.ptp(np.asarray(da["lat"])))
        return lon_span / max(lat_span, 1e-6) / _stretch_of(da)
    except Exception:  # pragma: no cover - fall back to a square-ish panel
        return 1.0


#: Share of its grid cell a panel keeps before the figure is reported as too small for
#: its content. Well below the ~0.73 a healthy layout gives (``PANEL_W_FRACTION`` in
#: typography), so this fires only when the maps really have been crowded out.
_CRAMPED_PANEL_FRACTION = 0.5


def _warn_if_cramped(
    fig,
    ncols: int = 3,
    *,
    canvas: Canvas | None = None,
    nrows: int = 1,
    panels=None,
) -> None:
    """Say so when the canvas cannot hold its own labelling, and which knob to turn.

    Type is sized from the geometry and floored at ``MIN_PT``, so once the floor binds
    the figure runs out of moves: ``constrained_layout`` gives text priority over axes,
    and the maps take the difference. It still *draws*, which is the problem: the panels
    quietly become slivers and nothing says why.

    Two different constraints produce that, and they want opposite advice, so the
    message names the one that actually bound:

    * **too narrow** — three maps plus their labelling need roughly five inches of
      width; below that, widen the canvas.
    * **height-capped with many rows** — the figure is as tall as its canvas allows and
      the rows are splitting what is left. Widening does nothing here; lifting the cap
      (``size="free"``) or drawing fewer rows per figure does.

    ``panels`` names the axes to measure, for a family whose panels are not maps.
    """
    import warnings

    fig_w, fig_h = fig.get_size_inches()
    # A map panel is identified by its projection; a line panel has none, so a family
    # whose panels are not maps has to say which axes to measure -- without that this
    # returned silently and the cap went unenforced for it.
    if panels is None:
        panels = [ax for ax in fig.axes if hasattr(ax, "projection")]
    if not panels or fig_w <= 0:
        return
    cell_w = fig_w / max(ncols, 1)
    widest = max(ax.get_position().width * fig_w for ax in panels)
    if widest >= _CRAMPED_PANEL_FRACTION * cell_w:
        return

    cap = getattr(canvas, "max_height", None)
    # row_height() holds SUPTITLE_ALLOWANCE back from the cap, so a figure that has hit
    # it is that much shorter than max_height rather than equal to it
    capped = cap is not None and nrows > 1 and fig_h >= cap - SUPTITLE_ALLOWANCE - 0.05
    remedy = (
        'lift the height cap (size="free") or draw fewer rows per figure'
        if capped
        else "widen the canvas (size=, zoom= or figsize=)"
    )
    reason = (
        f"{nrows} rows are sharing a canvas capped at {cap:.1f}in"
        if capped
        else f"a {fig_w:.2f}in canvas leaves too little width"
        " once the titles, colorbars and coordinate labels have taken theirs"
    )
    warnings.warn(
        f"the maps are only {widest:.2f}in wide: {reason}, and the type is already at "
        f"its {MIN_PT:g}pt floor, so there is no room left to reclaim. Rather than "
        f"shrinking the text, {remedy}.",
        stacklevel=3,
    )


#: Fraction of a figure's height the next :func:`_fill_canvas` pass must be able to gain
#: or shed before it is worth another draw. Below this the panels already fill their
#: cells for every practical purpose.
_FILL_TOLERANCE = 0.015
#: How much surplus height (in) a settled figure may keep: the fill stops within
#: :data:`_FILL_TOLERANCE` of a height that still wants to grow, but leaves at most this
#: much above the panels, so an aspect-locked map never sits letterboxed in its cell.
_FILL_SLACK_IN = 0.01


def _stack_long_bar_labels(fig, renderer) -> bool:
    """Put a vertical bar's units under its words, while the layout can still make room.

    :func:`_fit_text_widths` does this for a label longer than its bar, but it runs once
    the layout is stood down: the second line is then a few more points of width that
    nothing reserved, and on the rightmost bar they land past the canvas edge. Done here
    -- while constrained layout is live, with the bar's length taken as the panels it
    spans, which is what :func:`_align_colorbars` will make it -- the layout has the
    final width to work with. Measures the figure as last drawn; returns whether any
    label changed (the caller redraws).
    """
    changed = False
    for cax in fig.axes:
        parents = getattr(cax, "_om_cbar_parents", None)
        if not parents or cax._om_cbar_horizontal:
            continue
        label = cax.yaxis.label
        if getattr(label, "_om_size_pinned", False):
            continue
        if label.get_text().count(" [") != 1:
            continue
        boxes = [p.get_window_extent(renderer) for p in parents]
        span = max(b.y1 for b in boxes) - min(b.y0 for b in boxes)
        length = span * cax._om_cbar_shrink
        if label.get_window_extent(renderer).height > length * _TEXT_FIT_FRACTION:
            words, units = label.get_text().split(" [")
            label.set_text(f"{words}\n[{units}")
            changed = True
    return changed


def _fill_canvas(
    fig,
    *,
    canvas: Canvas | None = None,
    design_aspect: float | None = None,
    resize: bool = True,
    passes: int = 6,
) -> bool:
    """Make the figure exactly as tall as its panels want, so they fill the width.

    The figure *width* is the fixed thing (a report page is 8.5in wide); its height is
    only an estimate made before any text was measured (:func:`row_height` and
    friends). Constrained layout then divides the width evenly among the columns, and
    a map panel is aspect-locked, so when the estimate is short each panel is limited
    by its height and sits centred in a wider cell: the unused width reappears as wide
    gutters between the columns (a 4-row compare grid came out 1.95in-wide maps in
    cells 2.3in wide). When the estimate is tall, the surplus is blank space between
    the rows.

    So this measures the settled layout and resizes the figure's height until the
    panels take their whole cell width: each panel wants ``cell_width / aspect`` of
    height but has ``cell_height``, and the difference, summed over the rows, is how
    much taller (or shorter) the figure has to be. Only the height moves, in at most
    ``passes`` draws, so the figure width and type are untouched and nothing is
    rearranged; text, colorbars and gutters keep the room they needed.

    ``design_aspect`` is for panels that are *not* aspect-locked (sections, whose
    shape is a design choice, see :data:`~ocean_metrics.plot.typography.SECTION_ASPECT`):
    they fill their cell either way, so instead the figure is grown until each is at
    least that wide for its height -- never shrunk, since a section has no "right"
    height to give back.

    A capped canvas (``canvas.max_height``, the report page) bounds the growth by the
    same allowance :func:`~ocean_metrics.plot.typography.row_height` holds back for the
    suptitle, so a grid that cannot fit simply keeps the largest panels the page allows.
    ``resize=False`` (a caller who fixed the size) leaves the height alone and only
    stacks the bar labels that need it (:func:`_stack_long_bar_labels`).

    Returns whether anything changed. The caller re-places whatever was positioned
    against the old geometry (:func:`_fit_left_margin`, :func:`_clear_row_labels`).
    """
    cap = None
    if canvas is not None and canvas.max_height is not None:
        cap = canvas.max_height - SUPTITLE_ALLOWANCE
    changed = False
    #: ``(height, wanted change in height)`` for every height tried, and the tightest
    #: heights found so far that wanted to grow (``lo``) and to shrink (``hi``)
    tried: list[tuple[float, float]] = []
    lo = hi = None
    last_side = None
    for _ in range(passes):
        _measure(fig)
        width, height = fig.get_size_inches()
        wanted = 0.0
        panels = [
            ax
            for ax in fig.axes
            if ax.get_visible()
            and not getattr(ax, "_om_cbar_parents", None)
            and ax.get_subplotspec() is not None
        ]
        deltas = []
        for ax in panels if resize else []:
            cell = ax.get_position(original=True)
            drawn = ax.get_position()
            if drawn.width <= 0 or drawn.height <= 0:
                continue
            cell_w, cell_h = cell.width * width, cell.height * height
            if design_aspect is not None:
                # a free axes fills its cell: ask for the shape it was designed to have
                deltas.append(max(cell_w / design_aspect - cell_h, 0.0))
            else:
                aspect = drawn.width * width / (drawn.height * height)
                deltas.append(cell_w / aspect - cell_h)
        if deltas:
            rows = len({ax.get_subplotspec().rowspan.start for ax in panels})
            wanted = min(deltas) * rows
            if cap is not None:
                wanted = min(wanted, max(cap - height, 0.0))
        tried.append((height, wanted))
        if -_FILL_SLACK_IN < wanted < _FILL_TOLERANCE * height:
            # the height is settled, so the bars are their final length: only now is a
            # label longer than its bar really too long (a bar grows with the figure)
            if not _stack_long_bar_labels(fig, fig.canvas.get_renderer()):
                return changed
            changed = True
            continue
        changed = True
        # A bar's thickness grows with the figure, and so the cells narrow as it grows:
        # near the height where the maps stop being height-limited the answer swings by
        # more than the step asked for. Step by the measured want until it has changed
        # sign, then interpolate inside the bracket, which cannot overshoot (halving the
        # end that keeps being retained -- the Illinois rule -- so it does not stall).
        side = "above" if wanted > 0 else "below"
        if side == "above":
            lo = (height, wanted)
        else:
            hi = (height, wanted)
        if lo is not None and hi is not None:
            if side == last_side:
                if side == "above":
                    hi = (hi[0], hi[1] / 2.0)
                else:
                    lo = (lo[0], lo[1] / 2.0)
            target = lo[0] + lo[1] * (hi[0] - lo[0]) / (lo[1] - hi[1])
        else:
            target = height + wanted
        last_side = side
        fig.set_size_inches(width, target)
    # out of passes: keep the best height seen rather than the last one tried
    best = min((h for h, d in tried), key=lambda h: abs(dict(tried)[h]), default=None)
    if best is not None and not np.isclose(best, fig.get_size_inches()[1]):
        fig.set_size_inches(width, best)
    return changed


def _settle_layout(
    fig,
    *,
    explicit_size: bool,
    canvas: Canvas | None,
    design_aspect: float | None = None,
    margin: bool = True,
) -> None:
    """Size the figure to its panels (:func:`_fill_canvas`), then fit the left margin.

    The two feed each other -- the row labels :func:`_fit_left_margin` places and wraps
    change how wide the cells are, and the cell width is what :func:`_fill_canvas`
    sizes the height from -- so after the margin is fitted the figure is measured again,
    and re-fitted if that moved it (a figure that has converged costs one more draw).
    A caller who passed ``figsize=`` (or ``row_height=``) asked for that size, so it is
    theirs and only the margin is fitted; every other figure is sized by the package and
    is free to settle.
    """

    def fill() -> bool:
        return _fill_canvas(
            fig, canvas=canvas, design_aspect=design_aspect, resize=not explicit_size
        )

    fill()
    if not margin:
        return
    moved = _fit_left_margin(fig)
    for _ in range(2):
        if not (moved and fill()):
            break
        moved = _fit_left_margin(fig)


def _map_aspect(comparisons, reference_name: str) -> float:
    """Return the maps' true-shape width / height — see :func:`_aspect_of`.

    Read off the reference grid, which both renderers can see; ``clamp_aspect`` in
    :mod:`~ocean_metrics.plot.typography` bounds it, so a degenerate span here only has
    to be caught, not corrected.
    """
    try:
        return _aspect_of(comparisons[0]["aligned"][reference_name])
    except Exception:  # pragma: no cover - fall back to a square-ish panel
        return 1.0


def _row_height(
    comparisons,
    reference_name: str,
    n: int,
    font_scale: float = 1.0,
    canvas: Canvas | None = None,
    horizontal_colorbar: bool = False,
):
    """Row height (inches) matched to the map's own aspect ratio.

    A fixed height leaves a tall empty band above and below wide domains — and the
    colorbars, which span the whole cell, then tower over the maps. Sizing the row to
    ``lon_span / lat_span`` keeps the bars the same height as the maps beside them.

    The text above and below the map is the other term, and it is now measured in ems
    of the type the row will actually get rather than the flat 0.62in this used to add:
    a constant is wrong at both ends, leaving a tall row's titles adrift in white space
    and a short row's crowded, and it made ``font_scale`` a way to squeeze the maps
    instead of a way to enlarge the type. ``typography.row_height`` resolves the
    circularity (the type depends on the row height it is helping decide).
    """
    return _typographic_row_height(
        _map_aspect(comparisons, reference_name),
        nrows=n,
        ncols=3,
        canvas=canvas or resolve_canvas(),
        font_scale=font_scale,
        horizontal_colorbar=horizontal_colorbar,
    )


def _shared_norms(
    comparisons,
    test_name: str,
    reference_name: str,
    *,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    diff_quantile: float | None = None,
):
    """Return one ``(seq_norm, div_norm)`` computed across *every* row.

    For ``field_grid(..., shared_limits=True)``: colour limits derived from all
    rows' test+reference values combined, and one difference range from all rows'
    diffs — rather than each row scaling to its own data. ``robust`` means what it
    does in :func:`_limits`; ``vmin``/``vmax`` pin the sequential scale (the
    difference range stays symmetric).
    """
    import matplotlib.colors as mcolors

    standard_name = comparisons[0].get("standard_name")
    statistic = statistic_of(comparisons[0])
    all_t = [np.asarray(c["aligned"][test_name]) for c in comparisons]
    all_r = [np.asarray(c["aligned"][reference_name]) for c in comparisons]
    lo, hi = _limits(
        *all_t,
        *all_r,
        log=is_log(standard_name, statistic),
        robust=robust,
        vmin=vmin,
        vmax=vmax,
    )
    seq_norm = _with_range(
        norm_for(
            standard_name, lo, hi, user_vmin=vmin, user_vmax=vmax, statistic=statistic
        ),
        *all_t,
        *all_r,
    )

    all_d = np.concatenate(
        [np.asarray(c["aligned"]["difference"]).ravel() for c in comparisons]
    )
    finite = all_d[np.isfinite(all_d)]
    dmax = difference_limit(finite, resolve_diff_quantile(diff_quantile, robust))
    div_norm = _with_range(mcolors.Normalize(vmin=-dmax, vmax=dmax), finite)
    return seq_norm, div_norm


def field_grid(
    comparisons: list[dict[str, Any]],
    *,
    test_name: str = "test",
    reference_name: str = "reference",
    labels: tuple[str, str] | None = None,
    title: str | None = None,
    mark: str = "pcolormesh",
    save: str | Path | None = None,
    domain: tuple[float, float, float, float] | np.ndarray | None = None,
    row_height: float | None = None,
    figsize: tuple[float, float] | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    row_label_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    shared_limits: bool = False,
    panels: str = "all",
    ncols: int | None = None,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    tiles: str | bool | None = None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    contour_levels: bool | int | Sequence[float] | None = None,
    contour_kwargs: dict[str, Any] | None = None,
):
    """Stack one ``test | reference | difference`` row per comparison.

    Each item is a dict with ``aligned`` and optionally ``row_label``, ``units``,
    ``standard_name``, ``metrics`` and ``labels``. Every row gets its own colour
    scales by default (variables have different ranges), its own colorbars, and its
    own column titles from its own ``labels`` — rows commonly come from *different*
    reference sources in a ``compare()`` fan-out (nitrate from one WOA entry,
    phosphate from another), so reusing one shared pair of titles for every row
    would mislabel all but the first. An explicit ``labels=`` overrides every row's
    titles instead. ``metric_keys`` picks which of
    ``metrics.compute()``'s values appear in each row's corner box (default
    ``bias``/``rmse``/``corr``).

    Row height follows the map's aspect ratio plus the room its type needs (override one
    row with ``row_height``, or the whole figure with ``figsize``). Whether the total is
    *capped* belongs to the canvas ``size`` names: the default ``"page"`` keeps the
    figure inside a portrait page, squeezing the panels once there are enough rows —
    unavoidable for something that has to paginate. ``size="free"`` lifts the cap, so
    a many-row grid keeps every panel at full height and simply gets longer, which is
    what you want in a notebook. ``zoom`` multiplies whichever canvas you chose.

    The canvas fixes the figure's *width*; its height is then settled against the drawn
    layout (:func:`_fill_canvas`), so the maps -- which are aspect-locked -- take their
    whole column rather than sitting in a wider cell with a gutter either side. Only the
    height moves, within the canvas' cap, and not when ``figsize`` or ``row_height``
    pinned it. The same holds for the other stacked and gridded families.

    Font sizes are derived from the figure's geometry rather than fixed, so a grid of
    eight rows gets smaller panel type than a grid of two without being asked, while its
    suptitle — which labels the whole figure, not one row — does not shrink with the
    rows. ``font_scale`` multiplies them all and buys the height that needs; a size
    passed explicitly in a ``*_kwargs`` dict overrides outright and is exempt from
    ``fit_text``. See :mod:`ocean_metrics.plot.typography` and :func:`field_row`.

    ``shared_limits=True`` makes every row's colour scale (and its difference
    range) span *all* rows' data instead of each computing its own — meaningful
    only when every row is the same variable (e.g. one depth per row), since
    different variables have unrelated ranges and units; sharing across those would
    make every row's colours meaningless relative to the numbers on the bar. Warns
    if the rows' ``standard_name``s actually differ.

    ``robust`` means what it does in :func:`_limits`: each row's (or, with
    ``shared_limits=True``, the whole grid's) sequential colour scale spans the
    full data range by default, or the 10th–90th percentile with ``robust=True``.
    ``vmin``/``vmax`` pin the test/reference scale of every row alike (with or without
    ``shared_limits``) as in :func:`field_facet`; each difference panel keeps its own,
    symmetric about zero and spanning ``diff_quantile`` of ``|difference|`` -- a
    fraction, 0.98 (the 98th percentile) by default; with ``robust`` set and no
    ``diff_quantile`` the difference panels follow ``robust`` too (``True`` is 0.8,
    ``robust=q`` is ``q``), and ``diff_quantile=1`` spans the largest difference.

    ``panels="difference"`` draws only each comparison's difference panel instead of
    its ``test | reference | difference`` row: one panel per comparison, titled by its
    own label (``titles=`` overrides), wrapped into ``ncols`` columns (default: the
    shape the maps' aspect calls for -- ``ncols=4`` for rows of years against columns
    of seasons) and **all on one symmetric colour scale with one colorbar**, which
    ``diff_quantile`` (pooled over every panel) sets. The comparisons should share
    units; mixed variables warn. ``ncols=`` is meaningful only here. The default,
    ``panels="all"``, is the stacked rows described above.

    ``shared_axis_labels=True`` (the default) draws grid lines on every panel but
    only labels the leftmost column's latitude axis and the bottom row's longitude
    axis — the usual convention for a grid of maps, since every other panel would
    otherwise repeat labels a neighbour already shows. Set ``False`` to label every
    panel's axes independently, as every version before this one did.

    ``align_colorbars=True`` (the default) makes each row's vertical bars start and
    end level with that row's maps — top with the top of the axes, bottom with the
    bottom, excluding the title above and the longitude labels below, which the grid
    cell the bar is otherwise sized to includes. See :func:`_align_colorbars`.

    ``title`` defaults, when not given, to whatever identity every row shares — the
    variable, the depth, the instant a ``select=`` fixed for all of them — through
    :func:`grid_suptitle`; the part the rows *differ* in is already their left-edge row
    label, so it is left off the top title rather than repeated. A grid whose rows share
    nothing nameable draws no suptitle, as before. Pass ``title=""`` to drop it.

    ``titles=`` overrides every row's three panel titles by hand -- one flat,
    row-major list (row 0's test/reference/difference, then row 1's, ...), so a
    grid of ``n`` rows takes ``3 * n`` entries. ``None`` at a position keeps
    that panel's own title; the wrong count raises a copy-pasteable
    ``ValueError`` listing the current titles.

    The ``*_kwargs`` parameters each merge onto their current defaults and map onto
    one matplotlib/cartopy call — see :func:`field_row`'s docstring for the full
    list; the same names mean the same thing here, applied per row.

    ``rasterize``/``hover``/``tiles`` are accepted only so ``renderer="both"`` can
    pass one option set to each renderer (see :func:`_warn_if_interactive_only`) —
    see :func:`field_row`'s docstring for what each does there and why a truthy
    ``tiles`` warns here.

    ``coastline_resolution``/``land`` pick the coastline/land dataset and the land
    fill's visibility for every row — see :func:`field_row`'s docstring.

    A row whose item carries ``contour`` (``{"test", "reference"}`` maps, as in
    :func:`field_row`) gets contour lines over its test and reference panels, never its
    difference; some rows may have none. ``contour_levels`` and ``contour_kwargs`` are
    shared by every row, and the levels are decided once over all of them, so each row's
    lines mean the same values. ``panels="difference"`` has no panel to put them on and
    refuses.
    """
    import matplotlib.pyplot as plt

    has_overlay = any(c.get("contour") is not None for c in comparisons)
    _check_map_contours(
        has_overlay, contour_levels=contour_levels, contour_kwargs=contour_kwargs
    )
    _warn_if_interactive_only(rasterize, hover, tiles)
    _check_panels(panels, ncols)
    if panels == "difference":
        return _difference_grid(
            comparisons,
            sections=False,
            ncols=ncols,
            title=title,
            mark=mark,
            save=save,
            domain=domain,
            figsize=figsize,
            colorbar_kwargs=colorbar_kwargs,
            colorbar_label_clipped=colorbar_label_clipped,
            title_kwargs=title_kwargs,
            gridline_kwargs=gridline_kwargs,
            tick_label_kwargs=tick_label_kwargs,
            suptitle_kwargs=suptitle_kwargs,
            shared_axis_labels=shared_axis_labels,
            align_colorbars=align_colorbars,
            font_scale=font_scale,
            size=size,
            zoom=zoom,
            fit_text=fit_text,
            coastline_resolution=coastline_resolution,
            land=land,
            robust=robust,
            diff_quantile=diff_quantile,
            titles=titles,
        )

    if title is None:
        title = grid_suptitle(comparisons)

    overlays, levels = _map_overlays(
        [c.get("contour") for c in comparisons],
        [_lanes(c["aligned"], test_name, reference_name) for c in comparisons],
        contour_levels,
    )
    n = len(comparisons)
    proj = _map_projection(*(c["aligned"] for c in comparisons))
    canvas = resolve_canvas(size, zoom)
    # One decision, used for both the layout allowance and the bars themselves.
    # Splitting them is how overriding the orientation used to cost 37% of the panel:
    # the bars moved below the maps while the row height reserved space beside them.
    horizontal = colorbar_is_horizontal(
        _map_aspect(comparisons, reference_name),
        # stacked rows: bars beside, since height is the dimension in short supply
        default_horizontal=False,
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    explicit_size = figsize is not None or row_height is not None
    row_h = row_height or _row_height(
        comparisons,
        reference_name,
        n,
        font_scale,
        canvas=canvas,
        horizontal_colorbar=horizontal,
    )
    figsize = figsize or (canvas.width, row_h * n)
    scale = _scale_for(figsize, nrows=n, font_scale=font_scale)
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    fig, axes = plt.subplots(
        n,
        3,
        figsize=figsize,
        subplot_kw={"projection": proj},
        constrained_layout=True,
        squeeze=False,
    )

    shared_seq_norm = shared_div_norm = None
    if shared_limits:
        import warnings

        names = {c.get("standard_name") for c in comparisons}
        if len(names) > 1:
            warnings.warn(
                f"shared_limits=True but rows use different variables "
                f"({sorted(nm for nm in names if nm)}); their ranges/units differ, "
                "so one shared color scale won't mean the same thing on every row.",
                stacklevel=2,
            )
        shared_seq_norm, shared_div_norm = _shared_norms(
            comparisons,
            test_name,
            reference_name,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
            diff_quantile=diff_quantile,
        )

    row_labels = [
        labels or comp.get("labels") or ("test", "reference") for comp in comparisons
    ]
    auto_titles = [t for tl, rl in row_labels for t in (tl, rl, "difference")]
    resolved_titles = _titles.resolve_titles(auto_titles, titles)

    for i, comp in enumerate(comparisons):
        ims, lab = _draw_row(
            axes[i],
            comp["aligned"],
            test_name=test_name,
            reference_name=reference_name,
            labels=row_labels[i],
            units=comp.get("units"),
            standard_name=comp.get("standard_name"),
            metrics=comp.get("metrics"),
            mark=mark,
            domain=domain,
            row_label=comp.get("row_label"),
            metric_keys=metric_keys,
            title_kwargs=title_kwargs,
            gridline_kwargs=gridline_kwargs,
            tick_label_kwargs=tick_label_kwargs,
            row_label_kwargs=row_label_kwargs,
            metrics_kwargs=metrics_kwargs,
            seq_norm=shared_seq_norm,
            div_norm=shared_div_norm,
            shared_axis_labels=shared_axis_labels,
            is_bottom_row=(i == n - 1),
            defaults=defaults,
            coastline_resolution=coastline_resolution,
            land=land,
            robust=robust,
            diff_quantile=diff_quantile,
            vmin=vmin,
            vmax=vmax,
            titles=resolved_titles[i * 3 : i * 3 + 3],
            statistic=statistic_of(comp),
            overlays=overlays[i],
            levels=levels,
            contour_kwargs=contour_kwargs,
            contour_fontsize=scale["contour_label"],
        )
        _draw_colorbar(
            fig,
            ims[1],
            axes[i][:2],
            lab,
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )
        _draw_colorbar(
            fig,
            ims[2],
            axes[i][2],
            f"test − reference {lab}".strip(),
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )

    # after the suptitle, so the margin is fitted to the layout the figure ends with
    if title:
        sup = fig.suptitle(
            title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs)
        )
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    _settle_layout(fig, explicit_size=explicit_size, canvas=canvas)
    _level_row_gaps(fig, axes)
    if align_colorbars:
        _align_colorbars(fig)
    # after alignment, which is what finally decides how long each colorbar is
    if fit_text:
        _fit_text_widths(fig)
        # a shrunken row label is a *narrower* one, and its placement was measured
        # against the old width — re-place it against what is actually drawn now
        _clear_row_labels(fig)
    _label_overlays(fig)
    _warn_if_cramped(fig, canvas=canvas, nrows=n)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _check_panels(panels: str, ncols: int | None) -> None:
    """Refuse a ``panels=``/``ncols=`` pair a comparison grid cannot draw."""
    if panels not in ("all", "difference"):
        raise ValueError(
            f'panels must be "all" (test | reference | difference per row) or '
            f'"difference" (the difference panels only); got {panels!r}.'
        )
    if panels == "all" and ncols is not None:
        raise ValueError(
            'ncols= wraps the difference panels of panels="difference" into columns; '
            "a test | reference | difference grid is always three columns wide. "
            'Pass panels="difference", or drop ncols=.'
        )


def _difference_grid(
    items: list[dict[str, Any]],
    *,
    sections: bool,
    ncols: int | None = None,
    title: str | None = None,
    mark: str = "pcolormesh",
    save: str | Path | None = None,
    domain: Any = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    diff_quantile: float | None = None,
    titles: Sequence[str | None] | None = None,
    section_x: str = "auto",
    fill_levels: Any = None,
):
    """Draw only the difference panel of each comparison, on one shared colorbar.

    The ``panels="difference"`` figure of :func:`field_grid` (maps) and
    :func:`section_row_grid` (``sections=True``): one panel per item -- its
    ``test − reference`` -- wrapped into ``ncols`` columns (``None``: the shape
    :func:`~ocean_metrics.plot.typography.facet_layout` picks for the panels' aspect),
    each titled by its comparison's own label (``titles=`` overrides). Every panel is
    on **one**
    symmetric scale and one colorbar -- the point of putting them side by side is to
    compare them, which separate scales would defeat -- spanning ``diff_quantile`` of
    ``|difference|`` pooled over all the panels (see
    :func:`~ocean_metrics.plot._colorbar.resolve_diff_quantile`). The panels have to share
    units; a set mixing variables warns, as ``shared_limits=True`` does. Only the
    differences are drawn: no metrics box, and a section's contour/cast overlays are
    left off. A map's contour lines have nowhere to go, so :func:`field_grid` with
    ``contour`` items refuses (:func:`ocean_metrics.plot.map_contours
    .refuse_difference_contours`).
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.typography import (
        SECTION_ASPECT,
        facet_figsize,
        facet_layout,
    )

    n = len(items)
    if not sections:
        # a map row's lines belong to its test and reference panels, which this
        # figure does not draw; a section's are simply left off (see the docstring)
        from ocean_metrics.plot.map_contours import refuse_difference_contours

        refuse_difference_contours(any(i.get("contour") is not None for i in items))
    if title is None:
        title = grid_suptitle(items)
    if sections:
        from ocean_metrics.plot.section import (
            difference_fill_levels,
            prepare_section_row,
        )

        prepared = [prepare_section_row(item["aligned"], section_x) for item in items]
        diffs = [values["difference"] for values, _ in prepared]
        aspect = SECTION_ASPECT
    else:
        diffs = [item["aligned"]["difference"] for item in items]
        aspect = _aspect_of(diffs[0])
    canvas = resolve_canvas(size, zoom)

    names = {item.get("standard_name") for item in items}
    if len(names) > 1:
        import warnings

        warnings.warn(
            f"panels='difference' puts every comparison on one color scale, but they "
            f"are different variables ({sorted(nm for nm in names if nm)}); their "
            "ranges/units differ, so the shared bar won't mean the same thing on "
            "every panel.",
            stacklevel=_stacklevel.find(),
        )
    standard_name = items[0].get("standard_name")
    statistic = statistic_of(items[0])
    _, div = cmaps_for(standard_name, statistic=statistic)
    finite = np.concatenate([np.asarray(d, dtype="float64").ravel() for d in diffs])
    finite = finite[np.isfinite(finite)]
    dmax = difference_limit(finite, resolve_diff_quantile(diff_quantile, robust))
    norm = _with_range(mcolors.Normalize(vmin=-dmax, vmax=dmax), finite)

    if ncols is None:
        ncols, nrows = facet_layout(n, aspect, canvas=canvas)
    else:
        ncols = max(int(ncols), 1)
        nrows = -(-n // ncols)
    horizontal = (
        colorbar_is_horizontal(
            aspect,
            default_horizontal=True,
            requested=(colorbar_kwargs or {}).get("orientation"),
        )
        if n == 1
        else ncols > nrows
    )
    explicit_size = figsize is not None
    figsize = figsize or facet_figsize(
        aspect,
        nrows=nrows,
        ncols=ncols,
        title_every_row=True,
        canvas=canvas,
        font_scale=font_scale,
    )
    scale = type_scale(
        figsize,
        ncols=ncols,
        nrows=nrows,
        font_scale=font_scale,
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    defaults["colorbar_kwargs"] = {
        **defaults["colorbar_kwargs"],
        "aspect": FACET_COLORBAR_ASPECT,
    }
    merged_title = _merged(defaults["title_kwargs"], title_kwargs)
    title_pinned = _pinned(title_kwargs, "title_kwargs")

    resolved = _titles.resolve_titles(
        [item.get("row_label") or item.get("label") or "difference" for item in items],
        titles,
    )
    subplot_kw = (
        {}
        if sections
        else {"projection": _map_projection(*(item["aligned"] for item in items))}
    )
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        subplot_kw=subplot_kw,
        constrained_layout=True,
        squeeze=False,
    )
    flat = list(axes.ravel())
    ims = []
    for i in range(n):
        ax = flat[i]
        col = i % ncols
        if sections:
            values, geometry = prepared[i]
            im = _draw_section(
                ax,
                values["difference"],
                geometry,
                cmap=div,
                norm=norm,
                mark=mark,
                scale=scale,
                ylabel=not shared_axis_labels or col == 0,
                fill_levels=difference_fill_levels(fill_levels),
            )
            if shared_axis_labels and col != 0:
                ax.tick_params(axis="y", labelleft=False)
            ax.set_title(resolved[i], **merged_title)
        else:
            im = _draw_map(
                ax,
                diffs[i],
                label=resolved[i],
                cmap=div,
                norm=norm,
                mark=mark,
                domain=domain,
                gridline_kwargs=_merged(defaults["gridline_kwargs"], gridline_kwargs),
                tick_label_kwargs=_merged(
                    defaults["tick_label_kwargs"], tick_label_kwargs
                ),
                title_kwargs=merged_title,
                # "is there a panel below me?", not "am I in the last row?": the last
                # row is ragged when n does not fill the grid
                left_labels=(col == 0) if shared_axis_labels else None,
                bottom_labels=(i + ncols >= n) if shared_axis_labels else None,
                coastline_resolution=coastline_resolution,
                land=land,
            )
        ax.title._om_size_pinned = title_pinned
        ims.append(im)
    # cells past the last panel carry no panel -- hidden rather than deleted, which
    # keeps the drawn panels on the grid they were sized for
    for ax in flat[n:]:
        ax.set_visible(False)

    units = items[0].get("units")
    _draw_colorbar(
        fig,
        ims[0],
        flat[:n],
        f"test − reference {bracketed_units(units, statistic)}".strip(),
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )
    if title:
        sup = fig.suptitle(
            title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs)
        )
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    _settle_layout(
        fig,
        explicit_size=explicit_size,
        canvas=canvas,
        design_aspect=aspect if sections else None,
    )
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    _centre_suptitle(fig)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


#: Facet coordinates that name a vertical level rather than a time. ``z`` is what
#: :func:`ocean_metrics.roms.to_depth` produces; the rest are what observational products
#: call the same axis, matching :data:`ocean_metrics.cf._COORD_FALLBACKS`. Deliberately
#: excludes ``pressure``/``pres`` (a different unit -- dbar, not metres) and the
#: model-native ``s_rho``/``z_rho`` spellings (handled before this in
#: :func:`facet_labels`), so this can't reuse :func:`ocean_metrics.vocabulary.matches_axis`
#: outright -- neither its full ``Z`` token set (adds pressure) nor its ``direct_only``
#: one (drops ``depth_surface``/``lev``) is quite this list. Matched
#: case-insensitively (:func:`facet_labels` lowercases first) so a source's own
#: capitalization (WHOTS' ``DEPTH``, say) still gets its ``" m"`` label.
_DEPTH_COORDS = ("z", "depth", "depth_surface", "lev")


def facet_labels(coord) -> list[str]:
    """Panel labels for a facet coordinate, spelled to say which reduction made it.

    The shapes :mod:`ocean_metrics.operators` can leave standing are distinguishable from
    the coordinate alone, and are deliberately labelled so that the figure says which
    one it is:

    * timestamps (a ``resample``) -> ``"Jan 2012"``, refined by :func:`_distinct` to
      ``"2012-01-16"`` (and further) when a month is not enough to tell one panel from
      the next. The year is not optional here: it is the only thing on the page
      distinguishing six consecutive months from six months of a climatology, and a
      reader who cannot tell those apart is reading the wrong figure without knowing it.
    * integer months (``{"groupby": "month"}``) -> ``"Jan"``, no year, because there
      isn't one — the panel is every January of the record.
    * a vertical level -> ``"50 m"``. Taken through ``abs`` because the model's own
      axis is negative-down (:func:`ocean_metrics.roms.to_depth` interpolates onto
      ``-depths``) while the depth the caller asked for, and the one a reader expects
      on a label, is positive-down.
    * anything else (``{"groupby": "season"}`` gives ``"DJF"``) -> its own value.

    A ``level_labels`` attr on the coordinate wins outright: it is how a mixed
    vertical selection (``["surface", 50, 100]``) says its ``z=0.0`` row is the
    model's own surface and not an interpolated 0 m — the coordinate itself must stay
    numeric for the lane cache, so the spelling rides here (see
    :func:`ocean_metrics.comparison._surface_and_levels`). Honoured only at full
    length: a subset of the axis no longer knows which label belongs to which level.
    """
    name = str(coord.name)
    values = list(np.atleast_1d(coord.values))
    labels = coord.attrs.get("level_labels")
    if labels is not None and len(labels) == len(values):
        return [str(lb) for lb in labels]
    try:
        # covers numpy datetime64 and cftime alike, which is why this goes through
        # xarray's accessor rather than pandas or datetime directly -- a ROMS run on a
        # 360-day calendar carries cftime objects that pd.Timestamp cannot parse.
        month_labels = [str(v) for v in coord.dt.strftime("%b %Y").values]
    except (TypeError, AttributeError):
        month_labels = None
    if month_labels is not None:
        return _distinct(coord, month_labels)
    if name == "month":
        from ocean_metrics.plot.series import month_label

        try:
            return [month_label(v) for v in values]
        except (ValueError, TypeError, IndexError):  # pragma: no cover - odd coord
            pass
    if name == "sigma0":
        # An isopycnal axis (:func:`ocean_metrics.roms.to_sigma0`) — a density, not a
        # depth, so it is spelled through the same label the rest of the package
        # uses for one rather than folded into _DEPTH_COORDS, which would append "m".
        from ocean_metrics.comparison import _sigma_label

        try:
            return [_sigma_label(float(v)) for v in values]
        except (ValueError, TypeError):  # pragma: no cover - odd coord
            pass
    if name.lower() in _DEPTH_COORDS:
        try:
            return [f"{abs(float(v)):g} m" for v in values]
        except (ValueError, TypeError):  # pragma: no cover - odd coord
            pass
    return [str(v) for v in values]


#: Datetime spellings tried in turn when the one before it leaves two panels — or two
#: frames — saying the same thing. Coarsest first: a label is as short as it can be
#: while still naming which panel it sits above.
_FINER_TIME_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M")


def _distinct(coord, labels) -> list[str]:
    """Return ``labels``, spelled finer until no two panels carry the same one.

    ``"%b %Y"`` names a reduction exactly — six monthly means, twelve climatological
    months — and is what a reader wants above a panel that *is* a month. It is wrong
    the moment the axis is finer than the label: three days of January selected out of
    a run come out as three panels all called ``Jan 2012``, and a month of daily output
    as 31. Statically that is a caption repeated over panels that differ; interactively
    the labels are the slider's values, and duplicates collapse frames on top of each
    other silently.

    So the coarse spelling stands wherever it distinguishes the panels, and the
    resolution escalates only where it does not. Non-datetime axes (levels, seasons)
    come back unchanged, having nothing finer to fall back to.
    """
    if len(set(labels)) == len(labels):
        return labels
    for fmt in _FINER_TIME_FORMATS:
        try:
            # same accessor facet_labels uses, so cftime calendars work here too
            finer = [str(v) for v in coord.dt.strftime(fmt).values]
        except (TypeError, AttributeError):
            return labels
        labels = finer
        if len(set(finer)) == len(finer):
            break
    return labels


def frame_labels(coord) -> list[str]:
    """Return a movie's frame labels: exactly the panel titles the grid would carry.

    A movie is its facet grid played rather than laid out, so its frames are labelled by
    :func:`facet_labels` — including that function's refinement of a datetime axis too
    fine for ``"%b %Y"``, which movies need more often than grids do (every step of a
    run is a frame) but which is the same rule either way. Kept as its own name because
    the movie paths read better for it and both renderers call it.
    """
    return facet_labels(coord)


#: How long a single ``suptitle_text`` part (the variable name, a depth, a place, a
#: period, ...) can run before it is elided. Sized for a normal short phrase like
#: "45–55°N, 165°E–155°W" or "2024-04 to 2024-11" to pass untouched; this is a
#: backstop against the rare part that grows past what any of those formatters
#: expect to produce (a long combined-variable label, a depth list that slipped
#: past :func:`ocean_metrics.comparison._depth_label`'s own collapsing), not the
#: primary shortening mechanism -- that lives in each part's own formatter.
_MAX_TITLE_PART_CHARS = 40


def _elide(text: str, limit: int = _MAX_TITLE_PART_CHARS) -> str:
    """Shorten ``text`` to ``limit`` chars with a trailing ``"…"``, at a word break.

    Breaks on the last space within the limit so the cut does not land mid-word;
    falls back to a hard cut when there is no space to break on (one long token,
    e.g. a run-together identifier). Text at or under the limit is returned as-is.

    A time part that names a reduction *and* its window -- ``"variance of monthly
    means over 2012-01-01–2012-12-31"``, as
    :func:`ocean_metrics.comparison._display_time_title` spells it -- is longer than any
    one phrase this backstop was sized for, and cutting it at a word break would drop
    exactly the window, the half that says which data the statistic is over. So a part
    with an `` over `` in it is elided on the statistic side of that word only, and the
    window after it is kept whole (itself elided only if it alone is past ``limit``):
    the title can run past ``limit`` by the window's length, which is a date range or a
    depth and short by construction.
    """
    text = _titles.collapse_single_day(text)
    if len(text) <= limit:
        return text
    phrase, over, window = text.rpartition(" over ")
    if over and phrase:
        return f"{_elide(phrase, limit)}{over}{_elide(window, limit)}"
    head = text[:limit].rstrip()
    space = head.rfind(" ")
    if space > 0:
        head = head[:space]
    return f"{head}…"


def field_title(standard_name) -> str:
    """The suptitle a one-field figure carries when the caller has not named one.

    The panels say *when*; nothing on the figure said *what*. A colorbar reading
    ``[mmol/m^3]`` narrows it to a concentration and no further, and the file the figure
    came from is not on the page, so a saved alkalinity figure and a saved nitrate one
    were indistinguishable once they left the session that drew them.

    Spelled through :func:`ocean_metrics.vars.short_name`, as every legend and axis label
    in the package is — the same field must not be ``alkalinity`` on one figure and
    ``sea_water_alkalinity_expressed_as_mole_equivalent`` on the next. A field with no
    CF name to shorten (a derived expression, say) gets no title rather than a guess;
    ``title=""`` suppresses it explicitly, and ``title="..."`` still wins outright.

    Only the one-source families default this. A comparison's rows already name their
    variable down the left edge, and a grid of several would have no single name to
    carry.
    """
    from ocean_metrics.plot.summary import pretty_level

    return pretty_level("variable", standard_name) if standard_name else ""


def _scalar_time_label(value) -> str:
    """``"2013-01-30"``, or ``"2013-01-30 14:00"`` when the time is not midnight."""
    import pandas as pd

    try:
        t = pd.Timestamp(value)
    except (TypeError, ValueError):
        t = value  # cftime: carries .hour/.minute/.second/.strftime itself
    fmt = "%Y-%m-%d" if not (t.hour or t.minute or t.second) else "%Y-%m-%d %H:%M"
    return t.strftime(fmt)


#: Sentinel default for :func:`field_suptitle`'s ``time`` -- distinguishes "no
#: override given, derive it from the field's own coordinate" (every existing
#: caller, including every direct test) from "given as ``None``, say nothing".
_TIME_NOT_GIVEN = object()


def field_suptitle(
    field,
    *,
    standard_name=None,
    depth: str | None = None,
    label: str | None = None,
    facet_dim: str | None = None,
    row_dim: str | None = None,
    time: str | None = _TIME_NOT_GIVEN,
) -> str:
    """The suptitle a one-field figure carries: what a ``select=`` has taken off the page.

    :func:`field_title` alone says only the variable. A ``select={"depth": "surface",
    "time": ...}`` that collapses both axes to one map leaves nothing on the figure
    saying which level or which instant — the panels can no longer say *when* because
    there is only one panel, and no row says *how deep* because there is no row. This
    builds the fuller identity a collapsed field needs: source, variable, depth, time,
    joined with " · " and each part dropped when it is not this figure's to say.

    Depth is left out when it is still a facet or row axis — those panels already say
    it, down the rotated row label or across the columns. A region is included when the
    field's own ``select`` cropped it to a box (``attrs["region"]``, set by
    :func:`ocean_metrics.align.subset_to_box`) — the one-field counterpart of
    :func:`ocean_metrics.comparison.Comparison.as_item`'s ``"region"`` key.

    ``time`` defaults to reading the field's own scalar time coordinate (present only
    when time has collapsed to one instant; a standing time dimension is the facet axis
    itself, and the panels already say when) -- the same read
    :meth:`~ocean_metrics.field.Field._map_item`'s own ``"time"`` item key makes via
    :func:`~ocean_metrics.field._map_time_label`, which also covers a case this field
    alone cannot: a *collapsing* aggregate (a plain reduce, no ``groupby``/``resample``)
    that removed the time coordinate entirely, spelled instead as its window (``"mean
    over 2012-01-01–2012-12-31"``). Callers building an item already carry that fuller
    answer and should pass it through as ``time=item.get("time")`` rather than let this
    fall back to the narrower coordinate-only read.
    """
    from ocean_metrics.comparison import _region_label
    from ocean_metrics.operators import resolve_dim

    extras = []

    vertical = resolve_dim(field, "Z")
    faceted_vertically = vertical is not None and vertical in (facet_dim, row_dim)
    if depth and not faceted_vertically:
        extras.append(depth)

    if time is _TIME_NOT_GIVEN:
        from ocean_metrics.align import _time_name

        tname = _time_name(field)
        time = (
            _scalar_time_label(field.coords[tname].values.item())
            if tname is not None
            and tname in field.coords
            and field.coords[tname].ndim == 0
            else None
        )
    if time:
        extras.append(time)

    region = field.attrs.get("region")
    if region is not None:
        extras.append(_region_label(region))

    return suptitle_text(standard_name, extras, label=label)


def suptitle_text(standard_name, extras, *, label: str | None = None) -> str:
    """Join a variable name with the context a collapsed figure has to spell out.

    The package's one spelling of a default figure title: the variable's short name
    (via :func:`field_title`) followed by whatever a ``select=`` has taken off the page
    — a depth, an instant — each part dropped when it is empty, joined with `` · ``. A
    ``label``, when given, prefixes the whole as ``label: subject``.

    Shared by :func:`field_suptitle` (which derives ``extras`` from a single field's own
    coords) and :func:`field_row` (which is handed the comparison's already-formatted
    depth and time), so a one-field figure and a ``test | reference | difference`` row
    name the same quantity the same way.

    Each part is elided independently (:func:`_elide`) before joining -- a backstop
    against any one part running unexpectedly long, so a single oversized part cannot
    blow up the whole title, and the other parts (place, period, ...) are never
    dropped to make room for it.
    """
    parts = [
        _elide(p) for p in (field_title(standard_name), *(e for e in extras if e)) if p
    ]
    subject = " · ".join(parts)
    return f"{label}: {subject}" if label and subject else subject


def grid_suptitle(items) -> str:
    """Overall title for a stacked grid: the identity every row already shares.

    A grid names down each row's left edge whatever the set's fan varied — the variable,
    the depth, the instant (:func:`ocean_metrics.comparison.ComparisonSet._label_for`). The
    parts that *don't* vary are common to every row, so one title up top can carry them;
    the varying part is already the row label, so leaving it out is what keeps the two
    from duplicating. The shared ``standard_name``/``depth``/``time`` compose through the
    same :func:`suptitle_text` a single row uses, and a grid whose rows share nothing
    nameable (different variables, no common depth or time) gets ``""`` — no suptitle,
    exactly as before this default existed.
    """

    def shared(key):
        values = {item.get(key) for item in items}
        return next(iter(values)) if len(values) == 1 else None

    return suptitle_text(
        shared("standard_name"), (shared("depth"), shared("time"), shared("region"))
    )


def time_depth_grid_titles(items, geometries) -> tuple[str, list[str]]:
    """Split a ``time_depth`` grid's per-panel identity into a suptitle and titles.

    Each panel's full identity is, in order, its variable (:func:`field_title`), its
    ``label`` (a station or source name), and its place/period
    (:attr:`~ocean_metrics.plot.time_depth.TimeDepthGeometry.place_note`/``period_note``).
    A part every panel shares moves up into one suptitle -- exactly :func:`grid_suptitle`'s
    own idea, generalized past ``standard_name`` alone -- so a set fanned over *variables*
    (one station, several fields: temperature, salinity, ...) names the shared station once
    and titles each panel by its own variable, while a set fanned over *stations* (one
    field, several moorings) keeps naming the shared variable once and titles each panel by
    its own station -- the case :func:`grid_suptitle` already covered on its own. A part
    that varies stays on every panel's own title, in the same order, so nothing is ever
    dropped -- only lifted to the one place it need be said once.
    """
    rows = [
        (
            field_title(item.get("standard_name")),
            item.get("label"),
            geometry.place_note,
            geometry.period_note,
        )
        for item, geometry in zip(items, geometries, strict=True)
    ]

    def shared(column: int) -> str | None:
        values = {row[column] for row in rows}
        if len(values) != 1:
            return None
        (value,) = values
        return value or None

    shared_parts = [shared(i) for i in range(4)]
    suptitle = " · ".join(_elide(p) for p in shared_parts if p)
    panel_titles = [
        " · ".join(
            _elide(p) for i, p in enumerate(row) if p and shared_parts[i] is None
        )
        for row in rows
    ]
    return suptitle, panel_titles


def field_facet(
    field,
    *,
    facet_dim: str | None = None,
    row_dim: str | None = None,
    title: str | None = None,
    units: str | None = None,
    standard_name: str | None = None,
    depth: str | None = None,
    label: str | None = None,
    # Defaults to _TIME_NOT_GIVEN (not None) so a caller who never mentions
    # ``time=`` at all still gets field_suptitle's own coordinate-derived
    # default; ``time=None`` (what the field_facet registry dispatch passes
    # for an item whose "time" key is explicitly unset -- a still-standing
    # facet axis, whose panels already say when) suppresses it instead.
    time: Any = _TIME_NOT_GIVEN,
    mark: str = "pcolormesh",
    save: str | Path | None = None,
    domain: tuple[float, float, float, float] | np.ndarray | None = None,
    ncols: int | None = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    row_label_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    shared_limits: bool = False,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    tiles: str | bool | None = None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    location_items: Sequence[dict[str, Any]] | None = None,
    legend: bool | str = True,
    legend_kwargs: dict[str, Any] | None = None,
    marker_size: float = 80.0,
    colors: str | Sequence[str] | Mapping[str, str] | None = None,
    annot_kwargs: dict[str, Any] | None = None,
    contour: xr.DataArray | None = None,
    contour_levels: bool | int | Sequence[float] | None = None,
    contour_kwargs: dict[str, Any] | None = None,
):
    """Draw one map per value of ``facet_dim``: a single field over time, in order.

    The model-only counterpart of :func:`field_grid`. There is no reference and so no
    difference panel and no metrics box; what varies across the panels is the facet
    axis — most usefully time, via ``aggregate={"time": {"resample": "1MS", "reduce":
    "mean"}}``, which gives one panel per month of the run.

    **One facet axis.** The panels are a single series, so the grid is free and
    ``ncols`` defaults to :func:`~ocean_metrics.plot.typography.facet_layout`, which reads
    the orientation off the domain's own aspect ratio: a wide box stacks down the page,
    a tall one spreads across it. Every panel shares one colour scale and one colorbar
    — the whole point of the family rather than a default worth changing, since these
    panels are the same quantity at different times and per-panel scaling would make a
    doubling between March and April look like no change at all. The colorbar follows
    the grid — horizontal beneath a wide, short one, vertical beside a tall one — since
    a bar on the long edge stays the same length as the panels it describes.

    **Two facet axes.** Pass ``row_dim`` as well (``select={"depth": [0, 50, 100]}``
    leaves a vertical axis standing beside the monthly one) and the grid stops being a
    free choice: it is ``len(row_dim)`` by ``len(facet_dim)``, so ``ncols`` and the
    aspect-ratio rule no longer apply. Each row then gets **its own colour scale and its
    own colorbar**, exactly as :func:`field_grid`'s rows do and for the same reason:
    nitrate at 100 m and nitrate at the surface have unrelated ranges, and one scale
    across both would flatten every surface panel to the bottom of the bar. Set
    ``shared_limits=True`` for a single scale across the whole grid, which is right only
    when the rows genuinely share a range.

    Panel titles come from the facet coordinate itself (see :func:`facet_labels`), so a
    consecutive-month figure is labelled ``Jan 2012`` and a climatology ``Jan``, and the
    two cannot be confused for one another on the page. An axis finer than its label —
    three days of a January, say — is spelled out far enough to tell the panels apart
    (``2013-01-16``), since a title that names every panel names none. With a ``row_dim``
    the titles appear on the top row only — every row below shows the same months — and
    each row is named down the left edge instead (``50 m``), the same rotated label
    :func:`field_grid` uses. The panels having said *when*, the suptitle says *what* the
    panels no longer do: it defaults to the variable, depth and (if collapsed to one
    instant) time (see :func:`field_suptitle`), and ``title=""`` drops it.

    ``titles=`` overrides the drawn panel titles by hand, one string per *titled*
    panel in row-major order -- every panel with one facet axis, only the top
    row's ``ncols`` with two (the row labels down the left edge are untouched).
    ``None`` at a position keeps that panel's own title; the wrong count raises a
    copy-pasteable ``ValueError`` listing the current titles.

    The ``*_kwargs`` parameters and ``font_scale`` mean exactly what they do in
    :func:`field_row`; ``metrics_kwargs`` has no counterpart here, there being no
    metrics, and ``row_label_kwargs`` applies only when there is a ``row_dim``.

    ``rasterize``/``hover``/``tiles`` are accepted only so ``renderer="both"`` can
    pass one option set to each renderer (see :func:`_warn_if_interactive_only`) —
    see :func:`field_row`'s docstring for what each does there and why a truthy
    ``tiles`` warns here.

    ``coastline_resolution``/``land`` pick the coastline/land dataset and the land
    fill's visibility for every panel — see :func:`field_row`'s docstring.

    ``robust`` means what it does in :func:`_limits`: each row's colour scale spans
    the full range of its own data by default, or its 10th–90th percentile with
    ``robust=True``. ``vmin``/``vmax`` pin an exact colour range instead — applied to
    every row alike — and override ``robust`` and a variable's own declared display
    range wherever either end is given.

    ``location_items`` draws :mod:`ocean_metrics.plot.locations`-family items (built by
    :func:`ocean_metrics.plot.map_locations.location_items`; ``Field.plot(locations=...)``
    fills this in) on top of every panel: markers, transect lines, extent boxes, a
    dashed domain ring. They are context, not data -- a station outside the field does
    not widen the map -- and the framed featureType key (``legend``, ``legend_kwargs``,
    ``marker_size``) is drawn once, on the first panel. ``colors`` recolours the legend
    groups the locations draw (a string for every selection group, a list as their
    palette, or a ``{legend label: colour}`` dict -- see
    :func:`~ocean_metrics.plot.locations.legend_groups`); with no ``location_items`` it
    has nothing to colour and is ignored, as ``marker_size`` and ``legend`` are.
    ``legend="annotate"`` writes each labelled selection's name beside its shape on
    **every** panel (part of the map, not a key) and keeps the framed key, on the
    first panel, only for the unlabelled groups -- none, no key; ``annot_kwargs``
    (``Axes.annotate`` keywords) restyles the names.

    ``contour`` is a second map on the same facet axes as ``field`` (a variable to draw
    as lines, built the way the field was); each panel draws the lines of its own slice
    of it -- the same position along ``facet_dim``/``row_dim`` as the panel -- over the
    fill. ``contour_levels`` picks which values get a line (``None``/``True``: about six
    round ones, decided once over every panel's slice so all of them show the same
    values; an ``int``; or a list) and ``contour_kwargs`` restyles them (``colors``,
    ``linewidths``, ``linestyles``, ... plus ``fmt=`` and ``labels=`` for the labels).
    Either without ``contour`` is refused.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.typography import facet_figsize, facet_layout

    _check_map_contours(
        contour is not None,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
    )
    if contour is not None:
        from ocean_metrics.plot.map_contours import check_map_overlay

        check_map_overlay(contour, field)  # the whole facet set, before slicing it

    _warn_if_interactive_only(rasterize, hover, tiles)
    canvas = resolve_canvas(size, zoom)
    title = (
        field_suptitle(
            field,
            standard_name=standard_name,
            depth=depth,
            label=label,
            facet_dim=facet_dim,
            row_dim=row_dim,
            time=time,
        )
        if title is None
        else title
    )
    for name, value in (("facet_dim", facet_dim), ("row_dim", row_dim)):
        if value is not None and value not in field.dims:
            raise ValueError(
                f"{name} {value!r} is not a dimension of the field ({list(field.dims)})"
            )
    if row_dim is not None and row_dim == facet_dim:
        raise ValueError(
            f"facet_dim and row_dim are both {facet_dim!r}; one axis cannot be both "
            "the rows and the columns"
        )

    n = int(field.sizes[facet_dim]) if facet_dim else 1
    aspect = _aspect_of(field)
    if row_dim is not None:
        # Two axes fix the grid: rows are the levels, columns the periods. Nothing is
        # left for the aspect-ratio rule to choose, and an ncols that disagrees with
        # the data would drop panels rather than re-flow them, so it is refused here
        # instead of being quietly ignored.
        if ncols is not None and int(ncols) != n:
            raise ValueError(
                f"ncols={ncols} contradicts row_dim={row_dim!r}: with two facet axes "
                f"the grid is {field.sizes[row_dim]} x {n} (one column per "
                f"{facet_dim!r}), so there is no column count left to choose."
            )
        nrows, ncols = int(field.sizes[row_dim]), n
    elif ncols is None:
        ncols, nrows = facet_layout(n, aspect, canvas=canvas)
    else:
        ncols = max(int(ncols), 1)
        nrows = -(-n // ncols)
    # A bar on the grid's long edge stays the same length as the panels it describes;
    # on the short edge it would be a stub beside a tall column, or a rule under a
    # wide one. Per-row bars are always vertical, beside their row.
    per_row_bars = row_dim is not None and not shared_limits
    if row_dim is None and n == 1:
        # A single map has no grid to compare rows and columns of -- the long edge is
        # the map's own aspect, the same rule facet_movie's lone frame follows.
        horizontal = colorbar_is_horizontal(
            aspect,
            default_horizontal=True,
            requested=(colorbar_kwargs or {}).get("orientation"),
        )
    else:
        horizontal = False if per_row_bars else ncols > nrows

    explicit_size = figsize is not None
    figsize = figsize or facet_figsize(
        aspect,
        nrows=nrows,
        ncols=ncols,
        # with two axes only the top row is titled, so the rows below need a gap
        # rather than a title's worth of room as well
        title_every_row=row_dim is None,
        canvas=canvas,
        font_scale=font_scale,
    )
    scale = type_scale(
        figsize,
        ncols=ncols,
        nrows=nrows,
        font_scale=font_scale,
        # the suptitle spans the page, so it is sized as every other family's is
        # rather than off this grid's column count -- see type_scale
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    if not per_row_bars:
        # One bar refitted across every row comes out as many times fatter as there are
        # rows; a per-row bar spans one row, which is what the grid default already
        # describes. See FACET_COLORBAR_ASPECT.
        defaults["colorbar_kwargs"] = {
            **defaults["colorbar_kwargs"],
            "aspect": FACET_COLORBAR_ASPECT,
        }
    merged_title = _merged(defaults["title_kwargs"], title_kwargs)
    merged_gridline = _merged(defaults["gridline_kwargs"], gridline_kwargs)
    merged_tick = _merged(defaults["tick_label_kwargs"], tick_label_kwargs)
    merged_row_label = _merged(defaults["row_label_kwargs"], row_label_kwargs)

    statistic = statistic_of(field)
    cmap, _ = cmaps_for(standard_name, statistic=statistic)

    def _norm_of(sub):
        lo, hi = _limits(
            sub,
            log=is_log(standard_name, statistic),
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        return _with_range(
            norm_for(
                standard_name,
                lo,
                hi,
                user_vmin=vmin,
                user_vmax=vmax,
                statistic=statistic,
            ),
            sub,
        )

    # Computed before drawing so each panel is drawn against its scale rather than
    # corrected afterwards. One norm per row, unless there is only one scale to have.
    if per_row_bars:
        norms = [_norm_of(field.isel({row_dim: r})) for r in range(nrows)]
    else:
        norms = [_norm_of(field)] * nrows

    labels = (
        facet_labels(field[facet_dim])
        if facet_dim and facet_dim in field.coords
        else [None] * n
    )
    row_labels = (
        facet_labels(field[row_dim])
        if row_dim and row_dim in field.coords
        else [None] * nrows
    )
    # Only the drawn (titled) panels take a titles= entry: every panel with one
    # facet axis, or just the top row's ncols labels with two -- the row labels
    # down the left edge are a separate thing (row_labels, above), untouched here.
    labels = _titles.resolve_titles(
        [lab if lab is not None else "" for lab in labels], titles
    )

    n_panels = nrows * ncols if row_dim is not None else n

    def panel_of(da, i):
        """Return ``da``'s slice for grid cell ``i`` (the field's or the overlay's)."""
        if row_dim is not None:
            row, col = divmod(i, ncols)
            return da.isel({row_dim: row, facet_dim: col})
        return da.isel({facet_dim: i}) if facet_dim else da

    # Every panel's own slice of the overlay, prepared (and its levels pooled over all
    # of them) before any figure exists, so a refused overlay fails cleanly.
    overlays, levels = _map_overlays(
        [None if contour is None else panel_of(contour, i) for i in range(n_panels)],
        [panel_of(field, i) for i in range(n_panels)],
        contour_levels,
    )

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        subplot_kw={"projection": _map_projection(field)},
        constrained_layout=True,
        squeeze=False,
    )
    flat = list(axes.ravel())
    used, ims, im = [], [], None
    for i in range(n_panels):
        ax = flat[i]
        row, col = divmod(i, ncols)
        panel = panel_of(field, i)
        if row_dim is not None:
            # Below the top row every panel repeats its column's period; the row is
            # named down the left edge instead.
            label = labels[col] if row == 0 else None
        else:
            label = labels[i]
        im = _draw_map(
            ax,
            panel,
            label=label,
            cmap=cmap,
            norm=norms[row],
            mark=mark,
            domain=domain,
            gridline_kwargs=merged_gridline,
            tick_label_kwargs=merged_tick,
            title_kwargs=merged_title,
            # The bottom row is ragged when n does not fill the grid, so "is there a
            # panel below me?" is the question, not "am I in the last row?".
            left_labels=(col == 0) if shared_axis_labels else None,
            bottom_labels=(i + ncols >= n_panels) if shared_axis_labels else None,
            coastline_resolution=coastline_resolution,
            land=land,
            overlay=overlays[i],
            levels=levels,
            contour_kwargs=contour_kwargs,
            contour_fontsize=scale["contour_label"],
        )
        if location_items:
            _overlay_locations(
                ax,
                location_items,
                marker_size=marker_size,
                colors=colors,
                legend=legend,
                key_here=i == 0,
                legend_kwargs=legend_kwargs,
                legend_fontsize=scale["legend"],
                annot_kwargs=annot_kwargs,
            )
        used.append(ax)
        ims.append(im)
        if col == 0 and row_labels[row]:
            _add_row_label(ax, row_labels[row], merged_row_label)

    # Cells past the last panel carry no map, no gridlines and so no label artists —
    # hidden rather than deleted, which keeps the remaining panels on the grid they
    # were sized for instead of letting the layout engine expand them into the gap.
    for ax in flat[n_panels:]:
        ax.set_visible(False)

    bar_label = bracketed_units(units, statistic)
    if per_row_bars:
        for row in range(nrows):
            span = slice(row * ncols, (row + 1) * ncols)
            _draw_colorbar(
                fig,
                ims[span][0],
                used[span],
                bar_label,
                colorbar_kwargs,
                defaults["colorbar_kwargs"],
                label_clipped=colorbar_label_clipped,
            )
    elif im is not None:
        _draw_colorbar(
            fig,
            im,
            used,
            bar_label,
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )

    if title:
        fig.suptitle(title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs))
    _settle_layout(fig, explicit_size=explicit_size, canvas=canvas)
    # alignment first, then the fit: see _fit_text_widths, whose whole point is that it
    # measures each label against the box it will *end up* in
    if align_colorbars:
        _align_colorbars(fig)
    _fit_text_widths(fig)
    _clear_row_labels(fig)
    _label_overlays(fig)
    # last, for the same reason: the panels have to be where they will be drawn before
    # the title can be centred over them
    _centre_suptitle(fig)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def metric_panels(skill, requested=None) -> list[str]:
    """Resolve and validate the metrics to draw from a skill Dataset.

    A requested metric the Dataset does not carry **raises**, naming what it does carry.
    Dropping the panel instead would be invisible: a figure of three maps where four
    were asked for looks exactly like a figure of three maps. Which metrics exist is a
    data-layer question — each is a full reduction over the scored axis and cannot be
    conjured at draw time — so the message points there rather than at a plot option.

    Shared with the interactive renderer, so both refuse the same request the same way.
    """
    available = [
        name
        for name, da in skill.data_vars.items()
        if da.ndim == 2 and da.dtype.kind in "fiu"
    ]
    if requested is None:
        return available
    names = [requested] if isinstance(requested, str) else list(requested)
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(
            f"no pointwise map for {missing} — this comparison computed "
            f"{available}. Which metrics are computed is decided when the maps are "
            'prepared, not when they are drawn: pass metrics=("bias", "corr", ...) to '
            "compare() (or to Comparison.pointwise_metrics()) to add them."
        )
    return names


def metric_panel_titles(names) -> list[str]:
    """Return the panel titles for a list of metrics.

    The metric's own key, which is how every metric is already spelled in the corner
    box, in the CSV and in :data:`ocean_metrics.metrics.REGISTRY` — one name for one thing
    across the whole package. Its own function so a prettier spelling later ("σ ratio")
    lands in both renderers at once, the way :func:`facet_labels` does for facet panels.
    """
    return [str(name) for name in names]


def metric_arrays(skill, names) -> dict[str, Any]:
    """Return the values each metric's colour limits should be derived from.

    Usually the metric's own map. The exception is a
    :data:`~ocean_metrics.colormaps.METRIC_LIMIT_GROUPS` pair — ``mean_test`` with
    ``mean_reference``, ``std_test`` with ``std_reference`` — which get the *pooled*
    values of both members, because they are one physical quantity for two fields and a
    per-panel scale would make the only comparison worth making impossible to read.
    """
    from ocean_metrics.colormaps import METRIC_LIMIT_GROUPS

    grouped = {name: group for group in METRIC_LIMIT_GROUPS for name in group}
    out = {}
    for name in names:
        members = [
            member for member in grouped.get(name, (name,)) if member in skill.data_vars
        ]
        out[name] = np.concatenate(
            [np.asarray(skill[member]).ravel() for member in members]
        )
    return out


#: Where an overlay's lines sit: one above the fill, which draws at matplotlib's default
#: of 1 whether it is a ``pcolormesh`` mesh or a ``contourf`` set. The labels follow at
#: ``clabel``'s own offset above the lines.
_OVERLAY_ZORDER = 2


def _check_section_contours(
    has_overlay: bool,
    *,
    mark: str,
    contour_levels: Any,
    contour_kwargs: Any,
    fill_levels: Any,
    section_x: Any = "auto",
) -> None:
    """Refuse a contour or band option with nothing to act on, before any figure exists.

    The shared refusals (:func:`ocean_metrics.plot.section.check_section_options`, worded
    once for both renderers), plus three this renderer adds: ``contour_kwargs`` has to
    be a mapping and may not carry ``levels``, and a ``fill_levels`` that is not a valid
    spec is refused here rather than from inside the first panel, by which time a figure
    is already open.
    """
    from ocean_metrics.plot.section import check_section_options, fill_edges

    check_section_options(
        has_contours=has_overlay,
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )
    _check_contour_kwargs(contour_kwargs)
    if fill_levels is not None:
        fill_edges(0.0, 1.0, log=False, fill_levels=fill_levels)  # raises on a bad spec


def _check_contour_kwargs(contour_kwargs: Any) -> None:
    """Refuse a ``contour_kwargs`` that is not a mapping or that carries ``levels``.

    Shared by every family that draws overlay lines, sections and maps alike.
    """
    if contour_kwargs is not None and not isinstance(contour_kwargs, Mapping):
        raise TypeError(
            "contour_kwargs= takes a dict of ax.contour keywords (colors, linewidths, "
            "linestyles, ...) plus fmt= and labels= for the labels -- got "
            f"{type(contour_kwargs).__name__}."
        )
    if contour_kwargs and "levels" in contour_kwargs:
        raise ValueError(
            "contour_kwargs holds 'levels', but which lines are drawn is "
            "contour_levels=, decided once so every panel shows the same ones."
        )


def _check_map_contours(
    has_overlay: bool, *, contour_levels: Any, contour_kwargs: Any
) -> None:
    """Refuse a contour style with no overlay to style, before any figure exists.

    The map families' counterpart of :func:`_check_section_contours`: the shared
    refusal (:func:`ocean_metrics.plot.section.check_contour_options`) plus the
    ``contour_kwargs`` shape check.
    """
    from ocean_metrics.plot.section import check_contour_options

    check_contour_options(
        has_contours=has_overlay,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
    )
    _check_contour_kwargs(contour_kwargs)


def _check_section_casts(
    has_casts: bool,
    has_seafloor: bool,
    *,
    seafloor_kwargs: Any,
    cast_kwargs: Any,
) -> None:
    """Refuse a cast or seafloor style with nothing to style, before any figure exists.

    The counterpart of :func:`_check_section_contours`' ``contour_kwargs`` refusal:
    ``cast_kwargs=`` styles the lines and names a cast-built section draws, and
    ``seafloor_kwargs=`` its shaded bottom, so either on a row that has none would be
    silently ignored. Each also has to be a mapping.
    """
    for name, given, present, what in (
        ("seafloor_kwargs", seafloor_kwargs, has_seafloor, "a seafloor line"),
        ("cast_kwargs", cast_kwargs, has_casts, "cast labels"),
    ):
        if given is None:
            continue
        if not isinstance(given, Mapping):
            raise TypeError(
                f"{name}= takes a dict of matplotlib keywords -- got "
                f"{type(given).__name__}."
            )
        if not present:
            raise ValueError(
                f"{name}= styles what a section built from casts draws, but this "
                f"section has no {what} -- build it from casts "
                '(select={"transect": {"from": "reference"}}) first.'
            )


def _section_cast_geometry(values, geometry, cast_labels, seafloor):
    """Work out one row's cast marks, seafloor line and y limit, before any drawing.

    Returns ``(marks, line, ylim_bottom)`` -- ``marks`` and ``line`` ``None`` for what
    was not given, ``ylim_bottom`` ``None`` without a seafloor, in which case the y axis
    keeps its own extent. Done once per row on the prepared fields
    (:func:`ocean_metrics.plot.section.cast_marks`, :func:`~ocean_metrics.plot.section
    .seafloor_line`, :func:`~ocean_metrics.plot.section.depth_limit`) so a label count
    that does not match the casts fails before a figure is open.
    """
    from ocean_metrics.plot.section import cast_marks, depth_limit, seafloor_line

    marks = (
        cast_marks(values["reference"], geometry, cast_labels)
        if cast_labels is not None
        else None
    )
    line = seafloor_line(seafloor, geometry) if seafloor is not None else None
    ylim_bottom = None
    if line is not None and len(line[1]):
        ylim_bottom = depth_limit(
            [values[lane] for lane in ("test", "reference", "difference")], line[1]
        )
    return marks, line, ylim_bottom


def _fill_between_casts(values, overlay, geometry, line=None):
    """Return ``(values, overlay)`` resampled across the gaps between a row's casts.

    Every lane of ``values`` and of ``overlay`` (``None`` or a ``{"test", "reference"}``
    pair) goes through :func:`ocean_metrics.plot.section.fill_between_casts`, so the fill
    and its contour lines stay on one mesh and a deep cast between two shallow ones is
    coloured out to halfway across the gaps either side of it. Called after
    :func:`_section_overlays` and :func:`_section_cast_geometry`, both of which want the
    original one-column-per-cast mesh (the overlay is checked against it, and the cast
    marks sit on its columns); the colour limits are then taken from the resampled
    values, which never leave the original range. ``line`` is the row's seafloor
    (:func:`ocean_metrics.plot.section.seafloor_line`), or ``None``: the fill between
    casts stops at it, rather than painting over a sill.
    """
    from ocean_metrics.plot.section import fill_between_casts

    values = {
        lane: fill_between_casts(da, geometry, seafloor=line)
        for lane, da in values.items()
    }
    if overlay is not None:
        overlay = {
            lane: fill_between_casts(da, geometry, seafloor=line)
            for lane, da in overlay.items()
        }
    return values, overlay


def _cast_label_overhead(overhead, marks, cast_kwargs=None):
    """Return ``overhead`` plus the height of the cast names along the panels' tops."""
    em, fixed = overhead
    return (em + _cast_label_height_em(marks, cast_kwargs), fixed)


def _prepare_overlay(raw, values, section_x="auto"):
    """Put one item's raw overlay on the mesh of its panel(s), or ``None`` without one.

    A section item's overlay is one DataArray over its one panel. A ``section_row``
    item's is a ``{"test", "reference"}`` pair, each lane over its own panel -- the
    difference panel never gets lines -- so the result is a dict of the same two lanes.
    :func:`ocean_metrics.plot.section.prepare_overlay` raises, naming the axis, if a
    mesh differs; nothing is regridded.
    """
    from ocean_metrics.plot.section import prepare_overlay

    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return {
            lane: prepare_overlay(raw[lane], values[lane], section_x)
            for lane in ("test", "reference")
        }
    return prepare_overlay(raw, values, section_x)


def _pooled_levels(arrays, spec) -> tuple[float, ...]:
    """Return the one set of contour levels a figure draws, pooled over ``arrays``.

    ``spec=None`` means ``True`` (about six round levels); no arrays at all means no
    lines. Shared by sections and maps (:func:`_section_overlays`,
    :func:`_map_overlays`), so the levels rule is one function.
    """
    from ocean_metrics.plot.section import contour_levels

    if not arrays:
        return ()
    return contour_levels(True if spec is None else spec, arrays)


def _section_overlays(
    raws, panels, spec, section_x="auto"
) -> tuple[list[Any], tuple[float, ...]]:
    """Prepare every panel's overlay, and pick the one set of levels the figure draws.

    ``raws`` and ``panels`` are the figure's items' raw overlays (``None`` where an item
    has none) and prepared values, in the same order. The levels are decided once, over
    every overlay array of every item and lane pooled
    (:func:`ocean_metrics.plot.section.contour_levels`, whose own spec checks apply), so a
    row of panels, or a stack of rows, shows the same isotherms in each. ``spec=None``
    means ``True``: about six round levels. Everything is prepared before anything is
    drawn, so a mismatched mesh fails before a figure exists.
    """
    overlays = [
        _prepare_overlay(raw, v, section_x) for raw, v in zip(raws, panels, strict=True)
    ]
    arrays = [
        array
        for overlay in overlays
        if overlay is not None
        for array in (overlay.values() if isinstance(overlay, dict) else (overlay,))
    ]
    return overlays, _pooled_levels(arrays, spec)


def _draw_overlay(
    ax,
    overlay,
    geometry,
    levels: Sequence[float],
    contour_kwargs: Mapping[str, Any] | None,
    *,
    fontsize: float,
) -> None:
    """Draw ``overlay``'s contour lines at ``levels`` over one section panel.

    ``overlay`` is :func:`ocean_metrics.plot.section.prepare_overlay`'s return -- the line
    variable on the panel's own mesh, so lines and fill agree to the last bit -- and
    ``levels`` the figure's one set, so every panel draws the same isotherms. The
    lines are black and thin (:data:`~ocean_metrics.plot.section.CONTOUR_COLOR`,
    :data:`~ocean_metrics.plot.section.CONTOUR_WIDTH`) and solid at every level, where
    matplotlib dashes the negative ones of a single-coloured set: the interactive lines
    do not, and a -1 degC isotherm is not a different kind of line from a 5 degC one.

    ``contour_kwargs`` restyles them -- ``colors`` (or a ``cmap``, which then replaces
    the default colour), ``linewidths``, ``linestyles``, or any other ``ax.contour``
    keyword -- apart from ``fmt`` (the labels' number format, ``"%g"`` by default) and
    ``labels`` (``False`` for no labels), which style the labels instead. Which levels
    are drawn is ``contour_levels=``'s business, not a key of this dict (a ``levels``
    key is refused up front, by :func:`_check_section_contours`).

    A panel with nothing to draw -- all missing, flat, or no line crossing it -- draws
    nothing and gets no labels. The labels are not placed here: ``ax.clabel`` fixes a
    label's spacing and tilt from the axes' size at the moment it runs, which is not the
    saved size until the layout has settled, so this only leaves what it needs on the
    axes for :func:`_label_overlays` to place once it has.
    """
    style, fmt, labelled = _overlay_style(contour_kwargs, _OVERLAY_ZORDER)

    z = np.ma.masked_invalid(np.asarray(overlay, dtype="float64"))
    finite = z.compressed()
    if finite.size == 0 or not finite.min() < finite.max():
        return
    lines = ax.contour(
        overlay[geometry.x_name],
        overlay[geometry.y_name],
        z,
        levels=list(levels),
        **style,
    )
    _stash_labels(ax, lines, fmt, labelled, fontsize)


def _overlay_style(
    contour_kwargs: Mapping[str, Any] | None, zorder: float
) -> tuple[dict[str, Any], str, bool]:
    """Split ``contour_kwargs`` into ``(ax.contour style, label format, labelled)``.

    The defaults every overlay shares -- thin black solid lines
    (:data:`~ocean_metrics.plot.section.CONTOUR_COLOR`,
    :data:`~ocean_metrics.plot.section.CONTOUR_WIDTH`) at ``zorder`` -- with the user's
    keywords laid over them; ``fmt`` and ``labels`` style the labels rather than the
    lines and so come out of the dict. Sections and maps differ only in ``zorder``.
    """
    from ocean_metrics.plot.section import CONTOUR_COLOR, CONTOUR_WIDTH

    style = dict(contour_kwargs or {})
    fmt = style.pop("fmt", "%g")
    labelled = style.pop("labels", True)
    if "cmap" not in style:  # lines coloured by level, not also by a fixed colour
        style.setdefault("colors", CONTOUR_COLOR)
    style.setdefault("linewidths", CONTOUR_WIDTH)
    style.setdefault("linestyles", "solid")
    style.setdefault("zorder", zorder)
    return style, fmt, labelled


def _stash_labels(ax, lines, fmt: str, labelled: bool, fontsize: float) -> None:
    """Leave ``lines`` on ``ax`` for :func:`_label_overlays`, if any were drawn.

    ``ax.clabel`` has to wait for the final layout (see :func:`_label_overlays`), so
    all a drawing step does is record what to label, how, and at what size. An axes
    holds one set, so a panel that draws several would label only the last.
    """
    if labelled and any(len(segments) for segments in lines.allsegs):
        ax._om_overlay = (lines, fmt, fontsize)


def _label_overlays(fig) -> None:
    """Label the overlay lines of every section panel, now that the layout is final.

    ``ax.clabel`` decides where a label goes, how far to break the line around it and
    how to tilt it from the axes' size at the moment it is called, and a figure under
    ``constrained_layout`` is not its final size until it has been drawn: the colour
    bars, the axis labels and the titles all move the panels. Labelled any earlier, a
    line breaks around a gap sized for a different panel and a label is tilted for a
    different slope; labelled here, they fit the figure that is saved. The last step of
    every section family before it saves.
    """
    from ocean_metrics.plot.section import contour_label

    pending = [
        (ax, ax._om_overlay)
        for ax in fig.axes
        if getattr(ax, "_om_overlay", None) is not None
    ]
    if not pending:
        return
    fig.draw_without_rendering()
    for ax, (lines, fmt, fontsize) in pending:
        ax.clabel(
            lines,
            fmt=lambda level, fmt=fmt: contour_label(level, fmt),
            fontsize=fontsize,
            inline=True,
        )
        ax._om_overlay = None


#: Where the seafloor and the cast lines sit. The data fill is at matplotlib's default
#: of 1, so the rock shading goes *under* it (a cell with no value is transparent, so
#: the rock shows through below the data -- and an observation deeper than the model's
#: smoothed bottom stays visible on top of it), and the outline and the cast lines go
#: over it but under the contour overlay's lines (:data:`_OVERLAY_ZORDER`).
_SEAFLOOR_FILL_ZORDER = 0.5
_SEAFLOOR_LINE_ZORDER = 1.5
_CAST_ZORDER = 1.6

#: How tall (in ems of the tick label size) the cast names are, plus the tick and gap
#: under them, for horizontal names. A rotated name is taller by about its length.
CAST_LABEL_OVERHEAD_EM = 1.3

#: The cast names' size against the ordinary tick labels' -- there can be a dozen of
#: them across one panel, so a touch smaller.
_CAST_LABEL_SIZE = 0.85


def _cast_label_height_em(marks, cast_kwargs: Mapping[str, Any] | None) -> float:
    """Return how tall the cast names are along a panel's top, in tick-label ems.

    A horizontal name is one line (:data:`CAST_LABEL_OVERHEAD_EM`, which also covers the
    tick and its gap); a turned one is as tall as its longest name is long, roughly,
    projected onto the vertical. Not exact -- font widths vary -- but enough to keep a
    panel's title clear of the names, which matplotlib does not do for a secondary axis.
    """
    if not marks or (cast_kwargs or {}).get("labels") is False:
        return 0.0
    angle = np.deg2rad((cast_kwargs or {}).get("rotation", 0))
    longest = max(len(m.label) for m in marks)
    return 0.3 + abs(np.cos(angle)) + 0.55 * longest * abs(np.sin(angle))


def _draw_seafloor(
    ax,
    seafloor: tuple[np.ndarray, np.ndarray],
    ylim_bottom: float | None,
    seafloor_kwargs: Mapping[str, Any] | None,
) -> None:
    """Shade the rock under a section panel and draw its top as a line.

    ``seafloor`` is ``(x, depth)`` (:func:`ocean_metrics.plot.section.seafloor_line`),
    depth in metres positive-down; the shading runs from that line down to
    ``ylim_bottom`` (the deepest point of the seafloor if not given).

    ``seafloor_kwargs`` restyles it. ``edgecolor`` and ``linewidth`` style the outline
    (``"k"`` and 0.8 by default; ``edgecolor="none"`` draws no outline), and every other
    key goes to the shading's ``ax.fill_between`` -- ``color`` (a mid grey,
    :data:`~ocean_metrics.plot.section.SEAFLOOR_COLOR`, by default), ``alpha``, ``hatch``,
    and so on.
    """
    from ocean_metrics.plot.section import SEAFLOOR_COLOR

    x, depth = seafloor
    if not len(x):
        return
    style = dict(seafloor_kwargs or {})
    edgecolor = style.pop("edgecolor", "k")
    linewidth = style.pop("linewidth", 0.8)
    style.setdefault("color", SEAFLOOR_COLOR)
    style.setdefault("linewidth", 0)
    style.setdefault("zorder", _SEAFLOOR_FILL_ZORDER)
    floor = float(np.max(depth)) if ylim_bottom is None else ylim_bottom
    ax.fill_between(x, depth, floor, **style)
    if edgecolor is not None and edgecolor != "none" and linewidth:
        ax.plot(
            x,
            depth,
            color=edgecolor,
            linewidth=linewidth,
            zorder=_SEAFLOOR_LINE_ZORDER,
        )


def _draw_casts(
    ax,
    casts: Sequence[Any],
    cast_kwargs: Mapping[str, Any] | None,
    *,
    fontsize: float,
) -> None:
    """Mark each cast of a cast-built section: a dashed line down it, its name on top.

    ``casts`` is :func:`ocean_metrics.plot.section.cast_marks`'s list. The line runs from
    the surface to the cast's deepest value (a cast with none draws no line, but is
    still named), so the casts' real reach shows against a seafloor that is
    interpolated between them. The names sit on a secondary axis along the top edge --
    ticks at the casts' own x, which the shared mesh already places -- at the tick
    label size, a touch smaller, since there can be a dozen across one panel.

    The lines are a thin, light grey (:data:`~ocean_metrics.plot.section.CAST_COLOR`,
    :data:`~ocean_metrics.plot.section.CAST_WIDTH`) so they sit back from the contours.

    ``cast_kwargs`` restyles the lines (``colors``, ``linestyles``, ``linewidths``, any
    other ``ax.vlines`` keyword) apart from two keys that style the names instead:
    ``labels=False`` leaves them off, and ``rotation`` turns them (degrees; 0 by
    default).
    """
    from ocean_metrics.plot.section import CAST_COLOR, CAST_WIDTH

    style = dict(cast_kwargs or {})
    labelled = style.pop("labels", True)
    rotation = style.pop("rotation", 0)
    style.setdefault("colors", CAST_COLOR)
    style.setdefault("linestyles", "--")
    style.setdefault("linewidths", CAST_WIDTH)
    style.setdefault("zorder", _CAST_ZORDER)
    reached = [m for m in casts if np.isfinite(m.x) and np.isfinite(m.bottom)]
    if reached:
        ax.vlines([m.x for m in reached], 0.0, [m.bottom for m in reached], **style)
    placed = [m for m in casts if np.isfinite(m.x)]
    if labelled and placed:
        top = ax.secondary_xaxis("top")
        top.set_xticks([m.x for m in placed], labels=[m.label for m in placed])
        top.tick_params(
            axis="x",
            labelsize=_CAST_LABEL_SIZE * fontsize,
            length=2,
            pad=1.5,
            labelrotation=rotation,
        )
        # the panel's own frame is already drawn; a second line on top would double it
        top.spines["top"].set_visible(False)


def _degree_x_ticks(ax, geometry) -> None:
    """Spell a section's longitude/latitude ticks the way a map's gridlines are.

    A path drawn against its own longitude runs 170 to 190 across the antimeridian and a
    0-360 model's runs 237, so the bare numbers read as neither convention; the ticks
    become ``170°E``/``170°W`` and ``40°N``/``20°S`` (cartopy's own spelling,
    :mod:`ocean_metrics.plot._geo_labels`), and the axis title drops the hemisphere it
    used to carry.
    Any other x axis (kilometres along a path) is left alone.
    """
    from matplotlib.ticker import FuncFormatter

    from ocean_metrics.plot._geo_labels import format_lat, format_lon

    spell = {"lon": format_lon, "lat": format_lat}.get(geometry.x_axis)
    if spell is not None:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: spell(value)))
        # a handful of whole-degree ticks for the panel's width, not matplotlib's
        # default, which on a path across the dateline (113°E to 78°W) packs in five
        # labels that touch
        ax.xaxis.set_major_locator(_degree_locator())


def _degree_locator():
    """Return a locator for whole-degree ticks, as many as the axes' width can label.

    The width is read each time ticks are asked for, not when the locator is made: a
    panel's final size is only known once the layout has run, and a figure that is
    resized or re-laid-out must re-decide. (Built here rather than at module level
    because matplotlib is imported lazily in this module.)
    """
    from matplotlib.ticker import MaxNLocator

    from ocean_metrics.plot._geo_labels import tick_count

    class DegreeLocator(MaxNLocator):
        def __init__(self):
            super().__init__(nbins=6, steps=[1, 2, 5, 10])

        def tick_values(self, vmin, vmax):
            axes = getattr(self.axis, "axes", None)
            if axes is not None:
                width = axes.get_window_extent().width / axes.get_figure().dpi
                self.set_params(nbins=tick_count(width))
            return super().tick_values(vmin, vmax)

    return DegreeLocator()


def boundary_corners(values, x_name: str) -> list[float]:
    """Kilometres along a section at which it turns a domain-boundary corner.

    Read from the ``boundary_corner_km`` attribute of the section's x coordinate
    ``x_name`` (or of the field itself), which a transect that follows the boundary
    strip carries. Only an x axis in kilometres has them: a section drawn against
    longitude or latitude has no kilometre to place them at. Only corners inside the
    drawn extent count. Empty when there are none. Shared with the interactive renderer
    so both draw the same lines.
    """
    coord = values[x_name]
    raw = coord.attrs.get("boundary_corner_km")
    if raw is None:
        raw = values.attrs.get("boundary_corner_km")
    if raw is None or str(coord.attrs.get("units", "km")) != "km":
        return []
    x = np.asarray(coord, dtype="float64")
    if not np.isfinite(x).any():
        return []
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    return [km for km in (float(k) for k in np.atleast_1d(raw)) if lo <= km <= hi]


def _draw_section(
    ax,
    values,
    geometry,
    *,
    cmap,
    norm,
    mark: str,
    scale: dict[str, float],
    ylabel: bool = True,
    fill_levels: Any = None,
    overlay=None,
    levels: Sequence[float] = (),
    contour_kwargs: Mapping[str, Any] | None = None,
    seafloor: tuple[np.ndarray, np.ndarray] | None = None,
    casts: Sequence[Any] | None = None,
    ylim_bottom: float | None = None,
    seafloor_kwargs: Mapping[str, Any] | None = None,
    cast_kwargs: Mapping[str, Any] | None = None,
):
    """Draw one vertical-section panel into ``ax`` and return its mappable.

    The one place a section panel's conventions live, shared by :func:`section` (one
    panel), :func:`cross` and :func:`section_grid` (several, one per axes) so they
    cannot drift: the below-bathymetry/off-domain grey a map's land does the job of
    (``set_facecolor`` -- a cell with no data is genuinely absent, not zero),
    positive-down depth with the y-axis inverted so 0 m sits at the top, and the
    axis labels taken from *this panel's own* ``geometry`` (``x_label``/``y_label``)
    rather than a figure-wide constant -- panels of one figure can differ in what
    runs along x (kilometres along a transect, degrees along a meridional slab), so
    nothing here shares an x axis or assumes the next panel's label matches.
    ``ylabel=False`` leaves the depth label off, for a panel whose neighbour
    already carries it.

    ``mark="contourf"`` cuts the fill into ``fill_levels`` bands (``None``: about
    :data:`~ocean_metrics.plot.section.DEFAULT_FILL_BANDS` round ones; an int: about that
    many; a list: exactly those edges) -- every colour-bar tick sits on a band edge.
    ``overlay`` -- :func:`ocean_metrics.plot.section.prepare_overlay`'s return, or
    ``None`` -- is drawn over the fill as contour lines at ``levels``, styled by
    ``contour_kwargs`` (see :func:`_draw_overlay`); the returned mappable is always the
    fill's, whatever is drawn over it. Its labels wait for :func:`_label_overlays`.

    ``seafloor`` -- :func:`ocean_metrics.plot.section.seafloor_line`'s ``(x, depth)``, or
    ``None`` -- shades the rock under the section and outlines it (see
    :func:`_draw_seafloor`); ``ylim_bottom`` is how deep the y axis then reaches
    (:func:`ocean_metrics.plot.section.depth_limit`, so a cast deeper than the model's
    smoothed bottom is not cut off). ``casts`` -- :func:`ocean_metrics.plot.section
    .cast_marks`'s list, or ``None`` -- draws a dashed line down each cast to its
    deepest value and names it along the top edge (see :func:`_draw_casts`). With none
    of the four given the panel is drawn exactly as it always was. A panel with a
    seafloor has its no-data cells white (:data:`~ocean_metrics.plot.section.WATER_COLOR`,
    open water the casts did not reach) rather than the ``0.85`` grey, which would read
    as a second kind of rock next to the shaded seafloor.

    A section whose along coordinate carries ``boundary_corner_km`` (a transect that
    follows a domain boundary: the kilometres at which it turns a corner) gets a thin
    dotted vertical line at each -- see :func:`boundary_corners`.
    """
    from ocean_metrics.plot.section import WATER_COLOR

    ax.set_facecolor("0.85" if seafloor is None else WATER_COLOR)
    draw = ax.contourf if mark == "contourf" else ax.pcolormesh
    kw = _contour_kw(norm, fill_levels) if mark == "contourf" else {}
    im = draw(
        values[geometry.x_name],
        values[geometry.y_name],
        values,
        cmap=cmap,
        norm=norm,
        **kw,
    )
    if ylim_bottom is None:
        # inverted before the lines go on, and only once: invert_yaxis flips whatever
        # the axis is now, so a second call would put the seafloor back at the top
        ax.invert_yaxis()
    # the data's own extent, less any all-land ends (see section.trimmed_x_range)
    xlim = geometry.x_trim or ax.get_xlim()
    if seafloor is not None:
        _draw_seafloor(ax, seafloor, ylim_bottom, seafloor_kwargs)
    if ylim_bottom is not None:
        # (bottom, 0) is already the inverted axis -- 0 m at the top -- so this stands
        # in for invert_yaxis() rather than following it, which would flip it back
        ax.set_ylim(ylim_bottom, 0.0)
    if casts:
        _draw_casts(ax, casts, cast_kwargs, fontsize=scale["tick_label"])
    ax.set_xlim(xlim)  # the seafloor may run past the data; the data sets the extent
    for km in boundary_corners(values, geometry.x_name):
        ax.axvline(km, color="0.25", lw=0.6, ls=":", zorder=3, gid="boundary_corner")
    if overlay is not None and len(levels):
        _draw_overlay(
            ax,
            overlay,
            geometry,
            levels,
            contour_kwargs,
            fontsize=scale["contour_label"],
        )
    ax.set_xlabel(geometry.x_label, fontsize=scale["axes_label"])
    _degree_x_ticks(ax, geometry)
    if ylabel:
        ax.set_ylabel(geometry.y_label, fontsize=scale["axes_label"])
    ax.tick_params(axis="both", labelsize=scale["tick_label"])
    return im


def section(
    field,
    *,
    title: str | None = None,
    units: str | None = None,
    standard_name: str | None = None,
    depth: str | None = None,
    label: str | None = None,
    contour: Any = None,
    mark: str = "pcolormesh",
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    suptitle_kwargs: dict[str, Any] | None = None,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    fill_levels: int | Sequence[float] | None = None,
    contour_levels: bool | int | Sequence[float] | None = None,
    contour_kwargs: dict[str, Any] | None = None,
    section_x: str = "auto",
):
    """Draw one vertical section: depth against along-path distance.

    The model-only counterpart of :func:`field_facet`'s single-map case, minus the
    map itself: a section has no cartopy projection, since its two axes are depth
    and along-path distance rather than longitude and latitude. See
    :func:`ocean_metrics.plot.section.prepare_section` for the axis conventions this
    draws against -- positive-down depth with the y-axis inverted, so 0 m sits at
    the top and the deepest cell at the bottom; the along-path axis in kilometres,
    or in degrees of longitude/latitude when the path runs mostly east-west or
    north-south (``section_x``, below).

    ``mark="pcolormesh"`` (default) or ``"contourf"``, the same two this package's
    map families accept. Cells below the modelled seafloor -- or wherever the path
    has left the source's domain -- carry no data, and draw as the same grey a
    map's land does (``ax.set_facecolor``), so the seafloor's shape is visible
    without singling those cells out.

    There is no ``domain``, ``gridline_kwargs`` or ``tick_label_kwargs``: a section
    has no map to outline or gridline, and its plain Cartesian ticks need no
    gridliner styling to carry. Everything else -- sizing, ``font_scale``,
    ``colorbar_kwargs``/``suptitle_kwargs`` -- means what it does in
    :func:`field_row`.

    ``rasterize``/``hover`` are accepted only so ``renderer="both"`` can pass one
    option set to each renderer (see :func:`_warn_if_interactive_only`) — a
    section's mesh is small enough that neither changes anything here.

    ``robust`` means what it does in :func:`_limits`: the colour scale spans the
    full range of the section by default, or its 10th–90th percentile with
    ``robust=True``. ``vmin``/``vmax`` pin an exact colour range instead, overriding
    ``robust`` and a variable's own declared display range wherever either end is
    given.

    ``fill_levels`` sets the bands of a ``mark="contourf"`` fill: ``None`` (the
    default) about :data:`~ocean_metrics.plot.section.DEFAULT_FILL_BANDS` round bands, an
    int about that many, a list exactly those edges -- every colour-bar tick sits on a
    band edge. It is refused with ``mark="pcolormesh"``, which draws cells.

    ``section_x`` says what runs along the x axis: ``"auto"`` (the default) labels a
    path by longitude when it runs mostly east-west (an equatorial line), by latitude
    when mostly north-south, and by distance along the path in km otherwise; a
    ``"lon"`` / ``"lat"`` / ``"distance"`` forces that one (``"lon"``/``"lat"`` raise
    if the path doubles back in it). See :func:`ocean_metrics.plot.section
    .prepare_section`.

    ``contour`` is the raw section of a second variable to draw as black, labelled
    lines over the fill (``contours=`` on ``Field.plot()`` hands it over; see
    :mod:`ocean_metrics._overlay`). It has to sit on the fill's own mesh
    (:func:`ocean_metrics.plot.section.prepare_overlay` refuses one that does not, naming
    the axis). ``contour_levels`` picks the lines -- ``None`` or ``True`` about six
    round values, an int about that many, a list exactly those, ``False`` none;
    ``contour_kwargs`` styles them (``colors``, ``linewidths``, ``linestyles``, any
    other ``ax.contour`` keyword; ``fmt`` for the labels' number format, ``"%g"`` by
    default; ``labels=False`` for none). Either is refused without a ``contour``.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.section import prepare_section
    from ocean_metrics.plot.typography import SECTION_ASPECT

    _check_section_contours(
        contour is not None,
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )
    _warn_if_interactive_only(rasterize, hover)
    values, geometry = prepare_section(field, section_x)
    (overlay,), levels = _section_overlays(
        [contour], [values], contour_levels, section_x
    )
    if title is None:
        title = suptitle_text(standard_name, (depth, geometry.path_note), label=label)

    canvas = resolve_canvas(size, zoom)
    horizontal = colorbar_is_horizontal(
        SECTION_ASPECT,
        default_horizontal=True,  # one panel: a bar below leaves it the full width
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    figsize = figsize or auto_figsize(
        SECTION_ASPECT,
        nrows=1,
        ncols=1,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
        overhead=ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal else ROW_OVERHEAD,
    )
    scale = type_scale(
        figsize, ncols=1, nrows=1, font_scale=font_scale, figure_ncols=REFERENCE_GRID[0]
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    suptitle_kwargs = _merged(defaults["suptitle_kwargs"], suptitle_kwargs)

    statistic = statistic_of(field)
    cmap, _ = cmaps_for(standard_name, statistic=statistic)
    lo, hi = _limits(
        values,
        log=is_log(standard_name, statistic),
        robust=robust,
        vmin=vmin,
        vmax=vmax,
    )
    norm = _with_range(
        norm_for(
            standard_name, lo, hi, user_vmin=vmin, user_vmax=vmax, statistic=statistic
        ),
        values,
    )

    fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
    im = _draw_section(
        ax,
        values,
        geometry,
        cmap=cmap,
        norm=norm,
        mark=mark,
        scale=scale,
        fill_levels=fill_levels,
        overlay=overlay,
        levels=levels,
        contour_kwargs=contour_kwargs,
    )

    lab = units_text(units, statistic)
    _draw_colorbar(
        fig,
        im,
        ax,
        lab,
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )

    if title:
        sup = fig.suptitle(title, **suptitle_kwargs)
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    _label_overlays(fig)
    _warn_if_cramped(fig, canvas=canvas, nrows=1, panels=[ax])
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def section_grid_layout(
    items: list[dict[str, Any]],
    geometries: list[Any],
    *,
    rows: str | None = None,
    cols: str | None = None,
    ncols: int | None = None,
    nrows: int | None = None,
    titles: Sequence[str | None] | None = None,
):
    """Arrange several sections into a grid; return how, and what each panel is called.

    Everything about a stacked ``section`` that is *not* drawing, shared by
    :func:`section_grid` and the interactive ``_section_grid`` so the two cannot
    disagree about the grid's shape or titles. ``geometries`` is one
    :class:`~ocean_metrics.plot.section.SectionGeometry` per item (``items`` order).

    Returns ``(grid_nrows, grid_ncols, cell_items, drawn, panel_titles, suptitle)``:
    ``cell_items`` is one item per grid cell, row-major, ``None`` at a blank;
    ``drawn`` the ``(grid index, item)`` pairs actually drawn; ``panel_titles`` one
    resolved title per cell (blanks ``""``); ``suptitle`` the shared identity.

    The shape follows the other one-item-per-panel grids (:func:`time_depth_grid`,
    :func:`field_map_grid`): a single column by default, ``ncols=``/``nrows=`` to
    wrap, or ``rows=``/``cols=`` on ``variable``/``source`` to facet (naming one
    implies the other; combining either with ``ncols=``/``nrows=`` is refused).
    Titles are the same shared-identity split those grids use
    (:func:`~ocean_metrics.plot._facets.facet_grid_titles`) over each panel's variable,
    its ``label`` and its ``path_note`` (joined ``label — path_note``, the form
    :func:`cross` titles with, since the path is what a section's panels differ in
    even when their label does not), plus the depth when every item shares one:
    whatever every panel shares is lifted to the suptitle, whatever varies stays on
    the panel.
    """
    from ocean_metrics.plot._facets import (
        facet_grid_titles,
        one_item_cells,
        resolve_facets,
    )
    from ocean_metrics.plot.series import grid_shape

    faceted = rows is not None or cols is not None
    if faceted and (ncols is not None or nrows is not None):
        raise ValueError(
            f"rows={rows!r}/cols={cols!r} already fix this grid's shape -- "
            "ncols=/nrows= (for wrapping the unfaceted stacked column) do not "
            "also apply. Drop ncols=/nrows=."
        )
    geometry_of = {id(item): g for item, g in zip(items, geometries, strict=True)}

    n = len(items)
    if faceted:
        cells, row_values, col_values, _, _ = resolve_facets(
            items, rows, cols, family="a set of sections"
        )
        cell_items: list[dict[str, Any] | None] = one_item_cells(
            cells, row_values, col_values, family="a set of sections"
        )
        grid_nrows, grid_ncols = len(row_values), len(col_values)
    else:
        grid_nrows, grid_ncols = grid_shape(
            n, as_columns=False, ncols=ncols, nrows=nrows
        )
        cell_items = list(items)
        cell_items += [None] * (grid_nrows * grid_ncols - len(cell_items))
    drawn = [(i, item) for i, item in enumerate(cell_items) if item is not None]

    depths = {item.get("depth") for item in items}
    shared_depth = next(iter(depths)) if len(depths) == 1 else None
    components: list[tuple[str | None, ...] | None] = [None] * len(cell_items)
    for i, item in drawn:
        label = item.get("label") or ""
        note = geometry_of[id(item)].path_note
        components[i] = (
            field_title(item.get("standard_name")),
            shared_depth,
            f"{label} — {note}" if label and note else label or note,
        )
    if faceted:
        suptitle, cell_titles = facet_grid_titles(components, grid_nrows, grid_ncols)
    else:
        # a flat list of panels: lay the drawn components out as one column, so a
        # part that varies stays on every panel (nothing is "constant down a column"
        # of a wrapped grid) -- the flat rule time_depth_grid_titles applies
        suptitle, flat_titles = facet_grid_titles(
            [components[i] for i, _ in drawn], len(drawn), 1
        )
        cell_titles = [""] * len(cell_items)
        for (i, _), t in zip(drawn, flat_titles, strict=True):
            cell_titles[i] = t
    if faceted:
        panel_titles = _titles.resolve_titles(cell_titles, titles)
    else:
        resolved = _titles.resolve_titles([cell_titles[i] for i, _ in drawn], titles)
        panel_titles = [""] * len(cell_items)
        for (i, _), t in zip(drawn, resolved, strict=True):
            panel_titles[i] = t
    return grid_nrows, grid_ncols, cell_items, drawn, panel_titles, suptitle


def section_limit_groups(drawn_items: list[dict[str, Any]], shared_limits):
    """Return the colour-scale groups of a stacked ``section`` (``None``: none shared).

    ``shared_limits=None`` (the default) is automatic: every panel on **one** scale
    and one colorbar when all items carry the same ``standard_name``, ``units`` and
    statistic -- the same variable cut through different places, which reads as
    directly comparable only on a common scale -- and each panel on its own scale
    otherwise (different variables, or the same one in different units, have nothing
    meaningful to share). ``True``/``False``/``"variable"``/``"source"`` are passed
    through to :func:`~ocean_metrics.plot._facets.resolve_limit_groups`, the vocabulary
    :func:`time_depth_grid` and :func:`field_map_grid` accept. Each returned group is
    a list of indices into ``drawn_items``.
    """
    from ocean_metrics.plot._facets import resolve_limit_groups

    if shared_limits is None:
        identities = {
            (item.get("standard_name"), item.get("units"), statistic_of(item))
            for item in drawn_items
        }
        shared_limits = len(identities) == 1
    return resolve_limit_groups(drawn_items, shared_limits)


def section_grid(
    items: list[dict[str, Any]],
    *,
    title: str | None = None,
    mark: str = "pcolormesh",
    rows: str | None = None,
    cols: str | None = None,
    ncols: int | None = None,
    nrows: int | None = None,
    shared_limits: bool | str | None = None,
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    fill_levels: int | Sequence[float] | None = None,
    contour_levels: bool | int | Sequence[float] | None = None,
    contour_kwargs: dict[str, Any] | None = None,
    section_x: str = "auto",
):
    """Stack several vertical sections -- one panel per item -- in a single figure.

    The ``section`` counterpart of :func:`time_depth_grid` and :func:`cross`: a
    :class:`~ocean_metrics.field.FieldSet` of several sections (the same variable
    through several transects, or several variables through one) draws as one figure
    instead of one each. Each item is :func:`section`'s own (``field``, ``units``,
    ``standard_name``, ``depth``, ``label``), and each panel draws exactly as
    :func:`section` draws its single one (:func:`_draw_section`) -- the same
    below-bathymetry grey and inverted positive-down depth axis -- titled by its
    ``label`` and its own ``path_note`` (see :func:`section_grid_layout`).

    **Panels do not share an x axis.** What runs along x is each panel's own --
    kilometres along a transect, degrees of latitude along a meridional slab -- so
    every panel takes its x label and extent from its own geometry, and none is
    linked to another. Depth is the common quantity: every panel reads positive-down
    with 0 m at the top.

    Panels stack in a single column by default; ``ncols=``/``nrows=`` wrap them into a
    rectangular grid and ``rows=``/``cols=`` facet on ``variable`` or ``source``
    (``label``), exactly as :func:`time_depth_grid` does -- see
    :func:`section_grid_layout` for the shared rules and how titles split between the
    suptitle and the panels. ``title`` overrides the suptitle (``""`` drops it).

    **Colour scale.** ``shared_limits=None`` (the default) puts every panel on one
    scale with a single colorbar when all items are the same variable in the same
    units, and gives each panel its own scale and colorbar otherwise -- see
    :func:`section_limit_groups`. ``True``/``False`` force either, and
    ``"variable"``/``"source"`` pool only the panels sharing that fact, the same
    vocabulary :func:`time_depth_grid` accepts. A single shared colorbar sits below
    the panels (``colorbar_kwargs={"orientation": ...}`` overrides), per-panel ones
    beside each. ``robust`` means what it does in :func:`_limits`; ``vmin``/``vmax``
    pin an exact range (applied to every panel/group alike), overriding ``robust`` and
    a variable's own declared display range wherever either end is given.

    There is no ``domain``, ``metrics``/``metrics_kwargs`` or ``labels``: a section
    panel has no map to outline and no reference to score against. Everything else --
    sizing (``size``/``zoom``/``figsize``), ``font_scale``, ``fit_text``,
    ``align_colorbars``, the ``*_kwargs`` dicts, ``mark`` -- means what it does in
    :func:`section`, ``section_x`` included (each panel picks its own x axis under
    ``"auto"``). ``rasterize``/``hover`` are accepted only so ``renderer="both"``
    can pass one option set to each renderer (see :func:`_warn_if_interactive_only`).

    ``titles=`` overrides each panel's own title by hand: one string per item in
    ``items`` order unfaceted, or -- faceted -- one per *grid cell*, row-major, blanks
    included. ``None`` at a position keeps that panel's own title; the wrong count
    raises a copy-pasteable ``ValueError`` listing the current titles.

    ``fill_levels`` sets the bands of a ``mark="contourf"`` fill on every panel -- see
    :func:`section`, whose ``contour_levels``/``contour_kwargs`` this also takes, for
    the lines an item's ``contour`` (the raw section of a second variable, the same
    shape as its ``field``) draws over its panel. The lines' levels are decided once
    for the whole figure, over every panel's overlay, so each panel shows the same
    ones.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.section import prepare_section
    from ocean_metrics.plot.typography import SECTION_ASPECT

    _warn_if_interactive_only(rasterize, hover)
    if not items:
        raise ValueError("section_grid needs at least one section, got none")
    _check_section_contours(
        any(item.get("contour") is not None for item in items),
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )

    prepared = [prepare_section(item["field"], section_x) for item in items]
    prepared_of = {id(item): p for item, p in zip(items, prepared, strict=True)}
    overlays, levels = _section_overlays(
        [item.get("contour") for item in items],
        [values for values, _ in prepared],
        contour_levels,
        section_x,
    )
    overlay_of = {id(item): o for item, o in zip(items, overlays, strict=True)}
    grid_nrows, grid_ncols, cell_items, drawn, panel_titles, auto_suptitle = (
        section_grid_layout(
            items,
            [g for _, g in prepared],
            rows=rows,
            cols=cols,
            ncols=ncols,
            nrows=nrows,
            titles=titles,
        )
    )
    if title is None:
        title = auto_suptitle

    drawn_items = [item for _, item in drawn]
    groups = section_limit_groups(drawn_items, shared_limits)
    one_bar = groups is not None and len(groups) == 1

    canvas = resolve_canvas(size, zoom)
    horizontal = colorbar_is_horizontal(
        SECTION_ASPECT,
        default_horizontal=one_bar,  # one shared bar: below, panels keep their width
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    figsize = figsize or auto_figsize(
        SECTION_ASPECT,
        nrows=grid_nrows,
        ncols=grid_ncols,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
        overhead=ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal else ROW_OVERHEAD,
    )
    scale = type_scale(
        figsize,
        ncols=grid_ncols,
        nrows=grid_nrows,
        font_scale=font_scale,
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    title_pinned = _pinned(title_kwargs, "title_kwargs")
    title_kwargs = _merged(defaults["title_kwargs"], title_kwargs)
    suptitle_kwargs = _merged(defaults["suptitle_kwargs"], suptitle_kwargs)

    def _scale_of(members: list[dict[str, Any]]):
        """``(cmap, norm)`` spanning ``members`` -- one item, or one shared group."""
        standard_name = members[0].get("standard_name")
        statistic = statistic_of(members[0])
        fields = [prepared_of[id(m)][0] for m in members]
        cmap, _ = cmaps_for(standard_name, statistic=statistic)
        lo, hi = _limits(
            *fields,
            log=is_log(standard_name, statistic),
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        norm = _with_range(
            norm_for(
                standard_name,
                lo,
                hi,
                user_vmin=vmin,
                user_vmax=vmax,
                statistic=statistic,
            ),
            *fields,
        )
        return cmap, norm

    scale_of_cell: dict[int, tuple[Any, Any]] = {}
    if groups is not None:
        for group in groups:
            members = [drawn[g] for g in group]
            cmap_norm = _scale_of([item for _, item in members])
            for i, _ in members:
                scale_of_cell[i] = cmap_norm
    else:
        for i, item in drawn:
            scale_of_cell[i] = _scale_of([item])

    fig, axes_grid = plt.subplots(
        grid_nrows,
        grid_ncols,
        figsize=figsize,
        constrained_layout=True,
        squeeze=False,
    )
    flat = list(axes_grid.ravel())
    ims: dict[int, Any] = {}
    for i, item in drawn:
        values, geometry = prepared_of[id(item)]
        cmap, norm = scale_of_cell[i]
        ims[i] = _draw_section(
            flat[i],
            values,
            geometry,
            cmap=cmap,
            norm=norm,
            mark=mark,
            scale=scale,
            fill_levels=fill_levels,
            overlay=overlay_of[id(item)],
            levels=levels,
            contour_kwargs=contour_kwargs,
        )
        t = flat[i].set_title(panel_titles[i], **title_kwargs)
        t._om_size_pinned = title_pinned
    for i, cell in enumerate(cell_items):
        if cell is None:
            flat[i].set_visible(False)

    if groups is None:
        bars = [([flat[i]], i) for i, _ in drawn]
    else:
        bars = [
            ([flat[drawn[g][0]] for g in group], drawn[group[-1]][0])
            for group in groups
        ]
    for bar_axes, last in bars:
        item = cell_items[last]
        _draw_colorbar(
            fig,
            ims[last],
            bar_axes if len(bar_axes) > 1 else bar_axes[0],
            units_text(item.get("units"), statistic_of(item)),
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )

    if title:
        sup = fig.suptitle(title, **suptitle_kwargs)
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    _label_overlays(fig)
    _warn_if_cramped(
        fig, canvas=canvas, nrows=grid_nrows, panels=[flat[i] for i, _ in drawn]
    )
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def cross(
    items: list[dict[str, Any]],
    *,
    orientation: str = "vertical",
    title: str | None = None,
    mark: str = "pcolormesh",
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    section_x: str = "auto",
):
    """Draw two vertical sections through one point, one along each grid direction.

    :func:`section`'s two-panel sibling -- ``om.field(..., select={"transect":
    {"cross": ...}}).plot()`` builds a :class:`~ocean_metrics.field.Cross` of two
    independent sections (one along each grid dimension through the shared
    point, see :mod:`ocean_metrics.transect`), and this draws them on one
    figure, sharing one colour scale (the same variable, so the two read as
    directly comparable) rather than a scale per panel. ``orientation``
    (``"vertical"``, the default) stacks the two panels down the page;
    ``"horizontal"`` lays them side by side instead.

    Each panel draws exactly as :func:`section` draws its own single panel --
    the same below-bathymetry grey, inverted positive-down depth axis,
    along-path distance axis -- but titled by its own item's ``label`` (which
    grid dimension it holds fixed) followed by its own ``path_note``
    (:attr:`ocean_metrics.plot.section.SectionGeometry.path_note`), since the two
    panels cut through different parts of the domain and so have different
    endpoints to name. ``title`` is the one suptitle both panels share, naming
    the variable and depth (identical on both, since a cross's two directions
    share one variable and one vertical request) -- there is no per-panel
    ``standard_name``/``units``/``depth`` argument the way :func:`section` has,
    since both of ``items`` already carry the same ones.

    There is no ``domain``, ``metrics``/``metrics_kwargs`` or ``labels``: a
    cross panel has no map to outline and no reference to score against, and
    each item's own ``label`` already says which panel is which (see above).
    Everything else -- sizing (``size``/``zoom``/``figsize``), ``font_scale``,
    ``fit_text``, ``align_colorbars``, the ``*_kwargs`` dicts,
    ``rasterize``/``hover`` (interactive-only, see
    :func:`_warn_if_interactive_only`), ``robust``/``vmin``/``vmax`` -- means exactly
    what it does in :func:`section`, applied to the one scale the two panels share.

    ``titles=`` overrides the two panel titles by hand, in ``items`` order --
    ``None`` at a position keeps that panel's own (``label`` + ``path_note``)
    title; the wrong count raises a copy-pasteable ``ValueError`` listing the
    current titles.

    ``section_x`` is :func:`section`'s, applied to each panel on its own: under
    ``"auto"`` a cross usually reads longitude on its east-west panel and latitude on
    its north-south one.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.section import prepare_section
    from ocean_metrics.plot.typography import SECTION_ASPECT

    if len(items) != 2:
        raise ValueError(
            f"cross needs exactly 2 items (one section per grid direction), "
            f"got {len(items)}."
        )
    if orientation not in ("vertical", "horizontal"):
        raise ValueError(
            f"orientation={orientation!r} -- expected 'vertical' (stacked, the "
            "default) or 'horizontal' (side by side)."
        )
    _warn_if_interactive_only(rasterize, hover)

    prepared = [prepare_section(item["field"], section_x) for item in items]
    standard_name = items[0].get("standard_name")
    units = items[0].get("units")
    depth = items[0].get("depth")
    if title is None:
        title = suptitle_text(standard_name, (depth,))

    nrows, ncols = (2, 1) if orientation == "vertical" else (1, 2)
    canvas = resolve_canvas(size, zoom)
    horizontal = colorbar_is_horizontal(
        SECTION_ASPECT,
        default_horizontal=(orientation == "vertical"),
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    figsize = figsize or auto_figsize(
        SECTION_ASPECT,
        nrows=nrows,
        ncols=ncols,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
        overhead=ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal else ROW_OVERHEAD,
    )
    scale = type_scale(
        figsize,
        ncols=ncols,
        nrows=nrows,
        font_scale=font_scale,
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    title_pinned = _pinned(title_kwargs, "title_kwargs")
    title_kwargs = _merged(defaults["title_kwargs"], title_kwargs)
    suptitle_kwargs = _merged(defaults["suptitle_kwargs"], suptitle_kwargs)

    statistic = statistic_of(items[0])
    cmap, _ = cmaps_for(standard_name, statistic=statistic)
    lo, hi = _limits(
        *(values for values, _ in prepared),
        log=is_log(standard_name, statistic),
        robust=robust,
        vmin=vmin,
        vmax=vmax,
    )
    norm = _with_range(
        norm_for(
            standard_name, lo, hi, user_vmin=vmin, user_vmax=vmax, statistic=statistic
        ),
        *(values for values, _ in prepared),
    )

    fig, axes_grid = plt.subplots(
        nrows, ncols, figsize=figsize, constrained_layout=True
    )
    axes = list(np.atleast_1d(axes_grid).ravel())
    auto_titles = []
    for item, (_, geometry) in zip(items, prepared, strict=True):
        label = item.get("label") or ""
        path_note = geometry.path_note
        auto_titles.append(f"{label} — {path_note}" if label else path_note)
    resolved_titles = _titles.resolve_titles(auto_titles, titles)

    ims = []
    for ax, (values, geometry), panel_title in zip(
        axes, prepared, resolved_titles, strict=True
    ):
        im = _draw_section(
            ax, values, geometry, cmap=cmap, norm=norm, mark=mark, scale=scale
        )
        t = ax.set_title(panel_title, **title_kwargs)
        t._om_size_pinned = title_pinned
        ims.append(im)

    lab = units_text(units, statistic)
    _draw_colorbar(
        fig,
        ims[-1],
        axes,
        lab,
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )

    if title:
        sup = fig.suptitle(title, **suptitle_kwargs)
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    _warn_if_cramped(fig, canvas=canvas, nrows=nrows, panels=axes)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _draw_time_depth(ax, values, geometry, *, cmap, norm, mark: str) -> Any:
    """Draw one ``time_depth`` panel's scatter/mesh into ``ax``, return its mappable.

    ``values``/``geometry`` are :func:`~ocean_metrics.plot.time_depth.prepare_time_depth`'s
    own return; the caller has already resolved ``mark`` (via
    :func:`~ocean_metrics.plot.time_depth.default_mark`) and ``cmap``/``norm`` (its own
    range, or one shared across a grid's panels -- see
    :func:`time_depth_grid`'s ``shared_limits``). Shared by :func:`time_depth` (one
    panel, its own figure) and :func:`time_depth_grid` (several, one per axes) so the
    two can never draw a cell differently.
    """
    import xarray as xr

    ax.set_facecolor("0.85")  # the section family's absent-cell grey, doing the
    # same job here: a mesh cell with no reading at all is genuinely absent data.
    x = values[geometry.x_name]
    y = values[geometry.y_name]
    if mark == "scatter":
        # x/y are always broadcast to the value grid's own shape already (see
        # prepare_time_depth), so this is one scatter call over finite cells,
        # no reshaping needed here.
        xb, yb, vb = xr.broadcast(x, y, values)
        finite = np.asarray(vb.notnull())
        im = ax.scatter(
            np.asarray(xb)[finite],
            np.asarray(yb)[finite],
            c=np.asarray(vb)[finite],
            cmap=cmap,
            norm=norm,
            s=26,
            edgecolor="white",
            linewidth=0.4,
        )
    else:
        im = ax.pcolormesh(x, y, values, cmap=cmap, norm=norm)
    ax.invert_yaxis()
    return im


def time_depth(
    field,
    *,
    title: str | None = None,
    units: str | None = None,
    standard_name: str | None = None,
    label: str | None = None,
    mark: str | None = None,
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    suptitle_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
):
    """Draw one ``time_depth`` panel: depth against time, at one place.

    The default figure for a bare :class:`~ocean_metrics.field.Field` whose select
    leaves both a time axis and a vertical axis standing at one point -- a
    ``timeSeriesProfile`` station's own shape, most often. See
    :func:`ocean_metrics.plot.time_depth.prepare_time_depth` for the axis
    conventions this draws against -- positive-down depth with the y-axis
    inverted, so 0 m sits at the top and the deepest reading at the bottom; time
    on x, labelled concisely without the 45-degree tilt -- or, for a time
    groupby's surviving axis (``month``, ``year``, ...; see
    :func:`ocean_metrics.operators.time_axis_dim`), its own integer values instead,
    ``month`` spelled ``Jan``..``Dec`` (see :func:`_x_axis`).

    ``mark`` defaults to :func:`ocean_metrics.plot.time_depth.default_mark`'s own
    call: ``"scatter"`` for a ragged repeat-visit record (most of a bottle
    station's (time, depth) rectangle is holes no cast actually sampled), or
    ``"pcolormesh"`` for a dense one (a mooring's fixed levels, a model column).
    Pass it explicitly to override either way. A scatter marker's colour reads
    the value at that (time, depth) cell; a mesh cell with no reading at all
    (below where a shorter cast reached, say) draws as the same grey a map draws
    for land (``ax.set_facecolor``).

    ``tick_label_kwargs`` styles the date ticks, unlike :func:`section` (whose
    plain Cartesian ticks have no gridliner styling to carry) -- a date axis's
    ticks are exactly the labels worth styling here. There is no ``domain``: a
    ``time_depth`` panel has no map to outline.

    ``rasterize``/``hover`` are accepted only so ``renderer="both"`` can pass one
    option set to each renderer (see :func:`_warn_if_interactive_only`) — a
    ``time_depth`` panel's own mesh or scatter is small enough that neither
    changes anything here.

    ``robust`` means what it does in :func:`_limits`: the colour scale spans the
    full range of the panel by default, or its 10th–90th percentile with
    ``robust=True``. ``vmin``/``vmax`` pin an exact colour range instead, overriding
    ``robust`` and a variable's own declared display range wherever either end is
    given.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.time_depth import default_mark, prepare_time_depth
    from ocean_metrics.plot.typography import SECTION_ASPECT

    _warn_if_interactive_only(rasterize, hover)
    values, geometry = prepare_time_depth(field)
    if mark is None:
        mark = default_mark(values)
    if title is None:
        title = suptitle_text(
            standard_name, (geometry.place_note, geometry.period_note), label=label
        )

    canvas = resolve_canvas(size, zoom)
    horizontal = colorbar_is_horizontal(
        SECTION_ASPECT,
        default_horizontal=True,  # one panel: a bar below leaves it the full width
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    figsize = figsize or auto_figsize(
        SECTION_ASPECT,
        nrows=1,
        ncols=1,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
        overhead=ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal else ROW_OVERHEAD,
    )
    scale = type_scale(
        figsize, ncols=1, nrows=1, font_scale=font_scale, figure_ncols=REFERENCE_GRID[0]
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    suptitle_kwargs = _merged(defaults["suptitle_kwargs"], suptitle_kwargs)

    statistic = statistic_of(field)
    cmap, _ = cmaps_for(standard_name, statistic=statistic)
    lo, hi = _limits(
        values,
        log=is_log(standard_name, statistic),
        robust=robust,
        vmin=vmin,
        vmax=vmax,
    )
    norm = _with_range(
        norm_for(
            standard_name, lo, hi, user_vmin=vmin, user_vmax=vmax, statistic=statistic
        ),
        values,
    )

    fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
    im = _draw_time_depth(ax, values, geometry, cmap=cmap, norm=norm, mark=mark)
    ax.set_xlabel(geometry.x_label, fontsize=scale["axes_label"])
    ax.set_ylabel(geometry.y_label, fontsize=scale["axes_label"])
    _x_axis(
        ax, scale, tick_label_kwargs, date=geometry.date_axis, ticks=geometry.x_ticks
    )

    lab = units_text(units, statistic)
    _draw_colorbar(
        fig,
        im,
        ax,
        lab,
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )

    if title:
        sup = fig.suptitle(title, **suptitle_kwargs)
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    _warn_if_cramped(fig, canvas=canvas, nrows=1, panels=[ax])
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def time_depth_grid(
    items: list[dict[str, Any]],
    *,
    title: str | None = None,
    mark: str | None = None,
    rows: str | None = None,
    cols: str | None = None,
    ncols: int | None = None,
    nrows: int | None = None,
    shared_limits: bool | str = False,
    sharex: bool | str | None = None,
    sharey: bool = False,
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
):
    """Stack several ``time_depth`` panels -- one per item -- in a single figure.

    The ``time_depth`` counterpart of :func:`series`/:func:`profile`: a
    :class:`~ocean_metrics.field.FieldSet` of several stations/moorings, each its own
    ``time_depth`` item (see :meth:`ocean_metrics.field.Field._time_depth_item`), drawn
    one panel per item rather than any overlay -- a mesh or scatter has no second
    channel (colour) free to carry a second source the way a line's colour does.

    Panels stack in a single column by default (``ncols=None``, ``nrows=None``, no
    ``rows=``/``cols=``), time on a shared x-axis, matching the layout
    :func:`~ocean_metrics.plot.series.grid_shape` gives every other line family for the
    same shape. ``ncols=``/``nrows=`` wrap the panels into a rectangular grid instead --
    shared with :func:`series`/:func:`profile` so the three families cannot pick
    different wraps.

    ``rows=``/``cols=`` facet on ``variable`` or ``source`` instead -- either alone (its
    complement is implied: every item here carries exactly these two identity facts, see
    :func:`~ocean_metrics.plot.matplotlib_renderer.field_map_grid`'s identical vocabulary
    and :mod:`ocean_metrics.plot._facets`), or both together naming the same two facts a
    second way. ``cols="variable"`` on a set of several stations x several variables
    (``ctdprofiles.sel(variable=[...]).plot(cols="variable")``) draws one column per
    variable, one row per station -- the arrangement the plain ``ncols=`` wrap above
    only reaches by accident of the set's own fan order, with no row/column headings
    and ``sharex`` always off. A (row, column) combination nothing matched (a variable
    missing at one station) draws as a hidden blank panel rather than shifting every
    later cell out of place; two members landing in the same cell (a duplicate variable
    at one station) is refused instead, there being no second channel to overlay them
    onto. Combining ``rows=``/``cols=`` with an explicit ``ncols=``/``nrows=`` is
    refused too -- the two facets already fix the grid's shape.

    Each panel gets its own colour scale and colorbar by default (different moorings,
    different depths, different ranges); ``shared_limits=True`` computes one shared
    ``vmin``/``vmax`` (and a single warning if the items' ``standard_name``s actually
    differ) across every panel instead -- :func:`field_grid`'s own convention, so the
    two grid families agree on what the option means. ``shared_limits="variable"``/
    ``"source"`` instead pools only the panels sharing that one fact onto one scale --
    with ``cols="variable"``, ``shared_limits="variable"`` gives each column (one
    variable, every station) its own shared scale, independent of the others, with no
    warning possible (a "variable" group can never mix variables) -- see
    :func:`~ocean_metrics.plot._facets.resolve_limit_groups`.

    ``title``/each panel's own title split the same way :func:`field_map_grid` does for
    several *variables* over one map: whichever of variable, ``label`` (a mooring's
    source name, or whatever :meth:`~ocean_metrics.field.Field._time_depth_item` gave it),
    place, and period every panel shares moves up into one suptitle; whichever of those
    varies stays on each panel's own title (see :func:`time_depth_grid_titles`). A set
    fanned over variables at one station (``om.field("ctd_station_HV1", ["temp",
    "salt"])``) titles each panel by its variable and names the shared station once up
    top; a set fanned over stations for one variable
    (``om.field(om.find(...), "temperature")``) keeps :func:`grid_suptitle`'s own
    behaviour, naming the shared variable once and titling each panel by its station.
    Faceted with ``rows=``/``cols=``, the same four parts classify the same way, but
    against the *whole grid* rather than a flat list: a part shared everywhere still
    lifts to one suptitle, a part constant down every column (or across every row)
    instead names only that column's (row's) own first drawn panel, and anything left
    stays on every drawn panel -- see
    :func:`~ocean_metrics.plot._facets.facet_grid_titles`, whose classification
    reproduces this function's own flat rule exactly whenever the facet grid happens
    to be a single row or column. ``titles=`` then takes one entry per *grid cell*,
    row-major, blanks included -- not one per item, since a blank has no item of its
    own to draw a title for.

    ``sharex=None`` (the default) links every panel's time axis when they draw the
    same way -- the default single stacked column, every panel a real date axis or
    every panel the same groupby kind (see :attr:`~ocean_metrics.plot.time_depth
    .TimeDepthGeometry.date_axis`), exactly :func:`series`' own ``sharex=True``
    default. Several moorings deployed one after another (disjoint windows, not one
    long overlapping record) read as slivers of blank axis either side of their own
    data under that default; pass ``sharex=False`` to autoscale each panel to its own
    window instead, with its own date ticks -- the same option :func:`series` exposes,
    given here rather than defaulted the other way, since sharing is meaningful far
    more often than not for this family's own stacked-column shape. Faceted into a
    genuine two-axis grid, the same auto default instead shares only within whichever
    axis holds one station's own several panels (``sharex="row"`` when ``source`` landed
    on rows -- the ``cols="variable"`` case, one station's several variables sharing one
    deployment window; ``sharex="col"`` when transposed) -- different stations, with
    potentially disjoint windows, are never auto-shared together.

    ``sharey=False`` (the default) leaves each panel's depth axis to its own
    instrument's range -- moorings at very different depths (22m vs 64m, say) each
    keep the range their own readings actually reach, rather than a shallow one
    inheriting a deep neighbour's mostly-empty axis. Pass ``sharey=True`` to line
    every panel up on one common depth range instead -- :func:`profile`'s own
    default direction, reversed here since this family's panels more often draw
    genuinely different instruments than :func:`profile`'s own casts at one place.

    ``rasterize``/``hover`` are accepted only so ``renderer="both"`` can pass one option
    set to each renderer (see :func:`_warn_if_interactive_only`) -- neither changes
    anything here.

    ``robust`` means what it does in :func:`_limits`: each panel's (or, with
    ``shared_limits=True``/``"variable"``/``"source"``, that group's shared) colour
    scale spans the full data range by default, or its 10th–90th percentile with
    ``robust=True``. ``vmin``/``vmax`` pin an exact colour range instead -- applied to
    every panel/group alike -- and override ``robust`` and a variable's own declared
    display range wherever either end is given.

    ``titles=`` overrides each panel's own title by hand: one string per item in
    ``items`` order (row-major, matching the panel grid) unfaceted, or -- faceted with
    ``rows=``/``cols=`` -- one per *grid cell*, row-major, blanks included (see above).
    ``None`` at a position keeps that panel's own title; the wrong count raises a
    copy-pasteable ``ValueError`` listing the current titles.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot._facets import (
        facet_grid_titles,
        one_item_cells,
        resolve_facets,
        resolve_limit_groups,
    )
    from ocean_metrics.plot.series import grid_shape, value_span
    from ocean_metrics.plot.time_depth import default_mark, prepare_time_depth
    from ocean_metrics.plot.typography import SECTION_ASPECT

    _warn_if_interactive_only(rasterize, hover)

    faceted = rows is not None or cols is not None
    if faceted and (ncols is not None or nrows is not None):
        raise ValueError(
            f"rows={rows!r}/cols={cols!r} already fix this grid's shape -- "
            "ncols=/nrows= (for wrapping the unfaceted stacked column) do not "
            "also apply. Drop ncols=/nrows=."
        )

    n = len(items)
    eff_rows: str | None = None
    if faceted:
        cells, row_values, col_values, eff_rows, _ = resolve_facets(
            items, rows, cols, family="a time_depth grid", axis_hint=True
        )
        cell_items: list[dict[str, Any] | None] = one_item_cells(
            cells, row_values, col_values, family="a time_depth grid"
        )
        grid_nrows, grid_ncols = len(row_values), len(col_values)
    else:
        grid_nrows, grid_ncols = grid_shape(
            n, as_columns=False, ncols=ncols, nrows=nrows
        )
        cell_items = list(items)
        cell_items += [None] * (grid_nrows * grid_ncols - len(cell_items))

    # (grid index, item) for every drawn cell, in row-major order -- a plain stacked
    # or wrapped grid never has an interior blank, only trailing padding, so this is
    # `list(enumerate(items))` there; a faceted grid's own blanks (see
    # ocean_metrics.plot._facets.one_item_cells) are simply absent from it.
    drawn = [(i, item) for i, item in enumerate(cell_items) if item is not None]
    prepared: dict[int, tuple[Any, Any]] = {
        i: prepare_time_depth(item["field"]) for i, item in drawn
    }
    marks: dict[int, str] = {
        i: mark or default_mark(values) for i, (values, _) in prepared.items()
    }

    if faceted:
        components: list[tuple[str | None, ...] | None] = [None] * len(cell_items)
        for i, item in drawn:
            _, geometry = prepared[i]
            components[i] = (
                field_title(item.get("standard_name")),
                item.get("label") or "",
                geometry.place_note,
                geometry.period_note,
            )
        auto_suptitle, cell_titles = facet_grid_titles(
            components, grid_nrows, grid_ncols
        )
        resolved_full = _titles.resolve_titles(cell_titles, titles)
    else:
        auto_suptitle, drawn_titles = time_depth_grid_titles(
            [item for _, item in drawn], [prepared[i][1] for i, _ in drawn]
        )
        resolved_drawn = _titles.resolve_titles(drawn_titles, titles)
        resolved_full = [""] * len(cell_items)
        for (i, _), t in zip(drawn, resolved_drawn, strict=True):
            resolved_full[i] = t
    if title is None:
        title = auto_suptitle

    canvas = resolve_canvas(size, zoom)
    horizontal = colorbar_is_horizontal(
        SECTION_ASPECT,
        default_horizontal=False,  # stacked panels: bars beside, height is scarce
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    figsize = figsize or auto_figsize(
        SECTION_ASPECT,
        nrows=grid_nrows,
        ncols=grid_ncols,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
        overhead=ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal else ROW_OVERHEAD,
    )
    scale = type_scale(
        figsize,
        ncols=grid_ncols,
        nrows=grid_nrows,
        font_scale=font_scale,
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    title_kwargs = _merged(defaults["title_kwargs"], title_kwargs)
    suptitle_kwargs = _merged(defaults["suptitle_kwargs"], suptitle_kwargs)

    date_axis_kinds = {prepared[i][1].date_axis for i, _ in drawn}
    if sharex is None:
        if grid_ncols == 1 or grid_nrows == 1:
            # A single stacked column or single row -- every panel a real date
            # axis or every panel the same groupby kind (see
            # TimeDepthGeometry.date_axis) -- shares exactly as the plain,
            # unfaceted grid always has.
            sharex = len(date_axis_kinds) == 1
        elif faceted:
            # A genuine two-axis facet grid: share only within whichever axis
            # holds one station's own several panels -- the axis a station's
            # variables (or, transposed, a variable's stations) actually
            # deploy along -- so different stations, with potentially
            # disjoint deployment windows, are never auto-shared together.
            sharex = (
                ("row" if eff_rows == "source" else "col")
                if len(date_axis_kinds) == 1
                else False
            )
        else:
            # An unfaceted numeric ncols=/nrows= wrap with more than one row
            # and column has no row/column identity to share along -- unchanged
            # from before rows=/cols= existed: never auto-shared.
            sharex = False
    fig, axes = plt.subplots(
        grid_nrows,
        grid_ncols,
        figsize=figsize,
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        layout="constrained",
    )
    flat = list(axes.ravel())

    limit_groups = resolve_limit_groups([item for _, item in drawn], shared_limits)
    panel_scale: dict[int, tuple[Any, Any]] = {}
    if limit_groups is not None:
        drawn_indices = [i for i, _ in drawn]
        for group in limit_groups:
            group_indices = [drawn_indices[g] for g in group]
            standard_name = cell_items[group_indices[0]].get("standard_name")
            statistic = statistic_of(cell_items[group_indices[0]])
            cmap, _ = cmaps_for(standard_name, statistic=statistic)
            lo, hi = _limits(
                *(prepared[i][0] for i in group_indices),
                log=is_log(standard_name, statistic),
                robust=robust,
                vmin=vmin,
                vmax=vmax,
            )
            norm = _with_range(
                norm_for(
                    standard_name,
                    lo,
                    hi,
                    user_vmin=vmin,
                    user_vmax=vmax,
                    statistic=statistic,
                ),
                *(prepared[i][0] for i in group_indices),
            )
            for i in group_indices:
                panel_scale[i] = (cmap, norm)

    # One depth range for the whole figure when sharey -- explicit set_ylim on every
    # panel rather than relying on invert_yaxis()'s toggle state (_draw_time_depth's
    # own call), which sharey=True would otherwise flip twice on every panel but the
    # first -- the same fix ocean_metrics.plot.profile.depth_range's own docstring
    # explains for that family's sharey. With sharey=False (the default) each panel
    # keeps exactly the range _draw_time_depth's own invert_yaxis() already gives it
    # -- untouched here, so a ragged (scatter) panel's axis still reflects only the
    # depths it actually has readings at, not its full depth coordinate.
    shared_depth = None
    if sharey:
        shared_depth = value_span(
            [np.asarray(prepared[i][0][prepared[i][1].y_name]) for i, _ in drawn]
        )

    for grid_index, item in drawn:
        values, geometry = prepared[grid_index]
        panel_mark = marks[grid_index]
        ax = flat[grid_index]
        if grid_index in panel_scale:
            cmap, norm = panel_scale[grid_index]
        else:
            cmap, _ = cmaps_for(item.get("standard_name"), statistic=statistic_of(item))
            lo, hi = _limits(
                values,
                log=is_log(item.get("standard_name"), statistic_of(item)),
                robust=robust,
                vmin=vmin,
                vmax=vmax,
            )
            norm = _with_range(
                norm_for(
                    item.get("standard_name"),
                    lo,
                    hi,
                    user_vmin=vmin,
                    user_vmax=vmax,
                    statistic=statistic_of(item),
                ),
                values,
            )
        im = _draw_time_depth(
            ax, values, geometry, cmap=cmap, norm=norm, mark=panel_mark
        )
        if shared_depth is not None:
            y_lo, y_hi = shared_depth
            ax.set_ylim(y_hi, y_lo)  # deep at the bottom, shallow at top
        ax.set_title(
            resolved_full[grid_index],
            fontsize=scale["title"],
            **_without_font(title_kwargs),
        )
        ax.set_ylabel(geometry.y_label, fontsize=scale["axes_label"])
        _x_axis(
            ax,
            scale,
            tick_label_kwargs,
            date=geometry.date_axis,
            ticks=geometry.x_ticks,
        )
        lab = units_text(item.get("units"), statistic_of(item))
        _draw_colorbar(
            fig,
            im,
            ax,
            lab,
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )

    total_cells = grid_nrows * grid_ncols
    if grid_ncols == 1 or (grid_nrows == 1 and grid_ncols == len(drawn)):
        last_index = drawn[-1][0]
        flat[last_index].set_xlabel(
            prepared[last_index][1].x_label, fontsize=scale["axes_label"]
        )
    else:
        # A wrapped (or faceted) grid's bottom row is ragged when the last row does
        # not fill it, so "is there a panel below me?" is the question, not "am I
        # in the last row?" -- the same rule series()'s own wrapped grid uses,
        # extended here to a facet's own *interior* blanks (see
        # ocean_metrics.plot._facets.one_item_cells), not just trailing ones.
        for index in range(total_cells):
            if cell_items[index] is None:
                flat[index].set_visible(False)
                continue
            below = index + grid_ncols
            if below >= total_cells or cell_items[below] is None:
                flat[index].set_xlabel(
                    prepared[index][1].x_label, fontsize=scale["axes_label"]
                )
                flat[index].xaxis.set_tick_params(labelbottom=True)

    if title:
        sup = fig.suptitle(title, **suptitle_kwargs)
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    _warn_if_cramped(
        fig, canvas=canvas, nrows=grid_nrows, panels=[flat[i] for i, _ in drawn]
    )
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _draw_time_depth_row(
    axes,
    values: dict[str, Any],
    geometry,
    *,
    labels: tuple[str, str],
    units: str | None,
    standard_name: str | None,
    metrics: dict[str, Any] | None,
    mark: str,
    row_label: str | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    title_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    row_label_kwargs: dict[str, Any] | None = None,
    seq_norm: Any = None,
    div_norm: Any = None,
    shared_axis_labels: bool = True,
    scale: dict[str, float],
    defaults: dict[str, dict[str, Any]],
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    statistic: str | None = None,
):
    """Draw one test|reference|difference ``time_depth`` row into three existing axes.

    The ``time_depth`` counterpart of :func:`_draw_section_row`: the same
    shared/symmetric colour norms and corner metrics box, but each panel drawn
    through :func:`_draw_time_depth` -- a station's own scatter-or-mesh
    convention (grey facecolor for a ``(time, depth)`` cell no cast reached,
    positive-down depth with the y-axis inverted, a date-aware x-axis) -- rather
    than :func:`_draw_section_row`'s own inline ``contourf``/``pcolormesh`` call,
    since a station's ragged rectangle can need the scatter branch neither a
    section nor a map ever does.

    ``values``/``geometry`` are
    :func:`ocean_metrics.plot.time_depth.prepare_time_depth_row`'s own return,
    unpacked by the caller so this function stays a pure drawing step. ``mark``
    is resolved once by the caller (see :func:`ocean_metrics.plot.time_depth
    .default_mark`) and applied to every panel alike, so test, reference and
    difference are never drawn two different ways in the same row. ``robust``
    means what it does in :func:`_limits`, and is ignored once ``seq_norm`` is
    given, as are ``vmin``/``vmax``.

    ``seq_norm``/``div_norm``, if given, override this row's own colour
    limits -- how :func:`time_depth_row_grid`'s ``shared_limits=True`` makes
    every row share one scale instead of each computing its own, the same
    convention :func:`_draw_row` uses for :func:`field_grid`.

    ``row_label``, if given, draws a rotated label down the leftmost panel's
    edge -- a stacked grid's per-row identity, unused by the single-row caller.

    ``titles=`` overrides this row's three panel titles by hand -- test,
    reference, difference, in that order -- with ``None`` at a position
    keeping that panel's own (``labels``-derived, or ``"difference"``) title;
    see :func:`ocean_metrics.plot._titles.resolve_titles`.

    ``statistic`` is the reduction the row's fields are the result of, if they are one
    (:func:`ocean_metrics.plot._statistic.statistic_of`): a spread has no pinned range or
    log scale, and its units are printed readably (``°C²``) on the colour bars.
    """
    import matplotlib.colors as mcolors

    title_pinned = _pinned(title_kwargs, "title_kwargs")
    row_label_pinned = _pinned(row_label_kwargs, "row_label_kwargs")
    title_kwargs = _merged(defaults["title_kwargs"], title_kwargs)
    row_label_kwargs = _merged(defaults["row_label_kwargs"], row_label_kwargs)
    metrics_kwargs = _merged(defaults["metrics_kwargs"], metrics_kwargs)

    t, r, d = values["test"], values["reference"], values["difference"]
    tl, rl = labels
    seq, div = cmaps_for(standard_name, statistic=statistic)
    if seq_norm is None:
        lo, hi = _limits(
            t,
            r,
            log=is_log(standard_name, statistic),
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        seq_norm = _with_range(
            norm_for(
                standard_name,
                lo,
                hi,
                user_vmin=vmin,
                user_vmax=vmax,
                statistic=statistic,
            ),
            t,
            r,
        )
    if div_norm is None:
        dmax = difference_limit(d)
        div_norm = _with_range(mcolors.Normalize(vmin=-dmax, vmax=dmax), d)

    resolved_titles = _titles.resolve_titles([tl, rl, "difference"], titles)
    panels = [
        (t, resolved_titles[0], seq, seq_norm),
        (r, resolved_titles[1], seq, seq_norm),
        (d, resolved_titles[2], div, div_norm),
    ]
    ims = []
    for j, (ax, (field, lab, cmap, norm)) in enumerate(zip(axes, panels, strict=True)):
        im = _draw_time_depth(ax, field, geometry, cmap=cmap, norm=norm, mark=mark)
        _x_axis(
            ax,
            scale,
            tick_label_kwargs,
            date=geometry.date_axis,
            ticks=geometry.x_ticks,
        )
        ax.set_xlabel(geometry.x_label, fontsize=scale["axes_label"])
        # Only the leftmost panel labels depth -- the other two share the same axis,
        # the same convention _draw_section_row uses for its own leftmost panel.
        if not shared_axis_labels or j == 0:
            ax.set_ylabel(geometry.y_label, fontsize=scale["axes_label"])
        if shared_axis_labels and j != 0:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(lab, **title_kwargs)
        ax.title._om_size_pinned = title_pinned
        ims.append(im)

    if row_label:
        _add_row_label(axes[0], row_label, row_label_kwargs)
        axes[0]._om_row_label._om_size_pinned = row_label_pinned
    if metrics:
        axes[2]._om_metrics_text = axes[2].text(
            0.02,
            0.02,
            _metrics_text(metrics, metric_keys),
            transform=axes[2].transAxes,
            zorder=5,
            **metrics_kwargs,
        )
    return ims, bracketed_units(units, statistic)


def time_depth_row(
    aligned,
    *,
    labels: tuple[str, str] | None = None,
    title: str | None = None,
    units: str | None = None,
    standard_name: str | None = None,
    depth: str | None = None,
    time: str | None = None,
    metrics: dict[str, Any] | None = None,
    mark: str | None = None,
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
):
    """Draw one ``test | reference | difference`` row of ``time_depth`` panels.

    :func:`section_row` with :func:`ocean_metrics.plot.time_depth
    .prepare_time_depth_row`'s geometry substituted for the vertical section
    -- a comparison whose bare ``timeSeriesProfile`` reference pools both its
    own time and depth axes (see
    :attr:`ocean_metrics.comparison.Comparison.is_time_depth`) gets this family
    instead, the same way one that reduces to a single time or depth axis gets
    :func:`series`/:func:`profile`. Test and reference share one colour scale
    (the full range of the pair by default, or its 10th-90th percentile with
    ``robust=True``; ``vmin``/``vmax`` pin it as in :func:`field_facet`); the
    difference panel uses a diverging map centred on
    zero; metrics go in the difference panel's corner box -- all exactly as
    :func:`section_row` draws its own row, just against time and depth instead
    of along-path distance and depth.

    ``mark`` defaults to :func:`ocean_metrics.plot.time_depth.default_mark`'s own
    call on the *reference* lane -- the ragged, real-visits one -- and is then
    applied to all three panels alike, the same reasoning :func:`time_depth`
    gives for its own single panel. Pass it explicitly to override either way.

    There is no ``domain``, ``region`` or ``gridline_kwargs``: a ``time_depth``
    row has no map to outline or gridline, the same omission :func:`section_row`
    makes for the same reason. ``tick_label_kwargs`` styles the date ticks every
    panel draws, unlike :func:`section_row` (whose plain Cartesian ticks have no
    gridliner styling to carry) -- a date axis's ticks are exactly the labels
    worth styling here, the same option :func:`time_depth` exposes for its own
    lone panel.

    ``title`` defaults to the variable name followed by any depth/time a
    ``select=`` collapsed (ordinarily neither, for a bare pooled comparison),
    then the station's own place and visit period --
    :attr:`~ocean_metrics.plot.time_depth.TimeDepthGeometry.place_note`/
    ``period_note`` standing in for :func:`section_row`'s own path endpoints.

    Everything else -- sizing (``size``/``zoom``/``figsize``), ``font_scale``,
    ``fit_text``, ``align_colorbars``, ``metric_keys``, the ``*_kwargs`` dicts,
    ``rasterize``/``hover`` (interactive-only, see
    :func:`_warn_if_interactive_only`) -- means exactly what it does in
    :func:`section_row`.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.time_depth import default_mark, prepare_time_depth_row
    from ocean_metrics.plot.typography import SECTION_ASPECT

    _warn_if_interactive_only(rasterize, hover)
    values, geometry = prepare_time_depth_row(aligned)
    if mark is None:
        mark = default_mark(values["reference"])
    if title is None:
        title = suptitle_text(
            standard_name, (depth, time, geometry.place_note, geometry.period_note)
        )

    canvas = resolve_canvas(size, zoom)
    horizontal = colorbar_is_horizontal(
        SECTION_ASPECT,
        default_horizontal=True,  # flat panels: a side bar is a sliver
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    figsize = figsize or auto_figsize(
        SECTION_ASPECT,
        nrows=1,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
        overhead=ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal else ROW_OVERHEAD,
    )
    scale = _scale_for(figsize, nrows=1, font_scale=font_scale)
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
    ims, lab = _draw_time_depth_row(
        axes,
        values,
        geometry,
        labels=labels or ("test", "reference"),
        units=units,
        standard_name=standard_name,
        metrics=metrics,
        mark=mark,
        metric_keys=metric_keys,
        title_kwargs=title_kwargs,
        metrics_kwargs=metrics_kwargs,
        tick_label_kwargs=tick_label_kwargs,
        shared_axis_labels=shared_axis_labels,
        scale=scale,
        defaults=defaults,
        robust=robust,
        vmin=vmin,
        vmax=vmax,
        statistic=statistic_of(aligned),
    )
    _draw_colorbar(
        fig,
        ims[1],
        axes[:2],
        lab,
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )
    _draw_colorbar(
        fig,
        ims[2],
        axes[2],
        f"difference {lab}".strip(),
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )

    if title:
        sup = fig.suptitle(
            title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs)
        )
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    _warn_if_cramped(fig, canvas=canvas, nrows=1, panels=list(axes))
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def time_depth_row_grid(
    items: list[dict[str, Any]],
    *,
    labels: tuple[str, str] | None = None,
    title: str | None = None,
    mark: str | None = None,
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    row_label_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    shared_limits: bool = False,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
):
    """Stack one ``test | reference | difference`` ``time_depth`` row per comparison.

    The ``time_depth_row`` counterpart of :func:`field_grid`: a ``compare()`` fan-out
    across several stations (each its own :attr:`~ocean_metrics.comparison.Comparison
    .is_time_depth` comparison) stacks here instead of raising, one row per station,
    the same way several map comparisons stack as :func:`field_grid` rows. Each item
    is a dict with ``aligned`` and optionally ``row_label``, ``units``,
    ``standard_name``, ``metrics`` and ``labels`` -- exactly :func:`field_grid`'s own
    item shape, minus the map-only fields (``domain``, ``region``).

    Every row gets its own colour scales, its own two colorbars (shared for
    test/reference, separate for the difference), and its own column titles from its
    own ``labels`` -- rows commonly come from *different* stations with different
    ranges, so reusing one shared pair of titles or one shared scale for every row
    would misrepresent all but the first. An explicit ``labels=`` overrides every
    row's titles instead. ``shared_limits=True`` reverses
    that for the colour scale, exactly as it does in :func:`field_grid` -- meaningful
    only when every row is the same variable, and warns if the rows'
    ``standard_name``s actually differ. ``vmin``/``vmax`` pin every row's
    test/reference scale as in :func:`field_facet`; each difference panel keeps its own.

    There is no ``domain``, ``region`` or ``gridline_kwargs``: a ``time_depth`` row
    has no map to outline or gridline, the same omission :func:`time_depth_row` makes
    for its own single row.

    Row height follows :func:`time_depth_row`'s own sizing (``SECTION_ASPECT``), just
    for ``n`` rows instead of one -- see that function's docstring for ``size``/
    ``zoom``/``font_scale``/``fit_text``/``align_colorbars``/``metric_keys``.

    ``title`` defaults to whatever identity every row shares (ordinarily the
    variable) via :func:`grid_suptitle`; the part the rows *differ* in is already
    their left-edge row label, so it is left off the top title -- same convention as
    :func:`field_grid`. Pass ``title=""`` to drop it.

    ``titles=`` overrides every row's three panel titles by hand -- one flat,
    row-major list (row 0's test/reference/difference, then row 1's, ...), so a grid
    of ``n`` rows takes ``3 * n`` entries. ``None`` at a position keeps that panel's
    own title; the wrong count raises a copy-pasteable ``ValueError`` listing the
    current titles.

    ``rasterize``/``hover`` are accepted only so ``renderer="both"`` can pass one
    option set to each renderer -- neither changes anything here.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.time_depth import default_mark, prepare_time_depth_row
    from ocean_metrics.plot.typography import SECTION_ASPECT

    _warn_if_interactive_only(rasterize, hover)

    if title is None:
        title = grid_suptitle(items)

    n = len(items)
    canvas = resolve_canvas(size, zoom)
    horizontal = colorbar_is_horizontal(
        SECTION_ASPECT,
        default_horizontal=False,  # stacked rows: bars beside, height is scarce
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    explicit_size = figsize is not None
    figsize = figsize or auto_figsize(
        SECTION_ASPECT,
        nrows=n,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
        overhead=ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal else ROW_OVERHEAD,
    )
    scale = _scale_for(figsize, nrows=n, font_scale=font_scale)
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    fig, axes = plt.subplots(
        n, 3, figsize=figsize, constrained_layout=True, squeeze=False
    )

    prepared = [(item, *prepare_time_depth_row(item["aligned"])) for item in items]
    marks = [mark or default_mark(values["reference"]) for _, values, _ in prepared]

    shared_seq_norm = shared_div_norm = None
    if shared_limits:
        import warnings

        names = {item.get("standard_name") for item in items}
        if len(names) > 1:
            warnings.warn(
                f"shared_limits=True but rows use different variables "
                f"({sorted(nm for nm in names if nm)}); their ranges/units differ, "
                "so one shared color scale won't mean the same thing on every row.",
                stacklevel=2,
            )
        shared_seq_norm, shared_div_norm = _shared_norms(
            items,
            "test",
            "reference",
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )

    row_labels = [
        labels or item.get("labels") or ("test", "reference") for item in items
    ]
    auto_titles = [t for tl, rl in row_labels for t in (tl, rl, "difference")]
    resolved_titles = _titles.resolve_titles(auto_titles, titles)

    for i, (item, values, geometry) in enumerate(prepared):
        ims, lab = _draw_time_depth_row(
            axes[i],
            values,
            geometry,
            labels=row_labels[i],
            units=item.get("units"),
            standard_name=item.get("standard_name"),
            metrics=item.get("metrics"),
            mark=marks[i],
            row_label=item.get("row_label"),
            metric_keys=metric_keys,
            title_kwargs=title_kwargs,
            metrics_kwargs=metrics_kwargs,
            tick_label_kwargs=tick_label_kwargs,
            row_label_kwargs=row_label_kwargs,
            seq_norm=shared_seq_norm,
            div_norm=shared_div_norm,
            shared_axis_labels=shared_axis_labels,
            scale=scale,
            defaults=defaults,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
            titles=resolved_titles[i * 3 : i * 3 + 3],
            statistic=statistic_of(item),
        )
        _draw_colorbar(
            fig,
            ims[1],
            axes[i][:2],
            lab,
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )
        _draw_colorbar(
            fig,
            ims[2],
            axes[i][2],
            f"difference {lab}".strip(),
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )

    if title:
        sup = fig.suptitle(
            title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs)
        )
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    _settle_layout(
        fig, explicit_size=explicit_size, canvas=canvas, design_aspect=SECTION_ASPECT
    )
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
        _clear_row_labels(fig)
    _warn_if_cramped(fig, canvas=canvas, nrows=n)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def field_map_grid(
    items: list[dict[str, Any]],
    *,
    title: str | None = None,
    mark: str = "pcolormesh",
    rows: str | None = None,
    cols: str | None = None,
    ncols: int | None = None,
    domain: tuple[float, float, float, float] | np.ndarray | None = None,
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    row_label_kwargs: dict[str, Any] | None = None,
    colorbars: str = "panel",
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    tiles: str | bool | None = None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    shared_limits: bool | str = False,
    titles: Sequence[str | None] | None = None,
    contour_levels: bool | int | Sequence[float] | None = None,
    contour_kwargs: dict[str, Any] | None = None,
):
    """Draw one map per item -- several *variables*, not one variable's own facet axis.

    The ``field_facet`` counterpart for a :class:`~ocean_metrics.field.FieldSet` of
    several maps (see :meth:`ocean_metrics.field.Field._map_item`): each item is a single,
    already-reduced-to-one-instant field, so unlike :func:`field_facet` there is no
    facet coordinate ordering the panels. Each panel gets **its own** colour scale and
    **its own** colorbar by default -- :func:`skill_map`'s convention, not
    :func:`field_facet`'s -- since different variables carry different units and
    unrelated ranges; a shared bar across nitrate and temperature would be meaningless
    on both ends. ``shared_limits=True``/``"variable"``/``"source"`` pools some or all
    of them onto one shared scale instead, the same vocabulary
    :func:`time_depth_grid` accepts -- see
    :func:`~ocean_metrics.plot._facets.resolve_limit_groups`.

    The grid is free (these panels have no inherent order) unfaceted: ``ncols``
    defaults to :func:`~ocean_metrics.plot.typography.map_grid_layout` -- three across,
    two for a very wide domain, a smaller set filling one row -- so a panel is the same
    size whether the page holds two variables or nine.

    ``rows=``/``cols=`` facet the grid on purpose instead, on ``variable`` (alias
    ``standard_name``) or ``source`` -- the same vocabulary and implied-complement rule
    :func:`time_depth_grid` accepts (every item here carries exactly those two identity
    facts too, see :meth:`ocean_metrics.field.Field._map_item`; see
    :mod:`ocean_metrics.plot._facets`). A (row, column) combination nothing matched draws
    as a hidden blank panel; two members landing in the same cell is refused instead,
    there being no second channel to overlay them onto. ``ncols=`` is then refused --
    the two facets already fix the grid's shape (there is no ``nrows=`` here to combine
    it with, unlike :func:`time_depth_grid`; the unfaceted grid is always ncols-driven).

    Each panel is titled, unfaceted, by whatever tells it from the others -- its
    **variable** (:func:`field_title`) for a set of variables, its **statistic** for one
    variable fanned over aggregates (``"mean"``, ``"std of monthly means"``), its level
    or source likewise (:func:`~ocean_metrics.plot._titles.map_panel_titles`): the inverse
    of :func:`field_facet`, where the panels say *when* and the variable rides in the
    suptitle, because here the panels are exactly what differs and the suptitle is
    whatever the whole set shares instead (``title`` defaults to :func:`grid_suptitle`,
    which composes only the variable/depth/time/region every item has in common).
    Faceted, the same identity instead classifies the same way :func:`time_depth_grid`'s
    own faceted titling does: whichever reads the same down every column (or across
    every row) names only that column's (row's) own first drawn panel, and anything left
    stays on every drawn panel -- see
    :func:`~ocean_metrics.plot._facets.facet_grid_titles`.
    ``title``/the suptitle is unaffected either way.

    ``rows=``/``cols=`` (and ``shared_limits=``) also take ``"depth"`` and
    ``"statistic"`` -- the level a map was cut at and the aggregate that made it, as a
    :class:`~ocean_metrics.field.FieldSet` fanned over both carries them. Naming one
    implies the other, and that pair is drawn as a report draws it: each *column*
    titled once, across the top (the statistic, say), each *row* named down the left
    edge
    (``row_label_kwargs`` styles it) rather than repeated on every panel.
    ``colorbars="column"`` then draws one colorbar per column, spanning its panels,
    instead of one per panel -- meaningful only when every panel of a column is on the
    same scale (``shared_limits="statistic"`` for the pair above, or ``"depth"`` for
    the transpose) and refused otherwise. A :class:`~ocean_metrics.field.FieldSet` whose
    maps factor cleanly into levels and statistics asks for exactly this.

    Every other parameter means what it means in :func:`field_facet`/:func:`skill_map`,
    including ``robust`` (see :func:`_limits`) -- each panel's (or, with
    ``shared_limits=``, that group's shared) colour scale spans the full data range by
    default, or its 10th–90th percentile with ``robust=True``. ``vmin``/``vmax`` pin
    an exact range on every panel/group alike, mixed variables included.
    ``rasterize``/``hover``/``tiles`` are accepted only so ``renderer="both"`` can
    pass one option set to each renderer (see :func:`_warn_if_interactive_only`) --
    see :func:`field_row`'s docstring for what each does there and why a truthy
    ``tiles`` warns here.

    ``titles=`` overrides each panel's own title by hand: one string per item in
    ``items`` order (row-major, matching the panel grid) unfaceted, or -- faceted with
    ``rows=``/``cols=`` -- one per *grid cell*, row-major, blanks included. ``None`` at
    a position keeps that panel's own auto title; the wrong count raises a
    copy-pasteable ``ValueError`` listing the current titles.

    An item carrying ``contour`` (one map, no facet axes -- the overlay variable built
    as the item's field was; some items may have none) gets its lines drawn over its own
    fill. ``contour_levels`` and ``contour_kwargs`` are shared, and the levels are
    decided once over every overlay of the grid, so every panel's lines mean the same
    values; mixing variables with different ranges in one grid is the caller's call
    (``contour_levels=`` takes explicit values). Either option without any ``contour``
    is refused.
    """
    import warnings

    import matplotlib.pyplot as plt

    from ocean_metrics.plot._facets import (
        facet_grid_titles,
        one_item_cells,
        resolve_facets,
        resolve_limit_groups,
    )
    from ocean_metrics.plot.typography import facet_figsize, map_grid_layout

    _warn_if_interactive_only(rasterize, hover, tiles)
    if not items:
        raise ValueError("field_map_grid needs at least one field, got none")
    _check_map_contours(
        any(item.get("contour") is not None for item in items),
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
    )
    item_overlays, levels = _map_overlays(
        [item.get("contour") for item in items],
        [item["field"] for item in items],
        contour_levels,
    )
    overlay_of = {id(item): ov for item, ov in zip(items, item_overlays, strict=True)}
    if colorbars not in ("panel", "column"):
        raise ValueError(f'colorbars must be "panel" or "column"; got {colorbars!r}.')

    faceted = rows is not None or cols is not None
    if colorbars == "column" and not faceted:
        raise ValueError(
            'colorbars="column" draws a bar per column of a faceted grid -- pass '
            'rows= and/or cols= (e.g. rows="depth", cols="statistic").'
        )
    if faceted and ncols is not None:
        raise ValueError(
            f"rows={rows!r}/cols={cols!r} already fix this grid's shape -- ncols= "
            "(for wrapping the unfaceted grid) does not also apply. Drop ncols=."
        )

    n = len(items)
    aspect = _aspect_of(items[0]["field"])
    canvas = resolve_canvas(size, zoom)
    if title is None:
        title = grid_suptitle(items)

    if faceted:
        cells, row_values, col_values, eff_rows, eff_cols = resolve_facets(
            items, rows, cols, family="a set of maps", extended=True
        )
        # a depth-by-statistic grid is titled by its margins (see the docstring)
        margins = {eff_rows, eff_cols} == {"depth", "statistic"}
        cell_items: list[dict[str, Any] | None] = one_item_cells(
            cells, row_values, col_values, family="a set of maps"
        )
        nrows, ncols = len(row_values), len(col_values)
    else:
        margins = False
        if ncols is None:
            ncols, nrows = map_grid_layout(n, aspect)
        else:
            ncols = max(int(ncols), 1)
            nrows = -(-n // ncols)
        cell_items = list(items)
        cell_items += [None] * (nrows * ncols - len(cell_items))

    # (grid index, item) for every drawn cell, row-major -- see the identical
    # comment in matplotlib_renderer.time_depth_grid, which this mirrors.
    drawn = [(i, item) for i, item in enumerate(cell_items) if item is not None]

    # Vertical, one per panel -- see skill_map's identical choice:
    # colorbar_is_horizontal forces horizontal above a wide-domain aspect,
    # which is right for one bar shared across a row but would put a bar
    # under *every* panel here at fixed height, something facet_figsize is
    # not charged for below.
    horizontal = str((colorbar_kwargs or {}).get("orientation", "vertical")).startswith(
        "h"
    )
    if horizontal:
        warnings.warn(
            "colorbar_kwargs={'orientation': 'horizontal'} puts a bar under every "
            "panel, but this family's height is not re-charged for that (see "
            "facet_figsize). Pass figsize= or zoom= to compensate.",
            stacklevel=_stacklevel.find(),
        )
    explicit_size = figsize is not None
    figsize = figsize or facet_figsize(
        aspect,
        nrows=nrows,
        ncols=ncols,
        title_every_row=True,  # every panel names its own variable
        canvas=canvas,
        # PANEL_W_FRACTION (0.72), not the facet default: a bar beside every panel,
        # not one shared bar with nothing beside the maps -- see skill_map's own
        # identical comment on this choice.
        panel_w_fraction=(
            PANEL_W_FRACTION_HORIZONTAL_CBAR if horizontal else PANEL_W_FRACTION
        ),
        font_scale=font_scale,
    )
    scale = type_scale(
        figsize,
        ncols=ncols,
        nrows=nrows,
        font_scale=font_scale,
        # the suptitle spans the page, sized as every other family's is rather than
        # off this grid's own column count -- see type_scale
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    # FACET_COLORBAR_ASPECT is deliberately not applied: it exists for one bar
    # refitted across a whole row, and each bar here spans exactly one panel --
    # which is what the grid default already describes.
    if colorbars == "column":
        # one bar refitted across a column of panels comes out as many times fatter as
        # there are rows -- see FACET_COLORBAR_ASPECT
        defaults["colorbar_kwargs"] = {
            **defaults["colorbar_kwargs"],
            "aspect": FACET_COLORBAR_ASPECT,
        }
    merged_title = _merged(defaults["title_kwargs"], title_kwargs)
    merged_gridline = _merged(defaults["gridline_kwargs"], gridline_kwargs)
    merged_tick = _merged(defaults["tick_label_kwargs"], tick_label_kwargs)
    merged_suptitle = _merged(defaults["suptitle_kwargs"], suptitle_kwargs)
    merged_row_label = _merged(defaults["row_label_kwargs"], row_label_kwargs)
    title_pinned = _pinned(title_kwargs, "title_kwargs")

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        subplot_kw={"projection": _map_projection(*(item["field"] for item in items))},
        constrained_layout=True,
        squeeze=False,
    )
    flat = list(axes.ravel())

    if margins:
        # every column named once across the top; the rows are named down the left edge
        cell_titles = [
            str(col_values[i % ncols]) if i < ncols and item is not None else ""
            for i, item in enumerate(cell_items)
        ]
        resolved_full = _titles.resolve_titles(cell_titles, titles)
    elif faceted:
        components: list[tuple[str | None, ...] | None] = [None] * len(cell_items)
        for i, item in drawn:
            components[i] = _titles.map_title_parts(item)
        _, cell_titles = facet_grid_titles(components, nrows, ncols)
        resolved_full = _titles.resolve_titles(cell_titles, titles)
    else:
        drawn_titles = _titles.map_panel_titles([item for _, item in drawn])
        resolved_drawn = _titles.resolve_titles(drawn_titles, titles)
        resolved_full = [""] * len(cell_items)
        for (i, _), t in zip(drawn, resolved_drawn, strict=True):
            resolved_full[i] = t

    limit_groups = resolve_limit_groups(
        [item for _, item in drawn], shared_limits, extended=True
    )
    panel_scale: dict[int, tuple[Any, Any]] = {}
    if limit_groups is not None:
        drawn_indices = [i for i, _ in drawn]
        for group in limit_groups:
            group_indices = [drawn_indices[g] for g in group]
            standard_name = cell_items[group_indices[0]].get("standard_name")
            statistic = statistic_of(cell_items[group_indices[0]])
            cmap, _ = cmaps_for(standard_name, statistic=statistic)
            lo, hi = _limits(
                *(cell_items[i]["field"] for i in group_indices),
                log=is_log(standard_name, statistic),
                robust=robust,
                vmin=vmin,
                vmax=vmax,
            )
            norm = _with_range(
                norm_for(
                    standard_name,
                    lo,
                    hi,
                    user_vmin=vmin,
                    user_vmax=vmax,
                    statistic=statistic,
                ),
                *(cell_items[i]["field"] for i in group_indices),
            )
            for i in group_indices:
                panel_scale[i] = (cmap, norm)

    def _bar_label(item):
        return bracketed_units(item.get("units"), statistic_of(item))

    column_bars: list[list[int]] = []
    if colorbars == "column":
        if limit_groups is None:
            raise ValueError(
                'colorbars="column" needs every panel of a column on one scale -- '
                'pass shared_limits="statistic" (or "depth" for the transpose).'
            )
        drawn_indices = [i for i, _ in drawn]
        group_of = {
            drawn_indices[g]: n for n, group in enumerate(limit_groups) for g in group
        }
        for c in range(ncols):
            members = [
                i for i in range(c, len(cell_items), ncols) if cell_items[i] is not None
            ]
            if len({group_of[i] for i in members}) > 1:
                raise ValueError(
                    f"colorbars='column' but the panels of column {c + 1} are not all "
                    f"on one scale (shared_limits={shared_limits!r}), so one bar "
                    "cannot describe them -- group them with shared_limits= "
                    '("statistic" for '
                    "a depth-by-statistic grid)."
                )
            if members:
                column_bars.append(members)

    total_cells = nrows * ncols
    ims: dict[int, Any] = {}
    for index, item in drawn:
        ax = flat[index]
        field = item["field"]
        standard_name = item.get("standard_name")
        if index in panel_scale:
            cmap, norm = panel_scale[index]
        else:
            statistic = statistic_of(item)
            cmap, _ = cmaps_for(standard_name, statistic=statistic)
            lo, hi = _limits(
                field,
                log=is_log(standard_name, statistic),
                robust=robust,
                vmin=vmin,
                vmax=vmax,
            )
            norm = _with_range(
                norm_for(
                    standard_name,
                    lo,
                    hi,
                    user_vmin=vmin,
                    user_vmax=vmax,
                    statistic=statistic,
                ),
                field,
            )
        # No drawn cell to my left in this row (the grid's own edge, or an
        # interior/trailing blank standing in for one) keeps the latitude
        # labels; no drawn cell below me in this column keeps the longitude
        # ones -- "is there a panel below/left of me?", not "am I in the
        # last row/first column?", the same rule the ragged-wrap case below
        # already needed and a facet's own interior blanks now share.
        left = index % ncols == 0 or cell_items[index - 1] is None
        below = index + ncols
        bottom = below >= total_cells or cell_items[below] is None
        im = _draw_map(
            ax,
            field,
            label=resolved_full[index],
            cmap=cmap,
            norm=norm,
            mark=mark,
            domain=domain,
            gridline_kwargs=merged_gridline,
            tick_label_kwargs=merged_tick,
            title_kwargs=merged_title,
            left_labels=left if shared_axis_labels else None,
            bottom_labels=bottom if shared_axis_labels else None,
            coastline_resolution=coastline_resolution,
            land=land,
            overlay=overlay_of[id(item)],
            levels=levels,
            contour_kwargs=contour_kwargs,
            contour_fontsize=scale["contour_label"],
        )
        ax.title._om_size_pinned = title_pinned
        ims[index] = im
        if margins and index % ncols == 0:
            _add_row_label(ax, str(row_values[index // ncols]), merged_row_label)
            ax._om_row_label._om_size_pinned = _pinned(
                row_label_kwargs, "row_label_kwargs"
            )
        if colorbars == "column":
            continue
        _draw_colorbar(
            fig,
            im,
            ax,
            _bar_label(item),
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )

    for members in column_bars:
        _draw_colorbar(
            fig,
            ims[members[0]],
            [flat[i] for i in members],
            _bar_label(cell_items[members[0]]),
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )

    # A blank cell (past the last panel, unfaceted; or a facet combination
    # nothing matched) carries no map and so no label artists -- hidden
    # rather than deleted, which keeps the drawn panels on the grid they
    # were sized for instead of letting the layout engine expand them into
    # the gap.
    for index in range(total_cells):
        if cell_items[index] is None:
            flat[index].set_visible(False)

    if title:
        sup = fig.suptitle(title, **merged_suptitle)
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    _settle_layout(fig, explicit_size=explicit_size, canvas=canvas, margin=margins)
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    if margins:
        _clear_row_labels(fig)
    _label_overlays(fig)
    _warn_if_cramped(fig, ncols, canvas=canvas, nrows=nrows)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def section_row(
    aligned,
    *,
    labels: tuple[str, str] | None = None,
    title: str | None = None,
    units: str | None = None,
    standard_name: str | None = None,
    depth: str | None = None,
    time: str | None = None,
    metrics: dict[str, Any] | None = None,
    contour: Mapping[str, Any] | None = None,
    mark: str = "pcolormesh",
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    fill_levels: int | Sequence[float] | None = None,
    contour_levels: bool | int | Sequence[float] | None = None,
    contour_kwargs: dict[str, Any] | None = None,
    section_x: str = "auto",
    cast_labels: Sequence[str] | None = None,
    seafloor: xr.DataArray | None = None,
    seafloor_kwargs: dict[str, Any] | None = None,
    cast_kwargs: dict[str, Any] | None = None,
    cast_fill: bool = False,
):
    """Draw one ``test | reference | difference`` row of vertical sections.

    :func:`field_row` with :func:`ocean_metrics.plot.section.prepare_section`'s
    geometry substituted for the map — a comparison whose select cuts a transect
    (see :func:`ocean_metrics.comparison.Comparison.is_section`) gets this family
    instead, the same way one that reduces to a single time axis gets
    :func:`series`. Test and reference share one colour scale (the full range of
    the pair by default, or its 10th-90th percentile with ``robust=True``;
    ``vmin``/``vmax`` pin it as in :func:`field_facet`); the
    difference panel uses a diverging map centred on zero, spanning ``diff_quantile`` of
    ``|difference|`` (see :func:`field_row`); metrics go in the
    difference panel's corner box — all exactly as
    :func:`field_row` draws a gridded comparison, just against depth and
    along-path distance instead of longitude and latitude.

    There is no ``domain``, ``region``, ``gridline_kwargs``, ``tick_label_kwargs``
    or ``row_label``: a section has no map to outline or gridline, and this is
    the only (and so also the bottom) row — see :func:`section` for the
    single-panel case these omissions also apply to. Several section comparisons
    (a ``ComparisonSet``) stack as :func:`section_row_grid` instead, one row each,
    which is where ``row_label`` and a shared colour scale live.

    ``title`` defaults to the variable name followed by the depth list, time and
    the path's own endpoints (``29.0°N, 94.5°W → 27.5°N, 90.0°W``) —
    :func:`ocean_metrics.plot.section.SectionGeometry.path_note` standing in for
    the region a gridded comparison's title names instead.

    Everything else — sizing (``size``/``zoom``/``figsize``), ``font_scale``,
    ``fit_text``, ``align_colorbars``, ``metric_keys``, the ``*_kwargs`` dicts,
    ``rasterize``/``hover`` (interactive-only, see
    :func:`_warn_if_interactive_only`), ``titles=`` (the three panels' own
    titles, ``None`` keeping a panel's own) — means exactly what it does in
    :func:`field_row`.

    ``section_x`` is :func:`section`'s: the three panels share one x axis, chosen
    from the test lane's path.

    ``fill_levels`` sets the bands of a ``mark="contourf"`` fill on all three panels,
    the difference panel included (see :func:`section`). ``contour`` is the overlay's
    aligned ``{"test": ..., "reference": ...}`` pair -- the same variable's sections for
    another comparison, built the same way -- drawn as black, labelled lines over the
    test and reference panels respectively; the difference panel never gets any. Their
    levels are decided once over both, so the two panels show the same isotherms, and
    ``contour_levels``/``contour_kwargs`` mean what they do in :func:`section`.

    A section built from CTD casts (``select={"transect": {"from": "reference"}}``) can
    say where its data came from. ``cast_labels`` -- one name per along-path column, in
    column order -- draws a dashed line down each cast, to the deepest depth the
    reference has a value at, and names it along the top of every panel (a count that
    differs from the number of columns raises ``ValueError``). ``seafloor`` -- a
    one-dimensional DataArray along ``along`` of bottom depth in metres positive-down,
    its along coordinate in km from the path's start and ``path_lon``/``path_lat``
    coordinates -- shades the rock under the section and outlines its top, and deepens
    the y axis to the deeper of the seafloor and any panel's deepest value, so an
    observation below the model's smoothed bottom is not cut off. Without it the y axis
    is as it always was. ``cast_kwargs`` restyles the lines (``colors``, ``linestyles``,
    ``linewidths``, ...; ``labels=False`` drops the names, ``rotation`` turns them) and
    ``seafloor_kwargs`` the bottom (``edgecolor``/``linewidth`` the outline, every other
    key the shading's ``ax.fill_between``); either is refused on a row without what it
    styles. ``cast_fill=True`` resamples the section's one-column-per-cast mesh onto a
    fine one for drawing (:func:`ocean_metrics.plot.section.fill_between_casts`): each gap
    is blended where both neighbouring casts have a value and carries each cast's own
    value halfway across it where only that one does, so a deep cast between shallow
    ones is coloured to its own bottom instead of vanishing. The cast lines stay on the
    casts' own columns. A panel with a seafloor draws open water white, not grey.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.section import prepare_section_row
    from ocean_metrics.plot.typography import SECTION_ASPECT

    _check_section_contours(
        contour is not None,
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )
    _check_section_casts(
        cast_labels is not None,
        seafloor is not None,
        seafloor_kwargs=seafloor_kwargs,
        cast_kwargs=cast_kwargs,
    )
    _warn_if_interactive_only(rasterize, hover)
    values, geometry = prepare_section_row(aligned, section_x)
    (overlay,), levels = _section_overlays(
        [contour], [values], contour_levels, section_x
    )
    marks, line, ylim_bottom = _section_cast_geometry(
        values, geometry, cast_labels, seafloor
    )
    if cast_fill:
        values, overlay = _fill_between_casts(values, overlay, geometry, line)
    if title is None:
        title = suptitle_text(standard_name, (depth, time, geometry.path_note))

    canvas = resolve_canvas(size, zoom)
    horizontal = colorbar_is_horizontal(
        SECTION_ASPECT,
        default_horizontal=True,  # flat panels: a side bar is a sliver
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    figsize = figsize or auto_figsize(
        SECTION_ASPECT,
        nrows=1,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
        overhead=_cast_label_overhead(
            ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal else ROW_OVERHEAD,
            marks,
            cast_kwargs,
        ),
    )
    scale = _scale_for(figsize, nrows=1, font_scale=font_scale)
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
    ims, lab = _draw_section_row(
        axes,
        values,
        geometry,
        labels=labels or ("test", "reference"),
        units=units,
        standard_name=standard_name,
        metrics=metrics,
        mark=mark,
        metric_keys=metric_keys,
        title_kwargs=title_kwargs,
        metrics_kwargs=metrics_kwargs,
        shared_axis_labels=shared_axis_labels,
        scale=scale,
        defaults=defaults,
        robust=robust,
        diff_quantile=diff_quantile,
        vmin=vmin,
        vmax=vmax,
        titles=titles,
        statistic=statistic_of(aligned),
        fill_levels=fill_levels,
        overlays=overlay,
        levels=levels,
        contour_kwargs=contour_kwargs,
        seafloor=line,
        casts=marks,
        ylim_bottom=ylim_bottom,
        seafloor_kwargs=seafloor_kwargs,
        cast_kwargs=cast_kwargs,
    )
    _draw_colorbar(
        fig,
        ims[1],
        axes[:2],
        lab,
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )
    _draw_colorbar(
        fig,
        ims[2],
        axes[2],
        f"difference {lab}".strip(),
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )

    if title:
        sup = fig.suptitle(
            title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs)
        )
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
    _label_overlays(fig)
    _warn_if_cramped(fig, canvas=canvas, nrows=1, panels=list(axes))
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def section_row_grid_title(items, geometries) -> tuple[str, bool]:
    """Return ``(suptitle, paths_differ)`` for a stacked ``section_row``.

    Shared by :func:`section_row_grid` and the interactive ``_section_row_grid`` so the
    two name a stack the same way. The suptitle is :func:`grid_suptitle`'s shared
    identity (variable, depth, time) plus the path note (``29.0°N, 94.5°W → 27.5°N,
    90.0°W``) *when every row runs along the same path*. ``paths_differ`` says they do
    not, in which case the note is left out of the title and each caller puts a row's
    own on that row's label instead -- it is part of what distinguishes the rows, so
    it is moved, never dropped.
    """
    notes = {geometry.path_note for geometry in geometries}
    paths_differ = len(notes) > 1
    shared_note = "" if paths_differ else next(iter(notes), "")
    shared = _elide(shared_note) if shared_note else ""
    title = " · ".join(p for p in (grid_suptitle(items), shared) if p)
    return title, paths_differ


def section_row_grid(
    items: list[dict[str, Any]],
    *,
    labels: tuple[str, str] | None = None,
    title: str | None = None,
    mark: str = "pcolormesh",
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    row_label_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    shared_limits: bool = False,
    panels: str = "all",
    ncols: int | None = None,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    titles: Sequence[str | None] | None = None,
    fill_levels: int | Sequence[float] | None = None,
    contour_levels: bool | int | Sequence[float] | None = None,
    contour_kwargs: dict[str, Any] | None = None,
    section_x: str = "auto",
    seafloor_kwargs: dict[str, Any] | None = None,
    cast_kwargs: dict[str, Any] | None = None,
):
    """Stack one ``test | reference | difference`` section row per comparison.

    The ``section_row`` counterpart of :func:`time_depth_row_grid` (and, through it,
    of :func:`field_grid`): a :class:`~ocean_metrics.comparison.ComparisonSet` of several
    section comparisons -- the same variable through several transects, say, or one
    transect at several depths-of-interest or times -- draws as one figure with a row
    per comparison instead of one figure each. Each item is a dict with ``aligned``
    and optionally ``row_label``, ``units``, ``standard_name``, ``metrics`` and
    ``labels`` -- :func:`field_grid`'s own item shape minus the map-only fields
    (``domain``, ``region``). A one-item list is :func:`section_row`'s business, not
    this function's.

    Every row gets its own colour scales, its own two colorbars (shared for
    test/reference, separate for the difference), and its own column titles from its
    own ``labels`` -- rows commonly come from different places with different ranges,
    so one shared pair of titles or one shared scale would misrepresent all but the
    first. An explicit ``labels=`` overrides every row's titles instead.
    ``shared_limits=True`` reverses that for the colour scale, exactly as it
    does in :func:`field_grid` -- meaningful only when every row is the same variable,
    and warns if the rows' ``standard_name``s actually differ. ``vmin``/``vmax`` pin
    every row's test/reference scale as in :func:`field_facet`; each difference panel
    keeps its own, symmetric about zero and spanning ``diff_quantile`` of
    ``|difference|`` (0.98 by default; ``robust`` sets it when it is ``None`` -- see
    :func:`field_grid`).

    ``panels="difference"`` draws only each section's difference panel, one per
    comparison, wrapped into ``ncols`` columns on one symmetric colour scale and one
    colorbar -- see :func:`field_grid`. Each panel is titled by its comparison's label;
    contour overlays and cast marks are left off.

    **Rows do not share an x axis.** What runs along x is each row's own: kilometres
    along a transect for one row, degrees of latitude along a meridional slab for the
    next (see :class:`ocean_metrics.plot.section.SectionGeometry`'s ``x_label``). Every
    row therefore takes its x quantity, label and extent from its own geometry, and
    only its three panels share an axis with each other. Depth is the one thing every
    row agrees on: positive-down, y-axis inverted, 0 m at the top of every panel.

    Where a row's section runs (its ``path_note``, ``29.0°N, 94.5°W → 27.5°N,
    90.0°W``) is part of the title the same way :func:`section_row` has it, with one
    twist a single row does not need. If every row runs along the *same* path, the
    note joins the overall title once. If the paths differ, each row's own note rides
    on that row's test-panel title instead (``model (mean over 180°E–160°W)``), so
    nothing that distinguishes the rows is lost to the shared title.

    There is no ``domain``, ``region`` or ``gridline_kwargs``: a section has no map to
    outline or gridline, the same omission :func:`section_row` makes for its own row.
    Row height follows :func:`section_row`'s sizing (``SECTION_ASPECT``), for ``n``
    rows instead of one, with the colorbars beside the panels rather than below (a
    stack's height is the scarce dimension) -- see that function's docstring for
    ``size``/``zoom``/``font_scale``/``fit_text``/``align_colorbars``/``metric_keys``.

    ``title`` defaults to whatever identity every row shares (ordinarily the variable
    and depth) via :func:`grid_suptitle`, plus the common path note described above;
    the part the rows *differ* in is already their left-edge row label, so it is left
    off the top title -- the same convention as :func:`field_grid`. Pass ``title=""``
    to drop it.

    ``titles=`` overrides every row's three panel titles by hand -- one flat,
    row-major list (row 0's test/reference/difference, then row 1's, ...), so a grid
    of ``n`` rows takes ``3 * n`` entries. ``None`` at a position keeps that panel's
    own title; the wrong count raises a copy-pasteable ``ValueError`` listing the
    current titles.

    ``rasterize``/``hover`` are accepted only so ``renderer="both"`` can pass one
    option set to each renderer -- neither changes anything here.

    ``section_x`` is :func:`section`'s, resolved per row from that row's own path, so
    rows on different paths can end up with different x axes.

    ``fill_levels`` sets the bands of a ``mark="contourf"`` fill on every panel of every
    row, difference panels included (see :func:`section`). A row item's ``contour``
    (the overlay's aligned ``{"test", "reference"}`` pair, see :func:`section_row`)
    draws black, labelled lines over that row's test and reference panels. Their levels
    are decided once for the whole figure, over every row's overlays pooled, so each
    row shows the same isotherms; ``contour_levels``/``contour_kwargs`` mean what they
    do in :func:`section`.

    A row item built from CTD casts may carry ``cast_labels``, ``seafloor`` and
    ``cast_fill`` (see :func:`section_row`); each row draws its own, and a row without
    them is drawn as ever. ``seafloor_kwargs``/``cast_kwargs`` style them on every row
    that has them.
    """
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.section import prepare_section_row
    from ocean_metrics.plot.typography import SECTION_ASPECT

    _warn_if_interactive_only(rasterize, hover)
    _check_panels(panels, ncols)
    if panels == "difference":
        return _difference_grid(
            items,
            sections=True,
            ncols=ncols,
            title=title,
            mark=mark,
            save=save,
            figsize=figsize,
            colorbar_kwargs=colorbar_kwargs,
            colorbar_label_clipped=colorbar_label_clipped,
            title_kwargs=title_kwargs,
            suptitle_kwargs=suptitle_kwargs,
            shared_axis_labels=shared_axis_labels,
            align_colorbars=align_colorbars,
            font_scale=font_scale,
            size=size,
            zoom=zoom,
            fit_text=fit_text,
            robust=robust,
            diff_quantile=diff_quantile,
            titles=titles,
            section_x=section_x,
            fill_levels=fill_levels,
        )
    _check_section_contours(
        any(item.get("contour") is not None for item in items),
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )
    _check_section_casts(
        any(item.get("cast_labels") is not None for item in items),
        any(item.get("seafloor") is not None for item in items),
        seafloor_kwargs=seafloor_kwargs,
        cast_kwargs=cast_kwargs,
    )

    prepared = [
        (item, *prepare_section_row(item["aligned"], section_x)) for item in items
    ]
    overlays, levels = _section_overlays(
        [item.get("contour") for item in items],
        [values for _, values, _ in prepared],
        contour_levels,
        section_x,
    )
    # per row, before any figure: a label count that mismatches its casts fails here
    cast_geometry = [
        _section_cast_geometry(
            values, geometry, item.get("cast_labels"), item.get("seafloor")
        )
        for item, values, geometry in prepared
    ]
    # after the overlays and cast marks, which want the original cast mesh
    for i, (item, values, geometry) in enumerate(prepared):
        if item.get("cast_fill", False):
            values, overlays[i] = _fill_between_casts(
                values, overlays[i], geometry, cast_geometry[i][1]
            )
            prepared[i] = (item, values, geometry)

    auto_title, paths_differ = section_row_grid_title(
        items, [geometry for _, _, geometry in prepared]
    )
    if title is None:
        title = auto_title
    # rows on different paths: the path is part of what tells the rows apart, so it
    # goes on the row's own test-panel title rather than being dropped (or averaged
    # into a title). Not on the rotated row label: a short, wide section row has no
    # height for a second rotated line, which then ran off the figure's left edge.
    row_titles = [item.get("row_label") for item, _, _ in prepared]
    row_notes = [
        geometry.path_note if paths_differ and geometry.path_note else ""
        for _, _, geometry in prepared
    ]

    n = len(items)
    canvas = resolve_canvas(size, zoom)
    horizontal = colorbar_is_horizontal(
        SECTION_ASPECT,
        default_horizontal=False,  # stacked rows: bars beside, height is scarce
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    explicit_size = figsize is not None
    figsize = figsize or auto_figsize(
        SECTION_ASPECT,
        nrows=n,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
        overhead=_cast_label_overhead(
            ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal else ROW_OVERHEAD,
            [m for marks, _, _ in cast_geometry if marks for m in marks],
            cast_kwargs,
        ),
    )
    scale = _scale_for(figsize, nrows=n, font_scale=font_scale)
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    # no sharex: each row's x quantity is its own (see the docstring), and the
    # panels within a row share their one x range by being drawn from one geometry
    fig, axes = plt.subplots(
        n, 3, figsize=figsize, constrained_layout=True, squeeze=False
    )

    shared_seq_norm = shared_div_norm = None
    if shared_limits:
        import warnings

        names = {item.get("standard_name") for item in items}
        if len(names) > 1:
            warnings.warn(
                f"shared_limits=True but rows use different variables "
                f"({sorted(nm for nm in names if nm)}); their ranges/units differ, "
                "so one shared color scale won't mean the same thing on every row.",
                stacklevel=2,
            )
        shared_seq_norm, shared_div_norm = _shared_norms(
            items,
            "test",
            "reference",
            robust=robust,
            vmin=vmin,
            vmax=vmax,
            diff_quantile=diff_quantile,
        )

    row_labels = [
        labels or item.get("labels") or ("test", "reference") for item in items
    ]
    auto_titles = [
        t
        for (tl, rl), note in zip(row_labels, row_notes, strict=True)
        for t in (f"{tl} ({note})" if note else tl, rl, "difference")
    ]
    resolved_titles = _titles.resolve_titles(auto_titles, titles)

    for i, (item, values, geometry) in enumerate(prepared):
        ims, lab = _draw_section_row(
            axes[i],
            values,
            geometry,
            labels=row_labels[i],
            units=item.get("units"),
            standard_name=item.get("standard_name"),
            metrics=item.get("metrics"),
            mark=mark,
            row_label=row_titles[i],
            metric_keys=metric_keys,
            title_kwargs=title_kwargs,
            metrics_kwargs=metrics_kwargs,
            row_label_kwargs=row_label_kwargs,
            seq_norm=shared_seq_norm,
            div_norm=shared_div_norm,
            shared_axis_labels=shared_axis_labels,
            scale=scale,
            defaults=defaults,
            robust=robust,
            diff_quantile=diff_quantile,
            vmin=vmin,
            vmax=vmax,
            titles=resolved_titles[i * 3 : i * 3 + 3],
            statistic=statistic_of(item),
            fill_levels=fill_levels,
            overlays=overlays[i],
            levels=levels,
            contour_kwargs=contour_kwargs,
            casts=cast_geometry[i][0],
            seafloor=cast_geometry[i][1],
            ylim_bottom=cast_geometry[i][2],
            seafloor_kwargs=seafloor_kwargs,
            cast_kwargs=cast_kwargs,
        )
        _draw_colorbar(
            fig,
            ims[1],
            axes[i][:2],
            lab,
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )
        _draw_colorbar(
            fig,
            ims[2],
            axes[i][2],
            f"difference {lab}".strip(),
            colorbar_kwargs,
            defaults["colorbar_kwargs"],
            label_clipped=colorbar_label_clipped,
        )

    if title:
        sup = fig.suptitle(
            title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs)
        )
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    _settle_layout(
        fig, explicit_size=explicit_size, canvas=canvas, design_aspect=SECTION_ASPECT
    )
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
        _clear_row_labels(fig)
    _label_overlays(fig)
    _warn_if_cramped(fig, canvas=canvas, nrows=n)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _tight_extent(
    items: list[dict[str, Any]], names: tuple[str, ...], *, margin: float = 0.08
) -> tuple[float, float, float, float] | None:
    """Return a ``(lon0, lon1, lat0, lat1)`` box hugging the drawn skill surface.

    The union, over every item and every drawn metric, of the lon/lat of the cells
    that carry a value (``NaN`` cells — masked land, or an interpolated surface's
    ``maxdist`` blob edge — do not count), grown by ``margin`` of its own span so the
    surface is not flush against the frame. ``None`` when nothing is finite (an
    empty surface), which leaves the caller on the default whole-grid autoscale.
    """
    lons: list[float] = []
    lats: list[float] = []
    for item in items:
        skill = item["skill"]
        lon = np.asarray(skill["lon"].values, dtype="float64")
        lat = np.asarray(skill["lat"].values, dtype="float64")
        finite = np.zeros(lon.shape, dtype=bool)
        for name in names:
            if name in skill:
                finite |= np.isfinite(np.asarray(skill[name].values))
        if finite.any():
            lons += [float(lon[finite].min()), float(lon[finite].max())]
            lats += [float(lat[finite].min()), float(lat[finite].max())]
    if not lons:
        return None
    lon0, lon1, lat0, lat1 = min(lons), max(lons), min(lats), max(lats)
    dlon = (lon1 - lon0) or 1.0
    dlat = (lat1 - lat0) or 1.0
    return (
        lon0 - margin * dlon,
        lon1 + margin * dlon,
        lat0 - margin * dlat,
        lat1 + margin * dlat,
    )


def resolve_extent(extent, items, names) -> tuple[float, float, float, float] | None:
    """Turn the ``extent`` plot option into a ``(lon0, lon1, lat0, lat1)`` box.

    ``None`` stays ``None`` (leave the caller's default whole-grid framing);
    ``"tight"`` becomes the drawn surface's own box (:func:`_tight_extent`, itself
    ``None`` when nothing is finite); a 4-tuple is validated and passed through.
    Shared with :mod:`ocean_metrics.plot.holoviews_renderer` so both backends read the
    option the same way.
    """
    if extent is None:
        return None
    if isinstance(extent, str):
        if extent != "tight":
            raise ValueError(
                f"extent={extent!r} — expected 'tight', a (lon_min, lon_max, "
                "lat_min, lat_max) tuple, or None."
            )
        return _tight_extent(items, names)
    box = tuple(float(v) for v in extent)
    if len(box) != 4:
        raise ValueError(
            f"extent={extent!r} — a bbox must be (lon_min, lon_max, lat_min, lat_max)."
        )
    return box


def _apply_extent(axes, extent, items, names) -> None:
    """Set the view extent on every map panel from the ``extent`` plot option."""
    import cartopy.crs as ccrs

    box = resolve_extent(extent, items, names)
    if box is None:
        return
    for ax in axes:
        ax.set_extent(box, crs=ccrs.PlateCarree())
        # the window's shape, not the grid's
        _true_shape(ax, _lat_stretch(box[2], box[3]))


def _station_values(items, name: str) -> np.ndarray:
    """Every station's value of metric ``name`` across ``items``: the dots on a skill map."""
    parts = [
        np.asarray(item["stations"]["values"][name], dtype=float).ravel()
        for item in items
        if item.get("stations") is not None and name in item["stations"]["values"]
    ]
    return np.concatenate(parts) if parts else np.empty(0)


def skill_map(
    items: list[dict[str, Any]],
    *,
    metric_names: tuple[str, ...] | None = None,
    title: str | None = None,
    mark: str = "pcolormesh",
    save: str | Path | None = None,
    domain: tuple[float, float, float, float] | np.ndarray | None = None,
    extent: str | tuple[float, float, float, float] | None = None,
    ncols: int | None = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    row_label_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    shared_limits: bool = False,
    layout: str = "rows",
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    fit_text: bool = True,
    rasterize: bool | str | None = None,
    hover: bool | None = None,
    tiles: str | bool | None = None,
    station_markers: bool = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    titles: Sequence[str | None] | None = None,
):
    """Draw one map per skill metric: where the model agrees, metric by metric.

    The figure for a comparison scored over an axis (``compare(..., over="time")``).
    Every panel is the *same* comparison judged by a different measure, each computed
    cell by cell along that axis — so bias says where the model runs high or low,
    correlation where it tracks the observations through time, and the variability
    ratio where it is over- or under-dispersed. There is no test/reference/difference
    row here because there is nothing to set beside anything: the maps *are* it.

    Each panel gets its own colour scale by default, unlike :func:`field_facet`, whose
    panels share one because they are one quantity at different times — a different
    *metric* (bias vs. a dimensionless correlation) has no shared scale to have, and
    there is no way to ask for one across metrics. The colours come from
    :func:`ocean_metrics.colormaps.metric_colors`, which both renderers call, so a bias
    panel is symmetric about zero and a correlation panel spans (−1, 1) whichever
    backend drew it.

    **Across rows of the *same* metric**, though — several comparisons stacked, one
    row each — sharing a scale is exactly what makes them comparable by colour:
    ``shared_limits=True`` pools that metric's values over every row before choosing
    its limits, and draws one colorbar per metric spanning the rows instead of one per
    panel. The default (``False``) keeps each row's own scale, which is honest about
    that row's own range but means two rows of "the same" metric can carry different
    colours for the same shade.

    Each panel is also annotated with that metric's **overall** value — the same number
    reduced over space *and* the scored axis together, from ``metrics``' record — in
    the corner box a comparison row uses for the same purpose. The map and the single
    number are the same statistic at two resolutions, and reading one without the other
    is how a good average hides a bad region.

    Several items (a :func:`compare` fan-out) become rows: metrics across, comparisons
    down, each row named at its left edge as :func:`field_grid`'s are — this is
    ``layout="rows"``, the default. ``layout="columns"`` transposes it: comparisons
    across, metrics down, each row named at its left edge instead and each comparison
    titled at its column's top — the natural arrangement for putting two or three
    models side by side. ``layout`` only has an effect with more than one item; a
    single item's panels have no inherent order, so the grid is free and ``ncols``
    defaults to :func:`~ocean_metrics.plot.typography.facet_layout`, which reads the
    orientation off the domain's shape exactly as :func:`field_facet` does.

    ``metric_names`` picks and orders the panels from what the item carries; a name it
    does not carry raises (see :func:`metric_panels`). Every other parameter means
    what it means in :func:`field_facet`.

    ``extent`` crops the *view* every panel shows, without touching the data or its
    interpolation. ``None`` (the default) frames the whole grid each panel was drawn
    on — the model's domain for ``grid="model"``, the padded station box for
    ``grid="regular"`` — which for a small cluster of stations leaves a lot of empty
    ocean. ``"tight"`` instead frames just the drawn skill surface (the non-``NaN``
    cells, which for an interpolated map is the ``maxdist`` blob around the stations)
    with a small margin, so the figure is filled by what it actually has a value for.
    A ``(lon_min, lon_max, lat_min, lat_max)`` tuple sets an exact window. Every panel
    gets the same extent, so a grid of them stays aligned.

    An item carrying ``stations`` (see :func:`ocean_metrics.plot.map_metrics.build_items`
    — an interpolated surface fit through scattered per-station values, rather than a
    scored comparison's own cell-by-cell map) additionally draws each station's true
    value as a dot, in the same colour scale as the surface underneath it. That is the
    one thing distinguishing an interpolated metric map from a scored one here: where
    the surface has actual support, and where it is only filling a gap between
    stations. ``station_markers=False`` suppresses that dot overlay, leaving only the
    surface — its distance-masked extent already shows where the data is, and with
    thousands of near-coincident stations the dots smear into a mask that hides the
    very surface they annotate.

    ``rasterize``/``hover``/``tiles`` are accepted only so ``renderer="both"`` can pass
    one option set to each renderer (see :func:`_warn_if_interactive_only`) —
    ``rasterize``/``hover`` are the interactive renderer's fix for a large mesh and do
    nothing here, and a web basemap (``tiles``) is drawn only there too; this renderer
    always draws the offline coastline instead, so a truthy ``tiles`` warns.

    ``coastline_resolution``/``land`` pick the coastline/land dataset and the land
    fill's visibility for every panel — see :func:`field_row`'s docstring.

    ``titles=`` overrides the drawn panel titles by hand, one string per titled
    panel in row-major order -- every panel when there is one item, else only
    the top row (one per metric with ``layout="rows"``, one per item with
    ``layout="columns"``; the rotated edge label down the left is untouched).
    ``None`` at a position keeps that panel's own title; the wrong count raises
    a copy-pasteable ``ValueError`` listing the current titles.
    """
    import warnings

    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    from ocean_metrics.colormaps import metric_colors
    from ocean_metrics.plot.typography import facet_figsize, facet_layout

    _warn_if_interactive_only(rasterize, hover, tiles)
    if not items:
        raise ValueError("skill_map needs at least one comparison, got none")
    names = metric_panels(items[0]["skill"], metric_names)
    if not names:
        raise ValueError(
            "this comparison carries no 2-D metric maps to draw. It was probably not "
            'scored over an axis: build it with compare(..., over="time").'
        )
    for item in items[1:]:  # every row must be able to fill every column
        metric_panels(item["skill"], names)

    if layout not in ("rows", "columns"):
        raise ValueError(f"layout={layout!r} — expected 'rows' or 'columns'")
    if title is None:  # "" asks for none: the panels name metrics, this the variable
        title = _titles.skill_map_title(items)
    metric_titles = metric_panel_titles(names)
    aspect = _aspect_of(items[0]["skill"][names[0]])
    canvas = resolve_canvas(size, zoom)
    stacked = len(items) > 1
    if stacked:
        # two axes fix the grid, as field_facet's row_dim does. An ncols disagreeing
        # with the layout's own axis would drop panels.
        if layout == "columns":
            if ncols is not None and int(ncols) != len(items):
                raise ValueError(
                    f"ncols={ncols} contradicts layout='columns' with a "
                    f"{len(items)}-comparison set: the grid is {len(names)} x "
                    f"{len(items)} (one column per comparison), so there is no "
                    "column count left to choose."
                )
            nrows, ncols = len(names), len(items)
            panels = [
                (item_idx, name) for name in names for item_idx in range(len(items))
            ]
        else:
            if ncols is not None and int(ncols) != len(names):
                raise ValueError(
                    f"ncols={ncols} contradicts a {len(items)}-comparison set: the grid is "
                    f"{len(items)} x {len(names)} (one column per metric), so there is no "
                    "column count left to choose."
                )
            nrows, ncols = len(items), len(names)
            panels = [(row, name) for row in range(nrows) for name in names]
    else:
        if ncols is None:
            ncols, nrows = facet_layout(len(names), aspect, canvas=canvas)
        else:
            ncols = max(int(ncols), 1)
            nrows = -(-len(names) // ncols)
        panels = [(0, name) for name in names]

    # Vertical, one per panel -- and *not* through colorbar_is_horizontal, which forces
    # horizontal above a 2.5 aspect (a Gulf-shaped domain) and would put a bar stack
    # under every row at ~1in of fixed height, which facet_figsize cannot charge for.
    horizontal = str((colorbar_kwargs or {}).get("orientation", "vertical")).startswith(
        "h"
    )
    if horizontal:
        warnings.warn(
            "colorbar_kwargs={'orientation': 'horizontal'} puts a bar under every "
            "panel, but this family's height is not re-charged for that (see "
            "facet_figsize), so the maps may be squeezed. Pass figsize= or zoom=.",
            stacklevel=_stacklevel.find(),
        )
    explicit_size = figsize is not None
    figsize = figsize or facet_figsize(
        aspect,
        nrows=nrows,
        ncols=ncols,
        # every panel is a different metric, so every row carries its own titles --
        # except when the rows are comparisons and the columns repeat down the page
        title_every_row=not stacked,
        # the canvas whole, rather than its width and a height defaulted to the page:
        # that spelling silently capped size="free" at the page, which is the one thing
        # an uncapped canvas is for
        canvas=canvas,
        # PANEL_W_FRACTION, not FACET_PANEL_W_FRACTION: 0.88 is the allowance for a grid
        # whose panels *share* one bar and so have nothing beside them. A bar in every
        # cell is what 0.72 describes, and getting this backwards silently squeezes the
        # maps -- the failure typography's own commentary is about.
        panel_w_fraction=(
            PANEL_W_FRACTION_HORIZONTAL_CBAR if horizontal else PANEL_W_FRACTION
        ),
        font_scale=font_scale,
    )
    scale = type_scale(
        figsize,
        ncols=ncols,
        nrows=nrows,
        font_scale=font_scale,
        # the suptitle spans the page, so it is sized as every other family's is rather
        # than off this grid's column count -- see type_scale
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    # FACET_COLORBAR_ASPECT is deliberately *not* applied: it exists for one bar
    # refitted across every row, and each bar here spans exactly one panel -- which is
    # what the grid default already describes.
    merged_title = _merged(defaults["title_kwargs"], title_kwargs)
    merged_gridline = _merged(defaults["gridline_kwargs"], gridline_kwargs)
    merged_tick = _merged(defaults["tick_label_kwargs"], tick_label_kwargs)
    merged_row_label = _merged(defaults["row_label_kwargs"], row_label_kwargs)
    merged_metrics = _merged(defaults["metrics_kwargs"], metrics_kwargs)
    title_pinned = _pinned(title_kwargs, "title_kwargs")

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        subplot_kw={"projection": _map_projection(*(item["skill"] for item in items))},
        constrained_layout=True,
        squeeze=False,
    )
    flat = list(axes.ravel())
    arrays = {i: metric_arrays(item["skill"], names) for i, item in enumerate(items)}

    # One colour scale per metric, pooled over every row, when asked to share: fit
    # only once names are known and every row's array is in hand, before any panel
    # is drawn, so every row of a metric — however many — draws with the same norm.
    shared_colors: dict[str, Any] = {}
    if shared_limits and stacked:
        for name in names:
            pooled = np.concatenate(
                [np.asarray(arrays[i][name]).ravel() for i in range(len(items))]
            )
            shared_colors[name] = metric_colors(
                name, pooled, standard_name=items[0].get("standard_name")
            )
            if station_markers:  # the dots are painted on this scale too
                shared_colors[name] = shared_colors[name].covering(
                    _station_values(items, name)
                )

    # Colorbars are drawn per panel by default, but a shared scale wants exactly one
    # bar per metric spanning every row it appears in -- collected here as panels are
    # drawn, then (only in the shared case) issued once each after the loop.
    panel_axes: dict[str, list[Any]] = {name: [] for name in names}
    panel_mappable: dict[str, Any] = {}

    # Titled panels only -- the top row when stacked (every panel otherwise), the
    # same condition both label branches below already use. The rotated edge label
    # down the left (row_label/metric name) is a separate thing and untouched here.
    titled_indices = [i for i in range(len(panels)) if not stacked or i // ncols == 0]
    auto_titles = []
    for i in titled_indices:
        row_index, name = panels[i]
        if layout == "columns" and stacked:
            auto_titles.append(items[row_index].get("row_label") or "")
        else:
            auto_titles.append(metric_titles[names.index(name)])
    resolved_by_index = dict(
        zip(titled_indices, _titles.resolve_titles(auto_titles, titles), strict=True)
    )

    for i, (row_index, name) in enumerate(panels):
        ax = flat[i]
        row, col = divmod(i, ncols)
        item = items[row_index]
        colors = (
            shared_colors[name]
            if shared_limits and stacked
            else metric_colors(
                name, arrays[row_index][name], standard_name=item.get("standard_name")
            )
        )
        if station_markers and not (shared_limits and stacked):
            colors = colors.covering(_station_values([item], name))
        # Every row shows every metric once, so within a layout's own repeating axis
        # the label only needs to appear once: "rows" repeats metrics across columns,
        # so the metric title is shown on the top row only (row-label carries the
        # comparison down the left edge instead); "columns" transposes both roles.
        label = resolved_by_index.get(i)
        im = _draw_map(
            ax,
            item["skill"][name],
            label=label,
            cmap=colors.cmap,
            norm=colors.norm(),
            mark=mark,
            domain=domain,
            gridline_kwargs=merged_gridline,
            tick_label_kwargs=merged_tick,
            title_kwargs=merged_title,
            left_labels=(col == 0) if shared_axis_labels else None,
            # the bottom row is ragged when the metrics do not fill the grid, so the
            # question is "is there a panel below me?", not "am I in the last row?"
            bottom_labels=(i + ncols >= len(panels)) if shared_axis_labels else None,
            coastline_resolution=coastline_resolution,
            land=land,
        )
        stations = item.get("stations")
        if station_markers and stations is not None and name in stations["values"]:
            # Same cmap/norm as the surface beneath: a dot and the patch of surface
            # under it are the same statistic, so they read as one colour scale, not
            # two. zorder above the domain outline (4) and below nothing else drawn
            # in this panel.
            ax.scatter(
                stations["lon"],
                stations["lat"],
                c=stations["values"][name],
                cmap=colors.cmap,
                norm=colors.norm(),
                s=26,
                transform=ccrs.PlateCarree(),
                # A dark edge (not white) so a station coloured near the fill's own
                # "good" end — e.g. a white-centred metric colormap — still shows as
                # a dot rather than disappearing into the surface beneath it.
                edgecolor="0.15",
                linewidth=0.6,
                zorder=5,
            )
        if label is not None:
            ax.title._om_size_pinned = title_pinned
        edge_label = (
            metric_titles[names.index(name)]
            if (layout == "columns" and stacked)
            else item.get("row_label")
        )
        if col == 0 and stacked and edge_label:
            _add_row_label(ax, edge_label, merged_row_label)
            ax._om_row_label._om_size_pinned = _pinned(
                row_label_kwargs, "row_label_kwargs"
            )
        panel_axes[name].append(ax)
        panel_mappable[name] = im
        # the metric's overall value, in the same corner box a comparison row uses for
        # the same reason -- stashed on the axes as that one is
        overall = _metrics_text(item.get("metrics"), (name,))
        if overall:
            ax._om_metrics_text = ax.text(
                0.02,
                0.02,
                overall,
                transform=ax.transAxes,
                zorder=5,
                **merged_metrics,
            )
        if not (shared_limits and stacked):
            _draw_colorbar(
                fig,
                im,
                ax,
                _units_label(item["skill"][name]),
                colorbar_kwargs,
                defaults["colorbar_kwargs"],
                label_clipped=colorbar_label_clipped,
            )

    if shared_limits and stacked:
        # One bar per metric, spanning every row it appears in -- _draw_colorbar
        # already accepts a list of parent axes (a field grid's own difference-panel
        # bar does the same), and _align_colorbars below re-fits it to their union.
        for name in names:
            _draw_colorbar(
                fig,
                panel_mappable[name],
                panel_axes[name],
                _units_label(items[0]["skill"][name]),
                colorbar_kwargs,
                defaults["colorbar_kwargs"],
                label_clipped=colorbar_label_clipped,
            )

    # Cells past the last panel carry no map and so no label artists — hidden rather
    # than deleted, which keeps the drawn panels on the grid they were sized for.
    for ax in flat[len(panels) :]:
        ax.set_visible(False)

    # Crop the view after every panel is drawn (so "tight" can read the drawn
    # surface's own extent), on the visible map panels only.
    _apply_extent(flat[: len(panels)], extent, items, names)

    if title:
        sup = fig.suptitle(
            title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs)
        )
        sup._om_size_pinned = _pinned(suptitle_kwargs, "suptitle_kwargs")
    _settle_layout(fig, explicit_size=explicit_size, canvas=canvas)
    if align_colorbars:
        _align_colorbars(fig)
    if fit_text:
        _fit_text_widths(fig)
        _clear_row_labels(fig)
    _warn_if_cramped(fig, ncols, canvas=canvas, nrows=nrows)
    if save:
        save = Path(save).expanduser()
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _units_label(da) -> str:
    """Return one metric map's colorbar label: its units, or nothing for a number.

    Units go on each panel's own bar rather than into its title, because unlike
    :func:`field_facet` every panel here has a bar of its own and a title copy would
    say it twice.
    """
    return bracketed_units(da.attrs.get("units"))


#: Output formats :func:`field_movie` writes, and which matplotlib writer does each.
#: A gif needs nothing beyond Pillow, which matplotlib already requires, so it always
#: works; mp4 goes through ffmpeg, an external binary that may not be installed.
MOVIE_FORMATS: dict[str, str] = {
    ".mp4": "ffmpeg",
    ".m4v": "ffmpeg",
    ".mov": "ffmpeg",
    ".gif": "pillow",
}

#: Frames per second a movie defaults to. Model output at daily or monthly cadence reads
#: better slowly than smoothly — an eighth of a second is long enough to take a frame in
#: and short enough that the motion is still motion.
DEFAULT_FPS = 8

#: Dots per inch a movie's frames are rasterized at, below the 150 a saved PNG gets: a
#: movie is watched rather than examined, and every frame pays the cost twice over (in
#: encoding time and in file size).
DEFAULT_MOVIE_DPI = 110

#: Frame count past which :func:`field_movie` says so before spending the time. Not a
#: cap: a year of hourly output really is 8760 frames, and refusing to draw what was
#: asked for would be worse than taking a while over it. But every frame is a full
#: cartopy redraw, so an accidental extra axis is worth catching before the render and
#: not after it.
FRAME_WARN_AT = 200


def _select_frames(frames: list, every: int) -> list:
    """Take every ``every``-th frame, warning if a lot are left.

    Striding is a plotting decision, not a data one — it thins what is *shown* without
    touching the reduction that produced it, which is why it lives here rather than in
    a ``select``/``aggregate`` spec. ``every=24`` turns hourly output into daily frames
    without re-preparing anything.

    Takes any list, since a comparison movie's frames are spec items while a facet
    movie's are indices into the facet axis; only the count matters here.
    """
    if every < 1:
        raise ValueError(f"every must be 1 or more, got {every}")
    frames = frames[::every]
    if len(frames) > FRAME_WARN_AT:
        import warnings

        seconds = len(frames) / max(DEFAULT_FPS, 1)
        warnings.warn(
            f"{len(frames)} frames is a long movie ({seconds / 60:.0f}m "
            f"{seconds % 60:.0f}s at {DEFAULT_FPS} fps) and every frame is a full "
            "redraw. Narrow it with select= (e.g. {'time': '2012-01'}), collapse it "
            "with aggregate= (e.g. a daily or monthly mean), or thin it here with "
            f"every= (every={max(len(frames) // FRAME_WARN_AT, 2)} would give "
            f"{len(frames) // max(len(frames) // FRAME_WARN_AT, 2)}).",
            stacklevel=_stacklevel.find(),
        )
    return frames


def _movie_writer(path: Path, fps: int):
    """Return the matplotlib writer for ``path``'s extension.

    Chosen from the extension rather than a ``format=`` parameter because the caller has
    already said which they want by naming the file, and two ways to say it could
    disagree.
    """
    kind = MOVIE_FORMATS.get(path.suffix.lower())
    if kind is None:
        raise ValueError(
            f"cannot write a movie to {path.name!r}: unknown extension "
            f"{path.suffix!r}. Use one of {', '.join(sorted(MOVIE_FORMATS))}."
        )
    if kind == "pillow":
        from matplotlib.animation import PillowWriter

        return PillowWriter(fps=fps)

    from matplotlib.animation import FFMpegWriter

    if not FFMpegWriter.isAvailable():
        raise RuntimeError(
            f"writing {path.name} needs ffmpeg, which matplotlib cannot find. Either\n"
            "  install it:  conda install -c conda-forge ffmpeg   (or: module load "
            "ffmpeg)\n"
            f"  or write a .gif instead: save={str(path.with_suffix('.gif'))!r}, which "
            "needs nothing beyond matplotlib itself."
        )
    return FFMpegWriter(
        fps=fps,
        metadata={"artist": "ocean-metrics"},
        codec="libx264",
        extra_args=[
            # yuv420p is what players that will not touch anything else want, which is
            # most of them. It requires even pixel dimensions, and a figure sized in
            # inches from the data's own aspect ratio lands on an odd one often enough
            # that padding the odd edge is cheaper than constraining every figsize.
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:white",
            "-preset",
            "fast",
        ],
    )


def _one_facet_axis(field, facet_dim: str | None) -> str:
    """Return ``facet_dim`` once confirmed to be the field's *only* non-spatial axis.

    A movie plays one axis, so anything else left standing means a frame is not a single
    map — most often a second facet axis (``select={"depth": [0, 50, 100]}`` beside a
    monthly one), which :func:`field_facet` can lay out as rows and a movie cannot play.
    Caught here rather than left to pcolormesh, which fails on the dimensionality with
    nothing to say about the cause. Shared with the interactive renderer so the two
    refuse the same fields for the same stated reason.
    """
    if facet_dim is None:
        got = ", ".join(f"{d}={field.sizes[d]}" for d in field.dims) or "no dimensions"
        raise ValueError(
            f"a movie needs an axis to play, but this field is a single map ({got}) — "
            "every axis was collapsed, either by an aggregate= that reduces them all "
            "or by a select= that picked one value. Leave time standing:\n"
            "  aggregate=None (or {})                                    every step\n"
            '  aggregate={"time": {"resample": "1MS", "reduce": "mean"}}  one per '
            "month\n"
            '  aggregate={"time": {"groupby": "month", "reduce": "mean"}} a '
            "climatology\n"
            "Inspect what you actually got with `.data` (a DataArray) or "
            "`.facet_dims`, and if it disagrees with the call, re-prepare with "
            "`.prepare(refresh=True)` — a lane cached under an older meaning of "
            "aggregate= is the one way this can surprise you.\n"
            "Or use .plot() for the single map you have."
        )
    if facet_dim not in field.dims:
        raise ValueError(
            f"facet_dim {facet_dim!r} is not a dimension of the field "
            f"({list(field.dims)})"
        )
    from ocean_metrics.align import _lat_name, _lon_name

    spatial: set[str] = set()
    for name in (_lon_name(field), _lat_name(field)):
        if name is not None:
            spatial |= {str(d) for d in field[name].dims}
    extra = [str(d) for d in field.dims if d not in spatial and str(d) != facet_dim]
    if extra:
        raise ValueError(
            f"{extra} still stands beyond {facet_dim!r} and the horizontal axes, so a "
            "frame is not a single map. A movie plays one axis: collapse the others "
            'with aggregate= or narrow them with select= (e.g. {"depth": 50}). '
            ".plot() can lay a second axis out as rows instead."
        )
    return facet_dim


def _update_field(ax, im, da, *, mark: str, proj):
    """Point ``im`` at ``da`` — a new frame of the same field — and return the artist.

    A ``QuadMesh`` holds its values in an array that can simply be swapped, which is
    why ``pcolormesh`` is the mark to animate. A filled contour set is geometry rather
    than an image and has no array to swap, so it is removed and redrawn at the same
    cmap/norm — hence a *new* artist, which is why this returns one.
    """
    if mark == "contourf":
        cmap, norm = im.cmap, im.norm
        im.remove()
        return ax.contourf(
            da["lon"],
            da["lat"],
            da,
            transform=proj,
            cmap=cmap,
            norm=norm,
            **_contour_kw(norm),
        )
    im.set_array(np.asarray(da))
    return im


def field_movie(
    frames: list[dict[str, Any]],
    *,
    save: str | Path | None = None,
    fps: int = DEFAULT_FPS,
    dpi: int = DEFAULT_MOVIE_DPI,
    every: int = 1,
    test_name: str = "test",
    reference_name: str = "reference",
    labels: tuple[str, str] | None = None,
    title: str | None = None,
    mark: str = "pcolormesh",
    domain: tuple[float, float, float, float] | np.ndarray | None = None,
    figsize: tuple[float, float] | None = None,
    metric_keys: tuple[str, ...] = DEFAULT_METRIC_KEYS,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    metrics_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    frame_label_kwargs: dict[str, Any] | None = None,
    frame_label: bool = True,
    shared_limits: bool = True,
    shared_axis_labels: bool = True,
    align_colorbars: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    progress: bool = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
):
    """Animate one ``test | reference | difference`` row over a sequence of frames.

    Each item of ``frames`` is shaped exactly as a :func:`field_grid` row (``aligned``
    plus optional ``metrics``, ``units``, ``standard_name``, ``labels``) with one
    addition: ``frame_label``, the text identifying that frame — a timestamp, usually —
    drawn in the top-left of the test panel. So the same items that stack down a page as
    a grid play as a movie here, and a frame looks exactly like the row
    :func:`field_row` draws, because it is drawn by the same code.

    ``save`` names the output file and, by its extension, the format:
    ``.mp4``/``.m4v``/``.mov`` through ffmpeg, ``.gif`` through Pillow (see
    :data:`MOVIE_FORMATS`). Only ffmpeg is an external dependency, so a gif is the
    fallback when it is missing. Without ``save`` nothing is written and the animation
    is only returned — useful in a notebook, where ``HTML(ani.to_jshtml())`` plays it
    inline.

    ``every=N`` keeps every Nth frame — ``every=24`` turns hourly output into daily
    frames without re-preparing anything, since it thins what is *shown* rather than
    what was computed. A movie longer than :data:`FRAME_WARN_AT` frames says so before
    spending the time on it, and suggests a stride; it is a warning and not a cap, since
    a year of hourly output legitimately is 8760 frames.

    ``shared_limits=True`` (the default) takes the colour scale from **every** frame at
    once, so a value is the same colour throughout; ``False`` takes it from the first
    frame alone. Either way the scale is fixed for the whole movie — a per-frame scale
    makes an animation unreadable, since every frame's colours would mean something
    different and the eye cannot tell a change in the field from a change in the ruler.
    ``vmin``/``vmax`` pin the test/reference scale for every frame, in either case, as
    in :func:`field_facet`; the difference panel keeps its own.

    Only the values, the frame label and the metrics box are redrawn per frame: the
    figure, its layout, its colorbars and its axis labelling are built once from the
    first frame, so nothing shifts or resizes as the movie plays. Every other parameter
    means what it does in :func:`field_row`, which is where they are documented;
    ``frame_label_kwargs`` styles the frame label (an ``Axes.text``, see
    :data:`DEFAULT_FRAME_LABEL_KWARGS`) and ``frame_label=False`` omits it.

    Returns the :class:`matplotlib.animation.FuncAnimation`. Keep a reference to it:
    an animation whose last reference is dropped stops.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    if not frames:
        raise ValueError("a movie needs at least one frame, got none")
    frames = _select_frames(frames, every)
    shapes = {np.shape(f["aligned"][reference_name]) for f in frames}
    if len(shapes) > 1:
        raise ValueError(
            f"every frame must be on the same grid, got shapes {sorted(shapes)}. "
            "Frames are redrawn into one figure, so a grid that changes mid-movie has "
            "nowhere to go — compare each grid as its own movie."
        )

    first = frames[0]
    # Exactly what field_row decides, and for the reason in this function's docstring: a
    # frame is meant to *be* that row. Hardcoding True here made that false for anything
    # not wide — a tall domain's bars sat below the maps in the movie and beside them in
    # the still, with the figure reshaped to match.
    aspect = _map_aspect(frames, reference_name)
    horizontal = colorbar_is_horizontal(
        aspect,
        default_horizontal=False,
        requested=(colorbar_kwargs or {}).get("orientation"),
    )
    explicit_size = figsize is not None
    canvas = resolve_canvas(size, zoom)
    figsize = figsize or auto_figsize(
        aspect,
        nrows=1,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal,
    )
    scale = _scale_for(figsize, nrows=1, font_scale=font_scale)
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)
    # the axes' frame follows the data; the transform below stays geographic degrees
    proj = ccrs.PlateCarree()

    seq_norm = div_norm = None
    if shared_limits and len(frames) > 1:
        seq_norm, div_norm = _shared_norms(
            frames,
            test_name,
            reference_name,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=figsize,
        subplot_kw={"projection": _map_projection(first["aligned"])},
        constrained_layout=True,
    )
    ims, lab = _draw_row(
        axes,
        first["aligned"],
        test_name=test_name,
        reference_name=reference_name,
        labels=labels or first.get("labels") or ("test", "reference"),
        units=first.get("units"),
        standard_name=first.get("standard_name"),
        metrics=first.get("metrics"),
        mark=mark,
        domain=domain,
        metric_keys=metric_keys,
        title_kwargs=title_kwargs,
        gridline_kwargs=gridline_kwargs,
        tick_label_kwargs=tick_label_kwargs,
        metrics_kwargs=metrics_kwargs,
        seq_norm=seq_norm,
        div_norm=div_norm,
        shared_axis_labels=shared_axis_labels,
        is_bottom_row=True,
        defaults=defaults,
        coastline_resolution=coastline_resolution,
        land=land,
        robust=robust,
        vmin=vmin,
        vmax=vmax,
        statistic=statistic_of(first),
    )
    # The scale came from the first frame (or every one, when shared) but the bars are
    # drawn once for the whole movie, so their arrows have to answer for every frame: a
    # later frame that outruns the first is clipped exactly as much as an outlier is.
    _with_range(
        ims[1].norm,
        *(f["aligned"][key] for f in frames for key in (test_name, reference_name)),
    )
    _with_range(ims[2].norm, *(f["aligned"]["difference"] for f in frames))
    _draw_colorbar(
        fig,
        ims[1],
        axes[:2],
        lab,
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )
    _draw_colorbar(
        fig,
        ims[2],
        axes[2],
        f"difference {lab}".strip(),
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )

    label_text = None
    if frame_label and any(f.get("frame_label") for f in frames):
        label_text = axes[0].text(
            0.02,
            0.98,
            str(first.get("frame_label") or ""),
            transform=axes[0].transAxes,
            zorder=5,
            **_merged(defaults["frame_label_kwargs"], frame_label_kwargs),
        )

    if title:
        fig.suptitle(title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs))
    # sized once, here: every frame is drawn into this one layout, which is therefore
    # the row field_row draws (see the movie test of that name)
    _settle_layout(fig, explicit_size=explicit_size, canvas=canvas)
    # alignment first, then the fit — see _fit_text_widths. It matters more here than
    # on a still: every frame is drawn into this one layout, so a label clipped by
    # measuring it against a pre-alignment bar is clipped for the whole movie.
    if align_colorbars:
        _align_colorbars(fig)
    _fit_text_widths(fig)
    _clear_row_labels(fig)

    metrics_text = getattr(axes[2], "_om_metrics_text", None)
    keys = (test_name, reference_name, "difference")

    def update(index: int):
        frame = frames[index]
        aligned = frame["aligned"]
        for j, (ax, key) in enumerate(zip(axes, keys, strict=True)):
            ims[j] = _update_field(ax, ims[j], aligned[key], mark=mark, proj=proj)
        if label_text is not None:
            label_text.set_text(str(frame.get("frame_label") or ""))
        if metrics_text is not None:
            metrics_text.set_text(_metrics_text(frame.get("metrics"), metric_keys))
        return [*ims, label_text, metrics_text]

    return _animate(
        fig, update, len(frames), save=save, fps=fps, dpi=dpi, progress=progress
    )


def _animate(fig, update, n_frames: int, *, save, fps: int, dpi: int, progress: bool):
    """Wrap ``update`` in a ``FuncAnimation`` and, if asked, encode it to ``save``.

    The half of a movie that has nothing to do with what is being drawn, shared by
    :func:`field_movie` and :func:`facet_movie` so that "which writer, at what rate,
    reporting progress how" is answered once for both.
    """
    from matplotlib.animation import FuncAnimation

    ani = FuncAnimation(
        fig,
        update,
        frames=n_frames,
        interval=1000 / max(fps, 1),
        # every frame reads its own values off the frame list, so there is nothing to
        # cache; caching would hold every rendered frame in memory for no gain
        cache_frame_data=False,
        blit=False,
    )
    if not save:
        return ani
    save = Path(save).expanduser()
    save.parent.mkdir(parents=True, exist_ok=True)
    writer = _movie_writer(save, fps)
    callback = None
    if progress:

        def callback(index, total):
            end = "\n" if index + 1 == total else ""
            print(f"\r  frame {index + 1}/{total}", end=end, flush=True)

    ani.save(str(save), writer=writer, dpi=dpi, progress_callback=callback)
    print(f"ocean-metrics: movie written to {save}")
    return ani


def facet_movie(
    field,
    *,
    facet_dim: str | None = None,
    save: str | Path | None = None,
    fps: int = DEFAULT_FPS,
    dpi: int = DEFAULT_MOVIE_DPI,
    every: int = 1,
    title: str | None = None,
    units: str | None = None,
    standard_name: str | None = None,
    mark: str = "pcolormesh",
    domain: tuple[float, float, float, float] | np.ndarray | None = None,
    figsize: tuple[float, float] | None = None,
    colorbar_kwargs: dict[str, Any] | None = None,
    colorbar_label_clipped: bool = False,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    suptitle_kwargs: dict[str, Any] | None = None,
    frame_label_kwargs: dict[str, Any] | None = None,
    frame_label: bool = True,
    shared_limits: bool = True,
    font_scale: float = 1.0,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    progress: bool = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
):
    """Play one source's facet axis instead of laying it out: a movie of one field.

    The animated counterpart of :func:`field_facet`, and the model-only counterpart of
    :func:`field_movie` — one map, no reference, no difference panel, no metrics box.
    The axis that becomes the panels there becomes the frames here, so the same
    ``Field`` reads either way::

        run = om.field("GOM_bgc", "salinity",
                        select={"time": "2012", "depth": "surface"})
        run.plot()                      # every step as a panel
        run.movie(save="salt.mp4")      # every step as a frame

    Frame labels come from the facet coordinate through :func:`frame_labels`, so they
    are spelled exactly as the static panels' titles are — ``Jan 2012`` for consecutive
    months, ``Jan`` for a climatology, ``50 m`` for a level — including where a month is
    too coarse to tell one frame from another, which a movie runs into more often than a
    grid does, being as often over the unreduced axis as over a reduction.

    The suptitle likewise says what the frame labels do not: it defaults to the
    variable's short name (see :func:`field_title`), as :func:`field_facet`'s does, and
    ``title=""`` drops it. It stays fixed while the frames play, being the one thing
    about the figure that does not change.

    ``row_dim`` has no counterpart: a movie has one axis to play, and two facet axes
    would need one to become the panels — which is what :func:`field_facet` is for.
    Every other parameter means what it does there, or in :func:`field_movie` for the
    movie-specific ones (``save``, ``fps``, ``dpi``, ``every``, ``frame_label``).
    ``vmin``/``vmax`` pin an exact colour range for the whole movie, overriding
    ``robust`` and a variable's own declared display range wherever either end is
    given.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.typography import REFERENCE_GRID, facet_figsize

    title = field_title(standard_name) if title is None else title
    facet_dim = _one_facet_axis(field, facet_dim)
    indices = _select_frames(list(range(int(field.sizes[facet_dim]))), every)
    labels = frame_labels(field[facet_dim]) if facet_dim in field.coords else None
    aspect = _aspect_of(field)
    # One panel, so the grid's long edge is the map's own: a wide domain takes a
    # horizontal bar beneath it, a tall one a vertical bar beside it. Same rule
    # field_facet applies to its grid, which for a single cell *is* the map.
    horizontal = aspect > 1.0
    explicit_size = figsize is not None
    canvas = resolve_canvas(size, zoom)
    figsize = figsize or facet_figsize(
        aspect,
        nrows=1,
        ncols=1,
        canvas=canvas,
        font_scale=font_scale,
    )
    scale = type_scale(
        figsize,
        ncols=1,
        nrows=1,
        font_scale=font_scale,
        # the suptitle spans the page whatever the panel count — see field_facet
        figure_ncols=REFERENCE_GRID[0],
    )
    defaults = _style_defaults(scale, horizontal_colorbar=horizontal)

    # One scale for the whole movie, from every frame or just the first. Mandatory in
    # spirit either way: a scale re-derived per frame would make the ruler move with the
    # field. field_facet shares one scale across its panels for the same reason.
    scope = field if shared_limits else field.isel({facet_dim: indices[0]})
    statistic = statistic_of(field)
    lo, hi = _limits(
        scope,
        log=is_log(standard_name, statistic),
        robust=robust,
        vmin=vmin,
        vmax=vmax,
    )
    # the arrow is about every frame, even when the scale was set by the first alone: a
    # later frame that outruns it is exactly the clipping the arrow is there to flag
    norm = _with_range(
        norm_for(
            standard_name, lo, hi, user_vmin=vmin, user_vmax=vmax, statistic=statistic
        ),
        *(field.isel({facet_dim: i}) for i in indices),
    )
    cmap, _ = cmaps_for(standard_name, statistic=statistic)

    fig, ax = plt.subplots(
        figsize=figsize,
        subplot_kw={"projection": _map_projection(field)},
        constrained_layout=True,
    )
    im = _draw_map(
        ax,
        field.isel({facet_dim: indices[0]}),
        # An empty title rather than no title, so that set_title runs and pins ``y``
        # from DEFAULT_TITLE_KWARGS. A frame is identified by the label box inside the
        # panel (fixed position, so the layout it was built with still holds), which
        # leaves nothing for the title to say — but skipping set_title leaves
        # matplotlib's automatic title placement switched on, and over a cartopy
        # GeoAxes carrying gridline labels that computes an infinite y on matplotlib
        # 3.11: the title's extent comes out NaN, the axes' tight bbox with it, and the
        # map then drops out of the figure's tight bbox altogether. bbox_inches="tight"
        # — which Jupyter's inline backend uses — thereupon crops the map away and
        # leaves only the colorbar. See DEFAULT_TITLE_KWARGS for the full account.
        label="",
        cmap=cmap,
        norm=norm,
        mark=mark,
        domain=domain,
        gridline_kwargs=_merged(defaults["gridline_kwargs"], gridline_kwargs),
        tick_label_kwargs=_merged(defaults["tick_label_kwargs"], tick_label_kwargs),
        title_kwargs=_merged(defaults["title_kwargs"], title_kwargs),
        coastline_resolution=coastline_resolution,
        land=land,
    )
    _draw_colorbar(
        fig,
        im,
        ax,
        bracketed_units(units, statistic),
        colorbar_kwargs,
        defaults["colorbar_kwargs"],
        label_clipped=colorbar_label_clipped,
    )

    label_text = None
    if frame_label and labels:
        label_text = ax.text(
            0.02,
            0.98,
            labels[indices[0]],
            transform=ax.transAxes,
            zorder=5,
            **_merged(defaults["frame_label_kwargs"], frame_label_kwargs),
        )

    if title:
        fig.suptitle(title, **_merged(defaults["suptitle_kwargs"], suptitle_kwargs))
    _settle_layout(fig, explicit_size=explicit_size, canvas=canvas)
    # alignment first, then the fit — see _fit_text_widths and the note in field_movie
    _align_colorbars(fig)
    _fit_text_widths(fig)
    _clear_row_labels(fig)
    _centre_suptitle(fig)

    proj = ccrs.PlateCarree()
    artists = [im]

    def update(frame: int):
        index = indices[frame]
        artists[0] = _update_field(
            ax, artists[0], field.isel({facet_dim: index}), mark=mark, proj=proj
        )
        if label_text is not None:
            label_text.set_text(labels[index])
        return [artists[0], label_text]

    return _animate(
        fig, update, len(indices), save=save, fps=fps, dpi=dpi, progress=progress
    )


def _overlay_locations(
    ax,
    items,
    *,
    marker_size: float,
    legend: bool | str,
    legend_kwargs: dict[str, Any] | None,
    legend_fontsize: float,
    colors=None,
    key_here: bool = True,
    annot_kwargs: dict[str, Any] | None = None,
) -> None:
    """Draw ``locations``-family items over a field map already on ``ax``.

    The view is frozen around the field: ``ax.plot``/``ax.scatter`` fold what they draw
    into the axes' data limits, so a station or transect running past the edge of the
    field would otherwise zoom the map out to hold it -- the reason
    :func:`_draw_map` adds its domain ring with ``add_artist`` too. Items are context
    for the field, not something the view should frame itself around.

    ``legend`` is ``True`` (framed key), ``False`` or ``"annotate"`` (each labelled
    selection's name written beside its shape; the key shrinks to the unlabelled
    groups and is dropped when there are none). The names are part of the map, so
    they go on every panel that draws the items; the framed key only where
    ``key_here`` (a facet's first panel). ``annot_kwargs`` restyles the names.
    """
    import cartopy.crs as ccrs

    from ocean_metrics.plot.locations import resolve_location_legend

    legend = resolve_location_legend(legend)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    handles = _draw_location_items(
        ax,
        items,
        proj=ccrs.PlateCarree(),
        marker_size=marker_size,
        colors=colors,
        annotate=legend == "annotate",
        annot_fontsize=legend_fontsize,
        annot_kwargs=annot_kwargs,
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    if legend and key_here:
        _draw_location_legend(
            ax, handles, fontsize=legend_fontsize, legend_kwargs=legend_kwargs
        )


def _draw_location_labels(
    ax, anchors, *, fontsize: float, annot_kwargs: dict[str, Any] | None = None
) -> None:
    """Write each :func:`~ocean_metrics.plot.locations.annotation_anchors` name on ``ax``.

    Each is an ``ax.annotate`` at its data position (plain PlateCarree, as the shapes,
    so a 180-centred axes needs nothing special) with a fixed 4-point offset away from
    the shape (``dx``/``dy``), in the group's colour, bold, with a white halo so it
    reads over deep water and pale shelf alike. ``annot_kwargs`` is merged over that.
    ``annotation_clip`` keeps a label off the page when its anchor is out of view.
    """
    import cartopy.crs as ccrs
    import matplotlib.patheffects as pe

    xy_crs = ccrs.PlateCarree()._as_mpl_transform(ax)
    for a in anchors:
        style = _merged(
            {
                "color": a["color"],
                "fontsize": fontsize,
                "fontweight": "bold",
                "path_effects": [pe.withStroke(linewidth=2.5, foreground="white")],
                "zorder": 6,
                "annotation_clip": True,
                "ha": a["ha"],
                "va": a["va"],
            },
            annot_kwargs,
        )
        ax.annotate(
            a["text"],
            xy=(a["lon"], a["lat"]),
            xycoords=xy_crs,
            xytext=(a["dx"] * 4, a["dy"] * 4),
            textcoords="offset points",
            **style,
        )


def _draw_location_items(
    ax,
    items,
    *,
    proj,
    marker_size: float = 80.0,
    colors=None,
    annotate: bool = False,
    annot_fontsize: float = 8.0,
    annot_kwargs: dict[str, Any] | None = None,
) -> list:
    """Draw ``locations``-family items into ``ax`` and return the legend handles.

    Markers for points, dashed boxes for extents and rings, solid lines for selection
    slices -- grouped, labelled and coloured by :func:`~ocean_metrics.plot.locations.
    legend_groups` (``featureType`` via :func:`~ocean_metrics.plot.locations.style_for`,
    except that each labelled selection is its own group, in its own colour; ``colors``
    overrides those colours, shape and legend handle alike). With ``annotate`` each
    labelled selection group is named beside its shape instead
    (:func:`~ocean_metrics.plot.locations.annotation_anchors`, drawn last by
    :func:`_draw_location_labels`) and gets no legend handle, so the returned handles
    are only the groups that have no name to write. Shared
    by :func:`locations` (its own figure) and :func:`field_facet` (drawn on top of a
    field map), so a location looks the same on either.

    Exactly one legend handle comes back per group, however many shapes it drew: a
    group with points is keyed by its marker; otherwise by a solid line when it
    drew a selection line or a solid-style extent (a labelled box, say, which keeps
    the selection's solid linestyle); otherwise by its own (dashed) style.

    ``proj`` is the **data** transform, always plain
    :class:`~cartopy.crs.PlateCarree`, never the axes projection: items are pre-wrapped
    to ±180 and seam-split (see :mod:`ocean_metrics.plot.locations`), and on a
    180-centred axes it is the *axes* that moves, not the coordinates.
    """
    from matplotlib.lines import Line2D

    from ocean_metrics.plot.locations import annotation_anchors, legend_groups
    from ocean_metrics.plot.summary import _MARKERS

    items = list(items)
    anchors: list[dict[str, Any]] = []
    if annotate:
        anchors, unlabelled = annotation_anchors(items, colors)
        keyed = {label for label, _style, _members in unlabelled}
    handles = []
    for label, style, group_items in legend_groups(items, colors):
        keyed_here = not annotate or label in keyed
        color = style["color"]
        linestyle = style["linestyle"]
        points = [i for i in group_items if i["kind"] == "point"]
        extents = [i for i in group_items if i["kind"] == "extent"]
        paths = [i for i in group_items if i["kind"] in ("line", "ring")]
        marker = None
        if points:
            marker = style["marker"] or _MARKERS[style["marker_index"] % len(_MARKERS)]
            ax.scatter(
                [p["lon"] for p in points],
                [p["lat"] for p in points],
                transform=proj,
                color=color,
                marker=marker,
                s=marker_size,
                edgecolor="white",
                linewidth=0.7,
                zorder=5,
            )
        for item in extents:
            for lo, la, hi, ha in item["bboxes"]:
                ax.plot(
                    [lo, hi, hi, lo, lo],
                    [la, la, ha, ha, la],
                    transform=proj,
                    color=color,
                    lw=1.0,
                    ls=linestyle,
                    zorder=4,
                )
        # "line" (a selection slice) draws solid and on top; "ring" (a domain
        # outline) draws dashed and beneath.
        for item in paths:
            solid = item["kind"] == "line"
            for seg in item["paths"]:
                ax.plot(
                    seg[:, 0],
                    seg[:, 1],
                    transform=proj,
                    color=color,
                    lw=1.8 if solid else 1.0,
                    ls="-" if solid else linestyle,
                    zorder=5 if solid else 4,
                )
        if not keyed_here:
            continue
        if points:
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="",
                    marker=marker,
                    markersize=8,
                    color=color,
                    markeredgecolor="white",
                    label=label,
                )
            )
        else:
            # one entry per group: a group that drew a solid line reads as a solid
            # line, whatever else (a dashed ring) it also drew
            any_solid = any(i["kind"] == "line" for i in paths) or (
                bool(extents) and linestyle == "-"
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="-" if any_solid else linestyle,
                    lw=1.8 if any_solid else 1.0,
                    color=color,
                    label=label,
                )
            )
    if anchors:
        _draw_location_labels(
            ax, anchors, fontsize=annot_fontsize, annot_kwargs=annot_kwargs
        )
    return handles


def _draw_location_legend(ax, handles, *, fontsize, legend_kwargs=None) -> None:
    """Draw the framed featureType key of a ``locations`` map or a field map overlay.

    Framed, unlike the series default: this key floats over a map, and unbacked text
    over coastlines and extent boxes is unreadable.

    An explicit corner, not matplotlib's axes default ``loc="best"``: "best" scores
    every artist on the axes, and for the field's mesh that is one cartopy transform per
    grid cell on every layout pass -- minutes for a basin-scale grid. ``legend_kwargs``
    can still name another corner.
    """
    if not handles:
        return
    ax.legend(
        handles=handles,
        **_merged(
            {
                "loc": "upper right",
                "frameon": True,
                "framealpha": 0.85,
                "edgecolor": "0.6",
                "fontsize": fontsize,
            },
            legend_kwargs,
        ),
    )


def locations(
    items,
    *,
    title: str | None = None,
    extent: tuple[float, float, float, float] | None = None,
    legend: bool | str = True,
    marker_size: float = 80.0,
    colors: str | Sequence[str] | Mapping[str, str] | None = None,
    tiles: str | bool | None = None,
    save: str | Path | None = None,
    figsize: tuple[float, float] | None = None,
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
    font_scale: float = 1.0,
    title_kwargs: dict[str, Any] | None = None,
    gridline_kwargs: dict[str, Any] | None = None,
    tick_label_kwargs: dict[str, Any] | None = None,
    legend_kwargs: dict[str, Any] | None = None,
    annot_kwargs: dict[str, Any] | None = None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
):
    """Map where things sit: markers for points, dashed boxes for extents and
    domains, solid lines for selection slices.

    Items come from :func:`ocean_metrics.plot.locations.build_items` (pure catalog
    metadata) and/or :func:`ocean_metrics.plot.map_locations.build_map_items` (a
    plotted selection) — no field, no colormap and no colorbar either way; colour
    keys the item's ``featureType`` instead, off the shared constants,
    :func:`~ocean_metrics.plot.locations.style_for` and
    :func:`~ocean_metrics.plot.locations.legend_groups` in
    :mod:`ocean_metrics.plot.locations`, and the legend is the key to it. A selection
    the user gave a ``label=`` is the exception: it keys that label, in a colour of
    its own, rather than joining the shared ``"selection"`` entry.

    ``colors`` overrides those colours: a string colours every selection group, a list
    replaces the selection palette (cycling), and a ``{legend label: colour}`` dict pins
    only the groups it names -- featureTypes and ``"domain"`` included (see
    :func:`~ocean_metrics.plot.locations.legend_groups`). Shapes and legend handles take
    the same colour; ``legend_kwargs={"labelcolor": "linecolor"}`` also colours the
    legend text to match.

    ``legend`` is ``True`` (the framed key), ``False`` or ``"annotate"``: each
    *labelled selection* (a ``label=`` on a Field/Comparison) is named in place instead
    -- beside a point, over a box's top edge, at a transect's far end -- in its own
    colour with a white halo, and the framed key keeps only the groups with no name to
    write (catalog featureTypes, the unlabelled selections, ``domain``), vanishing
    when there are none. ``annot_kwargs`` (``Axes.annotate`` keywords, e.g.
    ``{"color": "k", "fontsize": 9}``) restyles those names.

    ``extent`` is ``(lon_min, lat_min, lon_max, lat_max)`` — the same bbox shape
    ``find(bbox=...)`` takes — and defaults to a frame around every item (set by
    :func:`~ocean_metrics.plot.map_locations.map_locations`). ``tiles`` is accepted
    so ``renderer="both"`` can pass one set of options, but web tiles are the
    interactive renderer's; here it warns and draws the usual coastline basemap.

    ``coastline_resolution``/``land`` pick that basemap's coastline/land dataset and
    the land fill's visibility — see :func:`field_row`'s docstring.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    from ocean_metrics.plot.proj_check import warn_projection_skew

    warn_projection_skew()
    _warn_if_interactive_only(None, None, tiles)

    if extent is None:
        from ocean_metrics.plot.locations import _default_extent

        extent = _default_extent(items)
    lon0, lat0, lon1, lat1 = (float(v) for v in extent)

    stretch = _lat_stretch(lat0, lat1)
    aspect = max(lon1 - lon0, 1e-6) / max(lat1 - lat0, 1e-6) / stretch
    canvas = resolve_canvas(size, zoom)
    if figsize is None:
        # one panel, no colorbar: the facet fraction (a shared-bar grid's) is the
        # closest existing answer to "the map keeps nearly the whole cell"
        figsize = auto_figsize(
            aspect,
            nrows=1,
            ncols=1,
            canvas=canvas,
            font_scale=font_scale,
            panel_w_fraction=FACET_PANEL_W_FRACTION,
        )
    scale = type_scale(figsize, ncols=1, nrows=1, font_scale=font_scale)

    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(
        figsize=figsize, subplot_kw={"projection": proj}, layout="constrained"
    )
    if (lon0, lat0, lon1, lat1) == (-180.0, -90.0, 180.0, 90.0):
        ax.set_global()
    else:
        ax.set_extent((lon0, lon1, lat0, lat1), crs=proj)
    _true_shape(ax, stretch)
    _basemap(
        ax,
        gridline_kwargs=_merged(DEFAULT_GRIDLINE_KWARGS, gridline_kwargs),
        tick_label_kwargs=_merged(
            {**DEFAULT_TICK_LABEL_KWARGS, "size": scale["tick_label"]},
            tick_label_kwargs,
        ),
        coastline_resolution=coastline_resolution,
        land=land,
    )

    from ocean_metrics.plot.locations import resolve_location_legend

    legend = resolve_location_legend(legend)
    handles = _draw_location_items(
        ax,
        items,
        proj=proj,
        marker_size=marker_size,
        colors=colors,
        annotate=legend == "annotate",
        annot_fontsize=scale["legend"],
        annot_kwargs=annot_kwargs,
    )

    if legend:
        _draw_location_legend(
            ax, handles, fontsize=scale["legend"], legend_kwargs=legend_kwargs
        )
    ax.set_title(
        title or "",
        **_merged({**DEFAULT_TITLE_KWARGS, "fontsize": scale["title"]}, title_kwargs),
    )
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _nested_owner(key: str) -> str | None:
    """Which ``*_kwargs`` dict ``key`` belongs inside, if any.

    Styling here lives in nested dicts, so a plausible-looking option can be real and
    still be wrong at the top level — ``label_size`` is a colorbar key, not a
    ``field_grid`` parameter.

    A name that *is* a top-level parameter is never redirected, even when a nested dict
    happens to use the same key. ``size`` is both the canvas parameter and
    ``tick_label_kwargs``' font-size key, so without this check the interactive renderer
    told callers that ``size="slide"`` belonged inside ``tick_label_kwargs``.
    """
    if key in _top_level_options():
        return None
    for name, defaults in _NESTED_KWARGS.items():
        if key in defaults:
            return name
    # colorbar_kwargs additionally forwards any label_*/tick_* key it is handed, so
    # those never appear in the defaults but are still colorbar options.
    if key.startswith(("label_", "tick_")):
        return "colorbar_kwargs"
    return None


@functools.cache
def _top_level_options() -> frozenset[str]:
    """Every keyword a top-level family accepts directly, rather than inside a dict.

    Read off the signatures rather than listed, so adding a parameter cannot leave this
    behind — which is exactly how ``size`` came to be misreported as a nested key.
    """
    import inspect

    return frozenset(
        name
        for fn in (
            field_row,
            field_grid,
            field_facet,
            series,
            section,
            section_grid,
            section_row,
            section_row_grid,
            cross,
            profile,
            skill_map,
            locations,
            time_depth,
            time_depth_row,
            xy,
        )
        for name in inspect.signature(fn).parameters
    )


def _check_options(fn, opts, *, name: str | None = None) -> None:
    """Reject unknown options with an error that says where they belong.

    Python's own ``TypeError: field_grid() got an unexpected keyword argument
    'label_size'`` names the key and stops there, which does not help when the key is a
    valid option one level down. ``name`` is what to call the caller's entry point in
    the message when that is not ``fn`` itself -- an ``XY`` plot is built by ``xy`` but
    called as ``XY.plot()``.
    """
    import inspect

    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return  # the function takes **kwargs; nothing is "unexpected"
    unknown = [k for k in opts if k not in params]
    if not unknown:
        return

    shown = name or fn.__name__
    lines = []
    for key in sorted(unknown):
        owner = _nested_owner(key)
        if key == "secondary_y" and fn.__name__ == "profile":
            # secondary_y is a real option -- of series, not profile -- so
            # _nested_owner (which only redirects into *_kwargs dicts) has
            # nothing to say about it; name the actual spelling instead.
            lines.append(
                "  'secondary_y' is not an option of profile() -- a profile's "
                "value axis is x (depth is y), so its twin is secondary_x"
            )
        elif key in ("rows", "cols") and fn.__name__ == "time_depth":
            # rows=/cols= are real options -- of time_depth_grid, not the
            # single-panel time_depth this spec resolved to -- so there is
            # nothing to facet: a lone panel has no other panels to arrange
            # into a grid.
            lines.append(
                f"  {key!r} needs several panels to facet -- this FieldSet has "
                "a single time_depth panel, so there is no grid to arrange"
            )
        elif owner:
            lines.append(
                f"  {key!r} goes inside {owner}, e.g. {owner}={{{key!r}: ...}}"
            )
        else:
            lines.append(f"  {key!r} is not an option of {shown}()")
    accepted = ", ".join(sorted(k for k in params if not k.startswith("_")))
    raise UnusableOptions(
        f"{shown}() got {len(unknown)} unusable option"
        f"{'' if len(unknown) == 1 else 's'}:\n"
        + "\n".join(lines)
        + f"\n\n{shown}() accepts: {accepted}",
        tuple(sorted(unknown)),
    )


def render(spec, **kwargs: Any):
    """Draw a :class:`~ocean_metrics.plot.spec.PlotSpec` with matplotlib.

    Dispatches on ``spec.family``; ``spec.options`` are merged with any keyword
    arguments, with the explicit keywords winning. The figure is detached from
    pyplot's registry before being returned, so it renders once (via the
    returned object) rather than twice (once from pyplot's own end-of-cell
    auto-show, once from the returned object) -- matching the holoviews
    renderer, which never had a stateful figure pool to auto-show from in the
    first place.
    """
    result = _render(spec, **kwargs)
    _detach_from_pyplot(result)
    return result


def _detach_from_pyplot(result: Any) -> None:
    """Remove ``result``'s figure from pyplot's registry of open figures.

    Deliberately *not* ``plt.close(fig)``: that also strips the figure down to
    a bare, backend-less canvas (``Figure._set_base_canvas``), which breaks
    anything downstream that still wants to draw or measure it (``fig.
    canvas.get_renderer()``, ``tight_layout``, ...). Popping it out of
    pyplot's own bookkeeping is enough to stop the inline backend from
    auto-showing it a second time -- the figure and its real canvas are left
    fully intact, so it's still modifiable, ``fig.savefig(...)`` still works,
    and ``display(fig)`` still shows it on request.
    """
    from matplotlib._pylab_helpers import Gcf
    from matplotlib.figure import Figure

    if isinstance(result, Figure):
        fig = result
    else:
        # FuncAnimation (the movie families) only exposes the figure as the
        # private ``_fig``; fall back to a public ``figure`` for anything else.
        fig = getattr(result, "_fig", None) or getattr(result, "figure", None)
    if not isinstance(fig, Figure):
        return
    manager = next((m for m in Gcf.figs.values() if m.canvas.figure is fig), None)
    if manager is not None:
        Gcf.figs.pop(manager.num, None)


def _render(spec, **kwargs: Any):
    """Draw a :class:`~ocean_metrics.plot.spec.PlotSpec` with matplotlib.

    Dispatches on ``spec.family``; ``spec.options`` are merged with any keyword
    arguments, with the explicit keywords winning.
    """
    from ocean_metrics.plot.metrics_series import metrics_series
    from ocean_metrics.plot.portrait import portrait
    from ocean_metrics.plot.summary import paired, target, taylor

    opts = {**spec.options, **kwargs}
    family = spec.family

    if family == "field_grid":
        _check_options(field_grid, opts)
    elif family == "field_row":
        _check_options(field_row, opts)
    elif family == "field_facet":
        _check_options(field_facet, opts)
    elif family == "field_map_grid":
        _check_options(field_map_grid, opts)
    elif family == "field_movie":
        _check_options(field_movie, opts)
    elif family == "facet_movie":
        _check_options(facet_movie, opts)
    elif family == "series":
        _check_options(series, opts)
    elif family == "section":
        _check_options(section_grid if len(spec.items) > 1 else section, opts)
    elif family == "section_row":
        _check_options(
            section_row_grid
            if len(spec.items) > 1 or opts.get("panels") == "difference"
            else section_row,
            opts,
        )
    elif family == "cross":
        _check_options(cross, opts)
    elif family == "time_depth":
        _check_options(time_depth_grid if len(spec.items) > 1 else time_depth, opts)
    elif family == "time_depth_row":
        _check_options(
            time_depth_row_grid if len(spec.items) > 1 else time_depth_row, opts
        )
    elif family == "profile":
        _check_options(profile, opts)
    elif family == "XY":
        _check_options(xy, opts, name="XY.plot")
    elif family == "skill_map":
        _check_options(skill_map, opts)
    elif family == "locations":
        _check_options(locations, opts)
    elif family == "portrait":
        _check_options(portrait, opts)
    elif family == "metrics_series":
        _check_options(metrics_series, opts)

    if family == "field_facet":
        item = spec.single
        return field_facet(
            item["field"],
            facet_dim=item.get("facet_dim"),
            row_dim=item.get("row_dim"),
            units=item.get("units"),
            standard_name=item.get("standard_name"),
            depth=item.get("depth"),
            label=item.get("label"),
            # An item with no "time" key at all (any hand-built item predating
            # this key, e.g. a direct PlotSpec in a test) falls back to
            # field_facet's own coordinate-derived default rather than being
            # made to say nothing -- only an item that *names* "time" (even as
            # None, for a still-standing facet axis) overrides it.
            time=item.get("time", _TIME_NOT_GIVEN),
            contour=item.get("contour"),
            **opts,
        )
    if family == "facet_movie":
        # the same item field_facet takes, played rather than laid out. `row_dim` is
        # deliberately not passed on: a movie has one axis to play, and a second facet
        # axis would have to become panels, which is what field_facet is for.
        item = spec.single
        return facet_movie(
            item["field"],
            facet_dim=item.get("facet_dim"),
            units=item.get("units"),
            standard_name=item.get("standard_name"),
            **opts,
        )
    if family == "field_row":
        item = spec.single
        return field_row(
            item["aligned"],
            units=item.get("units"),
            standard_name=item.get("standard_name"),
            depth=item.get("depth"),
            time=item.get("time"),
            region=item.get("region"),
            metrics=item.get("metrics"),
            contour=item.get("contour"),
            **opts,
        )
    if family == "skill_map":
        return skill_map(spec.items, **opts)
    if family == "field_map_grid":
        return field_map_grid(spec.items, **opts)
    if family == "locations":
        return locations(spec.items, **opts)
    if family == "field_grid":
        return field_grid(spec.items, **opts)
    if family == "field_movie":
        return field_movie(spec.items, **opts)
    if family == "series":
        return series(spec.items, **opts)
    if family == "profile":
        return profile(spec.items, **opts)
    if family == "XY":
        return xy(spec.items, **opts)
    if family == "section":
        if len(spec.items) > 1:
            return section_grid(spec.items, **opts)
        item = spec.single
        return section(
            item["field"],
            units=item.get("units"),
            standard_name=item.get("standard_name"),
            depth=item.get("depth"),
            label=item.get("label"),
            contour=item.get("contour"),
            **opts,
        )
    if family == "section_row":
        # a lone comparison asking for panels="difference" is a one-panel grid
        if len(spec.items) > 1 or opts.get("panels") == "difference":
            return section_row_grid(spec.items, **opts)
        item = spec.single
        return section_row(
            item["aligned"],
            units=item.get("units"),
            standard_name=item.get("standard_name"),
            depth=item.get("depth"),
            time=item.get("time"),
            metrics=item.get("metrics"),
            contour=item.get("contour"),
            cast_labels=item.get("cast_labels"),
            seafloor=item.get("seafloor"),
            cast_fill=item.get("cast_fill", False),
            **opts,
        )
    if family == "cross":
        return cross(spec.items, **opts)
    if family == "time_depth":
        if len(spec.items) > 1:
            return time_depth_grid(spec.items, **opts)
        item = spec.single
        return time_depth(
            item["field"],
            units=item.get("units"),
            standard_name=item.get("standard_name"),
            label=item.get("label"),
            **opts,
        )
    if family == "time_depth_row":
        if len(spec.items) > 1:
            return time_depth_row_grid(spec.items, **opts)
        item = spec.single
        return time_depth_row(
            item["aligned"],
            units=item.get("units"),
            standard_name=item.get("standard_name"),
            depth=item.get("depth"),
            time=item.get("time"),
            metrics=item.get("metrics"),
            **opts,
        )
    if family in ("taylor", "target", "paired", "portrait", "metrics_series"):
        # summary families work from metric records, which the spec carries per item
        summary_fns = {
            "taylor": taylor,
            "target": target,
            "paired": paired,
            "portrait": portrait,
            "metrics_series": metrics_series,
        }
        return summary_fns[family]([_Record(i) for i in spec.items], **opts)
    raise NotImplementedError(f"matplotlib renderer: family {family!r} not implemented")


class _Record:
    """Adapt a spec item to the ``.metrics()``/``.label``/``.units``/``.statistic``
    interface summaries need.
    """

    def __init__(self, item: dict[str, Any]):
        self._item = item

    def metrics(self) -> dict[str, Any]:
        return self._item.get("metrics", {})

    @property
    def label(self):
        return self._item.get("label")

    @property
    def units(self):
        return self._item.get("units")

    @property
    def statistic(self):
        return self._item.get("statistic")


register_renderer("matplotlib", render)
