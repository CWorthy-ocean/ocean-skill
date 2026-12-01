"""Composition for the ``series`` family: items in, a fully resolved layout out.

The two renderers must not disagree about anything except the drawing call itself, so
everything decidable is decided here: which comparisons share a panel, which line gets
which colour and dash (via :mod:`ocean_metrics.plot.style`), what each panel's title and
axis labels say, what the statistics box reads and which corner it goes in. A renderer
then walks :class:`Layout` and draws.

Composition follows the bounded rule the plot taxonomy fixed: an *intrinsic* overlay
(the lanes of a comparison share one panel — that is what a line comparison is), plus
``rows=``/``cols=`` (either, or both together for a genuine grid), plus at most one
``secondary_y``. The defaults resolve the common cases without being asked:

===================  ==================================================================
one variable         one panel, every source overlaid
two variables        one panel, the second on a right-hand y axis (``secondary_y``)
three or more        one row per variable, sources overlaid within each
both rows= and cols=  a genuine grid, one panel per (row, column) combination
===================  ==================================================================
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ocean_metrics import _stacklevel
from ocean_metrics.plot import _titles
from ocean_metrics.plot import style as _style
from ocean_metrics.plot._statistic import statistic_of, units_text

__all__ = [
    "HIGHLIGHT_ALPHA",
    "Highlight",
    "HighlightSpan",
    "Layout",
    "Panel",
    "compose",
    "corner_placement",
    "highlight_spans",
    "item_roles",
    "line_specs",
    "normalize_highlight",
    "panel_title",
    "remap_line_labels",
    "time_values",
    "top_row_panels",
    "value_span",
]

#: Beyond this many panels a series figure is unreadable at page width, and beyond this
#: many lines a panel is a thicket. Both warn and draw anyway — the caller may be
#: exporting at ``size="free"`` and know exactly what they are asking for.
PANEL_CAP = 6
LINE_CAP = 8

#: How many comparisons a statistics box can carry before it is a table sitting on a
#: figure. Past this the box is dropped, with a warning pointing at the metrics CSV.
METRICS_BOX_MAX_ROWS = 3

#: Corners a statistics box may occupy, in the order ties are broken.
CORNERS = ("upper left", "upper right", "lower left", "lower right")

#: Fraction of the axes a corner box occupies, for deciding which corner is emptiest.
_CORNER_W, _CORNER_H = 0.28, 0.34

#: Non-corner placements ``legend=`` accepts, on top of a bare bool.
_LEGEND_PLACEMENTS = ("off", "auto", "below", "right")


def _normalize_legend(legend: bool | str) -> str:
    """Return the placement ``legend=`` asked for: ``_LEGEND_PLACEMENTS`` or a corner.

    ``True``/``False`` keep their familiar meaning (``"auto"``/``"off"``). A string
    picks something more specific: ``"below"``/``"right"`` force one combined key
    outside the axes regardless of whether the panels' labels agree, and a corner
    name (:data:`CORNERS`) forces every panel's own key into that corner instead of
    wherever :func:`free_corners` would otherwise put it.
    """
    if legend is False:
        return "off"
    if legend is True:
        return "auto"
    if isinstance(legend, str):
        normalized = legend.strip().lower()
        if normalized in _LEGEND_PLACEMENTS or normalized in CORNERS:
            return normalized
    raise ValueError(
        f"legend={legend!r} is not a placement this family knows; expected True, "
        f"False, 'below', 'right', or a corner ({', '.join(CORNERS)})."
    )


def remap_line_labels(styled, all_specs, line_labels):
    """Override every line's legend label from an explicit list.

    Shared by :mod:`series` and :mod:`profile` so the two cannot disagree on the
    UX. ``line_labels=None`` returns ``styled`` unchanged. Otherwise one label is
    expected per legend entry, in first-appearance draw order across
    ``all_specs`` (items in their given order, reference before test within an
    item) -- the same order a reader meets them, panel by panel. The wrong
    count raises a copy-pasteable ``ValueError`` listing what draws today.
    """
    if line_labels is None:
        return styled
    seen: dict[str, None] = {}
    for spec in all_specs:
        seen.setdefault(styled[(spec.item, spec.role)].label, None)
    current = list(seen)
    line_labels = list(line_labels)
    if len(line_labels) != len(current):
        listing = "\n".join(f"  {i + 1}. {label!r}" for i, label in enumerate(current))
        raise ValueError(
            f"line_labels needs one label per legend entry -- this figure draws "
            f"{len(current)}:\n{listing}\ngot {len(line_labels)}. Copy the list "
            "above, edit the text, and pass it back in the same order."
        )
    remap = dict(zip(current, line_labels, strict=True))
    return {key: replace(line, label=remap[line.label]) for key, line in styled.items()}


def corner_placement(
    legend_placement: str, ranked: list[str], metrics_loc: str
) -> tuple[str, str]:
    """``(metrics_corner, legend_corner)`` for one panel.

    The box takes the emptiest corner and the legend the next emptiest, so the two
    cannot land on top of each other however the data happens to run -- a forced
    corner (``legend_placement`` itself a corner name) still gets this treatment: the
    box simply is not offered that corner, so the two still cannot collide. Shared by
    :mod:`series` and :mod:`profile`.
    """
    forced_corner = legend_placement if legend_placement in CORNERS else None
    if metrics_loc == "auto":
        free = next((c for c in ranked if c != forced_corner), ranked[0])
    else:
        free = metrics_loc
    legend_at = forced_corner or next((c for c in ranked if c != free), CORNERS[1])
    return free, legend_at


@dataclass(frozen=True)
class Panel:
    """One drawn panel: its lines, its labelling, and its statistics box."""

    title: str
    ylabel: str
    lines: tuple[_style.StyledLine, ...]
    #: A panel's own x label, for a family whose x is not the figure-wide
    #: :attr:`Layout.xlabel` -- :mod:`ocean_metrics.plot.profile` sets this to the
    #: variable's own value label; ``series`` leaves it ``None`` and every panel
    #: shares :attr:`Layout.xlabel` ("time") instead.
    xlabel: str | None = None
    secondary: tuple[_style.StyledLine, ...] = ()
    secondary_ylabel: str | None = None
    #: Set only for a twin-axis panel, and only when every line on that axis shares one
    #: colour — that is the one case where a label can honestly say "this is my axis".
    ylabel_color: str | None = None
    secondary_ylabel_color: str | None = None
    #: The ``xlabel`` counterparts of the three fields above -- set only by the
    #: profile family, whose value axis is x (depth is y), so its twin is a top
    #: x axis rather than series' right-hand y axis.
    secondary_xlabel: str | None = None
    xlabel_color: str | None = None
    secondary_xlabel_color: str | None = None
    residual: tuple[_style.StyledLine, ...] = ()
    metrics_text: str = ""
    metrics_corner: str = "upper left"
    legend_corner: str = "upper right"
    #: Extra room, as a fraction of the data's own span, the value axis is stretched
    #: by above the top of the data so the statistics box and the key sit in clear
    #: space rather than on the lines (see :func:`overlay_plan`). ``0.0`` leaves the
    #: axis exactly as the renderer would have drawn it. The corners above are the top
    #: two when this is set. A twin axis is stretched by the same fraction.
    headroom: float = 0.0
    #: True for an empty cell in a two-axis ``rows=``×``cols=`` grid (see
    #: :func:`facet_grid`) -- a (row, column) combination nothing matched (a
    #: variable missing one of the periods another one has, say). Every other
    #: field is left at its default (no lines, no title); a renderer hides
    #: such a panel's axes rather than drawing an empty one, the same way a
    #: grid wider than its panel count already hides its trailing cells.
    blank: bool = False
    #: Bands ``highlight=`` shades behind this panel's lines, already resolved to this
    #: panel's own x values (see :func:`highlight_spans`); empty without ``highlight=``.
    highlight_spans: tuple[HighlightSpan, ...] = ()


@dataclass(frozen=True)
class Layout:
    """Everything a renderer needs to draw a ``series`` figure."""

    panels: tuple[Panel, ...] = ()
    nrows: int = 1
    ncols: int = 1
    legend_labels: tuple[str, ...] = ()
    shared_legend: bool = True
    #: One of ``"auto"`` (today's rule: combined below when every panel shares its
    #: labels, else one key per panel), ``"off"``, ``"below"`` or ``"right"`` (a
    #: combined key forced regardless of :attr:`shared_legend`), or ``"corner"`` -- a
    #: corner was forced, already baked into every :attr:`Panel.legend_corner`, so a
    #: renderer draws it exactly like the ``"auto"`` per-panel path *without* also
    #: running "auto"'s own shared-labels check, which could otherwise combine the
    #: panels anyway and override the very corner the caller asked for.
    legend_placement: str = "auto"
    residual: bool = False
    xlabel: str = "time"
    #: Whether the x axis is real dates (``True``) or a bare integer groupby index
    #: -- ``month``/``year``/... left standing by ``aggregate={"time":
    #: {"groupby": ...}}`` (``False``). A renderer reads this instead of assuming
    #: dates: a date locator/formatter applied to integer months would read them
    #: as days since 1970. See :func:`date_axis_of`.
    date_axis: bool = True
    #: ``((position, label), ...)`` a renderer installs as fixed x ticks instead
    #: of its own locator -- set only for a ``month`` groupby axis (``Jan``..
    #: ``Dec``, the same spelling
    #: :func:`ocean_metrics.plot.matplotlib_renderer.facet_labels` gives a month
    #: facet), ``None`` for every other axis (a date axis, or a plain groupby
    #: like ``year`` left to the renderer's own numeric locator). See
    #: :func:`groupby_ticks`.
    xticks: tuple[tuple[float, str], ...] | None = None
    options: dict[str, Any] = field(default_factory=dict)


def grid_shape(
    n: int, *, as_columns: bool, ncols: int | None = None, nrows: int | None = None
) -> tuple[int, int]:
    """Return ``(nrows, ncols)`` for ``n`` panels, shared by :mod:`series` and
    :mod:`profile` so the two families cannot pick different wraps.

    Leaving both ``ncols`` and ``nrows`` unset reproduces today's behaviour exactly: a
    single row (``as_columns``) or a single column. Giving either wraps the panels
    row-major into a rectangular grid, hiding any leftover cells; ``nrows`` is a bound,
    not a fixed count -- the row count actually used is whatever ``ncols`` needs, so
    giving both never charges for a fully blank row.
    """
    if ncols is None and nrows is None:
        return (1, n) if as_columns else (n, 1)
    if ncols is not None and nrows is not None and int(ncols) * int(nrows) < n:
        raise ValueError(
            f"ncols={ncols} x nrows={nrows} holds {int(ncols) * int(nrows)} panels "
            f"but this figure has {n}; raise one of them, or drop the other so it is "
            "derived automatically."
        )
    if ncols is None:
        ncols = -(-n // max(int(nrows), 1))
    ncols = max(int(ncols), 1)
    return -(-n // ncols), ncols


def facet_grid(indexed, row_key, col_key):
    """Cross a ``rows=``×``cols=`` pair of facet keys into a row-major grid of
    cells -- shared so a family wanting a genuine two-axis facet (only
    :mod:`ocean_metrics.plot.profile` does today) does not invent its own
    cross-product bookkeeping, and any later adopter (:mod:`ocean_metrics.plot.series`
    included) draws the same grid the same way.

    ``indexed`` is the family's own ``list(enumerate(items))`` -- the shape its
    existing one-facet grouping already builds. ``row_key``/``col_key`` are
    called as ``key(index, item)`` (the same two arguments a family's own
    ``_group_key(item, by, index)`` takes, so ``comparison`` -- keyed on the
    index -- still works as a grid axis) and return the value that item
    belongs to on that axis.

    Row and column values are ordered by first appearance in ``indexed`` --
    the same rule a single facet's own grouping already follows (a ``dict``'s
    insertion order), so a chronological key (a groupby month/season, a
    resample period) comes out in the data's own order with no separate
    sorting step, exactly as it does faceted on one axis alone.

    Returns ``(cells, row_values, col_values)``: ``cells`` is a flat,
    row-major list of length ``len(row_values) * len(col_values)`` -- row
    outer, column inner, so ``cells[r * len(col_values) + c]`` is the
    ``(row_values[r], col_values[c])`` cell -- each holding the ``(index,
    item)`` pairs that landed there, or an empty list for a cell nothing
    matched (a variable missing one of the months another one has, say). A
    caller draws an empty list as a blank panel (see :attr:`Panel.blank`)
    rather than skipping it, so the flat list stays aligned to the grid every
    renderer already wraps by ``ncols``.
    """
    row_values: list = []
    col_values: list = []
    cell_map: dict[tuple, list] = {}
    for index, item in indexed:
        r, c = row_key(index, item), col_key(index, item)
        if r not in row_values:
            row_values.append(r)
        if c not in col_values:
            col_values.append(c)
        cell_map.setdefault((r, c), []).append((index, item))
    cells = [cell_map.get((r, c), []) for r in row_values for c in col_values]
    return cells, row_values, col_values


def value_span(arrays, *, lim: tuple[float, float] | None = None) -> tuple:
    """``(lo, hi)`` across every array in ``arrays``; ``lim`` overrides.

    The plain (non-inverted) counterpart of
    :func:`ocean_metrics.plot.profile.depth_range`, used by the interactive renderer
    only (matplotlib gets this for free from ``plt.subplots(sharex=, sharey=)``'s
    own autoscale-together): a series' time or value axis, or a profile's value
    axis. A real date axis (``datetime64``) compares and concatenates the same
    way a plain numeric one does, so one implementation covers both; a
    single-instant/single-value span is widened by one unit so the axis has a
    real range to draw.
    """
    if lim is not None:
        return float(lim[0]), float(lim[1])
    arrays = [np.asarray(a) for a in arrays if len(a)]
    if not arrays:
        return 0.0, 1.0
    combined = np.concatenate(arrays)
    is_datetime = np.issubdtype(combined.dtype, np.datetime64)
    finite = (
        combined[~np.isnat(combined)]
        if is_datetime
        else combined[np.isfinite(combined)]
    )
    if not finite.size:
        return 0.0, 1.0
    lo, hi = finite.min(), finite.max()
    if lo == hi:
        hi = lo + (np.timedelta64(1, "D") if is_datetime else 1.0)
    return lo, hi


def time_values(da):
    """Return ``da``'s time coordinate as something both renderers can plot.

    A ROMS run on a 360-day calendar carries ``cftime`` objects, which matplotlib can
    only draw with ``nc-time-axis`` installed and bokeh cannot draw at all. Converting
    where the calendar allows keeps those runs plottable; where it does not, saying so
    beats matplotlib's own message, which names neither the calendar nor the fix.
    """
    index = da.indexes.get(str(da.dims[0])) if da.dims else None
    if index is None:
        return np.asarray(da.coords[str(da.dims[0])].values)
    if type(index).__name__ == "CFTimeIndex":
        try:
            return np.asarray(index.to_datetimeindex())
        except Exception as exc:  # a 360-day or all-leap calendar cannot be converted
            raise ValueError(
                "this time axis uses a "
                f"{getattr(index[0], 'calendar', 'non-standard')} calendar, which "
                "cannot be drawn on a real-date axis. Resample or "
                "reindex it onto real dates first, or install nc-time-axis for the "
                "static renderer (bokeh cannot draw cftime at all)."
            ) from exc
    return np.asarray(index)


def date_axis_of(da) -> bool:
    """Whether ``da``'s line dimension is real dates rather than a groupby index.

    True for a ``cftime``/``datetime64`` time axis (a plain reduction, a
    ``resample``, or no time aggregate at all -- resampling keeps the dim's own
    name and dtype, see :func:`ocean_metrics.operators._reduce_dim`). False for the
    bare integer index a ``groupby`` leaves behind (``month``, ``year``, ...) --
    see :func:`ocean_metrics.operators.time_axis_dim` for how that dimension still
    gets read as "time" upstream, in :attr:`ocean_metrics.field.Field.family`, even
    though it draws on a different kind of axis than a real date does.
    """
    dim = str(da.dims[0])
    index = da.indexes.get(dim)
    if index is not None and type(index).__name__ == "CFTimeIndex":
        return True
    coord = da.coords.get(dim)
    return coord is None or np.issubdtype(coord.dtype, np.datetime64)


def groupby_ticks(dim: str, values) -> tuple[tuple[float, str], ...] | None:
    """Fixed ``(position, label)`` ticks for a groupby axis, or ``None`` for the
    plain-numeric case.

    Only ``month`` gets a spelled-out label (``Jan``..``Dec``) -- the same
    precedent :func:`ocean_metrics.plot.matplotlib_renderer.facet_labels` sets for
    a month facet or movie frame. Every other groupby dim (``year``, ``hour``,
    ``dayofyear``, ...) draws its own integer values on a plain numeric axis
    instead, so this returns ``None`` and a renderer leaves it to its own
    locator. The single place both renderers read this decision from, so a
    month axis cannot read ``Jan``..``Dec`` in one and ``1``..``12`` in the
    other.
    """
    if dim != "month":
        return None
    uniq = sorted({int(v) for v in np.asarray(values).ravel().tolist()})
    return tuple((float(v), month_label(v)) for v in uniq)


#: Fill for ``highlight=`` bands, alternating by highlight order. Grey, not hue: the
#: lines drawn over a band already spend the categorical colour cycle on *variable*
#: (see :mod:`ocean_metrics.plot.style`), so a coloured band would read as one more
#: variable, and two neighbouring greys are all that is needed to tell adjacent bands
#: (DJF beside MAM) apart. The alpha keeps lines and markers legible through a band.
HIGHLIGHT_COLORS = ("#d9d9d9", "#bdbdbd")
HIGHLIGHT_ALPHA = 0.4

#: What a single-point record's band spans either side of the point -- an arbitrary
#: but visible width, since there is no neighbour to take a step from.
_LONE_POINT_HALF_BAND = np.timedelta64(12, "h")

#: The keys a ``highlight=`` spec dict may carry: exactly one of the first three picks
#: the stretch, ``color`` is optional. See :func:`normalize_highlight`.
_HIGHLIGHT_WHAT = ("time", "season", "months")
_HIGHLIGHT_KEYS = frozenset((*_HIGHLIGHT_WHAT, "color"))


@dataclass(frozen=True)
class Highlight:
    """One ``highlight=`` entry, validated.

    A label and *either* a time-select form (``time``, anything ``select={"time":
    ...}`` accepts) *or* a month set (``months``, repeated every year).
    """

    label: str
    time: Any = None
    months: tuple[int, ...] | None = None
    color: str | None = None
    #: Set for the seasons the bare ``"seasons"`` shorthand generates: a season the
    #: record never reaches (DJF on an Apr-Nov cruise) is expected there, not a
    #: mistake, so it is skipped without the "selects none" warning a named
    #: highlight gets.
    quiet: bool = False


@dataclass(frozen=True)
class HighlightSpan:
    """One band to shade on one panel, resolved to concrete edges.

    What a renderer draws. A highlight that recurs yearly yields one span per year, all
    labelled.
    """

    start: np.datetime64
    end: np.datetime64
    label: str
    color: str


def _month_name(month: int) -> str:
    import calendar

    return calendar.month_name[month]


def _season_highlights(seasons, *, quiet: bool = False) -> tuple[Highlight, ...]:
    """Expand the ``"seasons"`` shorthand: one month-set highlight per season, by name.

    Refuses seasons that share a month. A generic highlight may overlap another (the
    fills simply stack), but a *seasons* list is read as a partition of the year -- two
    seasons both claiming July would draw the same band twice under two different
    labels, which is a typo far more often than a wish.
    """
    from ocean_metrics import operators

    validated = operators._validate_seasons(seasons)
    owner: dict[int, str] = {}
    for season in validated:
        for month in operators._season_months(season):
            if month in owner:
                raise ValueError(
                    f"highlight seasons {owner[month]!r} and {season!r} both contain "
                    f"{_month_name(month)}; seasons shaded this way must not overlap. "
                    "Use the {label: {'season': ...}} form for overlapping stretches."
                )
            owner[month] = season
    return tuple(
        Highlight(label=s, months=operators._season_months(s), quiet=quiet)
        for s in validated
    )


def _month_set(label: str, months) -> tuple[int, ...]:
    ok = (
        isinstance(months, (list, tuple, set, np.ndarray))
        and len(months) > 0
        and all(
            isinstance(m, (int, np.integer))
            and not isinstance(m, bool)
            and 1 <= m <= 12
            for m in months
        )
    )
    if not ok:
        raise ValueError(
            f"highlight {label!r}: 'months' must be a non-empty list of integers "
            f"1-12, got {months!r}."
        )
    return tuple(sorted({int(m) for m in months}))


def _parse_highlight(label: Any, spec: Any) -> Highlight:
    from ocean_metrics import operators

    label = str(label)
    if isinstance(spec, dict) and set(spec) & _HIGHLIGHT_KEYS:
        # A dict naming any of time/season/months/color is the keyed form; a bare
        # {"min", "max"} dict is a time-select form instead (the YAML spelling of a
        # slice), and the two never share a key, so the split is unambiguous.
        unknown = sorted(str(k) for k in set(spec) - _HIGHLIGHT_KEYS)
        if unknown:
            raise ValueError(
                f"highlight {label!r} has unknown key(s) {unknown}; a spec dict takes "
                "one of 'time', 'season' or 'months', plus an optional 'color'."
            )
        given = [k for k in _HIGHLIGHT_WHAT if k in spec]
        if len(given) != 1:
            raise ValueError(
                f"highlight {label!r} needs exactly one of 'time', 'season' or "
                f"'months'; got {given or 'none of them'}."
            )
        color = spec.get("color")
        if color is not None and not isinstance(color, str):
            raise ValueError(
                f"highlight {label!r}: 'color' must be a string, got {color!r}."
            )
        if "time" in spec:
            return Highlight(label=label, time=spec["time"], color=color)
        if "season" in spec:
            months = operators._season_months(spec["season"])
        else:
            months = _month_set(label, spec["months"])
        return Highlight(label=label, months=months, color=color)
    if isinstance(spec, dict) and not (spec and set(spec) <= {"min", "max"}):
        unknown = sorted(str(k) for k in spec) or ["(empty dict)"]
        raise ValueError(
            f"highlight {label!r} has unknown key(s) {unknown}; use {{'min': .., "
            "'max': ..}} for a time range, or one of 'time', 'season', 'months'."
        )
    return Highlight(label=label, time=spec)


def normalize_highlight(highlight) -> tuple[Highlight, ...]:
    """Validate ``highlight=``; return its entries in draw order (``()`` for ``None``).

    ``"seasons"`` shades :data:`ocean_metrics.operators.DEFAULT_SEASONS`;
    ``{"seasons": [...]}`` shades a custom list (and must be the dict's only key);
    anything else is a ``{label: spec}`` dict, in insertion order. A spec is either a
    time-select form -- whatever ``operators.select(obj, {"time": spec})`` accepts: a
    partial-date string, a ``slice``, a ``{"min", "max"}`` dict or a list -- or
    ``{"season": "AMJ"}`` / ``{"months": [4, 5, 6]}``, a month set repeated every year;
    a dict may also carry ``"time"`` (instead of the bare form) and a ``"color"``.
    ``"seasons"`` is therefore a reserved label.
    """
    if highlight is None:
        return ()
    if isinstance(highlight, str):
        if highlight != "seasons":
            raise ValueError(
                f"highlight={highlight!r} is not a shorthand this family knows; "
                "expected 'seasons', {'seasons': [...]}, or a {label: spec} dict."
            )
        from ocean_metrics import operators

        return _season_highlights(operators.DEFAULT_SEASONS, quiet=True)
    if not isinstance(highlight, dict) or not highlight:
        raise ValueError(
            "highlight= takes 'seasons', {'seasons': [...]}, or a non-empty "
            f"{{label: spec}} dict; got {highlight!r}."
        )
    if "seasons" in highlight:
        extra = sorted(str(k) for k in highlight if k != "seasons")
        if extra:
            raise ValueError(
                "highlight={'seasons': ...} must be the only key, but also got "
                f"{extra}."
            )
        return _season_highlights(highlight["seasons"])
    return tuple(_parse_highlight(label, spec) for label, spec in highlight.items())


def _selected(times, highlight: Highlight) -> np.ndarray:
    """Return, per time in ``times``, whether it is inside ``highlight``.

    A month set is a plain month test. A time-select form goes through
    :func:`ocean_metrics.operators.select` on a probe indexed by ``times`` -- not
    reimplemented -- so a partial date, a slice, a ``{"min", "max"}`` dict or a list
    mean here exactly what they mean in ``select={"time": ...}``. The probe carries
    positions, so the answer is read back as indices rather than by matching times
    (``select`` snaps an instant to its nearest step, so values would not round-trip).
    """
    mask = np.zeros(len(times), dtype=bool)
    if highlight.months is not None:
        months = times.astype("datetime64[M]").astype("int64") % 12 + 1
        return np.isin(months, highlight.months)
    import xarray as xr

    from ocean_metrics import operators

    probe = xr.DataArray(np.arange(len(times)), coords={"time": times}, dims="time")
    try:
        picked = operators.select(probe, {"time": highlight.time})
    except KeyError:
        # select's own "no data within that period" -- an empty selection here, which
        # compose() reports as a warning naming the highlight rather than an error.
        return mask
    mask[np.atleast_1d(picked.values)] = True
    return mask


def highlight_spans(times, highlights) -> tuple[HighlightSpan, ...]:
    """Return the bands ``highlights`` shade over a panel whose lines sit at ``times``.

    The edge rule, in one place so both renderers draw the same bands. The panel's
    x values are the sorted unique union of ``times``; a highlight selects some of
    them, and each maximal run of consecutive selected points is one band. A band
    edge lies *halfway* between a selected point and its unselected neighbour, and
    at either end of the record half a step beyond the end point (``+-12 h`` for a
    one-point record). Monthly means stamped on the 1st therefore sit visibly inside
    their band rather than on its edge, and a band never claims time nearer an
    unselected point than a selected one. A highlight recurring across years (DJF)
    gives one band per run, each carrying the label.

    Bands come back in highlight order (the draw order), coloured by the highlight's
    own ``color`` or else :data:`HIGHLIGHT_COLORS` alternating by position. A
    highlight selecting nothing contributes no band.
    """
    x = np.asarray(times).astype("datetime64[ns]")
    x = np.unique(x[~np.isnat(x)])
    if not x.size or not highlights:
        return ()
    if x.size == 1:
        left, right = x - _LONE_POINT_HALF_BAND, x + _LONE_POINT_HALF_BAND
    else:
        step = np.diff(x)
        mid = x[:-1] + step // 2
        left = np.concatenate([[x[0] - step[0] // 2], mid])
        right = np.concatenate([mid, [x[-1] + step[-1] // 2]])
    spans = []
    for position, highlight in enumerate(highlights):
        flags = np.concatenate([[0], _selected(x, highlight).astype(int), [0]])
        edges = np.diff(flags)
        first = np.flatnonzero(edges == 1)
        last = np.flatnonzero(edges == -1) - 1
        color = highlight.color or HIGHLIGHT_COLORS[position % len(HIGHLIGHT_COLORS)]
        spans.extend(
            HighlightSpan(left[i], right[j], highlight.label, color)
            for i, j in zip(first, last, strict=True)
        )
    return tuple(spans)


def top_row_panels(layout: Layout) -> tuple[int, ...]:
    """Return the indices of panels with no drawn panel above them.

    These carry a ``highlight=`` band's label. Usually the first row; a hidden blank
    cell lets the panel below it inherit the labels, so no column goes unlabelled.
    """
    n, ncols = len(layout.panels), layout.ncols
    return tuple(
        i
        for i in range(n)
        if not layout.panels[i].blank
        and all(layout.panels[j].blank for j in range(i - ncols, -1, -ncols))
    )


def _depth_of(aligned) -> float | None:
    """Return the depth a comparison was made at, if it is a single one."""
    value = aligned.attrs.get("actual_depth")
    if value is None:
        depth = aligned.coords.get("depth")
        if depth is None or depth.dims:
            return None
        value = float(depth)
    return None if value is None else float(value)


def _depth_channel(item: dict[str, Any]) -> float | str | None:
    """Return the depth value a series line's colour/legend/facet should key on.

    A band (``select={"Z": {"min": 0, "max": 5}}``) has no single realized depth to
    read off the aligned data the way :func:`_depth_of` does for a scalar/list
    request -- ``roms.depth_band`` keeps every touched cell standing, thickness-
    weighted, and ``ComparisonSet.average`` pooling several stations' bands together
    drops ``actual_depth`` entirely (see :meth:`ocean_metrics.comparison.Comparison.
    _averaged`). Falling back to :func:`_depth_of` for a band therefore reads as a
    stray mean depth for two bands and ``None`` -- an unlabelled, uncoloured line --
    for a third whose stations happened to average to no single number at all.

    ``item["depth_band"]`` (set by :meth:`~ocean_metrics.comparison.Comparison.
    as_item`, ``None`` for every non-band request) is the band's *range* label
    ("0-5 m"), stable across lanes and across averaging, so a band is grouped and
    coloured by that instead. A scalar/list depth keeps :func:`_depth_of`'s realized
    number -- the nearest real level an observational product actually reports at
    can differ from what was asked for, which the label alone would hide.

    ``item["depth_label"]`` (set by :meth:`ocean_metrics.field.Field._series_items`
    from a vertical coordinate's ``level_labels``) is the third spelling and the
    narrowest: a mixed ``["surface", 100, 200]`` list, whose surface layer carries
    the numeric coordinate ``z = 0`` only because the axis has to stay numeric. The
    realized number would label that line ``"0 m"``; the label ``"surface"`` is
    what was asked for, and since the other levels' labels are the same
    ``"100 m"``/``"200 m"`` the number would have printed, every line in the figure
    is keyed on the same kind of value, so colour and marker still tell them apart.
    A band label wins if both are somehow present: it is the older and more
    specific statement.
    """
    band = item.get("depth_band")
    if band is not None:
        return band
    label = item.get("depth_label")
    return label if label is not None else _depth_of(item["aligned"])


def season_of(aligned) -> str | None:
    """Return the season an item's aligned data was narrowed to, if it is scalar.

    Mirrors :func:`_depth_of`: a surviving ``season`` *dimension* is fanned into
    one item per season before composition ever sees it (see
    :func:`ocean_metrics.plot.profile.fan_season`), leaving each item's own
    ``season`` a scalar coordinate -- the same convention a profile's ``time``
    already follows for one cast.
    """
    season = aligned.coords.get("season")
    if season is None or season.dims:
        return None
    return str(season.values)


def month_of(aligned) -> int | None:
    """Return the month (1-12) an item's aligned data was narrowed to, if scalar.

    Mirrors :func:`season_of`: a surviving ``month`` *dimension* -- when it is
    the one :func:`ocean_metrics.plot.profile.fan_season` fans, an explicit
    ``select={"month": [...]}`` list -- is fanned into one item per month
    before composition ever sees it, leaving each item's own ``month`` a
    scalar coordinate. A scalar ``select={"month": 4}`` reaches here directly,
    with no fan needed at all.
    """
    month = aligned.coords.get("month")
    if month is None or month.dims:
        return None
    return int(month.values)


def month_label(value: int) -> str:
    """``"Apr"`` for month ``4`` -- the one spelling every reader of a month
    value agrees on: :func:`groupby_ticks`'s axis ticks, a profile fan's legend
    entry and panel title (:mod:`ocean_metrics.plot.profile`), and
    :func:`ocean_metrics.plot.matplotlib_renderer.facet_labels`' month facet/frame
    labels all call this rather than spelling ``calendar.month_abbr`` out again.
    """
    import calendar

    return calendar.month_abbr[int(value)]


def item_roles(item: dict[str, Any]) -> tuple[str, ...]:
    """The roles one item draws: ``("value",)`` alone, or ``("reference", "test")``.

    A comparison's aligned pair always carries both of the latter; a single source
    with nothing to compare against carries one variable named ``"value"`` instead
    (see :meth:`ocean_metrics.field.Field._series_items`) — no reference, no
    residual, no statistics box, just the one line.
    """
    if "value" in item["aligned"].data_vars:
        return ("value",)
    return ("reference", "test")


def line_specs(item: dict[str, Any], index: int = 0) -> list[_style.LineSpec]:
    """Return the line(s) one item draws: a lone value, or a reference/test pair.

    ``season``/``spread`` are populated here whenever the aligned data carries
    them, even though a series line does not yet draw a season facet or an
    envelope from them (:mod:`ocean_metrics.plot.profile` is the family that does)
    -- landing the fields now means the profile family's compose logic can stay
    the only thing that reads them, with nothing else to change here later.
    """
    aligned = item["aligned"]
    variable = item.get("standard_name") or item.get("label")
    depth = _depth_channel(item)
    season = season_of(aligned)
    if item_roles(item) == ("value",):
        source = str((item.get("labels") or (item.get("label") or "value",))[0])
        units = item.get("units") or aligned["value"].attrs.get("units")
        units = units_text(units, statistic_of(item)) or units
        return [
            _style.LineSpec(
                role="value",
                source=source,
                variable=variable,
                depth=depth,
                season=season,
                spread=_style.spread_of(aligned, "value", aligned["value"]),
                units=units,
                values=aligned["value"],
                item=index,
            )
        ]
    test_source, reference_source = item.get("labels") or ("test", "reference")
    units = item.get("units") or aligned["reference"].attrs.get("units")
    units = units_text(units, statistic_of(item)) or units
    common = {
        "variable": variable,
        "depth": depth,
        "season": season,
        "units": units,
        "item": index,
    }
    return [
        _style.LineSpec(
            role="reference",
            source=str(reference_source),
            values=aligned["reference"],
            spread=_style.spread_of(aligned, "reference", aligned["reference"]),
            **common,
        ),
        _style.LineSpec(
            role="test",
            source=str(test_source),
            values=aligned["test"],
            spread=_style.spread_of(aligned, "test", aligned["test"]),
            **common,
        ),
    ]


def _group_key(item: dict[str, Any], by: str | None, index: int):
    """Return the value ``item`` is grouped by, for ``rows=``/``cols=``."""
    if by is None:
        return None
    if by in ("variable", "standard_name"):
        return item.get("standard_name") or item.get("label")
    if by in ("source", "test"):
        return (item.get("labels") or ("test", "reference"))[0]
    if by == "reference":
        labels = item.get("labels") or ("test", "reference")
        if len(labels) < 2:
            raise ValueError(
                "cannot facet a series by 'reference': this item has a single "
                "source with nothing compared against it, so there is no "
                "reference side to group by."
            )
        return labels[1]
    if by == "depth":
        return _depth_channel(item)
    if by == "season":
        return season_of(item["aligned"])
    if by == "comparison":
        return index
    raise ValueError(
        f"cannot facet a series by {by!r}; expected one of variable, source, "
        "reference, depth, season, comparison."
    )


def _ylabel(specs) -> str:
    """``"temperature [degC]"`` — the axis label, spelled as the legend spells names."""
    from ocean_metrics.plot.summary import pretty_level

    variables = {s.variable for s in specs if s.variable}
    units = {s.units for s in specs if s.units}
    name = (
        pretty_level("variable", next(iter(variables)))
        if len(variables) == 1
        else "value"
    )
    shown = units_text(next(iter(units))) if len(units) == 1 else ""
    return f"{name} [{shown}]" if shown else name


def _label_color(lines) -> str | None:
    """The one colour every line in ``lines`` shares, or ``None`` when they differ.

    ``None`` leaves the label at the renderer's default: an axis carrying several
    colours (``encode={"color": "source"}``, or several variables stacked on one axis)
    has no single colour to speak for it.
    """
    colors = {line.color for line in lines}
    return next(iter(colors)) if len(colors) == 1 else None


def panel_title(specs, *, varying) -> str:
    """Return a panel title of identity only: what, where, when.

    The statistics live in their own box, per the standing rule that a title says what
    the panel *is*. Anything the legend already distinguishes is left out, so a title
    and a legend never say the same thing twice.
    """
    from ocean_metrics.plot.summary import pretty_level

    parts = []
    variables = {s.variable for s in specs if s.variable}
    if len(variables) == 1:
        parts.append(pretty_level("variable", next(iter(variables))))
    reference = next((s for s in specs if s.role == "reference"), specs[0])
    place = _place_of(reference.values)
    if place:
        parts.append(place)
    period = _period_of(reference.values)
    if period:
        parts.append(period)
    return " · ".join(parts)


def _place_of(da) -> str:
    """``"50.0°N 144.2°W"`` for a station, or ``""`` when there is no position.

    Looked up by :func:`ocean_metrics.align._lon_name`/``_lat_name`` rather than the
    literal ``"lon"``/``"lat"``, so a curvilinear (ROMS) point sampled by
    :func:`ocean_metrics.align.sample_at` — whose scalar coords keep their native
    ``lon_rho``/``lat_rho`` names — still titles its place.

    A box mean (``aggregate={"lat": "mean", "lon": "mean"}``) lands here with
    exactly the same scalar coords a station has — that is the point of it (see
    :func:`ocean_metrics.operators._horizontal_mean`) — but titling it as a place
    would claim a station this is not. ``attrs["region"]`` (set alongside those
    coords) is checked first, so it reads ``"mean over 45–55°N, 165°E–155°W"``
    instead. "mean over" is load-bearing, not decoration: without it the title
    is indistinguishable from a real station's.

    A mean with *no* box (``attrs["spatial_mean"]`` set, no ``region``) is the whole
    domain, and :func:`~ocean_metrics.operators._horizontal_mean` parks its scalar
    lon/lat at the domain's bounding-box midpoint -- on a curvilinear grid that can
    be open ocean far from anything sampled, and on one straddling the dateline a
    spot on the wrong side of the world. That midpoint is bookkeeping, not a place,
    so this reads ``"domain mean"`` and never prints it. When the mean ran along a
    line instead -- the data's lon and lat sit on one shared dimension, as a boundary
    strip's do (``attrs["spatial_mean_extent"]``) -- it reads ``"along-transect mean"``:
    a strip's mean is not the domain's, and a title claiming so misled.
    """
    region = da.attrs.get("region")
    if region is not None:
        from ocean_metrics.comparison import _region_label

        return f"mean over {_region_label(region)}"
    if da.attrs.get("spatial_mean"):
        # a mean along a line (a boundary strip, a section's path) is not a mean over
        # the domain: its lon and lat share one dimension (see
        # :func:`ocean_metrics.operators._horizontal_mean`)
        if da.attrs.get("spatial_mean_extent") == "along-transect":
            return "along-transect mean"
        return "domain mean"

    from ocean_metrics.align import _lat_name, _lon_name

    lon_name, lat_name = _lon_name(da), _lat_name(da)
    if lon_name is None or lat_name is None:
        return ""
    lon, lat = da.coords.get(lon_name), da.coords.get(lat_name)
    if lon is None or lat is None or lon.dims or lat.dims:
        return ""
    return lonlat_label(float(lon), float(lat))


def lonlat_label(lon: float, lat: float) -> str:
    """``"50.0°N 144.2°W"`` -- a position spelled as the panel titles spell a station.

    Factored out of :func:`_place_of` so the other places that name a position (the
    default title of an :meth:`ocean_metrics.extrema.Extremum.series`) read exactly
    like the panel titles under it rather than drifting into a second format. The
    longitude is wrapped to ±180 (``237.2`` reads ``122.8°W``), the way the maps'
    gridline labels spell it.
    """
    from ocean_metrics.plot._geo_labels import wrap_lon

    # wrapped to ±180 whatever the data is stored in, so a 0-360 model's 237.2 reads as
    # the 122.8°W its map gridlines call it
    lon = wrap_lon(lon)
    return (
        f"{abs(lat):.1f}°{'N' if lat >= 0 else 'S'} "
        f"{abs(lon):.1f}°{'E' if lon >= 0 else 'W'}"
    )


def _period_of(da) -> str:
    """``"2015-01 to 2015-07"`` — the span the panel covers.

    ``"by month"`` (or ``"by year"``, ...) for a groupby axis instead: its
    values are bare integers, and ``"1 to 12"`` would read as a real date span
    rather than what it is, every January-through-December average in one
    field.
    """
    if da.dims and not date_axis_of(da):
        return f"by {da.dims[0]}"
    try:
        values = time_values(da)
    except ValueError:
        return ""
    if values.size == 0:
        return ""
    first, last = str(values.min())[:7], str(values.max())[:7]
    return first if first == last else f"{first} to {last}"


def _scale_into_unit(v, low: float, span: float):
    """Scale ``v`` into ``[0, 1]`` by ``low``/``span``, or ``0.5`` for a flat span.

    A tiny free function rather than a closure over a ranking loop's ``low``/``span``
    (a linter-flagged foot-gun even when, as here, every call happens before the next
    iteration reassigns them) -- shared by :func:`free_corners` and
    :mod:`ocean_metrics.plot.profile`'s twin so both scale a value and its band the
    same way.
    """
    return (v - low) / span if span else np.full_like(v, 0.5)


def _rank_corners(x, y) -> list[str]:
    """Rank the four corners emptiest-first from a scatter already in [0, 1].

    Shared by :func:`free_corners` and :mod:`ocean_metrics.plot.profile`'s twin
    ``_free_corners`` (imported rather than copied, per this module's standing
    rule) so the two families cannot rank a corner two different ways -- only
    the caller's choice of what a "sample" is (a line's value, a profile's
    depth, and, for profile only, its drawn band -- see each caller's own
    docstring for why that one differs) changes what the scatter contains.

    Two measures, most-discriminating first: the **count** of samples inside
    each corner's fixed box (:data:`_CORNER_W` x :data:`_CORNER_H`), then,
    when two corners tie on count -- frequent, since most corners are simply
    empty -- each corner's **clearance**, the distance from its own axes-
    fraction anchor (e.g. ``(0, 1)`` for "upper left") to the *nearest*
    scattered point. A fixed tie-break (:data:`CORNERS` order) would always
    prefer the same corner regardless of how much room the other actually
    has; clearance instead sends the box to the corner with the most real
    space, and only :data:`CORNERS` order breaks a clearance tie too (e.g.
    perfectly symmetric data). No drawing required, so this stays testable
    without a figure.
    """
    counts, clearance = {}, {}
    for corner in CORNERS:
        vertical, horizontal = corner.split()
        in_x = x <= _CORNER_W if horizontal == "left" else x >= 1 - _CORNER_W
        in_y = y >= 1 - _CORNER_H if vertical == "upper" else y <= _CORNER_H
        counts[corner] = int(np.count_nonzero(in_x & in_y))
        anchor_x = 0.0 if horizontal == "left" else 1.0
        anchor_y = 1.0 if vertical == "upper" else 0.0
        clearance[corner] = float(np.hypot(x - anchor_x, y - anchor_y).min())
    return sorted(CORNERS, key=lambda c: (counts[c], -clearance[c], CORNERS.index(c)))


def free_corners(lines) -> list[str]:
    """Return the panel's corners, emptiest first — measured rather than assumed.

    A map's data fills its axes, so ``field_row`` can put its box in a fixed corner. A
    line panel's data can be anywhere, so corners are ranked by :func:`_rank_corners`
    from where each line's own samples fall in axes coordinates. No drawing required,
    and deterministic, so it is testable without a figure.

    Center-line samples only -- a series ``LineSpec`` can carry a ``spread`` envelope
    (the season/spread plumbing landed for both families ahead of the series-specific
    drawing work it is there to support -- see
    ``test_series_specs_carry_spread_and_season_fields_but_draw_unchanged``), but
    nothing is drawn for it yet, so ranking a corner by an invisible envelope would
    move the box to dodge something the reader never sees. :mod:`ocean_metrics.plot.
    profile`'s twin does read its band -- profile actually draws one.

    A list rather than one answer because a panel has *two* things to place — the
    statistics box and the legend — and they must not be given the same corner. Placing
    the legend by matplotlib's own ``loc="best"`` is what put it under the stats box.
    """
    xs, ys = [], []
    for line in lines:
        values = np.asarray(line.spec.values.values, dtype="float64")
        finite = np.isfinite(values)
        if not finite.any():
            continue
        position = np.linspace(0.0, 1.0, values.size)
        low, high = np.nanmin(values), np.nanmax(values)
        span = high - low
        xs.append(position[finite])
        ys.append(_scale_into_unit(values, low, span)[finite])
    if not xs:
        return list(CORNERS)
    return _rank_corners(np.concatenate(xs), np.concatenate(ys))


#: How big a panel's overlays are, in inches at the default type sizes -- estimates, not
#: measurements: compose() runs before any figure exists, and both renderers must agree
#: on the answer. A key row (a handle and one label) is about 0.17in high and a
#: character of its label 0.07in wide; the statistics box's larger type is 0.2in a row
#: and 0.077in a character. The numbers err large, since a corner judged occupied only
#: costs a little headroom while one judged free that is not costs a label drawn over
#: the data.
_KEY_ROW_IN, _KEY_CHAR_IN, _KEY_PAD_IN = 0.17, 0.07, 1.0
_BOX_ROW_IN, _BOX_CHAR_IN, _BOX_PAD_IN = 0.2, 0.077, 0.3

#: A panel's rough size on the page, for turning those inches into axes fractions: the
#: axes are about 6.3in wide in a single column and at most 2.2in tall, shrinking as
#: panels stack down a page (a residual strip under each takes about a third more).
_PANEL_W_IN, _PANEL_H_IN, _PAGE_H_IN = 6.3, 2.2, 7.8


def panel_inches(nrows: int, ncols: int, *, residual: bool) -> tuple[float, float]:
    """Estimated ``(width, height)`` in inches of one panel's axes."""
    strip = 1.35 if residual else 1.0
    return (
        _PANEL_W_IN / max(ncols, 1),
        min(_PANEL_H_IN, _PAGE_H_IN / max(nrows, 1) / strip),
    )


def overlay_size(
    text_rows: int, chars: int, *, key: bool, panel: tuple[float, float] = (6.3, 2.2)
) -> tuple[float, float]:
    """Estimate ``(width, height)`` of a statistics box or a key, as axes fractions.

    ``panel`` is the axes' ``(width, height)`` in inches (:func:`panel_inches`).
    """
    row, char, pad = (
        (_KEY_ROW_IN, _KEY_CHAR_IN, _KEY_PAD_IN)
        if key
        else (_BOX_ROW_IN, _BOX_CHAR_IN, _BOX_PAD_IN)
    )
    width, height = panel
    return (
        min(0.9, (pad + chars * char) / width),
        min(0.9, (0.1 + text_rows * row) / height),
    )


def _outline(lines, samples: int = 240):
    """Return the panel's drawn curves as a dense scatter in axes fractions.

    Each line is scaled to its own value range (a twin axis has one) and resampled on
    ``samples`` evenly spaced x positions, so a curve that crosses a box *between* two
    of its points still counts as being in it -- :func:`free_corners` only counts the
    samples themselves, which is enough to rank corners but not to tell whether a box of
    a given size would sit on a line.
    """
    xs, ys = [], []
    for line in lines:
        values = np.asarray(line.spec.values.values, dtype="float64")
        finite = np.isfinite(values)
        if finite.sum() < 1:
            continue
        position = np.linspace(0.0, 1.0, values.size)
        low, high = np.nanmin(values), np.nanmax(values)
        scaled = _scale_into_unit(values, low, high - low)
        grid = np.linspace(position[finite][0], position[finite][-1], samples)
        xs.append(grid)
        ys.append(np.interp(grid, position[finite], scaled[finite]))
    if not xs:
        return np.empty(0), np.empty(0)
    return np.concatenate(xs), np.concatenate(ys)


def _inside(x, y, corner: str, size: tuple[float, float]) -> int:
    """How many outline samples fall in a ``size`` box anchored at ``corner``."""
    vertical, horizontal = corner.split()
    w, h = size
    in_x = x <= w if horizontal == "left" else x >= 1 - w
    in_y = y >= 1 - h if vertical == "upper" else y <= h
    return int(np.count_nonzero(in_x & in_y))


#: What :func:`overlay_plan` returns for the key's corner when the key cannot sit
#: beside the statistics box inside the panel: :func:`compose` then draws one combined
#: key outside the axes (``legend="below"``) for the whole figure, which both renderers
#: already do.
KEY_OUTSIDE = "outside"


def overlay_plan(
    lines,
    *,
    box: tuple[float, float] | None,
    key: tuple[float, float] | None,
    metrics_loc: str = "auto",
    key_corner: str | None = None,
    ranked: list[str] | None = None,
    headroom: bool = True,
) -> tuple[str, str, float]:
    """Return ``(metrics_corner, legend_corner, headroom)`` for a panel's overlays.

    Worked out from the data's own outline.

    ``box``/``key`` are the :func:`overlay_size` of the statistics box and the legend
    (``None`` for one that is not drawn in the panel). The pair of distinct corners with
    the fewest data samples under the two overlays wins, ties going to the order
    :func:`free_corners` ranked them in. When even the best pair sits on the data -- a
    panel whose curves fill it, which is most of them once there are two or three --
    the value axis is stretched instead (the returned headroom, a fraction of the data's
    span) and both go in the clear band across the top: box upper left, key upper right.

    When the box and the key together are wider than the panel the stretched band
    cannot hold both side by side, so the key's corner comes back as
    :data:`KEY_OUTSIDE` and the stretch only has to clear the box.

    A corner the caller fixed (``metrics_loc=``, a forced ``legend=`` corner) is never
    moved, and nothing is stretched when ``headroom`` is ``False`` (the caller fixed the
    axis' limits too): those fall back to the best corners available.
    """
    ranked = ranked or list(CORNERS)
    fixed_box = metrics_loc != "auto"
    box_choices = [metrics_loc] if fixed_box else list(CORNERS)
    key_choices = [key_corner] if key_corner else list(CORNERS)
    x, y = _outline(lines)

    def cost(mc, kc):
        return (_inside(x, y, mc, box) if box else 0) + (
            _inside(x, y, kc, key) if key else 0
        )

    def collide(mc, kc):
        # two boxes on one side of the panel that together are wider than it overlap
        return (
            box
            and key
            and mc.split()[0] == kc.split()[0]
            and box[0] + key[0] > 0.98
        )

    pairs = [
        (mc, kc)
        for mc in box_choices
        for kc in key_choices
        if mc != kc and not collide(mc, kc)
    ] or [(box_choices[0], key_choices[0])]
    best = min(
        pairs,
        key=lambda p: (cost(*p), ranked.index(p[0]) + ranked.index(p[1]), p),
    )
    if cost(*best) == 0 or not headroom or fixed_box or key_corner or not (box or key):
        return best[0], best[1], 0.0
    # nothing is clear: free the top band instead
    if collide("upper left", "upper right"):
        # the key is too wide to sit beside the box in that band: it leaves the
        # axes instead (the layout's combined key, see :data:`KEY_OUTSIDE`), and
        # only the box needs the stretched band
        top = min(0.5, box[1] + 0.03)
        return "upper left", KEY_OUTSIDE, top / (1.0 - top)
    top = min(0.5, max((box or (0, 0))[1], (key or (0, 0))[1]) + 0.03)
    return "upper left", "upper right", top / (1.0 - top)


def _metrics_rows(items, metric_keys, *, stacked: bool = False):
    """Return this box's deduped rows: ``(item, body)`` per distinct comparison.

    Deduped by the *identity* of each item's ``metrics`` object, not by the
    rendered text: several items can share one comparison's metrics -- a season
    axis fanned into several profile items, most concretely
    (:func:`ocean_metrics.plot.profile.fan_season`, which copies an item's
    ``metrics`` by reference into every fanned slice) -- and those draw their
    row once, not once per item. Two genuinely different comparisons whose
    numbers happen to coincide are a different ``metrics`` object each and are
    never merged just because their rendered rows read the same.

    ``stacked=False`` (the default) collapses one comparison's own metrics onto a
    single wide line (``one_row``'s own newline per metric replaced with a space)
    -- several *comparisons* can still stack, one row each. ``stacked=True`` keeps
    ``one_row``'s newlines too, so a lone comparison's own metrics read
    narrow-and-tall instead -- a profile panel's own shape, portrait rather than
    the page-wide line a series panel affords.

    Shared by :func:`_metrics_text` (the plain box) and :func:`_resolve_metrics_labels`
    (``metrics_labels=``'s figure-wide validation) so both agree on exactly which rows
    a box draws, in what order.
    """
    from ocean_metrics.plot.matplotlib_renderer import _metrics_text as one_row

    rows = []
    seen: set[int] = set()
    for item in items:
        metrics = item.get("metrics")
        key = id(metrics) if metrics is not None else id(item)
        if key in seen:
            continue
        seen.add(key)
        text = one_row(metrics, metric_keys)
        if not stacked:
            text = text.replace("\n", " ")
        if not text:
            continue
        rows.append((item, text))
    return rows


#: Fields (in display order) a metrics-box row's automatic prefix may name --
#: whichever of these actually differ across the box's own rows. A box faceted by
#: variable already shares one variable per panel, so a prefix repeating it says
#: nothing the panel title didn't; a box whose rows differ by depth (three bands
#: sharing one panel, say) needs the depth said instead, or the rows are
#: indistinguishable. See :func:`_auto_prefixes`.
_PREFIX_FIELDS = ("variable", "depth", "time", "season", "source")


def _prefix_value(item, field_name: str, index: int):
    """The raw (unformatted) value ``field_name`` takes for one metrics-box row.

    Reuses :func:`_group_key` for every field it already understands (``variable``,
    ``depth``, ``season``, ``source``) so a box's auto prefix, a facet, and a legend
    entry can never spell one level three different ways. ``"time"`` has no
    :func:`_group_key` case (it is not a facet key today) -- ``item["time"]`` is
    already the comparison's own pre-formatted label (:func:`~ocean_metrics.
    comparison._time_label`, set by ``Comparison.as_item``), read directly.
    """
    if field_name == "variable":
        return item.get("standard_name") or item.get("label")
    if field_name == "time":
        return item.get("time")
    return _group_key(item, field_name, index)


def _auto_prefixes(rows) -> list[str]:
    """Per-row prefix naming whichever field(s) actually vary across ``rows``.

    ``rows`` is :func:`_metrics_rows`' own ``(item, body)`` list. A field counts as
    varying when at least two rows carry distinct non-``None`` values for it (order
    fixed by :data:`_PREFIX_FIELDS`, so a box varying in both variable and depth
    reads ``"salinity 0-5 m"``, not ``"0-5 m salinity"``). Falls back to the
    variable alone -- today's behaviour -- when nothing else varies, so a box never
    loses its prefix outright.
    """
    from ocean_metrics.plot.summary import pretty_level

    items = [item for item, _ in rows]
    varying = []
    for field_name in _PREFIX_FIELDS:
        values = {_prefix_value(item, field_name, i) for i, item in enumerate(items)}
        values.discard(None)
        if len(values) > 1:
            varying.append(field_name)
    if not varying:
        varying = ["variable"]
    prefixes = []
    for i, item in enumerate(items):
        parts = []
        for field_name in varying:
            value = _prefix_value(item, field_name, i)
            if value is not None:
                parts.append(pretty_level(field_name, value))
        prefixes.append(" · ".join(parts))
    return prefixes


def _resolve_metrics_labels(panel_item_lists, metric_keys, metrics_labels):
    """Return one metrics-box label slice per panel, or all-``None``.

    ``panel_item_lists`` is one items list per panel, in panel order (an empty list
    for a blank grid cell -- :func:`_metrics_rows` on it contributes zero rows,
    exactly as a blank panel draws no box). ``metrics_labels=None`` (the default)
    skips validation and returns one ``None`` per panel, which
    :func:`_metrics_text` reads as "compute the prefix automatically" (see
    :func:`_auto_prefixes`).

    Otherwise ``metrics_labels`` is a flat, figure-wide list -- one string per
    metrics-box row, top-to-bottom, panel by panel -- validated against the total
    row count across every panel and, on a mismatch, raising a copy-pasteable
    ``ValueError`` naming the current auto-computed labels, the same UX
    :func:`remap_line_labels` gives for ``line_labels=``.
    """
    rows_per_panel = [_metrics_rows(items, metric_keys) for items in panel_item_lists]
    if metrics_labels is None:
        return [None] * len(panel_item_lists)
    total = sum(len(rows) for rows in rows_per_panel)
    metrics_labels = list(metrics_labels)
    if total != len(metrics_labels):
        current = [prefix for rows in rows_per_panel for prefix in _auto_prefixes(rows)]
        listing = "\n".join(f"  {i + 1}. {label!r}" for i, label in enumerate(current))
        raise ValueError(
            f"metrics_labels needs one label per metrics-box row -- this figure "
            f"draws {total}:\n{listing}\ngot {len(metrics_labels)}. Copy the list "
            "above, edit the text, and pass it back in the same order."
        )
    slices: list[list[str] | None] = []
    cursor = 0
    for rows in rows_per_panel:
        n = len(rows)
        slices.append(metrics_labels[cursor : cursor + n] if n else None)
        cursor += n
    return slices


def _metrics_text(
    items, metric_keys, *, prefix: bool, stacked: bool = False, labels=None
) -> str:
    """Return the box's text: a line per distinct comparison, prefixed if several.

    ``prefix=True`` computes each row's prefix automatically (:func:`_auto_prefixes`)
    -- whichever field(s) actually vary across this box's own rows, falling back to
    the variable name alone when nothing else does. ``prefix=False`` draws no prefix
    at all (today's "only one comparison, nothing to distinguish" case).

    ``labels=`` (set by ``compose()`` from ``metrics_labels=``, via
    :func:`_resolve_metrics_labels`) overrides the prefix outright, one string per
    row in :func:`_metrics_rows`' own order -- takes precedence over ``prefix``
    either way, since an explicit label is exactly as much an override when there is
    only one row to draw as when there are several.
    """
    rows = _metrics_rows(items, metric_keys, stacked=stacked)
    if not rows:
        return ""
    if labels is not None:
        prefixes = list(labels)
    elif prefix:
        prefixes = _auto_prefixes(rows)
    else:
        prefixes = [None] * len(rows)
    lines = []
    for pfx, (_, text) in zip(prefixes, rows, strict=True):
        lines.append(f"{pfx}: {text}" if pfx else text)
    return "\n".join(lines)


def compose(
    items,
    *,
    rows: str | None = None,
    cols: str | None = None,
    secondary_y: bool = True,
    encode: dict[str, str | None] | None = None,
    residual: bool = False,
    metric_keys=(),
    metrics_loc: str = "auto",
    metrics_labels: Sequence[str] | None = None,
    legend: bool | str = True,
    line_labels: Sequence[str] | None = None,
    titles: Sequence[str | None] | None = None,
    colors=None,
    ncols: int | None = None,
    nrows: int | None = None,
    highlight=None,
    headroom: bool = True,
) -> Layout:
    """Group ``items`` into panels and resolve every line's style and labelling.

    ``legend=`` picks where the key goes -- ``True``/``False`` for the familiar
    auto/off, or ``"below"``/``"right"``/a corner name to force a placement; see
    :func:`_normalize_legend`. ``line_labels=`` overrides the auto-derived legend
    text itself: one string per *unique* line the figure would otherwise label,
    in the order those labels first appear (reference before test within an
    item, items in their given order) -- get that order from the ``ValueError``
    a wrong-length list raises, which lists the current labels for copying.

    Each panel's statistics box prefixes its rows automatically with whichever
    field(s) actually vary across them -- the variable, when a panel holds several
    (the common case); depth, source, season, or time instead when the panel's
    rows all share one variable but differ some other way (see
    :func:`_auto_prefixes`). ``metrics_labels=`` overrides that prefix by hand: one
    string per metrics-box row, top-to-bottom across the whole figure, panel by
    panel -- the wrong count raises a copy-pasteable ``ValueError`` listing the
    current auto labels, the same UX ``line_labels=`` gives (see
    :func:`_resolve_metrics_labels`).

    ``titles=`` overrides each panel's auto-generated title by hand, one
    string per panel in panel order -- ``None`` at a position keeps that
    panel's auto title, so a partial override only needs to name the panels
    it changes. The wrong count raises a copy-pasteable ``ValueError`` listing
    the current titles (see :func:`ocean_metrics.plot._titles.resolve_titles`).

    ``colors=`` pins the auto colour cycle to specific values instead; see
    :func:`ocean_metrics.plot.style.resolve`.

    ``ncols=``/``nrows=`` wrap the panels into a rectangular grid instead of
    today's single row (``cols=``) or single column (default/``rows=``); see
    :func:`grid_shape`. ``residual=True`` only stacks (its strip runs under each
    panel), so it refuses a grid wider than one column.

    ``rows=`` and ``cols=`` together build the grid's cross-product
    (:func:`facet_grid`) rather than refusing the second facet -- the
    :mod:`ocean_metrics.plot.profile` twin of this function grew that first;
    see its own docstring for the composition table. A (row, column)
    combination nothing matched draws as a hidden blank panel rather than
    shifting every later cell out of place. Combining an explicit
    ``ncols=``/``nrows=`` with a two-axis facet is refused instead -- the
    grid's shape is already fixed by how many distinct rows/columns exist --
    and so is ``residual=True``, which only ever lays out in a single column.

    ``highlight=`` shades labelled stretches of the time axis behind the lines --
    seasons, a bloom, a storm; see :func:`normalize_highlight` for the forms and
    :func:`highlight_spans` for where the band edges fall. Each panel gets its own
    bands, resolved against that panel's own x values. It needs a real date axis, so a
    groupby/climatology axis refuses it, and a highlight selecting none of a panel's
    points is skipped with one warning per label.

    ``headroom=False`` says the renderer cannot stretch a panel's value axis (the caller
    fixed ``ylim=`` or shares it across panels), so a statistics box and key that would
    sit on the curves are given the best corners there are instead of clear space above
    them -- see :func:`overlay_plan`.
    """
    items = list(items)
    if not items:
        raise ValueError("a series needs at least one comparison to draw")
    highlights = normalize_highlight(highlight)
    two_facets = rows is not None and cols is not None
    if two_facets and (ncols is not None or nrows is not None):
        raise ValueError(
            f"rows={rows!r} and cols={cols!r} already fix the grid's shape -- "
            "ncols=/nrows= (for wrapping a single facet) do not also apply on "
            "top of a two-axis one. Drop ncols=/nrows=."
        )
    if two_facets and residual:
        raise ValueError(
            "residual=True draws a test − reference strip under each panel, which "
            f"only lays out in a single column; rows={rows!r} and cols={cols!r} "
            "build a two-axis grid instead. Drop residual=True, or facet on one "
            "axis only."
        )
    if residual and any(item_roles(item) == ("value",) for item in items):
        raise ValueError(
            "residual=True needs a reference to difference against, but this "
            "series has a source with nothing compared against it (drawn with "
            "role 'value'). Compare it with om.compare() for a residual strip, "
            "or drop residual=True."
        )

    facet = rows if two_facets else (rows or cols)
    all_specs = [s for i, item in enumerate(items) for s in line_specs(item, i)]
    styled = {
        (line.spec.item, line.spec.role): line
        for line in _style.resolve(all_specs, encode=encode, colors=colors)
    }
    varying = _style.varying_fields(all_specs)

    # Items are carried with their index throughout: the styled lines are keyed on it,
    # and two items can be equal dicts (the same comparison drawn twice), so identity
    # has to be positional rather than by value.
    indexed = list(enumerate(items))
    variables = []
    for _, item in indexed:
        key = _group_key(item, "variable", 0)
        if key not in variables:
            variables.append(key)
    # A residual strip is one quantity's difference, in that quantity's units: two
    # variables on twin axes would share it, which can only be right for one of them
    # (temperature's -0.2 degC drawn under salinity's axis). So residual=True gives each
    # variable its own panel, and its own strip.
    use_secondary = (
        not two_facets
        and facet is None
        and secondary_y
        and len(variables) == 2
        and not residual
    )

    # A row/col facet on "variable" already says which variable a panel is in the
    # title (see panel_title, below) -- naming it again in every legend entry is the
    # one thing that made the user's own two-panel figure never agree on a label set
    # (variable still "varied" figure-wide) and so never qualify for the combined
    # legend below. Other facets (source, depth, season, ...) get no such reprieve:
    # nothing else on the figure names *their* value, so dropping it from the legend
    # would make a panel unidentifiable rather than merely less repetitive. With two
    # facets, either axis (not just whichever `facet` happens to alias) can name it.
    facet_axes = {rows, cols} if two_facets else {facet}
    # The default split of several variables into one panel each (neither a facet nor
    # twin axes) is the same situation: each panel's title names its variable.
    split_by_variable = (
        not two_facets and facet is None and len(variables) > 1 and not use_secondary
    )
    if split_by_variable or facet_axes & {"variable", "standard_name"}:
        label_varying = varying - {"variable"}
        ambiguous = _style.ambiguous_sources(all_specs)
        styled = {
            key: replace(
                line,
                label=_style.series_label(
                    line.spec, varying=label_varying, ambiguous_sources=ambiguous
                ),
            )
            for key, line in styled.items()
        }

    styled = remap_line_labels(styled, all_specs, line_labels)

    # One axis, so one x-axis convention for the whole figure -- read off the
    # first line's own values, the same "one axis, so one name" rule _ylabel
    # applies to the value axis.
    axis_values = all_specs[0].values
    date_axis = date_axis_of(axis_values)
    axis_dim = str(axis_values.dims[0])
    if highlights and not date_axis:
        raise ValueError(
            "highlight= shades stretches of a real-date time axis, but this figure's "
            f"x axis is a {axis_dim!r} groupby (a climatology folds the record onto "
            "one cycle, so there are no dates to shade). Drop highlight=, or plot "
            "against the real time axis (aggregate with a resample instead)."
        )
    xlabel = "time" if date_axis else axis_dim
    axis_coord = axis_values.coords.get(axis_dim)
    xticks = (
        None
        if date_axis or axis_coord is None
        else groupby_ticks(axis_dim, axis_coord.values)
    )

    row_values: list[Any] = []
    col_values: list[Any] = []
    if two_facets:
        grouped, row_values, col_values = facet_grid(
            indexed,
            lambda n, item: _group_key(item, rows, n),
            lambda n, item: _group_key(item, cols, n),
        )
    elif facet is not None:
        groups: dict[Any, list[tuple[int, dict]]] = {}
        for index, item in indexed:
            groups.setdefault(_group_key(item, facet, index), []).append((index, item))
        grouped = list(groups.values())
    elif use_secondary or len(variables) <= 1:
        grouped = [indexed]
    else:
        grouped = [
            [(n, i) for n, i in indexed if _group_key(i, "variable", 0) == v]
            for v in variables
        ]

    # A forced corner is handed straight to every Panel below (drawing it is then no
    # different from the "auto" per-panel case); "below"/"right"/"off" have nothing to
    # do per panel and are carried on the Layout instead, for the renderer to act on
    # once, for the whole figure.
    legend_placement = _normalize_legend(legend)
    # Validated once, up front, against every panel's own row count -- see
    # _resolve_metrics_labels. One slice per panel, in the same order `grouped` (and
    # so `panels`, below) draws them in.
    metrics_label_slices = _resolve_metrics_labels(
        [[i for _, i in group] for group in grouped], metric_keys, metrics_labels
    )
    panels = []
    unmatched: dict[str, list[str]] = {}
    for group, label_slice in zip(grouped, metrics_label_slices, strict=True):
        if not group:
            # A two-axis grid's cell nothing matched (facet_grid's own empty
            # list) -- a blank panel, hidden by the renderer rather than
            # shifting every later cell out of the (row, col) it belongs in.
            panels.append(Panel(title="", ylabel="", lines=(), blank=True))
            continue
        primary_items, secondary_items = group, []
        if use_secondary:
            primary_items = [
                (n, i) for n, i in group if _group_key(i, "variable", 0) == variables[0]
            ]
            secondary_items = [
                (n, i) for n, i in group if _group_key(i, "variable", 0) == variables[1]
            ]
        primary = tuple(
            styled[(n, role)]
            for n, it in primary_items
            for role in item_roles(it)
        )
        second = tuple(
            styled[(n, role)]
            for n, it in secondary_items
            for role in item_roles(it)
        )
        # Title and corner ranking see the *whole* panel, secondary axis included: a
        # title naming one variable while a second is drawn beside it is wrong, and a
        # corner judged empty by the primary lines is where the secondary ones run.
        specs = [line.spec for line in primary + second]
        box = _metrics_text(
            [i for _, i in group],
            metric_keys,
            prefix=len(group) > 1,
            labels=label_slice,
        )
        # Row count, not item count: several items can share one comparison's
        # metrics (a fanned season axis, most concretely) and dedup to one row
        # in _metrics_text -- counting items here would drop a box that, once
        # deduped, easily fits. Also not a newline count on `box`: series has no
        # metrics_stacked of its own, so today a text line is always one comparison
        # here -- but profile's twin composer (see profile.compose) does stack, where
        # counting newlines overcounts. Kept in step with that twin by reusing
        # _metrics_rows' own dedup instead of re-deriving the count from text.
        row_count = len(_metrics_rows([i for _, i in group], metric_keys))
        if row_count > METRICS_BOX_MAX_ROWS:
            warnings.warn(
                f"{row_count} distinct stats rows would share one panel, which "
                "would be a table drawn on a figure; it is left off. Every number "
                "is in the metrics CSV (ComparisonSet.save) either way.",
                stacklevel=_stacklevel.find(),
            )
            box = ""
        ranked = free_corners(primary + second)
        free, legend_at = corner_placement(legend_placement, ranked, metrics_loc)
        residual_lines = ()
        if residual:
            residual_lines = tuple(
                _style.with_values(styled[(n, "test")], i["aligned"]["difference"])
                for n, i in primary_items
            )
        # Colour a y label like its lines only where a twin axis makes the label/axis
        # pairing ambiguous; a lone axis already says what it is via its title.
        colored = bool(second)
        spans = ()
        if highlights:
            # The panel's own x values -- its secondary axis shares the time axis, and
            # the residual strip is the primary lines differenced, so the union of the
            # drawn lines' times is every point a band can enclose.
            spans = highlight_spans(
                np.concatenate(
                    [time_values(line.spec.values) for line in primary + second]
                ),
                highlights,
            )
            hit = {span.label for span in spans}
            for h in highlights:
                if h.label not in hit and not h.quiet:
                    unmatched.setdefault(h.label, []).append(
                        panel_title(specs, varying=varying)
                    )
        panels.append(
            Panel(
                title=panel_title(specs, varying=varying),
                ylabel=_ylabel([line.spec for line in primary]),
                lines=primary,
                secondary=second,
                secondary_ylabel=_ylabel([line.spec for line in second]) or None
                if second
                else None,
                ylabel_color=_label_color(primary) if colored else None,
                secondary_ylabel_color=_label_color(second) if colored else None,
                residual=residual_lines,
                metrics_text=box,
                metrics_corner=free,
                legend_corner=legend_at,
                highlight_spans=spans,
            )
        )

    # Collected over every panel and warned once per label: a label that selects
    # nothing is a property of the request, not of one panel, and a ten-panel figure
    # should not say so ten times.
    for label, where in unmatched.items():
        warnings.warn(
            f"highlight {label!r} selects none of the plotted points"
            + (f" in panel(s) {where}" if len(where) < len(panels) else "")
            + "; it is skipped.",
            stacklevel=_stacklevel.find(),
        )

    resolved_titles = _titles.resolve_titles([p.title for p in panels], titles)
    panels = [
        replace(p, title=t) if t != p.title else p
        for p, t in zip(panels, resolved_titles, strict=True)
    ]

    if two_facets:
        # The shape is already fixed by how many distinct rows/columns exist --
        # facet_grid built `panels` to match, row-major -- so grid_shape's own
        # count-wrap (a single facet's concern) does not apply here.
        eff_nrows, eff_ncols = len(row_values), len(col_values)
    else:
        eff_nrows, eff_ncols = grid_shape(
            len(panels), as_columns=cols is not None, ncols=ncols, nrows=nrows
        )
    if residual and eff_ncols > 1:
        raise ValueError(
            "residual=True draws a test − reference strip under each panel, which "
            f"only lays out in a single column; this figure would have {eff_ncols}. "
            "Drop residual=True, or leave ncols/nrows unset (or ncols=1)."
        )
    wrapped = two_facets or ncols is not None or nrows is not None
    cap_count = eff_nrows if wrapped else len(panels)
    if cap_count > PANEL_CAP:
        warnings.warn(
            f"{len(panels)} panels on one figure leaves each about "
            f"{11 / cap_count:.1f}in of page — legible only at size='free' or on a "
            "taller canvas. Drawing it anyway; split the set, or facet on something "
            "coarser, if it comes out cramped.",
            stacklevel=_stacklevel.find(),
        )
    crowded = [p for p in panels if len(p.lines) + len(p.secondary) > LINE_CAP]
    if crowded:
        warnings.warn(
            f"{max(len(p.lines) + len(p.secondary) for p in crowded)} lines in one "
            "panel is past what a reader can follow. Drawing it anyway; rows= splits "
            "them into panels.",
            stacklevel=_stacklevel.find(),
        )

    labels = []
    for panel in panels:
        for line in panel.lines + panel.secondary:
            if line.label not in labels:
                labels.append(line.label)
    # One series on the whole figure: a key with a single entry names what the title and
    # axis already say. Only the default placement yields -- a caller who asked for a
    # corner, "below" or "right" gets the key they asked for.
    if legend_placement == "auto" and sum(bool(label) for label in labels) == 1:
        legend_placement = "off"
    # A blank grid cell carries no lines at all -- excluded here so its empty label
    # set does not, on its own, make an otherwise shared legend read as unshared.
    drawn = [p for p in panels if not p.blank]
    shared = (
        len({tuple(line.label for line in p.lines + p.secondary) for p in drawn}) <= 1
    )
    # Does each panel carry its own key? Then it is one of the things to keep off the
    # curves; a combined key (below/right, or "auto" once the panels agree) is outside.
    own_key = legend_placement in CORNERS or (
        legend_placement == "auto" and not (shared and len(panels) > 1)
    )
    forced_corner = legend_placement if legend_placement in CORNERS else None
    inches = panel_inches(eff_nrows, eff_ncols, residual=residual)
    placed = []
    key_outside = False
    for panel in panels:
        everything = panel.lines + panel.secondary
        if (
            panel.blank
            or not (panel.metrics_text or own_key)
            or not everything
            or metrics_loc not in ("auto", *CORNERS)
        ):
            placed.append(panel)
            continue
        text = panel.metrics_text.splitlines()
        entries = list(dict.fromkeys(line.label for line in everything if line.label))
        corner, legend_at, extra = overlay_plan(
            everything,
            box=(
                overlay_size(len(text), max(map(len, text)), key=False, panel=inches)
                if text
                else None
            ),
            key=(
                overlay_size(
                    len(entries), max(map(len, entries)), key=True, panel=inches
                )
                if own_key and entries
                else None
            ),
            metrics_loc=metrics_loc,
            key_corner=forced_corner,
            ranked=free_corners(everything),
            headroom=headroom,
        )
        if legend_at == KEY_OUTSIDE:
            key_outside = True
            legend_at = "upper right"  # unused once the key is combined, below
        placed.append(
            replace(
                panel, metrics_corner=corner, legend_corner=legend_at, headroom=extra
            )
        )
    panels = placed
    if key_outside:
        # one panel's key was too wide to share its stretched band with the box: every
        # key goes outside the axes as one combined key, which fits any panel
        legend_placement = "below"
    return Layout(
        panels=tuple(panels),
        nrows=eff_nrows,
        ncols=eff_ncols,
        legend_labels=tuple(labels),
        shared_legend=shared,
        # A corner is already baked into every Panel above, so a renderer draws it no
        # differently from "auto" -- *except* it must not then also fall into "auto"'s
        # own shared-labels detection and combine anyway, overriding the very corner
        # the caller forced. "corner" says so explicitly; "auto" is left for when
        # nothing was forced and the renderer is free to decide for itself.
        legend_placement="corner" if legend_placement in CORNERS else legend_placement,
        residual=residual,
        xlabel=xlabel,
        date_axis=date_axis,
        xticks=xticks,
    )
