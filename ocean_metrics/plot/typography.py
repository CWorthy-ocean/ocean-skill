"""One type scale and one sizing rule, shared by every renderer.

Font sizes used to be eleven independent constants, each hand-tuned once against a
page-width row of three maps: title 8, latitude labels 5, colorbar label 7 (or 6 in a
grid), row label 7, metrics 5.5, suptitle 9 (or 10)... Any change of figure size or row
count left all of them wrong in different directions, and the only way to find out was
to draw the figure, squint, and pass a different ``*_kwargs`` dict. Worse, matplotlib
points are absolute: with ``constrained_layout`` giving text priority over axes, an 8pt
title on a 4-inch-wide row squeezes the three maps down to a third of an inch each --
the figure stops being a figure, and no amount of retuning the *fonts* fixes it, because
the fonts are the cause.

Three ideas replace the eleven constants:

**A modular scale.** Every role is one base size times :data:`STEP` raised to a small
integer power (see :data:`FONT_STEPS`), so the sizes stay in fixed proportion to each
other and there is exactly one number to move -- :data:`BASE_PT_AT_1IN`, the level,
which was set by looking at the same figure rendered at four levels rather than by
argument.

**A base size read off the geometry.** :func:`type_scale` derives that base from one
grid cell's size, so a smaller panel gets smaller type without being asked, and the
text takes a roughly constant share of the space rather than an absolute one.

**A canvas.** :class:`Canvas` says where the figure has to fit -- a width, and whether
it has to paginate. :func:`auto_figsize` then makes a row as tall as its maps' aspect
ratio wants, plus the text above and below measured in ems of the type it just chose. So
asking for larger type gives the row more room instead of eating the map, which is the
failure above in miniature; and asking for a bigger figure (``zoom=``) moves canvas,
panels and type together instead of leaving the caller to work out a ``figsize``.

Renderer-agnostic on purpose: the interactive renderer draws the same plot and must not
disagree about how big its type is, so it reads the same table through
:func:`bokeh_fontsize` rather than keeping its own numbers (bokeh needs CSS units and
strings, hence a converter rather than shared literals).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "ASPECT_LIMITS",
    "BASE_EXPONENT",
    "BASE_PT_AT_1IN",
    "BLANK_CELL_WEIGHT",
    "CANVASES",
    "COLORBAR_ASPECT_FORCES_HORIZONTAL",
    "COLORBAR_ASPECT_FORCES_VERTICAL",
    "DEFAULT_SIZE",
    "FACET_OVERHEAD",
    "FACET_PANEL_W_FRACTION",
    "FONT_STEPS",
    "MAX_BASE_PT",
    "MIN_BASE_PT",
    "MIN_PT",
    "PAGE_H",
    "PAGE_W",
    "PANEL_W_FRACTION",
    "PANEL_W_FRACTION_HORIZONTAL_CBAR",
    "REFERENCE_FIGSIZE",
    "REFERENCE_GRID",
    "ROW_GAP",
    "ROW_OVERHEAD",
    "ROW_OVERHEAD_HORIZONTAL_CBAR",
    "ROW_TITLE",
    "STEP",
    "SUPTITLE_ALLOWANCE",
    "Canvas",
    "auto_figsize",
    "bokeh_fontsize",
    "bokeh_pt",
    "bokeh_scale",
    "clamp_aspect",
    "colorbar_is_horizontal",
    "diagram_scale_factor",
    "facet_figsize",
    "facet_layout",
    "frame_px",
    "map_grid_layout",
    "reference_scale",
    "resolve_canvas",
    "row_height",
    "type_scale",
]

#: The overall **level** of the scale: the point size of the ``title`` role for a grid
#: cell one inch across. Everything else follows from it and :data:`FONT_STEPS`, so this
#: is the one number to move if the whole package reads too small or too large.
#:
#: 6.0 puts a default page-width row of three maps at an 11pt title, 9.7pt colorbar
#: labels and 7.3pt lat/lon labels. **That level was chosen by looking at rendered
#: output** -- the same comparison drawn at 8/11/12/14pt titles -- rather than derived,
#: because "reads well" is not a thing arithmetic settles. It is deliberately well above
#: the 8pt this module first shipped with: those were inherited matplotlib-era defaults
#: nobody had chosen, and they were too small.
BASE_PT_AT_1IN = 6.0

#: How the level responds to figure size: ``base = BASE_PT_AT_1IN * length_in ** exp``.
#:
#: Type does not scale linearly with the panel it sits in. Doubling both leaves the type
#: *feeling* oversized, because what has to stay readable is the glyph itself, not its
#: ratio to the frame -- which is why every plotting library ships absolute point
#: defaults rather than relative ones. But absolute sizes are exactly what broke here,
#: so the rule has to sit between the two.
#:
#: 0.6 is that middle: a canvas 1.6x larger gets type only 1.32x larger, so a bigger
#: figure buys *detail* rather than just magnification, and the relative appearance
#: stays near enough constant that one calibration serves the whole range. Checked by
#: rendering the same row at 1x and 1.6x and comparing them at a common width. It also
#: fails safe in the direction people actually go: a figure blown up for a poster gets
#: somewhat bigger type, not proportionally bigger type.
BASE_EXPONENT = 0.6

#: Bounds on the base size. The floor is legibility: a canvas too small for its content
#: should come out *cramped*, not unreadable, and no rearrangement of type sizes fixes a
#: figure that is simply too small -- a bigger canvas does. The ceiling stops a
#: deliberately huge canvas becoming three words.
MIN_BASE_PT = 7.0
MAX_BASE_PT = 24.0

#: Absolute floor for any single role, applied after its step is taken. The base floor
#: alone does not protect the small end of the scale: the lat/lon labels sit three steps
#: down, so at :data:`MIN_BASE_PT` they would be 4.6pt. 6pt is the minimum every journal
#: style guide this package's figures are aimed at will accept at final printed size
#: (AGU and Elsevier both ask for 6-8pt), which makes it the smallest size worth
#: producing at all.
MIN_PT = 6.0

#: Ratio between adjacent steps of the scale. 1.15 is a conventional modular-scale
#: ratio -- large enough that neighbouring roles are visibly distinct, small enough that
#: three steps of separation still leaves the smallest role readable.
STEP = 1.15

#: ``role -> (base, steps)``: which base the role is measured against, and how many
#: steps from it. Two bases, because two different things are being labelled:
#:
#: ``"panel"`` -- the type inside or beside one map, sized to one grid cell. It has to
#: shrink when there are eight rows on the page, because its panel did.
#:
#: ``"figure"`` -- the type that labels the whole figure (its suptitle, a shared
#: legend). A suptitle spans the figure's width whatever the row count, so shrinking it
#: with the rows would be sizing it against something it is not attached to; it is
#: measured against the cell *width* alone, which row count does not change.
FONT_STEPS: dict[str, tuple[str, int]] = {
    "suptitle": ("figure", 1),
    "legend": ("figure", -1),
    "title": ("panel", 0),
    "axes_label": ("panel", -1),
    "colorbar_label": ("panel", -1),
    "row_label": ("panel", -1),
    "colorbar_tick": ("panel", -2),
    "metrics": ("panel", -2),
    # a movie's per-frame label (the timestamp): a step above the metrics box, since it
    # is the one thing in the figure that changes and so the thing being read
    "frame_label": ("panel", -1),
    "tick_label": ("panel", -3),
    "annotation": ("panel", -3),
    "contour_label": ("panel", -3),
}


#: The portrait page, in inches: the ``"page"`` canvas' dimensions, and the reference
#: width the rest of the module calibrates against.
PAGE_W = 8.5
PAGE_H = 11.0

#: The label (``Figure.set_label``) of a text table: a report never scales one down to
#: pack it under a section divider, since its type is already as small as it reads.
TABLE_FIGURE = "ocean-metrics:table"


@dataclass(frozen=True)
class Canvas:
    """Where a figure has to fit: a width, and optionally a height it must not exceed.

    Sizing used to take ``page_w``/``page_h`` arguments defaulting to 8.5x11, which
    meant a *report* constraint was hardwired into a general mechanism: every figure was
    page width whether or not it was going in a paper, and the 11-inch cap silently
    squeezed panels (an eight-row grid loses about a third of its panel height to it)
    with no way out but computing a ``figsize`` by hand.

    Naming the canvas separates the two things that were conflated: how big the figure
    is (``width``), and whether it has to paginate (``max_height``). ``max_height=None``
    means "grow to whatever the content wants" -- right for a notebook, wrong for a
    paper.
    """

    width: float
    max_height: float | None = None

    def scaled(self, zoom: float) -> Canvas:
        """Return this canvas ``zoom`` times larger in both dimensions."""
        if zoom == 1.0:
            return self
        cap = None if self.max_height is None else self.max_height * zoom
        return Canvas(self.width * zoom, cap)


#: Canvases by name, for ``size="page"`` and friends. Chosen to cover what this
#: package's figures are actually made for; pass a ``Canvas`` or a ``(width,
#: max_height)`` tuple for anything else.
CANVASES: dict[str, Canvas] = {
    # portrait US Letter with a margin — reports and papers, hence the default
    "page": Canvas(PAGE_W, PAGE_H),
    # page width but unbounded: every row keeps full panel height and the figure just
    # gets longer, which is what you want in a notebook and never in a PDF
    "free": Canvas(PAGE_W, None),
    "slide": Canvas(13.33, 7.5),  # 16:9
    "column": Canvas(3.5, None),  # one journal column; inherently cramped for 3 maps
}

#: The default canvas, as a name — reports are the common case and the one that has a
#: hard constraint, so it stays the default the page-fitting behaviour is opt-out.
DEFAULT_SIZE = "page"


def resolve_canvas(
    size: str | Canvas | tuple[float, float | None] | float | None = None,
    zoom: float = 1.0,
) -> Canvas:
    """Normalize a ``size=`` argument, then apply ``zoom``.

    Accepts a preset name from :data:`CANVASES`, a :class:`Canvas`, a
    ``(width, max_height)`` pair whose height may be ``None``, or a bare number read as
    width in inches. ``None`` means the default.

    ``zoom`` is separate from ``size`` because they answer different questions -- *which
    canvas* versus *how big* -- and because scaling a preset is the common way to want a
    bigger figure without restating its shape. It is also separate from ``font_scale``,
    which moves type only: ``zoom`` grows the canvas and type follows it sub-linearly
    (see :data:`BASE_EXPONENT`), so ``zoom=2`` is a figure twice the size showing more
    detail, where ``font_scale=2`` is the same figure with twice the type.
    """
    if size is None:
        size = DEFAULT_SIZE
    if isinstance(size, Canvas):
        canvas = size
    elif isinstance(size, str):
        try:
            canvas = CANVASES[size]
        except KeyError:
            raise ValueError(
                f"unknown size {size!r}; expected one of {sorted(CANVASES)}, a "
                "Canvas, a (width, max_height) pair, or a width in inches"
            ) from None
    elif isinstance(size, tuple | list):
        if len(size) != 2:
            raise ValueError(
                f"size={size!r} should be (width, max_height) — pass None as the "
                "height for a figure that may grow as tall as its content"
            )
        canvas = Canvas(float(size[0]), None if size[1] is None else float(size[1]))
    elif isinstance(size, int | float):
        canvas = Canvas(float(size), None)
    else:
        raise TypeError(
            f"size={size!r} is not a preset name, Canvas, (width, max_height) pair "
            "or width in inches"
        )
    if not canvas.width > 0:
        raise ValueError(f"canvas width must be positive, got {canvas.width!r}")
    if not zoom > 0:
        raise ValueError(f"zoom must be positive, got {zoom!r}")
    return canvas.scaled(zoom)


def _base(length_in: float) -> float:
    """Return the base point size for a cell ``length_in`` inches across."""
    raw = BASE_PT_AT_1IN * max(length_in, 1e-3) ** BASE_EXPONENT
    return min(max(raw, MIN_BASE_PT), MAX_BASE_PT)


def diagram_scale_factor(
    default_figsize: tuple[float, float],
    *,
    size=None,
    zoom: float = 1.0,
) -> float:
    """How far a *fixed-proportion* figure can be scaled to sit on a canvas.

    A grid of maps can take a canvas' shape: it re-folds its panels and fills it. Some
    figures cannot. A Taylor diagram's radius is a standard deviation and a Target's
    rings must stay circular, so both are square by construction, and ``paired`` is the
    two side by side at a fixed 2:1. There is no honest way to make a square fill 16:9,
    so ``size`` cannot mean "become this shape" for them.

    It means *fit inside* instead: keep the diagram's own proportions and scale by the
    largest factor the canvas admits in both directions. ``size="page"`` is then exactly
    1.0, so the reviewed defaults are unchanged, and ``size="slide"`` gives the biggest
    square a slide has room for rather than one that overflows it — which is what the
    width ratio alone gave, having ignored the canvas height entirely.
    """
    canvas = resolve_canvas(size, zoom)
    height = default_figsize[1]  # only the height can bind; width scales by definition
    factor = canvas.width / PAGE_W
    if canvas.max_height is not None and height > 0:
        room = max(canvas.max_height - SUPTITLE_ALLOWANCE, 1e-3)
        factor = min(factor, room / height)
    return float(factor)


def type_scale(
    figsize: tuple[float, float],
    *,
    ncols: int = 1,
    nrows: int = 1,
    font_scale: float = 1.0,
    figure_ncols: int | None = None,
) -> dict[str, float]:
    """Concrete point size for every role in :data:`FONT_STEPS`.

    ``figsize``, ``ncols`` and ``nrows`` describe the grid the type has to live in; one
    cell is ``(figsize[0] / ncols, figsize[1] / nrows)``. The panel base comes from the
    cell's geometric mean, so a cell that is wide but short -- eight rows of maps
    stacked down a page -- gets smaller type than its width alone would suggest, which
    is right, since what is short is the space the title and the longitude labels have
    to share with the map. The figure base comes from the cell width alone; see
    :data:`FONT_STEPS`.

    ``figure_ncols`` overrides the column count used for that *figure* base only. It
    exists because a suptitle spans the page whatever grid is beneath it, so its size
    should not move with the column count -- and for the families that pre-date facet
    grids it never did, there being no such thing as a figure here that was not three
    columns wide. A one-column facet grid asking for the figure base off its own cell
    would get a 17pt suptitle where every other figure in the same report has 9.
    Callers with a real grid pass :data:`REFERENCE_GRID`'s column count; callers whose
    "figure" genuinely is one cell (a bokeh frame, via :func:`bokeh_scale`) leave it
    alone.

    ``font_scale`` multiplies every result, for "all of this a bit bigger" without
    disturbing the proportions -- the one knob that replaces retuning eleven numbers.
    """
    cell_w = figsize[0] / max(ncols, 1)
    cell_h = figsize[1] / max(nrows, 1)
    figure_w = figsize[0] / max(figure_ncols or ncols, 1)
    bases = {
        "panel": _base(math.sqrt(max(cell_w, 1e-3) * max(cell_h, 1e-3))),
        "figure": _base(figure_w),
    }
    scale = {}
    for role, (base, steps) in FONT_STEPS.items():
        size = bases[base] * STEP**steps * font_scale
        scale[role] = round(max(size, MIN_PT * font_scale), 1)
    return scale


#: The figure size a page-width row of three maps defaults to, and the grid it forms:
#: the shape :func:`reference_scale` reports sizes for, and the shape
#: :data:`BASE_PT_AT_1IN` is calibrated at.
REFERENCE_FIGSIZE = (PAGE_W, PAGE_W / 3.1)
REFERENCE_GRID = (3, 1)  # ncols, nrows


def reference_scale() -> dict[str, float]:
    """Return the scale at the default page-width row: what the documented sizes mean.

    Every ``*_kwargs`` default in the renderers is now computed per figure, so there is
    no literal dict for the docs (or for the "did you mean to put this inside
    ``title_kwargs``?" error) to point at. This is the one canonical instance: the sizes
    a default ``field_row`` actually gets, and the shape :data:`BASE_PT_AT_1IN` was
    calibrated at.
    """
    ncols, nrows = REFERENCE_GRID
    return type_scale(REFERENCE_FIGSIZE, ncols=ncols, nrows=nrows)


# --- figure sizing -----------------------------------------------------------------

#: Fraction of its grid cell that a map panel actually occupies horizontally, the rest
#: being the colorbar, its labels and the latitude labels. Two values because a grid
#: puts a vertical colorbar *beside* every panel, taking width, where a single row puts
#: horizontal bars below and takes none.
#:
#: Measured at the row height where the panel stops growing -- past that point extra
#: height becomes gap, so that is the size worth aiming for. It drifts a little with
#: type size (0.72 at ~10pt, 0.70 at ~11pt, since the latitude labels and colorbar take
#: a little more), which is why aiming at the plateau rather than at any one drawn
#: figure matters: read off a figure that was already too tall, it comes out low and the
#: row gets under-provisioned.
#:
#: The single-row figure is much the larger of the two because nothing sits beside its
#: panels at all -- the bars are underneath, so a panel gets almost the whole cell.
PANEL_W_FRACTION = 0.72
PANEL_W_FRACTION_HORIZONTAL_CBAR = 0.86

#: Vertical room a row needs beyond the map itself, as ``(ems of the row's own base
#: font, fixed inches)``: the panel title above, the coordinate labels below, and
#: constrained_layout's padding. Two terms because only some of that scales with type --
#: a title does, the layout engine's padding is a fixed fraction of an inch -- and
#: charging all of it per em over-allocates badly once the type grows.
#:
#: **Measured, and measured carefully**, because the obvious way to do it is wrong. The
#: first version took ``cell_height - panel_height`` off already-drawn figures, which
#: measures the slack a *previous* estimate produced rather than the requirement: it
#: came out at 8.1 em, roughly 4x too large, and inflated further when the type level
#: was raised -- about 0.9in of dead space per row, which is what made stacked
#: comparisons look stretched.
#:
#: These come from sweeping the row height and watching where the drawn panel stops
#: growing: below that the panel is smaller than it needs to be, above it every extra
#: inch lands in the gap between rows. ``row_height`` therefore aims at the plateau, and
#: the ems/fixed split is what keeps it there as the type size changes.
#:
#: Only the *grid* figure was badly wrong, and it is worth being clear why: charged per
#: row, its error multiplied by the row count, so a four-row comparison carried four
#: times the dead space. The single-row figure it was derived alongside landed within
#: 0.11in of its plateau all along -- its overhead really is that large, because the
#: colorbars and their labels sit below the maps rather than beside them, and most of
#: that stack is a fixed height rather than a multiple of the type.
ROW_OVERHEAD = (1.6, 0.19)
ROW_OVERHEAD_HORIZONTAL_CBAR = (2.6, 1.01)

#: Aspect ratios (lon span / lat span) outside which a map is letterboxed rather than
#: sized to fit: past these the row would be a sliver or taller than the page, and a
#: band of white above and below the map is the lesser evil.
ASPECT_LIMITS = (0.3, 4.0)

#: Fraction of its cell a *facet* panel occupies horizontally, the counterpart of
#: :data:`PANEL_W_FRACTION` for a grid whose colorbar is shared by every panel rather
#: than drawn per row. With no bar in the cell, only the latitude labels and the
#: inter-panel padding come out of it, so the panel keeps materially more of its width.
FACET_PANEL_W_FRACTION = 0.88

#: How hard :func:`facet_layout` argues against blank cells, per unit of blank *share*
#: (blanks / cells). Pure aspect-matching will happily leave a 6-panel sequence as 5x2
#: — four of ten cells empty — because those cells happen to be the right shape; for an
#: ordered series of maps that reads as a mistake rather than as a layout. The weight
#: makes a layout be a good deal closer in aspect to justify each blank it adds, which
#: recovers the grid a person would have drawn without forbidding ragged ones outright
#: (7 panels as 2x4 is still right).
#:
#: Raised from 1.5 when :data:`SUPTITLE_ALLOWANCE` came down to its measured 0.35in: the
#: extra usable height shifted every cell aspect slightly and tipped 9 panels from 3x3
#: to 2x5 — one blank cell where there had been none, exactly the outcome this weight
#: exists to prevent. 2.0 restores it, and across 105 panel-count/aspect combinations it
#: moves only two others (13 and 14 panels of a tall domain), both to layouts with
#: *fewer* blanks than before. So it is a strict improvement on the stated criterion
#: rather than a trade.
BLANK_CELL_WEIGHT = 2.0

#: Aspect ratios at which the map's own shape overrides the family's default colorbar
#: orientation: wider than the first, bars go horizontally below; narrower than the
#: second, they go vertically beside.
#:
#: A bar wants to run along the panel's *longer* edge -- it comes out longer, so more of
#: its tick labels fit, and its thickness is taken out of the dimension with more to
#: give. On that alone the switch would sit at 1.0, but the two orientations do not cost
#: the same thing. Horizontal bars are charged **per row**
#: (:data:`ROW_OVERHEAD_HORIZONTAL_CBAR` is ~0.8in more fixed height than the vertical
#: case) while a vertical bar takes its width once and is reused down a column; they buy
#: ~19% more panel width in exchange. Which side of that trade you want depends on how
#: many rows there are, and the aspect ratio alone cannot tell you.
#:
#: So the aspect only decides the cases where it is *unambiguous* -- a 3:1 box gains
#: little from a bar down its short side, a 1:3 one gains little from a bar under its
#: narrow bottom -- and everything between keeps its family's default: vertical for a
#: single map row as for a stacked grid (bars beside, so a one-row comparison reads like
#: one row of a grid on the same page), with ``colorbar_kwargs={"orientation":
#: "horizontal"}`` moving them below. A single section or time-depth row stays
#: horizontal: its panels are so flat that a bar down their side is a sliver.
COLORBAR_ASPECT_FORCES_HORIZONTAL = 2.5
COLORBAR_ASPECT_FORCES_VERTICAL = 0.8


def colorbar_is_horizontal(
    aspect: float, *, default_horizontal: bool, requested: str | None = None
) -> bool:
    """Whether this map's colorbars should sit below it rather than beside it.

    ``default_horizontal`` is what the plot family would do left alone; the aspect ratio
    overrides it only outside :data:`COLORBAR_ASPECT_FORCES_HORIZONTAL` /
    :data:`COLORBAR_ASPECT_FORCES_VERTICAL`.

    ``requested`` is the caller's own ``colorbar_kwargs={"orientation": ...}``, which
    wins outright -- and, importantly, is then used to size the figure. Overriding the
    orientation used to change only where the bars were drawn while the row height went
    on reserving space for the orientation the function would have picked, which cost a
    grid 37% of its panel, silently.
    """
    if requested is not None:
        return str(requested).lower().startswith("h")
    aspect = clamp_aspect(aspect)
    if aspect >= COLORBAR_ASPECT_FORCES_HORIZONTAL:
        return True
    if aspect <= COLORBAR_ASPECT_FORCES_VERTICAL:
        return False
    return default_horizontal


def clamp_aspect(aspect: float) -> float:
    """``aspect`` brought inside :data:`ASPECT_LIMITS`, guarding against zero spans."""
    lo, hi = ASPECT_LIMITS
    if not math.isfinite(aspect) or aspect <= 0:
        return 1.0
    return float(min(max(aspect, lo), hi))


#: Height (inches) held back from a capped canvas for the figure's own suptitle, which
#: sits outside every row. A suptitle measures ~0.27in drawn; the rest is margin, since
#: over-reserving here only costs a little row height while under-reserving pushes the
#: figure past the page it has to fit. It was 0.8in, which made the cap bind sooner than
#: it needed to and squeezed rows for space nothing was using.
#:
#: :func:`row_height` and :func:`facet_layout` must agree about this: a layout chosen
#: against the full page and then drawn into a shorter one is a layout chosen for a
#: figure that does not exist.
SUPTITLE_ALLOWANCE = 0.35


#: What a *series* (line) panel wants, the counterparts of the map constants above.
#:
#: There is no data aspect to read for a line panel — x is time and y is a physical
#: quantity, so its shape is a design choice rather than a measurement, which is the
#: honest replacement for a map's ``lon_span / lat_span``. 2.6 is a shade wider than
#: the 3:1 a page-width row of three maps gives each of them, which suits a time axis
#: carrying years of dates.
#:
#: ``SERIES_PANEL_W_FRACTION`` is well above :data:`PANEL_W_FRACTION` because no
#: colorbar takes width — only the y-axis label and its tick labels do, ~0.8in of a
#: page. Measured off drawn figures: a page-width panel comes out 7.71in of 8.5.
#:
#: ``SERIES_OVERHEAD`` is :data:`ROW_OVERHEAD`'s counterpart: a title above, date labels
#: and the axis label below. **Measured, not assumed** — but not by the plateau sweep
#: :data:`ROW_OVERHEAD` used, which does not apply here: a map panel stops growing once
#: its aspect ratio is satisfied, and a line panel, having no aspect to satisfy, keeps
#: taking whatever height is left. Sweeping 1.2-4.2in of row height gives a slack
#: that rises slowly from 0.74in to 0.86in — the growth being the type itself — and
#: 2.9 em + 0.19in fits both ends to within 0.02in. The seed of 1.6 em borrowed from
#: ``ROW_OVERHEAD`` under-provisioned by ~0.3in, which is not a squeezed panel here (a
#: line panel has no minimum) but a figure a third of an inch shorter per row than the
#: aspect asked for.
SERIES_ASPECT = 2.6
SERIES_PANEL_W_FRACTION = 0.90
SERIES_OVERHEAD = (2.9, 0.19)

#: What a *section* (depth-by-distance) panel wants. Its x is kilometres and its y is
#: metres -- no physical ratio between the two to read, so like :data:`SERIES_ASPECT`
#: this is a design choice rather than a measurement. Wide, because along-path
#: distance routinely dwarfs the water column it cuts through, and kept comfortably
#: under :data:`COLORBAR_ASPECT_FORCES_HORIZONTAL` so a horizontal colorbar (natural
#: for a wide panel) stays the family's own choice rather than an aspect override.
SECTION_ASPECT = 2.2

#: What a *profile* (value-by-depth) panel wants. Portrait, unlike every other line
#: or map family here: a water column is read top-to-bottom, and a wide-format panel
#: would waste most of its width on a physically narrow story. A design choice, like
#: :data:`SERIES_ASPECT` and :data:`SECTION_ASPECT` -- there is no lon/lat span (or
#: any other physical ratio) to measure a profile panel's shape from either.
PROFILE_ASPECT = 0.62

#: What a property-property (``XY``/``TS``) panel wants: close to square, a shade
#: portrait. Two physical quantities have no natural ratio to measure a panel's shape
#: from, so like :data:`PROFILE_ASPECT` and :data:`SERIES_ASPECT` this is a design
#: choice; 0.9 puts a page-width 2x3 grid at about 8.5 x 7 inches.
XY_ASPECT = 0.9

#: :data:`SERIES_PANEL_W_FRACTION` less the width a figure-level vertical colour bar
#: (``color_by=``) takes from the grid: the bar, its pad and its tick labels come to
#: roughly 0.9in of a page-width canvas.
XY_PANEL_W_FRACTION_COLORBAR = 0.80

#: Height of a residual strip as a fraction of the panel it sits under. A difference
#: *map* is a third panel of equal weight because it needs its own colour scale; a
#: difference *series* is conventionally a thin strip below the data it belongs to.
RESIDUAL_FRACTION = 0.35


def row_height(
    aspect: float,
    *,
    nrows: int = 1,
    ncols: int = 3,
    canvas: Canvas | None = None,
    font_scale: float = 1.0,
    horizontal_colorbar: bool = False,
    panel_w_fraction: float | None = None,
    overhead: tuple[float, float] | None = None,
) -> float:
    """Height (inches) of one row of maps: the map, plus the type around it.

    ``aspect`` is the map's ``lon_span / lat_span``. The map's height follows from that
    and from the width one cell of the canvas has to spare (:data:`PANEL_W_FRACTION`).
    The rest of the row is text overhead (:data:`ROW_OVERHEAD`), and that is where this
    turns circular: part of the overhead is a multiple of the font size, the font size
    comes from the cell size, and the cell size is what we are solving for. The loop
    settles it. Since the base grows as the cell's size to the power 0.6 and the
    overhead is only a fraction of the row, each pass moves the answer by a fraction of
    the last, so three agree to well under a tenth of a point.

    ``overhead`` overrides which ``(em, fixed inches)`` pair is charged for the text
    around the panel, for a family whose panel is not a map at all — a series panel has
    a title and date labels but no colorbar stack (:data:`SERIES_OVERHEAD`). Left
    ``None`` it follows ``horizontal_colorbar``, so every map family is unaffected.

    ``panel_w_fraction`` is how much of its cell the map itself gets, the rest being the
    colorbar and labelling. It is a parameter rather than a constant because a facet
    grid shares one colorbar across every panel instead of one per row, so its panels
    keep materially more of their cell (:data:`FACET_PANEL_W_FRACTION`). Left ``None``
    it follows the colorbar orientation, the other thing that decides how much of the
    cell the bar takes.

    The result is the row height at which the maps are *not* squeezed and no more —
    deliberately tight, since slack here is dead space between rows. This figure being
    too generous (~0.9in a row) is what made stacked comparisons look stretched.

    If the canvas caps its height, the result is capped so ``nrows`` rows fit inside it,
    squeezing the maps -- the honest outcome for something that has to paginate. An
    uncapped canvas (``Canvas.max_height is None``, i.e. ``size="free"``) instead lets
    the figure grow, so every row keeps the height its aspect ratio asked for.
    """
    canvas = canvas or CANVASES[DEFAULT_SIZE]
    cell_w = canvas.width / max(ncols, 1)
    if panel_w_fraction is None:
        panel_w_fraction = (
            PANEL_W_FRACTION_HORIZONTAL_CBAR
            if horizontal_colorbar
            else PANEL_W_FRACTION
        )
    panel_h = cell_w * panel_w_fraction / clamp_aspect(aspect)
    em, fixed = overhead or (
        ROW_OVERHEAD_HORIZONTAL_CBAR if horizontal_colorbar else ROW_OVERHEAD
    )
    height = panel_h
    for _ in range(3):
        base = _base(math.sqrt(cell_w * height)) * font_scale
        height = panel_h + em * base / 72.0 + fixed
    if canvas.max_height is not None:
        cap = (canvas.max_height - SUPTITLE_ALLOWANCE) / max(nrows, 1)
        height = min(height, cap)
    return float(height)


#: Vertical room each row *after the first* needs in a facet grid, each as ``(ems of the
#: row's base font, fixed inches)`` like :data:`ROW_OVERHEAD`: the gap between one row's
#: map and the next one's, plus — when every row carries its own title — the title. Less
#: than a self-contained row needs, because a facet grid shares its decorations: titles
#: on the top row, longitude labels on the bottom. Charging every row for a full set
#: leaves the rows visibly adrift from each other.
#:
#: The split falls out of what each thing *is*, which is why the units matter: a title
#: is pure type and scales with it, while the inter-row padding is a fixed fraction of
#: an inch that ``constrained_layout`` applies whatever the font size. Measured by
#: drawing facet grids and subtracting the text inside each row boundary from the
#: boundary itself — a title runs ~1.0 em and the padding ~0.17in, near enough constant
#: across 3x2, 3x3, 3x4 and 2x3.
#:
#: Both were previously stated in ems alone and scaled against the ``ROW_OVERHEAD_EM =
#: 8.1`` that :data:`ROW_OVERHEAD` replaced: 5.0 em between them, which charged more for
#: an *extra* row than the first row itself cost and left ~0.6in of slack at every row
#: boundary on a grid of three rows or more. On a page-capped grid that surfaced not as
#: visible slack but as panels squeezed to make room for it, which is why it had gone
#: unnoticed.
#:
#: The plateau sweep that measured :data:`ROW_OVERHEAD` cannot be used here: a facet
#: grid's type comes from its figsize, so forcing the height changes the type too, and
#: past a point large type eats the cell width and the panels shrink again — the curve
#: is not monotone and has no plateau to find.
ROW_GAP = (0.0, 0.17)
ROW_TITLE = (1.1, 0.0)

#: What a facet grid needs *once*, regardless of row count, as ``(em, fixed inches)``:
#: the top row's title, the bottom row's longitude labels, the shared colorbar with its
#: own label and ticks, and the outer padding.
#:
#: Not :data:`ROW_OVERHEAD`, which is the same quantity for a ``field_grid`` row and
#: comes out 0.36in smaller — a facet grid carries one colorbar for the whole figure
#: where a grid row carries its own, and that stack has to go somewhere. Using the
#: grid's figure here under-provisioned every facet grid, and since the shortfall is
#: fixed rather than per-row it hurt *fewest*-row grids worst: a 3x2 came out with
#: smaller panels than a 3x3 of the same maps, which is the wrong way round.
#:
#: Measured as ``fig_height - nrows * panel_height - (nrows - 1) * gap`` on drawn grids,
#: which is ~0.75-0.85in across 3x3, 3x4 and 2x3 (the 3x2 reading is not usable: its
#: panels were height-limited, so its panel height is not the one the model is solving
#: for).
FACET_OVERHEAD = (1.6, 0.55)


def facet_figsize(
    aspect: float,
    *,
    nrows: int,
    ncols: int,
    title_every_row: bool = True,
    canvas: Canvas | None = None,
    font_scale: float = 1.0,
    panel_w_fraction: float = FACET_PANEL_W_FRACTION,
) -> tuple[float, float]:
    """Figure size for a facet grid, charging shared decorations only once.

    :func:`auto_figsize` multiplies one self-contained row's height by the row count,
    which is right for a stack of independent rows and wrong for a grid whose rows
    share their titles and axis labels — there the second and later rows need a gap and
    (sometimes) a title, not a title *and* a set of longitude labels *and* the padding
    for both.

    Same circular solve as :func:`row_height`: the overhead is a multiple of the font
    size, the font size comes from the cell size, and the cell size is what is being
    solved for. Three passes settle it for the same reason.

    Capped by the canvas, if the canvas caps its height at all. A one-column grid of
    wide maps hits that cap and is squeezed, exactly as before this function existed, so
    the saving only appears where the figure was not canvas-limited to begin with, which
    is where the slack was. An uncapped canvas (``size="free"``) never squeezes.
    """
    canvas = canvas or CANVASES[DEFAULT_SIZE]
    cell_w = canvas.width / max(ncols, 1)
    panel_h = cell_w * panel_w_fraction / clamp_aspect(aspect)
    nrows = max(nrows, 1)
    # the shared decorations are charged once; each further row adds only a gap, plus a
    # title if it carries its own
    em, fixed = FACET_OVERHEAD
    for term in (ROW_GAP, ROW_TITLE if title_every_row else (0.0, 0.0)):
        em += (nrows - 1) * term[0]
        fixed += (nrows - 1) * term[1]

    height = panel_h * nrows
    for _ in range(3):
        base = _base(math.sqrt(cell_w * height / nrows)) * font_scale
        height = panel_h * nrows + em * base / 72.0 + fixed
    if canvas.max_height is not None:
        height = min(height, canvas.max_height - SUPTITLE_ALLOWANCE)
    return (canvas.width, float(height))


def facet_layout(
    n: int,
    aspect: float,
    *,
    canvas: Canvas | None = None,
    blank_weight: float = BLANK_CELL_WEIGHT,
) -> tuple[int, int]:
    """Return ``(ncols, nrows)`` for ``n`` panels of a map with the given aspect ratio.

    The orientation of a facet grid is not a free choice: a wide domain (a Gulf of
    Mexico box, ``aspect`` ~4) stacks down the page one panel per row, while a tall one
    (a California Current box, ~0.35) spreads across it, and getting this backwards
    wastes most of the page on white space. So rather than a ``ncols=`` parameter with a
    guessed default, every candidate is scored and the best one returned.

    The score is how far the resulting *cell* is from the shape the map wants, measured
    as a log ratio so that being twice as wide as wanted costs the same as being half as
    wide — an asymmetric error would bias every domain toward one orientation. Blank
    cells are then charged for (:data:`BLANK_CELL_WEIGHT`), because these panels are
    normally an ordered series and a grid with a third of its cells empty reads as a
    bug in a way that a merely imperfect aspect ratio does not.

    The shape being matched is the ``canvas``, less :data:`SUPTITLE_ALLOWANCE`, so the
    layout is chosen against the space the figure will actually be drawn into. That
    makes the canvas load-bearing rather than cosmetic: scored against a portrait page,
    a sequence of wide maps stacks into a column: right for a report and exactly wrong
    for ``size="slide"``, where the same panels want to spread across 16:9.

    An uncapped canvas (``size="free"``) has no height to match, so the page's is used
    for scoring. The figure is still free to grow; only the *choice of grid* needs a
    target shape, and "as tall as it likes" gives none.
    """
    if n <= 0:
        raise ValueError(f"a facet grid needs at least one panel, got {n}")
    canvas = canvas or CANVASES[DEFAULT_SIZE]
    want = clamp_aspect(aspect)
    height = canvas.max_height if canvas.max_height is not None else PAGE_H
    usable_h = max(height - SUPTITLE_ALLOWANCE, 1e-3)

    best, best_cost = (1, n), math.inf
    for ncols in range(1, n + 1):
        nrows = math.ceil(n / ncols)
        cell_aspect = (canvas.width / ncols) / (usable_h / nrows)
        cells = ncols * nrows
        cost = abs(math.log(cell_aspect / want)) + blank_weight * (cells - n) / cells
        if cost < best_cost:
            best, best_cost = (ncols, nrows), cost
    return best


#: A map grid of unordered panels is at most this many columns wide, and at most
#: :data:`WIDE_MAP_GRID_COLS` once the domain is wider than :data:`WIDE_MAP_ASPECT`.
MAP_GRID_COLS = 3
WIDE_MAP_GRID_COLS = 2
WIDE_MAP_ASPECT = 1.6


def map_grid_layout(n: int, aspect: float) -> tuple[int, int]:
    """Return ``(ncols, nrows)`` for ``n`` unordered maps of the given aspect ratio.

    The column count depends on the *domain*, never on how many panels there happen to
    be: three across for an ordinary box, two for a domain wider than
    :data:`WIDE_MAP_ASPECT` (a basin-wide strip, where three panels would each be a
    sliver). A set smaller than that simply fills one row. So a page of two variables
    or three has the panels of a page of nine -- :func:`facet_layout`, which scores the
    page's shape against the cells, instead stacked two or three wide maps down the
    page, each as large as the whole page allows, and one panel size read as "a page of
    its own" depending only on the variable count.
    """
    if n <= 0:
        raise ValueError(f"a map grid needs at least one panel, got {n}")
    wide = clamp_aspect(aspect) > WIDE_MAP_ASPECT
    ncols = min(n, WIDE_MAP_GRID_COLS if wide else MAP_GRID_COLS)
    return ncols, math.ceil(n / ncols)


def auto_figsize(
    aspect: float,
    *,
    nrows: int = 1,
    ncols: int = 3,
    canvas: Canvas | None = None,
    font_scale: float = 1.0,
    horizontal_colorbar: bool = False,
    panel_w_fraction: float = PANEL_W_FRACTION,
    overhead: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Figure size for ``nrows`` rows of maps of the given aspect ratio on ``canvas``.

    Thin wrapper over :func:`row_height`: the width is the canvas', and the height is as
    many rows as asked for. ``overhead`` is passed through for a non-map family; see
    :func:`row_height`.
    """
    canvas = canvas or CANVASES[DEFAULT_SIZE]
    height = row_height(
        aspect,
        nrows=nrows,
        ncols=ncols,
        canvas=canvas,
        font_scale=font_scale,
        horizontal_colorbar=horizontal_colorbar,
        panel_w_fraction=panel_w_fraction,
        overhead=overhead,
    )
    return (canvas.width, height * max(nrows, 1))


# --- interactive (bokeh) -------------------------------------------------------------

#: CSS pixels per inch, the unit bokeh's ``frame_width``/``frame_height`` are in. Needed
#: to ask :func:`type_scale` -- which thinks in inches -- about a bokeh frame.
CSS_PX_PER_INCH = 96.0

#: Points per CSS pixel. Bokeh font sizes are CSS ``pt``, which is 4/3 of a CSS pixel,
#: whereas matplotlib's point is 1/72 inch. Without this conversion the same physical
#: size would come out a third too small interactively -- the two renderers visibly
#: disagreeing about a plot they are supposed to draw identically.
PT_PER_CSS_PX = 4.0 / 3.0

#: ``our role -> bokeh's`` name in a holoviews ``fontsize`` option dict. ``metrics`` has
#: no entry: the interactive renderer folds the metrics into a panel title (bokeh has no
#: equivalent of a free-floating text box), so they are already covered by ``title``.
_BOKEH_KEYS: dict[str, str] = {
    "title": "title",
    "axes_label": "labels",
    "tick_label": "ticks",
    "colorbar_label": "clabel",
    "colorbar_tick": "cticks",
    "legend": "legend",
}


def bokeh_scale(
    frame_px: tuple[float, float], *, font_scale: float = 1.0
) -> dict[str, str]:
    """Every role of :func:`type_scale`, as a bokeh CSS-point string, for one frame.

    Same scale as the static renderer, converted twice: pixels to inches to ask
    :func:`type_scale` for point sizes, then matplotlib points to bokeh's CSS points.
    A bokeh ``frame_width`` is the plot frame itself rather than a grid cell containing
    it, so it is passed as a one-cell grid.

    Keyed by *our* role names, so a renderer can also reach a role bokeh's own
    ``fontsize`` dict has no key for -- a ``hv.Labels`` element's ``text_font_size``,
    say. :func:`bokeh_fontsize` is this renamed into that dict.
    """
    figsize = (frame_px[0] / CSS_PX_PER_INCH, frame_px[1] / CSS_PX_PER_INCH)
    scale = type_scale(figsize, ncols=1, nrows=1, font_scale=font_scale)
    return {role: bokeh_pt(size) for role, size in scale.items()}


def bokeh_fontsize(
    frame_px: tuple[float, float],
    *,
    font_scale: float = 1.0,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Holoviews ``fontsize`` option dict for a frame ``frame_px`` CSS pixels in size.

    :func:`bokeh_scale` with the roles renamed to the keys holoviews knows, dropping the
    ones it has no slot for.
    """
    scale = bokeh_scale(frame_px, font_scale=font_scale)
    out = {bokeh: scale[role] for role, bokeh in _BOKEH_KEYS.items()}
    out.update(extra or {})
    return out


def bokeh_pt(size_pt: float) -> str:
    """One matplotlib point size as a bokeh CSS-point string, e.g. ``"7.1pt"``."""
    return f"{round(size_pt * PT_PER_CSS_PX, 1):g}pt"


def frame_px(
    aspect: float, *, width_px: float = 260.0, font_scale: float = 1.0
) -> tuple[int, int]:
    """Bokeh ``(frame_width, frame_height)`` for a map of the given aspect ratio.

    The static renderer sizes its panels to the data's aspect ratio rather than a fixed
    box (see :func:`row_height`); a fixed interactive frame would letterbox exactly the
    domains the static one fits. ``font_scale`` is accepted and ignored -- a bokeh frame
    excludes its own decorations, so bigger type grows the plot around the frame rather
    than taking room from it -- so that callers can pass it uniformly.
    """
    del font_scale  # frame_* excludes decorations; type does not eat into it
    height = width_px / clamp_aspect(aspect)
    return round(width_px), round(height)
