"""Backend-agnostic plot specification.

A :class:`PlotSpec` says *what* to draw — a family, the prepared comparisons, and
styling options — but nothing about *how*. Renderers registered in
:mod:`ocean_metrics.plot.registry` consume it, so the same spec can be drawn statically
with matplotlib or interactively with holoviews by naming a different renderer.

``items`` is the payload: one entry per comparison, each with the aligned pair and
the metadata a renderer needs to label it. That is deliberately the shape the plotting
functions already accept, so specs route rather than duplicate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["FAMILIES", "PlotSpec", "UnusableOptions"]

#: Plot families a renderer may implement. A renderer need not support all of them —
#: :func:`ocean_metrics.plot.registry.render` reports clearly when one is missing, and the
#: holoviews renderer deliberately delegates ``taylor`` back to matplotlib.
#:
#: The two ``*_movie`` families are the animated forms of the two static map families,
#: paired as ``field_grid``/``field_movie`` (a comparison row, stacked down the page or
#: played) and ``field_facet``/``facet_movie`` (one source's facet axis, laid out or
#: played). Each is a family of its own rather than a ``mode=`` on its static twin
#: because the frames are a different payload: a movie's items *are* the sequence, so
#: the family has to say whether that sequence becomes panels or frames.
#: ``series`` is the line family — x=time, y=variable. It is named for the *shape of the
#: data* rather than for a mark, because ``mark`` is already an independent option here
#: and that family accepts ``mark="line"``/``"line+marker"``/``"step"``; a family called
#: ``line`` would invite reading the two as one thing.
FAMILIES = (
    "field_row",
    "field_grid",
    "field_facet",
    "field_map_grid",
    "field_movie",
    "facet_movie",
    "series",
    "section",
    "section_row",
    "cross",
    "time_depth",
    "time_depth_row",
    "profile",
    "XY",
    "skill_map",
    "taylor",
    "target",
    "paired",
    "portrait",
    "metrics_series",
    "locations",
)


class UnusableOptions(TypeError):
    """A draw call was given options the figure it resolved to does not take.

    A ``TypeError`` -- so a caller that never heard of it still sees the usual error --
    that also says *which* options in :attr:`options`, so one that can tell them apart
    (a suite's ``defaults.plot`` options, which suit some pages and not others) does not
    have to read them back out of the message.
    """

    def __init__(self, message: str, options: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.options = tuple(options)


@dataclass
class PlotSpec:
    """What to draw: a family, the comparisons to draw, and styling options.

    Parameters
    ----------
    family
        One of :data:`FAMILIES`.
    items
        One dict per comparison: ``aligned`` (the test/reference/difference Dataset),
        plus optional ``metrics``, ``units``, ``standard_name`` and ``label``. The
        ``field_facet`` family is the exception, carrying a single item with ``field``
        (one DataArray) and ``facet_dim`` instead of ``aligned`` — it draws one source
        rather than a pair, so there is no aligned trio to carry. ``facet_movie``
        carries that same single item, being ``field_facet`` played rather than laid
        out; ``field_movie`` carries ``field_grid``'s list, one entry per frame, each
        optionally naming its ``frame_label``. ``skill_map`` is the other exception: its
        items carry ``skill`` (a Dataset of one 2-D map per metric) and ``metric_names``
        in place of ``aligned``, because its panels are *metrics of* a comparison rather
        than the comparison's own fields — the ``metrics`` record is still there, as the
        overall value each panel is annotated with.

        The summary families (``taylor``, ``target``, ``paired``, ``portrait``) are
        the smallest items of all: ``metrics`` and ``label``, plus an optional
        ``units`` (the reference's units, read for the absolute-axes
        ``normalize=False`` labels; a pooled comparison with nothing to read it from
        carries ``None``), with no field payload at all. That is not a subset of the
        others but the whole of what a diagram of points reads, and it is what lets
        those families pool comparisons the map families could not share a figure
        with — a scored map, an unscored one and a station series are all one record
        of scalars here. See :meth:`ocean_metrics.comparison.ComparisonSet._metric_items`.
        ``portrait`` reads the same item but draws it differently from the other
        three: rather than a diagram of points, it pivots the records into a heatmap —
        rows and columns named by two record fields (``variable``/``test`` by
        default), each cell one metric's value, colour and all. It is the scoreboard
        counterpart to ``skill_map``'s map panels, not a fourth point diagram.
        ``metrics_series`` takes the same item once more and draws the records as
        lines against time (each record's ``time`` is its x), one panel per metric --
        see :mod:`ocean_metrics.plot.metrics_series`.

        ``skill_map`` items carry one further *optional* key, ``stations``: a dict of
        ``lon``, ``lat``, ``names`` and ``values`` (one array per metric), drawn as
        dots in each panel's own colour scale on top of the interpolated surface. Only
        :func:`ocean_metrics.plot.map_metrics.build_items` sets it — a scored comparison's
        own maps have no scattered stations to mark, and an item without the key draws
        exactly as before.

        ``series`` carries ``field_grid``'s list too, with each ``aligned`` 1-D on
        ``time`` rather than 2-D on a grid (position and depth riding as scalar
        coordinates). Its items are *not* one per row, unlike ``field_grid``'s: the
        family bins them into panels by variable and overlays them by source (see
        :func:`ocean_metrics.plot.series.compose`), so one item is a pair of lines rather
        than a row. ``aligned`` usually carries the ``test``/``reference``/
        ``difference`` trio, but a single source with nothing compared against it
        instead carries one variable named ``value`` — no ``difference``, ``metrics``
        is ``None``, and ``labels`` is a 1-tuple of the one source's name. Such an
        item draws one solid line (see
        :func:`ocean_metrics.plot.series.item_roles`/``line_specs``), with no
        statistics box and no residual (``residual=True`` is refused if any item in
        the figure is this shape).

        ``section`` joins ``field_facet`` as a single-source exception: one item,
        carrying ``field`` (one DataArray) rather than ``aligned``. Its ``field``
        has two axes rather than ``field_facet``'s horizontal pair — a vertical
        axis (native s-levels or fixed depths) and one along-path axis carrying
        1-D ``lon``/``lat`` coordinates (see
        :func:`ocean_metrics.align.path_of`) — so it draws as one depth-by-distance
        panel rather than map panels. Built by
        :meth:`ocean_metrics.field.Field.as_item`. More than one item (a
        :class:`~ocean_metrics.field.FieldSet` of several sections) draws as a
        stacked column of panels, one per item -- see
        :func:`ocean_metrics.plot.matplotlib_renderer.section_grid` /
        :func:`ocean_metrics.plot.holoviews_renderer._section_grid` -- sharing one
        colour scale and colorbar when every item is the same variable in the same
        units, and each panel its own otherwise. Different items may run along
        different x quantities (kilometres along a transect, degrees along a
        meridional slab), so no x axis is shared between panels.

        ``section_row`` is that comparison counterpart: ``field_row``'s item shape
        (``aligned`` carrying the ``test``/``reference``/``difference`` trio, plus
        ``metrics``/``units``/``standard_name``/``depth``/``time``/``labels``) but
        each lane two-dimensional on depth and along-path distance rather than
        longitude and latitude, fixed-depth (``z``, negative-down) on every lane —
        two sources' native verticals share no axis to compare on, so a comparison
        section is never native s-levels the way a model-only ``section`` may be.
        Built by :meth:`ocean_metrics.comparison.Comparison.as_item` for a
        comparison whose ``select`` cuts a transect (see
        :attr:`~ocean_metrics.comparison.Comparison.is_section`). A single item draws
        as one ``test | reference | difference`` row; more than one (a
        :class:`~ocean_metrics.comparison.ComparisonSet` of several section
        comparisons) draws as a stacked grid, one row per item, each carrying its
        ``row_label`` -- see :func:`ocean_metrics.plot.matplotlib_renderer
        .section_row_grid` / :func:`ocean_metrics.plot.holoviews_renderer
        ._section_row_grid`. Every row takes its x quantity from its own geometry
        (kilometres along a transect, degrees along a meridional slab), so no x
        axis is shared between rows; depth reads positive-down on every panel.

        ``cross`` carries exactly two ``section``-shaped items -- one along each
        grid direction through one lon/lat point or grid-index pair (see
        :mod:`ocean_metrics.transect`'s ``cross``/windowed-grid forms), each
        windowed to a half-width of grid cells either side of that point rather
        than running the whole line. The two share one colour scale (the same
        variable) but draw as two independent panels, each titled by its own
        item's ``label`` (which grid dimension it holds fixed) and its own
        ``path_note`` -- there is no ``test``/``reference``/``difference`` trio
        here, only two cuts through the same field. ``options["orientation"]``
        lays them out stacked (``"vertical"``, the default) or side by side
        (``"horizontal"``). Built by
        :meth:`ocean_metrics.field.Cross.plot`, which is also the only way to
        reach this family -- a cross does not fit :func:`ocean_metrics.transect
        .apply_transect`'s one-``Dataset``-in-one-``Dataset``-out contract (it
        is two independent reductions), so :func:`ocean_metrics.field.field`
        builds it from two ordinary :class:`~ocean_metrics.field.Field` objects rather
        than one prepared item the way ``section`` is.

        ``time_depth`` is ``section``'s other single-source exception: one or
        more items, each carrying ``field`` (one DataArray) at a fixed lon/lat
        with exactly a time axis and a vertical axis standing — a
        ``timeSeriesProfile`` station's own shape, or any point a bare
        :class:`~ocean_metrics.field.Field` reduced no further than that. Each
        item draws as one panel with time on x and depth on y (inverted, surface
        at top), coloured by value — scatter markers for a ragged record, a
        mesh for a dense one (see :func:`ocean_metrics.plot.time_depth.default_mark`).
        A single item draws as one figure; more than one (a
        :class:`~ocean_metrics.field.FieldSet` of several stations/moorings) draws
        as a stacked column of panels, one per item, rather than any overlay or
        facet of its own -- see :func:`ocean_metrics.plot.matplotlib_renderer
        .time_depth_grid` / :func:`ocean_metrics.plot.holoviews_renderer
        ._time_depth_grid`. Built by :meth:`ocean_metrics.field.Field
        ._time_depth_item` (one item) and :meth:`ocean_metrics.field.FieldSet
        ._time_depth_items` (the list).

        ``time_depth_row`` is that comparison counterpart: ``section_row``'s item
        shape (``aligned`` carrying the ``test``/``reference``/``difference``
        trio, plus ``metrics``/``units``/``standard_name``/``depth``/``time``/
        ``labels``) but each lane two-dimensional on time and depth rather than
        depth and along-path distance -- a bare ``timeSeriesProfile`` reference
        pools both its own axes rather than reducing to one of them (see
        :attr:`~ocean_metrics.comparison.Comparison.is_time_depth`), the vertical
        axis riding the reference's own levels the same way a profile's does,
        both lanes time-matched onto the station's own visits first (see
        :func:`ocean_metrics.align._match_time_and_depth`). Built by
        :meth:`ocean_metrics.comparison.Comparison.as_item`, whose own ``family``
        reads ``"time_depth"`` (:attr:`~ocean_metrics.comparison.Comparison
        .family`) — the same name the single-source item above uses, since it is
        the same *kind* of panel, just a row of three rather than one — and is
        translated to this family, a distinct one, only where a plot is actually
        built (:meth:`~ocean_metrics.comparison.Comparison.plot`,
        :meth:`~ocean_metrics.comparison.ComparisonSet.plot`), the same split
        ``section``/``section_row`` already makes for the analogous single-source
        vs. comparison shapes. A set of several stacks as a grid of rows, one per item
        (:func:`ocean_metrics.plot.matplotlib_renderer.time_depth_row_grid`), the
        same way ``section_row`` does — a set's ``.movie()`` refuses it outright,
        having no further axis left to step through as frames once both are already
        pooled into one metric.

        ``profile`` carries ``field_grid``'s list, one item per station/cast, each
        ``aligned`` 1-D on the vertical axis (``z``, ``depth``, or ``sigma0`` for an
        isopycnal profile) rather than on ``time`` -- the vertical twin of
        ``series``, drawn with depth on the y-axis (inverted, surface at top) and
        the compared value on x. A profile item's ``aligned`` never carries
        ``attrs["actual_depth"]``: depth is the axis every line already draws
        against, not a single number to style a line by. A cast's own instant, if
        it has one, rides as a scalar ``time`` coordinate instead (read by
        :func:`ocean_metrics.plot.profile.panel_title` for identity and by
        :mod:`ocean_metrics.plot.style` as the marker channel, in the same slot
        ``series`` gives its own ``depth``) -- several casts at one place are
        several items, not one item with a surviving time axis, exactly as
        ``series`` fans a surviving depth axis into one item per level. A
        surviving ``season`` axis (``aggregate={"time": {"groupby": "season",
        ...}}``) is fanned the same way, into one item per season in
        coordinate (chronological) order, by
        :func:`ocean_metrics.plot.profile.fan_season` — the one call site both
        :meth:`ocean_metrics.field.Field.as_item` and
        :meth:`ocean_metrics.comparison.Comparison.as_item` share, so a fanned
        item's own ``season`` also rides as a scalar coordinate, read the same
        way ``time`` is. A ``spread`` coordinate (``aggregate={..., "spread":
        "std"}``) rides alongside the value through the same fan and draws as a
        shaded mean±spread band, in both renderers, when present. Built by
        :meth:`ocean_metrics.field.Field.as_item` (a model column at one point) and
        :meth:`ocean_metrics.comparison.Comparison.as_item` (``over=`` a vertical
        axis, at a station).

        ``XY`` is the property-property plot (T-S, N-P, ...): one item per
        (region, member), carrying ``x`` and ``y`` -- equal-length, finite float arrays,
        already paired -- instead of an ``aligned`` Dataset. The item is
        ``{"label", "region", "mark", "x", "y", "depth", "time", "x_name", "x_units",
        "x_standard_name", "y_name", "y_units", "y_standard_name", "x_role", "y_role",
        "lon", "lat", "region_note", "source"}``. ``mark`` is ``"points"`` (a model
        cloud: every cell, level and time step) or ``"line"`` (a profile, sorted by
        ``depth``); ``region`` is the panel key (``None`` when the plot has no regions,
        giving one panel titled by ``region_note``). ``depth`` (positive-down metres)
        and ``time`` (``datetime64``) are per-point arrays, or ``None``, and feed
        ``color_by``. ``x_role``/``y_role`` are ``"salinity"``, ``"temperature"`` or
        ``None``: ``density=`` is valid only when one axis is each. ``lon``/``lat``
        (±180) place the panel for the density contours. Items come ordered by region,
        then member. Built by :class:`ocean_metrics.xy.XY`; laid out by
        :func:`ocean_metrics.plot.xy.compose`, which both renderers share.

        ``field_map_grid`` is ``field_facet``'s counterpart for several *different*
        variables rather than one variable's own facet axis: a
        :class:`~ocean_metrics.field.FieldSet` whose members are all maps (see
        :meth:`ocean_metrics.field.Field._map_item`/:meth:`ocean_metrics.field.FieldSet
        ._map_items`). Each item is the same single-field dict ``field_facet``'s own
        item is (``field``, ``units``, ``standard_name``, ``depth``, ``label``), but
        with ``facet_dim``/``row_dim`` always ``None`` -- every member has already been
        narrowed to one instant, since a set of several variables has room for one map
        per member, not a grid of grids. Unlike ``field_facet``, each panel gets its
        own colour scale and colorbar (different variables, unrelated ranges) and is
        titled by its own variable rather than a shared facet coordinate; the suptitle
        carries whatever the whole set shares instead (depth/time/region, via
        :func:`ocean_metrics.plot.matplotlib_renderer.grid_suptitle`). A single-item set
        routes through ``field_facet`` itself rather than this family, the same way a
        one-element :class:`~ocean_metrics.field.FieldSet` of lines still draws as one
        clean panel.

        ``locations`` carries no field payload at all: one item per catalog *source*,
        with ``kind`` (``"point"`` or ``"extent"``), a lon/lat midpoint, ``bboxes``
        for the extent kind, and pre-formatted hover strings — built by
        :func:`ocean_metrics.plot.locations.build_items` from catalog metadata alone,
        so drawing the map never opens a dataset. Two further kinds carry a path
        instead of a position: ``"ring"`` (a dashed model-domain outline) and
        ``"line"`` (a solid selection slice — a lone-lon/lat select drawn as a
        meridian or parallel, or a transect's requested waypoint path), each with
        ``paths``: a list of ``(M, 2)`` ``[lon, lat]`` arrays, every longitude
        pre-wrapped to −180..180 and already split
        at the antimeridian where the path crosses it, so a renderer only ever
        draws segments, never decides where to cut one. Built alongside the
        catalog-metadata items by
        :func:`ocean_metrics.plot.map_locations.build_map_items`, which turns a
        :class:`~ocean_metrics.comparison.Comparison` (or ``ComparisonSet``,
        ``Field``, ``FieldSet``) — really, its *request* — into the same item
        shape: the requested point/box/slice/path, plus the source's domain
        outline as context. Style is fixed rather than index-based for these
        two groups (see
        :data:`ocean_metrics.plot.locations.GROUP_STYLES`), so a selection can never
        collide with a catalog featureType's colour, and every ``locations`` map
        agrees on what a model footprint looks like. Selections are crimson,
        except that a selection item carrying a ``legend_label`` (the ``label=``
        its Field/Comparison was given) is a legend entry of its own, and each
        such group, in order of appearance, takes the next colour of
        :data:`ocean_metrics.plot.locations.SELECTION_PALETTE` (see
        :func:`ocean_metrics.plot.locations.legend_groups`) -- so three labelled
        transects and boxes read as three differently-coloured entries, while a
        lone selection, labelled or not, stays crimson. The ``colors`` option
        overrides those colours: a string for every selection group, a list as
        the selection palette (cycling), or a ``{legend label: colour}`` dict pinning
        only the groups it names -- a catalog featureType and ``"domain"`` included.
    options
        Renderer-agnostic styling (title, labels, mark, colour grouping, figsize, ...).
        Renderers ignore options they do not understand rather than failing.

        ``field_facet`` also reads ``options["location_items"]``: ``locations``-family
        items (the same schema as above, built by
        :func:`ocean_metrics.plot.map_locations.location_items`) drawn on top of every
        map panel -- how ``Field.plot(locations=...)`` puts stations and transects over
        a bathymetry map. They are context rather than data: they never widen the view.
        ``options["colors"]`` recolours their legend groups (and is ignored when there
        are no ``location_items``).
    """

    family: str
    items: list[dict[str, Any]] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(
                f"unknown plot family {self.family!r}; expected {FAMILIES}"
            )

    @property
    def single(self) -> dict[str, Any]:
        """The sole item, for families that draw exactly one comparison."""
        if not self.items:
            raise ValueError(f"{self.family!r} needs one comparison, got none")
        return self.items[0]
