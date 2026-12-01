"""Map where catalog datasets are, from their metadata alone.

The catalog probe records each entry's ``geospatial_*`` extent, ``featureType`` and
descriptive metadata, so a map of *where the datasets are* is a pure metadata
operation — nothing is opened, nothing is read. :func:`build_items` turns catalog
entries (all of them, a ``find()`` result, or one catalog) into the flat item dicts
the ``"locations"`` plot family draws — the shared plumbing (styling, antimeridian
splitting, extent framing) both this metadata-only path and
:mod:`ocean_metrics.plot.map_locations`'s request-based one build on.
:func:`~ocean_metrics.plot.map_locations.map_locations` is the public entry point for
both: build items, wrap them in a :class:`~ocean_metrics.plot.spec.PlotSpec`, route
through the renderer registry like every other family.

Non-gridded feature types (a mooring, a profile, a track) become scatter markers at
their bounding box's midpoint; ``grid`` datasets become dashed extent rectangles.
Both renderers colour by featureType off the same constants here, so the static and
interactive maps cannot disagree about what a timeSeries looks like. A selection the
user labelled is the exception: it is a legend entry (and a colour) of its own, off
:func:`legend_groups`.

Longitudes are always normalised to the −180..180 frame, whatever convention each
catalog declared, following the same rules as :func:`ocean_metrics.catalog._bbox_overlaps`
— including splitting an anti-meridian-straddling extent into two rectangles at the
seam, so one code path serves both renderers.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from ocean_metrics import _stacklevel

__all__ = [
    "FEATURE_TYPE_ORDER",
    "GROUP_STYLES",
    "HOVER_FIELDS",
    "SELECTION_PALETTE",
    "TAB10",
    "annotation_anchors",
    "build_items",
    "legend_groups",
    "resolve_location_legend",
    "style_for",
]

#: tab10 in matplotlib's own order. This is the palette both renderers draw the
#: locations map from (and :mod:`ocean_metrics.plot.holoviews_renderer` re-exports as
#: ``_TAB10``), pinned here so a featureType keeps its colour across renderers.
TAB10 = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)

#: Canonical featureTypes in a fixed order (the set from
#: :data:`ocean_metrics.build._FEATURE_TYPES`, plus ``unknown`` for entries that never
#: declared one). The order *is* the style assignment: featureType → colour/marker by
#: index, in both renderers, so a legend entry means the same thing statically and
#: interactively.
FEATURE_TYPE_ORDER = (
    "grid",
    "point",
    "timeSeries",
    "profile",
    "timeSeriesProfile",
    "trajectory",
    "trajectoryProfile",
    "unknown",
)

#: What hovering a marker (or a grid's extent rectangle) shows, in order. Every field
#: is pre-formatted to a string by :func:`build_items`, so the two renderers — and the
#: bokeh tooltip — agree exactly on what a dataset's record reads.
HOVER_FIELDS = (
    "name",
    "catalog",
    "featureType",
    "variables",
    "time_coverage",
    "cadence",
    "resolution",
    "depth",
    "institution",
    "title",
)

#: How many declared variables a tooltip lists before eliding the rest.
_MAX_HOVER_VARIABLES = 6

#: Spans at (or beyond) which the default extent stops padding and snaps to the whole
#: world — a global grid plus a margin is just the globe with dead space around it.
_NEAR_GLOBAL_LON = 300.0
_NEAR_GLOBAL_LAT = 150.0

#: Minimum default-extent span per axis, so one mooring maps to a region rather than
#: a degenerate zero-area frame.
_MIN_SPAN_DEG = 10.0

#: Fixed accent styles for the two groups a selection map adds beyond catalog
#: metadata (see :mod:`ocean_metrics.plot.map_locations`): the requested geometry
#: itself, and the model domain drawn as context behind it. Crimson is not in
#: :data:`TAB10`, so a selection can never collide with a catalog featureType's
#: colour; the domain ring's black-dashed matches the ``domain=`` option every
#: other family already draws, so all this package's maps agree on what a model
#: footprint looks like. ``marker``/``bokeh_marker`` are ``None`` where a group has
#: no marker of its own (the domain ring never scatters points).
GROUP_STYLES: dict[str, dict[str, Any]] = {
    "selection": {
        "color": "crimson",
        "marker": "*",
        "bokeh_marker": "star",
        "linestyle": "-",
        "marker_index": None,
    },
    "domain": {
        "color": "black",
        "marker": None,
        "bokeh_marker": None,
        "linestyle": "--",
        "marker_index": None,
    },
}

#: The colours a map's *selection* groups cycle through, in order of appearance.
#: Crimson first -- the colour of :data:`GROUP_STYLES`' ``"selection"`` entry, so a
#: map with a single selection group (labelled or not) looks exactly as it always
#: has -- then Dark2-ish colours chosen to stay clear of :data:`TAB10`, so a
#: labelled selection can never be mistaken for a catalog featureType's colour
#: either. Past six selection groups the palette wraps; at that point the labels,
#: not the colours, are what tell them apart. See :func:`legend_groups`.
SELECTION_PALETTE = (
    "crimson",
    "#1b9e77",
    "#7570b3",
    "#e6ab02",
    "navy",
    "#a6761d",
)


def _style_index(feature_type: str) -> int:
    """The colour/marker index for a featureType (unknown types style as ``unknown``)."""
    try:
        return FEATURE_TYPE_ORDER.index(feature_type)
    except ValueError:
        return FEATURE_TYPE_ORDER.index("unknown")


def style_for(feature_type: str) -> dict[str, Any]:
    """Colour/marker/linestyle for one ``locations`` group, by its ``featureType``.

    Fixed (see :data:`GROUP_STYLES`) for the ``"selection"``/``"domain"`` groups a
    selection map adds; index-based off :data:`TAB10` and :func:`_style_index` for
    an ordinary catalog featureType, as this module has always coloured them.
    ``marker``/``bokeh_marker`` of ``None`` with a ``marker_index`` set means "look
    the index up in your renderer's own marker table" — the two renderers keep
    separate marker tables (matplotlib's, bokeh's), so the index travels and the
    lookup happens where it is drawn.
    """
    if feature_type in GROUP_STYLES:
        return dict(GROUP_STYLES[feature_type])
    index = _style_index(feature_type)
    return {
        "color": TAB10[index % len(TAB10)],
        "marker": None,
        "bokeh_marker": None,
        "linestyle": "--",
        "marker_index": index,
    }


def legend_groups(
    items: Iterable[dict[str, Any]],
    colors: str | Sequence[str] | Mapping[str, str] | None = None,
) -> list[tuple[str, dict[str, Any], list[dict[str, Any]]]]:
    """Group ``locations`` items into legend entries: ``(label, style, members)``.

    The one grouping rule both renderers draw from, so the static and interactive
    maps cannot disagree about what is in the legend or what colour it is. An item
    joins the group named by its ``legend_label`` when it carries a truthy one (a
    selection the user labelled -- see
    :func:`ocean_metrics.plot.map_locations._selection_item`), else the group named by
    its ``featureType``. So three labelled selections are three entries -- however
    many shapes (a box, a transect line) each is drawn as -- while every unlabelled
    selection still shares the single ``"selection"`` entry it always had.

    Groups come back in draw order: featureTypes in :data:`FEATURE_TYPE_ORDER`
    first, then every selection group (the unlabelled ``"selection"`` one and the
    labelled ones) in first-seen order, then everything else (``domain``) -- so the
    selections read as one block however many domain rings their lanes added. A group's style is :func:`style_for` its ``featureType``,
    except that **selection groups** -- the labelled ones and the unlabelled
    ``"selection"`` group alike -- take their ``color`` from
    :data:`SELECTION_PALETTE`, cycled in order of appearance among the selection
    groups only (marker and linestyle stay :data:`GROUP_STYLES`'s ``"selection"``).
    A lone selection group is therefore still crimson.

    ``colors`` overrides those automatic colours (``color`` only -- marker and
    linestyle never change), in the three shapes the line families' ``colors=`` takes:

    * a string colours **every selection group** alike;
    * a list or tuple **replaces** :data:`SELECTION_PALETTE` for the selection groups,
      in their legend order, cycling when it is shorter than the groups;
    * a ``{legend label: colour}`` dict pins only the groups it names -- any group, a
      catalog featureType (``"timeSeries"``), ``"selection"`` or ``"domain"``
      included -- and every other group keeps its automatic colour. A selection
      group's automatic colour is its palette position among *all* selection groups,
      named or not, so pinning ``"Eq"`` never shifts a neighbour's colour.

    The string and list forms leave catalog featureTypes and ``domain`` alone; use the
    dict to recolour those. A dict key matching no group raises a ``ValueError`` listing
    the legend labels that do exist; an empty list raises one too, and any other type a
    ``TypeError``. ``None`` (default) is every colour above, unchanged.

    Group membership is decided by the first item that opens it, so a label that
    happens to equal a featureType name (``label="grid"``) lands in that
    featureType's group; the styles in the returned list are copies, safe to edit.
    """
    members: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        members.setdefault(
            item.get("legend_label") or item["featureType"], []
        ).append(item)
    keys = [k for k in FEATURE_TYPE_ORDER if k in members]
    rest = [k for k in members if k not in FEATURE_TYPE_ORDER]
    # selections before anything else (the domain ring): every Field in a
    # locations=[...] list adds its own ring, so first-seen order alone would
    # wedge "domain" between one labelled selection and the next
    keys += [k for k in rest if members[k][0]["featureType"] == "selection"]
    keys += [k for k in rest if members[k][0]["featureType"] != "selection"]

    palette, by_label = _resolve_group_colors(colors, keys)

    groups = []
    n_selection = 0
    for key in keys:
        group_items = members[key]
        feature_type = group_items[0]["featureType"]
        style = style_for(feature_type)
        if feature_type == "selection":
            style["color"] = palette[n_selection % len(palette)]
            n_selection += 1
        if key in by_label:
            style["color"] = by_label[key]
        groups.append((key, style, group_items))
    return groups


def resolve_location_legend(legend: Any) -> bool | str:
    """Validate a ``locations`` ``legend=``: ``True``, ``False`` or ``"annotate"``.

    ``True`` is the framed key, ``False`` none, and ``"annotate"`` writes each
    labelled selection's name beside its shape (see :func:`annotation_anchors`) with a
    framed key left only for the groups that have no name to write. ``None`` reads as
    ``False``. Anything else raises a ``ValueError`` naming the allowed values, so a
    typo fails before a figure is built.
    """
    if legend is None:
        return False
    if legend is True or legend is False or legend == "annotate":
        return legend
    raise ValueError(
        f"legend={legend!r} is not recognized for locations; use True (a framed "
        'key), False (none) or "annotate" (write each labeled selection\'s name '
        "beside its shape)."
    )


def _extent_anchor(item: dict[str, Any]) -> tuple[float, float] | None:
    """Top-edge centre ``(lon, lat)`` of an extent's ``bboxes``, seam-aware."""
    boxes = item.get("bboxes") or []
    if not boxes:
        return None
    first_lo = boxes[0][0]
    spans = []
    for lo, _la, hi, _ha in boxes:
        # unwrap pieces west of the first one by a full turn so a seam-split box
        # (170..180 and -180..-170) is one contiguous span again
        shift = 360.0 if lo < first_lo else 0.0
        spans.append((lo + shift, hi + shift))
    mid = 0.5 * (min(s[0] for s in spans) + max(s[1] for s in spans))
    lon = _wrap(mid)
    if lon == -180.0 and mid > 0:
        lon = 180.0
    return lon, float(max(b[3] for b in boxes))


#: How far along a selection line (0 = its first vertex, 1 = its last) its
#: ``legend="annotate"`` label sits: inside the map rather than at an end, where a
#: line reaching the frame pushed its name out of it, and off the middle, where two
#: crossing lines would put their names on top of each other.
LINE_LABEL_AT = 0.75


def _along(paths: list[np.ndarray], fraction: float) -> tuple[float, float]:
    """Return the lon/lat ``fraction`` of the way along ``paths``, pieces in order.

    Length is measured in degrees with longitude scaled by cos(latitude), within each
    piece only: the hop between two seam-split pieces (180 to -180) is no distance.
    """
    segments = []
    for piece in paths:
        xy = np.asarray(piece, dtype=float)
        for a, b in itertools.pairwise(xy):
            dx = (b[0] - a[0]) * np.cos(np.radians(0.5 * (a[1] + b[1])))
            segments.append((a, b, float(np.hypot(dx, b[1] - a[1]))))
    total = sum(s[2] for s in segments)
    if total == 0:
        lon, lat = np.asarray(paths[-1], dtype=float)[-1]
        return float(lon), float(lat)
    goal = fraction * total
    for a, b, length in segments:
        if goal <= length and length > 0:
            lon, lat = a + (b - a) * (goal / length)
            return float(lon), float(lat)
        goal -= length
    lon, lat = segments[-1][1]
    return float(lon), float(lat)


def _anchor_for(item: dict[str, Any]) -> dict[str, Any] | None:
    """Where and how one shape's label sits, or ``None`` for a kind not labelled."""
    kind = item["kind"]
    if kind == "point":
        return {
            "lon": float(item["lon"]),
            "lat": float(item["lat"]),
            "ha": "left",
            "va": "center",
            "dx": 1,
            "dy": 0,
        }
    if kind == "extent":
        at = _extent_anchor(item)
        if at is None:
            return None
        return {
            "lon": at[0],
            "lat": at[1],
            "ha": "center",
            "va": "bottom",
            "dx": 0,
            "dy": 1,
        }
    if kind == "line":
        paths = [p for p in item.get("paths") or [] if len(p)]
        if not paths:
            return None
        lon, lat = _along(paths, LINE_LABEL_AT)
        return {
            "lon": lon,
            "lat": lat,
            "ha": "center",
            "va": "bottom",
            "dx": 0,
            "dy": 1,
        }
    return None


def annotation_anchors(
    items: Iterable[dict[str, Any]],
    colors: str | Sequence[str] | Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list]:
    """``(anchors, unlabelled_groups)`` for ``legend="annotate"``.

    Built on :func:`legend_groups` (``colors`` as there), so a label's text and colour
    always match the shape it names. ``anchors`` holds one dict per **labelled
    selection group** -- ``featureType == "selection"`` with a truthy
    ``legend_label`` -- in legend order, placed on the group's first placeable
    item::

        {"text", "lon", "lat", "ha", "va", "dx", "dy", "color"}

    ``lon``/``lat`` are the item's already ±180-wrapped coordinates and ``dx``/``dy``
    are unit offsets (-1/0/1) each renderer scales into points or pixels, so the gap
    does not change with map scale. Placement: a **point** just east of the marker
    (``left``/``center``); an **extent** centred over its top edge (``center``/
    ``bottom``; a seam-split box takes the true midpoint across ±180); a **line**
    (selection transect or slice) :data:`LINE_LABEL_AT` of the way along its paths,
    centred above that point (``center``/``bottom``). A ring (or any other kind) is
    skipped for the group's next item; a group with nothing placeable stays in the
    key.

    ``unlabelled_groups`` is every other :func:`legend_groups` tuple, unchanged and in
    order: catalog featureTypes, the shared unlabelled ``"selection"`` group, and
    ``"domain"`` -- groups with no useful name to write, which keep a framed legend.
    """
    anchors: list[dict[str, Any]] = []
    rest: list = []
    for label, style, members in legend_groups(items, colors):
        placed = None
        if members[0]["featureType"] == "selection" and members[0].get("legend_label"):
            for item in members:
                placed = _anchor_for(item)
                if placed is not None:
                    break
        if placed is None:
            rest.append((label, style, members))
        else:
            anchors.append({"text": label, **placed, "color": style["color"]})
    return anchors, rest


def _resolve_group_colors(
    colors: Any, labels: list[str]
) -> tuple[Sequence[str], Mapping[str, str]]:
    """``colors=`` as ``(selection palette, {label: colour})`` for ``legend_groups``.

    A string is a one-colour palette, a list or tuple *is* the palette, and a dict
    leaves the palette alone and pins labels. ``labels`` are the legend entries that
    exist, which a dict's keys are checked against.
    """
    if colors is None:
        return SELECTION_PALETTE, {}
    if isinstance(colors, str):
        return (colors,), {}
    if isinstance(colors, Mapping):
        unknown = [k for k in colors if k not in labels]
        if unknown:
            available = ", ".join(repr(lab) for lab in labels)
            raise ValueError(
                f"colors={{...}} names {', '.join(repr(u) for u in unknown)}, which "
                f"is not a legend entry of this map -- available entries: {available}"
            )
        return SELECTION_PALETTE, colors
    if isinstance(colors, (list, tuple)):
        if not colors:
            raise ValueError(
                "colors is empty -- give at least one color, or None for the default "
                "palette."
            )
        return tuple(colors), {}
    raise TypeError(
        "colors must be a color string, a list of colors or a "
        f"{{legend label: color}} dict, not {type(colors).__name__}"
    )


def _wrap(lon: float) -> float:
    """One longitude brought into the −180..180 frame."""
    return ((lon + 180.0) % 360.0) - 180.0


def _split_bbox(
    lo: float, la: float, hi: float, ha: float
) -> list[tuple[float, float, float, float]]:
    """Split a declared ``(lon_min, lat_min, lon_max, lat_max)`` box at the seam.

    ``hi > 180`` means the box was declared in 0-360 (ROMS' native convention) and
    is wrapped into ±180; if that wrapping leaves ``lo > hi`` the box's true span
    crosses the antimeridian the long way — exactly what a "declared 0-360" pair
    whose bounds read backwards in ±180 means — and it is drawn as two rectangles
    meeting at the seam rather than one box that reads backwards. Shared by
    :func:`_normalized_geometry` (a catalog entry's declared extent) and
    :mod:`ocean_metrics.plot.map_locations` (a region select, a lone-lon/lat slice's
    degenerate box, or a domain bbox fallback) so a straddling box splits the same
    way wherever it comes from.
    """
    if hi > 180.0:
        lo, hi = _wrap(lo), _wrap(hi)
    if lo > hi:
        return [(lo, la, 180.0, ha), (-180.0, la, hi, ha)]
    return [(lo, la, hi, ha)]


def _seam_split(lons: Any, lats: Any) -> list[np.ndarray]:
    """Cut a (possibly unwrapped) polyline into pieces that each stay within ±180.

    Wraps every vertex into the −180..180 frame, then cuts wherever two
    consecutive *wrapped* vertices imply a jump greater than 180° — the sign a
    seam crossing happened between them, not a bend in the path — interpolating
    the crossing latitude at the exact ±180 boundary so each resulting piece
    touches the seam instead of stopping short of it. A path that never crosses
    the seam comes back as the one piece it already was.

    For the closed rings :func:`ocean_metrics.comparison._outline_of` traces (a
    real, possibly rotated grid perimeter), this is the only correct way to split
    one apart: its vertices do not walk a simple box, so the bounds-only test
    :func:`_split_bbox` uses would cut the wrong pieces apart. Use that instead
    for anything box-shaped (a region select, a domain bbox, a slice line's own
    degenerate box) — it is only ambiguous here, where the true "long way" span
    isn't declared anywhere, that walking the trace edge by edge is the only way
    to tell where the path actually crosses.
    """
    lon_vals = [float(v) for v in lons]
    lat_vals = [float(v) for v in lats]
    wrapped = [_wrap(v) for v in lon_vals]
    piece_lons: list[float] = [wrapped[0]]
    piece_lats: list[float] = [lat_vals[0]]
    pieces: list[tuple[list[float], list[float]]] = [(piece_lons, piece_lats)]
    for i in range(1, len(wrapped)):
        prev_lon, prev_lat = wrapped[i - 1], lat_vals[i - 1]
        lon, lat = wrapped[i], lat_vals[i]
        delta = lon - prev_lon
        if abs(delta) > 180.0:
            seam_prev, seam_curr = (180.0, -180.0) if delta < 0 else (-180.0, 180.0)
            span = (180.0 - abs(prev_lon)) + (180.0 - abs(lon))
            frac = (180.0 - abs(prev_lon)) / span if span else 0.5
            cross_lat = prev_lat + frac * (lat - prev_lat)
            pieces[-1][0].append(seam_prev)
            pieces[-1][1].append(cross_lat)
            piece_lons, piece_lats = [seam_curr], [cross_lat]
            pieces.append((piece_lons, piece_lats))
        piece_lons.append(lon)
        piece_lats.append(lat)
    return [
        np.column_stack([np.asarray(lo), np.asarray(la)]) for lo, la in pieces
    ]


def _normalized_geometry(meta: dict[str, Any]) -> dict[str, Any] | None:
    """Midpoint and −180..180 bounding box(es) from an entry's declared extent.

    ``None`` when any of the four ``geospatial_*`` bounds is missing — the caller
    skips (and reports) those. Follows :func:`ocean_metrics.catalog._bbox_overlaps`
    rule for rule: a globe-spanning extent is short-circuited *before* wrapping
    (wrapping −180..180 sends both bounds to −180, collapsing the world to a
    point), bounds past 180 mean the entry declared 0–360 and are wrapped, and a
    wrapped extent whose low sits above its high straddles the anti-meridian — here
    that splits into two rectangles at the seam rather than refusing to guess,
    since a map can honestly draw both halves.
    """
    keys = (
        "geospatial_lon_min",
        "geospatial_lat_min",
        "geospatial_lon_max",
        "geospatial_lat_max",
    )
    lo, la, hi, ha = (meta.get(k) for k in keys)
    if None in (lo, la, hi, ha):
        return None
    lo, la, hi, ha = float(lo), float(la), float(hi), float(ha)
    mid_lat = (la + ha) / 2.0
    if hi - lo >= 359.0:
        return {"midpoint": (0.0, mid_lat), "bboxes": [(-180.0, la, 180.0, ha)]}
    # circular midpoint from the *raw* bounds: the naive (lo+hi)/2 of a wrapped
    # Pacific extent lands in the Atlantic
    mid_lon = _wrap(lo + ((hi - lo) % 360.0) / 2.0)
    bboxes = _split_bbox(lo, la, hi, ha)
    return {"midpoint": (mid_lon, mid_lat), "bboxes": bboxes}


def _format_variables(variables) -> str:
    """The declared variables as one hover line, elided past a handful."""
    names = [str(v) for v in (variables or [])]
    if not names:
        return ""
    if len(names) > _MAX_HOVER_VARIABLES:
        shown = ", ".join(names[:_MAX_HOVER_VARIABLES])
        return f"{shown}, … (+{len(names) - _MAX_HOVER_VARIABLES})"
    return ", ".join(names)


def _format_time_coverage(meta: dict[str, Any]) -> str:
    """Time coverage as one line; a climatology names its period instead.

    A climatology deliberately declares no ``time_coverage_*`` (it is a calendar
    slot, not a date range — see :func:`ocean_metrics.catalog.find`), so it reads
    ``"climatology: month01"`` rather than an empty field.
    """
    if meta.get("climatology"):
        period = meta.get("climatology_period")
        return f"climatology: {period}" if period else "climatology"
    start, end = meta.get("time_coverage_start"), meta.get("time_coverage_end")
    if not start or not end:
        return ""
    return f"{str(start)[:10]} → {str(end)[:10]}"


#: seconds → spoken cadence, matched within the same ±25% ``find(cadence=...)``
#: uses (:data:`ocean_metrics.catalog._CADENCE_ALIASES`), because a monthly product
#: steps 28–31 days and no exact number of seconds describes it.
_CADENCE_LABELS = (
    ("hourly", 3600.0),
    ("6-hourly", 21600.0),
    ("daily", 86400.0),
    ("weekly", 604800.0),
    ("monthly", 30.4375 * 86400.0),
    ("annual", 365.25 * 86400.0),
)


def _format_cadence(seconds) -> str:
    """A time step in seconds as the word a person would use for it."""
    if not seconds:
        return ""
    s = float(seconds)
    for label, ref in _CADENCE_LABELS:
        if 0.75 * ref <= s <= 1.25 * ref:
            return label
    if s < 60.0:
        return f"{s:g} s"
    if s < 3600.0:
        return f"{s / 60.0:g} min"
    if s < 86400.0:
        return f"{s / 3600.0:g} h"
    return f"{s / 86400.0:g} d"


def _format_resolution(meta: dict[str, Any]) -> str:
    """Grid spacing as one hover line (gridded entries only declare it)."""
    deg, km = meta.get("grid_resolution_deg"), meta.get("grid_resolution_km")
    if deg is not None and km is not None:
        text = f"{float(deg):g}° (~{float(km):g} km)"
    elif km is not None:
        text = f"~{float(km):g} km"
    elif deg is not None:
        text = f"{float(deg):g}°"
    else:
        return ""
    if meta.get("grid_regular") is False:
        text += " (irregular)"
    return text


def _format_depth(meta: dict[str, Any]) -> str:
    """Vertical extent (and level count) as one hover line."""
    vmin, vmax = meta.get("geospatial_vertical_min"), meta.get(
        "geospatial_vertical_max"
    )
    levels = meta.get("vertical_levels")
    if vmin is not None and vmax is not None:
        text = f"{float(vmin):g}–{float(vmax):g} m"
        if levels:
            text += f" ({int(levels)} levels)"
        return text
    if levels:
        return f"{int(levels)} levels"
    return ""


def _default_extent(
    items: list[dict[str, Any]],
) -> tuple[float, float, float, float]:
    """``(lon_min, lat_min, lon_max, lat_max)`` framing every item, with margin.

    The union of all point positions, extent corners and ring/line path vertices,
    padded by 5% of the span (at least 2°) per side, held to a minimum span so a
    lone mooring maps to a region rather than a point, and snapped to the whole
    world once the union is effectively global anyway.

    An item marked ``frame: False`` (see
    :func:`ocean_metrics.plot.map_locations.footprint_item`: a globe-spanning
    catalog footprint drawn only because a lane's select pinned nothing) is
    skipped here, unless every item is one -- a lone global footprint still
    maps the globe, but it never drags a regional selection's own frame out to
    the whole world just for sharing the figure.
    """
    framed = [item for item in items if item.get("frame", True)]
    items = framed or items
    lons: list[float] = []
    lats: list[float] = []
    for item in items:
        if item["kind"] == "extent":
            for lo, la, hi, ha in item["bboxes"]:
                lons += [lo, hi]
                lats += [la, ha]
        elif item["kind"] in ("line", "ring"):
            for seg in item["paths"]:
                lons += [float(seg[:, 0].min()), float(seg[:, 0].max())]
                lats += [float(seg[:, 1].min()), float(seg[:, 1].max())]
        else:
            lons.append(item["lon"])
            lats.append(item["lat"])
    lon0, lon1 = min(lons), max(lons)
    lat0, lat1 = min(lats), max(lats)
    if lon1 - lon0 >= _NEAR_GLOBAL_LON or lat1 - lat0 >= _NEAR_GLOBAL_LAT:
        return (-180.0, -90.0, 180.0, 90.0)

    pad_lon = max(0.05 * (lon1 - lon0), 2.0)
    pad_lat = max(0.05 * (lat1 - lat0), 2.0)
    lon0, lon1 = lon0 - pad_lon, lon1 + pad_lon
    lat0, lat1 = lat0 - pad_lat, lat1 + pad_lat

    def widened(a: float, b: float) -> tuple[float, float]:
        if b - a < _MIN_SPAN_DEG:
            mid = (a + b) / 2.0
            return mid - _MIN_SPAN_DEG / 2.0, mid + _MIN_SPAN_DEG / 2.0
        return a, b

    lon0, lon1 = widened(lon0, lon1)
    lat0, lat1 = widened(lat0, lat1)
    return (
        max(lon0, -180.0),
        max(lat0, -90.0),
        min(lon1, 180.0),
        min(lat1, 90.0),
    )


def build_items(
    names: str | Iterable[str] | None = None,
    *,
    catalog: str | None = None,
) -> tuple[list[dict[str, Any]], tuple[float, float, float, float]]:
    """Build the ``"locations"`` family's items from catalog metadata.

    ``names=None`` maps everything discoverable; a list of names (what
    :func:`ocean_metrics.catalog.find` returns) maps just those, each resolved so
    qualified ``"catalog:source"`` spellings work; ``catalog=`` narrows either to
    matching catalogs (same substring/glob matching ``find(catalog=...)`` uses).

    Returns ``(items, default_extent)``. Entries with no declared geospatial extent
    cannot be placed and are skipped with one warning naming them — probe the
    catalog to fill extents in. Raises :class:`ValueError` when nothing mappable
    remains, rather than drawing an empty map.
    """
    from ocean_metrics.build import _GRIDDED_FEATURE_TYPES
    from ocean_metrics.catalog import _matches_name, _resolve_in, discover

    index = discover()
    if names is None:
        refs = list(index.values())
    else:
        if isinstance(names, str):
            names = [names]
        refs = [_resolve_in(index, str(n)) for n in names]
    if catalog:
        refs = [ref for ref in refs if _matches_name(ref.catalog, catalog)]

    items: list[dict[str, Any]] = []
    skipped: list[str] = []
    for ref in refs:
        meta = ref.metadata or {}
        geometry = _normalized_geometry(meta)
        if geometry is None:
            skipped.append(ref.name)
            continue
        feature_type = str(meta.get("featureType") or "unknown")
        kind = "extent" if feature_type in _GRIDDED_FEATURE_TYPES else "point"
        item: dict[str, Any] = {
            "kind": kind,
            "lon": geometry["midpoint"][0],
            "lat": geometry["midpoint"][1],
            "name": ref.name,
            "catalog": ref.catalog,
            "featureType": feature_type,
            "variables": _format_variables(meta.get("variables")),
            "time_coverage": _format_time_coverage(meta),
            "cadence": _format_cadence(meta.get("time_resolution_s")),
            "resolution": _format_resolution(meta),
            "depth": _format_depth(meta),
            "institution": str(meta.get("institution") or ""),
            "title": str(meta.get("title") or ""),
        }
        if kind == "extent":
            item["bboxes"] = geometry["bboxes"]
        items.append(item)

    if skipped:
        warnings.warn(
            f"skipping {len(skipped)} source(s) with no declared geospatial "
            f"extent: {', '.join(sorted(skipped))} — probe the catalog to fill "
            "extents in.",
            stacklevel=_stacklevel.find(),
        )
    if not items:
        raise ValueError("no datasets with a geospatial extent to map")
    return items, _default_extent(items)
