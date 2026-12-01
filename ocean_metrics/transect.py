"""Vertical slices (transects/sections) through model output.

A :func:`~ocean_metrics.field.field` normally reduces to a map or, once both horizontal
axes are pinned to one place, a line through time (:attr:`~ocean_metrics.field.Field.is_series`).
This module adds a third shape: a cut through *space* rather than time, read off
``select={"transect": ...}`` and left standing as one new dimension
(:data:`ocean_metrics.align.ALONG_DIM`) alongside whatever vertical axis the request
leaves — a (depth × distance) section, the model-output counterpart of a ship's CTD
transect.

Two pathways. **Grid-aligned** (``{"<dim>": <index>}``) is a plain ``isel`` along a
named grid dimension (e.g. ``xi_rho``) — free, no interpolation, exact
(:func:`grid_slice`). **Arbitrary-path** is everything else — a list of lon/lat
``waypoints``, a fixed ``lon``/``lat`` line, or a resolved ``points`` list sampled
exactly as given — read off the model's curvilinear grid by nearest-neighbour
(default) or bilinear interpolation (:func:`sample_along`), after densifying
waypoints/lines to roughly the model's own resolution
(:func:`densify_waypoints`). Both pathways produce the same output shape (see
:func:`_attach_along_coord`), so everything downstream — :func:`
ocean_metrics.align.path_of`, the ``section`` plot family — reads either one
identically.

A **boundary strip** (``{"boundary": ["west", "south"]}``) joins the outermost
rows/columns of the named grid sides into one section running on around the
corners (:func:`boundary_strip`).

A grid-aligned transect can also be **windowed** rather than taking the whole
line: ``{"<dim>": <index>, "center": <index>, "half_width": <cells>}`` keeps only
``half_width`` cells on either side of ``center`` along the surviving axis, or
``{"<dim>": {"lon": ..., "lat": ...}, "half_width": <cells>}`` resolves both the
fixed index and the window's center from one nearest-cell lookup, at apply time
(see :func:`grid_slice`). ``select={"transect": {"cross": ...}}`` is sugar for the
common case of *two* such windows sharing one center, one along each grid
direction — see :func:`ocean_metrics.field.field`'s ``Cross`` handling, which is
where it is actually expanded (this module's :func:`apply_transect` only ever
produces one section, so a cross is validated here, in :func:`as_transect`, but
never reaches :func:`apply_transect` itself).

Applied *before* variable resolution and the vertical ladder in
:func:`ocean_metrics.comparison._prepare`, on the whole source ``Dataset`` rather than
one resolved variable: a ROMS vertical transform (:func:`ocean_metrics.roms.to_depth`)
needs ``h``/``mask_rho``/``Cs_r`` sampled exactly the way the tracer field was, and
slicing/sampling the Dataset once, up front, keeps every one of those consistent for
free — the alternative (sampling the variable alone and re-attaching the grid
separately) would have to redo that consistency by hand for every vertical
operation.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import xarray as xr

__all__ = [
    "apply_transect",
    "as_transect",
    "boundary_strip",
    "boundary_walk",
    "check_boundary_sides",
    "densify_waypoints",
    "grid_slice",
    "sample_along",
]

#: Keys :func:`as_transect` reads as an arbitrary-path request rather than a raw grid
#: dimension name. ROMS ships no coordinate variables for ``eta_rho``/``xi_rho``, so
#: those names can never collide with these -- a transect spec is unambiguous by key
#: alone, with no need to inspect the source to tell "a dimension" from "a longitude".
_ARBITRARY_PATH_KEYS = frozenset({"waypoints", "lon", "lat", "points"})
_OPTION_KEYS = frozenset({"spacing_km", "method"})
_METHODS = frozenset({"nearest", "bilinear"})

#: The one key naming the reference-derived-path form -- see
#: :func:`_as_from_reference_transect`. Kept apart from :data:`_ARBITRARY_PATH_KEYS`
#: since it names no path itself; the path comes from the reference's own casts,
#: resolved once :func:`ocean_metrics.comparison.Comparison.align` has read them.
_FROM_REFERENCE_KEYS = frozenset({"from"})

#: Sibling keys that turn a grid-aligned transect from "the whole line" into "a
#: window of it" -- see :func:`_as_grid_transect`. Named separately from the one
#: key that names the fixed dimension itself, since that key's own name is not
#: known in advance.
_GRID_WINDOW_KEYS = frozenset({"center", "half_width"})

#: The default half-width (grid cells on either side of the center), when a
#: windowed or ``cross`` transect does not say otherwise -- generous enough to
#: show real vertical structure either side of a point on a typical ROMS grid
#: without reading most of the domain.
_DEFAULT_HALF_WIDTH = 15

#: ``select={"transect": {"boundary": [...]}}``: each open boundary of a ROMS grid as
#: ``(fixed dimension, index)`` -- the outermost row/column, ``-1`` the far end -- with
#: the axis it runs *along* (the other horizontal dimension). Two sides share a corner
#: when their fixed dimensions differ (west/east are ``xi`` lines, south/north ``eta``).
_BOUNDARY_SIDES = {
    "west": ("xi_rho", 0),
    "east": ("xi_rho", -1),
    "south": ("eta_rho", 0),
    "north": ("eta_rho", -1),
}


def as_transect(spec: Any) -> dict[str, Any]:
    """Validate and normalize a ``select={"transect": ...}`` value.

    Returns an internal, normalized form. Grid-aligned: ``{"kind": "grid", "dim":
    <name>, "index": <int>}``. Arbitrary-path (see :func:`_as_path_transect`):
    ``{"kind": "waypoints"|"points"|"lon_line"|"lat_line", ...}``, each carrying
    plain Python floats/lists/strs -- normalized here for deterministic internal
    equality and error text, not for the cache key (that hashes the caller's raw
    ``select`` in :func:`ocean_metrics.cache.key_for_prepared`, before this ever
    runs; a tuple and a list of the same waypoints already serialize identically
    through ``json.dumps``, and a numpy-scalar spelling merely earns its own cache
    entry rather than colliding with or corrupting another one). Reference-derived
    (see :func:`_as_from_reference_transect`): ``{"kind": "from_reference",
    "method": ...}`` -- no points of its own; the path comes from whichever
    ordered collection of casts is standing in as the reference lane.
    Boundary strip (see :func:`_as_boundary_transect`): ``{"kind": "boundary",
    "sides": [...]}``.
    """
    if not isinstance(spec, dict) or not spec:
        raise ValueError(
            f"select={{'transect': {spec!r}}} is not a valid transect request -- "
            "name a grid dimension and its index (select={'transect': {'xi_rho': "
            "30}}), a list of lon/lat waypoints, or a fixed lon/lat line."
        )
    if "cross" in spec:
        return _as_cross_transect(spec)
    if "boundary" in spec:
        return _as_boundary_transect(spec)
    if _FROM_REFERENCE_KEYS & set(spec):
        return _as_from_reference_transect(spec)
    if _ARBITRARY_PATH_KEYS & set(spec):
        return _as_path_transect(spec)
    if _OPTION_KEYS & set(spec):
        raise ValueError(
            f"select={{'transect': {spec!r}}}: 'spacing_km'/'method' only apply "
            "to an arbitrary-path transect (waypoints, points, or a lon/lat "
            "line) -- a grid-aligned slice is exact, with nothing to space out "
            "or interpolate."
        )
    return _as_grid_transect(spec)


def _as_boundary_transect(spec: dict[str, Any]) -> dict[str, Any]:
    """Parse the boundary-strip branch of :func:`as_transect`: ``{"boundary": [...]}``.

    ``sides`` is one of ``"west"``/``"east"``/``"south"``/``"north"`` or a list of
    them, in the order the strip is walked: each consecutive pair must share a grid
    corner (a west side then a south one, never west then east), and the strip turns
    the corner where they meet (:func:`boundary_strip`). Nothing else is accepted
    beside it -- the sides are exact grid rows/columns, with nothing to interpolate.
    """
    extra = set(spec) - {"boundary"}
    if extra:
        raise ValueError(
            f"select={{'transect': {spec!r}}}: {sorted(extra)} do not apply to a "
            "boundary strip -- it is the exact outermost row/column of each named "
            "side, with nothing to window, space out or interpolate."
        )
    sides = check_boundary_sides(spec["boundary"], f"select={{'transect': {spec!r}}}")
    return {"kind": "boundary", "sides": sides}


def check_boundary_sides(value: Any, label: str) -> list[str]:
    """Return ``value`` (a side or a list of sides) as a validated list, in walk order.

    Every name must be a boundary side, none may repeat, and each consecutive pair must
    share a grid corner -- the rules a boundary strip is walked by, said once for the
    ``select={"transect": {"boundary": ...}}`` request on model output
    (:func:`_as_boundary_transect`) and a forcing entry's ``strip:`` key
    (:func:`ocean_metrics.build.add_boundary_sources`). ``label`` is how an error names
    the request (``"strip=['west', 'east']"``).
    """
    sides = [value] if isinstance(value, str) else value
    if (
        not isinstance(sides, list | tuple)
        or not sides
        or not all(isinstance(side, str) for side in sides)
    ):
        raise ValueError(
            f"{label}: a boundary strip is a side or a list of sides, from "
            f"{sorted(_BOUNDARY_SIDES)} -- e.g. ['west', 'south']."
        )
    unknown = [side for side in sides if side not in _BOUNDARY_SIDES]
    if unknown:
        raise ValueError(
            f"{label}: {unknown} are not boundary sides -- choose from "
            f"{sorted(_BOUNDARY_SIDES)}."
        )
    if len(set(sides)) != len(sides):
        raise ValueError(
            f"{label}: a side is named twice -- a strip walks each boundary once."
        )
    for first, second in pairwise(sides):
        if _BOUNDARY_SIDES[first][0] == _BOUNDARY_SIDES[second][0]:
            raise ValueError(
                f"{label}: {first!r} and {second!r} are opposite sides of the grid "
                "and share no corner, so a strip cannot turn from one into the other "
                "-- name them in an order where each meets the next (e.g. "
                "['west', 'south', 'east'])."
            )
    return list(sides)


def boundary_walk(sides: list[str]) -> list[bool]:
    """Return, for each side of a strip, whether it is walked in increasing index.

    A side starts at the corner it shares with the previous one and ends at the corner
    it shares with the next: after a side whose fixed row/column is the first (index
    0) the next side runs ascending, after the far one (-1) descending. The first
    side's direction is set by the corner it shares with the second, a lone side runs
    in increasing index. The one walking rule, shared by :func:`boundary_strip` (on
    model output) and :func:`ocean_metrics.build.join_boundary_sides` (on forcing
    entries), so a strip reads the same either way. ``sides`` must already be valid
    (:func:`check_boundary_sides`).
    """
    ascending = []
    for i, _ in enumerate(sides):
        if i > 0:
            # start where the previous side's fixed row/column crosses this one
            ascending.append(_BOUNDARY_SIDES[sides[i - 1]][1] == 0)
        elif len(sides) > 1:
            # end where the next side's fixed row/column crosses this one
            ascending.append(_BOUNDARY_SIDES[sides[1]][1] != 0)
        else:
            ascending.append(True)
    return ascending


def _as_half_width(half_width: Any) -> int:
    """Return ``half_width`` as a positive int (cells), or :data:`_DEFAULT_HALF_WIDTH`.

    Shared by :func:`_as_grid_transect` (a windowed single-direction transect)
    and :func:`_as_cross_transect` (which, per direction, means the same thing).
    """
    if half_width is None:
        return _DEFAULT_HALF_WIDTH
    if isinstance(half_width, bool) or not isinstance(half_width, int | np.integer):
        raise ValueError(
            f"select={{'transect': ...}}: half_width must be a positive int "
            f"(a count of grid cells on either side of the center), got "
            f"{half_width!r}."
        )
    half_width = int(half_width)
    if half_width < 1:
        raise ValueError(
            f"select={{'transect': ...}}: half_width must be a positive int "
            f"(a count of grid cells on either side of the center), got "
            f"{half_width!r}."
        )
    return half_width


def _as_point(value: Any, *, context: str) -> dict[str, float]:
    """Return ``value`` as ``{"lon": float, "lat": float}``, or raise."""
    if (
        not isinstance(value, dict)
        or set(value) != {"lon", "lat"}
        or any(
            isinstance(value[k], bool) or not isinstance(value[k], int | float)
            for k in ("lon", "lat")
        )
    ):
        raise ValueError(
            f"{context}: a point must be exactly {{'lon': <float>, 'lat': "
            f"<float>}}, got {value!r}."
        )
    return {"lon": float(value["lon"]), "lat": float(value["lat"])}


def _as_grid_transect(spec: dict[str, Any]) -> dict[str, Any]:
    """The grid-aligned branch of :func:`as_transect`: exact, or windowed.

    Names exactly one grid dimension, plus optionally :data:`_GRID_WINDOW_KEYS`.
    Its value is either a plain int index (today's exact, whole-line slice,
    unchanged), an int index alongside a sibling ``center``/``half_width`` pair
    (the fixed dimension is exact, but the *surviving* axis is windowed to
    ``half_width`` cells either side of ``center`` -- see :func:`grid_slice`), or
    a ``{"lon": ..., "lat": ...}`` point alongside an optional ``half_width``
    (both the fixed index and the window's center are then resolved together, at
    apply time, from one nearest-cell lookup -- there is no ``center`` to give
    here, since the point already names it).
    """
    keys = set(spec) - _GRID_WINDOW_KEYS
    if len(keys) != 1:
        raise ValueError(
            f"select={{'transect': {spec!r}}}: a grid-aligned transect names "
            "exactly one grid dimension and its index (or a {'lon': ..., 'lat': "
            "...} point to center a window on it), e.g. {'xi_rho': 30} or "
            "{'xi_rho': {'lon': -94.0, 'lat': 26.0}}."
        )
    dim = next(iter(keys))
    value = spec[dim]
    half_width = spec.get("half_width")
    center = spec.get("center")

    if isinstance(value, dict):
        if center is not None:
            raise ValueError(
                f"select={{'transect': {spec!r}}}: 'center' does not apply "
                f"alongside a {{'lon': ..., 'lat': ...}} point for {dim!r} -- "
                "the point itself resolves both the fixed index and the "
                "window's center."
            )
        point = _as_point(value, context=f"select={{'transect': {{{dim!r}: ...}}}}")
        return {
            "kind": "grid",
            "dim": str(dim),
            "point": point,
            "half_width": _as_half_width(half_width),
        }

    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(
            f"select={{'transect': {{{dim!r}: {value!r}}}}}: the grid index must "
            "be an int (e.g. 30) naming a position along the dimension, or a "
            "{'lon': ..., 'lat': ...} point to center a window on it -- this is "
            "the grid-aligned pathway. A bare coordinate value (a longitude, a "
            "latitude) belongs to the arbitrary-path pathway: select={'transect': "
            "{'lon': ...}} or {'waypoints': [...]}."
        )
    index = int(value)
    if center is None and half_width is None:
        return {"kind": "grid", "dim": str(dim), "index": index}
    if center is None or half_width is None:
        raise ValueError(
            f"select={{'transect': {spec!r}}}: a windowed grid transect needs "
            "both 'center' (the index to window the surviving axis around) and "
            "'half_width' (how many cells on either side) together -- give "
            "both, or neither for the whole line."
        )
    if isinstance(center, bool) or not isinstance(center, int | np.integer):
        raise ValueError(
            f"select={{'transect': {spec!r}}}: 'center' must be an int grid "
            f"index, got {center!r}."
        )
    return {
        "kind": "grid",
        "dim": str(dim),
        "index": index,
        "along_center": int(center),
        "half_width": _as_half_width(half_width),
    }


def _as_cross_transect(spec: dict[str, Any]) -> dict[str, Any]:
    """The ``cross`` branch of :func:`as_transect`: two windows through one point.

    Sugar for the common request "both crossing transects through this point" --
    one held along each grid direction, sharing one ``half_width``. Validated
    here so a malformed request fails immediately, at ``select=`` time, but
    *expanded* into two ordinary windowed-grid specs by
    :func:`ocean_metrics.field.field` instead of here: :func:`apply_transect`
    turns one ``Dataset`` into one sliced ``Dataset``, and a cross needs two
    (see the module docstring) -- one section per direction, drawn together by
    the new :class:`~ocean_metrics.field.Cross`.

    ``point`` is either ``{"lon": ..., "lat": ...}`` (resolved per-direction, at
    apply time, against whichever dimensions the source's own 2-D lon/lat
    coordinate rides on -- ``eta_rho``/``xi_rho`` for ROMS, or the pair named by
    an optional ``"dims"`` key for a differently-named curvilinear grid) or two
    explicit grid indices, e.g. ``{"eta_rho": 40, "xi_rho": 30}`` (name-agnostic
    -- any two of the source's own dimensions).
    """
    extra = set(spec) - {"cross", "half_width", "dims"}
    if extra:
        raise ValueError(
            f"select={{'transect': {spec!r}}}: {sorted(extra)} do not apply "
            "alongside 'cross' -- only 'half_width' (cells on either side) and, "
            "for a {'lon':,'lat':} point, 'dims' (the two grid dimensions to "
            "cross, if not 'eta_rho'/'xi_rho') are accepted."
        )
    point = spec["cross"]
    half_width = _as_half_width(spec.get("half_width"))
    dims = spec.get("dims")

    if not isinstance(point, dict):
        raise ValueError(
            f"select={{'transect': {{'cross': {point!r}}}}}: name the crossing "
            "point as {'lon': <float>, 'lat': <float>} or as two grid indices, "
            "e.g. {'eta_rho': 40, 'xi_rho': 30}."
        )
    if set(point) == {"lon", "lat"}:
        normalized: dict[str, Any] = _as_point(
            point, context="select={'transect': {'cross': ...}}"
        )
        if dims is not None:
            if (
                not isinstance(dims, list | tuple)
                or len(dims) != 2
                or len({str(d) for d in dims}) != 2
                or any(not isinstance(d, str) for d in dims)
            ):
                raise ValueError(
                    f"select={{'transect': {{'cross': ..., 'dims': {dims!r}}}}}: "
                    "'dims' must name exactly two distinct grid dimensions, e.g. "
                    "['eta_rho', 'xi_rho']."
                )
            normalized = {**normalized, "dims": (str(dims[0]), str(dims[1]))}
        return {"kind": "cross", "point": normalized, "half_width": half_width}

    if dims is not None:
        raise ValueError(
            f"select={{'transect': {spec!r}}}: 'dims' only applies alongside a "
            "{'lon':,'lat':} point -- naming grid indices directly already "
            "names the two dimensions."
        )
    if len(point) == 2 and all(
        not isinstance(v, bool) and isinstance(v, int | np.integer)
        for v in point.values()
    ):
        return {
            "kind": "cross",
            "point": {str(k): int(v) for k, v in point.items()},
            "half_width": half_width,
        }
    raise ValueError(
        f"select={{'transect': {{'cross': {point!r}}}}}: name the crossing "
        "point as {'lon': <float>, 'lat': <float>} or as two grid indices "
        "(e.g. {'eta_rho': 40, 'xi_rho': 30})."
    )


def _normalize_method(method: Any) -> str:
    """Return ``method`` as ``"nearest"`` or ``"bilinear"``, or raise.

    Shared by :func:`_normalize_options` (the arbitrary-path forms) and
    :func:`_as_from_reference_transect`, which has no ``spacing_km`` to normalize
    alongside it but the same ``method`` question -- how the *model* is sampled
    at the casts' positions. ``"linear"`` is accepted as a synonym for
    ``"bilinear"`` (they are one branch downstream). A conservative method is
    refused with the same reasoning :func:`~ocean_metrics.align.sample_at` refuses
    one for a single point: a path has no area to conservatively regrid onto
    either.
    """
    if not isinstance(method, str):
        raise ValueError(
            f"select={{'transect': ...}}: method must be 'nearest' or "
            f"'bilinear', got {method!r}."
        )
    normalized = method.strip().lower()
    if normalized == "linear":
        normalized = "bilinear"
    if normalized not in _METHODS:
        raise ValueError(
            f"select={{'transect': ...}}: method={method!r} -- a transect "
            "samples the grid at a set of points, which has no *area* to "
            "conservatively regrid onto (the same reason "
            "ocean_metrics.align.sample_at refuses one for a single point); use "
            "'nearest' or 'bilinear'."
        )
    return normalized


def _normalize_options(spec: dict[str, Any]) -> tuple[float | None, str]:
    """Return ``(spacing_km, method)`` from a transect spec's option keys.

    ``spacing_km=None`` means "use the source's own cell size" (resolved at apply
    time, once the source is known -- see :func:`apply_transect`). ``method``
    defaults to ``"nearest"``, matching :func:`ocean_metrics.align.sample_at`'s own
    default; see :func:`_normalize_method` for its own validation.
    """
    spacing_km = spec.get("spacing_km")
    if spacing_km is not None:
        if isinstance(spacing_km, bool) or not isinstance(spacing_km, int | float):
            raise ValueError(
                f"select={{'transect': ...}}: spacing_km must be a positive "
                f"number of kilometres, got {spacing_km!r}."
            )
        spacing_km = float(spacing_km)
        if not (np.isfinite(spacing_km) and spacing_km > 0):
            raise ValueError(
                f"select={{'transect': ...}}: spacing_km must be a positive "
                f"number of kilometres, got {spacing_km!r}."
            )

    return spacing_km, _normalize_method(spec.get("method", "nearest"))


def _as_from_reference_transect(spec: dict[str, Any]) -> dict[str, Any]:
    """The reference-derived-path branch of :func:`as_transect`.

    ``select={"transect": {"from": "reference"}}`` asks the inverse of an
    ordinary transect: rather than the caller naming a path for the model to cut
    along (and the reference then sampled at wherever it snapped to -- see
    :meth:`ocean_metrics.comparison.Comparison._resolved_path`), a *reference* that
    is an ordered collection of discrete casts names its own path, in the order
    it was given, and the model is sampled along that instead (see
    :meth:`ocean_metrics.comparison.Comparison._prepare_section_from_casts`, the
    only caller). It carries no points of its own -- there is nothing here for
    :func:`apply_transect` to apply to a plain Dataset -- so it only ever reaches
    a live path (a concrete ``points`` form) once ``compare()``'s
    ``reference=[...]`` fan-out has resolved it, which is also the only route
    that can supply the required ordered cast list in the first place; naming it
    directly to :func:`~ocean_metrics.field.field` or a hand-built
    :class:`~ocean_metrics.comparison.Comparison` (which have no such list) raises
    there.
    """
    if spec.get("from") != "reference":
        raise ValueError(
            f"select={{'transect': {spec!r}}}: 'from' must be the string "
            "'reference' -- the only path source that is not already a plain "
            "path spec ('waypoints', 'points', or a fixed lon/lat line)."
        )
    extra = set(spec) - {"from", "method"}
    if extra:
        raise ValueError(
            f"select={{'transect': {spec!r}}}: {sorted(extra)} do not apply to "
            "a reference-derived path -- only 'method' (how the model is "
            "sampled at the casts' positions) is accepted alongside 'from'."
        )
    method = _normalize_method(spec.get("method", "nearest"))
    return {"kind": "from_reference", "method": method}


def _normalize_pairs(value: Any, *, key: str) -> list[list[float]]:
    """Return ``value`` as a validated ``[[lon, lat], ...]`` list of ≥2 pairs.

    Lon-first, matching :func:`ocean_metrics.operators.point_in_spec` and
    :func:`ocean_metrics.align.bbox_of`'s order. A single pair is refused rather
    than treated as a degenerate one-point path -- that request already has a
    grammar (a top-level scalar ``select={'lon': ..., 'lat': ...}``), and serving
    it here too would just be a second, worse-supported way to ask for it.
    """
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, list | tuple):
        raise ValueError(
            f"select={{'transect': {{{key!r}: {value!r}}}}}: {key} must be a "
            "list of [lon, lat] pairs, e.g. [[-150.0, 45.0], [-148.0, 46.5]]."
        )
    pairs: list[list[float]] = []
    for i, pair in enumerate(value):
        if isinstance(pair, np.ndarray):
            pair = pair.tolist()
        if (
            not isinstance(pair, list | tuple)
            or len(pair) != 2
            or any(isinstance(v, bool) for v in pair)
        ):
            raise ValueError(
                f"select={{'transect': {{{key!r}: ...}}}}: entry {i} ({pair!r}) "
                "is not a [lon, lat] pair."
            )
        try:
            lon, lat = float(pair[0]), float(pair[1])
        except (TypeError, ValueError):
            raise ValueError(
                f"select={{'transect': {{{key!r}: ...}}}}: entry {i} ({pair!r}) "
                "is not a pair of numbers."
            ) from None
        if not (np.isfinite(lon) and np.isfinite(lat)):
            raise ValueError(
                f"select={{'transect': {{{key!r}: ...}}}}: entry {i} ({pair!r}) "
                "is not finite."
            )
        if abs(lat) > 90:
            raise ValueError(
                f"select={{'transect': {{{key!r}: ...}}}}: entry {i} ({pair!r}) "
                "has |lat| > 90 -- pairs are [lon, lat]; did you swap them?"
            )
        pairs.append([lon, lat])
    if len(pairs) < 2:
        raise ValueError(
            f"select={{'transect': {{{key!r}: {value!r}}}}}: a path needs at "
            "least 2 points -- for one place, use a top-level select={'lon': "
            "..., 'lat': ...} instead."
        )
    return pairs


def _as_path_transect(spec: dict[str, Any]) -> dict[str, Any]:
    """The arbitrary-path branch of :func:`as_transect`: waypoints/points/a line."""
    spacing_km, method = _normalize_options(spec)
    forms = [
        name
        for name, present in (
            ("waypoints", "waypoints" in spec),
            ("points", "points" in spec),
            ("a lon/lat line", "lon" in spec or "lat" in spec),
        )
        if present
    ]
    if len(forms) > 1:
        raise ValueError(
            f"select={{'transect': {spec!r}}} names more than one path form "
            f"({', '.join(forms)}) -- give exactly one: 'waypoints', 'points', "
            "or a fixed 'lon'/'lat' line."
        )

    if "waypoints" in spec:
        pairs = _normalize_pairs(spec["waypoints"], key="waypoints")
        return {
            "kind": "waypoints",
            "waypoints": pairs,
            "spacing_km": spacing_km,
            "method": method,
        }

    if "points" in spec:
        if spacing_km is not None:
            raise ValueError(
                f"select={{'transect': {spec!r}}}: 'points' are sampled exactly "
                "where given -- 'spacing_km' densifies waypoints/lines and does "
                "not apply here."
            )
        pairs = _normalize_pairs(spec["points"], key="points")
        return {"kind": "points", "points": pairs, "method": method}

    return _as_line_transect(spec, spacing_km, method)


def _as_line_transect(
    spec: dict[str, Any], spacing_km: float | None, method: str
) -> dict[str, Any]:
    """The fixed-``lon``/``lat``-line branch of :func:`_as_path_transect`."""
    from ocean_metrics.operators import _point_scalar, _range_bounds

    has_lon, has_lat = "lon" in spec, "lat" in spec
    lon_scalar = _point_scalar(spec.get("lon")) if has_lon else None
    lat_scalar = _point_scalar(spec.get("lat")) if has_lat else None
    lon_range = _range_bounds(spec.get("lon")) if has_lon else None
    lat_range = _range_bounds(spec.get("lat")) if has_lat else None

    if lon_scalar is not None and lat_scalar is not None:
        raise ValueError(
            f"select={{'transect': {spec!r}}}: both lon and lat are single "
            "values -- that names one place, a point, not a line. For a point, "
            "use a top-level select={'lon': ..., 'lat': ...} (outside "
            "'transect')."
        )
    if lon_range is not None and lat_range is not None:
        raise ValueError(
            f"select={{'transect': {spec!r}}}: both lon and lat are ranges -- "
            "that names a box, not a line. For a box, use a top-level "
            "select={'lon': {'min': ..., 'max': ...}, 'lat': {'min': ..., "
            "'max': ...}} (outside 'transect')."
        )
    if lon_scalar is not None:
        bounds = list(lat_range) if lat_range is not None else [None, None]
        return {
            "kind": "lon_line",
            "lon": lon_scalar,
            "lat_bounds": bounds,
            "spacing_km": spacing_km,
            "method": method,
        }
    if lat_scalar is not None:
        bounds = list(lon_range) if lon_range is not None else [None, None]
        return {
            "kind": "lat_line",
            "lat": lat_scalar,
            "lon_bounds": bounds,
            "spacing_km": spacing_km,
            "method": method,
        }
    raise ValueError(
        f"select={{'transect': {spec!r}}}: a line fixes one axis to a single "
        "value and (optionally) bounds the other -- name a scalar 'lon' (a "
        "meridional line) or a scalar 'lat' (a zonal line)."
    )


def _resolve_point_on_grid(
    obj, dim: str, point: dict[str, float], *, subject: str
) -> tuple[int, int]:
    """Return ``(fixed_index, along_center)``: where ``point`` lands on ``obj``'s grid.

    The nearest cell to ``point`` on ``obj``'s own 2-D lon/lat coordinate, read off
    as both the index along ``dim`` (what :func:`grid_slice` fixes) and the index
    along whichever other dimension that coordinate rides on (the along-path
    axis's own window center) -- one lookup answering both questions, since they
    are the same cell. A curvilinear grid only: a nearest-cell search needs a 2-D
    coordinate to search over (see :func:`ocean_metrics.align._nearest_indices`).
    """
    from ocean_metrics.align import (
        _cell_km,
        _haversine_km,
        _lat_name,
        _lon_name,
        _nearest_indices,
    )

    lon_name, lat_name = _lon_name(obj), _lat_name(obj)
    if lon_name is None or lat_name is None:
        raise ValueError(
            f"{subject}: cannot center a transect on {point!r} -- no "
            "longitude/latitude coordinate found to search against."
        )
    lon_vals = np.asarray(obj[lon_name], dtype="float64")
    lat_vals = np.asarray(obj[lat_name], dtype="float64")
    if lon_vals.ndim != 2:
        raise ValueError(
            f"{subject}: a {{'lon': ..., 'lat': ...}}-centered transect needs a "
            f"curvilinear (2-D lon/lat) grid to search for the nearest cell -- "
            f"{lon_name!r} is {lon_vals.ndim}-D here. Name the grid index "
            "directly instead: select={'transect': {"
            f"{dim!r}: <int>, 'center': <int>, 'half_width': ...}}}}."
        )
    dims = obj[lon_name].dims
    if dim not in dims:
        raise ValueError(
            f"{subject}: select={{'transect': {{{dim!r}: {point!r}}}}}: "
            f"{dim!r} is not one of {lon_name!r}'s own dimensions {dims} -- a "
            "point-centered transect names the dimension to fix from the same "
            "pair the lon/lat coordinate rides on."
        )
    along_dim = next(d for d in dims if d != dim)
    iy, ix = _nearest_indices(lon_vals, lat_vals, point["lon"], point["lat"])
    by_dim = dict(zip(dims, (int(iy), int(ix)), strict=True))

    snapped_lon, snapped_lat = float(lon_vals[iy, ix]), float(lat_vals[iy, ix])
    offset = float(_haversine_km(snapped_lon, snapped_lat, point["lon"], point["lat"]))
    cell_km = _cell_km(obj, lon_name, lat_name)
    if offset > max(cell_km, 1e-9):
        import warnings

        from ocean_metrics import _stacklevel

        warnings.warn(
            f"{subject}: the nearest cell to {point} is {offset:.1f} km away "
            f"(~{cell_km:.1f} km per cell) -- the point may be outside the "
            "domain, or between cells at the edge of a coarse grid.",
            stacklevel=_stacklevel.find(),
        )
    return by_dim[dim], by_dim[along_dim]


def grid_slice(
    obj,
    dim: str,
    index: int | None = None,
    *,
    point: dict[str, float] | None = None,
    along_center: int | None = None,
    half_width: int | None = None,
    subject: str = "the source",
):
    """Slice ``obj`` to one index along ``dim``: the grid-aligned transect pathway.

    A plain ``obj.isel({dim: index})`` — no interpolation, no grid attached, exact.
    ``dim`` collapses entirely; whichever horizontal dimension the longitude/latitude
    coordinates still vary along afterward is renamed to
    :data:`ocean_metrics.align.ALONG_DIM` and given a cumulative great-circle-distance
    coordinate (km, from :func:`ocean_metrics.align._haversine_km` over the now-1-D
    lon/lat), so both the grid-aligned pathway and a future interpolated one produce
    the same shape for :func:`ocean_metrics.align.path_of` and the renderer to read.

    ``index`` names the exact position along ``dim`` to fix, the whole-line case.
    ``point`` (a ``{"lon": ..., "lat": ...}`` dict) instead resolves both ``index``
    and ``along_center`` together, from the cell nearest that point
    (:func:`_resolve_point_on_grid`) -- give one or the other, never both.
    ``along_center``/``half_width`` (cells) window the surviving axis to
    ``half_width`` cells either side of ``along_center``, clamped at the domain
    edge (warned about once, when it clamps) rather than the whole line -- see
    :func:`ocean_metrics.field.field`'s ``cross``, built from two of these.

    Runs on the whole ``Dataset`` (see the module docstring for why), and leaves the
    result lazy -- the caller (:func:`ocean_metrics.comparison._prepare`) computes it
    together with the rest of the reduction, not here.
    """
    from ocean_metrics.align import ALONG_DIM, _lat_name, _lon_name

    if dim not in obj.dims:
        raise ValueError(
            f"{subject}: select={{'transect': {{{dim!r}: ...}}}} names "
            f"{dim!r}, which is not one of this source's dimensions "
            f"({sorted(obj.dims)}). A grid-aligned transect names a real grid "
            "dimension -- for a ROMS run, typically 'xi_rho' or 'eta_rho'."
        )

    if point is not None:
        index, along_center = _resolve_point_on_grid(obj, dim, point, subject=subject)

    size = obj.sizes[dim]
    if not -size <= index < size:
        raise ValueError(
            f"{subject}: select={{'transect': {{{dim!r}: {index!r}}}}}: {dim!r} "
            f"only has {size} indices (0..{size - 1}, or negative to count from "
            "the end) -- this is a raw grid index, not a coordinate value."
        )
    sliced = obj.isel({dim: index})

    lon_name, lat_name = _lon_name(sliced), _lat_name(sliced)
    if lon_name is None or lat_name is None:
        raise ValueError(
            f"{subject}: cannot build a transect along {dim!r} -- no "
            "longitude/latitude coordinate survives the slice, so there is "
            "nothing to measure an along-path distance against."
        )
    # On a curvilinear grid, both lon and lat still vary along the one surviving
    # dim -- the ordinary case. On a rectilinear-flavored one (a grid-aligned line
    # of constant longitude, say), one of the two collapsed to a 0-d scalar in the
    # isel above; it is broadcast back out onto the surviving dim below so
    # lon(along)/lat(along) is always a full pair of 1-D coordinates, whether or
    # not the value in it actually varies -- one shape for every caller downstream
    # to read, rather than a scalar-or-array special case at each of them.
    surviving = {
        d
        for d in (*sliced[lon_name].dims, *sliced[lat_name].dims)
        if sliced.sizes.get(d, 1) > 1
    }
    if len(surviving) != 1:
        raise ValueError(
            f"{subject}: cannot build a transect along {dim!r} -- longitude and "
            f"latitude leave {sorted(surviving) or 'nothing'} varying after the "
            "slice, not exactly one axis, so there is no single along-path axis "
            "left to measure a distance against."
        )
    along_dim = next(iter(surviving))

    if along_center is not None:
        along_size = sliced.sizes[along_dim]
        if not 0 <= along_center < along_size:
            raise ValueError(
                f"{subject}: select={{'transect': ...}}: the window center "
                f"{along_center} is out of range for {along_dim!r} (size "
                f"{along_size})."
            )
        hw = half_width if half_width is not None else 0
        lo, hi = max(along_center - hw, 0), min(along_center + hw + 1, along_size)
        if lo != along_center - hw or hi != along_center + hw + 1:
            import warnings

            from ocean_metrics import _stacklevel

            warnings.warn(
                f"{subject}: the ±{hw}-cell window around {along_dim}="
                f"{along_center} reaches past the domain edge and is clamped "
                f"to indices {lo}:{hi} (of 0:{along_size}).",
                stacklevel=_stacklevel.find(),
            )
        sliced = sliced.isel({along_dim: slice(lo, hi)})

    lon_bc, lat_bc = xr.broadcast(sliced[lon_name], sliced[lat_name])
    sliced = sliced.assign_coords({lon_name: lon_bc, lat_name: lat_bc})
    sliced = sliced.rename({along_dim: ALONG_DIM})
    sliced = _attach_along_coord(sliced, lon_name, lat_name, path_method="grid")
    if along_center is None:
        # A forcing entry that is itself a boundary strip
        # (:func:`ocean_metrics.build.join_boundary_sides`) records where it turns its
        # corners as dataset attributes; the whole row's distances are the section's, so
        # the marks carry over. A window starts the distance over, so they would not.
        for key in ("boundary_sides", "boundary_corner_km"):
            if key in obj.attrs:
                sliced[ALONG_DIM].attrs[key] = obj.attrs[key]
    return sliced


def _attach_along_coord(
    sliced,
    lon_name: str,
    lat_name: str,
    *,
    path_method: str,
    distance=None,
    path_lon=None,
    path_lat=None,
):
    """Attach the along-path distance coordinate (km), its units, and the path coords.

    The one place that decides what "along" means, shared by :func:`grid_slice`
    and :func:`sample_along` so a grid-aligned slice and an interpolated/sampled
    path produce byte-identical output shapes for
    :func:`ocean_metrics.align.path_of` and :func:`ocean_metrics.plot.section.
    prepare_section` to read. ``sliced`` must already have its along-path
    dimension named :data:`ocean_metrics.align.ALONG_DIM`, with 1-D
    ``lon_name``/``lat_name`` coordinates riding on it.

    ``distance`` (km, one value per column) is the along-path coordinate when the
    caller already knows it -- :func:`sample_along` measures it over the
    *requested* points, so a nearest-neighbour sample's snapping jitter (the
    chosen cells wobbling a few km either side of a straight line) cannot add
    kilometres that the path never had. Left ``None``, it is the cumulative
    great-circle distance between consecutive ``lon_name``/``lat_name``
    positions, which is exact when those positions *are* the path (a grid-aligned
    slice, a slab).

    Two further 1-D coordinates, ``path_lon``/``path_lat``, carry *where the path
    was asked to go*, as opposed to ``lon_name``/``lat_name``, where the data
    actually came from (a snapped cell's own position). ``path_lon``/``path_lat``
    are the caller's when given, and otherwise a copy of ``lon_name``/``lat_name``
    -- the two coincide whenever nothing was snapped -- so every section carries
    the same set of coordinates, whichever way it was made.
    """
    from ocean_metrics.align import ALONG_DIM, _haversine_km

    lon_vals = np.asarray(sliced[lon_name], dtype="float64")
    lat_vals = np.asarray(sliced[lat_name], dtype="float64")
    if distance is None:
        distance = np.zeros(lon_vals.size)
        if lon_vals.size > 1:
            seg_km = _haversine_km(
                lon_vals[:-1], lat_vals[:-1], lon_vals[1:], lat_vals[1:]
            )
            distance[1:] = np.cumsum(seg_km)
    else:
        distance = np.asarray(distance, dtype="float64")
    path_lon = lon_vals if path_lon is None else np.asarray(path_lon, dtype="float64")
    path_lat = lat_vals if path_lat is None else np.asarray(path_lat, dtype="float64")
    sliced = sliced.assign_coords(
        {
            ALONG_DIM: (ALONG_DIM, distance),
            "path_lon": (
                ALONG_DIM,
                path_lon,
                {"units": "degrees_east", "long_name": "requested path longitude"},
            ),
            "path_lat": (
                ALONG_DIM,
                path_lat,
                {"units": "degrees_north", "long_name": "requested path latitude"},
            ),
        }
    )
    sliced[ALONG_DIM].attrs.update(
        units="km", long_name="distance along transect", path_method=path_method
    )
    sliced[lon_name].attrs.setdefault("units", "degrees_east")
    sliced[lat_name].attrs.setdefault("units", "degrees_north")
    return sliced


def boundary_strip(obj, sides: list[str], *, subject: str = "the source"):
    """Join the named open boundaries of a ROMS grid into one along-boundary section.

    Each side is the grid's outermost row/column (:func:`grid_slice`), walked so the
    strip is continuous: a side starts at the corner it shares with the previous one
    and ends at the corner it shares with the next (the first side's direction is set
    by the corner it shares with the second, a lone side runs in increasing index).
    The shared corner cell is kept once, and the along coordinate is the cumulative
    great-circle distance over the joined lon/lat, so it runs on through the corner.

    The output is shaped like every other transect (:func:`_attach_along_coord`), plus
    two attributes on the :data:`ocean_metrics.align.ALONG_DIM` coordinate for a plot
    to mark the corners with: ``boundary_sides`` (``"west,south"``, in walk order) and
    ``boundary_corner_km`` (the along distance of each corner, one per join).

    Variables on a horizontal dimension other than the one a side runs along (a
    ``u`` on ``xi_u``, say) have no value on the strip and are dropped.
    """
    from ocean_metrics.align import ALONG_DIM, _lat_name, _lon_name

    pieces = []
    walk = boundary_walk(sides)
    for i, (side, ascending) in enumerate(zip(sides, walk, strict=True)):
        dim, index = _BOUNDARY_SIDES[side]
        piece = grid_slice(obj, dim, index, subject=subject)
        if not ascending:
            piece = piece.isel({ALONG_DIM: slice(None, None, -1)})
        stray = [
            name
            for name, var in piece.variables.items()
            if name not in piece.coords
            and any(str(d).startswith(("eta_", "xi_")) for d in var.dims)
        ]
        piece = piece.drop_vars(stray)
        if i > 0:
            piece = piece.isel({ALONG_DIM: slice(1, None)})  # the corner, once
        pieces.append(piece)

    joined = xr.concat(
        pieces, dim=ALONG_DIM, data_vars="minimal", coords="minimal", compat="override"
    )
    lon_name, lat_name = _lon_name(joined), _lat_name(joined)
    joined = _attach_along_coord(joined, lon_name, lat_name, path_method="grid")
    along = np.asarray(joined[ALONG_DIM])
    corner_at = np.cumsum([piece.sizes[ALONG_DIM] for piece in pieces])[:-1] - 1
    joined[ALONG_DIM].attrs["boundary_sides"] = ",".join(sides)
    joined[ALONG_DIM].attrs["boundary_corner_km"] = [float(along[k]) for k in corner_at]
    return joined


def densify_waypoints(
    waypoints: list[list[float]], spacing_km: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lons, lats)``: ``waypoints`` linearly resampled to ~``spacing_km``.

    Consecutive coincident waypoints are dropped first (comparing longitude modulo
    360, so a stray 180/-180 duplicate still counts as one point); at least 2
    distinct points must remain. Longitudes are then :func:`numpy.unwrap` --
    **before** anything else — so a leg crossing the antimeridian (170 -> -170)
    densifies through 180, the short way, rather than the long way around the
    globe. :func:`ocean_metrics.align._haversine_km`, used for each segment's
    length, is periodic and would give the same answer either way, but a *linear
    interpolation* in raw, not-unwrapped degrees would not be -- it would walk
    the long way round the world instead of the 20-degree hop the two waypoints
    actually describe.

    Returned in unwrapped degrees; the caller (:func:`apply_transect`, via
    :func:`sample_along`) wraps them into the target grid's own convention.
    """
    from ocean_metrics.align import _haversine_km

    arr = np.asarray(waypoints, dtype="float64")
    lons_in, lats_in = arr[:, 0], arr[:, 1]

    keep = np.ones(lons_in.size, dtype=bool)
    if lons_in.size > 1:
        dlon = ((np.diff(lons_in) + 180.0) % 360.0) - 180.0
        dlat = np.diff(lats_in)
        coincident = (np.abs(dlon) < 1e-9) & (np.abs(dlat) < 1e-9)
        keep[1:] = ~coincident
    lons_in, lats_in = lons_in[keep], lats_in[keep]
    if lons_in.size < 2:
        raise ValueError(
            "densify_waypoints needs at least 2 distinct points -- for one "
            "place, use a top-level select={'lon': ..., 'lat': ...} instead."
        )

    lons_in = np.unwrap(lons_in, period=360.0)

    lon_parts = [lons_in[:1]]
    lat_parts = [lats_in[:1]]
    for i in range(lons_in.size - 1):
        lon0, lat0 = lons_in[i], lats_in[i]
        lon1, lat1 = lons_in[i + 1], lats_in[i + 1]
        km = float(_haversine_km(lon0, lat0, lon1, lat1))
        n = max(1, int(np.ceil(km / spacing_km)))
        t = np.arange(1, n + 1, dtype="float64") / n  # excludes 0 -- no doubled
        lon_parts.append(lon0 + t * (lon1 - lon0))  # vertex at each waypoint
        lat_parts.append(lat0 + t * (lat1 - lat0))
    return np.concatenate(lon_parts), np.concatenate(lat_parts)


def sample_along(
    obj,
    lons,
    lats,
    *,
    method: str = "nearest",
    convention: str = "-180-180",
    subject: str = "the source",
):
    """Sample ``obj`` along an arbitrary lon/lat path: the N-point sibling of
    :func:`ocean_metrics.align.sample_at`.

    ``method="nearest"`` (default) takes each point's containing cell.
    ``method="bilinear"`` interpolates instead, via xesmf's locstream mode
    (:func:`ocean_metrics.align._interp_locstream` on a curvilinear grid,
    ``.interp`` on a rectilinear one).

    Both methods share one determination of *which* requested points are close
    enough to the domain to sample at all: a curvilinear grid is first
    pre-cropped to the path's own bounding box (a pure cost optimization -- the
    per-point nearest search then scans a window sized to the path, not the
    whole model domain), then every point's nearest-cell offset is measured; a
    point more than one cell from its nearest neighbour is outside the domain
    and dropped, with one warning naming how many. This keeps a fixed-lon line's
    trim to the domain's true footprint (and a waypoint path's out-of-domain
    tail) identical between the two methods, rather than nearest silently
    covering less of the path than bilinear (or vice versa) for no reason a
    caller could see.

    For ``method="nearest"``, a run of consecutive requested points that snap to
    the same cell is collapsed to one column, so the along-path coordinate is
    always strictly increasing. The column sits at the *middle* of its run (the
    mean along-path distance, and the mean requested position), not at the run's
    first point: a coarse source's cell then straddles the stretch of path it
    actually answers for, rather than being pinned to wherever the path first
    entered it. ``method="bilinear"`` has no snapping to collapse -- every
    requested point is its own column (only exactly repeated points merge).

    The along-path distance is measured over the *requested* points, not the
    snapped cells (see :func:`_attach_along_coord`'s ``distance=``), and the
    requested positions ride along as the ``path_lon``/``path_lat`` coordinates
    beside the snapped ``lon``/``lat``. Without that, a coarse source sampled on
    a line that runs along a cell boundary (the equator through a 1-degree grid
    whose rows sit at +/-0.5) flips between the two neighbouring rows from one
    point to the next, and each flip would add its full ~111 km to the along
    coordinate -- a section 3x its true length. Both methods finish through
    :func:`_attach_along_coord`, giving the same output shape :func:`grid_slice`
    does.
    """
    import warnings

    from ocean_metrics import _stacklevel
    from ocean_metrics.align import (
        ALONG_DIM,
        DEFAULT_PAD,
        _cell_km,
        _haversine_km,
        _lat_name,
        _lon_name,
        _nearest_indices_many,
        _wrap_lon,
        harmonize_longitude,
        subset_to_bbox,
    )

    lon_name, lat_name = _lon_name(obj), _lat_name(obj)
    if lon_name is None or lat_name is None:
        raise ValueError(
            f"{subject} has no longitude/latitude coordinate, so a transect "
            "cannot be sampled along it."
        )

    obj = harmonize_longitude(obj, convention)
    req_lons = np.asarray(
        [_wrap_lon(float(v), convention) for v in lons], dtype="float64"
    )
    req_lats = np.asarray(lats, dtype="float64")

    # Pre-crop to the path's own bbox, padded generously -- correctness never
    # depends on this (the offset test below still runs against whatever survives),
    # only speed, so a folded-looking span (>180 degrees wrapped -- part of the
    # path is then outside the domain regardless) skips it rather than risk
    # cropping to the wrong side of a seam.
    cropped = obj
    if req_lons.size and float(np.ptp(req_lons)) <= 180.0:
        cell_km_full = _cell_km(obj, lon_name, lat_name)
        pad = max(DEFAULT_PAD, 3.0 * cell_km_full / 111.0)
        bbox = (
            float(req_lons.min()),
            float(req_lats.min()),
            float(req_lons.max()),
            float(req_lats.max()),
        )
        try:
            cropped = subset_to_bbox(obj, bbox, pad)
        except ValueError:
            pass  # the shared offset test below raises its own clearer error

    lon_vals = np.asarray(cropped[lon_name])
    lat_vals = np.asarray(cropped[lat_name])
    curvilinear = lon_vals.ndim == 2
    cell_km = _cell_km(cropped, lon_name, lat_name)

    if curvilinear:
        # One k-d tree query for the whole path: a per-point full-grid haversine
        # took ~25 ms a point (minutes for a boundary strip on a ROMS grid).
        iys, ixs = _nearest_indices_many(lon_vals, lat_vals, req_lons, req_lats)
        snapped_lon, snapped_lat = lon_vals[iys, ixs], lat_vals[iys, ixs]
    else:
        # (n_path, n_grid) differences, argmin per row: same first-minimum
        # tie-break as the per-point argmin this replaces. Done in row blocks so a
        # long path on a fine global grid never builds one huge temporary.
        def _argmin_rows(grid, wanted, periodic: bool) -> np.ndarray:
            out = np.empty(wanted.size, dtype=np.intp)
            for s0 in range(0, wanted.size, 256):
                diff = grid[None, :] - wanted[s0 : s0 + 256, None]
                if periodic:
                    diff = ((diff + 180.0) % 360.0) - 180.0
                out[s0 : s0 + 256] = np.abs(diff).argmin(axis=1)
            return out

        ixs = _argmin_rows(lon_vals, req_lons, periodic=True)
        iys = _argmin_rows(lat_vals, req_lats, periodic=False)
        snapped_lon, snapped_lat = lon_vals[ixs], lat_vals[iys]

    # Cumulative distance along the *requested* path, over the whole sequence
    # (so a stretch dropped for lying outside the domain still counts for the
    # distance it spans), indexed down to the kept columns below.
    cum_km = np.zeros(req_lons.size)
    if req_lons.size > 1:
        cum_km[1:] = np.cumsum(
            _haversine_km(req_lons[:-1], req_lats[:-1], req_lons[1:], req_lats[1:])
        )

    offsets = _haversine_km(snapped_lon, snapped_lat, req_lons, req_lats)
    inside = offsets <= max(cell_km, 1e-9)
    n_dropped = int((~inside).sum())
    if int(inside.sum()) < 2:
        raise ValueError(
            f"{subject}: the transect path does not cross this source's domain."
        )
    if n_dropped:
        warnings.warn(
            f"{subject}: {n_dropped} of {inside.size} transect points fall "
            f"more than one cell (~{cell_km:.1f} km) outside the domain and "
            "were dropped; the section is trimmed to the domain.",
            stacklevel=_stacklevel.find(),
        )
    iys, ixs = iys[inside], ixs[inside]
    req_lons, req_lats = req_lons[inside], req_lats[inside]
    cum_km = cum_km[inside]
    cum_km = cum_km - cum_km[0]  # the first kept point is km 0

    # Consecutive requests landing on the same cell would otherwise leave the
    # along coordinate flat (or, after a nearest isel, duplicated) rather than
    # strictly increasing. Each such run becomes one column, placed at the middle
    # of the run. A bilinear sample has no cell to share, so only a request
    # repeated exactly collapses.
    new_run = np.ones(iys.size, dtype=bool)
    if method == "nearest":
        new_run[1:] = (np.diff(iys) != 0) | (np.diff(ixs) != 0)
    else:
        new_run[1:] = (np.diff(req_lons) != 0) | (np.diff(req_lats) != 0)
    starts = np.flatnonzero(new_run)
    if starts.size < 2:
        raise ValueError(
            f"{subject}: the transect path collapses to a single grid cell -- "
            "widen it, or use a top-level select={'lon': ..., 'lat': ...} for "
            "one place."
        )
    run_id = np.cumsum(new_run) - 1
    counts = np.bincount(run_id)
    multi = counts > 1

    def _run_mean(values):
        mean = np.bincount(run_id, weights=values) / counts
        return np.where(multi, mean, values[starts])

    run_km = _run_mean(cum_km)
    run_lats = _run_mean(req_lats)
    # Longitudes are averaged unwrapped, so a run straddling the seam (179.9,
    # -179.9) lands at 180 rather than 0, then put back into the convention.
    run_lons = _run_mean(np.unwrap(req_lons, period=360.0))
    run_lons = np.where(
        multi,
        [_wrap_lon(float(v), convention) for v in run_lons],
        req_lons[starts],
    )
    iys, ixs = iys[starts], ixs[starts]
    req_lons, req_lats = req_lons[starts], req_lats[starts]

    if method == "nearest":
        if curvilinear:
            dim0, dim1 = cropped[lon_name].dims
            sampled = cropped.isel(
                {
                    dim0: xr.DataArray(iys, dims=ALONG_DIM),
                    dim1: xr.DataArray(ixs, dims=ALONG_DIM),
                }
            )
        else:
            lon_dim, lat_dim = cropped[lon_name].dims[0], cropped[lat_name].dims[0]
            sampled = cropped.isel(
                {
                    lon_dim: xr.DataArray(ixs, dims=ALONG_DIM),
                    lat_dim: xr.DataArray(iys, dims=ALONG_DIM),
                }
            )
    elif curvilinear:
        sampled = _bilinear_dataset(cropped, lon_name, lat_name, req_lons, req_lats)
        lon_name, lat_name = "lon", "lat"  # _as_xesmf's canonical output names
    else:
        lon_dim, lat_dim = cropped[lon_name].dims[0], cropped[lat_name].dims[0]
        sampled = cropped.interp(
            {
                lon_dim: xr.DataArray(req_lons, dims=ALONG_DIM),
                lat_dim: xr.DataArray(req_lats, dims=ALONG_DIM),
            }
        )

    if "mask_rho" in sampled.variables:
        land_frac = float((np.asarray(sampled["mask_rho"]) < 1).mean())
        if land_frac > 0:
            warnings.warn(
                f"{subject}: {land_frac:.0%} of the transect passes within one cell "
                "of land (mask_rho < 1 at at least one bilinear neighbor); those "
                "columns are renormalized over whichever neighbors are wet, and are "
                "NaN only where every neighbor is land.",
                stacklevel=_stacklevel.find(),
            )

    return _attach_along_coord(
        sampled,
        lon_name,
        lat_name,
        path_method=method,
        distance=run_km,
        path_lon=run_lons,
        path_lat=run_lats,
    )


def _bilinear_dataset(cropped, lon_name: str, lat_name: str, lons, lats):
    """Bilinearly sample every regriddable variable of ``cropped`` along a path.

    Classifies each variable before handing anything to xesmf, rather than
    trusting its own Dataset-wide dispatch on a grid as irregular as ROMS's: a
    variable whose dims are a *superset* of the grid's own two horizontal dims
    (and numeric) is regridded; one with *none* of them (``Cs_r``, ``sigma_r``,
    the ``spherical`` flag) rides through untouched; one with *some* but not all
    of them (a staggered ``eta_u``/``xi_u`` momentum variable) cannot be
    regridded against this rho-point target and is dropped, with a warning --
    interpolating it onto rho positions first is deferred, the same way
    :func:`ocean_metrics.roms.to_depth`'s own guard defers it.

    ``h``/``mask_rho`` are promoted from coordinates to data variables across the
    regrid (so they are sampled along with everything else) and restored to
    coordinates in the result; ``z_rho``/``z_w`` are dropped outright rather than
    (wrongly) linearly regridded -- the existing ``_prepare``/``to_depth`` call
    sites already re-derive them from the sampled ``h`` whenever they are absent.
    """
    import warnings

    import xarray as xr

    from ocean_metrics import _stacklevel
    from ocean_metrics.align import _interp_locstream

    spatial = set(cropped[lon_name].dims)
    promote = [v for v in ("h", "mask_rho") if v in cropped.coords]
    src = cropped.reset_coords(promote) if promote else cropped
    src = src.drop_vars(
        [v for v in ("z_rho", "z_w") if v in src.variables], errors="ignore"
    )

    regrid_vars, dropped = [], []
    for name, var in src.variables.items():
        if name in (lon_name, lat_name):
            continue
        dims = set(var.dims)
        if not (dims & spatial):
            continue  # no horizontal dim at all -- carried through untouched
        numeric = np.issubdtype(var.dtype, np.number) or var.dtype == bool
        if spatial <= dims and numeric:
            regrid_vars.append(name)
        else:
            dropped.append(name)

    to_regrid = src[[v for v in regrid_vars if v in src.data_vars]]
    regridded = _interp_locstream(to_regrid, lons, lats)
    passthrough = src.drop_vars(
        [*regrid_vars, *dropped, lon_name, lat_name], errors="ignore"
    )
    out = xr.merge([regridded, passthrough], combine_attrs="override")
    out = out.set_coords([v for v in promote if v in out.variables])
    if dropped:
        warnings.warn(
            f"a bilinear transect cannot interpolate {sorted(dropped)} "
            "(staggered onto a different grid point than the rho-point "
            "field being sliced) -- dropped from the sampled result.",
            stacklevel=_stacklevel.find(),
        )
    return out


def _line_endpoints(obj, parsed: dict[str, Any]) -> list[list[float]]:
    """Return the waypoints of a fixed-``lon``/``lat``-line transect: its two ends.

    A zonal line spanning more than 180 degrees of longitude also gets evenly spaced
    waypoints between its ends, so no leg is 180 degrees or more:
    :func:`densify_waypoints` unwraps each leg the short way round, which would
    otherwise send the Pacific equator (95E to 80W, 185 degrees east) 175 degrees
    west, through Africa.

    Missing bounds are filled from ``obj``'s own bounding box
    (:func:`ocean_metrics.align.bbox_of`) -- ``obj`` must already be harmonized to
    its own natural longitude convention (:func:`apply_transect` does this once,
    before dispatch), or a seam-straddling domain would report a whole-globe
    span here instead of its own true extent.
    """
    from ocean_metrics.align import bbox_of

    lon_min, lat_min, lon_max, lat_max = bbox_of(obj)
    if parsed["kind"] == "lon_line":
        lon = parsed["lon"]
        lo, hi = parsed["lat_bounds"]
        lo = lat_min if lo is None else float(lo)
        hi = lat_max if hi is None else float(hi)
        if lo > hi:
            lo, hi = hi, lo
        return [[lon, lo], [lon, hi]]

    lat = parsed["lat"]
    lo, hi = parsed["lon_bounds"]
    lo = lon_min if lo is None else float(lo)
    hi = lon_max if hi is None else float(hi)
    if lo > hi:
        # a seam-straddling 0-360 band first (box_in_spec's own convention),
        # falling back to a plain swap for a genuine backwards typo that does
        # not resolve that way
        wrapped_lo, wrapped_hi = lo % 360.0, hi % 360.0
        lo, hi = (wrapped_lo, wrapped_hi) if wrapped_lo <= wrapped_hi else (hi, lo)
    if hi - lo < 180.0:
        return [[lo, lat], [hi, lat]]
    legs = int(np.ceil((hi - lo) / 90.0))
    return [[float(x), lat] for x in np.linspace(lo, hi, legs + 1)]


def apply_transect(obj, spec: dict[str, Any], *, subject: str = "the source"):
    """Validate ``spec`` and apply it to ``obj``: the one entry point ``_prepare`` calls.

    Dispatches on :func:`as_transect`'s normalized ``kind``. A grid index is a
    pure ``isel`` (:func:`grid_slice`), plain or windowed. Everything else is a
    path sampled with :func:`sample_along`: ``waypoints`` and a fixed
    ``lon``/``lat`` line are densified first, to roughly the source's own grid
    resolution unless ``spacing_km`` says otherwise (:func:`densify_waypoints`);
    ``points`` are sampled exactly as given, with no densification.

    ``kind == "cross"`` never reaches here: :func:`ocean_metrics.field.field`
    expands it into two ordinary ``"grid"`` specs (one ``apply_transect`` call
    each) before either one is prepared -- a cross is two sections, and this
    function turns one ``Dataset`` into one sliced ``Dataset`` (see the module
    docstring). Reaching it here means a cross was handed to something other
    than :func:`~ocean_metrics.field.field` (a bare :class:`~ocean_metrics.comparison
    .Comparison`, most likely), which does not yet support one.
    """
    parsed = as_transect(spec)
    if parsed["kind"] == "cross":
        raise ValueError(
            f"select={{'transect': {spec!r}}}: a 'cross' transect draws two "
            "sections (one along each grid direction) and is only supported "
            "through om.field(...), which builds the ocean_metrics.field.Cross "
            "that draws them together -- not through a bare select= elsewhere."
        )
    if parsed["kind"] == "boundary":
        return boundary_strip(obj, parsed["sides"], subject=subject)
    if parsed["kind"] == "grid":
        return grid_slice(
            obj,
            parsed["dim"],
            parsed.get("index"),
            point=parsed.get("point"),
            along_center=parsed.get("along_center"),
            half_width=parsed.get("half_width"),
            subject=subject,
        )

    from ocean_metrics.align import (
        _cell_km,
        _lat_name,
        _lon_name,
        harmonize_longitude,
        natural_convention,
    )

    convention = natural_convention(obj)
    obj_h = harmonize_longitude(obj, convention)

    if parsed["kind"] == "points":
        lons, lats = zip(*parsed["points"], strict=True)
        lons = np.asarray(lons, dtype="float64")
        lats = np.asarray(lats, dtype="float64")
    else:
        waypoints = (
            parsed["waypoints"]
            if parsed["kind"] == "waypoints"
            else _line_endpoints(obj_h, parsed)
        )
        spacing_km = parsed["spacing_km"]
        if spacing_km is None:
            lon_name, lat_name = _lon_name(obj_h), _lat_name(obj_h)
            if lon_name is None or lat_name is None:
                raise ValueError(
                    f"{subject}: cannot build a transect -- no longitude/"
                    "latitude coordinate found to measure a default spacing "
                    "against."
                )
            spacing_km = _cell_km(obj_h, lon_name, lat_name) or 1.0
        lons, lats = densify_waypoints(waypoints, spacing_km)

    return sample_along(
        obj_h,
        lons,
        lats,
        method=parsed["method"],
        convention=convention,
        subject=subject,
    )
