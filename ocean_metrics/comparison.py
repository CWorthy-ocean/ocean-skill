"""The compare layer: ``Comparison`` (one pair) and ``compare`` (fan-out).

A :class:`Comparison` holds a reference and a test source for one variable plus a
selection; it reads both, reduces them to a comparable 2-D field, aligns them onto
whichever lane is coarser, and exposes the difference, metrics and a plot. Roles are
assigned here, not in the catalog: ``diff = test − reference`` always, regardless of
which lane's axis the alignment lands on. :func:`compare` fans over the reference ×
test × variable × depth cross-product and collects the results into a
:class:`ComparisonSet` that can write one tidy metrics table and one stacked figure.
"""

from __future__ import annotations

import calendar
import contextvars
import functools
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple, Self

import numpy as np

# Aliased because the depth-matching entry points below take the *resolved* convention
# as a parameter of the same name (``depth_convention=``), which would shadow it.
from ocean_metrics import depth_convention as depth_convention_module
from ocean_metrics import time_zone as time_zone_module
from ocean_metrics._docs import graft_from, graft_plot_options
from ocean_metrics.detide import _max_gap_of

__all__ = [
    "COLUMN",
    "DEPTH_ORIGIN_KEY",
    "SURFACE",
    "Comparison",
    "ComparisonSet",
    "aggregate_for",
    "as_select",
    "compare",
    "is_column_request",
    "is_pair_spec",
    "is_surface_request",
    "prepare_source",
    "select_for",
    "summary",
    "variable_for",
]


#: Sentinel meaning "the model's own top level" as distinct from an explicit request
#: for the field interpolated to literal 0 m — see :func:`_prepare`.
SURFACE = "surface"

#: Sentinel meaning "not computed yet", distinct from a memoized ``None`` result --
#: see :meth:`Comparison._reference_time_targets`, whose ``None`` is itself a
#: meaningful, worth-caching answer ("no pruning applies" or "the reference read
#: failed"), not an absence of one.
_UNSET = object()

#: Sentinel meaning "every native level" -- the whole water column, as distinct from
#: an explicit depth list (which invents fixed levels via
#: :func:`ocean_metrics.roms.to_depth`) or a band (which needs its own ``min``/``max``).
#: An unset vertical select already means this in :func:`_prepare` (nothing is
#: reduced unless asked for), so this sentinel matters only for the *compare* lane,
#: whose own default is :data:`SURFACE` — writing ``select={"depth": "column"}``
#: explicitly is how a comparison reaches the whole column instead, without first
#: knowing the local water depth to hand :data:`is_depth_band` an upper bound. See
#: :func:`_prepare`, which routes both spellings to an unbounded
#: :func:`~ocean_metrics.roms.depth_band`, keeping every native s-level standing.
COLUMN = "column"

#: The ``select`` key that says how a lane's depths are referenced: a dict of
#: ``origin`` (``"surface"``/``"fixed"``), ``datum_z_m`` and ``support`` -- or just the
#: origin as a string -- overriding what the source's own catalog entry says
#: (:mod:`ocean_metrics.depth_convention`). Per lane like any select entry (a
#: ``{"test", "reference"}`` pair-spec may give each side its own), and never an
#: *axis*: :func:`_prepare` pops it before any select is applied, so it can neither
#: match a dimension nor draw the "matched no axis" warning.
DEPTH_ORIGIN_KEY = "depth_origin"


#: CF featureTypes whose data is a *place*, not a field: one position, a time axis, and
#: nothing to draw a map of. A comparison against one of these keeps its time axis and
#: draws as lines (the ``series`` family) — which is what "featureType drives the plot
#: recipe" means in practice for the non-gridded half of the catalog.
#:
#: ``profile``, ``timeSeriesProfile`` and ``trajectory`` are deliberately absent:
#: ``trajectory`` needs its own recipe (a position that moves, so one sampling point is
#: wrong for it) and inferring "series" for it would draw something plausible and
#: wrong; the other two have their own recipe now (see :data:`PROFILE_FEATURE_TYPES`
#: and :func:`_implied_over`).
POINT_FEATURE_TYPES = frozenset({"timeSeries", "point", "station"})

#: CF featureTypes whose data is a *place through depth*: one position, a vertical
#: axis, and (for ``timeSeriesProfile``) a time axis too. A comparison against
#: ``profile`` unambiguously keeps depth -- the featureType's own definition
#: (:func:`ocean_metrics.build.guess_feature_type`) is "fixed point, Z, no T". A
#: ``timeSeriesProfile`` reference carries *both* axes, so which one a comparison
#: keeps is read off the caller's own select/aggregate instead (see
#: :func:`_implied_over`) rather than guessed from the featureType alone.
PROFILE_FEATURE_TYPES = frozenset({"profile", "timeSeriesProfile"})


#: CF featureTypes whose catalog metadata already names a place worth cropping the
#: *test* lane to before it is read -- see :meth:`Comparison._reference_narrowing`.
#: A superset of :data:`POINT_FEATURE_TYPES`: unlike the plot-recipe question that set
#: answers (does this reference leave an axis for a line?), this one only asks
#: whether the reference's own position is knowable read-free from its catalog entry,
#: which is also true of a profile (one lon/lat, a depth axis instead of a line) and a
#: trajectory (a bounding box rather than a point, but still a real spatial extent
#: worth handing to the test lane's own crop). Narrowing from this set never implies
#: anything about ``over`` -- whatever :func:`_implied_over` decides for a given
#: featureType (``"Z"`` for a profile, ``None`` for a trajectory) stays exactly what
#: it would be without this set in the picture; this only changes how much of the
#: test gets read.
NARROWING_FEATURE_TYPES = frozenset(
    {"timeSeries", "point", "station", "profile", "timeSeriesProfile", "trajectory"}
)

#: featureTypes a table is read as (stations, casts, tracks): never a climatology, so
#: :meth:`Comparison._follow_steps` does not open them to look.
_TABULAR_FEATURES = NARROWING_FEATURE_TYPES | {"trajectoryProfile"}

#: featureTypes a fixed instrument reports at -- one lon/lat *and* one depth, unlike
#: a profile (one lon/lat, a whole column) or a ``timeSeriesProfile``/
#: ``trajectoryProfile`` (more than one candidate vertical reading). Used by
#: :func:`_station_depth_from_metadata` to decide whether a reference's own
#: ``geospatial_vertical_*`` names the one depth to compare the model at, rather
#: than the model's default surface.
_FIXED_STATION_FEATURE_TYPES = frozenset({"timeSeries", "point", "station"})

#: featureTypes whose real data always sits at one recoverable lon/lat --
#: :data:`POINT_FEATURE_TYPES` and :data:`PROFILE_FEATURE_TYPES` together,
#: deliberately excluding ``trajectory``/``trajectoryProfile`` (a moving
#: platform legitimately has no single position) and ``grid`` (never had one).
#: Used by :func:`_is_stale_positionless_station` to scope a cache-validity
#: check to exactly the featureTypes where "no position" is itself evidence of
#: a problem, not a normal reading.
_SINGLE_POSITION_FEATURE_TYPES = POINT_FEATURE_TYPES | PROFILE_FEATURE_TYPES


def _feature_type(source: str) -> str | None:
    """Return a source's catalog featureType, or ``None`` if it is unresolvable."""
    from ocean_metrics.catalog import resolve

    try:
        return resolve(source).metadata.get("featureType")
    except KeyError:
        return None


def _is_stale_positionless_station(da, meta: dict[str, Any]) -> bool:
    """Whether a cached lane is a fixed-position station with no position at all.

    Read on every :func:`prepare_source` cache *hit*, not baked into the key: a
    prepared lane for one of :data:`_SINGLE_POSITION_FEATURE_TYPES` (a mooring,
    a repeat-visit profile) always has a recoverable lon/lat once read fresh --
    :func:`ocean_metrics.sources.read`'s singleton-horizontal squeeze sees to
    that. An entry written *before* that squeeze existed has none, and a warm
    cache would otherwise go on serving it forever, even though a fresh read of
    the same source draws fine (see :meth:`ocean_metrics.field.Field.plot`'s own
    diagnostic for the failure this produces downstream).

    Scoped to that feature-type set on purpose: a ``trajectory``'s lon/lat
    legitimately varies with no single position to find, and a ``grid`` never
    had one, so :func:`~ocean_metrics.align.point_of` returning ``None`` for
    either is the ordinary reading, not evidence of a stale entry -- checking
    every cache hit this way would otherwise recompute those every time.
    """
    feature_type = str(meta.get("featureType") or "")
    if feature_type not in _SINGLE_POSITION_FEATURE_TYPES:
        return False
    from ocean_metrics.align import point_of

    return point_of(da) is None


def _is_stale_pathless_section(obj) -> bool:
    """Whether a cached section lane (or aligned section) lacks its path coordinates.

    A section built before :func:`ocean_metrics.transect.sample_along` kept the
    requested path (``path_lon``/``path_lat``) measured its along-path distance
    between *snapped* cells and collapsed a run of requests to the run's first
    point, which on a coarse source sampled along a cell boundary flips between
    rows and inflates the section several-fold. Like
    :func:`_is_stale_positionless_station`, read on every cache hit rather than
    baked into the key (and without bumping ``cache._FORMAT_VERSION``, which would
    orphan every unrelated entry): anything with an ``along`` dimension but no
    ``path_lon`` is such an entry, and is discarded and recomputed. Every section
    made since carries the coordinate, a slab or a grid-aligned slice included
    (:func:`ocean_metrics.transect._attach_along_coord`), so a fresh result never
    trips this.
    """
    from ocean_metrics.align import ALONG_DIM

    return ALONG_DIM in obj.dims and "path_lon" not in obj.coords


def _is_climatology(source: str) -> bool:
    """Whether a source's catalog entry marks it a climatology.

    ``False`` if the source is unresolvable.
    """
    from ocean_metrics.catalog import resolve

    try:
        return bool(resolve(source).metadata.get("climatology"))
    except KeyError:
        return False


def _collapses_vertical(select: dict[str, Any], agg: dict[str, Any] | None) -> bool:
    """Whether select/agg narrows depth to one value rather than keeping an axis.

    Mirrors :func:`_collapses_time`, one axis over. An explicit scalar depth (a
    number, or the unset default of :data:`SURFACE`) collapses on its own; a band,
    a level list, or :data:`COLUMN` survive unless the vertical aggregate reduces
    them (a ``groupby``/``resample`` keeps an axis, exactly as it does for time).
    """
    depth = next((select[k] for k in _VERTICAL_KEYS if k in select), None)
    if not (
        is_depth_band(depth)
        or isinstance(depth, list | tuple)
        or is_column_request(depth)
    ):
        return True
    from ocean_metrics.operators import final_step

    agg = agg or {}
    for key in _ANY_VERTICAL_KEYS:
        if key not in agg:
            continue
        spec = final_step(agg[key])
        if isinstance(spec, dict) and ("groupby" in spec or "resample" in spec):
            return False
        return True
    return False


def _is_time_mask(value: Any) -> bool:
    """Whether a time ``select`` value is a season/months mask.

    ``{"season": "MAM"}`` or ``{"months": [3, 4, 5]}``, optionally carrying a
    ``min``/``max`` year window --
    :func:`ocean_metrics.operators.select` applies the window, then keeps every sample
    whose month is in the set. It is a *subset* of the time axis (the axis stays, so
    pairs remain a series), never a collapse to one instant; and it is not the
    top-level ``select={"season": ...}`` key, which picks one group off a season axis
    an *aggregate* created.
    """
    return isinstance(value, dict) and ("season" in value or "months" in value)


def _time_collapsed(select: dict[str, Any], agg: dict[str, Any] | None) -> bool:
    """Whether select/agg narrows time to one instant rather than keeping an axis.

    :func:`_collapses_time` alone only reads ``agg`` -- right for
    :meth:`Comparison._point_select_implies_time`, where a *point* select already
    settled the horizontal question and only the aggregate could still undo the
    time axis on top of it. Here neither axis is settled yet, so a bare scalar
    ``select={"time": "2015-06-15"}`` -- the natural way to ask for a cast at one
    instant -- has to count on its own; a range or a list keeps the axis, mirroring
    :func:`_collapses_vertical`'s identical band/list-survives reading.

    A scalar ``select={"season": "JJA"}`` counts the same way, whatever else
    ``select``/``agg`` say about the underlying time window: it is the deferred
    select :func:`compare`'s season fan (or a hand-written one) applies against
    the axis a ``{"groupby": "season"}`` aggregate created, narrowing that axis
    back down to one group -- exactly as reduced as a scalar time instant.

    ``select={"time": {"season": "MAM"}}`` (or ``{"months": [3, 4, 5]}``, optionally
    with a ``min``/``max`` year window) is the opposite: a *mask* that keeps every
    sample falling in those months, so it narrows the time axis without collapsing
    it (:func:`_is_time_mask`) -- the comparison keeps a series.
    """
    if isinstance(select.get("season"), str):
        return True
    for key in _TIME_KEYS:
        if key not in select:
            continue
        value = select[key]
        if _is_time_mask(value):
            # A season/months mask keeps every sample in those months -- a subset
            # of the time axis, not a single instant (see _is_time_mask).
            break
        if isinstance(value, dict) and {"min", "max"} <= set(value):
            break
        if isinstance(value, list | tuple):
            break
        return True
    return _collapses_time(agg)


def _implied_over(
    reference: str, select: dict[str, Any], agg: dict[str, Any] | None
) -> tuple[str | None, str]:
    """Return ``(over, why)`` — the axis a reference's featureType asks to keep.

    The featureType decides the recipe, as the README has promised since the beginning:
    a ``timeSeries`` reference has one position and a time axis, so time is the axis
    that survives and the comparison is a line plot rather than a map. A ``profile``
    reference is the vertical analogue -- by the featureType's own definition it has
    no time axis at all, so depth is the one to keep, unambiguously.

    A ``timeSeriesProfile`` reference carries both axes, so the featureType alone
    cannot say which one a comparison should keep -- that is read off ``select``/
    ``agg`` instead (:func:`_collapses_time`/:func:`_collapses_vertical`, the
    reference's own side): narrowing depth to one value keeps time (the familiar
    mooring-at-a-depth reading), narrowing time to one value keeps depth (a cast at
    an instant). Neither narrowed is genuinely ambiguous too, but not the same way
    *both* narrowed is: with no axis pinned at all, every ``(time, depth)`` pair the
    station sampled is worth keeping and pooling into one metric, rather than
    guessing which single axis to draw -- see :data:`ocean_metrics.align.
    TIME_DEPTH_OVER`, the sentinel this returns for exactly that case. Both
    genuinely narrowed (a single instant *and* a single level) is left unset --
    :func:`_require_reduced`'s own error already names ``over=`` as the way out,
    and guessing wrong here would draw something plausible and wrong.

    Returning the *reason* alongside is the point — the choice is then recorded on
    the aligned result (``family_reason``), so a family that surprises someone can
    be traced to what decided it rather than guessed at.
    """
    feature = _feature_type(reference)
    if feature in POINT_FEATURE_TYPES:
        return "time", f"the reference's featureType is {feature!r}"
    if feature == "profile":
        return "Z", f"the reference's featureType is {feature!r}"
    if feature == "timeSeriesProfile":
        vertical_collapsed = _collapses_vertical(select, agg)
        time_collapsed = _time_collapsed(select, agg)
        climatology = _time_is_climatology(agg)
        depth_named = any(k in select for k in _VERTICAL_KEYS)
        if (
            climatology
            and not time_collapsed
            and not (depth_named and vertical_collapsed)
        ):
            # groupby/resample *folds* the raw record into bins (a month, a season) --
            # categorically different from a bare, un-reduced time axis (the genuinely
            # ambiguous case below). Each bin is a full profile once depth is not
            # separately pinned to one level, so depth is unambiguously the axis kept,
            # faceted by the bins -- the same reading a scalar-season fan already gets
            # below, one step earlier (before that fan has narrowed the climatology to
            # one bin).
            return "Z", (
                f"the reference's featureType is {feature!r} and its time is folded "
                "into a climatology (groupby/resample), so a profile is kept per bin"
            )
        if vertical_collapsed and not time_collapsed:
            return "time", (
                f"the reference's featureType is {feature!r} and its depth is "
                "narrowed to one value, so the time axis is kept"
            )
        if time_collapsed and not vertical_collapsed:
            return "Z", (
                f"the reference's featureType is {feature!r} and its time is "
                "narrowed to one value, so the depth axis is kept"
            )
        if not time_collapsed and not vertical_collapsed:
            # Neither axis is narrowed at all -- the bare-call shape om.compare()
            # routes to _profile_depth_plan's "stand up the reference's own depth
            # column" branch (see _is_profile_reference's both_standing=). By the
            # time this runs against compare()'s own fanned select, depth already
            # carries that column as a list (not the surface sentinel), which is
            # exactly what makes vertical_collapsed False here -- a direct
            # Comparison(...) call with a genuinely empty select never reaches this
            # branch, since _collapses_vertical reads "no depth key at all" as
            # collapsed (see its own docstring).
            from ocean_metrics.align import TIME_DEPTH_OVER

            return TIME_DEPTH_OVER, (
                f"the reference's featureType is {feature!r}, which carries both a "
                "time and a depth axis, and neither select= nor aggregate= narrows "
                "either one, so every (time, depth) pair it sampled is kept and "
                "pooled into one metric"
            )
        return None, (
            f"the reference's featureType is {feature!r}, which carries both a "
            "time and a depth axis, each narrowed to a single value -- there is no "
            "axis left to keep, so name over= to say what a comparison of two "
            "single values should look like"
        )
    if feature in ("trajectory", "trajectoryProfile"):
        return None, (
            f"the reference's featureType is {feature!r} -- a moving platform has "
            "no single recipe to keep an axis by, so name over= explicitly (or, for a "
            "trajectoryProfile with identified casts (casts=), let om.compare() "
            "compare it as one transect, or its casts one by one, each a profile)"
        )
    return None, "the reference is gridded"


#: Spec key spellings :func:`_collapses_time` recognizes as naming the time axis --
#: matches how a ``select``/``aggregate`` spec is actually written (see
#: :func:`ocean_metrics.operators.resolve_dim`'s ``_CF_AXES``), not every fallback name
#: :func:`ocean_metrics.cf.find_coord` would also accept, since this check runs before
#: any data is read and has no dataset to resolve a raw dim name like ``ocean_time``
#: against.
_TIME_KEYS = frozenset({"time", "T"})


def _collapses_time(agg: dict[str, Any] | None) -> bool:
    """Whether ``agg`` reduces time to a single value rather than keeping an axis.

    A plain reducer (``"mean"``, or ``{"reduce": "mean"}`` with neither ``groupby``
    nor ``resample``) collapses time to one number per position, leaving nothing
    for a line to be drawn along -- a select that narrows the reference to a place
    should not imply ``over="time"`` on top of that (see
    :meth:`Comparison._point_select_implies_time`). ``groupby``/``resample`` both
    *keep* an axis instead (a climatology, or consecutive periods -- see
    :func:`ocean_metrics.operators.aggregate`), so neither disables the inference the
    mooring recipe already depends on.

    An axis may take a *chain* of steps (``[{"groupby": "month", "reduce": "mean"},
    "var"]``); the chain's last step decides what is left, so it is read through
    :func:`ocean_metrics.operators.final_step` -- the example above ends in a plain
    reduction and so collapses time, whatever the fold before it did.
    """
    from ocean_metrics.operators import final_step

    agg = agg or {}
    for key in _TIME_KEYS:
        if key not in agg:
            continue
        spec = final_step(agg[key])
        if isinstance(spec, dict) and ("groupby" in spec or "resample" in spec):
            return False
        return True
    return False


def _time_is_climatology(agg: dict[str, Any] | None) -> bool:
    """Whether ``agg`` folds the time axis into bins rather than reducing it away.

    The positive counterpart of :func:`_collapses_time`'s own ``groupby``/
    ``resample`` carve-out: those *keep* an axis (a ``month``/``season`` label, or
    consecutive periods), and this names exactly that case -- a climatology,
    specifically -- for callers (:func:`_implied_over`, :func:`_is_profile_reference`)
    that need to tell it apart from a bare, un-reduced standing time axis (no
    aggregate at all, or a plain reducer that has not yet run). Both leave
    :func:`_collapses_time` and :func:`_time_collapsed` reporting time as "not
    collapsed", but only a fold gives each bin its own well-defined depth axis --
    an un-reduced axis has no bins to facet by yet, and is left ambiguous.

    A chain is read by its *last* step (:func:`ocean_metrics.operators.final_step`):
    ``[{"groupby": "month", "reduce": "mean"}, "var"]`` folds time into months
    only on the way to a single variance, so nothing is left to facet by and this
    is ``False`` (its :func:`_collapses_time` is ``True``); ``[{"resample": "1D",
    "reduce": "max"}, {"groupby": "month", "reduce": "mean"}]`` ends in a fold and
    is ``True``. Every caller pairs this with :func:`_collapses_time`, and the two
    never both hold for one spec.
    """
    from ocean_metrics.operators import final_step

    agg = agg or {}
    for key in _TIME_KEYS:
        spec = final_step(agg[key]) if key in agg else None
        if isinstance(spec, dict) and ("groupby" in spec or "resample" in spec):
            return True
    return False


def _outline_of(source: str, convention: str | None = None) -> np.ndarray | None:
    """Return the source's true grid-edge outline as an ``(N, 2)`` ``[lon, lat]`` ring.

    Reads the ``domain_outline`` a curvilinear source's catalog entry carries (written
    by :mod:`ocean_metrics.build` from the actual grid, native lon values — see
    ``ocean_metrics.align.perimeter_of``), and re-expresses it in ``convention``
    (``"0-360"``/``"-180-180"``) so it lands on the same longitude axis the comparison
    is plotted on. ``None`` (the default) picks whichever convention keeps the ring
    contiguous, the same rule :func:`_domain_of` uses for a bbox. Returns ``None`` when
    the source is unresolvable, declares no outline (a rectilinear grid, or a catalog
    built before this key existed — :func:`_domain_of`'s bbox is the fallback then), or
    the value is malformed.
    """
    from ocean_metrics.catalog import resolve

    try:
        meta = resolve(source).metadata
    except KeyError:
        return None
    raw = meta.get("domain_outline")
    if not raw:
        return None
    try:
        ring = np.asarray(raw, dtype="float64")
    except (TypeError, ValueError):
        return None
    if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 3:
        return None
    ring = ring.copy()
    # Re-unwrap defensively (the stored ring was already unwrapped when built, but a
    # round trip through YAML/user-editing offers no guarantee) before re-grounding it
    # in the requested convention.
    ring[:, 0] = np.unwrap(ring[:, 0], period=360.0)
    lon_min, lon_max = float(ring[:, 0].min()), float(ring[:, 0].max())
    wrapped_min = ((lon_min + 180) % 360) - 180
    wrapped_max = ((lon_max + 180) % 360) - 180
    # ±180 wraps each end independently; if that keeps them ordered, both ends fell in
    # the same 360-cycle and one shift re-grounds the whole (already contiguous) ring.
    # If it doesn't, ±180 would split the ring at its own seam — the case _domain_of
    # keeps in 0-360 for the same reason (see its docstring) — so ground there instead.
    splits_at_180 = wrapped_min > wrapped_max
    if convention is None:
        convention = "0-360" if splits_at_180 else "-180-180"
    if convention == "-180-180" and not splits_at_180:
        shift = wrapped_min - lon_min
    else:
        shift = -360.0 * np.floor(lon_min / 360.0)
    ring[:, 0] += shift
    return ring


def _fill_missing_positions(values: Any) -> np.ndarray:
    """``values`` (one coordinate along a path) with its NaNs interpolated linearly.

    Interpolated by column index between the nearest finite neighbours and held at
    the nearest finite value past either end. The finite values are unwrapped
    (period 360) for the interpolation, so a gap straddling the antimeridian
    interpolates through it rather than the long way round -- harmless for a
    latitude, which never jumps that far -- and only the missing entries are
    replaced (the sampler wraps positions into the grid's convention itself).
    Returned unchanged when nothing is missing, and all-NaN when nothing at all is
    finite (the caller's path validation then names it).
    """
    arr = np.asarray(values, dtype="float64")
    missing = ~np.isfinite(arr)
    if not missing.any() or missing.all():
        return arr
    index = np.arange(arr.size)
    unwrapped = np.unwrap(arr[~missing], period=360.0)
    filled = arr.copy()
    filled[missing] = np.interp(index[missing], index[~missing], unwrapped)
    return filled


def _domain_of(source: str) -> tuple[float, float, float, float] | None:
    """Return ``(lon_min, lat_min, lon_max, lat_max)`` for a source's catalog extent.

    Used to draw the model-domain outline on a map (as in Abigale Wyatt's
    ``Obs_comparisons.ipynb``) without the caller having to know or repeat the model's
    bounding box — the fallback when the source has no :func:`_outline_of` ring (a
    rectilinear grid, whose bbox already *is* its perimeter, or an entry built before
    ``domain_outline`` existed). Returns ``None`` if the source is unresolvable or the
    catalog entry doesn't declare a geospatial extent, in which case no box is drawn.
    """
    from ocean_metrics.catalog import resolve

    try:
        meta = resolve(source).metadata
    except KeyError:
        return None
    keys = (
        "geospatial_lon_min",
        "geospatial_lat_min",
        "geospatial_lon_max",
        "geospatial_lat_max",
    )
    lon_min, lat_min, lon_max, lat_max = (meta.get(k) for k in keys)
    if None in (lon_min, lat_min, lon_max, lat_max):
        return None
    lon_min, lon_max = float(lon_min), float(lon_max)
    # Catalogs may declare 0-360 (ROMS' native convention, and a gridded climatology
    # like GLODAP's 20.5..379.5 cell centers); maps are usually drawn in ±180, so
    # normalize — but wrapping each endpoint independently only works when the span
    # itself survives the wrap. A globe-spanning source (span >= 359, same threshold
    # ocean_metrics.catalog._bbox_overlaps and plot.locations._normalized_geometry use)
    # wraps to a near-zero-width sliver instead of the whole world, so it is
    # short-circuited here first. Otherwise the span is preserved explicitly — shift
    # lon_min into ±180 and add the original span back on — rather than wrapping
    # lon_max on its own, which is what silently collapsed the globe-spanning case
    # and is the same trap _bbox_overlaps' docstring warns about. A box that still
    # straddles the antimeridian after that (lon_min > 180 - span, i.e. the shifted
    # upper bound would exceed 180) stays in 0-360 instead, matching the convention
    # align() resolves for the same domain's data (see
    # ocean_metrics.align.natural_convention).
    span = lon_max - lon_min
    if span >= 359.0:
        lon_min, lon_max = -180.0, 180.0
    else:
        lo = ((lon_min + 180.0) % 360.0) - 180.0
        if lo + span > 180.0:
            lo = lon_min % 360.0
        lon_min, lon_max = lo, lo + span
    return lon_min, lat_min, lon_max, lat_max


#: Padding applied to each end of a catalog-derived time window, in days. Mirrors why
#: :func:`ocean_metrics.align.time_span_of` pads a prepared lane by one step: matching at
#: the very edge of the record needs a candidate just past it, and the record's own
#: cadence is not knowable without reading it -- one day comfortably covers every
#: mooring/profile cadence this package has seen, from sub-hourly to monthly.
_TIME_COVERAGE_PAD_DAYS = 1.0


def _time_coverage_of(source: str) -> tuple[Any, Any] | None:
    """Return ``(start, stop)`` for a source's catalog-declared time coverage.

    Read-free, the same contract as :func:`_domain_of`: used to crop the *test* lane
    to the reference's own record before it is read (see
    :meth:`Comparison._reference_narrowing`), not to crop the reference itself -- the
    reference already carries its record; this exists only to keep from reading a
    test lane's whole time axis when a fixed-position reference only ever asks about
    a few months of it.

    Two keys carry this, and they disagree in one way worth preferring correctly:
    an ERDDAP tabledap entry's own ``minTime``/``maxTime`` (from ``intake_erddap``'s
    ``allDatasets`` metadata) are full timestamps, while every entry's
    ``time_coverage_start``/``time_coverage_end`` (written by
    :mod:`ocean_metrics.build`) are truncated to a bare date. Preferring ``minTime``/
    ``maxTime`` when present avoids padding away precision that was never lost;
    falling back to the truncated pair when they are absent (non-ERDDAP sources)
    still works, with the day-level uncertainty covered by
    :data:`_TIME_COVERAGE_PAD_DAYS` on top of the truncation itself -- a record
    ending at 18:00 on its last declared date must not be cropped off at midnight.

    Returns ``None`` when the source is unresolvable, declares neither pair, or
    either value fails to parse -- a hand-edited or stale catalog entry should leave
    the test lane unnarrowed rather than fail the comparison outright.
    """
    import pandas as pd

    from ocean_metrics.catalog import resolve

    try:
        meta = resolve(source).metadata
    except KeyError:
        return None
    start, stop = meta.get("minTime"), meta.get("maxTime")
    if start is None or stop is None:
        start, stop = meta.get("time_coverage_start"), meta.get("time_coverage_end")
    if start is None or stop is None:
        return None
    try:
        start, stop = pd.Timestamp(start), pd.Timestamp(stop)
    except (TypeError, ValueError):
        return None
    pad = pd.Timedelta(days=_TIME_COVERAGE_PAD_DAYS)
    return start - pad, stop + pad


def _both_lanes_reduce_time(aggregate: Any) -> bool:
    """Whether *both* lanes' aggregates reduce the time axis away.

    Each lane's own aggregate is read (:func:`aggregate_for` -- a shared spec, or a
    ``{"test": ..., "reference": ...}`` pair-spec) with :func:`_collapses_time`, so a
    chain is judged by its last step and a ``groupby``/``resample`` fold, which keeps
    a time axis, does not count. One lane reducing time and the other not is
    ``False``: that pair still compares a time axis against a time axis.
    """
    return all(
        _collapses_time(aggregate_for(aggregate, role))
        for role in ("test", "reference")
    )


def _reduces_horizontal(agg: dict[str, Any] | None) -> bool:
    """Whether ``agg`` names a longitude and/or latitude reduction at all.

    A domain mean (``{"lon": "mean", "lat": "mean"}``) or a band mean (one of the
    two) leaves the lane with no horizontal extent of its own to read: the
    coordinates that survive are the one centroid, or the band's midpoint. Any key
    spelling :func:`ocean_metrics.operators.aggregate` accepts for a horizontal axis
    counts, whatever the reduction -- the question is only whether the prepared lane's
    own lon/lat still describe where its data came from (they do not), so
    :meth:`Comparison.align` reads the pre-aggregation extent instead
    (:meth:`Comparison._test_extent_before_aggregation`).
    """
    from ocean_metrics import operators

    horizontal = operators._POINT_LON_KEYS | operators._POINT_LAT_KEYS
    return any(key in (agg or {}) for key in horizontal)


def _provably_disjoint_axes(
    test: str, reference: str, *, time_reduced: bool = False
) -> list[str]:
    """The axes ("space", "time") on which two sources' declared extents never meet.

    Read-free -- :func:`ocean_metrics.catalog.overlap` over both entries' catalog
    metadata -- and conservative the same way: an axis either side leaves
    undeclared is *unknown*, never disjoint (:class:`~ocean_metrics.catalog.Overlap`'s
    own "unknown, not a no" contract). One exemption on top: a source whose entry
    is marked ``climatology`` is never disjoint *in time*, whatever span its entry
    declares -- a climatology's calendar is a labelling convention, not a record
    (WOA's ``"months since 1965-01-01"``; :func:`ocean_metrics.align.subset_to_time`
    refuses to crop one away for the same reason), so a declared-span mismatch
    against one is a false alarm, not a provable miss. Space still disqualifies
    either way. ``time_reduced=True`` (both lanes' aggregates reduce time away --
    :func:`_both_lanes_reduce_time`) extends the same exemption to any pair: two
    time-reduced states, say two runs' initial conditions each averaged over its own
    snapshot, are compared at no shared date, so their dates need not meet.

    Shared by :meth:`Comparison._warn_if_no_overlap` (a warning, for a directly
    built :class:`Comparison`) and :func:`compare`'s fan-out (a read-free skip,
    before the pair costs a model read).
    """
    from ocean_metrics.catalog import overlap

    ov = overlap(test, reference)
    bad = [axis for axis, ok in (("space", ov.space), ("time", ov.time)) if ok is False]
    if "time" in bad and (
        time_reduced or _is_climatology(test) or _is_climatology(reference)
    ):
        bad.remove("time")
    return bad


def as_select(select: Any) -> dict[str, Any]:
    """Return ``select`` as a dict, refusing anything else with a usable message.

    ``select="surface"`` is the natural slip, because that is very nearly how
    :func:`compare` spells it (``depths=("surface",)``) and because "surface" reads
    like a complete thought on its own. Passing it to ``dict()`` raises "dictionary
    update sequence element #0 has length 1; 2 is required", which names neither the
    parameter at fault nor the spelling that works — and it is raised from the
    constructor, so there is no traceback line pointing at ``select`` either.
    """
    if select is None:
        return {}
    if isinstance(select, dict):
        return dict(select)
    raise TypeError(
        f"select must be a dict of axis -> selection, got {select!r}. "
        f'Did you mean select={{"depth": {select!r}}}? '
        'Other axes take the same form: {"time": "2012-01"}, '
        '{"lat": {"min": 20, "max": 30}}.'
    )


def _is_latest(value: Any) -> bool:
    return isinstance(value, str) and value == "latest"


def _resolve_latest(select: dict[str, Any], source: Any) -> dict[str, Any]:
    """Replace a ``"latest"`` time entry in ``select`` with ``source``'s newest step.

    The shorthand suites already spell as ``time: latest``, resolved the same way --
    against the source's own native time axis, to the ISO string of its last step --
    so an API call and a suite page keying the same run agree. It has to be a
    concrete instant *before* anything keys on ``select``: the on-disk cache hashes it
    as written, so a literal ``"latest"`` (or a position like ``{"index": -1}``) would
    keep serving the old last step after the run gained a new one, and labels would
    name the word rather than the date. Resolved this way, a run that has not moved
    hits the cache and one that has is a new key.

    ``select`` comes back untouched, with no source read, when it has no ``"latest"``.
    """
    from ocean_metrics.sources import _TIME_KEYS

    keys = [k for k in _TIME_KEYS if _is_latest(select.get(k))]
    if not keys:
        return select
    import pandas as pd
    import xarray as xr

    from ocean_metrics import extrema

    index = extrema._native_time_index(source)
    if not isinstance(index, pd.DatetimeIndex | xr.CFTimeIndex):
        raise ValueError(
            f"{source!r}'s time axis is not a decoded calendar axis"
            f"{f' ({type(index).__name__})' if index is not None else ''}, so "
            "'latest' has no newest step to name. This is usually a climatology "
            "read with decode_times=False -- select its own numeric time value "
            "instead."
        )
    latest = index[-1].isoformat()
    return {**select, **dict.fromkeys(keys, latest)}


def _resolve_latest_lanes(select: dict[str, Any], test: Any) -> dict[str, Any]:
    """:func:`_resolve_latest` for a Comparison's already-normalized ``select``.

    ``"latest"`` names the newest step of the *test* source: a flat select gives both
    lanes that one instant (the reference snaps to its nearest step, as it does for any
    instant), and a pair-spec resolves its test side. A reference-side ``"latest"`` is
    refused rather than guessed at -- a reference is usually an observational product
    with no run to be "latest" of.
    """
    if not is_pair_spec(select):
        return _resolve_latest(select, test)
    from ocean_metrics.sources import _TIME_KEYS

    if any(_is_latest(select["reference"].get(k)) for k in _TIME_KEYS):
        raise ValueError(
            "select['reference'] cannot use time: 'latest' -- it names the newest "
            "step of the test source. Give the reference an explicit date, or use "
            "select={'test': {'time': 'latest'}, ...} to resolve only the test side."
        )
    return {**select, "test": _resolve_latest(select["test"], test)}


def is_depth_band(depth: Any) -> bool:
    """Report whether ``depth`` asks for an average over a band rather than a level.

    ``{"min": 0, "max": 10}`` — the YAML-friendly spelling of a range, since YAML has
    no slice literal. A band is a layer *average*, not interpolated: see
    :func:`ocean_metrics.roms.depth_average`. ``{"min": 0, "max": 10, "average": False}``
    is still a band by this test but keeps the observations' own levels inside it
    instead of averaging them (:func:`band_keeps_levels`) -- station data compared from
    saved pairs only, e.g. to pool every observed level in the layer as its own sample.
    """
    return isinstance(depth, dict) and {"min", "max"} <= set(depth)


def band_keeps_levels(depth: Any) -> bool:
    """Report whether ``depth`` is a band that keeps the observed levels unaveraged.

    ``{"min": 0, "max": 5, "average": False}``: every observed level inside the band
    stands as its own sample, rather than the layer being averaged (the default, and
    what ``"average": True`` spells out). Only station references (casts, bottles,
    ADCPs, moorings) compared from saved pairs can answer it
    (:func:`ocean_metrics.pairs.derive`); anywhere else it is refused
    (:func:`_require_averaged_bands`). A single-item list holding the band counts.
    Raises ``ValueError`` when ``average`` is not a ``bool``.
    """
    if isinstance(depth, list | tuple) and len(depth) == 1:
        depth = depth[0]
    if not is_depth_band(depth) or "average" not in depth:
        return False
    flag = depth["average"]
    if not isinstance(flag, bool):
        raise ValueError(
            f"a depth band's 'average' must be True or False, got {flag!r}: "
            '{"min": 0, "max": 5, "average": False} keeps the observed levels '
            "inside the band; leave it out (or True) to average over the band."
        )
    return not flag


def _band_items(depth: Any) -> list[dict[str, Any]]:
    """Return every depth band named by ``depth`` (a band, or a list holding some)."""
    items = list(depth) if isinstance(depth, list | tuple) else [depth]
    return [d for d in items if is_depth_band(d)]


def _any_band_keeps_levels(depth: Any) -> bool:
    """Whether ``depth`` is, or lists, at least one :func:`band_keeps_levels` band."""
    return any(band_keeps_levels(b) for b in _band_items(depth))


_KEEP_LEVELS_REFUSAL = (
    'a depth band with "average": False keeps the observations\' own levels, so it '
    "is only answerable for station data (casts, bottles, ADCPs, moorings) compared "
    "from saved pairs -- not for a gridded reference, a bare Field, or a model-only "
    "request. Drop it to average over the band, or give a list of depths to sample "
    "at specific levels."
)


def _require_averaged_bands(depth: Any) -> None:
    """Raise unless every band in ``depth`` is an average.

    The one place the lane pipeline (:func:`_prepare`, and the pre-read guard in
    :meth:`Comparison._align_pipeline`) refuses a ``"average": False`` band: a lane
    only knows how to average a layer, so a request for the observed levels is not one
    it can answer. A station compared from saved pairs never gets here -- it is derived
    first (:mod:`ocean_metrics.pairs`).
    """
    if _any_band_keeps_levels(depth):
        several = isinstance(depth, list | tuple) and len(depth) > 1
        raise ValueError(
            _KEEP_LEVELS_REFUSAL
            + (
                " (Several bands in one select are not answerable together either: "
                "om.compare(depths=[...]) compares one band at a time.)"
                if several
                else ""
            )
        )


def _validate_depth_bands(select: Any, aggregate: Any) -> None:
    """Check each lane's depth bands: ``average`` is a bool, and no vertical aggregate.

    A band that keeps the observed levels has nothing for a vertical aggregate to
    collapse -- the two ask for opposite things -- so the combination is refused up
    front, whatever the reference, instead of being quietly half-answered.
    """
    for role in ("test", "reference"):
        sel = select_for(select, role)
        agg = aggregate_for(aggregate, role) or {}
        depth = next((sel[k] for k in _VERTICAL_KEYS if k in sel), None)
        if _any_band_keeps_levels(depth) and any(k in agg for k in _VERTICAL_KEYS):
            raise ValueError(
                'a depth band with "average": False keeps the observed levels, so '
                "it cannot also be reduced by a vertical aggregate "
                f"(aggregate={agg!r}): drop one -- remove the vertical aggregate to "
                'keep the levels, or drop "average": False to average over the band.'
            )


def is_surface_request(depth: Any) -> bool:
    """Report whether ``depth`` means "surface" rather than a literal depth in metres.

    Unset (``None``) and the ``"surface"`` sentinel both mean "the model's own top
    level" (:func:`ocean_metrics.roms.surface`). A literal ``0``/``0.0`` is a real depth
    request instead — matched like any other depth via
    :func:`ocean_metrics.roms.to_depth`/``nearest_depth_levels``, in the lane's depth
    frame. Below the moving surface, depth 0 is the top half-cell and takes the top
    cell's value (finite, no warning); fixed in space it is NaN wherever the tide has
    dropped the free surface below it. Conflating the two silently hid that
    distinction; now only the explicit sentinel gets the shortcut.
    """
    return depth is None or (isinstance(depth, str) and depth.lower() == SURFACE)


def is_column_request(depth: Any) -> bool:
    """Report whether ``depth`` asks for the whole water column, native levels standing.

    ``select={"depth": "column"}`` — for the compare lane, the one way to reach
    every native s-level explicitly: its own unset default is :data:`SURFACE`, and
    a band needs its own ``min``/``max`` (which asks the caller to already know the
    local water depth). A bare :class:`~ocean_metrics.field.Field` never needs this
    spelling — an unset vertical select already keeps every level standing there.
    Model-only, like every native-level request — an observational product reports
    at its own standard levels regardless, so this sentinel means nothing to it.
    """
    return isinstance(depth, str) and depth.lower() == COLUMN


#: Reported (in labels, repr, and the metrics table) for a comparison whose variable
#: has no vertical axis at all -- a calculated diagnostic like mixed layer depth.
#: Distinct from :data:`SURFACE`, which means "the model's own top level": a real
#: vertical position a calculated field does not have, and reporting one anyway
#: (the previous default) claimed something specific and wrong about where in the
#: column the number came from.
NO_VERTICAL_AXIS = "n/a"


#: How many numeric levels a facet list still spells out one by one before this
#: collapses to a span instead. A handful of *chosen* levels (say, 2-4 depths picked
#: for facet rows) are each worth naming; a full profile (dozens of native s-levels,
#: every standard depth a climatology ships) is not -- past this count the list is
#: read as "the whole column", not as a deliberate few, and a title enumerating all
#: of them stopped being useful long before it stopped being long.
_MAX_ENUMERATED_LEVELS = 4


def _is_fixed_depth_list(depth: Any) -> bool:
    """Report whether ``depth`` is the explicit list of 2+ fixed depths a section needs.

    A list of at least two entries, each a number (metres) or the ``"surface"``
    sentinel. A scalar, a ``{"min", "max"}`` band, ``"column"`` or an absent entry
    is not: the two lanes of a section comparison share no native vertical axis, so
    the depth list is the section's whole y axis and there is nothing to default it
    from. Shared by the transect and slab validations in
    :meth:`Comparison._validate_section_request`.
    """
    return (
        isinstance(depth, list | tuple)
        and len(depth) >= 2
        and all(
            is_surface_request(d)
            or (isinstance(d, int | float) and not isinstance(d, bool))
            for d in depth
        )
    )


def _numeric_span(values: list) -> str | None:
    """``[1, 2, 3, ..., 36] -> "1–36"``, or ``None`` if not a plain numeric run.

    Only fires when every element is a bare number (no ``"surface"``, no nested
    sigma0/band dict) -- a mixed list is short enough in practice that spelling
    each element still reads fine, and collapsing it would blur genuinely
    different kinds of request into one misleading range.
    """
    if len(values) <= _MAX_ENUMERATED_LEVELS:
        return None
    if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
        return None
    return f"{min(values):g}–{max(values):g}"


def _sigma_label(value: Any) -> str:
    """Format a sigma0 request for labels/repr: ``"σ₀ = 26.5 kg/m³"``.

    A list — several isopycnals kept as facet rows — spells each element the same
    way, comma-joined, matching how :func:`_depth_label` spells a list of depths --
    unless the list runs past :data:`_MAX_ENUMERATED_LEVELS`, in which case it
    collapses to one span the same way a long depth list does.
    """
    if isinstance(value, list | tuple):
        span = _numeric_span(list(value))
        if span is not None:
            return f"σ₀ = {span} kg/m³"
        return ", ".join(_sigma_label(v) for v in value)
    return f"σ₀ = {float(value):g} kg/m³"


def _squash(value: Any) -> str:
    """Lower-case ``str(value)`` without whitespace: ``"0-5m"`` matches ``"0-5 m"``."""
    return "".join(str(value).split()).lower()


def _record_label(c: Comparison, key: str, *, squash: bool = True) -> str:
    """Return the ``depth`` or ``time`` label a metrics record shows for ``c``.

    What :meth:`ComparisonSet.sel` matches ``depth=``/``time=`` against: a band or
    window dict is spelled as its label (``"0-5 m"``, ``"JJA"``) whether or not ``c``
    is pooled, the same spelling :meth:`Comparison._record_depth_time` gives a pooled
    record.
    """
    depth, time = c._record_depth_time()
    value = depth if key == "depth" else time
    if isinstance(value, dict | list | tuple):
        value = _depth_label(value) if key == "depth" else _time_label(value)
    return _squash(value) if squash else str(value)


def _raw_record_label(c: Comparison, key: str) -> str:
    """Return ``c``'s ``depth``/``time`` label as it was before any ``relabel()``.

    Spelled as :func:`_record_label` spells it, squashed: the key a rename is stored
    under, so it keeps pointing at the same members however many times it is renamed.
    """
    depth, time = c._record_depth_time(renamed=False)
    value = depth if key == "depth" else time
    if isinstance(value, dict | list | tuple):
        value = _depth_label(value) if key == "depth" else _time_label(value)
    return _squash(value)


def _renamed(c: Any, key: str, fallback: Any) -> Any:
    """Return ``c``'s ``relabel()`` name for its ``depth``/``time``, else ``fallback``.

    For the grouping/labelling readers (:data:`_LABEL_DIMS`), so a set that has been
    relabeled is pooled, averaged and named by the new names. A comparison with
    nothing renamed (or a stand-in that has no such attribute) is untouched.
    """
    renames = getattr(c, "_relabels", None)
    if not renames or key not in renames:
        return fallback
    return renames[key].get(_raw_record_label(c, key), fallback)


def _merge_relabels(comps: list[Any]) -> dict[str, dict[str, str]]:
    """Combine the renames of several comparisons into one map (later members win)."""
    merged: dict[str, dict[str, str]] = {}
    for c in comps:
        for key, mapping in (getattr(c, "_relabels", None) or {}).items():
            merged.setdefault(key, {}).update(mapping)
    return merged


def _depth_label(depth: Any) -> str:
    """Format a depth for labels/repr: ``"surface"``, ``"0-10 m"`` or ``"<n> m"``.

    A band that keeps the observed levels (``"average": False``) reads ``"0-10 m
    levels"``, so it never collides with the averaged ``"0-10 m"``.

    A list — several levels kept as facet rows — spells each element by the same
    rules: ``["surface", 50, 100]`` reads ``"surface, 50 m, 100 m"``. But a list of
    more than :data:`_MAX_ENUMERATED_LEVELS` bare numbers -- a full profile's worth
    of native or standard levels, not a deliberate handful -- collapses to its span
    instead: ``list(range(1, 37))`` reads ``"1–36 m"``, an en dash rather than a
    band's hyphen (``"0-10 m"``, above) since this is many discrete levels, not one
    averaged slab, and the span names *only* the extremes -- it does not claim
    every metre in between was actually sampled.

    ``{"sigma0": ...}`` is the marker :func:`_selected_depth` returns for an
    isopycnal request — distinct from a depth band's ``{"min", "max"}`` — and is
    spelled through :func:`_sigma_label` instead of as a depth.
    """
    if depth == NO_VERTICAL_AXIS:
        return NO_VERTICAL_AXIS
    if isinstance(depth, dict) and "sigma0" in depth:
        return _sigma_label(depth["sigma0"])
    if is_surface_request(depth):
        return SURFACE
    if is_column_request(depth):
        return "full water column"
    if is_depth_band(depth):
        span = f"{float(depth['min']):g}-{float(depth['max']):g} m"
        # a kept-levels band never reads like the averaged layer of the same range
        return f"{span} levels" if band_keeps_levels(depth) else span
    if isinstance(depth, list | tuple):
        span = _numeric_span(list(depth))
        if span is not None:
            return f"{span} m"
        return ", ".join(_depth_label(d) for d in depth)
    return f"{float(depth):g} m"


def _hemisphere_range(lo: float, hi: float, pos: str, neg: str) -> str:
    """Format a numeric range with hemisphere letters, sharing one when possible.

    ``45, 55, "N", "S"`` reads ``"45–55°N"``: one shared letter, since the whole
    range sits in one hemisphere. ``-5, 5, "N", "S"`` reads ``"5°S–5°N"`` instead
    -- each end keeps its own letter once the range crosses zero, since one
    shared letter would misname whichever side it is not.
    """
    if (lo >= 0) == (hi >= 0):
        letter = pos if hi >= 0 else neg
        return f"{abs(lo):g}–{abs(hi):g}°{letter}"
    lo_letter = pos if lo >= 0 else neg
    hi_letter = pos if hi >= 0 else neg
    return f"{abs(lo):g}°{lo_letter}–{abs(hi):g}°{hi_letter}"


def _source_label_map(names: Iterable[Any]) -> dict[str, str]:
    """Return ``{source name: readable label}`` for every source drawn in one figure.

    :func:`ocean_metrics.catalog.source_label` spells each name for a reader, but two
    *different* sources can read alike (two entries carrying one ``label``), and a
    legend or column title that cannot tell them apart is worse than a raw name. Any
    label shared by more than one source falls back to those sources' own names.
    """
    from ocean_metrics.catalog import source_label

    labels = {str(n): source_label(n) for n in names}
    counts: dict[str, int] = {}
    for label in labels.values():
        counts[label] = counts.get(label, 0) + 1
    return {n: (label if counts[label] == 1 else n) for n, label in labels.items()}


def _region_label(bbox: Any) -> str:
    """Format a lon/lat box for labels/repr: ``"45–55°N, 165°E–155°W"``.

    Latitude first, matching :func:`ocean_metrics.plot.series._place_of`'s point
    spelling. Longitude is wrapped to ±180 for display, independently at each
    end -- which is what turns a box that straddles the antimeridian (given as,
    say, 165 to 205 in a contiguous 0-360 spelling) into the readable
    ``"165°E–155°W"`` rather than a number past 180 nobody asked for.
    ``bbox`` may be a list or a tuple: the aligned lane's cache round-trips a
    tuple through zarr as a list, and this reads either.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    lon_min = ((float(lon_min) + 180) % 360) - 180
    lon_max = ((float(lon_max) + 180) % 360) - 180
    lat_str = _hemisphere_range(float(lat_min), float(lat_max), "N", "S")
    lon_str = _hemisphere_range(lon_min, lon_max, "E", "W")
    return f"{lat_str}, {lon_str}"


def is_pair_spec(spec: Any) -> bool:
    """Report whether ``spec`` names a *different* variable per lane.

    ``{"test": <spec>, "reference": <spec>, "standard_name": ...}`` — for the case a
    plain or combination spec cannot cover: the two lanes carry the same physical
    quantity under genuinely different recipes (a model computes mixed layer depth
    from temperature and salinity; an observational climatology already ships it as
    a plain field). Requiring *both* keys, not just one, is what tells a one-sided
    typo (``{"test": ...}`` alone) apart from an ordinary combination spec, whose keys
    are combiner names (``sum``/``product``/``difference``/``ratio``) or ``calculate``
    — never ``test``/``reference`` — so there is no ambiguity between the two shapes.
    """
    return isinstance(spec, dict) and {"test", "reference"} <= spec.keys()


def _require_pair_spec(spec: dict[str, Any], kind: str = "variable") -> None:
    """Raise if ``spec`` has exactly one of ``test``/``reference`` — a likely typo.

    A dict with neither key is an ordinary combination spec and never reaches this;
    one with both is a valid pair. One alone is almost certainly a slip (typing
    ``"tests"``, or meaning to write a plain combination) and is worth naming rather
    than silently treating as a combiner key that will fail some other way downstream.

    ``kind`` names what's being validated (``"variable"``, ``"select"``,
    ``"aggregate"``) so the same check reads correctly for all three pair-specs.
    """
    have = {"test", "reference"} & spec.keys()
    if have and have != {"test", "reference"}:
        missing = ({"test", "reference"} - have).pop()
        article = "an" if kind[0] in "aeiou" else "a"
        raise ValueError(
            f"{article} {kind} pair-spec needs both 'test' and 'reference'; got "
            f"{sorted(have)} but not {missing!r}. {spec!r}"
        )


def variable_for(spec: Any, role: str) -> Any:
    """Return the spec one lane (``"test"``/``"reference"``) should resolve.

    A pair-spec's own side; any other spec, unchanged -- so every caller can go
    through this once rather than repeating the ``is_pair_spec`` check.
    """
    return spec[role] if is_pair_spec(spec) else spec


def select_for(spec: Any, role: str) -> dict[str, Any]:
    """Return the select dict one lane (``"test"``/``"reference"``) should use.

    A pair-spec's own side; any other select, unchanged. Mirrors :func:`variable_for`
    exactly, and is meant to be called on an already-normalized select (see
    :func:`_normalize_pair`, used by :class:`Comparison` and :func:`compare`) — by the
    time this runs, either side of a pair is already a plain dict, not something that
    still needs :func:`as_select`.

    The pair spelling exists for a reference whose axis cannot take the same value the
    test lane needs — a WOA climatology's undecoded, numeric ``time`` cannot be asked
    for ``"2010-01"`` the way the model's calendar time can — so ``select={"test":
    {"time": "2010-01"}, "reference": {}}`` gives each lane its own selection instead
    of the one shared dict every other axis still uses.
    """
    return spec[role] if is_pair_spec(spec) else spec


def aggregate_for(spec: Any, role: str) -> dict[str, Any] | None:
    """Return the aggregate spec one lane should use. Mirrors :func:`select_for`."""
    return spec[role] if is_pair_spec(spec) else spec


def names_transect(select: Any) -> bool:
    """Whether a select (plain or pair-spec) names a ``transect`` on any lane."""
    if is_pair_spec(select):
        return any("transect" in (select[role] or {}) for role in ("test", "reference"))
    return isinstance(select, dict) and "transect" in select


def transect_pair_problem(select: Any) -> str | None:
    """Why a pair-spec ``select`` naming a transect cannot be a section, else ``None``.

    A pair-spec that names no transect, and any plain select, is not this function's
    business (``None``). One that does is a section only when it asks a *single* path
    question of both lanes: both sides name the same transect (compared after
    :func:`ocean_metrics.transect.as_transect` normalizes it) and the same vertical
    entries (``depth``, both absent counting as equal), so the test lane is cut along
    that path and the reference sampled at the test lane's own snapped points, each
    lane's other keys (a test-only time window, say) applying to that lane alone.
    A transect on one side only, two different paths, or two different depth lists
    would be two independently-sampled paths with no along-path axis to align on --
    refused, with the message returned here. ``{"from": "reference"}`` is refused
    too: it takes its path from an ordered cast list, not from either lane's select.
    """
    if not is_pair_spec(select) or not names_transect(select):
        return None
    from ocean_metrics.transect import as_transect

    sides = {role: select[role] or {} for role in ("test", "reference")}
    same = (
        "the test and reference sides of a pair-spec select must name the same "
        "transect and the same depths (two independently-sampled paths share no "
        "along-path axis to align on, which is a follow-up, not yet built); the "
        "reference is then sampled at the test lane's own snapped points, and any "
        "other key (a time window, say) can still differ per side"
    )
    if not all("transect" in side for side in sides.values()):
        return (
            f"select={{'test': ..., 'reference': ...}} names a transect on one "
            f"side only -- {same}."
        )
    parsed = {role: as_transect(side["transect"]) for role, side in sides.items()}
    if parsed["test"] != parsed["reference"]:
        return (
            f"select={{'test': ..., 'reference': ...}} names different "
            f"transects on the two sides -- {same}."
        )
    verticals = {
        role: {k: side[k] for k in _VERTICAL_KEYS if k in side}
        for role, side in sides.items()
    }
    try:
        agree = bool(verticals["test"] == verticals["reference"])
    except ValueError:  # array-valued entries compare elementwise
        agree = False
    if not agree:
        return (
            f"select={{'test': ..., 'reference': ...}} names the same transect "
            f"but different depths on the two sides "
            f"(test={verticals['test']!r}, reference={verticals['reference']!r}) "
            f"-- {same}."
        )
    if parsed["test"]["kind"] == "from_reference":
        return (
            "select={'test': ..., 'reference': ...} with transect={'from': "
            "'reference'} is not built -- that path comes from an ordered cast "
            "list, not from either side of a pair-spec. Give one shared "
            "select={'transect': {'from': 'reference'}, ...} instead."
        )
    return None


def qc_for(spec: Any, role: str) -> Any:
    """Return the qc override one lane (``"test"``/``"reference"``) should use.

    Mirrors :func:`select_for` exactly: a pair-spec's own side (e.g.
    ``qc={"reference": {"keep": ["GOOD", "SUSPECT"]}, "test": None}``, one lane's
    policy loosened, the other left at its catalog default); any other value
    (``None``, a plain dict override, or the string ``"off"``) applies to both
    lanes unchanged. See :mod:`ocean_metrics.qc`.
    """
    return spec[role] if is_pair_spec(spec) else spec


def detide_for(spec: dict[str, Any] | None, role: str) -> dict[str, Any] | None:
    """Return one lane's own already-normalized ``detide`` request, or ``None``.

    ``spec`` is :func:`_normalize_detide`'s output -- a plain ``{"test": ...,
    "reference": ...}`` dict (never a pair-spec by :func:`is_pair_spec`'s
    definition, since ``_normalize_detide`` always returns both keys), so this is
    a lookup, not a :func:`select_for`-style branch.
    """
    return (spec or {}).get(role)


def _normalize_pair(spec: Any, kind: str, *, normalize_side=lambda x: x) -> Any:
    """Validate ``spec`` as a possible select/aggregate pair-spec, and normalize it.

    Any top-level ``test``/``reference`` key signals pair intent: both are then
    required (:func:`_require_pair_spec`) and, unlike a variable pair-spec, no other
    key is allowed alongside them -- a select/aggregate pair has nothing else to
    carry (no ``standard_name``), and there is no precedence rule in this package for
    a key floating outside the two sides, so one is refused rather than silently
    applied to one side, the other, or neither. Anything without pair intent passes
    through ``normalize_side`` as a whole, unchanged in shape.
    """
    if isinstance(spec, dict):
        _require_pair_spec(spec, kind=kind)
    if is_pair_spec(spec):
        extra = spec.keys() - {"test", "reference"}
        if extra:
            raise ValueError(
                f"a {kind} pair-spec takes only 'test' and 'reference', got extra "
                f"key(s) {sorted(extra)} -- put any axis shared by both lanes inside "
                "both sides instead."
            )
        return {
            "test": normalize_side(spec["test"]),
            "reference": normalize_side(spec["reference"]),
        }
    return normalize_side(spec)


def _normalize_subtract_mean(spec: Any) -> dict[str, bool]:
    """Validate and normalize a ``subtract_mean=`` request into a per-lane dict.

    ``None``/``False`` demeans neither lane, ``True`` both; the string ``"test"``/
    ``"reference"`` is one-lane sugar for the common case of just naming a side; and
    a dict names either or both lanes explicitly, the side left out defaulting to
    ``False``. Unlike :func:`_normalize_pair` (which :func:`_require_pair_spec`
    refuses one-sided, since a missing variable/select/aggregate side is a likely
    typo), a one-sided ``{"test": True}`` here is unambiguous — a bool has no partial
    form a typo could produce — so it is accepted rather than refused.
    """
    if spec is None or spec is False:
        return {"test": False, "reference": False}
    if spec is True:
        return {"test": True, "reference": True}
    if isinstance(spec, str):
        if spec not in ("test", "reference"):
            raise ValueError(
                "subtract_mean= as a string takes 'test' or 'reference'; got "
                f"{spec!r}. Use a dict ({{'test': True, 'reference': True}}) to "
                "demean both."
            )
        return {"test": spec == "test", "reference": spec == "reference"}
    if isinstance(spec, dict):
        extra = spec.keys() - {"test", "reference"}
        if extra:
            raise ValueError(
                f"subtract_mean= takes only 'test' and 'reference' keys, got extra "
                f"key(s) {sorted(extra)}. {spec!r}"
            )
        out = {role: spec.get(role, False) for role in ("test", "reference")}
        for role, value in out.items():
            if not isinstance(value, bool):
                raise TypeError(
                    f"subtract_mean={{...}}'s {role!r} side must be a bool; got "
                    f"{value!r}"
                )
        return out
    raise TypeError(
        "subtract_mean= takes True, False, 'test', 'reference', or a "
        f"{{'test': bool, 'reference': bool}} dict; got {spec!r}"
    )


#: PL33's own default half-amplitude period (hours) -- see ocean_metrics.detide.
_DEFAULT_DETIDE_T = 33.0


def _normalize_detide_side(value: Any) -> dict[str, Any] | None:
    """Normalize one lane's (or one :class:`~ocean_metrics.field.Field`'s) ``detide=``.

    ``None``/``False`` -> ``None`` (not detided); ``True`` -> PL33's own 33-hour
    default; a ``{"T": hours}`` dict -> that cutoff. Shared by
    :func:`_normalize_detide` (one call per lane) and :class:`~ocean_metrics.field.Field`
    (which has only the one lane to normalize).
    """
    if value is None or value is False:
        return None
    if value is True:
        return {"T": _DEFAULT_DETIDE_T, "max_gap": _max_gap_of({})}
    if isinstance(value, dict):
        extra = value.keys() - {"T", "max_gap"}
        if extra:
            raise ValueError(
                "detide=...'s spec takes only 'T' and 'max_gap'; got extra key(s) "
                f"{sorted(extra)}. {value!r}"
            )
        return {
            "T": float(value.get("T", _DEFAULT_DETIDE_T)),
            "max_gap": _max_gap_of(value),
        }
    raise TypeError(
        "detide= must be True, False, or a {'T': hours, 'max_gap': ...} dict; "
        f"got {value!r}"
    )


def _normalize_detide(spec: Any) -> dict[str, dict[str, Any] | None]:
    """Validate and normalize a :class:`Comparison`/:func:`compare` ``detide=``.

    Returned as ``{"test": {"T": <hours>} | None, "reference": {"T": <hours>} |
    None}`` -- ``None`` for a lane not asked to be detided, a ``{"T": ...}`` dict
    (:func:`ocean_metrics.detide.detide`'s own cutoff kwarg) for one that is, so
    :func:`_prepare` (which actually runs the filter) has nothing left to interpret.

    Mirrors :func:`_normalize_subtract_mean`'s shape of acceptable input --
    ``None``/``False`` detides neither lane, ``True`` both (PL33's own 33-hour
    default), the string ``"test"``/``"reference"`` just that one lane -- but adds
    two dict forms :func:`_normalize_subtract_mean` has no equivalent of, since a
    bool has nothing left to parameterize and a tidal cutoff does: a bare
    ``{"T": 72}`` (no ``"test"``/``"reference"`` key) sets one cutoff for *both*
    lanes, while ``{"test": {"T": 72}, "reference": True}`` gives each lane its own
    (or none at all, or PL33's own default).
    """
    if spec is None or spec is False:
        return {"test": None, "reference": None}
    if spec is True:
        both = _normalize_detide_side(True)
        return {"test": both, "reference": both}
    if isinstance(spec, str):
        if spec not in ("test", "reference"):
            raise ValueError(
                f"detide= as a string takes 'test' or 'reference'; got {spec!r}. "
                "Use a dict ({'test': True, 'reference': True}) to detide both."
            )
        return {
            "test": _normalize_detide_side(True) if spec == "test" else None,
            "reference": _normalize_detide_side(True) if spec == "reference" else None,
        }
    if isinstance(spec, dict):
        if spec.keys() & {"test", "reference"}:
            extra = spec.keys() - {"test", "reference"}
            if extra:
                raise ValueError(
                    "detide={'test': ..., 'reference': ...} takes only those two "
                    f"keys, got extra key(s) {sorted(extra)}. {spec!r}"
                )
            return {
                role: _normalize_detide_side(spec.get(role, False))
                for role in ("test", "reference")
            }
        # No "test"/"reference" key -- a bare {"T": ...} sets one cutoff for both
        # lanes, the dict counterpart of the plain `True` case just above.
        both = _normalize_detide_side(spec)
        return {"test": both, "reference": both}
    raise TypeError(
        "detide= takes True, False, 'test', 'reference', a {'T': hours} dict "
        "(both lanes), or a {'test': ..., 'reference': ...} pair-spec; got "
        f"{spec!r}"
    )


def _expand_derived(spec: Any) -> Any:
    """Follow a :data:`ocean_metrics.operators.DERIVED` string to what it names.

    Mirrors :func:`ocean_metrics.operators.resolve_variable`'s own expansion, so a
    check against the raw spec (e.g. whether it is a calculate-spec) sees what
    ``resolve_variable`` will actually use rather than the alias pointing at it --
    ``register_derived("mld_dt", {"calculate": "mld", ...})`` makes ``"mld_dt"`` a
    calculate-spec in every way that matters, even though it is spelled as a string.
    The ``seen`` guard is only for a pathological cyclic registration; real chains
    are at most one hop.
    """
    from ocean_metrics.operators import _expanded

    return _expanded(spec)


def _is_calculated(spec: Any) -> bool:
    """Report whether ``spec`` (or either side of a pair-spec) is a ``calculate`` spec.

    A calculated diagnostic collapses the vertical axis itself -- see the ``ValueError``
    in :func:`_prepare` -- so :func:`compare`'s depth fan-out, which otherwise defaults
    every variable to ``depths=("surface",)``, has nothing to fan over for it. A
    *layer* calculator (see :func:`ocean_metrics.operators.register_calculator`) runs
    after the depth selection instead, so it is an ordinary variable here.
    """
    from ocean_metrics import operators

    spec = _expand_derived(spec)
    if operators.layer_calculator(spec):
        return False
    if isinstance(spec, dict) and "calculate" in spec:
        return True
    if is_pair_spec(spec):
        return _is_calculated(spec["test"]) or _is_calculated(spec["reference"])
    return False


def _probe_variable(spec: Any) -> Any:
    """Return what a read-only probe should resolve: a layer calculator's inner variable.

    A probe asks whether the data is there, not for the calculator's answer, which
    only makes sense on the 2-D layer :func:`_prepare` hands it.
    """
    from ocean_metrics import operators

    layer = operators.layer_calculator(spec)
    return spec if layer is None else layer[1]


def _names_geographic_velocity(spec: Any) -> bool:
    """Report whether ``spec`` (a plain name, alias, or combination) names either of
    :data:`ocean_metrics.roms.GEOGRAPHIC_VELOCITY_NAMES`.

    Used to gate ``prepare_source``'s on-demand geographic-velocity derivation
    (windowed for a point/station lane, full-domain otherwise -- see its own
    comment) onto exactly the request that derivation exists for, and by
    ``_variable_available`` to answer the same question without deriving
    anything at all. Goes through :func:`ocean_metrics.operators.spec_names` (the
    same read-free name-resolution :func:`compare`'s own catalog pre-filtering
    uses) rather than a bare string check, so an alias (``"east_velocity"``) or a
    combination naming east/north as one of its components is caught too, not
    just the already-canonical spelling ``compare()`` itself resolves a bare
    ``variables=[...]`` entry to.
    """
    from ocean_metrics.operators import spec_names
    from ocean_metrics.roms import GEOGRAPHIC_VELOCITY_NAMES
    from ocean_metrics.vocabulary import resolve_name

    names = {n for group in spec_names(spec) for n in group}
    return any(resolve_name(n) in GEOGRAPHIC_VELOCITY_NAMES for n in names)


#: A per-``compare()``-call cache of one already-decompressed raw window per ROMS
#: test source, shared across every point-like reference that call fans over --
#: see :func:`_build_shared_slabs` (populated) and :func:`_shared_slab` (consulted,
#: from :func:`prepare_source`). Deliberately module-level rather than threaded as a
#: parameter through ``Comparison``/``align``/``_prepare_lane``/``prepare_source``:
#: every one of those already resolves its *own* nearest cell, depth and time
#: targets from whatever raw object it is handed, so a slab only ever needs to look
#: like what :func:`ocean_metrics.sources.read` would have returned -- a smaller,
#: already-loaded stand-in for the same lazy object -- for every one of those
#: per-pair steps to reproduce today's exact result. Cleared and rebuilt at the top
#: of every :func:`compare` call, and cleared again once that call has aligned every
#: pair: the key below is exact on source+qc only, so a slab left behind would answer
#: *any* later :func:`prepare_source` of the same source -- a field, a direct
#: comparison -- with this call's spatial window, time window and variables, whatever
#: that caller actually asked for. Bounded in size to whatever the call's own window
#: needed, never the model's full domain.
_SHARED_SLABS: dict[tuple[str, str], Any] = {}

#: The ``(test, reference)`` pairs whose "reference follows the test's months" line
#: :func:`compare` has already printed this call; see
#: :meth:`Comparison._announce_follow`.
_FOLLOW_SAID: set[tuple[str, str]] = set()

#: Ceiling on one shared slab's decompressed size, generous relative to
#: :data:`POINT_COLUMN_MATERIALIZE_MAX_BYTES` (that ceiling is per *pair*; this one
#: covers every point-like reference sharing a test lane at once, so a wider margin
#: is expected) -- past it, :func:`_build_shared_slabs` skips that source rather
#: than risk turning "N redundant small reads" into "one large one": every
#: consumer still works, just back on its own per-pair read, exactly as before this
#: batching existed.
SHARED_SLAB_MAX_BYTES = 2 * 1024**3


def _shared_slab_key(source: str, qc: Any) -> tuple[str, str]:
    """The exact-match key :func:`_build_shared_slabs` stores under and
    :func:`_shared_slab` looks up -- source name plus ``qc``'s own repr (``qc`` is
    typically ``None`` or a small dict, never large enough for repr to be costly).
    """
    return source, repr(qc)


def _shared_slab(source: str, qc: Any):
    """The shared raw window for ``source`` this ``compare()`` call built, or
    ``None`` if none was built (the overwhelming majority of calls: a single
    comparison, a gridded reference, a non-ROMS test, or fewer than two point-like
    references sharing it). A miss here is never a correctness concern -- the
    caller falls straight back to :func:`ocean_metrics.sources.read`.
    """
    return _SHARED_SLABS.get(_shared_slab_key(source, qc))


#: How many prepared-lane cache hits :func:`prepare_source` has served this process.
#: Read before and after a lane is prepared (:meth:`Comparison._prepare_lane`) rather
#: than returned or passed as a callback, so :func:`prepare_source`'s signature -- which
#: tests and callers stub -- is untouched. A comparison that reused a saved lane says so
#: in one line (:meth:`Comparison._report_cache_use`).
_LANE_HITS = 0


def _variables_needed(obj, variables: Sequence[Any]) -> set[str] | None:
    """Return the raw data variables ``variables`` read from ``obj``, else ``None``.

    ``None`` means "cannot tell, so all of them": the answer is a set only when *every*
    request in ``variables`` is a plain name that resolves, exactly as :func:`_prepare`
    resolves it (:func:`ocean_metrics.operators.resolve_variable`), to one data variable
    of ``obj``. A derived geographic velocity (staggered u/v and the grid angle), a
    calculator (mixed layer depth reads temperature, salinity and the whole column), a
    combination, a name that does not resolve, or one that resolves to something that
    is not a data variable each read more than they name -- or nothing :func:`_prepare`
    would not itself report -- so they keep the whole dataset standing.
    """
    import warnings

    from ocean_metrics import operators

    names: set[str] = set()
    for variable in variables:
        spec = _expand_derived(_probe_variable(_expand_derived(variable)))
        if not isinstance(spec, str) or _names_geographic_velocity(spec):
            return None
        # A probe, not the resolution of record: _prepare resolves again (and warns
        # then, once) on the narrowed dataset.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                da = operators.resolve_variable(obj, spec)
            except Exception:
                return None
        name = getattr(da, "name", None)
        if da is None or name not in obj.data_vars:
            return None
        names.add(str(name))
    return names or None


def _narrow_to_variables(
    obj, meta: dict[str, Any], variables: Sequence[Any], select=None
):
    """Return a ROMS dataset without the time-varying variables a request never reads.

    What is kept: the requested variable(s) (:func:`_variables_needed`), every variable
    with no time dimension -- the grid fields and s-coordinate parameters the vertical
    transform and the land mask read -- and the free surface, which a depth is matched
    against (:data:`_FREE_SURFACE_NAMES`). On a long lazy model each variable left in
    costs a dask graph over every one of its chunks for every crop applied to it (a
    kerchunk reference over ~225,000 one-step chunks spends minutes on that), so the
    variables a lane never touches are dropped before the first one.

    ``obj`` itself comes back whenever narrowing cannot be shown to be exact: a source
    that is not a ROMS dataset, an isopycnal request (``sigma0`` reads temperature and
    salinity as well as the field it slices), a time-less dataset, or any request
    :func:`_variables_needed` cannot name exactly. A pure optimisation -- never a
    change of value.
    """
    import xarray as xr

    from ocean_metrics.align import _time_name

    if meta.get("model") != "roms" and meta.get("loader") != "ocean_metrics.roms":
        return obj
    if not isinstance(obj, xr.Dataset):
        return obj
    if any(k in (select or {}) for k in _ISOPYCNAL_KEYS):
        return obj
    tname = _time_name(obj)
    if tname is None:
        return obj
    needed = _variables_needed(obj, variables)
    if needed is None:
        return obj
    keep = needed | set(_FREE_SURFACE_NAMES)
    drop = [
        name
        for name, var in obj.data_vars.items()
        if tname in var.dims and name not in keep
    ]
    return obj.drop_vars(drop) if drop else obj


def _crop_to_windows(obj, windows: Sequence[tuple[Any, Any]]):
    """Return ``obj`` cut along time to the union of ``windows``, each padded a step.

    ``windows`` are ``(start, stop)`` pairs. The union rather than their hull: sparse
    casts months apart would otherwise hold every step between the first and the last.
    Each window keeps one step past either edge, so a pair that matches the nearest
    step or interpolates between the two around an instant finds them here whatever
    the model's own cadence -- a window narrower than the model's step holds none of
    its own, and that padding is what still brackets it. ``obj`` comes back unchanged
    when it has no time axis, the axis is not sorted, or the cut would keep everything.

    Runs of consecutive steps are taken as slices and joined: on a long lazy axis a
    slice is far cheaper to build than a fancy index of the same steps.
    """
    import xarray as xr

    from ocean_metrics.align import _time_name

    name = _time_name(obj)
    if name is None or name not in obj.dims or not windows:
        return obj
    values = np.asarray(obj[name].values)
    if values.size < 2 or not bool((values[1:] >= values[:-1]).all()):
        return obj
    keep = np.zeros(values.size, dtype=bool)
    for start, stop in windows:
        lo, hi = sorted((start, stop))
        if values.dtype.kind == "M":
            lo, hi = np.datetime64(lo), np.datetime64(hi)
        first = max(int(np.searchsorted(values, lo, side="left")) - 1, 0)
        last = min(int(np.searchsorted(values, hi, side="right")), values.size - 1)
        keep[first : last + 1] = True
    kept = np.flatnonzero(keep)
    if kept.size == values.size:
        return obj
    breaks = np.flatnonzero(np.diff(kept) > 1)
    firsts, lasts = kept[np.r_[0, breaks + 1]], kept[np.r_[breaks, kept.size - 1]]
    parts = [
        obj.isel({name: slice(int(a), int(b) + 1)})
        for a, b in zip(firsts, lasts, strict=True)
    ]
    if len(parts) == 1:
        return parts[0]
    return xr.concat(
        parts,
        dim=name,
        data_vars="minimal",
        coords="minimal",
        compat="override",
        combine_attrs="override",
    )


def _build_shared_slabs(
    refs: list[str], tests: list[str], qc: Any, variables: Sequence[Any] | None = None
) -> None:
    """Read each ROMS source in ``tests`` once, decompressed, over a window that
    covers every point-like reference in ``refs`` -- so a fan of many moorings/
    stations/casts sharing one gridded test lane does not each independently
    decompress the same model chunks (see :data:`_SHARED_SLABS`'s own docstring
    for why this is module-level rather than threaded through the fan).

    Only ever builds a *superset* of what any one pair would have read on its own,
    never a partial or approximate stand-in: every reference in ``refs`` must
    resolve to an exact catalog point (:func:`_domain_of` returning a degenerate
    bbox) for a given test source to get a slab at all -- one reference that isn't
    a fixed point (a trajectory, a region, an unresolvable name) skips batching
    for *that* source entirely rather than build a window that might not cover it.
    Any other problem (no position, oversized window, a read failure) skips the
    same way. This is a pure optimization: :func:`_shared_slab` returning ``None``
    for a source this could not batch just means every pair reads it itself,
    exactly as :func:`compare` behaved before this existed.

    ``variables`` -- the variable requests the call will fan over, ``None`` for "any"
    -- narrows what the slab holds to what they read (:func:`_narrow_to_variables`;
    one request it cannot narrow keeps every variable), so only those fields are
    decompressed and loaded. Time is cut before space, to the union of the references'
    own declared windows (:func:`_crop_to_windows`) -- and not at all when any
    reference declares none: its pairs cannot be told to need less than the whole
    record, and a slab cut to the other references' windows would silently starve it.
    """
    _SHARED_SLABS.clear()
    if len(refs) < 2:
        return
    import ocean_metrics as om
    from ocean_metrics.align import (
        POINT_WINDOW_CELLS,
        _bbox_lon_in_convention,
        _lat_name,
        _lon_name,
        _nearest_indices_many,
    )
    from ocean_metrics.catalog import resolve as _resolve
    from ocean_metrics.roms import GEOGRAPHIC_VELOCITY_NAMES

    positions = []
    for ref in refs:
        bbox = _domain_of(ref)
        if bbox is None or bbox[0] != bbox[2] or bbox[1] != bbox[3]:
            # Not every reference is a fixed point -- a slab sized to the point-like
            # ones could silently miss whatever this one actually needs, so no
            # source gets batched at all this call rather than risk that.
            return
        positions.append((bbox[0], bbox[1]))
    time_windows = [_time_coverage_of(ref) for ref in refs]
    if any(tw is None for tw in time_windows):
        time_windows = []

    for tst in tests:
        try:
            meta = _resolve(tst).metadata
        except KeyError:
            continue
        if meta.get("model") != "roms" and meta.get("loader") != "ocean_metrics.roms":
            continue
        read_kwargs = {"qc": qc} if qc is not None else {}
        try:
            obj = om.read(tst, **read_kwargs)
        except Exception:
            continue
        if variables is not None:
            obj = _narrow_to_variables(
                obj, meta, [variable_for(v, "test") for v in variables]
            )
        lon_name, lat_name = _lon_name(obj), _lat_name(obj)
        if lon_name is None or lat_name is None:
            continue
        lon_values = np.asarray(obj[lon_name])
        lat_values = np.asarray(obj[lat_name])
        if lon_name in obj.dims or lon_values.ndim != 2:
            continue  # only the curvilinear (ROMS) case is worth batching here
        eta_dim, xi_dim = obj[lon_name].dims
        n_eta, n_xi = obj.sizes[eta_dim], obj.sizes[xi_dim]
        eta0 = eta1 = xi0 = xi1 = None
        try:
            wrapped = [
                _bbox_lon_in_convention(lon_values, p_lon, p_lon)[0]
                for p_lon, _ in positions
            ]
            snapped_y, snapped_x = _nearest_indices_many(
                lon_values, lat_values, wrapped, [p_lat for _, p_lat in positions]
            )
            for iy, ix in zip(snapped_y.tolist(), snapped_x.tolist(), strict=True):
                e0, e1 = (
                    max(iy - POINT_WINDOW_CELLS, 0),
                    min(iy + POINT_WINDOW_CELLS + 1, n_eta),
                )
                x0, x1 = (
                    max(ix - POINT_WINDOW_CELLS, 0),
                    min(ix + POINT_WINDOW_CELLS + 1, n_xi),
                )
                eta0 = e0 if eta0 is None else min(eta0, e0)
                eta1 = e1 if eta1 is None else max(eta1, e1)
                xi0 = x0 if xi0 is None else min(xi0, x0)
                xi1 = x1 if xi1 is None else max(xi1, x1)
        except Exception:
            continue
        if eta0 is None or eta0 >= eta1 or xi0 >= xi1:
            continue
        # One extra cell of slack beyond the naive union, clamped to the domain --
        # not for the rho window itself (any padding beyond a reference's own
        # window there is inert: a later per-pair crop re-finds the identical
        # nearest cell and re-applies the identical +/-cells slice regardless of
        # how much surrounding context it has), but for the staggered-halo TRIM
        # decision below and its later re-derivation in :func:`ocean_metrics.roms.
        # add_geographic_velocity_windowed`. That decision asks "does my window's
        # edge sit at the *true* domain edge, or is there real data just past it".
        # A reference whose own eta1/xi1 falls strictly inside the domain (not
        # already clamped to n_eta/n_xi) needs the slab to extend at least one
        # cell past it for that question to be answered the same way against the
        # slab as it would be against the full domain -- otherwise the slab's own
        # boundary, landing exactly on that reference's edge by coincidence, reads
        # as "domain edge" when it is not one, and trims a real, valid rho point.
        # Clamping below means a bound that already reached the true edge stays
        # there, so that (correct) trim=0 case is untouched.
        eta0, eta1 = max(eta0 - 1, 0), min(eta1 + 1, n_eta)
        xi0, xi1 = max(xi0 - 1, 0), min(xi1 + 1, n_xi)

        window: dict[str, Any] = {eta_dim: slice(eta0, eta1), xi_dim: slice(xi0, xi1)}
        # Same staggered-halo + trim rule align._point_window applies to one point,
        # applied once to the *union* window instead -- the union's own edges equal
        # a true domain edge exactly when some reference's own individual window was
        # itself clamped there, so a later per-pair crop of this slab reproduces the
        # identical trim :func:`ocean_metrics.roms.add_geographic_velocity_windowed`
        # would compute against the full domain (see align._point_window's own
        # comment on this rule).
        trim: dict[str, tuple[int, int]] = {}
        if "xi_u" in obj.dims and xi_dim == "xi_rho":
            window["xi_u"] = slice(max(xi0 - 1, 0), min(xi1, n_xi - 1))
            trim[xi_dim] = (1 if xi0 > 0 else 0, 1 if xi1 < n_xi else 0)
        if "eta_v" in obj.dims and eta_dim == "eta_rho":
            window["eta_v"] = slice(max(eta0 - 1, 0), min(eta1, n_eta - 1))
            trim[eta_dim] = (1 if eta0 > 0 else 0, 1 if eta1 < n_eta else 0)

        # Time before space: each isel on a long lazy axis builds a graph over every
        # chunk of every variable it touches, so cutting the (long) time axis first
        # leaves the spatial crop only the few steps that survive to slice.
        if time_windows:
            try:
                obj = _crop_to_windows(obj, time_windows)
            except Exception:
                pass
        try:
            sub = obj.isel(window)
        except Exception:
            continue
        if trim:
            sub.attrs["_roms_stagger_trim"] = trim

        # Drop any pre-derived east/north before ever cropping+loading, defensively:
        # om.read no longer carries them by default (roms.standardize's own
        # derive_velocity=, default False -- see prepare_source's comment for where
        # they get derived on demand instead), so this is ordinarily a no-op, but a
        # caller that explicitly asked for the old derive_velocity=True shape would
        # otherwise have this slab hold a lazy expression over the WHOLE domain, and
        # cropping that graph down to even a small window does not remove the
        # per-time-step task overhead building it left behind -- so any slab that
        # kept them would pay that cost right here regardless of which variable this
        # call actually wants. errors="ignore" makes prepare_source's own drop of
        # these a no-op too either way, and a non-velocity request never looked at
        # them regardless.
        sub = sub.drop_vars(list(GEOGRAPHIC_VELOCITY_NAMES), errors="ignore")

        try:
            if sub.nbytes > SHARED_SLAB_MAX_BYTES:
                continue
            sub = sub.load()
        except Exception:
            continue

        _SHARED_SLABS[_shared_slab_key(tst, qc)] = sub


def _calculate_method(spec: Any) -> str | None:
    """The ``method`` a calculate-spec (or a pair-spec's test side) declares, if any.

    Two calculate-spec methods computing the same quantity (density-threshold vs
    temperature-threshold MLD) are different recipes, not the same one -- and since
    they legitimately share one explicit ``standard_name``, that alone is not enough
    to tell their labels apart (two pair-specs both named ``standard_name="ocean_
    mixed_layer_thickness"`` used to draw as two identically-labelled, unreadable
    rows in the same figure). Folded into every label exactly once, in
    :func:`_variable_label`/:func:`_short_variable_label`, regardless of whether the
    spec carries its own standard_name or falls back to the calculator's plain name.
    A fanned keyword's value (:data:`ocean_metrics.operators.CALCULATOR_FANS` -- the
    ``constituent`` of a tidal amplitude) is folded in alongside for the same reason:
    K1 and M2 rows would otherwise read identically.
    """
    from ocean_metrics.operators import CALCULATOR_FANS

    target = spec["test"] if is_pair_spec(spec) else spec
    if not (isinstance(target, dict) and "calculate" in target):
        return None
    fanned = CALCULATOR_FANS.get(target["calculate"], ())
    parts = [target.get("method"), *(target.get(k) for k in fanned)]
    return ", ".join(str(p) for p in parts if p is not None) or None


def _variable_label_base(spec: Any) -> str:
    """The name half of :func:`_variable_label`, before any calculate-method suffix."""
    if isinstance(spec, str):
        return spec.split("_of_")[-1]
    if is_pair_spec(spec):
        if name := spec.get("standard_name"):
            return str(name).split("_of_")[-1]
        return _variable_label_base(spec["test"])  # the test side names the figure
    if name := spec.get("standard_name"):
        return str(name).split("_of_")[-1]
    if "calculate" in spec:
        # The calculator's own name, not a components list to join -- {"calculate":
        # "mld", "method": ...} has no name-list to iterate the way a combination's
        # ("sum": [...]) does, and treating the calculator name as one silently
        # joined its characters ("mld" -> "m+l+d") until this was noticed here.
        return str(spec["calculate"])
    how, names = next(iter((k, v) for k, v in spec.items() if k != "standard_name"))
    return f"{how}({'+'.join(map(str, names))})"


def _variable_label(spec: Any) -> str:
    """Short display name for a variable spec, whether a name or a combination."""
    base = _variable_label_base(spec)
    method = _calculate_method(spec)
    return f"{base} ({method})" if method else base


def _short_variable_label_base(spec: Any) -> str:
    """The name half of :func:`_short_variable_label`, before any method suffix."""
    from ocean_metrics.vars import short_name

    if is_pair_spec(spec):
        if name := spec.get("standard_name"):
            return short_name(name)
        return _short_variable_label_base(spec["test"])  # it may be a plain name
    return short_name(spec) if isinstance(spec, str) else _variable_label_base(spec)


def _short_variable_label(spec: Any) -> str:
    """Return a variable's name as a point label, short where the vocabulary knows one.

    :func:`_variable_label` is the fallback rather than the rule because it only knows
    how to strip a CF name apart, while :func:`ocean_metrics.vars.short_name` knows what
    the package calls things — and a combination spec has no short name to look up.
    Shared by :func:`compare` and :func:`_pooled_labels` so a set's own labels and a
    pooled set's relabelling cannot drift apart.

    A short name that already ends in a bracket -- the criterion-specific mixed layer
    depths' ``"MLD (σθ)"`` (see :func:`ocean_metrics.vars.short_name`) -- takes the
    method *inside* it, ``"MLD (σθ, density_threshold)"``, rather than growing a
    second parenthetical (``"MLD (σθ) (density_threshold)"``) that reads as two
    unrelated qualifiers. A name with no bracket keeps the plain suffix, so the
    generic label (``"ocean mixed layer thickness (density_threshold)"``) is what it
    always was.
    """
    base = _short_variable_label_base(spec)
    method = _calculate_method(spec)
    if not method:
        return base
    if base.endswith(")"):
        return f"{base[:-1]}, {method})"
    return f"{base} ({method})"


def _variable_matches(standard_name: str | None, variable: Any, wanted: Any) -> bool:
    """Whether a field/comparison's variable matches one ``.sel(variable=...)`` value.

    Goes through the vocabulary (:func:`ocean_metrics.vocabulary.covers`) so a short
    name, an alias, and the CF standard_name itself all pick out the same member --
    ``"temp"``, ``"temperature"`` and ``"sea_water_temperature"`` all match -- and
    so a *broad* name also picks out members of any of its specific definitions:
    ``.sel(variable="mld")`` keeps a sigma_theta mixed layer depth, a temperature one
    and a mixing-scheme one alike, while ``.sel(variable="mld_by_sigma_theta")`` keeps
    only the sigma_theta ones (never a member that carries the generic name, which
    has not said which definition it is, nor a sibling definition). That is the same
    one-directional rule :func:`ocean_metrics.catalog.find` and :func:`compare` apply
    to a request against a *source*, applied here to a request against a *member*, so
    narrowing a set the way a search built it never disagrees with the search.

    A member matches on either its ``standard_name`` or, when the spec is itself a
    plain name, that name. A combination/pair-spec ``wanted`` (anything not a plain
    string) has no vocabulary entry to resolve through, so it falls back to matching
    the raw variable spec by equality. Shared by :meth:`FieldSet.sel` and
    :meth:`ComparisonSet.sel` so the two cannot drift apart on what "the same
    variable" means.
    """
    from ocean_metrics.vocabulary import covers

    if not isinstance(wanted, str):
        return variable == wanted
    if standard_name is not None and covers(wanted, standard_name):
        return True
    return isinstance(variable, str) and covers(wanted, variable)


def _lane_standard_name(da) -> str | None:
    """Return a prepared lane's canonical standard_name, or ``None`` if it names none.

    ``attrs["standard_name"] or .name`` -- the same fallback
    :func:`ocean_metrics.units.find_variable` itself uses (a properly standardized field
    is keyed *by* its standard_name even when nothing stamped the attribute; ROMS
    lanes are exactly that, carrying the name only as the variable's key) -- run
    through :func:`ocean_metrics.vocabulary.resolve_name` so two spellings of one name
    read as one. A lane whose name is missing, empty or not a string yields ``None``
    rather than a made-up one, which is what :meth:`Comparison.align` leaves unstored
    and :meth:`Comparison._warn_on_definition_mismatch` treats as "nothing to check".
    """
    from ocean_metrics.vocabulary import resolve_name

    attrs = getattr(da, "attrs", None) or {}
    name = attrs.get("standard_name") or getattr(da, "name", None)
    return resolve_name(name) if isinstance(name, str) and name else None


def _aligned_standard_name(aligned, role: str) -> str | None:
    """Return the canonical standard_name recorded for one aligned lane, if any.

    ``role`` is ``"test"`` or ``"reference"``. Reads ``attrs["<role>_standard_name"]``
    first -- what :meth:`Comparison.align` writes from the lane's *resolved* name
    (:func:`_lane_standard_name`) before the pair is cached, so it is there both on a
    freshly computed pair and on one read back from disk -- and falls back to the
    ``role`` array's own ``standard_name`` attribute (which the regrid step keeps,
    ``keep_attrs=True``) for a pair cached before this attr existed.

    The array's ``.name`` is deliberately *not* a fallback here: the aligned
    dataset's variables are literally ``"test"``/``"reference"``, which says nothing
    about the field, and treating that as a name is the failure
    :meth:`Comparison._warn_on_pair_spec_mismatch`'s ``trust_name_fallback=False``
    exists to prevent. ``None`` when neither is present.
    """
    name = aligned.attrs.get(f"{role}_standard_name")
    if not name and role in aligned:
        name = aligned[role].attrs.get("standard_name")
    return name if isinstance(name, str) and name else None


#: Keys naming the vertical axis in a `select`, in any accepted spelling.
_VERTICAL_KEYS = frozenset({"depth", "Z", "vertical", "z"})

#: The key naming an isopycnal (constant potential density) request. Kept separate
#: from :data:`_VERTICAL_KEYS` rather than folded into it: the two spellings name the
#: *same axis* but ask for different operations (:func:`ocean_metrics.roms.to_depth`
#: vs. :func:`ocean_metrics.roms.to_sigma0`), and a `select` naming both is a
#: contradiction :func:`_prepare` refuses rather than picking one silently.
_ISOPYCNAL_KEYS = frozenset({"sigma0"})


#: Every key naming a vertical request, depth or density alike.
_ANY_VERTICAL_KEYS = _VERTICAL_KEYS | _ISOPYCNAL_KEYS


_DEPTH_METHODS = ("nearest", "interp", "linear")


def _depth_method_from_select(
    select: dict[str, Any] | None,
    depth_method: str,
    *,
    vertical_named: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Move a ``select={"depth": d, "method": ...}`` method into ``depth_method``.

    ``select={"depth": 10, "method": "interp"}`` is the spelling people reach for by
    analogy with xarray's ``.sel(depth=10, method="nearest")``, and it means exactly
    ``depth_method="interp"``. ``"method"`` is not an axis, so left in the select it
    would only be ignored (with a warning, by :func:`ocean_metrics.operators.select`)
    while still changing the cache key and the derivation plan's view of the request --
    which would keep it from ever matching the saved full-column pairs it should be
    answered from. So it is taken out here, once, before anything reads the select, and
    ``depth_method`` carries it.

    Only a plain select (not a ``{"test", "reference"}`` pair-spec) that names a
    vertical key is touched -- ``vertical_named`` lets :func:`compare` say that
    ``depths=`` stands in for one -- and a ``"method"`` beside no vertical request
    stays where it is, as before. The value must be one of :data:`_DEPTH_METHODS`.

    ``depth_method`` is a plain keyword whose default is ``"nearest"``, so an explicit
    ``depth_method="nearest"`` cannot be told from none: the two disagree only when
    ``depth_method`` is *not* the default and names a different method than the select
    (``"interp"`` and ``"linear"`` are one method), which raises rather than guessing
    which spelling was meant. A select ``"method"`` beside the default wins.
    """
    if (
        not isinstance(select, dict)
        or is_pair_spec(select)
        or "method" not in select
        or not (vertical_named or any(k in select for k in _VERTICAL_KEYS))
    ):
        return select, depth_method
    asked = select["method"]
    if asked not in _DEPTH_METHODS:
        raise ValueError(
            f"select={{..., 'method': {asked!r}}} is not a depth method; expected "
            "'nearest' or 'interp' (or 'linear') -- the same choice as depth_method=."
        )

    def family(name: str) -> str:
        return "interp" if name == "linear" else name

    if depth_method != "nearest" and family(depth_method) != family(asked):
        raise ValueError(
            f"depth_method={depth_method!r} conflicts with select={{..., 'method': "
            f"{asked!r}}} -- they are the same setting; give one of them."
        )
    return {k: v for k, v in select.items() if k != "method"}, asked


def _asks_fixed_depths(passed: dict[str, Any]) -> bool:
    """Whether ``passed``'s depth request names a fixed depth (a number, or a list).

    Bands and the surface are not fixed depths. A fixed depth is where the pairs'
    ``depth_method`` shows: interpolated between the saved levels when it sits between
    them, and, on one of them, still the model's side matched one way or the other (see
    ``Comparison._plan_derivation``).
    """
    depth = next((passed[k] for k in _VERTICAL_KEYS if k in passed), None)
    if depth is None:
        return False
    values = depth if isinstance(depth, list | tuple) else [depth]
    return any(
        isinstance(v, int | float | np.number) and not isinstance(v, bool)
        for v in values
    )


def _names_vertical(select: dict[str, Any]) -> bool:
    """Report whether ``select`` names a vertical request, any spelling."""
    return any(k in select for k in _ANY_VERTICAL_KEYS)


def _vertical_only(agg: dict[str, Any] | None) -> dict[str, Any]:
    """Return the part of an aggregation spec addressing the vertical axis."""
    return {k: v for k, v in (agg or {}).items() if k in _ANY_VERTICAL_KEYS}


def _without_vertical(agg: dict[str, Any] | None) -> dict[str, Any]:
    """Return the part of an aggregation spec for every axis but the vertical."""
    return {k: v for k, v in (agg or {}).items() if k not in _ANY_VERTICAL_KEYS}


def _horizontal_mean_part(agg: dict[str, Any] | None) -> dict[str, Any]:
    """Return just the joint spatial-mean pair of an aggregation spec, if present.

    ``{}`` when ``agg`` does not ask for one (see
    :func:`ocean_metrics.operators.spatial_mean_in_spec`) -- the ordinary case, where
    this is a no-op reduction to hand :func:`ocean_metrics.operators.aggregate`.
    """
    from ocean_metrics import operators

    pair = operators.spatial_mean_in_spec(agg)
    return {} if pair is None else {k: agg[k] for k in pair}


def _without_horizontal_mean(agg: dict[str, Any] | None) -> dict[str, Any]:
    """Return an aggregation spec with its joint spatial-mean pair removed, if any.

    The horizontal mean has to run *after* the vertical ladder (see the ordering
    note in :func:`_prepare`: ``to_depth``/``to_sigma0`` interpolate per column
    against horizontally-varying ``z_rho``, and a depth-band mean must collapse
    each column's own thickness weights before columns are area-averaged
    together), so it is held back out of the early non-vertical aggregate this
    pairs with, and applied as its own final phase instead.
    """
    part = _horizontal_mean_part(agg)
    return {k: v for k, v in (agg or {}).items() if k not in part}


def _selected_depth(select: dict[str, Any], *, default: Any = SURFACE) -> Any:
    """Return what a ``select`` asks for vertically, whichever spelling it used.

    ``compare`` writes ``"depth"``, but a ``Comparison`` built directly keeps the
    ``select`` it was given, and ``{"Z": 100}`` is as valid there as anywhere else. For
    labels the difference is not cosmetic: reading only ``"depth"`` reports a comparison
    at 100 m as ``surface``, and two comparisons at different depths as the same point.

    An isopycnal request (``{"sigma0": ...}``) comes back wrapped in a one-key dict
    rather than as the bare value, so :func:`_depth_label` can tell "26.5" the depth
    apart from "26.5" the density anomaly — the two mean wildly different things and
    a caller reading only the number back would not be able to tell which this was.

    ``default`` is what to report when nothing was named at all. :data:`SURFACE` is
    right for :func:`_display_depth` — a compare lane's own unset default — but wrong
    for :class:`~ocean_metrics.field.Field`, which does nothing vertically unless asked;
    :meth:`~ocean_metrics.field.Field.as_item` passes ``default=None`` so its label says
    nothing rather than claiming a reduction that never happened.
    """
    for key in ("depth", "Z", "z", "vertical"):
        if key in select:
            return select[key]
    if "sigma0" in select:
        return {"sigma0": select["sigma0"]}
    return default


def _display_depth(
    variable: Any, select: dict[str, Any], *, default: Any = SURFACE
) -> Any:
    """The depth a comparison (or a bare field) should report in labels/repr/metrics.

    A calculated diagnostic (mixed layer depth, ...) has no vertical axis at all --
    see :data:`NO_VERTICAL_AXIS` -- so :func:`_selected_depth`'s own default would
    misreport where in the column the number actually came from, regardless of
    ``default``.

    A pair-spec select reports the **test** side's depth -- an arbitrary but
    necessary choice, matching :attr:`Comparison.standard_name`'s own precedent of
    letting the test side name the figure when the two lanes could disagree.

    ``default`` passes straight through to :func:`_selected_depth`: :data:`SURFACE`
    for a ``Comparison`` (whose own unset default is the surface), ``None`` for a
    bare :class:`~ocean_metrics.field.Field` (see
    :func:`ocean_metrics.plot.map_locations._field_items`, the one caller that wants
    the latter).
    """
    if _is_calculated(variable):
        return NO_VERTICAL_AXIS
    return _selected_depth(select_for(select, "test"), default=default)


def _as_named_dataset(da, name: str):
    """``da.to_dataset(name=name)``, safe against ``da`` naming one of its own coords.

    A ROMS grid constant (``h``, ``mask_rho``, ``angle``, ``Cs_r``, ``sigma_r`` --
    :func:`ocean_metrics.roms.standardize`'s own promoted-to-coordinate list) resolves
    to a DataArray that, by ordinary xarray semantics for any coordinate pulled out
    of its own Dataset, lists itself among its own ``.coords``. Plain
    ``to_dataset(name=name)`` refuses that outright (``"cannot create a Dataset from
    a DataArray with the same name as one of its coordinates"``), so the
    self-reference is dropped first here -- costing nothing, since ``da`` already
    *is* that data. A ``da`` that never collided (the ordinary case) passes through
    unchanged.
    """
    if name in da.coords:
        da = da.reset_coords(name, drop=True)
    return da.to_dataset(name=name)


def _convention_variable_name(variable: Any) -> str | None:
    """Return the name a catalog ``depth_convention``'s per-variable entries use.

    A plain name is itself; a combination spec that names its ``standard_name`` gives
    that; anything else (an unnamed combination, a calculator) has no one name, so
    only the entry's top level speaks for it. A layer calculator speaks for the
    variable it is taken of.
    """
    from ocean_metrics import operators

    if (layer := operators.layer_calculator(variable)) is not None:
        return _convention_variable_name(layer[1])
    if isinstance(variable, str):
        return variable
    if isinstance(variable, dict) and isinstance(variable.get("standard_name"), str):
        return variable["standard_name"]
    return None


def _canonical_depth_origin(
    value: Any, *, inherited: str | None = None
) -> dict[str, Any]:
    """Validate a ``depth_origin`` request and return the fields it sets, canonical.

    ``value`` is what ``select={"depth_origin": ...}`` or ``compare(depth_origin=)``
    carries: an origin string (``"surface"``/``"fixed"``) or a dict of ``origin``/
    ``datum_z_m``/``support``, spelled as
    :func:`ocean_metrics.depth_convention.canonicalize` accepts them. Only those three
    fields: how a source *stores* its depths (``positive``, ``units``) is a fact about
    the source and lives in its catalog entry's ``depth_convention``, so naming one
    here is refused rather than silently dropped. A ``datum_z_m`` only means something
    on a fixed origin; ``inherited`` -- the origin the override is applied on top of --
    supplies it when the request names none of its own. Raises ``ValueError``.
    """
    probe = value
    if isinstance(value, dict) and not value.get("origin") and inherited is not None:
        probe = {**value, "origin": inherited}
    try:
        canonical = depth_convention_module.canonicalize(probe) or {}
    except ValueError as exc:
        raise ValueError(f"{DEPTH_ORIGIN_KEY}={value!r}: {exc}") from None
    extra = sorted(set(canonical) - {"origin", "datum_z_m", "support"})
    if extra:
        raise ValueError(
            f"{DEPTH_ORIGIN_KEY}={value!r}: only origin, datum_z_m and support can be "
            f"overridden here, not {extra} -- how a source stores its depths (sign, "
            "units) belongs in its catalog entry's depth_convention."
        )
    if probe is not value:
        canonical.pop("origin", None)  # inherited to validate the datum, not asked for
    return canonical


def _complete_frame(given: dict[str, Any]) -> dict[str, Any]:
    """Return a depth frame with every key the model side and the cache read set.

    A caller may hand in only what it means (``{"origin": "surface"}``): the rest takes
    the historical meaning -- datum 0, ``support`` ``"point"``, and a ``source`` of
    ``"default"`` ("nobody declared this"), the one that lets the large-tide warning
    speak.
    """
    return {
        "origin": given.get("origin") or "fixed",
        "datum_z_m": float(given.get("datum_z_m") or 0.0),
        "support": given.get("support") or "point",
        "source": given.get("source") or "default",
    }


def _lane_conventions(
    meta: dict[str, Any],
    variable: Any,
    select: dict[str, Any] | None,
    depth_convention: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Return ``(own, frame)``: how a lane's depths are stored, and matched in.

    ``own`` is the lane's own resolved convention
    (:func:`ocean_metrics.depth_convention.resolve` of its catalog metadata, per-variable
    entry for ``variable`` included): what its *stored* depths mean (sign, units), which
    the observational branch of :func:`_prepare` reads its levels through. ``frame`` is
    the plain mapping :mod:`ocean_metrics.roms` matches model depths in (``origin``,
    ``datum_z_m``, ``support``, ``source``): ``depth_convention`` when one is handed
    in -- a comparison's test lane follows its *reference's* convention -- else
    ``own``'s.
    ``select[DEPTH_ORIGIN_KEY]`` outranks both: its ``origin``/``datum_z_m``/``support``
    replace the frame's, and naming an origin (or a datum) makes the frame ``declared``,
    which is what keeps the large-tide warning from second-guessing it. A surface origin
    has no datum, whatever was inherited. Validated here, so a bad request is a
    ``ValueError`` before anything is read.
    """
    own = depth_convention_module.resolve(meta, _convention_variable_name(variable))
    given = depth_convention if depth_convention is not None else own.frame()
    frame = _complete_frame(given)
    override = (select or {}).get(DEPTH_ORIGIN_KEY)
    if override is not None:
        fields = _canonical_depth_origin(override, inherited=frame["origin"])
        origin = fields.get("origin", frame["origin"])
        frame["origin"] = origin
        frame["datum_z_m"] = (
            0.0
            if origin == "surface"
            else float(fields.get("datum_z_m", frame["datum_z_m"]))
        )
        frame["support"] = fields.get("support", frame["support"])
        if "origin" in fields or "datum_z_m" in fields:
            frame["source"] = "declared"
    return own, frame


def _frame_key(frame: dict[str, Any]) -> dict[str, Any]:
    """Return the part of a depth frame that changes a *value*, for a key or identity.

    ``source`` (declared/inferred/default) is deliberately left out: it only decides
    which warnings a match owes its caller, never what it returns.
    """
    return {
        "origin": frame["origin"],
        "datum_z_m": float(frame["datum_z_m"]),
        "support": frame["support"],
    }


def _vertical_request(select: dict[str, Any] | None) -> Any:
    """Return what ``select`` asks for vertically, under whichever depth key it used."""
    return next((select[k] for k in _VERTICAL_KEYS if k in (select or {})), None)


def _keeps_unit_vertical_axis(select: dict[str, Any] | None) -> bool:
    """Whether ``select`` asks for exactly one level *as a list* (depth or sigma0).

    The one vertical request :func:`_prepare` leaves a length-one axis standing for: a
    scalar collapses its single interpolated level, a list keeps the axis it asked
    for, however short it is. Read by :func:`prepare_source` for the cache key.
    """
    return any(
        isinstance(request, list | tuple) and len(request) == 1
        for request in (_vertical_request(select), (select or {}).get("sigma0"))
    )


def _needs_depth_frame(depth: Any) -> bool:
    """Whether a vertical request is matched *in a depth frame* (a number, a band).

    A literal depth, a list holding one, or a ``{"min", "max"}`` band is read in the
    frame the observation's convention defines; the model's own top level
    (``"surface"``/unset), the whole native column and an isopycnal are not -- none of
    them names a depth to be matched against anything.
    """
    if depth is None or is_surface_request(depth) or is_column_request(depth):
        return False
    if is_depth_band(depth):
        return True
    if isinstance(depth, list | tuple):
        return any(not is_surface_request(d) for d in depth)
    return True


#: The names a ROMS source's free surface goes by: ``zeta`` as the model writes it, and
#: the standard name the catalog's ``standard_names`` renames it to.
_FREE_SURFACE_NAMES = ("zeta", "sea_surface_height_above_geoid")

#: The keys of an aggregate step that say *which bins* an axis is reduced into, as
#: opposed to *how* each bin is reduced -- see :func:`_as_mean_aggregate`.
_BINNING_KEYS = ("groupby", "resample", "seasons")


def _as_mean_aggregate(spec: dict[str, Any] | None) -> dict[str, Any]:
    """``spec`` with every reduction turned into a mean, the binning left as it was.

    The free surface a depth is matched against has to be reduced over the *same bins*
    the field was, but not by the same statistic: the standard deviation, a quantile or
    the maximum of a free surface is not an elevation, and the frame a bin's statistic
    lives in is the one the bin's mean surface defines. So the axes, their
    ``groupby``/``resample``/``seasons`` structure and every step of a chain are kept,
    each ``reduce`` becomes ``"mean"``, and the ``spread`` and reduction keywords
    (``q``, ...) are dropped.
    """

    def step(how: Any) -> Any:
        if isinstance(how, dict):
            binning = {k: v for k, v in how.items() if k in _BINNING_KEYS}
            return {**binning, "reduce": "mean"}
        return "mean"

    return {
        axis: [step(s) for s in how] if isinstance(how, list | tuple) else step(how)
        for axis, how in (spec or {}).items()
    }


def _with_free_surface(
    sub,
    obj,
    field,
    meta: dict[str, Any],
    horizontal: dict[str, Any],
    early_agg: dict[str, Any] | None,
    detide: dict[str, Any] | None,
    source: str,
):
    """Re-attach ``obj``'s free surface to ``sub``, reduced the way ``field`` was.

    A depth is matched against ``z_rho``, and ``z_rho = zeta + (zeta + h) * s`` moves
    with the free surface: matching below the *instantaneous* surface, per time step, or
    in the frame of a time-mean field only means anything if ``zeta`` went through the
    pipeline with the field. So it is low-passed like the field when ``detide`` ran
    (``detide`` is ``None`` when it did not), cut by the same horizontal ``select`` and
    reduced by the same non-vertical aggregate -- every reduction a *mean*
    (:func:`_as_mean_aggregate`) -- and any axis it still has that the field does not
    (a time-less field in a time-varying file) is averaged away, so ``z_rho`` is never
    time-varying against a time-less field. The reduction's warnings are the field's
    own, already given, and are silenced here rather than repeated.

    ``z_rho`` is then recomputed from it, and a stale ``z_w`` dropped so
    :func:`ocean_metrics.roms.depth_band` rebuilds the interfaces from the same surface.
    ``sub`` comes back unchanged when ``obj`` carries no free surface (every depth
    routine then falls back to a flat one) or lacks the grid fields to build ``z_rho``.
    """
    import warnings

    from ocean_metrics import roms
    from ocean_metrics.cf import find_coord

    name = next((n for n in _FREE_SURFACE_NAMES if n in obj.variables), None)
    if name is None:
        return sub
    zeta = obj[name]
    if detide is not None:
        from ocean_metrics.detide import detide as _run_detide

        time_coord = find_coord(zeta, "time")
        if time_coord is not None and time_coord.name in zeta.dims:
            zeta = _run_detide(
                zeta,
                T=detide["T"],
                component="subtidal",
                max_gap=_max_gap_of(detide),
            )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zeta = _select_horizontal_then_aggregate(
            zeta, horizontal, _as_mean_aggregate(early_agg), source
        )
    leftover = [str(d) for d in zeta.dims if d not in field.dims]
    if leftover:
        zeta = zeta.mean(leftover)
    sub = sub.drop_vars("zeta", errors="ignore").assign(
        zeta=zeta.reset_coords(drop=True)
    )
    sub = sub.drop_vars("z_w", errors="ignore")
    if all(v in sub.variables for v in ("sigma_r", "Cs_r", "h")):
        sub = roms.add_depth_coord(sub, meta)
    return sub


def _warn_support_ignored(support: str, depth: Any, source: str) -> None:
    """Say that a ``support`` was ignored because the request is not a single depth."""
    import warnings

    from ocean_metrics import _stacklevel

    cell = "top" if support == "surface" else "bottom"
    warnings.warn(
        f"{source!r}: depth_convention support={support!r} (the model's {cell} cell) "
        f"only applies to a single-depth request, but this one asks for {depth!r} -- "
        "ignoring it and matching at the requested depth(s).",
        stacklevel=_stacklevel.find(),
    )


def _to_depth_targets(
    sub,
    meta,
    targets,
    *,
    depth_method: str = "nearest",
    convention: dict[str, Any] | None = None,
):
    """Dispatch a fixed-level vertical request to interpolation or the nearest level.

    The one place :func:`ocean_metrics.roms.to_depth` (``depth_method="interp"``/
    ``"linear"``) and :func:`ocean_metrics.roms.nearest_depth_levels`
    (``depth_method="nearest"``, the default) are chosen between, so every caller in
    this module reads the same rule the same way. ``convention`` is the depth frame
    both read the targets in -- a plain mapping (``origin``, ``datum_z_m``, ``source``),
    or ``None`` for the historical fixed-in-space reading.
    """
    from ocean_metrics import roms

    if depth_method == "nearest":
        return roms.nearest_depth_levels(sub, meta, targets, convention=convention)
    if depth_method in ("interp", "linear"):
        return roms.to_depth(sub, meta, targets, convention=convention)
    raise ValueError(
        f"unknown depth_method {depth_method!r}; expected 'nearest' (the default) or "
        "'interp' (or 'linear')"
    )


def _surface_and_levels(
    sub,
    meta,
    name: str,
    depths,
    *,
    depth_method: str = "nearest",
    convention: dict[str, Any] | None = None,
) -> Any:
    """Assemble a ``z`` axis mixing the model's own surface with fixed levels.

    ``select={"depth": ["surface", 50, 100]}`` asks for levels no single vertical
    operation can produce: ``"surface"`` is the native top cell
    (:func:`ocean_metrics.roms.surface` — the native top cell, with no depth matched at
    all), while the numbers are fixed levels via
    :func:`_to_depth_targets` (``depth_method``). So the two are computed separately
    and concatenated along ``z`` in the order asked for.

    The surface layer sits at ``z=0.0`` — a coordinate value, not a claim it was
    interpolated there. The coordinate has to stay numeric (the lane cache is zarr,
    which cannot hold a mixed-type axis), so the honest spelling rides in a
    ``level_labels`` attr instead, which row labels read
    (:func:`ocean_metrics.plot.matplotlib_renderer.facet_labels`).
    """
    import xarray as xr

    from ocean_metrics import roms

    numeric = [float(d) for d in depths if not is_surface_request(d)]
    levels = (
        _to_depth_targets(
            sub, meta, numeric, depth_method=depth_method, convention=convention
        )[name]
        if numeric
        else None
    )
    top = roms.surface(sub, meta)[name]
    if levels is not None:
        # expand_dims puts z first where the transform put it last; concat needs one
        # order, and the transform's is the one the numeric-only path already has.
        top = top.expand_dims("z").transpose(*levels.dims)
    else:
        top = top.expand_dims("z")
    top = top.assign_coords(z=[0.0])

    pieces, i = [], 0
    for d in depths:
        if is_surface_request(d):
            pieces.append(top)
        else:
            pieces.append(levels.isel(z=[i]))
            i += 1
    # drop_conflicts rather than the default first-wins: the transform can shed
    # attrs the surface layer kept (units), and which piece comes first is the
    # caller's ordering, not a fact about the field.
    da = xr.concat(pieces, dim="z", combine_attrs="drop_conflicts")
    da["z"].attrs["level_labels"] = [_depth_label(d) for d in depths]
    return _as_named_dataset(da, name)


#: What ``aggregate=None`` means: **reduce nothing**. There is deliberately no default
#: reduction any more.
#:
#: This used to be ``{"time": "mean"}``, which made ``select={"time": "2010-01"}``
#: silently return the January *mean* — a reasonable thing to want and a terrible thing
#: to assume, since the caller who wanted the 31 days had no way to tell it had happened
#: except by looking at the shape. It also worked directly against
#: :class:`~ocean_metrics.field.Field`, whose reason to exist is the axis that survives.
#:
#: Nothing is assumed in the other direction either: a reduction is *required* the
#: moment an axis survives that the consumer cannot draw, and each consumer says what it
#: can take. A :class:`Comparison` must reduce to one map (:func:`_require_reduced`
#: below); a ``Field`` can draw one leftover axis as panels or frames and two as a grid,
#: refusing three (:func:`ocean_metrics.field._facet_dims`). So you are asked to choose
#: exactly when the data forces a choice, and never averaged behind your back.
#:
#: A surviving axis of length 1 is the one exception, and not really an exception at
#: all: squeezing it changes no number (the one value already *is* the mean, the max,
#: the member), so there is no choice being made on the caller's behalf for
#: :func:`_require_reduced` to ask about. A WOA climatology's ``time=1`` therefore
#: needs no ``aggregate={"time": "mean"}`` boilerplate; a real, multi-step axis still
#: does.
NO_AGGREGATION: dict[str, Any] = {}


def _require_reduced(da, role: str, source: str, *, keep: tuple[str, ...] = ()):
    """Squeeze away singleton axes, then raise unless what's left is a single map.

    A comparison regrids one field onto another and differences them, so it has to be
    2-D; :func:`ocean_metrics.align._require_2d` enforces the same thing one step later,
    where it protects xesmf. This exists in front of it for two reasons: it can name the
    *source* whose lane is at fault, which align cannot (it sees two anonymous arrays),
    and it runs before :func:`prepare_source` computes anything, so being told to choose
    costs nothing rather than costing the whole vertical transform first.

    ``keep`` names further axes a caller's own consumer draws rather than refuses --
    a vertical section's depth axis, kept standing beside the along-path one that
    already counts as "horizontal" here (a section's lon/lat ride on
    :data:`~ocean_metrics.align.ALONG_DIM`, not on a bare dimension of their own, so
    it is already part of ``spatial`` below without needing to be named). Anything
    in ``keep`` is exempt from both the singleton squeeze and the "still has"
    refusal — a kept axis of size 1 legitimately needs its one coordinate value
    to survive (a single requested depth is still a real depth, not a squeezed-away
    detail), unlike an incidental singleton nobody asked to keep.

    A non-spatial, non-kept axis of size 1 is squeezed away first, with ``drop=True``
    — its coordinate is discarded, not kept as a scalar. Keeping it would seem the more
    generous move (provenance for a title), but neither title nor depth actually reads
    it: the displayed time comes from the caller's own ``select`` (:func:`_display_time`),
    and depth travels as ``attrs["actual_depth"]``, captured before this ever runs. What
    a kept scalar coord *would* do is collide: a test lane squeezed from a real date and
    a WOA reference squeezed from its undecoded numeric time disagree on ``time``'s
    dtype, and :func:`ocean_metrics.align.align`'s ``xr.Dataset({test, reference,
    difference})`` refuses to merge two conflicting scalar coordinates under one name.
    Dropping it sidesteps that for free. Only genuinely ambiguous axes — size greater
    than 1 — are named in the error below; a caller's ``aggregate={"time": "mean"}``
    is worth asking for only where it would change a number.

    Returns the (possibly squeezed) ``da`` so a caller can use the reduced result
    rather than the one it checked.
    """
    from ocean_metrics.align import _lat_name, _lon_name

    spatial: set[str] = set(keep)
    for name in (_lon_name(da), _lat_name(da)):
        if name is not None:
            spatial |= {str(d) for d in da[name].dims}
    singles = [str(d) for d in da.dims if d not in spatial and da.sizes[d] == 1]
    if singles:
        da = da.squeeze(dim=singles, drop=True)
    extra = [str(d) for d in da.dims if d not in spatial]
    if not extra:
        return da
    sizes = ", ".join(f"{d}={da.sizes[d]}" for d in extra)
    # A vertical axis left standing is most often a depth *list* passed through
    # select={"depth": [...]}, which keeps those levels as one axis (the spelling
    # over="depth" and a transect read) -- when the caller wanted a map at each of
    # them, depths=[...] is the answer, and it is the one the generic lines miss.
    fan = (
        "  depths=[...]                         one map per depth (a list inside "
        "select= keeps them as one axis)\n"
        if _is_vertical_dim(da, extra[0])
        else ""
    )
    raise ValueError(
        f"the {role} lane ({source!r}) still has {sizes} beyond its horizontal axes, "
        "so it is not a single map and cannot be compared. A comparison differences "
        "two fields on one grid, so it needs the other axes collapsed — say how:\n"
        f"{fan}"
        f'  aggregate={{"{extra[0]}": "mean"}}          one map, the mean over '
        f"{extra[0]}\n"
        f'  aggregate={{"{extra[0]}": {{"reduce": "quantile", "q": 0.9}}}}   or any '
        "other reduction\n"
        f'  select={{"{extra[0]}": <one value>}}    or narrow it to a single value '
        "instead\n"
        f'  over="{extra[0]}"                     or keep it and score against it, '
        "cell by cell\n"
        "There is no default reduction: a comparison will not average an axis you did "
        "not ask it to. over= gives a map per metric instead of one map per field; "
        "to keep the axis and look at one source over it, use om.field() rather "
        "than a comparison."
    )


def _is_vertical_dim(da, dim: str) -> bool:
    """Report whether ``dim`` on ``da`` is a vertical axis, by name or CF attrs."""
    from ocean_metrics.align import SECTION_VERTICAL_DIMS

    if dim in SECTION_VERTICAL_DIMS or dim in ("s_rho", "s_w"):
        return True
    attrs = da[dim].attrs if dim in da.coords else {}
    return attrs.get("axis") == "Z" or "positive" in attrs


class DeferredSelectMissing(KeyError):
    """A select on an axis the aggregate created named a label that isn't there.

    A ``KeyError`` (so :func:`compare`'s per-pair skip treats it as an expected
    refusal rather than a crash) whose ``__str__`` is the plain message rather than
    the quoted ``repr`` a bare ``KeyError`` would print.
    """

    def __str__(self) -> str:
        return str(self.args[0])


def _deferred_axis_span(da_before, dim: str, agg: dict[str, Any] | None) -> str:
    """Describe the source axis an aggregate-created ``dim`` was grouped from.

    Finds the ``aggregate`` entry whose groupby step created ``dim`` (the entry is a
    step dict or a chain of them) and, when that axis on ``da_before`` is a decoded
    datetime, returns e.g. ``"its time covers 2020-07-01 to 2020-10-31 (months [7,
    8, 9, 10])"``; an empty string when there is no such axis or it isn't
    datetime-like. Coordinate reads only -- no data values are loaded.
    """
    from ocean_metrics import operators

    for axis, steps in (agg or {}).items():
        for step in steps if isinstance(steps, list | tuple) else [steps]:
            if not (isinstance(step, dict) and step.get("groupby") == dim):
                continue
            src = operators.resolve_dim(da_before, axis)
            if src is None or src not in da_before.coords:
                continue
            coord = da_before[src]
            if coord.ndim != 1 or coord.size == 0:
                continue
            try:
                days = coord.dt.strftime("%Y-%m-%d").values
                months = sorted({int(m) for m in coord.dt.month.values.tolist()})
            except Exception:  # not a decoded datetime: no span
                continue
            return f"its {axis} covers {min(days)} to {max(days)} (months {months})"
    return ""


def _deferred_missing_error(
    da_before, da, dim: str, key: str, value, absent: list | None, agg, source: str
) -> DeferredSelectMissing:
    """Build the refusal for a deferred select naming labels ``da`` doesn't hold.

    ``absent`` is the list of missing labels, or ``None`` for a range (which has no
    one label to name). Present labels print as plain python values.
    """
    present = sorted(set(np.asarray(da[dim].values).tolist()))
    span = _deferred_axis_span(da_before, dim, agg)
    if absent is None:
        found, hint = "", "Widen the range to cover some of those."
    elif isinstance(value, list | tuple):
        found = f" for {absent}"
        hint = f"Select from those, or use a record that covers {absent}."
    else:
        found = ""
        hint = f"Select one of those, or use a record that covers {value!r}."
    cause = f"{span}, so the {dim!r} axis" if span else f"the {dim!r} axis"
    return DeferredSelectMissing(
        f"{source!r}: select {key}={value!r} found no data{found} -- {cause} the "
        f"aggregate created holds only {present}. {hint}"
    )


def _check_deferred_labels(
    da_before, da, to_apply: dict[str, Any], agg, source: str, *, after=None
) -> None:
    """Refuse a deferred select naming a label the aggregate didn't produce.

    A deferred key (one naming an axis the aggregate created -- ``month``/``season``
    from a time groupby) is applied to ``da``, the aggregated array. That axis is a
    set of labels, not a continuum, so it has no "nearest": left to
    :func:`ocean_metrics.operators.select` a scalar silently snaps to a neighbour
    (``month=1`` on a July-October record gives July) and a list fails with a pandas
    "try method='nearest'" message. Instead each scalar/list label must be present
    exactly, else :class:`DeferredSelectMissing` names the absent labels, the span
    of ``da_before``'s time, and what the axis does hold. A range can't be judged
    before it is applied, so when ``after`` (``da`` once selected) is passed, a range
    key that left the axis empty is refused the same way.
    """
    from ocean_metrics import operators

    for key, value in to_apply.items():
        dim = operators.resolve_dim(da, key)
        if dim is None or dim not in da.coords:
            continue
        if operators._index_spec(value) is not None:
            continue
        if isinstance(value, slice) or (
            isinstance(value, dict) and ("min" in value or "max" in value)
        ):
            if after is not None and after.sizes.get(dim, 1) == 0:
                raise _deferred_missing_error(
                    da_before, da, dim, key, value, None, agg, source
                )
            continue
        if after is not None or isinstance(value, dict):
            continue
        labels = value if isinstance(value, list | tuple) else [value]
        have = set(np.asarray(da[dim].values).tolist())
        absent = [
            lab
            for lab in (x.item() if isinstance(x, np.generic) else x for x in labels)
            if lab not in have
        ]
        if absent:
            raise _deferred_missing_error(
                da_before, da, dim, key, value, absent, agg, source
            )


def _select_horizontal_then_aggregate(
    da, horizontal: dict[str, Any], agg: dict[str, Any] | None, source: str
):
    """Apply the horizontal ``select`` and non-vertical ``aggregate``, in that order.

    A ``select`` key ordinarily has to name an axis already standing on ``da``
    (selection precedes reduction — see the ordering note in :func:`_prepare`), but
    it can also name an axis the aggregation itself *creates*:
    ``{"time": {"groupby": "month", "reduce": "mean"}}`` renames ``time`` to
    ``month`` (:func:`ocean_metrics.operators.aggregate`), so a caller who wants one
    month of that climatology writes ``select={"month": 1}`` — a key that matches
    nothing until *after* the aggregate has run. Such a key is given a second try
    once the aggregate has run, rather than being silently skipped the way an axis
    a variable genuinely lacks is (:func:`ocean_metrics.operators.select`'s own
    contract, needed so one shared spec can cover several variables that don't all
    carry the same axes).

    That second try is exact: an axis the aggregate creates (month, season) is a
    set of labels with no "nearest", so a label that axis doesn't hold -- ``month=1``
    on a July-October record, ``season="DJF"`` once the groupby has dropped it -- is
    refused with :class:`DeferredSelectMissing`, naming what the axis does hold and
    the span of the source's time, rather than snapping to a neighbouring month or
    surfacing pandas' "try method='nearest'" text. A range that empties the axis is
    refused the same way.

    A key still unmatched after *both* tries draws a warning naming it, rather
    than vanishing without a trace — it is usually a typo, or a misunderstanding
    of what the aggregate produced (a groupby renames its dim to the grouping
    key), but the warning's own wording also covers the ordinary case of a select
    shared across variables that don't all carry the same axis, so it can be
    ignored there.
    """
    import warnings

    from ocean_metrics import _stacklevel, operators

    # A lone scalar lon/lat on a curvilinear source (or one paired with a range --
    # the bounded-line spelling) would otherwise die silently below: resolve_dim
    # finds no dimension for a 2-D lon/lat, so the key never joins `applied` and
    # falls through to `deferred` -> `still_unmatched` -> the generic "matched no
    # axis" warning at the end of this function, which says nothing about *why*.
    # Checked here, on the spec as the caller gave it, before either the point or
    # box branch below has had a chance to consume a *real* point's/box's keys.
    operators._refuse_curvilinear_line(da, horizontal, source)

    applied = {
        name
        for name in horizontal
        if (dim := operators.resolve_dim(da, name)) is not None and dim in da.dims
    }
    # A scalar lon+lat pair is a point request even when neither key names a
    # dimension on its own -- ROMS's curvilinear lon_rho/lat_rho are 2-D, so
    # resolve_dim above finds nothing for them, yet operators.select's point
    # branch (operators.point_in_spec) can still sample the source there. Without
    # this, a curvilinear point select would fall through to "matched no axis"
    # (see the warning below) instead of narrowing to a place. A lon/lat *range*
    # pair (a box) has the identical problem and the identical fix -- see
    # operators.box_in_spec/_box_selectable.
    if hit := operators._point_selectable(da, horizontal):
        applied |= {hit[0], hit[1]}
    if hit := operators._box_selectable(da, horizontal):
        applied |= {hit[0], hit[1]}
    da = operators.select(
        da, {k: v for k, v in horizontal.items() if k in applied}, subject=source
    )
    da_before = da
    da = operators.aggregate(da, agg)
    deferred = {k: v for k, v in horizontal.items() if k not in applied}
    if not deferred:
        return da
    still_unmatched = {
        k
        for k in deferred
        if (dim := operators.resolve_dim(da, k)) is None or dim not in da.dims
    }
    if to_apply := {k: v for k, v in deferred.items() if k not in still_unmatched}:
        _check_deferred_labels(da_before, da, to_apply, agg, source)
        selected = operators.select(da, to_apply, subject=source)
        _check_deferred_labels(da_before, da, to_apply, agg, source, after=selected)
        da = selected
    if still_unmatched:
        warnings.warn(
            f"{source!r}: select key(s) {sorted(still_unmatched)} matched no axis "
            f"before or after aggregate={agg!r} ran; the standing axes are "
            f"{sorted(da.dims)}. If one of these names an axis the aggregate "
            "creates -- a groupby renames its dim to the grouping key, e.g. time -> "
            "month -- check the spelling against what the aggregate actually "
            "produced. Otherwise this is the ordinary case of a select shared "
            "across variables that don't all carry the same axis, and can be "
            "ignored.",
            stacklevel=_stacklevel.find(),
        )
    return da


def _reindex_tolerance(sorted_levels: np.ndarray) -> float:
    """Half the largest gap between an observational lane's own, deduped and
    sorted, reported levels -- the tolerance :func:`_reindex_onto_literal_depths`
    reindexes an obs lane onto caller-named depths with.

    Small enough that a requested level genuinely *inside* the obs's own range
    still snaps to its nearest real level (a midpoint between two adjacent
    levels sits exactly half their gap away from each), but not so wide that a
    level clearly beyond the obs's deepest report gets pulled in as though it
    had been measured there. A single-level obs (nothing to take a gap from)
    gets a 1 m floor instead.
    """
    lv = np.asarray(sorted_levels, dtype="float64")
    if lv.size < 2:
        return 1.0
    return float(np.max(np.diff(lv)) / 2.0)


def _reindex_onto_literal_depths(
    da,
    zname: str,
    levels: np.ndarray,
    targets: list[float],
    source: str,
):
    """Put an observational lane onto exactly the caller-named ``targets``.

    Unlike the ordinary nearest-level ``isel`` (which always finds *some* real
    level, silently clamping a too-deep request to the obs's own deepest one),
    this reads the obs's real value near an in-range target and leaves a
    target beyond its deepest reported level genuinely ``NaN`` -- the caller
    named that literal depth, so it is honored, missing data and all, rather
    than quietly repeating a shallower reading. :func:`ocean_metrics.align.
    align`'s "always lands on the reference" rule then carries these
    NaN-below-obs levels straight through to the aligned pair, where the
    model lane -- already interpolated onto these same literal targets by
    :func:`ocean_metrics.roms.to_depth` -- is free to be finite there instead:
    the "see the model below the data" case this path exists for.

    A cast can log the same depth twice, or store its axis descending --
    :meth:`~xarray.DataArray.reindex` needs a unique, ascending index, so both
    are resolved first (``groupby(...).mean(...)``, which also collapses a
    duplicate to its honest mean, the same way an overlapping band's cells are
    averaged above).

    ``levels`` and ``targets`` are both metres, positive down: the caller has already
    read the obs's levels through its depth convention
    (:func:`ocean_metrics.depth_convention.positive_down_values`), so the coordinate
    this puts on the result is stamped as exactly that -- ``positive="down"``,
    ``units="m"`` and the already-normalised marker -- and downstream matching reads
    it without converting it a second time.
    """
    attrs = dict(da.attrs)
    da = da.assign_coords({zname: (zname, levels)}).groupby(zname).mean(zname)
    tol = _reindex_tolerance(da[zname].values)
    target_arr = np.asarray(targets, dtype="float64")
    da = da.reindex({zname: target_arr}, method="nearest", tolerance=tol)
    da.attrs = attrs
    da[zname].attrs.update(
        {"positive": "down", "units": "m", depth_convention_module.NORMALIZED_ATTR: 1}
    )
    if len(target_arr) == 1:
        da.attrs["actual_depth"] = float(target_arr[0])
    finite_levels = levels[np.isfinite(levels)]
    if finite_levels.size:
        deepest = float(np.max(finite_levels))
        below = [t for t in targets if t > deepest + tol]
        if below:
            import warnings

            from ocean_metrics import _stacklevel

            warnings.warn(
                f"{source!r}: an explicit depth list reaches {max(below):g} m, "
                f"{max(below) - deepest:g} m below this reference's deepest "
                f"observed level ({deepest:g} m) -- the observation has no "
                "data there (a gap on the plot), so the model at that depth "
                "is not scored against anything.",
                stacklevel=_stacklevel.find(),
            )
    return da


def _slab_band(da, axis: str) -> tuple[float, float]:
    """Return ``(lo, hi)`` of the horizontal axis a slab is averaged over.

    ``axis`` is the axis that *survives* (``"lat"`` for a longitude mean), so the
    band is the other one: read from ``attrs["region"]`` when a ``select`` box
    drove the crop -- the box as asked, which is what lets two lanes of one
    comparison, each cropped to the same box, agree on it exactly -- and from the
    data's own extent (:func:`ocean_metrics.align.bbox_of`) for a whole-domain slab.
    """
    from ocean_metrics.align import bbox_of

    region = da.attrs.get("region")
    lon_min, lat_min, lon_max, lat_max = region if region is not None else bbox_of(da)
    if axis == "lat":
        return float(lon_min), float(lon_max)
    return float(lat_min), float(lat_max)


def _slab_to_section(da, axis: str, band: tuple[float, float]):
    """Re-spell a slab -- a box averaged along one axis -- as a vertical section.

    ``axis`` is the horizontal axis that survived the mean (``"lat"`` after a
    longitude mean) and ``band`` the ``(lo, hi)`` range of the one that did not.
    What comes out is the shape a ``transect`` produces
    (:func:`ocean_metrics.transect.grid_slice`): the surviving dimension renamed
    :data:`~ocean_metrics.align.ALONG_DIM`, 1-D ``lon(along)``/``lat(along)`` riding
    on it with the averaged one held constant at the band's midpoint, and
    ``along`` the cumulative great-circle distance in km
    (:func:`ocean_metrics.transect._attach_along_coord`, the one place that decides
    what "along" means). Everything downstream that already knows a section --
    :func:`ocean_metrics.align.path_of`, ``_align_along_path``, the section plots --
    then handles a slab with no special case of its own.

    Two things say it was a slab rather than a path, both on ``along``'s attrs so
    they survive a cache round trip: ``axis_coord`` (the coordinate -- ``"lat"``
    or ``"lon"`` -- that should label the x axis, in degrees, instead of
    kilometres), and ``band_axis``/``band`` (what was averaged, and over what
    range, for a title to say "mean over 180-200E"). The surviving axis is sorted
    ascending first, so a north-to-south grid still draws left to right.

    Returned unchanged when there is nothing to make a section of: the surviving
    horizontal dimension is not there, or no vertical axis stands beside it (a
    slab of a 2-D field is just a line along the surviving axis, which whatever
    drew it before still draws).
    """
    import numpy as np

    from ocean_metrics import operators
    from ocean_metrics.align import ALONG_DIM
    from ocean_metrics.transect import _attach_along_coord

    hdim = operators.resolve_dim(da, "Y" if axis == "lat" else "X")
    if hdim is None or hdim not in da.dims:
        return da
    others = [str(d) for d in da.dims if d != hdim]
    zdim = operators.resolve_dim(da, "Z")
    if not any(d == zdim or _is_vertical_dim(da, d) for d in others):
        return da

    # An observational product that names its vertical axis its own way (Cravatte et
    # al.'s ADCP sections say ``DEPTH``) is found by cf-xarray's axis detection above,
    # but the section machinery downstream -- the "keep" list a comparison leaves
    # standing, ``_observational_vertical_to_z`` -- speaks the conventional names only
    # (:data:`~ocean_metrics.align.SECTION_VERTICAL_DIMS`), so it is brought onto
    # ``depth`` here. A native ``s_rho``/``s_w`` is left for its own refusal, and so is
    # a name that would collide with a ``depth`` already on the object.
    from ocean_metrics.align import SECTION_VERTICAL_DIMS

    if (
        zdim is not None
        and zdim in da.dims
        and zdim not in SECTION_VERTICAL_DIMS
        and zdim not in ("s_rho", "s_w")
        and "depth" not in da.coords
    ):
        da = da.rename({zdim: "depth"})

    values = np.asarray(da[hdim].values, dtype="float64")
    if values.size > 1 and values[0] > values[-1]:
        da = da.isel({hdim: slice(None, None, -1)})
        values = values[::-1]
    stale = [
        str(n)
        for n in da.coords
        if n in (operators._POINT_LON_KEYS | operators._POINT_LAT_KEYS) and n != hdim
    ]
    da = da.drop_vars(stale).rename({hdim: ALONG_DIM})
    # `rename` turned the surviving coordinate into `along` itself; the real
    # lon/lat pair is rebuilt from the values captured above.
    da = da.drop_vars(ALONG_DIM, errors="ignore")
    constant = np.full(values.shape, 0.5 * (band[0] + band[1]))
    lon, lat = (constant, values) if axis == "lat" else (values, constant)
    da = da.assign_coords({"lon": (ALONG_DIM, lon), "lat": (ALONG_DIM, lat)})
    da = _attach_along_coord(da, "lon", "lat", path_method="slab")
    da[ALONG_DIM].attrs.update(
        axis_coord=axis,
        band_axis="lon" if axis == "lat" else "lat",
        band=[float(band[0]), float(band[1])],
    )
    return da


def _prepare(
    obj,
    meta: dict[str, Any],
    variable: Any,
    select: dict[str, Any],
    aggregate: dict[str, Any] | None = None,
    *,
    source: str = "<unnamed>",
    detide: dict[str, Any] | None = None,
    literal_depths: bool = False,
    point_window: bool = False,
    depth_method: str = "nearest",
    over: Any = None,
    depth_convention: dict[str, Any] | None = None,
    obs_convention: Any = None,
):
    """Reduce a source to one comparable 2-D field (variable, aggregation, depth).

    ``variable`` is anything :func:`ocean_metrics.operators.resolve_variable` accepts:
    a name, or a combination such as ``{"sum": ["spChl", "diatChl", "diazChl"]}``.
    ``aggregate`` is a :func:`ocean_metrics.operators.aggregate` spec; ``None`` reduces
    **nothing** (see :data:`NO_AGGREGATION`), leaving whatever ``select`` left standing
    for the caller's consumer to draw or refuse.

    ``detide`` (``{"T": <hours>}``, or ``None`` to skip) runs the PL33 tidal low-pass
    filter (:func:`ocean_metrics.detide.detide`) on the just-resolved field, *before*
    ``select``/``aggregate`` get anywhere near the time axis -- unlike
    :meth:`Comparison._subtract_scalar_means`, which runs after alignment on an
    already-reduced pair, a tidal signal has to be filtered at its native sample rate,
    while every step still stands, or a select that narrows to one instant (or an
    aggregate that reduces time entirely) would leave nothing to filter along. A lane
    with no time dimension at this point (a plain ``profile`` cast's scalar time) has
    nothing detiding can do; that is warned about and left alone rather than raised,
    the same way :meth:`Comparison._subtract_scalar_means` warns rather than raises on
    a lane with no finite mean.

    ``literal_depths`` (only meaningful for a profile-shaped reference's observational
    lane -- see :data:`PROFILE_FEATURE_TYPES`) says whether ``select``'s depth list was
    named by the caller (``depths=``, or their own ``select={"depth": [...]}``) rather
    than auto-filled from the reference's own levels (see :func:`_profile_depth_plan`).
    When it is, the observational branch below reads the obs at exactly those depths
    (:func:`_reindex_onto_literal_depths`) -- NaN below its own deepest reported level,
    rather than the ordinary nearest-level ``isel``'s silent clamp -- so a caller who
    deliberately asked for a depth past the data gets to see the model there too.
    ``False`` (the default) is today's clamped behaviour, unchanged.

    ``point_window`` says whether this lane was already cropped to a small
    near-point horizontal window (see :func:`ocean_metrics.align.subset_to_bbox`'s
    own point branch) rather than left at its full gridded extent. A ROMS
    vertical transform (:func:`ocean_metrics.roms.to_depth`/``to_sigma0``, both
    below) runs xgcm's ``apply_ufunc`` once per *chunk* along whatever axes are
    not the vertical core dim -- for a lane chunked one time step per chunk (a
    ROMS history file, typically) and a long point time series (an ADCP mooring
    sampled continuously, unlike a CTD's sparse casts), that is one tiny task
    per time step, each paying its own interpolator setup, rather than one
    vectorized call. A point-cropped column is small enough to fit in memory
    outright (see :func:`_materialize_point_column`'s own byte ceiling below),
    so ``True`` here materializes it just before the transform, collapsing that
    per-chunk explosion into a single numpy pass -- a pure performance change,
    never taken for a gridded/full-domain lane, where eagerly loading would risk
    exhausting memory instead of saving time.

    ``depth_method`` picks how a fixed target depth (or list of them) is read off
    the model's native levels -- see :func:`_to_depth_targets`, which this passes
    straight through to. ``"nearest"`` (the default) snaps to the closest native
    level, chosen **per time step** against that step's own depth frame -- a level's
    true depth rides the free surface, so no one level stays the nearest through a
    tide (:func:`ocean_metrics.roms.nearest_depth_levels`, which also says what a
    target in the top or bottom half-cell gets: that cell's value, not NaN);
    ``"interp"`` (or ``"linear"``) instead linearly interpolates every step onto the
    target depth (:func:`ocean_metrics.roms.to_depth`, under the same frame and edge
    policy). The vertical counterpart of ``Comparison.time_method`` -- see that
    attribute's own docstring for the matching choice along time.

    ``depth_convention`` is the depth *frame* a ROMS lane's fixed depths are read in
    -- a plain mapping of ``origin`` (``"surface"``: metres below the moving free
    surface; ``"fixed"``: a position fixed in space), ``datum_z_m``, ``support`` and
    ``source`` (see :func:`_lane_conventions`). A comparison's test lane is handed its
    *reference's* (the model follows the observation), a bare field its own catalog
    entry's. It is passed to :func:`ocean_metrics.roms.to_depth`/``nearest_depth_levels``
    /``depth_band``; a ``support`` of ``"surface"``/``"bottom"`` on a single-depth
    request reads the model's own top/bottom cell instead (``attrs["depth_support"]``
    says so) and is ignored, with a warning, for a list or a band. The free surface
    that frame needs is kept through the early reduction, the detide and a transect
    (:func:`_with_free_surface`) rather than dropped. ``obs_convention`` is the lane's
    *own* resolved convention (a
    :class:`~ocean_metrics.depth_convention.ResolvedConvention`), which the observational
    branch reads its stored levels through -- sign, units -- so that every depth it
    compares, picks and reports is metres, positive down.
    ``None`` for either resolves it from ``meta`` and ``select``, so a direct caller
    needs to pass neither; ``select["depth_origin"]`` (:data:`DEPTH_ORIGIN_KEY`) is
    read for them here and popped, so it is never mistaken for an axis.

    ``over`` is the calling :class:`Comparison`'s own axis choice (``None`` for a
    bare :class:`~ocean_metrics.field.Field`, which never sets it) -- consulted only
    by the singleton-``timeSeriesProfile``-time squeeze below, to tell "time is
    being collapsed to one instant" (squeeze it, coordinate kept) apart from "time
    is the axis this comparison is scoring over" (leave it standing, however few
    steps survive narrowing -- a repeat-visit station left with exactly one cast
    inside the model's record is still one point to score, not zero dimensions).

    Resolving the variable *first*, and bailing out when it is absent, is
    deliberate: falling through to the whole dataset is both wasteful and unsafe —
    a bare ``.mean("time")`` chokes on whatever non-numeric fields ride along (ROMS'
    ``spherical`` flag), so "variable not found" must fail closed.
    """
    import warnings

    from ocean_metrics import _stacklevel, operators, roms, tabular, units
    from ocean_metrics.cf import find_coord

    # A point source arrives as a DataFrame (om.read's contract for a station), and
    # everything from resolve_variable down speaks xarray. Converting here rather than
    # in read() keeps that contract, and rather than in align() because a Field over one
    # station wants the same lane and never reaches align.
    if tabular.is_frame(obj):
        obj = tabular.to_dataset(obj, meta)

    # How this lane's depths are stored (``obs_convention``: sign, units) and matched
    # (``depth_convention``: the frame), resolved *before* the select is touched --
    # its depth_origin entry is one of the things they are resolved from.
    if depth_convention is None or obs_convention is None:
        _own, _frame = _lane_conventions(meta, variable, select, depth_convention)
        depth_convention = _frame
        if obs_convention is None:
            obs_convention = _own
    depth_convention = _complete_frame(depth_convention)

    # A transect is sliced first, on the whole Dataset, before anything else in this
    # function runs -- earlier than the horizontal select just below. Applying it to
    # the whole Dataset rather than to the one resolved variable keeps h/mask_rho/
    # Cs_r/Cs_w consistent with the sliced field for free: the ROMS ladder further
    # down re-attaches those from `obj` (see the "Static grid fields only" note), so
    # if `obj` is already sliced, whatever it re-attaches already matches. Popped
    # (not just read) so it never reaches the horizontal select below, which knows
    # nothing about it.
    # Never an axis: read above, and out of the select before any of it is applied.
    select.pop(DEPTH_ORIGIN_KEY, None)
    transect_spec = select.pop("transect", None)
    is_section = transect_spec is not None
    if is_section:
        from ocean_metrics.transect import apply_transect

        obj = apply_transect(obj, transect_spec, subject=source)

    depth = next((select[k] for k in _VERTICAL_KEYS if k in select), None)
    # The lane pipeline only averages a band; a request for the observed levels
    # ("average": False) is answered from saved pairs or not at all.
    _require_averaged_bands(depth)
    sigma = select.get("sigma0")
    if depth is not None and sigma is not None:
        raise ValueError(
            f"select cannot ask for both a depth ({depth!r}) and a density surface "
            f"(sigma0={sigma!r}) -- pick one vertical request."
        )
    # is_surface_request alone treats an absent depth the same as an explicit
    # "surface" -- exactly right for a label (see _selected_depth/_display_depth,
    # where the compare lane's own default is still surface) but wrong for the
    # reduction below, which must do nothing unless something was actually asked
    # for (see NO_AGGREGATION's rule for time, mirrored here for depth). So the
    # local flag requires an explicit request; the compare lane's own surface
    # default is injected into the select by Comparison._prepare_lane before this
    # function ever runs, so `depth` is already "surface" by the time a compare
    # lane with nothing named reaches here.
    surface = depth is not None and is_surface_request(depth)
    band = is_depth_band(depth)
    column = is_column_request(depth)
    # See _prepare's own literal_depths= paragraph above: honor a caller-named depth
    # list on the observational side too, rather than clamping it to the obs's own
    # deepest level. Scoped to profile-shaped featureTypes -- a gridded/timeSeries
    # reference has no "clamp to the deepest reported level" behavior to relax in the
    # first place.
    _deepen = (
        literal_depths and str(meta.get("featureType") or "") in PROFILE_FEATURE_TYPES
    )
    agg = NO_AGGREGATION if aggregate is None else aggregate
    # A registered calculator (mixed layer depth, ...) reads the whole water column
    # itself and returns a field with no vertical axis at all -- there is nothing
    # left for the surface/to_depth/depth_band machinery below to do, and a depth
    # selection alongside one is a contradiction worth saying so about rather than
    # silently ignoring (see the ValueError below). Expanded through DERIVED first:
    # a registered name pointing at a calculate-spec is one in every way that
    # matters here, even spelled as a plain string (see _expand_derived).
    expanded_variable = _expand_derived(variable)
    # A *layer* calculator is the exception: it takes the already-selected 2-D layer,
    # so its inner variable is resolved and the ladder runs as for a plain variable.
    layer = operators.layer_calculator(expanded_variable)
    calculated = (
        layer is None
        and isinstance(expanded_variable, dict)
        and "calculate" in expanded_variable
    )
    # A calculator sees the whole Dataset, so a time window must narrow that Dataset
    # *before* it runs -- left to the horizontal select below, a harmonic analysis
    # would fit the entire record and the window would only trim a result that no
    # longer has a time axis. Only the time keys move: a box crop stays below,
    # because a calculator may need neighbouring cells (u/v averaged onto rho).
    if calculated:
        from ocean_metrics.sources import _TIME_KEYS as _ALL_TIME_KEYS

        window = {k: select.pop(k) for k in list(select) if k in _ALL_TIME_KEYS}
        if window:
            obj = operators.select(obj, window, subject=source)

    da = operators.resolve_variable(obj, _probe_variable(variable))
    if da is None:
        return None, None

    detided = False
    if detide is not None:
        from ocean_metrics.detide import detide as _run_detide

        time_coord = find_coord(da, "time")
        if time_coord is None or time_coord.name not in da.dims:
            warnings.warn(
                f"detide={{'T': {detide['T']!r}}} was asked for {source!r}, but this "
                "lane has no time dimension to filter along (a profile's scalar cast "
                "time, most likely) -- nothing was detided.",
                stacklevel=_stacklevel.find(),
            )
        else:
            da = _run_detide(
                da,
                T=detide["T"],
                component="subtidal",
                max_gap=_max_gap_of(detide),
            )
            detided = True

    # A plain surface request is a free isel -- unlike to_depth/depth_band/to_sigma0,
    # it needs no grid attached and no water column, just the top s-level -- so it is
    # worth taking *before* the non-vertical reduction below, not after. Left in the
    # usual place (inside the elif meta.get("model") == "roms" ladder further down),
    # the reduction would run over every s_rho level a source happens to store, only
    # for the ladder to throw all but the top one away; the isel there becomes a
    # no-op once it has already happened here. Hoisted only for the plain scalar
    # case -- a band, a level list, or an isopycnal slice all still need the full
    # column, so they are left for the ladder. `surface` is only ever True for an
    # *explicit* "surface" (or a compare lane's injected default) now -- an absent
    # depth key means "leave the vertical axis alone", which the column branch
    # further down the ladder handles, sections included.
    if not calculated and sigma is None and surface and meta.get("model") == "roms":
        name = da.name or "field"
        # _as_named_dataset guards a grid constant (h, mask_rho, angle, ...)
        # against colliding with itself -- see its own docstring.
        da = roms.surface(_as_named_dataset(da, name), meta)[name]

    # Order matters three ways now. Selection precedes reduction, or "the mean of
    # January" would average the whole record. The *non-vertical* reduction runs
    # before the vertical step, so an expensive s-coordinate transform sees as few
    # fields as the reduction leaves it -- one, for a time mean; every step, now that
    # no reduction is the default, which is the cost of asking for every step. The
    # vertical part of the aggregation then collapses whatever the vertical selection
    # left standing. And a joint spatial mean over both horizontal axes (see
    # ocean_metrics.operators.spatial_mean_in_spec) runs *last*, after the vertical
    # ladder rather than here with the rest of the non-vertical reduction: to_depth/
    # to_sigma0 interpolate per column against horizontally-varying z_rho, and a
    # depth-band mean must collapse each column's own thickness weights before
    # columns are area-averaged together -- either would see no columns left if the
    # spatial mean ran first. A select key can also name an axis the aggregation
    # *creates* (groupby renames its dim to the grouping key) rather than one already
    # standing -- see :func:`_select_horizontal_then_aggregate`, which gives such a
    # key a second try once the aggregate has run.
    #
    # A slab -- a box averaged along exactly one horizontal axis, leaving the other
    # standing (see ocean_metrics.operators.slab_in_spec) -- is held back the same way
    # the joint mean is, and for the same reason: on a model grid the averaged axis
    # has to be averaged at *fixed depths*, after to_depth has interpolated every
    # column onto them, not across native s-levels whose depths differ column to
    # column. It runs just after the vertical aggregate below, then
    # _slab_to_section re-spells what is left as a section. A transect is a
    # different cut through space, so it is never also a slab.
    horizontal = {k: v for k, v in select.items() if k not in _ANY_VERTICAL_KEYS}
    slab_hit = None if is_section else operators.slab_in_spec(select, agg)
    slab_mean = {slab_hit[1]: agg[slab_hit[1]]} if slab_hit is not None else {}
    early_agg = {
        k: v
        for k, v in _without_horizontal_mean(_without_vertical(agg)).items()
        if k not in slab_mean
    }
    horizontal_mean = _horizontal_mean_part(_without_vertical(agg))
    if slab_hit is not None and operators._curvilinear_coords(da) is not None:
        _horizontal_keys = operators._POINT_LON_KEYS | operators._POINT_LAT_KEYS
        if operators.box_in_spec(horizontal) is None and any(
            k in horizontal for k in _horizontal_keys
        ):
            raise ValueError(
                f"{source!r}: select={horizontal!r} narrows only one of longitude/"
                "latitude, but this source's grid is curvilinear -- a lone range "
                "on a 2-D coordinate has no axis to narrow along, so it would "
                "silently match nothing. Give both as ranges (a box), e.g. "
                "select={'lon': {'min': ..., 'max': ...}, 'lat': {'min': ..., "
                "'max': ...}}, so the slab is averaged over the band you meant."
            )
    da = _select_horizontal_then_aggregate(da, horizontal, early_agg, source)

    _tsp_tdim = operators.resolve_dim(da, "T")
    if (
        str(meta.get("featureType") or "") == "timeSeriesProfile"
        and _tsp_tdim is not None
        and _tsp_tdim in da.dims
        and da.sizes[_tsp_tdim] == 1
    ):
        from ocean_metrics.align import TIME_DEPTH_OVER
        from ocean_metrics.operators import _CF_AXES

        # A period string (e.g. "2024-06-11", one visit's day) narrows time by
        # *slicing*, not by an exact-instant match -- xarray's own partial-date
        # indexing leaves the time dim standing at length 1 even when only one
        # step falls inside it, rather than collapsing it to a scalar coordinate
        # the way an exact-timestamp select already does. Left alone,
        # _require_reduced (in prepare_source, below this function) would squeeze
        # that dimension away with drop=True once the lane is checked/returned --
        # discarding the very timestamp ocean_metrics.align._sample_test_at_instant
        # needs to pick the model's nearest snapshot to this cast. Squeezed here
        # instead, coordinate kept, exactly as a genuine "profile" source's own
        # single-instant time coordinate already looks by construction
        # (see ocean_metrics.tabular._profile_dataset). resolve_dim (rather than a
        # literal "time" dim name) so a source whose time dim is spelled
        # differently -- SEANOE's ADCP moorings ship a `TIME` dim, say -- still
        # gets this treatment.
        #
        # Only when time is *not* the axis being scored, though: a repeat-visit
        # station whose casts happen to narrow down to exactly one inside the
        # test's own record (over="time", the mooring-at-a-depth reading, or
        # TIME_DEPTH_OVER, which keeps both axes standing) still wants that one
        # cast to reach match_axis as a genuine length-1 *dimension* -- squeezing
        # it away here left the reference with no axis to score over at all
        # (an uncaught ValueError out of match_axis, not the gentler NoValidData
        # an empty-but-present axis gets), aborting the whole compare() batch
        # instead of scoring this one station's single available point.
        over_is_time = _CF_AXES.get(over) == "time" or over == TIME_DEPTH_OVER
        if not over_is_time:
            da = da.squeeze(_tsp_tdim, drop=False)

    # The observational depth axis, bound only by the ladder's final `else:` (the
    # branch an observational lane takes) -- and read again below, by the profile
    # pruning, for *any* lane whose catalog entry says it is a profile. A ROMS lane
    # never takes that branch, yet a one-cell ROMS file an older catalog labelled
    # `timeSeriesProfile` (or a calculated variable on a profile lane) reaches the
    # pruning all the same: no observational axis to prune is a perfectly good answer
    # there, an UnboundLocalError is not.
    zname = None
    if calculated:
        # A plain surface request is not a contradiction here: it is the default
        # Comparison._prepare_lane/Field._surfaced() inject for *every* grid lane
        # that names no depth at all (so a calculated variable shares their cache
        # entry rather than needing its own carve-out at each injection site) --
        # a caller-visible no-op for a calculator, which never had a vertical axis
        # to take "surface" from in the first place. A real depth, a band, a level
        # list, or sigma0 is still a genuine contradiction and still refused.
        bad = (
            "sigma0"
            if sigma is not None
            else "depth"
            if (depth is not None and not surface)
            else None
        )
        if bad is not None:
            raise ValueError(
                f"{variable!r} is a registered calculator, which already reduces "
                "the vertical axis itself (mixed layer depth is a single number per "
                "water column, not a level of one) -- "
                f"select={{{bad!r}: ...}} does not apply to it. Drop the {bad} key, "
                "or select on one of the plain variables it is computed from instead."
            )
    elif sigma is not None and meta.get("model") != "roms":
        raise ValueError(
            f"select={{'sigma0': {sigma!r}}} needs a ROMS source: an isopycnal is "
            "read off the model's own temperature/salinity field, and there is no "
            "way to compute one for an observational or already-gridded product "
            "here. Use select={'depth': ...} instead, or apply this to the model "
            "source directly."
        )
    elif meta.get("model") == "roms":
        name = da.name or "field"
        s_dim = meta.get("vertical", {}).get("s_dim", "s_rho")
        if (
            operators.resolve_dim(da, "Z") is None
            and s_dim not in da.dims
            and "s_w" not in da.dims
        ):
            # A 2-D grid constant (h, mask_rho, angle, zeta, ...) has no vertical
            # axis to select or reduce -- every branch below exists to isel,
            # interpolate, or band-average *that* axis, and assumes one is
            # present (down to depth_band's add_interface_coord needing
            # sigma_w/Cs_w a 2-D field never had). Left as-is, exactly as a
            # non-ROMS 2-D field with no depth key would be: nothing here is
            # this field's to reduce. FieldSet.plot's own family-classification
            # pass (Field.family, read before a map is surfaced) reaches this
            # branch with the *raw*, unsurfaced select, so a bare grid-constant
            # Field/FieldSet member takes this path routinely, not as an edge
            # case.
            pass
        else:
            # The vertical transform needs a Dataset carrying the grid; a DataArray
            # brings its coordinates (h, mask, Cs_r, ...) along, so this round trip
            # keeps everything roms.surface/to_depth reads. _as_named_dataset
            # guards against da naming one of its own coordinates (a promoted
            # grid constant that -- unlike h/mask_rho above -- does carry a
            # vertical axis, e.g. Cs_r/sigma_r).
            if slab_hit is not None and (depth is None or column):
                raise ValueError(
                    f"{source!r}: a slab (a box averaged along "
                    f"{'longitude' if slab_hit[0] == 'lat' else 'latitude'}) needs "
                    "fixed depths to average at -- a model's native s-levels sit at "
                    "a different depth in every column, so averaging them across "
                    "columns would mix depths. Give a depth list, e.g. "
                    "select={'depth': [0, 50, 100, 200, 500]}."
                )
            sub = _as_named_dataset(da, name)
            # A DataArray only carries coordinates sharing its dimensions, so the
            # interface-grid variables (on s_w, which a tracer has no part of) are
            # dropped by to_dataset. They are exactly what depth_average needs.
            for grid_var in ("sigma_w", "Cs_w", "sigma_r", "Cs_r", "h"):
                if grid_var in obj.variables and grid_var not in sub.variables:
                    grid_values = obj[grid_var]
                    if horizontal and grid_values.ndim == 2:
                        # the bathymetry, cut to the same box as the field (a box
                        # narrower than the domain leaves it on columns the field
                        # no longer has)
                        grid_values = _select_horizontal_then_aggregate(
                            grid_values, horizontal, None, source
                        )
                    sub = sub.assign({grid_var: grid_values})
            # The free surface too, reduced as the field was (see _with_free_surface):
            # a depth is matched in a frame built from it -- below the instantaneous
            # surface, per time step, or in the frame of the time-mean field -- and a
            # flat zeta=0 would put that frame up to a tidal range out of step with the
            # data. Not for a request that is not a depth match: the model's own top
            # level, an isopycnal, and a section drawn on its native levels (below).
            if sigma is None and not surface and not (is_section and depth is None):
                sub = _with_free_surface(
                    sub,
                    obj,
                    da,
                    meta,
                    horizontal,
                    early_agg,
                    detide if detided else None,
                    source,
                )
            support_cell = None
            if is_section and depth is None:
                # A section with no depth request draws the model's own s-levels --
                # no transform, so no xgcm grid needed and nothing interpolated. But
                # add_depth_coord still runs: without it the vertical axis would be
                # bare sigma-level *indices* (0..N-1), which say nothing about where
                # in the water column they actually are. Attaching z_rho is a
                # coordinate assignment, not an interpolation, so it costs nothing
                # extra here the way to_depth's transform would.
                #
                # Always recomputed with zero_zeta=True, *overwriting* whatever
                # z_rho standardize already attached at load time (never skipped
                # via an "if 'z_rho' not in sub.coords" guard, since it already is
                # -- that z_rho was built from a zeta already land-masked to NaN
                # there, see roms.standardize). A section draws this coordinate as
                # a plot *mesh*, not a water column to interpolate data onto: the
                # seafloor under land is still known (it's h, never masked), so the
                # mesh has no business going NaN there. Forcing zero_zeta here
                # replaces that NaN with the same zeta-free, h-only depth
                # add_depth_coord already falls back to when there is no zeta at
                # all -- finite everywhere, and off by at most zeta's own ~1 m
                # against an h of hundreds to thousands, invisible at section
                # scale. See ocean_metrics.plot.section.prepare_section, which no
                # longer has (or needs) a placeholder fill for a NaN it will now
                # never receive.
                #
                # This is the plot mesh and nothing else: no depth is ever matched
                # against it. Every branch that does match one (below) is handed the
                # real, reduced free surface by _with_free_surface instead, which this
                # branch deliberately skips -- a section on its native levels has no
                # observation depth to be in a frame with.
                sub = roms.add_depth_coord(sub, meta, zero_zeta=True)
            elif sigma is not None:
                # An isopycnal slice needs the full water column of temperature and
                # salinity, not just the one variable this lane resolved -- reduced by
                # the *same* horizontal select and non-vertical aggregate the sliced
                # variable already went through (not the raw column), or the target
                # density would still vary along an axis (e.g. time) the field being
                # sliced no longer has, which xgcm's transform cannot reconcile.
                for standard_name in (
                    "sea_water_potential_temperature",
                    "sea_water_practical_salinity",
                ):
                    column = units.find_variable(obj, standard_name)
                    if column is None:
                        raise ValueError(
                            f"an isopycnal slice needs {standard_name!r}, which is not "
                            "in this dataset (or not standardized to that name -- "
                            "check the catalog entry's standard_names map, or that the "
                            "source actually carries it)."
                        )
                    column = _select_horizontal_then_aggregate(
                        column, horizontal, early_agg, source
                    )
                    sub = sub.assign({standard_name: column})
                targets = (
                    [float(v) for v in sigma]
                    if isinstance(sigma, list | tuple)
                    else float(sigma)
                )
                sub = _materialize_point_column(sub, point_window)
                sub = roms.to_sigma0(sub, meta, targets)
            elif surface:
                # A no-op when the hoist above already ran (s_dim is gone
                # from sub's dims, so roms.surface's own guard skips the
                # isel) -- kept unconditional rather than tracked with a
                # flag, since re-entering an already-surfaced dataset costs
                # nothing and one fewer branch is one fewer thing to keep in
                # sync.
                sub = roms.surface(sub, meta)
            elif band:
                # A band is averaged over native cells with thickness weights, not
                # interpolated: above the shallowest cell *centre* -- 7 m down in deep
                # water on this grid -- there is nothing to interpolate from, so a
                # target grid over 0-10 m would be mostly NaN offshore.
                # A *selection*: keeps the cells and their thickness weights, so the
                # vertical aggregation below decides how to collapse them.
                if depth_convention["support"] != "point":
                    _warn_support_ignored(depth_convention["support"], depth, source)
                sub = roms.depth_band(
                    sub, meta, depth["min"], depth["max"], convention=depth_convention
                )
            elif column or depth is None:
                # The whole water column, native levels standing: an unbounded band --
                # every cell overlaps a 0..inf m range, so nothing is excluded, but the
                # cells still come back with real depth_band()/depth_average() weights
                # attached (unlike the plain add_depth_coord the is_section branch
                # above uses), so {"Z": "mean"} on a column request is the same
                # thickness-weighted mean a band gives, not an unweighted one. An absent
                # depth key reaches here too now (a bare field() call, never a compare
                # lane -- see `surface`'s definition above) and gets the identical
                # treatment: nothing reduced, nothing assumed, just the coordinates a
                # profile/section/{"Z": ...} consumer needs attached.
                #
                # Always read from the surface: every cell is wanted whatever the
                # tide, so what the weights should be is each cell's real thickness,
                # (h + zeta) * ds. A fixed-frame 0..inf band would instead clip the
                # part of the top cell above mean sea level whenever zeta > 0.
                sub = roms.depth_band(
                    sub, meta, 0.0, float("inf"), convention={"origin": "surface"}
                )
            elif isinstance(depth, list | tuple) and any(
                is_surface_request(d) for d in depth
            ):
                # "surface" beside numbers, e.g. ["surface", 50, 100]: no single
                # vertical operation produces that, so the levels are assembled.
                if depth_convention["support"] != "point":
                    _warn_support_ignored(depth_convention["support"], depth, source)
                sub = _surface_and_levels(
                    sub,
                    meta,
                    name,
                    depth,
                    depth_method=depth_method,
                    convention=depth_convention,
                )
            else:
                # A list gives several levels in one field, which the vertical
                # aggregation then collapses; a scalar gives one level and no axis.
                try:
                    targets = (
                        [float(d) for d in depth]
                        if isinstance(depth, list | tuple)
                        else float(depth)
                    )
                except (TypeError, ValueError):
                    raise ValueError(
                        f"cannot read {depth!r} as a depth selection: use meters (50), "
                        '"surface", a band ({"min": 0, "max": 10}), or a list mixing '
                        'meters and "surface" (["surface", 50, 100]).'
                    ) from None
                support = depth_convention["support"]
                if support != "point" and isinstance(targets, float):
                    # support="surface"/"bottom": the observation is of the model's
                    # own top/bottom cell (a satellite skin, a seabed sensor), not of
                    # a depth -- so no depth is matched, and the cell is never NaN
                    # for want of a level at the target or a tide that moved it.
                    pick = roms.surface if support == "surface" else roms.bottom
                    sub = pick(sub, meta)
                    support_cell = support
                else:
                    if support != "point":
                        _warn_support_ignored(support, depth, source)
                    sub = _materialize_point_column(sub, point_window)
                    sub = _to_depth_targets(
                        sub,
                        meta,
                        targets,
                        depth_method=depth_method,
                        convention=depth_convention,
                    )
            da = sub[name]
            if support_cell is not None:
                da.attrs["depth_support"] = support_cell
            # Squeeze only a single interpolated level *of a scalar request*: a
            # scalar depth collapses the axis by itself (as `.sel` does
            # everywhere), while a list or band leaves several levels for
            # the vertical aggregation to reduce. Squeezing unconditionally
            # used to discard every level but the first, silently. A list of
            # exactly one level is still a list: it asked for an axis (a profile
            # with a single depth scores along it, over="Z"), and a lane that
            # lost it left match_axis nothing to score over. Whatever consumer
            # wants a map anyway squeezes the leftover singleton itself
            # (_require_reduced), so only a lane that scores along the axis keeps it.
            if (
                "z" in da.dims
                and da.sizes["z"] == 1
                and not isinstance(depth, list | tuple)
            ):
                da = da.isel(z=0)
            if (
                "sigma0" in da.dims
                and da.sizes["sigma0"] == 1
                and not isinstance(sigma, list | tuple)
            ):
                da = da.isel(sigma0=0)
    else:
        # observational depth axes vary: real metres, or an index with depths alongside.
        # The catalog's own declared axis name wins when there is one -- meta["axes"]
        # is where a builder records "this raw variable is the Z axis" (WHOTS' `DEPTH`,
        # say), the same map axes["T"] already reads for time, and it says so with
        # certainty a heuristic (cf-xarray attrs, or a lowercase name guess) cannot.
        # resolve_dim is the fallback for a source with no such declaration.
        zname = (meta.get("axes") or {}).get("Z")
        if zname is None or zname not in da.dims:
            zname = operators.resolve_dim(da, "Z")
        if column:
            raise ValueError(
                f"select={{'depth': {COLUMN!r}}} names the model's own native "
                "levels, which an observational product has none of -- it "
                f"already reports at its own standard levels{f' ({zname!r})' if zname else ''}. "
                "A bare om.field() call already keeps every one of them standing "
                "with no depth key at all; a Comparison needs them named "
                "explicitly (one, several, or a {'min', 'max'} band), since its "
                "own unset default is the surface."
            )
        if zname is not None and depth is not None:
            # An absent depth key leaves the whole reported column standing --
            # no isel, no actual_depth, no ragged-station warning below -- the
            # same "nothing reduced unless named" rule the model side's column
            # branch just took. A bare field() call is the only way to reach
            # here with `depth is None`; the compare lane's own default is
            # injected as an explicit "surface" before this function ever runs.
            # A separate real-metres variable alongside the index (WOA/GLODAP-style
            # "Depth", say) wins over the axis's own values when one is present --
            # found the same vocab-backed way as every other incoming coordinate in
            # this package (case-insensitive, not just the one capitalization),
            # rather than only "Depth" exactly. Excluded when it resolves back to
            # the axis's own coordinate (zname): that case is already `da[zname]`.
            _depth_var = find_coord(obj, "vertical")
            _levels_var = (
                _depth_var
                if _depth_var is not None and str(_depth_var.name) != zname
                else da[zname]
            )
            # Metres, positive down, whichever way the source stores them (a height, a
            # pressure in dbar): every pick, band test and reported depth below -- and
            # the depths the model was matched at -- are on that one scale. The
            # standing coordinate itself is left as the source wrote it, attrs and
            # all, for the downstream matching to read.
            levels = depth_convention_module.positive_down_values(
                np.asarray(_levels_var), _levels_var.attrs, convention=obs_convention
            )
            if band:
                if _deepen:
                    warnings.warn(
                        f"{source!r}: an explicit depth list past the observed "
                        "range only applies to a discrete depth list "
                        '(depths=[...] or select={"depth": [...]}) -- a '
                        '{"min", "max"} band still takes the levels inside it '
                        "(and is an error when none fall inside).",
                        stacklevel=_stacklevel.find(),
                    )
                # Observational products report at standard levels, so a band is just
                # the levels inside it -- no cell thicknesses to weight by, and
                # inventing some would imply structure the product does not claim.
                # Left standing for the vertical aggregation, like the model side.
                inside = np.where((levels >= depth["min"]) & (levels <= depth["max"]))[
                    0
                ]
                if inside.size == 0:
                    point_like = str(meta.get("featureType") or "")
                    if point_like in _SINGLE_POSITION_FEATURE_TYPES:
                        # A cast, a repeat-visit station or a one-instrument mooring
                        # has *no* data in a layer none of its levels falls in: taking
                        # the nearest level would silently pool an out-of-range depth
                        # into the layer's average. (Compare/Comparison refuse this
                        # earlier, in _depth_request_problem; this is the safety net
                        # for anything that reaches the lane directly.)
                        problem = _no_data_in_layer(
                            [(float(depth["min"]), float(depth["max"]))],
                            np.unique(levels[np.isfinite(levels)]),
                        )
                        raise ValueError(
                            f"{source!r} {problem.reason}. {problem.advice}".strip()
                        )
                    # A gridded product's standard levels are all it has, so a band
                    # between them takes the nearest one.
                    inside = [int(np.abs(levels - depth["min"]).argmin())]
                attrs = dict(da.attrs)
                da = da.isel({zname: list(inside)})
                da.attrs = attrs
                # A vertical aggregate later in this function collapses these levels
                # to one value regardless -- the ordinary (non-profile) comparison --
                # so the mean is still the honest summary to attach here. Only a
                # *surviving* multi-level axis (no vertical aggregate coming) skips
                # this: one number cannot label an axis a profile still needs whole.
                if len(inside) == 1 or _vertical_only(agg):
                    da.attrs["actual_depth"] = float(np.mean(levels[list(inside)]))
            elif isinstance(depth, list | tuple):
                # "surface" in a list means what it means as a scalar here: the
                # nearest standard level to 0 m (products report at real levels, so
                # the row honestly labels itself with the level it is).
                targets = [0.0 if is_surface_request(d) else float(d) for d in depth]
                if _deepen:
                    # A caller-named depth list is honored literally: read at exactly
                    # these targets, NaN below the obs's own deepest report, rather
                    # than the ordinary nearest-level clamp just below.
                    da = _reindex_onto_literal_depths(
                        da, zname, levels, targets, source
                    )
                else:
                    keep = [int(np.abs(levels - t).argmin()) for t in targets]
                    attrs = dict(da.attrs)
                    da = da.isel({zname: keep})
                    da.attrs = attrs
                    # Same rule as the band above: skip only when these levels are
                    # genuinely going to survive (no vertical aggregate collapsing
                    # them).
                    if len(keep) == 1 or _vertical_only(agg):
                        da.attrs["actual_depth"] = float(np.mean(levels[keep]))
            else:
                target = 0.0 if surface else float(depth)
                k = int(np.abs(levels - target).argmin())
                da = da.isel({zname: k})
                da.attrs["actual_depth"] = float(levels[k])
                _ragged_tdim = operators.resolve_dim(da, "T")
                if (
                    str(meta.get("featureType") or "") == "timeSeriesProfile"
                    and _ragged_tdim is not None
                    and _ragged_tdim in da.dims
                    and da.sizes[_ragged_tdim] > 0
                ):
                    # A ragged station's nearest level to `target` is real for some
                    # visits and simply never sampled on others (see
                    # ocean_metrics.tabular._timeseriesprofile_dataset's NaN holes) --
                    # unlike a mooring's own fixed instrument depth, where every
                    # step at that level is a real reading. A mostly-empty series
                    # here usually means the wrong level was picked for how this
                    # station was actually sampled, not that the model has nothing
                    # to compare against.
                    finite_frac = float(np.isfinite(da).mean())
                    if finite_frac < 0.5:
                        warnings.warn(
                            f"{source!r}: {levels[k]:g} m (nearest to "
                            f"{target:g} m) has data on only "
                            f"{finite_frac:.0%} of this station's visits -- a "
                            "ragged timeSeriesProfile station samples different "
                            "depths on different visits, so one fixed level can "
                            "be sparse. Pass depths=[...] for a level this "
                            'station actually visits often, select={"depth": '
                            '{"min": ..., "max": ...}} for a band, or select='
                            '{"time": <one visit>} to compare a single cast '
                            "over its own depths instead.",
                            stacklevel=_stacklevel.find(),
                        )

    if (
        da is not None
        and not _deepen
        and str(meta.get("featureType") or "") in PROFILE_FEATURE_TYPES
        and zname is not None
        and zname in da.dims
        and operators.resolve_dim(da, "T") not in da.dims
    ):
        # A profile's own declared levels, or a ragged station's own union of
        # levels (every visit's distinct depths pooled together, written by
        # _profile_depth_plan's timeSeriesProfile branch), is what "keep the
        # whole depth axis standing" means here -- but a plain cast's axis can
        # itself carry levels this variable was never actually measured at, and
        # a ragged station's one visit only ever sampled a handful of its
        # station-wide union. Once time has narrowed to one cast (no "time"
        # dimension left -- a plain profile has none to begin with; a
        # timeSeriesProfile gets there via the singleton-time squeeze above),
        # every level this cast did not sample is NaN by construction, and is
        # dropped here rather than handed to align()'s vertical interpolation
        # (_match_vertical) as if it were a real gap the model should be
        # interpolated onto too -- the cast is compared on exactly the depths
        # it actually has. Skipped when _deepen already put exactly the
        # caller's own literal depths here (including any deliberately below
        # the obs's own range) -- those NaN levels are the point, not a hole
        # to prune.
        da = da.dropna(zname, how="all")

    if da is None:
        return None, None
    # Now the vertical reduction, on whatever the vertical selection left: one level
    # (already collapsed), several interpolated levels, or a weighted band.
    da = operators.aggregate(da, _vertical_only(agg))
    if layer is not None:
        # After the vertical reduction, before any horizontal one: the calculator
        # sees the one layer the depth select asked for (of the time-aggregated
        # field -- early_agg already ran, as a climatology reference would be).
        da = _apply_layer(
            da,
            expanded_variable,
            layer[0],
            meta,
            source,
            depth_method,
            (depth, surface, band, column, sigma),
        )
    # Then, last of all, the joint horizontal mean -- see the ordering note above.
    # By now `da` is one map (or one map per surviving non-horizontal axis, if the
    # caller kept one standing), so the area-weighted reduction operates on exactly
    # what select= narrowed it to, whatever vertical shape that field is in.
    if horizontal_mean:
        da = operators.aggregate(da, horizontal_mean)
    if slab_mean:
        # The band the averaged axis spanned, read before the mean removes the
        # coordinate it would come from: the box as asked (attrs["region"], the
        # same source _horizontal_mean uses for its midpoint, so two lanes sharing
        # one select land on exactly the same constant) or the data's own extent.
        band = _slab_band(da, slab_hit[0])
        da = operators.aggregate(da, slab_mean)
        da = _slab_to_section(da, slab_hit[0], band)
    # A station carries its instrument depth as a scalar coordinate rather than an axis
    # to select from (see ocean_metrics.tabular.depth_of), so the depth actually compared
    # is read off the lane itself. Reported the same way as an observational level's:
    # through prepare_source, the lane cache, and the metrics row's `obs_depth`.
    if "actual_depth" not in da.attrs:
        _station_depth = find_coord(da, "vertical")
        if _station_depth is not None and not _station_depth.dims:
            da.attrs["actual_depth"] = float(
                depth_convention_module.positive_down_values(
                    float(_station_depth),
                    _station_depth.attrs,
                    convention=obs_convention,
                )
            )
        elif da.attrs.get("depth_m") is not None:
            # A station's depth also rides on the variable's attrs, which is what is
            # left once a reduction has dropped a coordinate along time -- so the
            # metrics row still reports the depth the comparison was made at.
            da.attrs["actual_depth"] = float(da.attrs["depth_m"])
    return units.convert_units(da), da.attrs.get("actual_depth")


def _apply_layer(da, spec, name, meta, source, depth_method, request):
    """Apply layer calculator ``name`` to ``da``, warning on what would corrupt it.

    A ROMS layer picked by nearest level jumps between s-levels from column to column.
    (Native s-levels left standing are refused by
    :func:`ocean_metrics.operators.apply_layer_calculator` itself.) ``request`` is
    ``_prepare``'s ``(depth, surface, band, column, sigma)``.
    """
    import warnings

    from ocean_metrics import _stacklevel, operators

    depth, surface, band, column, sigma = request
    if (
        meta.get("model") == "roms"
        and depth_method == "nearest"
        and sigma is None
        and depth is not None
        and not (surface or band or column)
    ):
        warnings.warn(
            f"{source!r}: depth_method='nearest' picks a different s-level from "
            "column to column, which corrupts the horizontal derivatives "
            f"{name!r} takes; use depth_method='interp'.",
            stacklevel=_stacklevel.find(),
        )
    return operators.apply_layer_calculator(da, spec)


#: Size (bytes) past which a source's largest *storage* chunk is worth a warning, before
#: :func:`_prepare` ever runs. Unlike :data:`LOAD_WARN_BYTES` below, which inspects the
#: field :func:`_prepare` hands back -- already reduced to whatever ``select``/
#: ``aggregate`` left standing, routinely megabytes -- this looks at the chunk dask
#: actually has to read: for a kerchunk reference over per-timestep ROMS output, one
#: whole time record's full water column. A reduction that runs before a selection
#: narrows it (see the ordering note in :func:`_prepare`) pulls every one of those into
#: memory at once, on however many threads dask has -- exactly the failure
#: ``LOAD_WARN_BYTES`` cannot see coming, since by the time it looks the damage (or the
#: kernel) is already done.
CHUNK_WARN_BYTES = 512 * 1024**2


def _warn_if_chunk_is_large(obj: Any, source: str) -> None:
    """Warn once if a variable in ``obj`` stores a chunk over :data:`CHUNK_WARN_BYTES`.

    Runs on whatever :func:`ocean_metrics.read` returned, before :func:`_prepare`
    reduces anything. Silently does nothing for a source with no ``data_vars`` at
    all -- a DataFrame station, a read that returned ``None`` -- and for one with
    no dask-backed variables (already loaded into memory, nothing left for a chunk
    to hide behind).
    """
    data_vars = getattr(obj, "data_vars", None)
    if data_vars is None:
        return
    worst_bytes = 0
    worst_name = None
    for name, da in data_vars.items():
        if da.chunks is None:
            continue
        max_elems = 1
        for sizes in da.chunks:
            max_elems *= max(sizes)
        nbytes = max_elems * da.dtype.itemsize
        if nbytes > worst_bytes:
            worst_bytes, worst_name = nbytes, name
    if worst_bytes > CHUNK_WARN_BYTES:
        import warnings

        from ocean_metrics import _stacklevel

        warnings.warn(
            f"{source!r}'s {worst_name!r} is stored in chunks up to "
            f"{worst_bytes / 1024**2:.0f} MB. Reading it -- and any reduction that "
            "runs before a selection narrows it, such as a time mean ahead of a "
            "depth pick -- pulls that much into memory per chunk, times however "
            "many chunks the reduction touches at once. If the store is "
            "uncompressed, rebuild its kerchunk reference with a smaller chunk "
            "grid (ocean_metrics.build.make_kerchunk(..., target_chunk_mb=...) or "
            "subchunk={...}). A compressed store can't be split after the fact -- "
            "repack the source files with smaller chunks (nccopy/h5repack) "
            "instead, or limit concurrency in the meantime with "
            "dask.config.set(num_workers=...).",
            stacklevel=_stacklevel.find(),
        )


#: Size (bytes) past which :func:`prepare_source` says so before loading a lane. Not a
#: cap: a year of daily output really is that large and refusing to read it would be
#: worse than taking a while over it. But the load is eager (see below), so an extra
#: axis nobody meant to keep is worth catching before the memory is spent, not after.
LOAD_WARN_BYTES = 2 * 1024**3

#: Source data (bytes) one compute of a lane's load may span along time -- see
#: :func:`_load_by_time`. About two steps of a 4 km, 100-level float64 field.
LOAD_BATCH_BYTES = 2 * 1024**3

#: Most computes :func:`_load_by_time` splits one load into: past it the batches grow
#: instead, so a long record of small steps is not paid for in per-compute overhead.
MAX_LOAD_BATCHES = 200


def _bytes_per_step(obj, tdim: str) -> int:
    """Return the bytes one ``tdim`` step of ``obj``'s largest lazy variable holds.

    A stand-in for what reading one step of a lane costs: the variable a lane reads is
    usually the largest it has (a 3-D tracer beside 2-D fields), and a combination
    (a sum of pools) leaves the whole dataset standing, so this is a size per variable
    read, not a total. 0 for a frame (a point source), a numpy-backed dataset, or one
    with no ``tdim``.
    """
    sizes = [
        var.nbytes // var.sizes[tdim]
        for var in getattr(obj, "data_vars", {}).values()
        if var.chunks is not None and tdim in var.dims and var.sizes[tdim]
    ]
    return max(sizes, default=0)


def _load_by_time(da, tdim: str | None, step_bytes: int):
    """Load ``da``, a few time steps per compute, when a step of its source is large.

    One compute over a long record of large steps (a whole-domain mean of a year of
    3-D restarts, matched to depths) leaves dask's local scheduler free to start every
    step's reads, frames and column rechunks long before the reductions that finish
    them -- it ran a year of 4 km restarts to ~96 GB, about one 3-D field held per step.
    How far ahead it runs depends on the graph's shape, not on anything this package
    controls, so the record is cut instead: whole ``tdim`` chunks at a time, about
    :data:`LOAD_BATCH_BYTES` of source per compute (``step_bytes`` a step, from
    :func:`_bytes_per_step`), and never more than :data:`MAX_LOAD_BATCHES` computes.
    Each value is still computed by the very same tasks, so the result is identical;
    only how many steps are in flight changes. A numpy-backed ``da``, one with no
    ``tdim``, or a record that fits in one batch loads in one compute, as before.
    """
    import math

    import numpy as np

    if da.chunks is None or tdim is None or tdim not in da.dims or step_bytes <= 0:
        return da.load()
    axis = da.get_axis_num(tdim)
    sizes = da.chunks[axis]
    n = da.sizes[tdim]
    per_batch = max(1, LOAD_BATCH_BYTES // step_bytes, math.ceil(n / MAX_LOAD_BATCHES))
    if n <= per_batch:
        return da.load()
    data = np.empty(da.shape, dtype=da.dtype)
    start = 0
    i = 0
    while i < len(sizes):
        stop = start + sizes[i]
        i += 1
        # Whole chunks only: a chunk cut across two batches would be computed twice.
        while i < len(sizes) and stop - start + sizes[i] <= per_batch:
            stop += sizes[i]
            i += 1
        where = (slice(None),) * axis + (slice(start, stop),)
        data[where] = da.data[where].compute()
        start = stop
    # .load() for any coordinate that is still lazy, as the one-compute load did.
    return da.copy(data=data).load()


#: Ceiling (bytes) for :func:`_materialize_point_column`'s eager load. A 3x3-cell
#: column, every s-level, a multi-month hourly deployment, is tens of MB -- this
#: only refuses a pathological point lane (a station kept for a decade at native
#: frequency, say), where materializing everything at once would trade the
#: per-chunk task explosion for an out-of-memory error instead of fixing it.
POINT_COLUMN_MATERIALIZE_MAX_BYTES = 512 * 1024**2


def _materialize_point_column(sub, point_window: bool):
    """Load a small, point-cropped column into memory before an xgcm transform.

    :func:`ocean_metrics.roms.to_depth`/``to_sigma0`` run xgcm's ``apply_ufunc``
    once per chunk outside the vertical core dim -- for a lane already narrowed
    to a near-point horizontal window (``point_window=True``, see :func:`_prepare`'s
    own paragraph on this) but still chunked one time step per chunk upstream (a
    ROMS history file, typically), that means one tiny transform task per time
    step: fine for a CTD's dozen sparse casts, but an ADCP mooring's thousands of
    hourly steps turn into thousands of tasks, each repaying the interpolator's
    own setup cost -- the dominant cost of a real hang this exists to fix (see
    the git history around ``POINT_COLUMN_MATERIALIZE_MAX_BYTES`` for the case).
    Loading first collapses that into a single vectorized call over numpy, with
    the exact same result -- ``.load()`` only changes the backing store, never
    the values, so this is a pure performance change.

    Two independent gates, so a gridded/full-domain lane is *never* eagerly
    loaded here: ``point_window`` must actually be set (only true for a lane
    :func:`ocean_metrics.align.subset_to_bbox`'s point branch narrowed), and the
    lane's own ``nbytes`` (read from dask metadata, not a read) must sit under
    :data:`POINT_COLUMN_MATERIALIZE_MAX_BYTES`. Either failing leaves ``sub``
    exactly as given -- lazy, to be loaded the ordinary way once the whole
    aligned pair is finished (see :func:`prepare_source`'s own ``.load()``).
    An already-numpy ``sub`` (no dask-backed variable) is returned unchanged too --
    nothing to gain by "loading" it again. The laziness test is per-variable
    rather than ``Dataset.chunks``, which *raises* when two variables disagree on
    their chunk size along a shared dim -- a real ROMS file does exactly that
    (``Cs_r``/``sigma_r`` one chunk along ``s_rho``, the field several), and
    ``sub`` re-attaches those grid fields alongside the resolved field.
    """
    lazy = any(v.chunks is not None for v in sub.variables.values())
    if not point_window or not lazy:
        return sub
    if sub.nbytes > POINT_COLUMN_MATERIALIZE_MAX_BYTES:
        return sub
    return sub.load()


#: Sources already probed by :func:`_variable_available` and found to carry the
#: variable asked of them, this process. Positive results only, for the same reason
#: ``prepare_source`` never caches a miss (see its "A miss is cached" comment): a
#: miss is cheap to rediscover, and caching one would let it outlive a catalog fixed
#: mid-process. Cleared by :func:`clear_availability_memo`.
_AVAILABILITY_MEMO: set[str] = set()


def clear_availability_memo() -> None:
    """Empty the per-process memo :func:`_variable_available` keeps of past hits."""
    _AVAILABILITY_MEMO.clear()


def _variable_available(
    source: str,
    variable: Any,
    *,
    select: dict[str, Any] | None = None,
    qc: Any = None,
    refresh: bool = False,
) -> bool:
    """Report whether ``source`` actually carries ``variable``, cheaply.

    Exists so :meth:`Comparison.align` can fail (or, under ``skip_missing``, skip)
    on a reference that never carried the requested variable *before* the test
    lane's own prepare runs -- a ROMS vertical transform over a full run can take
    tens of minutes, and paying it just to discover the reference was always
    unusable is the bug this closes. A missing *test*-lane variable is already
    cheap to discover (:func:`_prepare` resolves it on the lazy read, before the
    transform), so only the reference side needs this.

    Mirrors :func:`prepare_source`'s read closely enough to answer the same
    question it eventually would (down to converting a tabular frame the same way
    ``_prepare`` does), but stops the instant the variable either resolves or
    doesn't -- no crop, no vertical transform, no ``.load()``. A ``calculate``-spec
    (see :func:`_expand_derived`) is exempted and reported available unconditionally:
    a calculator runs real work inside :func:`ocean_metrics.operators.resolve_variable`
    and raises its own errors, so the only honest way to probe one is the full
    prepare this function exists to avoid running twice.

    Deliberately **fails open**: this may only turn a failure the real prepare would
    raise anyway into an earlier, identically-worded one. Any other problem (a
    flaky reader, a malformed table) is left for the real prepare to raise from its
    own call site, with today's type and traceback -- so a probe that itself
    errors reports the variable available and lets the normal path fail normally.

    A hit is memoized (by source and resolved variable) for the rest of the
    process; a miss is not, matching ``prepare_source``'s own cache policy above.
    Pass ``refresh=True`` to bypass the memo, mirroring ``align(refresh=True)``.
    """
    import json
    import warnings

    key = json.dumps(
        {"source": source, "variable": variable}, sort_keys=True, default=str
    )
    if not refresh and key in _AVAILABILITY_MEMO:
        return True
    if _is_calculated(variable):
        return True

    try:
        import ocean_metrics as om
        from ocean_metrics import operators, tabular
        from ocean_metrics.catalog import resolve
        from ocean_metrics.sources import erddap_constraints

        meta = resolve(source).metadata
        constraints = erddap_constraints(meta, select, None)
        read_kwargs = {"qc": qc} if qc is not None else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj = (
                om.read(source, constraints=constraints, **read_kwargs)
                if constraints
                else om.read(source, **read_kwargs)
            )
            if tabular.is_frame(obj):
                obj = tabular.to_dataset(obj, meta)
            available = (
                operators.resolve_variable(obj, _probe_variable(variable)) is not None
            )
            # A ROMS source's geographic velocity is derived on demand now (see
            # prepare_source's own comment and roms.standardize's derive_velocity=,
            # default False), so `obj` here never carries it directly -- resolve_variable
            # above always misses it, exactly as it would for any variable this source
            # simply doesn't have. Answered the same way _offers'/catalog.find's own
            # metadata-level pre-filter does (roms.derived_geographic_velocities), on the
            # raw variable names this actual read came back with, rather than deriving
            # anything: deriving here to check would rebuild the very task graph this
            # probe exists to let the caller avoid paying for on a lane that turns out
            # to be unusable anyway.
            if (
                not available
                and meta.get("model") == "roms"
                and _names_geographic_velocity(variable)
            ):
                from ocean_metrics.roms import derived_geographic_velocities

                available = bool(derived_geographic_velocities(obj.variables))
    except Exception:
        return True

    if available:
        _AVAILABILITY_MEMO.add(key)
    return available


def _bare_time_is_multistep(
    source: str,
    variable: Any,
    select: dict[str, Any] | None,
    *,
    qc: Any = None,
) -> bool | None:
    """Report whether ``variable`` genuinely carries a multi-step time axis, cheaply.

    Exists so :meth:`ocean_metrics.field.Field._refuse_bare_multistep_time_precheck` can
    refuse (or not) *before* :func:`prepare_source` runs -- a full prepare over a
    catalogued grid can mean a vertical transform and a ``.load()`` of the whole
    record, and paying that just to discover the requested variable never had a time
    axis at all (a time-invariant grid field like ROMS's ``h``) is the bug this closes.

    Mirrors :func:`_variable_available`'s read/resolve exactly -- same lazy
    :func:`ocean_metrics.read`, same :func:`ocean_metrics.operators.resolve_variable` --
    but asks a different question of the resolved array: not whether it exists, but
    the size of whatever axis :func:`ocean_metrics.operators.resolve_dim` calls its
    ``"T"``. Nothing here loads a value; a lazy array's dimension sizes are metadata.

    Returns ``True`` when the variable's own time axis survives with more than one
    step (a real refusal case), ``False`` when it has none or exactly one (static, or
    a single-step record -- draw it), and ``None`` when the question could not be
    answered cheaply -- an unresolvable variable, a read that failed, or a
    ``calculate``-spec (see :func:`_is_calculated`; a calculator runs real work inside
    :func:`~ocean_metrics.operators.resolve_variable` and the only honest way to probe
    one is the full prepare this function exists to avoid running twice). ``None``
    means "ask the definitive, data-in-hand check instead" -- the caller's contract,
    not a failure of its own.

    Deliberately **fails open** to ``None`` on any error, the same policy
    :func:`_variable_available` uses for the opposite verdict: a probe that itself
    errors defers to the normal path, which raises with today's type and traceback if
    something is genuinely wrong, rather than this function inventing its own.
    """
    import warnings

    if _is_calculated(variable):
        return None

    try:
        import ocean_metrics as om
        from ocean_metrics import operators, tabular
        from ocean_metrics.catalog import resolve
        from ocean_metrics.sources import erddap_constraints

        meta = resolve(source).metadata
        constraints = erddap_constraints(meta, select, None)
        read_kwargs = {"qc": qc} if qc is not None else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj = (
                om.read(source, constraints=constraints, **read_kwargs)
                if constraints
                else om.read(source, **read_kwargs)
            )
            if tabular.is_frame(obj):
                obj = tabular.to_dataset(obj, meta)
            da = operators.resolve_variable(obj, _probe_variable(variable))
        if da is None:
            return None
        tdim = operators.resolve_dim(da, "T")
        if tdim is None or tdim not in da.dims:
            return False
        return bool(da.sizes[tdim] > 1)
    except Exception:
        return None


def prepare_source(
    source: str,
    variable: Any,
    select: dict[str, Any] | None,
    aggregate: dict[str, Any] | None,
    *,
    use_cache: bool = True,
    refresh: bool = False,
    require_reduced: str | None = None,
    require_reduced_keep: tuple[str, ...] = (),
    bbox: tuple[float, float, float, float] | None = None,
    point_window_cells: int | None = None,
    time_window: tuple[Any, Any] | None = None,
    time_targets: Any = None,
    time_targets_method: str = "nearest",
    follow_times: Any = None,
    qc: Any = None,
    detide: dict[str, Any] | None = None,
    literal_depths: bool = False,
    depth_method: str = "nearest",
    over: Any = None,
    depth_convention: dict[str, Any] | None = None,
):
    """Reduce one source to its prepared field, via the lane cache.

    Keyed on this source alone, so the same model/variable/depth is prepared once
    however many references it is compared against — the vertical transform is the
    pipeline's most expensive step and does not depend on the other side of the
    comparison at all. That independence is also why this is a module-level function
    rather than a :class:`Comparison` method: a model-only
    :class:`~ocean_metrics.field.Field` wants exactly this lane and exactly this cache
    entry, and a second copy of the keying rules would be a second chance to key them
    differently.

    ``require_reduced`` names this lane's role (``"test"``/``"reference"``) for a
    :func:`_require_reduced` check, which a comparison wants and a
    :class:`~ocean_metrics.field.Field` must not have: the axis a comparison cannot
    tolerate is the one a field exists to draw. Checked here rather than by the caller
    because here is the only place it is free — dimensions are known from the lazy
    graph, so an unreduced lane is refused before the ``.load()`` below spends the
    vertical transform on every step of it. It is checked on a cache *hit* too: the key
    below does not include it, deliberately (the same field is the same field), so an
    entry written by a caller that tolerates a surviving axis would otherwise let a
    caller that does not sail straight past its own gate.

    ``require_reduced_keep`` is that check's own ``keep=`` — the axes this
    particular comparison draws rather than refuses (a vertical section's depth
    axis, most often). Like ``require_reduced`` itself it is deliberately absent
    from the cache key: the same field is the same field regardless of which
    axes a caller happened to tolerate when it asked for it.

    That check also squeezes away any singleton axis it finds (see
    :func:`_require_reduced`), and the squeeze is applied only to what this function
    *returns*, never to what it caches: the cache key has no role in it, so the stored
    field must not have one baked into its shape either, or whichever caller happens to
    fill the entry first decides what a later, differently-tolerant caller receives.

    ``bbox`` crops the lane to ``(lon_min, lat_min, lon_max, lat_max)`` plus
    :data:`ocean_metrics.align.DEFAULT_PAD` *before* the load below, and joins the cache
    key. :func:`ocean_metrics.align.align` does this crop anyway, but only once both lanes
    are in memory — fine for a single global map, the dominant cost for a global product
    that kept a long time axis. Passing a lane's own extent here changes nothing
    about the result and a great deal about the peak memory. It does cost this
    lane its cross-model reuse (a reference cropped to one model's domain is not the one
    another model wants), which is why the caller passes it only when it is worth that.
    This runs in both directions: a skill map derives a bbox from its *test* lane to
    crop the *reference* (see :meth:`Comparison.align`), and a point-like reference
    (a mooring, a profile) offers its own catalog-declared position to crop the
    *test* lane the same way, before the reference itself has even been read (see
    :meth:`Comparison._reference_narrowing`). A **degenerate** ``bbox`` (one point,
    not a region) is cropped very differently
    (:func:`ocean_metrics.align.subset_to_bbox`'s point branch) and folds an extra
    marker into the key below, so a lane cached before that policy existed — a
    wide, degree-padded crop, still a correct superset — is not silently kept
    forever just because its ``_bbox`` matches.

    ``point_window_cells`` overrides how many cells that point crop keeps on each
    side of the nearest one (:data:`ocean_metrics.align.POINT_WINDOW_CELLS` by
    default). Passed by :meth:`Comparison.align` for the *test* lane alone, and
    only once the comparison's own regrid method is known to resolve to nearest at
    a point (:data:`ocean_metrics.align.NEAREST_POINT_WINDOW_CELLS`) — a nearest
    sample keeps exactly one cell, so the full margin (sized to also cover an
    interpolating stencil) reads ~121 columns through an expensive per-column
    reduction for one that is ever kept. Folded into the key below alongside
    ``_bbox`` so a shrunk and a full window are distinct cache entries, never one
    silently served in place of the other.

    ``time_window`` is the same idea along time: ``(start, stop)`` the lane is cropped
    to, and part of the cache key for the same reason ``bbox`` is. A skill map derives
    it from its test lane's actual data, or from a point-like reference's own catalog
    metadata (again :meth:`Comparison._reference_narrowing`) — either way the caller
    knows the window before this reads anything, which is what lets it reach an ERDDAP
    table as a server-side constraint rather than as a crop applied to a record
    already downloaded.

    ``time_targets`` narrows time further still, past ``time_window``: a sorted
    array of instants worth reading a step *near*, rather than every step between
    the first and the last. A repeat-visit reference (a mooring, a CTD station
    revisited over months) is compared at each of its own cast times
    (:func:`ocean_metrics.align._match_by_nearest`'s nearest-match, one model step
    per cast) — every step ``time_window`` keeps in between two casts is read,
    and for a ROMS lane vertically transformed, only to be discarded once
    alignment picks its nearest neighbours and drops the rest. Passing the
    reference's own cast times here (see
    :meth:`Comparison._reference_time_targets`) prunes to that same nearest-step
    set *before* the read/transform, via
    :func:`ocean_metrics.align.subset_to_time_targets`, applied everywhere
    ``time_window`` is (both crop sites below, and as part of the cache key).
    Distinct from ``time_window`` in the key (:func:`ocean_metrics.cache.key_for_prepared`
    hashes the whole ``select`` dict already) so a discretely-narrowed lane
    never collides with the contiguously-cropped entry from before this
    existed. ``None`` (the default) leaves ``time_window``'s ordinary
    contiguous crop as the only one applied.

    ``time_targets_method`` chooses how ``time_targets`` is applied --
    ``"nearest"`` (the default) keeps only the step nearest each target, exactly
    as above; ``"interp"``/``"linear"`` instead keeps the bracketing steps and
    linearly interpolates the whole lane onto the targets (see
    :func:`ocean_metrics.align.subset_to_time_targets`'s own ``method=``), for a
    low-frequency model whose nearest step could sit meaningfully far from a
    cast. Folded into the key only when it is not the default, so a
    ``"nearest"`` lane's key is byte-identical to one cached before this option
    existed.

    ``follow_times`` lays a *monthly climatology* source out along the given dates
    before anything is selected or reduced: each date takes the climatology's matching
    calendar month (:func:`ocean_metrics.align.follow_months`), so the lane arrives as the
    dated series the other side of a comparison already is. A source that is not a
    climatology (:func:`ocean_metrics.align.month_axis`) is left exactly as it was.
    Passed by :meth:`Comparison._prepare_lane` for the reference lane only, when it
    decides the reference should follow the test's months; folded into the key (a digest
    of the dates) only then, so every other lane's key is untouched.

    ``qc`` overrides the source's own saved provider-QC policy (see
    :mod:`ocean_metrics.qc`) at read time -- a dict (typically ``{"keep": [...]}``/
    ``{"keep_provider": [...]}``), the string ``"off"``, or ``None`` to use the
    entry's own contract unchanged. ``meta`` is read *before* the cache key below is
    built (rather than after, as it used to be) specifically so the *resolved*
    policy (:func:`ocean_metrics.qc.effective_policy`) can be folded into the key --
    a source with no ``qc`` contract at all folds in nothing, so its key is
    byte-identical to what it was before this feature existed; two different
    ``keep=``/``keep_provider=`` policies on a QC'd source fold in different
    ``_qc`` entries and so land in different cache entries, the same way ``_bbox``
    and ``_time_window`` already do above.

    ``detide`` (``{"T": <hours>}``, or ``None`` to skip -- see
    :func:`_normalize_detide`) runs the PL33 tidal low-pass filter on this lane
    before ``select``/``aggregate`` touch the time axis (see :func:`_prepare`, which
    actually applies it). Unlike ``subtract_mean`` (a post-align, scalar transform
    that never changes what gets cached), this changes the field itself, so it joins
    the cache key below -- a raw lane and its detided twin must never collide.

    ``literal_depths`` is :func:`_prepare`'s own flag, passed straight through --
    see its docstring paragraph. It changes what this lane's observational branch
    reads (a caller-named depth past the reference's own range is honored rather
    than clamped), so it joins the cache key below the same way ``detide`` does.

    ``depth_method`` is likewise :func:`_prepare`'s own flag, passed straight
    through -- see its docstring paragraph. Unlike ``literal_depths``, it always
    joins the cache key below, whether or not it is the default: the default
    itself just changed (from an implicit, un-named "interpolate" to
    ``"nearest"``), so a lane cached before this option existed must never be
    mistaken for one computed either way under the new default -- the ordinary
    "re-key only a non-default choice" idiom the rest of this key follows would
    let exactly that collision through.

    ``over`` is the calling :class:`Comparison`'s own axis choice, passed straight
    through to :func:`_prepare` -- see its docstring paragraph for what it decides
    (whether a ``timeSeriesProfile`` lane narrowed to one cast keeps that cast's
    time dimension standing or gets squeezed to a scalar coordinate). ``None`` for
    a bare :class:`~ocean_metrics.field.Field`, which has no ``over`` to give. Folded
    into the cache key above, but only when it actually changes the cached shape
    (``over="time"``/``TIME_DEPTH_OVER`` against a ``timeSeriesProfile`` source)
    -- the same "re-key only what changed" idiom ``literal_depths=`` follows.
    Every lane cached before this option existed was necessarily squeezed, so it
    is exactly the byte-identical, unre-keyed default this still produces.

    ``depth_convention`` is the depth frame a ROMS lane matches its fixed depths in
    (see :func:`_prepare`'s paragraph and :func:`_lane_conventions`): a comparison's
    test lane is handed its reference's (the model follows the observation), and
    ``None`` -- a bare :class:`~ocean_metrics.field.Field`, or a comparison's reference
    lane -- means the lane's own, from its catalog entry. ``select["depth_origin"]``
    (:data:`DEPTH_ORIGIN_KEY`) outranks both. How the depths are referenced changes
    the field, so it joins the cache key below: ``_depth_frame`` (origin, datum,
    support) for a ROMS lane whose vertical request is a number, a list holding one or
    a band -- never for the model's own surface, the whole column or an isopycnal,
    which name no depth to match -- and ``_depth_convention`` (the lane's own
    resolved sign/units/origin/datum/support) for every other lane, since an
    observation's picks and reported depths are read through it. ``_time_zone``
    joins when the entry declares a time zone (:mod:`ocean_metrics.time_zone`): a
    naive stamp read as local is a different instant from one read as UTC. These
    entries are present whether or not the source declares anything -- an undeclared
    one resolves to the defaults, which are themselves a (changed) behaviour.

    The crops run in order of cost: first a ROMS lane is narrowed to the variables the
    request reads (:func:`_narrow_to_variables`; whole, whenever the request reads more
    than it names), then it is cut along time (``time_window``, then ``time_targets``),
    and only then horizontally (``bbox``). Each ``isel`` on a long lazy lane builds a
    graph over every chunk of every variable it touches, so the long time axis and the
    variables never read are shed before the spatial crop has anything to slice. None of
    it changes a value: the crops commute, and a dropped variable was never read.

    Returns ``(DataArray, actual_depth)``, or ``(None, None)`` if the source does not
    carry the variable.
    """
    import ocean_metrics as om
    from ocean_metrics import cache as _cache
    from ocean_metrics import qc as _qc
    from ocean_metrics.catalog import fingerprint, resolve
    from ocean_metrics.sources import erddap_constraints

    # Hoisted above the key computation below (it used to be read only just before
    # the actual om.read() call) so effective_policy can decide what -- if
    # anything -- belongs in the cache key. See the qc= paragraph above.
    meta = resolve(source).metadata
    effective_qc = _qc.effective_policy(qc, meta)
    # Resolved here, from the select as given (before anything pops a key from it): an
    # invalid catalog declaration or depth_origin raises now, not after a read.
    own, frame = _lane_conventions(meta, variable, select, depth_convention)

    key_select: dict[str, Any] = {**(select or {}), "_aggregate": aggregate}
    if bbox is not None:
        # rounded so that float noise in an extent does not fragment the cache
        key_select["_bbox"] = [round(float(b), 4) for b in bbox]
        from ocean_metrics.align import POINT_WINDOW_CELLS, _is_point_bbox

        if _is_point_bbox(bbox):
            # Re-keys only point-narrowed lanes -- see the bbox= docstring
            # paragraph above -- so every other warm entry is untouched. The
            # *actual* cells used (point_window_cells= when given), not always
            # the module default, so a nearest-shrunk window and the ordinary
            # 5-cell one never collide.
            key_select["_point_window"] = (
                POINT_WINDOW_CELLS if point_window_cells is None else point_window_cells
            )
    if time_window is not None:
        # A cropped lane is not the uncropped one, and two test lanes over the same
        # region but different years share a `_bbox`. Without this they would share an
        # entry as well, and the second would be served the first one's window.
        key_select["_time_window"] = [str(w) for w in time_window]
    if time_targets is not None and len(time_targets) > 0:
        # A discretely-narrowed lane (see the time_targets= docstring paragraph
        # above) is not the contiguously-cropped one sharing the same
        # `_time_window` -- hashed rather than listed out in full, since a
        # repeat-visit station's cast times can number in the hundreds and this
        # only has to distinguish one target set from another, not record it.
        import hashlib

        digest = hashlib.sha256(
            ",".join(sorted(str(t) for t in time_targets)).encode()
        ).hexdigest()[:16]
        key_select["_time_targets"] = digest
        if time_targets_method != "nearest":
            # Re-keys only a non-default choice -- see time_targets_method=`s
            # own docstring paragraph -- so a "nearest" lane's key (the
            # overwhelming majority, and everything cached before this option
            # existed) is untouched. Carries the gap rule too (a target in a gap
            # in the record is dropped, not interpolated across; see
            # align.TIME_GAP_FACTOR), so a lane that bridged one is not served.
            from ocean_metrics.align import TIME_GAP_FACTOR

            key_select["_time_targets_method"] = (
                f"{time_targets_method}:gap{TIME_GAP_FACTOR:g}"
            )
    if follow_times is not None and len(follow_times) > 0:
        # A climatology laid out along these dates is a different lane from the same
        # climatology read whole -- hashed, like _time_targets, since a daily record
        # names thousands of dates and the key only has to tell one set from another.
        import hashlib

        key_select["_follow_months"] = hashlib.sha256(
            ",".join(str(t) for t in np.asarray(follow_times).tolist()).encode()
        ).hexdigest()[:16]
    if effective_qc is not None:
        key_select["_qc"] = {
            "keep": sorted(str(v) for v in (effective_qc.get("keep") or [])),
            "keep_provider": sorted(
                str(v) for v in (effective_qc.get("keep_provider") or [])
            ),
            "off": bool(effective_qc.get("off")),
        }
    if detide is not None:
        key_select["_detide"] = {
            "filter": "PL33",
            "T": detide["T"],
            "max_gap": _max_gap_of(detide),
        }
    if literal_depths:
        # Re-keys only a lane that actually asked for this treatment -- see the
        # literal_depths= docstring paragraph above -- so every lane cached before
        # this feature existed (and every ordinary, non-literal lane today) keeps
        # its byte-identical key.
        key_select["_literal_depths"] = True
    # Unconditional, unlike literal_depths= just above -- see depth_method='s own
    # docstring paragraph. A lane cached before this option existed carries no
    # such key at all, so it never collides with either value of this one.
    key_select["_depth_method"] = depth_method
    # How depths are referenced changes values (a surface frame vs a fixed one, a sign
    # or units conversion), and nothing in `select` says it when it comes from the
    # catalog -- see the depth_convention= docstring paragraph above.
    if meta.get("model") == "roms":
        if _needs_depth_frame(_vertical_request(select)):
            key_select["_depth_frame"] = _frame_key(frame)
        if _keeps_unit_vertical_axis(select):
            # A one-level list used to be squeezed to a scalar-style lane and now
            # stays an axis of length one (see _prepare) -- a lane cached under the
            # old rule carries no such axis and must not be served in its place.
            # Re-keys only that request, so every other warm entry is untouched.
            key_select["_unit_vertical_axis"] = True
    else:
        key_select["_depth_convention"] = own.key()
    zone = time_zone_module.time_zone_label(meta)
    if zone is not None:
        key_select["_time_zone"] = zone
    if str(meta.get("featureType") or "") == "timeSeriesProfile":
        # Whether _prepare's own singleton-time squeeze fires depends on `over`
        # (see its docstring paragraph) -- and unlike _require_reduced's squeeze,
        # which is applied only on the way out (after this function's own cache
        # write, so it never needs a key entry), this one runs *inside* _prepare,
        # before the field below is cached. A lane cached by an over="time"/
        # TIME_DEPTH_OVER caller (time left standing) must not be served on a
        # hit to some other caller expecting the ordinary squeeze. Re-keyed only
        # for that one case, the same "only re-key what actually changed" idiom
        # literal_depths= follows just above -- every lane cached before this
        # fix existed was necessarily squeezed (`over` never kept time standing
        # yet), so it is exactly the untouched, still-squeezed default this
        # omits a key for; only a *newly* over="time"/TIME_DEPTH_OVER lane gets
        # a key of its own, landing in a fresh entry rather than colliding with
        # -- or evicting -- every already-cached timeSeriesProfile lane.
        from ocean_metrics.align import TIME_DEPTH_OVER
        from ocean_metrics.operators import _CF_AXES

        if _CF_AXES.get(over) == "time" or over == TIME_DEPTH_OVER:
            key_select["_over_is_time"] = True
    # What the entry is *defined as* -- reader, paths, the metadata that changes a
    # read -- not only what it is called: an entry rewritten under the same name (a
    # script pointing `cast0000` at a different CSV) must miss, not hand back the
    # result cached for the old definition. A source with none ("" -- a stub, an
    # unresolvable name) leaves the argument out, and keys on its name alone as before.
    definition = fingerprint(source)
    key = _cache.key_for_prepared(
        source=source,
        variable=variable,
        select=key_select,
        **({"definition": definition} if definition else {}),
    )
    if use_cache and not refresh:
        hit = _cache.load_field(key)
        if hit is not None:
            da_hit, depth_hit = hit
            if da_hit is not None and _is_stale_positionless_station(da_hit, meta):
                import warnings

                from ocean_metrics import _stacklevel

                warnings.warn(
                    f"ignoring a cached {source!r} lane with no recoverable "
                    "lon/lat -- a stale entry from before a fix to how this "
                    "shape is read (see ocean_metrics.sources.read's singleton-"
                    "horizontal squeeze); recomputing and overwriting it.",
                    stacklevel=_stacklevel.find(),
                )
            elif da_hit is not None and _is_stale_pathless_section(da_hit):
                import warnings

                from ocean_metrics import _stacklevel

                warnings.warn(
                    f"ignoring a cached {source!r} section lane with no "
                    "path_lon/path_lat -- a stale entry from before sections "
                    "kept the requested path (its along-path distance was "
                    "measured between snapped cells); recomputing and "
                    "overwriting it.",
                    stacklevel=_stacklevel.find(),
                )
            else:
                if da_hit is not None and require_reduced:
                    da_hit = _require_reduced(
                        da_hit, require_reduced, source, keep=require_reduced_keep
                    )
                global _LANE_HITS
                _LANE_HITS += 1
                return da_hit, depth_hit

    # An ERDDAP table is fetched whole in one request, so the time narrowing below has
    # to travel with the request rather than follow it -- see erddap_constraints, which
    # returns nothing for every other kind of source. The same `select` is applied in
    # memory regardless, so this changes the size of the download and nothing else.
    constraints = erddap_constraints(meta, select, time_window)
    # qc= is only ever added to the call when actually given: several tests (and
    # any other caller) monkeypatch om.read with a restrictive lambda that takes
    # no keywords at all, and qc=None must reach it exactly as it always did --
    # om.read's own qc=None default already means "use the entry's own contract
    # unchanged", so omitting the keyword here changes nothing about the result.
    read_kwargs = {"qc": qc} if qc is not None else {}
    # A shared slab (compare()'s own pre-fan batching, see _build_shared_slabs) is
    # never built for a source read with ERDDAP constraints (a table, never this
    # lane's own ROMS test source) -- so consulting it only in the plain-read branch
    # is exact, not an approximation. A miss just falls through to the ordinary
    # read below, unchanged from before this batching existed.
    obj = None if constraints else _shared_slab(source, qc)
    if obj is None:
        obj = (
            om.read(source, constraints=constraints, **read_kwargs)
            if constraints
            else om.read(source, **read_kwargs)
        )
    else:
        obj = obj.copy(deep=False)
    _warn_if_chunk_is_large(obj, source)
    # Narrowed to what this request reads *before* any crop below: each variable left
    # standing costs a dask graph over every chunk it has for every crop applied to it,
    # and on a long lazy model (hundreds of thousands of one-step chunks) the fields a
    # lane never touches were most of that bill. See _narrow_to_variables for what is
    # kept, and for when nothing is dropped.
    obj = _narrow_to_variables(obj, meta, [variable], select)
    if follow_times is not None and len(follow_times) > 0:
        from ocean_metrics.align import follow_months

        obj, _dropped = follow_months(obj, follow_times)
        if _dropped:
            import warnings

            from ocean_metrics import _stacklevel

            warnings.warn(
                f"{source!r} is a climatology that lacks the calendar month of "
                f"{_dropped} of the {len(follow_times)} test time steps, which are "
                "left unpaired.",
                stacklevel=_stacklevel.find(),
            )
    # Crop in time and then horizontally *before* _prepare, so the vertical transform it
    # runs (roms.to_depth/to_sigma0 -- an xgcm transform per water column, the most
    # expensive step in the pipeline) only ever touches the cells this lane keeps.
    # Time goes first because it is the long axis: a spatial isel on a lazy lane builds
    # a graph over every one of its time chunks, and the steps kept here are a handful.
    # Applied to the whole Dataset, not the resolved variable, so z_rho/zeta/h stay
    # consistent with the cropped field; exact rather than approximate, since the
    # transform is per-column and commutes with a horizontal/time subset -- cropping
    # first gives byte-identical values to cropping the transform's output, for a
    # fraction of the work (a profile narrowed to one catalog point would otherwise
    # interpolate the entire domain onto the reference's own levels just to keep one
    # column). A transect's own *bbox* crop is the exception: apply_transect
    # index-slices the grid itself at the top of _prepare, so a spatial window
    # applied first would shift the grid-line indices it names -- and its lane
    # is already one path, not a domain, so the bbox crop stays after _prepare
    # for it (see pre_crop, just below). Time narrowing has no such exception
    # -- see pre_crop_time -- since apply_transect never slices along `time`.
    # A "no overlap" raise here propagates exactly as the post-_prepare crop's
    # did, to align()'s unnarrowed retry.
    #
    # A tabular (point/station/profile) source arrives as a DataFrame -- _prepare
    # converts it to a Dataset at its top (tabular.to_dataset), but subset_to_bbox
    # here would see the frame first, which has no .coords. It is also the lane with
    # no vertical transform to save, so pre-cropping buys nothing: leave it to the
    # post-_prepare crop below, exactly as before this optimization existed.
    from ocean_metrics import tabular

    is_frame = tabular.is_frame(obj)
    pre_crop = "transect" not in (select or {}) and not is_frame
    # Time is independent of apply_transect's own spatial index-slicing --
    # subset_to_time/subset_to_time_targets only ever touch the `time`
    # dimension, which a transect's grid-line indices (xi_rho/eta_rho, sliced
    # inside _prepare) never reference -- so, unlike bbox just above, a
    # transect gives time narrowing no reason to wait: cropping the record
    # before apply_transect ever runs is exact, not approximate, the same way
    # the ordinary (non-transect) case already is. Left gated on `is_frame`
    # alone, matching `pre_crop`'s own reason for excluding a frame (no
    # .coords yet) -- the tabular collapses_time special case just below
    # still gets its one, separate, pre-_prepare crop.
    pre_crop_time = not is_frame
    # A ROMS lane asking for the derived geographic velocity (see
    # ocean_metrics.roms.GEOGRAPHIC_VELOCITY_NAMES) is never carrying it yet:
    # standardize() no longer bakes east/north in eagerly (roms.py's own
    # derive_velocity=, default False -- see its docstring for why unconditional
    # derivation, for every ROMS read regardless of what variable a caller
    # actually wants, does not pay for itself). So this derives it here instead,
    # on demand, in whichever of two shapes the crop below resolves to:
    #
    # - A point/station lane (bbox is a single point): drop any pre-derived pair
    #   this object might still be carrying (a caller-supplied `obj` built the
    #   old way, or one that explicitly asked standardize() for
    #   derive_velocity=True) before the crop, so _point_window's own halo (see
    #   its docstring) crops the *raw* staggered components instead, then
    #   re-derive on that small, already time-cropped window with
    #   roms.add_geographic_velocity_windowed below -- byte-identical to
    #   deriving full-domain first, at a fraction of the graph. This is the
    #   shape that matters most: a ROMS history file chunked one step per chunk
    #   builds a task graph that scales into the millions over the full domain,
    #   which is what used to turn one mooring's `over="time"` comparison into a
    #   multi-minute hang.
    # - Anything else this lane resolves to -- a genuine region, a transect
    #   (which needs the whole grid here, before apply_transect's own slicing
    #   inside _prepare runs; is_frame is always False for ROMS, so pre_crop is
    #   False only for a transect), or no bbox/time crop at all (a bare
    #   om.read/Field, or a gridded/regional comparison lane): derive
    #   full-domain (or on whatever `obj` the bbox/time crop below already
    #   narrowed it to, when there was one) with the plain, un-windowed
    #   roms._add_geographic_velocity.
    from ocean_metrics.align import _is_point_bbox

    roms_velocity_requested = meta.get(
        "model"
    ) == "roms" and _names_geographic_velocity(variable)
    roms_velocity_point = (
        roms_velocity_requested
        and pre_crop
        and bbox is not None
        and _is_point_bbox(bbox)
    )
    if roms_velocity_point:
        from ocean_metrics.roms import GEOGRAPHIC_VELOCITY_NAMES

        obj = obj.drop_vars(list(GEOGRAPHIC_VELOCITY_NAMES), errors="ignore")
    if pre_crop_time and time_window is not None:
        from ocean_metrics.align import subset_to_time

        obj = subset_to_time(obj, time_window)
    # The targets are applied in two halves, one either side of the spatial crop. The
    # steps they use are picked out by indexing alone first -- time is the long axis,
    # and picking is a slice -- so the spatial crop has only those to slice; the
    # targets' own work (for "interp", the interpolation) comes after it, on the few
    # cells that are left. Interpolating before the crop would interpolate whole-domain
    # fields, which xarray's dask `interp` does by concatenating the time chunks per
    # output block. See align.preselect_time_targets.
    pending_targets = time_targets
    if pre_crop_time and time_targets is not None:
        from ocean_metrics.align import preselect_time_targets

        obj, pending_targets = preselect_time_targets(
            obj, time_targets, method=time_targets_method
        )
    if pre_crop and bbox is not None:
        from ocean_metrics.align import subset_to_bbox

        obj = subset_to_bbox(obj, bbox, point_window_cells=point_window_cells)
    if pre_crop_time and time_targets is not None:
        from ocean_metrics.align import subset_to_time_targets

        obj = subset_to_time_targets(obj, pending_targets, method=time_targets_method)
    if roms_velocity_point:
        # Re-derive now, after every space/time crop above -- the raw staggered
        # components this re-derives from are already narrowed to (a small halo
        # around one water column) x (only the kept time steps), so the graph this
        # builds is bounded by that, never the full domain/record a pre-derived
        # pair (if this object happened to carry one) would have been built over.
        from ocean_metrics import roms as _roms

        obj = _roms.add_geographic_velocity_windowed(obj, meta)
    elif roms_velocity_requested:
        # Not narrowed to a point column above: derive on whatever `obj` this
        # lane ended up with -- a region bbox/time crop already applied it above
        # when there was one, the full domain otherwise. See the comment above
        # for why standardize() no longer does this unconditionally.
        from ocean_metrics import roms as _roms

        obj = _roms._add_geographic_velocity(obj)
    if (
        not pre_crop_time
        and time_window is not None
        and is_frame
        and _collapses_time(aggregate)
    ):
        # A tabular (station/profile) lane's ordinary post-_prepare crop further
        # down is a no-op once a time aggregate has collapsed the axis it would
        # have cropped: _prepare's own tabular.to_dataset conversion and time
        # reduction have both already run by the time that crop would apply (see
        # the "frame" branch at the top of _prepare). Applied here instead,
        # before _prepare, so a time_window derived from the *test* lane's own
        # record (Comparison.align's fallback for when its own time axis is
        # already gone -- see the docstring paragraph above) actually excludes
        # the casts outside it from this lane's mean/spread, rather than
        # silently keeping every one. Converted to a Dataset first (what
        # _prepare would do anyway) since subset_to_time needs an xarray object,
        # not a DataFrame; _prepare's own is_frame check then sees a Dataset
        # already and skips reconverting.
        from ocean_metrics.align import subset_to_time

        obj = tabular.to_dataset(obj, meta)
        obj = subset_to_time(obj, time_window)
    # Whether the crop above actually narrowed this lane to a small near-point
    # column, rather than leaving it at its full gridded extent -- see
    # _materialize_point_column's own docstring for what this lets _prepare do.
    from ocean_metrics.align import _is_point_bbox

    point_window_applied = pre_crop and bbox is not None and _is_point_bbox(bbox)
    if hasattr(obj, "assign_attrs"):
        # Who this is, for a calculator that caches its own expensive intermediate
        # (see operators.calculator_source) -- the cache is keyed by identity.
        obj = obj.assign_attrs(ocean_metrics_source=source)
    da, depth = _prepare(
        obj,
        meta,
        variable,
        dict(select or {}),
        aggregate,
        source=source,
        detide=detide,
        literal_depths=literal_depths,
        point_window=point_window_applied,
        depth_method=depth_method,
        over=over,
        depth_convention=frame,
        obs_convention=own,
    )
    if da is not None and require_reduced:
        # A fail-fast check only -- before .load(), while it is still free -- see the
        # docstring. Its return (squeezed or not) is deliberately dropped: what gets
        # cached and crop-processed below must stay unsqueezed, and the squeeze that
        # matters happens again, on the way out, right before this function returns.
        _require_reduced(da, require_reduced, source, keep=require_reduced_keep)
    if da is not None and not pre_crop and bbox is not None:
        from ocean_metrics.align import subset_to_bbox

        da = subset_to_bbox(da, bbox, point_window_cells=point_window_cells)
    if da is not None and not pre_crop_time and time_window is not None:
        from ocean_metrics.align import subset_to_time

        da = subset_to_time(da, time_window)
    if da is not None and not pre_crop_time and time_targets is not None:
        from ocean_metrics.align import subset_to_time_targets

        da = subset_to_time_targets(da, time_targets, method=time_targets_method)
    if da is not None and da.nbytes > LOAD_WARN_BYTES:
        import warnings

        from ocean_metrics import _stacklevel

        warnings.warn(
            f"reading {source!r} into memory as {da.nbytes / 1024**3:.1f} GB "
            f"({dict(da.sizes)}). Narrow it with select= (e.g. "
            '{"time": "2012"}), coarsen it with aggregate= (e.g. '
            '{"time": {"resample": "1MS", "reduce": "mean"}}), or accept the wait — '
            "this happens once per lane per process, and the result is cached.",
            stacklevel=_stacklevel.find(),
        )
    # Computed here rather than left lazy: the vertical transform is the most
    # expensive step in the pipeline, and a dask-backed lane re-runs it on every
    # consumer that touches values -- the metrics, then each panel of each plot.
    # to_zarr below computes the same graph anyway and discards the result, so
    # this costs nothing when caching is on and saves a full recompute when a
    # save fails or caching is off. See align() for the same move on the pair. A long
    # record of large steps is loaded a few steps at a time (_load_by_time).
    if da is not None:
        from ocean_metrics.operators import resolve_dim

        tdim = resolve_dim(da, "T")
        da = _load_by_time(da, tdim, _bytes_per_step(obj, tdim) if tdim else 0)
    # A miss is cached; "this source doesn't carry this variable" is not, since
    # that is cheap to rediscover and would otherwise persist past a fixed catalog.
    if use_cache and da is not None:
        _cache.save_field(key, da, depth)
    # Squeezed on the way out, never into the cache -- see the docstring above.
    if da is not None and require_reduced:
        da = _require_reduced(da, require_reduced, source, keep=require_reduced_keep)
    return da, depth


#: Valid pairs a cell needs before its metrics are reported. Named apart from
#: ``metrics.compute``'s ``min_samples`` on purpose: that one counts *cells over space*
#: and wants a few dozen, this counts *time steps at one cell* and wants a handful. One
#: word for two quantities in one call signature is how the wrong one gets passed.
DEFAULT_MIN_PAIRS = 5


class BathymetryNotFound(LookupError):
    """The test source carries no bathymetry variable to draw a seafloor from.

    A distinct type so :func:`_section_extras` can skip the seafloor quietly when it
    was only a default (``bathymetry=None``) while still letting an explicit
    ``bathymetry=True`` -- or a direct :meth:`Comparison.seafloor` call -- say why.
    """


#: What names a seafloor depth: the same pattern
#: :data:`ocean_metrics.colormaps._ANCHORED_CMAPS` colours as bathymetry (ROMS' own
#: ``h``, a plain ``bathymetry``, CF ``sea_floor_depth[_below_*]``), so the two agree
#: on what counts.
_BATHYMETRY_NAME = re.compile(r"^(h|bathymetry|sea_floor_depth(_below_\w+)?)$")


def _cast_labels(names: Sequence[str]) -> list[str]:
    """Return short per-cast labels: ``names`` less their shared leading text.

    Stations of one campaign share a long prefix (``ctd_station_HV1``,
    ``ctd_station_HV3``) that would swamp a label drawn on a narrow section. The
    longest common prefix is stripped, backed off to just after its last separator
    (``_``, ``-``, space, ``.``) so a name is never cut mid-token -- ``HV1`` and
    ``HV10`` stay ``HV1`` and ``HV10``, not ``1`` and ``10`` from a prefix that ran
    into the first digit. If stripping would leave any label empty (one name is a
    prefix of another, or the names are all identical), the full names are kept.
    The casts of one transect (``ctd_line[03]``, ``ctd_line[04]``, ...) are told
    apart by their cast ids alone.
    """
    from ocean_metrics import casts

    names = [str(n) for n in names]
    if len(names) < 2:
        return names
    parts = [casts.split_name(n) for n in names]
    if len({base for base, _ in parts}) == 1 and all(cast_id for _, cast_id in parts):
        return [cast_id for _, cast_id in parts]
    prefix = os.path.commonprefix(names)  # noqa: RUF071  (character prefix, cut at a separator below)
    cut = max((prefix.rfind(sep) for sep in "_- ."), default=-1) + 1
    labels = [n[cut:] for n in names]
    return names if not all(labels) else labels


def _bathymetry_variable(source: str) -> str:
    """Name the seafloor-depth variable of ``source``'s dataset.

    Reads the source through :func:`ocean_metrics.sources.read` -- memoized and lazy,
    so this costs a variable listing, not a data read. Two-dimensional coordinates
    count as well as data variables, since the ROMS reader keeps ``h`` among the
    coordinates. A variable named like
    bathymetry (:data:`_BATHYMETRY_NAME`) wins over one that merely declares a
    ``sea_floor_depth*`` standard name.

    Raises
    ------
    BathymetryNotFound
        When the source has no such variable (or is not gridded at all).
    """
    import xarray as xr

    import ocean_metrics as om

    obj = om.read(source)
    if isinstance(obj, xr.Dataset):
        # the ROMS reader attaches ``h`` as a coordinate (grid fields are not
        # comparable data), so look there too -- data variables first
        names = list(obj.data_vars) + [
            c for c in obj.coords if c not in obj.data_vars and obj[c].ndim >= 2
        ]
        for name in names:
            if _BATHYMETRY_NAME.fullmatch(str(name).lower()):
                return str(name)
        for name in names:
            if str(obj[name].attrs.get("standard_name", "")).startswith(
                "sea_floor_depth"
            ):
                return str(name)
    raise BathymetryNotFound(
        f"{source!r} has no bathymetry variable (looked for h, bathymetry or "
        "sea_floor_depth*) to draw a seafloor from -- pass bathymetry=<Field> "
        "with the seafloor along the same path, or bathymetry=False to leave it "
        "off."
    )


def _normalize_seafloor(da: Any, *, what: str = "the seafloor") -> Any:
    """Return ``da`` as :func:`~ocean_metrics.plot.section.seafloor_line` reads.

    One dimension, :data:`~ocean_metrics.align.ALONG_DIM`; values the bottom depth in
    metres positive-down; an ``along`` coordinate in km starting at 0; and
    ``path_lon``/``path_lat`` riding on it (falling back to ``lon``/``lat``, which
    a :func:`ocean_metrics.transect.sample_along` result carries too). A length-one
    leftover dimension (a singleton time on a "static" ``h``) is squeezed. The sign
    is flipped for an elevation-style variable -- ``positive: "up"``, or every
    finite value at or below zero -- so GEBCO-like and ROMS-like bathymetry both
    land positive-down. Only these coordinates are kept: anything else on a
    sampled source (a snapped ``lon``/``lat``) is not part of the contract.
    """
    import xarray as xr

    from ocean_metrics.align import ALONG_DIM

    if not isinstance(da, xr.DataArray):
        raise TypeError(
            f"{what} must be an xarray.DataArray or a Field, got {type(da).__name__}."
        )
    squeeze = [d for d in da.dims if d != ALONG_DIM and da.sizes[d] == 1]
    da = da.squeeze(squeeze, drop=True)
    if da.dims != (ALONG_DIM,):
        raise ValueError(
            f"{what} must be one-dimensional along {ALONG_DIM!r} (the section's own "
            f"path), got dims {da.dims}."
        )
    if ALONG_DIM not in da.coords:
        raise ValueError(
            f"{what} needs an {ALONG_DIM!r} coordinate (kilometres along the path, "
            "first cast = 0) to be placed on the section."
        )
    values = np.asarray(da, dtype="float64")
    finite = values[np.isfinite(values)]
    if da.attrs.get("positive") == "up" or (finite.size and finite.max() <= 0):
        values = -values
    along = np.asarray(da[ALONG_DIM], dtype="float64")
    if along.size and np.isfinite(along[0]):
        along = along - along[0]
    coords: dict[str, Any] = {ALONG_DIM: (ALONG_DIM, along, {"units": "km"})}
    for out_name, fallback in (("path_lon", "lon"), ("path_lat", "lat")):
        for src in (out_name, fallback):
            if src in da.coords and da[src].dims == (ALONG_DIM,):
                coords[out_name] = (
                    ALONG_DIM,
                    np.asarray(da[src], dtype="float64"),
                    dict(da[src].attrs),
                )
                break
    return xr.DataArray(
        values,
        dims=(ALONG_DIM,),
        coords=coords,
        name="seafloor_depth",
        attrs={
            "units": da.attrs.get("units", "m"),
            "long_name": "seafloor depth",
            "positive": "down",
        },
    )


def _section_extras(
    comparison: Any, casts: Any, bathymetry: Any, cast_fill: bool | None = None
) -> dict[str, Any]:
    """Return the ``cast_labels``/``seafloor``/``cast_fill`` item keys of a section row.

    Resolves :meth:`Comparison.plot`'s ``casts=``, ``bathymetry=`` and ``cast_fill=``
    against one comparison (:meth:`ComparisonSet.plot` calls this per row). All three
    default to
    *on* for a section built from casts (``select={"transect": {"from":
    "reference"}}``) -- a handful of CTD stations is exactly where the casts
    themselves, and the bottom they were lowered to, say the most -- and to off
    everywhere else. A key is only present when its feature is on, so a renderer
    only ever sees what it draws; nothing at all is returned for a non-section
    family, whose renderers take neither.

    Raises
    ------
    ValueError
        For an explicit request the comparison cannot honour: ``casts=True``, a
        label list/dict, ``cast_fill=True``, or ``bathymetry=True``/a ``Field``/a
        ``DataArray`` on a comparison that is not a (suitable) section, or labels
        that do not fit the casts.
    """
    from ocean_metrics.align import ALONG_DIM

    casts_asked = casts is not None and casts is not False
    bathy_asked = bathymetry is not None and bathymetry is not False
    if cast_fill not in (None, True, False):
        raise TypeError(
            f"cast_fill= must be None or a bool, got {type(cast_fill).__name__}."
        )
    is_section = comparison.family == "section_row"
    built_from_casts = is_section and bool(comparison._section_casts)
    # a slab says so on its along coordinate (comparison._slab_to_section)
    is_slab = is_section and "axis_coord" in comparison.aligned[ALONG_DIM].attrs
    if not is_section:
        if casts_asked or bathy_asked or cast_fill:
            raise ValueError(
                "casts=/bathymetry=/cast_fill= apply to a vertical section, but this "
                f"comparison draws as {comparison.family!r}."
            )
        return {}

    extras: dict[str, Any] = {}

    if cast_fill or (cast_fill is None and built_from_casts):
        if not built_from_casts:
            raise ValueError(
                "cast_fill= fills between the casts a section was built from "
                "(select={'transect': {'from': 'reference'}}); this section was "
                "cut from a gridded source, so it has no gaps between casts to fill."
            )
        extras["cast_fill"] = True

    if casts_asked or (casts is None and built_from_casts):
        if not built_from_casts:
            raise ValueError(
                "casts= marks the casts a section was built from "
                "(select={'transect': {'from': 'reference'}}); this section was "
                "cut from a gridded source, so there are no casts to mark."
            )
        names = list(comparison._section_casts)
        labels = _cast_labels(names)
        if isinstance(casts, dict):
            unknown = [k for k in casts if k not in names]
            if unknown:
                raise ValueError(
                    f"casts= names {unknown!r}, which are not among this section's "
                    f"casts {names!r}."
                )
            labels = [
                str(casts.get(n, lab)) for n, lab in zip(names, labels, strict=True)
            ]
        elif isinstance(casts, list | tuple):
            if len(casts) != len(names):
                raise ValueError(
                    f"casts= gives {len(casts)} label(s) for {len(names)} cast(s) "
                    f"({names!r}) -- one label per cast, in order."
                )
            labels = [str(lab) for lab in casts]
        elif casts is not None and casts is not True:
            raise TypeError(
                "casts= must be None, a bool, a list of labels, or a "
                f"{{cast: label}} dict, got {type(casts).__name__}."
            )
        extras["cast_labels"] = labels

    if bathy_asked:
        if is_slab:
            raise ValueError(
                "bathymetry= draws the seafloor along a transect path; a slab "
                "(a box averaged along one axis) has no single path to sample."
            )
        if bathymetry is True:
            extras["seafloor"] = comparison.seafloor()
        else:
            from ocean_metrics.field import Field

            data = bathymetry.data if isinstance(bathymetry, Field) else bathymetry
            extras["seafloor"] = _normalize_seafloor(data, what="bathymetry=")
    elif bathymetry is None and built_from_casts and not is_slab:
        try:
            extras["seafloor"] = comparison.seafloor()
        except BathymetryNotFound:
            pass  # a default, not a request: a source with no h just has no bottom
    return extras


class _DerivationPlan(NamedTuple):
    """What :meth:`Comparison._derivation_plan` decided.

    ``basic`` is the basic comparison the request derives from, or ``None`` when it
    cannot (or need not) be; ``reason`` says why either way; ``args`` are the
    ``select``/``aggregate``/``feature_type`` :func:`ocean_metrics.pairs.derive` is called
    with, and ``obs_levels`` the levels (m, positive down) the saved pairs sit at --
    empty for a station at the surface, whose pairs have no level to name. ``attrs``
    are attributes the derived pair gains (a layer's ``actual_depth``/``depth_band``).
    """

    basic: Any
    reason: str
    args: dict[str, Any]
    obs_levels: list[float]
    attrs: dict[str, Any] | None = None


class Comparison:
    """One reference↔test comparison for a single variable at a single depth.

    Parameters
    ----------
    reference
        Catalog source name for the reference (observations/climatology) lane.
    test
        Catalog source name for the test (model) lane.
    variable
        A vocabulary key/standard_name/alias (str), a combination spec
        (``{"sum": [...], "standard_name": ...}``, see
        :mod:`ocean_metrics.operators`), or a pair-spec (``{"test": ...,
        "reference": ...}``) naming a different recipe per lane.
    select
        Dict of axis -> selection, or a ``{"test": ..., "reference": ...}``
        pair-spec giving each lane its own. ``None`` (default) selects
        nothing. See :func:`compare`'s ``select=``.
    aggregate
        Dict of axis -> reduction, or the same pair-spec shape as ``select``.
        ``None`` (default) reduces nothing. See :func:`compare`'s
        ``aggregate=``.
    method
        Regrid/sampling method: one of ``"conservative_normed"`` (default),
        ``"conservative"``, ``"bilinear"``/``"linear"``, or ``"nearest"``. See
        :func:`compare`'s ``method=``.
    over
        Axis to keep and score cell by cell (``"time"``/``"Z"``), or ``None``
        (default) to reduce to one map -- also inferred automatically in some
        cases. See :func:`compare`'s ``over=``.
    time_method
        One of ``"auto"`` (default), ``"mean"``, ``"nearest"``, or
        ``"exact"``. See :func:`compare`'s ``time_method=``.
    depth_method
        One of ``"nearest"`` (default) or ``"interp"``/``"linear"``. See
        :func:`compare`'s ``depth_method=``. A plain ``select`` that names a depth
        may carry it instead as ``"method"`` (``select={"depth": 10, "method":
        "interp"}``): it is moved here before anything reads the select, and an
        explicit, different ``depth_method=`` beside it raises.
    depth_origin
        ``None`` (default, each source's own ``depth_convention`` decides), an
        origin string (``"surface"``/``"fixed"``) or a dict of ``origin``/
        ``datum_z_m``/``support`` overriding how the observation's depths are
        referenced. Validated here and written into both lanes' selects
        (:data:`DEPTH_ORIGIN_KEY`), except a lane that already names its own. See
        :func:`compare`'s ``depth_origin=``.
    tolerance
        Optional float widening a ``"nearest"`` match. ``None`` (default)
        uses the matcher's own tolerance.
    bin_anchor
        One of ``"auto"`` (default), ``"center"``, ``"start"``, or ``"end"``.
        See :func:`compare`'s ``bin_anchor=``.
    min_coverage
        Float in [0, 1] (default 0.5). See :func:`compare`'s
        ``min_coverage=``.
    min_pairs
        Minimum int (default :data:`DEFAULT_MIN_PAIRS`) of matched steps a
        cell needs before its pointwise metrics are reported.
    metrics
        Tuple of metric names to compute, or ``None`` (default,
        :data:`ocean_metrics.metrics.DEFAULT_MAP_METRICS`).
    label
        Optional str overriding this comparison's own label in a pooled
        figure.
    cache
        ``None`` (default, follows the global :mod:`ocean_metrics.cache`
        setting), or an explicit ``True``/``False``.
    qc
        Per-source QC override: ``None`` (default), a dict, the string
        ``"off"``, or a ``{"test": ..., "reference": ...}`` pair-spec. See
        :func:`compare`'s ``qc=`` and :mod:`ocean_metrics.qc`.
    subtract_mean
        ``False`` (default), ``True``, ``"test"``/``"reference"``, or a
        ``{"test": bool, "reference": bool}`` dict. See :func:`compare`'s
        ``subtract_mean=``.
    detide
        ``False`` (default), ``True``, ``"test"``/``"reference"``, or a
        ``{"T": hours}``/``{"test": ..., "reference": ...}`` dict. See
        :func:`compare`'s ``detide=``.
    literal_depths
        ``None`` (default, inferred from ``select``), or an explicit bool --
        whether a profile-shaped reference's depth list was named by the
        caller rather than auto-filled.
    section_casts
        Optional list of source names standing in for ``reference`` on a
        ``select={"transect": {"from": "reference"}}`` section -- built by
        :func:`compare`'s own fan-out; rarely passed directly.
    section_own_levels
        With ``section_casts``: ``select``'s depth list is the union of the levels
        each cast sampled the variable at (a transect entry's default), not one the
        caller named -- each cast is then compared on exactly its own levels and
        left NaN (in both lanes) on the others of the union, never snapped onto
        them; a cast with no sample of the variable is left out.

    Ordinarily both sources are reduced to a single map and the comparison is that pair
    plus their difference. Naming an axis in ``over`` instead keeps that axis: the lanes
    are matched along it (:func:`ocean_metrics.align.match_axis`), and every metric is
    then computed *cell by cell* along it, giving a map of bias, a map of correlation.
    So the axis a comparison normally refuses becomes the one it scores against, and the
    figure stops being test-vs-reference and becomes a panel per metric
    (:meth:`pointwise_metrics`).
    """

    def __init__(
        self,
        *,
        reference: str,
        test: str,
        variable: Any,
        select: dict[str, Any] | None = None,
        aggregate: dict[str, Any] | None = None,
        method: str = "conservative_normed",
        over: str | None = None,
        time_method: str = "auto",
        depth_method: str = "nearest",
        depth_origin: Any = None,
        tolerance: float | None = None,
        bin_anchor: str = "auto",
        min_coverage: float = 0.5,
        min_pairs: int = DEFAULT_MIN_PAIRS,
        metrics: tuple[str, ...] | None = None,
        label: str | None = None,
        cache: bool | None = None,
        qc: Any = None,
        subtract_mean: Any = False,
        detide: Any = False,
        literal_depths: bool | None = None,
        section_casts: list[str] | None = None,
        section_own_levels: bool = False,
    ):
        from ocean_metrics.vocabulary import resolve_and_report

        # An ordered collection of discrete casts standing in for `reference` on
        # a select={"transect": {"from": "reference"}} section (see
        # _prepare_section_from_casts) -- built only by compare()'s own
        # reference=[...] fan-out, which is the only caller that both recognizes
        # the "from": "reference" spelling and has an ordered list of sources to
        # hand it. `reference` itself still carries a plain string here (a "+"
        # -joined display name, the same convention ComparisonSet.average uses
        # for a combined reference label) so every other place in this class that
        # treats reference_name as one catalog name -- a label, a cache key, a
        # read-free metadata lookup -- keeps working unchanged: each already
        # fails open (None, or "let the real prepare decide") on a name that
        # does not resolve, which this joined display name never does.
        self._section_casts = list(section_casts) if section_casts else None
        # Read by _point_depth_applies, which the over= inference just below asks (see
        # _default_depth_is_own_levels); _sibling flips it to True on the twin it makes.
        self._is_pairs_base = False
        # The section's depth list is the levels each cast sampled the variable at,
        # merged, rather than a list the caller named (see _prepare_section_from_casts).
        self._section_own_levels = bool(section_own_levels and section_casts)
        # What each cast's own comparison is built from (see
        # _prepare_section_from_casts): the arguments this class normalizes below,
        # as they were given, so a cast is prepared exactly as compare() would
        # prepare it alone as a profile reference.
        self._section_child_kwargs = (
            {
                "variable": variable,
                "select": {k: v for k, v in (select or {}).items() if k != "transect"},
                "aggregate": aggregate,
                "depth_origin": depth_origin,
                "qc": qc,
                "detide": detide,
            }
            if section_casts
            else None
        )
        self.reference_name = reference
        self.test_name = test
        # A plain name resolves through the vocabulary (short name, canonical
        # standard_name, or any alias, in any case) so everything downstream sees
        # one consistent name. A dict is a combination spec (or a {"test",
        # "reference"} pair-spec, resolved side by side below) for
        # ocean_metrics.operators and is carried through as given.
        if isinstance(variable, dict):
            _require_pair_spec(variable)
        if is_pair_spec(variable):
            self.variable = {
                **variable,
                "test": (
                    resolve_and_report(variable["test"], context="Comparison variable=")
                    if isinstance(variable["test"], str)
                    else variable["test"]
                ),
                "reference": (
                    resolve_and_report(
                        variable["reference"], context="Comparison variable="
                    )
                    if isinstance(variable["reference"], str)
                    else variable["reference"]
                ),
            }
        else:
            self.variable = (
                resolve_and_report(variable, context="Comparison variable=")
                if isinstance(variable, str)
                else variable
            )
        # Either may also be a {"test": ..., "reference": ...} pair-spec, for a
        # reference whose axis cannot take the same value the test lane needs (a WOA
        # climatology's undecoded, numeric time cannot be asked for "2010-01" the way
        # the model's calendar time can) -- see select_for/aggregate_for, which each
        # lane's own prepare() call resolves this through, mirroring variable_for.
        self.select = _normalize_pair(select, "select", normalize_side=as_select)
        self.select = _resolve_latest_lanes(self.select, test)
        # select={"depth": d, "method": "interp"} is depth_method="interp" spelled the
        # way xarray's .sel() spells it; taken out before the literal-depth inference,
        # the derivation plan and the cache key see it (see _depth_method_from_select).
        self.select, depth_method = _depth_method_from_select(self.select, depth_method)
        # How the observation's depths are referenced, when the caller says so rather
        # than the catalog: validated once, here, and written into *both* lanes' selects
        # -- where it outranks what either lane's catalog entry (or, for the test lane,
        # the reference's convention) says -- except into a lane that already names its
        # own. A plain select stays plain (a pair-spec would change how it is routed).
        self.depth_origin = (
            None
            if depth_origin is None
            else (_canonical_depth_origin(depth_origin) or None)
        )
        if self.depth_origin is not None:
            self.select = _with_depth_origin(self.select, self.depth_origin)
        self.aggregate = _normalize_pair(aggregate, "aggregate")
        if is_pair_spec(self.aggregate):
            for role, side in self.aggregate.items():
                if side is not None and not isinstance(side, dict):
                    raise TypeError(
                        f"aggregate={{'test': ..., 'reference': ...}}'s {role!r} "
                        f"side must be a dict or None, matching aggregate= itself; "
                        f"got {side!r}."
                    )
        _validate_depth_bands(self.select, self.aggregate)
        self.method = method
        # An explicit over= always wins; otherwise the reference's featureType decides,
        # since a station reference has a time axis and no map to draw -- and failing
        # that, a select that already narrows the reference to one position implies the
        # same thing, since there is no map left to draw either way (a gridded model
        # asked for one lon/lat is exactly as reduced as a mooring is by nature). The
        # reason is kept so the family this ends up choosing can be traced to what
        # chose it.
        # Remembered, because it is only an *inferred* axis that is read through the
        # default depth (_resolve_default_depth) standing in for what has not been
        # filled in yet -- a repeat-visit station's own levels keep its depth axis,
        # which is part of what its featureType implies -- so the axis is the same
        # before and after the first align() (see _infer_over's assume_default_depth).
        self._over_implied = over is None
        if over is None:
            over, self.over_reason = self._infer_over(assume_default_depth=True)
        else:
            self.over_reason = "over= as asked"
        self.over = over
        self.time_method = time_method
        self.depth_method = depth_method
        self.tolerance = tolerance
        self.bin_anchor = bin_anchor
        self.min_coverage = min_coverage
        self.min_pairs = min_pairs
        self.metric_names = tuple(metrics) if metrics else None
        self.label = label
        # None = follow the global setting (on unless om.cache.disable()); an
        # explicit True/False overrides it for this comparison only.
        self.cache = cache
        # Pair-spec-able exactly like select=/aggregate= (see qc_for) -- a plain
        # override/"off" applies to both lanes, {"test": ..., "reference": ...}
        # gives each its own policy. No normalize_side: unlike select there is no
        # sugar to expand, just the pair-spec shape to validate.
        self.qc = _normalize_pair(qc, "qc")
        # Per-lane scalar demeaning, applied once the pair is aligned (see
        # _subtract_scalar_means) -- one bool per side, unlike qc's pair-spec, since
        # a one-sided request here is unambiguous (see _normalize_subtract_mean).
        self.subtract_mean = _normalize_subtract_mean(subtract_mean)
        # Per-lane tidal filtering, applied *before* alignment -- unlike
        # subtract_mean, at each lane's own native sample rate (see _prepare's
        # detide= paragraph). {"test": {"T": ...} | None, "reference": ...}; see
        # _normalize_detide.
        self.detide = _normalize_detide(detide)
        # Whether a profile-shaped reference's depth list was named by the caller
        # (rather than auto-filled from the reference's own levels -- see
        # _profile_depth_plan) -- see _prepare's own literal_depths= paragraph for
        # what it changes. None (the default) infers it from this Comparison's own
        # select: a depth key already carrying an explicit vertical request (list,
        # scalar, or band) can only have gotten there by the caller writing it
        # themselves, since a direct Comparison(...) call has no auto-fill step of
        # its own to second-guess. compare()'s fan passes this explicitly instead,
        # since its own auto-filled select looks identical to a caller's literal
        # one by the time it reaches here.
        if literal_depths is None:
            ref_sel = select_for(self.select, "reference")
            self.literal_depths = any(k in ref_sel for k in _ANY_VERTICAL_KEYS)
        else:
            self.literal_depths = bool(literal_depths)
        self._aligned = None
        self._metrics = None
        self._pointwise_metrics = None
        self._actual_depth = None
        # Sentinel rather than None: _reference_time_targets legitimately returns
        # None (no pruning applies, or the reference read failed), and that
        # answer is just as worth memoizing as an array -- both _cache_key and
        # align() call it, and it reads the reference to get it. _UNSET marks
        # "not computed yet" without colliding with a genuine None result.
        self._time_targets_cache = _UNSET
        # Memoized for the same reason: the test steps a climatology reference follows
        # (see _follow_steps), ``None`` -- "nothing follows" -- included.
        self._follow_cache = _UNSET
        self._follow_announced = False
        # Whether the "interp was asked for but cannot apply" warning has been said (see
        # _interpolates_onto_profile, which cache key and align() both call).
        self._interp_fallback_warned = False
        # Memoized the same way, for the same reason (a catalog lookup, and ``None`` --
        # "the reference resolved no frame" -- is itself a result worth keeping).
        self._depth_frame_cache = _UNSET
        # Point-like references answer a variant (a time slice, a depth band, a monthly
        # mean...) from one saved *basic* comparison rather than re-reading the model
        # -- see _derivation_plan. _is_pairs_base marks the basic comparison itself,
        # which must never try to derive from itself; _quiet keeps it from printing its
        # own cache line, so the user's comparison says one thing (see
        # _report_cache_use).
        self._depth_default_done = False
        self._quiet = False
        self._derivation_cache = _UNSET
        self._pairs_depth_warned = False
        self._cache_note: str | None = None
        self._lane_hit = False
        self._validate_section_request()

    def _validate_section_request(self) -> None:
        """Refuse the not-yet-built ways a transect comparison could be asked for.

        Each refusal names the follow-up it stands in for, and the exact
        spelling that works today. Called once, at construction, so a malformed
        request fails immediately rather than after the (expensive) test lane
        has already been read and reduced. A no-op for any comparison whose
        select names no transect at all.
        """
        slab_axes = self._slab_axes()
        if slab_axes != (None, None):
            self._validate_slab_request(*slab_axes)
            return
        if not names_transect(self.select):
            return
        problem = transect_pair_problem(self.select)
        if problem is not None:
            raise ValueError(problem)
        # A pair-spec reaching here names one shared path and depth list on both
        # sides (see transect_pair_problem), so either side's transect/depth reads
        # for both; the test side stands in for the section's own select.
        section_select = select_for(self.select, "test")
        if self.over is not None:
            raise ValueError(
                "over= scores a pair cell by cell along one further axis, but "
                "a vertical section already stands on two axes (depth and "
                "along-path distance) -- scoring a third axis per section "
                "cell is a follow-up, not yet built. Drop over= for a "
                "section comparison."
            )
        if any(
            "sigma0" in select_for(self.select, role) for role in ("test", "reference")
        ):
            raise ValueError(
                "select={'transect': ..., 'sigma0': ...} asks for an "
                "isopycnal section -- matching one against a reference is a "
                "follow-up, not yet built. Use select={'depth': [...]} "
                "instead."
            )

        from ocean_metrics.transect import as_transect

        parsed_transect = as_transect(section_select["transect"])  # fails fast on a
        # malformed spec too
        is_from_reference = parsed_transect["kind"] == "from_reference"
        if is_from_reference and not self._section_casts:
            raise ValueError(
                "select={'transect': {'from': 'reference'}} needs an ordered "
                "collection of discrete casts to derive the path from -- built "
                "directly, Comparison has no such list. Use "
                "om.compare(reference=[cast_1, cast_2, ...], test=..., "
                "select={'transect': {'from': 'reference'}, 'depth': [...]}, "
                "...) instead, which resolves the ordered list for you."
            )
        if is_from_reference and self._section_casts and len(self._section_casts) < 2:
            raise ValueError(
                f"select={{'transect': {{'from': 'reference'}}}} needs at "
                f"least 2 casts to lay a path through -- got "
                f"{len(self._section_casts)} ({self._section_casts!r})."
            )
        if not is_from_reference and self._section_casts:
            raise ValueError(
                f"select={{'transect': {section_select['transect']!r}}} names a "
                "path of its own, but this Comparison also carries an ordered "
                "cast list -- section_casts= only applies to "
                "select={'transect': {'from': 'reference'}}, where the casts "
                "*are* the path."
            )

        depth = next(
            (section_select[k] for k in _VERTICAL_KEYS if k in section_select), None
        )
        if not _is_fixed_depth_list(depth):
            raise ValueError(
                f"select={{'transect': ..., 'depth': {depth!r}}}: a section "
                "comparison needs an explicit list of at least 2 fixed depths "
                "-- the two lanes' native verticals share no axis, so there "
                "is no default to guess: select={'transect': ..., 'depth': "
                "[50, 200, ...]}."
            )
        for role in ("test", "reference"):
            vertical_agg = _vertical_only(aggregate_for(self.aggregate, role))
            if vertical_agg:
                raise ValueError(
                    f"aggregate={{{role!r}: {{{next(iter(vertical_agg))!r}: "
                    "...}} would collapse a section's own vertical axis -- "
                    "drop the vertical entry from aggregate= for a section "
                    "comparison."
                )

    def _validate_slab_request(
        self, test_axis: str | None, reference_axis: str | None
    ) -> None:
        """Refuse the ways a slab comparison (a box averaged along one axis) cannot run.

        A slab -- see :func:`ocean_metrics.operators.slab_in_spec` -- becomes a vertical
        section, so it inherits a section comparison's preconditions: both lanes must
        be a slab on the same surviving axis (a slab against a map, or a latitude
        slab against a longitude one, share nothing to difference), ``over=`` is not
        built for a section, and the two lanes' native verticals share no axis, so
        every lane needs an explicit list of at least 2 fixed depths. Called from
        :meth:`_validate_section_request`, once, at construction.
        """
        if test_axis != reference_axis:
            raise ValueError(
                "the test and reference lanes do not ask for the same slab: the "
                f"test's select/aggregate leaves {test_axis or 'a map'!r} standing "
                f"and the reference's leaves {reference_axis or 'a map'!r}. A "
                "section comparison needs both lanes averaged along the same "
                "horizontal axis, e.g. aggregate={'lon': 'mean'} on both."
            )
        if self.over is not None:
            raise ValueError(
                "over= scores a pair cell by cell along one further axis, but "
                "a vertical section already stands on two axes (depth and "
                "along-path distance) -- scoring a third axis per section "
                "cell is a follow-up, not yet built. Drop over= for a "
                "slab comparison."
            )
        for role in ("test", "reference"):
            select = select_for(self.select, role)
            depth = next((select[k] for k in _VERTICAL_KEYS if k in select), None)
            if not _is_fixed_depth_list(depth):
                raise ValueError(
                    f"select={{'depth': {depth!r}}}: a slab comparison (a box "
                    f"averaged along one axis, {self.aggregate!r}) draws as a depth "
                    "section and needs an explicit list of at least 2 fixed depths "
                    "-- the two lanes' native verticals share no axis, so there is "
                    "no default to guess: select={..., 'depth': [50, 200, ...]}."
                )

    def _default_depth_is_own_levels(self) -> bool:
        """Whether :meth:`_resolve_default_depth` will write the reference's own levels.

        Read-free: only the catalog's featureType and the request's own shape are asked,
        never the levels themselves -- a cast or a repeat-visit station asked for no
        depth at all stands on its own levels (a list: depth not collapsed), which is
        all the axis decision needs to know. A mooring's default is one scalar depth (or
        the surface), which collapses depth exactly as the unfilled default does, so it
        needs no stand-in.
        """
        if _feature_type(self.reference_name) not in PROFILE_FEATURE_TYPES:
            return False
        if not self._point_depth_applies() or is_pair_spec(self.select):
            return False
        return not any(k in self.select for k in _ANY_VERTICAL_KEYS)

    def _infer_over(self, assume_default_depth: bool = False) -> tuple[str | None, str]:
        """Return ``(over, why)`` for a comparison that was not told its axis.

        The reference's featureType decides (:func:`_implied_over`); failing that, a
        select that pins the reference to one position, or an aggregate that reduces it
        to one box mean, implies time.

        ``assume_default_depth`` reads a request that names no depth as the default
        :meth:`_resolve_default_depth` is about to write (see
        :meth:`_default_depth_is_own_levels`), so the axis is decided once, at
        construction, and does not move when the first :meth:`align` fills it in.
        """
        ref_select = select_for(self.select, "reference")
        if assume_default_depth and self._default_depth_is_own_levels():
            ref_select = {**ref_select, "depth": [0.0]}  # a stand-in for the levels
        over, why = _implied_over(
            self.reference_name,
            ref_select,
            aggregate_for(self.aggregate, "reference"),
        )
        if over is None and self._point_select_implies_time():
            return "time", "the select narrows the reference to one position"
        if over is None and self._spatial_mean_implies_time():
            return "time", "the aggregate collapses space to one box mean"
        return over, why

    def _point_select_implies_time(self) -> bool:
        """Whether the select alone narrows the reference to a place worth a line.

        Called only when neither an explicit ``over=`` nor the reference's own
        featureType (:func:`_implied_over`) already settled it. A select that pins
        the reference's lon *and* lat to scalars (:func:`ocean_metrics.operators
        .point_in_spec`) leaves it exactly as reduced as a real mooring is by
        nature -- there is no map left to draw either way -- unless the
        reference's own ``aggregate`` has also collapsed time itself
        (:func:`_collapses_time`), in which case there is no axis left for a line
        to run along and inferring one would be wrong rather than merely unasked.
        A scalar ``select={"season": ...}`` collapses it the same way -- one
        season's climatology field is no more a line than one time instant is.
        """
        from ocean_metrics import operators

        ref_select = select_for(self.select, "reference")
        if operators.point_in_spec(ref_select) is None:
            return False
        if isinstance(ref_select.get("season"), str):
            return False
        return not _collapses_time(aggregate_for(self.aggregate, "reference"))

    def _spatial_mean_implies_time(self) -> bool:
        """Whether the aggregate alone reduces the reference to one box mean.

        Called only when neither an explicit ``over=`` nor the reference's
        featureType nor a point select (:meth:`_point_select_implies_time`) has
        already settled it. An aggregate reducing the reference's horizontal axes
        to one joint area-weighted mean (:func:`ocean_metrics.operators
        .spatial_mean_in_spec`) leaves it exactly as reduced as a station is by
        nature -- there is no map left to draw either way -- unless the same
        aggregate has also collapsed time itself (:func:`_collapses_time`), in
        which case there is no axis left for a line to run along and inferring
        one would be wrong rather than merely unasked. A scalar
        ``select={"season": ...}`` collapses it the same way -- one season's
        climatology field is no more a line than one time instant is.
        """
        from ocean_metrics import operators

        ref_agg = _without_vertical(aggregate_for(self.aggregate, "reference"))
        if operators.spatial_mean_in_spec(ref_agg) is None:
            return False
        if isinstance(select_for(self.select, "reference").get("season"), str):
            return False
        return not _collapses_time(aggregate_for(self.aggregate, "reference"))

    def _point_route(self) -> tuple[str, str, float, float] | None:
        """The point key/lon/lat a shared select narrows both lanes to, if routing.

        ``None`` unless ``over`` is set (nothing to route otherwise -- a map has no
        line to sample a point onto) and the select is shared rather than a
        pair-spec: a deliberate ``select={"test": ..., "reference": ...}`` split
        names two positions on purpose (two moorings, or a hand-narrowed test), and
        :func:`ocean_metrics.align.align`'s two-point branch -- which compares them
        as given and warns if they are far apart -- has to see both lanes
        unrouted, or a real mismatch would go unreported.

        Used by :meth:`align` to keep the test lane gridded rather than also
        narrowing it to the same place, and by :attr:`_cache_key` so a routed
        comparison and a pair-spec one never share a cache entry despite an
        otherwise-identical ``select``.
        """
        if self.over is None or is_pair_spec(self.select):
            return None
        from ocean_metrics import operators

        return operators.point_in_spec(self.select)

    def _transect_route(self) -> dict[str, Any] | None:
        """The normalized transect spec a shared select names, if routing.

        For a pair-spec select, the one transect both sides name (the same on both
        -- see :func:`transect_pair_problem`, checked again here so a select that
        skipped construction's validation raises rather than silently not routing);
        a select that names no transect at all gives ``None``.

        Used by :meth:`align` to prepare the reference lane at the test lane's
        own snapped points (see :func:`ocean_metrics.align.path_of` and
        :func:`ocean_metrics.align._align_along_path`), and by :attr:`_cache_key`
        to mark a routed comparison's cache entry so it can never collide with
        one from before this route existed.
        """
        if not names_transect(self.select):
            return None
        problem = transect_pair_problem(self.select)
        if problem is not None:
            raise ValueError(problem)
        lanes = [select_for(self.select, role) for role in ("test", "reference")]
        from ocean_metrics.transect import as_transect

        return as_transect(lanes[0]["transect"])

    def _slab_axes(self) -> tuple[str | None, str | None]:
        """``(test_axis, reference_axis)``: the horizontal axis each lane's slab leaves.

        :func:`ocean_metrics.operators.slab_axis` read per lane, so a pair-spec select
        or aggregate (the two lanes asking for different things) is judged on what
        each lane actually receives. ``(None, None)`` for an ordinary comparison.
        """
        from ocean_metrics.operators import slab_axis

        return tuple(  # type: ignore[return-value]
            slab_axis(
                select_for(self.select, role), aggregate_for(self.aggregate, role)
            )
            for role in ("test", "reference")
        )

    def _slab_route(self) -> str | None:
        """Return the surviving axis when both lanes are one slab, else ``None``.

        A slab is a box averaged along one horizontal axis -- see
        :func:`ocean_metrics.operators.slab_in_spec`. Both lanes must be one, on the
        *same* axis: a slab against a map has no shared shape to difference, and
        :meth:`_validate_section_request` refuses that mix at construction, so by
        the time :meth:`align` asks, a non-``None`` answer here is consistent.
        Used by :meth:`align` to keep the vertical axis standing on both lanes and
        by :attr:`_cache_key` to mark a slab comparison's cache entry.
        """
        test_axis, reference_axis = self._slab_axes()
        return test_axis if test_axis == reference_axis else None

    def _test_extent_before_aggregation(
        self, region: tuple[float, float, float, float] | None = None
    ) -> tuple[float, float, float, float] | None:
        """Return the test lane's horizontal extent after select, before aggregate.

        ``(lon_min, lat_min, lon_max, lat_max)``, for cropping the *reference* to
        where the test's data actually came from when the test's own aggregate
        reduces a horizontal axis (:func:`_reduces_horizontal`). Cropping to the
        prepared lane's extent (:func:`ocean_metrics.align.bbox_of`) is right for a map
        or a time series, but a domain mean has been collapsed to its centroid by then
        -- a reference cropped to *that* is averaged over a few cells at the middle
        of the region, not over the region (a warm-tropics/cold-poles field averaged
        at its warm centre is the visible symptom).

        Coordinate-only: the lane's lon/lat are stood up as a throwaway all-zero
        array (the memoized read, :func:`ocean_metrics.sources.read`, is lazy and shared
        with the lane itself), cropped to ``region`` -- the bbox the test lane was
        itself read with, when it was -- and put through the same horizontal select
        the lane applied (:func:`_select_horizontal_then_aggregate` with nothing to
        aggregate), so a box or band select narrows this extent exactly as it
        narrowed the data. No variable is read.

        A grid straddling the antimeridian but stored in ±180 (longitudes near both
        ends) would otherwise span the globe; its extent is re-expressed 0-360 when
        that is the narrower reading, which :func:`ocean_metrics.align.subset_to_bbox`
        takes as a seam-straddling box and re-expresses the reference around.

        ``None`` when the source carries no gridded lon/lat to read it from (a
        trajectory, a table), or when ``region`` is a point -- the caller then reads
        the reference uncropped, which is always correct, only slower.
        """
        import warnings

        import xarray as xr

        import ocean_metrics as om
        from ocean_metrics import operators
        from ocean_metrics.align import (
            _is_point_bbox,
            _lon_name,
            bbox_of,
            subset_to_bbox,
        )
        from ocean_metrics.cf import find_coord

        if region is not None and _is_point_bbox(region):
            return None
        obj = om.read(self.test_name)
        lon_c, lat_c = find_coord(obj, "longitude"), find_coord(obj, "latitude")
        if lon_c is None or lat_c is None:
            return None
        if (
            lon_c.ndim == 1
            and lat_c.ndim == 1
            and lon_c.dims == (lon_c.name,)
            and lat_c.dims == (lat_c.name,)
        ):
            dims = (lat_c.dims[0], lon_c.dims[0])
            shape = (lat_c.size, lon_c.size)
        elif lon_c.ndim == 2 and lat_c.ndim == 2 and lon_c.dims == lat_c.dims:
            dims, shape = lon_c.dims, lon_c.shape
        else:
            return None
        grid = xr.DataArray(
            np.zeros(shape, dtype="int8"),
            dims=dims,
            coords={
                str(lon_c.name): lon_c.variable.load(),
                str(lat_c.name): lat_c.variable.load(),
            },
        )
        if region is not None:
            grid = subset_to_bbox(grid, region)
        horizontal = {
            k: v
            for k, v in select_for(self.select, "test").items()
            if k in operators._POINT_LON_KEYS | operators._POINT_LAT_KEYS
        }
        if horizontal:
            # Keys that name no axis of this stand-in warn about it; the lane's own
            # prepare already said so (or the key was meant for another variable).
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                grid = _select_horizontal_then_aggregate(
                    grid, horizontal, None, self.test_name
                )
        lon_min, lat_min, lon_max, lat_max = bbox_of(grid)
        if lon_max - lon_min > 180.0:
            wrapped = np.asarray(grid[_lon_name(grid)], dtype="float64") % 360.0
            if np.nanmax(wrapped) - np.nanmin(wrapped) < lon_max - lon_min:
                lon_min, lon_max = float(np.nanmin(wrapped)), float(np.nanmax(wrapped))
        return lon_min, lat_min, lon_max, lat_max

    def _resolved_path(
        self, t, troute: dict[str, Any]
    ) -> tuple[dict[str, Any], tuple[float, float, float, float]]:
        """The reference's transect select and bbox, from the test lane's own path.

        Reads ``path_lon(along)``/``path_lat(along)`` off the already-prepared
        test lane — whatever grid-aligned slice, waypoint path, line, or points
        list the user asked for, this is the path it was *asked to follow*, one
        position per column (falling back to ``lon(along)``/``lat(along)``, the
        cells it snapped to, for a lane that carries no path coordinates) — and
        re-spells it as the resolved ``points`` form
        (:func:`ocean_metrics.transect.as_transect` already treats that as
        idempotent, since it is what :func:`ocean_metrics.transect.sample_along`
        itself produces). The reference is then sampled along those points rather
        than the user's original request repeated independently, so the two lanes
        see the same path and the same number of kilometres of it.

        The positions the lanes are *paired* on are not decided here:
        :func:`ocean_metrics.align._bin_into_frame` matches the two lanes' columns
        by position, nearest to nearest, whichever one's cells are coarser. What
        sampling the reference on the requested path (rather than at the test
        lane's snapped cells) buys is that the reference does not inherit the test
        lane's sub-cell jitter: a fine model's cells wobble a few km either side of
        a straight line, and where that line is the boundary between a coarse
        reference's rows (the equator through a 1-degree grid centred at +/-0.5)
        every wobble flips the reference to the other row.

        Points are rounded to 4 decimal places, matching the ``_bbox``
        cache-key precedent in :func:`prepare_source`, so float noise carried
        through the test lane's own vertical transform does not fragment the
        reference's lane cache entry. The bbox returned alongside is built
        from the unrounded positions -- the union of the path and the snapped
        cells, so the reference crop (which :func:`ocean_metrics.align.
        subset_to_bbox` pads further) covers both.

        A column with no position (a land-masked cell on a boundary row, whose
        ``lon``/``lat`` are NaN) is not dropped -- the two lanes stay column for
        column -- its position is interpolated from the nearest positioned
        columns along the path (:func:`_fill_missing_positions`), so the
        reference is still sampled there and simply has no data wherever it has
        land of its own.
        """
        from ocean_metrics.align import _lat_name, _lon_name

        lon_name, lat_name = _lon_name(t), _lat_name(t)
        cell_lons = np.asarray(t[lon_name], dtype="float64")
        cell_lats = np.asarray(t[lat_name], dtype="float64")
        if "path_lon" in t.coords and "path_lat" in t.coords:
            lons = np.asarray(t["path_lon"], dtype="float64")
            lats = np.asarray(t["path_lat"], dtype="float64")
        else:
            lons, lats = cell_lons, cell_lats
        points = [
            [round(float(lo), 4), round(float(la), 4)]
            for lo, la in zip(
                _fill_missing_positions(lons), _fill_missing_positions(lats)
            )
        ]
        extra_select = {
            "transect": {"points": points, "method": troute.get("method", "nearest")}
        }
        all_lons = np.concatenate([lons, cell_lons])
        all_lats = np.concatenate([lats, cell_lats])
        bbox = (
            float(np.nanmin(all_lons)),
            float(np.nanmin(all_lats)),
            float(np.nanmax(all_lons)),
            float(np.nanmax(all_lats)),
        )
        return extra_select, bbox

    def _reference_sources(self) -> list[str]:
        """The catalog source name(s) standing in for ``reference``.

        ``[self.reference_name]`` for an ordinary comparison; the ordered cast
        list itself (:attr:`_section_casts`) for a ``select={"transect":
        {"from": "reference"}}`` section, whose ``reference_name`` is a "+"
        -joined display string built only for labelling (see ``__init__``)
        and does not resolve on its own. This is the one place
        :meth:`_reference_narrowing` and :meth:`_reference_time_targets_uncached`
        need to know which shape they are reading, so a route that stands a
        collection of sources in for a single reference gets the same
        test-lane narrowing either way, automatically -- rather than each
        needing its own copy of the same fix (see :meth:`_prepare_lane`).
        """
        return (
            list(self._section_casts) if self._section_casts else [self.reference_name]
        )

    def _reference_depth_frame(self) -> dict[str, Any] | None:
        """Return the depth frame the *test* lane matches its depths in.

        The model follows the observation: a CTD that measures below the moving surface
        is compared with the model's depths below *its* moving surface, a pier sonde
        with the model at a fixed height. So this is the reference's resolved
        convention (:func:`_lane_conventions` of its catalog metadata -- the first cast,
        for a section built from casts -- and its own lane select, ``depth_origin``
        included), handed to the test lane's :func:`prepare_source`. Read-free and
        memoized, and **fails open** to ``None`` (the test lane then resolves its own)
        on anything that goes wrong -- an unresolvable name, a stub, a malformed
        declaration, which the reference lane's own prepare raises for properly.
        """
        cached = getattr(self, "_depth_frame_cache", _UNSET)
        if cached is not _UNSET:
            return cached
        try:
            from ocean_metrics.catalog import resolve

            meta = resolve(self._reference_sources()[0]).metadata
            _, frame = _lane_conventions(
                meta,
                variable_for(self.variable, "reference"),
                select_for(self.select, "reference"),
            )
        except Exception:
            frame = None
        self._depth_frame_cache = frame
        return frame

    def _time_zone_labels(self) -> list[str | None] | None:
        """Return ``[test, reference]`` time zones, or ``None`` if none is declared.

        A source's declared zone changes where its naive timestamps sit in time, so the
        aligned pair it feeds is a different pair -- see :attr:`_cache_key`. Fails open
        (``None``) like the other catalog-derived entries there.
        """
        try:
            from ocean_metrics.catalog import resolve

            labels = [
                time_zone_module.time_zone_label(resolve(name).metadata)
                for name in (self.test_name, self._reference_sources()[0])
            ]
        except Exception:
            return None
        return labels if any(label is not None for label in labels) else None

    def _reference_narrowing(
        self,
    ) -> tuple[tuple[float, float, float, float] | None, tuple[Any, Any] | None]:
        """The ``(bbox, time_window)`` the reference's own catalog metadata offers.

        Read-free, and unlike :meth:`_point_route` not gated on ``over`` at all: this
        answers a different question -- not "does the plot recipe reduce to a line",
        but "does the reference's catalog entry already name a place worth cropping
        the *test* lane to before it is read" -- so it applies just as well to a
        profile (``over`` stays ``None`` for one today, and this leaves that alone)
        as to a mooring.

        ``None`` for a pair-spec select, for the same reason :meth:`_point_route`
        stays unrouted then: a deliberate ``select={"test": ..., "reference": ...}``
        names two positions on purpose, and narrowing the test to the reference's
        *catalog* position on top of that would silently override a choice the
        caller already made explicitly. A featureType outside
        :data:`NARROWING_FEATURE_TYPES` (gridded, or unresolvable) also returns
        ``(None, None)`` -- a gridded reference's extent already crops the *other*
        direction, from the test lane onto the reference, once both are read (see
        :meth:`align`).

        Each half is independent and may come back ``None`` on its own -- a NetCDF
        source with a position but no declared time coverage still narrows the
        test's space; an entry missing ``geospatial_*`` but carrying
        ``time_coverage_*`` still narrows its time. Used by :meth:`align` to crop
        the test lane before it is read, and by :attr:`_cache_key` so a run before a
        catalog rebuild widened the reference's declared record does not silently
        keep serving the narrower one.

        The bbox this returns is *degenerate* for every ``NARROWING_FEATURE_TYPES``
        member but ``trajectory`` (a mooring/profile/station is one position, not a
        region), which routes it through :func:`ocean_metrics.align.subset_to_bbox`'s
        point crop rather than its padded one: the window is centred on the true
        nearest cell regardless of a stale or approximate catalog position, so it
        never misses the grid the way a degree-padded crop around a wrong position
        could. The residual risk -- a stale position, or a coarse reference
        snapping to a cell the window does not reach -- is caught after both lanes
        are read, by :meth:`align`'s own :meth:`_verify_point_window`, which
        re-reads the test lane around the reference's *actual* resolved position
        when the two disagree by more than the window can absorb. Only a
        ``trajectory``'s non-degenerate extent still takes the padded crop, which
        *can* miss the test lane's grid entirely and raise -- :meth:`align` retries
        unnarrowed rather than failing the comparison outright, same as before this
        crop existed.

        A fixed-position entry's own ``geospatial_*_min``/``_max`` are not always
        already equal, though -- a repeat-visit station (a CTD cast returned to
        every so often) logs a slightly different GPS fix on each visit, a few
        hundred metres of noise around the one place it names. Collapsed to its
        centre here, before the bbox is even returned, so that noise still takes
        the point crop above rather than silently falling through to the padded
        one: unlike a bare ``float ==`` check downstream
        (:func:`ocean_metrics.align._is_point_bbox`, deliberately exact, since a
        tolerance there would risk misreading a real, if small, region as a
        point), this is the one place that already knows the *feature type*
        settled the question -- so it can afford to treat "basically one place"
        as one place. A degree-scale pad sized for a region can otherwise keep
        nearly the whole grid on a small regional model, which is the failure
        this closes.
        """
        if is_pair_spec(self.select):
            return None, None
        sources = self._reference_sources()
        feature = _feature_type(sources[0])
        if feature not in NARROWING_FEATURE_TYPES:
            return None, None
        windows = [w for w in (_time_coverage_of(s) for s in sources) if w is not None]
        window = (
            (min(w[0] for w in windows), max(w[1] for w in windows))
            if windows
            else None
        )
        if self._interpolates_onto_profile():
            # Interpolating onto a cast's instant needs the model steps on *both
            # sides* of it, and a contiguous crop to the cast's own (day-padded)
            # coverage can keep only one -- or none -- of them for a low-frequency
            # model, the very case interpolation is for. The discrete target
            # (see _reference_time_targets_uncached) already prunes the lane to just
            # those bracketing steps, so the window has nothing left to save.
            window = None
        if len(sources) > 1:
            # An ordered collection of discrete casts (a from_reference section,
            # the only way _reference_sources() ever returns more than one name)
            # has no single catalog position or extent for a bbox to mean -- each
            # cast's own comparison crops the test lane to its own position (see
            # _prepare_section_from_casts). Only the time half applies here.
            return None, window
        bbox = _domain_of(sources[0])
        if bbox is not None and feature != "trajectory":
            lon = 0.5 * (bbox[0] + bbox[2])
            lat = 0.5 * (bbox[1] + bbox[3])
            bbox = (lon, lat, lon, lat)
        return bbox, window

    def _interpolates_onto_profile(self) -> bool:
        """Report whether ``time_method`` interpolates onto one ``profile``'s instant.

        A ``profile`` is a single instant, which the test lane is otherwise matched to
        by the model step nearest it (:func:`ocean_metrics.align._sample_test_at_instant`)
        -- a match ``"interp"``/``"linear"`` has nothing to act on. Offering the cast's
        own time as a discrete target (:meth:`_reference_time_targets_uncached`) hands
        it to the machinery a mooring's times already travel through
        (:func:`ocean_metrics.align.subset_to_time_targets`), which interpolates the
        whole lane -- free surface and depth frame included. A pair-spec select stays
        unrouted, as it does everywhere this reads the reference's own times (with one
        warning: the nearest step is then used where interpolation was asked for), and
        so does a collection of casts (a section), which has no single instant -- each
        cast is compared as a profile of its own, and those interpolate (see
        :meth:`_prepare_section_from_casts`).
        """
        sources = self._reference_sources()
        if self.time_method not in ("interp", "linear") or len(sources) != 1:
            return False
        if _feature_type(sources[0]) != "profile":
            return False
        if is_pair_spec(self.select):
            if not self._interp_fallback_warned:
                import warnings

                from ocean_metrics import _stacklevel

                self._interp_fallback_warned = True
                warnings.warn(
                    f"time_method={self.time_method!r} cannot interpolate onto a "
                    "cast's instant under a pair-spec select (each lane is selected "
                    "on its own), so the nearest model step is used instead.",
                    stacklevel=_stacklevel.find(),
                )
            return False
        return True

    def _outside_the_record(self, start: Any, stop: Any):
        """Return the ``NoValidData`` for a target the model's record misses."""
        import pandas as pd

        from ocean_metrics.align import NoValidData

        return NoValidData(
            f"time_method={self.time_method!r} interpolates {self.test_name!r} onto "
            f"{self.reference_name!r}'s own instant, which falls outside the model's "
            f"record ({pd.Timestamp(start)} to {pd.Timestamp(stop)}), or in a gap in "
            "it -- there is no step close enough on both sides to interpolate between, "
            "and quietly taking the nearest one instead would be a different "
            "comparison. Leave time_method at its default to match the nearest step "
            "(within its reach), or drop this cast."
        )

    def _reference_is_composite(self, obj, meta: dict) -> bool:
        """Whether the reference's steps are period averages (as alignment reads them).

        :func:`ocean_metrics.align.is_composite` on the reference's own variable when it
        is a plain name (its ``cell_methods``), then on the catalog ``period``; "nothing
        says" counts as not a composite here, where alignment would take it for one --
        pruning a lane is only wrong when the reference *declares* averages to score
        the model's mean against.
        """
        import warnings

        from ocean_metrics.align import is_composite
        from ocean_metrics.operators import DERIVED
        from ocean_metrics.units import find_variable

        spec = variable_for(self.variable, "reference")
        da = None
        if isinstance(spec, str) and spec not in DERIVED:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the lane's own read says so
                da = find_variable(obj, spec)
        return bool(is_composite(obj if da is None else da, "time", meta))

    def _reference_time_targets(self) -> np.ndarray | None:
        """Memoized :meth:`_reference_time_targets_uncached`.

        Called from both :meth:`_cache_key` and :meth:`align`, and it reads the
        reference to answer (unlike the read-free :meth:`_reference_narrowing`),
        so the result -- ``None`` included, itself a meaningful answer -- is
        computed once per instance and reused, the same way :data:`_ref_depths_cache`
        avoids re-reading a profile reference for its own levels.
        """
        if self._time_targets_cache is _UNSET:
            self._time_targets_cache = self._reference_time_targets_uncached()
        return self._time_targets_cache

    def _reference_time_targets_uncached(self) -> np.ndarray | None:
        """The reference's own cast times, worth pre-selecting the test lane near.

        ``None`` unless this comparison either keeps the reference's *time*
        axis standing (``over`` resolves to the "time" CF axis), collapses it
        with a plain reducer (:func:`_collapses_time` on the *test* lane's own
        aggregate spec), or folds it into a climatology/consecutive periods
        (:func:`_time_is_climatology` -- ``groupby``/``resample``) -- against a
        fixed-position or repeat-visit reference -- :data:`POINT_FEATURE_TYPES`
        plus ``timeSeriesProfile``, the same population
        :meth:`_reference_narrowing` collapses to a point, minus ``profile``
        (already a single instant, with nothing to prune between -- except under
        ``time_method="interp"``, where that instant is itself the target to
        interpolate onto: see :meth:`_interpolates_onto_profile`) and
        ``trajectory``/``trajectoryProfile`` (a moving position pairs on space
        *and* time together, which a time-only prune here could get wrong). A
        pair-spec select stays unrouted for the same reason
        :meth:`_reference_narrowing` leaves it alone: two independently-named
        recipes, not one this can second-guess. So does a reference that declares its
        steps period averages (a catalog ``period``, a ``cell_methods`` of ``time:
        mean``; :meth:`_reference_is_composite`) when ``over`` keeps time: the model's
        mean over each period is what it is scored against, and a lane cut to one step
        per period has no mean left to take.

        ``_reference_narrowing`` only ever narrows the test lane to the
        reference's declared *coverage* -- ``(start, stop)``, a contiguous span
        (:func:`ocean_metrics.align.subset_to_time`). A repeat-visit station's
        actual casts are a sparse handful of instants inside that span. When
        ``over`` keeps time standing, alignment (:func:`ocean_metrics.align.match_axis`
        / ``_match_by_nearest``) only ever pairs each cast with the *one* test
        step nearest it -- every step the contiguous crop kept in between two
        casts is read, and for a ROMS lane run through the vertical transform,
        for nothing -- so pruning to cast-nearest steps here is lossless, a pure
        optimization. When a time aggregate collapses the axis instead (an
        ``over="Z"`` profile-family comparison averaged over time, say) *or*
        folds it into a climatology, those in-between steps are not discarded
        downstream -- they feed the mean/spread directly -- so pruning here
        *changes the result*, on purpose: matching the model to the times the
        reference actually sampled, rather than to a full window mostly not
        sampled at all, is the intended comparison, not just the fast one --
        the same reasoning a plain ``{"time": "mean"}`` station comparison
        already applies by default; a climatology fold was, until this feature,
        the one inconsistent exception. A 22-cast, one-year repeat-visit
        station otherwise forces a ``groupby: "month"``/``resample: "1MS"``
        comparison to read every model step across the whole year (one full
        chunk each, for a ROMS lane chunked one field per time step) just to
        keep the handful nearest each cast -- pruning first, before the fold
        ever runs, is what actually avoids that read, not the fold itself. This
        reads the reference itself (unlike ``_reference_narrowing``, not
        read-free) to return its own cast times, so :func:`prepare_source`'s
        ``time_targets=`` can prune the test lane to that same nearest-step set
        before the read/transform rather than after -- or, for a low-frequency
        model whose nearest step could sit meaningfully far from a cast, to
        interpolate onto the cast times instead (see ``time_method="interp"``,
        :func:`ocean_metrics.align.subset_to_time_targets`'s own ``method=``).

        The read is of the *reference* -- a sparse tabular record, not the
        model -- so it costs little next to what it saves; still, this fails
        open (returns ``None``) on any problem reading it, malformed time
        values included, since a read failure here should never be what breaks
        the comparison -- :meth:`align` falls back to the ordinary contiguous
        crop (and, for a time aggregate, the full-window mean/spread) exactly
        as if this didn't exist.
        """
        from ocean_metrics.align import TIME_DEPTH_OVER
        from ocean_metrics.operators import _CF_AXES

        # A time_depth comparison keeps time standing beside depth, exactly the
        # mooring recipe this method exists for, just with a further vertical axis
        # riding along -- so it gets the same discrete-cast-times pruning a plain
        # over="time" comparison does, for the same reason: without it, the model
        # lane reads its whole declared window just to nearest-match down to a
        # handful of visits.
        over_is_time = _CF_AXES.get(self.over) == "time" or self.over == TIME_DEPTH_OVER
        test_agg = aggregate_for(self.aggregate, "test")
        collapses_time = _collapses_time(test_agg)
        folds_time = _time_is_climatology(test_agg)
        # A single profile has no time axis to keep, collapse or fold -- but under
        # time_method="interp" its one instant is itself the target to interpolate
        # the model onto (see _interpolates_onto_profile).
        interp_profile = self._interpolates_onto_profile()
        if not (over_is_time or collapses_time or folds_time or interp_profile):
            return None
        if is_pair_spec(self.select):
            return None
        sources = self._reference_sources()
        # A single profile is one instant already -- _reference_narrowing's own
        # catalog-declared window already narrows tightly around it, and there
        # is nothing "in between" a single cast to prune away (see this
        # method's own docstring). An ordered *collection* of casts
        # (len(sources) > 1, a from_reference section) is exactly the
        # repeat-visit case this method exists for, whatever each individual
        # cast's own featureType is -- the union of N profiles' declared
        # windows can span the whole campaign, with the model's every step in
        # between read for nothing, so the featureType gate below only applies
        # to the single-source case.
        if len(sources) == 1 and not interp_profile:
            feature = _feature_type(sources[0])
            if feature not in POINT_FEATURE_TYPES and feature != "timeSeriesProfile":
                return None
        try:
            import ocean_metrics as om
            from ocean_metrics import tabular
            from ocean_metrics.catalog import resolve
            from ocean_metrics.cf import find_coord
            from ocean_metrics.sources import erddap_constraints

            ref_select = select_for(self.select, "reference")
            ref_qc = qc_for(self.qc, "reference")
            read_kwargs = {"qc": ref_qc} if ref_qc is not None else {}
            all_values = []
            composite = False
            for source in sources:
                meta = resolve(source).metadata
                constraints = erddap_constraints(meta, ref_select, None)
                obj = (
                    om.read(source, constraints=constraints, **read_kwargs)
                    if constraints
                    else om.read(source, **read_kwargs)
                )
                if tabular.is_frame(obj):
                    obj = tabular.to_dataset(obj, meta)
                composite = composite or self._reference_is_composite(obj, meta)
                coord = find_coord(obj, "time")
                if coord is None:
                    continue
                values = np.asarray(coord.values).ravel()
                if values.dtype.kind == "M":
                    values = values[~np.isnat(values)]
                if values.size:
                    all_values.append(values)
        except Exception:
            return None
        if not all_values:
            return None
        if composite and over_is_time and not (collapses_time or folds_time):
            # Period averages (daily means, say) are scored against the model's mean
            # over each of their periods, and the match averages whatever steps the
            # lane holds -- cut to the one nearest each stamp, that mean is a snapshot.
            # Left unpruned; the coarser reference then reads the whole window, which
            # is the data its means are over.
            return None
        values = np.unique(np.concatenate(all_values))
        if interp_profile and not collapses_time:
            # Interpolation never extrapolates, so a cast outside the model's own
            # catalog-declared record has nothing to land on -- refused here, read-
            # free, before the lane is read at all (align() checks the lane itself
            # too, for a source that declares no record). The record is declared to
            # the day, padded a day each side (see _time_coverage_of), so a cast just
            # outside it still reaches that second check.
            test_cov = _time_coverage_of(self.test_name)
            if test_cov is not None:
                lo, hi = (np.datetime64(x) for x in test_cov)
                if not ((values >= lo) & (values <= hi)).any():
                    raise self._outside_the_record(*test_cov)
        # When a time aggregate collapses the axis (a profile-family {"time":
        # "mean"} station comparison, most often -- and, since the check above
        # never gates a casts collection on featureType, the from_reference
        # section case too), every kept model step and every kept cast both
        # feed the mean/spread directly, rather than being read only to be
        # discarded once alignment picks nearest neighbours the way the
        # over="time"/climatology cases above work -- so a cast outside the
        # test source's own record is not a fast-path detail here: reading a
        # model snapshot for it, and letting it into the reference's own mean
        # further down, both silently blend a period the test never ran with
        # the one it did. Clamped here, once, so every caller of
        # _reference_time_targets() -- not just align()'s ordinary branch --
        # gets the same restriction to the casts the test source's own
        # catalog record (read-free, the same mechanism _reference_narrowing
        # already uses to crop the *test* lane to the *reference*'s coverage,
        # applied the other way around) actually covers. Fails open -- leaves
        # values untouched -- when that source declares no coverage, exactly
        # as _reference_narrowing's own window already can.
        if collapses_time:
            test_cov = _time_coverage_of(self.test_name)
            if test_cov is not None:
                import pandas as pd

                lo, hi = (np.datetime64(x) for x in test_cov)
                in_cov = (values >= lo) & (values <= hi)
                total = values.size
                if not in_cov.all():
                    if not in_cov.any():
                        raise ValueError(
                            f"none of {self.reference_name!r}'s {total} cast "
                            f"times fall within {self.test_name!r}'s time record "
                            f"({pd.Timestamp(test_cov[0])} to "
                            f"{pd.Timestamp(test_cov[1])}) -- there is no "
                            "overlapping period for this comparison's time "
                            "aggregate to average over. Check om.catalog.overlap"
                            f"({self.test_name!r}, {self.reference_name!r}), or "
                            "point select={'time': ...} at a period the two "
                            "sources actually share."
                        )
                    excluded = int((~in_cov).sum())
                    values = values[in_cov]
                    import warnings

                    from ocean_metrics import _stacklevel

                    warnings.warn(
                        "the time aggregate collapses time, so this comparison "
                        f"is restricted to the period {self.test_name!r} and "
                        f"{self.reference_name!r} actually share: {excluded} of "
                        f"{total} casts from {self.reference_name!r} fall "
                        f"outside {self.test_name!r}'s time record "
                        f"({pd.Timestamp(test_cov[0])} to "
                        f"{pd.Timestamp(test_cov[1])}) and are excluded from "
                        "both lanes' statistics.",
                        stacklevel=_stacklevel.find(),
                    )
        return values

    def _follow_steps(self) -> np.ndarray | None:
        """Return the test time steps a *climatology* reference follows, else ``None``.

        A reference that is a monthly climatology -- twelve calendar months, no dated
        time axis (:func:`ocean_metrics.align.month_axis`: WOA23's monthly stack, a
        roms-tools climatology file, Holte and Talley) -- has no instant of its own to
        pair a dated test step with. Against a dated test lane the reference is
        therefore laid out along the test's own steps, each taking its calendar month
        (:func:`ocean_metrics.align.follow_months`), so that every later stage sees two
        dated series: a ``times=`` bin selects its steps on both lanes and averages them
        (a bin spanning several months is the mean of those months **weighted by how
        many test steps fall in each**), ``over="time"`` pairs the climatology repeated
        at the test's months, and a plain ``aggregate={"time": "mean"}`` averages the
        months the test actually covers. The steps returned are the test source's own,
        cut to its lane's time select (the same bin or list entry ``times=`` writes).

        Automatic, and by construction a change only where the comparison could not be
        formed before. It stands down -- leaving every request exactly as it was -- for:

        - an explicit ``month`` anywhere in either lane's select or aggregate, or
          ``over="month"``: the caller already said which month, or how to fold them;
        - a reference that is not a climatology, or a test lane with no decoded calendar
          (two climatologies have no dates to follow);
        - a climatology whose twelve months sit on an undecoded ``time`` axis (WOA23)
          when the request already handles that axis: an aggregate that reduces ``time``
          with no time select (the mean of all twelve months, which worked before), or
          a *numeric* time select naming one of its raw steps. A calendar time select
          (what ``times=`` writes) is refused by such an axis, so there it follows.

        Read-free of the data (only the two sources' coordinates are opened, memoized
        like every other read) and fails open on what reading a source's coordinates
        can raise (:data:`_FOLLOW_OPEN_ERRORS`): the comparison then runs as if this
        did not exist, with one warning per comparison saying why the reference was not
        laid out along the test's months. Anything else is a bug and propagates.
        """
        if self._follow_cache is _UNSET:
            try:
                self._follow_cache = self._follow_steps_uncached()
            except _FOLLOW_OPEN_ERRORS as exc:
                self._follow_cache = None  # memoized: one warning per comparison
                if not self._quiet:
                    import warnings

                    from ocean_metrics import _stacklevel

                    warnings.warn(
                        f"could not check whether reference {self.reference_name!r} "
                        f"is a monthly climatology to pair with {self.test_name!r}'s "
                        f"months ({type(exc).__name__}: {exc}); comparing without "
                        "month-following. If the reference is a climatology, each "
                        "test step is then not paired with its own calendar month.",
                        stacklevel=_stacklevel.find(),
                    )
        return self._follow_cache

    def _follow_steps_uncached(self) -> np.ndarray | None:
        import ocean_metrics as om
        from ocean_metrics.align import month_axis
        from ocean_metrics.sources import _TIME_KEYS as time_keys

        if self._section_casts is not None:
            return None
        if self.over is not None and str(self.over).lower() == "month":
            return None
        ref_sel = select_for(self.select, "reference")
        ref_agg = aggregate_for(self.aggregate, "reference") or {}
        test_sel = select_for(self.select, "test")
        test_agg = aggregate_for(self.aggregate, "test") or {}
        if any("month" in side for side in (ref_sel, ref_agg, test_sel, test_agg)):
            return None
        # Only a gridded reference can be a climatology; a table (an ERDDAP tabledap,
        # a CTD file) is not worth opening here, and would be read whole.
        from ocean_metrics.catalog import resolve

        ref_meta = resolve(self.reference_name).metadata
        if ref_meta.get("tabledap") or ref_meta.get("featureType") in _TABULAR_FEATURES:
            return None
        reference = om.read(self.reference_name)
        axis = month_axis(reference)
        if axis is None:
            return None
        if axis != "month":
            # Twelve months on an undecoded time axis: a time aggregate with no time
            # select, or a raw numeric select, is a request this axis already answers.
            calendar_select = [ref_sel[k] for k in time_keys if k in ref_sel]
            if calendar_select:
                if not all(_is_calendar_time_value(v) for v in calendar_select):
                    return None
            elif any(k in ref_agg for k in time_keys):
                return None
        steps = _test_steps(
            self.test_name, [test_sel[k] for k in time_keys if k in test_sel]
        )
        return steps if steps is not None and steps.size else None

    def _announce_follow(self) -> None:
        """Say that the reference follows the test's months: once per comparison.

        A ``times=`` fan builds one comparison per bin, and each would say it again, so
        :func:`compare` clears :data:`_FOLLOW_SAID` at its start and the line prints
        once per test/reference pair within a call (once per comparison, outside one).
        Silent for the internal members of a base (:attr:`_quiet`).
        """
        if self._follow_announced or self._quiet:
            return
        self._follow_announced = True
        pair = (self.test_name, self.reference_name)
        if pair in _FOLLOW_SAID:
            return
        _FOLLOW_SAID.add(pair)
        print(
            f"  reference {self.reference_name!r} is a monthly climatology: each "
            f"{self.test_name!r} time step is paired with its own calendar month"
        )

    def _warn_if_no_overlap(self) -> None:
        """Warn, before either lane is read, when the two sources provably never meet.

        A test and reference whose catalog-declared extents don't overlap on some
        axis will never produce a matched pair on it either -- narrowing quietly
        gives up rather than failing (:func:`ocean_metrics.align.subset_to_time`
        returns an empty window uncropped, on purpose, since a climatology
        legitimately shares no span with anything), so without this a caller's
        first sign of the mismatch is a multi-GB read that changes nothing,
        followed by an empty or refused alignment once both lanes are finally in
        memory. Checked with :func:`_provably_disjoint_axes`, whose climatology
        exemption keeps a climatology reference from a false-alarm warning here
        too, and which a caller can also run by hand -- via
        :func:`ocean_metrics.catalog.overlap` -- *before* calling :func:`compare` at
        all.

        Silent when either side has nothing declared to check (``None`` on an
        axis, not ``False``) -- exactly :class:`ocean_metrics.catalog.Overlap`'s own
        "unknown, not a no" contract, so a source this package can't yet read
        metadata for is never mistaken for a confirmed mismatch. A directly built
        :class:`Comparison` only ever gets this warning -- :func:`compare`'s own
        fan-out skips such a pair outright, read-free, before it costs anything.
        """
        import warnings

        from ocean_metrics import _stacklevel

        bad = _provably_disjoint_axes(
            self.test_name,
            self.reference_name,
            time_reduced=_both_lanes_reduce_time(self.aggregate),
        )
        if not bad:
            return
        warnings.warn(
            f"{self.test_name!r} and {self.reference_name!r} do not overlap in "
            f"{' or '.join(bad)}, per their catalog-declared extents -- this "
            "comparison is likely to end up with nothing matched once both "
            "lanes are read. Check om.catalog.overlap"
            f"({self.test_name!r}, {self.reference_name!r}) for the declared "
            "bounds, or point select=/aggregate= at a period or region the two "
            "sources actually share. (om.compare() skips such pairs up front "
            "for the same reason.)",
            stacklevel=_stacklevel.find(),
        )

    @property
    def standard_name(self) -> str | None:
        """The CF name this comparison represents, for colormaps/labels/metrics.

        A combination carries it explicitly (``{"sum": [...], "standard_name": ...}``);
        without one there is no single CF name, and downstream falls back to defaults.

        A pair-spec's explicit ``standard_name`` wins the same way; absent that, the
        **test** side names the figure -- an arbitrary but necessary choice, since the
        two sides may resolve to different CF names (that mismatch itself is reported
        once, in :meth:`align`, rather than silently picked between here).

        A ``{"calculate": ...}`` spec usually says nothing about its own output name --
        what it produces is only known once it has run (the MLD calculator names its
        result by method, ``..._defined_by_sigma_theta`` for ``density_threshold``) --
        so, once this comparison has been aligned, the test lane's *resolved* name
        answers instead: the ``test_standard_name`` :meth:`align` records on the
        aligned pair (which survives the disk cache, where the arrays' own attrs may
        not), else the aligned ``test`` array's own ``standard_name`` attribute.
        Without that a calculated MLD drew in the anonymous default colormap and label
        in both renderers, though its name was known by then. Read off the *already
        held* aligned pair, never :attr:`aligned` -- this property never triggers an
        align or a read itself, so an un-aligned, unnamed comparison is still ``None``.
        """
        from ocean_metrics.operators import DERIVED

        spec = self.variable
        if is_pair_spec(spec):
            if name := spec.get("standard_name"):
                return name
            spec = spec["test"]
        if isinstance(spec, str):
            # A DERIVED key is a name for a spec, not a CF name -- expand it, or
            # colormaps, plot labels and the metrics table all see the key.
            spec = DERIVED.get(spec, spec)
        name = spec if isinstance(spec, str) else spec.get("standard_name")
        if name is None and self._aligned is not None:
            name = _aligned_standard_name(self._aligned, "test")
        return name

    @property
    def _cache_key(self) -> str:
        from ocean_metrics import cache as _cache

        # The matching knobs join the key the way `_aggregate` does -- smuggled into
        # `select` rather than added to key_for's signature, since they narrow *which*
        # aligned pair this is by exactly the same logic. `min_pairs` deliberately stays
        # out: it masks the metric maps, which are cheap and not cached, and leaves the
        # aligned pair itself untouched.
        extra = (
            {}
            if self.over is None
            else {
                "_over": self.over,
                "_time_method": self.time_method,
                "_tolerance": self.tolerance,
                "_bin_anchor": self.bin_anchor,
            }
        )
        # Unconditional, unlike the over-gated block above: depth_method also
        # matters to a bare fixed-depth request with no over= at all (any select=
        # {"depth": [...]}/depths= against a ROMS-shaped test lane goes through
        # _prepare's ladder either way). Always present, the same reasoning as
        # prepare_source's own unconditional `_depth_method` key -- the default
        # itself just changed, so a pair cached before this option existed must
        # never be mistaken for one built under the new default.
        extra["_depth_method"] = self.depth_method
        # A variant answered from the saved basic comparison is arithmetic on pairs, not
        # the lanes' own reduction (a band is a plain mean of the obs levels, a time
        # aggregate is taken over pairs), so its numbers differ from what the lane
        # pipeline would give for the same select/aggregate -- the two must never share
        # an entry. Decided read-free of the model (see _derivation_plan).
        plan = self._derivation_plan()
        if plan.basic is not None:
            extra["_derived"] = "pairs"
            # Answered from the *nearest*-matched pairs when an interpolated request
            # found no interp pairs saved (see _plan_derivation): a different set of
            # numbers from the same request built on interp pairs, and the two must not
            # share an entry -- or this stopgap would shadow the proper answer for ever.
            if (plan.attrs or {}).get("pairs_depth_method"):
                extra["_pairs_depth_method"] = plan.attrs["pairs_depth_method"]
        # What the reference's catalog entry says about its depths and its clock is
        # invisible to everything above: declaring it surface-referenced (or its naive
        # stamps local) changes every value of the aligned pair under an identical
        # select. The frame is the reference's resolved one, which the test lane is
        # matched in; both entries fail open (absent) like the other catalog-derived
        # ones below.
        frame = self._reference_depth_frame()
        if frame is not None:
            extra["_depth_frame"] = _frame_key(frame)
        zones = self._time_zone_labels()
        if zones is not None:
            extra["_time_zones"] = zones
        if self._section_casts is not None:
            # reference_name is a joined display string here (see __init__), so
            # the real identity -- which casts, in which order -- has to be
            # spelled out explicitly, or reordering the caller's reference=[...]
            # list (a different section) would silently share a cache entry with
            # the original order.
            extra["_section_casts"] = list(self._section_casts)
            # Each cast is now compared on its own (the model at that cast's own
            # time and position); an entry cached by the earlier build -- one read
            # at every cast's position, averaged over all their times -- is a
            # different pair and must not be served. The global cache format is
            # left alone: it would orphan every unrelated entry.
            extra["_section_build"] = "per_cast"
            if self._section_own_levels:
                # The same union named by the caller snaps each cast onto it
                # (literal depths), a different result under an identical select.
                extra["_section_levels"] = "own"
        # Unlike `min_pairs`, `min_coverage` changes the *aligned* pair itself (which
        # regridded cells survive `align`'s `min_coverage` threshold -- see
        # ocean_metrics.align.align), not a downstream metric mask, so it has to be
        # part of the key regardless of `over`. Unconditional rather than gated on
        # "!= the default": every entry cached before this knob existed was built
        # with today's fixed bug (NaN land cells silently masking cells they only
        # partly cover, see align._coverage) and holds a stale coverage field and
        # stale masked-out cells either way -- gating it would let those keep
        # matching a request that means something different now.
        extra["_min_coverage"] = self.min_coverage
        if self._point_route() is not None:
            # Without this, a routed comparison (test kept gridded, sampled at the
            # reference's snapped cell) and the same select= run before routing
            # existed (both lanes independently narrowed to a point, compared as
            # given) would be byte-identical keys for two different results -- a
            # warm cache from the old behavior would silently serve it forever.
            extra["_point_sample"] = True
        if self._transect_route() is not None:
            # Same reasoning as _point_sample above: the reference's select
            # carries the *user's* transect (waypoints, say), but what actually
            # got sampled is the resolved points form the test lane's own path
            # snapped to (see _prepare_lane's extra_select). Without this marker
            # that resolved-points select and a hypothetical future select=
            # naming the identical points directly would share a key despite
            # not being guaranteed to mean the same thing forever.
            extra["_transect_sample"] = True
        if self.over is not None and _reduces_horizontal(
            aggregate_for(self.aggregate, "test")
        ):
            # The reference is cropped to the test's extent *before* its horizontal
            # aggregate (see align()), not to the centroid that aggregate leaves --
            # a domain mean cached before that was averaged over a few cells at the
            # middle of the region on the reference side, and must not be served.
            extra["_ref_crop"] = "pre_aggregation"
        if self._slab_route() is not None:
            # A slab comparison's lanes are reduced to sections (see
            # _slab_to_section) -- a shape the same select and aggregate never
            # produced before slabs were sections, so no entry from before then
            # can match; marked anyway, like the routes above, so the key says
            # what the entry is rather than leaving it to be inferred.
            extra["_slab_section"] = True
        # Not gated on `over` the way the block above is -- _reference_narrowing()
        # applies to a profile reference too, which keeps over=None. Carried as the
        # actual values rather than a boolean flag (contrast `_point_sample`, which
        # only needs to distinguish two *behaviors*): narrowing the test lane's time
        # axis changes which of its steps ever reach the aligned pair, so a catalog
        # rebuild that widens or narrows the reference's declared record has to
        # invalidate the entry it changes, not just the ones from before this
        # feature existed. Rounded the way prepare_source's own `_bbox` key is.
        ref_bbox, ref_window = self._reference_narrowing()
        if ref_bbox is not None:
            extra["_ref_bbox"] = [round(float(b), 4) for b in ref_bbox]
        if ref_window is not None:
            extra["_ref_window"] = [str(w) for w in ref_window]
        # Same reasoning as _ref_window just above, one level more specific: a
        # time aggregate that collapses time now prunes the test lane to the
        # reference's own cast-nearest steps (see _reference_time_targets), which
        # changes the mean/spread it feeds into, not merely how it's read. A run
        # cached before that pruning existed held the full-window statistic --
        # without this in the key, it would keep being served forever as if
        # nothing changed. Digested rather than listed in full, the same way
        # prepare_source's own per-lane `_time_targets` key is (see there).
        ref_targets = self._reference_time_targets()
        if ref_targets is not None and len(ref_targets) > 0:
            import hashlib

            extra["_ref_time_targets"] = hashlib.sha1(
                ",".join(sorted(str(t) for t in ref_targets)).encode()
            ).hexdigest()
            if self.time_method in ("interp", "linear"):
                # Interpolating onto those targets drops one in a gap in the model's
                # record (align.TIME_GAP_FACTOR) -- an entry that bridged it is stale.
                from ocean_metrics.align import TIME_GAP_FACTOR

                extra["_time_gap_factor"] = TIME_GAP_FACTOR
        # A time aggregate that collapses time now also crops the *reference* (and
        # prunes its cast times) to the *test* source's own catalog-declared record
        # -- see align()'s window/time_targets fallbacks -- which changes the
        # mean/spread this entry holds whenever that record is narrower than the
        # reference's own. `_ref_time_targets` above still digests the reference's
        # *full* cast list (that method's own contract is unrelated to this), so
        # without a marker here a run cached before this crop existed would keep
        # being served forever as if nothing changed. The test's declared coverage
        # itself, not a boolean, so a later catalog rebuild that widens or narrows
        # that record also invalidates the entries it actually affects, the same
        # way `_ref_window` already does for the reference's own coverage.
        if _collapses_time(aggregate_for(self.aggregate, "test")):
            test_cov = _time_coverage_of(self.test_name)
            extra["_test_time_coverage"] = (
                [str(w) for w in test_cov] if test_cov is not None else None
            )
        if self.qc is not None:
            # Not resolved against either lane's own contract here (unlike
            # prepare_source's per-lane `_qc`, which folds in the *effective*
            # policy) -- the raw qc= request is enough to tell two aligned pairs
            # apart, and each lane's own prepared-field cache entry (which this
            # aligned result is built from) already keys on the resolved policy.
            extra["_qc"] = self.qc
        if any(self.detide.values()):
            # Same reasoning as qc just above, not subtract_mean below: detide is a
            # per-lane transform applied *before* alignment (see _prepare's detide=
            # paragraph), so it changes the very field this entry caches -- a raw
            # run and a detided run of the same comparison must never collide on
            # one aligned-pair entry the way a raw/demeaned pair deliberately does.
            extra["_detide"] = self.detide
        # `subtract_mean` is deliberately NOT part of the key: demeaning is a scalar
        # subtraction applied to the *already-aligned* pair (see
        # _subtract_scalar_means), so the expensive thing this entry holds -- the
        # regridded, aligned pair itself -- is byte-identical whether or not a mean
        # is later removed. What is cached is the raw pair, and a raw run and a
        # demeaned run of the same comparison share this one entry, each deriving its
        # own view from it on load. Pooling still tells the two apart -- that is
        # `_identity`'s job, not the cache key's (see the note there).
        # Each side's catalog *definition* alongside its name (see prepare_source's own
        # note on `definition=`). A section's reference_name is a "+"-joined display
        # string that resolves to nothing, so its definition is its casts' own, in
        # order -- from the list the comparison holds, never by splitting the string.
        from ocean_metrics.catalog import fingerprint

        reference_prints = [fingerprint(s) for s in self._reference_sources()]
        return _cache.key_for(
            test=self.test_name,
            reference=self.reference_name,
            variable=self.variable,
            select={**self.select, "_aggregate": self.aggregate, **extra},
            method=self.method,
            test_definition=fingerprint(self.test_name),
            reference_definition=(
                "+".join(reference_prints) if any(reference_prints) else ""
            ),
        )

    # -- what a point reference can be asked for ---------------------------------
    def _point_depth_applies(self) -> bool:
        """Whether this comparison's depth request is a point reference's to answer.

        True for a plain (non-pair-spec) request against a cast, a repeat-visit station
        or a mooring, asking for a depth at all: not a calculated diagnostic (no depth),
        a transect/slab/section (its own vertical), or an isopycnal request.
        """
        if self._is_pairs_base or self._section_casts:
            return False
        if _feature_type(self.reference_name) not in _SINGLE_POSITION_FEATURE_TYPES:
            return False
        if _is_calculated(self.variable) or is_pair_spec(self.variable):
            return False
        ref_select = select_for(self.select, "reference")
        if "transect" in ref_select or any(k in ref_select for k in _ISOPYCNAL_KEYS):
            return False
        from ocean_metrics.operators import slab_axis

        return slab_axis(ref_select, aggregate_for(self.aggregate, "reference")) is None

    def _resolve_default_depth(self) -> None:
        """Give a point reference asked for no depth the depth :func:`compare` would.

        The model's surface is the default for a map, a gridded reference and a surface
        buoy, but not for a cast, a repeat-visit station or a mooring at depth, which
        have no surface measurement. :func:`compare` fills those in before it builds the
        comparison -- a mooring's own depth, a cast's own levels
        (:func:`_profile_depth_plan`) -- and so does this, once, for a
        :class:`Comparison` built directly with no vertical key, so the two routes ask
        the same question (and share a cache entry). A reference with nothing to fill in
        (a surface buoy) is left on the surface default (written down as such); a
        mooring that declares no depth, and a repeat-visit station whose axis the
        caller named (``over=``), are left for :meth:`_check_depth_request` to refuse.
        """
        if self._depth_default_done:
            return
        self._depth_default_done = True
        if not self._point_depth_applies() or is_pair_spec(self.select):
            return
        if any(k in self.select for k in _ANY_VERTICAL_KEYS):
            return
        reference_agg = aggregate_for(self.aggregate, "reference")
        try:
            values, _, _ = _profile_depth_plan(
                self.reference_name,
                self.select,
                None if self._over_implied else self.over,
                False,
                "depth",
                (SURFACE,),
                None,
                {},
                ref_time_collapsed=_time_collapsed(self.select, reference_agg),
                ref_time_climatology=_time_is_climatology(reference_agg),
                aggregate=reference_agg,
                detide=self.detide,
            )
        except Exception:
            return  # nothing to fill in; _check_depth_request says what is wrong
        if not values:
            return
        depth = values[0]
        if _asks_for_surface(depth):
            # the surface is a surface buoy's own default: written down, as compare()
            # does, so the two routes (and the variants derived from it) share one entry
            if not _reference_at_surface(self.reference_name):
                return
            depth = SURFACE
        self.select = {**self.select, "depth": depth}
        self._derivation_cache = _UNSET
        # over= is not recomputed: it was decided at construction from the shape of
        # this very default (_infer_over's assume_default_depth), read-free.

    def _check_depth_request(self) -> None:
        """Refuse a depth a point reference has no data at, before anything is read.

        A cast, a repeat-visit station and a mooring at depth have no surface
        measurement, so ``"surface"`` (alone, inside a list, or the unset default that
        :meth:`_resolve_default_depth` could not replace) raises a ``ValueError``
        naming the shallowest level it does have. So does a mooring that declares no
        depth (nothing says it is at the surface: declare it, or name a depth). A depth
        band that holds a mooring's one instrument depth is its data in that layer; one
        that does not has none and raises too, as does a band none of a cast's or
        station's levels falls in. See :func:`_depth_request_problem`.
        """
        if not self._point_depth_applies():
            return
        ref_select = select_for(self.select, "reference")
        depth = next((ref_select[k] for k in _VERTICAL_KEYS if k in ref_select), None)
        problem = _depth_request_problem(self.reference_name, depth)
        if problem is not None:
            raise ValueError(
                f"{self.reference_name!r} {problem.reason}. {problem.advice}".strip()
            )

    # -- variants answered from saved pairs ---------------------------------------
    def _sibling(self, select: dict[str, Any], **overrides: Any) -> Comparison:
        """Return a comparison like this one with its own ``select``, no variant knobs.

        The basic comparison (see :meth:`_derivation_plan`) is
        this request with the *variant* parts taken off -- no aggregate, no detide, no
        demeaning, ``over`` left to the featureType -- and everything that decides which
        model-data pairs exist (variable, method, qc, matching knobs, depth frame) kept.
        Marked as a base so it never tries to derive from itself, and quiet so
        the user's own comparison is the one that speaks (:meth:`_report_cache_use`).
        """
        kwargs: dict[str, Any] = {
            "reference": self.reference_name,
            "test": self.test_name,
            "variable": self.variable,
            "select": select,
            "aggregate": None,
            "method": self.method,
            "over": None,
            "time_method": self.time_method,
            "depth_method": self.depth_method,
            "depth_origin": self.depth_origin,
            "tolerance": self.tolerance,
            "bin_anchor": self.bin_anchor,
            "min_coverage": self.min_coverage,
            "min_pairs": self.min_pairs,
            "metrics": self.metric_names,
            "label": self.label,
            "cache": self.cache,
            "qc": self.qc,
            "subtract_mean": False,
            "detide": False,
            "literal_depths": False,
        }
        kwargs.update(overrides)
        twin = Comparison(**kwargs)
        twin._is_pairs_base = True
        twin._quiet = True
        return twin

    def _derivation_plan(self) -> _DerivationPlan:
        """Whether this request can be answered from saved pairs, and from which.

        Memoized: it is asked by :attr:`_cache_key` (a derived result must never share
        an entry with the lane pipeline's, whose numbers differ) and by :meth:`align`.
        Reads the *reference* (a cast's own levels) but never the model, and fails open
        -- any trouble means ``basic=None`` and the ordinary lane pipeline runs.
        """
        if self._derivation_cache is _UNSET:
            try:
                self._derivation_cache = self._plan_derivation()
            except Exception as exc:
                self._derivation_cache = _DerivationPlan(
                    None, f"could not be planned ({type(exc).__name__}: {exc})", {}, []
                )
        return self._derivation_cache

    def _plan_derivation(self) -> _DerivationPlan:
        """Build this request's :class:`_DerivationPlan`; see :meth:`_derivation_plan`.

        A cast or a mooring is compared at the observations' own times and levels, and
        that pairing is the expensive part (the model read and sampled at every obs
        point). Every variant a caller then asks -- a time slice, depth levels or bands,
        a monthly mean, detiding -- is arithmetic on those pairs
        (:mod:`ocean_metrics.pairs`), so the **basic comparison** (this request with its
        time narrowing, aggregate, detide and demeaning taken off, depth at the obs's
        own levels) is computed and cached once and each variant derived from it.

        ``basic`` is ``None`` (with a reason) for everything the saved pairs cannot
        answer: a reference that is not point-like (gridded, trajectory,
        trajectoryProfile), a section/transect/slab, a pair-spec or calculated variable,
        a pair-spec select/aggregate, an isopycnal request, an explicit ``over=`` the
        featureType would not have chosen, detide on a single cast, and anything
        :func:`ocean_metrics.pairs.derivable` refuses (a depth the obs never sampled, an
        unrecognized key...). It is also ``None`` -- reason "is the basic comparison" --
        when the request *is* the basic one: it then runs the ordinary pipeline, its
        result is exactly what that always gave, and it is the entry the base is built
        from.

        What is stripped before :func:`~ocean_metrics.pairs.derivable` sees the select:
        every key that is neither time nor vertical (a point lon/lat, a depth-origin
        declaration). The basic comparison keeps them, so they are reproduced, not
        varied. A ``season`` select (the season fan's) is derived when the aggregate is the
        matching ``{"groupby": "season", ...}`` -- it picks one group off the axis that
        aggregate creates -- and refused otherwise (and always on a cast, whose time
        choices are casts).

        A ``timeSeries``/``station``/``point`` base has one level and no depth axis, so
        what its depth request may be depends on where its instrument is:

        * a plain depth (the instrument's own, in metres) is the basic comparison's
          depth;
        * ``"surface"`` (or no depth at all) is answered only for a station that is
          itself *at* the surface (:func:`_reference_at_surface`), whose basic
          comparison *is* the surface comparison -- the model's native top cell against
          the buoy. Any other station never gets here: :meth:`_check_depth_request`
          refused the request first;
        * a depth **band** (a layer, with or without a vertical mean) is answered when
          the instrument lies inside it: the one level is all the station has in the
          layer, so the result is the basic pairs with ``actual_depth`` the instrument's
          depth and ``depth_band`` the layer asked for. An instrument outside the band
          (or one that declares no depth) has nothing in it and is refused by
          :meth:`_check_depth_request`. A cast's or visit station's layers are
          :func:`ocean_metrics.pairs.derivable`'s: a layer none of its levels falls in
          is not answerable either (refused by :meth:`_check_depth_request` the same
          way) -- unless it is one of several layers, where it is left NaN;
        * a list, or a vertical aggregate of a plain depth, fall back to the lanes.

        ``depth_method`` is handed to :func:`~ocean_metrics.pairs.derivable` and
        :func:`~ocean_metrics.pairs.derive` for a cast or profiling station only, so a
        fixed depth that is not one of the reference's own levels is answerable: snapped
        to the nearest level (``"nearest"``) or interpolated between the two around it
        (``"interp"``/``"linear"``). An interpolated request at a fixed depth (between
        levels or on one) whose own ``interp`` basic comparison is not saved, but whose
        ``nearest`` one is, is answered from the latter --
        ``extra_attrs["pairs_depth_method"] = "nearest"``, which
        :attr:`_cache_key` keys apart and :meth:`_warn_on_pairs_depth` reports --
        rather than reading the model again to save an ``interp`` set.
        """
        from ocean_metrics import operators, pairs
        from ocean_metrics.sources import _TIME_KEYS as _ALL_TIME_KEYS

        def no(why: str) -> _DerivationPlan:
            return _DerivationPlan(None, why, {}, [])

        if self._is_pairs_base:
            return no("this is the saved basic comparison itself")
        feature = _feature_type(self.reference_name)
        if feature not in _SINGLE_POSITION_FEATURE_TYPES:
            return no(
                f"the reference ({feature or 'gridded'}) is not a cast or a station"
            )
        if self._section_casts:
            return no("a section stacked from casts is not one set of pairs")
        if (
            is_pair_spec(self.variable)
            or is_pair_spec(self.select)
            or is_pair_spec(self.aggregate)
        ):
            return no("a per-lane (test/reference) request is not one set of pairs")
        if _is_calculated(self.variable):
            return no("a calculated diagnostic is computed on the model's whole column")
        if self._transect_route() is not None or self._slab_route() is not None:
            return no("a transect or slab is not a station's pairs")
        select = dict(self.select)
        aggregate = dict(self.aggregate or {})
        if any(k in select for k in _ISOPYCNAL_KEYS):
            return no("an isopycnal request reads the model's density surfaces")
        if feature == "profile" and any(self.detide.values()):
            return no("a single cast has no time series to detide")
        implied, _ = _implied_over(self.reference_name, select, aggregate)
        if self.over != implied:
            return no(f"over={self.over!r} was named, not the featureType's own choice")

        time_like = _ALL_TIME_KEYS | {"season"}
        passed = {
            k: v for k, v in select.items() if k in time_like or k in _VERTICAL_KEYS
        }
        # What the basic comparison keeps: the horizontal/point keys and declarations,
        # i.e. everything neither narrowing time nor naming a depth.
        basic_select = {
            k: v
            for k, v in select.items()
            if k not in time_like and k not in _VERTICAL_KEYS
        }
        extra_attrs: dict[str, Any] = {}
        if feature in PROFILE_FEATURE_TYPES:
            levels = _profile_reference_depths(self.reference_name, {})
            basic_select["depth"] = list(levels)
            obs_levels: list[float] = list(levels)
            literal = False
        else:
            literal = self.literal_depths
            named = [k for k in _VERTICAL_KEYS if k in select]
            if len(named) > 1:
                return no("the select names the vertical axis more than once")
            depth = select[named[0]] if named else None
            at_surface = _reference_at_surface(self.reference_name)
            band = _single_band(depth)
            if band is not None:
                # A layer of a one-instrument station: its one level is all the data it
                # has in the layer, so the layer's pairs are the basic pairs.
                z = _instrument_depth(self.reference_name)
                if z is None:
                    return no(
                        "the station's instrument depth is not declared "
                        "(geospatial_vertical_min/max), so a layer cannot be "
                        "answered from its one level"
                    )
                if not band[0] <= z <= band[1]:
                    return no(
                        f"the station's instrument at {z:g} m is outside the "
                        f"{band[0]:g}-{band[1]:g} m layer"
                    )
                if any(
                    not operators._is_plain_mean(aggregate[k])
                    for k in _VERTICAL_KEYS
                    if k in aggregate
                ):
                    return no(
                        "only a plain mean over the layer can be taken of a "
                        "station's one level"
                    )
                # a mean over the layer of one level is that level: nothing to reduce
                aggregate = {
                    k: v for k, v in aggregate.items() if k not in _VERTICAL_KEYS
                }
                passed = {k: v for k, v in passed.items() if k not in _VERTICAL_KEYS}
                basic_select["depth"] = SURFACE if at_surface else z
                obs_levels = [] if at_surface else [z]
                extra_attrs = {"actual_depth": z, "depth_band": [band[0], band[1]]}
            elif depth is None or (
                not isinstance(depth, list | tuple) and is_surface_request(depth)
            ):
                # (a list is a depth axis of its own, a different comparison)
                if not at_surface:
                    return no(
                        "the station is not at the surface, so the model's top "
                        "cell is not what it measures"
                    )
                if any(k in aggregate for k in _VERTICAL_KEYS):
                    return no("a station's pairs have no depth axis to average over")
                basic_select.update({k: select[k] for k in named})
                obs_levels = []
            elif isinstance(depth, int | float | np.number) and not isinstance(
                depth, bool
            ):
                if any(k in aggregate for k in _VERTICAL_KEYS):
                    return no("a station's pairs have no depth axis to average over")
                basic_select.update({k: select[k] for k in named})
                obs_levels = [float(depth)]
            else:
                return no(
                    "a station's pairs are at its one level, so only a plain depth "
                    "(in meters), the surface of a surface station, or a layer "
                    "holding the instrument can be derived, not a list"
                )
        # Only a cast or a profiling station has a depth axis for depth_method to act
        # on; a station's one level is its own and nothing is read off or between it.
        depth_method = self.depth_method if feature in PROFILE_FEATURE_TYPES else None
        ok, why = pairs.derivable(
            passed,
            aggregate,
            feature_type=feature,
            obs_levels=obs_levels,
            detide=self.detide,
            depth_method=depth_method,
        )
        if not ok:
            return no(why)
        basic = self._sibling(basic_select, literal_depths=literal)
        if (
            depth_method in ("interp", "linear")
            and self._use_cache()
            and _asks_fixed_depths(passed)
        ):
            # An interpolated answer at a fixed depth is built from the saved pairs of
            # the same depth_method when they exist. When they do not but the *nearest*
            # pairs do (the usual case: the full-column comparison was run first, with
            # the default), those answer instead -- interpolating the matched values
            # between the two bracketing levels, or taking the level itself when the
            # depth is one -- rather than reading the whole model again to save an
            # "interp" set just for this. The result says so (see
            # _warn_on_pairs_depth) and is keyed apart (_cache_key), so a later
            # interp-built base is never shadowed by this fallback answer.
            from ocean_metrics import cache as _cache

            if not _cache.has(basic._cache_key):
                nearest = self._sibling(
                    basic_select, literal_depths=literal, depth_method="nearest"
                )
                if _cache.has(nearest._cache_key):
                    basic = nearest
                    extra_attrs = {**extra_attrs, "pairs_depth_method": "nearest"}
        if (
            self.select == basic.select
            and not any(aggregate.values())
            and not any(self.detide.values())
            and self.literal_depths == basic.literal_depths
            and self.over == basic.over
        ):
            return no("this request is the basic comparison")
        return _DerivationPlan(
            basic,
            why,
            {
                "select": passed,
                "aggregate": aggregate,
                "feature_type": feature,
                **({"depth_method": depth_method} if depth_method else {}),
            },
            obs_levels,
            extra_attrs,
        )

    def _pairs_base(self, use_cache: bool, refresh: bool):
        """Return ``(base, built)``: the saved matched pairs of this *basic* comparison.

        The base *is* the basic comparison's ordinary aligned pair -- the model read and
        sampled at the observations' own times and levels -- under its ordinary cache
        entry, so a user who asked for exactly the basic comparison and a variant that
        derives from it share one entry. ``built`` says whether the model was read for
        it (``False`` when the saved pair answered).
        """
        from ocean_metrics import cache as _cache

        base = self.align(refresh=refresh)
        built = not (use_cache and self._cache_note == _cache.USED_ALIGNED)
        return base, built

    def _align_from_pairs(self, plan: _DerivationPlan, use_cache: bool, refresh: bool):
        """Answer this request from the saved pairs of its basic comparison.

        The base is loaded (``cache.USED_PAIRS``: the model is not read) or built
        (``SAVED_PAIRS``: the one-time cost, after which every variant is free). The
        derived pair is cached under this request's own key like any aligned result, so
        an exact repeat is a plain hit.
        """
        from ocean_metrics import pairs

        base, built = plan.basic._pairs_base(use_cache, refresh)
        # A station's base has no depth axis to read its level off (one instrument, one
        # level), so the level the basic comparison was made at is passed alongside.
        aligned = pairs.derive(
            base,
            detide=self.detide,
            obs_levels=plan.obs_levels,
            subject=repr(self.reference_name),
            **plan.args,
        )
        if plan.args["feature_type"] in PROFILE_FEATURE_TYPES:
            aligned = self._tidy_derived_profile(aligned, plan)
        if plan.attrs:
            aligned.attrs.update(plan.attrs)
        aligned.attrs["derived_from"] = "pairs"
        aligned.attrs["derived_reason"] = plan.reason
        self._warn_on_pairs_depth(aligned)
        self._aligned = aligned
        self._actual_depth = aligned.attrs.get("actual_depth")
        self._warn_on_definition_mismatch(
            _aligned_standard_name(aligned, "test"),
            _aligned_standard_name(aligned, "reference"),
        )
        from ocean_metrics import cache as _cache

        self._cache_note = _cache.SAVED_PAIRS if built else _cache.USED_PAIRS
        if use_cache:
            _cache.save(self._cache_key, aligned)
        self._subtract_scalar_means()
        return self._aligned

    def _warn_on_pairs_depth(self, aligned) -> None:
        """Say when a depth answered from saved pairs was snapped or interpolated.

        Reads only the pair's own attributes, so a fresh derivation
        (:meth:`_align_from_pairs`) and a plain cache hit of its saved result say the
        same thing. Two cases are worth a warning, both only on a result
        :mod:`ocean_metrics.pairs` derived (``derived_from == "pairs"``; the lanes route
        has its own, native, depth handling and is silent here):

        * ``depth_requested`` is on the pair: the asked depth was not one of the
          reference's sampled levels and ``depth_method="nearest"`` snapped it to the
          nearest, ``actual_depth``;
        * the request was interpolated (``depth_method="interp"``) but the pairs were
          matched with ``depth_method="nearest"`` -- the fallback of
          :meth:`_plan_derivation` when only the nearest full-column pairs are saved,
          flagged by ``pairs_depth_method``: between two levels
          (``depth_interpolated_between``) or on one of them, where the model side is
          still at its nearest level. Pairs of the same method are the ordinary answer
          and are silent.
        """
        import warnings

        from ocean_metrics import _stacklevel

        attrs = aligned.attrs
        if attrs.get("derived_from") != "pairs" or self._pairs_depth_warned:
            return
        # compare() aligns each comparison once to vet it and the caller usually aligns
        # again (a plain hit): one comparison says it once, a new call says it afresh.
        self._pairs_depth_warned = True
        ref = repr(self.reference_name)
        if "depth_requested" in attrs and np.ndim(attrs["depth_requested"]) == 0:
            req = float(attrs["depth_requested"])
            got = float(attrs["actual_depth"])
            warnings.warn(
                f"{ref}: {req:g} m is not one of its sampled depths -- compared at "
                f"the nearest, {got:g} m (depth_method='nearest'), from the saved "
                f"model-data pairs. Pass depth_method='interp' to interpolate to "
                f"{req:g} m instead.",
                stacklevel=_stacklevel.find(),
            )
        elif (
            attrs.get("pairs_depth_method") == "nearest"
            and "depth_interpolated_between" in attrs
        ):
            between = np.asarray(attrs["depth_interpolated_between"], dtype=float)
            target = np.asarray(attrs.get("actual_depth"), dtype=float).reshape(-1)
            if between.size == 2:
                zi, zj = between.reshape(-1)
                where = f"{float(target[0]):g} m between its levels {zi:g} and {zj:g} m"
            else:
                where = (
                    f"{', '.join(f'{z:g}' for z in target)} m between the levels "
                    "each of them sits between"
                )
            warnings.warn(
                f"{ref}: interpolated to {where} from the saved model-data pairs, "
                "which were matched with depth_method='nearest' (no 'interp' set is "
                "saved).",
                stacklevel=_stacklevel.find(),
            )
        elif attrs.get("pairs_depth_method") == "nearest":
            # an interp request at one of the reference's own levels: nothing to
            # interpolate between, but the model side of those pairs was still taken at
            # its nearest level rather than interpolated to the observation's
            target = np.asarray(attrs.get("actual_depth", []), dtype=float).reshape(-1)
            at = f" at {', '.join(f'{z:g}' for z in target)} m" if target.size else ""
            warnings.warn(
                f"{ref}: compared{at} from the saved model-data pairs, whose model "
                "values were matched with depth_method='nearest' (no 'interp' set is "
                "saved), so the model is at its nearest level there rather than "
                "interpolated to it.",
                stacklevel=_stacklevel.find(),
            )

    def _tidy_derived_profile(self, aligned, plan: _DerivationPlan):
        """Give a derived cast/visit the two behaviours the lane pipeline's reading has.

        Both are the lane reading's own, restated on the derived pair so the two routes
        agree: once time has narrowed to one cast, a level the cast never sampled is an
        all-NaN hole of the rectangular pivot and is dropped (the cast is compared on
        exactly its own depths -- not when the depths were named literally, where the
        NaN levels are the point); and one fixed level of a ragged station sampled on
        under half its visits warns, since that usually means the wrong level for how
        the station was visited.
        """
        import warnings

        from ocean_metrics import _stacklevel, operators

        reference = aligned["reference"]
        zdim = operators.resolve_dim(reference, "Z")
        tdim = operators.resolve_dim(reference, "T")
        has_time = tdim is not None and tdim in reference.dims
        # Layers are not levels the cast never sampled: an empty one among several is
        # NaN by request (pairs.derive warned), and stays on the axis it was asked for.
        # (a band that keeps the observed levels is a depth subset like a list: a level
        # the cast never sampled is still a hole to drop)
        asked = next(
            (
                plan.args["select"][k]
                for k in _VERTICAL_KEYS
                if k in plan.args["select"]
            ),
            None,
        )
        bands = None if _any_band_keeps_levels(asked) else _bands_of(asked)
        if (
            zdim is not None
            and zdim in reference.dims
            and not has_time
            and not self.literal_depths
            and bands is None
        ):
            sampled = reference.notnull().any([d for d in reference.dims if d != zdim])
            if not bool(sampled.all()):
                aligned = aligned.isel({zdim: np.flatnonzero(np.asarray(sampled))})
        depth = next(
            (
                plan.args["select"][k]
                for k in _VERTICAL_KEYS
                if k in plan.args["select"]
            ),
            None,
        )
        if (
            plan.args["feature_type"] == "timeSeriesProfile"
            and isinstance(depth, int | float | np.number)
            and not isinstance(depth, bool)
            and has_time
            and reference.sizes[tdim] > 0
            and "actual_depth" in aligned.attrs
        ):
            finite_frac = float(np.isfinite(reference).mean())
            if finite_frac < 0.5:
                warnings.warn(
                    f"{self.reference_name!r}: {aligned.attrs['actual_depth']:g} m "
                    f"(nearest to {float(depth):g} m) has data on only "
                    f"{finite_frac:.0%} of this station's visits -- a "
                    "ragged timeSeriesProfile station samples different "
                    "depths on different visits, so one fixed level can "
                    "be sparse. Pass depths=[...] for a level this "
                    'station actually visits often, select={"depth": '
                    '{"min": ..., "max": ...}} for a band, or select='
                    '{"time": <one visit>} to compare a single cast '
                    "over its own depths instead.",
                    stacklevel=_stacklevel.find(),
                )
        return aligned

    def _report_cache_use(self) -> None:
        """Say, once, which saved layer answered this comparison (nothing if none did).

        The highest layer wins: a saved aligned pair, else saved matched pairs (a
        derived variant, or the one-time save of a new base), else a saved model lane.
        A comparison computed entirely fresh prints nothing; so do the internal members
        of a base (:attr:`_quiet`), whose parent speaks for them.
        """
        from ocean_metrics import cache as _cache

        if self._quiet or not self._use_cache():
            return
        what = self._cache_note or (_cache.USED_LANE if self._lane_hit else None)
        if what is None:
            return
        variable = (
            self.variable
            if isinstance(self.variable, str)
            else _short_variable_label(self.variable)
        )
        _cache.report_use(
            f"{self.test_name} vs {self.reference_name} ({variable})", what
        )

    def _use_cache(self) -> bool:
        """Whether this comparison caches: its own setting, else the global one."""
        from ocean_metrics import cache as _cache

        return _cache.enabled() if self.cache is None else self.cache

    def _prepare_lane(
        self,
        source: str,
        use_cache: bool,
        refresh: bool,
        role: str = "test",
        bbox: tuple[float, float, float, float] | None = None,
        point_window_cells: int | None = None,
        time_window: tuple[Any, Any] | object | None = _UNSET,
        time_targets: Any = _UNSET,
        time_targets_method: str | object = _UNSET,
        drop_keys: tuple[str, ...] = (),
        extra_select: dict[str, Any] | None = None,
        keep: tuple[str, ...] = (),
    ):
        """Reduce one source to its comparable field, via the lane cache.

        ``role`` names the lane in the error raised if the reduction left it more than a
        map — the one thing a comparison's use of :func:`prepare_source` needs that a
        field's does not. With ``over`` set that check is *not* wanted: the axis it
        would refuse is the one this comparison exists to score against, and
        :func:`ocean_metrics.align.align` still refuses any further one.

        ``bbox`` crops the lane before it is read into memory; see
        :func:`prepare_source`. ``point_window_cells`` is that same module's own
        override of how many cells a *point* bbox's crop keeps -- see
        :meth:`align`, which passes a shrunk window for the test lane once it
        knows the comparison's regrid resolves to a nearest-neighbour sample.
        ``time_targets`` is that same module's own further, discrete time crop --
        see its docstring and :meth:`_reference_time_targets` -- and
        ``time_targets_method`` chooses how it is applied (nearest-step prune, the
        default, or a linear interpolation onto the targets); see
        :meth:`align`, which derives it from :attr:`time_method`.

        ``time_window``/``time_targets``/``time_targets_method`` default to the
        sentinel :data:`_UNSET`, not ``None``/``"nearest"`` -- distinguishing "the
        caller has an opinion, even if it's 'nothing to narrow to'" from "the
        caller named none, so decide for them". For ``role="test"`` an ``_UNSET``
        narrowing arg is computed from ``self`` (:meth:`_reference_narrowing`,
        :meth:`_reference_time_targets`, :attr:`time_method`) rather than left as
        "no narrowing" -- so every route that reduces the test lane through this
        method narrows it to the reference automatically, the one thing that
        used to have to be recomputed and threaded through by hand at each call
        site (:meth:`align`'s ordinary branch does; a ``select={"transect":
        {"from": "reference"}}`` section forgot to, and read a model lane's
        entire time record trying to average a handful of casts against it). A
        caller with its own opinion -- an explicit value, ``None`` included --
        always wins: the bbox-miss retry below still wants the narrower window
        even without a bbox, and :meth:`_verify_point_window`'s re-centred
        re-read passes its own already-resolved values. ``role="reference"``
        never auto-narrows -- a reference is never pruned to itself -- so
        ``_UNSET`` there just becomes the ordinary "nothing given" default.

        ``drop_keys`` removes keys from this lane's own select before it is prepared
        — used by :meth:`align` to keep the test lane gridded when a shared point
        select is routed through :func:`ocean_metrics.align.sample_at` instead of also
        narrowing the test independently (see :meth:`_point_route`).

        ``extra_select`` is ``drop_keys``' additive counterpart: keys written into
        this lane's own select (overwriting any it already names) before it is
        prepared. Used by the transect route to replace the reference's own
        ``select={"transect": ...}`` with the resolved ``{"points": [...]}`` form
        the test lane's snapped path resolved to (see :meth:`_transect_route`) —
        the reference then samples exactly the test's own positions, and the
        replacement select flows into :func:`prepare_source`'s ordinary key
        hashing, so the reference's lane cache entry is automatically keyed on
        which points it was actually sampled at, no separate plumbing needed.

        ``keep`` is :func:`_require_reduced`'s own ``keep=`` — the axes this
        comparison draws rather than refuses (a vertical section's depth axis).
        """
        if role == "test":
            if time_window is _UNSET:
                time_window = self._reference_narrowing()[1]
            if time_targets is _UNSET:
                time_targets = self._reference_time_targets()
            if time_targets_method is _UNSET:
                time_targets_method = (
                    "interp" if self.time_method in ("interp", "linear") else "nearest"
                )
        else:
            if time_window is _UNSET:
                time_window = None
            if time_targets is _UNSET:
                time_targets = None
            if time_targets_method is _UNSET:
                time_targets_method = "nearest"
        select = select_for(self.select, role)
        if drop_keys:
            select = {k: v for k, v in select.items() if k not in drop_keys}
        if extra_select:
            select = {**select, **extra_select}
        # A Comparison's own default is the surface, unlike a bare Field (see
        # `surface`'s definition in _prepare) -- injected here, once, as an
        # explicit "depth" key, so it flows into prepare_source's ordinary
        # select and cache-key hashing with no separate plumbing (the same
        # idiom _transect_route's extra_select already relies on, just above).
        # A section keeps its native levels standing instead, matching what an
        # unset depth already means for a transect in _prepare.
        #
        # A slab (a box averaged along one horizontal axis, see
        # ocean_metrics.operators.slab_in_spec) is a section too: its vertical axis
        # stays standing, so no surface default is injected for it either. The
        # constructor already requires a depth list for one (see
        # _validate_section_request), so this is the belt to that pair of braces.
        from ocean_metrics.operators import slab_axis

        if (
            not _names_vertical(select)
            and "transect" not in select
            and slab_axis(select, aggregate_for(self.aggregate, role)) is None
        ):
            select = {**select, "depth": SURFACE}
        hits_before = _LANE_HITS
        # A climatology reference follows the test's months (see _follow_steps).
        follow = self._follow_steps() if role == "reference" else None
        if follow is not None:
            self._announce_follow()
        result = prepare_source(
            source,
            variable_for(self.variable, role),
            select,
            aggregate_for(self.aggregate, role),
            use_cache=use_cache,
            refresh=refresh,
            require_reduced=None if self.over else role,
            require_reduced_keep=keep,
            bbox=bbox,
            point_window_cells=point_window_cells,
            time_window=time_window,
            time_targets=time_targets,
            time_targets_method=time_targets_method,
            follow_times=follow,
            qc=qc_for(self.qc, role),
            detide=detide_for(self.detide, role),
            # Only the reference lane's own observational branch reads a caller-
            # named depth list any differently (see _prepare's literal_depths=
            # paragraph) -- the test/model lane already reads exactly what it is
            # asked for regardless, so this is scoped to "reference" alone, the
            # same way the profile-depth machinery elsewhere in this class treats
            # the reference as the one lane with "its own levels" to speak of.
            literal_depths=self.literal_depths and role == "reference",
            # Unlike literal_depths=, passed for both roles unconditionally: it
            # only ever changes anything for a ROMS-shaped (s_rho) lane going
            # through _prepare's fixed-depth ladder, which an observational
            # reference lane never reaches -- there is no role-scoping to get
            # wrong here the way there is above.
            depth_method=self.depth_method,
            over=self.over,
            # The model follows the observation: the test lane matches its depths in
            # the reference's frame (see _reference_depth_frame); the reference lane
            # reads its own.
            depth_convention=self._reference_depth_frame() if role == "test" else None,
        )
        if _LANE_HITS > hits_before:
            self._lane_hit = True
        return result

    def _warn_on_pair_spec_mismatch(
        self, test_da, reference_da, *, trust_name_fallback: bool = True
    ) -> None:
        """Warn once when a pair-spec's two sides resolve to different standard_names.

        An explicit ``standard_name`` on the pair-spec settles the question, so this
        never fires (the caller has already said the two recipes describe the same
        quantity). Without one, a mismatch means the comparison may not be scoring
        one quantity against itself -- the metrics have no way to say that on their
        own (see the standing "warn, don't annotate" rule), so this is the one place
        it gets said, once, before anything downstream treats the pair as settled --
        including on a *cached* result, or every process after the one that first
        computed the pair would silently miss the one safety net an unlabelled
        pair-spec has.

        "Different" means a different *quantity*, not a different spelling
        (:func:`ocean_metrics.vocabulary.same_quantity`): ``"mixed_layer_depth"`` on one
        side and ``"ocean_mixed_layer_thickness"`` on the other are one variable and
        stay silent, where a temperature-defined mixed layer depth against a
        sigma_theta one is two, and warns. The generic name and a specific definition
        are not the same quantity either (the generic has not said which definition it
        carries), so that pairing warns too -- this check makes no exception for a
        family. The plain-request counterpart, for a *broad* ``variable="mld"`` rather
        than a pair-spec, is :meth:`_warn_on_definition_mismatch`.

        Checked against the *resolved* fields rather than the specs themselves: a
        ``{"calculate": ...}`` spec's output name is not statically knowable (only its
        *inputs* are, via :data:`ocean_metrics.operators.CALCULATOR_INPUTS`), so this has
        to wait until both lanes have actually been read. ``attrs["standard_name"] or
        .name`` is the same fallback :func:`ocean_metrics.units.find_variable` itself
        uses -- a properly standardized field is keyed *by* its standard_name even
        when nothing stamped the attribute explicitly.

        ``trust_name_fallback=False`` for the two arrays :meth:`align` pulls out of a
        *cached, aligned* result: :func:`ocean_metrics.align.align` names its output
        variables literally ``"test"``/``"reference"`` (see its ``test_name``/
        ``reference_name`` parameters), so ``.name`` there is always ``"test"`` and
        always ``"reference"`` -- always unequal, regardless of what the original
        fields were -- and falling back to it would warn on *every* cache hit rather
        than only a genuine mismatch. Only ``attrs["standard_name"]`` (which the
        regrid step preserves, ``keep_attrs=True``) is trustworthy there; if it is
        missing on either side, there is nothing left to check and this stays silent
        rather than manufacture a comparison against a name that was never real.
        """
        import warnings

        from ocean_metrics import _stacklevel
        from ocean_metrics.vocabulary import same_quantity

        spec = self.variable
        if not is_pair_spec(spec) or spec.get("standard_name"):
            return
        test_name = test_da.attrs.get("standard_name")
        reference_name = reference_da.attrs.get("standard_name")
        if trust_name_fallback:
            test_name = test_name or test_da.name
            reference_name = reference_name or reference_da.name
        if (
            test_name
            and reference_name
            and not same_quantity(test_name, reference_name)
        ):
            warnings.warn(
                f"this comparison's test side resolves to {test_name!r} but its "
                f"reference side resolves to {reference_name!r} -- a pair-spec with "
                "no explicit 'standard_name' assumes the two recipes describe the "
                "same quantity, and here they may not. The metrics will not say so "
                "on their own; pass standard_name= on the pair-spec if this is "
                "intentional, or check the two method/variable choices if it is not.",
                stacklevel=_stacklevel.find(),
            )

    def _warn_on_definition_mismatch(self, test_sn, reference_sn) -> None:
        """Warn once when a broad request lands on two different specific definitions.

        The plain-request counterpart of :meth:`_warn_on_pair_spec_mismatch`. A
        pair-spec is the caller *writing down* two recipes, so a mismatch there is
        checked against what the two sides resolved to; a plain ``variable="mld"``
        writes down nothing, yet is exactly what reaches two different mixed layer
        depths -- it is a *broad* name, satisfied by a source carrying any one of its
        definitions (:func:`ocean_metrics.vocabulary.covers`), so ROMS' KPP ``hbls`` (the
        mixing scheme's own boundary layer, or the generic name on a catalog that
        predates the definition-specific ones) on the test side can be paired with a
        Holte & Talley sigma_theta climatology on the reference side. Both are "mixed
        layer depth", both have metres for units, and the metrics would score one
        against the other without a word: the definitions differ by more than any
        tolerance would (they put the base of the layer by a different criterion
        entirely), so a bias or a correlation here partly measures the definitions
        rather than the model. Under the standing "warn, don't annotate" rule this is
        where that gets said, once, before anything downstream treats the pair as
        settled.

        ``test_sn``/``reference_sn`` are the two lanes' resolved standard_names -- from
        :func:`_lane_standard_name` on a freshly prepared pair, from
        :func:`_aligned_standard_name` on one read back from the cache (where
        :meth:`align` stored them, since a ROMS lane carries no ``standard_name``
        attribute and the cached arrays are literally named ``"test"``/``"reference"``).
        Either may be missing (an older cache entry, a lane that names nothing), and
        then there is nothing to check and this stays silent.

        Applies only when ``self.variable`` is a plain string with specific
        definitions under it (:func:`ocean_metrics.vocabulary.narrower_names`): a
        pair-spec is :meth:`_warn_on_pair_spec_mismatch`'s, a combination has no single
        name to have definitions of, and a request that already names *one* definition
        (``"mld_by_sigma_theta"``) either got it on both sides or did not pair at all
        (:func:`compare` filters on :func:`~ocean_metrics.vocabulary.covers`). Silent too
        when both lanes carry the same definition, and when either names something
        outside the request's family altogether -- a raw product name unknown to the
        vocabulary is not evidence of a mismatch, only of a name this cannot judge.
        """
        import warnings

        from ocean_metrics import _stacklevel
        from ocean_metrics.vars import short_name
        from ocean_metrics.vocabulary import narrower_names, nickname, resolve_name

        variable = self.variable
        if not isinstance(variable, str):
            return
        specifics = narrower_names(variable)
        if not specifics or not test_sn or not reference_sn:
            return
        generic = resolve_name(variable)
        test, reference = resolve_name(test_sn), resolve_name(reference_sn)
        family = {n.lower() for n in (generic, *specifics)}
        if (
            test.lower() not in family
            or reference.lower() not in family
            or test.lower() == reference.lower()
        ):
            return

        def describe(name: str) -> str:
            # The generic name is the one that states no definition -- worth saying
            # in so many words, since "the same name as the request" would otherwise
            # read as the *unremarkable* side of the pair when it is the vaguer one.
            if name.lower() == generic.lower():
                return f"the generic {name!r} (no definition stated)"
            return f"{short_name(name)!r} ({name})"

        # Asking for one definition is the fix, and only a *specific* name can be
        # asked for -- naming the generic one back would change nothing.
        asks = " or ".join(
            f"variables=[{(nickname(n) or n)!r}]"
            for n in (test, reference)
            if n.lower() != generic.lower()
        )
        warnings.warn(
            f"this comparison asked for {(nickname(generic) or generic)!r} without "
            "saying which definition, and its two sides carry different ones: the "
            f"test side is {describe(test)} and the reference side is "
            f"{describe(reference)}. Different definitions are different quantities "
            "(and a side that states none may be any of them), but the metrics will "
            "not distinguish them, so a bias or a correlation here partly measures "
            "the definitions rather than the model. Ask for one definition "
            f"explicitly ({asks}) so only sources carrying it are paired, or, if "
            "comparing the two definitions is the point, pass a {'test': ..., "
            "'reference': ..., 'standard_name': ...} pair-spec to say so.",
            stacklevel=_stacklevel.find(),
        )

    def _within_declared_extent(
        self, point: tuple[float, float], cell_km: float
    ) -> bool:
        """Whether ``point`` (lon, lat) lies in the reference's declared extent.

        The extent is the reference's own ``geospatial_*`` catalog box, padded by one
        model cell (``cell_km``) so a position just past its edge -- below what the
        test grid can resolve anyway -- still counts as inside. ``False`` when the
        entry declares no box (or several sources make "the" box ambiguous), so the
        caller falls back to treating the disagreement as a stale position.
        """
        sources = self._reference_sources()
        if len(sources) != 1:
            return False
        box = _domain_of(sources[0])
        if box is None:
            return False
        lon_min, lat_min, lon_max, lat_max = box
        lon, lat = point
        pad_lat = cell_km / 111.0
        # Degrees of longitude shrink with latitude; floored so a box near a pole does
        # not pad to the whole circle.
        pad_lon = cell_km / (111.0 * max(np.cos(np.radians(lat)), 0.05))
        if not (lat_min - pad_lat <= lat <= lat_max + pad_lat):
            return False
        # Modulo 360 so a catalog box declared in -180..180 and a position in 0..360
        # (or a box straddling the antimeridian) still compare on one circle.
        span = (lon_max - lon_min) + 2.0 * pad_lon
        return span >= 360.0 or (lon - (lon_min - pad_lon)) % 360.0 <= span

    def _verify_point_window(
        self,
        t,
        r,
        test_bbox: tuple[float, float, float, float] | None,
        *,
        use_cache: bool,
        refresh: bool,
        drop_keys: tuple[str, ...],
        keep: tuple[str, ...],
        derived_window: tuple[Any, Any] | None,
        time_targets: Any = None,
        time_targets_method: str = "nearest",
        point_window_cells: int | None = None,
    ):
        """Re-read the test lane if it was windowed around the wrong point.

        A degenerate ``test_bbox`` windows the test lane to a small neighbourhood
        of *one* position (:func:`ocean_metrics.align.subset_to_bbox`'s point crop),
        built from either a routed ``select`` or the reference's own catalog
        metadata -- neither of which is guaranteed to be exactly where the
        reference is actually sampled from: a stale catalog position can be
        wrong outright, and a coarse reference grid snaps a routed point to its
        own nearest cell, which can sit more than a window's width away on a much
        finer test grid. :func:`ocean_metrics.align._align_at_point` samples the
        test lane at ``align.point_of(r)`` -- the reference's *actual* resolved
        position -- regardless, so a window centred anywhere else would silently
        confine that sample to the wrong neighbourhood.

        This is the replacement for what used to be a blunt safety net: before
        the point crop existed, a stale/mismatched position simply raised
        ``"no overlap"`` and :meth:`align` fell back to reading the whole test
        lane, at which point ``sample_at`` always found the reference's real
        position because nothing had been cropped away. A window crop trades
        that guarantee for a much smaller read, so this restores it deliberately:
        checked once against the point that will actually be sampled, and only
        re-read (once) if the window missed it.

        ``point_window_cells`` is the *actual* cells used for the window just
        read (:meth:`align`'s own ``test_cells``, ``None`` for the ordinary
        :data:`~ocean_metrics.align.POINT_WINDOW_CELLS`) -- the tolerance below has
        to shrink alongside a caller-shrunk window (see
        :data:`~ocean_metrics.align.NEAREST_POINT_WINDOW_CELLS`), or a mismatch a
        smaller window can no longer actually cover would go undetected.
        """
        from ocean_metrics.align import (
            POINT_WINDOW_CELLS,
            _cell_km,
            _haversine_km,
            _is_point_bbox,
            _lat_name,
            _lon_name,
            point_of,
        )

        if test_bbox is None or not _is_point_bbox(test_bbox):
            return t
        target = point_of(r)
        if target is None or t is None:
            return t
        cell = _cell_km(t, _lon_name(t), _lat_name(t))
        if cell <= 0:
            return t
        dist = _haversine_km(target[0], target[1], test_bbox[0], test_bbox[1])
        # The window is centred on the model cell nearest the *catalog* position;
        # the cell nearest the *actual* position (`target`) is within
        # dist/cell + 0.5 cells of that centre, so it is guaranteed inside a
        # radius-`cells` window whenever dist <= (cells - 0.5)*cell. The ordinary
        # (unshrunk) window keeps its pre-existing, more conservative margin
        # unchanged -- `POINT_WINDOW_CELLS - 2`, an extra ~1.5-cell hedge past the
        # tight bound above, kept for every caller that does not pass
        # point_window_cells -- byte-identical to before this feature. A caller-
        # shrunk window (point_window_cells=, from a nearest-only sample; see
        # NEAREST_POINT_WINDOW_CELLS) has no room for that same fixed hedge (it
        # would go negative), so it gets the tight bound itself instead -- still
        # provably safe, and correctly *more* eager to re-read than the
        # unshrunk window's own margin, matching how much less slack a smaller
        # window actually has.
        if point_window_cells is None:
            slack = (POINT_WINDOW_CELLS - 2) * cell
        else:
            slack = max(point_window_cells - 0.5, 0.5) * cell
        if dist <= slack:
            return t
        import warnings

        from ocean_metrics import _stacklevel

        if self._point_route() is not None:
            warnings.warn(
                f"{self.reference_name!r}'s actual position is {dist:.1f} km from "
                f"the requested point {(test_bbox[0], test_bbox[1])} -- the "
                "reference grid is coarser than the window, and snapped to a "
                "different cell. Re-reading the test lane around the reference's "
                "actual position.",
                stacklevel=_stacklevel.find(),
            )
        elif not self._within_declared_extent(target, cell):
            # A repeat-visit station logs a slightly different GPS fix per visit, so
            # its data's median can sit a few hundred metres from the centre of the
            # box the catalog declares for exactly that wobble -- inside that box the
            # catalog is right, and "may be stale" would be a false alarm. The re-read
            # below still happens either way: the window was centred on the box's
            # centre, not on where the data actually is.
            warnings.warn(
                f"{self.reference_name!r}'s catalog position is {dist:.1f} km "
                "from its data's actual position -- the catalog metadata may be "
                "stale. Re-reading the test lane around the actual position.",
                stacklevel=_stacklevel.find(),
            )
        new_t, _ = self._prepare_lane(
            self.test_name,
            use_cache,
            refresh,
            role="test",
            bbox=(target[0], target[1], target[0], target[1]),
            point_window_cells=point_window_cells,
            time_window=derived_window,
            time_targets=time_targets,
            time_targets_method=time_targets_method,
            drop_keys=drop_keys,
            keep=keep,
        )
        return t if new_t is None else new_t

    # -- pipeline ---------------------------------------------------------------
    def align(self, *, refresh: bool = False):
        """Read both sources, reduce them, and regrid onto the coarser lane's grid.

        The result is always computed, never lazy — see the ``.load()`` note below —
        so repeat consumers (metrics, a redrawn figure) read values rather than
        re-running the pipeline that produced them.

        The result is cached to disk (see :mod:`ocean_metrics.cache`) and reused on a
        later call with the same sources, variable, selection and method — including
        from a fresh process, which is the case that matters, since an in-process
        repeat is already served by :attr:`aligned`'s own memo. Pass
        ``refresh=True`` to recompute and overwrite a stale entry, or construct the
        comparison with ``cache=False`` to bypass disk entirely.

        Two checks on what the lanes turned out to be run on the way, each warning at
        most once per call and on a cached result as well as a fresh one (the lanes'
        resolved standard_names are stored on the aligned pair for exactly that): a
        pair-spec whose two sides resolve to different quantities
        (:meth:`_warn_on_pair_spec_mismatch`), and a plain broad request such as
        ``"mld"`` that landed on two different definitions of it
        (:meth:`_warn_on_definition_mismatch`).

        A comparison against a cast or a mooring is answered from one saved *basic*
        comparison where it can be (:meth:`_derivation_plan`): a time slice, depth
        levels or bands, a monthly mean, detiding or the surface are arithmetic on the
        model-data pairs, so the model is read once for all of them. The result's
        ``derived_from`` attribute says ``"pairs"`` or ``"lanes"`` and
        ``derived_reason`` why; one line names the saved layer that answered
        (:func:`ocean_metrics.cache.verbose` silences it).
        """
        self._resolve_default_depth()
        self._check_depth_request()
        self._cache_note = None
        self._lane_hit = False
        aligned = self._align_pipeline(refresh=refresh)
        self._report_cache_use()
        return aligned

    def _align_pipeline(self, *, refresh: bool = False):
        """Run :meth:`align`: a cache hit, a derivation from pairs, or the lanes."""
        from ocean_metrics import align as _align
        from ocean_metrics import cache as _cache

        use_cache = self._use_cache()
        if use_cache and not refresh:
            hit = _cache.load(self._cache_key)
            if hit is not None and _is_stale_pathless_section(hit):
                import warnings

                from ocean_metrics import _stacklevel

                warnings.warn(
                    "ignoring a cached section comparison with no path_lon/"
                    "path_lat -- a stale entry from before sections kept the "
                    "requested path; recomputing and overwriting it.",
                    stacklevel=_stacklevel.find(),
                )
                hit = None
            if hit is not None:
                self._aligned = hit
                # actual_depth rides along in attrs precisely so a cached result
                # restores the same state a freshly computed one would have -- the
                # pair-spec mismatch check is the same restoration, off the cached
                # fields' own attrs rather than the (always "test"/"reference",
                # unusable here) array names.
                self._actual_depth = hit.attrs.get("actual_depth")
                # A depth answered from saved pairs by snapping or interpolating says
                # so on every call, not just the one that derived it.
                self._warn_on_pairs_depth(hit)
                self._warn_on_pair_spec_mismatch(
                    hit["test"], hit["reference"], trust_name_fallback=False
                )
                # The definition check restores the same way, off the resolved names
                # the fresh path below recorded on the pair's own attrs (a ROMS lane
                # has no standard_name attribute, and the cached arrays are literally
                # named "test"/"reference", so without them a hit would have nothing
                # to check). An entry written before those attrs existed falls back
                # to the arrays' own standard_name attribute, and is usually silent.
                self._warn_on_definition_mismatch(
                    _aligned_standard_name(hit, "test"),
                    _aligned_standard_name(hit, "reference"),
                )
                # The cache holds the *raw* pair (see the save below and _cache_key's
                # note): a demeaning request derives its own view here, off the shared
                # entry, without recomputing the regrid. A no-op when nothing is
                # demeaned, so a plain comparison hitting the cache is unaffected.
                self._cache_note = _cache.USED_ALIGNED
                self._subtract_scalar_means()
                return self._aligned

        # A variant of a cast or mooring comparison is arithmetic on the saved basic
        # comparison's pairs and never reads the model (see _derivation_plan). Before
        # the vertical-score guard below on purpose: a depth band averaged over Z
        # against a single cast would be refused there, and is exactly what the saved
        # pairs answer.
        plan = self._derivation_plan()
        if plan.basic is not None:
            return self._align_from_pairs(plan, use_cache, refresh)
        # Past this point only the lanes can answer, and they only average a band: say
        # so before anything is read (_prepare refuses it too, for a bare Field).
        for role in ("test", "reference"):
            lane_select = select_for(self.select, role)
            _require_averaged_bands(
                next((lane_select[k] for k in _VERTICAL_KEYS if k in lane_select), None)
            )

        # A vertical score (over="Z"/"vertical") needs a depth axis left standing to
        # score down; a select that collapses depth to one level -- a scalar, or the
        # bare surface default -- leaves match_axis nothing to match and fails deep
        # inside align() with an opaque "no 'Z' axis to score over". Say so here
        # instead, before either lane is read. om.compare() fills a profile
        # reference's own levels in for you when you name none (see
        # _profile_depth_plan); a Comparison built directly, or a vertical score
        # against a non-profile reference, still needs an explicit depth list.
        from ocean_metrics.operators import _CF_AXES

        if _CF_AXES.get(self.over) == "vertical" and _collapses_vertical(
            select_for(self.select, "reference"),
            aggregate_for(self.aggregate, "reference"),
        ):
            raise ValueError(
                "over= scores down the depth axis, but this comparison's select "
                "collapses depth to a single level (or defaults to the surface), so "
                "there is no vertical axis left to score against. Pass a depth "
                '*list* to keep the column standing -- select={"depth": [5, 25, 50, '
                "75, 100]}, or depths=[...] through om.compare(). Against a profile "
                "reference, or a timeSeriesProfile one whose time this call narrows "
                "to one instant or folds into a climatology (groupby/resample), "
                "om.compare() fills in the reference's own levels automatically "
                "when you name none."
            )

        if self._section_casts is None:
            # A reference that never carried this variable is worth discovering now,
            # before the test lane below -- which for a model run can mean a vertical
            # transform over the whole thing -- rather than after it. The check below
            # needs none of the test-derived bbox/window the real reference prepare
            # wants (see _reference_narrowing further down): just a read and a resolve.
            # Raises the same KeyError the full prepare would hit at the bottom of this
            # method, so skip_missing sees an identical message either way, only sooner.
            ref_variable = variable_for(self.variable, "reference")
            if not _variable_available(
                self.reference_name,
                ref_variable,
                select=select_for(self.select, "reference"),
                qc=qc_for(self.qc, "reference"),
                refresh=refresh,
            ):
                raise KeyError(
                    f"{ref_variable!r} not available in {self.reference_name!r}"
                )

            # The test lane goes first when an axis is being kept, so the
            # reference can be cropped to its extent *before* being read (see
            # prepare_source's bbox=). align() crops it anyway, but only once
            # both lanes are in memory, and a product that kept a year of daily
            # maps is the wrong thing to hold whole. Exact, not an
            # approximation: the bbox and the pad are the ones align() would
            # have used.
            #
            # A select shared by both lanes that narrows to one position is
            # routed differently: the point names where to *sample* the test,
            # not a second place to also narrow it to on its own -- narrowing
            # both independently would compare two different grids' nearest
            # cells to each other, which is the "km apart" mismatch align()'s
            # two-point branch exists to warn about, not the co-located sample
            # this is meant to be. So the point is dropped from the test lane's
            # own select and used as a small bbox instead, leaving the test
            # gridded for align() to sample properly, at the reference's own
            # (possibly curvilinear-snapped) position.
            #
            # A reference the caller didn't hand-route this way can still
            # narrow the test lane, from its own catalog metadata rather than
            # from select= -- a mooring's (or profile's, or trajectory's)
            # position and declared time coverage are already sitting in its
            # catalog entry, read-free, and reading a whole model run to
            # compare it against a few months at one point is the same waste
            # the routed case exists to avoid (see :meth:`_reference_narrowing`).
            # An explicit routed point wins spatially when both are in play --
            # it names the position the caller actually wants sampled, which
            # the reference's own catalog entry cannot second-guess -- but the
            # derived time window still applies either way, since where and
            # when are independent questions and a routed select says nothing
            # about the latter.
            self._warn_if_no_overlap()
            route = self._point_route()
            drop_keys = route[:2] if route is not None else ()
            derived_bbox, derived_window = self._reference_narrowing()
            test_bbox = (
                (route[2], route[3], route[2], route[3])
                if route is not None
                else derived_bbox
            )
            # A degenerate test_bbox (above) only ever comes from a fixed-position
            # reference (a mooring, profile, or timeSeriesProfile station) -- exactly
            # the shape _align_at_point samples the test lane against, at one nearest
            # cell (the package default, "conservative_normed", resolves to nearest at
            # a point; see that function's own translation, mirrored here) unless the
            # caller explicitly asked for an interpolating method. The ordinary 5-cell
            # point window is sized to also cover an interpolating stencil, so a
            # nearest sample -- which keeps exactly one cell -- gets a much tighter one
            # instead: the heavy work between here and that final sample (a climatology
            # reduction, a vertical transform) then runs over ~9 columns rather than
            # ~121, byte-identical once sampled (see prepare_source's own note on the
            # transform commuting with a horizontal crop).
            #
            # Restricted to a reference whose *catalog* featureType is `profile`/
            # `timeSeriesProfile` (:data:`PROFILE_FEATURE_TYPES`), not every point
            # comparison: below, `bbox = bbox_of(t)` crops the *reference* lane to
            # this same (now possibly shrunk) test window, and for a profile/
            # timeSeriesProfile station -- always read as a single scalar lon/lat
            # coordinate, never a dimension (see tabular.to_dataset) -- that crop is
            # a provable no-op (ocean_metrics.align.subset_to_bbox returns its input
            # unchanged when neither axis is a dimension to slice along), so shrinking
            # the window changes nothing about what the reference read keeps. A
            # *routed* point select (two independent grids sharing one requested
            # lon/lat, POINT_SELECT-style) or a mooring/timeSeries reference can be a
            # genuine, if coarse, grid instead -- there `bbox_of(t)` cropping the
            # reference is doing real work (matching a coarser product's own nearest
            # cell, which can sit outside a too-tight window; see
            # test_a_routed_point_against_a_much_coarser_reference_is_still_verified),
            # so those keep the ordinary, wider window. Left None (the module
            # default) for anything interpolating, unrouted, region-shaped, or not
            # this catalog-declared shape.
            from ocean_metrics.align import NEAREST, NEAREST_POINT_WINDOW_CELLS

            sample_method = (
                NEAREST if self.method.startswith("conservative") else self.method
            )
            test_cells = (
                NEAREST_POINT_WINDOW_CELLS
                if sample_method == NEAREST
                and _feature_type(self.reference_name) in PROFILE_FEATURE_TYPES
                else None
            )
            # A further, discrete narrowing past derived_window's contiguous span --
            # see _reference_time_targets and prepare_source's time_targets= docstring.
            # None for anything but a repeat-visit/fixed-position reference whose time
            # axis this comparison keeps, so every other lane reads exactly the
            # contiguous window it always has. Already clamped to the test source's
            # own declared record when the aggregate collapses time -- see
            # _reference_time_targets_uncached's own paragraph on that -- so nothing
            # further to do with it here.
            time_targets = self._reference_time_targets()
            # How that discrete crop is applied: nearest-step (the default) or a
            # linear interpolation onto the targets, for a low-frequency model
            # whose nearest step could sit meaningfully far from a cast -- see
            # prepare_source's time_targets_method= docstring. Only the *test*
            # lane ever receives time_targets at all (see the _prepare_lane calls
            # below), so the reference -- which *is* the casts -- is never
            # interpolated either way.
            tt_method = (
                "interp" if self.time_method in ("interp", "linear") else "nearest"
            )
            # A vertical section is the same "route around the ordinary select"
            # idea as a point, one level down: the reference is not narrowed
            # independently, it is sampled at wherever the *test* lane's own
            # transect actually snapped to (see _resolved_path).
            # SECTION_VERTICAL_DIMS is passed as require_reduced's keep= for
            # both lanes so the vertical axis a section draws survives the
            # "single map" check that would otherwise refuse it.
            troute = self._transect_route()
            from ocean_metrics.align import SECTION_VERTICAL_DIMS

            # A slab is a section whose path is a band rather than a line, so it
            # keeps the vertical axis standing just as a transect does. Unlike a
            # transect the reference is not sampled at the test lane's points: both
            # lanes are reduced the same way from the same select, each to a
            # (vertical, along) lane over the same band, and _align_along_path
            # bins the finer onto the coarser -- so `troute` stays None and no
            # path-derived bbox is built (a slab's collapsed axis is a constant,
            # which as a bbox would crop the reference to a zero-width strip).
            slab = self._slab_route()
            keep = SECTION_VERTICAL_DIMS if troute is not None or slab else ()
            # The crop the test lane was actually read with: the retry below drops
            # it, and _test_extent_before_aggregation must mirror whichever ran.
            test_bbox_used = test_bbox
            try:
                t, _ = self._prepare_lane(
                    self.test_name,
                    use_cache,
                    refresh,
                    role="test",
                    bbox=test_bbox,
                    point_window_cells=test_cells,
                    time_window=derived_window,
                    time_targets=time_targets,
                    time_targets_method=tt_method,
                    drop_keys=drop_keys,
                    keep=keep,
                )
            except ValueError as err:
                # A coarse test grid or a stale catalog *region* can still miss the test
                # grid entirely. Retrying without the bbox reads the whole lane instead
                # of failing the comparison outright.
                #
                # A *degenerate* (point) test_bbox no longer reaches this branch at all
                # -- ocean_metrics.align.subset_to_bbox's point crop never raises "no
                # overlap" (see its :func:`~ocean_metrics.align._point_window`); a stale
                # or far-off point still gets a small window, verified against the
                # reference's actual position below. So by the time this fires,
                # test_bbox named a real *region* (a trajectory's declared extent, most
                # often) that missed the test grid.
                if test_bbox is None or "no overlap" not in str(err):
                    raise
                import warnings

                from ocean_metrics import _stacklevel

                warnings.warn(
                    f"the region derived from {self.reference_name!r}'s catalog "
                    f"metadata does not overlap {self.test_name!r}'s grid -- likely a "
                    "stale or approximate catalog extent. Reading the whole test lane "
                    "instead of the derived crop.",
                    stacklevel=_stacklevel.find(),
                )
                test_bbox_used = None
                t, _ = self._prepare_lane(
                    self.test_name,
                    use_cache,
                    refresh,
                    role="test",
                    time_window=derived_window,
                    time_targets=time_targets,
                    time_targets_method=tt_method,
                    drop_keys=drop_keys,
                    keep=keep,
                )
            bbox = None
            window = None
            ref_extra = None
            if self.over is not None and t is not None:
                from ocean_metrics.align import bbox_of, time_span_of

                bbox = bbox_of(t)
                if _reduces_horizontal(aggregate_for(self.aggregate, "test")):
                    # The test lane's aggregate has already collapsed its horizontal
                    # axis (a domain or band mean), so bbox_of(t) is the centroid
                    # -- and a reference cropped to that is averaged over a few
                    # cells at the middle of the region, not the region. Crop to
                    # where the test's data came from instead: its extent after
                    # its select, before its aggregate. None (unknown) reads the
                    # reference whole, which is slower but never wrong.
                    bbox = self._test_extent_before_aggregation(test_bbox_used)
                # ...and the same crop along time. Cropping the region but not
                # the window still reads the whole record: MUR over a regional
                # model's footprint is a workable map per step and 2.2 TB
                # across its 8838 daily ones.
                window = time_span_of(t)
                if window is None and _collapses_time(
                    aggregate_for(self.aggregate, "test")
                ):
                    # A time aggregate already reduced the test lane's own time axis
                    # away before bbox_of/time_span_of ever saw it -- the profile-
                    # family case this exists for -- so there is no axis left here to
                    # read a window off, and the reference below would otherwise be
                    # read (and averaged/spread) over its *whole* record rather than
                    # cropped to what the test actually covers. Falls back to the test
                    # *source*'s own catalog-declared record instead (read-free, the
                    # same mechanism the time_targets narrowing just above already
                    # uses). None, the same as derived_window can already be, when
                    # the test source declares no coverage -- fails open, leaving
                    # this comparison exactly as it behaved before this fallback
                    # existed.
                    window = _time_coverage_of(self.test_name)
            elif troute is not None and t is not None:
                ref_extra, bbox = self._resolved_path(t, troute)
            try:
                r, r_depth = self._prepare_lane(
                    self.reference_name,
                    use_cache,
                    refresh,
                    role="reference",
                    bbox=bbox,
                    time_window=window,
                    extra_select=ref_extra,
                    keep=keep,
                )
            except ValueError as err:
                # The same hazard the test-lane retry above guards against, on the other
                # lane: a coarse reference's nearest cells to the path can sit outside
                # the pad subset_to_bbox added around the path's own tight extent (a
                # single-point path is the degenerate case, and does not raise here --
                # see the test-lane retry's comment above).
                if ref_extra is None or bbox is None or "no overlap" not in str(err):
                    raise
                import warnings

                from ocean_metrics import _stacklevel

                warnings.warn(
                    f"the path's own extent does not overlap {self.reference_name!r}'s "
                    "grid -- reading the whole reference lane instead of the derived "
                    "crop.",
                    stacklevel=_stacklevel.find(),
                )
                r, r_depth = self._prepare_lane(
                    self.reference_name,
                    use_cache,
                    refresh,
                    role="reference",
                    time_window=window,
                    extra_select=ref_extra,
                    keep=keep,
                )
            if r is None or t is None:
                missing_role = "reference" if r is None else "test"
                missing = self.reference_name if r is None else self.test_name
                raise KeyError(
                    f"{variable_for(self.variable, missing_role)!r} not available in "
                    f"{missing!r}"
                )
        else:
            # select={"transect": {"from": "reference"}}: the reference IS the
            # path -- an ordered collection of discrete casts (self._section_casts,
            # from compare()'s own reference=[...] fan-out), each compared on its
            # own as a profile (the model at that cast's own time and position) and
            # the pairs stacked along a new `along` dimension in list order.
            # See _prepare_section_from_casts. None of the point/mooring-narrowing
            # machinery above applies -- there is no single catalog position or
            # extent to read it from -- so this lane skips straight to keep=
            # SECTION_VERTICAL_DIMS and a degenerate test_bbox=None, which every
            # downstream use of test_bbox/drop_keys/derived_window/time_targets/
            # tt_method/test_cells already treats as "nothing to narrow" (see
            # _verify_point_window's own early return on a non-point test_bbox).
            from ocean_metrics.align import SECTION_VERTICAL_DIMS

            keep = SECTION_VERTICAL_DIMS
            test_bbox = None
            drop_keys = ()
            derived_window = None
            time_targets = None
            tt_method = "nearest"
            test_cells = None
            t, r, r_depth = self._prepare_section_from_casts(use_cache, refresh)
        t = self._verify_point_window(
            t,
            r,
            test_bbox,
            use_cache=use_cache,
            refresh=refresh,
            drop_keys=drop_keys,
            keep=keep,
            derived_window=derived_window,
            time_targets=time_targets,
            time_targets_method=tt_method,
            point_window_cells=test_cells,
        )
        if (
            t is not None
            and time_targets is not None
            and self._interpolates_onto_profile()
        ):
            # subset_to_time_targets drops a target the lane's own span does not
            # bracket (with a warning) and, when that is every one of them, hands the
            # lane back untouched -- which the nearest-step match below would then
            # quietly snap to, however far. Interpolation was asked for and cannot
            # happen: refuse the pair instead of answering a different question.
            from ocean_metrics.operators import resolve_dim

            _tdim = resolve_dim(t, "T")
            if _tdim is not None and _tdim in t.dims:
                stamps = np.asarray(t[_tdim].values).astype("datetime64[ns]")
                wanted = np.asarray(time_targets).astype("datetime64[ns]")
                if stamps.shape != wanted.shape or not (stamps == wanted).all():
                    raise self._outside_the_record(stamps.min(), stamps.max())
        self._warn_on_pair_spec_mismatch(t, r)
        # Each lane's resolved name, computed once: the plain-request definition check
        # reads them here, and they are stored on the aligned pair below so a later
        # cache hit can run the same check (see _aligned_standard_name).
        test_standard_name = _lane_standard_name(t)
        reference_standard_name = _lane_standard_name(r)
        self._warn_on_definition_mismatch(test_standard_name, reference_standard_name)
        self._actual_depth = r_depth
        # .load() so a computed result is a computed result: a cache hit hands back
        # eager arrays (open_zarr(...).load()), and a miss must leave the comparison
        # in the same state or the session that *fills* the cache is the slowest one
        # -- every plot re-reading the sources through a graph that was already
        # evaluated once to write the entry.
        #
        # "interp"/"linear" is this comparison's own knob for how the *discrete
        # cast-time prune* above is applied (tt_method) -- align.match_axis's
        # own method= switch (mean/nearest/exact/auto, for a *kept* time axis)
        # knows nothing of it and would raise "unknown time_method" if it
        # leaked through unmapped. Translated to "auto" here so match_axis's
        # validator is untouched either way: for our own over="Z" fold path it
        # dispatches to _match_vertical before method is even read, and for an
        # over="time" comparison it falls back to the ordinary auto-resolution
        # instead of erroring on a method it was never meant to receive.
        match_time_method = (
            "auto" if self.time_method in ("interp", "linear") else self.time_method
        )
        # The vertical twin of the translation above, for a one-level test lane (a
        # profile with a single depth, kept standing by _prepare): a linear match
        # needs two levels to interpolate between and divides by the zero-width span
        # of one, returning NaN everywhere -- though the model's own vertical
        # transform already interpolated onto exactly that depth. Pairing the lone
        # level with the reference's is all that is left to do, which is what a
        # nearest match does (within a metre; the lanes arrive on the same depth).
        match_depth_method = self.depth_method
        if match_depth_method in ("interp", "linear"):
            from ocean_metrics.operators import resolve_dim

            _zdim = resolve_dim(t, "Z")
            if _zdim is not None and _zdim in t.dims and t.sizes[_zdim] == 1:
                match_depth_method = "nearest"
        self._aligned = _align.align(
            t,
            r,
            method=self.method,
            test_name="test",
            reference_name="reference",
            over=self.over,
            time_method=match_time_method,
            depth_method=match_depth_method,
            tolerance=self.tolerance,
            bin_anchor=self.bin_anchor,
            min_coverage=self.min_coverage,
            metadata=self._reference_metadata(),
            test_metadata=self._test_metadata(),
            # literal_depths= means the reference was deliberately left NaN past
            # its own observed range (see _prepare's literal_depths= paragraph) so
            # a caller who explicitly named a depth past the data can see the
            # model's own value there -- align()'s ordinary "restrict the model to
            # the reference's finite cells" default would defeat exactly that.
            mask_to_reference=not self.literal_depths,
        ).load()
        if r_depth is not None:
            self._aligned.attrs["actual_depth"] = r_depth
        self._aligned.attrs["derived_from"] = "lanes"
        self._aligned.attrs["derived_reason"] = self._derivation_plan().reason
        # The lanes' resolved names ride along in the attrs for the same reason
        # actual_depth does -- so a cached result restores the state a freshly
        # computed one has. Nothing else keeps them: a ROMS lane carries no
        # standard_name attribute at all (roms.standardize renames from the catalog's
        # map and stamps nothing), and align() names its output arrays literally
        # "test"/"reference", so once this pair is written to disk the only record of
        # which definition each side was is what is stored here. Only real names are
        # stored: a lane that named nothing leaves no attr rather than an empty one.
        if test_standard_name:
            self._aligned.attrs["test_standard_name"] = test_standard_name
        if reference_standard_name:
            self._aligned.attrs["reference_standard_name"] = reference_standard_name
        # Cache the *raw* pair, then demean the in-memory copy -- so this entry is
        # the one a raw run of the same comparison would also write and read, and the
        # two share it (see _cache_key). Demeaning is cheap enough to redo per load
        # that caching it separately would only fragment the cache for no saving.
        if use_cache:
            _cache.save(self._cache_key, self._aligned)
        self._subtract_scalar_means()
        return self._aligned

    def _prepare_section_from_casts(self, use_cache: bool, refresh: bool):
        """Build ``(test, reference, actual_depth)`` for a section stacked from casts.

        The inverse of the ordinary transect route (:meth:`_resolved_path`, where
        the *test* lane already carries a path and the reference is sampled at
        wherever it snapped to): here the reference IS the path, and every cast of
        :attr:`_section_casts` is compared on its own, in order, as the profile it
        is. Each gets a child :class:`Comparison` built as :func:`compare` builds
        one for that cast alone -- the section's own select less its ``"transect"``
        entry (the ``{"from": "reference"}`` sentinel, meaningless to one profile),
        so ``select={"depth": [...]}`` reindexes the cast onto the section's fixed
        levels as it does for a single profile -- and aligned like any other pair.
        The model is thus read at *each cast's own time and position*, never at all
        of them at once, and a time aggregate averages it over that cast's own
        times alone. A cast the model has no valid data for (``NoValidData``: a
        masked cell, a record that misses it) is left out with one warning, and
        fewer than two left is an error.

        With :attr:`_section_own_levels` the section's depth list is instead, per
        variable, the levels each cast sampled that variable at, merged: each child is
        built as :func:`compare` builds a cast alone (``depth`` = those levels, not
        named by the caller) and its two lanes are then put on the union, NaN in both
        where the cast has no sample of the variable -- a cast is never snapped onto a
        level it did not measure. A cast with no sample of the variable at all is left
        out, like one the model has no valid data for.

        The children's aligned columns are then stacked along a new
        :data:`~ocean_metrics.align.ALONG_DIM` dimension, in the caller's own list
        order, both lanes carrying the casts' own positions, the same
        cumulative-distance coordinate :func:`ocean_metrics.transect.
        _attach_along_coord` gives any section, and the casts' times as
        ``cast_time`` -- so :func:`ocean_metrics.align.path_of` recognizes the result
        and :meth:`align` hands it to the ordinary ``_align_along_path``/
        ``section_row`` machinery, which pairs the lanes column for column. Two
        casts taken at one place stay two columns.
        """
        import warnings

        import xarray as xr

        from ocean_metrics import _stacklevel
        from ocean_metrics.align import (
            ALONG_DIM,
            NoValidData,
            _lat_name,
            _lon_name,
            _observational_vertical_to_z,
        )
        from ocean_metrics.cf import find_coord
        from ocean_metrics.operators import resolve_dim
        from ocean_metrics.transect import _attach_along_coord

        # The transect's own method= (how the model is sampled at a cast's place)
        # outranks compare()'s, which a station reads as nearest anyway.
        spec = self.select.get("transect") or {}
        method = self._transect_route()["method"] if "method" in spec else self.method
        own = self._section_own_levels
        union = np.asarray(self.select["depth"], float) if own else None
        # each cast's levels for this variable (own only), keyed by cast and variable
        levels_of: dict[Any, list[float]] = {}
        kept, left_out, r_depth = [], [], None
        for cast in self._section_casts:
            kwargs = dict(self._section_child_kwargs)
            if own:
                # What compare() would give this cast alone: the levels it sampled
                # this variable at, not named by the caller. The child's reference
                # lane drops the levels its variable is NaN at, so these are exactly
                # the levels it keeps (_on_union_levels checks as much).
                levels = _profile_reference_depths(
                    cast,
                    levels_of,
                    variable_for(kwargs["variable"], "reference"),
                    qc=qc_for(kwargs["qc"], "reference"),
                )
                if not levels:
                    short = _short_variable_label(kwargs["variable"])
                    left_out.append(f"{cast!r} (no {short} sample)")
                    continue
                kwargs["select"] = _fanned_select(
                    kwargs["select"], "depth", levels, False
                )
            child = Comparison(
                reference=cast,
                test=self.test_name,
                method=method,
                over=None,
                time_method=self.time_method,
                depth_method=self.depth_method,
                tolerance=self.tolerance,
                bin_anchor=self.bin_anchor,
                min_coverage=self.min_coverage,
                min_pairs=self.min_pairs,
                cache=use_cache,
                subtract_mean=False,
                literal_depths=False if own else self.literal_depths,
                **kwargs,
            )
            try:
                aligned = child.align(refresh=refresh)
            except NoValidData as exc:
                left_out.append(f"{cast!r} ({exc})")
                continue
            except Exception as exc:
                exc.add_note(f"(while comparing cast {cast!r} for a section)")
                raise
            if own:
                # one obs depth does not describe a section of casts
                aligned = _on_union_levels(aligned, levels, union, cast)
            else:
                r_depth = r_depth if kept else child._actual_depth
            kept.append((cast, aligned))
        if len(kept) < 2:
            raise NoValidData(
                "a section needs at least 2 casts with valid data, and "
                f"{len(kept)} of {len(self._section_casts)} have: {'; '.join(left_out)}"
            )
        if left_out:
            warnings.warn(
                f"{len(left_out)} of the {len(self._section_casts)} casts are left out "
                f"of the section, with no valid data: {'; '.join(left_out)}",
                stacklevel=_stacklevel.find(),
            )
            # the casts the section is now built from, which is what casts= labels
            self._section_casts = [cast for cast, _ in kept]

        first = kept[0][1]
        lon_name = _lon_name(first["reference"])
        lat_name = _lat_name(first["reference"])
        lons, lats, times = [], [], []
        for _, aligned in kept:
            ref = aligned["reference"]
            lons.append(float(np.asarray(ref[lon_name]).reshape(-1)[0]))
            lats.append(float(np.asarray(ref[lat_name]).reshape(-1)[0]))
            when = find_coord(ref, "time")  # the cast's instant; none once averaged
            scalar = when is not None and when.ndim == 0
            times.append(when.values if scalar else np.datetime64("NaT", "ns"))
        times = np.array(times, dtype="datetime64[ns]")

        def stack(role: str):
            lane = xr.concat(
                [aligned[role].reset_coords(drop=True) for _, aligned in kept],
                dim=ALONG_DIM,
                coords="minimal",
                compat="override",
                combine_attrs="override",
                join="override",
            ).assign_coords(
                {
                    lon_name: (ALONG_DIM, lons),
                    lat_name: (ALONG_DIM, lats),
                    "cast_time": (ALONG_DIM, times),
                }
            )
            lane = _attach_along_coord(
                lane, lon_name, lat_name, path_method="from_reference"
            )
            # What the child resolved this lane to: a ROMS lane carries its
            # standard_name only as the array's name, which align() replaced.
            lane.name = first.attrs.get(f"{role}_standard_name")
            return lane

        reference, test = stack("reference"), stack("test")
        # The child matched the model onto the cast's own levels, so the test lane
        # wears the cast's vertical name; _align_along_path wants it on z.
        vdim = resolve_dim(reference, "Z")
        if vdim not in (None, "depth"):
            test = test.rename({vdim: "depth"})
        return _observational_vertical_to_z(test), reference, r_depth

    def _subtract_scalar_means(self) -> None:
        """Remove each requested lane's own scalar mean from the just-aligned pair.

        One number per lane — the same weighted mean :meth:`metrics` would report as
        ``mean_test``/``mean_reference`` (the same common finite mask, the same
        weighting) — subtracted from every value of that lane, so an offset (a sea
        level datum, a model's drift) does not show up as skill. ``difference`` is
        then recomputed rather than shifted by hand, so a caller reading it directly
        never has to reason about which lane changed; ``coverage`` and any
        ``*_spread`` variable ride on the lane's value and need no touching of their
        own. Runs after alignment (not per-lane, before it), so a common sample backs
        the removed number on both sides, and *after* the raw pair is cached (see
        :meth:`align`), so this is a cheap derivation off a shared entry rather than a
        second full regrid -- a raw run and a demeaned run of the same comparison read
        the same cached pair. Idempotent per align: called once, on the pair each
        :meth:`align` produces or loads.
        """
        lanes = [role for role, on in self.subtract_mean.items() if on]
        if not lanes:
            return
        import warnings

        from ocean_metrics import metrics as _metrics

        aligned = self._aligned
        # A station/profile/section has one latitude (or none), so cos(lat) is a
        # constant -- mirrors how Comparison.metrics() itself decides weighted=.
        weighted = not (
            self.is_series or self.is_profile or self.is_time_depth or self.is_section
        )
        means = _metrics.evaluate(
            aligned, [f"mean_{role}" for role in lanes], dim=None, weighted=weighted
        )
        for role in lanes:
            mean = float(np.asarray(means[f"mean_{role}"]))
            if not np.isfinite(mean):
                warnings.warn(
                    f"subtract_mean: the {role!r} lane has no finite mean over the "
                    "aligned sample (no overlap survived); nothing was subtracted "
                    "from it.",
                    stacklevel=2,
                )
                continue
            attrs = aligned[role].attrs
            aligned[role] = aligned[role] - mean
            aligned[role].attrs = attrs
            aligned.attrs[f"subtracted_mean_{role}"] = mean
        if "difference" in aligned:
            attrs = aligned["difference"].attrs
            aligned["difference"] = aligned["test"] - aligned["reference"]
            aligned["difference"].attrs = attrs

    @property
    def aligned(self):
        """The aligned pair (test, reference, difference); computed on first access."""
        if self._aligned is None:
            self.align()
        return self._aligned

    data = aligned  # alias: prepared arrays for bespoke plotting

    #: Whether this comparison is a pile of pooled samples (:meth:`ComparisonSet.pool`)
    #: rather than a pair along real axes: ``metrics()`` then reports ``samples`` with
    #: no station position or autocorrelation weight, and nothing draws it.
    _pooled: bool = False

    #: Free-text note from ``compare(notes=)``: copied into the metrics record for
    #: :func:`table`, never into the cache key or :func:`_identity`.
    notes: str | None = None

    #: ``("average" | "pool", n_members)`` on a comparison built by
    #: :meth:`ComparisonSet.average`/:meth:`~ComparisonSet.pool`, else ``None`` -- read
    #: by :func:`table` for its automatic notes ("station average (6)").
    _combined: tuple[str, int] | None = None

    #: Renamed ``depth``/``time`` labels (:meth:`ComparisonSet.relabel`), as
    #: ``{"depth" | "time": {squashed original label: new name}}``. Replaced, never
    #: mutated in place, so this empty class default is safe to share.
    _relabels: Mapping[str, Mapping[str, str]] = MappingProxyType({})

    @classmethod
    def _averaged(
        cls,
        template: Comparison,
        aligned: Any,
        *,
        test_name: str,
        reference_name: str,
        label: str,
    ) -> Comparison:
        """Build a synthetic comparison around an already-averaged aligned pair.

        Used by :meth:`ComparisonSet.average` to turn a station-averaged dataset back
        into a real ``Comparison`` — sharing ``template``'s resolved ``variable``,
        ``select``, ``method`` and the like (no catalog hit, nothing re-aligned) but
        with its own aligned pair and identity, so :meth:`metrics`/:meth:`plot` and
        friends see it as an ordinary comparison rather than a special case.
        """
        import copy

        c = copy.copy(template)
        c._aligned = aligned
        c._metrics = None
        c._pointwise_metrics = None
        c._actual_depth = None
        c.test_name = test_name
        c.reference_name = reference_name
        c.label = label
        return c

    #: The aligned pairs of a pooled bin stacked along a ``step`` axis (see
    #: :meth:`_pooled_over_steps`), or ``None`` for every other comparison. When set,
    #: :meth:`metrics` scores *this* -- every cell of every step as one sample --
    #: while :attr:`aligned` (what every plot, the family and the title read) holds
    #: the bin's mean map.
    _step_samples: Any = None

    @classmethod
    def _pooled_over_steps(
        cls, members: Sequence[Comparison], *, select: dict[str, Any], label: str
    ) -> Comparison:
        """Pool one comparison per time step into the comparison of the whole bin.

        What ``compare(times={"resample": "1YS", "reduce": "pool"})`` builds for each
        bin: ``members`` are the bin's steps, each already aligned on its own, and the
        result scores them as **samples of one comparison** -- bias, RMSE, correlation
        and the rest over every valid cell of every step, area-weighted exactly as a
        single map is (:func:`ocean_metrics.metrics.area_weights`) -- rather than
        averaging the steps into one map first and scoring that. The two differ
        whenever the steps' errors do not line up: a model that is 1 degC too warm in
        spring and 1 degC too cold in autumn has a mean-map bias near zero and a pooled
        RMSE of 1 degC, which is the number a skill claim about the year means.

        The comparison still draws: its :attr:`aligned` pair is the bin's **mean map**
        (the mean of each lane over the steps where both are valid, difference of the
        two means), so plots, family and titles treat it as the single map they know,
        while :meth:`metrics` reads the stacked pairs (:attr:`_step_samples`) instead.
        ``n`` counts valid cell-steps, and no effective sample size is reported (the
        steps are not a row of independent cells to deflate).

        Members must be maps or sections: a series, a profile or a time-depth block
        already has a time or depth axis of its own to pool along, and stacking steps
        onto it would give a number about no figure that can be drawn.
        """
        import warnings

        import xarray as xr

        for member in members:
            if member.is_series or member.is_profile or member.is_time_depth:
                raise ValueError(
                    "times={'reduce': 'pool'} pools a bin's steps of maps (or "
                    f"sections) into one score, but {member.test_name!r} vs "
                    f"{member.reference_name!r} is a place through time or depth "
                    "(already a series/profile): pool its samples with "
                    "times={'seasons': [...]} and ComparisonSet.pool() instead."
                )
        pairs = [m.aligned for m in members]
        samples = xr.concat(
            pairs,
            dim="step",
            join="outer",
            combine_attrs="override",
            coords="different",
            compat="equals",
        )
        test, reference = samples["test"], samples["reference"]
        valid = np.isfinite(test) & np.isfinite(reference)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a cell valid at no step
            test_mean = test.where(valid).mean("step")
            reference_mean = reference.where(valid).mean("step")
        test_mean.attrs = dict(pairs[0]["test"].attrs)
        reference_mean.attrs = dict(pairs[0]["reference"].attrs)
        difference = test_mean - reference_mean
        difference.attrs = dict(pairs[0]["difference"].attrs)
        mean = xr.Dataset(
            {"test": test_mean, "reference": reference_mean, "difference": difference},
            attrs=dict(pairs[0].attrs),
        )
        first = members[0]
        pooled = cls._averaged(
            first,
            mean,
            test_name=first.test_name,
            reference_name=first.reference_name,
            label=label,
        )
        pooled.select = select
        pooled._step_samples = samples
        pooled._actual_depth = first._actual_depth
        return pooled

    def _reference_metadata(self) -> dict[str, Any] | None:
        """Return the reference's catalog metadata, or ``None`` if it will not resolve.

        Only the axis matching wants it — a ``period`` there says whether the
        reference's steps are averages or instants — and a stubbed or unregistered
        source should not be a reason a comparison cannot run.
        """
        from ocean_metrics.catalog import resolve

        try:
            return resolve(self.reference_name).metadata
        except Exception:
            # Any resolution failure is the same failure here: an unknown source, an
            # unreadable catalog, a stub in a test. None is a reason a comparison
            # cannot run — the metadata only refines a default the matching can reach
            # on its own, and which it says out loud when it has to.
            return None

    def _test_metadata(self) -> dict[str, Any] | None:
        """Return the test's catalog metadata, or ``None`` if it will not resolve.

        The mirror of :meth:`_reference_metadata`: only wanted when a finer reference
        forces the axis matching to ask the test lane whether *its* steps are
        averages or instants (see :func:`ocean_metrics.align.resolve_match_method`).
        """
        from ocean_metrics.catalog import resolve

        try:
            return resolve(self.test_name).metadata
        except Exception:
            return None

    @property
    def _scored_axis(self) -> str | None:
        """The axis name the aligned pair kept, as the reference names it."""
        return self.aligned.attrs.get("scored_over") if self.over else None

    @property
    def is_series(self) -> bool:
        """Whether this comparison is a place through time rather than a field.

        Read off the *aligned pair*, not off the featureType that led to it: the
        featureType chooses the recipe, but what a renderer can draw is decided by what
        the alignment actually produced. A station reference leaves no horizontal
        dimension to map, whatever the catalog said — and a catalog that said the wrong
        thing shows up here as a family that surprises someone, which is why
        :attr:`family_reason` records both halves.

        ``over`` scoring the vertical axis (see :attr:`is_profile`) is excluded here
        even though its aligned reference is also a point -- that point's surviving
        axis is depth, not time, so it draws down a water column, not across a
        calendar. So is :data:`~ocean_metrics.align.TIME_DEPTH_OVER` (see
        :attr:`is_time_depth`): that point's aligned pair keeps *both* axes, which is
        neither a line drawn across a calendar alone nor a column drawn down depth
        alone.
        """
        from ocean_metrics.align import TIME_DEPTH_OVER, point_of
        from ocean_metrics.operators import _CF_AXES

        if _CF_AXES.get(self.over) == "vertical" or self.over == TIME_DEPTH_OVER:
            return False
        return point_of(self.aligned["reference"]) is not None

    @property
    def is_profile(self) -> bool:
        """Whether this comparison is a place through depth rather than a field.

        The vertical twin of :attr:`is_series`, one axis over: an ``over="Z"``
        comparison whose aligned reference sits at one point is a station's water
        column, brought onto the reference's own levels by interpolation
        (:func:`ocean_metrics.align.match_axis`) rather than reduced to a single
        map -- the vertical analogue of a ``timeSeries`` reference keeping its
        time axis instead.

        Read off ``self.over`` itself, not the aligned axis's name:
        ``over="depth"``/``over="z"`` are pre-existing, unrelated spellings for a
        literal-named axis (see ``tests/test_axis_match.py``'s own numeric-axis
        case) with their own nearest/mean matching, and are deliberately left to
        that path rather than folded in here -- ``over="Z"`` (or ``"vertical"``)
        is the one spelling this feature promises.
        """
        from ocean_metrics.align import point_of
        from ocean_metrics.operators import _CF_AXES

        if _CF_AXES.get(self.over) != "vertical":
            return False
        return point_of(self.aligned["reference"]) is not None

    @property
    def is_section(self) -> bool:
        """Whether this comparison is a vertical slice through space, not a map.

        Mirrors :attr:`is_series` one axis over: read off the *aligned pair* --
        a section reference's lon/lat vary along
        :data:`~ocean_metrics.align.ALONG_DIM` rather than sitting at one place
        (:func:`ocean_metrics.align.path_of`) or spanning a real 2-D grid.
        Mutually exclusive with :attr:`is_series` by construction (a path's
        lon/lat vary, a station's do not), and survives a cache hit the same
        way it does: the aligned Dataset's own coordinates carry the shape,
        cache or no.
        """
        from ocean_metrics.align import path_of

        return path_of(self.aligned["reference"]) is not None

    @property
    def is_time_depth(self) -> bool:
        """Whether this comparison pools a station's own time *and* depth axes.

        The two-axis sibling of :attr:`is_series`/:attr:`is_profile`: a bare
        ``timeSeriesProfile`` reference (see :func:`_implied_over`) carries both a
        time axis (repeat visits) and a depth axis (levels per visit), and neither
        select nor aggregate narrows either one away, so both are kept standing in
        the aligned pair rather than one being collapsed to draw the other. Read
        off ``self.over`` being the dedicated sentinel
        (:data:`~ocean_metrics.align.TIME_DEPTH_OVER`) *and* the aligned reference
        still sitting at one point (:func:`~ocean_metrics.align.point_of`) --
        mirroring how :attr:`is_series`/:attr:`is_profile` each read a single axis
        off the same two facts.
        """
        from ocean_metrics.align import TIME_DEPTH_OVER, point_of

        if self.over != TIME_DEPTH_OVER:
            return False
        return point_of(self.aligned["reference"]) is not None

    @property
    def family(self) -> str:
        """The plot family this comparison's own shape admits.

        Six cases, in the order the data decides them: a place through time draws
        as ``series``, a place through depth as ``profile``, a place through both
        time and depth (pooled to one point per metric) as ``time_depth``, a
        vertical slice through space as ``section_row``, a pair scored over any
        other axis as ``skill_map``, and a pair of single maps as ``field_row``. No
        argument selects it — the same rule :meth:`ocean_metrics.field.Field.plot`
        follows between a map and a facet grid.
        """
        if self.is_series:
            return "series"
        if self.is_profile:
            return "profile"
        if self.is_time_depth:
            return "time_depth"
        if self.is_section:
            return "section_row"
        return "field_row" if self.over is None else "skill_map"

    @property
    def family_reason(self) -> str:
        """Why :attr:`family` is what it is, in one sentence.

        Worth carrying because two things decide it and they can disagree: the catalog's
        featureType picks the recipe, and the aligned pair's own shape is what a
        renderer can honour. When a comparison draws as something unexpected — a
        ``timeSeries`` entry that is really gridded, a scored comparison that collapsed
        to a point — this says which of the two was responsible.
        """
        if self.is_series:
            return f"drawn as lines: {self.over_reason}, so the time axis is kept"
        if self.is_profile:
            return f"drawn as a profile: {self.over_reason}, so the depth axis is kept"
        if self.is_time_depth:
            return (
                f"pooled over time and depth: {self.over_reason}, so both axes are "
                "kept and every (time, depth) pair is scored into one metric"
            )
        if self.is_section:
            return (
                "drawn as test | reference | difference sections: the select cuts "
                "a transect (or a box is averaged along one horizontal axis), so "
                "the vertical and along-path axes are kept"
            )
        if self.over is not None:
            return f"drawn as metric maps: {self.over_reason}"
        return "drawn as test | reference | difference: no axis is being scored"

    def pointwise_metrics(self, *names: str):
        """One 2-D field per metric, each computed cell by cell along ``over``.

        Parameters
        ----------
        *names
            Metric names to compute (any name registered in
            :data:`ocean_metrics.metrics.REGISTRY`). None given (the default)
            uses this comparison's own ``metrics=`` or, failing that,
            :data:`ocean_metrics.metrics.DEFAULT_MAP_METRICS`.

        The pointwise counterpart of :meth:`metrics`: the same registry entries
        (:data:`ocean_metrics.metrics.REGISTRY`), reduced over the scored axis alone
        instead of over everything, so ``bias`` becomes *where* the model is biased and
        ``corr`` becomes *where* it tracks the observations. Defaults to
        :data:`ocean_metrics.metrics.DEFAULT_MAP_METRICS`; any registered name works.

        Returns an :class:`xarray.Dataset` of the values, not a figure — for the map
        drawing of them, see :meth:`ComparisonSet.map_metrics`.

        Not area-weighted, and that is not an omission: one cell's series sits at one
        latitude, so cos(lat) is a constant that cancels out of every metric here. The
        weighting belongs to the space-and-time scalar in :meth:`metrics`, which is
        exactly where it is applied.

        Cells with fewer than ``min_pairs`` valid pairs are masked in *every* map (the
        ``n`` map excepted, being the count itself): a correlation from three cloud-free
        days is noise, and a figure where ``bias`` and ``corr`` cover different cells
        cannot be read. How many cells that removed is a warning, not something written
        on the figure.
        """
        import warnings

        import numpy as np
        import xarray as xr

        from ocean_metrics import _stacklevel
        from ocean_metrics import metrics as _metrics

        if self.is_series:
            raise ValueError(
                "this comparison is at one place, so there is no map to make: a "
                "per-cell metric over one cell is the number metrics() already gives. "
                "Use .metrics() for the numbers and .plot() for the series."
            )
        if self.is_profile:
            raise ValueError(
                "this comparison is a single water column, so there is no map to "
                "make: a per-cell metric over one column is the number metrics() "
                "already gives. Use .metrics() for the numbers and .plot() for "
                "the profile."
            )
        if self.is_time_depth:
            raise ValueError(
                "this comparison pools a station's time and depth axes into one "
                "point, so there is no map to make: a per-cell metric over both "
                "axes at once is the number metrics() already gives. Use "
                ".metrics() for the numbers."
            )
        if self.is_section:
            raise ValueError(
                "this comparison is a vertical section with every axis already "
                "drawn (depth and along-path distance) -- a per-cell metric "
                "needs a further axis to score over, which sections do not "
                "support yet (scoring per section cell is a follow-up). Use "
                ".metrics() for the overall numbers."
            )

        requested = tuple(names) or self.metric_names or _metrics.DEFAULT_MAP_METRICS
        if self.over is None:
            raise ValueError(
                "metric maps need an axis to score along, and this comparison reduced "
                'them all. Build it with over= (e.g. compare(..., over="time")) to '
                "keep the time axis and score against it cell by cell."
            )
        if self._pointwise_metrics is not None and set(requested) <= set(
            self._pointwise_metrics.data_vars
        ):
            return self._pointwise_metrics[list(requested)]

        axis = self._scored_axis
        wanted = tuple(dict.fromkeys((*requested, "n")))
        evaluated = _metrics.evaluate(
            self.aligned,
            wanted,
            dim=axis,
            test_name="test",
            reference_name="reference",
            weighted=False,
        )
        counts = evaluated["n"]
        enough = counts >= self.min_pairs
        maps = xr.Dataset(
            {
                name: (value if name == "n" else value.where(enough))
                for name, value in evaluated.items()
            }
        )
        covered = int((counts > 0).sum())
        dropped = covered - int(enough.sum())
        if covered and dropped:
            median = (
                float(np.median(counts.values[counts.values >= self.min_pairs]))
                if enough.any()
                else 0.0
            )
            warnings.warn(
                f"{dropped} of {covered} cells with any data had fewer than "
                f"{self.min_pairs} valid pairs along {axis!r} and are masked in every "
                f"metric map ({dropped / covered:.0%} of the covered domain; the cells "
                f"that remain have a median of {median:g} pairs). Cloud-gapped "
                "references do this; lower min_pairs to keep them, at the cost of "
                "metrics computed from very short series.",
                stacklevel=_stacklevel.find(),
            )
        self._pointwise_metrics = maps
        return maps[list(requested)]

    def metrics(self, **extra: Any) -> dict[str, Any]:
        """Compute (and cache) the metric record for this comparison.

        Parameters
        ----------
        **extra
            Additional key/value pairs merged into the returned record (e.g.
            a custom label column) -- passed straight to
            :func:`ocean_metrics.metrics.compute`.

        Every dimension is reduced, so this is one number per metric for the whole
        comparison — and when an axis is being scored ``over``, that means *space and
        that axis together*: the overall value the maps in :meth:`pointwise_metrics`
        decompose. It is computed on the same cells those maps show (the ``min_pairs``
        mask applies here too), or the number printed beside a figure would describe a
        different domain from the figure.
        """
        from ocean_metrics import metrics as _metrics

        if self._metrics is None:
            aligned = self.aligned if self._step_samples is None else self._step_samples
            # The mask is per *cell*: it exists so the scalar describes the same domain
            # the maps show. A station (through time or through depth) has one cell
            # and no maps, so there is nothing to mask and asking for them would raise.
            if (
                self.over is not None
                and not self.is_series
                and not self.is_profile
                and not self.is_time_depth
            ):
                enough = self.pointwise_metrics("n")["n"] >= self.min_pairs
                aligned = aligned.where(enough)
            self._metrics = _metrics.compute(
                aligned,
                test_name="test",
                reference_name="reference",
                # A station has one latitude, so cos(lat) is a constant: the arithmetic
                # is identical either way, but the row would claim an area weighting
                # that never happened. What `n` counts is steps (or levels) here, not
                # cells. The position itself rides along too — it lives on
                # `aligned.attrs` (written by align._align_at_point) and would
                # otherwise never reach the metrics record, which is the one thing a
                # spatial map of many stations' metrics (om.map_metrics) needs from
                # each of them.
                #
                # A section is unweighted for a different reason: metrics.area_weights
                # would find the lat coordinate riding on the along-path axis and
                # cos(lat)-weight a (depth, along) block by it -- meaningless there,
                # since it ignores both the along-path spacing and each cell's own
                # depth thickness. `n` counts section cells, not time steps.
                **(
                    {
                        "weighted": False,
                        "sample_noun": (
                            "depth levels"
                            if self.is_profile
                            else "(time, depth) pairs"
                            if self.is_time_depth
                            else "time steps"
                        ),
                        "station_lon": self.aligned.attrs.get("station_lon"),
                        "station_lat": self.aligned.attrs.get("station_lat"),
                    }
                    if not self._pooled
                    and (self.is_series or self.is_profile or self.is_time_depth)
                    else {"weighted": False, "sample_noun": "samples"}
                    if self._pooled
                    else {"weighted": False, "sample_noun": "section cells"}
                    if self.is_section
                    else {}
                ),
                variable=self.standard_name or str(self.variable),
                test=self.test_name,
                reference=self.reference_name,
                depth=self._record_depth_time()[0],
                time=self._record_depth_time()[1],
                obs_depth=self._actual_depth,
                regrid=self.method,
                **(
                    {"over": self.over, "min_pairs": self.min_pairs}
                    if self.over
                    else {}
                ),
                # Always present (unlike the two below) so color_by="demeaned" can
                # split a pool of raw and demeaned twins the same way any other
                # label dimension can -- see _demean_label, shared with the pooled
                # auto-label rule.
                demeaned=_demean_label(self.subtract_mean),
                # Mirrors demeaned exactly, for detide= -- see _detide_label.
                detided=_detide_label(self.detide),
                # Display text (compare(notes=)); only present when set, so a record
                # without a note is exactly what it was before.
                **({"notes": self.notes} if self.notes else {}),
                # Read off the aligned pair's own attrs (written once, in
                # _subtract_scalar_means) rather than recomputed here, so a cached
                # result read back in a fresh process reports the exact number that
                # was actually subtracted. Present only for a lane actually
                # demeaned -- an untouched lane has nothing to report.
                **{
                    k: self.aligned.attrs[k]
                    for k in ("subtracted_mean_test", "subtracted_mean_reference")
                    if k in self.aligned.attrs
                },
                **extra,
            )
            n_eff = self._n_eff(aligned)
            if n_eff is not None:
                self._metrics["n_eff"] = n_eff
        return self._metrics

    def _record_depth_time(self, *, renamed: bool = True) -> tuple[Any, Any]:
        """The ``depth`` and ``time`` a metrics record reports for this comparison.

        What :func:`_display_depth`/:func:`_display_time` say, except for a pooled
        comparison (:meth:`ComparisonSet.pool`): its record is meant to be grouped
        and pivoted on these columns, and a depth band or time window is a ``dict``,
        which a table cannot group by. Those are spelled as their label there
        (``"0-5 m"``, ``"2024-01-01–2024-12-31"``); a plain depth or time stays as it
        is.

        A name given through :meth:`ComparisonSet.relabel` replaces the label here
        (as a string, whether or not this comparison is pooled), which is why
        :meth:`metrics`, :meth:`ComparisonSet.sel` and every plot read the new name.
        ``renamed=False`` gives the labels as the comparison itself spells them.
        """
        depth = _display_depth(self.variable, self.select)
        time = _display_time(self.select)
        if self._pooled:
            if isinstance(depth, dict | list | tuple):
                depth = _depth_label(depth)
            if isinstance(time, dict | list | tuple):
                time = _time_label(time)
        if renamed and self._relabels:
            depth = self._renamed_value("depth", depth)
            time = self._renamed_value("time", time)
        return depth, time

    def _renamed_value(self, key: str, value: Any) -> Any:
        """``value`` or, when :meth:`ComparisonSet.relabel` named it, the new name."""
        mapping = self._relabels.get(key)
        if value is None or not mapping:
            return value
        label = value
        if isinstance(value, dict | list | tuple):
            label = _depth_label(value) if key == "depth" else _time_label(value)
        return mapping.get(_squash(label), value)

    def _n_eff(self, aligned) -> float | None:
        """Effective-sample-size weight for this comparison's record (see
        :func:`ocean_metrics.metrics.effective_n`/:func:`~ocean_metrics.metrics.effective_n_2d`):
        how many of the record's ``n`` samples are worth as *independent* evidence,
        once the reference's own autocorrelation is accounted for. Consumed
        opt-in-by-default via ``summary_weights=``/``weights=`` on
        :mod:`ocean_metrics.plot.summary`/:mod:`ocean_metrics.plot.map_metrics`, so a
        long, highly-autocorrelated mooring record doesn't outweigh a short,
        less-correlated one -- or a handful of independent CTD casts -- purely by
        raw sample count.

        Feature-type specific, mirroring the branches in :meth:`metrics`:

        * :attr:`is_series` -- the reference's own gap-aware lag-1 autocorrelation
          in time (:func:`~ocean_metrics.metrics.lag1_autocorr`), matching the
          station-mooring recipe this generalizes.
        * :attr:`is_profile` -- lag-1 autocorrelation along depth order
          (:func:`~ocean_metrics.metrics.lag1_autocorr_along_index`).
        * :attr:`is_time_depth` -- a separable 2-D estimate
          (:func:`~ocean_metrics.metrics.effective_n_2d`), the same recipe the grid
          case below uses: lag-1 autocorrelation along the *time* axis (averaged
          across depth levels) and along the *depth* axis (averaged across time
          steps), each axis deflating the raw ``n`` in turn -- a mooring's repeat
          visits and its depth levels can both carry redundant, not independent,
          evidence, so neither axis is left uncounted.
        * the grid case (neither series, profile, time_depth, nor section -- see
          :attr:`family`) -- a separable 2-D estimate
          (:func:`~ocean_metrics.metrics.effective_n_2d`): lag-1 along each
          horizontal grid dimension, each averaged across the other.
        * :attr:`is_section` -- ``None``, left to the caller (the CTD-transect
          along-line cast-repartitioning recipe this deliberately does not
          replace).

        Returns ``None`` when ``n`` itself is missing/zero, no coordinate can be
        found to order by, or too few finite points survive to estimate any
        autocorrelation from (see the metrics helpers' own thresholds) --
        :meth:`metrics` then simply omits ``n_eff`` from the record, the same way
        an unweighted record behaved before this existed.
        """
        from ocean_metrics import metrics as _metrics
        from ocean_metrics.cf import find_coord

        n = self._metrics.get("n")
        if not n:
            return None
        pooled_steps = getattr(self, "_step_samples", None) is not None
        if getattr(self, "_pooled", False) or pooled_steps:
            # Samples pooled from many places and times have no order to lag along.
            return None
        reference = aligned["reference"]

        if self.is_series:
            time_coord = find_coord(aligned, "time")
            if time_coord is None:
                return None
            test = aligned["test"]
            good = np.isfinite(test) & np.isfinite(reference)
            r1 = _metrics.lag1_autocorr(
                time_coord.values, reference.values, good.values
            )
            return _metrics.effective_n(n, r1)

        if self.is_profile:
            z_coord = find_coord(aligned, "vertical")
            if z_coord is None:
                return None
            order = np.argsort(z_coord.values)
            r1 = _metrics.lag1_autocorr_along_index(reference.values[order])
            return _metrics.effective_n(n, r1)

        if self.is_time_depth:
            time_coord = find_coord(aligned, "time")
            if time_coord is None or time_coord.name not in reference.dims:
                return None
            r_t = _mean_lag1_along_dim(reference, time_coord.name)
            # Depth axis: prefer the CF vertical coord (as is_profile does); fall
            # back to the sole remaining reference dim, since a time_depth point
            # has exactly (time, depth) and real mooring data may carry thin CF
            # attrs on its vertical coordinate.
            z_coord = find_coord(aligned, "vertical")
            z_dim = (
                z_coord.name
                if z_coord is not None and z_coord.name in reference.dims
                else next((d for d in reference.dims if d != time_coord.name), None)
            )
            r_z = _mean_lag1_along_dim(reference, z_dim) if z_dim is not None else None
            return _metrics.effective_n_2d(n, r_t, r_z)

        if self.is_section:
            return None

        # The grid case: neither series, profile, time_depth, nor section (see
        # `family`) -- a full field, or a pair of fields scored `over` some axis.
        lon_coord = find_coord(reference, "longitude")
        lat_coord = find_coord(reference, "latitude")
        dims: list[str] = []
        for coord in (lon_coord, lat_coord):
            if coord is None:
                continue
            for d in coord.dims:
                if d in reference.dims and d not in dims:
                    dims.append(d)
        if len(dims) < 2:
            return None
        r_x = _mean_lag1_along_dim(reference, dims[0])
        r_y = _mean_lag1_along_dim(reference, dims[1])
        return _metrics.effective_n_2d(n, r_x, r_y)

    def difference(self):
        """Return the ``test − reference`` field on the aligned (coarser) grid."""
        return self.aligned["difference"]

    def _require_drawable(self) -> None:
        """Raise ``ValueError`` if this comparison has no axis to draw along.

        Two cases: a pooled comparison (a 1-D pile of samples), and an unpooled one
        that would draw as a ``field_row`` but whose aligned reference is 0-d -- one
        model value against one observation, which two single-cell panels would
        show as two dots.
        """
        if self._pooled:
            raise ValueError(_undrawable_message("pooled"))
        if self.family == "field_row" and self.aligned["reference"].ndim == 0:
            raise ValueError(_undrawable_message("single"))

    def as_item(self) -> dict[str, Any]:
        """Return this comparison as a spec item.

        Two shapes, because a scored comparison is a different figure: with ``over`` set
        the item carries the metric maps and the overall record that annotates them, and
        with it unset the aligned trio the ``test | reference | difference`` row draws.

        A pooled comparison (:meth:`ComparisonSet.pool`), and one that reduced to a
        single test value against a single reference value, have nothing to draw and
        raise ``ValueError`` here -- before anything is computed -- so every plotting
        route (:meth:`plot`, :meth:`ComparisonSet.plot`, a movie) says so once, in
        :func:`_undrawable_message`'s words.
        """
        from ocean_metrics.catalog import source_label

        self._require_drawable()
        # The depth and time a select= has collapsed to one map, spelled for a title —
        # what a single field_row has no row label to say. Uses the same test-side
        # precedent as standard_name (a calculated diagnostic reports NO_VERTICAL_AXIS,
        # which is not a depth to name, so it is dropped rather than shown as "n/a").
        raw_depth = _display_depth(self.variable, self.select)
        depth = _depth_label(raw_depth)
        region = _display_region(self.select)
        common = {
            "metrics": self.metrics(),
            "units": self.aligned["reference"].attrs.get("units"),
            "standard_name": self.standard_name,
            "depth": None if depth == NO_VERTICAL_AXIS else depth,
            # A band's *range* ("0-5 m") -- distinct from "depth" above, which a
            # bare numeric/surface request already spells the same way, but which
            # a series line does not use for its own depth channel (see
            # ocean_metrics.plot.series._depth_channel): that reads the realized
            # depth (roms.to_depth's exact target, or an observational product's
            # own nearest standard level) off the aligned data instead, since a
            # scalar/list request's *label* and its *realization* can genuinely
            # differ. A band has no such realized single depth to fall back on --
            # roms.depth_band keeps every touched cell standing, thickness-weighted
            # -- so its label is the one true answer, threaded through here rather
            # than reconstructed from the aligned data downstream.
            "depth_band": depth if is_depth_band(raw_depth) else None,
            "time": _display_time_title(self.select, self.aggregate),
            "region": None if region is None else _region_label(region),
            "label": self.label,
            # this comparison's own source names, for its row's column titles —
            # not necessarily the same pair as other rows in the same set (a
            # compare() fan-out commonly pairs one variable per reference source).
            #
            # Spelled for a reader (:func:`ocean_metrics.catalog.source_label`): a source
            # name is configuration, and ``woa23_nitrate_month12`` is no column title.
            "labels": (
                source_label(self.test_name),
                source_label(self.reference_name),
            ),
        }
        # A scored comparison carries metric maps -- unless it is a place through time
        # or through depth, where there is no map to carry and the series/profile
        # family draws the pair itself. is_time_depth joins them here for the same
        # reason: a bare timeSeriesProfile pools both axes into one metric (over is
        # TIME_DEPTH_OVER, not None), but there is still no map -- the aligned trio
        # itself is what a time_depth_row draws.
        if self.over is None or self.is_series or self.is_profile or self.is_time_depth:
            return {"aligned": self.aligned, **common}
        from ocean_metrics.metrics import DEFAULT_MAP_METRICS

        names = tuple(self.metric_names or DEFAULT_MAP_METRICS)
        return {
            "skill": self.pointwise_metrics(*names),
            "metric_names": names,
            **common,
        }

    @graft_plot_options()
    def plot(
        self,
        *,
        renderer: str = "matplotlib",
        contours: Any = None,
        casts: Any = None,
        bathymetry: Any = None,
        cast_fill: bool | None = None,
        **kwargs: Any,
    ):
        """Render as a ``test | reference | difference`` row, or as metric maps.

        Parameters
        ----------
        renderer
            One of ``"matplotlib"`` (default, static) or ``"holoviews"``
            (interactive) -- goes through the same renderer registry either
            way.
        contours
            Sections and maps. Another :class:`Comparison` of a second variable,
            built the same way (same sources, ``select`` and ``aggregate``), drawn
            as black, labelled contour lines: its test over the test panel and its
            reference over the reference panel (the difference panel gets none).
            ``contours=True`` draws this comparison's own lines. ``contour_levels=``
            picks the lines (``True`` for about six round values, an int for about
            that many, or a list) and ``contour_kwargs=`` styles them. A section's
            overlay must land on the same section grid; a map's must stand on the
            same facet axes (time, depth) but may sit on another grid. Not for
            time-depth panels, skill maps or movies, and refused with
            ``panels="difference"`` (that panel takes no lines).
        casts
            Sections only. Marks each cast of a section built from casts
            (``select={"transect": {"from": "reference"}}``) with a labelled line.
            ``None`` (default) marks them for such a section and not otherwise;
            ``False`` turns it off; ``True`` insists on it (an error for a section
            cut from a gridded source, or for anything that is not a section); a
            list gives one label per cast, in order; a ``{cast_name: label}`` dict
            relabels some and leaves the rest. The default label is the cast's
            source name less the text every cast shares (``HV1`` for
            ``ctd_station_HV1``).
        bathymetry
            Sections only. Draws the test model's seafloor along the section's
            path, densely (:meth:`seafloor`), as a filled bottom. ``None``
            (default) draws it for a section built from casts, quietly skipping it
            when the test source has no bathymetry variable; ``False`` turns it
            off; ``True`` draws it for any transect section and says so if the
            source has no bathymetry; a :class:`~ocean_metrics.field.Field` (or
            ``DataArray``) of seafloor depth along the same path is drawn instead
            of the model's own.
        cast_fill
            Sections built from casts only. Fills the gaps between casts for
            drawing (:func:`ocean_metrics.plot.section.fill_between_casts`): blended
            between two casts at a depth both reach, and carried halfway to the
            next cast at a depth only one reaches, so each cast's colour reaches its
            own deepest value rather than stopping at its shallower neighbour's.
            ``None`` (default) fills a section built from casts; ``False`` draws the
            casts' columns as they are; ``True`` insists on it (an error for any
            other section). Drawing only -- the metrics are the casts' own.
        **kwargs
            Plot options forwarded to the renderer: option families such as
            ``color_by``, ``marker_by``, ``labels``, ``title``, ``domain``,
            ``robust``, ``figsize``, ``save``, and the ``*_kwargs`` styling
            dicts. See ``docs/guide/plot-styling.md`` for the full list.

        Which of the two follows from the comparison, not from an argument: a pair
        reduced to single maps has a test, a reference and a difference to show, while
        one scored ``over`` an axis has a map per metric and nothing to set beside it.
        That is the same choice :meth:`ocean_metrics.field.Field.plot` makes between a
        single map and a facet grid — the data decides the family.

        Goes through the renderer registry, so ``renderer="holoviews"`` gives the
        interactive version of the same plot with no other change.
        """
        from ocean_metrics.plot.registry import render
        from ocean_metrics.plot.spec import PlotSpec

        self._require_drawable()
        family = self.family
        if family != "skill_map":
            readable = _source_label_map((self.test_name, self.reference_name))
            pair = (readable[str(self.test_name)], readable[str(self.reference_name)])
            kwargs.setdefault("labels", pair)
        if (
            family not in ("series", "section_row", "profile", "time_depth")
            and "domain" not in kwargs
        ):
            # Outline the test (model) source's own true grid shape when the catalog
            # declares one, falling back to its bbox otherwise — matching Abigale
            # Wyatt's side-by-side plots. Pass domain=None to suppress it, or your own
            # bbox/ring to override; checking "not in kwargs" (rather than
            # kwargs.setdefault) keeps that override working once the default value
            # is an ndarray, whose truthiness setdefault can't rely on. A line, a
            # profile, a section or a time_depth plot has no map to outline, and any
            # of the four would refuse the option outright.
            convention = self.aligned.attrs.get("lon_convention")
            outline = _outline_of(self.test_name, convention)
            kwargs["domain"] = (
                outline if outline is not None else _domain_of(self.test_name)
            )
        # self.family reads "time_depth" -- the same name a bare Field's own single
        # time_depth panel uses (see ocean_metrics.plot.spec.FAMILIES), since both draw
        # the same *kind* of panel, just a row of three rather than one. The two are
        # told apart only where a plot is actually built: a comparison's aligned trio
        # renders through the distinct "time_depth_row" family instead (the same
        # split "section"/"section_row" already makes for a single field vs a
        # comparison of the same shape) -- translated here, not on self.family
        # itself, so introspecting a comparison's own shape (family, family_reason)
        # keeps naming it "time_depth" regardless of whether it ever gets plotted.
        plot_family = "time_depth_row" if family == "time_depth" else family
        item = self.as_item()
        if contours is True:
            contours = self
        if contours is not None and contours is not False:
            from ocean_metrics._overlay import comparison_contour, contour_members

            (overlay,) = contour_members(contours, 1, kind="comparison")
            item.update(comparison_contour(overlay, plotted=self))
        item.update(_section_extras(self, casts, bathymetry, cast_fill))
        spec = PlotSpec(family=plot_family, items=[item], options=kwargs)
        return render(spec, renderer=renderer)

    def seafloor(self, spacing_km: float | None = None):
        """Return the test model's seafloor depth along this section's path.

        Parameters
        ----------
        spacing_km
            ``float | None`` -- how finely to sample the model's bathymetry along
            the path, in km. ``None`` (default) uses the model's own cell size.

        Returns
        -------
        xarray.DataArray
            One-dimensional along :data:`~ocean_metrics.align.ALONG_DIM`: bottom depth
            in metres, positive-down, with the along coordinate in km from the first
            waypoint (the first cast, for a section built from casts) and
            ``path_lon``/``path_lat`` coordinates for where each sample sits --
            what :func:`ocean_metrics.plot.section.seafloor_line` draws and what
            ``bathymetry=`` on :meth:`plot` takes.

        A section's own columns sit only where it was sampled -- at a handful of
        CTD stations, say -- so the seafloor drawn between them has to come from
        the model's bathymetry sampled densely along the same path, not from those
        few columns. The path is this section's own waypoints (the casts, or the
        sampled transect), joined by straight lon/lat segments exactly as
        ``select={"transect": {"waypoints": ...}}`` joins them, so the km
        coordinate agrees with the section's own to within a sampling step.

        The bathymetry variable is whatever the test source calls its seafloor
        depth (``h``, ``bathymetry`` or ``sea_floor_depth*``), read through
        :func:`ocean_metrics.field.field` so the usual cache applies.

        Raises
        ------
        ValueError
            If this comparison is not a transect section, or is a slab (a box
            averaged along one axis, which has no single path to sample).
        BathymetryNotFound
            If the test source has no bathymetry variable -- a ``LookupError``
            whose message suggests passing ``bathymetry=<Field>`` to :meth:`plot`.
        """
        from ocean_metrics.align import ALONG_DIM
        from ocean_metrics.field import field

        if not self.is_section:
            raise ValueError(
                "seafloor() draws the bottom along a section's path, but this "
                f"comparison is {self.family!r}, not a section."
            )
        if "axis_coord" in self.aligned[ALONG_DIM].attrs:
            raise ValueError(
                "seafloor() needs a transect path to sample along; a slab (a box "
                "averaged along one axis) has none."
            )
        test = self.aligned["test"]
        lons = np.asarray(
            test["path_lon"] if "path_lon" in test.coords else test["lon"],
            dtype="float64",
        )
        lats = np.asarray(
            test["path_lat"] if "path_lat" in test.coords else test["lat"],
            dtype="float64",
        )
        keep = np.isfinite(lons) & np.isfinite(lats)
        waypoints = [
            [float(lo), float(la)]
            for lo, la in zip(lons[keep], lats[keep], strict=True)
        ]
        route = self._transect_route()
        method = route.get("method", "nearest") if route else "nearest"
        name = _bathymetry_variable(self.test_name)
        bathy = field(
            self.test_name,
            name,
            select={
                "transect": {
                    "waypoints": waypoints,
                    "spacing_km": spacing_km,
                    "method": method,
                }
            },
            cache=self.cache,
        ).data
        # bathymetry is time-invariant; a catalog that nonetheless carries a time
        # axis on it just repeats the same field.
        for dim in [d for d in bathy.dims if d != ALONG_DIM and "time" in d]:
            bathy = bathy.isel({dim: 0}, drop=True)
        return _normalize_seafloor(bathy, what=f"{self.test_name!r} bathymetry")

    def map_locations(self, *, renderer: str = "matplotlib", **kwargs: Any):
        """Map where this comparison's data sits: the selection over the model domain.

        Parameters
        ----------
        renderer
            One of ``"matplotlib"`` (default, static) or ``"holoviews"``
            (interactive).
        **kwargs
            Plot options forwarded to
            :func:`ocean_metrics.plot.map_locations.map_locations` --
            ``domain``, ``extent``, ``title``, ``save``, ``tiles``,
            ``legend``, and the rest. See ``docs/guide/plot-styling.md``
            for the full list.

        From the request (``select``) and catalog metadata alone — nothing is
        opened, and this never aligns the comparison, so it costs the same
        whether :meth:`plot` has already run or not. Not :meth:`pointwise_metrics`,
        which computes per-cell metric maps of an already-scored comparison; this
        answers a different question — *where* the comparison looked, not what it
        found there. See :func:`ocean_metrics.plot.map_locations.map_locations`.
        """
        from ocean_metrics.plot.map_locations import map_locations as _map_locations

        return _map_locations(self, renderer=renderer, **kwargs)

    def save(
        self,
        project: str | None = None,
        *,
        stem: str | None = None,
        figure: bool = True,
        metrics: bool = True,
        renderer: str = "matplotlib",
        **plot_kwargs: Any,
    ) -> dict[str, Path]:
        """Write this comparison's figure and metrics row under ``output/<project>/``.

        Parameters
        ----------
        project
            Output project slug/directory name. ``None`` (default) uses
            ``"<test>_vs_<reference>"``.
        stem
            Base filename for the figure/metrics row. ``None`` (default)
            uses a slug of the variable name.
        figure
            Bool (default ``True``) -- whether to render and write the
            figure.
        metrics
            Bool (default ``True``) -- whether to write the metrics row.
        renderer
            One of ``"matplotlib"`` (default) or ``"holoviews"``.
        **plot_kwargs
            Forwarded to :meth:`plot` when ``figure=True``. See
            ``docs/guide/plot-styling.md`` for the full styling-kwargs
            list.

        The single-row counterpart of :meth:`ComparisonSet.save`; see there and
        :mod:`ocean_metrics.outputs` for the layout and why deliverables are kept out
        of the cache.
        """
        stem = stem or _variable_label(self.variable)[:24]
        return ComparisonSet([self]).save(
            project or f"{self.test_name}_vs_{self.reference_name}",
            stem=stem,
            figure=figure,
            metrics=metrics,
            renderer=renderer,
            **plot_kwargs,
        )

    def __repr__(self) -> str:
        scored = f" over {self.over}" if self.over else ""
        time = _display_time_title(self.select, self.aggregate)
        at_time = f" @ {time}" if time is not None else ""
        return (
            f"<Comparison {_variable_label(self.variable)[:24]} "
            f"{self.test_name} vs {self.reference_name} "
            f"@ {_depth_label(_display_depth(self.variable, self.select))}"
            f"{at_time}{scored}>"
        )


def _with_depth_origin(select: Any, depth_origin: dict[str, Any]) -> Any:
    """``select`` with ``depth_origin`` written into every lane that names none.

    A pair-spec gets it on both sides, a plain select -- shared by both lanes -- stays
    plain with the one key added (turning it into a pair-spec would change how the
    comparison routes it). A lane that already carries its own
    :data:`DEPTH_ORIGIN_KEY` keeps it.
    """

    def side(sel: dict[str, Any]) -> dict[str, Any]:
        if DEPTH_ORIGIN_KEY in sel:
            return sel
        return {**sel, DEPTH_ORIGIN_KEY: dict(depth_origin)}

    if is_pair_spec(select):
        return {"test": side(select["test"]), "reference": side(select["reference"])}
    return side(select)


def _identity_depth_frame(c) -> dict[str, Any] | None:
    """Return ``c``'s reference depth frame, or ``None`` (a stub, a failure)."""
    try:
        frame = c._reference_depth_frame()
        return None if frame is None else _frame_key(frame)
    except Exception:
        return None


def _canonical(obj: Any) -> str:
    """A dict-key-order-insensitive representation of ``obj``.

    Plain ``repr()`` treats ``{"test": "a", "reference": "b"}`` and ``{"reference":
    "b", "test": "a"}`` as different strings even though they are the same spec --
    which would let two logically-identical pair-spec comparisons escape
    :func:`_flatten`'s dedup (drawn twice, one atop the other) while
    :func:`ocean_metrics.cache.key_for`'s own ``json.dumps(..., sort_keys=True)``
    treats them as the same cache entry. Matching that canonicalization here keeps
    pooling's notion of "the same comparison" from disagreeing with the disk
    cache's. ``default=str`` is the same fallback ``key_for`` uses, for values
    ``json`` cannot serialize on its own (a ``slice`` in a ``select``, a numpy
    scalar); anything neither can handle falls back to plain ``repr``.
    """
    import json

    try:
        return json.dumps(obj, sort_keys=True, default=str)
    except TypeError:
        return repr(obj)


def _identity(c) -> tuple:
    """Return what makes two comparisons the same one: their whole specification.

    Built from the object's own attributes rather than from ``c._cache_key``, which
    hashes very nearly this but exists to name a zarr store — pooling has no business
    depending on the cache's format version or on what it deliberately leaves out.

    An object that carries no specification -- a suite's pooled metric row, which is
    all that is left of a comparison once its page is drawn -- says who it is with its
    own ``identity``; read off the attributes below, every such row would look like
    every other and all but the first would be dropped.
    """
    own = getattr(c, "identity", None)
    if own is not None:
        return own
    return (
        getattr(c, "test_name", None),
        getattr(c, "reference_name", None),
        _canonical(getattr(c, "variable", None)),
        _canonical(getattr(c, "select", None)),
        _canonical(getattr(c, "aggregate", None)),
        getattr(c, "method", None),
        getattr(c, "over", None),
        getattr(c, "time_method", None),
        getattr(c, "depth_method", None),
        getattr(c, "tolerance", None),
        getattr(c, "bin_anchor", None),
        # How the depths are referenced -- what was asked for, and the frame the
        # reference's catalog entry resolves to -- changes the pair; two comparisons
        # that differ only there must pool as two points, not dedup into one.
        _canonical(getattr(c, "depth_origin", None)),
        _canonical(_identity_depth_frame(c)),
        # A demeaned comparison and its raw twin must pool as two distinct points,
        # not dedup into one -- _flatten (below) drops anything with a repeated
        # identity, which is exactly wrong for the "raw + demeaned side by side"
        # workflow this option exists for.
        tuple(
            sorted(
                r for r, on in (getattr(c, "subtract_mean", None) or {}).items() if on
            )
        ),
        # Same reasoning as subtract_mean just above, for detide= -- a detided
        # comparison and its raw twin pool as two distinct points. Each lane's
        # cutoff (T) rides along too: two different detide={"T": ...} requests on
        # the same lane are two different comparisons, not the same one twice.
        tuple(
            sorted(
                (r, spec["T"])
                for r, spec in (getattr(c, "detide", None) or {}).items()
                if spec is not None
            )
        ),
    )


def _flatten(objs: Any) -> list[Comparison]:
    """Collect comparisons out of whatever shape they were handed in, dropping repeats.

    Accepts a :class:`Comparison`, a :class:`ComparisonSet`, a mapping of either, or any
    nesting of those, because "the comparisons I already have" is rarely one tidy list —
    it is a couple of ``compare()`` results and a one-off or two.

    Exact repeats are dropped rather than drawn twice: two sets built for different
    figures commonly share a pair (a nutrients fan-out and a depth fan-out both hold
    ``no3 @ surface``), and pooling them would put one marker exactly on top of another,
    add a duplicate key entry, and duplicate a row in :meth:`ComparisonSet.metrics`.
    """
    out: list[Comparison] = []
    seen: set[tuple] = set()
    dropped = 0

    def add(obj: Any) -> None:
        nonlocal dropped
        if isinstance(obj, ComparisonSet):
            for c in obj:
                add(c)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                add(v)
            return
        if hasattr(obj, "metrics") and hasattr(obj, "as_item"):
            key = _identity(obj)
            if key in seen:
                dropped += 1
                return
            seen.add(key)
            out.append(obj)
            return
        if isinstance(obj, str) or not hasattr(obj, "__iter__"):
            raise TypeError(
                f"expected comparisons, got {obj!r}. Pass a Comparison, a "
                "ComparisonSet (what compare() returns), a list of either, or a "
                "{name: comparisons} dict."
            )
        for item in obj:
            add(item)

    add(objs)
    if dropped:
        print(f"  pooled: dropped {dropped} duplicate comparison(s)")
    return out


#: Cap on how many "other-axis" slices :func:`_mean_lag1_along_dim` estimates a
#: lag-1 autocorrelation from -- a dense curvilinear grid can have hundreds of
#: thousands of rows/columns, and an n_eff weight only needs a representative
#: estimate, not every one of them. Slices are taken evenly spaced across the
#: full range so a subsample still represents the whole field, not one corner.
_MAX_LAG1_SLICES = 2000


def _mean_lag1_along_dim(da, dim: str) -> float | None:
    """Mean lag-1 autocorrelation of ``da`` along ``dim``, averaged across every
    other dimension it has -- e.g. a station's per-depth-level time lag-1, or a
    field's per-row along-longitude lag-1, each estimated once per "other axis"
    slice and reduced to one representative number.

    Used by :meth:`Comparison._n_eff` for the ``is_time_depth`` and grid
    branches, where a single ordered axis alone
    (:func:`~ocean_metrics.metrics.lag1_autocorr_along_index`) isn't the whole
    story -- the estimate should reflect the whole field, not one arbitrary
    slice of it. Returns ``None`` when ``dim`` isn't one of ``da``'s dimensions,
    or no slice yields a finite estimate (see
    :func:`~ocean_metrics.metrics.lag1_autocorr_along_index`'s own thresholds).
    """
    from ocean_metrics import metrics as _metrics

    if dim not in da.dims:
        return None
    other = [d for d in da.dims if d != dim]
    values = da.transpose(dim, *other).values if other else da.transpose(dim).values
    flat = values.reshape(values.shape[0], -1)
    n_slices = flat.shape[1]
    idx = (
        np.unique(np.linspace(0, n_slices - 1, _MAX_LAG1_SLICES).astype(int))
        if n_slices > _MAX_LAG1_SLICES
        else range(n_slices)
    )
    estimates = [
        r
        for j in idx
        if (r := _metrics.lag1_autocorr_along_index(flat[:, j])) is not None
    ]
    return float(np.mean(estimates)) if estimates else None


def _demean_label(spec: dict[str, bool] | None) -> str:
    """Spell a comparison's ``subtract_mean`` state as one short word or two.

    Shared by :data:`_LABEL_DIMS` (pooled auto-labels) and
    :meth:`Comparison.metrics` (the ``demeaned`` column, so ``color_by="demeaned"``
    can split a pool of raw and demeaned twins the same way any other label
    dimension can).
    """
    spec = spec or {}
    test, reference = spec.get("test", False), spec.get("reference", False)
    if test and reference:
        return "demeaned"
    if test:
        return "test demeaned"
    if reference:
        return "reference demeaned"
    return "raw"


def _detide_label(spec: dict[str, dict[str, Any] | None] | None) -> str:
    """Spell a comparison's ``detide`` state as one short word or two.

    Mirrors :func:`_demean_label` exactly (same four spellings, same "test"-then-
    "reference" precedence) -- shared by :data:`_LABEL_DIMS` and
    :meth:`Comparison.metrics`'s ``detided`` column, so ``color_by="detided"`` can
    split a pool of raw and detided twins the same way ``demeaned`` already can.
    """
    spec = spec or {}
    test, reference = spec.get("test"), spec.get("reference")
    if test and reference:
        return "detided"
    if test:
        return "test detided"
    if reference:
        return "reference detided"
    return "raw"


#: Dimensions a pooled label can be built from, in the order they are spelled, paired
#: with how to read each one off a comparison. The same seven a metrics record
#: carries, so ``color_by``/``marker_by`` can group by anything a label can name.
_LABEL_DIMS: tuple[tuple[str, Any], ...] = (
    ("variable", lambda c: _short_variable_label(c.variable)),
    (
        "depth",
        lambda c: _renamed(
            c, "depth", _depth_label(_display_depth(c.variable, c.select))
        ),
    ),
    (
        "time",
        lambda c: _renamed(
            c,
            "time",
            _time_label(t)
            if (t := _display_time(c.select)) is not None
            else "full record",
        ),
    ),
    ("test", lambda c: c.test_name),
    ("reference", lambda c: c.reference_name),
    ("demeaned", lambda c: _demean_label(getattr(c, "subtract_mean", None))),
    ("detided", lambda c: _detide_label(getattr(c, "detide", None))),
)


def _pooled_labels(comparisons: list[Comparison]) -> list[str]:
    """Name each point by what distinguishes it *within this pool*.

    :func:`compare` labels only what varies across its own fan-out, which is right for
    the set it built and wrong the moment that set is pooled with another: two calls
    that each fanned over depth both produce a point labelled ``surface``. So the same
    rule is applied again over the pooled comparisons, where the varying dimension may
    now be the model or the reference rather than the depth.

    Dimensions are added only while they are still doing work — in priority order, each
    kept only if it tells more points apart than the label already did, and stopped as
    soon as every point is distinct. Naming every varying dimension instead produces
    labels like ``nitrate 0 m woa23_nitrate_month07 woa23_nitrate_month01``, where the
    sources vary in lockstep with the variable and so say nothing the first word did not
    — and a legend of those is unreadable at any type size.

    With nothing varying — the same pair at the same depth, differing only in how it was
    aggregated — there is no dimension to name, and each comparison keeps the label it
    came with. Anything still colliding after that is suffixed rather than left
    ambiguous; a diagram with two points called the same thing is unreadable.
    """
    if not comparisons:
        return []

    def spell(dims) -> list[str]:
        return [" ".join(str(read(c)) for _, read in dims) for c in comparisons]

    chosen: list[tuple[str, Any]] = []
    apart = 1  # points the label currently tells apart; one label, one group
    for dim in _LABEL_DIMS:
        if apart == len(comparisons):
            break
        gain = len(set(spell([*chosen, dim])))
        if gain > apart:
            chosen.append(dim)
            apart = gain
    if not chosen:
        return [c.label or _short_variable_label(c.variable) for c in comparisons]
    labels = spell(chosen)

    counts: dict[str, int] = {}
    collided = False
    for i, lab in enumerate(labels):
        counts[lab] = counts.get(lab, 0) + 1
        if counts[lab] > 1:
            labels[i] = f"{lab} ({counts[lab]})"
            collided = True
    if collided:
        print(
            "  pooled: some comparisons differ only in something a label cannot name "
            "(aggregation, region); suffixed them to keep the points apart"
        )
    return labels


def _row_labels(
    comparisons: list[Comparison], skip: tuple[str, ...], levels: list[tuple]
) -> list[str]:
    """Name table rows so the ``skip`` fields' levels share one row.

    ``levels[i]`` is comparison ``i``'s value of each ``skip`` field, read from its
    metric record (the table's own view of season and depth).

    The comparisons of one row differ in the ``skip`` fields (season, depth), and often
    in incidental ways too: a pooled reference is called "pool of 22 reference sources"
    in one season and "pool of 20" in the next. So a dimension is named only while two
    comparisons would otherwise land in the same row *and* the same level -- the one
    cell a table can't hold twice -- not whenever it tells comparisons apart.
    """

    def spell(dims) -> list[str]:
        return [" ".join(str(read(c)) for _, read in dims) for c in comparisons]

    chosen: list[tuple[str, Any]] = [_LABEL_DIMS[0]]  # always name the variable
    for dim in _LABEL_DIMS[1:]:
        if len(set(zip(spell(chosen), levels))) == len(comparisons):
            break
        if dim[0] in skip:
            continue
        before = len(set(zip(spell(chosen), levels)))
        if len(set(zip(spell([*chosen, dim]), levels))) > before:
            chosen.append(dim)
    return spell(chosen)


def _named_labels(
    mapping: dict[str, Any],
) -> tuple[list[Comparison], list[str], list[str]]:
    """Label a ``{name: comparisons}`` pool by its keys rather than by a rule.

    Your key is what disambiguates across groups, so a group's members keep their own
    labels and get the key in front of them. A group of one is labelled with the key
    alone — ``{"run A": c}`` means the point is called ``run A``, not ``run A: no3``.

    The third return is each comparison's dict key on its own (the ``group`` a
    :func:`table` can pivot on), one per comparison.
    """
    comparisons: list[Comparison] = []
    labels: list[str] = []
    groups: list[str] = []
    for name, obj in mapping.items():
        members = _flatten(obj)
        for c in members:
            own = c.label or _short_variable_label(c.variable)
            labels.append(str(name) if len(members) == 1 else f"{name}: {own}")
            groups.append(str(name))
        comparisons += members
    return comparisons, labels, groups


#: Smallest share of an averaged group's timestamps that must hold data from at
#: least two members before :func:`_average_aligned` stops warning that the "average"
#: is mostly one member's own value (stations visited minutes apart share no
#: timestamp, so the pooled line just zigzags between them).
MIN_AVERAGE_TIME_OVERLAP = 0.5


def _warn_sparse_time_overlap(stacked: Any) -> None:
    """Warn when few of ``stacked``'s timestamps are shared by two or more members."""
    import warnings

    from ocean_metrics import _stacklevel, operators

    if "reference" not in stacked.data_vars or stacked.sizes["_average"] < 2:
        return
    ref = stacked["reference"]
    tdim = operators.resolve_dim(ref, "T")
    if tdim is None or tdim == "_average" or tdim not in ref.dims:
        return
    present = ref.notnull()
    other = [d for d in present.dims if d not in (tdim, "_average")]
    if other:
        present = present.any(other)
    members = present.sum("_average")
    n_any = int((members >= 1).sum())
    n_shared = int((members >= 2).sum())
    if n_any == 0 or n_shared / n_any >= MIN_AVERAGE_TIME_OVERLAP:
        return
    warnings.warn(
        f"average(): {n_any - n_shared} of {n_any} timestamps hold data from only "
        f'one of the {stacked.sizes["_average"]} members, so the "average" there '
        "is just that member's own value and the line will zigzag between them. "
        "Bin time first so the members share timestamps, e.g. "
        'aggregate={"time": {"resample": "1D", "reduce": "mean"}}.',
        stacklevel=_stacklevel.find(),
    )


def _poolable_members(aligned: list[Any]) -> list[Any]:
    """Make a group's aligned pairs stackable by ``xr.concat``.

    Products spell the same axis differently -- the SEANOE CTD moorings say ``TIME``
    and ``DEPTH`` where the discrete samples say ``time`` and ``depth`` -- and
    ``xr.concat`` lines members up by name, so without this it refuses ("'time' not
    present in all datasets") or, joining outer, would treat the two spellings as
    two separate axes. Each member's time/vertical axis is renamed to one shared
    name; the first member that has the axis sets it.

    Non-index coordinates only some members carry (``lat`` on one, ``LATITUDE`` on
    another) are dropped for the same reason -- concat cannot pool a coordinate
    that is missing from a member. Nothing is lost: the composite position is
    re-derived from every member afterward (:func:`_average_aligned`).
    """
    from ocean_metrics import operators

    for axis in ("T", "Z"):
        names = [operators.resolve_dim(ds["reference"], axis) for ds in aligned]
        target = next((n for n in names if n is not None), None)
        aligned = [
            ds.rename({n: target}) if n is not None and n != target else ds
            for ds, n in zip(aligned, names)
        ]
    shared = set.intersection(*(set(ds.coords) for ds in aligned))
    return [
        ds.drop_vars([c for c in ds.coords if c not in shared and c not in ds.dims])
        for ds in aligned
    ]


#: Longest "+"-joined source list an averaged comparison keeps as its name; past
#: this the legend would be mostly source names, so the name becomes a count.
MAX_POOLED_NAME_LENGTH = 40


def _pooled_name(names: list[str], role: str, *, how: str = "mean of") -> str:
    """Name an averaged group's test or reference lane for legends and titles.

    A few sources read fine joined (``"HV1+HV5"``); a dozen long catalog nicknames
    joined that way fill the legend, so past :data:`MAX_POOLED_NAME_LENGTH` the
    name is a count instead (``"mean of 12 reference sources"``). ``how`` is the
    count's opening words -- ``"pool of"`` for :meth:`ComparisonSet.pool`, whose
    group is a pile of samples, not a mean. The name is for display; the group's
    members keep their own source names.
    """
    unique = list(dict.fromkeys(names))
    joined = "+".join(unique)
    if len(unique) == 1 or len(joined) <= MAX_POOLED_NAME_LENGTH:
        return joined
    return f"{how} {len(unique)} {role} sources"


def _average_aligned(comps: list[Comparison]) -> Any:
    """Average a group of comparisons' aligned pairs into one composite dataset.

    Each ``aligned`` is an ``xr.Dataset`` whose data variables are always literally
    named ``test``/``reference``/``difference`` (see :meth:`Comparison.align`), so
    stacking them along a new axis and reducing keeps the lanes apart: ``test``
    averages only with ``test``, ``reference`` only with ``reference`` — the
    model/observation distinction is never mixed, only the group's members are
    pooled together. ``difference`` is recomputed afterward rather than averaged
    directly, mirroring the idiom in :meth:`Comparison._subtract_scalar_means`.

    ``join="outer"`` unions mismatched time/depth axes rather than requiring the
    group's members to share one exactly — a station sampled on different dates
    than its groupmate still contributes wherever it has data, via
    ``skipna=True``. A future xarray release changes ``concat``'s default join, so
    it is passed explicitly here rather than relied upon. When fewer than
    :data:`MIN_AVERAGE_TIME_OVERLAP` of the resulting timestamps hold data from two
    or more members (stations visited minutes apart share none), the "average" is
    really one member's value at each step, so a warning suggests binning time first.
    Members without a time axis are never checked. Members spelling the time or
    vertical axis differently (``TIME`` vs ``time``) are renamed to one name first,
    and coordinates only some members carry are dropped (:func:`_poolable_members`).
    Members must then share the same dimensions -- concat would otherwise broadcast
    a series across a profile's depths -- so a mixed group raises, naming each
    member's shape.
    """
    import numpy as np
    import xarray as xr

    from ocean_metrics.align import point_of

    members = _poolable_members([c.aligned for c in comps])
    dims = [tuple(sorted(m["reference"].dims)) for m in members]
    if len(set(dims)) > 1:
        shapes = "; ".join(f"{c.label}: ({', '.join(d)})" for c, d in zip(comps, dims))
        raise ValueError(
            "cannot average comparisons whose pairs have different dimensions -- "
            "xr.concat would copy a member's values along every axis it lacks "
            f"(a series repeated at each depth of a profile). Members: {shapes}. "
            "Group them so like pools with like (e.g. by=[..., 'depth']), or reduce "
            "them to the same shape first."
        )
    stacked = xr.concat(
        members,
        dim="_average",
        join="outer",
        combine_attrs="drop_conflicts",
    )
    _warn_sparse_time_overlap(stacked)
    avg = stacked.mean("_average", skipna=True, keep_attrs=True)
    if {"test", "reference"} <= set(avg.data_vars):
        attrs = avg["difference"].attrs if "difference" in avg else {}
        avg["difference"] = avg["test"] - avg["reference"]
        avg["difference"].attrs = attrs

    # Composite station position, when every member is itself a single-position
    # station (:func:`~ocean_metrics.align.point_of`, the same test
    # :attr:`Comparison.is_series`/:attr:`Comparison.is_profile` use). Concatenating
    # datasets whose scalar lon/lat coords differ makes them vary along
    # ``_average``, and reducing a data variable's dimension does not touch its
    # coordinates, so plain ``.mean()`` drops them — reattached here as the mean
    # position, or an averaged station would misclassify as a field, having lost
    # the one position that told :func:`point_of` it was a point at all. The
    # ``station_lon``/``station_lat`` attrs are set alongside for
    # :meth:`Comparison.metrics`/``map_metrics``, which read the position from
    # there rather than from the coordinate itself.
    points = [point_of(c.aligned["reference"]) for c in comps]
    if all(p is not None for p in points):
        lon = float(np.mean([p[0] for p in points]))
        lat = float(np.mean([p[1] for p in points]))
        avg = avg.assign_coords(lon=lon, lat=lat)
        avg.attrs["station_lon"] = lon
        avg.attrs["station_lat"] = lat
    return avg


def _pool_aligned(comps: list[Comparison]) -> Any:
    """Pool a group's matched pairs as *samples* into one composite dataset.

    The counterpart of :func:`_average_aligned`: where that averages members
    point by point (so each must share its axes, and the result has as many values
    as one member), this keeps every member's every valid pair as its own sample.
    Each member's aligned ``test``/``reference`` is flattened -- every dimension,
    whatever it is -- into one ``sample`` axis, only the pairs where **both**
    lanes are finite are kept, and the members are concatenated along it. The
    members need not share a shape (a 40-step series, a 12-level profile and a
    single value pool fine), nor any coordinate: every coordinate is dropped, since
    a sample's identity is not what the pooled metrics read. ``difference`` is
    recomputed from the pooled ``test - reference``, keeping the member's
    attributes (:func:`_average_aligned` does the same).

    Members spelling the time or vertical axis differently are first harmonized by
    :func:`_poolable_members` -- the same preparation the average gets -- though
    nothing here depends on the name once the axes are flattened. ``test`` and
    ``reference`` keep their own ``units`` attributes (conflicting ones are
    dropped, never silently picked).

    Raises ``ValueError`` when no member has a single pair finite in both lanes.
    """
    import xarray as xr

    members = _poolable_members([c.aligned for c in comps])
    pieces = []
    for member in members:
        test, reference = xr.broadcast(member["test"], member["reference"])
        dims = list(reference.dims)
        t = np.asarray(test.transpose(*dims).values, dtype=float).reshape(-1)
        r = np.asarray(reference.transpose(*dims).values, dtype=float).reshape(-1)
        good = np.isfinite(t) & np.isfinite(r)
        piece = xr.Dataset(
            {
                "test": ("sample", t[good], dict(member["test"].attrs)),
                "reference": ("sample", r[good], dict(member["reference"].attrs)),
            },
            attrs={
                k: v
                for k, v in member.attrs.items()
                if k not in ("station_lon", "station_lat", "scored_over")
            },
        )
        if piece.sizes["sample"]:
            pieces.append(piece)
    if not pieces:
        raise ValueError(
            "pool(): none of this group's comparisons has a pair valid in both the "
            "test and the reference, so there is nothing to score."
        )
    pooled = xr.concat(pieces, dim="sample", combine_attrs="drop_conflicts")
    attrs = next(
        (m["difference"].attrs for m in members if "difference" in m.data_vars), {}
    )
    pooled["difference"] = pooled["test"] - pooled["reference"]
    pooled["difference"].attrs = dict(attrs)
    return pooled


def _undrawable_message(what: str) -> str:
    """The error for drawing a comparison that has no axis left to draw along.

    Shared by a pooled comparison (:meth:`ComparisonSet.pool`) and an unpooled one
    whose pair reduced to one test value against one reference value, so the two
    say the same thing: a figure needs an axis, and the numbers are in ``.metrics()``.
    """
    if what == "pooled":
        return (
            "pooled comparisons are a pile of matched samples with no time or depth "
            "axis left to draw along -- use .metrics() for the table, or .target() "
            "/ .taylor() for the skill diagrams."
        )
    return (
        "this comparison reduced to one test value against one reference value, so "
        "there is no axis to draw along and no map to show -- the figure would be "
        "two dots. To keep the samples instead, fan the time axis into a subset "
        "with times={'seasons': [...]} (and pool them with .pool(by=[..., 'time']) "
        "for one score per season), or read the numbers from .metrics()."
    )


class ComparisonSet:
    """A set of comparisons: stacked rows in one figure, one tidy metrics table.

    Parameters
    ----------
    comparisons
        A :class:`Comparison`, any nesting of lists/tuples of them and/or
        other :class:`ComparisonSet` objects (flattened internally), or a
        ``{name: comparisons}`` dict whose keys become each member's label
        (mutually exclusive with ``labels=``).
    labels
        Optional list of per-comparison label overrides, one per flattened
        comparison, in order. ``None`` (default) uses each comparison's own
        ``label``. Not allowed together with a ``comparisons`` dict, whose
        keys already serve as labels.

    Also how comparisons you already have are pooled onto one summary diagram — the
    constructor takes any nesting of comparisons and sets, and ``+`` joins two sets:

        pooled = nutrients + depths        # relabelled by what varies across the pool
        om.ComparisonSet({"hindcast": a, "forecast": b})   # or name the groups
    """

    def __init__(
        self,
        comparisons: Any,
        *,
        labels: list[str] | None = None,
    ):
        if isinstance(comparisons, dict):
            if labels is not None:
                raise TypeError(
                    "pass either a {name: comparisons} dict or labels=, not both — "
                    "the dict's keys are already the labels"
                )
            self.comparisons, labels, self._groups = _named_labels(comparisons)
        else:
            self.comparisons = _flatten(comparisons)
            self._groups = None
        if labels is not None and len(labels) != len(self.comparisons):
            raise ValueError(
                f"labels has {len(labels)} entries for {len(self.comparisons)} "
                "comparisons — there must be one per comparison"
            )
        #: Per-comparison label overrides, or None to use each comparison's own.
        self.labels = list(labels) if labels is not None else None

    def __len__(self) -> int:
        return len(self.comparisons)

    def __iter__(self):
        return iter(self.comparisons)

    def __getitem__(self, i):
        return self.comparisons[i]

    #: Filter keys :meth:`sel` accepts -- every :data:`_LABEL_DIMS` dimension (the
    #: same ones :meth:`pool`/:meth:`average`/``color_by`` group by) plus the
    #: ``standard_name``/``source`` synonyms.
    _SEL_KEYS = (
        "variable",
        "standard_name",
        "source",
        "test",
        "reference",
        "depth",
        "time",
        "demeaned",
        "detided",
    )

    #: :meth:`sel` keys matched against a comparison's :data:`_LABEL_DIMS` label.
    _SEL_LABEL_KEYS = ("depth", "time", "demeaned", "detided")

    def sel(self, **filters: Any) -> ComparisonSet:
        """Narrow this set to members matching every filter, returning a new set.

        ``variable`` (alias ``standard_name``) matches through the vocabulary, so
        ``"temp"``, ``"temperature"`` and the CF standard_name all pick out the same
        comparisons (see :func:`_variable_matches`) -- and a broad name also picks out
        comparisons of any of its specific definitions: ``"mld"`` keeps every mixed
        layer depth, ``"mld_by_sigma_theta"`` only the sigma_theta ones. A calculated
        member (a ``{"calculate": "mld", ...}`` side) matches by the name it resolved
        to when it was aligned, which every member :func:`compare` returns has been.
        ``source``/``test`` (synonyms) match the **test** lane
        (:attr:`Comparison.test_name`); ``reference`` matches the **reference/obs**
        lane (:attr:`Comparison.reference_name`) -- the same lanes :meth:`plot`'s
        ``rows=``/``cols=`` facets by (see
        :func:`ocean_metrics.plot.series._group_key`). A value may be one spec or a
        list of them, matched as membership.

        In ``om.compare(reference=om.find(...), test="his", variables=[...])`` the
        stations are the *reference* lane and ``test`` is one constant model, so
        narrowing to one station is ``.sel(reference="HV1")`` -- ``source="HV1"``
        would look for it among the (single) test names and match nothing.

        ``depth``, ``time``, ``demeaned`` and ``detided`` match the label the
        comparison reads as on a diagram and in :meth:`metrics` (:data:`_LABEL_DIMS`),
        ignoring spaces and case -- so ``depth="0-5m"`` and ``depth="0-5 m"`` both pick
        out a 0-5 m band and ``time="mam"`` a spring season. A depth or time may also be
        given as the spec it was requested with (``depth={"min": 0, "max": 5}``,
        ``time={"season": "MAM"}``), which is spelled into its label first. This is how
        to narrow a :meth:`pool` over variable x depth x season to one layer.

        Every :class:`Comparison` in a :class:`ComparisonSet` is already aligned
        (:func:`compare` calls :meth:`Comparison.align` while fanning out), so this
        is a cheap filter over cached results, never a recomputation.

        Raises ``ValueError`` for an unrecognized filter key, or when nothing
        matches -- never returns an empty set, which would fail obscurely in
        :meth:`plot` instead of here.
        """
        for key in filters:
            if key not in self._SEL_KEYS:
                raise ValueError(
                    f"ComparisonSet.sel() does not know {key!r} -- pass one of "
                    f"{', '.join(self._SEL_KEYS)}."
                )

        readers = dict(_LABEL_DIMS)

        def norm(label: Any) -> str:
            return "".join(str(label).split()).casefold()

        def as_label(key: str, value: Any) -> str:
            if isinstance(value, str):
                return norm(value)
            if key == "depth":
                return norm(_depth_label(value))
            if key == "time":
                return norm(_time_label(value))
            return norm(value)

        def matches(c: Comparison) -> bool:
            for key, wanted in filters.items():
                choices = (
                    wanted if isinstance(wanted, (list, tuple, set)) else (wanted,)
                )
                if key in self._SEL_LABEL_KEYS:
                    have = norm(readers[key](c))
                    if not any(as_label(key, w) == have for w in choices):
                        return False
                elif key in ("variable", "standard_name"):
                    if not any(
                        _variable_matches(c.standard_name, c.variable, w)
                        for w in choices
                    ):
                        return False
                elif key in ("source", "test"):
                    if c.test_name not in choices:
                        return False
                elif c.reference_name not in choices:
                    return False
            return True

        kept_idx = [i for i, c in enumerate(self.comparisons) if matches(c)]
        if not kept_idx:
            present = {
                "variable": sorted(
                    {c.standard_name or str(c.variable) for c in self.comparisons}
                ),
                "source": sorted({c.test_name for c in self.comparisons}),
                "reference": sorted({c.reference_name for c in self.comparisons}),
                **{
                    k: sorted({str(readers[k](c)) for c in self.comparisons})
                    for k in self._SEL_LABEL_KEYS
                },
            }
            group_of = {
                "variable": "variable",
                "standard_name": "variable",
                "source": "source",
                "test": "source",
                "reference": "reference",
                **{k: k for k in self._SEL_LABEL_KEYS},
            }
            detail = "; ".join(
                f"{k}={v!r} (have: {', '.join(present[group_of[k]])})"
                for k, v in filters.items()
            )
            raise ValueError(f"no comparisons match {detail}")
        kept = [self.comparisons[i] for i in kept_idx]
        new_labels = (
            [self.labels[i] for i in kept_idx] if self.labels is not None else None
        )
        return ComparisonSet(kept, labels=new_labels)

    def __add__(self, other: Any) -> ComparisonSet:
        """Pool two sets into one, relabelled by what varies across the pool.

        List-like ``+``, because a set is a container (it has ``__len__``, ``__iter__``
        and ``__getitem__``) — nothing here is added to anything numerically. Combining
        *variables* is a different operation with its own spelling; see
        :mod:`ocean_metrics.operators`.
        """
        pooled = _flatten([self.comparisons, other])
        return ComparisonSet(pooled, labels=_pooled_labels(pooled))

    def _label_for(self, i: int) -> Any:
        """Return this set's label for comparison ``i``: its override, else the own one.

        Overriding here rather than writing onto the comparison is the whole reason
        pooling is safe to do with objects you already have: a comparison pooled into a
        summary keeps the label its own set draws as a row label and its own movie draws
        as a frame label.
        """
        if self.labels is not None:
            return self.labels[i]
        return self.comparisons[i].label

    def metrics(self):
        """Return every comparison's metrics as a tidy DataFrame (one row each)."""
        import pandas as pd

        return pd.DataFrame([c.metrics() for c in self.comparisons])

    def table(
        self,
        *,
        metrics: tuple[str, ...] | list[str] = (
            "bias",
            "rmse",
            "crmsd",
            "corr",
            "sigma_ratio",
            "n",
        ),
        rows: str = "label",
        cols: str | None = None,
        split: dict[str, str] | None = None,
        join: dict[str, str] | None = None,
        join_labels: dict[str, list[str]] | None = None,
        split_all: str | None = None,
        layout: str = "rows",
        headers: dict[str, str] | None = None,
        units: bool = True,
        round: bool = True,
        info: dict[str, dict[str, str]] | None = None,
        notes: dict[str, str] | None = None,
        auto_notes: Any = True,
        save: str | Path | None = None,
    ):
        """Return selected metrics as a publication-style metrics table.

        The result is a :class:`~ocean_metrics.table.MetricsTable`.

        The set's metric records (:meth:`metrics`) pivoted into a table of *chosen*
        metrics instead of every column: the same records and pivot
        :meth:`portrait` draws, written as numbers. See :func:`table` for every
        parameter, and :mod:`ocean_metrics.table` for what the result can write
        (notebook HTML, plain text, Markdown, LaTeX, CSV).

        Rows are the pooled/dict/``labels=`` names this set draws (``rows="label"``),
        or any record field; ``cols=`` pivots a second field across the metrics.
        ``split={"bias": "time"}`` breaks a metric out by the levels of a field
        (seasons, from a ``compare(times={"seasons": [...]})`` set pooled with the
        whole-record set); ``join={"rmse": "depth"}`` puts those levels in one cell
        (``0.91 / 0.85``). ``split_all="Mar–Nov"`` adds the whole-record value of each
        split metric as one more line (or column) after the levels.
        """
        from ocean_metrics.table import build_table

        return build_table(
            self,
            metrics=metrics,
            rows=rows,
            cols=cols,
            split=split,
            join=join,
            join_labels=join_labels,
            split_all=split_all,
            layout=layout,
            headers=headers,
            units=units,
            round=round,
            info=info,
            notes=notes,
            auto_notes=auto_notes,
            save=save,
        )

    def write_metrics(self, out_dir: str | Path, stem: str = "metrics") -> Path:
        """Write the tidy metrics table to ``<out_dir>/metrics/<stem>.csv``.

        Parameters
        ----------
        out_dir
            Directory (str or :class:`~pathlib.Path`) under which
            ``metrics/<stem>.csv`` is written; created if missing.
        stem
            Base filename, without extension (default ``"metrics"``).
        """
        from ocean_metrics import metrics as _metrics

        return _metrics.write(
            [c.metrics() for c in self.comparisons], out_dir, stem=stem
        )

    def save(
        self,
        project: str | None = None,
        *,
        stem: str = "comparison",
        figure: bool = True,
        metrics: bool = True,
        renderer: str = "matplotlib",
        **plot_kwargs: Any,
    ) -> dict[str, Path]:
        """Write this set's figure and metrics table under ``output/<project>/``.

        Deliverables, not cache — see :mod:`ocean_metrics.outputs` for why they are
        kept apart. Returns the paths written, keyed ``"figure"``/``"metrics"``.

        ``project`` defaults to a slug of the first comparison's ``test vs
        reference``. Extra keyword arguments are forwarded to the renderer, so the
        styling knobs in ``docs/guide/plot-styling.md`` all work here too.
        """
        from ocean_metrics import outputs

        if not self.comparisons:
            raise ValueError("nothing to save: this set has no comparisons")
        first = self.comparisons[0]
        project = project or f"{first.test_name}_vs_{first.reference_name}"

        written: dict[str, Path] = {}
        if metrics:
            written["metrics"] = self.write_metrics(
                outputs.project_dir(project), stem=stem
            )
        if figure:
            fig_path = outputs.figures_dir(project) / f"{stem}.png"
            self.plot(renderer=renderer, save=fig_path, **plot_kwargs)
            written["figure"] = fig_path
        return written

    def _items(self) -> list[dict[str, Any]]:
        """Spec items for every comparison in the set."""
        # two sources that read alike keep their own names, across the whole figure
        readable = _source_label_map(
            n for c in self.comparisons for n in (c.test_name, c.reference_name)
        )
        items = []
        for i, c in enumerate(self.comparisons):
            label = self._label_for(i)
            item = {**c.as_item(), "label": label, "row_label": label}
            item["labels"] = (
                readable[str(c.test_name)],
                readable[str(c.reference_name)],
            )
            items.append(item)
        return items

    def _metric_items(self, labels: list[str] | None = None) -> list[dict[str, Any]]:
        """Spec items carrying only what a summary diagram reads: metrics, a label,
        the reference's units, and the statistic those units describe.

        The summary families are the one place :meth:`_items` is more than is needed and
        the extra costs real work: for a set scored ``over`` an axis, ``as_item`` builds
        a metric map per comparison (:meth:`Comparison.pointwise_metrics`) that a Taylor
        or target point never looks at. Both renderers take exactly ``metrics``,
        ``label``, ``units``, and ``statistic`` off these items — see
        ``matplotlib_renderer._Record`` and the interactive target — so this is the
        whole contract, not a subset of it. ``units`` mirrors
        :meth:`Comparison.as_item`, defensively: a hand-built comparison (see
        ``test_pooling``) has no ``aligned`` to read it from and gets ``None`` instead,
        which the absolute-axes diagrams already treat as "unknown". ``statistic``
        rides along because the units of an aggregated spread are the machine spelling
        (``(mmol/m^3)^2``) and the renderers need to know to print them readably
        (``(mmol/m³)²``).

        ``labels``, given, overrides the point text one-for-one in comparison order —
        the last word on what a diagram calls each point, applied here rather than
        stored, so it never has to survive a later ``+``/:func:`summary` re-pool the
        way a stored override would. A bare string is refused: that is almost always a
        display-mode value (``"legend"``/``"annotate"``/``"grid"``) meant for
        ``legend_style=`` on the diagram call, not a list of point names.
        """
        if isinstance(labels, str):
            raise ValueError(
                f"labels={labels!r} looks like a display mode, not point text — "
                "labels= now takes one string per point (e.g. "
                '["run A", "run B"]); for the legend/annotate/grid display mode use '
                "legend_style= instead."
            )
        if labels is not None and len(labels) != len(self.comparisons):
            raise ValueError(
                f"labels has {len(labels)} entries for {len(self.comparisons)} "
                "comparisons — there must be one per comparison"
            )
        from ocean_metrics.plot._statistic import statistic_of

        items = []
        for i, c in enumerate(self.comparisons):
            aligned = getattr(c, "aligned", None)
            units = (
                aligned["reference"].attrs.get("units") if aligned is not None else None
            )
            statistic = (
                statistic_of(aligned)
                if aligned is not None
                else getattr(c, "statistic", None)
            )
            label = labels[i] if labels is not None else self._label_for(i)
            items.append(
                {
                    "metrics": c.metrics(),
                    "label": label,
                    "units": units,
                    "statistic": statistic,
                }
            )
        return items

    @graft_plot_options()
    def plot(
        self,
        *,
        renderer: str = "matplotlib",
        contours: Any = None,
        casts: Any = None,
        bathymetry: Any = None,
        cast_fill: bool | None = None,
        **kwargs: Any,
    ):
        """Render all comparisons as stacked rows in one figure.

        Parameters
        ----------
        renderer
            One of ``"matplotlib"`` (default, static) or ``"holoviews"``
            (interactive).
        contours
            Sections and maps. A :class:`ComparisonSet` (or a list of comparisons)
            of the same length, paired with this set's rows by position, drawn as
            contour lines over each row's test and reference panels -- see
            :meth:`Comparison.plot`. ``contours=True`` draws this set's own lines.
        casts
            Sections only. Cast marks for every row -- see :meth:`Comparison.plot`
            (a list or dict of labels applies to each row's casts).
        bathymetry
            Sections only. The seafloor under every row -- see
            :meth:`Comparison.plot`.
        cast_fill
            Sections built from casts only. Fills between every row's casts for
            drawing -- see :meth:`Comparison.plot`.
        **kwargs
            Plot options forwarded to the renderer: option families such as
            ``color_by``, ``marker_by``, ``labels``, ``title``, ``domain``,
            ``robust``, ``figsize``, ``save``, and the ``*_kwargs`` styling
            dicts. See ``docs/guide/plot-styling.md`` for the full list.

        A set whose comparisons were scored ``over`` an axis has metric maps rather than
        an aligned trio per row, so it draws the ``skill_map`` family instead: metrics
        across the columns, comparisons down the rows, exactly as ``field_grid`` stacks
        rows for the unscored case.

        Map and section grids also take ``panels="difference"`` -- only each
        comparison's difference panel, titled by its label, on one shared symmetric
        colorbar -- with ``ncols=N`` to wrap those panels into N columns (rows of years
        against columns of seasons, say), and ``diff_quantile=q`` (a fraction, default
        0.98; ``robust=`` sets it too when it is not given) for the share of
        ``|difference|`` the difference limits span. The default ``panels="all"`` is the
        ``test | reference | difference`` row per comparison.
        """
        from ocean_metrics.plot.registry import render
        from ocean_metrics.plot.spec import PlotSpec

        if not self.comparisons:
            raise ValueError(
                "no comparisons to plot: every pair was skipped. See the "
                "'skipped ...' lines compare() printed for why each one was "
                "dropped -- typically the reference not actually offering the "
                "requested variable (its catalog metadata lists them under "
                "'variables') or a real-but-missing time/depth in that source."
            )
        for c in self.comparisons:
            c._require_drawable()
        items = self._items()
        if contours is True:
            contours = self
        if contours is not None and contours is not False:
            from ocean_metrics._overlay import comparison_contour, contour_members

            overlays = contour_members(
                contours, len(self.comparisons), kind="comparison"
            )
            items = [
                {**item, **comparison_contour(overlay, plotted=c)}
                for item, overlay, c in zip(
                    items, overlays, self.comparisons, strict=True
                )
            ]
        # {} for anything but a section row, so other families never see the keys
        items = [
            {**item, **_section_extras(c, casts, bathymetry, cast_fill)}
            for item, c in zip(items, self.comparisons, strict=True)
        ]
        first = self.comparisons[0]
        families = {c.family for c in self.comparisons}
        if len(families) > 1:
            # Each family is a different figure -- a metric per panel, lines on one time
            # axis, or test | reference | difference -- so there is nothing to draw that
            # is all of them. Naming which comparison went which way is the point: the
            # usual cause is one reference in the set being a station, the rest grids.
            detail = ", ".join(
                f"{c.label or c.test_name + ' vs ' + c.reference_name}:"
                f" {c.family_reason}"
                for c in self.comparisons
            )
            raise ValueError(
                f"this set mixes {sorted(families)}, which are different figures — "
                f"{detail}. Plot them separately."
            )
        family = families.pop()
        # A set of exactly one comparison *is* that comparison: draw it as a single
        # titled row (variable · depth · time up top), not a one-row grid whose only
        # identity is a rotated left-edge row label. The grid is what more than one
        # comparison needs; one does not. (panels="difference" is a grid option: its
        # one panel is drawn by the grid.)
        single_row = (
            family == "field_row"
            and len(self.comparisons) == 1
            and kwargs.get("panels") != "difference"
        )
        stacked = len(self.comparisons) > 1 and family in (
            "field_row",
            "time_depth",
            "section_row",
        )
        # A stacked grid's rows each carry their own (test, reference) pair, and a
        # top-level ``labels=`` now overrides them all, so injecting row 0's pair here
        # would retitle every row after it. Left out, the rows title themselves; the
        # user's own ``labels=`` still passes straight through.
        if not stacked and family in (
            "field_row",
            "field_grid",
            "series",
            "section_row",
            "profile",
            "time_depth",
        ):
            readable = _source_label_map(
                n for c in self.comparisons for n in (c.test_name, c.reference_name)
            )
            pair = (readable[str(first.test_name)], readable[str(first.reference_name)])
            kwargs.setdefault("labels", pair)
        if (
            family not in ("series", "section_row", "profile", "time_depth")
            and "domain" not in kwargs
        ):
            # Outlines the first row's test (model) true grid shape (or its bbox,
            # lacking one); rows sharing one test source (the common case) all get the
            # same outline. Pass domain=None to suppress, or your own bbox/ring if rows
            # mix test sources with different domains.
            convention = first.aligned.attrs.get("lon_convention")
            outline = _outline_of(first.test_name, convention)
            kwargs["domain"] = (
                outline if outline is not None else _domain_of(first.test_name)
            )
        # A set of more than one time_depth comparison stacks as a grid (one
        # test | reference | difference row per station), the same way field_row
        # stacks as field_grid -- the render family stays "time_depth_row" and the
        # renderer dispatches on the item count, mirroring the single-source
        # time_depth family's own single/grid switch. A set of more than one section
        # comparison stacks the same way -- the render family stays "section_row" and
        # the renderer branches on the item count, one test | reference | difference
        # row per comparison.
        # field_row is one comparison's family; a set of *more than one* stacks as a
        # grid. A lone comparison keeps field_row and its single-row title.
        family = "field_grid" if family == "field_row" and not single_row else family
        # self.family (and so this set's shared family) reads "time_depth" for the
        # same reason Comparison.plot's own docstring gives -- translated to the
        # distinct "time_depth_row" render family only here, at the point a plot is
        # actually built. One comparison draws the same single row Comparison.plot
        # draws; more than one is stacked into a grid by the renderer itself (see
        # the comment above), the same split field_row/field_grid makes.
        family = "time_depth_row" if family == "time_depth" else family
        return render(
            PlotSpec(family=family, items=items, options=kwargs),
            renderer=renderer,
        )

    @graft_plot_options()
    def movie(self, *, renderer: str = "matplotlib", **kwargs: Any):
        """Play the set's comparisons as movie frames rather than stacking them as rows.

        Parameters
        ----------
        renderer
            One of ``"matplotlib"`` (default, static ``.mp4``/``.gif``) or
            ``"holoviews"`` (interactive, a slider).
        **kwargs
            Plot options forwarded to the renderer: ``save`` (filename; its
            extension picks the format), plus the same option families as
            :meth:`plot` (``labels``, ``title``, ``domain``, ``robust``,
            ``figsize``, the ``*_kwargs`` styling dicts). See
            ``docs/guide/plot-styling.md`` for the full list.

        The same items :meth:`plot` lays out down the page, animated instead: one
        ``test | reference | difference`` row, redrawn per comparison, with each
        comparison's own label as the frame label and its own metrics in the corner box.
        So a set that reads as a small multiple statically reads as a movie here, and
        both are the same set — nothing is re-prepared.

        ``save`` names the file and its extension picks the format: ``.mp4`` (needs
        ffmpeg) or ``.gif`` (needs nothing extra) statically, ``.html`` with
        ``renderer="holoviews"``, where the frames go on a slider instead. See
        :func:`ocean_metrics.plot.matplotlib_renderer.field_movie`.

        Ordering is the set's own order, which for a :func:`compare` fan-out is the
        order the fan produced. That is what you want when one thing varies across the
        set (a depth, a time, a run) and is meaningless when several do — a movie whose
        frames step through both variable *and* depth is not a movie of either.
        """
        from ocean_metrics.plot.registry import render
        from ocean_metrics.plot.spec import PlotSpec

        if not self.comparisons:
            raise ValueError(
                "no comparisons to animate: every pair was skipped. See the "
                "'skipped ...' lines compare() printed for why each one was "
                "dropped."
            )
        series = [c for c in self.comparisons if c.is_series]
        if series:
            raise ValueError(
                f"{len(series)} of these comparisons are time series, which have no "
                "frames to play: their time axis is already the x axis of the figure. "
                "Use .plot() — a movie of a line plot would be one line drawn over and "
                "over."
            )
        profiles = [c for c in self.comparisons if c.is_profile]
        if profiles:
            raise ValueError(
                f"{len(profiles)} of these comparisons are vertical profiles, which "
                "have no frames to play yet: their depth axis is already the y axis "
                "of the figure, and time-animated profiles are a follow-up. Use "
                ".plot() instead."
            )
        time_depths = [c for c in self.comparisons if c.is_time_depth]
        if time_depths:
            raise ValueError(
                f"{len(time_depths)} of these comparisons pool a station's time and "
                "depth axes into one point each, which has no further axis left to "
                "step through as frames. Use .plot() (or .metrics() for the "
                "numbers) instead."
            )
        sections = [c for c in self.comparisons if c.is_section]
        if sections:
            raise ValueError(
                f"{len(sections)} of these comparisons are vertical sections, "
                "which have no frames to play here: the axis a movie would step "
                "through is already reduced (time-animated sections are a "
                "follow-up, not yet built). Use .plot() instead."
            )
        first = self.comparisons[0]
        # a row label (drawn rotated at a grid row's left edge) and a frame label (drawn
        # in the panel, changing as the movie plays) are the same identity in two
        # places, so the movie reads it from the same c.label the grid does
        frames = [
            {**item, "frame_label": item.get("row_label")} for item in self._items()
        ]
        if "domain" not in kwargs:
            convention = first.aligned.attrs.get("lon_convention")
            outline = _outline_of(first.test_name, convention)
            kwargs["domain"] = (
                outline if outline is not None else _domain_of(first.test_name)
            )
        return render(
            PlotSpec(family="field_movie", items=frames, options=kwargs),
            renderer=renderer,
        )

    @graft_from("plot/summary.py", "taylor", label="ocean_metrics.plot.summary.taylor")
    def taylor(
        self,
        *,
        labels: list[str] | None = None,
        renderer: str = "matplotlib",
        **kwargs: Any,
    ):
        """Taylor diagram of the set (correlation + variability; blind to bias).

        Parameters
        ----------
        labels
            Optional list of str, one per comparison in this set's order,
            naming each point -- overriding what it would otherwise be
            called (its own label, a pooled ``+`` name, or a named-group
            key). Raises if the length doesn't match. Applied here, at draw
            time, rather than stored on the set, so it is exactly what shows
            up on this diagram regardless of how the set was pooled.
        renderer
            One of ``"matplotlib"`` (default, static) or ``"holoviews"``
            (interactive).
        **kwargs
            Plot options forwarded to the renderer: ``color_by``,
            ``marker_by``, ``legend_style``, ``title``, ``save``, and the
            ``*_kwargs`` styling dicts; ``arrows`` (``True``, or a field name
            such as ``"time"`` -- e.g. from :func:`compare`'s ``times=`` fan)
            connects each run's time-ordered points with an arrow, hollow at
            the start. See ``docs/guide/plot-styling.md`` for the full
            list.
        """
        from ocean_metrics.plot.registry import render
        from ocean_metrics.plot.spec import PlotSpec

        return render(
            PlotSpec(
                family="taylor", items=self._metric_items(labels=labels), options=kwargs
            ),
            renderer=renderer,
        )

    @graft_from("plot/summary.py", "target", label="ocean_metrics.plot.summary.target")
    def target(
        self,
        *,
        labels: list[str] | None = None,
        renderer: str = "matplotlib",
        **kwargs: Any,
    ):
        """Target diagram of the set (bias vs signed centred RMSD).

        Parameters
        ----------
        labels
            Optional list of str, one per comparison in this set's order,
            naming each point -- see :meth:`taylor`'s ``labels`` for the full
            explanation.
        renderer
            One of ``"matplotlib"`` (default, static) or ``"holoviews"``
            (interactive).
        **kwargs
            Plot options forwarded to the renderer: ``color_by``,
            ``marker_by``, ``legend_style``, ``title``, ``save``, and the
            ``*_kwargs`` styling dicts; ``arrows`` (``True``, or a field name
            such as ``"time"``) connects each run's time-ordered points with
            an arrow, hollow at the start. See
            ``docs/guide/plot-styling.md`` for the full list.
        """
        from ocean_metrics.plot.registry import render
        from ocean_metrics.plot.spec import PlotSpec

        return render(
            PlotSpec(
                family="target", items=self._metric_items(labels=labels), options=kwargs
            ),
            renderer=renderer,
        )

    # `paired` (the function this forwards to) delegates its own prose to `taylor`
    # for the options they share and adds only a little of its own -- so those two
    # are the actual sources of truth for what a caller can pass here, not `paired`
    # itself. Order matters: `target`'s docstring says "see taylor's docstring",
    # so taylor's is grafted first.
    @graft_from("plot/summary.py", "target", label="ocean_metrics.plot.summary.target")
    @graft_from("plot/summary.py", "taylor", label="ocean_metrics.plot.summary.taylor")
    def summary(
        self,
        *,
        labels: list[str] | None = None,
        renderer: str = "matplotlib",
        **kwargs: Any,
    ):
        """Taylor and Target side by side for the whole set.

        Parameters
        ----------
        labels
            Optional list of str, one per comparison in this set's order,
            naming each point on **both** panels -- see :meth:`taylor`'s
            ``labels`` for the full explanation.
        renderer
            One of ``"matplotlib"`` (default, static) or ``"holoviews"``
            (interactive).
        **kwargs
            Plot options forwarded to the renderer, shared by both panels:
            the same ``color_by``/``marker_by``/``legend_style``/``title``/
            ``save``/``arrows``/``*_kwargs`` families as :meth:`taylor`/
            :meth:`target`. See ``docs/guide/plot-styling.md`` for the
            full list.
        """
        from ocean_metrics.plot.registry import render
        from ocean_metrics.plot.spec import PlotSpec

        return render(
            PlotSpec(
                family="paired", items=self._metric_items(labels=labels), options=kwargs
            ),
            renderer=renderer,
        )

    @graft_from(
        "plot/portrait.py", "portrait", label="ocean_metrics.plot.portrait.portrait"
    )
    def portrait(self, *, renderer: str = "matplotlib", **kwargs: Any):
        """Heatmap scoreboard of the set's metrics.

        Parameters
        ----------
        renderer
            One of ``"matplotlib"`` (default, static) or ``"holoviews"``
            (interactive).
        **kwargs
            Forwarded to :func:`ocean_metrics.plot.portrait.portrait`:
            ``row_by``/``col_by`` (metric-record fields naming the axes,
            default ``"variable"``/``"test"``), ``metric_names``,
            ``annotate``, ``title``, ``save``, and the ``*_kwargs`` styling
            dicts. See ``docs/guide/plot-styling.md`` for the full list.

        See :func:`ocean_metrics.plot.portrait.portrait`. The scoreboard counterpart to
        :meth:`taylor`/:meth:`target`: rows and columns named by two metric-record
        fields (``variable``/``test`` by default), each cell one metric's value.
        Reads the same records as :meth:`taylor`/:meth:`target`/:meth:`summary`, so it
        pools the same way and shares their colour policy
        (:func:`ocean_metrics.colormaps.metric_colors`).
        """
        from ocean_metrics.plot.registry import render
        from ocean_metrics.plot.spec import PlotSpec

        return render(
            PlotSpec(family="portrait", items=self._metric_items(), options=kwargs),
            renderer=renderer,
        )

    @graft_from(
        "plot/metrics_series.py",
        "metrics_series",
        label="ocean_metrics.plot.metrics_series.metrics_series",
    )
    def metrics_series(
        self,
        *,
        metrics: str | tuple[str, ...] = ("rmse", "bias"),
        color_by: str | None = "variable",
        rows: str = "metric",
        labels: list[str] | None = None,
        renderer: str = "matplotlib",
        **kwargs: Any,
    ):
        """Skill metrics as lines against time, for a ``compare(..., times=...)`` set.

        One comparison per time bin, each metric record carrying its bin's ``time``:
        ``om.compare(..., times={"resample": "1MS", "reduce": "mean"})`` gives monthly
        RMSE and bias through a simulation. A set whose comparisons carry no time
        raises, naming ``times=``.

        Parameters
        ----------
        metrics
            Metric name or names, one panel each (default ``("rmse", "bias")``).
        color_by
            Metric-record field that splits the lines (default ``"variable"``);
            ``marker_by=`` splits them further by marker shape.
        rows
            ``"metric"`` (default) stacks one panel per metric, sharing the time axis,
            splitting a metric into one panel per distinct unit when variables have
            different units; ``"variable"`` is the transpose, one row per variable and
            one column per metric.
        labels
            Optional list of str, one per comparison, naming each -- see
            :meth:`taylor`'s ``labels``; useful with ``color_by="label"``.
        renderer
            One of ``"matplotlib"`` (default, static; returns a Figure) or
            ``"holoviews"`` (interactive; returns a holoviews Layout/Overlay).
        **kwargs
            Plot options forwarded to the renderer: ``marker_by``, ``colors``,
            ``groups``, ``level_labels``, ``title``, ``figsize``, ``size``, ``zoom``,
            ``font_scale``, ``save``. See ``docs/guide/plot-styling.md``.
        """
        from ocean_metrics.plot.registry import render
        from ocean_metrics.plot.spec import PlotSpec

        return render(
            PlotSpec(
                family="metrics_series",
                items=self._metric_items(labels=labels),
                options={
                    "metrics": metrics,
                    "color_by": color_by,
                    "rows": rows,
                    **kwargs,
                },
            ),
            renderer=renderer,
        )

    @graft_from(
        "plot/map_metrics.py",
        "map_metrics",
        label="ocean_metrics.plot.map_metrics.map_metrics",
    )
    def map_metrics(self, *, renderer: str = "matplotlib", **kwargs: Any):
        """Interpolate this set's per-station metrics onto a map, one panel each.

        Parameters
        ----------
        renderer
            One of ``"matplotlib"`` (default, static) or ``"holoviews"``
            (interactive).
        **kwargs
            Forwarded to :func:`ocean_metrics.plot.map_metrics.map_metrics`:
            ``metrics``, ``test``, ``grid`` (``"model"``/``"regular"``),
            ``method`` (``"spline"``/``"nearest"``/``"knn"``/``"linear"``/
            ``"cubic"``), ``block_spacing``, ``extent``, ``rows``, and the
            rest -- see the bullet list below and
            ``docs/guide/plot-styling.md``.

        Every comparison in the set should be a single-position station — a place
        through time (a mooring, :attr:`Comparison.is_series`), through depth (a
        CTD cast, :attr:`Comparison.is_profile`), or through both (a
        ``timeSeriesProfile`` mooring, :attr:`Comparison.is_time_depth`), each
        scored full-column/full-record to one number per metric — anything else
        (a gridded field or a section) is skipped with a warning, since it has no
        single position to plot.

        ``renderer`` and ``**kwargs`` are forwarded to
        :func:`ocean_metrics.plot.map_metrics.map_metrics`, which this delegates to
        and whose docstring is the full reference for each:

        * ``metrics=("bias", "corr", ...)`` — which registered metrics to draw, one
          panel each. Default: ``bias``, ``crmsd``, ``corr``, ``sigma_ratio`` (the
          same quantities a Taylor/target diagram plots).
        * ``test="<model_name>"`` — the source whose grid to interpolate onto;
          read automatically off this set (with a warning if it mixes test
          sources), so rarely needed here.
        * ``grid="model"`` (default, a real ocean mask from ``test``'s own grid) or
          ``"regular"`` (a plain lon/lat grid, no model file needed).
        * ``method="spline"`` (default, smooth, can invent a gradient across a
          barrier), ``"nearest"`` (Voronoi tiles, hard-edged), ``"knn"`` (mean of
          ``knn_k`` neighbours), ``"linear"``/``"cubic"`` (faceted, NaN outside the
          stations' convex hull) — the interpolator.
        * ``block_spacing=<metres>`` — pool a dense station cluster to its median
          before fitting, so it cannot dominate a sparser region by outnumbering it.
        * ``extent="tight"`` — crop the view to the drawn surface (or pass a
          ``(lon_min, lon_max, lat_min, lat_max)`` window); default frames the whole
          grid, which for a small cluster leaves a lot of empty ocean.
        * ``rows={"DJF": winter_set, ...}`` — one row per entry instead of one
          figure, e.g. a seasonal facet.
        * ``renderer="matplotlib"`` (default) or ``"holoviews"``.
        * any other ``skill_map`` styling option (``docs/guide/plot-styling.md``).

        See the module docstring there for what this cannot do (route an
        interpolated surface around land).
        """
        from ocean_metrics.plot.map_metrics import map_metrics as _map_metrics

        return _map_metrics(self, renderer=renderer, **kwargs)

    def average(self, by: str | list[str] = "variable") -> ComparisonSet:
        """Average comparisons across whatever ``by`` does not hold fixed.

        Parameters
        ----------
        by
            A dimension name, or list of them, naming what to group by before
            averaging: one of ``"variable"`` (default), ``"depth"``,
            ``"time"``, ``"test"``, ``"reference"``, ``"demeaned"``,
            ``"detided"`` -- see :data:`_LABEL_DIMS`.

        ``compare(reference=["HV1", "HV5"], variables=[...])`` fans out one
        comparison per station per variable, kept independent so each station's own
        skill is visible. This pools stations back together — the opposite move —
        grouping by ``by`` (default ``"variable"``, so every station sampling the
        same variable becomes one composite series) and averaging each group's
        aligned pair into a single synthetic comparison, returned in a new
        :class:`ComparisonSet` usable exactly like any other (``.plot()``,
        ``.taylor()``, ``.metrics()``, ``.save()``, ...).

        ``test`` and ``reference`` are averaged separately, never together — each
        aligned pair's ``test``/``reference`` data variables are reduced
        independently, so the model and the observations stay apart; only
        ``difference`` is recomputed afterward (see :func:`_average_aligned`).
        Mismatched time/depth axes across a group's members are unioned
        (``join="outer"``) and reduced with ``skipna=True``, so members need not
        share exactly the same sample times. If under half of the pooled timestamps
        hold data from two or more members (e.g. CTD stations visited minutes
        apart), a warning notes that the average there is a single member's value
        and suggests binning time first with ``aggregate={"time": {"resample":
        "1D", "reduce": "mean"}}``.

        ``by`` accepts any dimension a pooled label can be built from —
        ``"variable"`` (default), ``"depth"``, ``"time"``, ``"test"``,
        ``"reference"``, ``"demeaned"`` — or a list of them for a finer grouping,
        e.g. ``by=["variable", "test"]`` to keep multiple models distinct while
        still averaging their stations together.

        This is generic over comparison shape: gridded fields and sections are
        averaged the same way as stations, provided their grids/axes line up
        (mismatched ones union to partly-NaN results rather than raising). A group
        spanning more than one ``test`` source is averaged as asked but warned
        about, since that is rarely what was intended.
        """
        out = []
        for key, comps in self._grouped(by, caller="average", verb="averaged"):
            label = " ".join(str(k) for k in key)
            averaged = Comparison._averaged(
                comps[0],
                _average_aligned(comps),
                test_name=_pooled_name([c.test_name for c in comps], "test"),
                reference_name=_pooled_name(
                    [c.reference_name for c in comps], "reference"
                ),
                label=label,
            )
            # what table()'s automatic notes say about where the numbers came from
            averaged._combined = ("average", len(comps))
            averaged._relabels = _merge_relabels(comps)
            out.append(averaged)
        return ComparisonSet(out)

    def _grouped(
        self, by: str | list[str], *, caller: str, verb: str
    ) -> list[tuple[tuple, list[Comparison]]]:
        """Group this set's comparisons by ``by``, as :meth:`average`/:meth:`pool` do.

        Returns ``[(key, members), ...]`` in first-seen order, ``key`` being each
        ``by`` dimension's label read off the comparison (:data:`_LABEL_DIMS`).
        Raises ``ValueError`` for an unknown dimension, naming ``caller``; warns
        (naming ``caller``, saying the group was ``verb``) when a group spans more
        than one ``test`` source, which is rarely intended.
        """
        import warnings
        from collections import OrderedDict

        readers = dict(_LABEL_DIMS)
        dims = [by] if isinstance(by, str) else list(by)
        unknown = [d for d in dims if d not in readers]
        if unknown:
            raise ValueError(
                f"{caller}(by=...) unknown dimension(s) {unknown}; "
                f"choose from {list(readers)}"
            )

        groups: OrderedDict[tuple, list[Comparison]] = OrderedDict()
        for c in self.comparisons:
            key = tuple(readers[d](c) for d in dims)
            groups.setdefault(key, []).append(c)

        for comps in groups.values():
            if len({c.test_name for c in comps}) > 1:
                warnings.warn(
                    f"{caller}(): a group spans multiple test sources; their "
                    f'fields were {verb} together. Pass by=[..., "test"] to '
                    "keep them distinct if that wasn't intended.",
                    stacklevel=3,
                )
        return list(groups.items())

    def pool(self, by: str | list[str] = "variable") -> ComparisonSet:
        """Pool comparisons' matched pairs as samples, one comparison per group.

        Parameters
        ----------
        by
            A dimension name, or list of them, naming what to group by before
            pooling -- the same choices as :meth:`average`'s ``by``: ``"variable"``
            (default), ``"depth"``, ``"time"``, ``"test"``, ``"reference"``,
            ``"demeaned"``, ``"detided"`` (see :data:`_LABEL_DIMS`).

        Notes
        -----
        :meth:`average` and :meth:`pool` both fold a group of comparisons into one,
        and differ in what the group's members are *to each other*. ``average``
        treats them as the same thing observed in several places: it lines the
        members up point by point (same time axis, same depths) and averages them,
        so a station's identity is gone before any score is computed. ``pool``
        treats every matched pair as a **sample**: the members' valid pairs (both
        test and reference finite) are all put in one pile, whatever shape each
        member had, and the metrics are computed from the pile.

        A small example. Stations A and B each have 3 daily pairs::

            A: (test, reference) = (10, 11), (12, 12), (14, 13)
            B: (test, reference) = (20, 22), (21, 21), (22, 20)

        ``average()`` makes 3 samples out of the two stations' means -- day 1
        ``(15, 16.5)``, day 2 ``(16.5, 16.5)``, day 3 ``(18, 16.5)`` -- and scores
        those. ``pool()`` makes 6 samples, the six pairs above, and scores those: the
        bias and RMSE are over all 6 pairs, and the correlation also reflects how the
        two stations *differ from each other* (A sits near 12, B near 21), which the
        averaged series -- already smoothed to the stations' mean -- cannot show.
        Members need not agree on a shape: a series of 40 steps, a profile of 12
        levels and a single value pool together, which ``average()`` refuses.

        The intended use is a skill table over variable x depth layer x season,
        pooling a campaign's CTD/bottle stations as samples::

            comp = om.compare(reference=stations, test=["his", "bgc"],
                               variables=[...], depths=[{"min": 0, "max": 5}, ...],
                               aggregate={"Z": "mean"},
                               times={"seasons": ["MAM", "JJA", "SON"]})
            comp.pool(by=["variable", "depth", "time"]).metrics()

        Each pooled comparison is named by its group's key and carries the first
        member's own ``variable``/``depth``/``time`` (so name every dimension that
        varies across a group in ``by``, or those columns describe only its first
        member). Its :meth:`~Comparison.metrics` record is a plain pile of
        ``samples``: unweighted, with no station position and no
        autocorrelation-based effective sample size. A pooled set feeds
        ``.metrics()``, ``.target()`` and ``.taylor()``; ``.plot()`` raises, as
        there is no time or depth axis left to draw along. A group spanning more
        than one ``test`` source is pooled as asked but warned about.
        """
        out = []
        for key, comps in self._grouped(by, caller="pool", verb="pooled"):
            label = " ".join(str(k) for k in key)
            pooled = Comparison._averaged(
                comps[0],
                _pool_aligned(comps),
                test_name=_pooled_name(
                    [c.test_name for c in comps], "test", how="pool of"
                ),
                reference_name=_pooled_name(
                    [c.reference_name for c in comps], "reference", how="pool of"
                ),
                label=label,
            )
            # One axis, "sample", with no coordinate: nothing to score along, so
            # metrics() reduces it whole and never builds per-cell maps.
            pooled.over = None
            pooled._pooled = True
            pooled._combined = ("pool", len(comps))
            pooled._relabels = _merge_relabels(comps)
            out.append(pooled)
        return ComparisonSet(out)

    #: Keys :meth:`relabel` accepts.
    _RELABEL_KEYS = ("depth", "time")

    def relabel(self, **renames: dict[str, str]) -> ComparisonSet:
        """Rename the ``depth`` and/or ``time`` labels this set's records carry.

        Parameters
        ----------
        **renames
            ``depth=`` and/or ``time=``, each a ``{current label: new name}`` dict.
            Labels match as :meth:`sel` matches them -- ignoring case and spaces -- and
            must be ones the set has now (the ``depth``/``time`` columns of
            :meth:`metrics`).

        Notes
        -----
        Returns a new :class:`ComparisonSet`; this one, and the comparisons in it, are
        untouched (the new set holds shallow copies carrying the names, and keeps
        this set's ``labels``). The new names are the labels from then on, in every
        place a label is read: the ``depth``/``time`` columns of :meth:`metrics` (and
        so a pivot table's columns), ``.sel(depth="Surface")``, the legend of
        :meth:`summary`/:meth:`target`/:meth:`taylor` with ``color_by="time"`` or
        ``marker_by="depth"``, and the names :meth:`pool`/:meth:`average`/``+`` build
        from them. ``sel`` matches the new name only, not the old one. Calling it
        again renames the current names (later wins)::

            pooled = comp.pool(by=["variable", "depth", "time"]).relabel(
                time={"MAMJJASON": "Mar–Nov"},
                depth={"0-5 m": "Surface", "20-65 m": "Deep"},
            )
            pooled.sel(depth="Surface").summary(color_by="variable", marker_by="time")

        Relabel after :meth:`pool` is the usual order -- one rename per row of the
        table. Before it also works: the renames ride along onto the pooled
        comparison, and grouping by ``depth``/``time`` then uses the new names, so two
        labels renamed to the same name pool together. A label is spelled as a string
        either way; a name that is not renamed behaves as before.

        ``level_labels=`` on :meth:`summary`/:meth:`target`/:meth:`taylor`/
        :meth:`portrait` renames for that one plot only; ``relabel`` is the one to use
        when the names should carry through tables, ``sel`` and every plot.

        Raises ``ValueError`` for a key other than ``depth``/``time``, a value that
        is not a ``{str: str}`` dict, or a label this set does not have.
        """
        import copy

        if not renames:
            raise ValueError(
                "relabel() needs at least one of "
                f"{', '.join(k + '=' for k in self._RELABEL_KEYS)} -- e.g. "
                '.relabel(time={"JJA": "Summer"}).'
            )
        for key, mapping in renames.items():
            if key not in self._RELABEL_KEYS:
                raise ValueError(
                    f"ComparisonSet.relabel() does not know {key!r} -- pass "
                    f"{' and/or '.join(k + '=' for k in self._RELABEL_KEYS)}."
                )
            if not isinstance(mapping, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()
            ):
                raise ValueError(
                    f"relabel({key}=...) takes a {{current label: new name}} dict of "
                    f"strings, not {mapping!r}."
                )

        new_maps: list[dict[str, dict[str, str]]] = [
            {k: dict(v) for k, v in (c._relabels or {}).items()}
            for c in self.comparisons
        ]
        for key, mapping in renames.items():
            current = [_record_label(c, key) for c in self.comparisons]
            for old, new in mapping.items():
                hits = [i for i, label in enumerate(current) if label == _squash(old)]
                if not hits:
                    have = sorted(
                        {_record_label(c, key, squash=False) for c in self.comparisons}
                    )
                    raise ValueError(
                        f"no comparisons match relabel({key}={old!r}) "
                        f"(have: {', '.join(have)})"
                    )
                for i in hits:
                    new_maps[i].setdefault(key, {})[
                        _raw_record_label(self.comparisons[i], key)
                    ] = new

        out = []
        for c, maps in zip(self.comparisons, new_maps, strict=True):
            relabeled = copy.copy(c)
            relabeled._relabels = maps
            # A record computed before the rename is cached on the copy: bring its
            # depth/time up to date rather than recompute the metrics.
            cached = getattr(relabeled, "_metrics", None)
            if isinstance(cached, dict):
                depth, time = relabeled._record_depth_time()
                was = c._record_depth_time()
                cached = dict(cached)
                if "depth" in cached and depth != was[0]:
                    cached["depth"] = depth
                if "time" in cached and time != was[1]:
                    cached["time"] = time
                relabeled._metrics = cached
            out.append(relabeled)
        return ComparisonSet(out, labels=self.labels)

    def map_locations(self, *, renderer: str = "matplotlib", **kwargs: Any):
        """Map where this set's comparisons look: each one's selection, deduped.

        From each comparison's request and catalog metadata alone — nothing is
        opened or aligned. Not :meth:`map_metrics`, which interpolates *scored*
        per-station metrics onto a map; this answers where the data comes from,
        not how well the model matched it. Comparisons sharing one point/region
        (a ``compare()`` fan across variables at one mooring, say) draw once, not
        once per comparison — see
        :func:`ocean_metrics.plot.map_locations.build_map_items`.
        """
        from ocean_metrics.plot.map_locations import map_locations as _map_locations

        return _map_locations(self, renderer=renderer, **kwargs)

    def __repr__(self) -> str:
        return f"<ComparisonSet: {len(self)} comparisons>"


#: What ``summary(kind=...)`` names, and the set method each one is.
_SUMMARY_KINDS = {
    "both": "summary",
    "taylor": "taylor",
    "target": "target",
    "portrait": "portrait",
}


# `kind` picks which of these ends up drawn (see `_SUMMARY_KINDS` below), so the full
# set of forwardable keywords spans all three: `taylor`/`target` for kind="both"/
# "taylor"/"target" (paired's own docstring defers to taylor's for what they share --
# see the note on `ComparisonSet.summary`), `portrait` for kind="portrait".
@graft_from(
    "plot/portrait.py", "portrait", label="ocean_metrics.plot.portrait.portrait"
)
@graft_from("plot/summary.py", "target", label="ocean_metrics.plot.summary.target")
@graft_from("plot/summary.py", "taylor", label="ocean_metrics.plot.summary.taylor")
def summary(
    comparisons: Any,
    *,
    kind: str = "both",
    labels: list[str] | None = None,
    renderer: str = "matplotlib",
    **kwargs: Any,
):
    """Summarize comparisons you already have, on one whole-set skill overview.

    Parameters
    ----------
    comparisons
        A :class:`Comparison`, any nesting of lists/tuples of them and/or
        :class:`ComparisonSet` objects, or a ``{name: comparisons}`` dict
        whose keys become the point labels.
    kind
        One of ``"both"`` (default, Taylor and target side by side),
        ``"taylor"``, ``"target"``, or ``"portrait"`` (the metrics
        scoreboard heatmap) -- see :data:`_SUMMARY_KINDS`.
    labels
        Optional list of str, one per pooled comparison (in flattened
        order), naming each point on the chosen overview -- overriding
        the pooled/dict-key name it would otherwise draw. Raises if the
        length doesn't match, or if ``kind="portrait"`` (a scoreboard has
        no per-point label to override).
    renderer
        One of ``"matplotlib"`` (default, static), ``"holoviews"``
        (interactive), or ``"both"`` (side by side).
    **kwargs
        Forwarded to the chosen overview: ``color_by``, ``marker_by``,
        ``legend_style``, ``title``, ``save``, ... for Taylor/target/both;
        ``row_by``, ``col_by``, ``metric_names``, ``annotate``, ... for
        portrait. See :mod:`ocean_metrics.plot.summary` and
        :mod:`ocean_metrics.plot.portrait`.

    The counterpart to :func:`compare`, for the case where the comparisons exist: a
    nutrients fan-out, a depth fan-out, a one-off pair, pooled onto a single overview
    without re-expressing them as one ``compare()`` call — which is often impossible
    anyway, since a pool may mix references, aggregations, or a station with a grid::

        om.summary([nutrients, depths, c])
        om.summary({"hindcast": nutrients, "forecast": other}, kind="taylor")
        om.summary(comparisons, kind="portrait", metric_names="corr")
        om.summary([along, across], labels=["Along fjord", "Across fjord"])

    Pooling is safe here in a way it is not for :meth:`ComparisonSet.plot`, which
    refuses a set mixing plot families: a metrics record is a handful of scalars whether
    the comparison was a map, a scored map or a station series, so unlike a figure of
    fields these records are comparable across variables and units regardless of which
    overview reads them.

    ``kind`` picks the overview — ``"both"`` (Taylor and target side by side),
    ``"taylor"`` or ``"target"`` alone, or ``"portrait"`` (the metrics scoreboard
    heatmap, :meth:`ComparisonSet.portrait`) — the four whole-set summaries the metric
    records support, one function so pooling is written once rather than once per
    overview. It is not ``renderer``, which sits beside it and picks static,
    interactive, or ``"both"`` of *those*; the two words mean different things and
    both take that value.

    Points are named by what varies across the pool, or by your own names if
    ``comparisons`` is a ``{name: comparisons}`` dict, unless ``labels=`` overrides them
    outright. Either way the comparisons themselves are untouched — see
    :meth:`ComparisonSet._label_for`. Remaining keyword arguments go to the chosen
    overview (``color_by``, ``marker_by``, ``legend_style``, ``title``, ``save``, ...
    for Taylor/target/both; ``row_by``, ``col_by``, ``metric_names``, ``annotate``,
    ... for portrait); see :mod:`ocean_metrics.plot.summary` and
    :mod:`ocean_metrics.plot.portrait`.
    """
    if kind not in _SUMMARY_KINDS:
        raise ValueError(
            f"kind={kind!r} is not one of {tuple(_SUMMARY_KINDS)} — 'both' draws "
            "Taylor and target side by side, 'taylor' or 'target' just the one, and "
            "'portrait' the metrics scoreboard heatmap. (To choose static vs "
            "interactive, use renderer=.)"
        )
    if labels is not None and kind == "portrait":
        raise ValueError(
            "labels= names points on a Taylor/target/paired diagram; "
            "kind='portrait' draws a metrics scoreboard with no per-point label."
        )
    if isinstance(comparisons, dict):
        pooled = ComparisonSet(comparisons)  # keys are the labels
    else:
        members = _flatten(comparisons)
        pooled = ComparisonSet(members, labels=_pooled_labels(members))
    method_kwargs = dict(kwargs)
    if kind != "portrait":
        method_kwargs["labels"] = labels
    return getattr(pooled, _SUMMARY_KINDS[kind])(renderer=renderer, **method_kwargs)


def table(comparisons: Any, **kwargs: Any):
    """Metrics from comparisons you already have, as one publishable table.

    Parameters
    ----------
    comparisons
        A :class:`Comparison`, any nesting of lists/tuples of them and/or
        :class:`ComparisonSet` objects, or a ``{name: comparisons}`` dict whose keys
        become the row labels *and* a ``group`` field usable as ``rows=``/``cols=``
        (``om.table({"hindcast": a, "forecast": b}, rows="variable", cols="group")``).
        Pooled exactly as :func:`summary` pools them, so a row is named like the
        same comparison's Taylor/target point.
    metrics
        Metric names to show, in order (default ``bias``, ``rmse``, ``crmsd``,
        ``corr``, ``sigma_ratio``, ``n``); an unknown name raises.
    rows
        A metric-record field (``"variable"``, ``"depth"``, ``"test"``, ...) or
        ``"label"`` (default), the pooled/dict/``labels=`` name.
    cols
        ``None`` (default; the columns are the metrics) or a record field, giving
        ``(metric, level)`` column groups.
    split
        ``{metric: field}``: break those metrics out by the field's levels, one
        sub-row (or sub-column, see ``layout``) per level -- typically
        ``{"bias": "time"}`` over a seasonal set. Unsplit metrics read the
        whole-record comparison of the same row; a row with no seasonal records gets
        one line holding its whole-record value.
    join
        ``{metric: field}``: put the levels of ``field`` in one cell, ``"0.91 /
        0.85"`` in level order, the header naming them (``R² (surface / column)``);
        a missing level reads ``"–"``.
    join_labels
        ``{field: [names]}`` replacing the level names a join header shows.
    split_all
        ``None`` (default) or a name, ``"Mar–Nov"`` or ``"All year"``: give each split
        metric one more line (or column, with ``layout="columns"``) after its levels,
        named this, holding the whole-record value. Needs ``split=``.
    layout
        How ``split`` is drawn: ``"rows"`` (default; sub-rows, with the level in its
        own sub-column left of the first split metric) or ``"columns"``
        (``(metric, level)`` column groups).
    headers
        ``{key: text}`` overriding display names: a metric name, or ``"label"``,
        ``"split"``, ``"units"``, ``"notes"``, ``"user_notes"`` or an ``info`` column.
    units
        ``True`` (default) appends the reference units to dimensional metric headers
        when every row shares them, else adds a per-row ``units`` column; ``False``
        omits units.
    round
        ``True`` (default) formats as the portrait's cell annotations do (two
        decimals for dimensionless metrics, integers for counts, three significant
        figures otherwise); ``False`` shows every digit.
    info
        ``{row: {column: text}}``: extra text columns after the metrics.
    notes
        ``{row: text}``: a user note for a row, overriding any ``compare(notes=)``.
    auto_notes
        ``True`` (default) adds a "Notes" column built from each row's selection
        (depth, time window, station/sample average, demeaned, detided); ``False``
        drops it; a callable ``record -> str`` replaces the generator; a
        ``{row: text}`` dict overrides individual rows.
    save
        A ``.tex``/``.md``/``.html``/``.csv`` path to write (see
        :meth:`ocean_metrics.table.MetricsTable.save`).

    Returns
    -------
    ocean_metrics.table.MetricsTable
        Displays as an HTML table in a notebook; ``.to_latex()``, ``.to_markdown()``,
        ``.to_html()``, ``.to_dataframe()`` and ``.save()`` write it.
    """
    if isinstance(comparisons, dict):
        pooled = ComparisonSet(comparisons)  # keys are the labels (and the groups)
    else:
        members = _flatten(comparisons)
        pooled = ComparisonSet(members, labels=_pooled_labels(members))
    return pooled.table(**kwargs)


def _fan_vertical_entries(
    select: dict[str, Any],
    keys: frozenset[str],
    *,
    sugar_label: str = "compare()'s depths=/select vertical",
    example: str = "depths=/select={'sigma0': ...}",
    axis_noun: str = "vertical",
) -> dict[str, Any]:
    """Return the entries (of ``keys``) a compare() fan-out sugar sees.

    ``select`` here is always a dict (never ``None``) by the time :func:`compare`
    calls this -- normalized up front through :func:`_normalize_pair`. For a plain
    select, the entries it carries under ``keys`` are returned as-is. For a
    pair-spec select, both sides must *agree* on any key of ``keys`` present in
    both -- the sugar fans one set of values over both lanes, which only makes
    sense if both lanes are being asked the same question along that axis. A
    genuine conflict raises, naming both sides, rather than silently preferring
    one: there is no depths=/sigma0/times= spelling for a different value per
    lane -- construct :class:`Comparison` directly (with its own per-role select)
    for that.

    Shared between the vertical fan (``depths=``/``select={'sigma0': ...}``) and
    the time fan (``times=``); ``sugar_label``/``example``/``axis_noun`` only
    change the error's wording so each reads as its own sugar rather than the
    other's.
    """
    if not is_pair_spec(select):
        return {k: select[k] for k in keys if k in select}
    merged: dict[str, Any] = {}
    for role in ("test", "reference"):
        side = select[role] or {}
        for k in keys:
            if k not in side:
                continue
            if k in merged and merged[k] != side[k]:
                raise ValueError(
                    f"{sugar_label} sugar fans one value over both lanes, but this "
                    f"pair-spec select disagrees on {k!r}: "
                    f"test={select['test'].get(k)!r}, "
                    f"reference={select['reference'].get(k)!r}. Leave {axis_noun} "
                    f"keys out of a pair-spec select and pass {example} normally "
                    "(it is applied to both sides), or construct Comparison(...) "
                    f"directly for genuinely different per-lane {axis_noun} "
                    "requests."
                )
            merged[k] = side[k]
    return merged


def _fanned_select(
    select: dict[str, Any], fan_key: str, value: Any, calculated: bool
) -> dict[str, Any]:
    """Build the per-comparison select compare()'s depths=/sigma0 fan-out uses.

    Strips any existing vertical key first -- ``depths=``/``select={'sigma0': ...}``
    is sugar that *replaces* whatever vertical entry ``select`` already carried,
    honouring the key the caller used rather than silently overriding it with a
    different spelling -- then writes the fanned value back under ``fan_key``. For a
    pair-spec select this happens on **both** sides, since the sugar asks the same
    vertical question of both lanes (:func:`_fan_vertical_entries` already refused a
    pair select that disagreed with itself on that axis).
    """

    def _strip(side: dict[str, Any] | None) -> dict[str, Any]:
        return {k: v for k, v in (side or {}).items() if k not in _ANY_VERTICAL_KEYS}

    if is_pair_spec(select):
        sel = {"test": _strip(select["test"]), "reference": _strip(select["reference"])}
        if not calculated:
            sel["test"][fan_key] = value
            sel["reference"][fan_key] = value
        return sel
    sel = _strip(select)
    if not calculated:
        sel[fan_key] = value
    return sel


def _is_profile_reference(
    source: str,
    over: str | None,
    *,
    time_collapsed: bool = False,
    climatology: bool = False,
    both_standing: bool = False,
) -> bool:
    """Whether ``source`` is a single-cast profile whose own levels drive the compare.

    Scope is ``featureType == "profile"`` -- a single fixed point with a depth axis
    and no time (:func:`ocean_metrics.build.guess_feature_type`), so there is exactly
    one, unambiguous depth axis to compare on -- **or** ``featureType ==
    "timeSeriesProfile"`` with ``time_collapsed=True``: a repeat-visit station whose
    time has been narrowed to one instant (a ``select={"time": <visit>}``, or one
    entry of a ``times=[...]`` fan -- see the ``compare()`` fan loop, which computes
    this per reference) is, for that one comparison, exactly a cast: one instant,
    depth the only axis left to keep -- **or** with ``climatology=True``: time folded
    into bins (a ``groupby``/``resample`` aggregate, :func:`_time_is_climatology`)
    rather than one instant, but each bin is still exactly a cast at the reference's
    own depths, the same reading :func:`_implied_over` gives this shape ``over="Z"``
    for -- **or** with ``both_standing=True``: a genuinely bare call, neither axis
    narrowed at all (see :func:`_profile_depth_plan`'s own computation of it), where
    the reference's own depths still make the natural default, only now standing
    beside a kept time axis rather than instead of one (:data:`ocean_metrics.align.
    TIME_DEPTH_OVER`, via :func:`_implied_over`, once this decision has written that
    depth column into the fanned select). A ``trajectoryProfile`` still carries more
    than one candidate axis even then (position varies too) and is left to an
    explicit ``depths=``/``select=``. An explicit ``over=`` that is *not* vertical
    and not :data:`~ocean_metrics.align.TIME_DEPTH_OVER` -- a caller scoring, say, time
    against a profile -- opts out: they have named the axis themselves.
    """
    from ocean_metrics.align import TIME_DEPTH_OVER
    from ocean_metrics.operators import _CF_AXES

    if (
        over is not None
        and _CF_AXES.get(over) != "vertical"
        and over != TIME_DEPTH_OVER
    ):
        return False
    feature = _feature_type(source)
    return feature == "profile" or (
        feature == "timeSeriesProfile"
        and (time_collapsed or climatology or both_standing)
    )


def _profile_reference_depths(
    source: str,
    cache: dict[Any, list[float]],
    variable: Any = None,
    *,
    qc: Any = None,
) -> list[float]:
    """The reference profile's own vertical levels, read once and memoized.

    Coordinate-only and cheap: a ``profile`` is a single water column, so this opens
    the source (:func:`ocean_metrics.sources.read`) only to read its depth axis -- the
    same "open the source for its coordinate alone" move ``times=``'s dict form makes
    via :func:`_time_bins`. Duplicate levels (a cast logged at the same depth twice --
    the very "60 duplicate depths" a profile source can carry) are collapsed by
    :func:`numpy.unique`, which also sorts them ascending; neither the reference's own
    nearest-level ``isel`` nor the test's :func:`ocean_metrics.roms.to_depth` cares about
    order, so the axis's literal order is not preserved. Returns a plain list of floats.

    The levels are read through the source's depth convention
    (:func:`ocean_metrics.depth_convention.positive_down_values`), so a height or a
    pressure comes back as metres, positive down -- the scale the model is asked for
    and the observation's own picks are made on.

    With ``variable`` (a reference-side spec, already through :func:`variable_for`) the
    levels are only those the cast sampled that variable at: where the field has a value
    (at any index of its other dimensions, if it has some). A lane drops the levels its
    variable is NaN at (:func:`_prepare`), so a section places each cast on exactly
    those (:meth:`Comparison._prepare_section_from_casts`) -- and a missing value in
    one variable is ordinary in a CTD file. ``qc`` is that lane's policy
    (:func:`qc_for`), passed to the read as the lane passes it, so a flagged value is as
    missing here as there. ``[]`` when the source has no such variable, or no value of
    it at any level; the axis itself still raises as it does without one. Memoized
    under ``(source, repr(variable))``: ``qc`` is neither in that key nor used without
    a ``variable``, so a cache serves one call's policy.
    """
    key = source if variable is None else (source, repr(variable))
    if key in cache:
        return cache[key]
    import warnings

    import numpy as np

    from ocean_metrics import operators, tabular
    from ocean_metrics.catalog import resolve
    from ocean_metrics.sources import read

    try:
        meta = resolve(source).metadata
    except KeyError:
        meta = {}
    read_kwargs = {"qc": qc} if variable is not None and qc is not None else {}
    # Coordinate-only: warnings that belong to *reading* this source (a cast's
    # duplicate depths, a time-varying profile) are the align() lane's to emit when it
    # reads the data for real -- firing them here too, just to learn the axis, would
    # double them. A genuine problem (no vertical axis) raises below, unsuppressed.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj = read(source, **read_kwargs)
        if tabular.is_frame(obj):
            obj = tabular.to_dataset(obj, meta)
    # The catalog's own declared Z axis wins when there is one (a builder records it
    # for an uppercase, attr-less axis like a CTD's DEPTH), mirroring _prepare's own
    # observational vertical resolution; resolve_dim is the fallback.
    zname = (meta.get("axes") or {}).get("Z")
    if zname is None or zname not in getattr(obj, "dims", ()):
        zname = operators.resolve_dim(obj, "Z")
    if zname is None or zname not in obj.dims:
        raise ValueError(
            f"{source!r} is catalogued as a profile, but no vertical axis could be "
            "found to read its own levels from -- pass depths=[...] explicitly, or "
            "check the catalog entry's axes/standard_names."
        )
    # A real-metres variable alongside a bare index axis wins over the index, as in
    # _prepare's own level picks: an ADCP's `DEPTH` dimension carries no values of its
    # own (its depths are `DEPH`, often renamed `depth`), and reading the axis there
    # gives 0, 1, 2, ... -- positions, not metres.
    from ocean_metrics.cf import find_coord

    levels_var = obj[zname]
    depth_var = find_coord(obj, "vertical")
    if (
        depth_var is not None
        and str(depth_var.name) != zname
        and tuple(depth_var.dims) == (zname,)
    ):
        levels_var = depth_var
    try:
        convention = depth_convention_module.resolve(meta)
    except ValueError:
        convention = None  # a broken declaration is the lane's to report
    values = depth_convention_module.positive_down_values(
        levels_var.values, levels_var.attrs, convention=convention
    )
    keep = np.isfinite(values)
    if not keep.any():
        raise ValueError(
            f"{source!r}'s vertical axis ({zname!r}) has no finite levels to compare "
            "on -- pass depths=[...] explicitly."
        )
    if variable is not None:
        # The same lookup _prepare makes, and its dropna(zname, how="all") is what is
        # mirrored: a level stays where the field has any value, across the rest of
        # its dimensions. Quiet for the reason the read is.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            field = operators.resolve_variable(obj, _probe_variable(variable))
        if field is None:
            keep[:] = False
        else:
            sampled = field.notnull()
            if zname in sampled.dims:
                others = [d for d in sampled.dims if d != zname]
                keep &= (sampled.any(others) if others else sampled).values
            else:  # no vertical dimension to drop levels along: all of them, or none
                keep &= bool(sampled.any())
    depths = [float(v) for v in np.unique(values[keep])]
    cache[key] = depths
    return depths


def _declared_vertical_extent(source: str) -> tuple[float, float] | None:
    """Return the ``(shallowest, deepest)`` depth (m) a fixed station declares.

    Read-free: a depth the catalog entry names outright (``nominal_depth_m``, then
    ``depth``, as the reader takes them), else its
    ``geospatial_vertical_min``/``_max`` (see
    :func:`ocean_metrics.build._extent`, or a builder that reads it straight off an
    entry's attributes), scoped to :data:`_FIXED_STATION_FEATURE_TYPES` -- a profile
    stands its *whole* column rather than naming a depth, and a
    ``timeSeriesProfile``/``trajectoryProfile`` carries more than one candidate
    vertical reading (see :func:`_is_profile_reference`'s own scope note).

    ``None`` when the featureType is not one of that set, no extent is declared, it is
    not finite, or it comes out negative. The extents are raw values, as the source
    stored them, and are read through its depth convention
    (:func:`ocean_metrics.depth_convention.resolve`): a source that *declares or infers*
    ``positive: up`` has its (negative) heights negated, and a pressure in dbar is
    converted (approximately, 1 dbar ~ 1 m). Without such a statement the values are
    taken as positive-down metres, as every other consumer of these keys does
    (:data:`ocean_metrics.tabular._DEPTH_ATTRS`), and a negative one is more likely a
    units mixup than a real depth.
    """
    if _feature_type(source) not in _FIXED_STATION_FEATURE_TYPES:
        return None
    from ocean_metrics.catalog import resolve

    try:
        meta = resolve(source).metadata
    except KeyError:
        return None
    # A depth named outright (nominal_depth_m, depth) is declared too, and wins, in the
    # same order the reader takes them (ocean_metrics.tabular._DEPTH_ATTRS) -- so the
    # model is matched at the depth the observations are read at, and an entry that
    # follows the reader's own advice ("give the entry a nominal_depth_m") counts.
    # Depths by name, in metres: only their sign is ever in doubt, settled as the reader
    # settles it, and the entry's depth_convention (which describes the source's own
    # vertical values) is not applied to them.
    import math

    for key in ("nominal_depth_m", "depth"):
        value = meta.get(key)
        if value is None:
            continue
        try:
            named = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(named):
            continue
        named = float(
            depth_convention_module.positive_down_values(np.asarray([named]), None)[0]
        )
        return (named, named)
    lo = meta.get("geospatial_vertical_min")
    if lo is None:
        return None
    hi = meta.get("geospatial_vertical_max", lo)
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    try:
        convention = depth_convention_module.resolve(meta)
    except ValueError:
        convention = None  # the lane's own prepare reports a broken declaration
    if convention is not None:
        # Only what the entry actually said counts: a *default* sign must not turn
        # "negative means a units mixup" into a quiet flip.
        positive = (
            convention.positive
            if convention.provenance["positive"] != "default"
            else "down"
        )
        lo, hi = (
            float(v)
            for v in depth_convention_module.to_positive_down(
                [lo, hi], positive=positive, units=convention.units
            )
        )
    if lo < 0 or hi < 0:
        return None
    return (min(lo, hi), max(lo, hi))


def _station_depth_from_metadata(source: str) -> float | None:
    """Return the depth a fixed station's own catalog metadata implies, if any.

    Read-free, the ``timeSeries``/``point``/``station`` counterpart of
    :func:`_profile_reference_depths`: the midpoint of the entry's declared vertical
    extent (:func:`_declared_vertical_extent`) -- equal to either bound when a builder
    only ever wrote one exact depth (``_min == _max``) -- which is the one depth a
    fixed instrument sits at, unlike a profile (its *whole* column).

    ``None`` -- meaning "nothing to derive, leave the default (or the caller's own
    ``depths=``/``select=``) alone" -- when no usable extent is declared.
    """
    extent = _declared_vertical_extent(source)
    return None if extent is None else (extent[0] + extent[1]) / 2.0


#: How close to the top (m, positive down) a point reference's declared vertical extent
#: must lie for it to count as measuring *at the surface*
#: (:func:`_reference_at_surface`): a surface buoy's thermistor at 0.5 m is "the
#: surface", a mooring's at 10 m is not.
SURFACE_DEPTH_TOLERANCE_M = 1.0


def _reference_at_surface(source: str) -> bool:
    """Whether a fixed-station reference measures *at* the surface, read-free.

    ``"surface"`` is a keyword for the model, for gridded datasets, and for point
    datasets that are themselves at the surface (a surface buoy, a drifter); it means
    nothing for a cast, a repeat-visit station, or a mooring whose instrument hangs at
    depth. Only the catalog entry is read, in either of two ways:

    * it says so explicitly, with the existing depth-convention declaration
      ``depth_convention: {support: surface}`` -- "this observation is of the model's
      own top cell" (:mod:`ocean_metrics.depth_convention`) -- or
    * its declared vertical extent (:func:`_declared_vertical_extent`, read through the
      entry's depth convention) lies within :data:`SURFACE_DEPTH_TOLERANCE_M` of the
      top, i.e. its deepest declared level is at most that deep.

    ``False`` for anything that is not a ``timeSeries``/``point``/``station`` reference
    (a gridded dataset is not asked: it has every level) and for an entry that declares
    neither -- an undeclared depth is *unknown*, not "at depth", so it neither
    qualifies here nor is refused a surface request (:func:`_depth_request_problem`).
    """
    if _feature_type(source) not in _FIXED_STATION_FEATURE_TYPES:
        return False
    from ocean_metrics.catalog import resolve

    try:
        meta = resolve(source).metadata
    except KeyError:
        meta = {}
    try:
        if depth_convention_module.resolve(meta).support == "surface":
            return True
    except ValueError:
        pass  # a broken declaration is the lane's to report
    extent = _declared_vertical_extent(source)
    return extent is not None and extent[1] <= SURFACE_DEPTH_TOLERANCE_M


def _instrument_depth(source: str) -> float | None:
    """Return the one depth (m, positive down) a fixed station's instrument sits at.

    ``0.0`` for a reference at the surface (:func:`_reference_at_surface`); else the
    midpoint of its declared extent -- the very depth :func:`compare` fills in for it
    (:func:`_station_depth_from_metadata`) and so the level its *basic* comparison is
    made at. ``None`` when nothing is declared, or when the declared extent is wider
    than a fixed instrument ranges (:data:`ocean_metrics.tabular.FIXED_DEPTH_TOLERANCE`:
    that is really a profiler, with no single level to speak for).
    """
    if _reference_at_surface(source):
        return 0.0
    extent = _declared_vertical_extent(source)
    if extent is None:
        return None
    from ocean_metrics.tabular import FIXED_DEPTH_TOLERANCE

    if extent[1] - extent[0] > FIXED_DEPTH_TOLERANCE:
        return None
    return (extent[0] + extent[1]) / 2.0


def _asks_for_surface(depth: Any) -> bool:
    """Whether a depth request names the surface: ``"surface"``, unset, or in a list."""
    if isinstance(depth, list | tuple):
        return any(isinstance(d, str) and is_surface_request(d) for d in depth)
    return is_surface_request(depth)


def _single_band(depth: Any) -> tuple[float, float] | None:
    """Return ``(min, max)`` when ``depth`` is exactly one ``{"min", "max"}`` band."""
    if isinstance(depth, list | tuple) and len(depth) == 1:
        depth = depth[0]
    if not is_depth_band(depth):
        return None
    try:
        return float(depth["min"]), float(depth["max"])
    except (TypeError, ValueError):
        return None


def _bands_of(depth: Any) -> list[tuple[float, float]] | None:
    """Return every ``(min, max)`` when ``depth`` is a band or a list of only bands."""
    items = list(depth) if isinstance(depth, list | tuple) else [depth]
    if not items or not all(is_depth_band(d) for d in items):
        return None
    try:
        return [(float(d["min"]), float(d["max"])) for d in items]
    except (TypeError, ValueError):
        return None


def _layer_label(bands: list[tuple[float, float]]) -> str:
    """Name layers for a message: "the 0–10 m layer", "the 0–2, 5–9 m layers"."""
    spans = ", ".join(f"{lo:g}–{hi:g}" for lo, hi in bands)
    return f"the {spans} m layer{'s' if len(bands) > 1 else ''}"


def _empty_layers(
    bands: list[tuple[float, float]], levels: Any
) -> list[tuple[float, float]]:
    """Return the bands that none of ``levels`` (m, positive down) falls inside."""
    z = np.asarray(levels, dtype=float)
    return [b for b in bands if not np.any((z >= b[0]) & (z <= b[1]))]


class _DepthProblem(NamedTuple):
    """Why a point reference cannot answer a depth request, and what to ask instead.

    ``reason`` is a clause that follows the reference's name ("has no surface
    measurement -- its shallowest level is 2 m"); ``advice`` is the sentence that says
    what to pass instead (empty when there is none).
    """

    reason: str
    advice: str


def _no_data_in_layer(bands: list[tuple[float, float]], levels: Any) -> _DepthProblem:
    """Say that a cast's or station's levels hold nothing in ``bands``, and name some.

    The nearest few levels are named so the caller can see where the data *is*: all of
    them when there are three or fewer, else the three closest to the layer(s).
    """
    z = sorted({float(v) for v in np.asarray(levels, dtype=float).reshape(-1)})
    if not z:
        return _DepthProblem(f"has no data in {_layer_label(bands)}", "")
    nearest = sorted(
        sorted(z, key=lambda v: min(min(abs(v - lo), abs(v - hi)) for lo, hi in bands))[
            :3
        ]
    )
    which = "levels are" if len(nearest) == len(z) else "nearest levels are"
    return _DepthProblem(
        f"has no data in {_layer_label(bands)} -- its {which} "
        f"{', '.join(f'{v:g}' for v in nearest)} m",
        "Pass a layer that holds one of them.",
    )


#: What to say to a mooring that declares no depth (see :func:`_undeclared_mooring`):
#: the two ways to declare one, or the way around it.
_DECLARE_DEPTH_ADVICE = (
    "Declare its instrument depth in the catalog entry (nominal_depth_m, "
    "geospatial_vertical_min/max, or depth_convention: {support: surface} for a "
    "surface instrument), or pass an explicit depth such as depths=[10]."
)


def _undeclared_mooring(source: str) -> bool:
    """Whether a ``timeSeries``/``point``/``station`` reference declares no depth.

    No ``geospatial_vertical_min``/``_max`` (usable: finite, not negative once read
    through its depth convention) and no ``depth_convention: {support: surface}``: the
    catalog does not say where the instrument is, so nothing can tell a surface reading
    from one at depth. A *wide* declared extent (a profiler) is declared, not this.
    """
    return (
        _feature_type(source) in _FIXED_STATION_FEATURE_TYPES
        and not _reference_at_surface(source)
        and _declared_vertical_extent(source) is None
    )


def _depth_request_problem(
    source: str, depth: Any, cache: dict[str, list[float]] | None = None
) -> _DepthProblem | None:
    """Say why a point reference cannot answer ``depth``, or ``None`` when it can.

    Read-free for a mooring (catalog metadata only); a cast's or a repeat-visit
    station's own levels are read only to *name* its shallowest one in the message.

    Two refusals, both about asking a one-instrument or sparse reference for data it
    does not have:

    * **"surface"** -- the word, unset, or inside a list -- of a ``profile`` or
      ``timeSeriesProfile`` (a cast has levels, not a surface), of a mooring whose one
      instrument is at depth (:func:`_reference_at_surface` is ``False`` and its depth
      is declared), or of a mooring that declares no depth at all
      (:func:`_undeclared_mooring`: nothing says it is *at* the surface, so it is
      refused until the catalog does -- an explicit numeric depth still works).
    * **a depth band** (``{"min", "max"}``) with no data in it: of a mooring whose
      instrument depth (:func:`_instrument_depth`) lies outside it (or is undeclared,
      so it cannot be placed in or out of the layer); of a cast or repeat-visit
      station none of whose levels falls inside (the *station's* levels, whichever
      visits sampled them). Several bands (one cast's layer profile) are refused only
      when *every* one is empty -- an empty one among others is left NaN by
      :func:`ocean_metrics.pairs.derive`. A gridded product is not asked: its standard
      levels are all it has, so a band between them takes the nearest.

    ``depth`` is the *reference side's* vertical request; anything else (a gridded or
    trajectory reference, a number) is not this function's to judge.
    """
    feature = _feature_type(source)
    if feature not in _SINGLE_POSITION_FEATURE_TYPES:
        return None
    if _asks_for_surface(depth):
        if feature in PROFILE_FEATURE_TYPES:
            try:
                levels = _profile_reference_depths(
                    source, {} if cache is None else cache
                )
            except Exception:
                levels = []
            if not levels:
                return _DepthProblem(
                    "has no surface measurement -- it is a "
                    f"{'cast' if feature == 'profile' else 'repeat-visit station'}, "
                    "not a surface dataset",
                    "Pass depths=[...] for levels it has, or a range like "
                    "{'min': 0, 'max': 50}.",
                )
            top = min(levels)
            return _DepthProblem(
                f"has no surface measurement -- its shallowest level is {top:g} m",
                _depth_advice(top),
            )
        z = _instrument_depth(source)
        if z is not None and z > 0.0:
            return _DepthProblem(
                f"has no surface measurement -- its instrument is at {z:g} m",
                _depth_advice(z),
            )
        if _undeclared_mooring(source):
            return _DepthProblem(
                "declares no instrument depth, so it is not known to measure the "
                "surface",
                _DECLARE_DEPTH_ADVICE,
            )
        return None
    band = _single_band(depth)
    if band is not None and feature in _FIXED_STATION_FEATURE_TYPES:
        z = _instrument_depth(source)
        if z is not None and not (band[0] <= z <= band[1]):
            return _DepthProblem(
                f"has no data in the {band[0]:g}–{band[1]:g} m layer -- its "
                f"instrument at {z:g} m is outside it",
                "",
            )
        if _undeclared_mooring(source):
            return _DepthProblem(
                "declares no instrument depth, so it cannot be placed in or out of "
                f"the {band[0]:g}–{band[1]:g} m layer",
                _DECLARE_DEPTH_ADVICE,
            )
    bands = _bands_of(depth)
    if bands is not None and feature in PROFILE_FEATURE_TYPES:
        try:
            levels = _profile_reference_depths(source, {} if cache is None else cache)
        except Exception:
            return None  # an unreadable axis is the lane's to report
        if len(_empty_layers(bands, levels)) == len(bands):
            return _no_data_in_layer(bands, levels)
    return None


def _depth_advice(top: float) -> str:
    """Return the sentence naming what to ask for instead of a missing surface."""
    import math

    return (
        f"Pass depths=[{top:g}] or a range like "
        f"{{'min': 0, 'max': {math.ceil(top) + 3}}}."
    )


def _profile_depth_plan(
    ref: str,
    select: dict[str, Any],
    over: str | None,
    calculated: bool,
    fan_key: str,
    fan_values: tuple[Any, ...],
    explicit_depths: Any | None,
    cache: dict[str, list[float]],
    *,
    ref_time_collapsed: bool = False,
    ref_time_climatology: bool = False,
    aggregate: dict[str, Any] | None = None,
    detide: Any = None,
) -> tuple[tuple[Any, ...], bool, bool]:
    """Per-reference ``(values, many_values, literal)`` for compare()'s depth fan.

    Five cases, in order:

    * a calculated diagnostic has no vertical axis at all -- one comparison, no depth
      (``(None,)``);
    * a **profile** reference (or a **timeSeriesProfile** one whose time this
      comparison has narrowed to a single instant -- ``ref_time_collapsed=True`` --
      or folded into a climatology -- ``ref_time_climatology=True`` -- or a
      genuinely bare call narrowing neither axis at all -- ``both_standing``,
      computed here from ``ref_time_collapsed``/``ref_time_climatology`` plus
      whether the caller named an explicit depth of their own; all three computed
      by the caller or here per :func:`_is_profile_reference`'s extended scope)
      keeps its depth axis standing, so its whole depth list is *one* comparison's
      y-axis, never a scalar-per-depth fan (which would collapse the very axis the
      profile exists to keep). The levels are the caller's ``depths=`` when given,
      else -- the case this feature adds -- the reference's own
      (:func:`_profile_reference_depths`). A ``depths=`` naming one or more **bands**
      (``{"min", "max"}``) is the exception: a band collapses depth rather than
      standing on it, so it falls through to the ordinary per-depth fan instead --
      one comparison per band -- exactly as it would against a non-profile reference.
      An explicit ``select={"depth": [...]}`` is left to the ordinary path too, which
      already carries a whole list as one comparison (``fan_values`` is then a
      1-tuple holding that list);
    * a **fixed-station** reference (a mooring, say) names its own depth the same
      way, but as one scalar rather than a column -- comparing it against the
      model's default surface would silently score the wrong level (a station that is
      itself *at* the surface, :func:`_reference_at_surface`, is the exception: the
      surface is its depth, so the default stays). Only when the
      caller named no ``depths=`` and no vertical ``select=`` of their own, exactly
      like the profile case; a warning says which depth was chosen and why, since
      unlike a profile's *whole* column, this quietly overrides a real default
      (surface) rather than filling in one that never existed;
    * a **trajectoryProfile** reference still standing as one (a transect whose casts
      are identified is compared as one section, or cast by cast, by
      :func:`_expand_transects` before this runs; only an explicit non-vertical
      ``over=``, or casts that are not identified, keep it whole) is a moving platform
      with no single depth to default to, so this warns that the call is about to
      collapse depth to the surface, pointing at ``depths=``/``select=`` as the way
      out;
    * anything else keeps the ordinary depth fan unchanged.

    ``literal`` says whether the depths this call settled on were named by the
    caller (``depths=``, or their own ``select={"depth": [...]}``) as opposed to
    auto-filled from the reference's own levels or its catalog metadata -- see
    :attr:`Comparison.literal_depths`, which this feeds. Only ever ``True`` for a
    profile-shaped reference (:data:`PROFILE_FEATURE_TYPES`); the fixed-station
    branch's own depth is inferred from metadata, never the caller's, so it is
    always ``False`` even though it also skips the ordinary per-depth fan.
    """
    if calculated:
        return (None,), False, False
    is_depth_fan = fan_key == "depth"
    ref_sel = select_for(select, "reference") if is_depth_fan else {}
    has_vertical_select = (
        any(k in ref_sel for k in _ANY_VERTICAL_KEYS) if is_depth_fan else False
    )
    # A genuinely bare call for this reference -- neither axis collapsed, no
    # explicit depths=/select={"depth": ...} of its own -- is the "keep both axes"
    # shape _is_profile_reference's both_standing= routes to the reference's own
    # depth column below, exactly like the time_collapsed/climatology cases already
    # do, just without narrowing time away too. See _implied_over's matching branch,
    # which reads this decision back off the depth column this then writes into the
    # fanned select (a list, not the surface sentinel).
    both_standing = (
        is_depth_fan
        and explicit_depths is None
        and not has_vertical_select
        and not ref_time_collapsed
        and not ref_time_climatology
    )
    is_profile_ref = is_depth_fan and _is_profile_reference(
        ref,
        over,
        time_collapsed=ref_time_collapsed,
        climatology=ref_time_climatology,
        both_standing=both_standing,
    )
    if is_profile_ref and not has_vertical_select:
        explicit_bands = explicit_depths is not None and (
            is_depth_band(explicit_depths)
            or (
                isinstance(explicit_depths, list | tuple)
                and any(is_depth_band(d) for d in explicit_depths)
            )
        )
        # A band collapses the depth axis rather than standing on it -- it is
        # averaged, not a level to plot against -- so a list of bands is a fan (one
        # collapsed value per band), not a profile's kept y-axis. Falling through to
        # the ordinary per-depth fan below (fan_values) treats it exactly as a
        # non-profile reference already would; only scalar/"surface" levels (or the
        # reference's own, just below) stay standing as one profile.
        #
        # The exception to the exception: layer means of ONE cast. Bands with a vertical
        # mean (depths=[band, band], aggregate={"Z": "mean"}) against a single `profile`
        # are one profile of layers -- a point per band, scored down depth -- not a fan
        # of unrelated scalars, so they stay together as one comparison whose select
        # lists the bands. Only offered when the saved pairs can answer it
        # (Comparison._derivation_plan derives it); anything they cannot keeps today's
        # per-band fan.
        if (
            explicit_bands
            and _feature_type(ref) == "profile"
            and isinstance(explicit_depths, list | tuple)
            and all(is_depth_band(d) for d in explicit_depths)
            and any(k in (aggregate or {}) for k in _VERTICAL_KEYS)
        ):
            from ocean_metrics import pairs

            ok, _ = pairs.derivable(
                {"depth": list(explicit_depths)},
                aggregate or {},
                feature_type="profile",
                obs_levels=_profile_reference_depths(ref, cache),
                detide=_normalize_detide(detide),
            )
            if ok:
                return (list(explicit_depths),), False, True
        if explicit_depths is not None and not explicit_bands:
            levels = (
                list(explicit_depths)
                if isinstance(explicit_depths, list | tuple)
                else [explicit_depths]
            )
            return (levels,), False, True
        if explicit_depths is None:
            levels = _profile_reference_depths(ref, cache)
            return (levels,), False, False
    if is_depth_fan and explicit_depths is None and not has_vertical_select:
        # A reference that measures *at* the surface (a surface buoy) keeps the model's
        # own surface as its default -- the comparison it is for -- rather than the
        # ~0.5 m midpoint of its declared extent (see _reference_at_surface).
        depth = (
            None if _reference_at_surface(ref) else _station_depth_from_metadata(ref)
        )
        if depth is not None:
            import warnings

            from ocean_metrics import _stacklevel

            warnings.warn(
                f"{ref!r} sits at ~{depth:g} m per its catalog entry -- "
                f"comparing the model at {depth:g} m, not the surface. Pass "
                "depths=[...] to override.",
                stacklevel=_stacklevel.find(),
            )
            return (depth,), False, False
        if _feature_type(ref) == "trajectoryProfile":
            # A transect reaches here whole only under an explicit non-vertical
            # over= or with its casts not identified (otherwise _expand_transects has
            # split it into its casts), where it is a moving platform with more
            # than one candidate vertical reading
            # (see _is_profile_reference's own note on it): no natural default the
            # way a profile's own column or a fixed station's metadata depth do.
            # This call is about to fall through to the ordinary fan below, which
            # for a bare call means the surface sentinel -- silent otherwise, so say
            # so once, pointing at the escape hatch.
            import warnings

            from ocean_metrics import _stacklevel

            warnings.warn(
                f"{ref!r} is a trajectoryProfile, compared as a moving platform "
                + (
                    f"because over={over!r} is not vertical (without it, or with "
                    'over="Z", its identified casts are compared as one transect '
                    "or as profiles)"
                    if over is not None
                    else "because its casts are not identified (casts= on the "
                    "catalog entry)"
                )
                + ". A moving "
                "platform has no single depth to default to, so this call collapses "
                "depth to the surface. Pass depths=[...] (or select={'depth': ...}) "
                "to name a depth explicitly.",
                stacklevel=_stacklevel.find(),
            )
    # A profile reference whose vertical select was already explicit (has_vertical_
    # select True) falls through to here with the ordinary fan_values unchanged --
    # see the docstring's third bullet -- but it is still the caller's own literal
    # request, not an auto-fill, so it is marked so as long as it is genuinely a
    # profile-shaped reference (a gridded/timeSeries reference's own vertical
    # select has no "clamp to the deepest observed level" behavior for literal to
    # change, so marking it there would be meaningless, not just unused).
    return fan_values, len(fan_values) > 1, bool(is_profile_ref and has_vertical_select)


def _expand_transects(
    refs: list[str], over: str | None, *, one_transect: bool = False
) -> tuple[list[str], dict[str, list[str]]]:
    """Replace each CTD transect in ``refs`` by its casts, in time order.

    Returns ``(refs, groups)``: the flat list, every transect entry standing as its
    casts (so each check :func:`compare` runs on its references sees them), and
    ``{entry: casts}`` for the entries to compare as **one transect** each.

    A ``trajectoryProfile`` entry is one ship visit to a line of stations, each cast
    at its own time and position, and every cast is a ``profile`` source of its own
    (:mod:`ocean_metrics.casts`). With ``one_transect`` (the caller's request carries
    nothing that needs the casts apart: see :func:`compare`) an entry of more than one
    cast is a group, which compare() stacks into one section, each cast at its own
    time and place. Otherwise -- a lone cast, a vertical ``over=``, or ``one_transect``
    off -- it is compared cast by cast, everything below seeing a plain list of
    profiles, as it is for a list of cast names. An explicit ``over=`` that is not
    vertical keeps the moving-platform reading instead (nothing is expanded or read:
    see :func:`_implied_over`), and so does an entry whose casts are not identified
    (:class:`ocean_metrics.casts.NoCasts`), with a warning saying how to identify them.
    """
    import warnings

    from ocean_metrics import _stacklevel, casts
    from ocean_metrics.operators import _CF_AXES

    if over is not None and _CF_AXES.get(over) != "vertical":
        return refs, {}
    out: list[str] = []
    groups: dict[str, list[str]] = {}
    for ref in refs:
        if not casts.is_transect(ref):
            out.append(ref)
            continue
        try:
            names = casts.names(ref)
        except casts.NoCasts as exc:
            warnings.warn(
                f"{exc} Until then {ref!r} is compared as one moving platform.",
                stacklevel=_stacklevel.find(),
            )
            out.append(ref)
            continue
        if not names:
            raise ValueError(f"{ref!r} is a trajectoryProfile with no casts to compare")
        out.extend(names)
        if one_transect and over is None and len(names) > 1:
            groups[ref] = names
            print(
                f"  {ref!r}: trajectoryProfile of {len(names)} casts -- compared as "
                "one transect, each cast at its own time and place "
                f"(reference=om.cast_names({ref!r}) compares them one by one)"
            )
        else:
            print(
                f"  {ref!r}: trajectoryProfile of {len(names)} "
                f"cast{'' if len(names) == 1 else 's'} -- compared cast by cast"
            )
    return out, groups


def _on_union_levels(aligned, own: list[float], union: np.ndarray, cast: str):
    """Return a cast's aligned lanes on ``union``, NaN where it has no sample.

    ``aligned`` is the child comparison of one cast (:meth:`Comparison.
    _prepare_section_from_casts`), made at that cast's ``own`` levels -- the levels it
    sampled the variable at: sorted, unique, metres positive down, as
    :func:`_profile_reference_depths` gives them for the variable. The lanes
    arrive in that order, on whatever the child's vertical coordinate carries (the
    cast's raw values, a scalar for one level), so the levels are set by *position*
    and stamped as the normalized metres they are; each then lands on its ``union``
    entry (the same level within 1e-6 m) and every other entry is left NaN. Nothing is
    snapped: the lanes keep only what the cast measured. A lane whose level count is
    not ``len(own)`` raises: a guard only, as ``own`` already leaves out the levels a
    lane drops for a missing value.
    """
    import xarray as xr

    from ocean_metrics.operators import resolve_dim

    spots = np.abs(union[:, None] - np.asarray(own, float)[None, :]).argmin(0)
    normalized = depth_convention_module.NORMALIZED_ATTR
    stamp = {"positive": "down", "units": "m", normalized: 1}
    lanes = {}
    for role in ("test", "reference"):
        lane = aligned[role]
        vdim = resolve_dim(lane, "Z")
        if vdim is not None and vdim not in lane.dims:  # a lone level, kept as a scalar
            lane = lane.expand_dims(vdim)
        if vdim is None or lane.sizes[vdim] != len(own):
            raise ValueError(
                f"cast {cast!r}: its {role} lane has "
                f"{None if vdim is None else lane.sizes[vdim]} level(s) along "
                f"{vdim!r}, but the cast has {len(own)} -- cannot place them on the "
                "section's levels."
            )
        lane = lane.assign_coords({vdim: (vdim, union[spots], stamp)})
        lane = lane.reindex({vdim: union})
        lane[vdim].attrs = dict(stamp)
        lanes[role] = lane
    return xr.Dataset(lanes, attrs=aligned.attrs)


def _union_levels(per_cast: list[list[float]]) -> list[float]:
    """Return the sorted levels of all of ``per_cast``, those within 1e-6 m as one."""
    values = np.sort(np.concatenate([np.asarray(v, float) for v in per_cast]))
    merged = [float(values[0])]
    for v in values[1:]:
        if v - merged[-1] > 1e-6:
            merged.append(float(v))
    return merged


def _selected_time(select: dict[str, Any]) -> Any:
    """Return what a ``select`` asks for along time, or ``None`` if it names none.

    Mirrors :func:`_selected_depth`: ``compare()`` writes plain ``"time"``, but a
    ``Comparison`` built directly (or a pair-spec's own side) may use any spelling
    in :data:`ocean_metrics.sources._TIME_KEYS`, and reading only one back would
    silently under-report a caller's own request.

    A scalar ``select={"season": ...}`` is checked first and, if present, is
    what's returned -- the season fan's distinguishing identity, even when a
    time window (narrowing which years feed the climatology) rides alongside
    it in the same select. This is what makes a fanned comparison's metrics
    table, repr, and row titles read the season name, exactly as a resample
    bin's own value does today.
    """
    season = select.get("season")
    if isinstance(season, str):
        return season
    from ocean_metrics.sources import _TIME_KEYS

    for key in _TIME_KEYS:
        if key in select:
            return select[key]
    return None


def _display_time(select: dict[str, Any]) -> Any:
    """The time value a comparison should report in labels/repr/metrics.

    A pair-spec select reports the **test** side, matching :func:`_display_depth`'s
    own precedent: the test side names the figure when the two lanes could
    disagree, which is exactly why a pair-spec select exists.

    A season/months mask (:func:`_is_time_mask`) is reported as its label
    (``"MAM"``, :func:`_time_label`) rather than as the dict, so the metrics table's
    ``time`` column, a pooled label and a row title all read the season's name and a
    grouped table can pivot on it; a ``{"min", "max"}`` window stays a dict, as before.
    """
    value = _selected_time(select_for(select, "test"))
    return _time_label(value) if _is_time_mask(value) else value


def _is_range(value: Any) -> bool:
    """Whether ``value`` is the YAML-friendly ``{"min", "max"}`` range spelling.

    The same shape test :func:`is_depth_band` makes, under a neutral name -- kept
    separate so a longitude/latitude range is not read through depth's name.
    """
    return isinstance(value, dict) and {"min", "max"} <= set(value)


def _selected_region(
    select: dict[str, Any],
) -> tuple[float, float, float, float] | None:
    """Return the lon/lat box a ``select`` asks for, or ``None`` if it names none.

    Both a lon range and a lat range (see
    :func:`ocean_metrics.operators.box_in_spec`) -- a lone range on one axis is a
    meridional/zonal band, not a box, and is not reported here. This reads only
    the *select*, for a map-view title; a box-mean's own region (after the
    horizontal axes are gone) is read back from the aligned data's own attrs
    instead, by :func:`ocean_metrics.plot.series._place_of`.
    """
    from ocean_metrics import operators

    lon_key = next((k for k in operators._POINT_LON_KEYS if k in select), None)
    lat_key = next((k for k in operators._POINT_LAT_KEYS if k in select), None)
    if lon_key is None or lat_key is None:
        return None
    lon_value, lat_value = select[lon_key], select[lat_key]
    if not (_is_range(lon_value) and _is_range(lat_value)):
        return None
    return (
        float(lon_value["min"]),
        float(lat_value["min"]),
        float(lon_value["max"]),
        float(lat_value["max"]),
    )


def _display_region(select: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """The lon/lat box a comparison should report in labels/repr.

    A pair-spec select reports the **test** side, matching :func:`_display_time`
    and :func:`_display_depth`'s own precedent.
    """
    return _selected_region(select_for(select, "test"))


def _time_label(value: Any) -> str:
    """Format one fanned time value for labels/repr.

    A ``{"min", "max"}`` window (:func:`_time_select_value`'s fallback for a
    frequency with no single partial-date spelling) reads as ``"start–stop"``,
    each end sliced to ten characters; anything else — the common case, a
    partial-date string like ``"2010-01"`` — is already its own label.

    A season/months mask (:func:`_is_time_mask`) reads as the season's own name
    (``"MAM"``) or its month abbreviations (``"Mar,Apr,May"``), followed by the
    year window when it carries one (``"MAM 2024-01-01–2024-12-31"``) -- the same
    way the window alone reads, so a metrics table's ``time`` column says which
    months a row's samples came from.
    """
    if _is_time_mask(value):
        if "season" in value:
            what = str(value["season"]).upper()
        else:
            what = ",".join(
                calendar.month_abbr[int(m)] if 1 <= int(m) <= 12 else str(m)
                for m in value["months"]
            )
        if "min" in value or "max" in value:
            lo = str(value["min"])[:10] if "min" in value else ""
            hi = str(value["max"])[:10] if "max" in value else ""
            return f"{what} {lo}–{hi}"
        return what
    if isinstance(value, dict) and {"min", "max"} <= set(value):
        return f"{str(value['min'])[:10]}–{str(value['max'])[:10]}"
    return str(value)


#: How a reduction name reads in a title -- ``"var"`` is a method name, not a word a
#: reader of a figure should have to decode. Anything absent (``"median"``, ``"sum"``,
#: a registered :data:`ocean_metrics.operators.REDUCERS` name) is already its own word.
_REDUCE_WORDS = {"var": "variance", "max": "maximum", "min": "minimum"}

#: The plural of a reduction word, for the bins of an earlier step in a chain
#: ("monthly means", "annual maxima"). Everything else just takes an ``s``.
_REDUCE_PLURALS = {"max": "maxima", "min": "minima", "var": "variances"}

#: Pandas frequency aliases a ``resample`` bin width is spelled with, by the period
#: they name (leading ``1`` already stripped, case-folded) -- both the old (``AS``,
#: ``M``) and new (``YS``, ``ME``) offset spellings, since a spec is written either way.
_PERIOD_WORDS = {
    **dict.fromkeys(("h",), "hourly"),
    **dict.fromkeys(("d",), "daily"),
    **dict.fromkeys(("w",), "weekly"),
    **dict.fromkeys(("m", "ms", "me"), "monthly"),
    **dict.fromkeys(("q", "qs", "qe"), "quarterly"),
    **dict.fromkeys(("a", "as", "y", "ys", "ye"), "annual"),
}

#: ``groupby`` names, by the period they fold the record into.
_GROUPBY_WORDS = {"month": "monthly", "season": "seasonal", "year": "yearly"}


def _step_parts(step: Any) -> tuple[str, str | None, dict[str, Any]]:
    """Split one aggregate step into ``(reduce name, period word, reduce kwargs)``.

    The period word is ``None`` for a plain reduction (the axis is collapsed by it)
    and an adjective ("monthly", "annual") for a ``groupby``/``resample`` step, which
    leaves one value per bin instead.
    """
    if not isinstance(step, dict):
        return str(step), None, {}
    kwargs = {
        k: v
        for k, v in step.items()
        if k not in ("reduce", "groupby", "resample", "seasons", "spread")
    }
    period = None
    if "groupby" in step:
        period = _GROUPBY_WORDS.get(str(step["groupby"]), str(step["groupby"]))
    elif "resample" in step:
        freq = str(step["resample"])
        stem = freq.lstrip("0123456789")
        period = (
            _PERIOD_WORDS.get(stem.lower(), freq)
            if freq[: len(freq) - len(stem)] in ("", "1")
            else freq
        )
    return str(step.get("reduce", "mean")), period, kwargs


def _reduce_word(name: str, kwargs: dict[str, Any], *, plural: bool = False) -> str:
    """One reduction's name as a title word, ``quantile`` carrying its ``q``."""
    word = _REDUCE_WORDS.get(name, name)
    if name == "quantile" and "q" in kwargs:
        word = f"{kwargs['q']:g} quantile"
    if not plural:
        return word
    return _REDUCE_PLURALS.get(name, word + "s")


def describe_aggregate(value: Any) -> str | None:
    """Spell one axis's aggregate value for a title, read-free -- or ``None``.

    Read from the *spec* alone (never the data), so a title can name the statistic a
    map shows before anything has been computed -- a variance map would otherwise be
    titled exactly like a mean map. ``value`` is one axis's entry of an ``aggregate=``
    (a step, or a chain of them -- see :func:`ocean_metrics.operators.final_step`).

    A single plain reduction reads as its statistic ("variance", "maximum"), except
    ``"mean"``, which is ``None``: the unremarkable default a title has never named,
    so every existing mean title stays as it was. A single ``groupby``/``resample``
    is ``None`` too -- the axis survives as panels that say *when* themselves. A
    chain reads ``<final statistic> of <earlier step, as its bins>``, nesting
    leftward through the steps::

        [{"groupby": "month", "reduce": "mean"}, "var"]   variance of monthly means
        [{"resample": "1YS", "reduce": "mean"}, "std"]    std of annual means
        [{"resample": "1YS", "reduce": "max"}, "mean"]    mean of annual maxima
        [{"resample": "1D", "reduce": "range"}, "mean"]   mean of daily ranges

    A chain that *ends* in a ``groupby``/``resample`` names its own last step's bins
    instead ("monthly means of daily maxima"), since those bins are what survive.
    """
    from ocean_metrics.operators import final_step

    if value is None:
        return None
    last = final_step(value)
    steps = list(value) if isinstance(value, list | tuple) else [value]
    name, period, kwargs = _step_parts(last)
    if len(steps) == 1:
        if period is not None or name == "mean":
            return None
        return _reduce_word(name, kwargs)
    head = (
        _reduce_word(name, kwargs)
        if period is None
        else f"{period} {_reduce_word(name, kwargs, plural=True)}"
    )
    bins = []
    for step in reversed(steps[:-1]):
        s_name, s_period, s_kwargs = _step_parts(step)
        bins.append(
            _reduce_word(s_name, s_kwargs)
            if s_period is None
            else f"{s_period} {_reduce_word(s_name, s_kwargs, plural=True)}"
        )
    return f"{head} of {' of '.join(bins)}"


def _time_aggregate(aggregate: dict[str, Any] | None) -> Any:
    """Return the time entry of an ``aggregate`` (a step or a chain), else ``None``."""
    return next((aggregate[k] for k in _TIME_KEYS if k in (aggregate or {})), None)


def _display_time_title(
    select: dict[str, Any], aggregate: dict[str, Any] | None
) -> str | None:
    """Return the time part of a comparison's title: window, led by its statistic.

    ``"variance of monthly means over 2012-01-01–2012-12-31"`` for a chain with a
    window, the bare statistic without one, the window alone for the plain mean (or
    a ``groupby``/``resample``) -- exactly the label the window alone gave before
    :func:`describe_aggregate`, so nothing existing re-titles. ``aggregate`` is read
    as the *test* lane's (:func:`aggregate_for`), matching :func:`_display_time`'s
    own precedent.
    """
    window = _display_time(select)
    phrase = describe_aggregate(_time_aggregate(aggregate_for(aggregate, "test")))
    if phrase is None:
        return None if window is None else _time_label(window)
    return phrase if window is None else f"{phrase} over {_time_label(window)}"


def _normalize_time_value(value: Any) -> Any:
    """Return one ``times=`` list entry in its canonical, cache-stable spelling.

    A :class:`~pandas.Timestamp`/``datetime`` and the string naming the same
    instant must hash to the same cache key
    (:func:`ocean_metrics.cache.key_for`'s ``default=str`` covers either alone, but
    not consistently against each other), so anything that is not already a
    string or the YAML-friendly ``{"min", "max"}`` window is turned into one here,
    once, rather than trusting every downstream reader to agree.
    """
    if isinstance(value, dict) and {"min", "max"} <= set(value):
        return {"min": str(value["min"]), "max": str(value["max"])}
    return value if isinstance(value, str) else str(value)


def _normalize_times(times: Any) -> tuple[str, Any] | None:
    """Return what ``times=`` means: a fan-out kind and its spec, or ``None``.

    ``("bins", spec)``, ``("seasons", spec)``, ``("season_mask", spec)``,
    ``("list", tuple)``, or ``None`` for ``times=None``. A dict names how to
    *derive* bins from the test
    source's own time axis (:func:`_time_bins`) — it must carry
    ``"resample"`` and ``"reduce"``, the same vocabulary
    ``aggregate={"time": ...}`` already uses. ``{"groupby": "season",
    "reduce": ...}`` is the one climatology ``times=`` *can* fan over
    directly, since a season list is a fixed, spec-enumerable set of names --
    no data has to be read to know what the bins are, unlike a real
    calendar's months or years.

    ``{"seasons": [...]}`` with none of ``groupby``/``resample``/``reduce`` is the
    *sample-subset* form (``"season_mask"``): one comparison per season, each
    keeping every sample that falls in that season's months (a time select
    ``{"season": "MAM"}``, see :func:`ocean_metrics.operators.select`) rather than
    averaging them to one value. The comparison keeps its time axis, so a pair of
    point observations stays a series of matched samples -- what
    ``ComparisonSet.pool(by=[..., "time"]).metrics()`` scores a season by.
    ``{"seasons": [...], "groupby": "season", "reduce": "mean"}`` is the other
    one: each season's samples averaged to a single value.

    Anything else names an explicit set of time
    values, one comparison per entry, mirroring how a bare ``depths=50`` is
    sugar for ``depths=(50,)``.

    Seasons are validated here, eagerly, so a typo in ``seasons=[...]`` fails
    before ``compare()`` has opened a single source.
    """
    if times is None:
        return None
    if isinstance(times, dict):
        if is_pair_spec(times):
            raise ValueError(
                "times= fans one question over both lanes, like depths=; it "
                "takes no {'test': ..., 'reference': ...} pair-spec. Use select= "
                "for a per-lane time entry instead."
            )
        if times.get("groupby") == "season":
            if "resample" in times:
                raise ValueError(
                    f"times={times!r} sets both 'groupby': 'season' and "
                    "'resample', which are different ways to fan: 'groupby': "
                    "'season' enumerates a fixed set of season names without "
                    "reading any data, 'resample' derives bins from the test "
                    "source's own time axis. Pick one."
                )
            if "reduce" not in times:
                raise ValueError(
                    f"times={times!r} needs 'reduce' (how each season's "
                    "months collapse, e.g. 'mean') alongside {'groupby': "
                    "'season'} -- the same vocabulary as "
                    "aggregate={'time': ...}. To keep each season's samples "
                    "instead (no averaging), drop 'groupby' and pass "
                    "times={'seasons': [...]}."
                )
            from ocean_metrics import operators

            seasons = operators._validate_seasons(
                times.get("seasons") or operators.DEFAULT_SEASONS
            )
            return "seasons", {**times, "seasons": seasons}
        if (
            "seasons" in times
            and "groupby" not in times
            and "resample" not in times
            and "reduce" not in times
        ):
            from ocean_metrics import operators

            extra = sorted(set(times) - {"seasons"})
            if extra:
                raise ValueError(
                    f"times={times!r} is the sample-subset form "
                    "{'seasons': [...]}, which takes no other key (found "
                    f"{extra}). Narrow which years feed it with select= "
                    "{'time': {'min': ..., 'max': ...}} instead."
                )
            return "season_mask", {
                "seasons": operators._validate_seasons(times["seasons"])
            }
        if "groupby" in times:
            raise ValueError(
                f"times={times!r} names a climatology (every January of the "
                "record folded into one field), which is not a set of time "
                "steps to fan into separate comparisons. Only 'groupby': "
                "'season' names a fixed, spec-enumerable set of bins that "
                "times= can fan over directly; build any other climatology "
                "with aggregate={'time': {'groupby': ...}} instead, then "
                "om.field() to plot its months as panels, or select= to pick "
                "one month out of it."
            )
        if "resample" not in times or "reduce" not in times:
            raise ValueError(
                f"times={times!r} needs both 'resample' (a bin width, e.g. "
                "'1MS') and 'reduce' (how each bin collapses, e.g. 'mean') -- "
                "the same vocabulary as aggregate={'time': ...} -- or "
                "'groupby': 'season' (with 'reduce') to average each season "
                "to one value, or {'seasons': [...]} alone to keep each "
                "season's samples. Or pass an explicit list of time values "
                "instead, one comparison per entry."
            )
        if times["reduce"] == "pool":
            extra = sorted(set(times) - {"resample", "reduce"})
            if extra:
                raise ValueError(
                    f"times={times!r}: 'reduce': 'pool' keeps every step of a bin as a "
                    f"sample and takes no other key (found {extra})."
                )
        return "bins", dict(times)
    values = (
        (times,)
        if isinstance(times, str) or not hasattr(times, "__iter__")
        else tuple(times)
    )
    return "list", tuple(_normalize_time_value(v) for v in values)


def _time_bins(source: str, freq: str, window: Any) -> list[tuple[Any, Any]]:
    """Return ``(bin_start, bin_last_value)`` for every resample bin with data.

    Coordinate-only — like :func:`ocean_metrics.operators._bin_counts`, which finds
    the bin edges here, reads: "a time coordinate is a small in-memory index and
    already carries everything the count needs" — so resolving ``times=``'s dict
    form against a lazily-opened, multi-file model run costs nothing like opening
    the data itself would. ``window`` narrows which part of the axis counts,
    mirroring how ``depths=`` can default from a select entry already present.
    True of the ordinary :func:`~ocean_metrics.sources.read` here too, including for
    a ROMS test lane: :func:`ocean_metrics.roms.standardize` no longer derives
    geographic velocity eagerly (see its own ``derive_velocity=``, default
    ``False``), so this pays only for the open, never for a dask graph this
    function would immediately throw away except for the time axis.

    ``bin_last_value`` is each bin's own *realized* last timestamp, found by
    comparison (``searchsorted``) against the real coordinate values — never by
    adding an offset to a bin's start, which means something different for a
    360-day ROMS calendar than for real dates and has to work identically for
    both (see :func:`_time_select_value`, the only reader of this).
    """
    import pandas as pd
    import xarray as xr

    from ocean_metrics import operators
    from ocean_metrics.sources import read

    obj = read(source)
    dim = operators.resolve_dim(obj, "time")
    if dim is None:
        raise ValueError(
            f"{source!r} has no time axis, so times= has nothing to fan over."
        )
    index = obj.indexes.get(dim)
    if not isinstance(index, pd.DatetimeIndex | xr.CFTimeIndex):
        raise ValueError(
            f"{source!r}'s time axis is not a decoded calendar axis"
            f"{f' ({type(index).__name__})' if index is not None else ''}, so "
            "times= cannot bin it into calendar periods. This is usually a "
            "climatology read with decode_times=False -- give it a fixed "
            "select= instead of times=, or aggregate={'time': 'mean'}."
        )
    if window is not None:
        # A slice-shaped window that matches nothing comes back empty, size 0,
        # below; a bare period string ("2099-01") that matches nothing raises its
        # own KeyError instead (operators.select's empty-period restatement).
        # Both mean the same thing here -- normalize to one ValueError so a
        # caller (and compare()'s skip_missing) has one exception type to catch.
        try:
            obj = operators.select(obj, {dim: window})
        except KeyError as err:
            raise ValueError(
                f"times=...'s window {window!r} matched no data in {source!r} "
                f"along its time axis: {err}"
            ) from err
        if dim not in obj.dims and dim in obj.coords:
            # A full timestamp (what `time: latest` resolves to) selects one step
            # as a scalar and drops the axis: that is one step of data, not none.
            obj = obj.expand_dims(dim)
        if obj.sizes.get(dim, 0) == 0:
            raise ValueError(
                f"times=...'s window {window!r} matched no data in {source!r} "
                "along its time axis."
            )
    if obj.sizes.get(dim, 0) == 0:
        # Not a windowing outcome (that case is caught above with a message
        # naming the window) -- the source's time axis is empty outright, which
        # xarray's own .resample() refuses with a much less legible error.
        raise ValueError(f"{source!r} has no data along its time axis.")
    counts = operators._bin_counts(obj[dim], freq)
    edges = counts[dim].values
    values = np.sort(np.asarray(obj[dim].values))
    bin_of = np.searchsorted(edges, values, side="right") - 1
    bins = []
    for i, (edge, n) in enumerate(zip(edges, counts.values, strict=True)):
        if n <= 0:
            continue
        bins.append((edge, values[bin_of == i].max()))
    if not bins:
        window_note = f" within {window!r}" if window is not None else ""
        raise ValueError(
            f"times={{'resample': {freq!r}, ...}} found no bins with any data "
            f"in {source!r}{window_note}."
        )
    return bins


def _time_select_value(bin_start: Any, bin_last: Any, freq: str) -> Any:
    """The per-bin select value for one resample bin.

    A whole calendar unit (year/month/day, unit multiplier 1) already names the
    whole bin as a partial-date string, sliced to that resolution — ``"2010-01"``
    is all of January, xarray's own indexing, and the same idiom
    :func:`ocean_metrics.operators._bin_label` uses (numpy or cftime alike, since
    both spell their first few characters the same way). Anything coarser or
    irregular (``"3MS"``, ``"10D"``, hourly) has no single partial-date spelling,
    so the bin's own realized span is written out as the ``{"min", "max"}``
    window :func:`ocean_metrics.operators.select` already reads.
    """
    import pandas as pd

    try:
        offset = pd.tseries.frequencies.to_offset(freq)
        unit = offset.rule_code.split("-")[0]
        n = offset.n
    except ValueError:
        unit, n = None, None
    width = {"YS": 4, "YE": 4, "MS": 7, "ME": 7, "D": 10}.get(unit) if n == 1 else None
    if width is not None:
        return str(bin_start)[:width]
    return {"min": str(bin_start), "max": str(bin_last)}


def _stamp_text(stamp: Any) -> str:
    """Spell one time step as a timestamp a time select reads as an instant."""
    import pandas as pd

    if isinstance(stamp, np.datetime64):
        return pd.Timestamp(stamp).isoformat()
    return stamp.isoformat() if hasattr(stamp, "isoformat") else str(stamp)


#: What :meth:`Comparison._follow_steps` treats as "could not look": a source or entry
#: that does not resolve or open (``LookupError``/``OSError``), or coordinates that do
#: not decode into a calendar (``ValueError``). A ``TypeError`` or ``AttributeError``
#: is a defect in this package, not a data problem, and is left to surface.
_FOLLOW_OPEN_ERRORS = (LookupError, ValueError, OSError)


def _test_steps(source: str, selects: Sequence[Any] = ()) -> np.ndarray | None:
    """List ``source``'s calendar time steps, cut by each time-select in ``selects``.

    Coordinate-only, like :func:`_time_bins`: the source is opened (memoized) for its
    time index and nothing else, and each entry of ``selects`` -- a period string, a
    ``{"min", "max"}`` window, a month mask, a full timestamp -- is applied to that
    index the way :func:`ocean_metrics.operators.select` applies it to the data, so what
    comes back is exactly the steps a lane with that select keeps. ``None`` when the
    source has no decoded calendar time axis (nothing to list). A scalar select that
    snaps to one step comes back as a one-element array; one that matches nothing, an
    empty one.
    """
    import pandas as pd
    import xarray as xr

    import ocean_metrics as om
    from ocean_metrics import operators

    obj = om.read(source)
    dim = operators.resolve_dim(obj, "time")
    index = obj.indexes.get(dim) if dim is not None else None
    if not isinstance(index, pd.DatetimeIndex | xr.CFTimeIndex):
        return None
    steps = xr.Dataset(coords={dim: index})
    for value in selects:
        steps = operators.select(steps, {dim: value})
        if dim not in steps.dims:
            steps = steps.expand_dims(dim)
    return np.asarray(steps[dim].values)


def _is_calendar_time_value(value: Any) -> bool:
    """Report whether a time-select value names dates (a string, window, mask or list).

    ``False`` for a number or a list/window of numbers -- the raw position on an
    undecoded climatology axis (``{"time": 396.5}``), which that axis answers itself.
    A window with an open end, a slice, and a month mask all count by what they *can*
    hold: dates.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int | float | np.number):
        return False
    if isinstance(value, dict):
        if {"season", "months"} & set(value):
            return True
        ends = [v for k, v in value.items() if k in ("min", "max") and v is not None]
        return all(_is_calendar_time_value(v) for v in ends)
    if isinstance(value, slice):
        ends = (value.start, value.stop)
        return all(_is_calendar_time_value(v) for v in ends if v is not None)
    if isinstance(value, list | tuple):
        return all(_is_calendar_time_value(v) for v in value)
    return True


def _fanned_time_select(sel: dict[str, Any], value: Any) -> dict[str, Any]:
    """Write ``value`` into ``sel``'s time entry on both sides, replacing any there.

    The time analog of :func:`_fanned_select`'s strip-then-write-back: ``times=``
    is sugar that *replaces* whatever time entry ``select`` already carried (its
    only role there was narrowing which bins to fan over — see ``compare()``'s
    window handling), and writes the fanned value back under plain ``"time"``,
    the spelling every one of ``compare()``'s own selections uses.
    """
    from ocean_metrics.sources import _TIME_KEYS

    def _strip(side: dict[str, Any] | None) -> dict[str, Any]:
        return {k: v for k, v in (side or {}).items() if k not in _TIME_KEYS}

    if is_pair_spec(sel):
        return {
            "test": {**_strip(sel["test"]), "time": value},
            "reference": {**_strip(sel["reference"]), "time": value},
        }
    return {**_strip(sel), "time": value}


def _time_window_entry(side: dict[str, Any] | None) -> dict[str, str] | None:
    """The ``{"min", "max"}`` year window a select side's time entry names, else ``None``.

    Only the window spelling counts (a plain range of times, with or without one
    end); a scalar, a list or a mask is not a window and reads as ``None`` here.
    Values are stringified so a ``Timestamp`` and its string hash alike
    (:func:`_normalize_time_value`'s reasoning).
    """
    from ocean_metrics.sources import _TIME_KEYS

    for key in _TIME_KEYS:
        value = (side or {}).get(key)
        if (
            isinstance(value, dict)
            and not _is_time_mask(value)
            and ({"min", "max"} & set(value))
            and not set(value) - {"min", "max"}
        ):
            return {k: str(v) for k, v in value.items()}
    return None


def _season_mask(season: str, window: dict[str, str] | None) -> dict[str, str]:
    """One season's time-mask select value: ``{"season": "MAM"[, "min", "max"]}``.

    Canonical (season upper-cased, the window's keys in ``min``/``max`` order) so the
    spelling that reaches the cache key is the same however the caller wrote it.
    """
    mask = {"season": str(season).upper()}
    for key in ("min", "max"):
        if window is not None and key in window:
            mask[key] = window[key]
    return mask


def _fanned_mask_select(sel: dict[str, Any], season: str) -> dict[str, Any]:
    """Write one season's time mask into ``sel``'s time entry, on both sides.

    The sample-subset analog of :func:`_fanned_time_select`: the time entry becomes
    ``{"season": season}`` (:func:`_season_mask`), the spelling
    :func:`ocean_metrics.operators.select` applies as a window, then a month mask. Unlike
    that function, an existing ``{"min", "max"}`` year window on a side is *kept* --
    merged into the mask -- since a window narrowing which years feed each season is
    orthogonal to the season itself. A side's other time entries are replaced
    (``compare()`` warns about them once). Nothing is written to ``aggregate``: the
    mask keeps the time axis, so the comparison stays a series of matched samples.
    """
    from ocean_metrics.sources import _TIME_KEYS

    def _side(side: dict[str, Any] | None) -> dict[str, Any]:
        kept = {k: v for k, v in (side or {}).items() if k not in _TIME_KEYS}
        return {**kept, "time": _season_mask(season, _time_window_entry(side))}

    if is_pair_spec(sel):
        return {"test": _side(sel["test"]), "reference": _side(sel["reference"])}
    return _side(sel)


def _merged_time_aggregate(aggregate: Any, time_entry: dict[str, Any]) -> Any:
    """Fold ``times=``'s reduction into ``aggregate``, on both sides of a pair-spec.

    Only for ``times=``'s dict form. The bin has *already* been isolated by the
    per-bin ``select`` (:func:`_fanned_time_select` writes the period value under
    ``"time"``), so all the aggregate has to do is *collapse* that one bin to the
    single map a ``Comparison`` requires (:func:`_require_reduced`). That is a
    plain reduction over the time axis — not another ``resample``: resample keeps
    the axis standing (one period start per bin), which for a single selected bin
    would now merely be squeezed away by :func:`_require_reduced` rather than
    reduced. ``'resample'`` is dropped anyway, keeping only ``'reduce'`` and any
    reduction kwargs (e.g. ``q``): saying "reduce this one bin" is the honest
    spelling of what's happening, truer than resampling a single bin and leaning
    on the squeeze to clean up after it.
    """
    reduction = {k: v for k, v in time_entry.items() if k != "resample"}
    if is_pair_spec(aggregate):
        return {
            "test": {**(aggregate.get("test") or {}), "time": reduction},
            "reference": {**(aggregate.get("reference") or {}), "time": reduction},
        }
    return {**(aggregate or {}), "time": reduction}


def _has_time_entry(spec: Any) -> bool:
    """Whether a normalized select/aggregate names a time entry, either side."""
    from ocean_metrics.sources import _TIME_KEYS

    sides = (
        (spec.get("test") or {}, spec.get("reference") or {})
        if is_pair_spec(spec)
        else (spec or {},)
    )
    return any(k in side for side in sides for k in _TIME_KEYS)


def _has_season_entry(spec: Any) -> bool:
    """Whether a normalized select names an existing ``"season"`` entry, either side."""
    sides = (
        (spec.get("test") or {}, spec.get("reference") or {})
        if is_pair_spec(spec)
        else (spec or {},)
    )
    return any("season" in side for side in sides)


def _fanned_season_select(sel: dict[str, Any], season: str) -> dict[str, Any]:
    """Write ``{"season": season}`` into ``sel`` on both sides, keeping any time entry.

    Unlike :func:`_fanned_time_select`'s bins form -- which *replaces* a select's
    time entry with the fanned bin value, since a resample bin already narrows
    the raw time axis directly -- a season select narrows an axis the aggregate
    itself creates, not the raw one. So an existing time entry is left exactly
    as it was: an ordinary narrowing of which years feed the climatology,
    orthogonal to which season group comes back out of it.
    """
    if is_pair_spec(sel):
        return {
            "test": {**(sel.get("test") or {}), "season": season},
            "reference": {**(sel.get("reference") or {}), "season": season},
        }
    return {**(sel or {}), "season": season}


def _merged_season_aggregate(
    aggregate: Any, time_entry: dict[str, Any], season: str
) -> Any:
    """Fold ``times=``'s season entry into ``aggregate``, on both sides of a pair-spec.

    Unlike :func:`_merged_time_aggregate`'s bins form, ``groupby`` is *not*
    dropped: ``select={"season": ...}`` (:func:`_fanned_season_select`) narrows
    an axis the aggregate itself has to create -- there is no raw ``"season"``
    axis on the source to select against directly -- so each fanned comparison
    still runs its own season groupby, restricted via ``seasons`` to computing
    only the one season it needs.
    """
    reduction = {k: v for k, v in time_entry.items() if k != "seasons"}
    reduction["seasons"] = [season]
    if is_pair_spec(aggregate):
        return {
            "test": {**(aggregate.get("test") or {}), "time": reduction},
            "reference": {**(aggregate.get("reference") or {}), "time": reduction},
        }
    return {**(aggregate or {}), "time": reduction}


def _side_aggregate_label(side: dict[str, Any] | None) -> str:
    """Spell one lane's whole aggregate for a member label: every axis, by its phrase.

    :func:`describe_aggregate` is deliberately silent on the plain mean (a title has
    never named it), which is exactly wrong for a label whose job is to tell two
    members apart -- "mean" has to be a word here -- so a ``None`` from it falls back
    to the step's own reduction word (``"mean"``, ``"monthly means"``). The time axis
    reads bare; any other axis is led by its name (``"lat mean"``), since a bare
    "mean" would not say what was averaged.
    """
    from ocean_metrics.operators import final_step

    if not side:
        return "unaggregated"
    parts = []
    for axis, value in side.items():
        phrase = describe_aggregate(value)
        if phrase is None:
            name, period, kwargs = _step_parts(final_step(value))
            phrase = _reduce_word(name, kwargs, plural=period is not None)
            if period is not None:
                phrase = f"{period} {phrase}"
        parts.append(phrase if axis in _TIME_KEYS else f"{axis} {phrase}")
    return ", ".join(parts)


def _aggregate_label(spec: Any) -> str:
    """Spell a whole (normalized) aggregate spec as a member label.

    ``{"time": "mean"}`` is ``"mean"``; ``{"time": [{"groupby": "month", "reduce":
    "mean"}, "var"]}`` is ``"variance of monthly means"``. A pair-spec whose two
    sides read the same is spelled once, otherwise ``"test <a>, reference <b>"``.
    """
    if not is_pair_spec(spec):
        return _side_aggregate_label(spec)
    test, reference = (
        _side_aggregate_label(spec["test"]),
        _side_aggregate_label(spec["reference"]),
    )
    return test if test == reference else f"test {test}, reference {reference}"


def _aggregate_fan(aggregate: Any, *, caller: str) -> list[tuple[Any, str]]:
    """Return ``[(normalized spec, label), ...]`` for a top-level ``aggregate=[...]``.

    A list *at the top* of ``aggregate=`` is a fan of whole specs -- one member per
    entry, like ``variables=``/``depths=`` -- and is never confused with a chain of
    steps on one axis, which is a list *under* an axis (``{"time": [step, step]}``):
    the former holds dicts (or ``None``), the latter lives inside one. Each entry is a
    plain spec or a ``{"test", "reference"}`` pair-spec, validated and normalized the
    way a single ``aggregate=`` is (:func:`_normalize_pair`). Entries that normalize
    to the same spec (compared through :func:`_canonical`, the same dumps the cache
    key and pooling use) are dropped with a note rather than drawn twice. Labels are
    :func:`_aggregate_label`; if two distinct specs still read alike (pair-specs that
    differ in a way the label does not show), the later ones are numbered so the
    members stay distinguishable.
    """
    if not aggregate:
        raise ValueError(
            f"{caller} got aggregate=[] -- an empty list names no statistic to "
            "fan over. Pass one spec, or a list of them: "
            "aggregate=[{'time': 'mean'}, {'time': [{'groupby': 'month', "
            "'reduce': 'mean'}, 'var']}]."
        )
    specs: list[Any] = []
    seen: dict[str, int] = {}
    for i, raw in enumerate(aggregate):
        if raw is not None and not isinstance(raw, dict):
            raise TypeError(
                f"{caller}: aggregate[{i}] is {raw!r}, but a top-level aggregate list "
                "holds whole specs (dicts), one per member. To chain steps on one "
                "axis put the list under the axis instead: "
                "aggregate={'time': [{'groupby': 'month', 'reduce': 'mean'}, 'var']}."
            )
        spec = _normalize_pair(raw, "aggregate")
        key = _canonical(spec)
        if key in seen:
            print(f"  aggregate[{i}] repeats aggregate[{seen[key]}]; dropped")
            continue
        seen[key] = i
        specs.append(spec)
    labels = [_aggregate_label(s) for s in specs]
    counts: dict[str, int] = {}
    for n, label in enumerate(labels):
        counts[label] = counts.get(label, 0) + 1
        if counts[label] > 1:
            labels[n] = f"{label} ({counts[label]})"
    return list(zip(specs, labels, strict=True))


def _resolve_compare_variable(v: Any) -> Any:
    """Resolve one ``variables=`` entry to its canonical standard_name(s), once.

    A string goes through the vocabulary (warning once if what was given wasn't
    already the canonical form); a pair-spec resolves each side the same way; any
    other dict (a combination spec) passes through. Module level so
    :func:`_compare_aggregate_fan` can resolve up front too, and the warning fires
    once per variable rather than once per aggregate spec the call fans over.
    """
    from ocean_metrics.vocabulary import resolve_and_report

    if isinstance(v, dict):
        # Validated for every dict up front, not only ones that already pass
        # is_pair_spec (which requires *both* keys and so can never itself
        # observe a one-sided pair) -- otherwise a one-sided {"test": ...} in a
        # multi-variable variables=[...] surfaces only later, mid-fan-out, in
        # Comparison.__init__, after earlier variables have already aligned.
        _require_pair_spec(v)
    if is_pair_spec(v):
        return {
            **v,
            "test": (
                resolve_and_report(v["test"], context="compare variables=")
                if isinstance(v["test"], str)
                else v["test"]
            ),
            "reference": (
                resolve_and_report(v["reference"], context="compare variables=")
                if isinstance(v["reference"], str)
                else v["reference"]
            ),
        }
    return (
        resolve_and_report(v, context="compare variables=") if isinstance(v, str) else v
    )


def _compare_aggregate_fan(kwargs: dict[str, Any]) -> ComparisonSet:
    """Run :func:`compare` once per spec of a top-level ``aggregate=[...]`` list.

    ``kwargs`` is the caller's whole argument set. Each spec goes through the full
    machinery on its own (variable, depth and ``times=`` fans, profile-reference
    defaults -- several of which read the aggregate), so a member is exactly the
    comparison the same call with that one spec would have built, cache key included;
    the pooled set is ordered by spec, then by whatever order that call fans in.
    With more than one spec, each member's label gets its aggregate's phrase appended
    (``"temperature surface variance of monthly means"``) -- with one, nothing varies
    and the labels are untouched, as with ``variables=[v]``.
    """
    fan = _aggregate_fan(kwargs["aggregate"], caller="compare()")
    times_fan = _normalize_times(kwargs.get("times"))
    # A spec with its own time entry cannot be combined with the resample/season
    # forms of times= (see compare()); the single-spec call refuses it too, but only
    # once reached -- say so before the first spec's members have been aligned.
    if times_fan is not None and times_fan[0] in ("bins", "seasons"):
        for spec, label in fan:
            if _has_time_entry(spec):
                raise ValueError(
                    f"compare() got both times={kwargs['times']!r} and an aggregate= "
                    f"list whose entry {label!r} has a time entry: times= already "
                    "says how each bin reduces, so a separate aggregate time entry "
                    "would conflict with it. Drop times=, or give the list entries "
                    "no time entry."
                )
    kwargs = {
        **kwargs,
        "variables": [_resolve_compare_variable(v) for v in kwargs["variables"]],
    }
    members: list[Comparison] = []
    for n, (spec, label) in enumerate(fan, start=1):
        if len(fan) > 1:
            print(f"  aggregate {n}/{len(fan)}: {label}")
        sub = compare(**{**kwargs, "aggregate": spec})
        for c in sub:
            if len(fan) > 1:
                c.label = f"{c.label} {label}" if c.label else label
            members.append(c)
    return ComparisonSet(members)


def _merged_select(base: Any, labelled: Any) -> Any:
    """``labelled`` laid over ``base``: two normalized selects, either a pair-spec.

    A plain dict over a plain dict is the dict union, the labelled entry winning
    axis by axis. Where either is a ``{"test", "reference"}`` pair-spec the result
    is one, each lane merged from its own side (a plain one standing for both
    lanes), so a base pair-spec -- which is what a suite page's time window makes of
    ``select`` -- still takes a plain labelled entry.
    """
    if not (is_pair_spec(base) or is_pair_spec(labelled)):
        return {**base, **labelled}
    return {
        role: {**select_for(base, role), **select_for(labelled, role)}
        for role in ("test", "reference")
    }


def selects_entry_parts(entry: Any) -> tuple[Any, Any]:
    """Split one ``selects=`` entry into ``(select, own_aggregate)``.

    The ``{"select": ..., "aggregate": ...}`` form is a non-empty dict whose keys are
    only ``select`` and/or ``aggregate`` -- neither is an axis, so it cannot be a plain
    select; its ``aggregate`` (``None`` when absent) replaces the call's for that entry.
    Anything else is a plain select with no aggregate of its own.
    """
    if isinstance(entry, dict) and entry and set(entry) <= {"select", "aggregate"}:
        return entry.get("select"), entry.get("aggregate")
    return entry, None


def _compare_selects_fan(kwargs: dict[str, Any]) -> ComparisonSet:
    """Run :func:`compare` once per labelled select of ``selects={label: select}``.

    ``kwargs`` is the caller's whole argument set. Each entry is validated and
    normalized the way ``select=`` is, merged over the shared ``select=``
    (:func:`_merged_select`) and run through the whole call on its own -- so a member
    is exactly the comparison the same call with that one merged select (and
    aggregate) would have built, cache key included -- and its members are labelled
    with the entry's label:
    exactly it when the entry formed one comparison, else appended to each member's
    own (``"temperature Equator"``), so a stacked section plot's rows read as the
    labelled selects. Entries are run in the order given; one that forms nothing
    (every pair skipped) contributes nothing, like any other skipped pair.

    This fan is outermost: an entry's aggregate (its own ``{"select", "aggregate"}``
    one, else the call's) goes to its comparison as given, so a list -- the call's
    ``aggregate=[...]`` or one an entry carries -- fans *within* that entry (see
    :func:`_compare_aggregate_fan`), an entry with its own aggregate never inheriting
    the call's list. The pooled set is therefore ordered entry by entry, then by
    each entry's own aggregate fan; an entry fanning to several members labels them
    ``"<member label> <entry label>"``.
    """
    selects = kwargs["selects"]
    if not isinstance(selects, dict) or not selects:
        raise ValueError(
            "compare() takes selects={label: select, ...}, a non-empty dict of "
            f"labelled selects, got {selects!r}."
        )
    base = _normalize_pair(kwargs.get("select"), "select", normalize_side=as_select)
    # every entry is checked before the first one runs, so a bad one is not found
    # only after the earlier ones have been aligned
    entries: list[tuple[str, Any, Any]] = []
    for label, raw in selects.items():
        if not isinstance(label, str) or not label:
            raise ValueError(
                f"compare() selects= labels must be non-empty strings, got {label!r}."
            )
        raw, own_aggregate = selects_entry_parts(raw)
        aggregate = kwargs.get("aggregate") if own_aggregate is None else own_aggregate
        entry = _normalize_pair(raw, f"selects[{label!r}]", normalize_side=as_select)
        if isinstance(aggregate, list | tuple):
            # a list fans inside the entry; validate it here, before anything runs
            _aggregate_fan(aggregate, caller=f"compare() selects[{label!r}]")
        entries.append((label, _merged_select(base, entry), aggregate))
    members: list[Comparison] = []
    for n, (label, merged, aggregate) in enumerate(entries, start=1):
        if len(entries) > 1:
            print(f"  select {n}/{len(entries)}: {label}")
        sub = compare(
            **{**kwargs, "select": merged, "aggregate": aggregate, "selects": None}
        )
        for c in sub:
            c.label = label if len(sub) == 1 else f"{c.label} {label}"
            members.append(c)
    return ComparisonSet(members)


#: Numbers (``0.0022``, ``2024-08-01``, ``51``) vary pair to pair in an otherwise
#: identical warning, so they are masked when deciding two warnings are the same one.
_NUMBER = re.compile(r"\d+(?:\.\d+)?")

#: How many distinct reference names a collapsed warning's ``[×N pairs: ...]`` lists.
_SUMMARY_NAMES = 5


def _warning_template(text: str, ref: str | None, test: str | None) -> str:
    """``text`` with this pair's names and every number masked, for grouping.

    Two warnings are "the same one" when they differ only in which reference/test
    they were raised for and in their numbers. Names are matched as whole words so a
    model called ``his`` is not found inside "this".
    """
    for name, mask in sorted(
        ((n, m) for n, m in ((ref, "<reference>"), (test, "<test>")) if n),
        key=lambda nm: -len(nm[0]),
    ):
        text = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", mask, text
        )
    return _NUMBER.sub("N", text)


def _summarize_warnings(
    records: Sequence[tuple[Any, ...]],
) -> list[tuple[type[Warning], Any, tuple[str, int] | None]]:
    """Collapse warnings that repeat once per pair into one, in first-seen order.

    ``records`` are ``(category, message, pair[, where])``, ``pair`` being the
    ``(reference, test, variable)`` the warning was raised for (``None`` outside any
    pair) and ``where`` the ``(filename, lineno)`` it was raised from. Warnings with
    the same category and :func:`_warning_template` become one entry (a pair's own
    differing texts of one template stay apart): the first occurrence's full
    message, plus ``[×3]`` when it recurred, or
    ``[×24 pairs: a, b, c, d, e, … (+19 more)]`` when it recurred across pairs. A
    warning seen once comes back untouched (the original message object). Each
    result is ``(category, message, where)``, ``where`` being the first
    occurrence's own.
    """
    groups: dict[tuple[type[Warning], str, int], dict[str, Any]] = {}
    # Per pair, the distinct texts each template has taken so far: two different
    # texts of one template from the *same* pair (the 20-30 m and the 40-50 m layer
    # of one reference) are different warnings -- the numbers are the substance --
    # so they number apart and only merge with their counterparts from other pairs.
    seen: dict[tuple[Any, type[Warning], str], list[str]] = {}
    for category, message, pair, *rest in records:
        where = rest[0] if rest else None
        ref, test = (pair[0], pair[1]) if pair else (None, None)
        template = _warning_template(str(message), ref, test)
        texts = seen.setdefault((pair, category, template), [])
        if str(message) not in texts:
            texts.append(str(message))
        key = (category, template, texts.index(str(message)))
        group = groups.setdefault(
            key,
            {
                "message": message,
                "where": where,
                "hits": 0,
                "pairs": {},
                "refs": {},
            },
        )
        group["hits"] += 1
        if pair is not None and pair[0] is not None:
            group["pairs"][pair] = None
            group["refs"][pair[0]] = None
    out: list[tuple[type[Warning], Any, tuple[str, int] | None]] = []
    for (category, _, _), group in groups.items():
        message, where = group["message"], group["where"]
        n_pairs = len(group["pairs"])
        if n_pairs > 1:
            names = list(group["refs"])
            shown = ", ".join(names[:_SUMMARY_NAMES])
            more = (
                f", … (+{len(names) - _SUMMARY_NAMES} more)"
                if len(names) > _SUMMARY_NAMES
                else ""
            )
            suffix = f"[×{n_pairs} pairs: {shown}{more}]"
        elif group["hits"] > 1:
            suffix = f"[×{group['hits']}]"
        else:
            out.append((category, message, where))
            continue
        out.append((category, f"{str(message).rstrip()} {suffix}", where))
    return out


class _PairLog:
    """Context for compare()'s pair loop: one summary warning per repeated warning.

    A ``compare()`` over many references, tests and variables raises the same
    warning once per pair -- thousands of lines in a notebook, most of them one
    message with a different name in it. This records what the loop warns, and when
    it ends (normally or on an exception, which still propagates) re-emits each
    distinct warning once, at the caller's own line, noting how many pairs it hit
    (see :func:`_summarize_warnings`). Pairs also skipped for a declared
    no-overlap are listed in one line instead of one each.

    ``warnings.catch_warnings`` swaps process-wide state and is not thread-safe, so
    this only works because the pair loop is sequential; code inside it that
    silences warnings with its own ``catch_warnings`` nests inside this one and
    restores it on exit, so is unaffected. Each summary is re-raised from the place
    its first warning came from (``warnings.warn_explicit``), not from the caller's
    line, so the caller's filters see what they would have seen originally -- a
    library's ``DeprecationWarning`` Python hides by default stays hidden, and a
    filter set to ``"error"`` turns the re-raise into an exception (after the
    others' summaries are lost, as the first raise unwinds). It is entered by
    :func:`_summarize_pair_warnings` around the whole call, and found from inside the
    loop through :data:`_ACTIVE_PAIR_LOG`, so the loop's body needs no ``with``.
    """

    def __init__(self) -> None:
        self._cm: Any = None
        self._log: list[Any] = []
        # (index into the log where this pair began, pair) -- the pair a record
        # belongs to is the last mark at or before its index.
        self._marks: list[tuple[int, tuple[str | None, str | None, str] | None]] = [
            (0, None)
        ]
        self._disjoint: dict[str, list[tuple[str, str]]] = {}
        self._token: Any = None

    def set_pair(self, ref: str | None, test: str | None, label: str) -> None:
        """Say which pair the warnings raised from here on belong to."""
        self._marks.append((len(self._log), (ref, test, label)))

    def note_disjoint(self, test: str, ref: str, axes: str) -> None:
        """Remember a pair skipped for declared extents that never meet on ``axes``."""
        self._disjoint.setdefault(axes, []).append((test, ref))

    def __enter__(self) -> Self:
        import warnings

        self._cm = warnings.catch_warnings(record=True)
        self._log = self._cm.__enter__()
        warnings.simplefilter("always")
        self._token = _ACTIVE_PAIR_LOG.set(self)
        return self

    def __exit__(self, *exc_info: object) -> bool:
        _ACTIVE_PAIR_LOG.reset(self._token)
        self._cm.__exit__(*exc_info)
        self.print_disjoint()
        self._emit()
        return False

    def print_disjoint(self) -> None:
        """Say the no-overlap skips so far (once, then forget them)."""
        disjoint, self._disjoint = self._disjoint, {}
        for axes, pairs in disjoint.items():
            if len(pairs) == 1:
                tst, ref = pairs[0]
                print(
                    f"  skipped {tst!r} vs {ref!r}: no declared overlap in {axes} "
                    "(om.catalog.overlap shows the bounds)"
                )
                continue
            shown = ", ".join(f"{t!r} vs {r!r}" for t, r in pairs[:_SUMMARY_NAMES])
            more = (
                f", … (+{len(pairs) - _SUMMARY_NAMES} more)"
                if len(pairs) > _SUMMARY_NAMES
                else ""
            )
            print(
                f"  skipped {len(pairs)} pair(s) with no declared overlap in "
                f"{axes}: {shown}{more} (om.catalog.overlap shows the bounds)"
            )

    def _emit(self) -> None:
        import bisect
        import warnings

        starts = [m[0] for m in self._marks]
        records = [
            (
                w.category,
                w.message,
                self._marks[bisect.bisect_right(starts, i) - 1][1],
                (w.filename, w.lineno),
            )
            for i, w in enumerate(self._log)
        ]
        modules = _module_names()
        for category, message, (filename, lineno) in _summarize_warnings(records):
            # Re-raised from where the first one came from, not from the caller's
            # line, so the user's filters decide exactly as they would have: a
            # library's DeprecationWarning that Python hides by default stays hidden.
            warnings.warn_explicit(
                message,
                category,
                filename,
                lineno,
                module=modules.get(filename) or _module_for(filename),
                registry=None,
            )


def _module_names() -> dict[str, str]:
    """Map each imported module's source file to its name, for filter matching."""
    import sys

    names: dict[str, str] = {}
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if isinstance(file, str):
            names.setdefault(file, name)
    return names


def _module_for(filename: str) -> str | None:
    """Return the module name a warning from an unimported ``filename`` carries.

    A ``module=`` filter (``"ignore::DeprecationWarning:xarray"``, or Python's own
    ``default::DeprecationWarning:__main__``) matches the *module name*, which a
    recorded warning does not keep. A source file that is no module's and does not
    exist on disk is a notebook cell or interactive input, which is ``__main__``;
    otherwise ``None``, and Python derives a name from the file as ``warn_explicit``
    does.
    """
    return None if Path(filename).exists() else "__main__"


#: The :class:`_PairLog` of the :func:`compare` call in progress, if any.
_ACTIVE_PAIR_LOG: contextvars.ContextVar[_PairLog | None] = contextvars.ContextVar(
    "_ACTIVE_PAIR_LOG", default=None
)


def _set_pair(ref: str | None, test: str | None, label: str) -> None:
    """Tell the active :class:`_PairLog` which pair is being compared (else no-op)."""
    log = _ACTIVE_PAIR_LOG.get()
    if log is not None:
        log.set_pair(ref, test, label)


def _note_disjoint(test: str, ref: str, axes: str) -> None:
    """Hand a no-overlap skip to the active :class:`_PairLog` to say once, later."""
    log = _ACTIVE_PAIR_LOG.get()
    if log is not None:
        log.note_disjoint(test, ref, axes)


def _flush_disjoint() -> None:
    """Print the collected no-overlap skips now, ahead of ``compare()``'s summary."""
    log = _ACTIVE_PAIR_LOG.get()
    if log is not None:
        log.print_disjoint()


def _summarize_pair_warnings(fn):
    """Run ``fn`` under a :class:`_PairLog` (``functools.wraps`` keeps its identity)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _PairLog():
            return fn(*args, **kwargs)

    return wrapper


def _error_text(exc: BaseException, limit: int = 160) -> str:
    """Return ``TypeName: message`` on one line, cut to ``limit`` characters."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


@_summarize_pair_warnings
def compare(
    *,
    reference,
    test,
    variables: list[Any] | str | dict[str, Any],
    depths=None,
    times: dict[str, Any] | list | tuple | str | None = None,
    select: dict[str, Any] | None = None,
    selects: dict[str, dict[str, Any]] | None = None,
    aggregate: dict[str, Any] | list[dict[str, Any]] | None = None,
    method: str = "conservative_normed",
    over: str | None = None,
    time_method: str = "auto",
    depth_method: str = "nearest",
    tolerance: float | None = None,
    bin_anchor: str = "auto",
    min_coverage: float = 0.5,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    metrics: tuple[str, ...] | None = None,
    skip_missing: bool = True,
    cache: bool | None = None,
    refresh: bool = False,
    qc: Any = None,
    subtract_mean: Any = False,
    detide: Any = False,
    depth_origin: Any = None,
    notes: str | None = None,
) -> ComparisonSet:
    """Fan over reference × test × variable × depth × time into a ComparisonSet.

    Parameters
    ----------
    reference
        Catalog source name, or a list of names to fan over (one comparison
        per name paired with each ``test``/variable/depth/time combination).
        A CTD transect (a ``trajectoryProfile`` entry) is compared as one transect
        (see below); a list of its cast names compares them one by one.
    test
        Catalog source name, or a list of names, matching ``reference``.
    variables
        List of variable requests: a vocabulary key/standard_name/alias
        (str), a combination spec (``{"sum": [...], "standard_name":
        ...}``), or a pair-spec (``{"test": ..., "reference": ...}``) naming
        a different recipe per lane. A single spec on its own (a string or
        dict) is the same as a one-element list -- still returning a
        ComparisonSet, as ``variables=[v]`` does.
    depths
        Sequence of depth requests, fanned one comparison per entry --
        ``None`` (default) means ``("surface",)``. Each entry is a literal
        number (metres), ``"surface"``, ``"column"``, or a ``{"min": ...,
        "max": ...}`` band. Not used for a ``profile`` reference, nor for a
        ``timeSeriesProfile`` one whose own axes are not both narrowed to a
        single value by ``select``/``aggregate`` -- a bare call (both axes
        kept and pooled), one narrowed to a single instant (depth kept), or
        one folded into a time climatology (depth kept) all keep the
        reference's own levels instead of fanning this: the whole ragged
        union of every visit's own depths for the first, one visit's own
        depths for the other two.

        ``"surface"`` is for the model, gridded references, and point
        references that are themselves at the surface (a surface buoy, a
        drifter): a cast, a repeat-visit station or a mooring at depth has no
        surface measurement. Asked for one, that reference is left out of the
        call with a warning naming its shallowest level (an error if nothing
        is left), and a mooring defaults to its own depth, not the surface.
        A ``{"min", "max"}`` band is a mooring's one level when its
        instrument lies inside it, and a mooring outside it is likewise left
        out.
        A band is a layer *average*; ``{"min": 0, "max": 5, "average": False}``
        keeps the observed levels in the layer unaveraged instead (labelled
        ``"0-5 m levels"``; pairs as samples, e.g. for :meth:`ComparisonSet.pool`).
        It is answered only for station references (casts, bottles, ADCPs,
        moorings) from their saved pairs -- anything else raises -- and it cannot
        be combined with a vertical ``aggregate``.
    times
        ``None`` (default, no time fan), a dict deriving bins from the
        test's own time axis (``{"resample": ..., "reduce": ...}``,
        ``{"groupby": "month"|"season", "reduce": ...}``), or an explicit
        list/tuple/str of time values -- one comparison per bin or value, in
        the same vocabulary ``aggregate={"time": ...}`` uses. ``"reduce":
        "pool"`` keeps each bin's steps as samples of one score instead of
        averaging them (see below); a climatology reference follows the test's
        calendar months.
    select
        Dict of axis -> selection (e.g. ``{"time": "2012-01"}``), or a
        ``{"test": ..., "reference": ...}`` pair-spec giving each lane its
        own selection. ``{"time": "latest"}`` is the newest step of the
        *test* source's time axis, resolved to its date when the comparison is
        built (both lanes then get that instant); it is refused on a pair-spec's
        ``reference`` side. ``None`` (default) selects nothing.
    selects
        ``{label: select}`` -- one comparison per labelled select, fanned like
        ``variables=``/``depths=`` (``None``, the default, is no fan). Each entry is
        a select as above (a plain dict or a pair-spec), merged *over* ``select=``,
        which keeps meaning the base every entry shares (a time window, a depth):
        an axis named in both takes the labelled entry's value. An entry may instead
        be ``{"select": <select>, "aggregate": <aggregate>}`` (exactly those keys,
        ``aggregate`` optional) to carry its own aggregate: it *replaces* the call's
        ``aggregate=`` for that entry as a whole -- no per-axis merge -- and may be
        a pair-spec or a list, like ``aggregate=`` itself. That is how a lon-mean
        slab (``{"time": "mean", "lon": "mean"}``) sits beside a plain time-mean
        transect in one call. Members are ordered entry by entry, then by the
        call's own variable/depth fan. Each member's label
        is the entry's label, so a section plot stacks them as rows titled by it in
        one figure -- the three transects of one variable on one page::

            om.compare(
                reference="woa23_temperature_monthly", test="his",
                variables=["temperature"], select={"depth": [0, 50, 100, 200]},
                aggregate={"time": "mean"},
                selects={
                    "Equator": {"transect": {"lat": 0}},
                    "180-160W": {
                        "select": {"lon": {"min": 180, "max": 200},
                                   "lat": {"min": -30, "max": 30}},
                        "aggregate": {"time": "mean", "lon": "mean"},
                    },
                },
            ).plot()

        With more variables, depths or aggregates the label follows the member's own
        (``"temperature Equator"``). Empty, a non-dict entry or an empty label is
        refused.
    aggregate
        Dict of axis -> reduction (e.g. ``{"time": "mean"}``), or the same
        ``{"test": ..., "reference": ...}`` pair-spec shape as ``select``.
        No default -- an axis left standing has to be either reduced here or
        scored with ``over=``. A *list* of such specs fans like ``variables=``/
        ``depths=`` do -- one member per spec, crossed with the variable and
        depth fans -- see below. (A list *under* an axis is something else: a
        chain of steps, ``{"time": [{"groupby": "month", "reduce": "mean"},
        "var"]}``.)
    method
        Regrid/sampling method, passed through to xESMF: one of
        ``"conservative_normed"`` (default), ``"conservative"``,
        ``"bilinear"``/``"linear"``, or ``"nearest"``. Against a station
        reference this is reinterpreted as ``"nearest"`` unless
        interpolation is asked for explicitly.
    over
        The axis to keep and score cell by cell (``"time"`` or ``"Z"``),
        instead of collapsing to one map. ``None`` (default) reduces to a
        single map; also inferred automatically for a station/mooring
        reference or a select pinning both horizontal axes to one point. A
        bare ``timeSeriesProfile`` reference (neither axis narrowed by
        ``select``/``aggregate``/``depths=``) infers a third reading of its
        own instead: both axes are kept standing and pooled into one metric
        together (``family == "time_depth"``), rather than one being picked
        over the other -- an internal sentinel this call resolves to on its
        own, not a spelling to pass here yourself.
    time_method
        One of ``"auto"`` (default), ``"mean"``, ``"nearest"``, or
        ``"exact"`` -- how the two lanes are matched along a kept time axis.
        Doubles as the sample-matching knob against a fixed-position or
        repeat-visit reference (a mooring, a revisited station) or a
        ``profile``, where ``"nearest"`` (the default there) keeps only the
        closest model step to each of the reference's own times (to the
        cast's, for a profile) and ``"interp"``/``"linear"`` interpolates
        onto them instead.
    depth_method
        One of ``"nearest"`` (default) or ``"interp"``/``"linear"`` -- how
        the model is matched onto target depths: the nearest real level
        (chosen at every time step), or linearly interpolated at every step.
        ``select={"depth": 10, "method": "interp"}`` is the same setting spelled
        inside the select (it wins over the default, and conflicts with an
        explicit different ``depth_method=``). Against a mooring or cast whose
        full-column comparison is already cached, a depth that is not one of its
        sampled levels is answered from those saved model-data pairs without
        reading the model: ``"nearest"`` snaps to the nearest sampled level,
        ``"interp"`` interpolates the pairs between the two bracketing levels --
        from the ``"interp"`` pairs when saved, else from the ``"nearest"`` ones.
        Either way a warning says which.
    tolerance
        Optional float widening a ``"nearest"`` time/position match.
        ``None`` (default) uses each matcher's own built-in tolerance.
    bin_anchor
        One of ``"auto"`` (default, inferred from the axis's own stamps),
        ``"center"``, ``"start"``, or ``"end"`` -- whether each step marks
        the middle or an edge of its bin when matching with
        ``time_method="mean"``.
    min_coverage
        Float in [0, 1] (default 0.5) -- the minimum valid-data fraction a
        regridded destination cell needs to be kept, rather than dropped as
        under-covered.
    min_pairs
        Minimum int (default :data:`DEFAULT_MIN_PAIRS`, currently 5) of
        matched steps a cell needs, under ``over=``, before its pointwise
        metrics are reported.
    metrics
        Tuple of metric names to compute, or ``None`` (default,
        :data:`ocean_metrics.metrics.DEFAULT_MAP_METRICS`, currently
        ``("bias", "crmsd", "corr", "sigma_ratio")``).
    skip_missing
        Bool (default ``True``) -- skip a pair whose variable is absent from
        a source, or whose catalog extents never overlap, with a message,
        rather than raising. Any other error a pair raises (an unreadable
        model file, a lane that cannot be matched) skips just that pair too,
        printed with its type and named in one warning at the end -- and is
        re-raised, the first one, when no comparison formed at all, so a
        systematic failure is never returned as an empty set. ``False`` raises
        at the first failure of any kind.
    cache
        ``None`` (default, follows the global :mod:`ocean_metrics.cache`
        setting), or an explicit ``True``/``False`` to force caching on/off
        for this call.
    refresh
        Bool (default ``False``) -- recompute and overwrite a cached pair
        instead of reusing it.
    qc
        Per-source QC override: ``None`` (default, uses each source's own
        saved contract), a dict (e.g. ``{"keep": [...]}``), the string
        ``"off"``, or a ``{"test": ..., "reference": ...}`` pair-spec for a
        per-lane policy. See :mod:`ocean_metrics.qc`.
    subtract_mean
        ``False`` (default, no demeaning), ``True`` (both lanes),
        ``"test"``/``"reference"`` (one lane), or a ``{"test": bool,
        "reference": bool}`` dict -- remove each lane's own scalar mean
        before scoring.
    detide
        ``False`` (default, no filtering), ``True`` (PL33's own 33-hour
        cutoff, both lanes), ``"test"``/``"reference"`` (one lane at the
        default cutoff), or a ``{"T": hours}``/``{"test": ...,
        "reference": ...}`` dict giving an explicit cutoff per lane -- a
        low-pass filter applied to each lane before alignment.
    depth_origin
        How the observation's depths are referenced, overriding its catalog
        entry's ``depth_convention`` (:mod:`ocean_metrics.depth_convention`):
        ``"surface"`` -- measured below the moving free surface, as a CTD cast
        or a pressure record is -- or ``"fixed"`` -- a position fixed in space,
        as a pier sonde or a bottom-mounted instrument is -- or a dict of
        ``origin``, ``datum_z_m`` (the height of the observation's datum in the
        model's z frame, mean sea level = 0; fixed only) and ``support``
        (``"point"``, or the model's ``"surface"``/``"bottom"`` cell). Written
        into both lanes' ``select`` (:data:`DEPTH_ORIGIN_KEY`), except a lane
        that already names its own -- ``select={"test": {"depth_origin": ...},
        ...}`` is per lane. Precedence on a lane, highest first:
        ``select["depth_origin"]``; this argument; the *reference's* resolved
        convention (the model follows the observation); the lane's own catalog
        entry; ``"fixed"``. ``None`` (default) takes whatever the catalog says.
        For a mooring CTD whose catalog entry does not say it is measured below
        the surface::

            om.compare(reference="ctd", test="his", variables=["temp"],
                        depths=[1], depth_origin="surface")

    notes
        Free text attached to every comparison this call forms (``None``, the
        default, attaches nothing): carried into each comparison's metrics record as
        ``notes`` and shown in the "User notes" column of :func:`table`. Display text
        only -- it is not part of a comparison's identity or its cache key, so adding
        or editing one never recomputes anything.

    Notes
    -----
    ``reference`` and ``test`` each take a source name or a list; ``variables`` is a
    list of anything :mod:`ocean_metrics.vocabulary` recognizes — a short vocabulary key
    (``"oxygen"``), a canonical CF standard_name, or any alias (in any case) —
    resolved to its canonical standard_name once here (warning once per variable if
    the name given wasn't already the canonical form, so it's never unclear which
    variable was actually used). Pairs where the variable is absent are skipped with a
    message rather than failing the whole run, unless ``skip_missing=False``. A pair
    whose catalog-declared extents provably never overlap (see
    :func:`ocean_metrics.catalog.overlap`) is skipped the same way, read-free, before
    either lane is opened -- so a reference list of hundreds of casts with a few
    outside the test's record doesn't cost a full read of the test lane per stray
    cast. A source marked ``climatology`` is exempt from the time half of that check
    (its declared calendar span is a labelling convention, not a record); only space
    can disqualify one. A station whose position falls in a masked/dry cell of the
    test grid -- no valid data to sample there at all (see
    :func:`ocean_metrics.align.sample_at`) -- is skipped the same way, discovered only
    once that one station's read is attempted. Progress prints one line per pair
    considered, plus a final count of comparisons formed and skipped. A pair that fails
    some *other* way is skipped like any of those, so one bad file does not discard the
    comparisons already formed, but it is the kind of failure that should not pass
    quietly: it is printed with its exception type, named in a single closing warning,
    and -- if nothing at all formed -- the first one is raised rather than leaving an
    empty result that reads as "no data".

    Whether a source "has" the variable is decided by
    :func:`ocean_metrics.vocabulary.covers`, the rule :func:`ocean_metrics.catalog.find`
    searches by too, and it is one-directional where a variable has *specific
    definitions* (mixed layer depth is the case that exists). A **broad** request --
    ``variables=["mld"]`` -- pairs every source declaring the generic name *or* any one
    of its definitions (``mld_by_sigma_theta``, ``mld_by_sigma_t``,
    ``mld_by_temperature``, ``mld_by_mixing_scheme``); a **specific** one --
    ``variables=["mld_by_sigma_theta"]`` -- pairs only sources declaring that one, not
    the generic name (which has not said which definition it carries) and not a
    sibling. The broad request is how you compare "whatever mixed layer depth each
    side has", and it can therefore pair two *different* definitions (ROMS' KPP
    ``hbls`` against a Holte & Talley sigma_theta climatology): those are different
    quantities the metrics cannot tell apart, so :meth:`Comparison.align` warns once
    when a plain broad request lands that way, naming both definitions
    (:meth:`Comparison._warn_on_definition_mismatch`). Asking for one definition, or
    -- when comparing two on purpose -- a ``{"test": ..., "reference": ...,
    "standard_name": ...}`` pair-spec, settles it. A dataset that carries several
    definitions and no generic variable cannot answer a broad request on its own:
    the lookup warns, naming the candidates, and the pair is skipped like any other
    one lacking the variable (see :func:`ocean_metrics.units.find_variable`).

    A variable may also be a *combination* — ``{"sum": ["spChl", "diatChl",
    "diazChl"], "standard_name": CHL}`` — see :mod:`ocean_metrics.operators`.

    A variable may also be a **pair-spec** — ``{"test": <spec>, "reference": <spec>}``
    — when the two sides need genuinely different recipes for the same quantity, e.g.
    a model computing mixed layer depth (``{"calculate": "mld", "method":
    "density_threshold"}``) against an observational climatology that already ships it
    as a plain field (``"mld_dt_mean"``). Add ``"standard_name"`` when you know it, both
    to name the figure precisely and to settle whether the two sides describe the same
    quantity; without one, a mismatch between what the two sides actually resolve to is
    reported once as a warning rather than assumed away.
    ``aggregate`` names how dimensions collapse, and **there is no default**: a
    comparison has to be a single map, so if the sources carry a time axis you have to
    say what happens to it — ``{"time": "mean"}`` for the whole selection's mean,
    ``select={"time": <one step>}`` to compare one instant. Omitting it no longer means
    "take the mean"; it means "reduce nothing", which then fails with the axis named
    rather than averaging something you did not ask for (see :data:`NO_AGGREGATION`).

    A top-level ``aggregate=[spec, spec, ...]`` fans over statistics: each entry is a
    plain spec or a ``{"test", "reference"}`` pair-spec, and each is run through the
    whole call on its own, so the mean and the seasonal-cycle variance of a model
    against a climatology, at two depths, is one call (four members, ordered by spec
    then depth)::

        om.compare(
            reference="woa23_temperature_monthly", test="his",
            variables=["temperature"], depths=["surface", 200],
            aggregate=[{"time": "mean"},
                       {"time": [{"groupby": "month", "reduce": "mean"}, "var"]}],
        ).plot()

    With more than one spec, each member's label ends with its statistic ("mean",
    "variance of monthly means"), so the rows of ``.plot()`` stay distinguishable;
    exact repeats are dropped with a note, ``[]`` is refused, and a one-element list
    is that spec (still returning a set, as ``variables=[v]`` does). With the
    ``resample``/``groupby: season`` forms of ``times=``, an entry with its own time
    entry is refused, as it is for a single ``aggregate=``.

    ``{"time": {"groupby": "month", "reduce": "mean"}}`` gives a climatology and
    ``{"time": {"resample": "1MS", "reduce": "mean"}}`` consecutive months. Both keep an
    axis standing, which a comparison cannot use directly: score against it cell by
    cell with ``over="time"``, fan it into one comparison per month with ``times=``
    (below) rather than ``aggregate``, or see :func:`ocean_metrics.field.field` for the
    model-only path that plots those as panels.

    ``select`` and ``aggregate`` may also each be a **pair-spec** — ``{"test": ...,
    "reference": ...}`` — for when the two lanes' axes are not asking the same
    question, not just carrying different values. A model spanning several years
    compared against a WOA monthly climatology (read with ``decode_times=False``,
    since a climatology has no calendar year) is the motivating case: the model needs
    ``{"time": {"groupby": "month", "reduce": "mean"}}`` then a single month picked
    out of the result, while the climatology just needs its lone time step meaned
    away — a shared groupby would crash on it (no calendar to group by), and a shared
    ``select={"time": "2010-01"}`` fails the same way trying to match a date string
    against its undecoded, numeric time coordinate::

        om.compare(
            ..., variables=["nitrate"], reference="woa23_nitrate_month01",
            aggregate={"test": {"time": {"groupby": "month", "reduce": "mean"}},
                       "reference": {"time": "mean"}},
            select={"test": {"month": 1}, "reference": {}},
        )

    Note the ``select={"month": 1}`` above: it names an axis the *aggregation itself
    creates* (a groupby renames its dim to the grouping key), which is why it can't
    run before the aggregate the way ``select`` ordinarily does — it is deferred and
    applied a second time once the aggregate has run, and only warns (rather than
    silently doing nothing) if it still matches no axis afterward. That second try
    is exact (month and season are labels with no "nearest"), so a month or season
    the aggregate didn't produce -- ``month=1`` on a July-October record -- is
    refused, naming what is present. ``depths=``/
    ``select={"depth": ...}`` sugar still applies to both lanes of a pair-spec select
    at once — write the vertical key into only one side, or into both agreeing on the
    same value, and let the sugar fan it out.

    ``qc`` overrides a source's own saved provider-QC policy at read time (see
    :mod:`ocean_metrics.qc`) — a dict (typically ``{"keep": [...]}``), the string
    ``"off"``, or pair-spec-able exactly like ``select``/``aggregate`` for a
    per-lane policy::

        om.compare(reference="ctd_profile_2", test="his", variables=["temperature"],
                    qc={"reference": {"keep": ["GOOD", "SUSPECT"]}})  # per-lane policy

    A source with no ``qc`` contract at all (most sources) ignores this entirely,
    whichever side of a comparison it is on.

    ``subtract_mean`` removes a scalar offset from one or both lanes before
    scoring — a sea-level datum, a model's drift — so it stops showing up as skill.
    The number removed is one per lane, the (area-)weighted mean over the *whole*
    aligned sample (the same value :meth:`Comparison.metrics`'s own ``mean_test``/
    ``mean_reference`` would report), not a per-point climatology. ``True`` demeans
    both lanes; the string ``"test"``/``"reference"`` demeans just that one; a dict
    (``{"test": True}``) names either or both, the side left out defaulting to
    ``False`` — unlike ``select``/``aggregate``/``qc``, a one-sided dict here is not
    refused, since a bare bool has no missing-value ambiguity for a typo to hide
    behind. What was removed is recorded, never drawn on the figure: it rides on the
    aligned pair's attrs (``subtracted_mean_test``/``subtracted_mean_reference``)
    and lands in the metrics table the same way, alongside an always-present
    ``demeaned`` column (``"raw"``, ``"test demeaned"``, ``"reference demeaned"``,
    or ``"demeaned"``) that ``color_by``/``marker_by`` can split a pool on::

        raw = om.compare(reference="tide_gauge", test="his", variables=["zeta"])
        demeaned = om.compare(reference="tide_gauge", test="his",
                                variables=["zeta"], subtract_mean=True)
        (raw + demeaned).target()   # the demeaned point drops toward zero bias

    Demeaning both lanes takes ``bias`` to (near) zero and ``rmse`` to ``crmsd``;
    ``corr``/``std_test``/``std_reference``/``sigma_ratio``/``crmsd`` are centred
    moments and do not move at all — which is why a raw point and its demeaned twin
    land on the *same spot* on a Taylor diagram (bias-blind by construction) but
    land apart on a target diagram, whose axis is bias itself. Under ``over=``,
    demeaning still runs once over the whole aligned sample before the
    ``min_pairs`` mask is applied, so the scalar ``bias`` in :meth:`~Comparison.
    metrics` lands only *near* zero, not exactly, even though every pointwise map
    is shifted by the same removed constant. Under ``times=``, each fanned
    comparison demeans over its own slice.

    ``detide`` runs the PL33 tidal low-pass filter (:func:`ocean_metrics.detide.detide`)
    on one or both lanes *before* alignment -- unlike ``subtract_mean``, which removes
    one number from an already-aligned pair, this filters each lane at its own native
    sample rate, so the tidal band is gone before ``select``/``aggregate`` ever touch
    the time axis. Takes the same shapes ``subtract_mean`` does (``True``/``False``,
    ``"test"``/``"reference"``, or a ``{"test": ..., "reference": ...}`` pair-spec)
    plus one ``subtract_mean`` has no equivalent of -- a cutoff, in hours -- via a
    ``{"T": ...}`` dict in place of a bare ``True`` (PL33's own 33-hour half-amplitude
    period is the default): ``detide={"T": 72}`` applies a 3-day low-pass to both
    lanes, ``detide={"test": {"T": 72}, "reference": True}`` gives each lane its own
    cutoff (or PL33's default, or none at all)::

        raw = om.compare(reference="tide_gauge", test="his", variables=["zeta"])
        detided = om.compare(reference="tide_gauge", test="his",
                               variables=["zeta"], detide=True)
        (raw + detided).target()   # the detided point moves off the raw one --
                                    # the tide itself was part of what "raw" scored

    Unlike ``subtract_mean`` (a scalar shift that never changes what gets cached),
    this changes the data itself, so it is part of the lane cache key -- a raw lane
    and its detided twin are cached, and pool, as two distinct entries -- and lands in
    the metrics table as an always-present ``detided`` column
    (``"raw"``/``"test detided"``/``"reference detided"``/``"detided"``, the same
    four spellings ``demeaned`` uses) that ``color_by``/``marker_by`` can split a pool
    on. A lane with no time dimension left to filter along (a plain ``profile``
    cast's scalar time) is warned about and left alone rather than raised.

    ``over`` is the third answer to "what happens to the time axis", and the one for a
    reference that varies in time as well as space. ``over="time"`` keeps the axis,
    matches the two lanes along it (:func:`ocean_metrics.align.match_axis` — the finer
    lane is averaged into the coarser one's bins, whichever lane that is; a finer
    reference is coarsened this way too, with a warning) and computes every metric
    *cell by cell* along it, so the figure becomes one map per metric with the overall
    value beside it. ``over="Z"`` does the same down each water column.
    ``time_method``/``tolerance``/``bin_anchor`` tune the matching, ``min_pairs`` how
    many pairs a cell needs before it is reported, and ``metrics`` which maps are
    computed (default :data:`ocean_metrics.metrics.DEFAULT_MAP_METRICS`).

    Against a fixed-position or repeat-visit reference -- a mooring, a station
    revisited over months: :data:`POINT_FEATURE_TYPES` plus ``timeSeriesProfile`` --
    whose own times are kept (``over="time"``) or folded into a climatology or a time
    aggregate (below), ``time_method`` doubles as the knob for how the *test lane* is
    matched to the reference's own sample times (see
    :meth:`Comparison._reference_time_targets`): the default keeps only the model
    step *nearest* each reference time (cheap, exact where the model runs often
    enough); ``time_method="interp"`` (or ``"linear"``) instead linearly interpolates
    the whole test lane -- its free surface, so the depth frame, along with it --
    onto the reference's own times before the two are compared, for a low-frequency
    model whose nearest step could sit meaningfully far from a sample. The alignment
    that follows then sees both lanes already on the same instants and matches them
    the ``"auto"`` way: ``"interp"``/``"linear"`` is never passed on to
    :func:`ocean_metrics.align.match_axis`, which still reads ``mean``/``nearest``/
    ``exact``/``auto`` for every other comparison (a gridded reference, a profile).
    A ``profile`` reference takes ``"interp"`` too, with its one instant as the
    target: the model is interpolated onto the cast's own time (free surface and
    depth frame with it) instead of being matched to the nearest step, which is what
    the default still does. Interpolation never extrapolates, so a cast outside the
    model's record is skipped (``NoValidData``) rather than snapped to its nearest
    step -- and never interpolates across a gap in it, a cast whose two steps are more
    than 1.5x the record's usual step apart (a missing day in an hourly store) being
    skipped the same way. The default nearest match has the same reach ``over="time"``
    matching does: a cast more than half the model's usual step from its nearest step
    is skipped, ``tolerance=`` (seconds) widening it.

    ``depth_method`` is the vertical twin of ``time_method``, and applies whenever a
    depth-resolved lane is asked for -- an ADCP mooring or CTD profile
    (``over="Z"``, above) most often, but also a plain fixed-depth ``select={"depth":
    [...]}``/``depths=`` request against a ROMS-shaped model with no ``over`` at all.
    ``"nearest"`` (the default) reads the real model level closest to each target
    depth, chosen **per time step** against that step's own depth frame (see
    :func:`ocean_metrics.roms.nearest_depth_levels`): a level's true depth rides the
    free surface, so the level nearest 1 m down at high water is not the one nearest
    it at low water, and the value reported is genuine model output, never a blend of
    two levels. ``depth_method="interp"`` (or ``"linear"``) instead linearly
    interpolates the model onto each target depth, at every time step
    (:func:`ocean_metrics.roms.to_depth`). Either way a target in the top or bottom
    half-cell -- shallower than the shallowest cell centre, deeper than the deepest --
    takes that cell's value (edge-fill) rather than NaN; only a target outside the
    water (above the free surface, below the seafloor) is NaN. Unlike lon/lat, which
    was already sampled at the nearest grid cell by default (``method="nearest"`` at a
    station -- see :func:`ocean_metrics.align._align_at_point`), depth had no such
    default until this option: the whole comparison is now nearest-by-default in
    space as it is in the vertical, with interpolation available in both wherever it
    is asked for explicitly. The choice can also ride in the select --
    ``select={"depth": 10, "method": "interp"}`` is ``select={"depth": 10}`` with
    ``depth_method="interp"`` (``depths=[10]`` beside ``select={"method": "interp"}``
    too); a ``"method"`` beside a select that names no depth is ignored with a warning,
    as before. Against a mooring (``timeSeriesProfile``) or cast whose full-column
    comparison is cached, a depth that is not one of the reference's own levels does
    not need the model: ``"nearest"`` snaps to the nearest sampled level and
    ``"interp"`` linearly interpolates the saved matched pairs between the two levels
    around it (the pairs of an ``"interp"`` full-column comparison when saved, else
    the ``"nearest"`` ones -- see :meth:`Comparison._plan_derivation`), each with a
    warning naming what was done.

    What a depth is measured *from* matters as much as how it is read off the grid.
    ROMS's ``z`` is a height above mean sea level and rides the tide, while an
    observation's "1 m" is usually 1 m *below the instantaneous surface* -- a CTD
    cast, a pressure record: the default for a ``profile`` and for a pressure-derived
    depth -- and sometimes a position fixed in space -- a pier sonde, a bottom-mounted
    ADCP: the default for everything else. The model lane follows the *reference's*
    convention (declared in its catalog entry's ``depth_convention`` -- origin, sign,
    units, datum, support -- else inferred from its vertical coordinate, else the
    default), or ``depth_origin=`` here: below the surface the model target is
    ``z = zeta - d`` at each time step, fixed in space ``z = datum - d``. A fixed-in-
    space target the free surface drops below is NaN, with a warning that says how
    many samples and what to declare; a comparison that is silently defaulting to
    fixed under a large tide warns once.

    ``min_coverage`` (default 0.5) is the map-regrid counterpart of ``min_pairs``: when
    the finer lane (a model, most often) is regridded onto the coarser one's cells (a
    1° GLODAP climatology, say), a destination cell is dropped if less than this
    fraction of it is covered by valid source data — reported as the aligned result's
    ``coverage`` variable. NaN source cells (a land mask, a below-seafloor column) no
    longer poison a cell's *value* outright — see :func:`ocean_metrics.align.align` — so
    lowering ``min_coverage`` (down to 0, to keep any cell with even one valid source
    cell) is the knob for a marginal sea or a fragmentary reference like GLODAP, where
    real coastal cells would otherwise be dropped for being only partly covered.

    ``over="time"`` is also implied, without being asked, whenever there is no map
    left to draw: a reference whose catalog ``featureType`` is a mooring/station/point
    (a place through time by nature), or — the two-*model* case — a ``select`` that
    pins both horizontal axes to one lon/lat, since a gridded run asked for one
    position is exactly as reduced as a mooring already is. Either way the comparison
    draws as lines rather than maps (the ``series`` family; see
    :attr:`Comparison.family_reason` for which of the two decided it), the reference's
    own grid decides the exact position, and the *test* is sampled there too — so the
    pair is genuinely co-located rather than each lane separately narrowing to its own
    nearest cell of the raw request. A pair-spec ``select={"test": ..., "reference":
    ...}`` naming two *different* positions on purpose (two moorings, or a
    hand-narrowed test) opts out of that and is compared as given, with a warning past
    1 km apart. The one thing this inference cannot see: a select that also pins time
    to a single instant leaves no axis for a line either, and there ``over`` stays
    unset rather than guessing.

    A reference whose featureType names a place this way — mooring, profile, or
    trajectory alike — also narrows the *test* lane automatically, in space and
    time, from that same catalog entry's own declared position and time coverage,
    before the test is ever read into memory (see
    :meth:`Comparison._reference_narrowing`). This is what keeps a comparison
    against one mooring from reading a model's whole multi-year, full-domain
    history just to sample it at one point over a few months; a gridded reference
    gets no such narrowing (its own extent already crops the *other* direction,
    once both lanes are read) and still benefits from the ``select=``/
    ``aggregate=`` narrowing the size warning below suggests.

    ``variables`` is required, deliberately not inferred from the sources' catalog
    metadata: a reference or test with several declared variables gives no way to
    tell *which* of them the caller actually wants compared, so guessing would either
    have to pick arbitrarily or silently expand to "compare everything in common" —
    neither is a default worth having quietly happen. Naming the variable(s) is the
    one thing this call cannot infer on your behalf.

    ``depths`` defaults to ``("surface",)`` — the model's own top level, via
    :func:`ocean_metrics.roms.surface`. A literal ``0`` is a *different*, real request: a
    depth matched in the lane's frame -- at 0 m below the moving surface that is the top
    half-cell, which takes the top cell's value (numerically the surface field, with no
    warning), but at 0 m *fixed in space* it is NaN wherever the tide has dropped the
    free surface below it (with a warning).

    A reference whose ``featureType`` is ``profile`` is the exception, and needs no
    ``depths=`` at all: it is a single water column that keeps its depth axis standing
    (``over="Z"`` is implied), so the comparison is *one* profile down that column
    rather than a map — and the levels to compare on are the reference's **own**, read
    straight off it and interpolated onto by the test lane
    (:func:`ocean_metrics.align.match_axis`). Passing ``depths=[...]`` overrides those
    levels; either way the whole list is the profile's y-axis, not fanned into one map
    per depth.

    A ``timeSeriesProfile`` reference gets the same auto-derivation for exactly the
    comparisons whose *time* this call has narrowed to one instant — a
    ``select={"time": <one visit>}``, or one entry of a ``times=[...]`` fan (each
    checked before its own per-entry ``select`` is written in, so the whole fan
    qualifies together): that one comparison is, for that one instant, exactly a
    cast, and the reference's own levels for it are read the same way a plain
    ``profile``'s are — a discrete-bottle-sample station visited unevenly (different
    depths on different visits) gets that one visit's own depths, not the record's
    whole ragged union. The same auto-derivation also covers a **climatology** —
    ``aggregate={"time": {"groupby": "month", "reduce": "mean", "spread": "std"}}``
    folds the repeat-visit record into monthly bins rather than one instant, and
    each bin still gets its own profile down the reference's own levels, faceted by
    the bins (``.plot()`` draws one row per month); no ``over=`` or ``depths=``
    needed. Left with neither axis narrowed nor a climatology fold (or both), it is
    still the ordinary ``timeSeriesProfile`` ambiguity, needing an explicit
    ``over=``. A ``trajectoryProfile`` reference whose casts are identified
    (:mod:`ocean_metrics.casts`: a CTD transect, one file of casts each at its own time
    and position) is compared as **one transect**: its casts, in time order
    (:func:`ocean_metrics.casts.names`), are the columns of one section, each the model at
    that cast's own time and place, plotted as a section with the metrics pooled over
    all (cast, level) pairs. The levels are, per variable, those each cast sampled it
    at, merged (``depths=[...]``/``select={"depth": [...]}``, at least 2 fixed depths,
    name them instead); each cast is compared on exactly its own and left NaN, in both
    lanes, on the others -- a cast with no sample of a variable at all is left out of
    that variable's section, with a warning -- and casts that look unbinned (raw
    samples at their own depths) are refused, naming the levels or the cast-by-cast
    route. A list of cast names
    (``reference=om.cast_names(entry)``) gives one comparison per cast, each a
    ``profile`` as above, and so does an entry with one cast, a vertical ``over=``,
    ``times=``, isopycnals, a pair-spec ``select``, a vertical ``aggregate=`` or levels
    that are not such a list; with ``select={"transect": {"from": "reference"}}`` all
    the references are the columns of one section. A non-vertical ``over=`` keeps the
    moving-platform reading (which needs an explicit ``depths=``/``select={"depth":
    [...]}``), and so does an entry whose casts are not identified, with a warning.

    A **fixed-station** reference (``featureType`` ``timeSeries``/``point``/``station``
    -- a mooring, most often) is auto-derived the same way, but to a single depth
    rather than a whole column: its catalog entry's own
    ``geospatial_vertical_min``/``_max`` (see :func:`ocean_metrics.build._extent`) names
    where the instrument sits, and that depth is compared against rather than the
    model's default surface -- with a warning naming the depth chosen, since unlike
    the profile case this replaces a real default rather than filling in a missing
    one. ``depths=`` or an explicit vertical ``select`` still overrides it, silently.

    A surface of constant depth is not always the most meaningful slice through a
    stratified column — ``select={"sigma0": 26.5}`` (or a list, faceted the same way
    ``depths`` is) asks for an isopycnal instead, via
    :func:`ocean_metrics.roms.to_sigma0`; ROMS sources only, and not alongside
    ``depths=`` or another vertical ``select`` key.

    ``select={"transect": ...}`` matches a **vertical section** instead of a map:
    the model is cut along a grid line, a waypoint path, a fixed lon/lat line, or
    an exact list of points (see :mod:`ocean_metrics.transect`), and the reference is
    sampled at exactly the same points the model's path snapped to — never an
    independent narrowing of the reference, and never a 2-D regrid — so the two
    lanes' along-path columns pair up rather than each finding their own nearest
    cells to the caller's original request. The depth list belongs inside
    ``select`` here, as ``select={"transect": ..., "depth": [50, 200, ...]}``, not
    in ``depths=``: a section's two lanes share no native vertical axis, so there
    is no default to guess, and asking for one is refused with that spelling. A
    pair-spec ``select`` may name the transect too, provided *both* sides name the
    same one (after normalization) with the same ``depth`` list: that is still one
    path, so the test lane is cut along it and the reference sampled at the test
    lane's snapped points, each side's other keys applying to that side alone —
    ``select={"test": {"transect": T, "depth": D, "time": {...}}, "reference":
    {"transect": T, "depth": D}}`` windows a model against a climatology that has no
    usable time axis. A transect on one side only, two different transects, or two
    different depth lists are refused — independently-sampled paths share no
    along-path axis to align on, a follow-up not yet built — and so is ``over=``
    alongside a transect, a section already standing on two axes with no third one
    to score.

    A box **averaged along one horizontal axis** is a vertical section too, a
    *slab*: ``select={"lon": {"min": 180, "max": 200}, "lat": {"min": -30, "max":
    30}, "depth": [50, 200, ...]}`` with ``aggregate={"lon": "mean"}`` leaves
    latitude and depth standing, drawn as depth against latitude (and
    ``aggregate={"lat": "mean"}`` the same against longitude). Both lanes are
    reduced the same way from the same box and paired column by column on the
    surviving axis, the finer binned onto the coarser. It follows a transect's
    rules for the same reasons -- the depth list lives in ``select``, not
    ``depths=``; ``over=`` is refused; both lanes must be a slab on the same axis --
    and a model on native s-levels is averaged at those fixed depths, never across
    levels whose depths differ by column. See
    :func:`ocean_metrics.operators.slab_in_spec`.

    ``times=`` is the month-by-month analogue of ``depths=``: instead of one map,
    fan out one comparison per time bin, each reduced on its own. A dict names how
    to *derive* the bins from the **test** source's own time axis, in the same
    vocabulary ``aggregate={"time": ...}`` uses —
    ``times={"resample": "1MS", "reduce": "mean"}`` gives one comparison per month
    actually present in the record, monthly-meaned, without reading the data
    yourself first to find out which months those are (this is the one case where
    ``compare()`` itself opens a source, cheaply — the time coordinate alone, not
    the data). A list instead names an explicit set of values —
    ``times=["2010-01", "2010-02"]`` — one comparison per entry, with no bin
    derivation and no aggregate merged in for you: pair it with your own
    ``aggregate={"time": "mean"}`` the way you would without ``times=`` at all.

    ``times={"groupby": "season", "reduce": "mean"}`` fans one comparison per
    season instead — DJF/MAM/JJA/SON, in that (calendar) order by default, or a
    custom ``seasons=[...]`` list of month-initial strings (any number, e.g.
    ``["JFMA", "MJJA", "SOND"]``). Unlike the bins form, this needs no source
    opened first — the season names are known from the spec alone — and each
    fanned comparison computes only its own season (merging
    ``aggregate={"time": {"groupby": "season", "seasons": [<that season>],
    "reduce": ...}}`` and ``select={"season": <that season>}`` for you). A season
    with no data in a given pair is skipped like any other missing pair (see
    ``skip_missing``); pass ``spread="std"`` alongside ``reduce`` for a
    mean-and-spread comparison, the same as ``aggregate=`` accepts directly. This
    season form also fans a ``select={"transect": {"from": "reference"}}`` section,
    one section per season; the other ``times=`` forms are still refused there.

    ``times={"seasons": ["MAM", "JJA", "SON"]}`` -- no ``groupby``/``reduce`` -- is
    the **sample-subset** form of the same fan: one comparison per season, each
    keeping *every sample* that falls in that season's months instead of averaging
    them to one value. It writes ``select={"time": {"season": "MAM"}}`` on both
    lanes and merges nothing into ``aggregate=``, so the comparison keeps its time
    axis -- a point-observation pair stays a series of matched samples. This is the
    form to pool: ``comp.pool(by=["variable", "depth", "time"]).metrics()`` scores
    each variable x layer x season from all its samples (see
    :meth:`ComparisonSet.pool`). A ``{"min", "max"}`` year window in ``select=``'s
    time entry is kept and narrows each season's years.

    ``times={"resample": "1YS", "reduce": "pool"}`` is the **pooled-bin** form: each
    bin's steps are kept as *samples of one score* instead of being averaged into a
    map first. ``"mean"`` scores the mean map of the year (a model 1 degC too warm in
    spring and 1 degC too cold in autumn has an RMSE near zero there); ``"pool"``
    scores every valid cell of every step together (bias, RMSE, correlation... over
    all space x time samples, area-weighted exactly as a single map is), so that
    RMSE is 1 degC. Each step of the bin (the test source's own time steps within it)
    is compared on its own, the way a ``times=[...]`` entry would be, and the pairs
    are pooled into the bin's one comparison. It still draws: its aligned pair is the
    bin's **mean map** (each lane's mean over the steps where both are valid), while
    ``metrics()`` reads the stacked pairs and reports ``n`` as valid cell-steps with
    no effective sample size. It is for maps and sections (a series, profile or
    time-depth member is refused: pool those with ``{"seasons": [...]}`` and
    :meth:`ComparisonSet.pool`). It takes no other key, and refuses ``over=`` (which
    scores each cell separately along an axis) and an ``aggregate=`` time entry. A
    ``select=`` time window narrows which steps are pooled; a step that cannot be
    compared is left out with a warning, and a bin with none is skipped.
    ``over="time"`` is the different question -- a skill *map*, one score per cell
    along time.

    **A climatology reference follows the test's months.** A reference that is a
    monthly climatology -- twelve calendar months and no dated time axis (WOA23's
    monthly stack, a roms-tools climatology file, Holte and Talley) -- is paired with
    a dated test lane month by month, automatically: each test step takes the
    climatology's matching calendar month (a step in January 2011 and one in January
    2012 both get the climatological January; nothing is interpolated). So
    ``times={"resample": "1MS", "reduce": "mean"}`` scores each month against its own
    month, a ``times=`` bin spanning several months uses the mean of those months
    **weighted by how many test steps fall in each** (two March steps and one April
    step make ``(2 * March + April) / 3``), ``over="time"`` pairs the climatology
    repeated at the test's months, ``.metrics_series()`` gives one value per test
    time, and a plain ``aggregate={"time": "mean"}`` averages the months the test
    covers. It stands down -- every request that already worked is unchanged -- for an
    explicit ``month`` in either lane's ``select``/``aggregate`` (``select={"reference":
    {"month": 7}}``, ``aggregate={"reference": {"month": "mean"}}``), ``over="month"``,
    a test lane with no dated time axis, and, for a climatology stored as twelve
    undecoded steps on ``time`` (WOA23), an ``aggregate`` that already reduces that
    ``time`` with no time select (the all-twelve-months mean, as before); a
    ``times=`` bin or list entry follows there too. One line says so per
    test/reference pair per call; see :func:`ocean_metrics.align.follow_months`.

    A ``select`` time entry alongside the resample-bins form narrows *which*
    bins are enumerated — the window, not a conflict, mirroring how ``depths=``
    can default from a select entry already present; a ``select={"season":
    ...}`` entry alongside the season form, or any time entry alongside the
    list form, is dropped with a warning instead, since both already say
    exactly which comparisons to build. ``times=`` and ``over="time"`` answer
    the same question two ways — fan into separate comparisons, or keep the
    axis and score against it — and ``compare()`` refuses both at once. The
    resulting :class:`ComparisonSet` plots as monthly or seasonal rows
    (``.plot()``), animates as frames (``.movie()``), or scores as skill
    through time (``.taylor()``/``.target()``); its ``.metrics()`` table
    carries a ``time`` column (season names for the season form). A *test*
    source whose time axis is not a decoded calendar (a climatology read with
    ``decode_times=False``) gives ``times=`` no axis to fan against — use the
    pair-spec ``select``/``aggregate`` pattern above instead. (A climatology
    *reference* is fine: it follows the test's months, see above.)

    Each pair's aligned result is cached to disk and reused on a later run with the
    same arguments (see :mod:`ocean_metrics.cache`, which prints where once per
    process). ``cache=False`` bypasses it; ``refresh=True`` recomputes and overwrites
    — what to use after rerunning a model, since entries are keyed on source and
    selection rather than on file contents.
    """
    # One "reference follows the test's months" line per test/reference pair per call,
    # not one per fanned member (see Comparison._announce_follow).
    _FOLLOW_SAID.clear()
    # A lone spec -- a name, a pair-spec, a combination/calculate dict -- is a
    # one-element list, as with series(variables=). Iterating it directly would
    # walk a string's characters or a dict's keys. Before the aggregate fan below,
    # which re-enters with these same arguments.
    if isinstance(variables, str | dict):
        variables = [variables]

    # selects={label: select} fans one comparison per labelled select (see
    # _compare_selects_fan), each re-entering with that select merged over the
    # shared select=, selects=None and that entry's aggregate -- its own when it
    # has one, else the call's. This fan is the outermost, so an aggregate list
    # below fans *within* each entry (which may itself carry a list) rather than
    # re-running entries whose own aggregate replaces it. Taken before anything
    # else is computed, so `locals()` is still just the arguments.
    if selects is not None:
        return _compare_selects_fan(dict(locals()))

    # A top-level list of whole aggregate specs fans like variables=/depths= do --
    # see _compare_aggregate_fan, which re-enters this function once per spec with
    # every other argument exactly as given.
    if isinstance(aggregate, list | tuple):
        return _compare_aggregate_fan(dict(locals()))

    import warnings

    from ocean_metrics import _stacklevel
    from ocean_metrics.align import NoValidData
    from ocean_metrics.catalog import resolve
    from ocean_metrics.operators import slab_in_spec

    # Validated (and, for a pair, normalized to plain per-side dicts) once up front,
    # like `variables` below -- otherwise a one-sided {"test": ...} select/aggregate
    # would surface only later, mid-fan-out, in the first Comparison() this builds.
    # From here on `select` is always a dict (never None) and, if a pair, exactly
    # {"test": ..., "reference": ...}.
    select = _normalize_pair(select, "select", normalize_side=as_select)
    aggregate = _normalize_pair(aggregate, "aggregate")
    # select={"depth": d, "method": "interp"} is depth_method="interp" (depths=[...]
    # beside select={"method": ...} too): moved out of the select before it is fanned,
    # so no per-depth Comparison ever carries the stray "method" key.
    select, depth_method = _depth_method_from_select(
        select, depth_method, vertical_named=depths is not None
    )

    # depths defaults to the vertical entry already in `select`, if any, so the two
    # spellings agree instead of one clobbering the other. Recorded *before*
    # defaulting -- see the calculated-variable check below, which needs to tell a
    # caller who explicitly asked for a real depth apart from one who never asked
    # at all and is only seeing the ("surface",) sentinel. For a pair-spec select,
    # both sides must agree on any vertical key present in both -- see
    # :func:`_fan_vertical_entries`.
    depths_was_explicit = depths is not None
    # A pair-spec naming a transect is judged as one question first: two different
    # depth lists on its sides are then refused as the section's, not as the
    # vertical fan's disagreement below.
    pair_problem = transect_pair_problem(select)
    if pair_problem is not None:
        raise ValueError(pair_problem)
    explicit_vertical_select = _fan_vertical_entries(select, _VERTICAL_KEYS)
    sigma_request = _fan_vertical_entries(select, _ISOPYCNAL_KEYS).get("sigma0")
    if depths_was_explicit and sigma_request is not None:
        raise ValueError(
            "compare() got both depths= and select={'sigma0': ...} -- pick one "
            "vertical request: a set of fixed depths, or a set of density "
            "surfaces, not both."
        )

    has_transect = names_transect(select)

    # A CTD transect entry is compared as ONE transect -- its casts stacked into one
    # section, each at its own time and place -- unless the request needs them apart
    # (see _expand_transects): an explicit transect select (which already makes one
    # section of all the references), isopycnals, a pair-spec select, a time fan,
    # a vertical aggregate (a section keeps its vertical axis), or levels the caller
    # named that are not a list of at least 2 fixed depths (a scalar, a band). Named
    # levels that are such a list are the section's own; none named means, per
    # variable, the levels each cast sampled it at, merged (see the section loop
    # below).
    named_levels = (
        (list(depths) if isinstance(depths, list | tuple) else depths)
        if depths_was_explicit
        else next(iter(explicit_vertical_select.values()), None)
    )
    collapses_vertical = any(
        _vertical_only(aggregate_for(aggregate, role)) for role in ("test", "reference")
    )
    one_transect = not (
        has_transect
        or sigma_request is not None
        or is_pair_spec(select)
        or times is not None
        or collapses_vertical
        or (named_levels is not None and not _is_fixed_depth_list(named_levels))
    )

    # Computed here, ahead of the has_transect checks below, so a
    # select={"transect": {"from": "reference"}} request can check its one real
    # precondition -- an ordered *collection* of casts, not a single source --
    # before anything else runs. A CTD transect (one entry holding many casts) is
    # already its casts here, so that check, the availability filter and both
    # fan-outs below only ever see profiles; `transects` names the entries among
    # them that make one section each. Reused unchanged by the fan-out.
    refs, transects = _expand_transects(
        [reference] if isinstance(reference, str) else list(reference),
        over,
        one_transect=one_transect,
    )

    # A transect select needs its own checks before the ordinary vertical fan
    # runs, since a section wants none of the usual defaults: no ("surface",)
    # sentinel (there is no free surface to hoist to once both lanes are being
    # matched along a path), no fan across several depths (the depth *list* is
    # the section's whole y axis, one Comparison), and no per-cell over=
    # scoring (a section already stands on two axes). This pre-empts each of
    # those turning into a confusing error further down instead of a clear one
    # here, and it is cheap: the same check Comparison.__init__ runs on
    # construction, just early enough to name the compare()-level spelling.
    if has_transect:
        if depths_was_explicit:
            raise ValueError(
                "compare() got both depths= and select={'transect': ...} -- a "
                "section's depth list belongs in the select: "
                "select={'transect': ..., 'depth': [50, 200, ...]}."
            )
        if not explicit_vertical_select:
            raise ValueError(
                "select={'transect': ...} needs an explicit depth list "
                "alongside it -- the two lanes' native verticals share no "
                "axis, so there is no default to guess: "
                "select={'transect': ..., 'depth': [50, 200, ...]}. (A CTD "
                "transect entry needs none without select={'transect': ...}: "
                "its casts are stacked on their own levels.)"
            )
        if over is not None:
            raise ValueError(
                "over= scores a pair cell by cell along one further axis, but "
                "a vertical section already stands on two axes (depth and "
                "along-path distance) -- scoring a third axis per section "
                "cell is a follow-up, not yet built. Drop over= for a "
                "section comparison."
            )

    # A slab -- a box averaged along one horizontal axis, e.g. aggregate={"lon":
    # "mean"} over a lon range -- draws as a section too (see
    # ocean_metrics.operators.slab_in_spec), so it wants the same treatment as a
    # transect and for the same reasons: no ("surface",) sentinel, no fan across
    # depths (the depth list is its whole y axis), no per-cell over=. Read per lane,
    # since a pair-spec select/aggregate may give the two sides different recipes.
    slab_lanes = {
        role: slab_in_spec(select_for(select, role), aggregate_for(aggregate, role))
        for role in ("test", "reference")
    }
    if not has_transect and any(slab_lanes.values()):
        axes = {hit[0] if hit else None for hit in slab_lanes.values()}
        if len(axes) > 1:
            raise ValueError(
                "the test and reference lanes do not ask for the same slab: "
                f"aggregate={aggregate!r} leaves "
                f"{ {r: (h[0] if h else 'a map') for r, h in slab_lanes.items()} } "
                "standing. A section comparison needs both lanes averaged along "
                "the same horizontal axis."
            )
        if depths_was_explicit:
            raise ValueError(
                "compare() got both depths= and a slab aggregate "
                f"({aggregate!r}, a box averaged along one horizontal axis, drawn "
                "as a section) -- a section's depth list belongs in the select: "
                "select={..., 'depth': [50, 200, ...]}."
            )
        if not explicit_vertical_select:
            raise ValueError(
                f"aggregate={aggregate!r} averages a box along one horizontal "
                "axis, which draws as a depth section -- it needs an explicit "
                "depth list alongside it. The two lanes' native verticals share no "
                "axis, so there is no default to guess: select={..., 'depth': "
                "[50, 200, ...]}."
            )
        if over is not None:
            raise ValueError(
                "over= scores a pair cell by cell along one further axis, but "
                "a vertical section already stands on two axes (depth and "
                "along-path distance) -- scoring a third axis per section "
                "cell is a follow-up, not yet built. Drop over= for a "
                "slab comparison."
            )

    # select={"transect": {"from": "reference"}} asks the inverse of an
    # ordinary transect: the reference names the path, as an ordered collection
    # of discrete casts, rather than the test lane. Checked here (fails fast on
    # a malformed spec too, via as_transect) so the one precondition it adds on
    # top of the checks above -- at least 2 casts to lay a path through, not one
    # source repeated N ways -- is refused before either lane is read. See the
    # fan-out below, where `is_from_reference` collapses the whole `matching`
    # list into a single Comparison instead of one per reference.
    is_from_reference = False
    if has_transect:
        from ocean_metrics.transect import as_transect

        is_from_reference = (
            as_transect(select_for(select, "test")["transect"])["kind"]
            == "from_reference"
        )
        if is_from_reference and len(refs) < 2:
            raise ValueError(
                "select={'transect': {'from': 'reference'}} needs an ordered "
                "*collection* of casts to lay a path through -- "
                f"reference={reference!r} names only one source. Pass "
                "reference=[cast_1, cast_2, ...], in the order they fall "
                "along the section, or one transect entry holding several casts."
            )

    # `fan_key`/`fan_values` generalize `depths` to whichever vertical axis is
    # actually being asked for -- a set of depths (the default) or, when `select`
    # carries `sigma0`, a set of isopycnals instead. Kept as one pair of names
    # through the rest of this function rather than branching every step on which
    # one was asked for.
    if sigma_request is not None:
        fan_key = "sigma0"
        fan_values = (
            tuple(sigma_request)
            if isinstance(sigma_request, list | tuple)
            else (sigma_request,)
        )
    else:
        fan_key = "depth"
        if depths is None:
            vertical = next(iter(explicit_vertical_select.values()), SURFACE)
            depths = (vertical,)
        fan_values = depths

    # times= is the same kind of fan-out along the time axis instead of the
    # vertical one -- see the compare() docstring's own `times=` paragraph. Only a
    # dict form opens anything (the test source's time coordinate, to derive its
    # bins); a list form is pure sugar over an explicit set of values, like
    # `reference=` accepting a list. The pair-spec agreement check below only runs
    # when times= is actually asked for -- unlike the vertical fan, a pair-spec
    # select is *allowed* to carry genuinely different time values per lane
    # without times= in the picture at all (the WOA-climatology pattern this
    # module's own docstring documents), and times=None must leave that untouched.
    from ocean_metrics.sources import _TIME_KEYS

    times_fan = _normalize_times(times)
    if is_from_reference and times_fan is not None and times_fan[0] != "seasons":
        raise ValueError(
            "compare() got both times= and "
            "select={'transect': {'from': 'reference'}} -- fanning a section "
            "into one comparison per time bin (or per listed time) is a "
            "follow-up, not yet built; only times={'groupby': 'season', "
            "'reduce': ...} is supported there, one section per season. "
            "Otherwise drop times= (each cast is matched at its own time, so a "
            "section has no time axis left to fan). A CTD transect entry given "
            "with times= and no select={'transect': ...} is compared cast by "
            "cast instead."
        )
    time_freq: str | None = None
    time_window: Any = None
    season_entry: dict[str, Any] | None = None
    # times={"resample": ..., "reduce": "pool"}: each bin keeps its steps as samples of
    # one score (see Comparison._pooled_over_steps) rather than averaging them first.
    pool_bins = False
    if times_fan is not None:
        if over is not None and over in _TIME_KEYS:
            raise ValueError(
                f"compare() got both times= and over={over!r}: times= fans the "
                "time axis into one comparison per bin, over='time' keeps it "
                "standing and scores against it, cell by cell. Pick one."
            )
        if times_fan[0] == "bins":
            if _has_time_entry(aggregate):
                raise ValueError(
                    "compare() got both times={'resample': ..., 'reduce': ...} "
                    "and an aggregate= time entry: times= already says how each "
                    "bin reduces (its own 'reduce'), so a separate "
                    "aggregate={'time': ...} would conflict with it. Drop the "
                    "aggregate time entry, or drop times= and use "
                    "aggregate={'time': {'resample': ..., 'reduce': ...}} "
                    "yourself with om.field() to keep the axis standing as "
                    "panels instead."
                )
            # The window is actually *used* as one value here (unlike the list
            # form below, which only checks whether a select time entry exists at
            # all before dropping it), so a pair-spec select disagreeing on time
            # is refused up front, exactly like depths=/select={'sigma0': ...}.
            explicit_time_select = _fan_vertical_entries(
                select,
                _TIME_KEYS,
                sugar_label="compare()'s times=",
                example="times=",
                axis_noun="time",
            )
            time_window = next(iter(explicit_time_select.values()), None)
            time_entry = dict(times_fan[1])
            time_freq = time_entry["resample"]
            pool_bins = time_entry["reduce"] == "pool"
            if pool_bins and over is not None:
                raise ValueError(
                    f"compare() got both times={{'reduce': 'pool'}} and over={over!r}: "
                    "pooling keeps each bin's steps as samples of one score, while "
                    "over= scores each cell separately along an axis. Pick one."
                )
            if not pool_bins:
                aggregate = _merged_time_aggregate(aggregate, time_entry)
        elif times_fan[0] == "seasons":
            if _has_time_entry(aggregate):
                raise ValueError(
                    "compare() got both times={'groupby': 'season', 'reduce': "
                    "...} and an aggregate= time entry: times= already says "
                    "how each season reduces (its own 'reduce'), so a "
                    "separate aggregate={'time': ...} would conflict with "
                    "it. Drop the aggregate time entry, or drop times= and "
                    "use aggregate={'time': {'groupby': 'season', ...}} "
                    "yourself with om.field() to keep the axis standing as "
                    "panels instead."
                )
            # Unlike the bins form, a season select narrows an axis the
            # aggregate creates rather than the raw one, so there is no window
            # to read off select= here -- an existing 'season' entry is
            # simply replaced, one comparison per requested season, below.
            if _has_season_entry(select):
                warnings.warn(
                    f"compare() got both times={times!r} and a select= "
                    "'season' entry; times= already says exactly which "
                    "seasons to build, so the select= entry is dropped "
                    "rather than narrowing each of them further.",
                    stacklevel=_stacklevel.find(),
                )
            season_entry = times_fan[1]
        elif times_fan[0] == "season_mask":
            # Sample-subset form: nothing is merged into aggregate (the mask keeps
            # the time axis; an aggregate time entry, if the caller wants one, then
            # reduces each season's samples as it would any other). A select time
            # entry that is a plain year window is kept and merged into each mask
            # (see _fanned_mask_select); any other is replaced, with a warning.
            sides = (
                (select.get("test") or {}, select.get("reference") or {})
                if is_pair_spec(select)
                else (select or {},)
            )
            if _has_season_entry(select) or any(
                any(k in side for k in _TIME_KEYS) and _time_window_entry(side) is None
                for side in sides
            ):
                warnings.warn(
                    f"compare() got both times={times!r} and a select= time or "
                    "'season' entry that is not a {'min', 'max'} year window; "
                    "times= already says exactly which seasons to keep, so that "
                    "entry is dropped (a {'min', 'max'} window is kept and "
                    "narrows each season's years).",
                    stacklevel=_stacklevel.find(),
                )
        elif _has_time_entry(select):
            warnings.warn(
                f"compare() got both times={times!r} and a select= time entry; "
                "times= already says exactly which comparisons to build, so the "
                "select= entry is dropped rather than narrowing each of them "
                "further.",
                stacklevel=_stacklevel.find(),
            )

    tests = [test] if isinstance(test, str) else list(test)
    # Resolve each requested variable to its canonical standard_name once, up front
    # -- both so _offers() below matches against catalog metadata correctly (which
    # declares the canonical name), and so the one "name resolved to..." warning
    # fires once per variable rather than once per (ref, test, depth) combination
    # this fans out to. A pair-spec resolves each side the same way -- see
    # Comparison.__init__, which does the identical per-side resolution when the
    # spec reaches it directly rather than through this fan-out.
    from ocean_metrics.operators import expand_calculator_fans

    variables = [
        _resolve_compare_variable(one)
        for v in variables
        for one in expand_calculator_fans(v)
    ]

    # A source name that resolves nowhere can never contribute a comparison, no
    # matter how `variables`/`depths`/`times` fan out -- unlike a real source
    # missing one variable or one time step, there is no `skip_missing=False`
    # sense in which trying anyway could still succeed. Checking here, once
    # `variables` itself is known well-formed, lets the resolver's own KeyError
    # (name + "Did you mean...?" + a pointer to om.find()) reach the caller
    # directly, rather than this typo being silently absorbed by `_offers()`'s
    # "unknown source, let the read decide" branch below and only surfacing many
    # pairs later as an empty ComparisonSet with no indication *why* every pair
    # was skipped.
    for name in {*refs, *tests}:
        resolve(name)

    def _offers(source: str, variable: Any) -> bool:
        """Report whether the source advertises this variable (or an equivalent).

        A combination has more than one way to be satisfied — every component, or
        the ``standard_name`` it falls back to for sources using the other
        convention (MODIS ships total chlorophyll; MARBL ships the components).
        Any one complete option is enough.
        """
        from ocean_metrics.catalog import _declares_variable
        from ocean_metrics.operators import spec_names
        from ocean_metrics.vocabulary import is_known

        try:
            entry_meta = resolve(source).metadata
        except KeyError:
            return True
        if not entry_meta.get("variables"):
            return True  # no metadata to filter on; let the read decide
        options = spec_names(variable)
        if not options:
            # A calculator that registered no `inputs=` (ocean_metrics.operators
            # .CALCULATOR_INPUTS) reports nothing to check -- there is no more
            # metadata to filter on here than there is for a source declaring no
            # `variables` at all (the branch above), and the same "let the read
            # decide" rule has to apply, or every calculator without a registered
            # `inputs=` is invisible not just to catalog *search* but to compare()
            # itself, which would silently skip the documented no-`inputs=` example
            # in register_calculator's own docstring.
            return True

        # Same test, same function, as om.find(variable=...) -- a source a search
        # returns is a source this pairs (see catalog._declares_variable: the ROMS
        # derived-velocity names, and the vocabulary's broad/specific rule).
        if any(all(_declares_variable(entry_meta, n) for n in opt) for opt in options):
            return True  # positively offered

        # Not positively offered -- but "absent" and "unknowable" are different.
        # A catalog's `variables` list holds CF standard_names, so it can never
        # confirm or deny a raw model variable like `spChl`; concluding "absent"
        # from that silently drops a comparison that would have worked. Only
        # exclude when every name involved is one the catalog could have listed.
        return not all(is_known(n) for opt in options for n in opt)

    # Resolved once per test source (dict form of times= only) and shared across
    # every variable/reference/depth that source appears under -- the whole point
    # of memoizing here rather than inside a single (var, ref, tst) iteration, the
    # way `depths=`'s own fan_values needs no such cache (it costs nothing to
    # repeat, being pure sugar over a value the caller already gave).
    _time_bins_cache: dict[str, tuple[Any, ...]] = {}

    # Same idea for a profile reference's own levels, read once per reference source
    # (a single water column, so cheap) and reused across every variable/test/time it
    # appears under -- see _profile_reference_depths / _profile_depth_plan.
    _ref_depths_cache: dict[str, list[float]] = {}

    # Whether *this* compare() call is going to hand a timeSeriesProfile reference
    # one instant per comparison -- either the base select already narrows time to
    # one value, or times=[...] (the "list" fan, one comparison per named visit) is
    # about to write one in per iteration below, via _fanned_time_select, *after*
    # _profile_depth_plan has already run on the unfanned `select`. Computed once,
    # not per (ref, var) pair: it depends only on select/aggregate/times=, none of
    # which vary by reference. A "bins"/"seasons" fan is deliberately left alone --
    # a resample bin or season name is a period, not a cast instant, so a
    # timeSeriesProfile reference under one of those keeps today's "ambiguous,
    # pass over=" behaviour unless the caller's own select/aggregate narrows time.
    _ref_time_collapsed = _time_collapsed(
        select_for(select, "reference"), aggregate_for(aggregate, "reference")
    ) or (times_fan is not None and times_fan[0] == "list")

    # Whether the reference's own aggregate folds time into bins (a groupby month or
    # season, a resample) rather than reducing it to one instant -- see
    # _time_is_climatology. Distinct from _ref_time_collapsed above: a climatology
    # keeps a standing (labelled) time axis, but each bin is still exactly a cast at
    # the reference's own depths, so a timeSeriesProfile reference gets the same
    # "use my own levels" treatment _profile_depth_plan already gives the
    # single-instant case, one comparison per depth *list*, faceted by the bins.
    _ref_time_climatology = _time_is_climatology(aggregate_for(aggregate, "reference"))

    # Both lanes reduce time away -- the read-free disjoint-in-time skip is then
    # moot (see _provably_disjoint_axes). Computed once: it depends only on the
    # call's aggregate, which no reference/test/variable varies.
    _both_lanes_time_reduced = _both_lanes_reduce_time(aggregate)

    def _times_for(tst: str) -> tuple[Any, ...]:
        if times_fan is None:
            return (None,)
        if times_fan[0] == "list":
            return times_fan[1]
        if times_fan[0] == "seasons":
            # Spec-enumerated, not data-derived -- unlike a resample bin, a
            # season name needs no source opened to know it exists.
            return tuple(season_entry["seasons"])
        if times_fan[0] == "season_mask":
            return tuple(times_fan[1]["seasons"])
        if tst not in _time_bins_cache:
            bins = _time_bins(tst, time_freq, time_window)
            _time_bins_cache[tst] = tuple(
                _time_select_value(start, last, time_freq) for start, last in bins
            )
        return _time_bins_cache[tst]

    # A pure speed optimization ahead of the fan below: if every reference this call
    # names is a fixed point/station/profile and shares a ROMS test lane, read and
    # decompress that lane's covering window ONCE here rather than once per pair --
    # see _build_shared_slabs and _SHARED_SLABS' own docstrings. Any reference that
    # is not a plain string (a pair-spec select's own reference list, say) or any
    # problem along the way just leaves no slab, and every pair reads its own test
    # lane exactly as before this existed.
    # The variables each test lane will be asked for narrow what the slab loads --
    # except under an isopycnal request, whose density needs temperature and salinity
    # whatever field is being sliced (see _narrow_to_variables).
    _build_shared_slabs(
        refs, tests, qc, None if sigma_request is not None else variables
    )

    out: list[Comparison] = []
    n_skipped = 0
    # Pairs that failed with something other than what skip_missing is *for* (a
    # variable a source lacks, a cell with no valid data, a source with no time
    # axis): `(pair, exception)`, kept for the one summary warning after the loops
    # and for re-raising the first when nothing at all formed. See _skip below.
    unexpected: list[tuple[str, Exception]] = []
    # References left out because they have no data at the depth asked for (a surface
    # of a cast, a layer a mooring does not reach); see _depth_request_problem.
    left_out: list[str] = []

    def _skip(
        label: str,
        pair: str,
        exc: Exception,
        expected: tuple[type[Exception], ...] = (KeyError, NoValidData),
    ) -> None:
        """Count one skipped pair and say why, naming the type of an unexpected error.

        Under ``skip_missing=True`` any exception a pair raises skips *that pair*, not
        the whole call -- an unreadable model file or a lane shape nobody anticipated
        would otherwise throw away every comparison already formed. ``expected`` is
        the kind this site has always skipped (printed as before, without a type);
        anything else is printed with its type, and remembered in ``unexpected``.
        """
        nonlocal n_skipped
        n_skipped += 1
        if isinstance(exc, expected):
            print(f"  skipped {label}: {exc}")
        else:
            print(f"  skipped {label}: {type(exc).__name__}: {exc}")
            unexpected.append((pair, exc))

    def _make_comparison(
        ref: Any,
        tst: str,
        var: Any,
        select_: dict[str, Any],
        aggregate_: Any,
        label_: str,
        literal_depths_: bool | None,
    ) -> Comparison:
        """Build one fanned comparison from this call's own arguments."""
        return Comparison(
            reference=ref,
            test=tst,
            variable=var,
            select=select_,
            aggregate=aggregate_,
            method=method,
            over=over,
            time_method=time_method,
            depth_method=depth_method,
            tolerance=tolerance,
            bin_anchor=bin_anchor,
            min_coverage=min_coverage,
            min_pairs=min_pairs,
            metrics=metrics,
            label=label_,
            cache=cache,
            qc=qc,
            subtract_mean=subtract_mean,
            detide=detide,
            depth_origin=depth_origin,
            literal_depths=literal_depths_,
        )

    def _pooled_bin(
        ref: Any,
        tst: str,
        var: Any,
        sel: dict[str, Any],
        value: Any,
        label_: str,
        literal_depths_: bool | None,
    ) -> Comparison:
        """One bin of ``times={"resample": ..., "reduce": "pool"}``: its steps, pooled.

        The bin's steps are the test source's own time steps inside ``value`` (and the
        ``select=`` time window, when there is one). Each is compared on its own -- both
        lanes select that instant, exactly as a ``times=[...]`` entry would -- and
        :meth:`Comparison._pooled_over_steps` pools the pairs into the bin's one score.
        A step that cannot be compared (no valid data, a gap in the reference) is left
        out with a warning; the bin fails only when none can.
        """
        windows = ([time_window] if time_window is not None else []) + [value]
        stamps = _test_steps(tst, windows)
        if stamps is None or not stamps.size:
            raise NoValidData(f"{tst!r} has no time step in {value!r} to pool.")
        members: list[Comparison] = []
        failed: list[tuple[Any, Exception]] = []
        for stamp in stamps:
            member = _make_comparison(
                ref,
                tst,
                var,
                _fanned_time_select(sel, _stamp_text(stamp)),
                aggregate,
                label_,
                literal_depths_,
            )
            member._quiet = True
            try:
                member.align(refresh=refresh)
            except Exception as exc:
                if not skip_missing:
                    raise
                failed.append((stamp, exc))
                continue
            members.append(member)
        if not members:
            raise failed[0][1]
        if failed:
            warnings.warn(
                f"{label_}: left {len(failed)} of the bin's {len(stamps)} steps out of "
                f"the pool ({_error_text(failed[0][1])}).",
                stacklevel=_stacklevel.find(),
            )
        return Comparison._pooled_over_steps(
            members, select=_fanned_time_select(sel, value), label=label_
        )

    def _form_sections(
        var: Any,
        members: list[str],
        shown: str,
        display_name: str,
        sel: dict[str, Any],
        tests_: list[str],
        *,
        own_levels: bool = False,
        aggregate_: Any = None,
        label: str | None = None,
    ) -> None:
        """Align one section stacked from ``members`` (casts, in order) per test.

        The casts together are the section's reference lane -- one Comparison per
        test, named ``display_name`` (never a catalog name), printed and skipped as
        ``shown`` -- and ``sel`` its select (the ``{"from": "reference"}`` transect
        and the levels). ``own_levels``: the levels are, per variable, those each cast
        sampled it at, merged, rather than a list the caller named
        (:attr:`Comparison._section_own_levels`). ``aggregate_`` and ``label``
        override the call's own aggregate and the variable's short label (a season
        fan merges its own aggregate and labels each season).
        """
        short = _short_variable_label(var)
        if aggregate_ is None:
            aggregate_ = aggregate
        if label is None:
            label = short
        prefix = f"{short} " if len(variables) > 1 else ""
        for pair_num, tst in enumerate(tests_, start=1):
            _set_pair(display_name, tst, short)
            print(f"  comparing {prefix}{tst!r} vs {shown} [{pair_num}/{len(tests_)}]")
            c = Comparison(
                reference=display_name,
                test=tst,
                variable=var,
                select=sel,
                aggregate=aggregate_,
                method=method,
                over=over,
                time_method=time_method,
                depth_method=depth_method,
                tolerance=tolerance,
                bin_anchor=bin_anchor,
                min_coverage=min_coverage,
                min_pairs=min_pairs,
                metrics=metrics,
                label=label,
                cache=cache,
                qc=qc,
                subtract_mean=subtract_mean,
                detide=detide,
                depth_origin=depth_origin,
                section_casts=members,
                section_own_levels=own_levels,
            )
            try:
                c.align(refresh=refresh)
            except Exception as exc:
                if not skip_missing:
                    raise
                _skip(short, f"{tst!r} vs {shown}", exc)
                continue
            out.append(c)

    for var in variables:
        _set_pair(None, None, _short_variable_label(var))
        # Pair each variable with the sources that actually carry it, rather than
        # forming a blind cross-product. Observational catalogs are usually one
        # entry per variable (WOA ships nitrate and phosphate separately), and so
        # is model output: a ROMS run writes physics and BGC to different streams,
        # on different time axes, so they cannot be one source. Filtering both
        # sides lets you pass every stream as `test=` and have each variable find
        # the one that has it, instead of failing half the cross-product.
        # A pair-spec asks a different question of each side -- e.g. mixed layer
        # depth computed on the model but already a plain field on the reference --
        # so each side is filtered against its *own* spec, not the pair as a whole.
        matching = [r for r in refs if _offers(r, variable_for(var, "reference"))]
        matching_tests = [t for t in tests if _offers(t, variable_for(var, "test"))]
        if not matching:
            print(f"  no reference offers {var!r}; skipped")
            continue
        if not matching_tests:
            print(f"  no test offers {var!r}; skipped")
            continue
        # A calculated diagnostic (mixed layer depth, ...) already collapses the
        # vertical axis, so there is nothing for the depth fan-out to iterate --
        # one comparison, no depth key at all, rather than repeating the same
        # collapsed field once per requested depth (or worse, injecting the
        # "surface" default into a select={"depth": ...} that _prepare refuses).
        calculated = _is_calculated(var)
        if calculated:
            # The bare default -- neither depths= nor a vertical select= key was
            # actually asked for, only the ("surface",) sentinel this function
            # invents when nothing else says otherwise -- is silently skipped: it
            # carries no real request to discard. Anything the caller *did* ask
            # for explicitly is a genuine contradiction with this variable and is
            # worth saying so about, rather than vanishing without a trace the way
            # it used to.
            asked = []
            if fan_key == "sigma0":
                asked.append(f"select={{'sigma0': {sigma_request!r}}}")
            else:
                if depths_was_explicit and any(
                    not is_surface_request(d) for d in depths
                ):
                    asked.append(f"depths={depths!r}")
                asked += [
                    f"select={{{k!r}: {v!r}}}"
                    for k, v in explicit_vertical_select.items()
                    if not is_surface_request(v)
                ]
            if asked:
                warnings.warn(
                    f"{var!r} is a calculated diagnostic, which already reduces the "
                    f"vertical axis itself, so {' and '.join(asked)} does not apply "
                    "to it and is being dropped for this variable rather than "
                    "honored. Compare it on its own without a depth request, or "
                    "leave depths=/select= to the variables that do carry a "
                    "vertical axis.",
                    stacklevel=_stacklevel.find(),
                )
        label_fn = _sigma_label if fan_key == "sigma0" else _depth_label
        many_vars = len(variables) > 1

        if is_from_reference:
            # The whole ordered `matching` list becomes ONE Comparison per test
            # source -- not one per reference, the ordinary fan below -- since
            # the casts collectively *are* the section's reference lane, laid
            # along the path in this list's own order (see
            # Comparison._prepare_section_from_casts). No depth fan either:
            # has_transect's own checks above already require a single fixed
            # depth *list* (fan_values is a 1-tuple holding it, exactly as the
            # ordinary single-reference transect route already relies on). The
            # one time fan allowed is the season form (the guard above refuses
            # the rest): one section per season, each merging its own
            # select/aggregate like the ordinary fan below.
            if len(matching) < 2:
                print(
                    f"  fewer than 2 of the {len(refs)} requested casts offer "
                    f"{var!r} ({len(matching)}); skipped"
                )
                n_skipped += len(matching_tests)
                continue
            base_sel = _fanned_select(select, fan_key, fan_values[0], calculated)
            short = _short_variable_label(var)
            section_times = _times_for(None)
            for t in section_times:
                if times_fan is None:
                    sel_t, agg_t, label_t = base_sel, None, None
                else:
                    sel_t = _fanned_season_select(base_sel, t)
                    agg_t = _merged_season_aggregate(aggregate, season_entry, t)
                    parts = []
                    if many_vars:
                        parts.append(short)
                    if len(section_times) > 1:
                        parts.append(_time_label(t))
                    label_t = " ".join(parts) if parts else short
                _form_sections(
                    var,
                    matching,
                    f"{len(matching)} casts",
                    "+".join(matching),
                    sel_t,
                    matching_tests,
                    aggregate_=agg_t,
                    label=label_t,
                )
            continue

        # A CTD transect entry (see _expand_transects) is ONE section per test,
        # built from the casts of it that offer this variable -- the same
        # Comparison an explicit select={"transect": {"from": "reference"}} makes.
        # Its levels are the caller's own list when they named one, else, per
        # variable, the levels each cast sampled that variable at, merged, each cast
        # then compared on exactly its own (NaN in both lanes where it has no
        # sample of it). A calculated diagnostic has no vertical axis to stack, and
        # fewer than 2 casts (with a sample of the variable, or sharing 2 levels) no
        # section: those compare cast by cast, below, as the profiles they are.
        sectioned: list[str] = []
        for entry, entry_casts in transects.items():
            members = [c for c in entry_casts if c in matching]
            if calculated or len(members) < 2:
                if members and not calculated:
                    print(
                        f"  only {len(members)} of {entry!r}'s {len(entry_casts)} "
                        f"casts offer {var!r}; compared cast by cast"
                    )
                continue
            own = named_levels is None
            if own:
                # Per variable. No cache-key bump: where these differ from the axis's
                # levels the section used to raise, so none was ever stored.
                try:
                    per_cast = [
                        _profile_reference_depths(
                            c,
                            _ref_depths_cache,
                            variable_for(var, "reference"),
                            qc=qc_for(qc, "reference"),
                        )
                        for c in members
                    ]
                except Exception as exc:
                    if not skip_missing:
                        raise
                    print(
                        f"  {entry!r}: cannot read its casts' own levels ({exc}); "
                        "compared cast by cast"
                    )
                    continue
                # A cast with no sample of this variable stays a member (the name
                # counts it, as it does a cast left out for want of model data) and
                # is left out of the section with a warning; it adds no level.
                sampled = [v for v in per_cast if v]
                if len(sampled) < 2:
                    print(
                        f"  {entry!r}: only {len(sampled)} of its {len(members)} casts "
                        f"have a {variable_for(var, 'reference')!r} sample; "
                        "compared cast by cast"
                    )
                    continue
                levels = _union_levels(sampled)
                longest = max(len(v) for v in sampled)
                if len(levels) > 2 * longest:
                    raise ValueError(
                        f"{entry!r}: its {len(members)} casts have {len(levels)} "
                        f"distinct levels between them, and the longest cast has "
                        f"{longest} -- they look like raw samples at their own "
                        "depths, not binned onto shared levels, so they cannot be "
                        "stacked into one section as they are. Name the levels "
                        "(select={'depth': [...]}, e.g. every meter), or compare "
                        f"them cast by cast (reference=om.cast_names({entry!r}))."
                    )
                if len(levels) < 2:
                    print(
                        f"  {entry!r}: its casts have {len(levels)} level in all, "
                        "too few for a section; compared cast by cast"
                    )
                    continue
            else:
                levels = list(named_levels)
            name = f"{entry} ({len(members)} casts)"
            _form_sections(
                var,
                members,
                repr(name),
                name,
                {
                    **_fanned_select(select, "depth", levels, False),
                    "transect": {"from": "reference"},
                },
                matching_tests,
                own_levels=own,
            )
            sectioned.extend(members)
        # Only the occurrences the entry expanded into: a cast also named on its own
        # (reference=["line", "line[S1]"]) is still compared alone, below.
        for cast in sectioned:
            matching.remove(cast)

        n_pairs = len(matching) * len(matching_tests)
        pair_num = 0
        for ref in matching:
            _set_pair(ref, None, _short_variable_label(var))
            # A pair whose catalog-declared extents provably never meet can only
            # end empty -- but align() would learn that only after reading the
            # test lane in full (an empty derived time crop deliberately falls
            # back to uncropped; see Comparison._reference_narrowing and
            # ocean_metrics.align.subset_to_time), which against an hourly model
            # run is a multi-GB read per reference. overlap() is read-free, so
            # settle it here, before even the reference's own levels are read
            # (_profile_depth_plan below opens the reference source).
            # _provably_disjoint_axes carries the climatology exemption: a
            # climatology's declared calendar span disqualifies nothing here --
            # only its space can. So with both lanes' aggregates reducing time away
            # (two time-reduced states, e.g. two runs' initial conditions averaged
            # over their own snapshots): their dates need not meet either.
            viable_tests = []
            for tst in matching_tests:
                bad = _provably_disjoint_axes(
                    tst, ref, time_reduced=_both_lanes_time_reduced
                )
                if not bad:
                    viable_tests.append(tst)
                    continue
                pair_num += 1
                if not skip_missing:
                    raise ValueError(
                        f"{tst!r} and {ref!r} do not overlap in "
                        f"{' or '.join(bad)}, per their catalog-declared extents "
                        "-- no read could produce a matched pair. Check "
                        f"om.catalog.overlap({tst!r}, {ref!r}) for the declared "
                        "bounds, or pass skip_missing=True to skip such pairs."
                    )
                n_skipped += 1
                # Said once, before the summary line below: a many-reference call
                # skips the same disjoint model for dozens of references.
                _note_disjoint(tst, ref, " or ".join(bad))
            if not viable_tests:
                continue
            # A profile reference keeps the depth axis standing (over="Z"), so its
            # whole depth list is one comparison's y-axis, not a fan of one-per-depth
            # maps -- exactly as a section's depth list is (see _validate_section_
            # request). And there is a natural default no map has: the reference's
            # *own* levels. compare()'s ordinary per-depth fan would instead write a
            # *scalar* depth into the select, collapsing the very axis the profile
            # exists to keep, so a vertical-over reference takes its own branch here.
            # A fixed-station reference (a mooring) gets the same "natural default"
            # treatment, but as a scalar depth from its own metadata rather than a
            # whole column -- see _station_depth_from_metadata. For any other
            # reference _profile_depth_plan hands back the ordinary depth fan
            # unchanged (the surface default, unless the caller named depths=).
            try:
                these_values, many_values, literal_depths = _profile_depth_plan(
                    ref,
                    select,
                    over,
                    calculated,
                    fan_key,
                    fan_values,
                    depths if depths_was_explicit else None,
                    _ref_depths_cache,
                    ref_time_collapsed=_ref_time_collapsed,
                    ref_time_climatology=_ref_time_climatology,
                    aggregate=aggregate_for(aggregate, "reference"),
                    detide=detide,
                )
            except Exception as exc:
                # Reading a profile reference's own levels can fail (no vertical axis
                # found, or none finite -- a ValueError -- or the source would not
                # open) -- treat it like any other per-reference failure: skip with a
                # message unless the caller asked not to.
                if not skip_missing:
                    raise
                pair_num += len(viable_tests)
                _skip(repr(ref), repr(ref), exc, expected=(ValueError,))
                continue
            # A cast, a repeat-visit station or a mooring at depth has no surface
            # measurement, and a mooring has data only at its one depth: asked for what
            # it lacks, this reference is left out of the call rather than aborting the
            # others in it (a WOA climatology alongside a CTD cast, a layer pooled over
            # several moorings). Nothing left at all is an error, below.
            if not calculated:
                kept_values = []
                for v in these_values:
                    problem = _depth_request_problem(ref, v, _ref_depths_cache)
                    if problem is None:
                        kept_values.append(v)
                        continue
                    left_out.append(
                        f"{ref!r} {problem.reason}. {problem.advice}".strip()
                    )
                    warnings.warn(
                        f"left out {ref!r} ({label_fn(v)}): it {problem.reason}. "
                        f"{problem.advice}".strip(),
                        stacklevel=_stacklevel.find(),
                    )
                if len(kept_values) < len(these_values):
                    n_skipped += (len(these_values) - len(kept_values)) * len(
                        viable_tests
                    )
                    these_values = tuple(kept_values)
                    if not these_values:
                        pair_num += len(viable_tests)
                        continue
            for tst in viable_tests:
                pair_num += 1
                _set_pair(ref, tst, _short_variable_label(var))
                prefix = f"{_short_variable_label(var)} " if many_vars else ""
                print(f"  comparing {prefix}{tst!r} vs {ref!r} [{pair_num}/{n_pairs}]")
                try:
                    these_times = _times_for(tst)
                except Exception as exc:
                    if not skip_missing:
                        raise
                    _skip(repr(tst), repr(tst), exc, expected=(ValueError,))
                    continue
                many_times = times_fan is not None and len(these_times) > 1
                for d in these_values:
                    # `depths`/`sigma0` is sugar for fanning select's vertical entry
                    # over a list -- one comparison per value. Writing it into the
                    # same key the caller may have used means a select={"Z": ...} is
                    # honoured rather than silently overridden by the default. Into
                    # both sides of a pair-spec select -- see :func:`_fanned_select`.
                    sel = _fanned_select(select, fan_key, d, calculated)
                    for t in these_times:
                        # `times=` is the same sugar along time, nested inside the
                        # depth fan -- see :func:`_fanned_time_select` (bins/list)
                        # and :func:`_fanned_season_select` (seasons). Skipped
                        # entirely when times= was never asked for, so `sel` (and
                        # every label below) is untouched and this loop iterates
                        # exactly once, matching today's behaviour byte for byte.
                        is_seasons = times_fan is not None and times_fan[0] == "seasons"
                        sel_t = (
                            sel
                            if times_fan is None
                            else _fanned_season_select(sel, t)
                            if is_seasons
                            else _fanned_mask_select(sel, t)
                            if times_fan[0] == "season_mask"
                            else _fanned_time_select(sel, t)
                        )
                        # A season fan merges per-iteration -- each comparison
                        # computes only its own season (see
                        # _merged_season_aggregate) -- unlike the bins form, which
                        # merges once outside this loop since every bin shares the
                        # same resample+reduce.
                        agg_t = (
                            _merged_season_aggregate(aggregate, season_entry, t)
                            if is_seasons
                            else aggregate
                        )
                        # Label only what varies across the set: repeating the
                        # variable name on every point of a single-variable
                        # fan-out just collides.
                        short = _short_variable_label(var)
                        parts = []
                        if many_vars:
                            parts.append(short)
                        if many_values:
                            parts.append(label_fn(d))
                        if many_times:
                            parts.append(_time_label(t))
                        label = " ".join(parts) if parts else short
                        if pool_bins:
                            # Every step of the bin is its own comparison, pooled
                            # into one score for the bin (see _pooled_bin).
                            try:
                                c = _pooled_bin(
                                    ref, tst, var, sel, t, label, literal_depths
                                )
                            except Exception as exc:
                                if not skip_missing:
                                    raise
                                _skip(label, f"{tst!r} vs {ref!r}", exc)
                                continue
                            out.append(c)
                            continue
                        c = _make_comparison(
                            ref, tst, var, sel_t, agg_t, label, literal_depths
                        )
                        try:
                            c.align(refresh=refresh)
                        except Exception as exc:
                            if not skip_missing:
                                raise
                            _skip(label, f"{tst!r} vs {ref!r}", exc)
                            continue
                        out.append(c)
    _flush_disjoint()
    print(f"  {len(out)} comparison(s) formed; {n_skipped} skipped")
    if left_out and not out:
        # Every reference lacked the depth asked for: an empty set would look like "no
        # data" rather than "the question cannot be answered here".
        raise ValueError(left_out[0])
    # Every pair is aligned by now: the slab has done its job, and left behind it would
    # answer a later prepare_source of the same source with this call's window and
    # variables, whatever that caller asked for.
    _SHARED_SLABS.clear()
    if unexpected:
        if not out:
            # Nothing formed *and* something went wrong that skip_missing is not
            # for: a systematic failure (a bug, a broken read) would otherwise come
            # back as an empty set that looks like "no data". The first one says why.
            raise unexpected[0][1]
        shown = list(
            dict.fromkeys(f"{pair}: {_error_text(exc)}" for pair, exc in unexpected)
        )
        more = f" (and {len(shown) - 3} more)" if len(shown) > 3 else ""
        warnings.warn(
            f"compare() skipped {len(unexpected)} pair(s) that failed with an error "
            "other than a missing variable or no valid data, so they are not in the "
            f"result: {'; '.join(shown[:3])}{more}. Pass skip_missing=False to stop at "
            "the first such error instead.",
            stacklevel=_stacklevel.find(),
        )
    if notes is not None:
        # set after construction, not passed to Comparison(): a note is display text, so
        # it stays out of the constructor's identity/cache-key plumbing altogether
        for c in out:
            c.notes = str(notes)
    return ComparisonSet(out)
