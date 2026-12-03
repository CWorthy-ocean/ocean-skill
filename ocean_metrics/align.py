"""Alignment: bring the two lanes onto one grid/coordinate frame.

Roles are set by name (not argument order): ``test`` vs ``reference``. In both time and
space the pair lands on the **coarser** of the two — the reference's when it is
comparable or coarser, the test's when it is materially finer (a 15-minute mooring
reference against weekly output, a fine satellite product against a coarse model) —
so the finer lane is always the one averaged down, in time (see
:func:`resolve_match_method`) as in space (see :func:`_regrid_target`). The shared
axis keeps the reference's *name* in both directions; which lane actually moved is
recorded (``match_target``/``regrid_target``) rather than assumed. Longitude
conventions are harmonized first — a 0-360 model vs a ±180 observational grid
otherwise produces silently empty overlap. The reference is subset to the test's
bounding box so we regrid over the overlap rather than a whole globe. The result is
**always xarray**, so one metrics engine serves both gridded and point comparisons.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from collections import OrderedDict
from typing import Any, Literal

import numpy as np
import xarray as xr

from ocean_metrics import _stacklevel, depth_convention
from ocean_metrics.cf import find_coord

__all__ = [
    "ALONG_DIM",
    "TIME_DEPTH_OVER",
    "EmptySelection",
    "NoValidData",
    "align",
    "axis_edges",
    "clear_regridder_memo",
    "grid_of",
    "harmonize_longitude",
    "is_composite",
    "match_axis",
    "natural_convention",
    "path_of",
    "perimeter_of",
    "point_of",
    "resolve_match_method",
    "sample_at",
    "subset_to_bbox",
    "subset_to_box",
]


#: Sentinel ``over=`` value meaning "keep both the time and the depth axis standing"
#: -- a bare ``timeSeriesProfile`` reference's own shape (see
#: :func:`ocean_metrics.comparison._implied_over`), distinct from ``None`` (which means
#: "no axis is being scored, this is a single-map comparison" everywhere alignment
#: and family logic check it) and from the ordinary single-axis spellings
#: (``"time"``, ``"Z"``/``"vertical"``) :data:`~ocean_metrics.operators._CF_AXES`
#: resolves. Not itself a CF axis name -- deliberately absent from ``_CF_AXES`` --
#: so :func:`match_axis` has to recognize it explicitly rather than accidentally
#: resolving it as a literal dimension name.
TIME_DEPTH_OVER = "TZ"


class NoValidData(ValueError):
    """A point sample fell where the source has no valid data (a masked/dry cell).

    Raised by :func:`sample_at` when every candidate cell around a station is masked --
    a coastal or fjord station whose interpolation stencil (or nearest cell) the model
    grid treats as land, say. Subclasses ``ValueError`` so every existing caller and any
    ``skip_missing=False`` user still sees a plain ``ValueError``; ``compare()`` under
    ``skip_missing=True`` (:mod:`ocean_metrics.comparison`) catches this specific type to
    skip the one unformable station rather than aborting the whole run over it. A caller
    misusing ``sample_at`` itself (a conservative regrid against a zero-area point, just
    below) is a different, non-skippable mistake and stays a bare ``ValueError``.
    """


class EmptySelection(ValueError):
    """A ``select=`` lon/lat box held no cell of the source.

    Raised by :func:`subset_to_box` when the box is narrower than the grid spacing (a
    ~100 km box on a 1-degree grid can fall between cell centres) or sits outside the
    source's extent. Subclasses ``ValueError`` so every existing caller still sees the
    plain ``ValueError`` it always did; callers that draw many boxes at once
    (:class:`ocean_metrics.xy.XY`) catch this type to drop the one empty panel and say
    why, rather than abort the rest.
    """


#: Sampling methods :func:`sample_at` understands, and what each means at a point.
#: ``nearest`` takes the containing cell's own value; the interpolating spellings weight
#: the surrounding cells. Anything else (a conservative regrid) has no meaning against a
#: zero-area target — see :func:`sample_at`.
NEAREST = "nearest"
_INTERPOLATING = ("bilinear", "linear")

#: Tolerance (degrees) for :func:`natural_convention`'s span comparison and its
#: +180 seam handling. Comfortably above float64 rounding noise on longitude
#: values up to ~720° (~1e-13), comfortably below any real grid spacing.
_CONVENTION_TOL = 1e-6


def _require_xesmf():
    """Import :mod:`xesmf`, or raise a clear install hint (it is conda-only)."""
    try:
        import xesmf
    except ImportError as exc:
        raise ImportError(
            "grid-to-grid regridding needs the 'xesmf' package, which pip cannot "
            "provide -- install it with `conda install -c conda-forge xesmf`, or "
            "install this project from conda-forge instead of pip."
        ) from exc
    return xesmf


def _lon_name(obj) -> str | None:
    """Name of the longitude coordinate, via cf-xarray/vocab with a plain-name fallback.

    Routes through :func:`ocean_metrics.cf.find_coord` -- the same vocab-backed lookup
    :func:`_time_name` already uses below -- so a source spelled ``LONGITUDE``
    (uppercase), ``nav_lon``, or a staggered ``lon_u``/``lon_v`` resolves the same way
    :func:`ocean_metrics.operators.resolve_dim` and every catalog probe already see it.
    The literal tuple is a last-resort fallback for whatever ``find_coord`` cannot
    place (a DataArray whose ``.cf`` accessor sees only its own coords).
    """
    found = find_coord(obj, "longitude")
    if found is not None:
        return str(found.name)
    for nm in ("lon", "longitude", "lon_rho"):
        if nm in obj.coords or nm in getattr(obj, "variables", {}):
            return nm
    return None


def _time_name(obj) -> str | None:
    """Name of the time coordinate, via cf-xarray with a plain-name fallback."""
    coord = find_coord(obj, "time")
    if coord is not None:
        return str(coord.name)
    return next((nm for nm in ("time", "ocean_time") if nm in obj.coords), None)


def _lat_name(obj) -> str | None:
    """Name of the latitude coordinate -- :func:`_lon_name`'s mirror image."""
    found = find_coord(obj, "latitude")
    if found is not None:
        return str(found.name)
    for nm in ("lat", "latitude", "lat_rho"):
        if nm in obj.coords or nm in getattr(obj, "variables", {}):
            return nm
    return None


def harmonize_longitude(obj, convention: Literal["0-360", "-180-180"] = "-180-180"):
    """Return ``obj`` with longitudes in ``convention``.

    Mismatched conventions (a 0-360 model against a ±180 climatology) are a silent
    correctness hazard: regridding "succeeds" and yields all-NaN or garbage. A
    longitude *dimension* coordinate is re-sorted so it stays monotonic.
    """
    lon = _lon_name(obj)
    if lon is None:
        return obj
    vals = obj[lon]
    if convention == "-180-180":
        new = ((vals + 180) % 360) - 180
    else:
        new = vals % 360
    out = obj.assign_coords({lon: new})
    if lon in out.dims:  # 1-D dimension coordinate must stay sorted
        out = out.sortby(lon)
    return out


def natural_convention(obj) -> Literal["0-360", "-180-180"]:
    """Return the longitude convention in which ``obj`` is one contiguous span.

    A domain straddling the antimeridian (a Pacific model running 77°E to 316°E)
    is contiguous in 0-360 and split in ±180 — forced into ±180 its bounding box
    reads as the whole globe, so the reference it is compared against never gets
    cropped, and cell corners derived across the fold average out to ~0°, painting
    conservative regrids across half the planet. Measured rather than assumed:
    whichever convention gives the smaller longitude span is the one the domain is
    contiguous in. Ties (a truly global field, or two spans equal within float
    tolerance) keep ±180, the maps' usual frame. A value that lands on +180 itself
    (a domain that reaches, but does not cross, the dateline) is treated as the
    seam's own coordinate rather than wrapped to -180, which would otherwise
    inflate the ±180 span to the whole globe for a domain that never left it.
    """
    return _convention_preference(obj) or "-180-180"


def _convention_preference(obj) -> Literal["0-360", "-180-180"] | None:
    """Return the convention ``obj`` is contiguous in *only*, or ``None`` on a tie.

    :func:`natural_convention` without its ±180 tie-break: ``None`` means either
    convention keeps ``obj`` in one piece (a global field, or a domain crossing
    neither seam), so ``obj`` alone has no reason to pick one. :func:`align` reads
    that to let the *other* lane decide instead.
    """
    lon = _lon_name(obj)
    if lon is None:
        return None
    vals = np.asarray(obj[lon], dtype="float64").ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    wrapped_180 = ((vals + 180.0) % 360.0) - 180.0
    wrapped_180 = np.where(np.abs(vals - 180.0) <= _CONVENTION_TOL, 180.0, wrapped_180)
    span_180 = np.ptp(wrapped_180)
    span_360 = np.ptp(vals % 360.0)
    if span_360 < span_180 - _CONVENTION_TOL:
        return "0-360"
    if span_180 < span_360 - _CONVENTION_TOL:
        return "-180-180"
    return None


#: Degrees of margin kept around the test's own extent when the reference is cropped to
#: it. Named rather than repeated because two places crop with it and they must agree: a
#: lane pre-cropped with a *smaller* pad than :func:`align` uses would silently hand the
#: comparison a narrower reference than the same call without the pre-crop. Ignored for
#: a *degenerate* (point) bbox -- see :data:`POINT_WINDOW_CELLS` below, and note both
#: agreeing call sites (:func:`ocean_metrics.comparison.prepare_source`'s pre-crop and
#: :func:`align`'s own in-memory crop) go through :func:`subset_to_bbox`, so the
#: exception holds at both without being spelled out twice.
DEFAULT_PAD = 1.0

#: Cells of margin kept on each side of the nearest cell when :func:`subset_to_bbox`
#: is asked for a *degenerate* bbox -- ``lon_min == lon_max and lat_min == lat_max``,
#: what a single-station reference's catalog position (or a routed point ``select``)
#: produces. A degree-based pad is the wrong unit here: on a small regional grid (a
#: fjord model a couple of degrees across) it can keep nearly the whole domain, which
#: is the 2.5 GB a single mooring comparison used to read to sample one cell from.
#: 1 cell covers a nearest-neighbour sample; the interpolating (bilinear) methods
#: need their immediate stencil too; 5 leaves a margin past both, and an 11x11 window
#: is negligible next to a domain this exists to avoid reading whole.
POINT_WINDOW_CELLS = 5

#: The window used instead of :data:`POINT_WINDOW_CELLS` when the comparison's own
#: regrid method is known in advance to resolve to a nearest-neighbour sample (see
#: :meth:`ocean_metrics.comparison.Comparison.align`, which threads this in as
#: ``point_window_cells`` for the *test* lane only). A nearest sample keeps exactly
#: one cell, so the full 5-cell margin -- sized to also cover an interpolating
#: stencil -- reads ~(2*5+1)**2 = 121 columns through an expensive per-column
#: reduction (a climatology mean+std, a vertical transform) for 1 that is ever kept.
#: 1 cell (a 3x3 window) still leaves a one-cell margin so a small catalog/data
#: position mismatch is absorbed without a re-read (see
#: :meth:`~ocean_metrics.comparison.Comparison._verify_point_window`, whose tolerance
#: is coupled to whichever window was actually used) while cutting that read by
#: ~13x; a caller chasing the full ~121x win can pass ``point_window_cells=0`` (a
#: bare 1x1) through the same parameter, at the cost of a re-read whenever the
#: catalog and data positions disagree.
NEAREST_POINT_WINDOW_CELLS = 1


def _is_point_bbox(bbox) -> bool:
    """Whether ``bbox`` names one position rather than a region.

    Exact equality, not a tolerance: both producers of a degenerate bbox --
    :meth:`ocean_metrics.comparison.Comparison._reference_narrowing` (from a
    catalog entry's identical ``geospatial_*_min``/``_max``) and
    :meth:`ocean_metrics.comparison.Comparison._point_route` (the same float
    repeated as both ends of the pair) -- emit exact duplicates, so a tolerance
    would only risk misclassifying a real, if small, region. A near-degenerate
    bbox falls through to the ordinary padded crop below.
    """
    return bbox is not None and bbox[0] == bbox[2] and bbox[1] == bbox[3]


def _point_window(
    obj,
    lon_name: str,
    lat_name: str,
    lon: float,
    lat: float,
    cells: int = POINT_WINDOW_CELLS,
):
    """Window ``obj`` to the nearest cell to ``(lon, lat)``, padded by ``cells``.

    The degenerate-bbox counterpart of :func:`_curvilinear_window`'s padded-degree
    crop: a station reference is eventually *sampled* at one cell
    (:func:`sample_at`), so cropping in degrees -- sized for a region, not a point --
    can keep most of a small grid for nothing. This instead finds the true nearest
    cell first and keeps a small index window around it, which is provably enough
    for both a nearest-neighbour sample (the cell itself) and an interpolating one
    (its immediate stencil), and is a cost optimization exactly like
    :func:`subset_to_bbox`'s curvilinear branch already is -- not a selection, so no
    ``.where`` mask, and never empty: an out-of-domain point still has a nearest
    cell, so this never raises the way the padded crop does. A window near a global
    axis's own seam does not wrap, same as the padded crop's index slice today.

    ``lon`` is wrapped into ``obj``'s own longitude convention first
    (:func:`_bbox_lon_in_convention`), matching :func:`sample_at`'s own wrap -- the
    curvilinear nearest search is convention-safe regardless (:func:`_haversine_km`
    is 360-periodic in longitude), but the rectilinear search below is not.
    """
    lon_values = np.asarray(obj[lon_name])
    lon, _ = _bbox_lon_in_convention(lon_values, lon, lon)
    if lon_name not in obj.dims and lon_values.ndim == 2:
        # Curvilinear: no dimension to slice along, so window the smallest index
        # rectangle around the nearest cell, exactly as _curvilinear_window windows
        # around a padded box.
        iy, ix = _nearest_indices(lon_values, np.asarray(obj[lat_name]), lon, lat)
        dims = obj[lon_name].dims
        eta_dim, xi_dim = dims
        eta0, eta1 = max(iy - cells, 0), iy + cells + 1
        xi0, xi1 = max(ix - cells, 0), ix + cells + 1
        window = {eta_dim: slice(eta0, eta1), xi_dim: slice(xi0, xi1)}
        # A ROMS grid also carries the velocity components' own staggered dims
        # (xi_u/eta_v), one shorter than the rho dims they sit next to -- windowed
        # one cell further out (a halo) so a caller re-deriving geographic velocity
        # on just this window (ocean_metrics.roms.add_geographic_velocity_windowed)
        # can reproduce the exact rho-point average/rotation a full-domain derive
        # would give, without ever building that full-domain graph. `trim` records,
        # per rho dim, how many of the *kept* rho points beyond the window's true
        # edge that windowed re-derive has to discard again -- 1 on a side that is
        # genuinely interior (the halo produced one extra usable rho point there),
        # 0 on a side already at the domain edge (nothing extra to trim; the
        # ordinary edge rule already lands on the right value). A no-op for any
        # other kind of source: xi_u/eta_v simply are not there to find.
        trim: dict[str, tuple[int, int]] = {}
        if "xi_u" in obj.dims and xi_dim == "xi_rho":
            n_xi = obj.sizes[xi_dim]
            window["xi_u"] = slice(max(xi0 - 1, 0), min(xi1, n_xi - 1))
            trim[xi_dim] = (1 if xi0 > 0 else 0, 1 if xi1 < n_xi else 0)
        if "eta_v" in obj.dims and eta_dim == "eta_rho":
            n_eta = obj.sizes[eta_dim]
            window["eta_v"] = slice(max(eta0 - 1, 0), min(eta1, n_eta - 1))
            trim[eta_dim] = (1 if eta0 > 0 else 0, 1 if eta1 < n_eta else 0)
        out = obj.isel(window)
        if trim:
            out.attrs["_roms_stagger_trim"] = trim
        return out
    sel: dict[str, slice] = {}
    if lon_name in obj.dims:
        axis = np.asarray(obj[lon_name], dtype="float64")
        # Seam-safe angular difference rather than .sel(method="nearest"): the axis
        # and the (now-wrapped) point can still straddle the axis's own seam (a
        # ±180 axis and a point just past 180, or vice versa).
        i = int(np.nanargmin(np.abs(((axis - lon) + 180.0) % 360.0 - 180.0)))
        sel[lon_name] = slice(max(i - cells, 0), i + cells + 1)
    if lat_name in obj.dims:
        axis = np.asarray(obj[lat_name], dtype="float64")
        i = int(np.nanargmin(np.abs(axis - lat)))
        sel[lat_name] = slice(max(i - cells, 0), i + cells + 1)
    return obj.isel(sel) if sel else obj


def _bbox_lon_in_convention(values, lon_min: float, lon_max: float):
    """Re-express a bbox's longitudes in whichever convention ``values`` uses.

    A bbox is a pair of bare numbers, so it carries no convention of its own — and
    the two sources in a comparison need not agree. Cropping a ±180 reference to a
    0-360 test's box asks for longitudes 190 to 250 on an axis that stops at 180 and
    gets an empty slice, which reads as "these do not overlap" when in fact one of
    them is global. Both MUR (±180) and a North Pacific model (0-360) are ordinary
    choices, so the mismatch is the common case rather than the exotic one.

    Returns the pair unchanged when both already agree, or when the box lies in
    0-180 where the two conventions coincide.
    """
    finite = np.asarray(values)[np.isfinite(values)]
    if not finite.size:
        return lon_min, lon_max
    obj_is_0360 = float(np.nanmax(finite)) > 180.0
    box_is_0360 = max(lon_min, lon_max) > 180.0
    if obj_is_0360 == box_is_0360:
        return lon_min, lon_max
    if obj_is_0360:
        return lon_min % 360, lon_max % 360
    return ((lon_min + 180) % 360) - 180, ((lon_max + 180) % 360) - 180


def _curvilinear_window(obj, lon_name: str, lat_name: str, bbox, pad: float):
    """Return ``(obj windowed to bbox's index bounds, its inside-mask)`` for a 2-D grid.

    The mask is built elementwise over the 2-D lon/lat, which sidesteps the
    mid-array longitude fold a curvilinear grid can have crossing its own seam:
    unlike a corners/perimeter derivation (:func:`perimeter_of`, :func:`grid_of`),
    which differences *neighbouring* cells and so needs :func:`numpy.unwrap` first,
    a per-cell predicate has no neighbour to compare against and needs none.

    Returns the object windowed to the smallest index rectangle containing every
    inside cell, plus the mask over that same window as an
    :class:`xarray.DataArray` on the grid's own dimensions (so a caller's
    ``.where(mask)`` broadcasts correctly over any extra axis — depth, time — the
    object also carries). When no cell is inside, ``obj`` is returned unwindowed
    and the mask is all ``False`` over its full extent; the caller decides what an
    empty result means.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    lon2d, lat2d = np.asarray(obj[lon_name]), np.asarray(obj[lat_name])
    box_lo, box_hi = _bbox_lon_in_convention(lon2d, lon_min, lon_max)
    if box_lo > box_hi:
        # Box is contiguous only in its own convention: wrap the grid's lon
        # *values* (not the coordinate itself — data stays in its native
        # convention) into that convention, for the comparison below only.
        conv = "0-360" if max(lon_min, lon_max) > 180.0 else "-180-180"
        lon_vals = _wrap_lon(lon2d, conv)
        box_lo, box_hi = lon_min, lon_max
    else:
        lon_vals = lon2d
    inside = (
        (lon_vals >= box_lo - pad)
        & (lon_vals <= box_hi + pad)
        & (lat2d >= lat_min - pad)
        & (lat2d <= lat_max + pad)
    )
    dims = obj[lon_name].dims
    if inside.any():
        rows = np.where(inside.any(axis=1))[0]
        cols = np.where(inside.any(axis=0))[0]
        i0, i1 = int(rows.min()), int(rows.max())
        j0, j1 = int(cols.min()), int(cols.max())
        window = {dims[0]: slice(i0, i1 + 1), dims[1]: slice(j0, j1 + 1)}
        obj = obj.isel(window)
        inside = inside[i0 : i1 + 1, j0 : j1 + 1]
    mask = xr.DataArray(inside, dims=dims)
    return obj, mask


def subset_to_box(obj, bbox, *, subject: str = "the source"):
    """Subset ``obj`` to ``bbox`` (lon_min, lat_min, lon_max, lat_max), exactly.

    The ``select=`` counterpart of :func:`subset_to_bbox`: no padding, and an empty
    result is refused outright rather than silently handed back unchanged, since a
    caller who named a box wants that box, not a hint that something went missing.

    Rectilinear lon/lat (each 1-D, each its own dimension) narrows exactly like an
    ordinary :func:`ocean_metrics.operators.oriented_slice` pair, with the same seam
    handling :func:`subset_to_bbox` has: a box straddling the object's own
    longitude convention (a 170-to-190 request against a ±180 grid) re-expresses
    the *object* in the box's convention rather than silently returning nothing.

    Curvilinear lon/lat (each 2-D, e.g. ROMS's ``lon_rho``/``lat_rho``) has no
    dimension to slice along, so the crop is a boolean predicate over the whole
    2-D grid instead (:func:`_curvilinear_window`): the object is windowed to the
    smallest index rectangle containing every cell inside the box, and cells
    inside that rectangle but outside the box itself (a rotated grid's corners)
    are masked to NaN with ``.where`` — a map drawn from the result shows exactly
    the requested box, not the enclosing parallelogram of grid indices.

    The result carries ``attrs["region"] = [lon_min, lat_min, lon_max, lat_max]``,
    the box as asked (not padded, not re-expressed), for renderers and labels to
    read back.
    """
    from ocean_metrics.operators import oriented_slice

    lon, lat = _lon_name(obj), _lat_name(obj)
    if lon is None or lat is None:
        return obj
    lon_min, lat_min, lon_max, lat_max = bbox
    lon_values = np.asarray(obj[lon])
    rectilinear = lon_values.ndim == 1 and lon in obj.dims and lat in obj.dims

    if rectilinear:
        box_lo, box_hi = _bbox_lon_in_convention(obj[lon], lon_min, lon_max)
        target = obj
        if box_lo > box_hi:
            target = harmonize_longitude(
                target, "0-360" if max(lon_min, lon_max) > 180.0 else "-180-180"
            )
            box_lo, box_hi = lon_min, lon_max
        out = target.sel(
            {
                lon: oriented_slice(target, lon, slice(box_lo, box_hi)),
                lat: oriented_slice(target, lat, slice(lat_min, lat_max)),
            }
        )
        empty = out.sizes.get(lon, 1) == 0 or out.sizes.get(lat, 1) == 0
    else:
        out, inside = _curvilinear_window(obj, lon, lat, bbox, pad=0.0)
        empty = not bool(inside.any())
        if not empty:
            out = out.where(inside)
    if empty:
        raise EmptySelection(
            f"select lon/lat box ({lon_min:g}..{lon_max:g}, {lat_min:g}..{lat_max:g}) "
            f"selects nothing from {subject}: check the box against the source's "
            "extent and longitude convention (0-360 vs +/-180)."
        )
    out.attrs["region"] = [lon_min, lat_min, lon_max, lat_max]
    return out


def subset_to_bbox(
    obj, bbox, pad: float = DEFAULT_PAD, *, point_window_cells: int | None = None
):
    """Subset ``obj`` to ``bbox`` (lon_min, lat_min, lon_max, lat_max) plus ``pad``.

    Honours each axis's stored direction (see
    :func:`ocean_metrics.operators.oriented_slice` — the same rule ``select`` applies to a
    caller's own range, and deliberately the same code, since a bbox and a ``select``
    band are the same question asked twice), and refuses to return an empty result: no
    overlap at all means the two sources do not cover the same region, which is worth
    saying plainly rather than failing later.

    A box that straddles ``obj``'s longitude seam (a Pacific domain's 77°E-316°E
    against a ±180 reference) comes back cropped in the *box's* convention — the
    reference's longitudes are re-expressed and re-sorted so the band stays one
    contiguous slice rather than being split at the seam or half-dropped.

    A curvilinear ``obj`` (2-D lon/lat, e.g. ROMS's ``lon_rho``/``lat_rho``) has no
    dimension to slice along, so it is windowed to the smallest index rectangle
    containing the padded box instead (:func:`_curvilinear_window`) — unlike
    :func:`subset_to_box`, no ``.where`` mask is applied: this crop is a cost
    optimization ahead of a regrid, not a selection, and windowing to a superset
    of the box is exactly what the rectilinear branch below does too.

    A **degenerate** ``bbox`` (``lon_min == lon_max and lat_min == lat_max`` — a
    single station's catalog position, or a routed point ``select``) takes a
    different crop entirely (:func:`_point_window`): ``pad`` (a *region* margin, in
    degrees) is the wrong unit for a *point* eventually sampled at one cell, and on
    a small grid can keep nearly the whole domain for nothing. The window is
    instead sized in cells around the true nearest one (:data:`POINT_WINDOW_CELLS`
    by default, or ``point_window_cells`` when a caller who already knows the regrid
    method resolves to nearest passes a tighter one -- see
    :data:`NEAREST_POINT_WINDOW_CELLS`), ``pad`` is ignored, and this never raises —
    an out-of-domain point still has a nearest cell, so a small (if unhelpful) window
    comes back rather than "no overlap"; the caller decides what the far-off nearest
    cell means (see :func:`sample_at`'s own offset warning).
    """
    from ocean_metrics.operators import oriented_slice

    lon, lat = _lon_name(obj), _lat_name(obj)
    if lon is None or lat is None:
        return obj
    if _is_point_bbox(bbox):
        cells = POINT_WINDOW_CELLS if point_window_cells is None else point_window_cells
        return _point_window(obj, lon, lat, float(bbox[0]), float(bbox[1]), cells=cells)
    lon_values = np.asarray(obj[lon])
    if lon not in obj.dims and lon_values.ndim == 2:
        out, inside = _curvilinear_window(obj, lon, lat, bbox, pad=pad)
        if not bool(inside.any()):
            lon_min, lat_min, lon_max, lat_max = bbox
            raise ValueError(
                f"no overlap: the reference does not cover the test's extent "
                f"(lon {lon_min:g} to {lon_max:g}, lat {lat_min:g} to "
                f"{lat_max:g}). Check the two sources really overlap in space."
            )
        return out

    lon_min, lat_min, lon_max, lat_max = bbox
    box_lo, box_hi = _bbox_lon_in_convention(obj[lon], lon_min, lon_max)
    if box_lo > box_hi and lon in obj.dims:
        # Contiguous in the box's own convention, split in the reference's: the box
        # straddles the reference's seam (0/360, or the antimeridian — the Pacific
        # case). Slicing either half would silently drop the other, so re-express the
        # *reference* in the box's convention instead: a global axis stays global,
        # re-sorted, and the slice below keeps the one contiguous band the box names.
        obj = harmonize_longitude(
            obj, "0-360" if max(lon_min, lon_max) > 180.0 else "-180-180"
        )
        box_lo, box_hi = lon_min, lon_max
    lon_min, lon_max = box_lo, box_hi
    sel = {}
    if lon in obj.dims:
        sel[lon] = oriented_slice(obj, lon, slice(lon_min - pad, lon_max + pad))
    if lat in obj.dims:
        sel[lat] = oriented_slice(obj, lat, slice(lat_min - pad, lat_max + pad))
    if not sel:
        return obj
    out = obj.sel(**sel)
    empty = [d for d in sel if out.sizes.get(d, 1) == 0]
    if empty:
        raise ValueError(
            f"no overlap along {empty}: the reference does not cover the test's "
            f"extent (lon {lon_min:g} to {lon_max:g}, lat {lat_min:g} to "
            f"{lat_max:g}). Check the two sources really overlap in space."
        )
    return out


def time_span_of(obj, pad_steps: float = 1.0):
    """``(start, stop)`` of ``obj``'s time axis, or ``None`` if it has none.

    The temporal counterpart of :func:`bbox_of`, and wanted for the same reason: a
    reference cropped to the test's *region* but not to its *window* is still the
    whole record. MUR against one year of a regional model is 5462x6251 per step —
    a manageable map, and 2.2 TB once all 8838 daily steps come with it.

    Padded by one of the test's own steps on each side so nearest-neighbour matching
    at the first and last times still has a candidate to reach for; a single-time
    test gets no pad, having no step to measure.
    """
    name = _time_name(obj)
    if name is None or obj.sizes.get(name, 0) == 0:
        return None
    values = np.asarray(obj[name])
    lo, hi = values.min(), values.max()
    if values.size > 1 and pad_steps:
        step = np.median(np.diff(np.sort(values)))
        lo, hi = lo - pad_steps * step, hi + pad_steps * step
    return lo, hi


def subset_to_time(obj, window):
    """Crop ``obj`` to ``window`` along its time axis, if it has one.

    Unlike :func:`subset_to_bbox` an empty result is *not* an error here: a
    climatology or a static field legitimately shares no calendar span with the
    test, and the comparison's own time handling reports that far more precisely
    than a crop can.

    Crops by a boolean value mask rather than a label ``.sel`` slice. A label
    slice's bound resolution is index-dependent: on a plain monotonic
    ``datetime64`` axis an out-of-range bound is tolerated (silently clipped to
    the axis' own extent), but on a non-monotonic or duplicate-valued axis --
    two overlapping source files concatenated without a clean dedupe, say --
    the same out-of-range bound raises ``KeyError`` instead. ``window``'s
    bounds routinely come from a *different* source's declared record (see
    :meth:`ocean_metrics.comparison.Comparison._reference_narrowing`, which crops
    a test lane to a repeat-visit reference's catalog coverage) and so
    routinely land past this object's own axis -- a comparison must not crash
    just because the reference's record runs longer than the test's. A value
    mask answers "which steps fall in ``window``" directly, for any axis shape
    or order, and never raises.

    The mask only decides *which* steps; how they are then selected depends on
    what it kept. A sorted axis and a ``[lo, hi]`` window always keep one
    contiguous run, and that run is selected with a ``slice`` -- on a long lazy
    dataset (a year of hourly history files is hundreds of thousands of
    one-step chunks) a fancy-index selection is much more expensive to build
    than a slice, which only has to find the few chunks it keeps, and the
    result is identical. Any other kept set (a gappy selection on an unsorted
    axis) is selected by the mask itself, as before.
    """
    name = _time_name(obj)
    if name is None or window is None or name not in obj.dims:
        return obj
    values = np.asarray(obj[name].values)
    lo, hi = window
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo  # written high-to-low; a range is a range either way
    if values.dtype.kind == "M":
        lo = np.datetime64(lo) if lo is not None else lo
        hi = np.datetime64(hi) if hi is not None else hi
    mask = np.ones(values.shape, dtype=bool)
    if lo is not None:
        mask &= values >= lo
    if hi is not None:
        mask &= values <= hi
    kept = np.flatnonzero(mask)
    if kept.size == 0:
        return obj
    first, last = int(kept[0]), int(kept[-1])
    contiguous = last - first + 1 == kept.size  # no gap between first and last kept
    out = obj.isel({name: slice(first, last + 1) if contiguous else mask})
    return obj if out.sizes.get(name, 0) == 0 else out


#: How many of a lane's usual steps may lie between the two steps interpolation brackets
#: a target with before the target counts as falling in a *gap* in the record (a
#: corrupted day, a missing file) rather than between neighbours. Folded into the cache
#: key of an interpolating lane and comparison, so changing it re-keys what it changes.
TIME_GAP_FACTOR = 1.5


def _time_target_steps(values, targets, method: str):
    """Return ``(pos, in_span, in_gap)``: the steps of ``values`` that ``targets`` use.

    ``values`` is a time axis already strictly ascending and unique (see
    :func:`_sorted_unique_on`). The one place that decides which steps a discrete time
    crop needs, shared by :func:`subset_to_time_targets` (which selects them -- and, for
    ``interp``, interpolates between them) and :func:`preselect_time_targets` (which
    only selects them, ahead of a spatial crop), so the two cannot disagree about which
    step a target uses. ``pos`` is sorted and unique. ``method="nearest"`` uses each
    target's single nearest step, and every target is in span (nearest has no span to
    miss); ``"interp"``/``"linear"`` use the step *before* and the step *after* each
    target (``pandas``' own ``ffill``/``bfill`` indexers), and a target with no step on
    one side is out of span and uses none. A target whose two steps are further apart
    than :data:`TIME_GAP_FACTOR` times the axis' median step is ``in_gap`` and uses none
    either: interpolating across a hole in the record would answer from steps days from
    the target. A target on a step has one step on both sides, and is never in a gap.
    """
    import pandas as pd

    idx = pd.Index(values)
    targets = np.asarray(targets)
    if method not in ("interp", "linear"):
        pos = idx.get_indexer(targets, method="nearest")
        every = np.ones(targets.shape, dtype=bool)
        return np.unique(pos[pos >= 0]), every, ~every
    lo = idx.get_indexer(targets, method="ffill")
    hi = idx.get_indexer(targets, method="bfill")
    in_span = (lo >= 0) & (hi >= 0)
    width = values[np.where(in_span, hi, 0)] - values[np.where(in_span, lo, 0)]
    in_gap = in_span & (width > TIME_GAP_FACTOR * np.median(np.diff(values)))
    use = in_span & ~in_gap
    return np.unique(np.concatenate([lo[use], hi[use]])), in_span, in_gap


def _warn_targets_outside_span(name: str, values, dropped) -> None:
    """Warn that the ``dropped`` target times have no step on a side of them.

    Said whether some or *all* targets are out of span -- silently falling back to the
    unpruned object when every target missed would leave the caller no sign that nothing
    was actually interpolated (the same "say so, don't just fail open quietly" idiom
    :func:`ocean_metrics.roms.to_depth`'s own all-NaN-target warning follows).
    """
    warnings.warn(
        f"{dropped.size} target time(s) fall outside {name!r}'s own span "
        f"({values[0]} to {values[-1]}) and have no step to interpolate "
        f"between -- dropped rather than extrapolated: {list(dropped)}.",
        stacklevel=_stacklevel.find(),
    )


def _warn_targets_in_gap(name: str, values, dropped) -> None:
    """Warn that the ``dropped`` target times fall in a gap in the record."""
    import pandas as pd

    step = np.median(np.diff(values))
    usual = str(step)
    if step.dtype.kind == "m":
        usual = _duration(step / np.timedelta64(1, "s"))
    first = ", ".join(str(pd.Timestamp(t)) for t in dropped[:3])
    warnings.warn(
        f"{dropped.size} target time(s) fall in a gap in {name!r}'s record -- the "
        f"steps either side of them are more than {TIME_GAP_FACTOR:g}x its usual "
        f"{usual} apart -- dropped rather than interpolated across: {first}"
        f"{', ...' if dropped.size > 3 else ''}.",
        stacklevel=_stacklevel.find(),
    )


def _warn_dropped_targets(name: str, values, targets, in_span, in_gap):
    """Warn about each kind of target :func:`_time_target_steps` cannot use.

    Returns the mask of those it can, for the callers' two steps to share.
    """
    if not in_span.all():
        _warn_targets_outside_span(name, values, targets[~in_span])
    if in_gap.any():
        _warn_targets_in_gap(name, values, targets[in_gap])
    return in_span & ~in_gap


def preselect_time_targets(obj, targets, method: str = "nearest"):
    """Return ``(obj, targets)``, ``obj`` cut by indexing to the steps it will use.

    The cheap half of :func:`subset_to_time_targets`, for running *before* a spatial
    crop. That function ends by interpolating (``method="interp"``/``"linear"``), and
    xarray's dask ``interp`` concatenates the interpolated dimension's chunks for every
    output block: applied to a lane still at its full horizontal extent it interpolates
    whole-domain fields, where applied after the spatial crop it interpolates the few
    cells that are kept. Selecting the steps first -- the ones
    :func:`_time_target_steps` says the targets use (nearest: each target's nearest
    step; interp: the two steps around each in-span target) -- costs a slice, or one
    index array when they are not consecutive, and leaves the spatial crop only those
    steps to slice. The targets' own work then runs on what is left and gives the values
    it would have given on the whole axis: every step it looks at is still there, and
    still the nearest or the bracketing one.

    ``targets`` comes back narrowed to the ones in span and not in a gap, for
    ``interp``: such a target is reported here, once, against the whole axis (see
    :func:`_warn_dropped_targets`), where the cut object's span and step would misstate
    the record. Hand the returned ``targets`` to :func:`subset_to_time_targets`
    afterwards.
    ``(obj, targets)`` come back unchanged whenever there is nothing to cut: no time
    dimension, no targets, a single step, every step in use -- or no target in span,
    which :func:`subset_to_time_targets` meets with the whole object, as before.

    An axis that is out of order or repeats a stamp is read as :func:`_sorted_unique_on`
    reads it (ascending, a repeat's *first* occurrence), so the selection is the very
    one that function would make.
    """
    name = _time_name(obj)
    if name is None or name not in obj.dims:
        return obj, targets
    if targets is None or len(targets) == 0 or obj.sizes[name] <= 1:
        return obj, targets
    import pandas as pd

    raw = np.asarray(obj[name].values)
    idx = pd.Index(raw)
    if idx.is_monotonic_increasing and idx.is_unique:
        values, first = raw, None
    else:
        values, first = np.unique(raw, return_index=True)
    if values.size <= 1:
        return obj, targets
    targets = np.asarray(targets)
    pos, in_span, in_gap = _time_target_steps(values, targets, method)
    keep = _warn_dropped_targets(name, values, targets, in_span, in_gap)
    if not keep.all():
        targets = targets[keep]
    if pos.size == 0 or pos.size == values.size:
        return obj, targets
    if first is not None:
        pos = first[pos]  # back to where those steps sit in ``obj`` itself
    if first is None and pos[-1] - pos[0] + 1 == pos.size:
        return obj.isel({name: slice(int(pos[0]), int(pos[-1]) + 1)}), targets
    return obj.isel({name: pos}), targets


def subset_to_time_targets(obj, targets, method: str = "nearest"):
    """Crop ``obj`` to (or interpolate it onto) each of ``targets``, along its
    time axis.

    The discrete counterpart of :func:`subset_to_time`'s contiguous window: a
    repeat-visit reference (a mooring, a CTD station visited every so often) is
    eventually paired one cast at a time with whichever test step lands nearest
    it (:func:`_match_by_nearest`'s own ``method="nearest"`` index lookup, the
    same one used here) -- every step a contiguous window keeps *between* two
    casts is read (and, for a ROMS lane, vertically transformed by ``_prepare``)
    only to be discarded once alignment picks its nearest neighbours. This
    prunes to that same nearest-step set first (``method="nearest"``, the
    default), or -- for a low-frequency model whose nearest step could sit
    meaningfully far in time from a cast -- linearly interpolates the whole
    object onto the cast times instead (``method="interp"``/``"linear"``),
    keeping only the bracketing steps read for it.

    ``method="nearest"`` is a superset by construction, never a stricter cut
    than alignment's own: no ``tolerance`` is applied here (unlike
    :func:`_match_by_nearest`, which drops a target with no step close
    enough), so a target far from every step still keeps its single nearest
    one, and alignment's own tolerance -- with its own "N steps unmatched"
    warning -- decides afterward whether that step actually counts as a match.

    ``method="interp"``/``"linear"`` instead keeps only the step *before* and
    *after* each target (``pandas``' own ``ffill``/``bfill`` indexers) and
    calls :meth:`xarray.Dataset.interp` on the whole object -- so every
    variable sharing the time dimension (a ROMS lane's ``z_rho``/``zeta``/``h``
    included) moves onto the cast times consistently, not just the requested
    field. A target outside the object's own span (no step on one side) has no
    bracket to interpolate from and is dropped, with a warning -- no
    extrapolation, the same convention :func:`_match_vertical` uses past its test
    lane's own range (and :func:`ocean_metrics.roms.to_depth` outside the water column
    itself). So is a target in a gap in the record, whose two steps are further apart
    than :data:`TIME_GAP_FACTOR` of its usual step (see :func:`_time_target_steps`).
    Unlike ``"nearest"``, this never takes the "keep everything, nothing to
    prune" shortcut: even when every target already falls inside the record,
    the object must still land exactly *on* the cast instants, not merely
    somewhere close to all of them.

    Silently returns ``obj`` unchanged if it has no time *dimension* (already
    scalar, or none at all), if ``targets`` is empty, if there are fewer than
    two steps to bracket with, or (``interp`` only) if every target fell
    outside the object's span -- there is nothing to prune or interpolate with.

    Sorted and de-duplicated on its time axis first, via :func:`_sorted_unique_on`,
    if it is not already both -- a real model lane can fail either requirement
    (two source files concatenated without a clean sort/dedupe, a plausible
    ROMS/kerchunk multi-file artifact): out of order raises ``ValueError`` out of
    ``pandas``' own nearest-step lookup, which requires a sorted index; a repeated
    timestamp at a concat seam raises ``InvalidIndexError`` instead, since that
    same lookup also requires a *unique* one. See that function's own docstring
    for what "first occurrence" means for a genuine duplicate. Everything else
    below is unaffected: reordering/de-duplicating this one axis does not change
    which step ends up nearest any given target.
    """
    name = _time_name(obj)
    if name is None or name not in obj.dims:
        return obj
    if targets is None or len(targets) == 0:
        return obj
    if obj.sizes[name] <= 1:
        return obj
    obj = _sorted_unique_on(obj, name)
    values = np.asarray(obj[name].values)
    if values.size <= 1:
        return obj
    targets = np.asarray(targets)
    pos, in_span, in_gap = _time_target_steps(values, targets, method)
    if method not in ("interp", "linear"):
        if pos.size == 0 or pos.size == values.size:
            return obj
        return obj.isel({name: pos})

    keep = _warn_dropped_targets(name, values, targets, in_span, in_gap)
    if not keep.any():
        return obj
    targets = targets[keep]
    cropped = obj.isel({name: pos})
    if values.dtype.kind == "M" and targets.dtype.kind == "M":
        # One resolution on both sides first: interp reads a datetime64 axis and its
        # targets each in their own unit, so a model clock in seconds (what
        # roms._decode_time builds) against a reference's finer stamps put every target
        # outside the span -- an all-NaN lane, with no warning.
        stamps = cropped[name]
        cropped = cropped.assign_coords(
            {name: (stamps.dims, stamps.values.astype("datetime64[ns]"), stamps.attrs)}
        )
        targets = targets.astype("datetime64[ns]")
    return cropped.interp({name: targets}, method="linear")


def month_axis(obj) -> str | None:
    """Return the dimension a monthly climatology lays its months along, else ``None``.

    A climatology here is an object with a one-dimensional integer ``month`` coordinate
    (1 to 12, no repeats) and **no dated time axis**: either ``month`` is itself the
    dimension (a roms-tools climatology file, the Holte & Talley product), or it rides
    on a ``time`` dimension left undecoded because "months since ..." names no calendar
    (WOA23's monthly stack, see :func:`ocean_metrics.sources._with_month_coordinate`).
    The dimension of the first kind is ``"month"``, of the second ``"time"`` (or
    whatever that axis is called) -- the caller tells them apart by comparing the
    return with ``"month"``.

    ``None`` for anything dated (a decoded calendar ``time`` stands beside the
    months), a ``month`` that is not an index of the calendar (two-dimensional,
    non-integer, outside 1..12, repeated), a table, or an object with no ``month``.
    """
    if not hasattr(obj, "coords") or "month" not in obj.coords:
        return None
    month = obj.coords["month"]
    if month.ndim != 1 or month.size == 0:
        return None
    try:
        values = np.asarray(month.values, dtype=float)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(values).all() or not (values == np.round(values)).all():
        return None
    ints = values.astype(int)
    if ints.min() < 1 or ints.max() > 12 or len(set(ints.tolist())) != ints.size:
        return None
    dim = str(month.dims[0])
    from ocean_metrics.operators import resolve_dim

    tdim = resolve_dim(obj, "T")
    if tdim is not None and tdim in obj.coords and tdim != "month":
        stamps = obj.coords[tdim]
        if stamps.dtype.kind == "M" or (
            stamps.dtype.kind == "O"
            and stamps.size
            and hasattr(stamps.values.reshape(-1)[0], "calendar")
        ):
            return None  # a decoded calendar: the object is dated, not a climatology
    return dim


def follow_months(obj, times) -> tuple[Any, int]:
    """Lay a monthly climatology out along ``times``: each step gets its own month.

    ``obj`` is an object :func:`month_axis` reads as a climatology; the result has a
    dated ``time`` axis equal to ``times`` (those whose calendar month the climatology
    holds), each step carrying that step's month. January 2011 and January 2012 both
    carry the climatology's January: the climatology is *repeated* at the months of
    ``times``, never interpolated. Everything downstream -- selecting a bin by date,
    averaging it, pairing it step by step with a dated lane -- then treats the result as
    the dated series it now is, which is what makes a bin spanning several months the
    mean of those months weighted by how many of ``times`` fall in each.

    A ``month``-dimensioned climatology renames that dimension to ``time``; an
    undecoded ``time`` keeps its name and swaps its raw values for the dates. The
    ``month`` coordinate is dropped either way (it has done its job).

    Returns ``(followed, dropped)``: ``dropped`` counts the steps of ``times`` whose
    month the climatology lacks (a four-month climatology against a year of steps);
    they are left out of the followed object. ``obj`` itself is returned, with
    ``dropped = 0``, when it is not a climatology or ``times`` is empty; every step
    missing raises ``ValueError``.
    """
    dim = month_axis(obj)
    stamps = np.asarray(times)
    if dim is None or stamps.size == 0:
        return obj, 0
    wanted = np.asarray(xr.DataArray(stamps, dims="step").dt.month.values, dtype=int)
    have = {int(m): i for i, m in enumerate(np.asarray(obj.coords["month"].values))}
    keep = [i for i, m in enumerate(wanted) if int(m) in have]
    if not keep:
        raise ValueError(
            f"none of the {stamps.size} test time steps falls in a month the "
            f"climatology holds (it has months {sorted(have)})."
        )
    out = obj.isel({dim: [have[int(wanted[i])] for i in keep]})
    dates = stamps[keep]
    out = out.drop_vars("month")
    if dim == "month":
        out = out.drop_vars("time", errors="ignore").rename_dims({"month": "time"})
        out = out.assign_coords(time=("time", dates))
    else:
        out = out.assign_coords({dim: (dim, dates)})
    return out, stamps.size - len(keep)


def bbox_of(obj) -> tuple[float, float, float, float]:
    """Return ``(lon_min, lat_min, lon_max, lat_max)`` of ``obj``."""
    lon, lat = _lon_name(obj), _lat_name(obj)
    lo, la = np.asarray(obj[lon]), np.asarray(obj[lat])
    return (
        float(np.nanmin(lo)),
        float(np.nanmin(la)),
        float(np.nanmax(lo)),
        float(np.nanmax(la)),
    )


def _thin_ring(n: int, max_points: int) -> np.ndarray:
    """Return indices thinning a length-``n`` open edge to at most ``max_points``.

    Always keeps index 0 and ``n - 1`` (the edge's own endpoints, i.e. the
    quadrilateral's corners), so thinning can shrink a long edge without ever
    rounding a corner off the traced shape.
    """
    if n <= max_points:
        return np.arange(n)
    step = int(np.ceil((n - 1) / (max_points - 1)))
    return np.r_[np.arange(0, n - 1, step), n - 1]


def perimeter_of(lon, lat, *, max_points: int = 400) -> np.ndarray | None:
    """Return the closed grid-edge ring of ``lon``/``lat`` as an ``(N, 2)`` array.

    For a 2-D (curvilinear) grid this traces the true boundary — the four edge rows/
    columns of the array, walked corner to corner — which is exact for a rotated grid
    like a ROMS domain, not an approximation fit to a point cloud. For a 1-D
    (rectilinear) grid the perimeter *is* the bounding-box rectangle, so that is what
    comes back. Returns ``None`` for anything else (0-D, mismatched ndim, empty).

    Each edge is thinned independently with :func:`_thin_ring` before assembly, so no
    corner of a rotated quadrilateral is ever rounded off by thinning a long edge.
    Longitude is unwrapped first (period 360) so a ring crossing the antimeridian
    stays contiguous — the same idiom :func:`grid_of` uses for the same reason; the
    unwrapped values are equivalent degrees on the sphere, not out-of-range ones.
    """
    lon, lat = np.asarray(lon, dtype="float64"), np.asarray(lat, dtype="float64")
    if lon.ndim != lat.ndim or lon.ndim not in (1, 2) or lon.size == 0 or lat.size == 0:
        return None
    if lon.ndim == 1:
        # 1-D axes are independent (lon has nx values, lat has ny) — unlike the 2-D
        # case they need not share a shape.
        lo0, la0, lo1, la1 = (
            float(np.nanmin(lon)),
            float(np.nanmin(lat)),
            float(np.nanmax(lon)),
            float(np.nanmax(lat)),
        )
        return np.array([[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]])
    if lon.shape != lat.shape:
        return None

    lon = np.unwrap(np.unwrap(lon, axis=1, period=360.0), axis=0, period=360.0)
    ny, nx = lon.shape
    if ny < 2 or nx < 2:
        return None

    # Walk the four edges corner to corner — top left→right, right top→bottom,
    # bottom right→left, left bottom→top — each edge dropping the point it shares
    # with the edge before it, so the ring has no repeated vertex except the closing
    # one. Per-edge thinning budget so a long, thin domain (nx >> ny, say) doesn't
    # starve its short edges to bare corners while the long ones stay dense.
    budget = max(2, max_points // 4)
    top_i = _thin_ring(nx, budget)
    side_i = _thin_ring(ny, budget)
    bottom_i = _thin_ring(nx, budget)

    def _ring(arr: np.ndarray) -> np.ndarray:
        top = arr[0, :][top_i]
        right = arr[:, -1][side_i][1:]
        bottom = arr[-1, ::-1][bottom_i][1:]
        left = arr[::-1, 0][side_i][1:-1]  # both ends already the top/bottom corners
        return np.concatenate([top, right, bottom, left, top[:1]])

    return np.column_stack([_ring(lon), _ring(lat)])


def _as_xesmf(obj):
    """Return ``obj`` with coords named ``lon``/``lat`` as xesmf expects.

    A ROMS lane carries *two* longitude coordinates -- the native ``lon_rho`` and a
    plain ``lon`` alias (:func:`ocean_metrics.roms.standardize` assigns the plain names
    on top of the rho ones without dropping either) -- and :func:`_lon_name`/
    :func:`_lat_name` resolve only one of each pair (CF-first, so the rho name, per
    :data:`ocean_metrics.vocabulary.COORD_FALLBACKS`). Renaming that resolved name
    straight onto ``"lon"``/``"lat"`` then collides with the plain alias already
    sitting there -- ``ValueError: the new name 'lon' conflicts``. Every leftover
    fallback spelling is therefore dropped first, before the rename, excluding
    whichever one :func:`_lon_name`/:func:`_lat_name` actually resolved (that one is
    what gets renamed *onto* ``lon``/``lat``, not a redundant alias to discard).
    """
    from ocean_metrics.vocabulary import COORD_FALLBACKS

    lon, lat = _lon_name(obj), _lat_name(obj)
    leftover = [
        name
        for name in (*COORD_FALLBACKS["longitude"], *COORD_FALLBACKS["latitude"])
        if name in obj.coords and name not in (lon, lat)
    ]
    if leftover:
        obj = obj.drop_vars(leftover)
    ren = {}
    if lon and lon != "lon":
        ren[lon] = "lon"
    if lat and lat != "lat":
        ren[lat] = "lat"
    return obj.rename(ren) if ren else obj


def _corners_1d(c: np.ndarray) -> np.ndarray:
    """Cell edges for 1-D centres: midpoints, with the two ends extrapolated."""
    mid = 0.5 * (c[:-1] + c[1:])
    first = c[0] - (mid[0] - c[0])
    last = c[-1] + (c[-1] - mid[-1])
    return np.concatenate([[first], mid, [last]])


def _corners_2d(a: np.ndarray) -> np.ndarray:
    """Cell corners ``(ny+1, nx+1)`` for 2-D curvilinear centres ``(ny, nx)``.

    Pads the centres by one ring using linear extrapolation, then averages each 2x2
    block. ROMS grids ship rho/u/v points but no corner (psi) array covering the full
    boundary, so corners have to be derived like this for conservative regridding.
    """
    ny, nx = a.shape
    p = np.empty((ny + 2, nx + 2), dtype=float)
    p[1:-1, 1:-1] = a
    p[0, 1:-1] = 2 * a[0, :] - a[1, :]
    p[-1, 1:-1] = 2 * a[-1, :] - a[-2, :]
    p[:, 0] = 2 * p[:, 1] - p[:, 2]
    p[:, -1] = 2 * p[:, -2] - p[:, -3]
    return 0.25 * (p[:-1, :-1] + p[:-1, 1:] + p[1:, :-1] + p[1:, 1:])


def grid_of(obj, bounds: bool = False) -> xr.Dataset:
    """Return the grid xesmf needs: ``lon``/``lat`` (+ corners when ``bounds``).

    A separate Dataset is required because cell corners live on their own dimensions,
    which a DataArray cannot carry. Handles 1-D (regular) and 2-D (curvilinear)
    coordinates; ROMS ships no full corner array, so corners are derived.
    """
    lon_da, lat_da = obj["lon"], obj["lat"]
    grid = xr.Dataset({"lon": lon_da, "lat": lat_da})
    if not bounds:
        return grid
    lon, lat = np.asarray(lon_da), np.asarray(lat_da)
    if lon.ndim == 1 and lat.ndim == 1:
        grid = grid.assign_coords(
            lon_b=("lon_b", _corners_1d(lon)), lat_b=("lat_b", _corners_1d(lat))
        )
    elif lon.ndim == 2 and lat.ndim == 2:
        # A curvilinear grid straddling its convention's seam folds mid-array
        # (…179.9, -179.9…), and corners averaged across the fold land near 0° —
        # cells spanning half the globe. Unwrap to a continuous field first; ESMF
        # reads degrees on the sphere, so values past ±180 are equivalent, not wrong.
        lon = np.unwrap(np.unwrap(lon, axis=1, period=360.0), axis=0, period=360.0)
        grid = grid.assign_coords(
            lon_b=(("y_b", "x_b"), _corners_2d(lon)),
            lat_b=(("y_b", "x_b"), _corners_2d(lat)),
        )
    else:
        raise ValueError(f"cannot derive bounds for lon/lat with ndim {lon.ndim}")
    return grid


def _single_value(obj, name: str, tol: float = 1e-6) -> float | None:
    """Return the one value ``obj[name]`` takes, or ``None`` if it varies."""
    values = np.asarray(obj[name], dtype="float64").ravel()
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    if finite.size > 1 and float(np.ptp(finite)) > tol:
        return None
    return float(finite[0])


def point_of(obj) -> tuple[float, float] | None:
    """Return ``(lon, lat)`` when ``obj`` sits at one place, else ``None``.

    Both "is this a point?" and "where?", because every caller needs them together: a
    station lane is recognized *by* having one position, and the position is then what
    the other lane gets sampled at. A field whose lon/lat vary returns ``None``.
    """
    lon_name, lat_name = _lon_name(obj), _lat_name(obj)
    if lon_name is None or lat_name is None:
        return None
    lon, lat = _single_value(obj, lon_name), _single_value(obj, lat_name)
    return None if lon is None or lat is None else (lon, lat)


#: The along-path dimension a vertical section is carried on -- see :func:`path_of`
#: and :func:`ocean_metrics.transect.grid_slice`. One name shared by both modules so a
#: section is recognized the same way everywhere, the way :data:`NEAREST` is one
#: spelling shared by every caller of :func:`sample_at`.
ALONG_DIM = "along"


def path_of(obj) -> str | None:
    """Return the along-path dimension name when ``obj`` is a vertical-section lane.

    A :func:`~ocean_metrics.transect.grid_slice` result carries 1-D ``lon``/``lat``
    coordinates riding on one dedicated dimension (:data:`ALONG_DIM`) — distinct
    from a rectilinear map, where longitude *is* its own dimension, and distinct
    from a curvilinear one, where it is 2-D. Deliberately keyed on the dimension's
    *name* rather than inferred from shape alone: a moving trajectory's
    ``lon(time)``/``lat(time)`` has the same 1-D-coordinate-on-a-shared-dim shape
    as a section, but is a position that moves in *time*, not a cut through
    *space* — reading it as a section here would be wrong the same way
    :func:`ocean_metrics.operators._point_selectable` deliberately leaves a
    trajectory to its own recipe rather than sampling it like a curvilinear grid.
    """
    lon_name, lat_name = _lon_name(obj), _lat_name(obj)
    if lon_name is None or lat_name is None:
        return None
    if ALONG_DIM not in obj.dims:
        return None
    if obj[lon_name].dims != (ALONG_DIM,) or obj[lat_name].dims != (ALONG_DIM,):
        return None
    return ALONG_DIM


#: Vertical-axis dimension names a section lane may carry: ``"z"`` from
#: :func:`ocean_metrics.roms.to_depth` (negative-down), or an observational
#: product's own level axis (positive-down) before :func:`_align_along_path`
#: renames it onto ``"z"``. One tuple so the two speak the same vocabulary --
#: :func:`ocean_metrics.comparison._prepare`'s own observational ``zname`` lookup
#: is this list's tail (``SECTION_VERTICAL_DIMS[1:]``).
SECTION_VERTICAL_DIMS: tuple[str, ...] = ("z", "depth", "depth_surface", "lev")


def _wrap_lon(lon: float, convention: str) -> float:
    """Put a single longitude in ``convention``, as :func:`harmonize_longitude` does."""
    return lon % 360 if convention == "0-360" else ((lon + 180) % 360) - 180


def _haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in km, elementwise.

    A plain Euclidean distance in *degrees* is not a distance: a degree of longitude is
    64 km at Station Papa's latitude and 111 km at the equator, so the cell it picks can
    be tens of km further away than the nearest one. Verified at 50 N: degrees pick a
    cell 100 km away where this picks one at 71.5 km.
    """
    r = 6371.0088
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dp, dl = p2 - p1, np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def _cell_km(obj, lon_name: str, lat_name: str) -> float:
    """Return a representative cell diagonal in km, for reporting an offset against.

    Read off the coordinates themselves rather than trusted from metadata, so it is
    right for a subset grid and for a curvilinear one. A median over the whole grid is
    enough: this only ever scales a warning threshold.
    """
    lon, lat = np.asarray(obj[lon_name]), np.asarray(obj[lat_name])
    mid = float(np.nanmedian(lat))
    if lon.ndim == 1 and lat.ndim == 1:
        dx = float(np.nanmedian(np.abs(np.diff(lon)))) if lon.size > 1 else 0.0
        dy = float(np.nanmedian(np.abs(np.diff(lat)))) if lat.size > 1 else 0.0
    else:
        dx = (
            float(np.nanmedian(np.abs(np.diff(lon, axis=-1))))
            if lon.shape[-1] > 1
            else 0.0
        )
        dy = (
            float(np.nanmedian(np.abs(np.diff(lat, axis=0))))
            if lat.shape[0] > 1
            else 0.0
        )
    km_x = dx * 111.32 * float(np.cos(np.deg2rad(mid)))
    km_y = dy * 110.57
    return float(np.hypot(km_x, km_y))


def _nearest_indices(lon_2d, lat_2d, lon: float, lat: float) -> tuple[int, ...]:
    """Return indices of the closest cell centre, by great-circle distance."""
    distance = _haversine_km(lon_2d, lat_2d, lon, lat)
    return np.unravel_index(int(np.nanargmin(distance)), distance.shape)


def _unit_xyz(lon, lat) -> np.ndarray:
    """Return points on the unit sphere as an ``(..., 3)`` array.

    Chord length between two such points rises monotonically with great-circle
    distance, so a Euclidean nearest-neighbour search on them picks the same cell the
    haversine argmin would -- and it is periodic in longitude for free, so a 0-360 grid
    and a -180-180 query (or the reverse) need no wrapping.
    """
    lo, la = np.deg2rad(lon), np.deg2rad(lat)
    cos_la = np.cos(la)
    return np.stack([cos_la * np.cos(lo), cos_la * np.sin(lo), np.sin(la)], axis=-1)


# Chord distances this close (relative) count as tied; see _nearest_indices_many.
_TIE_RTOL = 1e-9
# Neighbours examined per query when resolving ties. A regular grid has at most four
# cells equidistant from a point (a cell-corner midpoint), so four is enough there.
_TIE_K = 4
# Up to this many query points, a haversine per point beats building the tree: about
# 25 ms a point against ~1 s for a tree over a 1858x962 grid.
_TREE_MIN_POINTS = 32


def _nearest_indices_many(lon_2d, lat_2d, lons, lats) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(iy, ix)`` of the closest cell centre to each of many points.

    The vectorized twin of :func:`_nearest_indices`: one k-d tree over the grid's
    unit-sphere coordinates answers every query at once, where the per-point haversine
    over the whole grid cost ~25 ms a point on a 1858x962 ROMS grid (minutes for a
    boundary-strip path). Cells with a NaN longitude or latitude are left out of the
    tree, as ``np.nanargmin`` leaves them out of the haversine search.

    Ties are broken as ``np.nanargmin`` breaks them -- the lowest flat index wins --
    so a point exactly midway between two cells snaps to the same one either way. The
    tree returns the few nearest candidates and the smallest flat index among those
    within a tight relative tolerance of the best is taken.
    """
    from scipy.spatial import cKDTree

    lon_2d, lat_2d = np.broadcast_arrays(np.asarray(lon_2d), np.asarray(lat_2d))
    lons = np.atleast_1d(np.asarray(lons, dtype="float64"))
    lats = np.atleast_1d(np.asarray(lats, dtype="float64"))
    shape = lon_2d.shape
    if lons.size <= _TREE_MIN_POINTS:
        # A few points (a mooring, a short line) are cheaper one haversine at a time
        # than building a tree over the whole grid.
        snapped = [
            _nearest_indices(lon_2d, lat_2d, lo, la)
            for lo, la in zip(lons, lats, strict=True)
        ]
        return (
            np.array([s[0] for s in snapped], dtype=np.intp),
            np.array([s[1] for s in snapped], dtype=np.intp),
        )

    flat_lon, flat_lat = lon_2d.ravel(), lat_2d.ravel()
    valid = np.flatnonzero(np.isfinite(flat_lon) & np.isfinite(flat_lat))
    if valid.size == 0:
        raise ValueError("every grid cell has a missing longitude or latitude.")
    if not (np.isfinite(lons).all() and np.isfinite(lats).all()):
        raise ValueError("query points must have finite longitude and latitude.")

    tree = cKDTree(_unit_xyz(flat_lon[valid], flat_lat[valid]))
    k = min(_TIE_K, valid.size)
    dist, pos = tree.query(_unit_xyz(lons, lats), k=k)
    if k == 1:
        dist, pos = dist[:, None], pos[:, None]

    flat = valid[pos]  # (n, k) flat indices, nearest first
    tied = dist <= dist[:, :1] * (1.0 + _TIE_RTOL) + 1e-14
    best = np.where(tied, flat, np.iinfo(np.intp).max).min(axis=1)
    iy, ix = np.unravel_index(best, shape)
    return iy, ix


def sample_at(
    obj,
    lon: float,
    lat: float,
    *,
    method: str = NEAREST,
    convention: Literal["0-360", "-180-180"] = "-180-180",
    subject: str = "the test lane",
):
    """Return ``obj`` at one location: the nearest cell, or interpolated to the point.

    Both are supported because which one is right depends on the question.
    ``method="nearest"`` invents nothing and never mixes a masked neighbour into the
    answer, so it is the default; ``method="bilinear"`` (or ``"linear"``) removes the
    grid-offset step that makes a coarse product look biased at a point, at the cost of
    a value no cell actually holds.

    Longitudes are harmonized *and* the target is wrapped to match, since a −144.2
    station against a 0-360 grid is the silent-empty-overlap case this module exists to
    prevent. The offset between the requested position and the grid — ``0`` when
    interpolating — is recorded as ``nearest_distance_km`` in the result's attrs
    alongside ``cell_km``, and warned about when it exceeds one cell.

    Missing data is reported rather than routed around: an all-missing result raises
    instead of quietly relocating to the closest wet cell, which for a station near a
    coast or a mask edge is a different body of water.
    """
    lon_name, lat_name = _lon_name(obj), _lat_name(obj)
    if lon_name is None or lat_name is None:
        raise ValueError(
            f"{subject} has no longitude/latitude coordinate, so it cannot be sampled "
            "at a station. Check the source's coordinate names."
        )
    obj = harmonize_longitude(obj, convention)
    lon = _wrap_lon(lon, convention)

    lon_values, lat_values = np.asarray(obj[lon_name]), np.asarray(obj[lat_name])
    rectilinear = (
        lon_values.ndim == 1
        and lat_values.ndim == 1
        and lon_name in obj.dims
        and lat_name in obj.dims
    )
    cell_km = _cell_km(obj, lon_name, lat_name)

    if method == NEAREST:
        if rectilinear:
            out = obj.sel({lon_name: lon, lat_name: lat}, method="nearest")
        else:
            iy, ix = _nearest_indices(lon_values, lat_values, lon, lat)
            dims = obj[lon_name].dims
            out = obj.isel({str(dims[0]): int(iy), str(dims[1]): int(ix)})
        offset = float(
            _haversine_km(float(out[lon_name]), float(out[lat_name]), lon, lat)
        )
    elif method in _INTERPOLATING:
        if rectilinear:
            out = obj.interp({lon_name: lon, lat_name: lat})
        else:
            out = _interp_curvilinear(obj, lon_name, lat_name, lon, lat)
        offset = 0.0
    else:
        raise ValueError(
            f"{method!r} cannot sample at a point: a conservative regrid area-averages "
            "onto a destination cell, and a station has no area. Use "
            'method="nearest" (the containing cell) or method="bilinear" '
            "(interpolated to the position)."
        )

    if not bool(np.isfinite(out).any()):
        remedy = (
            'Use method="nearest" if a neighbouring cell being masked is what did it.'
            if method in _INTERPOLATING
            else "The station may sit in a masked cell; check the source covers it."
        )
        raise NoValidData(
            f"{subject} has no valid data at ({lon:g}, {lat:g}) — the "
            f"{'interpolated' if method in _INTERPOLATING else 'nearest'} value is "
            f"missing everywhere (offset {offset:.1f} km, cell ~{cell_km:.1f} km). "
            + remedy
        )
    if offset > cell_km > 0:
        warnings.warn(
            f"{subject}'s nearest cell is {offset:.1f} km from ({lon:g}, {lat:g}), "
            f"more than one cell away (~{cell_km:.1f} km) — the station may be outside "
            "the source's coverage, or in a hole in it.",
            stacklevel=_stacklevel.find(),
        )
    out.attrs["nearest_distance_km"] = offset
    out.attrs["cell_km"] = cell_km
    out.attrs["point_method"] = method
    return out


def _interp_curvilinear(obj, lon_name: str, lat_name: str, lon: float, lat: float):
    """Bilinearly interpolate a curvilinear grid to one point, via xesmf.

    The same library the map path regrids with (``locstream_out`` is its point mode), so
    a point sample and a regridded map agree by construction rather than by two
    implementations happening to match. ROMS is why this exists: ``lon_rho``/``lat_rho``
    are 2-D, so xarray's own ``.interp`` has no orthogonal axes to work along.

    No ``skipna`` here, deliberately: a station's contract is to report a masked
    neighbor rather than paper over it (see :func:`sample_at`'s "no valid data" error,
    which names ``method="nearest"`` as the remedy) -- and the rectilinear branch of
    that same contract (xarray's own ``.interp``) has no ``skipna`` to give it, so the
    two backends would disagree about the identical coastline if only this one did.
    """
    src = _as_xesmf(obj)
    target = xr.Dataset({"lon": ("point", [lon]), "lat": ("point", [lat])})
    regridder = _regridder_for(grid_of(src), target, "bilinear", locstream_out=True)
    out = regridder(src, keep_attrs=True).isel(point=0, drop=True)
    return out.assign_coords({"lon": lon, "lat": lat})


def _interp_locstream(obj, lons, lats):
    """Bilinearly interpolate a curvilinear grid to N points, via xesmf.

    :func:`_interp_curvilinear` generalized from one point to a whole path: the
    locstream target's own dim is named :data:`ALONG_DIM` directly, rather than
    xesmf's own ``"point"`` (as the single-point form uses, then discards via
    ``isel(point=0, drop=True)``) -- so the regridded result already carries the
    along-path dimension every caller downstream expects, with no rename step.

    ``obj`` should already carry only variables safe to hand to one xesmf call --
    see :func:`ocean_metrics.transect._bilinear_dataset`, which builds that Dataset
    and is this function's only caller.

    ``skipna=True``: a path point one cell from the coast should not go NaN just
    because one of its four bilinear neighbors is land -- it is renormalized over
    whichever neighbors are wet instead, the way the map path's regrid now is (see
    :func:`align`). ``mask_rho``/``h`` ride through this same call
    (:func:`ocean_metrics.transect._bilinear_dataset`) and carry no NaN, so ``skipna``
    is a no-op for them. Unlike the station path (:func:`_interp_curvilinear`), a
    transect has no "report, don't paper over it" contract to preserve -- it is
    already a field product, meaned across whatever is valid at the binning step.
    """
    src = _as_xesmf(obj)
    lons = np.asarray(lons, dtype="float64")
    lats = np.asarray(lats, dtype="float64")
    target = xr.Dataset({"lon": (ALONG_DIM, lons), "lat": (ALONG_DIM, lats)})
    regridder = _regridder_for(grid_of(src), target, "bilinear", locstream_out=True)
    out = regridder(src, keep_attrs=True, skipna=True)
    return out.assign_coords({"lon": (ALONG_DIM, lons), "lat": (ALONG_DIM, lats)})


def _check_units(test, reference):
    """Return ``test`` in the reference's units, refusing an impossible difference.

    Subtracting umol/kg from mmol/m3 used to yield a difference of 0.0, labelled with
    the reference's units and no warning at all — plausible, and wrong by the density
    factor. Harmonize first, and refuse outright when the two are not the same physical
    quantity, since no conversion can rescue that.

    Shared by both alignment paths: a mooring against a model has exactly the same
    hazard as a climatology against one, and only the *joining* differs.
    """
    from ocean_metrics import units as _units

    same = _units.compatible(test.attrs.get("units"), reference.attrs.get("units"))
    if same is False:
        raise ValueError(
            f"cannot difference {test.attrs.get('units')!r} against "
            f"{reference.attrs.get('units')!r}: not the same physical quantity. "
            "Convert one first, or check the variables really do match."
        )
    if same:
        return _units.to_units(test, reference.attrs.get("units"))
    t_units, r_units = test.attrs.get("units"), reference.attrs.get("units")
    # say which side is the problem: "None" for a lane that never had units reads as if
    # a unit were literally called that, and does not say whom to go and fix
    if r_units is None and t_units is None:
        why = "neither the test nor the reference has a units attribute"
    elif r_units is None:
        why = f"the reference has no units attribute (the test is {t_units!r})"
    elif t_units is None:
        why = f"the test has no units attribute (the reference is {r_units!r})"
    else:
        # both present, so `compatible` was None because a spelling did not parse
        why = " and ".join(
            f"the {role}'s units {u!r} are not recognized"
            for role, u in (("test", t_units), ("reference", r_units))
            if _units.parse(u) is None
        )
    warnings.warn(
        f"cannot verify units: {why}; differencing them unchecked.",
        stacklevel=_stacklevel.find(),
    )
    return test


def _extra_dims(da, keep: tuple[str, ...] = ()) -> set[str]:
    """Dims on ``da`` beyond its horizontal axes and ``keep`` -- the same "extra"
    set :func:`_require_2d` refuses, factored out so :func:`align` can *check*
    what would be refused (to decide whether a climatology dim standing on both
    lanes is safe to add to ``keep``) without duplicating the horizontal-axis
    lookup. Empty when lon/lat cannot be found (nothing to measure against; the
    regridder complains instead).
    """
    lon, lat = _lon_name(da), _lat_name(da)
    if lon is None or lat is None:
        return set()
    spatial = set(da[lon].dims) | set(da[lat].dims) | set(keep)
    return {str(d) for d in da.dims if d not in spatial}


def _require_2d(da, role: str, *, keep: tuple[str, ...] = ()) -> None:
    """Raise a useful error if ``da`` still carries a dimension beyond lat/lon.

    A leftover axis means the selection or aggregation did not collapse it — most
    often ``aggregate={"time": {"groupby": "month", ...}}``, which produces twelve
    fields where a single reference field is expected, or the ``resample`` spelling
    of the same idea. Without this, xesmf fails much later with a shape mismatch
    that says nothing about the cause.

    ``keep`` names the axes a caller has *asked* to survive — the axis a comparison is
    scoring ``over``, which it reduces itself once the pair is aligned. Anything beyond
    those is still refused: a pointwise metric reduces over the axes it was given, and
    there is nothing it could do with a further one.
    """
    extra = sorted(_extra_dims(da, keep))
    if not extra:
        return
    if keep:
        raise ValueError(
            f"the {role} field has {extra} beyond its horizontal axes and the "
            f"{list(keep)} it is being scored over, so a pointwise metric has nothing "
            "to do with it: it reduces over the axis it was given and draws the rest "
            "as a map. Collapse it with aggregate= (e.g. "
            f'{{"{extra[0]}": "mean"}}), narrow it with select=, or score over it too '
            "by naming it in over=."
        )
    raise ValueError(
        f"the {role} field still has {extra} beyond its horizontal axes, so it "
        "is not a single map. Collapse it with aggregate= (e.g. "
        '{"time": "mean"}) or narrow it with select= (e.g. {"time": "2012-01"}); '
        'a groupby such as {"groupby": "month"} or {"groupby": "season"} -- or a '
        'resample such as {"resample": "1MS"} -- deliberately keeps a dimension '
        "and cannot be compared against a single field. To plot those panels as "
        "they are, use a model-only field() rather than a comparison; score "
        'against the axis pointwise with compare(..., over="time"); or, for a '
        "season groupby specifically, fan one comparison per season with "
        "compare(..., times={'groupby': 'season', 'reduce': ...})."
    )


def _require_near_step(stamps, cast, chosen, tolerance=None) -> None:
    """Raise :class:`NoValidData` when the step ``chosen`` is no snapshot of ``cast``.

    ``stamps`` is the lane's time axis, ascending and unique. A cast *inside* the record
    is refused only when the steps either side of it are more than
    :data:`TIME_GAP_FACTOR` of the usual (median) step apart -- the rule interpolation
    uses, from :func:`_time_target_steps` -- since on an irregular axis (monthly output,
    28 to 31 days) a cast mid-interval is far from both neighbours with no gap at all.
    A cast before the first step or after the last is refused when it is further from
    it than :data:`NEAREST_TOLERANCE_FRACTION` of the usual step, the reach a nearest
    match has along ``over="time"``. ``tolerance`` (seconds) replaces both with a plain
    distance.
    """
    cast, chosen = np.datetime64(cast), np.datetime64(chosen)
    step = np.median(np.diff(stamps)) / np.timedelta64(1, "s")
    away = abs((chosen - cast) / np.timedelta64(1, "s"))
    head = (
        f"the model step nearest the cast at {np.datetime64(cast, 's')} is "
        f"{np.datetime64(chosen, 's')}, {_duration(away)} away"
    )
    if tolerance is not None:
        if away > tolerance:
            raise NoValidData(f"{head}, beyond tolerance={_duration(tolerance)}.")
        return
    _, in_span, in_gap = _time_target_steps(stamps, np.atleast_1d(cast), "interp")
    if in_gap[0]:
        raise NoValidData(
            f"{head}, and the cast falls in a gap in the model's record: the steps "
            f"either side of it are more than {TIME_GAP_FACTOR:g}x its usual "
            f"{_duration(step)} apart. A tolerance= overrides this."
        )
    if not in_span[0] and away > NEAREST_TOLERANCE_FRACTION * step:
        side = "after the last" if cast > chosen else "before the first"
        raise NoValidData(
            f"{head}, and the cast falls {side} step of the model's record by more "
            f"than half its usual {_duration(step)}. A tolerance= widens the reach."
        )


def _sample_test_at_instant(test, reference, over, tolerance=None):
    """Sample a time-varying test lane at a single-instant reference's own time.

    A ``profile`` reference is one CTD cast: a depth column at a single instant, its
    time a *scalar* coordinate rather than an axis (see
    :func:`ocean_metrics.tabular._profile_dataset`). Scored down depth (``over="Z"``),
    the model lane it is compared against still carries its whole time axis, and a
    pointwise metric has nothing to reduce it with -- the vertical score keeps depth,
    not time, so :func:`_require_2d` would refuse the leftover axis. The pairing a
    profile comparison actually means is the model snapshot nearest the cast, so that
    is what this selects, collapsing the test's time to that one instant.

    Deliberately narrow -- returns the test unchanged unless every part holds:

    * the reference is a **point/profile** (:func:`point_of`). A gridded reference's
      scalar time is nominal (an annual climatology stamped ``2000-01-01``), not an
      instant to snap a model to, and its own leftover-axis error still stands.
    * the reference's time is a **scalar** (0-D) coordinate, not a time axis it is
      being matched on.
    * the test's own time axis is **not** the one being scored ``over`` -- that is the
      mooring recipe, where :func:`match_axis` already owns the time pairing.

    The chosen snapshot's stamp and its distance from the cast are recorded on the
    result's attrs, the way :func:`sample_at` records its spatial offset. A step that
    is no snapshot of the cast -- it falls in a gap in the record, or past an end of it
    -- is refused as :class:`NoValidData` rather than answered from a step days away
    (see :func:`_require_near_step`; ``tolerance``, in seconds, overrides). A lane with
    one step has no usual step, and nothing is refused.
    """
    if point_of(reference) is None:
        return test
    rtime = find_coord(reference, "time")
    if rtime is None or rtime.ndim != 0:
        return test
    from ocean_metrics.operators import resolve_dim

    tdim = resolve_dim(test, "T")
    if tdim is None or tdim not in test.dims:
        return test
    if over is not None and tdim == over:
        return test  # scored over time -- match_axis owns this pairing
    picked = test.sel({tdim: rtime.values}, method="nearest")
    chosen = picked[tdim].values if tdim in picked.coords else None
    if chosen is not None:
        picked.attrs["test_time"] = str(chosen)
        offset = (np.datetime64(chosen) - np.datetime64(rtime.values)) / np.timedelta64(
            1, "h"
        )
        picked.attrs["time_to_reference_hours"] = float(np.abs(offset))
        stamps = np.unique(np.asarray(test[tdim].values))
        if stamps.dtype.kind == "M" and stamps.size > 1:
            _require_near_step(stamps, rtime.values, chosen, tolerance)
    return picked


# ------------------------------------------------------------------- axis alignment

#: How much finer one lane must be before its steps are *averaged into* the other's bins
#: rather than paired with them one-for-one. Below this the two are the same cadence
#: stamped differently — a ROMS daily average at 12:00 against an L3 daily composite
#: stamped 00:00 — and rebinning would only relabel what pairing already matches.
COARSER_BY = 1.5

#: Fraction of the *moving* lane's step a nearest-match reaches across when the caller
#: names no tolerance -- the lane sampled at the frame's instants, whose steps are the
#: ones shifted. Half its step: every frame instant inside that lane's record has a
#: step this close, and one beyond the record's end (a cruise a week after the run
#: stopped) has none, so it goes unmatched instead of borrowing the last step. The
#: frame's own cadence is no bound: casts weeks apart would let a step move weeks.
NEAREST_TOLERANCE_FRACTION = 0.5

#: A nearest-match shift under this many seconds is stamp noise, not a convention
#: difference, and is not worth a warning (it is still reported in the attrs).
NEAREST_NOISE_SECONDS = 1.0

#: Matched steps below which a pointwise metric is worth warning about: a correlation
#: over five time steps is noise wearing a number's clothes.
MIN_OVERLAP = 10

#: Words a catalog ``period`` uses for an instantaneous product rather than a composite.
_SNAPSHOT_PERIODS = ("snapshot", "instantaneous", "instant", "point")


def _axis_floats(da, axis: str, role: str) -> np.ndarray:
    """Return the axis' coordinate as float64 seconds (times), or its own units.

    Seconds rather than nanoseconds deliberately: ns since 1970 is ~1.3e18, well past
    float64's exactly-representable range, so a round trip through it jitters stamps by
    hundreds of nanoseconds. Microseconds are held exactly as integers and divided once,
    which is good to a fraction of a microsecond in the float and nothing here needs
    finer. Sub-second digits are kept rather than truncated: a stamp decoded a few
    milliseconds *before* its nominal second would otherwise be floored a whole second
    early, turning millisecond noise into a second of it (see :func:`_match_by_mean`).
    """
    if axis not in da.coords:
        raise ValueError(
            f"the {role} lane's {axis!r} is a bare dimension with no coordinate, so "
            "there is nothing to match against: pairing by position would line up step "
            "0 with step 0 for no reason at all. For a ROMS run this is usually a "
            "dataset opened with decode_times=False — give the catalog entry a "
            "reference_date (or time_coord) so the axis carries real dates."
        )
    arr = np.asarray(da[axis].values)
    if arr.dtype.kind == "M":
        return arr.astype("datetime64[us]").astype("int64") / 1e6
    if arr.dtype.kind in "iuf":
        return arr.astype("float64")
    raise ValueError(
        f"the {role} lane's {axis!r} is a {arr.dtype} axis (cftime, most likely: a "
        "model run on a 360-day or noleap calendar). It cannot be matched against real "
        "calendar dates — the overlap would come out empty with nothing to say why. "
        'Convert it first with .convert_calendar("standard").'
    )


def _cadence(values: np.ndarray) -> float | None:
    """Median absolute spacing of an axis, or ``None`` if it cannot be measured.

    The median rather than the mean, for the reason :func:`ocean_metrics.build._spacing`
    gives: composite products are not evenly spaced — MODIS 8-day bins restart every
    1 January, so one bin a year is short — and the mean quietly launders that.
    """
    diffs = np.abs(np.diff(values))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    return float(np.median(diffs)) if diffs.size else None


def axis_edges(values: np.ndarray, *, anchor: str = "center") -> np.ndarray:
    """Bin edges for an axis whose product does not declare its own.

    ``anchor="center"`` treats each value as the middle of its bin, so the edges are the
    midpoints between neighbours with the two ends extrapolated — which is
    :func:`_corners_1d`, the same operation applied to longitude and latitude, and
    deliberately the same code so that "cell edges" has one definition here.

    ``anchor="start"`` treats each value as the *beginning* of its bin instead, which is
    how many composite products stamp themselves: a daily L3 file labelled with midnight
    covers that whole day, not the twelve hours either side of midnight. The distinction
    is not cosmetic — getting it wrong misassigns half of every bin's steps — so
    :func:`infer_bin_anchor` reads it off the stamps rather than assuming one.
    """
    values = np.asarray(values, dtype="float64")
    if values.size < 2:
        raise ValueError(
            "cannot derive bin edges from a single step: there is no spacing to "
            "measure. Name a tolerance= and the steps will be paired instead of binned."
        )
    if anchor == "center":
        return _corners_1d(values)
    step = float(np.median(np.diff(values)))
    if anchor == "start":
        return np.concatenate([values, [values[-1] + step]])
    if anchor == "end":
        return np.concatenate([[values[0] - step], values])
    raise ValueError(f"unknown anchor {anchor!r}; expected 'center', 'start' or 'end'")


def infer_bin_anchor(values) -> str:
    """Whether an axis stamps the *start* of each bin or its *middle*.

    Read off the stamps, which say more than they look like they do. A product labelling
    a bin with its first instant lands on a period boundary — midnight for a daily or
    8-day composite, the first of the month for a monthly one — while a product that
    labels the middle deliberately does not: WOA and OceanSODA stamp the 15th, a ROMS
    daily average noon. So "is every stamp on its period's boundary?" answers it, and
    answers it correctly for both spellings of the same product.

    This matters most where it is least visible. Hourly model output averaged into
    centre-anchored bins around a midnight-stamped daily satellite composite would put
    noon-to-noon in a box labelled with the date — half of every day's data in the wrong
    bin, with nothing in the result to show it. Falls back to ``"center"`` for a numeric
    (non-calendar) axis and for sub-daily bins, where the offset is below anything the
    comparison resolves.
    """
    arr = np.asarray(values)
    if arr.dtype.kind != "M":
        return "center"
    import pandas as pd

    stamps = pd.DatetimeIndex(arr)
    cadence = _cadence(arr.astype("datetime64[s]").astype("float64"))
    if cadence is None:
        return "center"
    days = cadence / 86400.0
    if days >= 27:  # monthly or longer: the boundary is the first of the month
        return "start" if bool(stamps.is_month_start.all()) else "center"
    if days >= 0.9:  # daily or a multi-day composite: the boundary is midnight
        return "start" if bool((stamps.normalize() == stamps).all()) else "center"
    return "center"


def is_composite(da, axis: str, metadata: dict | None = None) -> bool | None:
    """Whether the values on ``axis`` are averages over a period or instants.

    ``None`` means nothing says. Read in order from the CF ``cell_methods`` attribute
    (``"time: mean"`` is a composite, ``"time: point"`` an instant) and then from the
    catalog entry's ``period``, which the MODIS builder writes.
    """
    methods = str(da.attrs.get("cell_methods", ""))
    for token in (f"{axis}:", "time:", "T:"):
        if token in methods:
            tail = methods.split(token, 1)[1].strip().split()[:1]
            word = tail[0].rstrip(",;") if tail else ""
            if word == "point":
                return False
            if word in ("mean", "sum", "average", "maximum", "minimum", "median"):
                return True
    period = (metadata or {}).get("period")
    if period:
        return str(period).lower() not in _SNAPSHOT_PERIODS
    return None


def resolve_match_method(
    test_values: np.ndarray,
    reference_values: np.ndarray,
    *,
    composite: bool | None,
    test_composite: bool | None = None,
    tolerance: float | None = None,
    calendar: bool = True,
) -> tuple[str, str, float | None, str]:
    """Decide how the two axes should be brought onto one another.

    The temporal counterpart of choosing a regrid method, and settled the same way:
    the pair lands on whichever lane is **coarser**, and the finer lane moves. A
    materially finer test is **averaged into** the reference's bins — the analogue of
    ``conservative_normed``, and the reason it is a default rather than something to
    ask for: nobody has to request area-averaging in space either. Against an
    instantaneous reference the test is **sampled** at the nearest step instead, the
    analogue of ``bilinear``. A materially finer *reference* is handled the same way,
    mirrored — averaged into the test's bins, or sampled at the test's instants if the
    test declares itself a series of snapshots — with a warning rather than silence,
    since coarsening the reference does change the thing being scored against and
    that is worth saying out loud even though it is not refused.

    Returns ``(method, reason, tolerance, target)``; ``target`` is ``"test"`` or
    ``"reference"`` and names the lane whose axis is the frame — the temporal twin of
    a regrid's destination grid. The reason is recorded in the aligned result's attrs
    so the choice is on paper rather than in someone's memory.

    The default ``tolerance`` of a ``"nearest"`` match is
    :data:`NEAREST_TOLERANCE_FRACTION` of the step of the lane that moves -- the test
    when the reference is the frame, the reference when the test is -- never of the
    frame's cadence.
    """
    ct, cr = _cadence(test_values), _cadence(reference_values)
    if ct is None or cr is None:
        # one lane is a single step: there is nothing to bin, only something to pair.
        # The test moves onto the reference here, so its step bounds the reach; only a
        # single-step test, which has no step to measure, falls back on the reference's.
        known = ct or cr
        if known is None:
            return "exact", "neither lane has a measurable cadence", None, "reference"
        return (
            "nearest",
            "one lane has a single step, so its counterpart is sampled at it",
            tolerance if tolerance is not None else NEAREST_TOLERANCE_FRACTION * known,
            "reference",
        )
    if cr * COARSER_BY <= ct:
        disclosure = (
            ", and nothing on the test says whether its steps are period averages or "
            "instants, so they are taken to be averages"
            if test_composite is None
            else ""
        )
        hatch = (
            "To coarsen the reference deliberately (or differently), spell it out — "
            'aggregate={"reference": {"time": {"resample": "'
            + _pandas_freq(ct)
            + '", "reduce": "mean"}}, "test": {}} — or swap the roles so the finer '
            "product is the test."
        )
        if test_composite is False:
            warnings.warn(
                f"the reference steps every {_duration(cr, calendar)} and the test "
                f"every {_duration(ct, calendar)}, so the reference is the finer of "
                "the two and is sampled at the test's instants (the test declares "
                "instantaneous steps). That subsets the thing being scored against. "
                f"{hatch}",
                stacklevel=_stacklevel.find(),
            )
            return (
                "nearest",
                f"the test is an instantaneous product every "
                f"{_duration(ct, calendar)}; the reference steps every "
                f"{_duration(cr, calendar)} and is sampled at those instants",
                # the reference is the lane that moves, so its step bounds the shift
                tolerance if tolerance is not None else NEAREST_TOLERANCE_FRACTION * cr,
                "test",
            )
        warnings.warn(
            f"the reference steps every {_duration(cr, calendar)} and the test every "
            f"{_duration(ct, calendar)}, so the reference is the finer of the two and "
            "is averaged into the test's bins — the finer lane lands on the coarser "
            "one's axis, exactly as a regrid does in space. That coarsens the thing "
            f"being scored against{disclosure}. {hatch}",
            stacklevel=_stacklevel.find(),
        )
        return (
            "mean",
            f"the reference steps every {_duration(cr, calendar)} and the test every "
            f"{_duration(ct, calendar)}, so the reference is averaged into the "
            "test's bins",
            tolerance,
            "test",
        )
    if ct * COARSER_BY <= cr:
        if composite is False and test_composite is True:
            # A daily model average stamped at the start of its day, against bottles
            # taken at 10:30: the sample belongs to the day it was taken *in*, which
            # nearest-stamp matching only gets right before noon. Nothing is shifted,
            # so there is nothing to warn about either.
            return (
                "contained",
                f"the reference is an instantaneous product every "
                f"{_duration(cr, calendar)} and the test is a period average every "
                f"{_duration(ct, calendar)}; each reference instant takes the test "
                "bin that contains it",
                tolerance,
                "reference",
            )
        if composite is False:
            return (
                "nearest",
                f"the reference is an instantaneous product every "
                f"{_duration(cr, calendar)}; the test steps every "
                f"{_duration(ct, calendar)} and is sampled at those instants",
                # the test moves: its step, not the casts' weeks, bounds the shift
                tolerance if tolerance is not None else NEAREST_TOLERANCE_FRACTION * ct,
                "reference",
            )
        return (
            "mean",
            f"the test steps every {_duration(ct, calendar)} and the reference every "
            f"{_duration(cr, calendar)}, so the test is averaged into its bins",
            tolerance,
            "reference",
        )
    return (
        "nearest",
        f"both lanes step about every {_duration(cr, calendar)}, so their steps are "
        "paired rather than rebinned",
        # the test moves onto the reference's stamps, so its step bounds the shift
        tolerance if tolerance is not None else NEAREST_TOLERANCE_FRACTION * ct,
        "reference",
    )


def _duration(seconds: float | None, calendar: bool = True) -> str:
    """Spell a step along the axis the way a person would say it.

    ``calendar=False`` for an axis that is not time — a depth in metres — where the
    value is its own unit and calling it seconds would be a plain lie.
    """
    if seconds is None:
        return "unknown"
    if not calendar:
        return f"{seconds:g}"
    days = seconds / 86400.0
    if 27 <= days <= 32:
        return "month"
    if 355 <= days <= 375:
        return "year"
    if days >= 1:
        return f"{days:.3g} day{'s' if round(days, 3) != 1 else ''}"
    hours = seconds / 3600.0
    if hours >= 1:
        return f"{hours:.3g} hour{'s' if round(hours, 3) != 1 else ''}"
    minutes = seconds / 60.0
    if minutes >= 1:
        return f"{minutes:.3g} minute{'s' if round(minutes, 3) != 1 else ''}"
    return f"{seconds:.3g} s"


def _pandas_freq(seconds: float) -> str:
    """Return a pandas resample alias for a cadence, for use in an error message."""
    days = seconds / 86400.0
    if 27 <= days <= 32:
        return "1MS"
    if days >= 1:
        return f"{max(round(days), 1)}D"
    return f"{max(round(seconds / 3600.0), 1)}h"


def _sorted_unique_on(da, axis: str):
    """Return ``da`` with ``axis`` strictly ascending *and* unique.

    Everything downstream of this (:func:`_match_by_nearest`/``_match_by_mean``/
    ``_match_exactly``, and :func:`subset_to_time_targets`'s own identical guard)
    eventually builds a ``pandas.Index`` over this axis and calls
    ``get_indexer``/``reindex`` on it -- both of which require a **sorted and
    unique** index, not merely a sorted one. A real model lane can fail either
    requirement: two source files concatenated without a clean sort leave the
    axis out of order (not just reversed), and an overlapping seam between them
    can also repeat a timestamp -- a plausible ROMS/kerchunk multi-file
    artifact either way. A reversed-but-otherwise-clean axis used to be handled
    here by a plain ``sortby``; a genuinely out-of-order or duplicated one
    passed straight through and reached ``get_indexer`` unsorted/non-unique,
    raising ``ValueError: index must be monotonic...`` or (for duplicates)
    ``InvalidIndexError: Reindexing only valid with uniquely valued Index
    objects``.

    ``np.unique(values, return_index=True)`` does both steps in one pass: its
    return is already sorted, and for a duplicated timestamp its index points
    at that value's *first* occurrence in ``da``'s own original order -- an
    arbitrary but deterministic tie-break, since a genuine duplicate shares the
    same value by construction; which of two files' overlapping copies of a
    boundary snapshot is kept is not something the timestamps alone can decide.
    A no-op (returns ``da`` unchanged) when the axis is already strictly
    increasing and unique, so an ordinary, well-formed lane never rebuilds a
    pandas Index or re-selects for nothing.
    """
    values = np.asarray(da[axis].values)
    if values.size <= 1:
        return da
    import pandas as pd

    idx = pd.Index(values)
    if idx.is_monotonic_increasing and idx.is_unique:
        return da
    _, first = np.unique(values, return_index=True)
    return da.isel({axis: first})


def _match_vertical(test, reference, tdim: str, rdim: str, *, method: str = "nearest"):
    """Bring the test lane onto the reference's own vertical levels.

    The vertical counterpart of the ``{mean, nearest, exact}`` choice
    :func:`match_axis` makes for time -- but narrower: a water column has no
    "composite vs instantaneous" question the way a time axis does (there is no
    such thing as a depth level that is itself an *average* over a range of
    depths), so ``"mean"``/``"exact"`` have no vertical counterpart. What is left
    is the same choice :func:`ocean_metrics.roms.nearest_depth_levels`/``to_depth``
    make for the model's own vertical transform, and it is made the same way here:
    ``method="nearest"`` (the default) snaps each reference level to the test
    lane's closest real level; ``"interp"`` (or ``"linear"``) linearly interpolates
    the test lane onto the reference's own levels instead. A level outside the
    test's own vertical range comes back NaN either way (no extrapolation) --
    ``"nearest"`` enforces this with a tolerance (below) since a plain
    nearest-neighbour lookup would otherwise always find *some* level, however far.
    (The model's own vertical transform is more forgiving at its edges: it fills the
    top and bottom half-cells with the outermost cell's value, see
    :func:`ocean_metrics.roms.to_depth`. This step has only the levels it was handed,
    and no water-column bounds to tell a half-cell from open air.)

    In the ordinary comparison flow this step is close to a no-op: the model lane
    already arrived on the reference's own levels care of
    :func:`ocean_metrics.roms.nearest_depth_levels`/``to_depth`` (:class:`~ocean_metrics.
    comparison.Comparison` fills the model's own target depths from the reference's
    when the caller names none). It matters in full when a caller hands
    :func:`align` two columns whose levels were never reconciled upstream.

    Sign conventions are reconciled before matching -- each lane's axis is read as
    metres, positive down, by its own word (its CF ``positive`` attribute, else the
    sign of its values: ROMS's ``z`` arrives ``positive: up`` and negative, an
    observational axis is usually positive-down; see
    :func:`ocean_metrics.depth_convention.positive_down_values`, which replaces the
    ``abs()`` that used to read a height as a depth) -- and the *reference's*
    convention is what survives: the shared
    axis keeps the reference's own literal values, exactly as :func:`match_axis`
    keeps the reference's own stamps for a time match. Always lands on the
    reference (never the test), unlike time's coarser-wins rule: a station
    reference has one water column and nothing coarser to defer to.

    A lane's vertical dimension does not have to carry a same-named coordinate --
    :func:`ocean_metrics.operators.vertical_coord_on` is the vocab-backed lookup this
    reuses (the same one :mod:`ocean_metrics.field` already relies on): it also finds
    a real 1-D metres coordinate riding under a *different* name (an ADCP's own
    ``depth`` on a bare-index ``DEPTH`` dimension, say), and that coordinate is
    promoted onto the dimension name below before matching. Only a genuine
    native-s-coordinate column -- whose only vertical coordinate is a
    multi-dimensional ``z_rho``, not a 1-D one -- comes back with nothing to
    promote, which is what the "native s-coordinates" refusal below is for.
    """
    from ocean_metrics.operators import vertical_coord_on

    lanes = {"test": test, "reference": reference}
    for role, dim in (("test", tdim), ("reference", rdim)):
        lane = lanes[role]
        coord = vertical_coord_on(lane, dim)
        if coord is None:
            raise ValueError(
                f"the {role} lane's {dim!r} axis has no meters coordinate of its "
                "own -- still in native s-coordinates (no 1-D coordinate for a "
                "bare s_rho index, only a per-column z_rho), which varies by grid "
                "column and so cannot be matched against the reference's fixed "
                "levels before the test is sampled at a point. Use select="
                '{"depth": [...]} (a list of meters) to interpolate the test onto '
                'fixed levels first, rather than select={"depth": "column"} or a '
                "band."
            )
        if coord.name != dim:
            # A real vertical coordinate riding on `dim` under another name --
            # promote it onto the dimension so the reindex/interp below (which
            # reads test[tdim]/reference[rdim]) sees a dimension coordinate.
            lanes[role] = lane.assign_coords(
                {dim: (dim, np.asarray(coord.values), dict(coord.attrs))}
            )
    test, reference = lanes["test"], lanes["reference"]

    ref_vals = np.asarray(reference[rdim].values, dtype="float64")
    test_vals = np.asarray(test[tdim].values, dtype="float64")
    # Metres, positive down, by each axis's own word -- not ``abs()``, which reads a
    # height as a depth.
    ref_pos = depth_convention.positive_down_values(ref_vals, reference[rdim].attrs)
    test_pos = depth_convention.positive_down_values(test_vals, test[tdim].attrs)
    order = np.argsort(test_pos)
    test_sorted = test.isel({tdim: order}).assign_coords({tdim: test_pos[order]})

    if method == "nearest":
        # Half the largest gap between the test lane's own levels -- the same
        # tolerance rule ocean_metrics.comparison._reindex_tolerance uses for the
        # observational side of a literal-depths request: small enough that a
        # reference level genuinely inside the test's range still snaps to its
        # nearest real level, but not so wide that one clearly beyond the test's
        # deepest level gets pulled in as though measured there.
        sorted_pos = np.sort(test_pos)
        tolerance = (
            float(np.max(np.diff(sorted_pos)) / 2.0) if sorted_pos.size > 1 else 1.0
        )
        matched = test_sorted.reindex(
            {tdim: ref_pos}, method="nearest", tolerance=tolerance
        )
        match_reason = (
            "a vertical axis is matched by snapping each reference level to the "
            "test lane's nearest real level, not interpolated or binned the way "
            "time can be"
        )
    elif method in ("interp", "linear"):
        matched = test_sorted.interp({tdim: ref_pos}, method="linear")
        match_reason = (
            "a vertical axis is matched by linear interpolation of the test lane "
            "onto the reference's own levels, not binned or nearest-matched the "
            "way time is"
        )
    else:
        raise ValueError(
            f"unknown depth_method {method!r}; expected 'nearest' (the default) or "
            "'interp' (or 'linear')"
        )

    if tdim != rdim:
        matched = matched.rename({tdim: rdim})
    matched = matched.assign_coords({rdim: (rdim, ref_vals)})

    if not bool(np.isfinite(matched).any()):
        warnings.warn(
            f"matching the test lane onto the reference's {rdim!r} levels "
            f"({np.nanmin(ref_vals):g} to {np.nanmax(ref_vals):g}) leaves nothing "
            f"finite -- the test's own vertical range is "
            f"{np.nanmin(test_vals):g} to {np.nanmax(test_vals):g}. The two "
            "columns may not overlap at all.",
            stacklevel=_stacklevel.find(),
        )

    report = {
        "match_method": method,
        "match_reason": match_reason,
        "match_target": "reference",
        "axis": rdim,
        "n_matched": int(reference.sizes[rdim]),
    }
    return matched, reference, report


def _match_time_and_depth(
    test,
    reference,
    *,
    method: str = "auto",
    depth_method: str = "nearest",
    tolerance: float | None = None,
    min_overlap: int = MIN_OVERLAP,
    metadata: dict | None = None,
    test_metadata: dict | None = None,
    bin_anchor: str = "auto",
):
    """Compose a time match and a vertical match -- :data:`TIME_DEPTH_OVER`'s own step.

    ``match_axis``'s ordinary contract is one axis at a time (see its own docstring);
    a bare ``timeSeriesProfile`` reference needs both kept standing at once, but
    there is no new 2-D interpolation to invent for that -- it is exactly the two
    existing 1-D matchers, run in sequence, the same way a vertical section already
    composes an along-path bin with fixed depths (see
    :func:`ocean_metrics.comparison.Comparison.align`'s transect route and
    :func:`_align_along_path`). Time first: :func:`match_axis` itself, over the
    ordinary ``"time"`` axis, with its usual coarser-wins nearest/mean/auto choice
    (``method``/``tolerance``/``bin_anchor``/``metadata``/``test_metadata``). Then
    depth: :func:`_match_vertical`, on whatever the time match left standing,
    honouring ``depth_method`` (``"nearest"``, the default, or ``"interp"``/
    ``"linear"``) exactly as a single ``over="Z"`` comparison would.

    Both lanes land on ``(time, depth)``, named as the reference names each axis;
    an unsampled ``(visit, level)`` combination the station never visited is simply
    NaN on the reference (and so on the aligned pair), and drops out of a metric
    computed with ``dim=None`` the same way any other NaN cell already does --
    raggedness needs no special-casing here.

    Returns ``(test, reference, report)`` like :func:`match_axis`, with
    ``report["axis"]`` a ``[time_axis, depth_axis]`` pair (not a single name --
    :func:`~ocean_metrics.comparison.Comparison.align` reads that list to build a
    two-element ``keep=`` rather than the ordinary one-element tuple) and both
    inner reports folded in under ``time_``/``depth_`` prefixes, so nothing
    collides with the flat keys a single-axis match would have written.
    """
    from ocean_metrics.operators import resolve_dim

    test, reference, time_report = match_axis(
        test,
        reference,
        over="time",
        method=method,
        tolerance=tolerance,
        min_overlap=min_overlap,
        metadata=metadata,
        test_metadata=test_metadata,
        bin_anchor=bin_anchor,
    )
    tdim, rdim = resolve_dim(test, "Z"), resolve_dim(reference, "Z")
    for role, dim, lane in (("test", tdim, test), ("reference", rdim, reference)):
        if dim is None or dim not in lane.dims:
            raise ValueError(
                f"the {role} lane has no vertical axis to score over, once matched "
                f"on time (its dimensions are {list(lane.dims)}) -- a time_depth "
                "comparison needs both a time and a depth axis on both lanes."
            )
    test, reference, depth_report = _match_vertical(
        test, reference, tdim, rdim, method=depth_method
    )
    report = {
        "axis": [time_report["axis"], depth_report["axis"]],
        **{f"time_{k}": v for k, v in time_report.items()},
        **{f"depth_{k}": v for k, v in depth_report.items()},
    }
    return test, reference, report


def match_axis(
    test,
    reference,
    *,
    over: str,
    method: str = "auto",
    depth_method: str = "nearest",
    tolerance: float | None = None,
    min_overlap: int = MIN_OVERLAP,
    metadata: dict | None = None,
    test_metadata: dict | None = None,
    bin_anchor: str = "auto",
):
    """Bring the two lanes onto one ``over`` axis, and report what it took.

    Direction follows the same rule alignment uses everywhere here: the pair lands on
    whichever lane is **coarser**, named as the reference names it either way. Nothing
    is done to the frame lane except that steps it ends up with no counterpart data for
    are dropped — an all-NaN step contributes nothing to a metric and would make the
    difference field say something untrue about it.

    ``method`` is the time-matching choice (``mean``/``nearest``/``exact``/``auto``);
    ``depth_method`` (``nearest``/``interp``) is its vertical counterpart, read only
    when ``over`` resolves to the vertical axis -- see :func:`_match_vertical`, which
    it is passed straight through to. The two are separate arguments, not one,
    because they answer different questions: `over` is ordinarily never both axes at
    once -- except :data:`TIME_DEPTH_OVER`, the one sentinel that asks for exactly
    that (a bare ``timeSeriesProfile`` reference's own shape), which this composes
    from the two matchers below rather than inventing a 2-D interpolation for (see
    :func:`_match_time_and_depth`); a vertical *section* (depth *and* along-path
    distance) is a different, narrower concern of :func:`ocean_metrics.comparison.
    Comparison.align`'s own transect route, not this function's.

    Returns ``(test, reference, report)`` with both lanes on one axis, named as the
    reference names it; ``report["match_target"]`` says which lane's *stamps* the axis
    actually carries (see :func:`resolve_match_method`). Everything measured for the
    report is measured on the *coordinate*, never by walking the data: the counts are
    index arithmetic and stay free even when the lanes are a year of daily maps.
    """
    from ocean_metrics.operators import _CF_AXES, resolve_dim

    if over == TIME_DEPTH_OVER:
        return _match_time_and_depth(
            test,
            reference,
            method=method,
            depth_method=depth_method,
            tolerance=tolerance,
            min_overlap=min_overlap,
            metadata=metadata,
            test_metadata=test_metadata,
            bin_anchor=bin_anchor,
        )

    tdim, rdim = resolve_dim(test, over), resolve_dim(reference, over)
    for role, dim, lane in (("test", tdim, test), ("reference", rdim, reference)):
        if dim is None or dim not in lane.dims:
            raise ValueError(
                f"the {role} lane has no {over!r} axis to score over (its dimensions "
                f"are {list(lane.dims)}). For a comparison of single maps, leave over= "
                "unset."
            )
        if lane.sizes[dim] == 0:
            # A fanned bin (times=, or a select/aggregate window) can leave a lane
            # with the axis present but nothing on it -- e.g. one station's cast
            # falls outside a given month. That is "no data for this bin", not a
            # misconfiguration, so it is a NoValidData: compare(skip_missing=True)
            # already catches that and skips the bin with a message, the same as
            # any other non-overlapping pair, rather than reaching a downstream
            # reduction (np.nanmin/nanmax on a zero-size array, in particular)
            # that raises an unrelated, uncaught ValueError.
            raise NoValidData(
                f"the {role} lane's {over!r} axis is empty (0 points) after "
                "selection/aggregation -- this fanned bin has no overlapping "
                "data to score."
            )

    if _CF_AXES.get(over) == "vertical":
        # A water column has no "composite vs instantaneous" question the way a
        # time axis does, so there is nothing here to choose the way `method`
        # chooses for time -- see _match_vertical for what happens instead
        # (depth_method= there is nearest/interp, not mean/nearest/exact/auto).
        return _match_vertical(test, reference, tdim, rdim, method=depth_method)

    test, reference = _sorted_unique_on(test, tdim), _sorted_unique_on(reference, rdim)
    tf = _axis_floats(test, tdim, "test")
    rf = _axis_floats(reference, rdim, "reference")
    # captured before matching: a failure to match empties the lanes, and the spans are
    # exactly what the message about it has to say
    spans = (_span(test, tdim), _span(reference, rdim))

    reason = f"method={method!r} as asked"
    target = "reference"
    if method == "auto":
        ref_composite = is_composite(reference, rdim, metadata)
        test_composite = is_composite(test, tdim, test_metadata)
        method, reason, tolerance, target = resolve_match_method(
            tf,
            rf,
            composite=ref_composite,
            test_composite=test_composite,
            tolerance=tolerance,
        )
        if target == "reference" and ref_composite is None and method == "mean":
            warnings.warn(
                "nothing on the reference says whether its steps are period averages "
                "or instantaneous — no CF cell_methods on the variable, no 'period' in "
                "its catalog entry — so it is taken to be a composite and the test is "
                f"averaged into its bins ({reason}). Pass time_method='nearest' if the "
                "reference is really a series of snapshots, or give the catalog entry "
                "a period (or the variable a cell_methods) to settle it for good.",
                stacklevel=_stacklevel.find(),
            )

    report: dict[str, Any] = {
        "match_method": method,
        "match_reason": reason,
        "match_target": target,
    }
    if tolerance is not None:
        report["match_tolerance"] = float(tolerance)

    if method == "mean":
        test, reference, extra = _match_by_mean(
            test, reference, tdim, rdim, tf, rf, bin_anchor, target=target
        )
        report.update(extra)
    elif method == "nearest":
        test, reference, extra = _match_by_nearest(
            test, reference, tdim, rdim, tf, rf, tolerance, target=target
        )
        report.update(extra)
    elif method == "contained":
        test, reference, extra = _match_by_containment(
            test, reference, tdim, rdim, tf, rf, bin_anchor
        )
        report.update(extra)
    elif method == "exact":
        test, reference, extra = _match_exactly(test, reference, tdim, rdim)
        report.update(extra)
    else:
        raise ValueError(
            f"unknown time_method {method!r}; expected 'auto', 'mean', 'nearest', "
            "'contained' or 'exact'"
        )

    matched = int(reference.sizes[rdim])
    # both lanes now name the axis as the reference names it, whichever lane moved
    report["axis"] = rdim
    report["n_matched"] = matched
    if matched == 0:
        raise ValueError(
            f"no overlap along {over!r}: the test spans {spans[0]} and the reference "
            f"{spans[1]}, matched with {method!r}. Check the two really cover the same "
            "period; a tolerance= widens a nearest match, and select= narrows either "
            "side to a period they share."
        )
    if matched < min_overlap:
        warnings.warn(
            f"only {matched} steps matched along {over!r}. A pointwise metric is a "
            "statistic over exactly those steps, so a correlation from this few is "
            "noise. Widen the period with select=, or reduce it to a single map and "
            "use a plain comparison.",
            stacklevel=_stacklevel.find(),
        )
    return test, reference, report


def _span(da, dim: str) -> str:
    """``first to last`` along ``dim``, for an error message."""
    if dim not in da.coords or da.sizes.get(dim, 0) == 0:
        return "an unlabelled axis"
    values = np.asarray(da[dim].values)
    return f"{values[0]} to {values[-1]}"


def _match_by_mean(test, reference, tdim, rdim, tf, rf, bin_anchor, target="reference"):
    """Average the finer lane's steps into the coarser lane's (the frame's) bins.

    ``target`` names the frame — ``"reference"`` for the historical direction (the
    test is binned into the reference's bins), ``"test"`` for the mirror (a finer
    reference is binned into the test's). Either way the *shared* axis keeps the
    reference's dimension name (``rdim``); only which lane's stamps survive differs.
    """
    if target == "reference":
        frame, fdim, fvals, frame_role = reference, rdim, rf, "reference"
        binned, bdim, bvals, binned_role = test, tdim, tf, "test"
    else:
        frame, fdim, fvals, frame_role = test, tdim, tf, "test"
        binned, bdim, bvals, binned_role = reference, rdim, rf, "reference"

    if bin_anchor == "auto":
        bin_anchor = infer_bin_anchor(frame[fdim].values)
    edges = axis_edges(fvals, anchor=bin_anchor)

    # Snap both the stamps and the edges to a decimal lattice before comparing. A stamp
    # that is nominally *on* an edge decides its bin by its last digit, and decoded
    # "days since 1950" floats carry tens of milliseconds of noise: a 30-minute mooring
    # binned at hh:30 would put one half-hour in its own bin, then two, then three,
    # the counts cycling with the noise. The lattice is the power of ten at or below a
    # thousandth of the binned lane's step (and never coarser than a second, where
    # calendar edges live), so on-edge stamps land on the edge exactly and always go
    # the same way, while a stamp a real fraction of a step off moves too little to
    # cross anything.
    cadence = _cadence(bvals)
    if cadence:
        quantum = min(1.0, 10.0 ** np.floor(np.log10(cadence * 1e-3)))
        which = (
            np.searchsorted(
                np.round(edges / quantum), np.round(bvals / quantum), side="right"
            )
            - 1
        )
    else:
        which = np.searchsorted(edges, bvals, side="right") - 1
    inside = (which >= 0) & (which < fvals.size)
    stamps = np.asarray(frame[fdim].values)
    if not inside.any():
        # nothing to group: hand back empty lanes, and match_axis raises with the spans
        empty_binned = binned.isel({bdim: []})
        if bdim != rdim:
            empty_binned = empty_binned.rename({bdim: rdim})
        empty_frame = frame.isel({fdim: []})
        if fdim != rdim:
            empty_frame = empty_frame.rename({fdim: rdim})
        extra = {"bin_anchor": bin_anchor, "steps_outside_bins": int(bvals.size)}
        if target == "reference":
            return empty_binned, empty_frame, extra
        return empty_frame, empty_binned, extra
    label = xr.DataArray(stamps[which[inside]], dims=(bdim,), name="_om_bin")
    attrs = dict(binned.attrs)
    grouped = binned.isel({bdim: inside}).groupby(label).mean(bdim)
    # a reduction drops attrs, and `units` has to survive: align() checks it next
    grouped.attrs = attrs
    grouped = grouped.rename({"_om_bin": rdim})
    filled = np.asarray(grouped[rdim].values)
    frame_out = frame.sel({fdim: filled})
    if fdim != rdim:
        frame_out = frame_out.rename({fdim: rdim})

    counts = np.bincount(which[inside], minlength=fvals.size)
    typical = float(np.median(counts[counts > 0])) if (counts > 0).any() else 0.0
    from ocean_metrics.operators import SHORT_BIN_FRACTION, _short_edge_bins

    # Only the first and last bin can be "a mean over part of a period", judged on how
    # much of the bin's time the data span -- not on sample counts, which wobble for
    # honest reasons (see _short_edge_bins). Data too coarse to cover a bin never warn.
    short = 0
    if (counts > 0).any():
        occupied = np.flatnonzero(counts)
        lo, hi = int(occupied[0]), int(occupied[-1])
        bin_len = float(np.median(np.diff(edges)))
        short = len(
            _short_edge_bins(
                np.sort(bvals[inside]),
                (float(edges[lo]), float(edges[lo + 1])),
                (float(edges[hi]), float(edges[hi + 1])),
                bin_len,
            )
        )
    empty = int((counts == 0).sum())
    if empty:
        warnings.warn(
            f"{empty} of the {frame_role}'s {fvals.size} steps had no {binned_role} "
            "data in their bin and were dropped. An all-NaN step scores nothing and "
            "would make the difference field claim otherwise.",
            stacklevel=_stacklevel.find(),
        )
    if short:
        warnings.warn(
            f"{short} of the {frame_role}'s bins caught fewer than "
            f"{SHORT_BIN_FRACTION:.0%} of the usual {typical:g} {binned_role} steps, "
            "so those steps are averages over part of a period labeled like a whole "
            "one — the first or last bin of the selection. Narrow select= to whole "
            "periods to drop them.",
            stacklevel=_stacklevel.find(),
        )
    extra = {
        "bin_anchor": bin_anchor,
        "steps_outside_bins": int((~inside).sum()),
        "bins_empty": empty,
        "bins_short": short,
        "steps_per_bin": typical,
    }
    if target == "reference":
        return grouped, frame_out, extra
    return frame_out, grouped, extra


def _match_by_containment(test, reference, tdim, rdim, tf, rf, bin_anchor):
    """Pair each reference instant with the test bin (period average) that contains it.

    The test's stamps are read as bin labels — start or middle, as
    :func:`infer_bin_anchor` reads off them, or ``bin_anchor`` if one was given — and
    the test is *not* averaged or shifted: the whole bin's value is taken. This is
    :func:`_match_by_mean`'s bin lookup run the other way round, for a finer-stepping
    instantaneous reference against a coarser period-averaged test. An instant outside
    every bin has no counterpart and is dropped, and said so.
    """
    if bin_anchor == "auto":
        bin_anchor = infer_bin_anchor(test[tdim].values)
    edges = axis_edges(tf, anchor=bin_anchor)
    pos = np.searchsorted(edges, rf, side="right") - 1
    keep = (pos >= 0) & (pos < tf.size)

    frame = reference.isel({rdim: keep})
    mover = test.isel({tdim: pos[keep]})
    attrs = dict(mover.attrs)
    mover = mover.assign_coords({tdim: np.asarray(frame[rdim].values)})
    if tdim != rdim:
        mover = mover.rename({tdim: rdim})
    mover.attrs = attrs

    unmatched = int((~keep).sum())
    if unmatched:
        warnings.warn(
            f"{unmatched} reference steps fell outside every test bin and were "
            "dropped.",
            stacklevel=_stacklevel.find(),
        )
    return (
        mover,
        frame,
        {"bin_anchor": bin_anchor, "steps_unmatched": unmatched},
    )


def _match_by_nearest(
    test, reference, tdim, rdim, tf, rf, tolerance, calendar=True, target="reference"
):
    """Pair each frame step with the nearest step in the lane that moves onto it.

    ``target`` names the frame, as in :func:`_match_by_mean`: ``"reference"`` for the
    historical direction (the test is sampled at the reference's instants), ``"test"``
    for the mirror (a finer reference is sampled at the test's).
    """
    import pandas as pd

    if target == "reference":
        frame_dim, frame_vals = rdim, rf
        mover_dim, mover_vals = tdim, tf
        frame_role, mover_role = "reference", "test"
    else:
        frame_dim, frame_vals = tdim, tf
        mover_dim, mover_vals = rdim, rf
        frame_role, mover_role = "test", "reference"

    index = pd.Index(mover_vals)
    pos = index.get_indexer(
        frame_vals, method="nearest", **({"tolerance": tolerance} if tolerance else {})
    )
    keep = pos >= 0

    frame_da = reference if target == "reference" else test
    mover_da = test if target == "reference" else reference
    frame_da = frame_da.isel({frame_dim: keep})
    mover_da = mover_da.isel({mover_dim: pos[keep]})
    offsets = (
        np.abs(mover_vals[pos[keep]] - frame_vals[keep]) if keep.any() else np.empty(0)
    )

    # the frame's own stamps become the shared axis, whichever lane is the frame
    attrs = dict(mover_da.attrs)
    frame_stamps = np.asarray(frame_da[frame_dim].values)
    mover_da = mover_da.assign_coords({mover_dim: frame_stamps})
    if mover_dim != rdim:
        mover_da = mover_da.rename({mover_dim: rdim})
    mover_da.attrs = attrs
    if frame_dim != rdim:
        frame_da = frame_da.rename({frame_dim: rdim})

    test, reference = (
        (mover_da, frame_da) if target == "reference" else (frame_da, mover_da)
    )

    # a shift of milliseconds is float noise in decoded stamps ("days since 1950"), not
    # two products stamping a period differently; it is still recorded in the report
    if offsets.size and float(offsets.max()) >= NEAREST_NOISE_SECONDS:
        warnings.warn(
            f"paired {int(keep.sum())} steps by nearest match, shifting each by up to "
            f"{_duration(float(offsets.max()), calendar)} (typically "
            f"{_duration(float(np.median(offsets)), calendar)}). The two products "
            "stamp the same period differently; the pairing is in the result's attrs.",
            stacklevel=_stacklevel.find(),
        )
    unmatched = int((~keep).sum())
    if unmatched:
        warnings.warn(
            f"{unmatched} {frame_role} steps had no {mover_role} step within "
            f"{_duration(tolerance, calendar)} and were dropped.",
            stacklevel=_stacklevel.find(),
        )
    return (
        test,
        reference,
        {
            "steps_unmatched": unmatched,
            "offset_max": float(offsets.max()) if offsets.size else 0.0,
            "offset_median": float(np.median(offsets)) if offsets.size else 0.0,
        },
    )


def _match_exactly(test, reference, tdim, rdim):
    """Inner-join the two lanes on identical axis values.

    ``exclude`` is load-bearing: without it xarray also inner-joins the horizontal
    coordinates, and two lanes on different grids — which is the whole reason a regrid
    follows — come back empty. That is the silent-empty-overlap failure this module
    exists to prevent, arriving by a different door.
    """
    if tdim != rdim:
        test = test.rename({tdim: rdim})
    exclude = (set(test.dims) | set(reference.dims)) - {rdim}
    test, reference = xr.align(test, reference, join="inner", exclude=exclude)
    return test, reference, {}


def _coverage(regridder, src, over: str | None, role: str = "test"):
    """Regrid a 0/1 indicator of the source's valid cells: the fraction covered.

    ``src`` is whichever lane the regrid reads from — the finer one — so the mask
    always describes how much valid *source* data landed in each coarser target cell;
    ``role`` names that lane for the warning below.

    Fed a plain 0/1 field rather than 1-and-NaN: this call is deliberately
    ``skipna=False`` (there is nothing to skip), and both ``conservative_normed`` and
    ``bilinear`` weight rows sum to 1 over whatever they map, so the regridded
    indicator *is* the valid-weight fraction — the same quantity :func:`align`'s
    ``skipna=True`` application divides by, computed the same way, so the two stay in
    sync. Feeding NaN instead (`.where(finite)` with no fill) would regrid to NaN in
    every partially-covered cell rather than a fraction, defeating the whole point of
    a coverage threshold.

    With a surviving axis this is one extra regrid *per step*, which is worth avoiding
    when it buys nothing. A model's missing cells are its land mask, which does not
    move, so the mask is checked for invariance along ``over`` — exactly, with
    ``any == all``, not assumed — and collapsed to one step when it holds. The 2-D
    result broadcasts back over every step, which is what a static mask means. A mask
    that genuinely does move — a satellite reference's clouds — pays for the per-step
    version and says so.
    """
    finite = np.isfinite(src)
    if over is not None and over in finite.dims:
        if src.chunks is None and bool((finite.any(over) == finite.all(over)).all()):
            one = finite.isel({over: 0}, drop=True)
            return regridder(
                xr.ones_like(src.isel({over: 0}, drop=True)).where(one, 0.0)
            )
        warnings.warn(
            f"the {role}'s valid cells change along {over!r}, so coverage is computed "
            f"for every one of its {src.sizes[over]} steps rather than once. Expected "
            "of a field with a moving mask; surprising for a model land mask.",
            stacklevel=_stacklevel.find(),
        )
    return regridder(xr.ones_like(src).where(finite, 0.0))


#: How many distinct (method, source grid, target grid) weight sets to keep alive at
#: once. Weight matrices are large, so this is small on purpose -- big enough that a
#: fan over one pair of grids (a monthly `times=` fan against a fixed reference, most
#: obviously) reuses one entry every step rather than evicting itself, too small to
#: let an unrelated run's weights linger once that fan is done.
_REGRIDDER_MEMO_SIZE = 4

#: ``{(method, src_token, tgt_token): regridder}``, most-recently-used last. Keyed on
#: grid *content*, not object identity, since every fanned comparison builds its own
#: fresh (but numerically identical) lane objects -- see :func:`_grid_token`.
_REGRIDDER_MEMO: OrderedDict[tuple, Any] = OrderedDict()


def _grid_token(grid: xr.Dataset) -> tuple:
    """Return a hashable fingerprint of a :func:`grid_of` result: its shape and values.

    Built from the centre coordinates (``lon``/``lat``) only, not the corner arrays
    (``lon_b``/``lat_b``) a conservative method also carries: corners are a pure
    function of the centres (:func:`_corners_1d`/:func:`_corners_2d`), so two grids
    with equal centres always have equal corners too, and hashing the smaller array
    is cheaper for no loss of precision. ``need_bounds`` itself is a pure function of
    ``method``, which the memo key already carries alongside this token.
    """
    lon, lat = np.asarray(grid["lon"]), np.asarray(grid["lat"])
    return (
        lon.shape,
        lat.shape,
        hashlib.sha256(np.ascontiguousarray(lon).tobytes()).hexdigest(),
        hashlib.sha256(np.ascontiguousarray(lat).tobytes()).hexdigest(),
    )


def _weights_path(method: str, locstream_out: bool, src_grid, tgt_grid):
    """Return the on-disk path a regridder's weights for this key would live at.

    Content-hashed, not identity-hashed like the aligned/prepared caches (see
    :data:`ocean_metrics.cache.KINDS`): the key is the two grids' own coordinate values
    (:func:`_grid_token`), the method, whether the target is a locstream (a station or
    transect target regridder is not interchangeable with a gridded one of the same
    shape), and the installed xesmf version, since its weight-file format is not
    guaranteed stable across releases. Two numerically identical grids always hit,
    from any source name; a grid that changed shape or values always misses.
    """
    xe = _require_xesmf()

    from ocean_metrics import cache as _cache

    payload = repr(
        (
            method,
            locstream_out,
            xe.__version__,
            _grid_token(src_grid),
            _grid_token(tgt_grid),
        )
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()[:32]
    return _cache.path("weights") / f"{digest}.nc"


def _build_regridder(src_grid, tgt_grid, method: str, locstream_out: bool):
    """Build (or reuse from disk) an ``xe.Regridder``, the pipeline's slowest step.

    ESMF weight generation -- not the vertical transform, not the I/O -- is what
    actually takes minutes on a fine ROMS grid, and it depends only on the two grids'
    geometry, so it is worth persisting past the process that first paid for it (the
    in-memory :data:`_REGRIDDER_MEMO` only survives one process). When caching is on
    and a weights file already exists for this key, xesmf reads it directly instead of
    calling ESMF (``weights=<path>`` skips :meth:`~xesmf.BaseRegridder._compute_weights`
    entirely); otherwise it is built normally and then written, so the next call --
    another notebook cell, another process, a rerun tomorrow -- hits.

    A corrupt or stale-format weights file is a miss, not an error, mirroring
    :func:`ocean_metrics.cache.load`: warn, delete it, and rebuild from scratch rather
    than letting a bad cache entry break a pipeline that would otherwise have worked.
    """
    xe = _require_xesmf()

    from ocean_metrics import cache as _cache

    kwargs = dict(locstream_out=locstream_out, unmapped_to_nan=True)
    if not _cache.enabled():
        return xe.Regridder(src_grid, tgt_grid, method, **kwargs)

    weights_file = _weights_path(method, locstream_out, src_grid, tgt_grid)
    if weights_file.exists():
        try:
            return xe.Regridder(
                src_grid, tgt_grid, method, weights=weights_file, **kwargs
            )
        except Exception as exc:
            warnings.warn(
                f"ignoring unreadable regridder weights cache entry {weights_file} "
                f"({exc}); rebuilding.",
                stacklevel=_stacklevel.find(),
            )
            weights_file.unlink(missing_ok=True)

    regridder = xe.Regridder(src_grid, tgt_grid, method, **kwargs)
    tmp = weights_file.parent / f".{weights_file.name}.tmp"
    try:
        weights_file.parent.mkdir(parents=True, exist_ok=True)
        regridder.to_netcdf(filename=str(tmp))
        os.replace(tmp, weights_file)
    except Exception as exc:
        warnings.warn(
            f"could not cache regridder weights ({exc}).", stacklevel=_stacklevel.find()
        )
        tmp.unlink(missing_ok=True)
    return regridder


def _regridder_for(
    src_grid: xr.Dataset,
    tgt_grid: xr.Dataset,
    method: str,
    *,
    locstream_out: bool = False,
):
    """Return a weight-built ``xe.Regridder`` for this (grid, grid, method), memoized.

    A :func:`compare` fan over time builds one :class:`Comparison` per bin, each
    reading its own fresh lane objects -- but against one fixed reference (or two
    runs of one model, before :func:`_shared_grid` even gets here) every bin regrids
    the *same two grids*, and the weights xesmf computes for them do not depend on
    the data, only the geometry. Recomputing that per bin would pay the pipeline's
    most expensive step N times for a result that is identical N times over; this
    keys on the grids' own content (:func:`_grid_token`) so fresh-but-equal lane
    objects hit, evicting least-recently-used past :data:`_REGRIDDER_MEMO_SIZE`. A
    process-restart or a cross-process miss still hits the disk layer inside
    :func:`_build_regridder`, which is the one that actually skips ESMF.

    Direction is already resolved by the time this is called (the caller passes
    ``src``/``tgt`` in the order :func:`_regrid_target` decided), so it is part of
    the key only in the sense that swapping the two arguments changes the token
    order -- there is no separate "direction" component to track. ``locstream_out``
    is part of the key for the same reason a station/transect target regridder
    (:func:`_interp_curvilinear`, :func:`_interp_locstream`) shares this cache too --
    it changes what the built regridder actually is even when the grids match.
    """
    key = (method, locstream_out, _grid_token(src_grid), _grid_token(tgt_grid))
    cached = _REGRIDDER_MEMO.get(key)
    if cached is not None:
        _REGRIDDER_MEMO.move_to_end(key)
        return cached
    regridder = _build_regridder(src_grid, tgt_grid, method, locstream_out)
    _REGRIDDER_MEMO[key] = regridder
    if len(_REGRIDDER_MEMO) > _REGRIDDER_MEMO_SIZE:
        _REGRIDDER_MEMO.popitem(last=False)
    return regridder


def clear_regridder_memo() -> None:
    """Drop every memoized regridder, freeing the weights it held.

    Exposed for tests (each gets a clean memo, see ``tests/conftest.py``) and for a
    long-lived process that has moved on to different grids and wants the memory
    back sooner than LRU eviction would give it up.
    """
    _REGRIDDER_MEMO.clear()


def _shared_grid(test, reference) -> bool:
    """Report whether ``test``/``reference`` sit on exactly the same horizontal grid.

    Checked on the coordinate *values* (not names or attrs) after
    :func:`harmonize_longitude` has already reconciled conventions, so two lanes of
    the same model run — a physics run and a biogeochemistry rerun sharing one
    ROMS domain, most obviously — are recognized however each renamed its own
    lon/lat. Exact equality on purpose: a near-equal grid is a genuinely different
    grid, and :func:`_regrid_target`'s hysteresis already covers "close enough to
    not flip-flop" — this is only for "there is nothing to regrid at all".
    """
    tlon, tlat = _lon_name(test), _lat_name(test)
    rlon, rlat = _lon_name(reference), _lat_name(reference)
    if tlon is None or tlat is None or rlon is None or rlat is None:
        return False
    tlon_da, tlat_da = test[tlon], test[tlat]
    rlon_da, rlat_da = reference[rlon], reference[rlat]
    if tlon_da.dims != rlon_da.dims or tlat_da.dims != rlat_da.dims:
        # Same physical grid but different dimension names would still make
        # xarray's own name-based alignment misbehave on `test - reference` below,
        # so it is treated as not shared rather than risking a silent broadcast.
        return False
    return bool(np.array_equal(np.asarray(tlon_da), np.asarray(rlon_da))) and bool(
        np.array_equal(np.asarray(tlat_da), np.asarray(rlat_da))
    )


def _regrid_target(
    test,
    reference,
    target: Literal["auto", "test", "reference"] = "auto",
) -> tuple[str, str]:
    """Decide which lane's grid the pair lands on: the **coarser** of the two.

    The spatial counterpart of :func:`resolve_match_method`, settled by the same
    measurement: cell size read off the coordinates themselves (:func:`_cell_km`,
    which handles regular and curvilinear grids alike), with :data:`COARSER_BY` as
    the same hysteresis, so two grids of essentially one resolution never flip-flop
    between directions. Regridding always moves the finer lane onto the coarser
    because that is what ``conservative_normed`` *means* — area-averaging source
    cells into bigger target cells; aimed the other way it would invent subgrid
    structure the coarse lane never had. A 4 km satellite reference against a
    coarser model is therefore regridded onto the model's grid, while the ordinary
    fine-model-vs-coarse-climatology case keeps the reference as the frame, exactly
    as before. Near-equal grids also keep the reference, the frame nothing has to
    justify.

    Returns ``(target, reason)``; both are recorded in the result's attrs so the
    choice is on paper rather than in someone's memory.
    """
    if target != "auto":
        if target not in ("test", "reference"):
            raise ValueError(
                f"unknown target {target!r}; expected 'auto', 'test' or 'reference'"
            )
        return target, f"target={target!r} as asked"
    test_km = _cell_km(test, _lon_name(test), _lat_name(test))
    reference_km = _cell_km(reference, _lon_name(reference), _lat_name(reference))
    if (
        not np.isfinite(test_km)
        or not np.isfinite(reference_km)
        or test_km <= 0
        or reference_km <= 0
    ):
        return (
            "reference",
            "a lane's cell size could not be measured, so the reference stays the "
            "frame",
        )
    if test_km >= COARSER_BY * reference_km:
        return (
            "test",
            f"the reference's cells (~{reference_km:.3g} km) are materially finer "
            f"than the test's (~{test_km:.3g} km), so the reference is regridded "
            "onto the test's coarser grid",
        )
    return (
        "reference",
        f"the reference's cells (~{reference_km:.3g} km) are not materially finer "
        f"than the test's (~{test_km:.3g} km), so the test is regridded onto the "
        "reference's grid",
    )


def _split_spread(test, reference):
    """Pop each lane's own spread coordinate, if any, before they meet in one Dataset.

    A season (or any groupby/resample) ``spread`` rides as a same-shape
    non-dimension coordinate on the value it describes (see
    :data:`ocean_metrics.operators.SPREAD_COORD`), which works while the two lanes
    are apart — but not once they land together in one ``xr.Dataset``: the test
    and reference's own spreads are two different arrays, and two coordinates
    sharing one name that disagree raise a ``MergeError`` on construction
    (arithmetic between the two, like the ``difference`` variable, is unaffected
    — it silently drops a conflicting coordinate rather than erroring).

    Returns ``(test, reference, attach)`` — the two lanes with the coordinate
    stripped, and a callback that re-attaches whichever spread(s) were found onto
    the finished ``Dataset`` as separate ``test_spread``/``reference_spread`` data
    variables, following the same "extra variable riding beside
    test/reference/difference" precedent ``out["coverage"]`` already sets.
    """
    from ocean_metrics.operators import SPREAD_COORD

    test_spread = test.coords.get(SPREAD_COORD)
    reference_spread = reference.coords.get(SPREAD_COORD)
    if test_spread is not None:
        test = test.drop_vars(SPREAD_COORD)
    if reference_spread is not None:
        reference = reference.drop_vars(SPREAD_COORD)

    def attach(out: xr.Dataset) -> xr.Dataset:
        if test_spread is not None:
            out["test_spread"] = test_spread.drop_vars(
                SPREAD_COORD, errors="ignore"
            ).rename("test_spread")
        if reference_spread is not None:
            out["reference_spread"] = reference_spread.drop_vars(
                SPREAD_COORD, errors="ignore"
            ).rename("reference_spread")
        return out

    return test, reference, attach


def _mask_test_to_reference(test, reference, *, mask_to_reference: bool = True):
    """Restrict the model (test) lane to the reference's finite cells.

    The axis matchers land the test lane on the full outer product of the
    matched axes -- every ``(visit, level)`` for a station's time+depth match,
    most visibly -- while the reference is ragged: NaN wherever an observation
    was never taken. A metric already drops those extra cells as NaN (a
    ``dim=None`` reduction ignores them the same as any other missing value),
    but a scatter renderer draws one marker per finite cell *per lane*, so the
    model panel would otherwise show many more markers than the data ever
    could -- markers with no observation to compare against. Masking test to
    where reference is finite makes test/reference/difference share one
    finite mask, so every panel of every renderer draws the same points.

    ``mask_to_reference=False`` skips this -- the escape hatch
    :func:`~ocean_metrics.comparison.Comparison.align` reaches for exactly when
    ``literal_depths`` is set: there the reference is *deliberately* NaN past
    its own observed range (see ``ocean_metrics.comparison``'s
    ``literal_depths=`` paragraph and ``_reindex_onto_literal_depths``) so a
    caller who explicitly named a depth past the data can see the model's own
    value there -- masking that back out would defeat the feature. Only that
    intentional case should ever pass ``False``; the ordinary ragged-station
    case above is what the default is for.

    ``.where`` drops attrs, so they are copied back for callers that read
    ``test.attrs`` afterward.
    """
    if not mask_to_reference:
        return test
    masked = test.where(reference.notnull())
    masked.attrs = dict(test.attrs)
    return masked


def _drop_spread_before_regrid(lane, role: str):
    """Drop a spread coordinate from a lane about to be horizontally regridded.

    xesmf's regridder works on plain lon/lat grids and is not expected to carry a
    non-dimension coordinate like ``spread`` through the remap, so it is dropped
    here, with a warning, rather than left to whatever xesmf happens to do with
    it (silently discard it, most likely, but not a contract to depend on).
    """
    from ocean_metrics.operators import SPREAD_COORD

    if SPREAD_COORD not in lane.coords:
        return lane
    warnings.warn(
        f"a spread computed on the {role} lane is not carried through a "
        "horizontal regrid -- the aligned result will not have a "
        f"{role}_spread variable. This only affects a mean+spread envelope "
        "plotted from a regridded map; a station/profile comparison (no "
        "regrid) is unaffected.",
        stacklevel=_stacklevel.find(),
    )
    return lane.drop_vars(SPREAD_COORD)


def align(
    test,
    reference,
    *,
    method: str = "bilinear",
    convention: Literal["auto", "0-360", "-180-180"] = "auto",
    target: Literal["auto", "test", "reference"] = "auto",
    pad: float = DEFAULT_PAD,
    min_coverage: float = 0.5,
    test_name: str = "test",
    reference_name: str = "reference",
    over: str | None = None,
    time_method: str = "auto",
    depth_method: str = "nearest",
    tolerance: float | None = None,
    min_overlap: int = MIN_OVERLAP,
    metadata: dict | None = None,
    test_metadata: dict | None = None,
    bin_anchor: str = "auto",
    mask_to_reference: bool = True,
) -> xr.Dataset:
    """Regrid the pair onto one grid — the coarser one — plus their difference.

    Both inputs should be 2-D (lat/lon) DataArrays — select time/depth beforehand.
    Returns a Dataset with ``test``, ``reference`` and ``difference`` (test −
    reference, whichever lane moved) on the **coarser** lane's grid: the reference's
    when the grids are comparable or the reference is coarser (the historical
    behavior), the test's when the reference is materially finer — a 4 km satellite
    product against a coarse model (see :func:`_regrid_target`; the choice and its
    reason are recorded as ``regrid_target``/``regrid_reason`` in the result's
    attrs). ``target="test"`` or ``"reference"`` forces a direction instead, the way
    ``convention=`` forces a longitude convention. When the two lanes already sit on
    exactly the same grid — two runs of the same model, most commonly — nothing is
    regridded at all: no weights are built, ``regrid_target`` reads ``"none"``, and
    the difference is taken directly (see :func:`_shared_grid`).

    ``over`` names one axis that is *allowed to survive* — the axis a caller is going to
    score the pair over, cell by cell (see
    :func:`ocean_metrics.metrics.evaluate`). The two lanes are then matched along it first
    (:func:`match_axis`) and regridded after, which is both the correct order and much
    the cheaper one: averaging hourly output into daily bins before the regrid turns
    8760 regridded fields into 365. The match itself lands on whichever lane is
    coarser — the reference's cadence when it is comparable or coarser (the historical
    behavior), the test's when the reference is materially finer, with a warning (see
    :func:`resolve_match_method`). ``time_method``/``tolerance``/``bin_anchor``/
    ``metadata``/``test_metadata`` are its arguments; what it decided, including which
    lane's stamps survived (``match_target``), is recorded in the result's attrs.
    ``depth_method`` is ``match_axis``'s vertical counterpart to ``time_method``,
    read only when ``over`` resolves to the vertical axis (see
    :func:`_match_vertical`): ``"nearest"`` (the default) snaps to the test lane's
    closest real level, ``"interp"``/``"linear"`` linearly interpolates onto the
    reference's levels instead.

    A **station reference** — one position rather than a grid, as a mooring is — has no
    cells to regrid onto, so the test lane is *sampled* at its position instead
    (:func:`_align_at_point`, via :func:`sample_at`). Everything before that point is
    the same for both: the axis matching, the dimensionality check, the units. The
    result has the same three variables on the matched axis, 1-D not 2-D.

    ``method="conservative_normed"`` (or ``"conservative"``) **area-averages** the test
    onto the reference cells, which is the right operator when the test is much finer
    than the reference (a km-scale model against a 1-degree climatology): bilinear would
    *sample* the fine field and discard subgrid structure. Cell corners are derived by
    :func:`grid_of` when absent. Against a station it names how the lane travels to the
    position instead — nearest cell or interpolated.

    A NaN source cell — land under a model's mask, a column ``to_depth`` left below
    the seafloor — is excluded at application time (xesmf's ``skipna``) rather than
    poisoning every destination cell its stencil touches: each destination cell is
    renormalized over its own valid fraction, so a coarse coastal cell with, say, 70%
    ocean support gets the mean of that 70%, not NaN. Plain ``"conservative"`` is
    exempt from this — a NaN source cell still poisons every destination cell its
    stencil touches, same as always, since dividing by the *whole* destination cell
    area (rather than renormalizing) is its whole point. That division does mean a
    destination cell extending past the *edge of the source's geometric domain* (no
    NaN involved — the source grid simply does not reach that far) legitimately reads
    a proportionally reduced value under either method; only a NaN *value inside* the
    domain behaves differently between the two. ``min_coverage`` then drops
    destination cells whose valid fraction — reported as the result's ``coverage``
    variable — falls below the given threshold, whichever of the two reasons above
    it came from.

    ``convention="auto"`` (the default) expresses both lanes in whichever longitude
    convention keeps the *test* contiguous (:func:`natural_convention`): ±180 for
    most domains, 0-360 for one that straddles the antimeridian, as a Pacific model
    does. The resolved choice is recorded as ``lon_convention`` in the result's
    attrs; pass ``"0-360"`` or ``"-180-180"`` to force one instead.

    ``mask_to_reference`` (default ``True``) restricts the test lane to the
    reference's own finite cells before ``difference`` is computed — see
    :func:`_mask_test_to_reference`. Matching axes (time, depth) can still leave
    the test lane denser than a ragged reference (a station visited fewer
    times than it has depth levels, most visibly), which used to mean a plot's
    model panel showed more points than the data ever could. Pass ``False``
    only for the one case that wants the opposite — a caller who deliberately
    named a depth past the reference's own observed range and wants to see the
    model there anyway (:class:`~ocean_metrics.comparison.Comparison`'s own
    ``literal_depths=``).
    """
    # Matched *before* the regrid: the binning is what decides how many fields there are
    # to regrid, so doing it after would pay for every step of the finer lane and then
    # throw most of them away.
    report: dict[str, Any] = {}

    # A vertical section has no cells to regrid onto either -- both lanes are already
    # reduced to columns along one shared path (see Comparison's transect route, which
    # prepares the reference at the test lane's own snapped points) -- so this is
    # detected early, the same way a station reference is, and for the same reason: a
    # mismatch or an incompatible over= has to be refused before match_axis/_require_2d
    # apply rules that assume a real grid.
    section_test, section_reference = path_of(test), path_of(reference)
    if (section_test is None) != (section_reference is None):
        raise ValueError(
            "one lane is a vertical section (a select={'transect': ...} result) "
            "and the other is not -- both must sample the same transect path. "
            "This is Comparison's own job to arrange (it prepares the reference "
            "at the test lane's own snapped points); a direct align() call needs "
            "to pass two section lanes or two ordinary ones, not a mix."
        )
    is_section = section_test is not None
    if is_section and over is not None:
        raise ValueError(
            "over= scores a pair cell by cell along one further axis, but a "
            "vertical section already stands on two axes (depth and along-path "
            "distance) -- scoring a third axis per section cell is a follow-up, "
            "not yet built. Drop over= for a section comparison."
        )

    # Read before match_axis below resolves `over` to the literal dim name it
    # actually matched on (e.g. "z" or "depth") -- _CF_AXES only recognizes the
    # "Z"/"vertical" spellings, the same check :meth:`ocean_metrics.comparison.
    # Comparison._is_profile_reference`-style code already gates on, deliberately
    # excluding the generic "z"/"depth" literal-axis spellings (see is_profile's
    # own docstring).
    from ocean_metrics.operators import _CF_AXES

    is_vertical_over = _CF_AXES.get(over) == "vertical"
    # TIME_DEPTH_OVER keeps *two* axes standing (see match_axis's own composed
    # branch), so its post-match `over`/`keep` are a pair of dim names rather than
    # the single one every other over= resolves to -- read once, before match_axis
    # rewrites `over` to whatever it actually matched on, the same way
    # is_vertical_over is.
    is_time_depth_over = over == TIME_DEPTH_OVER

    if over is not None:
        test, reference, report = match_axis(
            test,
            reference,
            over=over,
            method=time_method,
            depth_method=depth_method,
            tolerance=tolerance,
            min_overlap=min_overlap,
            metadata=metadata,
            test_metadata=test_metadata,
            bin_anchor=bin_anchor,
        )
        over = (
            list(report.pop("axis"))
            if is_time_depth_over
            else str(report.pop("axis", over))
        )

    keep = () if over is None else (tuple(over) if is_time_depth_over else (over,))
    if is_vertical_over and not is_section:
        # A climatology (aggregate={"time": {"groupby"/"resample": ...}}) folds
        # the raw time axis into bins on *both* lanes alike -- a "month"/"season"
        # dim (groupby) or a still-"time"-named one (resample) standing on both
        # test and reference, exactly the shape a profile comparison scored down
        # depth (over="Z") is meant to draw one row per bin from (see
        # ocean_metrics.plot.profile's month/season/period fan). That is not the
        # leftover, un-reduced axis _require_2d otherwise refuses: it is
        # legitimate only when the *same* dim, marked as a genuine fold -- either
        # spelling, groupby's renamed dim or resample's kept "time"
        # (operators.is_time_fold_coord) -- survives *both* lanes identically.
        # One lane alone carrying it (an ordinary field a caller forgot to
        # reduce, or a resample only one side happened to apply) is still
        # refused below, unchanged.
        from ocean_metrics.operators import is_time_fold_coord

        test_extra = _extra_dims(test, keep)
        ref_extra = _extra_dims(reference, keep)
        if test_extra and test_extra == ref_extra and len(test_extra) == 1:
            (dim,) = test_extra
            t_coord, r_coord = test.coords.get(dim), reference.coords.get(dim)
            if is_time_fold_coord(t_coord) and is_time_fold_coord(r_coord):
                keep = (*keep, dim)
    if not is_section:
        # A profile reference is one cast at one instant, so a time-varying test lane
        # is sampled at that instant before the dimensionality check -- otherwise its
        # leftover time axis (which the vertical score keeps depth, not time, so
        # nothing has reduced) is refused below. A no-op for every other shape (see
        # _sample_test_at_instant).
        test = _sample_test_at_instant(test, reference, over, tolerance=tolerance)
        # A section's own shape (vertical + along-path) is validated with its own,
        # more specific messages inside _align_along_path instead -- _require_2d's
        # "beyond its horizontal axes" reading does not apply to it.
        _require_2d(test, "test", keep=keep)
        _require_2d(reference, "reference", keep=keep)

    test = _check_units(test, reference)

    # "auto" follows the *test* lane: a domain straddling the antimeridian forced
    # into ±180 has a bounding box the width of the globe, so the reference below
    # never gets cropped — and its derived cell corners fold, so a conservative
    # regrid paints the test across oceans it never covered (see
    # :func:`natural_convention`). The reference follows the test so both lanes,
    # the bbox and the crop all speak one convention. A test with no preference of
    # its own (a global climatology tested against a Pacific model, the roles
    # swapped) defers to the reference instead -- otherwise the pair lands in ±180
    # on the test's global grid and the map is drawn centred on 0, the Pacific torn
    # across both edges. Safe for a section lane too: harmonize_longitude only
    # re-sorts a longitude that is itself a *dimension* coordinate, and a section's
    # lon rides on `along`, not on its own dimension -- the path's order survives
    # untouched.
    if convention == "auto":
        convention = (
            _convention_preference(test)
            or _convention_preference(reference)
            or "-180-180"
        )
    test = harmonize_longitude(test, convention)
    reference = harmonize_longitude(reference, convention)

    if is_section:
        return _align_along_path(
            test,
            reference,
            convention=convention,
            test_name=test_name,
            reference_name=reference_name,
            mask_to_reference=mask_to_reference,
        )

    # A point reference has no grid to regrid onto: the test lane is *sampled* at the
    # station instead (see _align_at_point). Everything up to here -- the axis matching,
    # the dimensionality check, the units -- is the same question either way, which is
    # why the branch sits here rather than in a second align function.
    station = point_of(reference)
    if station is not None:
        return _align_at_point(
            test,
            reference,
            station,
            method=method,
            convention=convention,
            test_name=test_name,
            reference_name=reference_name,
            over=over,
            report=report,
            mask_to_reference=mask_to_reference,
        )

    # regrid over the overlap, not the reference's full (often global) grid — the
    # reference is usually the possibly-global lane whichever direction the regrid
    # runs. Usually, not always: a global test against a regional reference (WOA
    # tested against a Pacific model) is cropped back to the reference's extent
    # too, the same overlap seen from the other side, so the pair does not come
    # back on a globe of NaN around the one region actually compared. A no-op in
    # the usual direction, where the reference was just cropped to the test.
    reference = subset_to_bbox(reference, bbox_of(test), pad=pad)
    test = subset_to_bbox(test, bbox_of(reference), pad=pad)

    if _shared_grid(test, reference):
        # Two lanes already on one grid -- two runs of the same model, most
        # commonly -- so there is nothing to regrid: building weights to map a
        # field onto the grid it is already on would only interpolate it onto
        # itself, at the cost of the whole regridder machinery. Difference the
        # two fields directly instead -- still renamed to lon/lat like a regridded
        # result, since every downstream reader (the renderers, most visibly)
        # expects those canonical names on the aligned output.
        test_out, reference_out = _as_xesmf(test), _as_xesmf(reference)
        coverage = None
        target, target_reason = (
            "none",
            "the two lanes share one grid (identical lon/lat coordinates), so "
            "nothing was regridded",
        )
    else:
        # the pair lands on the coarser grid, so the finer lane is always the
        # source the regrid area-averages down — see _regrid_target
        target, target_reason = _regrid_target(test, reference, target)
        if target == "test":
            src, tgt = _as_xesmf(reference), _as_xesmf(test)
            src_role, tgt_role = "reference", "test"
        else:
            src, tgt = _as_xesmf(test), _as_xesmf(reference)
            src_role, tgt_role = "test", "reference"
        src = _drop_spread_before_regrid(src, src_role)
        need_bounds = method.startswith("conservative")
        # memoized on the two grids' own content -- see _regridder_for -- so a fan
        # of comparisons against one fixed reference (compare()'s times= fan, most
        # concretely) builds these weights once rather than once per fanned step
        regridder = _regridder_for(
            grid_of(src, need_bounds), grid_of(tgt, need_bounds), method
        )
        # skipna=True renormalizes each destination cell over its own valid source
        # fraction instead of letting one NaN source cell (land, a below-seafloor
        # to_depth column) poison the whole cell -- see the docstring above. Plain
        # "conservative" is exempt: it divides by the full destination area by
        # design, and skipna's renormalization would silently turn it into
        # conservative_normed even where nothing is missing.
        regridded = regridder(src, keep_attrs=True, skipna=method != "conservative")

        # Coverage = the same regrid applied to a field of ones over the valid
        # source cells: however the direction resolved, it is the finer lane's
        # coverage of the coarser target cells.
        coverage = None
        if min_coverage:
            coverage = _coverage(regridder, src, over, role=src_role)
            regridded = regridded.where(coverage >= min_coverage)

        # the lanes keep their identities whichever one moved: difference stays
        # test − reference, never target − source
        test_out, reference_out = (
            (tgt, regridded) if target == "test" else (regridded, tgt)
        )
    test_out, reference_out, _attach_spread = _split_spread(test_out, reference_out)
    test_out = _mask_test_to_reference(
        test_out, reference_out, mask_to_reference=mask_to_reference
    )
    out = xr.Dataset(
        {
            test_name: test_out,
            reference_name: reference_out,
            "difference": test_out - reference_out,
        }
    )
    out = _attach_spread(out)
    out["difference"].attrs = {
        "long_name": f"{test_name} − {reference_name}",
        "units": reference_out.attrs.get("units", ""),
    }
    if coverage is not None:
        out["coverage"] = coverage
        out["coverage"].attrs = {
            "long_name": (
                f"fraction of the {tgt_role} cell covered by valid {src_role} data"
            )
        }
    out.attrs["regrid_method"] = method
    out.attrs["regrid_target"] = target
    out.attrs["regrid_reason"] = target_reason
    out.attrs["lon_convention"] = convention
    out.attrs["min_coverage"] = min_coverage
    if over is not None:
        # what the matching decided, and what it cost, recorded beside how the regrid
        # was done -- both are choices a reader of the numbers is entitled to see
        out.attrs["scored_over"] = over
        out.attrs["coverage_time_invariant"] = over not in getattr(coverage, "dims", ())
        out.attrs.update(report)
    return out


def _align_at_point(
    test,
    reference,
    station: tuple[float, float],
    *,
    method: str,
    convention: str,
    test_name: str,
    reference_name: str,
    over: str | list[str] | None,
    report: dict[str, Any],
    mask_to_reference: bool = True,
) -> xr.Dataset:
    """Pair a gridded test lane with a station reference, on the already-matched axis.

    The point counterpart of the regrid in :func:`align`, and the only step that
    differs: a station has no cells to remap onto, so the test lane is **sampled** at it
    (:func:`sample_at`, ``method="nearest"`` or ``"bilinear"``). Everything else a
    comparison needs has already happened in :func:`align` — the axis matching, the
    dimensionality check, the units — which is why this is a branch there rather than a
    second alignment function with its own copy of them.

    ``method`` is read the same way it is for a grid: it says how the test lane travels
    to the reference. The package default (``"conservative_normed"``) becomes
    ``"nearest"``, since area-averaging onto a station's zero area is not a thing; an
    explicitly conservative method says so rather than being quietly reinterpreted.
    ``"nearest"`` is the recommended choice at a station generally, not only in place
    of ``"conservative_normed"``: an explicit ``"bilinear"``/``"linear"`` warns, below.
    """
    if method.startswith("conservative"):
        # Not a warning when it is the package default -- Comparison passes it on every
        # call without the caller having chosen it, so warning would be noise on the
        # common path. sample_at raises for a conservative method asked for explicitly.
        method = NEAREST
    elif method in _INTERPOLATING:
        # An explicit choice, not the translated default above -- worth a warning: one
        # extra xesmf regridder build for a single point buys little over the nearest
        # cell (a station sits within a cell width of its "true" position however it
        # is sampled) and can go NaN near the coast if a neighboring cell is masked,
        # where "nearest" would not.
        warnings.warn(
            f"method={method!r} interpolates the test lane to the station -- one "
            "xesmf regridder built for a single point, which costs real time for "
            "little value over the containing cell, and can return NaN if a "
            'neighboring cell is masked (land). method="nearest" is recommended at '
            "a station.",
            stacklevel=_stacklevel.find(),
        )
    if point_of(test) is None:
        test = sample_at(
            test,
            *station,
            method=method,
            convention=convention,
            subject="the test lane",
        )
    else:
        # Two point lanes -- a hand-narrowed test, or two moorings. Nothing to sample,
        # but the positions are worth comparing: a select= that picked the wrong cell
        # would otherwise be invisible.
        offset = float(_haversine_km(*point_of(test), *station))
        test.attrs.setdefault("nearest_distance_km", offset)
        if offset > 1.0:
            warnings.warn(
                f"the two lanes are {offset:.1f} km apart: the test lane sits at "
                f"{point_of(test)} and the reference at {station}. They are being "
                "compared as if co-located.",
                stacklevel=_stacklevel.find(),
            )
    _warn_if_depths_differ(test, reference)

    # The two lanes carry different positions -- the station's, and the cell the test
    # came from. Merging them under one name is a MergeError, and dropping the test's
    # loses the offset the metrics report, so the test's are renamed. The station keeps
    # the plain names, the comparison being at the station.
    test = _rename_position(test, test_name)
    test, reference, _attach_spread = _split_spread(test, reference)
    test = _mask_test_to_reference(test, reference, mask_to_reference=mask_to_reference)
    out = xr.Dataset(
        {
            test_name: test,
            reference_name: reference,
            "difference": test - reference,
        }
    )
    out = _attach_spread(out)
    out["difference"].attrs = {
        "long_name": f"{test_name} − {reference_name}",
        "units": reference.attrs.get("units", ""),
    }
    out.attrs["station_lon"], out.attrs["station_lat"] = station
    out.attrs["point_method"] = test.attrs.get("point_method", method)
    out.attrs["lon_convention"] = convention
    for key in (
        "nearest_distance_km",
        "cell_km",
        "test_time",
        "time_to_reference_hours",
    ):
        if key in test.attrs:
            out.attrs[key] = test.attrs[key]
    if over is not None:
        out.attrs["scored_over"] = over
        out.attrs.update(report)
    return out


def _along_spacing_km(da) -> float:
    """Return the median along-path column spacing (km), or NaN if unmeasurable."""
    values = np.asarray(da[ALONG_DIM], dtype="float64")
    if values.size < 2:
        return float("nan")
    return float(np.median(np.diff(values)))


def _section_target(test, reference) -> tuple[str, str]:
    """Decide which lane's along-path columns the pair lands on: the coarser one.

    The along-path counterpart of :func:`_regrid_target`, with the same measurement
    and the same hysteresis (:data:`COARSER_BY`): whichever lane's columns are
    spaced farther apart becomes the frame, since averaging the finer lane's
    columns into the coarser one's is what a coarser resolution *means* — aimed
    the other way it would invent along-path structure the coarse lane never had.
    Ties (comparable resolutions — the ordinary model-vs-model case) keep the
    reference, the same default direction :func:`_regrid_target` uses for the same
    reason: it is the frame nothing has to justify.
    """
    test_km, reference_km = _along_spacing_km(test), _along_spacing_km(reference)
    if (
        not np.isfinite(test_km)
        or not np.isfinite(reference_km)
        or test_km <= 0
        or reference_km <= 0
    ):
        return (
            "reference",
            "a lane's column spacing could not be measured, so the reference "
            "stays the frame",
        )
    if test_km >= COARSER_BY * reference_km:
        return (
            "test",
            f"the reference's columns (~{reference_km:.3g} km apart) are "
            f"materially finer than the test's (~{test_km:.3g} km), so the "
            "reference is binned onto the test's coarser columns",
        )
    return (
        "reference",
        f"the reference's columns (~{reference_km:.3g} km apart) are not "
        f"materially finer than the test's (~{test_km:.3g} km), so the test is "
        "binned onto the reference's columns",
    )


def _bin_into_frame(frame, moving, *, frame_lon: str, frame_lat: str):
    """Return ``(frame_trimmed, moving_binned, offsets_km)``.

    ``moving``'s along-path columns are grouped onto whichever of ``frame``'s
    columns they are great-circle-nearest to (:func:`_haversine_km`, periodic in
    longitude, so a path crossing the antimeridian needs no special-casing here),
    then mean-reduced per group (``skipna=True`` — one masked column should not
    blank out a whole bin). A ``frame`` column no ``moving`` column lands near
    simply has no group and is dropped from ``frame_trimmed`` along with it —
    the section shrinks to the columns both lanes actually speak to, rather than
    padding the gap with fabricated data.

    ``offsets_km`` is each ``moving`` column's distance to the ``frame`` column it
    was grouped into, for the caller's own coverage check: a large offset means
    ``moving``'s path wandered away from anything ``frame`` covers, not that
    resolutions merely differ.
    """
    moving_lon_name, moving_lat_name = _lon_name(moving), _lat_name(moving)
    frame_lon_vals = np.asarray(frame[frame_lon], dtype="float64")
    frame_lat_vals = np.asarray(frame[frame_lat], dtype="float64")
    moving_lon_vals = np.asarray(moving[moving_lon_name], dtype="float64")
    moving_lat_vals = np.asarray(moving[moving_lat_name], dtype="float64")

    j = np.array(
        [
            int(np.argmin(_haversine_km(frame_lon_vals, frame_lat_vals, lo, la)))
            for lo, la in zip(moving_lon_vals, moving_lat_vals, strict=True)
        ]
    )
    offsets_km = _haversine_km(
        frame_lon_vals[j], frame_lat_vals[j], moving_lon_vals, moving_lat_vals
    )

    label = xr.DataArray(j, dims=ALONG_DIM, name="_om_section_bin")
    # Coordinates riding on the along dim (this lane's own lon/lat) do not survive
    # a groupby reduction -- xarray drops them rather than guess how to combine
    # them, and averaging lon/lat directly would be dubious near the antimeridian
    # anyway. The frame's own positions are reattached below instead, which is
    # the right answer regardless: once several `moving` columns are averaged
    # into one, they no longer have a single position of their own -- they are
    # now data attached to the frame's column.
    attrs = dict(moving.attrs)
    binned = moving.groupby(label).mean(ALONG_DIM, skipna=True)
    binned.attrs = attrs
    binned = binned.rename({"_om_section_bin": ALONG_DIM})

    kept = np.asarray(binned[ALONG_DIM].values)
    frame_trimmed = frame.isel({ALONG_DIM: kept})
    new_coords = {
        ALONG_DIM: frame_trimmed[ALONG_DIM].values,
        frame_lon: (ALONG_DIM, np.asarray(frame_trimmed[frame_lon].values)),
        frame_lat: (ALONG_DIM, np.asarray(frame_trimmed[frame_lat].values)),
    }
    # The requested path (transect.sample_along's path_lon/path_lat) rides on
    # `along` just as lon/lat do, and is dropped by the groupby for the same
    # reason; the frame's is reattached the same way, so both lanes then carry
    # identical copies and merge into one Dataset's coordinates.
    for name in ("path_lon", "path_lat"):
        if name in frame_trimmed.coords:
            new_coords[name] = (
                ALONG_DIM,
                np.asarray(frame_trimmed[name].values),
                dict(frame_trimmed[name].attrs),
            )
    binned = binned.assign_coords(new_coords)
    return frame_trimmed, binned, offsets_km


def _observational_vertical_to_z(da):
    """Return ``da`` with an observational vertical axis renamed onto ``"z"``.

    A gridded observational or reanalysis test lane (WOA, GLORYS) carries its
    levels as a ``depth`` (or ``lev``/``depth_surface``) axis, usually positive-down,
    where a ROMS lane run through :func:`ocean_metrics.roms.to_depth` arrives with
    ``"z"``, negative-up (``positive: up``). :func:`_align_along_path` speaks the
    latter, so the former is brought onto it the way the reference's own levels are
    (see there): renamed and given the sign ``z`` has, by the axis's own word -- its CF
    ``positive`` attribute, else the sign of its values
    (:func:`ocean_metrics.depth_convention.coordinate_positive`). A positive-down axis is
    negated; one that already reads positive-up (negative heights, ``positive: up``) is
    renamed as it is; a pressure in dbar is converted to metres. Only an axis named in
    :data:`SECTION_VERTICAL_DIMS` qualifies, and one whose sign nothing settles -- mixed
    signs and no ``positive`` attribute -- is left alone; anything else -- a native
    ``s_rho``/``s_w``, an axis of another name -- comes back untouched for the
    caller's own refusal to name.
    """
    for name in SECTION_VERTICAL_DIMS[1:]:
        if name not in da.dims or name not in da.coords:
            continue
        values = np.asarray(da[name].values, dtype="float64")
        if values.size == 0 or not np.isfinite(values).any():
            continue
        attrs = dict(da[name].attrs)
        positive = depth_convention.coordinate_positive(attrs, values)
        undeclared = "positive" not in attrs
        if positive == "down" and undeclared and not np.nanmin(values) >= 0:
            continue  # mixed signs and nobody says which way is down: do not guess
        z = -depth_convention.positive_down_values(values, attrs)
        out = da.rename({name: "z"})
        out = out.assign_coords(z=("z", z))
        attrs.update(positive="up")
        if depth_convention.infer_from_coordinate(name, attrs).get("units") == "dbar":
            attrs["units"] = "m"  # converted above, at 1 dbar ~ 1 m
        out["z"].attrs.update(attrs)
        return out
    return da


def _align_along_path(
    test,
    reference,
    *,
    convention: str,
    test_name: str,
    reference_name: str,
    mask_to_reference: bool = True,
) -> xr.Dataset:
    """Pair a model section with a reference sampled along the same path.

    The section counterpart of the regrid in :func:`align`: both lanes are
    already reduced to columns along one shared transect (test's own path;
    reference sampled along the test's requested path — see
    :meth:`ocean_metrics.comparison.Comparison.align`'s transect route), so there
    is no 2-D grid to regrid onto and nothing here calls xesmf. What is left is
    two housekeeping steps a real grid regrid does not need: putting both lanes'
    depth lists on one shared ``z`` coordinate, and reconciling their along-path
    columns, which differ even when both were asked for the same points — a
    coarser lane's sampler collapses points that land in the same cell and
    reports its own cells' positions (``lon``/``lat``) beside the request's
    (``path_lon``/``path_lat``; see :func:`ocean_metrics.transect.sample_along`).
    The columns are paired by position on ``lon``/``lat``, and the frame lane's
    ``path_lon``/``path_lat`` are kept for the merged result. Lanes whose columns are
    already identical (the same ``along``, ``lon`` and ``lat``) are paired as they
    stand.
    """
    if "z" not in test.dims:
        test = _observational_vertical_to_z(test)
    test_extra = [d for d in test.dims if d not in (ALONG_DIM, "z")]
    if "z" not in test.dims:
        raise ValueError(
            f"the test lane still has its native vertical axis ({sorted(test.dims)}) "
            "-- a section comparison needs fixed depths on both lanes: "
            "select={'transect': ..., 'depth': [50, 200, ...]}."
        )
    if test_extra:
        raise ValueError(
            f"the test lane still has {test_extra} beyond depth and the "
            "along-path axis -- collapse it with aggregate= or narrow it with "
            "select= (most often a surviving time axis)."
        )
    from ocean_metrics.operators import resolve_dim

    ref_vdim = resolve_dim(reference, "Z")
    if ref_vdim is None or ref_vdim not in reference.dims:
        raise ValueError(
            "the reference has no vertical axis along this section -- a "
            "surface-only product cannot be compared against a section, which "
            "needs levels on both sides. Compare at the surface as a map "
            "instead (drop select={'transect': ...})."
        )
    ref_extra = [d for d in reference.dims if d not in (ALONG_DIM, ref_vdim)]
    if ref_extra:
        raise ValueError(
            f"the reference lane still has {ref_extra} beyond depth and the "
            "along-path axis -- collapse it with aggregate= or narrow it with "
            "select=."
        )

    if reference.sizes[ref_vdim] != test.sizes["z"]:
        raise ValueError(
            f"the test lane has {test.sizes['z']} depth(s) and the reference "
            f"has {reference.sizes[ref_vdim]} -- both lanes need the same depth "
            "list, in the same order (select={'depth': [...]})."
        )
    # Metres, positive down, by the axis's own word: a ``z`` axis reads negative-up
    # (``positive: up``), a ``depth``/``lev`` one positive-down, and either may say
    # otherwise -- whatever the axis is called.
    reference_levels = [
        float(v)
        for v in depth_convention.positive_down_values(
            np.asarray(reference[ref_vdim]), reference[ref_vdim].attrs
        )
    ]
    if ref_vdim != "z":
        reference = reference.rename({ref_vdim: "z"})
    reference = reference.assign_coords(z=test["z"])

    # Captured before binning replaces each lane's own along coordinate (and so
    # loses whatever attrs rode on it) with the frame's.
    test_along_attrs = dict(test[ALONG_DIM].attrs)
    test_path_method = test[ALONG_DIM].attrs.get("path_method", "")
    reference_path_method = reference[ALONG_DIM].attrs.get("path_method", "")

    lon_t, lat_t = _lon_name(test), _lat_name(test)
    lon_r, lat_r = _lon_name(reference), _lat_name(reference)
    if all(
        np.array_equal(test[a].values, reference[b].values)
        for a, b in ((ALONG_DIM, ALONG_DIM), (lon_t, lon_r), (lat_t, lat_r))
    ):
        # Columns already paired one-to-one upstream (a section stacked from casts gives
        # both lanes the casts' own positions): binning by nearest position would merge
        # two casts taken at the same place.
        target, offsets_km = "reference", np.zeros(reference.sizes[ALONG_DIM])
    elif _section_target(test, reference)[0] == "reference":
        target = "reference"
        reference, test, offsets_km = _bin_into_frame(
            reference, test, frame_lon=lon_r, frame_lat=lat_r
        )
    else:
        target = "test"
        test, reference, offsets_km = _bin_into_frame(
            test, reference, frame_lon=lon_t, frame_lat=lat_t
        )

    frame = reference if target == "reference" else test
    frame_spacing = _along_spacing_km(frame)
    threshold = max(
        1.5
        * (frame_spacing if np.isfinite(frame_spacing) and frame_spacing > 0 else 1.0),
        1.0,
    )
    uncovered = offsets_km > threshold
    if uncovered.any():
        moving_role = test_name if target == "reference" else reference_name
        frame_role = reference_name if target == "reference" else test_name
        along_km = np.asarray(frame[ALONG_DIM])
        lo_km, hi_km = float(along_km.min()), float(along_km.max())
        raise ValueError(
            f"the {frame_role} lane does not cover {int(uncovered.sum())} of the "
            f"{moving_role} lane's columns (roughly km {lo_km:.0f}-{hi_km:.0f} "
            "along the path) -- trim the transect to the region both sources "
            "span, or compare against a reference that covers it."
        )

    # No renaming needed here, unlike the station branch: once several of the
    # moving lane's columns have been averaged into one, they no longer have a
    # position of their own to disambiguate from the frame's -- both lanes
    # already carry the frame's own lon/lat/along (see _bin_into_frame), so the
    # Dataset below merges them as the same coordinate, not a conflicting one.
    test, reference, _attach_spread = _split_spread(test, reference)
    test = _mask_test_to_reference(test, reference, mask_to_reference=mask_to_reference)
    out = xr.Dataset(
        {test_name: test, reference_name: reference, "difference": test - reference}
    )
    out = _attach_spread(out)
    out["difference"].attrs = {
        "long_name": f"{test_name} − {reference_name}",
        "units": reference.attrs.get("units", ""),
    }
    # The binning above replaced each lane's along coordinate with the frame's,
    # attrs and all, and whichever lane merged first into the Dataset decides what
    # the merged one carries -- so the test lane's own are put back explicitly. What
    # a slab section says about itself rides there (`axis_coord`, `band_axis`,
    # `band`: see comparison._slab_to_section), and the plots read it back from the
    # aligned pair, cache round trip included.
    out[ALONG_DIM].attrs.update(test_along_attrs)
    out.attrs["section_length_km"] = float(np.asarray(frame[ALONG_DIM]).max())
    out.attrs["n_points"] = int(frame.sizes[ALONG_DIM])
    out.attrs["path_method"] = test_path_method
    out.attrs["reference_path_method"] = reference_path_method
    out.attrs["lon_convention"] = convention
    out.attrs["reference_levels"] = reference_levels
    out.attrs["max_column_offset_km"] = (
        float(np.max(offsets_km)) if offsets_km.size else 0.0
    )
    out.attrs["section_target"] = target

    coverage = np.isfinite(test).any("z") & np.isfinite(reference).any("z")
    frac = float(coverage.mean()) if coverage.size else 0.0
    if frac < 0.5:
        warnings.warn(
            f"only {frac:.0%} of the section's columns have any valid data on "
            "both lanes -- likely land gaps in one or both sources, or a "
            "reference that only partly covers the path.",
            stacklevel=_stacklevel.find(),
        )
    return out


def _rename_position(da, prefix: str):
    """Rename a sampled lane's own lon/lat (and cast-instant time) beside the station's.

    lon/lat always: the sampled cell sits at its own position, not the station's, and
    the two must coexist for the metrics to report the offset. Time only when it is a
    *scalar* coordinate -- a profile test sampled at the cast instant
    (:func:`_sample_test_at_instant`) carries a snapshot stamp that differs from the
    reference's cast stamp and would collide under one ``time`` name. A shared time
    *dimension* (the mooring recipe, both lanes on one matched axis) is left untouched:
    renaming it would split the very axis the pair was matched onto.

    A ROMS lane carries *two* longitude coordinates -- the native ``lon_rho`` and a
    plain ``lon`` alias (:func:`ocean_metrics.roms.standardize` assigns the plain names
    on top of the rho ones) -- and :func:`_lon_name`/:func:`_lat_name` resolve only
    one of each pair (CF-first, so the rho name). The rename below therefore moves
    ``lon_rho``/``lat_rho`` to ``{prefix}_lon``/``{prefix}_lat`` but leaves the plain
    ``lon``/``lat`` behind, and that bare name is exactly what a station reference owns
    -- so it collides at :func:`_align_at_point`'s ``xr.Dataset`` merge. Every one of
    these coordinates is the same scalar cell position after point sampling, so any
    redundant position coordinate the rename leaves is dropped: the reported
    ``{prefix}_lon``/``{prefix}_lat`` (never a fallback spelling itself) already carries
    the offset the metrics need.
    """
    renames = {
        name: f"{prefix}_{axis}"
        for name, axis in ((_lon_name(da), "lon"), (_lat_name(da), "lat"))
        if name is not None
    }
    tname = _time_name(da)
    if tname is not None and tname in da.coords and tname not in da.dims:
        renames[tname] = f"{prefix}_time"
    da = da.rename(renames) if renames else da
    from ocean_metrics.vocabulary import COORD_FALLBACKS

    leftover = [
        name
        for name in (*COORD_FALLBACKS["longitude"], *COORD_FALLBACKS["latitude"])
        if name in da.coords
    ]
    return da.drop_vars(leftover) if leftover else da


def _warn_if_depths_differ(test, reference) -> None:
    """Say so when a surface-only test lane is being compared against a deep reference.

    This is the step that creates the situation, so this is where it is said: the
    reference lane knows its instrument depth and the test lane knows whether it has a
    vertical axis at all, but only here are both in view. It also closes a silent path —
    ``compare(depths=("surface",))`` reaches a station lane, finds no vertical dimension
    to select from, and correctly does nothing, so asking for the surface and receiving
    30 m used to pass without comment.
    """
    # The coordinate first (via find_coord directly, not resolve_dim -- a station's
    # instrument depth is ordinarily a *scalar* coordinate, which resolve_dim's own
    # contract deliberately excludes, being about indexable dimensions rather than
    # every coordinate an object carries; find_coord has no such restriction, and
    # recognizes an observational product's own spelling -- WHOTS' "DEPTH", say --
    # case-insensitively the same way {"Z": "mean"} finds a real vertical axis).
    # Then the variable's own attrs: a depth riding along `time` does not survive a
    # reduction (resampling a mooring to monthly means drops it), so the attrs are
    # what is left by the time a comparison gets here -- and this caveat matters
    # most for exactly those records, whose instrument moved.
    from ocean_metrics.cf import find_coord

    depth = find_coord(reference, "vertical")
    values = None
    if depth is not None:
        values = np.asarray(depth.values, dtype="float64")
    elif reference.attrs.get("depth_m") is not None:
        values = np.asarray([reference.attrs["depth_m"]], dtype="float64")
    if values is None or not np.isfinite(values).any():
        return
    value = float(np.nanmedian(values))
    low, high = reference.attrs.get("depth_range_m", (None, None))
    if low is None and values.size > 1:
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
    spread = (
        f" (varying {low:g}-{high:g} m)"
        if low is not None and high is not None and high - low > 1.0
        else ""
    )
    if abs(value) <= 5.0:
        return
    if find_coord(test, "vertical") is not None:
        return
    source = reference.attrs.get("depth_source") or "its own metadata"
    warnings.warn(
        f"the reference is at {value:g} m{spread} (from {source}) while the test lane "
        "has no vertical axis, so this compares a subsurface record against a surface "
        "field. "
        "Expect a depth-related bias — use a test source with a vertical axis, or "
        "state the comparison as surface-versus-depth.",
        stacklevel=_stacklevel.find(),
    )
