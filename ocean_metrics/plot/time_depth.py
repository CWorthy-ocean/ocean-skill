"""Shared geometry for depth-against-time plots: the ``time_depth`` family.

One place both renderers read, so a ``time_depth`` panel cannot look different
statically than interactively — the same reason :mod:`ocean_metrics.plot.section` exists
for the vertical-slice family, and :mod:`ocean_metrics.plot.series` for the line family.
:func:`prepare_time_depth` decides every axis convention this family needs once: which
coordinate is depth and which sign it reads positive, what the title calls the place
and the period, and (via :func:`default_mark`) whether the record is ragged enough to
draw as scattered points rather than a mesh. A renderer's own drawing function calls
this first and then only draws — it makes no convention decisions of its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import xarray as xr

__all__ = [
    "SCATTER_NAN_FRACTION",
    "TimeDepthGeometry",
    "default_mark",
    "prepare_time_depth",
    "prepare_time_depth_row",
]

#: Fraction of the (time, depth) rectangle that must be NaN, once all-NaN rows and
#: columns are dropped, before :func:`default_mark` calls a record ragged enough to
#: draw as scattered points rather than a mesh. A repeat-visit station's own build
#: (:func:`ocean_metrics.tabular._timeseriesprofile_dataset`) NaN-fills every
#: (visit, level) combination no cast actually sampled -- a bottle station that visits
#: a handful of standard depths on each cast still has real holes even after the
#: all-NaN trim, where a continuously logging mooring at a fixed set of levels has
#: none. The threshold is a heuristic, not a measurement of raggedness itself, and
#: ``mark=`` overrides it either way.
SCATTER_NAN_FRACTION = 0.25


@dataclass
class TimeDepthGeometry:
    """What a ``time_depth`` panel's axes mean, decided once and read by both renderers.

    ``x_name``/``y_name`` name the coordinates :func:`prepare_time_depth` attaches to
    its returned field -- ``"time"``/``"depth"`` -- each 1-D, on their own single
    dimension: unlike :class:`ocean_metrics.plot.section.SectionGeometry`'s
    ``distance``/``depth`` (which broadcasts, because a section's vertical axis can
    genuinely vary *along* its horizontal one), a ``time_depth`` panel is always one
    place (see :attr:`ocean_metrics.field.Field.is_time_depth`), so its vertical
    coordinate -- an observational level, or a native ``z_rho`` -- has only the
    vertical dimension left to vary along. One rectilinear mesh, the ordinary shape
    both :func:`~ocean_metrics.plot.matplotlib_renderer.time_depth` and
    :func:`~ocean_metrics.plot.holoviews_renderer._time_depth`'s mesh branch draw
    without needing 2-D coordinates at all.
    """

    x_name: str
    y_name: str
    x_label: str
    y_label: str
    place_note: str
    period_note: str
    #: Whether ``x_name`` carries real dates (``True``) or a groupby index --
    #: ``month``/``year``/... left standing by ``aggregate={"time": {"groupby":
    #: ...}}`` (``False``). Mirrors :attr:`ocean_metrics.plot.series.Layout
    #: .date_axis`; a renderer reads this instead of assuming dates.
    date_axis: bool = True
    #: ``((position, label), ...)`` fixed x ticks for a ``month`` groupby axis
    #: (``Jan``..``Dec``), ``None`` otherwise. Mirrors
    #: :attr:`ocean_metrics.plot.series.Layout.xticks`; see
    #: :func:`ocean_metrics.plot.series.groupby_ticks`.
    x_ticks: tuple[tuple[float, str], ...] | None = None


def prepare_time_depth(da: xr.DataArray) -> tuple[xr.DataArray, TimeDepthGeometry]:
    """Return ``(field, geometry)``: ``da``, reordered and carrying ``depth``.

    ``da`` must be exactly two-dimensional: a time axis -- a real time axis (see
    :func:`ocean_metrics.operators.resolve_dim`, axis ``"T"``), or a time groupby's
    surviving dimension (``month``, ``year``, ...; see
    :func:`ocean_metrics.operators.time_axis_dim`) -- and one vertical axis, already
    carrying a real coordinate to label it with -- a bare, coordinate-less native
    ``s_rho``/``s_w`` axis is refused before reaching here (see
    :func:`ocean_metrics.field._labelless_vertical`,
    :meth:`ocean_metrics.field.Field._time_depth_item`), the same guard
    :meth:`~ocean_metrics.field.Field._series_items` applies to a fanned line.

    The vertical coordinate is read the same way
    :func:`ocean_metrics.plot.profile.vertical_values` does
    (:func:`ocean_metrics.operators.vertical_coord_on`, tolerant of a coordinate riding
    under a different name than its dimension): whichever of the axis's own
    coordinate or a same-dim ``z_rho`` is present, converted by
    :func:`ocean_metrics.plot.profile.positive_down` -- ROMS's ``z_rho`` negated (a
    height, so a level above mean sea level under a raised free surface stays above
    the 0 m line), anything else ``abs()``'d: a no-op for an already positive-down
    tabular station's ``depth``, which is why
    :func:`~ocean_metrics.plot.section.prepare_section`'s "must be negative-down"
    convention does not apply here.

    The returned field is transposed to ``(vertical, time)`` -- the row/column order
    ``pcolormesh``/``hvplot.quadmesh`` both expect for two 1-D coordinates (``C.shape
    == (len(y), len(x))``), so a renderer draws ``x=geometry.x_name,
    y=geometry.y_name`` against it with no further reshaping.
    """
    from ocean_metrics.operators import time_axis_dim
    from ocean_metrics.plot.series import (
        _period_of,
        _place_of,
        date_axis_of,
        groupby_ticks,
        time_values,
    )

    tdim = time_axis_dim(da)
    if tdim is None or tdim not in da.dims:
        raise ValueError(
            f"prepare_time_depth expects a time axis -- got dims {sorted(da.dims)}."
        )
    extra = [str(d) for d in da.dims if d != tdim]
    if len(extra) != 1:
        raise ValueError(
            "prepare_time_depth expects exactly one vertical axis beside time -- "
            f"got dims {sorted(da.dims)}."
        )
    zdim = extra[0]

    from ocean_metrics.operators import vertical_coord_on
    from ocean_metrics.plot.profile import positive_down

    depth_source = vertical_coord_on(da, zdim)
    if depth_source is None:
        z_rho = da.coords.get("z_rho")
        if z_rho is not None and zdim in z_rho.dims:
            depth_source = z_rho

    depth = positive_down(depth_source)
    depth_units = depth_source.attrs.get("units", "m")

    date_axis = date_axis_of(da[tdim])
    result = da.assign_coords(depth=(zdim, depth))
    if date_axis:
        # A real time axis is renamed to the shared "time" coordinate name every
        # renderer already expects; a groupby axis keeps its own name (`month`,
        # `year`, ...) instead, so a renderer reads it off `geometry.x_name`
        # rather than assuming "time" -- see the ``else`` branch below.
        result = result.assign_coords(time=(tdim, time_values(da[tdim])))
    result = result.transpose(zdim, tdim)

    from ocean_metrics.units import display

    geometry = TimeDepthGeometry(
        x_name="time" if date_axis else tdim,
        y_name="depth",
        x_label="time" if date_axis else tdim,
        y_label=f"Depth [{display(depth_units or 'm')}]".replace(" []", ""),
        place_note=_place_of(da),
        period_note=_period_of(da[tdim]),
        date_axis=date_axis,
        x_ticks=None if date_axis else groupby_ticks(tdim, da[tdim].values),
    )
    return result, geometry


def prepare_time_depth_row(
    aligned: dict[str, xr.DataArray] | xr.Dataset,
) -> tuple[dict[str, xr.DataArray], TimeDepthGeometry]:
    """Return ``(values, geometry)`` for a test | reference | difference row.

    The ``time_depth`` counterpart of
    :func:`ocean_metrics.plot.section.prepare_section_row`, for a
    :class:`~ocean_metrics.comparison.Comparison` that pools a bare
    ``timeSeriesProfile`` reference's own time *and* depth axes rather than
    reducing to one of them (see
    :attr:`~ocean_metrics.comparison.Comparison.is_time_depth`). ``aligned`` is the
    comparison's aligned trio -- indexed by ``"test"``, ``"reference"``,
    ``"difference"`` -- exactly what :func:`prepare_section_row` takes, and each
    lane is run through :func:`prepare_time_depth` independently, same as that
    function runs each lane through :func:`~ocean_metrics.plot.section
    .prepare_section`.

    Every lane is aligned by construction (see
    :func:`ocean_metrics.align._match_time_and_depth`): the same time axis, the
    same depth axis (the reference's own levels, matched onto by the test
    lane), and the same scalar lon/lat -- so the three geometries would agree
    regardless; only the test lane's is returned, matching
    :func:`prepare_section_row`'s single-geometry contract for a row of panels.
    """
    values: dict[str, xr.DataArray] = {}
    geometry: TimeDepthGeometry | None = None
    for lane in ("test", "reference", "difference"):
        values[lane], lane_geometry = prepare_time_depth(aligned[lane])
        if lane == "test":
            geometry = lane_geometry
    assert geometry is not None
    return values, geometry


def default_mark(values: xr.DataArray) -> str:
    """``"scatter"`` for a ragged record, ``"pcolormesh"`` for a dense one.

    Dropping all-NaN rows and columns first means a repeat-visit station's own union
    of every visit's distinct depths (:func:`ocean_metrics.tabular
    ._timeseriesprofile_dataset`) is judged on the holes *within* that trimmed
    rectangle, not on how much of the full union any single cast happened to reach --
    a station with a few dense casts at genuinely different depths still reads as
    ragged, which is the case this threshold exists for. See
    :data:`SCATTER_NAN_FRACTION`; ``mark=`` on the family functions overrides this
    outright.
    """
    dim0, dim1 = values.dims
    trimmed = values.dropna(dim0, how="all").dropna(dim1, how="all")
    total = trimmed.size
    if total == 0:
        return "scatter"
    nan_fraction = float(trimmed.isnull().sum()) / total
    return "scatter" if nan_fraction >= SCATTER_NAN_FRACTION else "pcolormesh"
