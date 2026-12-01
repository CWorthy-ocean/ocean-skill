"""Interactive holoviews/bokeh renderer.

Consumes the same :class:`~ocean_metrics.plot.spec.PlotSpec` as the matplotlib renderer,
so switching between static and interactive output is only a change of renderer name.
Returns holoviews objects, which display inline in a notebook and can be saved to
standalone HTML with ``holoviews.save(obj, "plot.html")``.

The two movie families are where the renderers differ most in form and least in intent:
the static one encodes the frames into an mp4, this one puts them on a slider. Stepping
is the interactive form of playing — you can hold a frame, step back, and hover a cell
for its value — with an optional play/pause scrubber for when it should just run.

Implemented: ``field_row``, ``field_grid``, ``field_facet``, ``field_movie``,
``facet_movie``, ``skill_map`` and ``target``. **Taylor is delegated back to
matplotlib**: it is drawn on a floating polar axis (``mpl_toolkits.axisartist``) that
bokeh has no equivalent for, and rebuilding the curved correlation axis from primitives
is a project in itself rather than a port. ``paired`` therefore returns a static Taylor
next to an interactive Target only if asked for separately — as a family it also
delegates.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from numbers import Real
from typing import Any

import matplotlib.colors as _mcolors
import numpy as np

from ocean_metrics.align import natural_convention
from ocean_metrics.colormaps import cmaps_for, variable_limits
from ocean_metrics.plot import _weighting
from ocean_metrics.plot._colorbar import difference_limit, resolve_diff_quantile
from ocean_metrics.plot._statistic import statistic_of, units_text
from ocean_metrics.plot.coastline import (
    DEFAULT_COASTLINE_RESOLUTION,
    nearest_ne_resolution,
    normalize_coastline_resolution,
)
from ocean_metrics.plot.map_contours import refuse_difference_contours
from ocean_metrics.plot.matplotlib_renderer import (
    DEFAULT_METRIC_KEYS,
    _aspect_of,
    _data_range,
    _lat_stretch,
    _station_values,
    _stretch_of,
    boundary_corners,
    metric_value_text,
)
from ocean_metrics.plot.registry import register_renderer
from ocean_metrics.plot.section import (
    CAST_COLOR,
    CAST_LABEL_COLOR,
    CAST_WIDTH,
    CONTOUR_COLOR,
    CONTOUR_WIDTH,
    SEAFLOOR_COLOR,
    WATER_COLOR,
    cast_marks,
    check_contour_options,
    check_section_options,
    contour_label,
    contour_paths,
    depth_limit,
    difference_fill_levels,
    fill_between_casts,
    fill_edges,
    prepare_overlay,
    seafloor_line,
)
from ocean_metrics.plot.section import contour_levels as _contour_levels_for
from ocean_metrics.plot.typography import (
    CSS_PX_PER_INCH,
    PAGE_W,
    PT_PER_CSS_PX,
    SERIES_ASPECT,
    bokeh_fontsize,
    bokeh_scale,
    diagram_scale_factor,
    frame_px,
    resolve_canvas,
)

__all__ = ["render"]

#: Families bokeh cannot reasonably draw; these fall back to matplotlib with a warning.
_DELEGATED = {"taylor", "paired"}

#: The animated families. They are the only ones here with a file to write and a rate to
#: play at, so ``save``/``fps`` reach them where every other family leaves both to the
#: static renderer.
_MOVIES = {"field_movie", "facet_movie"}

#: Style parameters that only mean something to the static renderer (see
#: docs/guide/plot-styling.md) — each maps onto a matplotlib/cartopy call bokeh
#: has no equivalent for. Passing one here has no effect; render() warns once rather
#: than silently absorbing them with no signal at all. ``title`` and ``metric_keys``
#: are NOT here -- both renderers honor them the same way (see _field_row/_field_grid).
_STATIC_ONLY_KWARGS = {
    "title_kwargs",
    "colorbar_kwargs",
    "gridline_kwargs",
    "tick_label_kwargs",
    "row_label_kwargs",
    "metrics_kwargs",
    "suptitle_kwargs",
    # a movie's frame label is an Axes.text statically; here it is the slider's own
    # value and a panel title, neither of which takes matplotlib Text properties
    "frame_label_kwargs",
    # the series family's line and legend styling: both are matplotlib call signatures
    # (Axes.plot, Axes.legend), and bokeh's equivalents take neither. The *policy* they
    # would tweak -- which line is solid, which colour, where the key goes -- is honored
    # here; only the raw keyword pass-through is not.
    "legend_kwargs",
    "line_kwargs",
    # portrait's cell-value annotation: a matplotlib Axes.text call signature. The
    # interactive grid's hv.Labels styling (size, colour) is fixed, not exposed as an
    # override -- the policy (annotate on/off) is honored here; the raw kwargs are not.
    "annot_kwargs",
    # constrained_layout's own panel gutter. hv.Layout's bokeh plot has no matching
    # option in the installed holoviews/bokeh (checked: hv.opts.Layout raises
    # "unexpected option" for both) -- there is no equivalent spacing to set.
    "wspace",
    "hspace",
}


def _extension():
    """Activate the bokeh backend once, quietly.

    Checks the option builders as well as the renderer: ``import hvplot`` registers
    bokeh's renderer without loading the extension, which leaves ``hv.opts`` empty --
    ``hv.opts.Curve`` then raises -- so a renderer alone does not mean it is loaded.
    """
    import holoviews as hv

    if not hv.Store.renderers.get("bokeh") or not hasattr(hv.opts, "Curve"):
        hv.extension("bokeh", logo=False)
    return hv


#: Width (CSS pixels) of one interactive map panel on the default canvas; the height
#: follows the data's own aspect ratio, as the static renderer's panels do. Sized for a
#: *row* of three panels side by side, which is what most families draw — see
#: :data:`SOLO_PANEL_WIDTH_PX` for the one that draws a single panel. ``size``/``zoom``
#: scale whichever of the two applies, via :func:`_canvas_factor`.
PANEL_WIDTH_PX = 260

#: Width for a family that draws **one** panel, i.e. a single-field movie. It has the
#: whole width to itself rather than a third of it, so inheriting the row's 260 wastes
#: most of the page and makes the one thing on it the smallest thing on it. Chosen to
#: leave room beside it for the colorbar and the frame widget in a normal notebook.
SOLO_PANEL_WIDTH_PX = 680

#: The Target diagram's frame, square because its guide rings must stay circular.
TARGET_FRAME_PX = (400, 400)


def _contours_single_color() -> dict[str, Any]:
    """Options that keep a Contours element to its one ``color``.

    Holoviews before 1.23 colours a Contours element by its first value dimension
    unless ``color_index=None``; 1.23 dropped the option and the single ``color`` wins.
    """
    hv = _extension()
    allowed = (
        hv.Store.options(backend="bokeh")["Contours"].groups["plot"].allowed_keywords
    )
    return {"color_index": None} if "color_index" in allowed else {}


def _canvas_factor(size=None, zoom: float = 1.0) -> float:
    """How much wider than the default canvas ``size``/``zoom`` ask for.

    ``size``/``zoom`` are stated in inches statically, which bokeh has no notion of, so
    they arrive here as a ratio against the page and scale the frame in pixels instead.
    Doing it as a ratio rather than converting inches to pixels is deliberate: the two
    renderers agree about *relative* size (see
    :func:`~ocean_metrics.plot.typography.bokeh_fontsize`), and a browser's pixel is not a
    physical length to convert to anyway.
    """
    return resolve_canvas(size, zoom).width / PAGE_W


def _panel_geometry(
    da,
    *,
    font_scale: float = 1.0,
    width_px: float = PANEL_WIDTH_PX,
    canvas_factor: float = 1.0,
    aspect: float | None = None,
):
    """``(frame_width, frame_height, fontsize)`` for one interactive map of ``da``.

    A fixed 260x200 frame letterboxed exactly the domains the static renderer fits, and
    fixed bokeh font sizes were a second set of numbers to keep in step with the static
    ones by hand. Both now come from :mod:`ocean_metrics.plot.typography`, off the same
    aspect ratio and the same type scale, so the interactive plot is the static plot
    drawn interactively rather than a near-miss of it.

    ``width_px`` is the panel's share of the page — a third of it for a row of three,
    all of it for a lone panel (:data:`SOLO_PANEL_WIDTH_PX`). The type scale follows it,
    so a bigger frame gets proportionally bigger labels without being told.

    ``aspect``, given, is used outright instead of measured off ``da["lon"]``/
    ``da["lat"]`` — the escape hatch a non-geographic panel needs (see
    :func:`_quadmesh`'s own note), since it has no lon/lat spans to measure at all.
    """
    if aspect is None:
        # the static renderer's own measure, true-shape corrected (a degree of longitude
        # is cos(lat) a degree of latitude): a frame is the data's aspect, so this is
        # what keeps an interactive map from being 1/cos(lat) too wide as well
        aspect = _aspect_of(da)
    # the two compose: width_px is this family's share of the page, canvas_factor is
    # how much bigger a canvas the caller asked for than the default one
    px = frame_px(aspect, width_px=width_px * canvas_factor)
    return px[0], px[1], bokeh_fontsize(px, font_scale=font_scale)


def _output_projection(da):
    """Return the map frame for ``da``: centred on 180 when it straddles the dateline.

    A lane straddling the antimeridian (a Pacific model) splits at the edges of the
    default centre-0 frame, leaving the basin torn across both edges and a blank
    Atlantic in the middle; centring on 180 keeps it one piece. ``None`` (hvplot's own
    default frame) everywhere else.

    Straddling is decided by :func:`~ocean_metrics.align.natural_convention`, the same
    span-based test ``align`` and ``_tiles_for`` use — not by ``lon.max() > 180``, which
    only sees a straddle when the coordinates happen to be *stored* in 0-360. A pair
    aligned onto a ±180 reference grid keeps a straddling Pacific domain's longitudes in
    ±180 (``lon.max() <= 180``) while it still straddles, and the raw-value test missed
    exactly that case — the one this frame exists for.
    """
    if "lon" not in getattr(da, "coords", ()):
        return None
    if natural_convention(da) == "0-360":
        import cartopy.crs as ccrs

        return ccrs.PlateCarree(central_longitude=180.0)
    return None


def _clip_colorbar_opts(
    clim, data_range, *, log: bool = False, label_clipped: bool = False
) -> dict[str, Any] | None:
    """Bokeh ``colorbar_opts`` giving a bar the round ticks both renderers share.

    **Always on.** Every colour bar here ticks at the values
    :func:`~ocean_metrics.plot._colorbar.colorbar_ticks` picks for its range -- the same
    ones the static renderer's bar uses -- each labelled with the text that function
    spells for it (``0.0, 0.5, 1.0``; ``0.01, 0.1, 1``; a Unicode minus): a
    ``FixedTicker`` plus a ``major_label_overrides`` entry for *every* tick. Left to
    itself bokeh picks its own ticks and formats them itself, which is how an
    interactive bar came to read ``0.466, 0.911`` where the static one read
    ``0.5, 1.0``.

    Bokeh's colour bar also cannot grow the extension arrows matplotlib draws, so the
    fact "some data is clipped at this end" is told with a tick forced onto the bar's
    end and labelled ``≥ 3.0`` / ``≤ 0.5``, spelled like the bar's own labels
    (:meth:`~ocean_metrics.plot._colorbar.Ticks.text`). Which ends is decided by the
    static renderer's own :func:`~ocean_metrics.plot.matplotlib_renderer._extend`, so the
    two can only ever agree; a round tick that would sit within a tenth of the bar of a
    forced end is dropped rather than printed over it. ``label_clipped=True`` adds the
    true extreme to that label, ``≥ 27 (max 29.9)``, in the words the static renderer's
    arrow tip uses.

    ``None`` only when there is nothing to say: a range with nothing to tick (not
    finite, or ``lo >= hi``) and no clipped end, which leaves bokeh's own ticks alone.
    """
    from bokeh.models import FixedTicker

    from ocean_metrics.plot._colorbar import colorbar_ticks
    from ocean_metrics.plot.matplotlib_renderer import _clip_text, _extend

    lo, hi = float(clim[0]), float(clim[1])
    ticks = colorbar_ticks(lo, hi, log=log)
    extend = _extend(lo, hi, data_range)
    marked_low, marked_high = extend in ("min", "both"), extend in ("max", "both")

    # a log bar is spaced by decades, but only where it can be: a non-positive end has
    # no logarithm (colorbar_ticks falls back to linear ticks there too)
    spaced_log = log and lo > 0

    def _pos(value: float) -> float:
        """Where along the bar ``value`` sits, in its own (log or linear) units."""
        return float(np.log10(value)) if spaced_log else float(value)

    span = (_pos(hi) - _pos(lo)) or 1.0
    ends = [e for e, marked in ((lo, marked_low), (hi, marked_high)) if marked]
    # the round ticks, each with its own label, minus any that would sit on top of a
    # forced end label
    overrides = {
        float(value): label
        for value, label in zip(ticks.values, ticks.labels, strict=True)
        if all(abs(_pos(value) - _pos(e)) / span > 0.1 for e in ends)
    }
    for value, marked, sign, end, extreme in (
        (lo, marked_low, "≤", "min", None if data_range is None else data_range[0]),
        (hi, marked_high, "≥", "max", None if data_range is None else data_range[1]),
    ):
        if not marked:
            continue
        text = f"{sign} {ticks.text(value)}"
        if label_clipped and extreme is not None:
            text += f" ({_clip_text(end, extreme)})"
        overrides[value] = text.replace("-", "\N{MINUS SIGN}")
    if not overrides:
        return None
    return {
        "ticker": FixedTicker(ticks=sorted(overrides)),
        "major_label_overrides": overrides,
    }


def _mark_clipped(obj, clim, data_range, *, log: bool = False, label_clipped=False):
    """Apply :func:`_clip_colorbar_opts` to every colour-mapped element inside ``obj``.

    This is where every colour bar of this module gets its round ticks (and, for an end
    with data beyond it, its ``≥``/``≤`` label) -- so a colour-mapped element is built
    and then handed here, whether or not anything is clipped.

    Option-by-type rather than ``obj.opts(colorbar_opts=...)``: a map is an overlay of
    mesh, coastline and tiles, and the overlay itself rejects the option. The four types
    are the ones this module colour-maps -- a mesh, the ``Image`` it becomes once
    rasterized, scatter ``Points`` and a portrait's ``HeatMap`` -- and an element type
    the object does not contain is skipped, not an error.

    ``Polygons`` is the fifth: the filled bands of a ``mark="contourf"`` section.
    """
    import holoviews as hv

    opts = _clip_colorbar_opts(clim, data_range, log=log, label_clipped=label_clipped)
    if opts is None:
        return obj
    return obj.opts(
        *(
            getattr(hv.opts, kind)(colorbar_opts=opts)
            for kind in ("QuadMesh", "Image", "Points", "HeatMap", "Polygons")
        )
    )


def _display_units(da, statistic):
    """Return ``da`` with a spread's units spelled as its colour bar spells them.

    hvplot labels the value dimension -- and so bokeh's hover readout -- from the
    DataArray's own ``attrs["units"]``, which an aggregated field carries in its
    machine spelling (``(mmol/m^3)^2``) while the colour bar, through
    :func:`~ocean_metrics.plot._statistic.units_text`, reads ``(mmol/m³)²``. A plain
    field comes back as the same object, unchanged.
    """
    raw = da.attrs.get("units")
    shown = units_text(raw, statistic)
    if not raw or shown == str(raw):
        return da
    return da.assign_attrs(units=shown)  # a new object; the caller's attrs untouched


def _index_on(da, *names):
    """Return ``da`` with each 1-D coordinate in ``names`` swapped onto its own dim.

    hvplot (and holoviews under it) takes a 1-D ``x``/``y`` to be a *dimension
    coordinate*. One riding on a differently named dimension -- a ``time_depth``
    panel's ``depth`` on ROMS's ``z`` or a native ``s_rho``, or its ``time`` on a time
    axis not literally called ``time`` (see
    :func:`ocean_metrics.plot.time_depth.prepare_time_depth`) -- leaves that dimension
    looking constant to holoviews, and its ``GridInterface.canonicalize`` squeezes it
    out at *render* time (``cannot select an axis to squeeze out which has size not
    equal to one``), long after the element was built without complaint. Swapping the
    coordinate onto the dimension that carries it makes it the index, which is the
    shape holoviews expects. A 2-D coordinate (a curvilinear map's lon/lat, a
    section's distance/depth) is holoviews' irregular case and is left alone, as is
    one that already is its own dimension. The static renderer never needs this:
    ``pcolormesh`` takes the 1-D arrays directly.
    """
    swaps = {}
    for n in names:
        c = da.coords.get(n)
        if c is not None and c.ndim == 1 and c.dims[0] != n:
            swaps[c.dims[0]] = n
    return da.swap_dims(swaps) if swaps else da


def _degree_formatter(da, name):
    """Return a bokeh tick formatter for a coordinate in degrees, else ``None``.

    ``degrees_east``/``degrees_north`` on the coordinate (what
    :func:`ocean_metrics.plot.section.prepare_section` sets on a section's longitude or
    latitude axis) get the same ``125°W``/``40°N`` spelling the static renderer's ticks
    have (:mod:`ocean_metrics.plot._geo_labels`); any other axis keeps bokeh's own.
    """
    from ocean_metrics.plot._geo_labels import lat_tick_js, lon_tick_js

    coord = da.coords.get(name)
    code = {"degrees_east": lon_tick_js, "degrees_north": lat_tick_js}.get(
        str(coord.attrs.get("units", "")) if coord is not None else ""
    )
    if code is None:
        return None
    from bokeh.models import CustomJSTickFormatter

    return CustomJSTickFormatter(code=code)


def _quadmesh(
    da,
    *,
    title,
    cmap,
    clim,
    units,
    geo=True,
    log=False,
    font_scale: float = 1.0,
    canvas_factor: float = 1.0,
    width_px: float = PANEL_WIDTH_PX,
    axis_labels: tuple[str, str] | None = None,
    hover: bool = True,
    rasterize: bool = False,
    tiles: str | bool | None = None,
    project: bool = False,
    x: str = "lon",
    y: str = "lat",
    aspect: float | None = None,
    invert_y: bool = False,
    bgcolor: str | None = None,
    xticks: tuple[tuple[float, str], ...] | None = None,
    data_range: tuple[float, float] | None = None,
    label_clipped: bool = False,
    statistic: str | None = None,
    x_trim: tuple[float, float] | None = None,
):
    """One interactive map panel with hover readout.

    ``axis_labels`` overrides the axis titles, which otherwise come from the
    coordinates' own ``long_name``. ROMS spells those "longitude of rho-points (degrees
    East)": accurate, twice the width of the numbers it labels, and truncated by bokeh
    anyway — the static renderer never shows it because cartopy draws gridline labels
    instead.

    ``x``/``y`` name the coordinates to draw against, ``"lon"``/``"lat"`` by default;
    a non-geographic panel (a vertical section — see
    :func:`ocean_metrics.plot.section.prepare_section`) passes its own pair with
    ``geo=False``, skipping every geographic option below. ``aspect``, given,
    overrides :func:`_panel_geometry`'s lon/lat-span measurement outright — a
    section's axes are kilometres and metres, spans with no ratio to *read*, so its
    shape is a design constant instead (:data:`~ocean_metrics.plot.typography.
    SECTION_ASPECT`), the same reasoning that gives the static renderer's
    ``SERIES_ASPECT`` no data to measure either. ``invert_y``/``bgcolor`` are the
    other two a non-geographic panel needs and a geographic one never does: a
    section's y-axis reads shallow-at-top, and its off-domain/below-bathymetry
    cells want the same grey a map draws for land.

    A geographic panel draws **no coastline of its own**: the outline is a separate
    once-built path the caller overlays (see :func:`_offline_coastline`, which also
    explains ``land``), so every panel of a figure shares one object instead of each
    paying for a geoviews ``Feature``.

    Every colour bar ticks at the round values and reads in the text the static
    renderer's bar does (see :func:`_clip_colorbar_opts`), and one whose ``clim`` has
    data beyond it also gets that end marked ``≥``/``≤`` -- bokeh's counterpart of the
    static renderer's extension arrow. ``data_range`` is the ``(min, max)`` to test
    ``clim`` against, for a panel whose bar answers for more than its own data (a row's
    test and reference share one scale); it defaults to this panel's.
    ``label_clipped=True`` adds the true extreme to the marked label.

    ``statistic`` is the aggregation statistic the panel's field answers for, so the
    hover readout spells a spread's units the way its colour bar does (see
    :func:`_display_units`); it defaults to the field's own ``attrs["statistic"]``,
    which a *difference* of two fields has lost to arithmetic -- its caller passes it.
    """
    import hvplot.xarray  # noqa: F401  (registers the .hvplot accessor)

    da = _index_on(da, x, y)
    da = _display_units(da, statistic if statistic is not None else statistic_of(da))
    frame_w, frame_h, fontsize = _panel_geometry(
        da,
        font_scale=font_scale,
        width_px=width_px,
        canvas_factor=canvas_factor,
        aspect=aspect,
    )
    opts = {
        "x": x,
        "y": y,
        "cmap": cmap,
        "clim": clim,
        "title": title,
        "colorbar": True,
        "clabel": units or "",
        "hover": hover,
        "frame_width": frame_w,
        "frame_height": frame_h,
        "fontsize": fontsize,
        "rasterize": rasterize,
        "logz": log,
    }
    if bgcolor is not None:
        opts["bgcolor"] = bgcolor
    if rasterize:
        # hvplot returns rasterize=True as a *lazy* DynamicMap so that zooming
        # re-aggregates at the new extent. Nothing downstream can evaluate that lazily:
        # a movie's HoloMap has to hold concrete frames (see _frame_map), and a still
        # figure has to survive being saved and reopened with no kernel behind it — so
        # the aggregation is applied eagerly here for both. The cost is that zooming
        # magnifies the rasterized image rather than re-aggregating the mesh underneath
        # it — pass rasterize=False for a field small enough to zoom into properly.
        opts["dynamic"] = False
    if axis_labels is not None:
        opts["xlabel"], opts["ylabel"] = axis_labels
    if xticks is not None:
        # A time_depth panel's month axis (see
        # ocean_metrics.plot.time_depth.TimeDepthGeometry.x_ticks) -- fixed
        # (position, label) pairs, the same Jan..Dec spelling the static
        # renderer's mesh draws.
        opts["xticks"] = list(xticks)
    elif not geo and (formatter := _degree_formatter(da, x)) is not None:
        # a section drawn against its own longitude/latitude: ticks spelled as the
        # static renderer (and a map's gridlines) spell them, 125°W rather than -125
        opts["xformatter"] = formatter
        # and as few of them as the width holds (a path across the dateline would
        # otherwise run its labels together), as the static renderer's locator does
        from ocean_metrics.plot._geo_labels import tick_count

        opts["xticks"] = tick_count(frame_w / CSS_PX_PER_INCH)
    if geo:
        projection = _output_projection(da)
        opts |= {"geo": True, "projection": projection}
        if projection is not None:
            # a straddling field actually gets reprojected into this 180-centred
            # frame below (see the ``project`` branch) -- a real cartopy transform,
            # not just relabelled axes, so it is exactly what a broken PROJ pairing
            # would skew (see ocean_metrics.plot.proj_check).
            from ocean_metrics.plot.proj_check import warn_projection_skew

            warn_projection_skew()
        # resolved here, ahead of the frame decision below, because an untiled panel
        # has its frame pinned and a tiled one must not. Movie callers already
        # downgrade via _tiles_for before reaching here (a no-op resolving it again
        # below); a caller that hands tiles straight to _quadmesh still gets the same
        # seam protection rather than a silently broken map.
        tiles = _tiles_for(tiles, da)
        if not tiles:
            # Pin the frame to degrees, always. hvplot only sets a plot ``projection``
            # when it is passed one or on the coastline Feature it attaches, so a mesh
            # drawn without that Feature (every untiled map here, whose outline is the
            # once-built path from _offline_coastline) would fall back to geoviews' Web
            # Mercator default and be drawn in metres -- while every plain-holoviews
            # overlay this module adds (the coastline path, the domain ring, the station
            # dots, the skill_map extent) is in degrees and would land near (0, 0), off
            # the map. Whether a coastline is drawn must not decide the frame, so it is
            # stated here: PlateCarree, or the 180-centred frame of a straddling field.
            # Only ``opts["projection"]`` changes -- ``projection`` itself stays None
            # for an ordinary field, so the skew warning above and the ``project``
            # decision below are exactly as before.
            try:
                import cartopy.crs as ccrs

                opts["projection"] = projection or ccrs.PlateCarree()
            except ImportError:  # pragma: no cover - cartopy is not a core dependency
                pass
            # hvplot's own geo default is data_aspect=1 (a degree as long either way),
            # which re-pads the ranges until the plot is 1:1 in degrees, leaving the
            # true-shape frame above half empty at 60N. The same stretch the static
            # axes get (_true_shape). Under tiles the axes are Web Mercator metres,
            # already conformal, so 1 stands and the frame's own shape does the work.
            opts["data_aspect"] = _stretch_of(da)
        if project or projection is not None:
            # project the data to the output projection now, once, instead of
            # letting the plot re-project it per rendered frame. Movies set
            # ``project`` to pay that cost a single time rather than per frame.
            #
            # A straddling field (``projection`` is the 180-centred frame) *must*
            # be projected regardless: with ``project=False`` geoviews leaves the
            # quadmesh in its raw 0-360 longitudes and only relabels the axes, so
            # every cell past 180 wraps back to the far side — the basin tears
            # across both edges with a blank Atlantic in the middle, exactly the
            # centre-0 layout the 180-centred frame was chosen to avoid. Projecting
            # the mesh vertices once keeps it one contiguous piece.
            opts["project"] = True
        if tiles:
            # a basemap gives the eye real coastline and terrain where the field is
            # masked, which the 50m outline cannot. On by default for a movie, since a
            # notebook watching one is on the web already; tiles=False opts back out
            # for a notebook that has to work offline.
            opts["tiles"] = tiles
            opts.pop("projection", None)
            # A tile layer's own extent is the whole world, so it might seem the view
            # would open zoomed out to match. It does not: geoviews/hvplot frame the
            # view on the field's own extent regardless (verified against geoviews
            # 1.15.1 / hvplot 0.12.2). Do not add xlim/ylim here to "fix" this — an
            # xlim/ylim pair in degrees silently empties a *rasterized* field instead
            # (the image comes back with zero finite values), and one in Web Mercator
            # metres is just ignored, since hvplot's geo xlim/ylim are read as lon/lat.
    try:
        result = da.hvplot.quadmesh(**opts)
    except Exception:  # pragma: no cover - geoviews/cartopy unavailable
        opts.pop("geo", None)
        opts.pop("projection", None)
        opts.pop("project", None)
        # tiles-without-geo is a different hvplot code path (it swaps x/y into
        # dimensions to project them), which breaks on 2-D curvilinear lon/lat
        # coordinates -- there is no basemap to fall back to without geo anyway.
        opts.pop("tiles", None)
        result = da.hvplot.quadmesh(**opts)
    if invert_y:
        # Not folded into `opts` above: hvplot's own constructor-time option
        # resolution does not recognize "invert_yaxis" for a quadmesh (it warns
        # "option not found" and silently drops it, even though the *element's*
        # bokeh plot class accepts it fine) -- confirmed by applying it via
        # .opts() on the already-built element instead, which this does.
        result = result.opts(invert_yaxis=True)
    if x_trim is not None and not geo:
        # a section's all-land ends cut off (see section.trimmed_x_range); on the built
        # element, like invert_y, as hvplot's own option resolution drops it
        result = result.opts(xlim=tuple(x_trim))
    if data_range is None:
        data_range = _data_range(da, log=log)
    return _mark_clipped(result, clim, data_range, log=log, label_clipped=label_clipped)


# --- vertical sections: filled-contour bands and contour-line overlays ----------------
#
# A section can be drawn as coloured cells (``mark="pcolormesh"``, the default) or as
# smooth filled bands (``mark="contourf"``), and may carry black, labelled contour lines
# of a second variable. The static renderer has ``ax.contourf``/``ax.contour``/
# ``ax.clabel`` for those; bokeh has no contour primitive at all, so the bands are
# polygons from holoviews' ``contours`` operation and the lines are paths from
# :func:`ocean_metrics.plot.section.contour_paths` -- contourpy, the engine under
# matplotlib's own ``contour``, on the same arrays -- so the two renderers draw the same
# band edges, the same line levels and the same label text.

#: The two ways a section's fill can be drawn: coloured cells, or smooth filled bands.
_SECTION_MARKS = ("pcolormesh", "contourf")

#: Steps in the palette a banded fill is coloured through. A bokeh colour mapper is
#: continuous, so the bands' constant colours are laid out as this many equal steps of
#: the colour range, each holding the colour of the band its centre falls in: fine
#: enough that a band's edge on the bar is within a pixel of where the band really
#: ends, and a palette of a few kilobytes.
_BAND_PALETTE_STEPS = 512

#: The ``contour_kwargs`` keys this renderer draws. Every other key is a matplotlib call
#: signature (``Axes.contour``, ``Axes.clabel``) bokeh has no counterpart for.
_CONTOUR_KWARGS = ("colors", "linewidths", "linestyles", "fmt", "labels")

#: matplotlib's line-style spellings, as the names bokeh's ``line_dash`` takes.
_LINE_DASH = {
    "solid": "solid",
    "-": "solid",
    "dashed": "dashed",
    "--": "dashed",
    "dotted": "dotted",
    ":": "dotted",
    "dashdot": "dashdot",
    "-.": "dashdot",
}

#: The plot-frame options a panel's own mesh carries (:func:`_quadmesh`) and a banded
#: fill needs the same of, so the polygons sit in the very same frame, axes and type.
_PANEL_OPTS = (
    "bgcolor",
    "xlim",
    "fontsize",
    "frame_height",
    "frame_width",
    "invert_yaxis",
    "responsive",
    "shared_axes",
    "show_grid",
    "title",
    "xlabel",
    "ylabel",
)


def _section_mark(mark) -> str:
    """Return a section's ``mark`` (``None`` is the default, cells), or raise."""
    if mark is None:
        return "pcolormesh"
    if mark not in _SECTION_MARKS:
        raise ValueError(
            f"mark={mark!r} is not a section mark; expected one of {_SECTION_MARKS}. "
            "(Line marks -- 'line', 'step' -- belong to a series, not a vertical "
            "section.)"
        )
    return mark


@dataclass(frozen=True)
class _ContourStyle:
    """How an overlay's lines are drawn: ``contour_kwargs`` as bokeh spells them."""

    color: str = CONTOUR_COLOR
    #: in CSS pixels: the shared width is matplotlib points, which bokeh draws at
    #: 4/3 pixel each, as it does a font's
    width: float = CONTOUR_WIDTH * PT_PER_CSS_PX
    dash: str = "solid"
    fmt: str = "%g"
    labels: bool = True


def _only(value):
    """Return ``value``, or the one item of a one-item list (matplotlib takes both)."""
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        if len(value) == 1:
            return value[0]
    return value


def _contour_style(contour_kwargs) -> _ContourStyle:
    """Read ``contour_kwargs`` into a :class:`_ContourStyle`, warning about the rest.

    Honours the keys that name something bokeh can draw -- ``colors`` (one colour),
    ``linewidths`` (one width), ``linestyles`` (``"solid"``/``"dashed"``/``"dotted"``/
    ``"dashdot"``), ``fmt`` (the labels' ``%``-format) and ``labels=False`` (no
    labels). Any other key -- or one of these given a value only matplotlib can use, a
    list of several colours -- only affects the static renderer, and is said so in one
    warning rather than silently dropped. An already-built style passes through, so a
    grid can read its keywords once and hand every panel the result.
    """
    import matplotlib.colors as mcolors

    if contour_kwargs is None:
        return _ContourStyle()
    if isinstance(contour_kwargs, _ContourStyle):
        return contour_kwargs
    if not isinstance(contour_kwargs, Mapping):
        raise TypeError(
            "contour_kwargs= takes a dict of contour-line options "
            f"({', '.join(_CONTOUR_KWARGS)}), got {type(contour_kwargs).__name__}."
        )
    if "levels" in contour_kwargs:
        raise ValueError(
            "contour_kwargs holds 'levels', but which lines are drawn is "
            "contour_levels=, decided once so every panel shows the same ones."
        )
    static_only = [str(k) for k in contour_kwargs if k not in _CONTOUR_KWARGS]
    fields: dict[str, Any] = {}
    if "colors" in contour_kwargs:
        try:
            fields["color"] = mcolors.to_hex(_only(contour_kwargs["colors"]))
        except (ValueError, TypeError):
            static_only.append("colors")
    if "linewidths" in contour_kwargs:
        width = _only(contour_kwargs["linewidths"])
        if isinstance(width, Real) and not isinstance(width, bool) and width > 0:
            fields["width"] = float(width) * PT_PER_CSS_PX
        else:
            static_only.append("linewidths")
    if "linestyles" in contour_kwargs:
        try:
            fields["dash"] = _LINE_DASH[_only(contour_kwargs["linestyles"])]
        except (KeyError, TypeError):
            static_only.append("linestyles")
    if "fmt" in contour_kwargs:
        fmt = contour_kwargs["fmt"]
        if not isinstance(fmt, str):
            static_only.append("fmt")
        else:
            try:
                fmt % 1.0
            except (TypeError, ValueError):
                raise ValueError(
                    f"contour_kwargs fmt={fmt!r} is not a %-format for one number "
                    "(for instance '%g', '%.1f' or '%d °C')."
                ) from None
            fields["fmt"] = fmt
    if "labels" in contour_kwargs:
        fields["labels"] = bool(contour_kwargs["labels"])
    if static_only:
        warnings.warn(
            f"contour_kwargs {sorted(set(static_only))} only affect the static "
            "(matplotlib) renderer and have no effect here — pass "
            "renderer='matplotlib' for them to apply.",
            stacklevel=3,
        )
    return _ContourStyle(**fields)


def _section_options(
    *,
    has_contours: bool,
    mark,
    contour_levels,
    contour_kwargs,
    fill_levels,
    section_x="auto",
) -> tuple[str, _ContourStyle | None]:
    """Check a section family's mark and contour/band options; return ``(mark, style)``.

    Run first by every section family, before anything is drawn: ``mark`` is read
    (:func:`_section_mark`), the options with nothing to act on are refused in the one
    wording both renderers share
    (:func:`~ocean_metrics.plot.section.check_section_options`), a ``fill_levels`` that is
    not a valid spec is refused here rather than from inside the first panel, and
    ``contour_kwargs`` is read into a :class:`_ContourStyle` (``None`` without an
    overlay), once, so a grid warns about a static-only key once and not per panel.
    """
    mark = _section_mark(mark)
    check_section_options(
        has_contours=has_contours,
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )
    if fill_levels is not None:
        fill_edges(0.0, 1.0, log=False, fill_levels=fill_levels)  # raises on a bad spec
    return mark, (_contour_style(contour_kwargs) if has_contours else None)


def _figure_levels(spec, overlays) -> tuple[float, ...]:
    """Return the contour levels for a whole figure: ``spec`` pooled over ``overlays``.

    ``spec`` is ``contour_levels=`` as given; ``None`` means the lines are on at the
    default count, since an overlay was passed at all. Decided once for every panel, so
    a test, reference and second row all draw the same isotherms.
    """
    return _contour_levels_for(True if spec is None else spec, overlays)


def _contour_caption(item) -> tuple[str, str]:
    """Return ``(name, units)`` of a section item's overlay, as its hover reads them."""
    from ocean_metrics.plot.summary import pretty_level
    from ocean_metrics.units import display

    name = item.get("contour_standard_name")
    units = item.get("contour_units")
    return (
        pretty_level("variable", name) if name else "contour",
        display(units) if units else "",
    )


def _contour_label_size(
    field, *, font_scale, width_px, canvas_factor, geo: bool = False
) -> str:
    """Return the font size of the lines' labels on a panel of this frame.

    A section's frame is the design constant :data:`~ocean_metrics.plot.typography.
    SECTION_ASPECT`; a map's (``geo=True``) is its own domain's shape, as
    :func:`_quadmesh` frames it.
    """
    from ocean_metrics.plot.typography import SECTION_ASPECT

    frame_w, frame_h, _ = _panel_geometry(
        field,
        font_scale=font_scale,
        width_px=width_px,
        canvas_factor=canvas_factor,
        aspect=None if geo else SECTION_ASPECT,
    )
    return bokeh_scale((frame_w, frame_h), font_scale=font_scale)["contour_label"]


def _line_layers(overlay, levels, *, x, y, style, name, units, label_size) -> list:
    """Return the elements drawing ``overlay``'s lines: ``hv.Contours``, ``hv.Labels``.

    ``overlay`` is :func:`~ocean_metrics.plot.section.prepare_overlay`'s own return, so
    the lines are drawn on the panel's own mesh. The lines are black (or the style's
    colour), thin, with no legend entry, and a hover that reads ``temperature 15 °C``;
    one label per level sits at the anchor :func:`~ocean_metrics.plot.section.
    contour_paths` picks, black on white as matplotlib's inline ``clabel`` is. A figure
    with no line to draw (every level misses the data) gets no elements at all.
    """
    paths = contour_paths(
        overlay["distance"].values, overlay["depth"].values, overlay.values, levels
    )
    return _line_elements(
        paths, x=x, y=y, style=style, name=name, units=units, label_size=label_size
    )


def _line_elements(paths, *, x, y, style, name, units, label_size) -> list:
    """Return the ``hv.Contours`` and ``hv.Labels`` that draw ``paths`` (see above).

    ``paths`` is :func:`~ocean_metrics.plot.section.contour_paths`' return, with its
    vertices and anchors already in the frame they are drawn in -- the one thing a
    section's lines and a map's differ on (:func:`_line_layers`,
    :func:`_map_line_layers`).
    """
    import holoviews as hv

    suffix = f" {units}" if units else ""
    lines = [
        {
            x: line[:, 0],
            y: line[:, 1],
            "level": path.level,
            "text": contour_label(path.level, style.fmt) + suffix,
        }
        for path in paths
        for line in path.lines
    ]
    if not lines:
        return []
    layers = [
        hv.Contours(lines, kdims=[x, y], vdims=["level", "text"]).opts(
            color=style.color,
            **_contours_single_color(),
            line_width=style.width,
            line_dash=style.dash,
            show_legend=False,
            tools=["hover"],
            hover_tooltips=[(name, "@text")],
        )
    ]
    anchors = [
        (path.anchor[0], path.anchor[1], contour_label(path.level, style.fmt))
        for path in paths
        if path.anchor is not None
    ]
    if style.labels and anchors:
        layers.append(
            hv.Labels(anchors, kdims=[x, y], vdims=["text"]).opts(
                text_color=style.color,
                text_font_size=label_size,
                text_align="center",
                text_baseline="middle",
                background_fill_color="white",
                background_fill_alpha=0.85,
                show_legend=False,
            )
        )
    return layers


# --- contour-line overlays on maps ----------------------------------------------------
#
# A map's lines are the section's -- contourpy paths from
# :func:`~ocean_metrics.plot.section.contour_paths`, drawn as ``hv.Contours`` -- except
# that they live in longitude and latitude, so the vertices go through the same
# per-panel transform every other plain-holoviews overlay on a map does
# (:func:`_overlay_xform`), and the arrays come from
# :func:`ocean_metrics.plot.map_contours.map_contour_arrays`, which settles the longitude
# convention first so a dateline-straddling map's lines do not cross the globe.


def _map_overlay_arrays(overlay, panel):
    """Return ``overlay``'s ``(lon, lat, values)`` for ``panel``, checked, one map.

    :func:`~ocean_metrics.plot.map_contours.prepare_map_overlay`, the call the static
    renderer makes too.
    """
    from ocean_metrics.plot.map_contours import prepare_map_overlay

    return prepare_map_overlay(overlay, panel)


def _map_levels(spec, arrays) -> tuple[float, ...]:
    """Return one figure's contour levels, ``spec`` pooled over every overlay's values.

    ``arrays`` are :func:`_map_overlay_arrays`' returns, whose values are already NaN
    off their panel, so a global climatology over a regional model is levelled by what
    the panel shows.
    """
    return _figure_levels(spec, [z for _, _, z in arrays])


def _move_paths(paths, xform) -> list:
    """Return ``paths`` with every vertex and label anchor moved by ``xform``.

    One call for all of them: :func:`_to_mercator` checks the projection library on
    every call, which would otherwise be once per line.
    """
    pieces = [line for path in paths for line in path.lines]
    anchors = [path.anchor for path in paths if path.anchor is not None]
    if not pieces:
        return list(paths)
    ends = np.asarray(anchors, dtype=float).reshape(-1, 2)
    stacked = np.concatenate([*pieces, ends])
    xs, ys = xform(stacked[:, 0], stacked[:, 1])
    moved = np.column_stack([xs, ys])
    n_line_points = sum(len(line) for line in pieces)
    cuts = np.cumsum([len(line) for line in pieces])[:-1]
    chunks = iter(np.split(moved[:n_line_points], cuts))
    tail = iter(moved[n_line_points:])
    out = []
    for path in paths:
        lines = tuple(next(chunks) for _ in path.lines)
        anchor = None
        if path.anchor is not None:
            point = next(tail)
            anchor = (float(point[0]), float(point[1]))
        out.append(replace(path, lines=lines, anchor=anchor))
    return out


def _map_line_layers(
    arrays, levels, panel, *, tiles, geo, style, name, units, label_size
) -> list:
    """Return the elements drawing one overlay's lines over a map ``panel``.

    ``arrays`` is :func:`_map_overlay_arrays`' return for this panel's overlay and
    ``levels`` the figure's one set. The lines' vertices -- and each level's label
    anchor -- are moved into the panel's own frame by :func:`_overlay_xform` (Web
    Mercator under tiles, the 180-centred shift on a dateline-straddling mesh, plain
    ±180 degrees otherwise), exactly as the domain ring is. They are context rather
    than data: ``apply_ranges=False`` keeps a line that runs off the map from widening
    its view.
    """
    lon, lat, z = arrays
    paths = _move_paths(
        contour_paths(lon, lat, z, levels), _overlay_xform(panel, tiles, geo=geo)
    )
    layers = _line_elements(
        paths, x="x", y="y", style=style, name=name, units=units, label_size=label_size
    )
    return [layer.opts(apply_ranges=False) for layer in layers]


def _over(panel, layers):
    """Return ``panel`` with each element of ``layers`` overlaid, in order."""
    for layer in layers:
        panel = panel * layer
    return panel


def _layers(edges: np.ndarray, *, log: bool) -> np.ndarray:
    """Return each band's value: the midpoint of its edges, as ``contourf`` colours it.

    The geometric midpoint on a log scale, as matplotlib's ``ContourSet`` takes it.
    """
    if log and edges[0] > 0:
        return np.sqrt(edges[:-1]) * np.sqrt(edges[1:])
    return 0.5 * (edges[:-1] + edges[1:])


def _variable_limits(
    standard_name,
    statistic,
    *arrays,
    log: bool,
    robust=False,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[float, float]:
    """Sequential ``clim`` for ``arrays``: the static renderer's limits, exactly.

    The data-derived, snapped limits (:func:`~ocean_metrics.plot.matplotlib_renderer.
    _limits`) put through :func:`ocean_metrics.colormaps.variable_limits` -- the same
    two steps the static renderer takes via ``norm_for`` -- so a declared range pin, a
    spread's zero floor and a signed anomaly's symmetric-about-centre scale hold here
    too, rather than being a static-only policy. ``vmin``/``vmax`` are the caller's own
    limits, which win. Callers floor a log scale above zero themselves, as before.
    """
    from ocean_metrics.plot.matplotlib_renderer import _limits

    lo, hi = _limits(*arrays, log=log, robust=robust, vmin=vmin, vmax=vmax)
    return variable_limits(
        standard_name, lo, hi, user_vmin=vmin, user_vmax=vmax, statistic=statistic
    )


def _band_palette(cmap, edges, clim, *, log: bool) -> tuple[list[str], str, str]:
    """Return ``(palette, under, over)``: the colours of a banded fill.

    **The colours are matplotlib's.** ``contourf`` colours each band by the midpoint of
    its edges through the norm (:func:`_layers`), and fills data beyond the ends of the
    colour range -- when that end is clipped -- in the colormap's own end colours, its
    ``under``/``over``. ``palette`` is :data:`_BAND_PALETTE_STEPS` equal steps across
    ``clim`` (equal in log space on a log scale), each holding the colour of the band
    its centre falls in, so a continuous bokeh colour mapper over it gives every band
    one flat colour -- on the polygons and on the colour bar alike -- and a polygon
    valued at its band's midpoint reads that band's colour back.
    """
    import matplotlib.colors as mcolors

    lo, hi = float(clim[0]), float(clim[1])
    use_log = log and lo > 0
    norm = mcolors.LogNorm(lo, hi) if use_log else mcolors.Normalize(lo, hi)
    colours = [mcolors.to_hex(cmap(float(norm(v)))) for v in _layers(edges, log=log)]
    steps = (np.arange(_BAND_PALETTE_STEPS) + 0.5) / _BAND_PALETTE_STEPS
    values = lo * (hi / lo) ** steps if use_log else lo + steps * (hi - lo)
    band = np.clip(
        np.searchsorted(edges, values, side="right") - 1, 0, len(colours) - 1
    )
    return (
        [colours[i] for i in band],
        mcolors.to_hex(cmap.get_under()),
        mcolors.to_hex(cmap.get_over()),
    )


def _band_polygons(field, *, x, y, edges, clim, log: bool, extend: str):
    """Return the filled bands of ``field`` between ``edges`` as ``hv.Polygons``.

    One polygon (with its holes) per band that holds any data, from holoviews'
    ``contours`` operation -- contourpy again, on the section's own 2-D mesh. Each
    carries ``lower``/``upper`` (its band's edges) and ``value`` (what colours it, see
    :func:`_band_palette`): the midpoint of its edges, so the colour is the one
    ``contourf`` gives the band.

    ``extend`` is matplotlib's: ``"min"``/``"max"``/``"both"`` open the band at that end
    out to infinity (matplotlib's own ``+-1e250``), so data past a clipped end is filled
    rather than left as a hole. Those bands are valued one colour-range past ``clim`` --
    below ``lo`` or above ``hi`` -- which the colour mapper draws in the under/over
    colour, and carry an infinite ``lower``/``upper``.
    """
    import holoviews as hv

    lo, hi = float(clim[0]), float(clim[1])
    edges = np.asarray(edges, dtype="float64")
    use_log = log and edges[0] > 0
    below, above = extend in ("min", "both"), extend in ("max", "both")
    levels = list(edges)
    if below:
        levels.insert(0, 1e-250 if use_log else -1e250)
    if above:
        levels.append(1e250)
    mesh = hv.QuadMesh(
        (field[x].values, field[y].values, field.values),
        kdims=[x, y],
        vdims=["value"],
    )
    bands = hv.operation.contours(mesh, filled=True, levels=levels)

    bounds = np.asarray(levels)
    mids = _layers(edges, log=log)
    # a value on either side of the colour range, for the open-ended bands
    span = (hi - lo) or abs(lo) or 1.0
    under = lo * (lo / hi if hi > lo else 0.1) if use_log else lo - span
    over = hi * (hi / lo if hi > lo else 10.0) if use_log else hi + span
    offset = 1 if below else 0
    polygons = []
    for geometry in bands.data:
        band = int(np.searchsorted(bounds, geometry["value"], side="right")) - 1
        inner = band - offset
        if below and band == 0:
            value, lower, upper = under, -np.inf, edges[0]
        elif above and band == len(bounds) - 2:
            value, lower, upper = over, edges[-1], np.inf
        else:
            value, lower, upper = mids[inner], edges[inner], edges[inner + 1]
        polygons.append(
            {**geometry, "value": value, "lower": float(lower), "upper": float(upper)}
        )
    return hv.Polygons(
        polygons,
        kdims=[x, y],
        vdims=[hv.Dimension("value", range=(lo, hi)), "lower", "upper"],
    )


def _banded_fill(
    mesh,
    field,
    *,
    x,
    y,
    cmap,
    clim,
    units,
    log: bool,
    data_range,
    fill_levels,
    hover: bool,
    label_clipped,
):
    """Return ``field`` drawn as filled bands: ``mark="contourf"`` for one panel.

    ``mesh`` is the panel's own cell mesh from :func:`_quadmesh`, which supplies the
    frame (size, type, title, axes, inverted depth, grey background); the bands are
    polygons in that same frame, coloured through the same colormap over the same
    ``clim`` and carrying the colour bar -- round ticks and ``≥``/``≤`` ends included.
    Their edges are :func:`~ocean_metrics.plot.section.fill_edges` of the range, the very
    call the static renderer's ``contourf`` takes its levels from. Which ends of the
    range have data beyond them is the static renderer's own
    :func:`~ocean_metrics.plot.matplotlib_renderer._extend`.

    The cells stay on top, fully transparent and with no colour bar of their own, so the
    panel still hovers an exact value per cell. A rasterized mesh stays a rasterized
    image (also transparent): the bands come from the section's own arrays, never from
    that image. ``hover=False`` leaves the mesh out altogether.
    """
    import holoviews as hv

    from ocean_metrics.plot.matplotlib_renderer import _extend

    lo, hi = float(clim[0]), float(clim[1])
    edges = fill_edges(lo, hi, log=log, fill_levels=fill_levels)
    if data_range is None:
        data_range = _data_range(field, log=log)
    polygons = _band_polygons(
        field,
        x=x,
        y=y,
        edges=edges,
        clim=(lo, hi),
        log=log,
        extend=_extend(lo, hi, data_range),
    )
    palette, under, over = _band_palette(cmap, edges, (lo, hi), log=log)
    frame = {k: v for k, v in mesh.opts.get("plot").kwargs.items() if k in _PANEL_OPTS}
    polygons = polygons.opts(
        color="value",
        cmap=palette,
        clim=(lo, hi),
        logz=log,
        colorbar=True,
        clabel=units or "",
        clipping_colors={"min": under, "max": over},
        # a hairline in each band's own colour: bands drawn with no stroke leave a faint
        # seam of background along every shared edge (each is anti-aliased on its own)
        line_color="value",
        line_width=0.5,
        show_legend=False,
        tools=[],
        **frame,
    )
    polygons = _mark_clipped(
        polygons, (lo, hi), data_range, log=log, label_clipped=label_clipped
    )
    if not hover:
        return polygons
    return polygons * mesh.opts(
        hv.opts.QuadMesh(fill_alpha=0, line_alpha=0, colorbar=False),
        hv.opts.Image(alpha=0, colorbar=False),
    )


# --- vertical sections built from casts: cast lines, names and the seafloor ----------
#
# A comparison section stacked from CTD casts (``select={"transect": {"from":
# "reference"}}``) can show where its data came from: a dashed line down each cast, its
# name along the top of the panel, and the seafloor shaded under the data. What goes
# where is :func:`ocean_metrics.plot.section.cast_marks` / ``seafloor_line`` /
# ``depth_limit`` -- shared with the static renderer, so the two draw the same marks at
# the same places -- and this block only draws them: the seafloor as an ``hv.Area`` (and
# an ``hv.Curve`` for its outline), the casts as ``hv.Segments`` and ``hv.Labels``.

#: The ``cast_kwargs`` keys this renderer draws -- the static renderer's ``ax.vlines``
#: spellings (``colors``/``linestyles``/``linewidths``) and the singular form of each --
#: plus the two that style the names instead (``labels=False``, ``rotation``).
_CAST_KWARGS = (
    "colors",
    "color",
    "linestyles",
    "linestyle",
    "linewidths",
    "linewidth",
    "labels",
    "rotation",
)

#: The ``seafloor_kwargs`` keys this renderer draws: the outline's ``edgecolor`` and
#: ``linewidth``, and the fill's ``color`` (``facecolor``) and ``alpha``. Any other key
#: is a matplotlib ``fill_between`` argument (``hatch`` ...) bokeh has no equivalent of.
_SEAFLOOR_KWARGS = ("color", "facecolor", "alpha", "edgecolor", "linewidth")

#: Depth, in pixels, of the gap between a cast's name and the panel's top edge.
_CAST_LABEL_GAP_PX = 3


@dataclass(frozen=True)
class _CastStyle:
    """How cast lines and their names are drawn: ``cast_kwargs`` in bokeh's terms."""

    color: str = _mcolors.to_hex(CAST_COLOR)
    #: in CSS pixels (the shared width is matplotlib points; see :class:`_ContourStyle`)
    width: float = CAST_WIDTH * PT_PER_CSS_PX
    dash: str = "dashed"
    labels: bool = True
    #: the names' rotation in degrees, counter-clockwise
    angle: float = 0.0


@dataclass(frozen=True)
class _SeafloorStyle:
    """How the seafloor is drawn: ``seafloor_kwargs`` as bokeh spells them."""

    fill_color: str = _mcolors.to_hex(SEAFLOOR_COLOR)
    fill_alpha: float = 1.0
    #: the outline's colour, or ``None`` for no outline (``edgecolor="none"``)
    edge_color: str | None = "#000000"
    edge_width: float = 0.8 * PT_PER_CSS_PX


def _warn_static_only(name: str, keys) -> None:
    if keys:
        warnings.warn(
            f"{name} {sorted(set(keys))} only affect the static (matplotlib) renderer "
            "and have no effect here -- pass renderer='matplotlib' for them to apply.",
            stacklevel=4,
        )


def _cast_style(cast_kwargs) -> _CastStyle:
    """Read ``cast_kwargs`` into a :class:`_CastStyle`, warning about the rest.

    Honours ``colors`` (or ``color``), ``linewidths`` (``linewidth``) and ``linestyles``
    (``linestyle``) -- one colour, one width, one of the named line styles -- plus
    ``labels=False`` (no names) and ``rotation`` (degrees). A key bokeh cannot use, or
    one of these with a value only matplotlib can, is named in one warning rather than
    silently dropped. An already-built style passes through, so a grid reads its
    keywords once.
    """
    import matplotlib.colors as mcolors

    if cast_kwargs is None:
        return _CastStyle()
    if isinstance(cast_kwargs, _CastStyle):
        return cast_kwargs
    if not isinstance(cast_kwargs, Mapping):
        raise TypeError(
            "cast_kwargs= takes a dict of cast-line options "
            f"({', '.join(_CAST_KWARGS)}), got {type(cast_kwargs).__name__}."
        )
    static_only = [str(k) for k in cast_kwargs if k not in _CAST_KWARGS]
    fields: dict[str, Any] = {}
    for key in ("colors", "color"):
        if key in cast_kwargs:
            try:
                fields["color"] = mcolors.to_hex(_only(cast_kwargs[key]))
            except (ValueError, TypeError):
                static_only.append(key)
    for key in ("linewidths", "linewidth"):
        if key in cast_kwargs:
            width = _only(cast_kwargs[key])
            if isinstance(width, Real) and not isinstance(width, bool) and width > 0:
                fields["width"] = float(width) * PT_PER_CSS_PX
            else:
                static_only.append(key)
    for key in ("linestyles", "linestyle"):
        if key in cast_kwargs:
            try:
                fields["dash"] = _LINE_DASH[_only(cast_kwargs[key])]
            except (KeyError, TypeError):
                static_only.append(key)
    if "labels" in cast_kwargs:
        fields["labels"] = bool(cast_kwargs["labels"])
    if "rotation" in cast_kwargs:
        rotation = cast_kwargs["rotation"]
        if isinstance(rotation, Real) and not isinstance(rotation, bool):
            fields["angle"] = float(rotation)
        else:
            static_only.append("rotation")
    _warn_static_only("cast_kwargs", static_only)
    return _CastStyle(**fields)


def _seafloor_style(seafloor_kwargs) -> _SeafloorStyle:
    """Read ``seafloor_kwargs`` into a :class:`_SeafloorStyle`, warning about the rest.

    ``color`` (``facecolor``) and ``alpha`` style the fill; ``edgecolor`` (a colour, or
    ``"none"`` for no outline) and ``linewidth`` (``0`` for none) style the outline --
    the static renderer's own split. Anything else, or a value bokeh cannot use, is
    named in one warning. An already-built style passes through.
    """
    import matplotlib.colors as mcolors

    if seafloor_kwargs is None:
        return _SeafloorStyle()
    if isinstance(seafloor_kwargs, _SeafloorStyle):
        return seafloor_kwargs
    if not isinstance(seafloor_kwargs, Mapping):
        raise TypeError(
            "seafloor_kwargs= takes a dict of seafloor options "
            f"({', '.join(_SEAFLOOR_KWARGS)}), got {type(seafloor_kwargs).__name__}."
        )
    static_only = [str(k) for k in seafloor_kwargs if k not in _SEAFLOOR_KWARGS]
    fields: dict[str, Any] = {}
    for key in ("color", "facecolor"):
        if key in seafloor_kwargs:
            try:
                fields["fill_color"] = mcolors.to_hex(seafloor_kwargs[key])
            except (ValueError, TypeError):
                static_only.append(key)
    if "alpha" in seafloor_kwargs:
        alpha = seafloor_kwargs["alpha"]
        if isinstance(alpha, Real) and not isinstance(alpha, bool):
            fields["fill_alpha"] = float(alpha)
        else:
            static_only.append("alpha")
    if "edgecolor" in seafloor_kwargs:
        edge = seafloor_kwargs["edgecolor"]
        if edge is None or (isinstance(edge, str) and edge == "none"):
            fields["edge_color"] = None
        else:
            try:
                fields["edge_color"] = mcolors.to_hex(edge)
            except (ValueError, TypeError):
                static_only.append("edgecolor")
    if "linewidth" in seafloor_kwargs:
        width = seafloor_kwargs["linewidth"]
        if isinstance(width, Real) and not isinstance(width, bool) and width >= 0:
            fields["edge_width"] = float(width) * PT_PER_CSS_PX
        else:
            static_only.append("linewidth")
    _warn_static_only("seafloor_kwargs", static_only)
    return _SeafloorStyle(**fields)


@dataclass(frozen=True)
class _CastLayers:
    """What a cast-built section row adds to each panel, in the order it is layered.

    ``floor`` goes *under* the data (a missing cell is transparent, so the shading shows
    through it, and an observation deeper than the model's smoothed bottom stays visible
    on top); ``outline`` goes over the data but under any contour lines; ``casts`` --
    the dashed lines and then their names -- go on top of all of it. ``ylim`` is the
    ``(top, bottom)`` the depth axis is set to with a seafloor (``None``: the data's
    own).

    ``floor`` is a function of the panel's frame options returning the seafloor's fill
    (or ``None``): the fill leads its panel's overlay, so it carries that panel's frame
    -- its title above all -- and holoviews keeps an element's options by identity, so
    one fill shared by the row's three panels would give all three the last one's title.
    """

    floor: Callable[[dict], Any] | None = None
    outline: tuple = ()
    casts: tuple = ()
    ylim: tuple[float, float] | None = None


def _cast_layers(
    values,
    geometry,
    *,
    x: str,
    cast_labels,
    seafloor,
    seafloor_style: _SeafloorStyle,
    cast_style: _CastStyle,
    label_size: str,
) -> _CastLayers:
    """Return a row's cast lines, names and seafloor as holoviews elements.

    ``values`` is :func:`~ocean_metrics.plot.section.prepare_section_row`'s lanes *before*
    any x renaming, ``geometry`` its geometry; ``x`` is the x dimension the panels
    actually carry (``geometry.x_name``, or the grid's alias for it) so the new elements
    share the mesh's dimension names -- bokeh links axes by name. Computed once per row
    and handed to all three panels, as the static renderer draws the same marks on each.

    Every element takes ``apply_ranges=False``: they are context for the data, not
    something the view should widen to hold. The depth axis is set explicitly instead --
    from the surface down to :func:`~ocean_metrics.plot.section.depth_limit` -- when there
    is a seafloor, and left to the data when there is not.
    """
    import holoviews as hv

    y = geometry.y_name
    floor = None
    outline: list = []
    casts: list = []
    ylim = None
    line = None
    if seafloor is not None:
        line = seafloor_line(seafloor, geometry)
    if line is not None and len(line[0]):
        bottom = depth_limit(list(values.values()), line[1])
        ylim = (0.0, bottom)
        sx, sdepth = line

        def floor(frame):
            return hv.Area(
                (sx, sdepth, np.full_like(sdepth, bottom)),
                kdims=[x],
                vdims=[y, f"{y}_floor"],
            ).opts(
                fill_color=seafloor_style.fill_color,
                fill_alpha=seafloor_style.fill_alpha,
                line_alpha=0,
                show_legend=False,
                tools=[],
                apply_ranges=False,
                **frame,
            )

        if seafloor_style.edge_color is not None and seafloor_style.edge_width > 0:
            outline.append(
                hv.Curve((sx, sdepth), kdims=[x], vdims=[y]).opts(
                    color=seafloor_style.edge_color,
                    line_width=seafloor_style.edge_width,
                    show_legend=False,
                    tools=[],
                    apply_ranges=False,
                )
            )
    if cast_labels is not None:
        marks = cast_marks(values["reference"], geometry, cast_labels)
        placed = [m for m in marks if np.isfinite(m.x)]
        reached = [m for m in placed if np.isfinite(m.bottom)]
        if reached:
            casts.append(
                hv.Segments(
                    [(m.x, 0.0, m.x, m.bottom) for m in reached],
                    kdims=[x, y, f"{x}_end", f"{y}_end"],
                ).opts(
                    color=cast_style.color,
                    line_width=cast_style.width,
                    line_dash=cast_style.dash,
                    show_legend=False,
                    tools=[],
                    apply_ranges=False,
                )
            )
        if cast_style.labels and placed:
            # the names sit just inside the top edge: at the surface when the axis is
            # set to start there, else at the shallowest depth any panel has
            top = 0.0
            if ylim is None:
                top = min(
                    float(np.nanmin(np.asarray(da[y], dtype="float64")))
                    for da in values.values()
                )
            casts.append(
                hv.Labels(
                    [(m.x, top, m.label) for m in placed],
                    kdims=[x, y],
                    vdims=["text"],
                ).opts(
                    text_color=_mcolors.to_hex(CAST_LABEL_COLOR),
                    text_font_size=label_size,
                    text_align="center",
                    text_baseline="top",
                    angle=cast_style.angle,
                    show_legend=False,
                    apply_ranges=False,
                    hooks=[_label_offset_hook(0, -1, px=_CAST_LABEL_GAP_PX)],
                )
            )
    return _CastLayers(floor, tuple(outline), tuple(casts), ylim)


def _section_panel(
    field,
    *,
    mark: str = "pcolormesh",
    fill_levels=None,
    lines=(),
    casts: _CastLayers | None = None,
    **mesh_opts,
):
    """Return one section panel: its fill, with any contour lines over it.

    ``mesh_opts`` are :func:`_quadmesh`'s. ``mark="pcolormesh"`` is that mesh as it
    always was; ``"contourf"`` is :func:`_banded_fill` instead. ``lines`` -- the
    elements :func:`_line_layers` built -- are laid over the fill, lines and then their
    labels, above everything else; a panel with none is exactly what it was before
    there were overlays.

    ``casts`` (:class:`_CastLayers`), if given, adds a cast-built section's seafloor
    beneath the fill (carrying the panel's own frame options, as a banded fill does, so
    the whole overlay sits in the one frame), its outline over the fill and under the
    contour ``lines``, and the cast lines and names over everything. The mesh stays the
    only element with a hover, so a panel still reads an exact value per cell.
    """
    mesh = _quadmesh(field, **mesh_opts)
    panel = mesh
    if mark == "contourf":
        panel = _banded_fill(
            mesh,
            field,
            x=mesh_opts["x"],
            y=mesh_opts["y"],
            cmap=mesh_opts["cmap"],
            clim=mesh_opts["clim"],
            units=mesh_opts["units"],
            log=mesh_opts.get("log", False),
            data_range=mesh_opts.get("data_range"),
            fill_levels=fill_levels,
            hover=mesh_opts.get("hover", True),
            label_clipped=mesh_opts.get("label_clipped", False),
        )
    if casts is not None:
        frame = {
            k: v for k, v in mesh.opts.get("plot").kwargs.items() if k in _PANEL_OPTS
        }
        if casts.floor is not None:
            panel = casts.floor(frame) * panel
        for layer in casts.outline:
            panel = panel * layer
    for layer in lines:
        panel = panel * layer
    # where a boundary-following transect turns a corner (the static renderer's dotted
    # verticals); only a distance axis in km has them
    hv = _extension()
    for km in boundary_corners(field, mesh_opts["x"]):
        panel = panel * hv.VLine(km).opts(
            color="#404040", line_width=1, line_dash="dotted"
        )
    if casts is not None:
        for layer in casts.casts:
            panel = panel * layer
        if casts.ylim is not None:
            panel = panel.opts(ylim=casts.ylim)
    return panel


def _metrics_summary(metrics: dict[str, Any] | None, metric_keys) -> str:
    """Build a short ``"bias=.., rmse=.., corr=.."`` string for a panel title.

    Same numbers as the static renderer's corner box (see
    ``matplotlib_renderer._draw_row``), folded into the difference panel's title
    instead — bokeh has no equivalent of a free-floating text-box annotation that
    survives pan/zoom/resize as cleanly as a title does. Formatted through the same
    shared helper, so a metric reads identically in either renderer.
    """
    if not metrics:
        return ""
    return ", ".join(
        f"{key}={text}"
        for key in metric_keys
        if (text := metric_value_text(metrics, key))
    )


def _row_overlays(item, t, r) -> dict[str, tuple[Any, Any]]:
    """Return ``{side: (overlay, panel)}`` for a comparison row's contour lines.

    The test overlay's lines go over the test panel and the reference overlay's over the
    reference panel; a side with no overlay, or an item with none at all, is absent.
    """
    raw = item.get("contour")
    if raw is None:
        return {}
    return {
        side: (raw[side], panel)
        for side, panel in (("test", t), ("reference", r))
        if raw.get(side) is not None
    }


def _field_row(
    item: dict[str, Any],
    labels=("test", "reference"),
    geo=True,
    shared_axes: bool = True,
    metric_keys=DEFAULT_METRIC_KEYS,
    title: str | None = None,
    row_label: str | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    domain=None,
    hover: bool = True,
    rasterize: bool | str = "auto",
    tiles: str | bool | None = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label_clipped: bool = False,
    seq_clim: tuple[float, float] | None = None,
    div_clim: tuple[float, float] | None = None,
    seq_range: tuple[float, float] | None = None,
    div_range: tuple[float, float] | None = None,
    titles=None,
    contour_levels=None,
    contour_kwargs=None,
    _overlay_arrays=None,
    **_,
):
    """Test | reference | difference as three linked interactive maps.

    ``shared_axes=True`` (the default) links pan/zoom across all three panels —
    zooming one zooms the others, since they share the same underlying bokeh
    ``Range``. ``title``, if given, becomes the row's overall title, same kwarg as
    the static renderer's ``title=``. Metrics (bias/rmse/corr by default; see
    ``metric_keys``) are folded into the difference panel's own title, the closest
    interactive equivalent of the static renderer's corner box.

    ``row_label`` (the variable name the static renderer draws rotated at the row's
    left edge — bokeh has no equivalent of that floating text) is prefixed onto the
    first panel's title instead, which puts it in the same place visually.

    ``font_scale`` means what it means statically — every text size multiplied, their
    proportions kept — and reaches bokeh through the same type scale (see
    :func:`~ocean_metrics.plot.typography.bokeh_fontsize`). The seven ``*_kwargs`` dicts
    remain matplotlib-only, since each names a matplotlib call; ``font_scale`` names a
    size, which bokeh does have.

    ``rasterize="auto"`` (the default, see :func:`_should_rasterize`) ships an image
    instead of the raw mesh once a panel is past :data:`RASTERIZE_ABOVE_CELLS` — a
    curvilinear model grid drawn without it sends bokeh a Python loop over every cell
    (geoviews always projects to 2-D coordinates, which forces holoviews' irregular-mesh
    path), taking minutes instead of seconds. Resolved once from the test panel so all
    three panels rasterize together, same as :func:`_field_movie` decides once for every
    frame. Pass ``rasterize=False`` for a field small enough to zoom into sharply.

    ``tiles`` puts a web basemap under all three panels, on by default here as it is
    for a movie (see :func:`_field_movie`) — see :func:`_field_facet`'s docstring for
    what it accepts and :func:`_tiles_for` for the antimeridian downgrade. Resolved
    from ``t``/``r`` together, since a comparison's test and reference commonly come
    from different sources whose domains could disagree.

    ``coastline_resolution`` picks the coastline dataset for every panel — see
    :mod:`ocean_metrics.plot.coastline` and the static renderer's ``field_row`` docstring.
    ``land`` is honored the same way as in :func:`_offline_coastline` — see there; that
    one path is built once and overlaid on all three panels.

    ``robust`` means what it does in :func:`~ocean_metrics.plot.matplotlib_renderer
    ._limits` — see the static renderer's ``field_row`` docstring; it and
    ``vmin``/``vmax`` are ignored once ``seq_clim`` is given. ``seq_clim``/
    ``div_clim``, if given, override this row's own colour limits -- how
    :func:`_field_grid`'s ``shared_limits=True`` makes every row share one scale --
    and ``seq_range``/``div_range`` are the matching extents of the data those limits
    answer for, which the clipped-end marks on the colour bars are tested against
    (see :func:`_quadmesh`).

    ``vmin``/``vmax`` pin the test/reference colour scale as in the static renderer's
    :func:`field_facet`; the difference panel keeps its own, symmetric about zero and
    spanning ``diff_quantile`` of ``|difference|`` (default 0.98; ``robust`` sets it
    when it is ``None``) -- see the static renderer's ``field_row``.

    ``titles=`` overrides the three panel titles by hand -- test, reference,
    difference, in that order -- with ``None`` at a position keeping that
    panel's own title; see :func:`ocean_metrics.plot._titles.resolve_titles`.

    An item carrying ``contour`` -- a ``{"test", "reference"}`` pair of maps, see
    :mod:`ocean_metrics._overlay` -- draws the test overlay's black, labelled lines over
    the test panel and the reference overlay's over the reference panel, never over the
    difference (:func:`_map_line_layers`). The overlay may sit on a different grid from
    the panel: the lines live in longitude and latitude. ``contour_levels`` (``True``
    or unset: about six round values; an int; a list) and ``contour_kwargs`` (see
    :func:`_contour_style`) are as for a section; the levels are decided once from both
    overlays so both panels show the same lines.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot import _titles

    hv = _extension()
    factor = _canvas_factor(size, zoom)
    aligned = item["aligned"]
    t, r, d = aligned["test"], aligned["reference"], aligned["difference"]
    tiles = _tiles_for(_check_tiles(tiles), t, r)
    overlays = _row_overlays(item, t, r)
    check_contour_options(
        has_contours=bool(overlays),
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
    )
    style = _contour_style(contour_kwargs) if overlays else None
    statistic = statistic_of(item)
    units = units_text(item.get("units"), statistic)
    standard_name = item.get("standard_name")
    seq, div = cmaps_for(standard_name, statistic=statistic)
    log = is_log(standard_name, statistic)
    if seq_clim is None:
        lo, hi = _variable_limits(
            standard_name,
            statistic,
            t,
            r,
            log=log,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        if log:
            lo = max(lo, 1e-6)
        seq_clim = (lo, hi)
    if div_clim is None:
        dmax = difference_limit(d, resolve_diff_quantile(diff_quantile, robust))
        div_clim = (-dmax, dmax)
    # the one scale both bars answer for: the row's own data unless a grid's shared
    # scale says more
    if seq_range is None:
        seq_range = _data_range(t, r, log=log)
    tl, rl = labels
    raster = _should_rasterize(t, rasterize)

    diff_title = "difference"
    summary = _metrics_summary(item.get("metrics"), metric_keys)
    if summary:
        diff_title = f"difference ({summary})"
    test_title = f"{row_label} — {tl}" if row_label else str(tl)
    test_title, ref_title, diff_title = _titles.resolve_titles(
        [test_title, str(rl), diff_title], titles
    )

    panels = [
        _quadmesh(
            t,
            title=test_title,
            cmap=seq,
            clim=seq_clim,
            data_range=seq_range,
            units=units,
            statistic=statistic,
            geo=geo,
            log=log,
            font_scale=font_scale,
            canvas_factor=factor,
            hover=hover,
            rasterize=raster,
            tiles=tiles,
            label_clipped=colorbar_label_clipped,
        ),
        _quadmesh(
            r,
            title=ref_title,
            cmap=seq,
            clim=seq_clim,
            data_range=seq_range,
            units=units,
            statistic=statistic,
            geo=geo,
            log=log,
            font_scale=font_scale,
            canvas_factor=factor,
            hover=hover,
            rasterize=raster,
            tiles=tiles,
            label_clipped=colorbar_label_clipped,
        ),
        _quadmesh(
            d,
            title=diff_title,
            cmap=div,
            clim=div_clim,
            data_range=div_range,
            units=f"test − reference {units}".strip(),
            statistic=statistic,
            geo=geo,
            font_scale=font_scale,
            canvas_factor=factor,
            hover=hover,
            rasterize=raster,
            tiles=tiles,
            label_clipped=colorbar_label_clipped,
        ),
    ]
    # one offline coastline, built once from both fields' extent and overlaid on all
    # three panels (None under tiles, which draw the coast themselves)
    coast = _offline_coastline(
        t,
        r,
        geo=geo,
        tiles=tiles,
        land=land,
        coastline_resolution=coastline_resolution,
    )
    outline = _domain_overlay(domain, t, geo=geo, tiles=tiles)
    if overlays:
        # test lines on the test panel, reference lines on the reference panel, none on
        # the difference; levels from both, so the two read the same lines
        # a grid has prepared every row's arrays already, to pool its levels
        arrays = _overlay_arrays or {
            side: _map_overlay_arrays(overlay, panel)
            for side, (overlay, panel) in overlays.items()
        }
        levels = _map_levels(contour_levels, arrays.values())
        name, line_units = _contour_caption(item)
        for side, index in (("test", 0), ("reference", 1)):
            if side not in overlays:
                continue
            panel = overlays[side][1]
            panels[index] = _over(
                panels[index],
                _map_line_layers(
                    arrays[side],
                    levels,
                    panel,
                    tiles=tiles,
                    geo=geo,
                    style=style,
                    name=name,
                    units=line_units,
                    label_size=_contour_label_size(
                        panel,
                        font_scale=font_scale,
                        width_px=PANEL_WIDTH_PX,
                        canvas_factor=factor,
                        geo=True,
                    ),
                ),
            )
    for overlay in (coast, outline):
        if overlay is not None:
            panels = [p * overlay for p in panels]
    row = panels[0] + panels[1] + panels[2]
    row = row.opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        row = row.opts(title=str(title))
    return row


def _field_grid(
    items,
    labels=None,
    geo=True,
    shared_axes: bool = True,
    metric_keys=DEFAULT_METRIC_KEYS,
    title: str | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    domain=None,
    hover: bool = True,
    rasterize: bool | str = "auto",
    tiles: str | bool | None = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label_clipped: bool = False,
    shared_limits: bool = False,
    panels: str = "all",
    ncols: int | None = None,
    titles=None,
    contour_levels=None,
    contour_kwargs=None,
    **_,
):
    """One interactive row per comparison, stacked.

    ``shared_axes=True`` (the default) links pan/zoom across *every* panel in the
    grid, not just within a row — meaningful whenever every row shares the same
    geographic domain (the common case: one `compare()` fan-out, one model
    domain), same as `field_grid`'s own `shared_limits` is meaningful only when
    rows share a variable. Set `False` if rows genuinely cover different regions.
    ``title`` sets one overall title above the whole grid, same kwarg as the static
    renderer's ``title=`` (its per-panel ``suptitle_kwargs`` styling has no bokeh
    equivalent, so only the text carries over, not the font/size). Left unset it
    defaults to the rows' shared identity, the same as the static grid — see
    :func:`~ocean_metrics.plot.matplotlib_renderer.grid_suptitle`; ``title=""`` drops it.

    An explicit ``labels=`` titles every row, exactly as the static renderer does;
    without it each row is titled from *its own* sources. Rows in one ``compare()``
    fan-out commonly come from *different* reference sources (nitrate from one WOA
    entry, phosphate from another), so reusing the first row's pair for every row
    would mislabel all but the first.

    Type sizes do **not** shrink with the row count the way the static renderer's do:
    a bokeh ``frame_width`` is fixed rather than a share of a page, so stacking more
    rows makes the page longer instead of making each panel smaller — the thing the
    static scale is compensating for does not happen here. ``font_scale`` still applies.

    ``rasterize`` and ``hover`` pass straight through to every row (see
    :func:`_field_row`); each row's ``rasterize="auto"`` decision is its own, since rows
    can carry different-sized grids. ``coastline_resolution``/``land`` pass through the
    same way (each row builds its own once-made coastline path, from its own extent),
    as does ``robust``. So does ``tiles`` (on by default) — each row resolves its own
    antimeridian/source check independently, appropriate since rows commonly carry
    different reference domains.

    Each row scales its own colours by default, matching the static renderer.
    ``shared_limits=True`` gives every row one sequential scale over *all* rows'
    test and reference (``robust`` applied to the pooled values) and one difference
    range over all rows' differences, same as the static ``field_grid`` — and warns if
    the rows' variables differ, since one scale then means different things per row.

    ``vmin``/``vmax`` pin the test/reference colour scale as in the static renderer's
    :func:`field_facet`; the difference panel keeps its own.

    ``panels="difference"`` draws only each comparison's difference panel -- one per
    comparison, titled by its label, wrapped into ``ncols`` columns on one symmetric
    colour range shared by all of them (``diff_quantile`` of the pooled
    ``|difference|``) -- see the static renderer's ``field_grid``. Every interactive
    panel carries its own colorbar, here all identical.

    ``titles=`` overrides every row's three panel titles by hand -- one flat,
    row-major list (row 0's test/reference/difference, then row 1's, ...), so a
    grid of ``n`` rows takes ``3 * n`` entries. ``None`` at a position keeps
    that panel's own title; the wrong count raises a copy-pasteable
    ``ValueError`` listing the current titles.

    Rows whose item carries ``contour`` draw its lines over their test and reference
    panels (see :func:`_field_row`); the levels are decided **once** for the whole
    grid, from every row's overlays at once, so every row shows the same lines.
    ``panels="difference"`` has no panel to draw them on and refuses them.
    """
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot.matplotlib_renderer import _check_panels

    _check_panels(panels, ncols)
    has_contours = any(it.get("contour") is not None for it in items)
    check_contour_options(
        has_contours=has_contours,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
    )
    # read (and a bad one refused) before the difference-only branch, the order the
    # static renderer checks in, so both refuse the same call the same way
    style = _contour_style(contour_kwargs) if has_contours else None
    if panels == "difference":
        return _difference_grid(
            items,
            sections=False,
            ncols=ncols,
            title=title,
            geo=geo,
            shared_axes=shared_axes,
            font_scale=font_scale,
            size=size,
            zoom=zoom,
            domain=domain,
            hover=hover,
            rasterize=rasterize,
            tiles=tiles,
            coastline_resolution=coastline_resolution,
            land=land,
            robust=robust,
            diff_quantile=diff_quantile,
            colorbar_label_clipped=colorbar_label_clipped,
            titles=titles,
        )
    hv = _extension()
    title = _default_grid_title(items, title)
    row_labels = [labels or it.get("labels") or ("test", "reference") for it in items]

    def _row_auto_titles(it, tl, rl):
        test_title = f"{it.get('row_label')} — {tl}" if it.get("row_label") else str(tl)
        summary = _metrics_summary(it.get("metrics"), metric_keys)
        diff_title = f"difference ({summary})" if summary else "difference"
        return test_title, str(rl), diff_title

    auto_titles = [
        t
        for it, (tl, rl) in zip(items, row_labels)
        for t in _row_auto_titles(it, tl, rl)
    ]
    resolved_titles = _titles.resolve_titles(auto_titles, titles)

    shared: dict[str, tuple[float, float] | None] = {
        "seq_clim": None,
        "div_clim": None,
        "seq_range": None,
        "div_range": None,
    }
    if shared_limits:
        import warnings

        from ocean_metrics.colormaps import is_log

        names = {it.get("standard_name") for it in items}
        if len(names) > 1:
            warnings.warn(
                f"shared_limits=True but rows use different variables "
                f"({sorted(nm for nm in names if nm)}); their ranges/units differ, "
                "so one shared color scale won't mean the same thing on every row.",
                stacklevel=2,
            )
        all_t = [it["aligned"]["test"] for it in items]
        all_r = [it["aligned"]["reference"] for it in items]
        all_d = [it["aligned"]["difference"] for it in items]
        log = is_log(items[0].get("standard_name"), statistic_of(items[0]))
        lo, hi = _variable_limits(
            items[0].get("standard_name"),
            statistic_of(items[0]),
            *all_t,
            *all_r,
            log=log,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        if log:
            lo = max(lo, 1e-6)
        dmax = difference_limit(
            np.concatenate([np.asarray(d).ravel() for d in all_d]),
            resolve_diff_quantile(diff_quantile, robust),
        )
        shared = {
            "seq_clim": (lo, hi),
            "div_clim": (-dmax, dmax),
            "seq_range": _data_range(*all_t, *all_r, log=log),
            "div_range": _data_range(*all_d),
        }

    # every row's overlays prepared once, the lines' levels pooled over all of them,
    # and both handed to the rows with the style read above
    row_arrays = [
        {
            side: _map_overlay_arrays(overlay, panel)
            for side, (overlay, panel) in _row_overlays(
                it, it["aligned"]["test"], it["aligned"]["reference"]
            ).items()
        }
        for it in items
    ]
    levels = None
    if has_contours:
        levels = _map_levels(
            contour_levels, [a for arrays in row_arrays for a in arrays.values()]
        )

    rows = [
        _field_row(
            it,
            labels=row_labels[i],
            geo=geo,
            shared_axes=shared_axes,
            metric_keys=metric_keys,
            row_label=it.get("row_label"),
            font_scale=font_scale,
            size=size,
            zoom=zoom,
            domain=domain,
            hover=hover,
            rasterize=rasterize,
            tiles=tiles,
            coastline_resolution=coastline_resolution,
            land=land,
            robust=robust,
            diff_quantile=diff_quantile,
            vmin=vmin,
            vmax=vmax,
            colorbar_label_clipped=colorbar_label_clipped,
            titles=resolved_titles[i * 3 : i * 3 + 3],
            contour_levels=levels if it.get("contour") is not None else None,
            contour_kwargs=style if it.get("contour") is not None else None,
            _overlay_arrays=row_arrays[i] or None,
            **shared,
        )
        for i, it in enumerate(items)
    ]
    layout = rows[0]
    for extra in rows[1:]:
        layout = layout + extra
    layout = layout.cols(3).opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        layout = layout.opts(title=str(title))
    return layout


def _difference_grid(
    items,
    *,
    sections: bool,
    ncols: int | None = None,
    title: str | None = None,
    geo=True,
    shared_axes: bool = True,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    domain=None,
    hover: bool = True,
    rasterize: bool | str = "auto",
    tiles: str | bool | None = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    diff_quantile: float | None = None,
    colorbar_label_clipped: bool = False,
    titles=None,
    mark: str | None = None,
    fill_levels=None,
    section_x: str = "auto",
):
    """Only the difference panel of each comparison, on one shared symmetric scale.

    The interactive twin of the static renderer's ``_difference_grid``
    (``panels="difference"``): one linked panel per item, titled by its label, laid out
    ``.cols(ncols)`` (default: :func:`~ocean_metrics.plot.typography.facet_layout`'s
    choice), every panel on the one range ``diff_quantile`` of the pooled
    ``|difference|`` spans. Each panel draws its own colorbar, all identical.
    """
    import warnings

    from ocean_metrics import _stacklevel
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot.matplotlib_renderer import _aspect_of, grid_suptitle
    from ocean_metrics.plot.typography import SECTION_ASPECT, facet_layout

    hv = _extension()
    factor = _canvas_factor(size, zoom)
    if not sections:
        # a difference has no isolines of its own; a section grid keeps its own
        # behavior here (see _section_row_grid)
        refuse_difference_contours(any(it.get("contour") is not None for it in items))
    n = len(items)
    if title is None:
        title = grid_suptitle(items)
    if sections:
        from ocean_metrics.plot.section import (
            difference_fill_levels,
            prepare_section_row,
        )

        prepared = [prepare_section_row(it["aligned"], section_x) for it in items]
        diffs = [values["difference"] for values, _ in prepared]
        aspect = SECTION_ASPECT
    else:
        diffs = [it["aligned"]["difference"] for it in items]
        aspect = _aspect_of(diffs[0])
    names = {it.get("standard_name") for it in items}
    if len(names) > 1:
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
    units = f"test − reference {units_text(items[0].get('units'), statistic)}".strip()
    dmax = difference_limit(
        np.concatenate([np.asarray(d).ravel() for d in diffs]),
        resolve_diff_quantile(diff_quantile, robust),
    )
    clim = (-dmax, dmax)
    data_range = _data_range(*diffs)
    if ncols is None:
        ncols, _nrows = facet_layout(n, aspect, canvas=resolve_canvas(size, zoom))
    ncols = max(int(ncols), 1)
    resolved = _titles.resolve_titles(
        [it.get("row_label") or it.get("label") or "difference" for it in items],
        titles,
    )

    panels = []
    if sections:
        mark, _style = _section_options(
            has_contours=False,
            mark=mark,
            contour_levels=None,
            contour_kwargs=None,
            fill_levels=fill_levels,
            section_x=section_x,
        )
        # linked by dimension name: panels whose x differs get their own, as the rows of
        # _section_row_grid do
        signatures = [
            (
                g.x_name,
                float(np.nanmin(v["difference"][g.x_name])),
                float(np.nanmax(v["difference"][g.x_name])),
            )
            for v, g in prepared
        ]
        distinct = list(dict.fromkeys(signatures))
        for i, (values, geometry) in enumerate(prepared):
            d, x_name = values["difference"], geometry.x_name
            if len(distinct) > 1:
                alias = f"{x_name}_{distinct.index(signatures[i])}"
                renamed = d.rename({x_name: alias})
                d = renamed.assign_coords(
                    {alias: renamed[alias].assign_attrs(long_name=x_name)}
                )
                x_name = alias
            panels.append(
                _section_panel(
                    d,
                    mark=mark,
                    fill_levels=difference_fill_levels(fill_levels),
                    title=resolved[i],
                    cmap=div,
                    clim=clim,
                    units=units,
                    statistic=statistic,
                    data_range=data_range,
                    geo=False,
                    x=x_name,
                    y=geometry.y_name,
                    aspect=SECTION_ASPECT,
                    x_trim=geometry.x_trim,
                    invert_y=True,
                    bgcolor="#d9d9d9",
                    axis_labels=(geometry.x_label, geometry.y_label),
                    font_scale=font_scale,
                    canvas_factor=factor,
                    hover=hover,
                    rasterize=_should_rasterize(d, rasterize),
                    label_clipped=colorbar_label_clipped,
                )
            )
    else:
        tiles = _tiles_for(_check_tiles(tiles), *diffs)
        coast = _offline_coastline(
            *diffs,
            geo=geo,
            tiles=tiles,
            land=land,
            coastline_resolution=coastline_resolution,
        )
        for i, d in enumerate(diffs):
            panel = _quadmesh(
                d,
                title=resolved[i],
                cmap=div,
                clim=clim,
                data_range=data_range,
                units=units,
                statistic=statistic,
                geo=geo,
                font_scale=font_scale,
                canvas_factor=factor,
                hover=hover,
                rasterize=_should_rasterize(d, rasterize),
                tiles=tiles,
                label_clipped=colorbar_label_clipped,
            )
            outline = _domain_overlay(domain, d, geo=geo, tiles=tiles)
            for overlay in (coast, outline):
                if overlay is not None:
                    panel = panel * overlay
            panels.append(panel)
    if n == 1:
        single = panels[0]
        return single.opts(title=str(title)) if title else single
    layout = panels[0]
    for extra in panels[1:]:
        layout = layout + extra
    layout = layout.cols(ncols).opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        layout = layout.opts(title=str(title))
    return layout


def _default_grid_title(items, title):
    """The grid's overall title, defaulted to the rows' shared identity when unset.

    Kept identical to the static renderer's default (:func:`grid_suptitle`) so a stacked
    comparison names the same shared variable · depth · time in both, and only when the
    caller named none — ``title=""`` still suppresses it.
    """
    from ocean_metrics.plot.matplotlib_renderer import grid_suptitle

    return grid_suptitle(items) if title is None else title


def _field_facet(
    item: dict[str, Any],
    geo=True,
    shared_axes: bool = True,
    title: str | None = None,
    ncols: int | None = None,
    shared_limits: bool = False,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    domain=None,
    hover: bool = True,
    rasterize: bool | str = "auto",
    tiles: str | bool | None = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    colorbar_label_clipped: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles=None,
    location_items=None,
    legend: bool | str = True,
    marker_size: float = 9.0,
    colors=None,
    contour_levels=None,
    contour_kwargs=None,
    **_,
):
    """One interactive map per value of the facet axis: a field over time, in order.

    The interactive twin of :func:`ocean_metrics.plot.matplotlib_renderer.field_facet`,
    and the same two commitments hold. Every panel shares one colour scale, because
    the panels are one quantity at different times and per-panel scaling would hide
    exactly the change the figure exists to show. Panel titles come from the facet
    coordinate through the shared :func:`~ocean_metrics.plot.matplotlib_renderer.
    facet_labels`, so a consecutive-month figure says ``Jan 2012`` here too and cannot
    be mistaken for the climatology that says ``Jan`` — and three days of one January
    say ``2013-01-16`` here too rather than repeating a month three times. The layout's
    own title defaults to the variable, depth and (if collapsed to one instant) time,
    from the shared :func:`~ocean_metrics.plot.matplotlib_renderer.field_suptitle`, so the
    two renderers name the same field the same way; ``title=""`` drops it.

    The column count also comes from the shared
    :func:`~ocean_metrics.plot.typography.facet_layout`, so the two renderers arrange the
    same panels the same way. Its page-fitting argument is weaker here — a bokeh layout
    grows a scrollbar rather than a smaller panel — but a plot that rearranges itself
    when you switch renderer is not the same plot drawn interactively.

    With a second facet axis (``row_dim``, a depth) the grid is fixed at levels by
    periods and each row keeps its own colour range, as it does statically. The level
    joins each panel's title rather than sitting rotated at the row's left edge, bokeh
    having no equivalent of that floating text — the same substitution
    :func:`_field_row` makes for a field grid's ``row_label``.

    ``rasterize="auto"`` (the default, see :func:`_should_rasterize`) decides once, from
    one panel's worth of cells, whether every panel ships an image instead of the raw
    mesh — the fix for the same per-cell Python loop :func:`_field_row` avoids, since a
    facet grid draws just as many curvilinear panels as it has frames.

    ``tiles`` puts a web basemap under every panel, on by default here as it is for a
    movie (see :func:`_facet_movie`) — a still map benefits from the same real
    coastline and terrain where the field is masked, and a notebook reading one
    interactively is already on the web. Pass a source name (``"EsriOceanBase"``,
    ``"EsriTerrain"``, any :mod:`geoviews.tile_sources` entry) or ``tiles=False`` for
    the offline Natural Earth coastline instead — see :func:`_offline_coastline` and
    :func:`_tiles_for` for when a domain straddling the antimeridian downgrades to the
    coastline regardless.

    ``coastline_resolution``/``land`` pick the coastline dataset and its visibility for
    every panel — see :mod:`ocean_metrics.plot.coastline` and :func:`_offline_coastline`,
    which builds the one outline path that every panel of the facet shares.

    ``robust`` means what it does in :func:`~ocean_metrics.plot.matplotlib_renderer
    ._limits` — see the static renderer's ``field_facet`` docstring. ``vmin``/``vmax``
    pin an exact colour range instead — applied to every row alike — and override
    ``robust`` wherever either end is given.

    ``titles=`` overrides the drawn panel titles by hand, one string per panel in
    row-major order. Note this differs in length from the static renderer's own
    ``titles=`` with a ``row_dim``: the static grid only titles its top row (the
    level joins a rotated row label instead), while every panel here carries its
    own title (bokeh has no rotated label, so the level is folded into it) --
    ``nrows * ncols`` entries here against ``ncols`` there. ``None`` at a
    position keeps that panel's own title; the wrong count raises a
    copy-pasteable ``ValueError`` listing the current titles.

    ``location_items`` draws :mod:`ocean_metrics.plot.locations`-family items over every
    panel (see :func:`_location_elements`); ``legend`` keys them on the first panel
    only (``legend="annotate"`` instead writes each labelled selection's name beside its
    shape on *every* panel, keying only the unlabelled groups, and only if any
    remain; see :func:`_location_elements`), and they are context rather than data --
    a station outside the field does not
    widen the map. ``colors`` recolours the legend groups they draw (see
    :func:`~ocean_metrics.plot.locations.legend_groups`) and is ignored without
    ``location_items``, as ``marker_size`` and ``legend`` are.

    An item carrying ``contour`` -- a map standing on the same facet axes as the field,
    see :mod:`ocean_metrics._overlay` -- draws its lines over every panel: each panel's
    own slice of the overlay, picked by the same position as the panel's own. The
    overlay may sit on a different grid; the lines live in longitude and latitude
    (:func:`_map_line_layers`). ``contour_levels`` and ``contour_kwargs`` are as for a
    section, the levels decided **once** from every panel's overlay so all panels show
    the same lines.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot.matplotlib_renderer import (
        _TIME_NOT_GIVEN,
        facet_labels,
        field_suptitle,
    )
    from ocean_metrics.plot.typography import facet_layout

    hv = _extension()
    factor = _canvas_factor(size, zoom)
    field = item["field"]
    facet_dim = item.get("facet_dim")
    row_dim = item.get("row_dim")
    for name, value in (("facet_dim", facet_dim), ("row_dim", row_dim)):
        if value is not None and value not in field.dims:
            raise ValueError(
                f"{name} {value!r} is not a dimension of the field ({list(field.dims)})"
            )
    raw_contour = item.get("contour")
    check_contour_options(
        has_contours=raw_contour is not None,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
    )
    style = _contour_style(contour_kwargs) if raw_contour is not None else None
    # resolved once for the whole facet -- every panel shares the same grid, so one
    # antimeridian/source check covers them all (see _tiles_for/_check_tiles)
    tiles = _tiles_for(_check_tiles(tiles), field)
    n = int(field.sizes[facet_dim]) if facet_dim else 1
    nrows = int(field.sizes[row_dim]) if row_dim else 1
    statistic = statistic_of(item)
    units = units_text(item.get("units"), statistic)
    standard_name = item.get("standard_name")
    title = (
        field_suptitle(
            field,
            standard_name=standard_name,
            depth=item.get("depth"),
            label=item.get("label"),
            facet_dim=facet_dim,
            row_dim=row_dim,
            # See the static field_facet's own equivalent comment: an item with
            # no "time" key at all still gets field_suptitle's coordinate-derived
            # default; one that names it (even as None) overrides it.
            time=item.get("time", _TIME_NOT_GIVEN),
        )
        if title is None
        else title
    )
    seq, _div = cmaps_for(standard_name, statistic=statistic)
    log = is_log(standard_name, statistic)
    # every panel shares one grid, so one once-built coastline serves them all
    coast = _offline_coastline(
        field,
        geo=geo,
        tiles=tiles,
        land=land,
        coastline_resolution=coastline_resolution,
    )
    outline = _domain_overlay(domain, field, geo=geo, tiles=tiles)
    loc_xform = _overlay_xform(field, tiles, geo=geo)
    loc_font_size = None
    if location_items:
        loc_font_size = _panel_geometry(
            field.isel({d: 0 for d in (facet_dim, row_dim) if d}),
            font_scale=font_scale,
            canvas_factor=factor,
        )[2]["legend"]
    # one panel's worth of cells, not the whole faceted field, which would overcount by
    # the number of panels and rasterize a grid whose individual maps are small
    one_panel = field.isel({d: 0 for d in (facet_dim, row_dim) if d})
    raster = _should_rasterize(one_panel, rasterize)

    def _clim(sub):
        lo, hi = _variable_limits(
            standard_name, statistic, sub, log=log, robust=robust, vmin=vmin, vmax=vmax
        )
        return (max(lo, 1e-6) if log else lo, hi)

    # One scale per row when the rows are levels, matching the static renderer: depths
    # have unrelated ranges, and one scale across them flattens the shallow rows.
    per_row = row_dim is not None and not shared_limits
    clims = [
        _clim(field.isel({row_dim: r})) if per_row else _clim(field)
        for r in range(nrows)
    ]
    ranges = [
        _data_range(field.isel({row_dim: r}) if per_row else field, log=log)
        for r in range(nrows)
    ]

    labels = (
        facet_labels(field[facet_dim])
        if facet_dim and facet_dim in field.coords
        else [""] * n
    )
    row_labels = (
        facet_labels(field[row_dim])
        if row_dim and row_dim in field.coords
        else [""] * nrows
    )
    if row_dim is not None:
        ncols = n
    elif ncols is None:
        ncols, _nrows = facet_layout(
            n, _aspect_of(field), canvas=resolve_canvas(size, zoom)
        )
    ncols = max(int(ncols), 1)

    width = ncols if row_dim is not None else n
    coords = [(row, col) for row in range(nrows) for col in range(width)]

    def _auto_title(row, col):
        if row_dim is not None:
            # bokeh has no rotated row label, so the level joins the panel's own
            # title -- the same move _field_row makes for a field grid's row_label
            return f"{row_labels[row]} — {labels[col]}"
        return str(labels[col])

    resolved_titles = _titles.resolve_titles(
        [_auto_title(row, col) for row, col in coords], titles
    )

    def _pick(da, row, col):
        """``da``'s own slice for the panel at ``(row, col)``."""
        return (
            da.isel({row_dim: row, facet_dim: col})
            if row_dim is not None
            else da.isel({facet_dim: col})
            if facet_dim
            else da
        )

    # each panel's own slice of the overlay, picked by the position its field's was; the
    # levels are decided once across all of them
    overlay_arrays: dict[tuple[int, int], Any] = {}
    levels: tuple[float, ...] = ()
    if raw_contour is not None:
        from ocean_metrics.plot.map_contours import check_map_overlay

        check_map_overlay(raw_contour, field)
        overlay_arrays = {
            (row, col): _map_overlay_arrays(
                _pick(raw_contour, row, col), _pick(field, row, col)
            )
            for row, col in coords
        }
        levels = _map_levels(contour_levels, overlay_arrays.values())
        line_name, line_units = _contour_caption(item)
        line_label_size = _contour_label_size(
            one_panel,
            font_scale=font_scale,
            width_px=PANEL_WIDTH_PX,
            canvas_factor=factor,
            geo=True,
        )

    def _panel(row, col, panel_title):
        sub = _pick(field, row, col)
        mesh = _quadmesh(
            sub,
            title=panel_title,
            cmap=seq,
            clim=clims[row],
            data_range=ranges[row],
            units=units,
            statistic=statistic,
            geo=geo,
            log=log,
            font_scale=font_scale,
            canvas_factor=factor,
            hover=hover,
            rasterize=raster,
            tiles=tiles,
            label_clipped=colorbar_label_clipped,
        )
        panel = mesh
        if raw_contour is not None:
            panel = _over(
                panel,
                _map_line_layers(
                    overlay_arrays[(row, col)],
                    levels,
                    sub,
                    tiles=tiles,
                    geo=geo,
                    style=style,
                    name=line_name,
                    units=line_units,
                    label_size=line_label_size,
                ),
            )
        for overlay in (coast, outline):
            if overlay is not None:
                panel = panel * overlay
        if location_items:
            keyed = (row, col) == (0, 0)
            for element in _location_elements(
                location_items,
                xform=loc_xform,
                marker_size=marker_size,
                colors=colors,
                legend=legend,
                font_size=loc_font_size,
                key=keyed,
            ):
                panel = panel * element
            if keyed and _location_legend_entries(location_items, colors, legend):
                panel = panel.opts(legend_position="right")
        return panel

    panels = [
        _panel(row, col, panel_title)
        for (row, col), panel_title in zip(coords, resolved_titles, strict=True)
    ]
    if len(panels) == 1:
        # A lone panel is an Overlay, which has no .cols() -- and stays a plain
        # pannable overlay rather than gaining a one-element Layout's chrome, the
        # same choice a single frame of _facet_movie/_field_movie makes.
        single = panels[0]
        if title:
            panel_label = resolved_titles[0]
            text = f"{title} — {panel_label}" if panel_label else str(title)
            single = single.opts(title=text)
        return single
    layout = panels[0]
    for extra in panels[1:]:
        layout = layout + extra
    if len(panels) > 1:
        layout = layout.cols(ncols).opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        layout = layout.opts(title=str(title))
    return layout


def _section(
    item: dict[str, Any],
    title: str | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    robust: bool | float = False,
    colorbar_label_clipped: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    clim: tuple[float, float] | None = None,
    data_range: tuple[float, float] | None = None,
    mark: str | None = None,
    fill_levels=None,
    contour_levels=None,
    contour_kwargs=None,
    section_x: str = "auto",
    **_,
):
    """One interactive vertical section: depth against along-path distance.

    The interactive twin of
    :func:`ocean_metrics.plot.matplotlib_renderer.section`. Draws through the same
    :func:`~ocean_metrics.plot.section.prepare_section` the static renderer calls, so
    the two cannot disagree about which axis is depth, which sign it reads
    positive, or what the along-path axis is labelled — and through the same
    :func:`_quadmesh` every geographic family draws through, just with ``geo=False``
    (no tiles, no coastline, no cartopy projection: a section is not a map) and its
    non-geographic options (``aspect``, ``invert_y``, ``bgcolor``) instead.

    ``robust`` means what it does in :func:`~ocean_metrics.plot.matplotlib_renderer
    ._limits` — see the static renderer's ``section`` docstring. ``vmin``/``vmax``
    pin an exact colour range instead, overriding ``robust`` wherever either end is
    given. ``clim``/``data_range``, if given, are a colour range and the extent of the
    data it answers for, computed across several panels by a caller
    (:func:`_section_grid`'s shared scale) -- they replace this panel's own.

    ``mark="pcolormesh"`` (default) draws coloured cells; ``"contourf"`` draws smooth
    filled bands instead (:func:`_banded_fill`) cut at
    :func:`~ocean_metrics.plot.section.fill_edges` of the colour range -- ``fill_levels``
    says where (an int for about that many bands, a list for exactly those edges) and is
    refused with the cell mark. An item carrying ``contour`` -- a second variable on
    this section's own mesh, see :mod:`ocean_metrics._overlay` -- is drawn over the fill
    as black lines labelled with their level (:func:`_line_layers`), at
    ``contour_levels`` (``True`` or unset: about six round values; an int; a list) and
    styled by ``contour_kwargs`` (``colors``, ``linewidths``, ``linestyles``, ``fmt``,
    ``labels=False``; any other key is static-only and warns). An overlay on a
    different mesh is refused, never regridded.

    ``section_x`` (``"auto"``, ``"distance"``, ``"lon"``, ``"lat"``) is handed to
    :func:`~ocean_metrics.plot.section.prepare_section` and decides what runs along the
    x axis -- see the static renderer's ``section``.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot.matplotlib_renderer import suptitle_text
    from ocean_metrics.plot.section import prepare_section
    from ocean_metrics.plot.typography import SECTION_ASPECT

    raw = item.get("contour")
    mark, style = _section_options(
        has_contours=raw is not None,
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )
    _extension()
    factor = _canvas_factor(size, zoom)
    field, geometry = prepare_section(item["field"], section_x)
    statistic = statistic_of(item)
    units = units_text(item.get("units"), statistic)
    standard_name = item.get("standard_name")
    if title is None:
        title = suptitle_text(
            standard_name,
            (item.get("depth"), geometry.path_note),
            label=item.get("label"),
        )
    seq, _div = cmaps_for(standard_name, statistic=statistic)
    log = is_log(standard_name, statistic)
    if clim is None:
        lo, hi = _variable_limits(
            standard_name,
            statistic,
            field,
            log=log,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        if log:
            lo = max(lo, 1e-6)
        clim = (lo, hi)
    raster = _should_rasterize(field, rasterize)

    lines = ()
    if raw is not None:
        overlay = prepare_overlay(raw, field, section_x)
        name, line_units = _contour_caption(item)
        lines = _line_layers(
            overlay,
            _figure_levels(contour_levels, [overlay]),
            x=geometry.x_name,
            y=geometry.y_name,
            style=style,
            name=name,
            units=line_units,
            label_size=_contour_label_size(
                field,
                font_scale=font_scale,
                width_px=SOLO_PANEL_WIDTH_PX,
                canvas_factor=factor,
            ),
        )

    return _section_panel(
        field,
        mark=mark,
        fill_levels=fill_levels,
        lines=lines,
        title=title,
        cmap=seq,
        clim=clim,
        data_range=data_range,
        units=units,
        statistic=statistic,
        geo=False,
        log=log,
        font_scale=font_scale,
        canvas_factor=factor,
        width_px=SOLO_PANEL_WIDTH_PX,
        axis_labels=(geometry.x_label, geometry.y_label),
        hover=hover,
        rasterize=raster,
        x=geometry.x_name,
        y=geometry.y_name,
        aspect=SECTION_ASPECT,
        x_trim=geometry.x_trim,
        invert_y=True,
        bgcolor="#d9d9d9",
        label_clipped=colorbar_label_clipped,
    )


def _cross(
    items: list[dict[str, Any]],
    orientation: str = "vertical",
    title: str | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    robust: bool | float = False,
    colorbar_label_clipped: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles=None,
    section_x: str = "auto",
    **_,
):
    """Two interactive vertical sections through one point, one per grid direction.

    The interactive twin of
    :func:`ocean_metrics.plot.matplotlib_renderer.cross`: each panel draws
    through :func:`_section` itself (its own docstring covers the shared
    :func:`~ocean_metrics.plot.section.prepare_section` conventions), so a
    ``cross`` panel here and its static counterpart cannot disagree about axis
    conventions or per-panel titling (each item's own ``label`` -- which grid
    dimension it holds fixed -- plus its own ``path_note``, exactly as
    :func:`_section` already titles a lone panel). Laid out as a holoviews
    ``Layout`` of the two, one column (``orientation="vertical"``, the
    default, stacked) or two (``"horizontal"``, side by side) -- unlike
    :func:`cross`, there is no shared colour scale to compute here: each panel
    already gets its own from :func:`_section`, close enough for the same
    variable that a second pass to force them identical is not worth bokeh's
    own per-panel colorbar convention.

    ``titles=`` overrides the two panel titles by hand, in ``items`` order --
    ``None`` at a position keeps that panel's own (``label`` + ``path_note``)
    title; the wrong count raises a copy-pasteable ``ValueError`` listing the
    current titles.

    ``vmin``/``vmax`` pin an exact colour range, passed through to both panels'
    own :func:`_section` call -- overriding ``robust`` wherever either end is given
    and, unlike the plain data-derived default, genuinely shared between them.

    ``section_x`` is :func:`_section`'s, applied to each panel on its own.
    """
    hv = _extension()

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

    from ocean_metrics.plot import _titles
    from ocean_metrics.plot.matplotlib_renderer import suptitle_text
    from ocean_metrics.plot.section import prepare_section

    if title is None:
        title = suptitle_text(items[0].get("standard_name"), (items[0].get("depth"),))

    auto_titles = [
        suptitle_text(
            item.get("standard_name"),
            (
                item.get("depth"),
                prepare_section(item["field"], section_x)[1].path_note,
            ),
            label=item.get("label"),
        )
        for item in items
    ]
    resolved_titles = _titles.resolve_titles(auto_titles, titles)

    panels = [
        _section(
            item,
            title=panel_title,
            font_scale=font_scale,
            size=size,
            zoom=zoom,
            hover=hover,
            rasterize=rasterize,
            robust=robust,
            colorbar_label_clipped=colorbar_label_clipped,
            vmin=vmin,
            vmax=vmax,
            section_x=section_x,
        )
        for item, panel_title in zip(items, resolved_titles, strict=True)
    ]
    layout = (panels[0] + panels[1]).cols(1 if orientation == "vertical" else 2)
    layout = layout.opts(hv.opts.Layout(shared_axes=False))
    if title:
        layout = layout.opts(title=str(title))
    return layout


def _section_grid(
    items: list[dict[str, Any]],
    title: str | None = None,
    rows: str | None = None,
    cols: str | None = None,
    ncols: int | None = None,
    nrows: int | None = None,
    shared_limits: bool | str | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    robust: bool | float = False,
    colorbar_label_clipped: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles=None,
    mark: str | None = None,
    fill_levels=None,
    contour_levels=None,
    contour_kwargs=None,
    section_x: str = "auto",
    **_,
):
    """Several interactive vertical sections -- one panel per item -- in one layout.

    The interactive twin of
    :func:`ocean_metrics.plot.matplotlib_renderer.section_grid` -- see its docstring for
    what it mirrors. The grid's shape (a single column by default, ``ncols=``/
    ``nrows=`` to wrap, ``rows=``/``cols=`` to facet on ``variable``/``source``), its
    titles and its shared-identity suptitle all come from the very same
    :func:`~ocean_metrics.plot.matplotlib_renderer.section_grid_layout`, and the colour
    scale groups from :func:`~ocean_metrics.plot.matplotlib_renderer
    .section_limit_groups` (``shared_limits=None``: one common scale when every item
    is the same variable in the same units, a scale per panel otherwise), so the two
    renderers cannot arrange or title the same panels differently. Every panel draws
    through :func:`_section` itself, so the axis conventions (positive-down depth,
    inverted y, grey off-domain background) are the single panel's. A blank cell of a
    faceted grid draws as ``hv.Empty()``.

    Bokeh attaches a colorbar to each plot, so a shared scale here is one *range*
    imposed on every panel's own bar rather than the single bar the static renderer
    draws -- the panels read identically, the bars just repeat.

    **No axis is linked between panels** (``shared_axes=False``): what runs along x is
    each panel's own -- kilometres along a transect, degrees along a meridional slab --
    so panning one has no business moving another.

    ``vmin``/``vmax`` pin an exact range for every panel/group, overriding ``robust``.
    ``titles=`` overrides each panel's title by hand (one per item, or one per grid
    cell faceted); see the static renderer's ``section_grid``.

    ``mark``/``fill_levels``/``section_x`` are :func:`_section`'s (each panel picks its
    own x axis under ``"auto"``). Items carrying a ``contour``
    overlay draw its lines over their own panel; the lines' levels are decided **once**
    for the whole grid, from every overlay at once, so every panel shows the same
    isotherms.
    """
    hv = _extension()

    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot.matplotlib_renderer import (
        section_grid_layout,
        section_limit_groups,
    )
    from ocean_metrics.plot.section import prepare_section

    if not items:
        raise ValueError("section_grid needs at least one section, got none")
    mark, style = _section_options(
        has_contours=any(item.get("contour") is not None for item in items),
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )
    prepared = [prepare_section(item["field"], section_x) for item in items]
    prepared_of = {id(item): p for item, p in zip(items, prepared, strict=True)}
    # the lines' levels and style, read once for the grid and handed to every panel
    levels = None
    overlays = [
        prepare_overlay(item["contour"], prepared_of[id(item)][0], section_x)
        for item in items
        if item.get("contour") is not None
    ]
    if overlays:
        levels = _figure_levels(contour_levels, overlays)
    _grid_nrows, grid_ncols, cell_items, drawn, panel_titles, auto_suptitle = (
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

    clims: dict[int, tuple[float, float]] = {}
    reaches: dict[int, tuple[float, float]] = {}
    groups = section_limit_groups([item for _, item in drawn], shared_limits)
    if groups is not None:
        for group in groups:
            members = [drawn[g] for g in group]
            first = members[0][1]
            log = is_log(first.get("standard_name"), statistic_of(first))
            fields = [prepared_of[id(item)][0] for _, item in members]
            lo, hi = _variable_limits(
                first.get("standard_name"),
                statistic_of(first),
                *fields,
                log=log,
                robust=robust,
                vmin=vmin,
                vmax=vmax,
            )
            if log:
                lo = max(lo, 1e-6)
            reach = _data_range(*fields, log=log)
            for i, _ in members:
                clims[i] = (lo, hi)
                reaches[i] = reach

    plots: list[Any] = []
    for i, item in enumerate(cell_items):
        if item is None:
            plots.append(hv.Empty())
            continue
        plots.append(
            _section(
                item,
                title=panel_titles[i],
                font_scale=font_scale,
                size=size,
                zoom=zoom,
                hover=hover,
                rasterize=rasterize,
                robust=robust,
                colorbar_label_clipped=colorbar_label_clipped,
                vmin=vmin,
                vmax=vmax,
                clim=clims.get(i),
                data_range=reaches.get(i),
                mark=mark,
                fill_levels=fill_levels,
                contour_levels=levels if item.get("contour") is not None else None,
                contour_kwargs=style if item.get("contour") is not None else None,
                section_x=section_x,
            )
        )
    out = hv.Layout(plots).cols(grid_ncols).opts(hv.opts.Layout(shared_axes=False))
    return out.opts(title=title or "")


def _time_depth(
    item: dict[str, Any],
    title: str | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    mark: str | None = None,
    clim: tuple[float, float] | None = None,
    data_range: tuple[float, float] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    robust: bool | float = False,
    colorbar_label_clipped: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    **_,
):
    """One interactive ``time_depth`` panel: depth against time, at one place.

    The interactive twin of
    :func:`ocean_metrics.plot.matplotlib_renderer.time_depth`. Draws through the same
    :func:`~ocean_metrics.plot.time_depth.prepare_time_depth` the static renderer
    calls, so the two cannot disagree about which axis is depth, which sign it
    reads positive, or what the title says about place and period.

    ``mark`` defaults the same way the static renderer does (see
    :func:`ocean_metrics.plot.time_depth.default_mark`): ``"pcolormesh"`` draws
    through the same :func:`_quadmesh` every geographic family draws through
    (``geo=False``, no tiles/coastline/projection, its non-geographic options
    instead); ``"scatter"`` draws through the same ``hv.Points`` idiom
    :func:`_station_overlay` uses for a skill map's station dots, coloured by
    value here instead of a fixed colour.

    ``clim`` overrides the panel's own colour range -- how
    :func:`_time_depth_grid`'s ``shared_limits=True`` makes every panel share one
    scale instead of each computing its own; when it is not given, ``robust``
    means what it does in :func:`~ocean_metrics.plot.matplotlib_renderer._limits`.
    ``xlim``/``ylim`` likewise override the panel's own time/depth range -- how
    that grid's ``sharex``/``sharey`` link every panel's own axis (there is no
    ``plt.subplots(sharex=, sharey=)`` equivalent here to do it for free).
    ``ylim`` is given ascending (``(shallow, deep)``) like any other holoviews
    range -- ``invert_yaxis=True`` below still flips it to read shallow-at-top the
    same way it flips the unset, autoscaled range.

    ``vmin``/``vmax`` pin an exact colour range for this panel alone, overriding
    ``robust`` wherever either end is given; ``clim`` (the grid's own shared-scale
    plumbing) still wins over both when given. ``data_range`` is likewise the grid's:
    the ``(min, max)`` of everything the shared scale answers for, so the bar marks a
    clipped end when *any* panel in the group runs past it (see :func:`_quadmesh`).
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot.matplotlib_renderer import suptitle_text
    from ocean_metrics.plot.time_depth import default_mark, prepare_time_depth
    from ocean_metrics.plot.typography import SECTION_ASPECT

    _extension()
    factor = _canvas_factor(size, zoom)
    field, geometry = prepare_time_depth(item["field"])
    if mark is None:
        mark = default_mark(field)
    statistic = statistic_of(item)
    units = units_text(item.get("units"), statistic)
    standard_name = item.get("standard_name")
    if title is None:
        title = suptitle_text(
            standard_name,
            (geometry.place_note, geometry.period_note),
            label=item.get("label"),
        )
    seq, _div = cmaps_for(standard_name, statistic=statistic)
    log = is_log(standard_name, statistic)
    lo, hi = (
        clim
        if clim is not None
        else _variable_limits(
            standard_name,
            statistic,
            field,
            log=log,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
    )
    if log:
        lo = max(lo, 1e-6)

    if mark == "scatter":
        import holoviews as hv

        frame = (
            field.to_dataframe(name="value")
            .reset_index()[[geometry.x_name, geometry.y_name, "value"]]
            .dropna()
        )
        w, h, fontsize = _series_geometry(
            font_scale=font_scale, canvas_factor=factor, aspect=SECTION_ASPECT
        )
        points = hv.Points(
            frame, kdims=[geometry.x_name, geometry.y_name], vdims=["value"]
        ).opts(
            title=title,
            xlabel=geometry.x_label,
            ylabel=geometry.y_label,
            color="value",
            cmap=seq,
            clim=(lo, hi),
            logz=log,
            colorbar=True,
            clabel=units,
            size=6,
            line_color="white",
            line_width=0.5,
            tools=["hover"] if hover else [],
            invert_yaxis=True,
            frame_width=w,
            frame_height=h,
            fontsize=fontsize,
        )
        if geometry.x_ticks:
            points = points.opts(xticks=list(geometry.x_ticks))
        if xlim is not None:
            points = points.opts(xlim=xlim)
        if ylim is not None:
            points = points.opts(ylim=ylim)
        return _mark_clipped(
            points,
            (lo, hi),
            data_range if data_range is not None else _data_range(field, log=log),
            log=log,
            label_clipped=colorbar_label_clipped,
        )

    raster = _should_rasterize(field, rasterize)
    mesh = _quadmesh(
        field,
        title=title,
        cmap=seq,
        clim=(lo, hi),
        data_range=data_range,
        units=units,
        statistic=statistic,
        geo=False,
        log=log,
        font_scale=font_scale,
        canvas_factor=factor,
        width_px=SOLO_PANEL_WIDTH_PX,
        axis_labels=(geometry.x_label, geometry.y_label),
        hover=hover,
        rasterize=raster,
        x=geometry.x_name,
        y=geometry.y_name,
        aspect=SECTION_ASPECT,
        invert_y=True,
        bgcolor="#d9d9d9",
        xticks=geometry.x_ticks,
        label_clipped=colorbar_label_clipped,
    )
    # applied on the built element, not folded into _quadmesh's own opts, the same
    # way invert_y is there -- _quadmesh's xlim is documented geo-only (see its
    # caveat above), so a non-geographic mesh like this one sets it after the fact.
    opts = {}
    if xlim is not None:
        opts["xlim"] = xlim
    if ylim is not None:
        opts["ylim"] = ylim
    return mesh.opts(**opts) if opts else mesh


def _time_depth_grid(
    items: list[dict[str, Any]],
    title: str | None = None,
    mark: str | None = None,
    rows: str | None = None,
    cols: str | None = None,
    ncols: int | None = None,
    nrows: int | None = None,
    shared_limits: bool | str = False,
    sharex: bool | str | None = None,
    sharey: bool = False,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    robust: bool | float = False,
    colorbar_label_clipped: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    titles=None,
    **_,
):
    """Stack several interactive ``time_depth`` panels -- one per item.

    The interactive twin of
    :func:`ocean_metrics.plot.matplotlib_renderer.time_depth_grid` -- see its
    docstring for the composition this mirrors: a single stacked column by
    default (``ncols=``/``nrows=`` to wrap instead, ``rows=``/``cols=`` to facet
    into a genuine two-axis grid on ``variable``/``source`` instead), each panel
    its own colour scale unless ``shared_limits=True``/``"variable"``/``"source"``
    pools some or all of them onto one shared range (warning once per group that
    would mix variables), and ``sharex`` sharing (or not) every panel's time axis
    -- see below.

    Every panel draws through :func:`_time_depth` itself, given its own title
    computed by :func:`~ocean_metrics.plot.matplotlib_renderer.time_depth_grid_titles`
    (unfaceted) or :func:`~ocean_metrics.plot._facets.facet_grid_titles` (faceted)
    rather than that function's own standalone variable-naming default -- whichever
    of variable, ``label``, place, and period every panel (or, faceted, every
    panel in one row/column) shares moves up into the ``Layout``'s own title (or
    that row's/column's own first drawn panel) instead, so nothing is named
    twice. A blank grid cell (a facet combination nothing matched) draws as
    ``hv.Empty()``, the same placeholder :func:`_profile` uses for its own
    two-axis facet's blanks.

    Bokeh has no ``plt.subplots(sharex=)`` to link panels the way the static
    renderer does -- ``sharex=None`` (the default share-when-meaningful rule the
    static ``time_depth_grid`` applies) instead computes a shared time range
    (:func:`~ocean_metrics.plot.series.value_span`, the same helper :func:`_series`
    shares its own x with) and bakes it into every panel's own ``xlim``, exactly
    as :func:`_series` does -- one range for the whole grid unfaceted, or, faceted
    into a genuine two-axis grid, one range per row (or column, whichever holds
    one station's own several panels) instead, matching the static renderer's own
    ``sharex="row"``/``"col"``. ``sharex=False`` leaves each panel to its own data
    range instead -- the disjoint-deployment case :func:`time_depth_grid`'s own
    docstring describes.

    ``sharey=False`` (the default) leaves each panel's depth axis to its own
    instrument's range, the same default direction :func:`time_depth_grid` gives
    -- moorings at very different depths each keep the range their own readings
    reach. ``sharey=True`` computes one shared depth range the same way
    (:func:`~ocean_metrics.plot.series.value_span` again) and bakes it into every
    panel's own ``ylim``.

    ``vmin``/``vmax`` pin an exact colour range instead of ``robust`` -- applied to
    every panel/group alike -- wherever either end is given.

    ``titles=`` overrides each panel's own title by hand: one string per item
    in ``items`` order (row-major, matching the panel grid) unfaceted, or --
    faceted with ``rows=``/``cols=`` -- one per *grid cell*, row-major, blanks
    included. ``None`` at a position keeps that panel's own title; the wrong
    count raises a copy-pasteable ``ValueError`` listing the current titles.
    """
    hv = _extension()

    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot._facets import (
        facet_grid_titles,
        one_item_cells,
        resolve_facets,
        resolve_limit_groups,
    )
    from ocean_metrics.plot.matplotlib_renderer import (
        field_title,
        time_depth_grid_titles,
    )
    from ocean_metrics.plot.series import grid_shape, time_values, value_span
    from ocean_metrics.plot.time_depth import prepare_time_depth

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
        # No padding here (unlike the static renderer's plt.subplots, which always
        # needs a full rectangle to hide trailing cells of): holoviews already
        # lays out a ragged last row on its own, and always has -- padding it
        # with hv.Empty() would add real (if invisible) Layout entries where
        # none existed before, changing len(obj) for a plain ncols= wrap that
        # never asked for a facet.
        grid_nrows, grid_ncols = grid_shape(
            n, as_columns=False, ncols=ncols, nrows=nrows
        )
        cell_items = list(items)

    # (grid index, item) for every drawn cell, row-major -- see the identical
    # comment in matplotlib_renderer.time_depth_grid, which this mirrors.
    drawn = [(i, item) for i, item in enumerate(cell_items) if item is not None]
    prepared: dict[int, tuple[Any, Any]] = {
        i: prepare_time_depth(item["field"]) for i, item in drawn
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
        resolved_full = _titles.resolve_titles(drawn_titles, titles)
    if title is None:
        title = auto_suptitle

    limit_groups = resolve_limit_groups([item for _, item in drawn], shared_limits)
    clims: dict[int, tuple[float, float] | None] = {}
    reaches: dict[int, tuple[float, float] | None] = {}
    if limit_groups is not None:
        drawn_indices = [i for i, _ in drawn]
        for group in limit_groups:
            group_indices = [drawn_indices[g] for g in group]
            first = cell_items[group_indices[0]]
            # the group's scale is the first member's, as its reach below already is
            log = is_log(first.get("standard_name"), statistic_of(first))
            span = _variable_limits(
                first.get("standard_name"),
                statistic_of(first),
                *(prepared[i][0] for i in group_indices),
                log=log,
                robust=robust,
                vmin=vmin,
                vmax=vmax,
            )
            reach = _data_range(*(prepared[i][0] for i in group_indices), log=log)
            for i in group_indices:
                clims[i] = span
                reaches[i] = reach

    date_axis_kinds = {prepared[i][1].date_axis for i, _ in drawn}
    if sharex is None:
        if grid_ncols == 1 or grid_nrows == 1:
            sharex = len(date_axis_kinds) == 1
        elif faceted:
            # A genuine two-axis facet grid: share only within whichever axis
            # holds one station's own several panels -- see the identical
            # rule (and rationale) in matplotlib_renderer.time_depth_grid.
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
    xlims: dict[int, tuple[float, float] | None] = {}
    if sharex in ("row", "col"):
        groups_by_key: dict[int, list[int]] = {}
        for i, _ in drawn:
            r, c = divmod(i, grid_ncols)
            key = r if sharex == "row" else c
            groups_by_key.setdefault(key, []).append(i)
        for group_indices in groups_by_key.values():
            span = None
            if prepared[group_indices[0]][1].date_axis:
                # a groupby's integer axis (month/year/...) already aligns
                # across panels with no range to share; only a real date
                # axis needs one computed.
                span = value_span(
                    [
                        time_values(prepared[i][0][prepared[i][1].x_name])
                        for i in group_indices
                    ]
                )
            for i in group_indices:
                xlims[i] = span
    elif sharex:
        span = None
        if drawn and prepared[drawn[0][0]][1].date_axis:
            span = value_span(
                [time_values(prepared[i][0][prepared[i][1].x_name]) for i, _ in drawn]
            )
        for i, _ in drawn:
            xlims[i] = span
    shared_ylim = None
    if sharey:
        shared_ylim = value_span(
            [np.asarray(prepared[i][0][prepared[i][1].y_name]) for i, _ in drawn]
        )

    plots: list[Any] = []
    for i in range(len(cell_items)):
        item = cell_items[i]
        if item is None:
            # An empty cell in a two-axis rows=/cols= grid (see
            # ocean_metrics.plot._facets.one_item_cells) -- holoviews' own
            # explicit "nothing here" placeholder for a Layout cell, matching
            # the static renderer's hidden (but present) axes for the same
            # cell.
            plots.append(hv.Empty())
            continue
        plots.append(
            _time_depth(
                item,
                title=resolved_full[i],
                mark=mark,
                clim=clims.get(i),
                data_range=reaches.get(i),
                xlim=xlims.get(i),
                ylim=shared_ylim,
                font_scale=font_scale,
                size=size,
                zoom=zoom,
                hover=hover,
                rasterize=rasterize,
                robust=robust,
                colorbar_label_clipped=colorbar_label_clipped,
                vmin=vmin,
                vmax=vmax,
            )
        )

    out = hv.Layout(plots).cols(grid_ncols).opts(hv.opts.Layout(shared_axes=False))
    return out.opts(title=title or "")


def _field_map_grid(
    items: list[dict[str, Any]],
    title: str | None = None,
    rows: str | None = None,
    cols: str | None = None,
    ncols: int | None = None,
    shared_axes: bool = True,
    domain=None,
    geo: bool = True,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    tiles: str | bool | None = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label_clipped: bool = False,
    shared_limits: bool | str = False,
    colorbars: str = "panel",
    titles=None,
    contour_levels=None,
    contour_kwargs=None,
    **_,
):
    """One interactive map per item -- several *variables*, not one facet axis.

    The interactive twin of
    :func:`ocean_metrics.plot.matplotlib_renderer.field_map_grid` -- see its docstring
    for the composition this mirrors. Each item (see
    :meth:`ocean_metrics.field.Field._map_item`) is already a single, reduced-to-one-
    instant field, so unlike :func:`_field_facet` there is no facet coordinate
    ordering the panels: each gets its own colour scale, drawn through the same
    :func:`_quadmesh` every geographic family shares, unless ``shared_limits=True``/
    ``"variable"``/``"source"`` pools some or all of them onto one shared range
    instead. Its own title is its variable (:func:`~ocean_metrics.plot
    .matplotlib_renderer.field_title`) rather than a facet label, unfaceted -- faceted
    with ``rows=``/``cols=`` (the same vocabulary and implied-complement rule
    :func:`~ocean_metrics.plot.matplotlib_renderer.time_depth_grid` accepts), the same
    identity instead classifies the same way that function's own faceted titling
    does (:func:`~ocean_metrics.plot._facets.facet_grid_titles`) and a combination
    nothing matched draws as ``hv.Empty()``. ``title`` defaults to whatever the whole
    set shares (:func:`~ocean_metrics.plot.matplotlib_renderer.grid_suptitle`), the
    same as the static renderer, either way.

    The column count comes from the shared
    :func:`~ocean_metrics.plot.typography.map_grid_layout` unfaceted, so the two renderers
    arrange the same panels the same way -- three across (two for a very wide
    domain) however few the panels, these having no inherent order either. Faceted,
    the shape is the facets' own -- ``ncols=`` is then refused, matching the static
    renderer.

    ``tiles`` puts a web basemap under every panel, on by default -- see
    :func:`_field_facet`'s docstring for what it accepts. Resolved once across every
    item's field, since a straddling domain on any one variable would tear the same
    way on its own panel -- see :func:`_tiles_for`. The untiled coastline is built once
    across every item's field too (:func:`_offline_coastline`) and that one path is
    shared by every panel.

    ``robust`` means what it does in :func:`~ocean_metrics.plot.matplotlib_renderer
    ._limits`, applied to each panel's (or, with ``shared_limits=``, that group's
    shared) own scale -- see the static renderer's ``field_map_grid`` docstring.

    ``vmin``/``vmax`` pin the test/reference colour scale as in the static renderer's
    :func:`field_facet`; the difference panel keeps its own.

    ``rows=``/``cols=``/``shared_limits=`` also take ``"depth"`` and ``"statistic"``, as
    in the static renderer; a depth-by-statistic grid titles *every* panel in full
    (``mean · 0 m``) here, since an interactive panel is read alone and bokeh has no
    rotated row label to carry the level. ``colorbars="column"`` is accepted (and
    checked) for parity, but changes nothing: every interactive panel carries its own
    bar, and the bars of a column on one shared scale are identical.

    ``titles=`` overrides each panel's own title by hand: one string per item in
    ``items`` order (row-major, matching the panel grid) unfaceted, or -- faceted with
    ``rows=``/``cols=`` -- one per *grid cell*, row-major, blanks included. ``None`` at
    a position keeps that panel's own auto title; the wrong count raises a
    copy-pasteable ``ValueError`` listing the current titles.

    An item carrying ``contour`` -- one map, see :mod:`ocean_metrics._overlay` -- draws
    its lines over its own panel (:func:`_map_line_layers`); the overlay may sit on a
    different grid. ``contour_levels`` and ``contour_kwargs`` are as for a section, the
    levels decided **once** from every item's overlay so all panels show the same
    lines.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot._facets import (
        facet_grid_titles,
        one_item_cells,
        resolve_facets,
        resolve_limit_groups,
    )
    from ocean_metrics.plot.matplotlib_renderer import grid_suptitle
    from ocean_metrics.plot.typography import map_grid_layout

    hv = _extension()
    factor = _canvas_factor(size, zoom)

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
    has_contours = any(it.get("contour") is not None for it in items)
    check_contour_options(
        has_contours=has_contours,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
    )
    style = _contour_style(contour_kwargs) if has_contours else None
    # resolved once across every item's field -- a straddling domain on any one of
    # them would tear the same way on its own panel (see _tiles_for)
    tiles = _tiles_for(_check_tiles(tiles), *(it["field"] for it in items))
    if title is None:
        title = grid_suptitle(items)

    if faceted:
        cells, row_values, col_values, eff_rows, eff_cols = resolve_facets(
            items, rows, cols, family="a set of maps", extended=True
        )
        margins = {eff_rows, eff_cols} == {"depth", "statistic"}
        cell_items: list[dict[str, Any] | None] = one_item_cells(
            cells, row_values, col_values, family="a set of maps"
        )
        nrows, ncols = len(row_values), len(col_values)
    else:
        margins = False
        if ncols is None:
            ncols, _nrows = map_grid_layout(n, _aspect_of(items[0]["field"]))
        ncols = max(int(ncols), 1)
        nrows = -(-n // ncols)
        cell_items = list(items)

    drawn = [(i, item) for i, item in enumerate(cell_items) if item is not None]
    # one offline coastline for the whole grid, from every item's extent, shared by
    # every panel (None under tiles, which draw the coast themselves)
    coast = _offline_coastline(
        *(it["field"] for it in items),
        geo=geo,
        tiles=tiles,
        land=land,
        coastline_resolution=coastline_resolution,
    )

    if margins:
        cell_titles = [""] * len(cell_items)
        for (i, _), t in zip(
            drawn, _titles.map_panel_titles([item for _, item in drawn]), strict=True
        ):
            cell_titles[i] = t
        resolved_full = _titles.resolve_titles(cell_titles, titles)
    elif faceted:
        components: list[tuple[str | None, ...] | None] = [None] * len(cell_items)
        for i, item in drawn:
            components[i] = _titles.map_title_parts(item)
        _, cell_titles = facet_grid_titles(components, nrows, ncols)
        resolved_full = _titles.resolve_titles(cell_titles, titles)
    else:
        drawn_titles = _titles.map_panel_titles([item for _, item in drawn])
        resolved_full = _titles.resolve_titles(drawn_titles, titles)

    limit_groups = resolve_limit_groups(
        [item for _, item in drawn], shared_limits, extended=True
    )
    if colorbars == "column" and limit_groups is None:
        raise ValueError(
            'colorbars="column" needs every panel of a column on one scale -- '
            'pass shared_limits="statistic" (or "depth" for the transpose).'
        )
    clims: dict[int, tuple[float, float]] = {}
    reaches: dict[int, tuple[float, float] | None] = {}
    if limit_groups is not None:
        drawn_indices = [i for i, _ in drawn]
        for group in limit_groups:
            group_indices = [drawn_indices[g] for g in group]
            fields = [cell_items[i]["field"] for i in group_indices]
            first = cell_items[group_indices[0]]
            # the group's scale is the first member's, as its reach below already is
            log = is_log(first.get("standard_name"), statistic_of(first))
            span = _variable_limits(
                first.get("standard_name"),
                statistic_of(first),
                *fields,
                log=log,
                robust=robust,
                vmin=vmin,
                vmax=vmax,
            )
            # the shared bar answers for the whole group, as the static norm does
            reach = _data_range(*fields, log=log)
            for i in group_indices:
                clims[i] = span
                reaches[i] = reach

    # every item's overlay, put in its own panel's longitude convention, and the lines'
    # levels decided once across all of them
    overlay_arrays = {
        i: _map_overlay_arrays(item["contour"], item["field"])
        for i, item in drawn
        if item.get("contour") is not None
    }
    levels = (
        _map_levels(contour_levels, overlay_arrays.values()) if has_contours else ()
    )

    panels: list[Any] = []
    for i in range(len(cell_items)):
        item = cell_items[i]
        if item is None:
            # An empty cell in a two-axis rows=/cols= grid (see
            # ocean_metrics.plot._facets.one_item_cells) -- holoviews' own
            # explicit "nothing here" placeholder for a Layout cell, matching
            # the static renderer's hidden (but present) axes for the same
            # cell.
            panels.append(hv.Empty())
            continue
        field = item["field"]
        standard_name = item.get("standard_name")
        statistic = statistic_of(item)
        seq, _div = cmaps_for(standard_name, statistic=statistic)
        log = is_log(standard_name, statistic)
        lo, hi = clims.get(i) or _variable_limits(
            standard_name,
            statistic,
            field,
            log=log,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        clim = (max(lo, 1e-6) if log else lo, hi)
        raster = _should_rasterize(field, rasterize)
        mesh = _quadmesh(
            field,
            title=resolved_full[i],
            cmap=seq,
            clim=clim,
            data_range=reaches.get(i),
            units=units_text(item.get("units"), statistic),
            statistic=statistic,
            geo=geo,
            log=log,
            font_scale=font_scale,
            canvas_factor=factor,
            hover=hover,
            rasterize=raster,
            tiles=tiles,
            label_clipped=colorbar_label_clipped,
        )
        if i in overlay_arrays:
            name, line_units = _contour_caption(item)
            mesh = _over(
                mesh,
                _map_line_layers(
                    overlay_arrays[i],
                    levels,
                    field,
                    tiles=tiles,
                    geo=geo,
                    style=style,
                    name=name,
                    units=line_units,
                    label_size=_contour_label_size(
                        field,
                        font_scale=font_scale,
                        width_px=PANEL_WIDTH_PX,
                        canvas_factor=factor,
                        geo=True,
                    ),
                ),
            )
        outline = _domain_overlay(domain, field, geo=geo, tiles=tiles)
        for overlay in (coast, outline):
            if overlay is not None:
                mesh = mesh * overlay
        panels.append(mesh)

    if len(panels) == 1:
        # A lone panel is an Overlay, which has no .cols() -- the same
        # single-item shortcut _field_facet's own lone frame takes.
        single = panels[0]
        if title:
            single = single.opts(title=str(title))
        return single
    layout = panels[0]
    for extra in panels[1:]:
        layout = layout + extra
    layout = layout.cols(ncols).opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        layout = layout.opts(title=str(title))
    return layout


def _section_row(
    item: dict[str, Any],
    labels=("test", "reference"),
    shared_axes: bool = True,
    metric_keys=DEFAULT_METRIC_KEYS,
    title: str | None = None,
    row_label: str | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label_clipped: bool = False,
    seq_clim: tuple[float, float] | None = None,
    div_clim: tuple[float, float] | None = None,
    seq_range: tuple[float, float] | None = None,
    div_range: tuple[float, float] | None = None,
    x_alias: str | None = None,
    titles=None,
    mark: str | None = None,
    fill_levels=None,
    contour_levels=None,
    contour_kwargs=None,
    section_x: str = "auto",
    cast_labels=None,
    seafloor=None,
    cast_fill: bool = False,
    seafloor_kwargs=None,
    cast_kwargs=None,
    **_,
):
    """Test | reference | difference vertical sections, as three linked interactive maps.

    The section counterpart of :func:`_field_row`: the same shared-axes linking and
    the same metrics-folded-into-the-difference-title convention, but drawn through
    :func:`ocean_metrics.plot.section.prepare_section_row` and the same non-geographic
    :func:`_quadmesh` bundle :func:`_section` draws its own single panel through
    (``geo=False``, a section's own axis names/aspect/inverted-y/grey background)
    rather than the geographic one :func:`_field_row` uses.

    A lone section row has no ``row_label`` (bokeh has no rotated left-edge text; a
    stacked grid -- :func:`_section_row_grid` -- folds it into the test panel's title
    instead, the convention :func:`_field_row` and :func:`_time_depth_row` use) and no
    ``domain`` (a section has no map to outline). The title default is owned inside
    this function rather than a grid caller passing one in: it needs the path's own
    endpoints (:attr:`~ocean_metrics.plot.section.SectionGeometry.path_note`), which
    only :func:`~ocean_metrics.plot.section.prepare_section_row` can supply.

    ``vmin``/``vmax`` pin the test/reference colour scale as in the static renderer's
    :func:`field_facet`; the difference panel keeps its own, symmetric about zero and
    spanning ``diff_quantile`` of ``|difference|`` (default 0.98; ``robust`` sets it
    when it is ``None``) -- see the static renderer's ``field_row``.

    ``robust`` means what it does in :func:`~ocean_metrics.plot.matplotlib_renderer
    ._limits` — see the static renderer's ``section_row`` docstring, and is ignored
    once ``seq_clim`` is given. ``seq_clim``/``div_clim``, if given, override this
    row's own colour limits -- how :func:`_section_row_grid`'s ``shared_limits=True``
    makes every row share one scale -- and ``seq_range``/``div_range`` are the
    matching extents of the data those limits answer for, which the clipped-end
    marks on the colour bars are tested against (see :func:`_quadmesh`).

    ``x_alias``, if given, renames this row's along-path coordinate (keeping the
    original name as its label) so that bokeh, which links panels' axes by dimension
    *name*, does not tie this row's x range to a row whose x runs over something else
    -- kilometres along a transect against degrees along a meridian. See
    :func:`_section_row_grid`.

    ``titles=`` overrides the three panel titles by hand -- test, reference,
    difference, in that order -- with ``None`` at a position keeping that
    panel's own title.

    ``mark="contourf"`` fills all three panels as smooth bands (:func:`_banded_fill`),
    the difference panel too, each on its own colour range; ``fill_levels`` is
    :func:`_section`'s. An item's ``contour`` is a ``{"test", "reference"}`` pair: the
    test overlay's lines go over the test panel and the reference's over the reference
    panel, at one set of levels decided from both, and the difference panel gets none --
    a difference of two fields has no isotherm of its own.
    ``section_x`` is :func:`_section`'s; the three panels share the x axis chosen from
    the test lane's path.

    **Cast-built sections.** An item stacked from CTD casts carries ``cast_labels`` (one
    name per along-path column) and ``seafloor`` (the bottom depth along the path); the
    keywords of the same names override the item's. Each is drawn on all three panels
    from one set of marks computed once for the row (:func:`_cast_layers`): a dashed
    line from the surface to each cast's deepest observation with its name just inside
    the top edge, and the seafloor as a filled area *under* the data (a missing cell is
    transparent, so it shows through) with a thin outline over it but under any contour
    lines. With a seafloor the depth axis runs from the surface to the deeper of the
    seafloor and the deepest observation. The mesh stays the only element with a hover.
    A panel with a seafloor draws a cell with no data as white water
    (:data:`~ocean_metrics.plot.section.WATER_COLOR`) rather than the grey of a section
    without one. ``cast_fill=True`` (the item's ``cast_fill``, which the keyword
    overrides) resamples the casts' few columns -- the data and any contour overlay --
    onto a fine x grid for drawing (:func:`~ocean_metrics.plot.section.
    fill_between_casts`), so a deep cast between shallow ones keeps its colour out to
    halfway to its neighbours; the cast marks, the colour limits and the contour levels
    are all still read from the casts' own columns, and the mesh's hover then reads the
    blended values.
    ``cast_kwargs`` (``colors``, ``linestyles``, ``linewidths``; ``labels=False`` for no
    names, ``rotation`` in degrees) and ``seafloor_kwargs`` (``color``/``alpha`` for the
    fill, ``edgecolor``/``linewidth`` for the outline) are the static renderer's own
    keys; others only affect it, and warn. With neither key the panels are unchanged.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot.matplotlib_renderer import suptitle_text
    from ocean_metrics.plot.section import prepare_section_row
    from ocean_metrics.plot.typography import SECTION_ASPECT

    raw = item.get("contour")
    mark, style = _section_options(
        has_contours=raw is not None,
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )
    hv = _extension()
    factor = _canvas_factor(size, zoom)
    values, geometry = prepare_section_row(item["aligned"], section_x)
    if cast_labels is None:
        cast_labels = item.get("cast_labels")
    if seafloor is None:
        seafloor = item.get("seafloor")
    cast_fill = cast_fill or bool(item.get("cast_fill", False))
    # the cast marks and seafloor are placed on the row's own coordinates, so they are
    # built here, ahead of the x alias renaming them (the elements take the alias)
    cast_layers = None
    if cast_labels is not None or seafloor is not None:
        cast_layers = _cast_layers(
            values,
            geometry,
            x=x_alias or geometry.x_name,
            cast_labels=cast_labels,
            seafloor=seafloor,
            seafloor_style=_seafloor_style(seafloor_kwargs),
            cast_style=_cast_style(cast_kwargs),
            label_size=_contour_label_size(
                values["test"],
                font_scale=font_scale,
                width_px=PANEL_WIDTH_PX,
                canvas_factor=factor,
            ),
        )
    # the overlays go onto the panels' own meshes, ahead of the x alias renaming them
    overlays = (
        {
            lane: prepare_overlay(raw[lane], values[lane], section_x)
            for lane in ("test", "reference")
        }
        if raw is not None
        else {}
    )
    # decided on the casts' own columns, like the colour limits below: the resampling
    # below is for drawing, and moves neither
    levels = (
        _figure_levels(contour_levels, list(overlays.values())) if overlays else None
    )
    limit_values = values
    if cast_fill:
        # stopped at the seafloor, so a cast carried across a gap never paints a sill
        line = seafloor_line(seafloor, geometry) if seafloor is not None else None
        values = {
            lane: fill_between_casts(da, geometry, seafloor=line)
            for lane, da in values.items()
        }
        overlays = {
            lane: fill_between_casts(da, geometry, seafloor=line)
            for lane, da in overlays.items()
        }
    x_name = geometry.x_name
    if x_alias is not None:
        # a fresh coordinate carrying the label (never an in-place attrs edit, which
        # could reach back into the caller's own along-path coordinate)
        values = {
            lane: (renamed := da.rename({x_name: x_alias})).assign_coords(
                {x_alias: renamed[x_alias].assign_attrs(long_name=x_name)}
            )
            for lane, da in values.items()
        }
        x_name = x_alias
    t, r, d = values["test"], values["reference"], values["difference"]
    lt, lr, ld = (limit_values[lane] for lane in ("test", "reference", "difference"))
    statistic = statistic_of(item)
    units = units_text(item.get("units"), statistic)
    standard_name = item.get("standard_name")
    if title is None:
        title = suptitle_text(
            standard_name, (item.get("depth"), item.get("time"), geometry.path_note)
        )
    seq, div = cmaps_for(standard_name, statistic=statistic)
    log = is_log(standard_name, statistic)
    if seq_clim is None:
        lo, hi = _variable_limits(
            standard_name,
            statistic,
            lt,
            lr,
            log=log,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        if log:
            lo = max(lo, 1e-6)
        seq_clim = (lo, hi)
    if div_clim is None:
        dmax = difference_limit(ld, resolve_diff_quantile(diff_quantile, robust))
        div_clim = (-dmax, dmax)
    # the one scale both bars answer for: the row's own data unless a grid's shared
    # scale says more
    if seq_range is None:
        seq_range = _data_range(lt, lr, log=log)
    tl, rl = labels
    raster = _should_rasterize(t, rasterize)

    diff_title = "difference"
    summary = _metrics_summary(item.get("metrics"), metric_keys)
    if summary:
        diff_title = f"difference ({summary})"
    test_title = f"{row_label} — {tl}" if row_label else str(tl)
    tl, rl, diff_title = _titles.resolve_titles(
        [test_title, str(rl), diff_title], titles
    )

    section_opts = dict(
        geo=False,
        x=x_name,
        y=geometry.y_name,
        aspect=SECTION_ASPECT,
        x_trim=geometry.x_trim,
        invert_y=True,
        # a missing cell shows the panel's background: the grey of "no data" -- unless
        # the seafloor is drawn, which already says where the rock is, and what is
        # left above it is water
        bgcolor=(
            _mcolors.to_hex(WATER_COLOR)
            if cast_layers is not None and cast_layers.floor is not None
            else "#d9d9d9"
        ),
        axis_labels=(geometry.x_label, geometry.y_label),
        font_scale=font_scale,
        canvas_factor=factor,
        hover=hover,
        rasterize=raster,
    )
    lines = {"test": (), "reference": ()}
    if overlays:
        name, line_units = _contour_caption(item)
        label_size = _contour_label_size(
            t, font_scale=font_scale, width_px=PANEL_WIDTH_PX, canvas_factor=factor
        )
        lines = {
            lane: _line_layers(
                overlay,
                levels,
                x=x_name,
                y=geometry.y_name,
                style=style,
                name=name,
                units=line_units,
                label_size=label_size,
            )
            for lane, overlay in overlays.items()
        }
    panels = [
        _section_panel(
            t,
            mark=mark,
            fill_levels=fill_levels,
            lines=lines["test"],
            casts=cast_layers,
            title=tl,
            cmap=seq,
            clim=seq_clim,
            units=units,
            log=log,
            statistic=statistic,
            data_range=seq_range,
            **section_opts,
            label_clipped=colorbar_label_clipped,
        ),
        _section_panel(
            r,
            mark=mark,
            fill_levels=fill_levels,
            lines=lines["reference"],
            casts=cast_layers,
            title=rl,
            cmap=seq,
            clim=seq_clim,
            units=units,
            log=log,
            statistic=statistic,
            data_range=seq_range,
            **section_opts,
            label_clipped=colorbar_label_clipped,
        ),
        _section_panel(
            d,
            mark=mark,
            fill_levels=difference_fill_levels(fill_levels),
            casts=cast_layers,
            title=diff_title,
            cmap=div,
            clim=div_clim,
            units=f"test − reference {units}".strip(),
            statistic=statistic,
            data_range=div_range,
            **section_opts,
            label_clipped=colorbar_label_clipped,
        ),
    ]
    row = panels[0] + panels[1] + panels[2]
    row = row.opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        row = row.opts(title=str(title))
    return row


def _section_row_grid(
    items,
    labels=None,
    shared_axes: bool = True,
    metric_keys=DEFAULT_METRIC_KEYS,
    title: str | None = None,
    shared_limits: bool = False,
    panels: str = "all",
    ncols: int | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    robust: bool | float = False,
    diff_quantile: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label_clipped: bool = False,
    titles=None,
    mark: str | None = None,
    fill_levels=None,
    contour_levels=None,
    contour_kwargs=None,
    section_x: str = "auto",
    seafloor_kwargs=None,
    cast_kwargs=None,
    **_,
):
    """One interactive ``section_row`` per comparison, stacked.

    The interactive twin of
    :func:`ocean_metrics.plot.matplotlib_renderer.section_row_grid`, built the way
    :func:`_time_depth_row_grid` is: a ``ComparisonSet`` of several section
    comparisons stacks here, one linked ``test | reference | difference`` row each
    via :func:`_section_row`, laid out ``.cols(3)``, the row label folded into the
    test panel's title (bokeh has no rotated left-edge text).

    An explicit ``labels=`` overrides every row's titles; without it each row is
    titled from *its own* sources. ``shared_limits=True`` computes one shared colour
    scale (a sequential range from every row's test+reference, a diverging range from
    every row's difference) instead of each row's own, warning once if the rows'
    ``standard_name``s differ -- the static renderer's convention.

    ``vmin``/``vmax`` pin the test/reference colour scale as in the static renderer's
    :func:`field_facet`; the difference panel keeps its own.

    Where rows run is named as the static renderer names it
    (:func:`~ocean_metrics.plot.matplotlib_renderer.section_row_grid_title`): one path
    shared by every row joins the overall title, differing paths ride on each row's
    own label instead -- ``Feb (30.0°N, 95.0°W → 32.0°N, 93.0°W) — roms``.

    **Rows do not share an x axis** unless they truly share an x. Bokeh links panels
    by dimension *name*, so rows whose along-path quantity differs (kilometres along a
    transect, degrees of latitude along a meridian) or merely differs in extent are
    given distinct x names (:func:`_section_row`'s ``x_alias``) and stay unlinked from
    each other, while the three panels of one row remain linked. Depth, which every
    row agrees on, stays linked across rows when ``shared_axes=True``.

    ``panels="difference"`` draws only each section's difference panel, one per
    comparison, wrapped into ``ncols`` columns on one symmetric colour range (see
    :func:`_field_grid`); contour overlays and cast marks are left off.

    ``titles=`` overrides every row's three panel titles by hand -- one flat,
    row-major list, ``3 * n`` entries; ``None`` keeps a panel's own title.

    ``mark``/``fill_levels``/``section_x`` are :func:`_section_row`'s (``section_x``
    resolved per row from that row's own path). The lines' levels are decided
    **once** for the whole grid, pooled over every row's test and reference overlay, so
    every row shows the same isotherms.

    A row stacked from casts draws its own ``cast_labels``, ``seafloor`` and
    ``cast_fill`` (read per item, as ``contour`` is: one row may be cast-built and the
    next not), styled by the one ``seafloor_kwargs``/``cast_kwargs`` -- read once here,
    so a bad value warns once, not once per row. See :func:`_section_row`.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot.matplotlib_renderer import (
        _check_panels,
        section_row_grid_title,
    )
    from ocean_metrics.plot.section import prepare_section_row

    _check_panels(panels, ncols)
    if panels == "difference":
        return _difference_grid(
            items,
            sections=True,
            ncols=ncols,
            title=title,
            shared_axes=shared_axes,
            font_scale=font_scale,
            size=size,
            zoom=zoom,
            hover=hover,
            rasterize=rasterize,
            robust=robust,
            diff_quantile=diff_quantile,
            colorbar_label_clipped=colorbar_label_clipped,
            titles=titles,
            mark=mark,
            fill_levels=fill_levels,
            section_x=section_x,
        )
    mark, style = _section_options(
        has_contours=any(it.get("contour") is not None for it in items),
        mark=mark,
        contour_levels=contour_levels,
        contour_kwargs=contour_kwargs,
        fill_levels=fill_levels,
        section_x=section_x,
    )
    hv = _extension()
    seafloor_style = _seafloor_style(seafloor_kwargs)
    cast_style = _cast_style(cast_kwargs)
    prepared = [prepare_section_row(it["aligned"], section_x) for it in items]
    levels = None
    overlays = [
        prepare_overlay(it["contour"][lane], values[lane], section_x)
        for it, (values, _geometry) in zip(items, prepared, strict=True)
        if it.get("contour") is not None
        for lane in ("test", "reference")
    ]
    if overlays:
        levels = _figure_levels(contour_levels, overlays)
    auto_title, paths_differ = section_row_grid_title(
        items, [geometry for _, geometry in prepared]
    )
    if title is None:
        title = auto_title
    row_labels = [labels or it.get("labels") or ("test", "reference") for it in items]
    row_prefixes = [
        it.get("row_label")
        if not paths_differ or not geometry.path_note
        else (
            f"{it['row_label']} ({geometry.path_note})"
            if it.get("row_label")
            else geometry.path_note
        )
        for it, (_, geometry) in zip(items, prepared, strict=True)
    ]

    def _row_auto_titles(it, prefix, tl, rl):
        test_title = f"{prefix} — {tl}" if prefix else str(tl)
        summary = _metrics_summary(it.get("metrics"), metric_keys)
        diff_title = f"difference ({summary})" if summary else "difference"
        return test_title, str(rl), diff_title

    auto_titles = [
        t
        for it, prefix, (tl, rl) in zip(items, row_prefixes, row_labels, strict=True)
        for t in _row_auto_titles(it, prefix, tl, rl)
    ]
    resolved_titles = _titles.resolve_titles(auto_titles, titles)

    # Rows are linked by dimension name, so give rows whose x genuinely differs their
    # own name (rows with an identical x name *and* extent can share one).
    signatures = []
    for values, geometry in prepared:
        x = np.asarray(values["test"][geometry.x_name], dtype="float64")
        signatures.append((geometry.x_name, float(np.nanmin(x)), float(np.nanmax(x))))
    distinct = list(dict.fromkeys(signatures))
    x_aliases = [
        f"{sig[0]}_{distinct.index(sig)}" if len(distinct) > 1 else None
        for sig in signatures
    ]

    shared_seq_clim = shared_div_clim = None
    shared_seq_range = shared_div_range = None
    if shared_limits:
        import warnings

        names = {it.get("standard_name") for it in items}
        if len(names) > 1:
            warnings.warn(
                f"shared_limits=True but rows use different variables "
                f"({sorted(nm for nm in names if nm)}); their ranges/units differ, "
                "so one shared color scale won't mean the same thing on every row.",
                stacklevel=2,
            )
        all_t = [values["test"] for values, _ in prepared]
        all_r = [values["reference"] for values, _ in prepared]
        all_d = [values["difference"] for values, _ in prepared]
        log = is_log(items[0].get("standard_name"), statistic_of(items[0]))
        lo, hi = _variable_limits(
            items[0].get("standard_name"),
            statistic_of(items[0]),
            *all_t,
            *all_r,
            log=log,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        if log:
            lo = max(lo, 1e-6)
        shared_seq_clim = (lo, hi)
        all_d_flat = np.concatenate([np.asarray(d).ravel() for d in all_d])
        dmax = difference_limit(
            all_d_flat, resolve_diff_quantile(diff_quantile, robust)
        )
        shared_div_clim = (-dmax, dmax)
        shared_seq_range = _data_range(*all_t, *all_r, log=log)
        shared_div_range = _data_range(*all_d)

    rows = [
        _section_row(
            it,
            labels=row_labels[i],
            shared_axes=shared_axes,
            metric_keys=metric_keys,
            row_label=row_prefixes[i],
            font_scale=font_scale,
            size=size,
            zoom=zoom,
            hover=hover,
            rasterize=rasterize,
            robust=robust,
            diff_quantile=diff_quantile,
            vmin=vmin,
            vmax=vmax,
            colorbar_label_clipped=colorbar_label_clipped,
            seq_clim=shared_seq_clim,
            div_clim=shared_div_clim,
            seq_range=shared_seq_range,
            div_range=shared_div_range,
            x_alias=x_aliases[i],
            titles=resolved_titles[i * 3 : i * 3 + 3],
            mark=mark,
            fill_levels=fill_levels,
            contour_levels=levels if it.get("contour") is not None else None,
            contour_kwargs=style if it.get("contour") is not None else None,
            section_x=section_x,
            cast_labels=it.get("cast_labels"),
            seafloor=it.get("seafloor"),
            cast_fill=it.get("cast_fill", False),
            seafloor_kwargs=seafloor_style,
            cast_kwargs=cast_style,
        )
        for i, it in enumerate(items)
    ]
    layout = rows[0]
    for extra in rows[1:]:
        layout = layout + extra
    layout = layout.cols(3).opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        layout = layout.opts(title=str(title))
    return layout


def _time_depth_row(
    item: dict[str, Any],
    labels=("test", "reference"),
    shared_axes: bool = True,
    metric_keys=DEFAULT_METRIC_KEYS,
    title: str | None = None,
    row_label: str | None = None,
    mark: str | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label_clipped: bool = False,
    seq_clim: tuple[float, float] | None = None,
    div_clim: tuple[float, float] | None = None,
    seq_range: tuple[float, float] | None = None,
    div_range: tuple[float, float] | None = None,
    titles=None,
    **_,
):
    """Test | reference | difference ``time_depth`` panels, as three linked
    interactive maps.

    The ``time_depth`` counterpart of :func:`_section_row`: the same shared-axes
    linking and metrics-folded-into-the-difference-title convention, but drawn
    through :func:`ocean_metrics.plot.time_depth.prepare_time_depth_row` and each
    panel's own scatter-or-mesh choice
    (:func:`~ocean_metrics.plot.time_depth.default_mark`) rather than
    :func:`_section_row`'s always-a-mesh convention — a station's ragged
    ``(time, depth)`` rectangle can need the scatter branch neither a section
    nor a map ever does. ``mark`` is resolved once, from the *reference* lane
    (the ragged, real-visits one), and applied to all three panels alike — the
    same reasoning the static renderer's own ``time_depth_row`` gives; pass it
    explicitly to override either way.

    A lone comparison ``time_depth`` row draws with no ``row_label`` (bokeh has
    no equivalent of the static renderer's rotated left-edge text; a stacked
    grid folds it into the first panel's title instead, the same convention
    :func:`_field_row` uses for its own ``row_label``) and no ``domain`` (a
    ``time_depth`` panel has no map to outline).

    ``seq_clim``/``div_clim``, if given, override this row's own colour
    limits -- how :func:`_time_depth_row_grid`'s ``shared_limits=True`` makes
    every row share one scale instead of each computing its own.

    ``vmin``/``vmax`` pin the test/reference colour scale as in the static renderer's
    :func:`field_facet`; the difference panel keeps its own.

    ``robust`` means what it does in :func:`~ocean_metrics.plot.matplotlib_renderer
    ._limits` — see the static renderer's ``time_depth_row`` docstring, and is
    ignored once ``seq_clim`` is given.

    ``titles=`` overrides this row's three panel titles by hand -- test,
    reference, difference, in that order -- with ``None`` at a position
    keeping that panel's own title; see :func:`ocean_metrics.plot._titles
    .resolve_titles`.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot.matplotlib_renderer import suptitle_text
    from ocean_metrics.plot.time_depth import default_mark, prepare_time_depth_row
    from ocean_metrics.plot.typography import SECTION_ASPECT

    hv = _extension()
    factor = _canvas_factor(size, zoom)
    values, geometry = prepare_time_depth_row(item["aligned"])
    t, r, d = values["test"], values["reference"], values["difference"]
    if mark is None:
        mark = default_mark(r)
    statistic = statistic_of(item)
    units = units_text(item.get("units"), statistic)
    standard_name = item.get("standard_name")
    if title is None:
        title = suptitle_text(
            standard_name,
            (
                item.get("depth"),
                item.get("time"),
                geometry.place_note,
                geometry.period_note,
            ),
        )
    seq, div = cmaps_for(standard_name, statistic=statistic)
    log = is_log(standard_name, statistic)
    if seq_clim is None:
        lo, hi = _variable_limits(
            standard_name,
            statistic,
            t,
            r,
            log=log,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        if log:
            lo = max(lo, 1e-6)
        seq_clim = (lo, hi)
    if div_clim is None:
        dmax = difference_limit(d)
        div_clim = (-dmax, dmax)
    # what the bars answer for: the row's own data unless a grid's shared scale says more
    if seq_range is None:
        seq_range = _data_range(t, r, log=log)
    if div_range is None:
        div_range = _data_range(d)
    tl, rl = labels
    raster = _should_rasterize(t, rasterize)

    diff_title = "difference"
    summary = _metrics_summary(item.get("metrics"), metric_keys)
    if summary:
        diff_title = f"difference ({summary})"
    test_title = f"{row_label} — {tl}" if row_label else str(tl)
    test_title, ref_title, diff_title = _titles.resolve_titles(
        [test_title, str(rl), diff_title], titles
    )

    def _panel(
        field, panel_title: str, cmap, clim, panel_units: str, log_scale: bool, reach
    ):
        if mark == "scatter":
            frame = (
                field.to_dataframe(name="value")
                .reset_index()[[geometry.x_name, geometry.y_name, "value"]]
                .dropna()
            )
            w, h = frame_px(SECTION_ASPECT, width_px=PANEL_WIDTH_PX * factor)
            fontsize = bokeh_fontsize((w, h), font_scale=font_scale)
            points = hv.Points(
                frame, kdims=[geometry.x_name, geometry.y_name], vdims=["value"]
            ).opts(
                title=panel_title,
                xlabel=geometry.x_label,
                ylabel=geometry.y_label,
                color="value",
                cmap=cmap,
                clim=clim,
                logz=log_scale,
                colorbar=True,
                clabel=panel_units,
                size=6,
                line_color="white",
                line_width=0.5,
                tools=["hover"] if hover else [],
                invert_yaxis=True,
                frame_width=w,
                frame_height=h,
                fontsize=fontsize,
            )
            if geometry.x_ticks:
                points = points.opts(xticks=list(geometry.x_ticks))
            return _mark_clipped(
                points,
                clim,
                reach,
                log=log_scale,
                label_clipped=colorbar_label_clipped,
            )
        return _quadmesh(
            field,
            title=panel_title,
            cmap=cmap,
            clim=clim,
            data_range=reach,
            units=panel_units,
            statistic=statistic,
            geo=False,
            log=log_scale,
            font_scale=font_scale,
            canvas_factor=factor,
            hover=hover,
            rasterize=raster,
            x=geometry.x_name,
            y=geometry.y_name,
            aspect=SECTION_ASPECT,
            invert_y=True,
            bgcolor="#d9d9d9",
            xticks=geometry.x_ticks,
            label_clipped=colorbar_label_clipped,
        )

    panels = [
        _panel(t, test_title, seq, seq_clim, units, log, seq_range),
        _panel(r, ref_title, seq, seq_clim, units, log, seq_range),
        _panel(
            d,
            diff_title,
            div,
            div_clim,
            f"test − reference {units}".strip(),
            False,
            div_range,
        ),
    ]
    row = panels[0] + panels[1] + panels[2]
    row = row.opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        row = row.opts(title=str(title))
    return row


def _time_depth_row_grid(
    items,
    labels=None,
    shared_axes: bool = True,
    metric_keys=DEFAULT_METRIC_KEYS,
    title: str | None = None,
    mark: str | None = None,
    shared_limits: bool = False,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    rasterize: bool | str = "auto",
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label_clipped: bool = False,
    titles=None,
    **_,
):
    """One interactive ``time_depth`` row per comparison, stacked.

    The ``time_depth_row`` counterpart of :func:`_field_grid`: a ``compare()``
    fan-out across several stations stacks here instead of raising, one linked
    ``test | reference | difference`` row per station via :func:`_time_depth_row`,
    laid out ``.cols(3)`` exactly as :func:`_field_grid` lays out its own rows.

    An explicit ``labels=`` overrides every row's titles; without it each row is
    titled from *its own* sources — the same rule :func:`_field_grid` follows, since
    a ``compare()`` fan-out's stations can differ. ``shared_limits=True`` computes
    one shared colour scale (a sequential range from every row's test+reference, a
    diverging range from every row's difference) across all rows instead of each
    computing its own — :func:`time_depth_row_grid`'s own convention, so the two
    renderers agree on what the option means; warns once if the rows'
    ``standard_name``s differ.

    ``vmin``/``vmax`` pin the test/reference colour scale as in the static renderer's
    :func:`field_facet`; the difference panel keeps its own.

    ``title`` sets one overall title above the whole grid, defaulting to the
    rows' shared identity (:func:`_default_grid_title`) the same as
    :func:`_field_grid`; ``title=""`` drops it. ``shared_axes=True`` links
    pan/zoom across every panel.

    ``titles=`` overrides every row's three panel titles by hand -- one flat,
    row-major list (row 0's test/reference/difference, then row 1's, ...), so a
    grid of ``n`` rows takes ``3 * n`` entries. ``None`` at a position keeps
    that panel's own title; the wrong count raises a copy-pasteable
    ``ValueError`` listing the current titles.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot import _titles

    hv = _extension()
    title = _default_grid_title(items, title)
    row_labels = [labels or it.get("labels") or ("test", "reference") for it in items]

    def _row_auto_titles(it, tl, rl):
        test_title = f"{it.get('row_label')} — {tl}" if it.get("row_label") else str(tl)
        summary = _metrics_summary(it.get("metrics"), metric_keys)
        diff_title = f"difference ({summary})" if summary else "difference"
        return test_title, str(rl), diff_title

    auto_titles = [
        t
        for it, (tl, rl) in zip(items, row_labels)
        for t in _row_auto_titles(it, tl, rl)
    ]
    resolved_titles = _titles.resolve_titles(auto_titles, titles)

    shared_seq_clim = shared_div_clim = None
    shared_seq_range = shared_div_range = None
    if shared_limits:
        import warnings

        from ocean_metrics.plot.time_depth import prepare_time_depth_row

        names = {it.get("standard_name") for it in items}
        if len(names) > 1:
            warnings.warn(
                f"shared_limits=True but rows use different variables "
                f"({sorted(nm for nm in names if nm)}); their ranges/units differ, "
                "so one shared color scale won't mean the same thing on every row.",
                stacklevel=2,
            )
        prepared = [prepare_time_depth_row(it["aligned"]) for it in items]
        all_t = [values["test"] for values, _ in prepared]
        all_r = [values["reference"] for values, _ in prepared]
        all_d = [values["difference"] for values, _ in prepared]
        log = is_log(items[0].get("standard_name"), statistic_of(items[0]))
        lo, hi = _variable_limits(
            items[0].get("standard_name"),
            statistic_of(items[0]),
            *all_t,
            *all_r,
            log=log,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
        )
        if log:
            lo = max(lo, 1e-6)
        shared_seq_clim = (lo, hi)
        all_d_flat = np.concatenate([np.asarray(d).ravel() for d in all_d])
        dmax = difference_limit(all_d_flat)
        shared_div_clim = (-dmax, dmax)
        shared_seq_range = _data_range(*all_t, *all_r, log=log)
        shared_div_range = _data_range(*all_d)

    rows = [
        _time_depth_row(
            it,
            labels=row_labels[i],
            shared_axes=shared_axes,
            metric_keys=metric_keys,
            row_label=it.get("row_label"),
            mark=mark,
            font_scale=font_scale,
            size=size,
            zoom=zoom,
            hover=hover,
            rasterize=rasterize,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
            colorbar_label_clipped=colorbar_label_clipped,
            seq_clim=shared_seq_clim,
            div_clim=shared_div_clim,
            seq_range=shared_seq_range,
            div_range=shared_div_range,
            titles=resolved_titles[i * 3 : i * 3 + 3],
        )
        for i, it in enumerate(items)
    ]
    layout = rows[0]
    for extra in rows[1:]:
        layout = layout + extra
    layout = layout.cols(3).opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        layout = layout.opts(title=str(title))
    return layout


def _station_overlay(stations, name: str, colors, da, *, geo: bool, tiles=None):
    """Return one metric's station values as hoverable dots, or ``None``.

    Untiled, plain ``hv.Points`` rather than a geoviews element — the same choice
    :func:`_domain_overlay` makes and for the same reason: a static figure has no
    per-frame reprojection cost to worry about, but staying in one coordinate
    family with the outline it is drawn alongside is simpler than mixing two. The
    longitudes are moved into the panel's frame by the same :func:`_overlay_xform`
    :func:`_domain_overlay` uses: the 180-centred shift for a panel in
    :func:`_output_projection`'s shifted frame, a wrap into ±180 for any other.

    Under ``tiles`` the panel is in Web Mercator metres, which plain degree
    ``hv.Points`` would miss entirely — the dots would land near (0, 0), off the map.
    Projecting them by hand (:func:`_to_mercator`) would place them but leave the hover
    reading metres, so this branch builds a ``gv.Points`` with ``crs=PlateCarree``
    instead: geoviews projects it into the basemap's frame itself, and its hover reads
    lon/lat in degrees — the same choice :func:`_location_elements` makes for its point
    markers. That is also why this branch skips the frame shift above: geoviews projects
    from ``crs``, so shifting the longitudes first would move them twice.
    """
    if stations is None or name not in stations.get("values", {}):
        return None
    import holoviews as hv
    import pandas as pd

    lon = np.asarray(stations["lon"], dtype="float64")
    lat = np.asarray(stations["lat"], dtype="float64")
    tiled = bool(geo and tiles)
    if not tiled:
        lon, lat = _overlay_xform(da, None, geo=geo)(lon, lat)
    frame = {"lon": lon, "lat": lat, "value": np.asarray(stations["values"][name])}
    names = stations.get("names")
    vdims = ["value"]
    if names is not None:
        frame["station"] = list(names)
        vdims.append("station")
    if tiled:
        import cartopy.crs as ccrs
        import geoviews as gv

        points = gv.Points(
            pd.DataFrame(frame),
            kdims=["lon", "lat"],
            vdims=vdims,
            crs=ccrs.PlateCarree(),
        )
    else:
        points = hv.Points(pd.DataFrame(frame), kdims=["lon", "lat"], vdims=vdims)
    return points.opts(
        color="value",
        cmap=colors.cmap,
        clim=colors.clim(),
        size=8,
        # A dark edge (not white), matching the static renderer: a station coloured
        # near a white-centred metric colormap's "good" end must still show as a
        # dot, not disappear into the surface beneath it.
        line_color="#262626",
        line_width=1,
        tools=["hover"],
        apply_ranges=False,
    )


def _skill_map(
    items,
    geo=True,
    shared_axes: bool = True,
    title: str | None = None,
    ncols: int | None = None,
    metric_names=None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    domain=None,
    extent=None,
    hover: bool = True,
    rasterize: bool | str = "auto",
    tiles: str | bool | None = True,
    shared_limits: bool = False,
    layout: str = "rows",
    station_markers: bool = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    titles=None,
    colorbar_label_clipped: bool = False,
    **_,
):
    """One interactive map per skill metric: the interactive twin of ``skill_map``.

    Every commitment the static family makes holds here, because both come from the same
    two shared functions. Which metrics may be drawn, and the message when one was never
    computed, come from :func:`~ocean_metrics.plot.matplotlib_renderer.metric_panels`; the
    colours and limits come from :func:`ocean_metrics.colormaps.metric_colors`, so a bias
    panel is symmetric about zero and a correlation panel spans (−1, 1) in either
    backend. The column count comes from the shared
    :func:`~ocean_metrics.plot.typography.facet_layout`, so the two renderers arrange the
    same panels the same way. An item carrying ``stations`` (see
    :func:`ocean_metrics.plot.map_metrics.build_items`) overlays each station's true value
    as a hoverable dot in the same colour scale (:func:`_station_overlay`);
    ``station_markers=False`` suppresses that overlay, as in the static family.

    Each metric's **overall** value — reduced over space and the scored axis together —
    joins its panel's title, which is the same substitution :func:`_field_row` makes
    for a comparison's corner box: bokeh has no free-floating annotation that survives
    pan/zoom as cleanly as a title. Units stay on each panel's own colorbar, as they do
    statically.

    ``rasterize="auto"`` (the default, see :func:`_should_rasterize`) resolves once from
    the first metric's map, same fix as :func:`_field_row`'s: a metric map is a
    curvilinear mesh too, and hits the same per-cell loop past
    :data:`RASTERIZE_ABOVE_CELLS`.

    ``tiles`` puts a web basemap under every panel, on by default as it is for the other
    map families — see :func:`_field_facet`'s docstring for what it accepts and
    :func:`_tiles_for` for the antimeridian downgrade. Resolved once across every item,
    since a straddling domain on any one comparison would tear the same way on its own
    panel. The basemap draws the coast itself, so the offline coastline is skipped
    under it; ``tiles=False`` brings it back for a notebook that has to work offline.
    That offline coastline is one pre-clipped path built once across every item
    (:func:`_offline_coastline`) and shared by every panel — a geoviews ``Feature``
    would have bokeh re-project the world's coastline afresh for each one, which made an
    untiled map slow to draw. Both the station dots (:func:`_station_overlay`) and the
    ``extent`` window below are projected into the basemap's Web Mercator frame to
    match.

    ``extent`` crops the view the same way its static twin does — ``"tight"`` frames
    the drawn skill surface (the non-``NaN`` cells) with a small margin, a
    ``(lon_min, lon_max, lat_min, lat_max)`` tuple sets an exact window, and ``None``
    (the default) leaves each panel framing its whole grid. Resolved through the same
    :func:`~ocean_metrics.plot.matplotlib_renderer.resolve_extent` both backends share,
    then applied as each panel's ``xlim``/``ylim`` (projected to Web Mercator metres
    first under ``tiles``, since a tiled panel's axes are no longer degrees; untiled,
    the window's west edge goes through :func:`_overlay_xform` like every other overlay
    and the east edge follows it by the same shift, so a 0-360-spelled window still
    lands on a mesh drawn in ±180 and a window cannot split at a seam).

    ``shared_limits=True`` pools each metric's values over every row before choosing
    its colour limits, the same as the static family — every panel of one metric then
    carries the same scale, comparable by colour. Each panel still shows its own
    colorbar (bokeh has no cross-panel bar the way a matplotlib figure does), but with
    identical limits they read as one. ``layout="columns"`` transposes the grid —
    comparisons across, metrics down — by reordering which panels tile before
    ``.cols()`` and does not otherwise change what each panel's title says, since a
    bokeh panel already carries both the metric and (when stacked) the comparison's
    own label in its own title.

    ``coastline_resolution``/``land`` pick the coastline dataset and its visibility for
    every panel — see :mod:`ocean_metrics.plot.coastline` and :func:`_offline_coastline`.

    ``titles=`` overrides the drawn panel titles by hand, one string per panel
    in row-major (``order``) order -- the full displayed text, comparison
    prefix and metric value suffix included. Note this differs in length from
    the static renderer's own ``titles=``: every panel carries its own title
    here (bokeh has no rotated row label, so the comparison joins it instead),
    while the static grid only titles its top row/first column. ``None`` at a
    position keeps that panel's own title; the wrong count raises a
    copy-pasteable ``ValueError`` listing the current titles.
    """
    from ocean_metrics.colormaps import metric_colors
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot.matplotlib_renderer import (
        metric_arrays,
        metric_panel_titles,
        metric_panels,
        resolve_extent,
    )
    from ocean_metrics.plot.typography import facet_layout

    hv = _extension()
    items = list(items)
    if not items:
        raise ValueError("skill_map needs at least one comparison, got none")
    names = metric_panels(items[0]["skill"], metric_names)
    if not names:
        raise ValueError(
            "this comparison carries no 2-D metric maps to draw. It was probably not "
            'scored over an axis: build it with compare(..., over="time").'
        )
    for item in items[1:]:
        metric_panels(item["skill"], names)
    # resolved once across every item's map -- every panel shares one basemap decision,
    # and a straddling domain on any one comparison would tear the same way on its own
    # panel (see _tiles_for/_check_tiles)
    tiles = _tiles_for(
        _check_tiles(tiles), *(item["skill"][names[0]] for item in items)
    )

    if layout not in ("rows", "columns"):
        raise ValueError(f"layout={layout!r} — expected 'rows' or 'columns'")
    if title is None:  # "" asks for none: the panels name metrics, this the variable
        title = _titles.skill_map_title(items)
    metric_titles = metric_panel_titles(names)
    stacked = len(items) > 1
    if stacked:
        ncols = len(items) if layout == "columns" else len(names)
    elif ncols is None:
        ncols, _nrows = facet_layout(
            len(names),
            _aspect_of(items[0]["skill"][names[0]]),
            canvas=resolve_canvas(size, zoom),
        )
    ncols = max(int(ncols), 1)
    factor = _canvas_factor(size, zoom)
    arrays = {i: metric_arrays(item["skill"], names) for i, item in enumerate(items)}
    # one offline coastline for the whole figure -- every panel shares it, where a
    # Feature per panel would be re-projected from the whole world each time (None under
    # tiles, which draw the coast themselves)
    coast = _offline_coastline(
        *(item["skill"][names[0]] for item in items),
        geo=geo,
        tiles=tiles,
        land=land,
        coastline_resolution=coastline_resolution,
    )
    outline = _domain_overlay(domain, items[0]["skill"][names[0]], geo=geo, tiles=tiles)
    raster = _should_rasterize(items[0]["skill"][names[0]], rasterize)

    # One colour scale per metric, pooled over every row, when asked to share -- the
    # interactive twin of the static family's shared_limits (each panel still draws
    # its own colorbar; bokeh has no cross-panel bar, but identical limits read as one).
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

    # "rows" (default) tiles metrics across within a comparison's row; "columns"
    # transposes by tiling comparisons across within a metric's row instead -- paired
    # with ncols above, .cols() below wraps into the same transposed grid either way.
    order = (
        [(row, name) for name in names for row in range(len(items))]
        if (stacked and layout == "columns")
        else [(row, name) for row in range(len(items)) for name in names]
    )

    # The view window every panel shares (None = each panel frames its whole grid).
    # Resolved from the same option, the same way, as the static family's set_extent.
    box = resolve_extent(extent, items, names)
    view_opts: dict[str, Any] = {}
    if box and geo and tiles:
        # A tiled panel's axes are Web Mercator metres, so degree limits would frame
        # the wrong place; plain opts take no part in geoviews' projection, so the
        # bounds are projected by hand -- the same fix _locations makes for its window.
        xs, ys = _to_mercator([box[0], box[1]], [box[2], box[3]])
        view_opts = {"xlim": (xs[0], xs[1]), "ylim": (ys[0], ys[1])}
    elif box:
        # Untiled, the window must be in the frame the mesh is drawn in: a 0-360-spelled
        # box over a mesh geoviews wrapped into ±180 (or any box on a 180-centred frame)
        # would miss it entirely, since xlim/ylim are applied verbatim in frame
        # coordinates. The west edge is moved by the overlay transform and the east edge
        # follows by the same offset, so one shift serves the pair and the window cannot
        # split at a seam.
        xform = _overlay_xform(items[0]["skill"][names[0]], None, geo=geo)
        x0 = float(np.asarray(xform([box[0]], [box[2]])[0])[0])
        view_opts = {
            "xlim": (x0, box[1] + (x0 - box[0])),
            "ylim": (box[2], box[3]),
        }

    def _auto_title(row, name):
        item = items[row]
        base = metric_titles[names.index(name)]
        # bokeh has no rotated row label, so the comparison joins the panel's own
        # title -- the same move _field_row makes for a field grid's row_label
        if stacked and item.get("row_label"):
            base = f"{item['row_label']} — {base}"
        value = metric_value_text(item.get("metrics"), name)
        return f"{base} ({value})" if value else base

    resolved_titles = _titles.resolve_titles(
        [_auto_title(row, name) for row, name in order], titles
    )

    panels = []
    for (row, name), panel_title in zip(order, resolved_titles, strict=True):
        item = items[row]
        colors = (
            shared_colors[name]
            if shared_limits and stacked
            else metric_colors(
                name, arrays[row][name], standard_name=item.get("standard_name")
            )
        )
        if station_markers and not (shared_limits and stacked):
            colors = colors.covering(_station_values([item], name))
        mesh = _quadmesh(
            item["skill"][name],
            title=panel_title,
            cmap=colors.cmap,
            clim=colors.clim(),
            data_range=colors.data_range(),
            units=units_text(item["skill"][name].attrs.get("units")),
            geo=geo,
            log=colors.log,
            font_scale=font_scale,
            canvas_factor=factor,
            hover=hover,
            rasterize=raster,
            tiles=tiles,
            label_clipped=colorbar_label_clipped,
        )
        points = (
            _station_overlay(
                item.get("stations"),
                name,
                colors,
                item["skill"][name],
                geo=geo,
                tiles=tiles,
            )
            if station_markers
            else None
        )
        for extra in (coast, outline, points):
            if extra is not None:
                mesh = mesh * extra
        if view_opts:
            mesh = mesh.opts(**view_opts)
        panels.append(mesh)

    result = panels[0]
    for extra in panels[1:]:
        result = result + extra
    if len(panels) > 1:
        result = result.cols(ncols).opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        result = result.opts(title=str(title))
    return result


def _portrait(
    items,
    row_by: str = "variable",
    col_by: str = "test",
    metric_names=None,
    annotate: bool = False,
    missing_color: str = "#e6e6e6",
    groups: dict[str, Any] | None = None,
    title: str | None = None,
    ncols: int | None = None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    titles=None,
    colorbar_label_clipped: bool = False,
    level_labels: dict[str, dict[str, str]] | None = None,
    **_,
):
    """Interactive portrait plot: hover a cell for its full metric record.

    ``row_by``/``col_by``/``metric_names``/``annotate``/``missing_color``/``groups``
    mean exactly what they do in :func:`ocean_metrics.plot.portrait.portrait`, including
    the shared colour policy (:func:`ocean_metrics.colormaps.metric_colors`, so a bias
    grid is symmetric about zero and a correlation grid spans (-1, 1) in either
    backend) and the raise on a metric none of the records carry, or on two
    comparisons naming the same ``(row_by, col_by)`` cell — see
    :func:`ocean_metrics.plot.portrait._grid`, reused here directly so the two renderers
    cannot disagree on cell values, level order, or which cells are missing.

    Hovering a cell shows its full metric record, not just the one value its colour
    encodes — the interactive advantage over the static grid's fixed annotation. A
    ``(row_by, col_by)`` pair no comparison names, or whose metric came back
    non-finite, draws in ``missing_color`` (bokeh's own ``bgcolor``), exactly as the
    static grid draws it. The one cosmetic divergence: bokeh has no rotated top axis
    to match the static grid's column labels above the panel, so they sit at the
    bottom here instead — the cells, colours, and order are unaffected.

    ``titles=`` overrides each panel's own title by hand, one string per metric
    in ``names`` order -- ``None`` at a position keeps that panel's own title;
    the wrong count raises a copy-pasteable ``ValueError`` listing the current
    titles.

    ``level_labels`` renames the row/column categories (and so the hover's row and
    column fields) exactly as it does statically — see
    :func:`ocean_metrics.plot.summary.taylor`.
    """
    import pandas as pd

    from ocean_metrics.colormaps import metric_colors
    from ocean_metrics.plot import _titles
    from ocean_metrics.plot.matplotlib_renderer import metric_panel_titles
    from ocean_metrics.plot.portrait import (
        DEFAULT_MAP_METRICS,
        _fmt_value,
        _grid,
        _resolve_metric_names,
        _shared_standard_name,
    )
    from ocean_metrics.plot.summary import _resolve_level_labels, pretty_level
    from ocean_metrics.plot.typography import facet_layout

    hv = _extension()
    # Mirrors ocean_metrics.plot.summary._records's groups logic. Built inline, as
    # _target's own recs are, rather than shared: these are raw spec-item dicts, not
    # the comparison-like objects _records (and portrait(), its static twin) expects.
    recs = [
        dict(
            i.get("metrics", {}),
            label=i.get("label") or "",
            units=units_text(i.get("units"), statistic_of(i)) or None,
        )
        for i in items
    ]
    if not recs:
        raise ValueError("portrait needs at least one comparison, got none")
    if groups:
        for rec in recs:
            rec["group"] = groups.get(
                rec.get("reference"), groups.get(rec["label"], "other")
            )
    level_labels = _resolve_level_labels(level_labels, recs)
    names = _resolve_metric_names(
        recs, metric_names if metric_names is not None else DEFAULT_MAP_METRICS
    )
    standard_name = _shared_standard_name(recs) if row_by == "variable" else None
    resolved_titles = _titles.resolve_titles(metric_panel_titles(names), titles)

    # every grid shares one (row_by, col_by) pair, built from the same records, so one
    # cell aspect -- and therefore one panel size -- serves every metric
    grids = {name: _grid(recs, row_by, col_by, name) for name in names}
    row_levels, col_levels, _ = grids[names[0]]
    aspect = len(col_levels) / max(len(row_levels), 1)
    base_width = SOLO_PANEL_WIDTH_PX if len(names) == 1 else PANEL_WIDTH_PX
    px = frame_px(aspect, width_px=base_width * _canvas_factor(size, zoom))
    fontsize = bokeh_fontsize(px, font_scale=font_scale)
    annotation_size = bokeh_scale(px, font_scale=font_scale)["annotation"]

    # the axis categories are the *pretty* spelling (short variable names, "12 m"
    # depths, ...) everywhere the static grid's tick labels are -- pretty_level is
    # what field_levels' raw values feed into there too, so building the category
    # from the same function keeps the two renderers reading identically even though
    # bokeh's categorical axis has no separate "tick label" step to hook instead.
    pretty_row = [pretty_level(row_by, v, level_labels) for v in row_levels]
    pretty_col = [pretty_level(col_by, v, level_labels) for v in col_levels]
    row_dim = hv.Dimension(row_by, values=pretty_row)
    col_dim = hv.Dimension(col_by, values=pretty_col)
    hover_cols = [c for c in recs[0] if c not in (row_by, col_by)]

    panels = []
    for name, panel_title in zip(names, resolved_titles, strict=False):
        finite = [r for r in recs if np.isfinite(r.get(name, np.nan))]
        df = pd.DataFrame(
            [
                {
                    **r,
                    row_by: pretty_level(row_by, r[row_by], level_labels),
                    col_by: pretty_level(col_by, r[col_by], level_labels),
                    "value": float(r[name]),
                }
                for r in finite
            ],
            columns=[row_by, col_by, "value", *hover_cols],
        )
        # HeatMap's gridding step reshapes every vdim's values; pandas' own default
        # text dtype is Arrow-backed and refuses reshape (`ArrowStringArray... does
        # not support reshape`), so any text hover column has to be plain numpy
        # object dtype before it reaches hv.HeatMap.
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].astype(object)
        colors = metric_colors(
            name, df["value"].to_numpy(), standard_name=standard_name
        )
        heat = hv.HeatMap(
            df, kdims=[col_dim, row_dim], vdims=["value", *hover_cols]
        ).opts(
            cmap=colors.cmap,
            clim=colors.clim(),
            colorbar=True,
            clabel=panel_title,
            bgcolor=missing_color,
            # a (row_by, col_by) pair absent from df and one present with a
            # non-finite value both grid to NaN once HeatMap bins the categories
            # (categorical_aggregate2d) -- clipping_colors is the bokeh-level knob
            # for that cell colour; bgcolor above only reaches the margin outside
            # the plotted grid, not a NaN cell inside it.
            clipping_colors={"NaN": missing_color},
            xrotation=45,
            title=panel_title,
            frame_width=px[0],
            frame_height=px[1],
            fontsize=fontsize,
            tools=["hover"] if hover else [],
        )
        heat = _mark_clipped(
            heat,
            colors.clim(),
            colors.data_range(),
            log=colors.log,
            label_clipped=colorbar_label_clipped,
        )
        if annotate:
            label_df = df.assign(text=[_fmt_value(name, v) for v in df["value"]])
            heat = heat * hv.Labels(
                label_df, kdims=[col_dim, row_dim], vdims=["text"]
            ).opts(text_font_size=annotation_size, text_color="black")
        panels.append(heat)

    result = panels[0]
    for extra in panels[1:]:
        result = result + extra
    if len(panels) > 1:
        if ncols is None:
            ncols, _nrows = facet_layout(
                len(names), aspect, canvas=resolve_canvas(size, zoom)
            )
        result = result.cols(max(int(ncols), 1)).opts(hv.opts.Layout(shared_axes=False))
    if title:
        result = (
            result.opts(hv.opts.Layout(title=str(title)))
            if len(panels) > 1
            else result.opts(title=str(title))
        )
    return result


def _metrics_series(
    items,
    metrics=("rmse", "bias"),
    color_by: str | None = "variable",
    marker_by: str | None = None,
    rows: str = "metric",
    colors=None,
    groups: dict[str, Any] | None = None,
    level_labels: dict[str, dict[str, str]] | None = None,
    title: str | None = None,
    figsize=None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    hover: bool = True,
    **_,
):
    """Interactive metrics series: lines of metrics against time, hover for the record.

    Every option means what it does in
    :func:`ocean_metrics.plot.metrics_series.metrics_series`, whose
    :func:`~ocean_metrics.plot.metrics_series.build_layout` this draws directly, so the
    two renderers cannot disagree about which records form a line, their order, their
    colour or marker, which panel a line lands in, or a panel's title. Hovering a point
    shows its time, value and (when present) variable, depth, test, reference and ``n``.

    The legend sits on the first panel when every panel draws the same lines, and on
    each panel otherwise (units split a metric into panels with different variables).
    ``figsize`` is accepted for parity but bokeh frames are sized in pixels, so only
    ``size``/``zoom`` change the size. The panels' time axes are linked.

    Returns an ``hv.Overlay`` for a single panel, else an ``hv.Layout`` of them, each
    panel in the cell the static figure gives it (a ragged grid leaves empty cells).
    """
    import pandas as pd

    from ocean_metrics.plot.metrics_series import build_layout
    from ocean_metrics.plot.summary import (
        _apply_groups,
        _resolve_level_labels,
        pretty_level,
    )

    hv = _extension()
    recs = [
        dict(
            i.get("metrics", {}),
            label=i.get("label") or "",
            units=units_text(i.get("units"), statistic_of(i)) or None,
        )
        for i in items
    ]
    if _apply_groups(recs, groups) and not color_by:
        color_by = "group"
    level_labels = _resolve_level_labels(level_labels, recs)
    layout = build_layout(
        recs,
        metrics=metrics,
        color_by=color_by,
        marker_by=marker_by,
        rows=rows,
        colors=colors,
        level_labels=level_labels,
    )

    factor = _canvas_factor(size, zoom)
    # a lone column takes the series width; a grid of columns shares it out, shrinking
    # each panel by less than the full share so they stay readable
    width = SERIES_WIDTH_PX * factor / max(layout.ncols, 1) ** 0.5
    px = frame_px(SERIES_ASPECT, width_px=width)
    fontsize = bokeh_fontsize(px, font_scale=font_scale)

    hover_fields = ("variable", "depth", "test", "reference", "n")

    def _hover_value(field, value):
        if isinstance(value, float | int | np.integer | np.floating):
            return value
        return pretty_level(field, value, level_labels)

    panels = []
    for k, panel in enumerate(layout.panels):
        elements = []
        # one dimension name per panel: holoviews links axes by dimension name, so two
        # panels drawing different metrics (or one metric in different units) must not
        # share a y name -- the visible label is the panel's own title
        ydim = hv.Dimension(f"panel{k}", label=panel.title)
        first_with_legend = layout.uniform and k == 0
        show_legend = first_with_legend or not layout.uniform
        for line in panel.lines:
            frame = pd.DataFrame(
                {
                    "time": pd.to_datetime(line.x),
                    ydim.name: line.y,
                    **{
                        f: [_hover_value(f, r.get(f)) for r in line.recs]
                        for f in hover_fields
                        if any(f in r for r in line.recs)
                    },
                }
            )
            for col in frame.columns:
                if not pd.api.types.is_numeric_dtype(frame[col]) and col != "time":
                    frame[col] = frame[col].astype(object)
            vdims = [c for c in frame.columns if c != "time"]
            elements.append(
                hv.Curve(frame, kdims=["time"], vdims=vdims, label=line.label).opts(
                    color=line.color,
                    line_width=1.6,
                    show_legend=show_legend,
                    tools=[],
                )
            )
            elements.append(
                hv.Scatter(frame, kdims=["time"], vdims=vdims, label=line.label).opts(
                    color=line.color,
                    marker=_BOKEH_MARKERS[line.marker_index % len(_BOKEH_MARKERS)],
                    size=6,
                    show_legend=False,
                    tools=["hover"] if hover else [],
                )
            )
        if panel.metric == "bias":
            elements.append(
                hv.HLine(0).opts(color="#b3b3b3", line_width=1, line_dash="solid")
            )
        overlay = hv.Overlay(elements).opts(
            hv.opts.Overlay(
                title=panel.title,
                frame_width=px[0],
                frame_height=px[1],
                fontsize=fontsize,
                legend_position="right",
                show_legend=show_legend,
                ylabel=panel.title,
                xlabel="",
            )
        )
        panels.append(overlay)

    if len(panels) == 1:
        return panels[0].opts(title=str(title)) if title else panels[0]
    # place each panel at its own (row, col), as the static figure does: a ragged grid
    # (a metric split by units into more columns than its neighbour) leaves cells
    # empty, and a flat Layout would slide later panels left into them
    by_cell = {(p.row, p.col): ov for p, ov in zip(layout.panels, panels, strict=True)}
    cells = [
        by_cell.get((r, c), hv.Empty())
        for r in range(layout.nrows)
        for c in range(layout.ncols)
    ]
    result = hv.Layout(cells).cols(layout.ncols).opts(hv.opts.Layout(shared_axes=True))
    return result.opts(hv.opts.Layout(title=str(title))) if title else result


#: Name of the dimension a movie's frames vary along, i.e. what the slider is labelled.
#: A movie's frames are usually time steps, but not necessarily — the static renderer
#: calls the per-frame text a ``frame_label`` for the same reason — so the neutral name
#: is the honest one.
FRAME_DIM = "frame"


#: Cell count past which ``rasterize="auto"`` turns datashader on. Above roughly this,
#: bokeh is being asked to ship and hit-test more quads than a screen has pixels, so
#: rendering server-side to an image is both faster and no less accurate — the mesh was
#: never resolvable at that size anyway. Below it, the raw mesh is sharper on zoom.
RASTERIZE_ABOVE_CELLS = 100_000


def _check_tiles(tiles: str | bool | None) -> str | bool | None:
    """Return ``tiles`` once confirmed to name a real tile source.

    ``True`` means hvplot's own default basemap (OpenStreetMap) and needs no lookup;
    any other string is checked against :mod:`geoviews.tile_sources` because a typo is
    otherwise reported as ``"cannot swap from dimension 'lon'"`` from deep inside
    hvplot's projection handling, which names neither the argument at fault nor
    anything a reader could act on.

    Also where every tiled map's cartopy/PROJ pairing gets checked (see
    :func:`~ocean_metrics.plot.proj_check.warn_projection_skew`): drawing data under web
    tiles is exactly the case that reprojects PlateCarree -> Web Mercator, which is what
    that skew corrupts.
    """
    if not tiles:
        return tiles
    from ocean_metrics.plot.proj_check import warn_projection_skew

    warn_projection_skew()
    if tiles is True:
        return tiles
    try:
        from geoviews import tile_sources
    except ImportError:  # pragma: no cover - geoviews ships in environment.yml
        return tiles
    known = sorted(tile_sources.tile_sources)
    if tiles not in known:
        raise ValueError(
            f"unknown tile source {tiles!r}. geoviews offers: {', '.join(known)}"
        )
    if tiles.startswith("Carto"):
        warnings.warn(
            f"{tiles!r} now requires a Carto API key that geoviews has no way to "
            "supply, so its tiles render watermarked with 'API KEY REQUIRED'. Use "
            "tiles='EsriOceanBase' or tiles='OSM' instead.",
            stacklevel=2,
        )
    return tiles


def _tiles_for(tiles, *fields):
    """Return ``tiles``, downgraded to ``None`` when a field genuinely straddles.

    Web tiles are Web Mercator, whose frame is fixed at ±180 -- a domain that
    actually straddles the antimeridian (a Pacific model crossing the dateline)
    projects there as two disjoint pieces meeting at ±2e7 metres, so the tiled
    quadmesh renders split across the map rather than as one contiguous field.
    There is no tiled frame that keeps such a domain whole, so the basemap is
    dropped in favour of the offline coastline (:func:`_offline_coastline`) rather
    than shipping a broken map; pass ``tiles=False`` to silence the warning.

    Tested with :func:`~ocean_metrics.align.natural_convention` rather than
    :func:`_output_projection`'s broader "any longitude past 180" check: a model
    stored 0-360 natively but sitting entirely east of it (a Gulf of Mexico grid at
    260-270°, say, reaching the renderer straight off a model-only
    :class:`~ocean_metrics.field.Field` with no reference to harmonize it) also has
    ``lon.max() > 180`` without straddling anything -- Web Mercator wraps 260-270
    into one contiguous -100…-90 slice, no seam involved. Downgrading tiles for a
    domain like that would drop a feature that works fine; the natural-convention
    test only answers yes for a domain that would actually split.
    """
    if not tiles or not any(natural_convention(f) == "0-360" for f in fields):
        return tiles
    warnings.warn(
        "a web tile basemap is fixed in Web Mercator's ±180 frame, which splits "
        "this dateline-straddling domain at the seam -- falling back to the "
        "offline coastline outline instead. Pass tiles=False to silence this.",
        stacklevel=2,
    )
    return None


def _should_rasterize(da, rasterize) -> bool:
    """Resolve ``rasterize=True/False/"auto"`` for one frame.

    ``"auto"`` is a real choice rather than a hedge: the right answer depends on the
    mesh, and a movie of a model field is usually far past the size where shipping every
    quad to the browser stops being sensible, while the small synthetic grids in the
    tests are far below it. Datashader is optional, so a missing one means False rather
    than an import error at draw time.
    """
    if rasterize != "auto":
        return bool(rasterize)
    if int(np.prod(da.shape)) <= RASTERIZE_ABOVE_CELLS:
        return False
    try:
        import datashader  # noqa: F401
    except ImportError:  # pragma: no cover - datashader is present in environment.yml
        warnings.warn(
            f"{int(np.prod(da.shape)):,} cells per frame would be worth rasterizing, "
            "but datashader is not installed; drawing the raw mesh instead "
            "(conda install -c conda-forge datashader).",
            stacklevel=2,
        )
        return False
    return True


#: Frames bigger than this stay dask-backed rather than being loaded up front.
#: Below it, one parallel read replaces a read per frame (see _preload_frames); above
#: it, holding every raw frame in memory at once is the greater risk, so the movie
#: draws from the store frame by frame instead.
PRELOAD_FRAMES_BELOW_BYTES = 4 * 1024**3


def _preload_frames(da):
    """Load the movie's frames into memory once, when they fit.

    A dask-backed field goes back to its store for every frame drawn — after the colour
    limits already read the whole thing once — so a movie of N frames pays N+1 reads,
    one at a time. One ``.load()`` up front turns that into a single parallel read that
    every frame then slices in memory. Fields past
    :data:`PRELOAD_FRAMES_BELOW_BYTES` keep the lazy per-frame reads and say so, since
    an ``every=`` or a coarser ``aggregate=`` is the real fix at that size.
    """
    if getattr(da, "chunks", None) is None:
        return da
    if da.nbytes > PRELOAD_FRAMES_BELOW_BYTES:
        warnings.warn(
            f"the movie's frames are {da.nbytes / 1024**3:.1f} GB, too much to hold in "
            "memory at once, so each frame reads from the store as it is drawn — "
            "expect the movie to take a while to build. Thin it with every= or a "
            "coarser aggregate= for a quicker one.",
            stacklevel=2,
        )
        return da
    return da.load()


def _coastline_clips(
    lon0: float, lon1: float, central: float
) -> list[tuple[float, float, float]]:
    """Split a longitude span into ``(west, east, shift)`` coastline clips.

    Natural Earth geometry lives in −180…180; the movie is drawn in a frame that is
    either that same ±180 (``central=0``) or the 180-centred one
    :func:`_output_projection` picks for a straddling domain (``central=180``), whose
    ``x = (lon % 360) - 180`` puts its seam at Natural Earth's longitude 0. A grid's
    ``lon0…lon1`` may be spelled in either convention (or, padded, run past 360°), so
    each clip is a span in Natural Earth's own coordinates plus the one fixed ``shift``
    that carries it into the output frame — never a per-point modulo, which would send a
    coastline crossing the seam (Britain and Iberia, in the Pacific frame) to opposite
    edges with a stroke the full width of the map between them. Every clip's shifted
    image lies inside −180…180, so no stroke can cross the seam, and for a span of up to
    360° no two clips overlap.
    """
    clips = []
    # ``copy``: which 360°-wide copy of the globe the span is spelled in; ``wrap``:
    # which 360°-wide copy of the output frame a clip lands in
    for copy in (-360.0, 0.0, 360.0):
        for wrap in (-360.0, 0.0, 360.0):
            shift = wrap - central
            west = max(-180.0, lon0 - copy, -180.0 - shift)
            east = min(180.0, lon1 - copy, 180.0 - shift)
            if east > west:
                clips.append((west, east, shift))
    return clips


def _offline_coastline(
    *fields,
    extent: tuple[float, float, float, float] | None = None,
    geo: bool = True,
    tiles=None,
    land: bool | float = True,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    per_frame: bool = False,
):
    """Return the offline coastline as one static ``hv.Path``, clipped to the map.

    Every untiled interactive map — a still figure or a movie — draws this once-built
    path instead of hvplot's own ``coastline`` overlay. That overlay is a geoviews
    ``Feature``, and a Feature is lazy: rendering it projects the whole world's
    coastline geometry from scratch, once for every panel of a figure (~10 s for a
    four-panel map at the 10m scale) and once per frame of an embedded movie (0.6–1.2 s
    and ~1.5 MB of page *per frame*), dominating everything else either does. The
    coastline never changes between panels or frames, so it is built here exactly once:
    clipped to the map's own extent (plus margin to pan into) and returned as a plain
    holoviews Path, in the map's own output frame, that no geoviews machinery touches
    again — and the one object is overlaid on every panel of the figure. A map with
    tiles doesn't need it at all, the basemap drawing the coast.

    It is therefore ``None`` straight away when there is nothing to draw: ``geo=False``
    (a section has no coast), ``tiles`` truthy, or ``land=False``. ``land`` mirrors the
    static renderer's option of the same name, except that there is no land *fill* here
    (these panels draw data through land, unlike the opaque grey the static renderer
    paints by default — see ``matplotlib_renderer._basemap``), so a float has no fill to
    fade and is treated as truthy; only ``land=False`` has a visible effect, dropping
    the coastline outline too for a fully bare map.

    The extent is measured off ``fields``' own lon/lat, or given outright as
    ``extent=(lon0, lon1, lat0, lat1)`` for a map with no field to measure (see
    :func:`_locations`), which is always drawn in plain PlateCarree degrees.

    ``coastline_resolution`` (see :mod:`ocean_metrics.plot.coastline`) picks the Natural
    Earth scale: ``"auto"`` (the default) resolves against the data's own extent, the
    unpadded one the static renderer's view has, unless ``per_frame`` says otherwise; a
    fixed ``"110m"``/``"50m"``/``"10m"`` pins one; a GSHHS scale falls back to its
    nearest Natural Earth neighbour and warns, since this path is built from Natural
    Earth geometry only.

    ``per_frame`` is for a path that an embedded movie sends again with every frame, so
    its size is paid once per frame rather than once. A movie resolves ``"auto"``
    against the padded clip box instead of the data's extent: that box is twice as wide,
    which usually lands on a coarser scale and a lighter path (on a 10°×8° domain the
    10m scale adds ~44 KB to every frame) at the price of a coastline less detailed than
    a still of the same field. A fixed scale or a GSHHS request never consults the
    extent, so it is the same either way.

    That output frame is plain PlateCarree degrees for most domains, but one straddling
    the antimeridian is drawn in :func:`_output_projection`'s 180-centred frame instead
    (the same test :func:`_tiles_for` uses to decide tiles cannot show such a domain at
    all) — so the coastline's x is shifted into that frame too, or it would land 180°
    away from the mesh it is meant to outline. That frame's seam is Natural Earth's
    longitude 0, so the coastline is cut there (see :func:`_coastline_clips`) rather
    than drawn across it: a coast that crossed the seam whole would be a stroke the
    width of the map. The margin is capped at one turn of the globe for the same reason
    — past that it would only draw every coast twice. ``apply_ranges=False`` keeps the
    clip margin from widening the view.

    Returns ``None`` when the coastline cannot be built (no cartopy, or Natural Earth
    data unavailable offline) — a map without an outline still draws.
    """
    if not geo or tiles or land is False:
        return None
    import holoviews as hv

    # 180 for a domain _output_projection would centre the mesh on (straddling the
    # antimeridian); 0 -- no shift in _coastline_clips -- for every other domain,
    # leaving today's coordinates untouched. An explicit extent has no field to ask,
    # and is plain degrees.
    if extent is not None:
        central = 0.0
    else:
        central = (
            180.0 if any(_output_projection(f) is not None for f in fields) else 0.0
        )

    try:
        import cartopy.feature as cfeature
        from shapely.geometry import box

        if extent is not None:
            lon0, lon1, lat0, lat1 = (float(v) for v in extent)
        else:
            lons = np.concatenate([np.asarray(f["lon"]).ravel() for f in fields])
            lats = np.concatenate([np.asarray(f["lat"]).ravel() for f in fields])
            lon0, lon1 = float(np.nanmin(lons)), float(np.nanmax(lons))
            lat0, lat1 = float(np.nanmin(lats)), float(np.nanmax(lats))
        # a still resolves "auto" against the data's own extent, before the margin below
        # widens it -- the same extent the static renderer's view has
        data_extent = (lon0, lon1, lat0, lat1)
        pad_x, pad_y = 0.5 * max(lon1 - lon0, 1e-3), 0.5 * max(lat1 - lat0, 1e-3)
        lat0, lat1 = max(lat0 - pad_y, -90.0), min(lat1 + pad_y, 90.0)
        lon0_padded, lon1_padded = lon0 - pad_x, lon1 + pad_x
        if lon1_padded - lon0_padded > 360.0:
            # a wide domain's margin would wrap past one full turn of the globe and
            # clip the same coast twice; one turn, centred on the domain, is the most
            # anything can pan into
            mid = 0.5 * (lon0 + lon1)
            lon0_padded, lon1_padded = mid - 180.0, mid + 180.0
        # a movie re-sends the path in every frame, so it resolves "auto" against the
        # padded clip box (after the one-turn cap) and keeps the coarser, lighter scale
        ne_resolution = nearest_ne_resolution(
            normalize_coastline_resolution(coastline_resolution),
            extent=(lon0_padded, lon1_padded, lat0, lat1) if per_frame else data_extent,
        )
        geoms = list(
            cfeature.NaturalEarthFeature(
                "physical", "coastline", ne_resolution
            ).geometries()
        )
        segments = []
        for west, east, shift in _coastline_clips(lon0_padded, lon1_padded, central):
            clip = box(west, lat0, east, lat1)
            for geom in geoms:
                gx0, gy0, gx1, gy1 = geom.bounds
                if gx1 < west or gx0 > east or gy1 < lat0 or gy0 > lat1:
                    continue
                piece = geom.intersection(clip)
                if piece.is_empty:
                    continue
                for line in getattr(piece, "geoms", [piece]):
                    coords = np.asarray(line.coords)
                    if len(coords) >= 2:
                        xy = coords[:, :2].copy()
                        xy[:, 0] += shift
                        segments.append(xy)
    except Exception as err:  # pragma: no cover - depends on local NE cache/network
        warnings.warn(
            f"could not build the offline coastline overlay ({err}); the map draws "
            "without one. Natural Earth data downloads on first use, so a machine "
            "that has never drawn a coastline needs to be online once.",
            stacklevel=2,
        )
        return None
    # one NaN-separated array rather than one array per segment: bokeh breaks the line
    # at NaN either way, and holoviews walks every segment of a Path on every frame it
    # renders — a few hundred of them (islands, mostly) cost ~0.2s per embedded frame
    nan_row = np.full((1, 2), np.nan)
    merged = np.concatenate(
        [arr for seg in segments for arr in (seg, nan_row)][:-1] or [np.empty((0, 2))]
    )
    return hv.Path([merged]).opts(
        color="black", line_width=1, apply_ranges=False, show_legend=False
    )


def _to_mercator(lons, lats):
    """Project geographic ``lons``/``lats`` to Web Mercator (metres).

    Shared by :func:`_locations` (its extent rectangles) and :func:`_domain_overlay`
    (a domain outline) — both draw plain holoviews elements under web tiles, which
    take no part in geoviews's automatic projection and so need this done by hand.
    This is the one function in the module that always does a real PlateCarree ->
    Web Mercator transform by hand, so it checks for itself rather than trusting
    every caller to have checked first (see :func:`~ocean_metrics.plot.proj_check`).
    """
    import cartopy.crs as ccrs

    from ocean_metrics.plot.proj_check import warn_projection_skew

    warn_projection_skew()
    pts = ccrs.GOOGLE_MERCATOR.transform_points(
        ccrs.PlateCarree(),
        np.asarray(lons, dtype=float),
        # Web Mercator diverges at the poles; clamp to its own limit
        np.clip(np.asarray(lats, dtype=float), -85.06, 85.06),
    )
    return pts[:, 0], pts[:, 1]


def _domain_overlay(domain, da, *, geo: bool = True, tiles=None):
    """Return the model-domain outline as one dashed ``hv.Path`` in the panel's frame.

    Plain holoviews rather than a geoviews element — the same choice
    :func:`_offline_coastline` and :func:`_locations` make, and for the same reason: a
    geoviews element re-projects its geometry from scratch on every render, fine once
    but ruinous embedded in a movie. The ring is moved into the panel's frame by
    :func:`_overlay_xform` — Web Mercator under tiles, the 180-centred shift on a
    dateline-straddling field, and otherwise a wrap into ±180 (a no-op for a ring
    already spelled that way). ``domain`` accepts either spelling
    :func:`~ocean_metrics.plot.matplotlib_renderer.domain_ring` does — the bbox this
    option has always taken, or the true-perimeter ring a curvilinear source's catalog
    entry supplies. Returns ``None`` when there is nothing to draw.
    """
    from ocean_metrics.plot.matplotlib_renderer import domain_ring

    ring = domain_ring(domain)
    if ring is None:
        return None
    import holoviews as hv

    xs, ys = ring[:, 0].astype(float), ring[:, 1].astype(float)
    xs, ys = _overlay_xform(da, tiles, geo=geo)(xs, ys)
    return hv.Path([np.column_stack([xs, ys])]).opts(
        color="black",
        line_dash="dashed",
        line_width=1,
        apply_ranges=False,
        show_legend=False,
    )


def _frame_map(keys: list[str], draw, *, frame_dim: str | None = None):
    """Return a ``HoloMap`` holding every frame, drawn up front.

    A lazy ``DynamicMap`` was tried here instead: it draws only the frame you're looking
    at, so opening costs one frame however many there are. But it draws that frame by
    sending the slider's new value back through a live Panel↔kernel comm channel — a
    channel that has to be bound perfectly to work at all, and in practice often isn't
    (``pn.extension()`` running mid-cell, VS Code's own comm mode, a notebook that has
    been exported or reopened with no kernel behind it). When it isn't bound the slider
    moves and the plot doesn't, with no error to say why. Eager frames have no channel to
    lose: every frame is embedded in the display itself (see :func:`_with_widget`), so
    stepping through them is plain client-side JavaScript.

    What makes this affordable again is ``rasterize`` — past
    :data:`RASTERIZE_ABOVE_CELLS` each frame is a small fixed-size image rather than a
    full quadmesh, so building and embedding all of them costs a fraction of what it
    would for the raw mesh. The cost that remains is display time and page size, both
    proportional to frame count; ``every=`` and the static renderer's mp4 are the levers
    for a movie long enough for that to matter (see docs/guide/plots.md).
    """
    import holoviews as hv

    dim = hv.Dimension(frame_dim or FRAME_DIM, values=keys)
    return hv.HoloMap({key: draw(i) for i, key in enumerate(keys)}, kdims=[dim])


def _subject(item: dict[str, Any]) -> str:
    """Return what the movie is *of*: variable, depth and source, as the item has them.

    A frame label alone ("2010-01-29") says which frame you are looking at and nothing
    about what it shows — fine on a figure with a caption, thin on a plot you scrolled
    back to a week later. The static renderer has a suptitle for this; here the panel
    title is the only place, so it carries both, and ``title=`` still overrides.

    Every part is optional, because an item assembled by hand may carry none of them.
    """
    from ocean_metrics.plot.matplotlib_renderer import field_title

    # field_title is the package's one spelling of "which variable is this" (it goes
    # through vars.short_name, as every legend and axis label does); the depth and the
    # source are what a movie can add to it, having only the panel title to say them in
    parts = [field_title(item.get("standard_name")), item.get("depth")]
    subject = ", ".join(str(p) for p in parts if p)
    source = item.get("label")
    if source and subject:
        return f"{source}: {subject}"
    return subject or (str(source) if source else "")


def _unique_keys(labels) -> list[str]:
    """Make slider values unique, since a ``HoloMap`` key identifies a frame.

    Two frames sharing a key do not draw twice — the second replaces the first and the
    movie quietly loses a frame. Labels are usually unique already (see
    :func:`~ocean_metrics.plot.matplotlib_renderer.frame_labels`, which refines datetimes
    until they are), so this is the backstop for the cases that cannot be refined: two
    comparisons in one set carrying the same label, say.
    """
    seen: dict[str, int] = {}
    out = []
    for label in labels:
        seen[label] = seen.get(label, 0) + 1
        out.append(label if seen[label] == 1 else f"{label} ({seen[label]})")
    return out


def _frame_keys(frames) -> list[str]:
    """One slider value per frame: its ``frame_label``, else its position.

    Strings rather than the labels' own types because a bokeh slider over discrete
    values shows them verbatim, and ``"2012-01-15"`` is what a viewer wants to read.
    Positions fill in for frames carrying no label, so the widget still steps.
    """
    return _unique_keys(
        [str(f.get("frame_label") or f"frame {i + 1}") for i, f in enumerate(frames)]
    )


def _facet_movie(
    item: dict[str, Any],
    geo=True,
    title: str | None = None,
    shared_limits: bool = True,
    every: int = 1,
    fps: int = 8,
    widget: str = "slider",
    save=None,
    font_scale: float = 1.0,
    width_px: float = SOLO_PANEL_WIDTH_PX,
    axis_labels: tuple[str, str] | None = ("longitude", "latitude"),
    size=None,
    zoom: float = 1.0,
    hover: bool = False,
    rasterize: bool | str = "auto",
    tiles: str | bool | None = True,
    domain=None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    colorbar_label_clipped: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    **_,
):
    """One source's facet axis on a slider: the interactive twin of ``facet_movie``.

    Where :func:`_field_facet` lays the axis out as panels, this steps through it in
    place — the same field, the same labels, one panel at a time. For a long axis that
    is the more useful of the two: forty panels on a page are each too small to read,
    while forty frames are full size and a drag apart.

    Every frame is drawn and embedded up front (see :func:`_frame_map`), so the slider
    works with no live kernel behind it — in an exported notebook exactly as in a
    running one.

    Being the only panel on the page, it gets the page: the frame is
    :data:`SOLO_PANEL_WIDTH_PX` rather than the third-of-a-row every other family draws
    at (override with ``width_px``). Axis titles are shortened for the same reason — a
    ROMS coordinate's own ``long_name`` is "longitude of rho-points (degrees East)",
    which bokeh truncates anyway; pass ``axis_labels=None`` to keep whatever the
    coordinates say.

    Three knobs exist because a movie is watched rather than inspected, and the defaults
    that suit a single still do not suit a hundred frames of a model grid:

    * ``hover=False`` — a hover readout makes bokeh hit-test every quad. Worth it on one
      map you are reading values off; pure cost on a movie you are watching. Pass
      ``True`` to get it back.
    * ``rasterize="auto"`` — render the mesh to an image with datashader once it is
      bigger than :data:`RASTERIZE_ABOVE_CELLS`. See :func:`_should_rasterize`.
    * ``tiles=True`` — a basemap under the field (OpenStreetMap by default), on by
      default since a notebook watching a movie is on the web already. Pass a
      :mod:`geoviews.tile_sources` name (e.g. ``tiles="EsriTerrain"`` or
      ``"EsriOceanBase"``) for a different one, or ``tiles=False`` for a
      notebook that has to work offline — which swaps the basemap for a static
      coastline outline at ``coastline_resolution`` (see :func:`_offline_coastline` for
      why no interactive map uses hvplot's own). Has no effect when ``tiles`` is
      truthy, the basemap drawing the coast already.

    ``land=False`` drops that static coastline outline too (a fully bare map); it has
    no effect when ``tiles`` is truthy, for the same reason ``tiles`` overrides
    ``coastline_resolution`` above.

    One colour scale for the whole movie, as statically, and for the same reason — a
    scale that moved with the slider would make a change in the ruler look like a change
    in the field. ``robust`` means what it does in
    :func:`~ocean_metrics.plot.matplotlib_renderer._limits`. ``vmin``/``vmax`` pin an
    exact colour range instead, overriding ``robust`` wherever either end is given.

    What the movie is *of* joins each frame's title (``GOM_bgc: alkalinity, surface —
    2013-01-16``) rather than sitting above it as the static suptitle does: bokeh's only
    title here is the panel's own, and a fixed one set on the map would replace the
    frame labels rather than joining them. Same substitution :func:`_field_row` makes
    for a row label. The variable is spelled by
    :func:`~ocean_metrics.plot.matplotlib_renderer.field_title`, so it reads the same here
    as on a static figure; the depth and source are what a movie adds, having nowhere
    else to put them. An explicit ``title=`` replaces the subject outright and
    ``title=""`` leaves the frame labels bare.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot.matplotlib_renderer import (
        _one_facet_axis,
        _select_frames,
        frame_labels,
    )

    _extension()
    factor = _canvas_factor(size, zoom)
    field = item["field"]
    facet_dim = _one_facet_axis(field, item.get("facet_dim"))
    indices = _select_frames(list(range(int(field.sizes[facet_dim]))), every)
    labels = (
        frame_labels(field[facet_dim])
        if facet_dim in field.coords
        else [f"frame {i + 1}" for i in range(int(field.sizes[facet_dim]))]
    )
    keys = _unique_keys([labels[i] for i in indices])

    statistic = statistic_of(item)

    units = units_text(item.get("units"), statistic)
    standard_name = item.get("standard_name")
    seq, _div = cmaps_for(standard_name, statistic=statistic)
    log = is_log(standard_name, statistic)
    frames_da = _preload_frames(field.isel({facet_dim: indices}))
    if shared_limits:
        # the selected frames *are* the whole field unless every= thinned them, so the
        # loaded copy can feed the colour limits too, instead of a second full read of
        # a lazy store
        scope = frames_da if len(indices) == int(field.sizes[facet_dim]) else field
    else:
        scope = frames_da.isel({facet_dim: 0})
    vmin, vmax = _variable_limits(
        standard_name, statistic, scope, log=log, robust=robust, vmin=vmin, vmax=vmax
    )
    if log:
        vmin = max(vmin, 1e-6)
    # the bar is built once for the slider, so its ends are marked for every frame
    reach = _data_range(frames_da, log=log)
    raster = _should_rasterize(frames_da.isel({facet_dim: 0}), rasterize)
    tiles = _tiles_for(_check_tiles(tiles), frames_da)
    # with tiles the basemap draws the coast; without them a static, once-built
    # outline stands in for the per-frame Feature that hvplot would overlay
    coast = _offline_coastline(
        frames_da,
        geo=geo,
        tiles=tiles,
        land=land,
        coastline_resolution=coastline_resolution,
        per_frame=True,
    )
    outline = _domain_overlay(domain, frames_da, geo=geo, tiles=tiles)
    subject = _subject(item) if title is None else title

    def draw(position: int):
        frame = frames_da.isel({facet_dim: position})
        mesh = _quadmesh(
            frame,
            # what is being shown, then which frame of it — the subject stays put while
            # the timestamp changes, so the eye is not re-reading the whole title every
            # frame to find the part that moved
            title=f"{subject} — {keys[position]}" if subject else keys[position],
            cmap=seq,
            clim=(vmin, vmax),
            data_range=reach,
            units=units,
            statistic=statistic,
            geo=geo,
            log=log,
            font_scale=font_scale,
            canvas_factor=factor,
            width_px=width_px,
            axis_labels=axis_labels,
            hover=hover,
            rasterize=raster,
            tiles=tiles,
            project=True,
            label_clipped=colorbar_label_clipped,
        )
        for overlay in (coast, outline):
            if overlay is not None:
                mesh = mesh * overlay
        return mesh

    movie = _frame_map(keys, draw)
    movie = _with_widget(movie, widget=widget, fps=fps, frame_dim=FRAME_DIM)
    if save:
        _save_interactive(movie, save)
    return movie


def _field_movie(
    items,
    labels=None,
    geo=True,
    shared_axes: bool = True,
    metric_keys=DEFAULT_METRIC_KEYS,
    title: str | None = None,
    font_scale: float = 1.0,
    shared_limits: bool = True,
    every: int = 1,
    fps: int = 8,
    widget: str = "slider",
    save=None,
    size=None,
    zoom: float = 1.0,
    hover: bool = False,
    rasterize: bool | str = "auto",
    tiles: str | bool | None = True,
    domain=None,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    robust: bool | float = False,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label_clipped: bool = False,
    **_,
):
    """Put the same row on a slider: the interactive counterpart of a movie.

    Where the static renderer encodes the frames into an mp4, this returns three
    ``HoloMap``s — test, reference and difference — sharing one ``frame`` dimension, so
    a single widget steps all three panels together. Stepping *is* the interactive form
    of playing: you can hold a frame, go back one, and hover a cell for its value, none
    of which an mp4 can do. ``widget="player"`` swaps the slider for a play/pause
    scrubber, at ``fps``, for when it should just run; ``"dropdown"`` gives holoviews'
    own default control.

    ``tiles=True`` (the default) puts a basemap under all three panels, including the
    difference — the field there is largely empty near the coast, which a basemap fills
    in the same way it does for :func:`_facet_movie`. Pass a :mod:`geoviews.tile_sources`
    name for a different map, or ``tiles=False`` for a notebook that has to work
    offline, which swaps the basemap for one static coastline outline shared by all
    three panels, at ``coastline_resolution`` (see :func:`_offline_coastline`).
    ``land=False`` drops that outline too, for a fully bare map; it has no effect
    when ``tiles`` is truthy, for the same reason ``tiles`` overrides
    ``coastline_resolution`` above.

    The colour scale is fixed across frames exactly as it is statically (see
    :func:`~ocean_metrics.plot.matplotlib_renderer.field_movie`), and for the same
    reason — a scale that moves as you drag the slider makes the field look like it is
    changing when only the ruler is. ``shared_limits=True`` derives it from every frame,
    ``False`` from the first. ``robust`` means what it does in
    :func:`~ocean_metrics.plot.matplotlib_renderer._limits`.

    ``vmin``/``vmax`` pin the test/reference colour scale as in the static renderer's
    :func:`field_facet`; the difference panel keeps its own.

    ``save`` writes a self-contained HTML page, the interactive analogue of the static
    renderer's mp4; anything else is left to the static renderer, which is what can
    write a video.
    """
    from ocean_metrics.colormaps import is_log
    from ocean_metrics.plot.matplotlib_renderer import _select_frames

    hv = _extension()
    factor = _canvas_factor(size, zoom)
    if not items:
        raise ValueError("a movie needs at least one frame, got none")
    items = _select_frames(list(items), every)
    keys = _frame_keys(items)

    first = items[0]
    statistic = statistic_of(first)
    units = units_text(first.get("units"), statistic)
    standard_name = first.get("standard_name")
    seq, div = cmaps_for(standard_name, statistic=statistic)
    log = is_log(standard_name, statistic)

    # One clim for the whole movie, from every frame or just the first. Computed here
    # rather than per panel because _quadmesh is called once per frame per panel and
    # would otherwise re-derive a different scale for each.
    raster = _should_rasterize(items[0]["aligned"]["reference"], rasterize)
    tiles = _tiles_for(
        _check_tiles(tiles), first["aligned"]["test"], first["aligned"]["reference"]
    )
    # one static coastline for all three panels and every frame (the frames share the
    # aligned grid); with tiles the basemap draws the coast instead
    coast = _offline_coastline(
        first["aligned"]["test"],
        first["aligned"]["reference"],
        geo=geo,
        tiles=tiles,
        land=land,
        coastline_resolution=coastline_resolution,
        per_frame=True,
    )
    outline = _domain_overlay(domain, first["aligned"]["test"], geo=geo, tiles=tiles)
    scope = items if shared_limits else items[:1]
    lo, hi = _variable_limits(
        standard_name,
        statistic,
        *[f["aligned"]["test"] for f in scope],
        *[f["aligned"]["reference"] for f in scope],
        log=log,
        robust=robust,
        vmin=vmin,
        vmax=vmax,
    )
    if log:
        lo = max(lo, 1e-6)
    dmax = difference_limit(
        np.concatenate([np.asarray(f["aligned"]["difference"]).ravel() for f in scope])
    )

    # one bar per panel serves the whole slider, so its ends are marked for every frame
    reach = _data_range(
        *[f["aligned"]["test"] for f in items],
        *[f["aligned"]["reference"] for f in items],
        log=log,
    )
    diff_reach = _data_range(*[f["aligned"]["difference"] for f in items])

    def draw(position: int, panel: int):
        mesh = _panel_mesh(position, panel)
        for overlay in (coast, outline):
            if overlay is not None:
                mesh = mesh * overlay
        return mesh

    def _panel_mesh(position: int, panel: int):
        item = items[position]
        aligned = item["aligned"]
        tl, rl = labels or item.get("labels") or ("test", "reference")
        if panel == 0:
            # the frame label goes on the test panel's title as well as on the slider:
            # the static renderer draws it in the panel, and a saved page is read the
            # same way a figure is
            return _quadmesh(
                aligned["test"],
                title=f"{keys[position]} — {tl}",
                cmap=seq,
                clim=(lo, hi),
                data_range=reach,
                units=units,
                statistic=statistic,
                geo=geo,
                log=log,
                font_scale=font_scale,
                canvas_factor=factor,
                hover=hover,
                rasterize=raster,
                tiles=tiles,
                project=True,
                label_clipped=colorbar_label_clipped,
            )
        if panel == 1:
            return _quadmesh(
                aligned["reference"],
                title=str(rl),
                cmap=seq,
                clim=(lo, hi),
                data_range=reach,
                units=units,
                statistic=statistic,
                geo=geo,
                log=log,
                font_scale=font_scale,
                canvas_factor=factor,
                hover=hover,
                rasterize=raster,
                tiles=tiles,
                project=True,
                label_clipped=colorbar_label_clipped,
            )
        summary = _metrics_summary(item.get("metrics"), metric_keys)
        return _quadmesh(
            aligned["difference"],
            title=f"difference ({summary})" if summary else "difference",
            cmap=div,
            clim=(-dmax, dmax),
            data_range=diff_reach,
            units=f"test − reference {units}".strip(),
            statistic=statistic,
            geo=geo,
            font_scale=font_scale,
            canvas_factor=factor,
            hover=hover,
            rasterize=raster,
            tiles=tiles,
            project=True,
            label_clipped=colorbar_label_clipped,
        )

    # three maps over one shared frame dimension, so a single widget steps all three
    maps = [_frame_map(keys, lambda i, p=panel: draw(i, p)) for panel in range(3)]
    layout = (maps[0] + maps[1] + maps[2]).opts(hv.opts.Layout(shared_axes=shared_axes))
    if title:
        layout = layout.opts(title=str(title))
    layout = _with_widget(layout, widget=widget, fps=fps, frame_dim=FRAME_DIM)
    if save:
        _save_interactive(layout, save)
    return layout


#: Cached on first use — (pane class, player class) whose notebook repr embeds every
#: frame instead of asking a live kernel to draw the next one. Built lazily because
#: panel, like the rest of this module, is imported only once bokeh is actually needed.
_EMBED_TYPES: tuple[type, type] | None = None


def _embed_types() -> tuple[type, type]:
    """Return (pane, player) classes whose repr bakes in every frame.

    A stock ``pn.pane.HoloViews`` repr draws only the current frame and leaves the rest
    to be requested over a live comm channel — see :func:`_frame_map` for why that
    channel is the thing actually breaking the slider. Forcing ``embed=True`` for the
    repr runs the same machinery ``pane.save(embed=True)`` already uses, which bakes
    every frame's data into the page up front: no comm, no kernel, nothing to lose.

    ``comms="default"`` has to be forced alongside it: panel checks for a VS Code or
    ipywidgets comm *before* it checks ``config.embed``, and takes that live-kernel path
    instead if one is available (VS Code is, whenever ``jupyter_bokeh`` is installed) —
    which would put the very channel this is working around back in the loop.

    A stock ``pn.widgets.Player``'s embedded states are also one short: it lists
    ``range(start, end, step)``, which is end-exclusive, so the last frame of the movie
    never makes it into the page. The subclass below lists ``end + step`` instead.
    """
    global _EMBED_TYPES
    if _EMBED_TYPES is None:
        import panel as pn

        class _EmbeddedHoloViews(pn.pane.HoloViews):
            def _repr_mimebundle_(self, include=None, exclude=None):
                with pn.config.set(embed=True, comms="default"):
                    return super()._repr_mimebundle_(include, exclude)

        class _EmbedPlayer(pn.widgets.Player):
            def _get_embed_state(self, root, values=None, max_opts=3):
                if values is None:
                    values = list(range(self.start, self.end + self.step, self.step))
                return (
                    self,
                    self._models[root.ref["id"]][0],
                    values,
                    lambda x: x.value,
                    "value",
                    "cb_obj.value",
                )

        _EMBED_TYPES = (_EmbeddedHoloViews, _EmbedPlayer)
    return _EMBED_TYPES


def _with_widget(obj, *, widget: str, fps: int, frame_dim: str | None = None):
    """Wrap ``obj`` so its frame dimension gets the widget the caller asked for.

    Holoviews picks the widget itself, and for a dimension whose values are strings —
    a date, a depth — it picks a *dropdown*. That is the wrong control for an ordered
    sequence: stepping to the next frame is two clicks and a search rather than one
    nudge, and dragging through the movie is impossible. Panel can be told otherwise.

    ``"slider"`` (the default) is a ``DiscreteSlider``: drag it, or arrow-key through
    the frames, with the label still reading "2010-01-29" rather than an index.
    ``"player"`` is a ``Player`` — play, pause, step — running at ``fps``.
    ``"dropdown"`` returns the holoviews object untouched; holoviews' own display
    embeds a bare ``HoloMap`` the same way :func:`_embed_types` does explicitly here,
    so it needs no special handling.

    Both the slider and player panes use the embedding classes from
    :func:`_embed_types`: every frame is baked into the notebook cell's own output, so
    stepping through them is client-side JavaScript with no kernel behind it — it
    survives a shut-down kernel or an exported notebook exactly as a saved HTML page
    does (see :func:`_save_interactive`).
    """
    if widget == "dropdown":
        return obj
    if widget not in ("slider", "player"):
        raise ValueError(
            f"unknown widget {widget!r}; expected 'slider', 'player' or 'dropdown'"
        )
    import panel as pn

    pane_cls, player_cls = _embed_types()
    pn.extension()
    if widget == "player":
        pane = pane_cls(
            obj,
            widget_type="scrubber",
            widget_location="bottom",
            default_widgets={"scrubber": player_cls},
        )
    else:
        pane = pane_cls(
            obj,
            widget_location="bottom",
            widgets={frame_dim: pn.widgets.DiscreteSlider} if frame_dim else {},
        )
    for control in pane.widget_box:
        # a Player runs at the same rate the static renderer encodes at, so `fps` means
        # the same thing in both renderers
        if hasattr(control, "interval"):
            control.interval = int(1000 / max(fps, 1))
    return pane


def _save_interactive(obj, save) -> None:
    """Write ``obj`` to a standalone HTML page, refusing formats bokeh cannot write.

    A page has no kernel behind it, so every frame has to be rendered and embedded in
    it — the same thing a notebook display now does (see :func:`_frame_map` and
    :func:`_with_widget`), just written to disk instead of a cell. That is the whole
    movie in one file, and it grows with the frame count — which is exactly why the
    static renderer's mp4 exists.
    """
    from pathlib import Path

    import holoviews as hv

    path = Path(save).expanduser()
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError(
            f"the interactive renderer writes HTML, not {path.suffix or 'that'}: it "
            f"has no video encoder. Either save={str(path.with_suffix('.html'))!r} "
            f"here, or pass renderer='matplotlib' to write {path.name}."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "save"):  # a panel pane; embed=True evaluates every frame
        obj.save(str(path), embed=True)
    else:  # widget="dropdown": a bare HoloMap, which hv.save embeds directly
        hv.save(obj, str(path))
    print(f"ocean-metrics: interactive movie written to {path}")


# _TAB10 (from ocean_metrics.plot.locations) colours the *locations map*'s fixed,
# small featureType set — a separate concern from the diagrams below. The Target
# diagram's group colours come from ``ocean_metrics.plot.style.COLOR_CYCLE`` instead, the
# same 20-colour tab20-derived cycle ``summary._group_styles`` assigns by level index,
# so a Taylor/Target diagram and a series panel of the same comparisons agree and don't
# repeat until the 21st group.

#: matplotlib marker → bokeh marker, in the same order as ``summary._MARKERS``, so a
#: diagram keeps its shapes when the same call is rendered interactively.
_BOKEH_MARKERS = (
    "circle",
    "triangle",
    "square",
    "diamond",
    "inverted_triangle",
    "plus",
    "x",
)


#: Width (CSS pixels) of one interactive series panel on the default canvas — wider than
#: a map panel, since a time axis carrying years of dates needs the room.
SERIES_WIDTH_PX = 620

#: Corner name -> bokeh's ``legend_position``, so the key lands where the static
#: renderer puts it (both read it off ``Panel.legend_corner``).
_BOKEH_LEGEND_POSITION = {
    "upper left": "top_left",
    "upper right": "top_right",
    "lower left": "bottom_left",
    "lower right": "bottom_right",
}


#: Bokeh's own padding around an autoranged curve's value axis, as a fraction of the
#: data's span, each side -- named so a panel with ``headroom`` can add to the top one.
_SERIES_PAD = 0.1


def _series_geometry(*, font_scale: float = 1.0, canvas_factor: float = 1.0, aspect):
    """``(frame_width, frame_height, fontsize)`` for one interactive series panel.

    The line counterpart of :func:`_panel_geometry`, which reads a map's aspect off its
    lon/lat span. A line panel has no such ratio to read — x is time and y is a physical
    quantity — so the family's chosen aspect is passed in instead.
    """
    px = frame_px(aspect, width_px=SERIES_WIDTH_PX * canvas_factor)
    return px[0], px[1], bokeh_fontsize(px, font_scale=font_scale)


def _series_curve(hv, line, dimensions, *, mark: str):
    """Return one line as a bokeh element, marked where the static renderer marks it."""
    from ocean_metrics.plot.series import time_values
    from ocean_metrics.plot.style import markevery_indices

    values = line.spec.values
    x = time_values(values)
    y = np.asarray(values.values, dtype="float64")
    element = hv.Curve((x, y), *dimensions, label=line.label).opts(
        color=line.color, line_dash=line.line_dash, line_width=1.4
    )
    if mark == "step":
        element = element.opts(interpolation="steps-mid")
    if mark == "marker":
        element = hv.Scatter((x, y), *dimensions, label=line.label).opts(
            color=line.color, marker=line.bokeh_marker or "circle", size=5
        )
    elif line.marker is not None or mark == "line+marker":
        # bokeh's Curve has no `markevery`, so the markers are their own overlay -- on
        # the *same* indices the static renderer uses, or the two would mark different
        # samples of one line.
        keep = markevery_indices(len(x))
        element = element * hv.Scatter((x[keep], y[keep]), *dimensions).opts(
            color=line.color, marker=line.bokeh_marker or "circle", size=5
        )
    return element


def _outside_legend_hook(side: str):
    """Bokeh finalize hook: move a panel's own key out of the frame onto ``side``.

    ``legend_position=`` only moves the key *inside* the plot, still layered over the
    data -- the side regions bokeh reserves for axes are the only place actually
    outside it, and reaching one takes this hook, not an opt. Still one key per panel
    (this family's stated divergence: bokeh has no legend shared across the separate
    figures an ``hv.Layout`` draws), just pushed to the edge like the static renderer's
    ``legend="below"``/``legend="right"`` -- see :func:`_series`.
    """
    region = "below" if side == "below" else "right"

    def hook(plot, element):
        legend = plot.state.legend
        if not legend:
            return
        entry = legend[0]
        plot.state.legend[0] = None
        if side == "below":
            entry.orientation = "horizontal"
        plot.state.add_layout(entry, region)

    return hook


def _axis_label_color_hook(panel):
    """Bokeh finalize hook: colour each y axis's label like the lines it scales.

    Bokeh's ``multi_y`` axes are not real twins the way matplotlib's are, so there is
    no per-axis option for this -- only a hook reaching into the rendered figure after
    the fact. Axes are matched to the panel by ``axis_label``, the one identity both
    this hook and the static renderer's own labels share.
    """
    wanted = {
        panel.ylabel: panel.ylabel_color,
        (panel.secondary_ylabel or ""): panel.secondary_ylabel_color,
    }

    def hook(plot, element):
        axes = getattr(getattr(plot, "state", None), "yaxis", None) or ()
        for axis in axes:
            color = wanted.get(axis.axis_label)
            if color:
                axis.axis_label_text_color = color
                axis.major_label_text_color = color

    return hook


def _target_arrows_hook(segments):
    """Bokeh finalize hook: draw one ``Arrow`` annotation per drift segment.

    Bokeh has no arrow glyph an ``hv.Points``/``hv.Segments`` element can render, only
    the ``Arrow`` *annotation* added straight onto a figure -- hence a hook, the same
    escape hatch :func:`_axis_label_color_hook` uses for a bokeh feature holoviews has
    no element-level option for. Being an annotation rather than a glyph, it does not
    interfere with point hover. ``segments`` is ``(x0, y0, x1, y1, color)`` per arrow,
    in the same data coordinates the target diagram's points are drawn in.
    """
    from bokeh.models import Arrow, VeeHead

    def hook(plot, element):
        for x0, y0, x1, y1, color in segments:
            plot.state.add_layout(
                Arrow(
                    end=VeeHead(size=8, fill_color=color, line_color=color),
                    x_start=x0,
                    y_start=y0,
                    x_end=x1,
                    y_end=y1,
                    line_color=color,
                    line_width=1.6,
                    line_alpha=0.85,
                )
            )

    return hook


def _series(
    items,
    title=None,
    rows=None,
    cols=None,
    secondary_y=True,
    encode=None,
    residual=False,
    metrics_loc="auto",
    metrics_labels=None,
    metric_keys=DEFAULT_METRIC_KEYS,
    legend=True,
    line_labels=None,
    titles=None,
    colors=None,
    ylim=None,
    panel_aspect=None,
    labels=None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    mark: str = "line",
    sharex: bool = True,
    sharey: bool = False,
    ncols=None,
    nrows=None,
    highlight=None,
    **_,
):
    """Draw the ``series`` family interactively — the same layout, drawn with bokeh.

    Composition, styling, labels, titles and the statistics text all come from
    :mod:`ocean_metrics.plot.series` and :mod:`ocean_metrics.plot.style`, the same as the
    static renderer, so the two cannot disagree about anything but the drawing call
    (including ``line_labels=``, which overrides the legend text itself the same way in
    both, and ``metrics_labels=``, which overrides each statistics-box row's prefix
    the same way — see :func:`ocean_metrics.plot.series.compose`).

    Two things differ, both stated rather than silent. First, the statistics box is an
    ``hv.Text`` in data coordinates, so it pans and zooms with the data instead of
    staying pinned to the axes. Second, ``legend=`` placement: bokeh has no legend
    shared across the separate figures an ``hv.Layout`` draws, so there is no combined
    key here the way the static renderer's ``legend="below"``/``"right"`` draws one.
    Those two values (and ``True``'s own "auto" default, once every panel's labels
    happen to agree) instead push each panel's *own* key outside its frame, on that
    side; a corner name (``"upper left"``, ...) still forces every panel's key into
    that corner, exactly as the static renderer does.

    ``sharex``/``sharey`` (matching :func:`ocean_metrics.plot.matplotlib_renderer.series`'
    defaults, ``True``/``False``) read every panel against the same time or value
    range instead of each panel's own -- computed once here exactly as the static
    renderer's own ``plt.subplots(sharex=, sharey=)`` autoscale-together would, and
    baked into every panel's own Curve rather than left to Bokeh's own same-label
    linking (:func:`ocean_metrics.plot.matplotlib_renderer.field_facet`'s
    ``shared_axes`` — off here, since it links by label alone and would otherwise
    couple every panel drawing a dimension it happens to call "value", regardless
    of what this option asked for).

    ``highlight=`` bands are ``hv.VSpan`` elements drawn first, so they sit under the
    curves, with their labels as ``hv.Text`` along the top of the top row's panels --
    in data coordinates, so (like the statistics box) they pan and zoom with the data
    rather than staying pinned to the frame. The bands themselves come from
    :func:`ocean_metrics.plot.series.highlight_spans`, identical to the static renderer's.
    """
    hv = _extension()

    from ocean_metrics.plot.series import (
        compose,
        time_values,
        top_row_panels,
        value_span,
    )
    from ocean_metrics.plot.typography import SERIES_ASPECT

    if residual and sharey:
        raise ValueError(
            "sharey=True would share one y-axis between each panel's own value "
            "range and its residual strip's difference range below it -- not the "
            "same quantity. Drop residual=True, or leave sharey at its default."
        )

    layout = compose(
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
    width, height, fontsize = _series_geometry(
        font_scale=font_scale,
        canvas_factor=_canvas_factor(size, zoom),
        aspect=panel_aspect or SERIES_ASPECT,
    )
    # ``(position, label)`` pairs for a month axis's Jan..Dec spelling; None for a
    # date axis or a plain-numeric groupby dim (bokeh's own linear axis is fine
    # there) -- see ocean_metrics.plot.series.groupby_ticks.
    xticks = list(layout.xticks) if layout.xticks else None

    # A time range every panel (and residual strip, which shares its panel's time
    # axis) draws to when sharex; a value range every panel draws to when sharey
    # or an explicit ylim was given. None otherwise -- each panel keeps its own
    # Bokeh-computed range, same as leaving the option off entirely.
    # A highlight band's outer edges lie half a step beyond the end points, where
    # bokeh's own range (drawn from the curves alone; annotations do not count) would
    # clip them -- so the bands' edges join the range, as matplotlib's autoscale does.
    def x_range_of(panels):
        arrays = [
            time_values(line.spec.values)
            for panel in panels
            for line in panel.lines + panel.secondary + panel.residual
        ]
        arrays += [
            np.array([span.start, span.end])
            for panel in panels
            for span in panel.highlight_spans
        ]
        return value_span(arrays)

    shared_x = x_range_of(layout.panels) if sharex else None
    shared_y = None
    if ylim is not None:
        shared_y = value_span([], lim=ylim)
    elif sharey:
        primary_lines = [line for panel in layout.panels for line in panel.lines]
        shared_y = value_span(
            [
                np.asarray(line.spec.values.values, dtype="float64")
                for line in primary_lines
            ]
        )

    labelled_panels = set(top_row_panels(layout))
    plots = []
    for index, panel in enumerate(layout.panels):
        if panel.blank:
            # An empty cell in a two-axis rows=/cols= grid (see Panel.blank) --
            # holoviews' own explicit "nothing here" placeholder for a Layout
            # cell, matching the static renderer's hidden (but present, so the
            # grid keeps its shape) axes for the same cell.
            plots.append(hv.Empty())
            continue
        panel_x = shared_x
        if panel_x is None and panel.highlight_spans:
            panel_x = x_range_of([panel])
        x_dim = hv.Dimension(layout.xlabel, label=layout.xlabel)
        # label=, never unit=: hv spells `unit` as "name (unit)" where matplotlib writes
        # "name [unit]", and the two renderers must print one axis label, not two.
        y_dim = hv.Dimension("value", label=panel.ylabel)
        # Under the curves, and given the curves' own dimensions: a VSpan's default
        # x/y would otherwise become the overlay's axis labels (the first one wins).
        bands = _series_highlight_bands(hv, panel, x_dim, y_dim)
        overlay = hv.Overlay(
            bands
            + [
                _series_curve(hv, line, (x_dim, y_dim), mark=mark)
                for line in panel.lines
            ]
        )
        if panel.secondary:
            second = hv.Dimension("secondary", label=panel.secondary_ylabel or "")
            overlay = overlay * hv.Overlay(
                [
                    _series_curve(hv, line, (x_dim, second), mark=mark)
                    for line in panel.secondary
                ]
            )
        if panel.metrics_text:
            overlay = overlay * _series_metrics_text(hv, panel)
        if panel.highlight_spans and index in labelled_panels:
            overlay = overlay * hv.Overlay(
                _series_highlight_labels(
                    hv, panel, shared_y, font_size=fontsize["ticks"]
                )
            )
        hooks = [_axis_label_color_hook(panel)]
        if layout.legend_placement in ("below", "right"):
            hooks.append(_outside_legend_hook(layout.legend_placement))
        opt_specs = [
            hv.opts.Curve(
                frame_width=width,
                frame_height=height,
                fontsize=fontsize,
                show_grid=True,
                tools=["hover"],
                **({"xticks": xticks} if xticks else {}),
                **({"xlim": panel_x} if panel_x is not None else {}),
                **({"ylim": shared_y} if shared_y is not None else {}),
                # room above the data for the box and key, as the static renderer's
                # stretched axis gives them: (x, (below, above)) as fractions of the
                # data's span, on top of bokeh's own 10% either side
                **(
                    {"padding": (0, (_SERIES_PAD, _SERIES_PAD + panel.headroom))}
                    if panel.headroom
                    else {}
                ),
            ),
            hv.opts.Overlay(
                title=panel.title,
                show_legend=layout.legend_placement != "off",
                legend_position=_BOKEH_LEGEND_POSITION.get(
                    panel.legend_corner, "top_right"
                ),
                multi_y=bool(panel.secondary),
                fontsize=fontsize,
                hooks=hooks,
            ),
        ]
        if xticks:
            # mark="marker" draws hv.Scatter rather than hv.Curve (see
            # _series_curve) -- its own opts spec so a month axis's ticks land
            # whichever element type actually drew the line.
            opt_specs.append(hv.opts.Scatter(xticks=xticks))
        plot = overlay.opts(*opt_specs)
        plots.append(plot)
        if panel.residual:
            # The static renderer's own spelling: the strip is a third of a panel high,
            # so the units go on a second line rather than lengthening the label past
            # its frame. (The panel's own label needs no such wrap here: a bokeh panel
            # keeps its full height, and the strip is a plot of its own with its own
            # axis margin, so the two labels cannot run into each other.)
            units = panel.ylabel.partition("[")[2].rstrip("]")
            residual_dim = hv.Dimension(
                "residual",
                label="test − reference" + (f"\n[{units}]" if units else ""),
            )
            strip = hv.Overlay(
                _series_highlight_bands(hv, panel, x_dim, residual_dim)
                + [
                    _series_curve(hv, line, (x_dim, residual_dim), mark=mark)
                    for line in panel.residual
                ]
            ) * hv.HLine(0.0).opts(color="#b3b3b3", line_width=1)
            strip_specs = [
                hv.opts.Curve(
                    frame_width=width,
                    frame_height=int(height * 0.35),
                    fontsize=fontsize,
                    **({"xticks": xticks} if xticks else {}),
                    **({"xlim": panel_x} if panel_x is not None else {}),
                ),
                hv.opts.Overlay(show_legend=False, fontsize=fontsize),
            ]
            if xticks:
                strip_specs.append(hv.opts.Scatter(xticks=xticks))
            plots.append(strip.opts(*strip_specs))

    out = hv.Layout(plots).cols(layout.ncols).opts(hv.opts.Layout(shared_axes=False))
    return out.opts(title=title or "")


#: Colour of a ``highlight=`` band's label -- the static renderer's own grey.
_HIGHLIGHT_LABEL_COLOR = "#595959"


def _series_highlight_bands(hv, panel, x_dim, y_dim) -> list:
    """Return one ``hv.VSpan`` per entry of the panel's ``highlight_spans``.

    ``kdims`` are the panel's own x/y dimensions: left at a VSpan's default they would
    win the axis labels, being first in the overlay, and the axes would read
    ``x``/``y``.
    """
    from ocean_metrics.plot.series import HIGHLIGHT_ALPHA

    return [
        hv.VSpan(span.start, span.end, kdims=[x_dim, y_dim]).opts(
            color=span.color, alpha=HIGHLIGHT_ALPHA, line_width=0
        )
        for span in panel.highlight_spans
    ]


def _series_highlight_labels(hv, panel, y_limits, *, font_size: str) -> list:
    """One ``hv.Text`` per band, centred on it, hung from the top of the panel's range.

    The data-coordinate compromise :func:`_series_metrics_text` makes too: bokeh has no
    axes-fraction annotation, so a label cannot sit above the frame as the static
    renderer's does and instead sits just inside its top edge. The top is the explicit
    y range when one was fixed, else the data's own maximum plus the 10% bokeh pads an
    autoranged axis by.
    """
    if y_limits is not None:
        top = float(y_limits[1])
    else:
        ys = np.concatenate(
            [
                np.asarray(line.spec.values.values, dtype="float64")
                for line in panel.lines
            ]
        )
        low, high = float(np.nanmin(ys)), float(np.nanmax(ys))
        top = high + (_SERIES_PAD + panel.headroom) * (high - low)
    return [
        hv.Text(
            span.start + (span.end - span.start) // 2,
            top,
            span.label,
            halign="center",
            valign="top",
        ).opts(text_color=_HIGHLIGHT_LABEL_COLOR, text_font_size=font_size)
        for span in panel.highlight_spans
    ]


def _series_metrics_text(hv, panel):
    """Return the statistics box as an ``hv.Text``, in the corner ``compose`` chose.

    Placed in *data* coordinates, which is the one real cost of the interactive form:
    the box pans and zooms with the data rather than staying pinned to the panel. bokeh
    has no axes-fraction annotation, and folding the numbers into the title — what the
    map families do here — is not available either, since the title is reserved for
    identity.
    """
    from ocean_metrics.plot.series import time_values

    values = panel.lines[0].spec.values
    x = time_values(values)
    ys = np.concatenate(
        [np.asarray(line.spec.values.values, dtype="float64") for line in panel.lines]
    )
    low, high = float(np.nanmin(ys)), float(np.nanmax(ys))
    vertical, horizontal = panel.metrics_corner.split()
    x_at = x[int(0.02 * (len(x) - 1))] if horizontal == "left" else x[-1]
    y_at = high if vertical == "upper" else low
    if panel.headroom and vertical == "upper":
        # hung from the top of the stretched axis, in the clear band, not from the data
        y_at = high + (_SERIES_PAD + panel.headroom) * (high - low)
    return hv.Text(
        x_at,
        y_at,
        panel.metrics_text,
        halign=horizontal,
        valign="top" if vertical == "upper" else "bottom",
    )


def _profile_curve(hv, line, dimensions, *, mark: str):
    """Return one line as a bokeh element: value on x, depth on y.

    The transpose of :func:`_series_curve`, marking the same subsample the same
    way. There is no ``"step"`` branch -- :func:`ocean_metrics.plot.matplotlib_
    renderer.profile` refuses that mark outright (a profile's levels are
    irregularly spaced, with nothing between them a step-hold represents
    honestly); an interactive-only caller who passes it anyway simply gets an
    ordinary line, matching every other mark this function does not recognize.
    """
    from ocean_metrics.plot.profile import vertical_values
    from ocean_metrics.plot.style import markevery_indices

    values = line.spec.values
    x = np.asarray(values.values, dtype="float64")
    y = vertical_values(values)
    element = hv.Curve((x, y), *dimensions, label=line.label).opts(
        color=line.color, line_dash=line.line_dash, line_width=1.4
    )
    if mark == "marker":
        element = hv.Scatter((x, y), *dimensions, label=line.label).opts(
            color=line.color, marker=line.bokeh_marker or "circle", size=5
        )
    elif (
        line.marker is not None
        or mark == "line+marker"
        # A single-depth cast (a ragged timeSeriesProfile station's own
        # single-bottle visit, or an already-collapsed profile) has nothing for
        # a bare Curve to draw -- one point renders invisibly under the default
        # mark="line", matching the static renderer's own fix for the same case.
        or int(np.count_nonzero(np.isfinite(x) & np.isfinite(y))) < 2
    ):
        keep = markevery_indices(len(x))
        element = element * hv.Scatter((x[keep], y[keep]), *dimensions).opts(
            color=line.color, marker=line.bokeh_marker or "circle", size=5
        )
    return element


def _profile_bands(hv, line, dimensions, *, band_legend: bool = False) -> list:
    """Return one ``hv.Polygons`` per finite run of one line's mean±spread envelope.

    HoloViews' ``hv.Area`` only fills *vertically* (between two y arrays along
    x), and a profile's envelope needs the transpose of that -- value on x,
    depth on y -- so each run is built as its own closed ``hv.Polygons``
    instead, one *element* per :func:`~ocean_metrics.plot.style.band_runs` run
    (not one multi-patch element for the whole line): the static renderer
    draws one ``fill_betweenx`` collection per run the same way, which is what
    lets the two renderers' band *count* agree, not just their shapes. Each is
    in the line's own colour and, by default, carries no ``label`` -- unlabeled,
    so it earns no legend entry, matching the static renderer's un-legended
    ``fill_betweenx``. ``band_legend=True`` labels every run
    ``f"{line.label} spread"`` instead (bokeh, like matplotlib, collapses
    several same-labeled glyphs into the one legend entry a reader expects);
    a line with no legend-worthy label of its own (blank, or the auto
    station-title's dropped source) gets no band label either.

    ``kdims`` must be a *list*, not the ``dimensions`` tuple as given: HoloViews
    reads a bare 2-tuple of dimensions as its own ``(name, label)`` shorthand
    for a single dimension, which is not what this is.
    """
    from ocean_metrics.plot.profile import vertical_values
    from ocean_metrics.plot.style import BAND_ALPHA, band_runs

    depth = vertical_values(line.spec.values)
    values = np.asarray(line.spec.values.values, dtype="float64")
    labelled = band_legend and line.label and not line.label.startswith("_")
    label = f"{line.label} spread" if labelled else ""
    bands = []
    for axis, lo, hi in band_runs(depth, values, line.spec.spread):
        xs = np.concatenate([lo, hi[::-1]])
        ys = np.concatenate([axis, axis[::-1]])
        patch = np.column_stack([xs, ys])
        bands.append(
            hv.Polygons([patch], list(dimensions), label=label).opts(
                fill_color=line.color, fill_alpha=BAND_ALPHA, line_alpha=0
            )
        )
    return bands


def _value_range(lines, limit=None) -> tuple[float, float]:
    """A value axis's ``(low, high)``, padded 5% like matplotlib's own default margin.

    HoloViews auto-ranges an ``Overlay``'s x axis over *every* element it contains,
    secondary-axis curves included, so the primary range has to be pinned explicitly
    once a twin axis joins the panel (see :func:`_secondary_x_hook`) -- computed here
    the same way for both axes so neither renderer frames its data more tightly than
    the other.
    """
    if limit is not None:
        return float(limit[0]), float(limit[1])
    arrays = []
    for line in lines:
        values = np.asarray(line.spec.values.values, dtype="float64")
        arrays.append(values)
        if line.spec.spread is not None:
            spread = np.asarray(line.spec.spread, dtype="float64")
            arrays += [values - spread, values + spread]
    xs = np.concatenate(arrays) if arrays else np.array([])
    finite = xs[np.isfinite(xs)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    pad = 0.05 * (hi - lo) or 0.5
    return lo - pad, hi + pad


def _secondary_x_hook(panel, primary_range, secondary_range):
    """Bokeh finalize hook: grow a second x axis along the top of the frame.

    HoloViews' own ``multi_y`` cannot do this even with ``invert_axes=True`` --
    it always creates the extra range under ``extra_y_ranges`` and never adds a
    matching axis to the layout, an orphaned range with nothing drawn against it
    (checked against the installed holoviews/bokeh; a dead path, not a missing
    feature to wait for). This hook does by hand what the static renderer's
    ``ax.twiny()`` does for free: a second ``Range1d`` registered under
    ``extra_x_ranges``, a ``LinearAxis`` added "above" the frame, and every
    secondary glyph re-pointed at it by ``x_range_name``.

    Secondary glyphs are found by *dimension name* -- ``"secondary"``, the one
    identity a line's Curve, its unlabeled markevery Scatter, and its unlabeled
    Polygons bands all carry (labels don't: the marker overlay and the bands
    have none). Any future secondary element built without that kdim would
    silently draw against the primary range instead.
    """
    from bokeh.models import LinearAxis, Range1d

    def hook(plot, element):
        fig = plot.state
        fig.extra_x_ranges = {
            "secondary": Range1d(start=secondary_range[0], end=secondary_range[1])
        }
        top = LinearAxis(
            x_range_name="secondary", axis_label=panel.secondary_xlabel or ""
        )
        if panel.secondary_xlabel_color:
            top.axis_label_text_color = panel.secondary_xlabel_color
            top.major_label_text_color = panel.secondary_xlabel_color
        fig.add_layout(top, "above")
        fig.x_range.start, fig.x_range.end = primary_range
        if panel.xlabel_color:
            # fig.xaxis now holds both the bottom and the top axis just added --
            # matched by label, the same way _axis_label_color_hook matches a
            # series twin's y axes.
            for axis in fig.xaxis:
                if axis.axis_label == (panel.xlabel or ""):
                    axis.axis_label_text_color = panel.xlabel_color
                    axis.major_label_text_color = panel.xlabel_color
        for subplot in plot.subplots.values():
            frame = subplot.current_frame
            if frame is None or not frame.kdims or frame.kdims[0].name != "secondary":
                continue
            glyph = subplot.handles.get("glyph_renderer")
            if glyph is not None:
                glyph.x_range_name = "secondary"

    return hook


def _profile_metrics_text(hv, panel, y_range):
    """Return the statistics box as an ``hv.Text``, in the corner ``compose`` chose.

    The transpose of :func:`_series_metrics_text`: "upper" means shallow (small
    depth, drawn at the top once the axis inverts) and "lower" means deep -- the
    same mapping :func:`ocean_metrics.plot.profile._free_corners` uses to rank the
    corners in the first place. ``y_range`` is the whole figure's shared depth
    range (see :func:`_profile`), not this one panel's own lines, so the box lands
    at the panel's actual top/bottom edge even when every panel in the figure
    shares one axis.
    """
    xs = np.concatenate(
        [np.asarray(line.spec.values.values, dtype="float64") for line in panel.lines]
    )
    x_low, x_high = float(np.nanmin(xs)), float(np.nanmax(xs))
    vertical, horizontal = panel.metrics_corner.split()
    x_at = x_low if horizontal == "left" else x_high
    y_shallow, y_deep = min(y_range), max(y_range)
    y_at = y_shallow if vertical == "upper" else y_deep
    return hv.Text(
        x_at,
        y_at,
        panel.metrics_text,
        halign=horizontal,
        valign="top" if vertical == "upper" else "bottom",
    )


def _profile(
    items,
    title=None,
    rows=None,
    cols=None,
    secondary_x=True,
    encode=None,
    metrics_loc="auto",
    metric_keys=DEFAULT_METRIC_KEYS,
    metrics_stacked: bool = False,
    metrics_labels=None,
    colors=None,
    legend=True,
    line_labels=None,
    band_legend: bool = False,
    titles=None,
    xlim=None,
    ylim=None,
    panel_aspect=None,
    labels=None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    mark: str = "line",
    sharex: bool = False,
    sharey: bool = True,
    ncols=None,
    nrows=None,
    **_,
):
    """Draw the ``profile`` family interactively — the same layout, drawn with bokeh.

    Composition, styling, labels, titles and the statistics text all come from
    :mod:`ocean_metrics.plot.profile` and :mod:`ocean_metrics.plot.style`, the same as
    the static renderer, so the two cannot disagree about anything but the drawing
    call. ``band_legend=True`` gives each line's mean±spread envelope its own
    legend entry (``f"{label} spread"``), off by default -- see
    :func:`_profile_bands`; matches the static renderer's own ``band_legend=``.
    The depth axis reads surface-at-top, seafloor (or the deepest sample) at
    the bottom, the same way the static renderer's ``ax.set_ylim(deep, shallow)``
    achieves it -- ``ylim=(deep, shallow)`` on the bokeh side, deliberately *not*
    also ``invert_yaxis=True``, which would flip an already-descending range back
    to ascending.

    ``sharey=True`` (the default) reads a shared depth range across every panel,
    computed once exactly as
    :func:`ocean_metrics.plot.matplotlib_renderer.profile` computes it; ``sharey=False``
    gives each panel its own range from its own lines instead -- a shallow station no
    longer inherits a deep neighbour's mostly-empty axis. ``sharex=False`` (the
    default) leaves the value axis per-panel, matching the static renderer;
    ``sharex=True`` links it. Either way the shared or per-panel range is computed
    once here and baked into every affected Curve's own ``xlim``/``ylim`` --
    ``shared_axes=False`` on the whole Layout below turns off Bokeh's own linking by
    matching dimension *label* (not just name), which would otherwise couple every
    panel drawing a dimension it happens to call "value" regardless of what these two
    options asked for. The one thing this trades away against a genuinely shared
    Bokeh ``Range`` object (``field_facet``'s ``shared_axes=True``, say): panels open
    on the same range but do not pan/zoom together afterward.

    A ``secondary_x`` panel's top axis is drawn by :func:`_secondary_x_hook` --
    HoloViews' ``multi_y`` has no x-axis counterpart, and even ``invert_axes=True``
    does not make one (a dead path in the installed holoviews/bokeh, not a missing
    feature). The secondary range is a fixed ``Range1d``, so a box-zoom (which
    acts on ``fig.x_range`` only) does not stretch or shear the twin along with it.
    """
    hv = _extension()

    from ocean_metrics.plot.profile import compose, depth_range
    from ocean_metrics.plot.series import value_span
    from ocean_metrics.plot.typography import PROFILE_ASPECT

    layout = compose(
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
    width, height, fontsize = _series_geometry(
        font_scale=font_scale,
        canvas_factor=_canvas_factor(size, zoom),
        aspect=panel_aspect or PROFILE_ASPECT,
    )

    # A depth range every panel draws to when sharey (the default), each panel's
    # own range otherwise; the whole-figure ``depths from every line`` computation
    # matches the static renderer's exactly (see ocean_metrics.plot.profile.depth_range).
    # Bokeh links two panels' axes only when they share one dimension *label* --
    # not merely a matching name -- so a plain "same label, unset range" figure
    # would silently link every panel regardless of sharey/sharex; shared_axes=False
    # on the whole Layout below turns that off, and this range (baked into every
    # panel's own Curve opts) is what makes the "shared" case still read as one
    # axis, just without holoviews' own live-linked pan/zoom.
    shared_depth = None
    if sharey:
        all_lines = [
            line for panel in layout.panels for line in panel.lines + panel.secondary
        ]
        shared_depth = depth_range(all_lines, ylim=ylim)
    shared_value = None
    if sharex:
        primary_lines = [line for panel in layout.panels for line in panel.lines]
        shared_value = value_span(
            [
                np.asarray(line.spec.values.values, dtype="float64")
                for line in primary_lines
            ],
            lim=xlim,
        )

    plots = []
    for index, panel in enumerate(layout.panels):
        if panel.blank:
            # An empty cell in a two-axis rows=/cols= grid (see Panel.blank) --
            # holoviews' own explicit "nothing here" placeholder for a Layout
            # cell, matching the static renderer's hidden (but present, so
            # the grid keeps its shape) axes for the same cell.
            plots.append(hv.Empty())
            continue
        y_range = shared_depth or depth_range(panel.lines + panel.secondary, ylim=ylim)
        # The label reads the same on every panel ("salinity", "Depth [m]") --
        # only the grid's outer edge needs to say so once, matching the static
        # renderer's rule (see matplotlib_renderer.py's profile()); Bokeh draws
        # its own tick numbers per panel regardless (no sharex/sharey to hide
        # them). hv.Dimension refuses an empty label outright, so a blanked
        # edge gets a single space instead -- reads as no label, the same as
        # matplotlib's "".
        left_column = layout.ncols == 1 or index % layout.ncols == 0
        bottom_row = index + layout.ncols >= len(layout.panels)
        dims = (
            hv.Dimension("value", label=(panel.xlabel or "") if bottom_row else " "),
            hv.Dimension("depth", label=panel.ylabel if left_column else " "),
        )
        # Bands first, so every line's envelope sits beneath every line -- the
        # same two-pass order the static renderer's fill_betweenx-then-plot
        # draws in, and here it also matters for z-order within the Overlay.
        bands = [
            band
            for line in panel.lines
            if line.spec.spread is not None
            for band in _profile_bands(hv, line, dims, band_legend=band_legend)
        ]
        curves = [_profile_curve(hv, line, dims, mark=mark) for line in panel.lines]
        if panel.secondary:
            # "secondary" is the dimension *name* _secondary_x_hook keys on to
            # find which glyphs to re-point at the top axis -- it must match
            # exactly, on every element type a secondary line can produce.
            second_dims = (
                hv.Dimension("secondary", label=panel.secondary_xlabel or ""),
                dims[1],
            )
            bands += [
                band
                for line in panel.secondary
                if line.spec.spread is not None
                for band in _profile_bands(
                    hv, line, second_dims, band_legend=band_legend
                )
            ]
            curves += [
                _profile_curve(hv, line, second_dims, mark=mark)
                for line in panel.secondary
            ]
        overlay = hv.Overlay(bands + curves)
        if panel.metrics_text:
            overlay = overlay * _profile_metrics_text(hv, panel, y_range)
        curve_opts = dict(
            frame_width=width,
            frame_height=height,
            fontsize=fontsize,
            show_grid=True,
            tools=["hover"],
            ylim=y_range,
        )
        if not panel.secondary:
            # With a twin, x reaches the primary axis through the hook's own
            # pinned range instead -- applying it as a Curve opt here would
            # clamp the shared pre-hook range under the secondary curves too.
            x_range = None
            if xlim is not None:
                x_range = tuple(xlim)
            elif shared_value is not None:
                x_range = shared_value
            if x_range is not None:
                curve_opts["xlim"] = x_range
        hooks = []
        if panel.secondary:
            hooks.append(
                _secondary_x_hook(
                    panel,
                    _value_range(panel.lines, xlim),
                    _value_range(panel.secondary),
                )
            )
        if layout.legend_placement in ("below", "right"):
            hooks.append(_outside_legend_hook(layout.legend_placement))
        overlay_opts = dict(
            title=panel.title,
            show_legend=layout.legend_placement != "off",
            legend_position=_BOKEH_LEGEND_POSITION.get(
                panel.legend_corner, "top_right"
            ),
            fontsize=fontsize,
        )
        if hooks:
            overlay_opts["hooks"] = hooks
        plot = overlay.opts(
            hv.opts.Curve(**curve_opts),
            hv.opts.Overlay(**overlay_opts),
        )
        plots.append(plot)

    out = hv.Layout(plots).cols(layout.ncols).opts(hv.opts.Layout(shared_axes=False))
    return out.opts(title=title or "")


#: Width (CSS pixels) the columns of an interactive ``XY`` figure share between them on
#: the default canvas: a lone panel takes it all up to :data:`SERIES_WIDTH_PX`, three
#: panels (a row of T-S diagrams) get a third each, and none gets narrower than a map
#: panel (:data:`PANEL_WIDTH_PX`), so a wide grid grows rather than crushing its panels.
XY_ROW_PX = 900

#: Milliseconds in a day. A ``color_by="time"`` scale arrives in days since 1970-01-01
#: (see :class:`ocean_metrics.plot.xy.ColorScale`); bokeh's datetimes count milliseconds.
_MS_PER_DAY = 86_400_000.0

#: The sigma-0 lines' colour: matplotlib's ``"0.6"`` grey, spelled for bokeh.
_XY_DENSITY_COLOR = "#999999"


def _xy_geometry(*, ncols: int, font_scale: float, canvas_factor: float, aspect):
    """``(frame_width, frame_height, fontsize)`` for one panel of an ``XY`` grid.

    :func:`_series_geometry` at the width a column gets (:data:`XY_ROW_PX` shared among
    ``ncols``), where a time series just takes :data:`SERIES_WIDTH_PX` because it is
    wide whatever else is on the page and a T-S panel is not.
    """
    width = min(SERIES_WIDTH_PX, max(PANEL_WIDTH_PX, XY_ROW_PX / max(ncols, 1)))
    return _series_geometry(
        font_scale=font_scale,
        canvas_factor=canvas_factor * width / SERIES_WIDTH_PX,
        aspect=aspect,
    )


def _xy_palette(cmap, *, reverse: bool = False) -> list[str]:
    """Return a matplotlib colormap as the list of hex colours bokeh maps through.

    Read off the colormap's own lookup table rather than re-sampled, so a value lands on
    the entry the static scatter gives it (``floor(norm * N)`` in both).
    """
    from matplotlib.colors import to_hex

    palette = [to_hex(colour) for colour in cmap(np.arange(cmap.N))]
    return palette[::-1] if reverse else palette


def _xy_colorbar_opts(scale) -> dict[str, Any] | None:
    """Return the bar's ``colorbar_opts``: round ticks, or dates for a time bar.

    A depth bar ticks as every other family's does (:func:`_clip_colorbar_opts`): the
    shared round values, always, from the scale's own ``(vmin, vmax)`` and
    ``data_range`` -- never the reversed depth clim, whose low end is the deep one and
    would send the static renderer's ``_extend``, which decides the clipped ends, the
    wrong way. A pinned ``vmin``/``vmax`` that cuts off data also forces and labels that
    end there, ``≥ 1500``.

    A time bar is in dates, which that helper cannot spell, so it is left as it was:
    the date formatter stays, the ticks are a date locator's (few of them, clear of a
    forced end) and a clipped end reads ``≥ 2012-06-01``. With no end cut off it is
    bokeh's own ``DatetimeTicker``.

    ``None`` only for a depth bar with nothing to tick and no end cut off.
    """
    if not scale.is_time:
        return _clip_colorbar_opts((scale.vmin, scale.vmax), scale.data_range)

    import matplotlib.dates as mdates
    from bokeh.models import DatetimeTicker, DatetimeTickFormatter, FixedTicker

    from ocean_metrics.plot.matplotlib_renderer import _extend
    from ocean_metrics.plot.xy import _scale_text

    lo, hi = scale.vmin, scale.vmax
    formatter = DatetimeTickFormatter()
    extend = _extend(lo, hi, scale.data_range)
    if extend == "neither":
        return {"formatter": formatter, "ticker": DatetimeTicker()}
    ends = [
        (value, sign)
        for value, sign, marked in (
            (lo, "≤", extend in ("min", "both")),
            (hi, "≥", extend in ("max", "both")),
        )
        if marked
    ]
    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
    locator.create_dummy_axis()
    locator.axis.set_view_interval(lo, hi)
    # interior ticks, minus any that would sit on top of a forced end label
    ticks = [
        float(t)
        for t in locator()
        if lo < t < hi and all(abs(t - end) / (hi - lo) > 0.1 for end, _ in ends)
    ]
    return {
        "formatter": formatter,
        "ticker": FixedTicker(
            ticks=[t * _MS_PER_DAY for t in sorted(ticks + [end for end, _ in ends])]
        ),
        "major_label_overrides": {
            end * _MS_PER_DAY: f"{sign} {_scale_text(end, 'time')}"
            for end, sign in ends
        },
    }


def _xy_colour_opts(scale, *, bar: bool) -> dict[str, Any]:
    """Return the colour-mapping options of a ``color_by`` element.

    Time values are milliseconds here (see :data:`_MS_PER_DAY`) and the bar's ticks are
    dates. Depth reads surface-at-top, which bokeh's bars (low end at the bottom) have
    no option for: the clim runs ``(deepest, shallowest)`` and the palette is reversed
    to match, so a value keeps its colour and only the bar flips.

    A value beyond the clim -- a pinned ``vmin``/``vmax`` -- takes the palette's end
    colour on that side (bokeh's mapper clamps unless given ``low_color`` and
    ``high_color``, which are left alone), the same colour the static scatter gives it,
    so the reversed depth clim still sends a point deeper than ``vmax`` to the deepest
    colour.
    """
    low, high = scale.vmin, scale.vmax
    if scale.is_time:
        low, high = low * _MS_PER_DAY, high * _MS_PER_DAY
    opts: dict[str, Any] = {
        "cmap": _xy_palette(scale.cmap, reverse=scale.inverted),
        "clim": (high, low) if scale.inverted else (low, high),
        "colorbar": bar,
    }
    if bar:
        opts["clabel"] = scale.label
        colorbar_opts = _xy_colorbar_opts(scale)
        if colorbar_opts:
            opts["colorbar_opts"] = colorbar_opts
    return opts


def _xy_tooltips(layout, member) -> list[tuple[str, str]]:
    """Return the hover readout of a member: both values, then depth and time."""
    tips = [(layout.xlabel, "@x{0.000}"), (layout.ylabel, "@y{0.000}")]
    if member.depth is not None:
        tips.append(("depth [m]", "@depth{0.0}"))
    if member.time is not None and member.mark == "points":
        tips.append(("time", "@time{%F}"))
    return tips


def _xy_dots(hv, member, dims, *, size: float, alpha: float, scale, tips):
    """Return one dots member as ``hv.Points``, coloured by value when it has a scale.

    The colour channel is its own ``color`` column holding exactly
    ``member.color_values`` (milliseconds for a time scale), so what bokeh maps through
    the palette is what the static scatter maps through the colormap. ``depth`` and
    ``time`` ride along as columns for the hover readout.
    """
    from matplotlib.colors import to_hex

    from ocean_metrics.plot import style

    data = {"x": member.x, "y": member.y}
    vdims = []
    if member.depth is not None:
        data["depth"] = member.depth
        vdims.append("depth")
    if member.time is not None:
        data["time"] = member.time
        vdims.append("time")
    coloured = member.color_values is not None and scale is not None
    if coloured:
        data["color"] = member.color_values * (_MS_PER_DAY if scale.is_time else 1.0)
        vdims.append("color")
    return hv.Points(data, list(dims), vdims).opts(
        color="color" if coloured else to_hex(member.color),
        marker=style.BOKEH_MARKERS[style.MARKERS.index(member.marker or "o")],
        size=size,
        alpha=alpha,
        # no outline, as the static scatter's linewidths=0
        line_width=0,
        tools=["hover"],
        hover_tooltips=tips,
        hover_formatters={"@time": "datetime"},
    )


def _xy_line(hv, member, dims, *, tips):
    """Return one line member as ``hv.Curve``, in the order ``compose`` gave it.

    A Curve keeps its data order (it does not sort on x, which a T-S profile is not
    monotonic in); the depth rides along for the hover readout.
    """
    from matplotlib.colors import to_hex

    from ocean_metrics.plot import style

    data = {"x": member.x, "y": member.y}
    vdims = [dims[1]]
    if member.depth is not None:
        data["depth"] = member.depth
        vdims.append("depth")
    return hv.Curve(data, [dims[0]], vdims).opts(
        color=to_hex(member.color),
        line_dash=style.BOKEH_DASHES.get(member.linestyle, "solid"),
        line_width=1.4,
        tools=["hover"],
        hover_tooltips=tips,
    )


def _xy_legend_key(hv, entry, dims, *, dot_px: float):
    """Return one legend row as an element that draws nothing but its swatch.

    A plotted dot is a pixel or two across, which is no swatch at all, so the data
    elements carry no label and these proxies (one NaN point each, in the ``Legend``
    group) speak for them -- the interactive form of the static renderer's ``Line2D``
    proxies, in the same colour and kind of mark, and in ``panel.legend`` order whatever
    order the data was drawn in.
    """
    from matplotlib.colors import to_hex

    from ocean_metrics.plot import style

    nothing = ([np.nan], [np.nan])
    colour = to_hex(entry.color)
    if entry.mark == "points":
        marker = style.BOKEH_MARKERS[style.MARKERS.index(entry.marker or "o")]
        return hv.Points(nothing, list(dims), label=entry.label, group="Legend").opts(
            color=colour, marker=marker, size=dot_px, alpha=1.0, line_width=0
        )
    return hv.Curve(nothing, *dims, label=entry.label, group="Legend").opts(
        color=colour,
        line_dash=style.BOKEH_DASHES.get(entry.linestyle, "solid"),
        line_width=1.4,
    )


def _xy_density(hv, grid, dims):
    """Return a panel's sigma-0 lines as ``hv.Contours``, one path per level.

    The same contourpy generator the static renderer's ``ax.contour`` runs, on the same
    grid and levels, so the two draw the same lines; ``hv.operation.contours`` is the
    holoviews wrapper for it. Hovering a line reads its value, which stands in for the
    contour labels bokeh has no way to draw along a line. No legend entry.
    """
    sigma = hv.Dimension("sigma", label="sigma-0 [kg m-3]")
    image = hv.Image((grid.x, grid.y, grid.sigma), list(dims), sigma)
    return hv.operation.contours(image, levels=list(grid.levels)).opts(
        color=_XY_DENSITY_COLOR,
        **_contours_single_color(),
        line_width=0.8,
        tools=["hover"],
        show_legend=False,
    )


def _xy(
    items,
    title=None,
    annotations=None,
    density=False,
    color_by=None,
    cmap=None,
    vmin=None,
    vmax=None,
    colorbar: bool = True,
    colors=None,
    legend=True,
    titles=None,
    xlim=None,
    ylim=None,
    sharex: bool = False,
    sharey: bool = False,
    marker_size: float = 2.0,
    alpha: float = 0.5,
    panel_aspect=None,
    ncols=None,
    nrows=None,
    size=None,
    zoom: float = 1.0,
    font_scale: float = 1.0,
    **_,
):
    """Draw the ``XY`` family interactively -- the same layout, drawn with bokeh.

    Every decision comes from :func:`ocean_metrics.plot.xy.compose`, which the static
    renderer calls too: which source is which colour, each panel's limits and labels,
    the shared ``color_by`` scale, the legend's rows, where each annotation sits and the
    sigma-0 grid with its levels. This function only draws: dots as ``hv.Points`` under
    lines as ``hv.Curve``, sigma-0 as ``hv.Contours`` beneath both, annotations as
    ``hv.Text``. Panels are separate figures in an ``hv.Layout`` with their own,
    ``compose``-fixed limits (so ``sharex``/``sharey`` open every panel on one range,
    but do not pan and zoom together afterwards -- see :func:`_profile`).

    Differences from the static figure, all stated: the sigma-0 lines carry no printed
    values (hover one to read it), a multi-line annotation is left-aligned within its
    block, and bokeh has no figure-level colour bar or legend. The ``color_by`` bar sits
    beside the last panel of the first row, and each panel carries its own key, in the
    corner ``compose`` ranked emptiest -- or outside the frame for ``legend="below"``/
    ``"right"``, as :func:`_series` does. ``marker_size`` (a scatter ``s``, in points
    squared) becomes the diameter in pixels it would be on screen. A reversed depth bar
    (surface at top) is a reversed palette on a reversed ``clim``; see
    :func:`_xy_colour_opts`. ``vmin``/``vmax`` pin the ``color_by`` scale as they do
    statically: a dot beyond a pinned end takes the end colour, and bokeh, which cannot
    draw the bar's arrow, forces a tick onto that end labelled ``≥ 1500`` or ``≤ 3``
    (``≥ 2012-06-01`` for time) -- on exactly the ends the static bar gives an arrow. A
    depth bar's other ticks are the round values every colour bar of this renderer
    carries (:func:`_clip_colorbar_opts`); a time bar keeps its dates.

    Dots carry hover (both values, depth, time); a source with many thousands of points
    ships them all to the browser, which ``compose`` warns about past two million.
    """
    hv = _extension()

    from ocean_metrics.plot.typography import PT_PER_CSS_PX, XY_ASPECT
    from ocean_metrics.plot.xy import compose

    layout = compose(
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
    width, height, fontsize = _xy_geometry(
        ncols=layout.ncols,
        font_scale=font_scale,
        canvas_factor=_canvas_factor(size, zoom),
        aspect=panel_aspect or XY_ASPECT,
    )
    sizes = bokeh_scale((width, height), font_scale=font_scale)
    dot_px = marker_size**0.5 * PT_PER_CSS_PX
    # the static legend's proxy dot is 0.7 x the legend type; bokeh's size is in pixels
    # and its font in CSS points, which is the same ratio PT_PER_CSS_PX already took
    key_px = 0.7 * float(sizes["legend"].removesuffix("pt"))
    scale = layout.colorbar

    # The one colour bar goes on the last panel of the first row that has something
    # coloured to explain (bokeh draws one per figure, and a Layout has no shared one).
    bar_panel = None
    if scale is not None and scale.show:
        carrying = [
            i
            for i, p in enumerate(layout.panels)
            if any(m.color_values is not None for m in p.items)
        ]
        first_row = [i for i in carrying if i < layout.ncols]
        bar_panel = (first_row or carrying)[-1] if carrying else None

    plots = []
    for index, panel in enumerate(layout.panels):
        if panel.blank:
            # compose never sets this today; hv.Empty is the Layout's "nothing here",
            # as the static renderer hides (but keeps) an axes
            plots.append(hv.Empty())
            continue
        # The axis labels are plot options, not the dimensions' labels: holoviews
        # sanitises a label into a glyph field name, so two dimensions sharing one
        # (blank, or both "temperature [degC]") draw nothing at all.
        dims = (hv.Dimension("x"), hv.Dimension("y"))
        # Labels on the outer edges only, by the static rule: is there a panel
        # directly below / left of me?
        has_below = index + layout.ncols < len(layout.panels)
        left = layout.ncols == 1 or index % layout.ncols == 0

        bar_here = index == bar_panel
        elements = []
        if panel.density is not None and panel.density.levels:
            elements.append(_xy_density(hv, panel.density, dims))
        # dots first, then lines: a profile reads over the cloud it is compared to
        for member in sorted(panel.items, key=lambda m: m.mark == "line"):
            tips = _xy_tooltips(layout, member)
            if member.mark == "line":
                elements.append(_xy_line(hv, member, dims, tips=tips))
                continue
            dots = _xy_dots(
                hv, member, dims, size=dot_px, alpha=alpha, scale=scale, tips=tips
            )
            if member.color_values is not None:
                # every coloured member maps through the same scale, but only the first
                # of the bar's panel draws it
                dots = dots.opts(**_xy_colour_opts(scale, bar=bar_here))
                bar_here = False
            elements.append(dots)
        for text, x, y in panel.annotations:
            elements.append(
                hv.Text(x, y, text, halign="center", valign="center").opts(
                    text_font_size=sizes["annotation"]
                )
            )
        if layout.legend_placement != "off":
            elements += [
                _xy_legend_key(hv, entry, dims, dot_px=key_px) for entry in panel.legend
            ]

        hooks = []
        if layout.legend_placement in ("below", "right"):
            hooks.append(_outside_legend_hook(layout.legend_placement))
        overlay_opts = dict(
            title=panel.title,
            show_legend=layout.legend_placement != "off",
            legend_position=_BOKEH_LEGEND_POSITION.get(
                panel.legend_corner, "top_right"
            ),
            frame_width=width,
            frame_height=height,
            fontsize=fontsize,
            xlim=panel.xlim,
            ylim=panel.ylim,
            xlabel="" if has_below else layout.xlabel,
            ylabel=layout.ylabel if left else "",
        )
        if hooks:
            overlay_opts["hooks"] = hooks
        plots.append(hv.Overlay(elements).opts(hv.opts.Overlay(**overlay_opts)))

    out = hv.Layout(plots).cols(layout.ncols).opts(hv.opts.Layout(shared_axes=False))
    return out.opts(title=title or "")


def _target(
    items,
    title=None,
    normalize: bool = True,
    robust: bool | float = False,
    lim: float | None = None,
    circles=None,
    legend_style="annotate",
    color_by=None,
    marker_by=None,
    groups=None,
    font_scale: float = 1.0,
    size=None,
    zoom: float = 1.0,
    colors=None,
    marker_scale: float = 1.0,
    alpha: float | None = None,
    overlay=None,
    overlay_marker_scale: float | dict = 1.8,
    overlay_alpha: float | dict = 1.0,
    summary_points: bool | str = False,
    summary_weights: str | Any | None = _weighting.AUTO,
    summary_split_markers: bool = False,
    arrows: bool | str | None = None,
    level_labels: dict[str, dict[str, str]] | None = None,
    **_,
):
    """Interactive Target diagram: hover a point for its full metric record.

    ``legend_style``, ``color_by``, ``marker_by``, ``groups``, ``colors``,
    ``marker_scale`` and ``alpha`` mean exactly what they do in
    :mod:`ocean_metrics.plot.summary`, so one call renders the same way in either
    renderer — including the default (``"annotate"``), which matches the static
    target. ``font_scale`` likewise: text is sized from the frame by the shared type
    scale, so the point labels here and on the static target are the same size
    relative to the diagram.

    ``legend_style="grid"`` is the one deliberate divergence: bokeh legends are flat,
    so there is no matrix layout to draw here (the static target, and interactive
    ``taylor``/``paired`` since they delegate to it, draw the real grid). This warns
    and falls back to the combined ``"colour · marker"`` entries ``"legend"`` already
    draws — each present (colour, marker) pair with its true glyph — so no information
    is lost, only the tabular arrangement.

    ``overlay``/``overlay_marker_scale``/``overlay_alpha``/``summary_points``/
    ``summary_weights``/``summary_split_markers`` also mean exactly what they do
    statically — see :func:`ocean_metrics.plot.summary.taylor`'s docstring for the
    full explanation. A centroid's marker is drawn as its own group's bokeh marker
    (this renderer's translation of the static family's marker vocabulary), just
    like the base cloud beneath it; everything else about the overlay layer is
    unchanged.

    ``normalize``/``circles``/``robust``/``lim`` mean exactly what they do in
    :func:`ocean_metrics.plot.summary.target` — including the mixed-variable and
    mixed-reference warnings, axis labels named with the shared units when
    ``normalize=False``, and (for ``robust``/``lim``) the clipped-not-annotated
    handling of whatever falls outside the axes.

    ``level_labels`` renames legend levels exactly as it does statically — see
    :func:`ocean_metrics.plot.summary.taylor`. Only the legend entries are renamed: a
    point's hover still lists the raw record, which is what the data holds.

    ``arrows`` means exactly what it does statically — see
    :func:`ocean_metrics.plot.summary.target`'s docstring. Bokeh has no arrow glyph, so
    each segment is a separate ``Arrow`` annotation added via a finalize hook (the
    same mechanism the series renderer uses for twin-axis label colour); a chain's
    first point is drawn hollow the same way the static renderer does.
    """
    import pandas as pd

    from ocean_metrics.plot.summary import (
        TARGET_FIGSIZE,
        _arrow_chains,
        _column_levels,
        _drop_unplottable,
        _LevelMap,
        _overlay_point_specs,
        _resolve_arrows,
        _resolve_colors,
        _resolve_legend_style,
        _resolve_level_labels,
        _resolve_overlay_style,
        _resolve_per_level,
        _scalar_scale,
        _Styles,
        _summary_point_specs,
        _target_labels,
        _target_lim,
        _target_rings,
        _target_xy,
        _warn_mixed_variables,
        default_marker_by,
        pretty_level,
    )

    hv = _extension()
    # diagram_scale_factor, not _canvas_factor: this figure is square by construction
    # (its rings have to stay circular), so it *fits inside* the canvas rather than
    # taking its shape. The width-only ratio ignored the canvas height, so size="slide"
    # gave a square that only happened not to overflow a 7.5in slide.
    factor = diagram_scale_factor(TARGET_FIGSIZE, size=size, zoom=zoom)
    # not `frame`: that name is taken below for a per-group slice of the DataFrame
    frame_size = (TARGET_FRAME_PX[0] * factor, TARGET_FRAME_PX[1] * factor)
    sizes = bokeh_scale(frame_size, font_scale=font_scale)
    fontsize = bokeh_fontsize(frame_size, font_scale=font_scale)
    labels_mode = _resolve_legend_style(legend_style)
    if labels_mode == "grid":
        # Bokeh legends are flat — there is no matrix layout to draw here, unlike the
        # static renderer (and interactive taylor/paired, which delegate to it). The
        # combined "colour · marker" entries built below already spell out each
        # present (colour, marker) pair with its true glyph, so the fallback loses
        # only the tabular arrangement, not the information.
        warnings.warn(
            'legend_style="grid" has no interactive form (bokeh legends are flat); '
            'showing combined "color · marker" entries instead.',
            stacklevel=2,
        )
        labels_mode = "legend"
    recs = [
        dict(
            i.get("metrics", {}),
            label=i.get("label") or "",
            units=units_text(i.get("units"), statistic_of(i)) or None,
        )
        for i in items
    ]
    # groups= lands on `df` only (below), so the check gets its own copy carrying the
    # synthesized "group" field, the same one summary._records builds statically.
    level_labels = _resolve_level_labels(
        level_labels,
        [
            dict(
                r,
                group=groups.get(r.get("reference"), groups.get(r["label"], "other")),
            )
            for r in recs
        ]
        if groups and level_labels is not None
        else recs,
    )
    recs = _drop_unplottable(recs, family="target", normalize=normalize)
    df = pd.DataFrame(recs)
    if groups:
        # Mirrors summary._records: keyed by each record's own reference (its
        # catalog source name), falling back to the label for a hand-built table.
        df["group"] = [
            groups.get(rec.get("reference"), groups.get(rec["label"], "other"))
            for rec in recs
        ]
        if not color_by and not marker_by:
            color_by = "group"
    # the same default the static target draws: depth rides on the marker shape when a
    # colour group spans several depths
    marker_by = default_marker_by(recs, color_by, marker_by)
    if not normalize:
        _warn_mixed_variables(recs, "target")
    xy = np.array([_target_xy(r, normalize) for r in recs])
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    arrows_field = _resolve_arrows(arrows)
    chains = _arrow_chains(recs, arrows_field) if arrows_field else []
    df["_arrow_start"] = df.index.isin({idxs[0] for idxs in chains})

    # Mirrors summary._group_styles: colour follows marker groups when no colour
    # dimension was named, so the legend has one entry per group rather than a
    # duplicate entry per point.
    if color_by in df.columns:
        color_dim = color_by
    elif marker_by in df.columns:
        color_dim = marker_by
    else:
        color_dim = "label"
    cols = [
        c
        for c in ("label", "bias", "rmse", "corr", "sigma_ratio", "n", color_dim)
        if c in df.columns
    ]
    cols = list(dict.fromkeys(cols))

    # One element per group with a *fixed* colour, rather than one element coloured by a
    # field. Bokeh cannot build a legend from a colour field and overlay labels at once
    # (E-1006: non-matching data sources), which is exactly what color_by + marker_by
    # asks for. Explicit groups also pin the colours to COLOR_CYCLE by level index, so a
    # diagram keeps its colours when the same call is rendered statically.
    # _column_levels (list membership via `==`), not `dict.fromkeys` over the column:
    # color_dim/marker_by can be "depth", whose value is a {"min", "max"} band for a
    # band selection, which dict.fromkeys can't hash. Reads from `df`, not `recs` --
    # color_dim can be the "group" column groups= synthesizes onto df alone.
    color_levels = _column_levels(df[color_dim])
    grouped_by_marker = marker_by in df.columns
    marker_levels = _column_levels(df[marker_by]) if grouped_by_marker else []

    # Mirrors summary._group_styles exactly: colour/alpha/size style by color_dim, the
    # same field the points are already grouped and legended by, so a dict keys the
    # same levels a caller sees in the legend either renderer draws. With no grouping
    # at all color_dim is "label", one level per point in record order, so this
    # reproduces the static per-point styling exactly.
    level_colors = _resolve_colors(colors, color_levels, color_dim)
    level_alphas = _resolve_per_level(
        alpha, color_levels, color_dim, default=None, param="alpha"
    )
    level_scales = _resolve_per_level(
        marker_scale, color_levels, color_dim, default=1.0, param="marker_scale"
    )

    def _label(color_level, marker_level):
        # pretty_level, not str(): the static legend spells levels through it, and the
        # two renderers must not disagree about what the same group is called.
        if marker_levels and color_by:
            return (
                f"{pretty_level(color_dim, color_level, level_labels)} · "
                f"{pretty_level(marker_by, marker_level, level_labels)}"
            )
        if marker_levels:
            return pretty_level(marker_by, marker_level, level_labels)
        return pretty_level(color_dim, color_level, level_labels)

    elements = []
    for mi, marker_level in enumerate(marker_levels or [None]):
        for color_level in color_levels:
            frame = df[df[color_dim] == color_level]
            if marker_levels:
                frame = frame[frame[marker_by] == marker_level]
            if frame.empty:
                continue
            level_alpha = level_alphas[color_level]
            alpha_opts = (
                {}
                if level_alpha is None
                else {"fill_alpha": level_alpha, "line_alpha": level_alpha}
            )
            marker = _BOKEH_MARKERS[mi % len(_BOKEH_MARKERS)]
            label = _label(color_level, marker_level)
            # A chain's first point is hollow, exactly like the static renderer --
            # split into two elements (bokeh has no per-point fill toggle) so the
            # legend still gets one filled swatch per group. If a group is *all*
            # chain starts (arrows on a set with no later point to fill), the hollow
            # element carries the legend instead of dropping the group from it.
            rest = frame[~frame["_arrow_start"]] if arrows_field else frame
            starts = frame[frame["_arrow_start"]] if arrows_field else frame.iloc[0:0]
            if not rest.empty:
                elements.append(
                    hv.Points(
                        rest,
                        kdims=["x", "y"],
                        vdims=cols,
                        label=label,
                    ).opts(
                        size=11 * level_scales[color_level],
                        color=level_colors[color_level],
                        marker=marker,
                        tools=["hover"],
                        # Below, matching the static diagrams: target points scatter
                        # around the origin, so a legend inside the frame collides
                        # with the data.
                        legend_position="bottom",
                        show_legend=labels_mode == "legend",
                        line_color="white",
                        line_width=1,
                        **alpha_opts,
                    )
                )
            if not starts.empty:
                elements.append(
                    hv.Points(
                        starts,
                        kdims=["x", "y"],
                        vdims=cols,
                        label=label,
                    ).opts(
                        size=11 * level_scales[color_level],
                        marker=marker,
                        tools=["hover"],
                        legend_position="bottom",
                        show_legend=(labels_mode == "legend") and rest.empty,
                        fill_alpha=0,
                        line_color=level_colors[color_level],
                        line_width=1.5,
                        **(
                            {"line_alpha": level_alpha}
                            if level_alpha is not None
                            else {}
                        ),
                    )
                )
    points = hv.Overlay(elements)

    if labels_mode == "annotate":
        points = points * hv.Labels(df, kdims=["x", "y"], vdims="label").opts(
            # bokeh's fontsize dict has no slot for a Labels element, so this one role
            # is taken from the scale directly rather than through _BOKEH_KEYS
            text_font_size=sizes["annotation"],
            yoffset=0.06,
            text_color="black",
        )
    rings, boundary = _target_rings(circles, normalize, recs)
    lim = _target_lim(
        df["x"].to_numpy(),
        df["y"].to_numpy(),
        rings,
        normalize=normalize,
        robust=robust,
        lim=lim,
    )

    theta = np.linspace(0, 2 * np.pi, 181)
    guides = hv.Overlay(
        [
            hv.Path([np.column_stack([rad * np.cos(theta), rad * np.sin(theta)])]).opts(
                color="grey",
                line_dash=(
                    "dashed"
                    if boundary is not None and np.isclose(rad, boundary)
                    else "dotted"
                ),
                line_width=1,
            )
            for rad in rings
        ]
        + [
            hv.HLine(0).opts(color="lightgrey", line_width=1),
            hv.VLine(0).opts(color="lightgrey", line_width=1),
            # the reference sits at the origin, as in the static version. A dict
            # marker_scale has no single level to key the reference on, so it stays
            # unscaled (_scalar_scale's fallback), matching the static reference star.
            hv.Scatter([(0.0, 0.0)]).opts(
                marker="star", size=16 * _scalar_scale(marker_scale), color="black"
            ),
        ]
    )

    # A second, emphasized layer on top of everything -- a highlighted subset
    # (overlay=), a per-group centroid (summary_points=), or both. Each overlay
    # entry is its own small hv.Scatter rather than one grouped hv.Points per
    # (marker_level, color_level) the way the base layer batches -- an overlay is
    # inherently a handful of points, so there is no batching to gain from.
    overlay_specs = []
    if overlay is not None:
        overlay_specs += _overlay_point_specs(
            overlay,
            groups,
            lambda r: _target_xy(r, normalize)[0],
            lambda r: _target_xy(r, normalize)[1],
        )
    if summary_points:
        overlay_specs += _summary_point_specs(
            recs,
            df["x"].to_numpy(),
            df["y"].to_numpy(),
            color_dim,
            summary_points,
            weights_field=_weighting.resolve(
                any("n_eff" in r for r in recs),
                summary_weights,
                param_name="summary_weights",
            ),
            marker_field=marker_by if summary_split_markers else None,
        )
    overlay_layer = None
    if overlay_specs:
        # _LevelMap, not plain dict: marker_by can be "depth", whose value is a
        # {"min", "max"} band for a band selection -- see _LevelMap's docstring.
        marker_map = (
            _LevelMap(
                (lev, _BOKEH_MARKERS[i % len(_BOKEH_MARKERS)])
                for i, lev in enumerate(marker_levels)
            )
            if grouped_by_marker
            else _LevelMap()
        )
        base_styles = _Styles(
            colors=[level_colors[r.get(color_dim)] for r in recs],
            markers=(
                [marker_map[r.get(marker_by)] for r in recs]
                if grouped_by_marker
                else [_BOKEH_MARKERS[0]] * len(recs)
            ),
            alphas=[],
            scales=[],
            handles=[],
        )
        overlay_recs = [spec[2] for spec in overlay_specs]
        overlay_styles = _resolve_overlay_style(
            overlay_recs,
            recs,
            base_styles,
            style_field=color_dim,
            marker_by=marker_by,
            overlay_marker_scale=overlay_marker_scale,
            overlay_alpha=overlay_alpha,
        )
        overlay_elements = []
        for (xi, yi, _rec, _mk_override), col, mk, al, scl in zip(
            overlay_specs,
            overlay_styles.colors,
            overlay_styles.markers,
            overlay_styles.alphas,
            overlay_styles.scales,
            strict=True,
        ):
            # An overlay/centroid always defers to its own group's resolved
            # marker (mk) -- see _summary_point_specs and _resolve_overlay_style.
            marker = mk
            alpha_opts = {} if al is None else {"fill_alpha": al, "line_alpha": al}
            overlay_elements.append(
                hv.Scatter([(xi, yi)]).opts(
                    size=16 * scl,
                    color=col,
                    marker=marker,
                    line_color="black",
                    line_width=1.2,
                    **alpha_opts,
                )
            )
        overlay_layer = hv.Overlay(overlay_elements)

    result = guides * points
    if overlay_layer is not None:
        result = result * overlay_layer
    xlabel, ylabel = _target_labels(normalize, recs, tex=False)
    opts = dict(
        # equal frame dims + data_aspect keeps the guide circles circular; fixed
        # width/height would fight the aspect and squash them into ellipses
        frame_width=round(frame_size[0]),
        frame_height=round(frame_size[1]),
        data_aspect=1,
        fontsize=fontsize,
        xlabel=xlabel,
        ylabel=ylabel,
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        title=title or "Target diagram",
    )
    if chains:
        # Colour follows the *end* point of each segment, same as the static
        # renderer — well-defined even when `arrows` and color_dim name the same
        # field (a colour-graded chain).
        point_colors = [level_colors[v] for v in df[color_dim]]
        xs, ys = df["x"].to_numpy(), df["y"].to_numpy()
        segments = [
            (xs[i], ys[i], xs[j], ys[j], point_colors[j])
            for idxs in chains
            for i, j in pairwise(idxs)
        ]
        opts["hooks"] = [_target_arrows_hook(segments)]
    return result.opts(**opts)


def _identity_xform(xs, ys):
    """Return coordinates unchanged: they are already in the panel's frame."""
    return xs, ys


def _shift_to_180_frame(xs, ys):
    """Shift ±180 longitudes into a ``PlateCarree(central_longitude=180)`` frame.

    ``x = (lon % 360) - 180`` -- the same formula :func:`_offline_coastline` uses for
    its plain-holoviews geometry, which takes no part in geoviews's automatic projection
    and so has to be moved by hand.
    """
    return (np.asarray(xs, dtype=float) % 360.0) - 180.0, np.asarray(ys, dtype=float)


def _wrap_to_180(xs, ys):
    """Wrap a 0-360-spelled overlay into the ±180 frame geoviews draws a mesh in.

    A domain ring, a station or a window may be spelled ``261…269`` while the mesh they
    belong to is stored 0-360 without straddling anything: geoviews wraps such a mesh
    into ``-99…-91`` itself, so a plain overlay left at ``261…269`` would sit a full
    turn off it. Only an ``x`` outside [−180, 180] moves (``((x + 180) % 360) - 180``);
    in-range values — including exactly 180 and −180, which the plain modulo would fold
    onto each other — are left as they are, as is ``y``.
    """
    xs = np.array(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    out = (xs < -180.0) | (xs > 180.0)
    xs[out] = ((xs[out] + 180.0) % 360.0) - 180.0
    return xs, ys


def _overlay_xform(field, tiles, *, geo: bool = True):
    """Return the transform that moves plain-element geometry into ``field``'s frame.

    Plain holoviews elements (a domain ring, the ``extent`` window, a location's paths
    and boxes) take no part in geoviews's automatic projection, so they are moved into
    the panel's frame by hand, and which frame that is decides how:

    * Web Mercator metres under a tile basemap (:func:`_to_mercator`);
    * the 180-centred shift on an untiled dateline-straddling field, whose frame
      :func:`_output_projection` picks (:func:`_shift_to_180_frame`);
    * any other untiled geographic panel, plain degrees in ±180 (:func:`_wrap_to_180`):
      already right for a ±180 overlay, and it pulls a 0-360-spelled one over a mesh
      geoviews has wrapped into ±180;
    * the identity for a non-geographic panel (``geo=False``), which has no frame to
      move into.
    """
    if geo and tiles:
        return _to_mercator
    if geo and _output_projection(field) is not None:
        return _shift_to_180_frame
    if geo:
        return _wrap_to_180
    return _identity_xform


def _location_legend_entries(items, colors, legend) -> bool:
    """Whether ``legend`` leaves at least one entry to key for ``items``."""
    from ocean_metrics.plot.locations import (
        annotation_anchors,
        legend_groups,
        resolve_location_legend,
    )

    legend = resolve_location_legend(legend)
    if not legend:
        return False
    if legend == "annotate":
        return bool(annotation_anchors(items, colors)[1])
    return bool(legend_groups(items, colors))


#: Pixel gap between a ``legend="annotate"`` label and the shape it names.
_ANNOTATE_OFFSET_PX = 5


def _label_offset_hook(dx: int, dy: int, px: float = _ANNOTATE_OFFSET_PX):
    """Bokeh finalize hook: nudge a ``hv.Labels`` text ``px`` pixels toward ``dx, dy``.

    ``hv.Labels``' own ``xoffset``/``yoffset`` options are in *data* units, which would
    move a label by a different screen distance at every zoom (and, under a tile
    basemap, in Web Mercator metres). The bokeh ``LabelSet`` glyph's ``x_offset`` /
    ``y_offset`` are screen pixels (y up is positive in bokeh's offset, matching
    ``dy``), so the hook sets those instead.
    """

    def hook(plot, element):
        glyph = plot.handles.get("glyph")
        if glyph is not None:
            glyph.x_offset = dx * px
            glyph.y_offset = dy * px

    return hook


def _location_elements(
    items,
    *,
    xform,
    marker_size: float,
    legend: bool | str,
    colors=None,
    font_size: str | None = None,
    key: bool = True,
) -> list:
    """Build the holoviews elements for ``locations``-family items, in draw order.

    One run of elements per legend group (see
    :func:`~ocean_metrics.plot.locations.legend_groups`: a featureType, or a labelled
    selection of its own), in that order -- extent boxes, then point markers, then
    line/ring paths within each -- so the legend lists the groups in the same order
    the static renderer's does. A group that draws more than one kind of element
    (several selections sharing one label, a box and a transect say) needs no special
    handling to stay one legend entry: bokeh files glyphs carrying the same label under
    a single legend item (and its click-to-hide toggles them together). Shared by
    :func:`_locations` (its own map) and :func:`_field_facet` (drawn over a field), so a
    location looks the same on either.

    ``xform(xs, ys)`` moves *plain* holoviews geometry (rectangle corners, path
    vertices) into the panel's frame: ``gv.Points`` is left in degrees, since geoviews
    projects its own elements from their ``crs`` -- shifting them too would move them
    twice. Rectangles and paths are plain ``hv`` elements deliberately:
    ``gv.Rectangles`` + hover crashes in geoviews's bokeh hover handling (its
    ``_process_hover_geo`` assumes two kdims), and a geoviews path re-projects its
    geometry from scratch on every render. Every element takes ``apply_ranges=False``:
    on a field map these are context for the field, not something the view should
    widen to hold -- the interactive counterpart of the static view-freeze in
    :func:`ocean_metrics.plot.matplotlib_renderer._overlay_locations`.

    ``colors`` is :func:`~ocean_metrics.plot.locations.legend_groups`'s override; each
    group's colour reaches its glyphs and so its legend entry alike.

    ``legend="annotate"`` writes each labelled selection group's label next to its
    shape instead of keying it (see
    :func:`~ocean_metrics.plot.locations.annotation_anchors`): that group's glyphs are
    drawn without a legend label, and one ``hv.Labels`` per anchor follows the glyphs,
    positioned through ``xform`` like the plain geometry (the 180-centred frame and
    Web Mercator included). The text is bold in the group's colour, ``font_size`` (the
    panel's legend size), offset 5 screen pixels from the anchor by
    :func:`_label_offset_hook`, and has no halo -- bokeh text has no stroke to draw
    one with. Unlabelled groups keep their legend entries as usual. ``key=False`` drops
    every legend entry but keeps the annotation text: a facet keys the legend on its
    first panel only, yet each panel's shapes need their names.
    """
    import geoviews as gv
    import pandas as pd
    from bokeh.models import HoverTool

    from ocean_metrics.plot.locations import (
        HOVER_FIELDS,
        annotation_anchors,
        legend_groups,
        resolve_location_legend,
    )

    hv = _extension()
    legend = resolve_location_legend(legend)
    annotate = legend == "annotate"
    anchors: list[dict] = []
    annotated: set[str] = set()
    if annotate:
        anchors, _unlabelled = annotation_anchors(items, colors)
        annotated = {a["text"] for a in anchors}
        legend = True  # the unlabelled groups keep their entries
    legend = legend and key

    def hover_tool():
        # A fresh HoverTool per element — a bokeh model belongs to one renderer.
        # Explicit tooltips rather than bokeh's defaults, which would append the
        # kdims: raw Web Mercator metres for a rectangle corner under tiles.
        return HoverTool(tooltips=[(f, f"@{{{f}}}") for f in HOVER_FIELDS])

    elements: list = []

    for label, style, group_items in legend_groups(items, colors):
        # an annotated group is named by its text label, not a legend entry
        show = bool(legend) and not (
            annotate
            and label in annotated
            and group_items[0].get("featureType") == "selection"
        )
        extent_items = [i for i in group_items if i["kind"] == "extent"]
        point_items = [i for i in group_items if i["kind"] == "point"]
        path_items = [i for i in group_items if i["kind"] in ("line", "ring")]

        if extent_items:
            rect_rows = [
                {"lon0": lo, "lat0": la, "lon1": hi, "lat1": ha}
                | {field: item[field] for field in HOVER_FIELDS}
                for item in extent_items
                for lo, la, hi, ha in item["bboxes"]
            ]
            rect_df = pd.DataFrame(rect_rows)
            for lon_col, lat_col in (("lon0", "lat0"), ("lon1", "lat1")):
                rect_df[lon_col], rect_df[lat_col] = xform(
                    rect_df[lon_col], rect_df[lat_col]
                )
            elements.append(
                hv.Rectangles(
                    rect_df,
                    kdims=["lon0", "lat0", "lon1", "lat1"],
                    vdims=list(HOVER_FIELDS),
                    label=label,
                ).opts(
                    fill_alpha=0,
                    line_dash="solid" if style["linestyle"] == "-" else "dashed",
                    line_color=style["color"],
                    line_width=1.5,
                    tools=[hover_tool()],
                    show_legend=show,
                    apply_ranges=False,
                )
            )

        if point_items:
            marker = (
                style["bokeh_marker"]
                or _BOKEH_MARKERS[style["marker_index"] % len(_BOKEH_MARKERS)]
            )
            frame = pd.DataFrame(point_items)[["lon", "lat", *HOVER_FIELDS]]
            # One element per group with a fixed colour, as the Target diagram
            # groups its points.
            elements.append(
                gv.Points(
                    frame,
                    kdims=["lon", "lat"],
                    vdims=list(HOVER_FIELDS),
                    label=label,
                ).opts(
                    color=style["color"],
                    marker=marker,
                    size=marker_size,
                    tools=[hover_tool()],
                    line_color="white",
                    line_width=1,
                    show_legend=show,
                    apply_ranges=False,
                )
            )

        # "line" (a selection slice) and "ring" (a domain outline) are plain paths,
        # not geoviews elements. No hover on these in v1, matching _domain_overlay's
        # own domain ring: there is nothing per-glyph to report.
        if path_items:
            any_solid = any(item["kind"] == "line" for item in path_items)
            segments = []
            for item in path_items:
                for seg in item["paths"]:
                    xs, ys = xform(seg[:, 0].astype(float), seg[:, 1].astype(float))
                    segments.append(np.column_stack([xs, ys]))
            elements.append(
                hv.Path(segments, label=label).opts(
                    color=style["color"],
                    line_dash="solid" if any_solid else "dashed",
                    line_width=1.8 if any_solid else 1.0,
                    show_legend=show,
                    apply_ranges=False,
                )
            )
    for anchor in anchors:
        xs, ys = xform([anchor["lon"]], [anchor["lat"]])
        opts = {
            "text_color": anchor["color"],
            "text_font_style": "bold",
            "text_align": anchor["ha"],
            "text_baseline": "middle" if anchor["va"] == "center" else "bottom",
            "apply_ranges": False,
            "show_legend": False,
            "hooks": [_label_offset_hook(anchor["dx"], anchor["dy"])],
        }
        if font_size:
            opts["text_font_size"] = font_size
        elements.append(
            hv.Labels(
                {"x": [float(xs[0])], "y": [float(ys[0])], "text": [anchor["text"]]},
                kdims=["x", "y"],
                vdims=["text"],
            ).opts(**opts)
        )
    return elements


def _locations(
    items,
    *,
    title: str | None = None,
    extent: tuple[float, float, float, float] | None = None,
    tiles: str | bool | None = "EsriOceanBase",
    legend: bool | str = True,
    marker_size: float = 9.0,
    colors=None,
    size=None,
    zoom: float = 1.0,
    font_scale: float = 1.0,
    coastline_resolution: str = DEFAULT_COASTLINE_RESOLUTION,
    land: bool | float = True,
    **_,
):
    """Interactive dataset-location map: hoverable markers and extent boxes.

    Items come from :func:`ocean_metrics.plot.locations.build_items`; hovering any
    marker (or a grid's dashed extent rectangle) reads that dataset's metadata —
    the :data:`~ocean_metrics.plot.locations.HOVER_FIELDS` record, pre-formatted by
    the builder so both renderers agree on it.

    Web tiles are on by default (``"EsriOceanBase"``): a locations map exists to be
    panned and zoomed into, which a bare coastline serves poorly. Pass ``tiles=None``
    for the offline coastline basemap the other map families default to, at
    ``coastline_resolution`` (see :mod:`ocean_metrics.plot.coastline`): one clipped,
    once-built path (:func:`_offline_coastline`, cut to the ``extent`` given here)
    rather than a geoviews ``Feature``, and the frame is pinned to plain PlateCarree
    degrees, since an overlay with no geoviews ``Feature`` in it would otherwise fall
    back to Web Mercator metres and leave the markers far off the degree view. Extent
    boxes are plain ``hv.Rectangles`` deliberately —
    ``gv.Rectangles`` + hover crashes in geoviews's bokeh hover handling (its
    ``_process_hover_geo`` assumes two kdims) — so with tiles on, their corners
    (and the ``extent`` limits) are projected to Web Mercator here, since plain
    holoviews elements take no part in geoviews's automatic projection. Lon/lat
    limits on a tiled plot silently blank it (see :func:`_quadmesh`); projecting
    the bounds is the real fix, and lets the map open framed on the datasets
    rather than at world extent.

    ``land=False`` drops that offline coastline outline too, for a bare basemap; it
    has no effect with ``tiles`` on, the tile layer already showing land.

    ``legend`` is ``True`` (the key), ``False``, or ``"annotate"``: each labelled
    selection's name is written beside its shape and only the unlabelled groups are
    keyed, if any (see :func:`_location_elements`).

    ``colors`` overrides the legend groups' colours -- a string for every selection
    group, a list as the selection palette, or a ``{legend label: colour}`` dict; see
    :func:`~ocean_metrics.plot.locations.legend_groups`.
    """
    hv = _extension()
    if tiles is True:
        tiles = "EsriOceanBase"
    tiles = _check_tiles(tiles or None)

    to_mercator = _to_mercator

    if extent is None:
        from ocean_metrics.plot.locations import _default_extent

        extent = _default_extent(items)
    lon0, lat0, lon1, lat1 = (float(v) for v in extent)
    aspect = max(lon1 - lon0, 1e-6) / max(lat1 - lat0, 1e-6)
    aspect /= _lat_stretch(lat0, lat1)  # true shape, as the static map is
    px = frame_px(aspect, width_px=SOLO_PANEL_WIDTH_PX * _canvas_factor(size, zoom))
    fontsize = bokeh_fontsize(px, font_scale=font_scale)

    if tiles:
        from geoviews import tile_sources

        overlay = tile_sources.tile_sources[tiles]
    else:
        # the same once-built, clipped path every other untiled map draws, cut to this
        # map's own window (there is no field here to measure). None for land=False or a
        # coastline that could not be built: a bare basemap, as an empty Overlay rather
        # than None so every subsequent group below can keep composing with
        # `overlay * ...` unconditionally.
        overlay = _offline_coastline(
            extent=(lon0, lon1, lat0, lat1),
            tiles=tiles,
            land=land,
            coastline_resolution=coastline_resolution,
        )
        if overlay is None:
            overlay = hv.Overlay([])

    for element in _location_elements(
        items,
        xform=to_mercator if tiles else _identity_xform,
        marker_size=marker_size,
        colors=colors,
        legend=legend,
        font_size=fontsize["legend"],
    ):
        overlay = overlay * element

    opts: dict[str, Any] = {
        "frame_width": px[0],
        "frame_height": px[1],
        "fontsize": fontsize,
        "title": title or "",
    }
    if _location_legend_entries(items, colors, legend):
        opts["legend_position"] = "right"
    if tiles:
        xs, ys = to_mercator([lon0, lon1], [lat0, lat1])
        opts["xlim"], opts["ylim"] = (xs[0], xs[1]), (ys[0], ys[1])
    else:
        import cartopy.crs as ccrs

        # Pin the frame to degrees: with no geoviews Feature in the overlay (the
        # coastline is a plain path) geoviews would default the gv.Points' frame to
        # Web Mercator, putting every marker at ~1e7 m against limits in degrees.
        opts["projection"] = ccrs.PlateCarree()
        opts["xlim"], opts["ylim"] = (lon0, lon1), (lat0, lat1)
    return overlay.opts(**opts)


def render(spec, **kwargs: Any):
    """Draw a :class:`PlotSpec` interactively; delegate families bokeh cannot do."""
    opts = {**spec.options, **kwargs}
    family = spec.family

    if family in _DELEGATED:
        warnings.warn(
            f"{family!r} has no interactive form (its floating polar axis is "
            "matplotlib-specific); rendering it statically instead.",
            stacklevel=2,
        )
        from ocean_metrics.plot.matplotlib_renderer import render as mpl_render

        return mpl_render(spec, **kwargs)

    ignored = _STATIC_ONLY_KWARGS & opts.keys()
    if ignored:
        warnings.warn(
            f"{sorted(ignored)} only affect the static (matplotlib) renderer and "
            "have no effect here — pass renderer='matplotlib' for them to apply.",
            stacklevel=2,
        )

    # The family functions take **_, so an option one level too high (label_size, which
    # belongs inside colorbar_kwargs) is absorbed in silence here where the static
    # renderer raises. Say so, or the same typo is a loud error in one renderer and no
    # error at all in the other.
    from ocean_metrics.plot.matplotlib_renderer import _nested_owner

    for key in sorted(opts.keys() - _STATIC_ONLY_KWARGS):
        owner = _nested_owner(key)
        if owner and owner not in opts:
            warnings.warn(
                f"{key!r} is not a top-level plot option — it belongs inside "
                f"{owner}, e.g. {owner}={{{key!r}: ...}}. Ignoring it.",
                stacklevel=2,
            )

    # options the static renderer understands but bokeh has no use for. Split by family
    # because this list is *not* universal: `mark` is meaningless for a map here (bokeh
    # draws a quadmesh either way) and load-bearing for a line panel, which honors
    # mark="line+marker"/"step". Dropped for every family, it would be accepted and
    # silently discarded for the one that implements it -- the exact failure
    # tests/test_renderers.py exists to catch.
    drops = [
        "figsize",
        # bokeh attaches a colorbar to the plot frame, so it already starts and ends
        # level with the panel — align_colorbars is satisfied here by construction
        # rather than ignored, hence a silent drop and not _STATIC_ONLY_KWARGS.
        "align_colorbars",
        # bokeh lays out its own text and never clips a long label the way a fixed
        # matplotlib axes does, so the shrink-to-fit pass has nothing to do here.
        "fit_text",
        "row_height",
        "mark",
        "metrics",
        # bokeh labels every panel's own axes and has no notion of borrowing a
        # neighbour's, so there is nothing for this to switch off
        "shared_axis_labels",
        *_STATIC_ONLY_KWARGS,
    ]
    if family in ("series", "profile"):
        # A line panel has no colormap, no map and no fixed axes, so the map-only drops
        # do not apply to it -- and `mark` and `metrics_kwargs` do.
        drops = [d for d in drops if d not in ("mark", "metrics")]
    if family == "metrics_series":
        # `metrics` here is the family's own option (which metrics to draw), not the
        # map families' statistics box
        drops = [d for d in drops if d != "metrics"]
    if family in ("time_depth", "time_depth_row"):
        # time_depth's own mark ("scatter"/"pcolormesh") is load-bearing here too --
        # unlike a map family, it genuinely changes which of two drawing calls this
        # renderer makes, not just a matplotlib-only mark keyword. time_depth_row
        # shares the same load-bearing mark, for the same reason, one row over.
        drops = [d for d in drops if d != "mark"]
    if family in ("section", "section_row"):
        # a section's mark picks coloured cells ("pcolormesh") or smooth filled bands
        # ("contourf") -- two different drawings here, so it is read, not dropped. (A
        # cross's two panels are drawn by _section too, but a cross offers no mark.)
        drops = [d for d in drops if d != "mark"]
    if family not in _MOVIES:
        # a movie is the only family with something to write here (a standalone HTML
        # page, the interactive counterpart of an mp4) and the only one that plays at a
        # rate; everywhere else both are the static renderer's business
        drops += ["save", "fps", "dpi", "progress"]
    for drop in drops:
        opts.pop(drop, None)

    if family == "field_row":
        # Default the row's overall title to variable · depth · time, exactly as the
        # static field_row does (a single row has no left-edge row label to name the
        # variable — that is field_grid's, and only when it stacks several). Kept in the
        # dispatch, not _field_row, so _field_grid's per-row calls never pick it up and
        # title every row where the grid means to carry one name up top.
        from ocean_metrics.plot.matplotlib_renderer import suptitle_text

        item = spec.single
        opts.setdefault(
            "title",
            suptitle_text(
                item.get("standard_name"),
                (item.get("depth"), item.get("time"), item.get("region")),
            ),
        )
        return _field_row(item, **opts)
    if family == "field_grid":
        return _field_grid(spec.items, **opts)
    if family == "field_facet":
        return _field_facet(spec.single, **opts)
    if family == "field_map_grid":
        return _field_map_grid(spec.items, **opts)
    if family == "field_movie":
        return _field_movie(spec.items, **opts)
    if family == "facet_movie":
        return _facet_movie(spec.single, **opts)
    if family == "series":
        return _series(spec.items, **opts)
    if family == "profile":
        if "secondary_y" in opts:
            warnings.warn(
                "'secondary_y' is not an option of profile -- a profile's value "
                "axis is x (depth is y), so its twin is secondary_x. Ignoring it.",
                stacklevel=2,
            )
            opts.pop("secondary_y", None)
        return _profile(spec.items, **opts)
    if family == "XY":
        if "domain" in opts:
            warnings.warn(
                "'domain' is not an option of XY -- an XY plot has no map to "
                "outline. Ignoring it.",
                stacklevel=2,
            )
            opts.pop("domain", None)
        return _xy(spec.items, **opts)
    if family == "section":
        if "domain" in opts:
            warnings.warn(
                "'domain' is not an option of section -- a section has no map to "
                "outline. Ignoring it.",
                stacklevel=2,
            )
            opts.pop("domain", None)
        if len(spec.items) > 1:
            return _section_grid(spec.items, **opts)
        return _section(spec.single, **opts)
    if family == "section_row":
        if "domain" in opts:
            warnings.warn(
                "'domain' is not an option of section_row -- a section has no map "
                "to outline. Ignoring it.",
                stacklevel=2,
            )
            opts.pop("domain", None)
        if len(spec.items) > 1 or opts.get("panels") == "difference":
            return _section_row_grid(spec.items, **opts)
        return _section_row(spec.single, **opts)
    if family == "cross":
        if "domain" in opts:
            warnings.warn(
                "'domain' is not an option of cross -- a cross has no map to "
                "outline. Ignoring it.",
                stacklevel=2,
            )
            opts.pop("domain", None)
        return _cross(spec.items, **opts)
    if family == "time_depth":
        if "domain" in opts:
            warnings.warn(
                "'domain' is not an option of time_depth -- a time_depth panel "
                "has no map to outline. Ignoring it.",
                stacklevel=2,
            )
            opts.pop("domain", None)
        if len(spec.items) > 1:
            return _time_depth_grid(spec.items, **opts)
        if "rows" in opts or "cols" in opts:
            # rows=/cols= are real options -- of time_depth_grid, not this
            # single panel -- so there is nothing to facet; warn and drop
            # rather than raise, matching this renderer's own convention for
            # an option a smaller shape has no use for (see 'domain' above).
            warnings.warn(
                "rows=/cols= need several panels to facet -- this FieldSet has "
                "a single time_depth panel, so there is no grid to arrange. "
                "Ignoring them.",
                stacklevel=2,
            )
            opts.pop("rows", None)
            opts.pop("cols", None)
        return _time_depth(spec.single, **opts)
    if family == "time_depth_row":
        if "domain" in opts:
            warnings.warn(
                "'domain' is not an option of time_depth_row -- a time_depth row "
                "has no map to outline. Ignoring it.",
                stacklevel=2,
            )
            opts.pop("domain", None)
        if len(spec.items) > 1:
            return _time_depth_row_grid(spec.items, **opts)
        return _time_depth_row(spec.single, **opts)
    if family == "skill_map":
        return _skill_map(spec.items, **opts)
    if family == "locations":
        return _locations(spec.items, **opts)
    if family == "target":
        return _target(spec.items, **opts)
    if family == "portrait":
        return _portrait(spec.items, **opts)
    if family == "metrics_series":
        return _metrics_series(spec.items, **opts)
    raise NotImplementedError(f"holoviews renderer: family {family!r} not implemented")


register_renderer("holoviews", render)
