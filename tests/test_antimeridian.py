"""A domain straddling the antimeridian must not come back painted across the globe.

The PACMED Pacific domain (longitudes 77°E to 316°E, crossing the dateline) forced
into ±180 has a bounding box the width of the planet, so the reference never got
cropped — and its 2-D longitudes folded mid-array (…179.9, -179.9…), so cell corners
derived across the fold averaged to ~0° and a conservative regrid painted the model
over the Atlantic. Regression tests for the whole chain: convention resolution, the
bbox crop, the corner derivation, and the map frame both renderers pick, and (for
interactive movies) the web-tile basemap and the offline coastline that stands in
for it.
"""

import warnings

import numpy as np
import pytest
import xarray as xr

from ocean_metrics import align as A
from tests._projection import central_longitude


def _pacific_test(ny=24, nx=40):
    """Build a curvilinear lane straddling the dateline, 0-360 native like ROMS."""
    lon = np.linspace(150.0, 250.0, nx)[None, :] * np.ones((ny, 1))
    lat = np.linspace(-20.0, 20.0, ny)[:, None] * np.ones((1, nx))
    return xr.DataArray(
        np.cos(np.deg2rad(lat)) * 10 + 5,
        dims=("eta", "xi"),
        coords={"lon": (("eta", "xi"), lon), "lat": (("eta", "xi"), lat)},
        attrs={"units": "mmol/m^3"},
    )


def _global_reference():
    """Build a 2-degree global grid in ±180, WOA-style."""
    lat = np.arange(-89.0, 90.0, 2.0)
    lon = np.arange(-179.0, 180.0, 2.0)
    return xr.DataArray(
        np.full((lat.size, lon.size), 5.0),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        attrs={"units": "mmol/m^3"},
    )


def test_natural_convention_follows_contiguity():
    assert A.natural_convention(_pacific_test()) == "0-360"
    assert A.natural_convention(_global_reference()) == "-180-180"
    # fits both conventions -> the ±180 default
    atlantic = _global_reference().sel(lon=slice(-40, 20))
    assert A.natural_convention(atlantic) == "-180-180"


def test_natural_convention_is_not_flipped_by_float_noise_on_a_tied_span():
    """A domain nowhere near the dateline (e.g. -160..-125) is an exact tie: both
    conventions give the same span. The two wrap computations round differently at
    the ~1e-14 level, so a bare ``<`` used to flip roughly a quarter of realistic
    (irregular, curvilinear-style) grids to "0-360" -- dropping their tiles for no
    reason. Seed 7 is pinned because it reproduced the flip before the fix.
    """
    rng = np.random.default_rng(7)
    lon = np.linspace(-160.0, -125.0, 24) + rng.normal(0, 1e-9, 24)
    field = xr.DataArray(
        np.full((10, 24), 5.0),
        dims=("lat", "lon"),
        coords={"lat": np.linspace(-15.0, 15.0, 10), "lon": lon},
    )
    assert A.natural_convention(field) == "-180-180"


def test_natural_convention_treats_180_as_a_seam_not_a_wrap():
    """A domain that reaches, but does not cross, the dateline (e.g. 120..180E)
    does not straddle anything -- but wrapping +180 to -180 for the ±180 span
    inflates it to the whole globe, so the domain used to lose its tiles anyway.
    """
    edge = xr.DataArray(
        np.full((5, 41), 5.0),
        dims=("lat", "lon"),
        coords={
            "lat": np.linspace(-10.0, 10.0, 5),
            "lon": np.linspace(120.0, 180.0, 41),
        },
    )
    assert A.natural_convention(edge) == "-180-180"

    overshoot = edge.assign_coords(lon=np.linspace(120.0, 180.0000001, 41))
    assert A.natural_convention(overshoot) == "-180-180"

    # a genuine straddler running through 180 must still read as 0-360
    straddler = edge.assign_coords(lon=np.linspace(170.0, 190.0, 41))
    assert A.natural_convention(straddler) == "0-360"


def test_a_degenerate_bbox_windows_the_pacific_domain_without_raising():
    """A point request spelled in ±180 must resolve to the same cell a request
    spelled in 0-360 would.

    A mooring's catalog position is typically ±180; the model's native grid here
    is 0-360 -- the wrap happens once, inside the point crop itself.
    """
    field = _pacific_test()  # 0-360 native, 150-250 degrees east
    lon_180, lat = -170.0, 0.0  # -170 == 190 in 0-360, inside the domain
    out = A.subset_to_bbox(field, (lon_180, lat, lon_180, lat))
    assert out.sizes["xi"] <= 2 * A.POINT_WINDOW_CELLS + 1
    assert out.sizes["eta"] <= 2 * A.POINT_WINDOW_CELLS + 1
    # the true nearest cell, found directly on the native (0-360) grid -- haversine
    # is 360-periodic, so the same cell is nearest regardless of which convention
    # the request happened to be spelled in.
    lon_vals, lat_vals = np.asarray(field["lon"]), np.asarray(field["lat"])
    iy, ix = A._nearest_indices(lon_vals, lat_vals, 190.0, 0.0)
    nearest_lon, nearest_lat = float(lon_vals[iy, ix]), float(lat_vals[iy, ix])
    match = (out["lon"].values == nearest_lon) & (out["lat"].values == nearest_lat)
    assert match.any()


def test_a_degenerate_bbox_outside_the_pacific_domain_still_returns_a_window():
    field = _pacific_test()
    out = A.subset_to_bbox(field, (0.0, 0.0, 0.0, 0.0))  # far outside 150-250E
    assert out.sizes["xi"] > 0 and out.sizes["eta"] > 0


@pytest.mark.parametrize("method", ["bilinear", "conservative_normed"])
def test_a_dateline_straddling_test_stays_inside_its_own_longitudes(method):
    """The bug in one line: a Pacific-only model must not fill a global map."""
    out = A.align(_pacific_test(), _global_reference(), method=method)
    assert out.attrs["lon_convention"] == "0-360"
    # the reference was cropped to the test's extent, not kept globe-wide
    assert float(out.lon.min()) >= 150.0 - 2 * A.DEFAULT_PAD - 2.0
    assert float(out.lon.max()) <= 250.0 + 2 * A.DEFAULT_PAD + 2.0
    # and the regridded lane holds sane values (the source spans 5..15)
    t = out["test"]
    assert np.isfinite(t).any()
    assert float(t.min()) >= 5.0 - 1e-6 and float(t.max()) <= 15.0 + 1e-6


@pytest.mark.parametrize("method", ["bilinear", "conservative_normed"])
def test_a_global_test_against_a_straddling_reference_follows_the_reference(method):
    """The roles swapped: WOA as the *test*, a Pacific model as the reference.

    A global test has no convention of its own, so "auto" used to keep ±180 and the
    test was never cropped -- the pair came back on the test's whole (coarser) grid,
    and the map frame centred on 0 tore the Pacific across both edges.
    """
    out = A.align(_global_reference(), _pacific_test(ny=80, nx=200), method=method)
    assert out.attrs["regrid_target"] == "test"  # the coarse global grid is kept
    assert out.attrs["lon_convention"] == "0-360"
    assert float(out.lon.min()) >= 150.0 - 2 * A.DEFAULT_PAD - 2.0
    assert float(out.lon.max()) <= 250.0 + 2 * A.DEFAULT_PAD + 2.0
    assert A.natural_convention(out["test"]) == "0-360"


def test_folded_corners_do_not_paint_the_far_side_of_the_planet():
    """Forced ±180, the fold is unavoidable — the corner unwrap must absorb it."""
    out = A.align(
        _pacific_test(),
        _global_reference(),
        method="conservative_normed",
        convention="-180-180",
    )
    # the ±180 bbox of a straddling domain is the whole globe, so the reference
    # stays wide — but nothing may land outside the test's own longitude band
    outside = out["test"].sel(lon=slice(-100.0, 140.0))
    assert int(np.isfinite(outside).sum()) == 0


def _fake_entry(monkeypatch, lon_min, lat_min, lon_max, lat_max):
    from types import SimpleNamespace

    entry = SimpleNamespace(
        metadata={
            "geospatial_lon_min": lon_min,
            "geospatial_lat_min": lat_min,
            "geospatial_lon_max": lon_max,
            "geospatial_lat_max": lat_max,
        }
    )
    monkeypatch.setattr(
        "ocean_metrics.catalog.resolve", lambda name: entry, raising=True
    )


def test_domain_box_stays_contiguous_for_a_straddling_domain(monkeypatch):
    from ocean_metrics import comparison

    _fake_entry(monkeypatch, 77.4, -54.3, 316.2, 66.1)
    lon_min, _, lon_max, _ = comparison._domain_of("pac")
    assert lon_min < lon_max, "box endpoints must stay ordered"
    assert (lon_min, lon_max) == (77.4, 316.2)


def test_domain_box_still_normalizes_a_non_straddling_domain(monkeypatch):
    from ocean_metrics import comparison

    _fake_entry(monkeypatch, 260.0, 18.0, 280.0, 31.0)
    lon_min, _, lon_max, _ = comparison._domain_of("gom")
    assert (lon_min, lon_max) == (-100.0, -80.0)


def test_domain_box_of_a_globe_spanning_0_360_grid_is_the_whole_globe(monkeypatch):
    """GLODAP declares cell centers 20.5..379.5 (0-360, one grid cell past a full
    wrap). Wrapping each endpoint independently collapses this to a near-zero-width
    sliver near 20E that overlaps no model domain -- the bug this guards against.
    """
    from ocean_metrics import comparison

    _fake_entry(monkeypatch, 20.5, -89.5, 379.5, 89.5)
    lon_min, _, lon_max, _ = comparison._domain_of("glodap")
    assert lon_min < lon_max, "box endpoints must stay ordered"
    assert (lon_min, lon_max) == (-180.0, 180.0)


def test_domain_box_of_a_near_global_180_grid_is_the_whole_globe(monkeypatch):
    """WOA-style ±180 declaration (-179.5..179.5) is the same globe-spanning case,
    just already expressed in the ±180 convention.
    """
    from ocean_metrics import comparison

    _fake_entry(monkeypatch, -179.5, -89.5, 179.5, 89.5)
    lon_min, _, lon_max, _ = comparison._domain_of("woa")
    assert (lon_min, lon_max) == (-180.0, 180.0)


# -- perimeter_of: the true grid-edge ring, not a bounding box -----------------------


def _rotated_grid(ny=20, nx=30, lon0=150.0, lat0=10.0, degrees=30.0):
    """Build a regular grid rotated ``degrees`` about its own origin.

    A stand-in for a ROMS domain whose rows/columns are not lines of constant
    lon/lat.
    """
    i, j = np.meshgrid(np.arange(nx), np.arange(ny))
    theta = np.radians(degrees)
    x = i * np.cos(theta) - j * np.sin(theta)
    y = i * np.sin(theta) + j * np.cos(theta)
    return lon0 + x, lat0 + y


def test_perimeter_traces_the_rotated_grid_edge_not_its_bbox():
    lon, lat = _rotated_grid()
    ring = A.perimeter_of(lon, lat, max_points=40)
    assert np.allclose(ring[0], ring[-1]), "ring must close"
    # every vertex is an actual grid-edge point, not a rectangle interpolated from
    # the corners -- so lat varies along the "top" edge instead of staying constant
    edge = {
        tuple(np.round(pt, 6))
        for edge_lon, edge_lat in (
            (lon[0, :], lat[0, :]),
            (lon[:, -1], lat[:, -1]),
            (lon[-1, :], lat[-1, :]),
            (lon[:, 0], lat[:, 0]),
        )
        for pt in np.stack([edge_lon, edge_lat], axis=1)
    }
    assert all(tuple(np.round(pt, 6)) in edge for pt in ring)
    assert np.ptp(lat[0, :]) > 1.0, "a rotated top edge is not flat"
    for corner in (
        (lon[0, 0], lat[0, 0]),
        (lon[0, -1], lat[0, -1]),
        (lon[-1, -1], lat[-1, -1]),
        (lon[-1, 0], lat[-1, 0]),
    ):
        assert any(np.allclose(corner, pt) for pt in ring), corner


def test_perimeter_stays_contiguous_across_the_antimeridian():
    field = _pacific_test()
    ring = A.perimeter_of(np.asarray(field["lon"]), np.asarray(field["lat"]))
    assert np.max(np.abs(np.diff(ring[:, 0]))) < 30.0, "no 360-degree jump"


def test_perimeter_of_a_rectilinear_grid_is_its_bbox():
    lon1d = np.linspace(0.0, 10.0, 5)
    lat1d = np.linspace(0.0, 5.0, 4)
    ring = A.perimeter_of(lon1d, lat1d)
    lo0, la0, lo1, la1 = A.bbox_of(
        xr.DataArray(
            np.zeros((4, 5)), dims=("lat", "lon"), coords={"lon": lon1d, "lat": lat1d}
        )
    )
    assert np.allclose(
        ring, [[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]
    )


def test_perimeter_thinning_still_keeps_every_corner():
    lon, lat = _rotated_grid()
    ring = A.perimeter_of(lon, lat, max_points=16)
    for corner in (
        (lon[0, 0], lat[0, 0]),
        (lon[0, -1], lat[0, -1]),
        (lon[-1, -1], lat[-1, -1]),
        (lon[-1, 0], lat[-1, 0]),
    ):
        assert any(np.allclose(corner, pt) for pt in ring), corner


def test_perimeter_of_returns_none_without_horizontal_coords():
    assert A.perimeter_of(np.array([]), np.array([])) is None
    assert A.perimeter_of(np.zeros((3, 3, 3)), np.zeros((3, 3, 3))) is None


# -- _outline_of: the stored ring re-grounded in the requested convention -----------


def _fake_outline_entry(monkeypatch, name, outline):
    from types import SimpleNamespace

    entry = SimpleNamespace(metadata={"domain_outline": outline})
    resolved = {name: entry}

    def fake_resolve(source):
        if source not in resolved:
            raise KeyError(source)
        return resolved[source]

    monkeypatch.setattr("ocean_metrics.catalog.resolve", fake_resolve, raising=True)


def test_outline_of_a_straddling_domain_stays_in_0_360(monkeypatch):
    from ocean_metrics import comparison

    ring = [
        [77.4 + t * (316.2 - 77.4), -10.0 + 20.0 * t] for t in np.linspace(0, 1, 12)
    ]
    _fake_outline_entry(monkeypatch, "pac", ring)

    auto = comparison._outline_of("pac")
    assert auto[:, 0].min() >= 0.0 and auto[:, 0].max() <= 360.0

    explicit = comparison._outline_of("pac", "0-360")
    assert np.allclose(auto, explicit)

    # -180/180 would split this ring at its own seam, so it falls back to 0-360
    # rather than fold it
    fallback = comparison._outline_of("pac", "-180-180")
    assert np.allclose(fallback, explicit)


def test_outline_of_a_non_straddling_domain_normalizes_both_ways(monkeypatch):
    from ocean_metrics import comparison

    ring = [[260.0 + 20.0 * t, 18.0 + 13.0 * t] for t in np.linspace(0, 1, 8)]
    _fake_outline_entry(monkeypatch, "gom", ring)

    pm180 = comparison._outline_of("gom", "-180-180")
    assert pm180[:, 0].min() >= -180.0 and pm180[:, 0].max() <= 180.0
    assert np.isclose(pm180[:, 0].min(), -100.0)
    assert np.isclose(pm180[:, 0].max(), -80.0)

    zero360 = comparison._outline_of("gom", "0-360")
    assert np.isclose(zero360[:, 0].min(), 260.0)
    assert np.isclose(zero360[:, 0].max(), 280.0)

    # auto picks -180/180 here, since that does not split it
    auto = comparison._outline_of("gom")
    assert np.allclose(auto, pm180)


def test_outline_of_is_none_without_a_declared_outline(monkeypatch):
    from ocean_metrics import comparison

    _fake_outline_entry(monkeypatch, "has_none", None)
    assert comparison._outline_of("has_none") is None
    assert comparison._outline_of("unresolvable") is None


# -- Comparison.plot()/ComparisonSet.plot() prefer the outline, fall back to the bbox


def _stub_comparison(monkeypatch, *, test_name="test_src", domain_outline=None):
    """Build a ``Comparison`` with ``.aligned`` set by hand, skipping align()/I/O.

    ``_implied_over`` (from ``Comparison.__init__``) resolves ``reference`` through
    the catalog too; leaving it unresolvable is fine -- ``over`` just stays ``None``,
    which is what a gridded pair wants anyway.
    """
    from types import SimpleNamespace

    from ocean_metrics.comparison import Comparison

    comp = Comparison(reference="unresolvable_ref", test=test_name, variable="nitrate")
    field = _pacific_test()
    comp._aligned = xr.Dataset(
        {"test": field, "reference": field, "difference": field * 0},
        attrs={"lon_convention": "0-360"},
    )

    entry_meta = {"geospatial_lon_min": 77.4, "geospatial_lat_min": -20.0}
    entry_meta.update({"geospatial_lon_max": 316.2, "geospatial_lat_max": 20.0})
    if domain_outline is not None:
        entry_meta["domain_outline"] = domain_outline
    entry = SimpleNamespace(metadata=entry_meta)

    def fake_resolve(source):
        if source == test_name:
            return entry
        raise KeyError(source)

    monkeypatch.setattr("ocean_metrics.catalog.resolve", fake_resolve, raising=True)
    return comp


def _capture_rendered_domain(monkeypatch):
    """Patch the registry's ``render`` to capture the spec's ``domain`` option.

    Renders nothing -- the plumbing under test is which value reaches the spec's
    options, not what a figure of it looks like.
    """
    captured = {}

    def fake_render(spec, **kwargs):
        captured["domain"] = spec.options.get("domain")
        return captured

    monkeypatch.setattr("ocean_metrics.plot.registry.render", fake_render, raising=True)
    return captured


def test_comparison_plot_prefers_the_stored_outline_over_the_bbox(monkeypatch):
    ring = [[80.0, -15.0], [310.0, -10.0], [305.0, 15.0], [85.0, 12.0]]
    comp = _stub_comparison(monkeypatch, domain_outline=ring)
    captured = _capture_rendered_domain(monkeypatch)

    comp.plot()

    domain = captured["domain"]
    assert domain is not None and not isinstance(domain, tuple)
    assert np.asarray(domain).shape[1] == 2


def test_comparison_plot_falls_back_to_the_bbox_without_an_outline(monkeypatch):
    comp = _stub_comparison(monkeypatch, domain_outline=None)
    captured = _capture_rendered_domain(monkeypatch)

    comp.plot()

    assert captured["domain"] == (77.4, -20.0, 316.2, 20.0)


def test_comparison_plot_domain_none_still_suppresses_it(monkeypatch):
    comp = _stub_comparison(monkeypatch, domain_outline=[[1.0, 1.0], [2, 1], [2, 2]])
    captured = _capture_rendered_domain(monkeypatch)

    comp.plot(domain=None)

    assert captured["domain"] is None


def test_comparison_plot_a_user_bbox_overrides_the_outline(monkeypatch):
    comp = _stub_comparison(monkeypatch, domain_outline=[[1.0, 1.0], [2, 1], [2, 2]])
    captured = _capture_rendered_domain(monkeypatch)

    comp.plot(domain=(0.0, 0.0, 5.0, 5.0))

    assert captured["domain"] == (0.0, 0.0, 5.0, 5.0)


def test_static_maps_centre_on_180_for_a_straddling_field():
    ccrs = pytest.importorskip("cartopy.crs")
    from ocean_metrics.plot.matplotlib_renderer import _map_projection

    aligned = A.align(_pacific_test(), _global_reference(), method="bilinear")
    proj = _map_projection(aligned)
    assert central_longitude(proj) == 180.0
    # a ±180 field keeps the default frame
    assert central_longitude(_map_projection(_global_reference())) == 0.0
    assert isinstance(proj, ccrs.PlateCarree)


def test_interactive_maps_centre_on_180_for_a_straddling_field():
    pytest.importorskip("cartopy.crs")
    from ocean_metrics.plot.holoviews_renderer import _output_projection

    aligned = A.align(_pacific_test(), _global_reference(), method="bilinear")
    proj = _output_projection(aligned["test"])
    assert proj is not None and central_longitude(proj) == 180.0
    # a ±180 field keeps hvplot's own default (None)
    assert _output_projection(_global_reference()) is None


def _straddling_stored_in_180():
    """Build a dateline-straddling field whose coords are stored in ±180, not 0-360.

    A pair aligned onto a ±180 reference grid keeps a straddling Pacific domain in ±180:
    the data sits at 80..180 and -180..-44, with the Atlantic (−44..80) empty, and
    ``lon.max()`` is only 180. This is what a real ``compare()`` hands the renderers
    when the reference is the frame — and the case the old ``lon.max() > 180`` test
    missed, since no coordinate exceeds 180 even though the domain plainly straddles.
    """
    lon = np.unique(
        np.concatenate([np.linspace(80.0, 180.0, 20), np.linspace(-180.0, -44.0, 15)])
    )
    return xr.DataArray(
        np.full((10, lon.size), 5.0),
        dims=("lat", "lon"),
        coords={"lat": np.linspace(-40.0, 40.0, 10), "lon": lon},
        attrs={"units": "mmol/m^3"},
    )


def test_both_renderers_centre_on_180_when_a_straddler_is_stored_in_180():
    """The real-data regression: straddling but stored in ±180, no regrid (no xesmf).

    ``lon.max() <= 180`` here, so the retired raw-value test read this as a plain ±180
    field and drew it torn across a centre-0 frame with a blank Atlantic down the
    middle. ``natural_convention`` measures the span instead and both renderers now
    centre it on 180.
    """
    pytest.importorskip("cartopy.crs")
    from ocean_metrics.plot.holoviews_renderer import _output_projection
    from ocean_metrics.plot.matplotlib_renderer import _map_projection

    field = _straddling_stored_in_180()
    assert float(field.lon.max()) <= 180.0  # the exact condition the old test needed
    assert A.natural_convention(field) == "0-360"

    assert central_longitude(_map_projection(field)) == 180.0
    proj = _output_projection(field)
    assert proj is not None and central_longitude(proj) == 180.0


# -- interactive movies: web tiles cannot show a straddling domain whole -------------


def _rectilinear_field(lon0: float, lon1: float, *, nx=24, ny=10):
    """Build a plain lat/lon field over ``[lon0, lon1]`` — a movie frame's grid."""
    return xr.DataArray(
        np.full((ny, nx), 5.0),
        dims=("lat", "lon"),
        coords={
            "lat": np.linspace(-15.0, 15.0, ny),
            "lon": np.linspace(lon0, lon1, nx),
        },
        attrs={"units": "mmol/m^3"},
    )


def _straddling_field():
    return _rectilinear_field(150.0, 250.0)  # crosses the dateline, 0-360 native


def _gom_like_field():
    return _rectilinear_field(-98.0, -80.0)  # a domain that fits ±180 whole


def test_tiles_for_downgrades_only_a_straddling_field():
    from ocean_metrics.plot.holoviews_renderer import _tiles_for

    with pytest.warns(UserWarning, match="Web Mercator"):
        assert _tiles_for(True, _straddling_field()) is None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _tiles_for(True, _gom_like_field()) is True
    assert not any("Web Mercator" in str(w.message) for w in caught)

    # already off never warns, straddling or not
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _tiles_for(False, _straddling_field()) is False
    assert not any("Web Mercator" in str(w.message) for w in caught)


def test_tiles_for_keeps_tiles_for_a_domain_nowhere_near_the_dateline():
    """A -160..-125 domain (e.g. a Pacific coast model) is a tied span, not a
    straddle -- it must keep its basemap, not get downgraded on float noise.
    """
    from ocean_metrics.plot.holoviews_renderer import _tiles_for

    field = _rectilinear_field(-160.0, -125.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _tiles_for(True, field) is True
    assert not any("Web Mercator" in str(w.message) for w in caught)


def test_offline_coastline_lands_in_the_180_centred_frame_for_a_straddling_domain():
    pytest.importorskip("cartopy.feature")
    from ocean_metrics.plot.holoviews_renderer import _extension, _offline_coastline

    _extension()
    path = _offline_coastline(_straddling_field())
    if path is None:  # pragma: no cover - depends on local Natural Earth cache
        pytest.skip("Natural Earth coastline data unavailable offline")
    xs = np.asarray(path.dimension_values(0))
    finite = xs[np.isfinite(xs)]
    assert finite.size, "the clipped coastline came back empty"
    # every point must land inside the 180-centred frame, not at the raw domain
    # longitudes (150..250) the mesh itself is projected away from
    assert np.all(np.abs(finite) <= 180.0 + 1e-6)
    assert not np.any(finite > 180.0)


def test_offline_coastline_is_unshifted_for_a_non_straddling_domain():
    pytest.importorskip("cartopy.feature")
    from ocean_metrics.plot.holoviews_renderer import _extension, _offline_coastline

    _extension()
    field = _gom_like_field()
    path = _offline_coastline(field)
    if path is None:  # pragma: no cover - depends on local Natural Earth cache
        pytest.skip("Natural Earth coastline data unavailable offline")
    xs = np.asarray(path.dimension_values(0))
    finite = xs[np.isfinite(xs)]
    assert finite.size
    # unchanged behaviour: plain geographic degrees, within the padded clip box
    lon0, lon1 = float(field.lon.min()), float(field.lon.max())
    pad = 0.5 * (lon1 - lon0)
    assert finite.min() >= lon0 - pad - 1e-6
    assert finite.max() <= lon1 + pad + 1e-6


def test_offline_coastline_has_no_seam_crossing_strokes_for_a_wide_straddling_domain():
    """No coastline stroke spans the seam of a PACMED-wide map.

    Such a domain pads its clip past Greenwich, where the 180-centred frame has its
    seam. A coast crossing it (Britain, Iberia, Ghana) used to come out as one stroke
    from edge to edge of the map -- the horizontal lines across the movie.
    """
    pytest.importorskip("cartopy.feature")
    from ocean_metrics.plot.holoviews_renderer import _extension, _offline_coastline

    _extension()
    field = _rectilinear_field(77.4, 316.2, nx=48, ny=40)
    field = field.assign_coords(lat=np.linspace(-54.3, 66.1, 40))
    path = _offline_coastline(field)
    if path is None:  # pragma: no cover - depends on local Natural Earth cache
        pytest.skip("Natural Earth coastline data unavailable offline")
    xs = np.asarray(path.dimension_values(0))
    assert np.all(np.abs(xs[np.isfinite(xs)]) <= 180.0 + 1e-6)
    steps = np.abs(np.diff(xs))
    finite_steps = steps[np.isfinite(steps)]
    assert not np.any(finite_steps > 180.0), "a coastline stroke spans the seam"


def test_coastline_clips_carry_every_piece_into_the_output_frame_without_overlap():
    from ocean_metrics.plot.holoviews_renderer import _coastline_clips

    # PACMED-wide domain, already capped at one turn of the globe: the whole world,
    # cut at Greenwich (the 180-centred frame's seam) rather than carried across it
    clips = _coastline_clips(16.8, 376.8, 180.0)
    landed = sorted((w + shift, e + shift) for w, e, shift in clips)
    assert all(-180.0 <= w < e <= 180.0 for w, e in landed)
    merged = [landed[0]]
    for w, e in landed[1:]:  # adjacent pieces abut; none overlap
        assert w == pytest.approx(merged[-1][1])
        merged[-1] = (merged[-1][0], e)
    assert merged == [pytest.approx((-180.0, 180.0))]

    # a span that does not reach the seam stays two contiguous pieces
    assert _coastline_clips(100.0, 300.0, 180.0) == [
        (100.0, 180.0, -180.0),
        (-180.0, -60.0, 180.0),
    ]
    # non-straddling domains are never shifted: ±180 as it is, 0-360-stored folded back
    assert _coastline_clips(-98.0, -80.0, 0.0) == [(-98.0, -80.0, 0.0)]
    assert _coastline_clips(255.0, 275.0, 0.0) == [(-105.0, -85.0, 0.0)]
    # a global ±180 span is one clip, not a double-drawn overlap
    assert _coastline_clips(-180.0, 180.0, 0.0) == [(-180.0, 180.0, 0.0)]


def test_interactive_still_projects_a_straddling_mesh_onto_the_180_frame():
    """A still (non-movie) map of a straddling field must project its mesh.

    Choosing a 180-centred frame is not enough on its own: with ``project=False``
    geoviews leaves the quadmesh at its raw 0-360 longitudes and only relabels the
    axes, so every cell past 180 wraps back to the far side and the basin opens out
    to the whole globe with a blank middle -- the very centre-0 layout the frame was
    picked to avoid. The rendered x-range is the tell: torn, it spans the full world
    (-180..180); projected, it hugs the field's own ~100 deg extent.
    """
    pytest.importorskip("geoviews")
    pytest.importorskip("hvplot")
    pytest.importorskip("cartopy")
    from ocean_metrics.plot.holoviews_renderer import _extension, _quadmesh

    hv = _extension()
    mesh = _quadmesh(
        _straddling_field(),  # 150..250, crosses the dateline
        title="t",
        cmap="viridis",
        clim=(0.0, 10.0),
        units="u",
        geo=True,
        rasterize=True,
        tiles=False,
        hover=False,
    )
    fig = hv.render(mesh)
    start, end = float(fig.x_range.start), float(fig.x_range.end)
    # torn (project=False) => the whole planet; projected => the ~100 deg domain plus pad
    assert end - start < 200.0, (
        f"mesh was not projected onto its frame: x_range=({start}, {end})"
    )
    # and it sits inside the 180-centred frame, not pinned to the global seam edges
    assert start > -180.0 + 1.0 and end < 180.0 - 1.0


def _facet_item(lon0: float, lon1: float, *, days=3):
    """One ``facet_movie`` item, shaped as ``Field.as_item()`` builds it."""
    import pandas as pd

    rng = np.random.default_rng(0)
    ny, nx = 10, 24
    field = xr.DataArray(
        rng.normal(5.0, 1.0, (days, ny, nx)).astype("float32"),
        dims=("time", "lat", "lon"),
        coords={
            "time": pd.date_range("2012-01-01", periods=days, freq="D"),
            "lat": np.linspace(-15.0, 15.0, ny),
            "lon": np.linspace(lon0, lon1, nx),
        },
        attrs={"units": "mmol/m^3"},
    )
    return {
        "field": field,
        "facet_dim": "time",
        "row_dim": None,
        "units": "mmol/m^3",
        "standard_name": "mole_concentration_of_nitrate_in_sea_water",
        "label": "pac_dt_ramp",
    }


def _first_movie_frame(movie):
    import holoviews as hv

    obj = getattr(movie, "object", movie)
    holomap = next(el for el in obj.traverse() if isinstance(el, hv.HoloMap))
    return holomap[next(iter(holomap.kdims[0].values))]


def test_a_straddling_facet_movie_drops_tiles_for_a_coastline():
    pytest.importorskip("geoviews")
    pytest.importorskip("cartopy.feature")
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    item = _facet_item(150.0, 250.0)
    with pytest.warns(UserWarning, match="Web Mercator"):
        movie = render(
            PlotSpec(family="facet_movie", items=[item], options={"domain": None}),
            renderer="holoviews",
        )
    kinds = [type(n).__name__ for n in _first_movie_frame(movie).traverse()]
    assert "WMTS" not in kinds, kinds
    assert "Path" in kinds, kinds


def test_a_non_straddling_facet_movie_keeps_tiles_without_a_warning():
    pytest.importorskip("geoviews")
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    item = _facet_item(-98.0, -80.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        movie = render(
            PlotSpec(family="facet_movie", items=[item], options={"domain": None}),
            renderer="holoviews",
        )
    assert not any("Web Mercator" in str(w.message) for w in caught)
    kinds = [type(n).__name__ for n in _first_movie_frame(movie).traverse()]
    assert "WMTS" in kinds, kinds


def _assert_coastline_shares_the_meshs_180_frame(obj):
    """Render ``obj`` with bokeh and check each figure's coastline sits over its mesh.

    The elements existing is not enough: the coastline is a plain ``hv.Path`` that no
    geoviews projection touches, so it lands wherever its own x says. Three ways to get
    that wrong, each caught by one line below -- Web Mercator metres (~1e7, a tiled
    figure's frame), the raw 0-360 or ±180 longitudes (a full or half a turn off the
    mesh, which the straddling field's 180-centred frame has moved to about -30..70),
    or no coastline in the view at all. ``apply_ranges=False`` on the path means the
    figure's ``x_range`` is the mesh's own, so "in the view" really does mean "over the
    mesh". Specs here carry no ``domain``, so the only ``MultiLine`` is the coastline.
    """
    import holoviews as hv
    from bokeh.models import MultiLine, Plot

    root = hv.render(obj, backend="bokeh")
    figures = list(root.select({"type": Plot}))  # a lone panel is itself the Plot
    assert figures, "nothing rendered"
    for fig in figures:
        lines = [
            r for r in fig.renderers if isinstance(getattr(r, "glyph", None), MultiLine)
        ]
        assert lines, "the figure drew no coastline"
        xs = np.concatenate(
            [
                np.asarray(x, dtype=float).ravel()
                for r in lines
                for x in r.data_source.data["xs"]
            ]
        )
        finite = xs[np.isfinite(xs)]
        assert finite.size, "the clipped coastline came back empty"
        assert np.all(np.abs(finite) <= 180.0 + 1e-6), "coastline is not in degrees"
        start, end = float(fig.x_range.start), float(fig.x_range.end)
        assert np.any((finite >= start) & (finite <= end)), (
            f"coastline x in ({finite.min()}, {finite.max()}) misses the mesh's "
            f"frame x_range=({start}, {end})"
        )


def test_a_straddling_field_facet_drops_tiles_for_a_coastline():
    """A still map gets the same seam protection a movie already has.

    Tiles are on by default here too (see :func:`_field_facet`), so the downgrade
    matters just as much for a single frame as for every frame of a movie.
    """
    pytest.importorskip("geoviews")
    pytest.importorskip("cartopy.feature")
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    item = _facet_item(150.0, 250.0)
    with pytest.warns(UserWarning, match="Web Mercator"):
        obj = render(
            PlotSpec(family="field_facet", items=[item], options={"domain": None}),
            renderer="holoviews",
        )
    kinds = [type(n).__name__ for n in obj.traverse()]
    assert "WMTS" not in kinds, kinds
    assert "Feature" not in kinds, kinds
    assert "Path" in kinds, kinds
    _assert_coastline_shares_the_meshs_180_frame(obj)


def test_a_straddling_skill_map_drops_tiles_for_a_coastline():
    """A skill map gets the same seam protection as the other still maps.

    Tiles are on by default for it too (see :func:`_skill_map`), so a metric map over
    a dateline-straddling model domain must fall back to the offline coastline rather
    than tear at the Web Mercator seam.
    """
    pytest.importorskip("geoviews")
    pytest.importorskip("cartopy.feature")
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    item = {
        "skill": xr.Dataset({"bias": _straddling_field()}),
        "metric_names": ("bias",),
    }
    with pytest.warns(UserWarning, match="Web Mercator"):
        obj = render(
            PlotSpec(family="skill_map", items=[item], options={}),
            renderer="holoviews",
        )
    kinds = [type(n).__name__ for n in obj.traverse()]
    assert "WMTS" not in kinds, kinds
    assert "Feature" not in kinds, kinds
    assert "Path" in kinds, kinds
    _assert_coastline_shares_the_meshs_180_frame(obj)


def test_a_non_straddling_field_facet_keeps_tiles_without_a_warning():
    pytest.importorskip("geoviews")
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    item = _facet_item(-98.0, -80.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj = render(
            PlotSpec(family="field_facet", items=[item], options={"domain": None}),
            renderer="holoviews",
        )
    assert not any("Web Mercator" in str(w.message) for w in caught)
    kinds = [type(n).__name__ for n in obj.traverse()]
    assert "WMTS" in kinds, kinds


# --- an arbitrary-path transect across the dateline -----------------------------------
#
# The transect grammar (ocean_metrics.transect) reuses this module's own machinery --
# natural_convention, harmonize_longitude, _wrap_lon, subset_to_bbox -- rather than
# reinventing it, so a waypoint path or a fixed-lon/lat line over pac_dt_ramp's
# stress-case domain (77E-316E) is exactly as antimeridian-safe as everything else
# this file pins.


def test_a_waypoint_path_across_the_dateline_stays_inside_the_domain():
    from ocean_metrics.transect import apply_transect

    field = _pacific_test()  # 0-360 native, 150-250 degrees east
    # 147E -> 175E -> -160 (== 200E): the whole leg crosses 180
    out = apply_transect(
        field.to_dataset(name="chl"),
        {"waypoints": [[147.0, 0.0], [175.0, 5.0], [-160.0, 10.0]]},
        subject="test",
    )
    lon = np.asarray(out["lon"])
    # every sampled point must land inside the field's own 150-250 domain, never
    # jumping to the antipodal side the way an unwrapped linear interpolation would
    assert lon.min() >= 150.0 - 1e-6
    assert lon.max() <= 250.0 + 1e-6
    assert np.all(np.diff(np.asarray(out["along"])) > 0)


def test_a_lat_line_over_a_straddling_domain_gets_bounds_from_the_harmonized_bbox():
    from ocean_metrics.transect import apply_transect

    field = _pacific_test()
    out = apply_transect(field.to_dataset(name="chl"), {"lat": 0.0}, subject="test")
    lon = np.asarray(out["lon"])
    # the line's default bounds come from bbox_of() on the *harmonized* (0-360)
    # field -- 150..250 -- not a raw ±180 read, which would report a near-global
    # span (the whole point of harmonizing before bbox_of runs)
    assert lon.min() >= 150.0 - 1.0  # a little slack for grid-cell snapping
    assert lon.max() <= 250.0 + 1.0


def test_a_lat_line_wider_than_180_degrees_runs_east_not_the_short_way_round():
    """The PACMED equator, 95E to 80W: 185 degrees east, not 175 degrees west."""
    from ocean_metrics.transect import apply_transect

    ny, nx = 12, 120
    lon = np.linspace(77.0, 316.0, nx)[None, :] * np.ones((ny, 1))
    lat = np.linspace(-10.0, 10.0, ny)[:, None] * np.ones((1, nx))
    field = xr.DataArray(
        np.ones((ny, nx)),
        dims=("eta", "xi"),
        coords={"lon": (("eta", "xi"), lon), "lat": (("eta", "xi"), lat)},
    )
    out = apply_transect(
        field.to_dataset(name="v"),
        {"lat": 0.0, "lon": {"min": 95.0, "max": 279.9}},
        subject="test",
    )
    sampled = np.asarray(out["lon"]) % 360.0
    assert sampled.min() >= 95.0 - 2.5 and sampled.max() <= 279.9 + 2.5
    # it covers the whole Pacific, not 0-95E and 280-360E
    assert np.any(np.abs(sampled - 180.0) < 2.5)
    assert np.all(np.diff(np.asarray(out["along"])) > 0)


def test_a_fixed_lon_line_trims_to_a_rotated_domain_with_one_warning():
    from ocean_metrics.transect import apply_transect

    lon, lat = _rotated_grid(ny=20, nx=30, lon0=150.0, lat0=10.0, degrees=30.0)
    field = xr.DataArray(
        np.ones(lon.shape),
        dims=("eta", "xi"),
        coords={"lon": (("eta", "xi"), lon), "lat": (("eta", "xi"), lat)},
    )
    # a lon near the middle of the rotated domain's span, with a lat_bounds range
    # generous enough to spill off the true (rotated, non-rectangular) edge
    target_lon = float(np.median(lon))
    with pytest.warns(UserWarning, match="dropped"):
        out = apply_transect(
            field.to_dataset(name="v"),
            {
                "lon": target_lon,
                "lat": {"min": float(lat.min()) - 5, "max": float(lat.max()) + 5},
            },
            subject="test",
        )
    assert np.all(np.isfinite(np.asarray(out["lat"])))
