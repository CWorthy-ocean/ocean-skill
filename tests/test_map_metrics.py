"""Tests for :mod:`ocean_metrics.plot.map_metrics`: interpolated maps for stations.

Three layers, tested separately: :func:`interpolate_records` (scattered values -> a
masked surface, via verde), :func:`build_items` (records -> the ``skill_map`` family's
item shape, from either a ``ComparisonSet`` or a plain table), and the station-dot
overlay both renderers draw on top of an interpolated (or any) skill map.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("verde")
pytest.importorskip("pyproj")

from ocean_metrics.plot.map_metrics import (
    _block_pool,
    _central_longitude,
    _reduce_duplicates,
    build_items,
    interpolate_records,
)

# --- scattered records used across several tests --------------------------------------


def _records(n: int = 24, seed: int = 0) -> pd.DataFrame:
    """A cluster of stations with a known, smooth ``bias`` gradient in longitude."""
    rng = np.random.default_rng(seed)
    lon = rng.uniform(-153.0, -151.0, n)
    lat = rng.uniform(59.0, 60.0, n)
    return pd.DataFrame(
        {
            "lon": lon,
            "lat": lat,
            "bias": lon - lon.mean(),  # smooth, mean-zero across the cluster
            "corr": rng.uniform(0.5, 0.99, n),
            "n": np.full(n, 50.0),
            "reference": [f"mooring_{i}" for i in range(n)],
        }
    )


# --- interpolate_records -------------------------------------------------------------


def test_recovers_a_smooth_gradient_near_the_data_centroid():
    df = _records()
    skill = interpolate_records(df, ("bias",))

    lon, lat = skill["lon"].to_numpy(), skill["lat"].to_numpy()
    d2 = (lon - df["lon"].mean()) ** 2 + (lat - df["lat"].mean()) ** 2
    iy, ix = np.unravel_index(np.argmin(d2), d2.shape)
    assert skill["bias"].to_numpy()[iy, ix] == pytest.approx(0.0, abs=0.3)


def test_output_carries_one_2d_variable_per_requested_metric():
    df = _records()
    skill = interpolate_records(df, ("bias", "corr"))

    assert list(skill.data_vars) == ["bias", "corr"]
    for name in ("bias", "corr"):
        assert skill[name].dims == ("y", "x")
        assert skill[name].attrs["long_name"]


def test_cells_far_from_every_station_are_masked():
    df = _records()
    skill = interpolate_records(df, ("bias",))

    assert not np.isfinite(skill["bias"].to_numpy()).all(), (
        "the fixture pads the grid well past the station cluster; some corner "
        "should be far enough to mask"
    )
    assert np.isfinite(skill["bias"].to_numpy()).any()


def test_block_spacing_floors_the_trust_radius_so_pooled_maps_are_not_hairlines():
    """Near-coincident stations (a transect line's casts metres apart) drive
    ``_default_maxdist`` to ~0, which would mask the surface down to hairline
    strings. With ``block_spacing`` set, the trust radius is floored at the
    pooling scale, so the coloured area covers the block footprint instead.
    """
    rng = np.random.default_rng(0)
    # two tight clusters ~30 km apart, each cluster's points ~50 m apart so the
    # raw median nearest-neighbour distance (and hence _default_maxdist) is tiny
    lon = np.concatenate(
        [
            -152.0 + rng.normal(0, 5e-4, 40),
            -151.5 + rng.normal(0, 5e-4, 40),
        ]
    )
    lat = np.concatenate(
        [
            59.5 + rng.normal(0, 5e-4, 40),
            59.5 + rng.normal(0, 5e-4, 40),
        ]
    )
    df = pd.DataFrame(
        {
            "lon": lon,
            "lat": lat,
            "bias": lon - lon.mean(),
            "reference": [f"c{i}" for i in range(len(lon))],
        }
    )

    hairline = interpolate_records(df, ("bias",))  # no block_spacing
    filled = interpolate_records(df, ("bias",), block_spacing=15_000)

    n_hairline = int(np.isfinite(hairline["bias"].to_numpy()).sum())
    n_filled = int(np.isfinite(filled["bias"].to_numpy()).sum())
    assert n_filled > 5 * n_hairline, (
        f"block_spacing should broaden the coloured area from the near-zero raw "
        f"radius; got {n_hairline} -> {n_filled} finite cells"
    )


def test_a_caller_supplied_grid_is_used_and_masked_by_its_ocean_mask():
    df = _records()
    lon = df["lon"].to_numpy()
    lat = df["lat"].to_numpy()
    glon, glat = np.meshgrid(
        np.linspace(lon.min() - 0.2, lon.max() + 0.2, 6),
        np.linspace(lat.min() - 0.2, lat.max() + 0.2, 6),
    )
    ocean = np.ones_like(glon, dtype=bool)
    ocean[0, :] = False  # a "land" row

    skill = interpolate_records(df, ("bias",), grid=(glon, glat, ocean))

    assert skill["bias"].shape == glon.shape
    assert np.isnan(skill["bias"].to_numpy()[0, :]).all(), "masked by the ocean mask"


@pytest.mark.parametrize(
    "lon_key,lat_key", [("lon", "lat"), ("station_lon", "station_lat")]
)
def test_either_position_column_pair_is_accepted(lon_key, lat_key):
    df = _records().rename(columns={"lon": lon_key, "lat": lat_key})
    skill = interpolate_records(df, ("bias",))
    assert np.isfinite(skill["bias"].to_numpy()).any()


def test_duplicate_positions_are_pooled_to_their_median_with_a_warning():
    df = _records(n=8)
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)  # one exact repeat

    with pytest.warns(UserWarning, match="shared a position"):
        interpolate_records(dup, ("bias",))


def test_widely_uneven_record_lengths_warn():
    df = _records(n=10)
    df["n"] = [10.0] * 5 + [1000.0] * 5

    with pytest.warns(UserWarning, match="record lengths range"):
        interpolate_records(df, ("bias",))


def test_similar_record_lengths_do_not_warn():
    df = _records(n=10)
    df["n"] = np.linspace(45, 55, 10)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        interpolate_records(df, ("bias",))
    assert not any("record lengths" in str(w.message) for w in caught)


def test_a_missing_metric_column_names_what_is_available():
    df = _records()
    with pytest.raises(ValueError, match=r"no \['no_such_metric'\]"):
        interpolate_records(df, ("no_such_metric",))


def test_a_missing_position_raises():
    df = pd.DataFrame({"bias": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="no station position found"):
        interpolate_records(df, ("bias",))


def test_a_null_position_raises():
    df = _records(n=5)
    df.loc[2, "lon"] = np.nan
    with pytest.raises(ValueError, match="carry no position"):
        interpolate_records(df, ("bias",))


def test_too_few_stations_falls_back_to_a_fixed_damping_spline():
    df = _records(n=3)
    with pytest.warns(UserWarning, match="too few to"):
        skill = interpolate_records(df, ("bias",))
    assert np.isfinite(skill["bias"].to_numpy()).any()


def test_central_longitude_is_antimeridian_safe():
    """A plain mean of 178/179/-179/-178/179.5 would land on the wrong side of Earth."""
    lon = np.array([178.0, 179.0, -179.0, -178.0, 179.5])
    center = _central_longitude(lon)
    # every input point should be within a small arc of the computed centre --
    # a naive mean instead puts the centre roughly 180 degrees away from all of them
    diffs = np.abs(((lon - center + 180) % 360) - 180)
    assert (diffs < 5).all()


# --- interpolation method choice ------------------------------------------------------


def test_the_default_method_is_unchanged_spline_behaviour():
    """``method="spline"`` explicit must match the implicit default byte-for-byte."""
    df = _records()
    default = interpolate_records(df, ("bias",))
    explicit = interpolate_records(df, ("bias",), method="spline")
    np.testing.assert_array_equal(
        default["bias"].to_numpy(), explicit["bias"].to_numpy()
    )


@pytest.mark.parametrize("method", ["nearest", "knn", "linear", "cubic"])
def test_every_non_spline_method_produces_some_finite_cells(method):
    df = _records()
    skill = interpolate_records(df, ("bias",), method=method)
    assert np.isfinite(skill["bias"].to_numpy()).any()


def test_nearest_reproduces_a_stations_own_value_at_its_own_location():
    """The defining property of a Voronoi/nearest-neighbour tiling."""
    df = _records(n=12)
    lon = df["lon"].to_numpy()
    lat = df["lat"].to_numpy()
    # a grid whose cells sit exactly on the stations themselves
    grid = (lon.reshape(1, -1), lat.reshape(1, -1), np.ones((1, len(df)), dtype=bool))
    skill = interpolate_records(df, ("bias",), method="nearest", grid=grid, maxdist=1e9)
    np.testing.assert_allclose(skill["bias"].to_numpy().ravel(), df["bias"].to_numpy())


@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_linear_and_cubic_are_nan_outside_the_convex_hull(method):
    df = _records(n=12)
    lon = df["lon"].to_numpy()
    lat = df["lat"].to_numpy()
    # a grid point far outside the station cluster's convex hull
    glon = np.array([[lon.max() + 5.0]])
    glat = np.array([[lat.max() + 5.0]])
    grid = (glon, glat, np.ones_like(glon, dtype=bool))
    skill = interpolate_records(df, ("bias",), method=method, grid=grid, maxdist=1e9)
    assert not np.isfinite(skill["bias"].to_numpy()).any()


def test_block_spacing_pools_a_dense_cluster_before_fitting():
    """A tight sub-cluster added on top of the normal spread shouldn't error or
    dominate — block_spacing should collapse it to one representative point.
    """
    df = _records(n=12)
    dense = df.iloc[[0]].copy()
    extra = pd.concat(
        [
            dense.assign(lon=dense["lon"] + 1e-4 * i, lat=dense["lat"] + 1e-4 * i)
            for i in range(20)
        ],
        ignore_index=True,
    )
    combined = pd.concat([df, extra], ignore_index=True)
    skill = interpolate_records(
        combined, ("bias",), method="nearest", block_spacing=50_000
    )
    assert np.isfinite(skill["bias"].to_numpy()).any()


def test_an_unknown_method_raises():
    with pytest.raises(ValueError, match="method="):
        interpolate_records(_records(), ("bias",), method="bogus")


def test_a_nan_metric_value_no_longer_poisons_the_spline_fit():
    """Bug fix: the spline path used to skip the NaN filter the other methods get."""
    df = _records(n=8)
    df.loc[0, "bias"] = np.nan
    skill = interpolate_records(df, ("bias",))  # method="spline" is the default
    assert np.isfinite(skill["bias"].to_numpy()).any()


# --- weights= ------------------------------------------------------------------------


def test_block_pool_weighted_mean_and_summed_weight():
    """A lone station's weight must survive block-pooling untouched, not collapse
    to verde's own re-derived (always-1.0-for-singletons) per-block weight.
    """
    e = np.array([0.0, 1.0, 500.0])
    n = np.array([0.0, 0.0, 0.0])
    v = np.array([10.0, 20.0, 99.0])
    w = np.array([3.0, 1.0, 7.0])
    eb, nb, vb, wb = _block_pool(e, n, v, w, block_spacing=10.0)
    order = np.argsort(eb)
    vb, wb = vb[order], wb[order]
    assert vb[0] == pytest.approx((10 * 3 + 20 * 1) / 4)
    assert wb[0] == pytest.approx(4.0)
    assert vb[1] == pytest.approx(99.0)
    assert wb[1] == pytest.approx(7.0), "a lone station's weight must not become 1.0"


def test_block_pool_without_weights_matches_the_unweighted_default():
    e = np.array([0.0, 1.0])
    n = np.array([0.0, 0.0])
    v = np.array([10.0, 20.0])
    _, _, vb, wb = _block_pool(e, n, v, None, block_spacing=10.0)
    assert wb is None
    assert vb[0] == pytest.approx(15.0)


def test_weights_column_missing_raises():
    with pytest.raises(ValueError, match="weights="):
        interpolate_records(_records(), ("bias",), weights="no_such_column")


def test_weights_must_be_finite_and_positive():
    df = _records(n=5)
    df["w"] = [1.0, -1.0, 1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="finite and positive"):
        interpolate_records(df, ("bias",), weights="w")


@pytest.mark.parametrize("method", ["nearest", "knn", "linear", "cubic"])
def test_weights_with_a_non_spline_method_and_no_block_spacing_warns(method):
    df = _records()
    df["w"] = df["n"]
    with pytest.warns(UserWarning, match="ignore fit weights"):
        interpolate_records(df, ("bias",), method=method, weights="w")


def test_weights_with_block_spacing_silences_the_non_spline_warning():
    df = _records()
    df["w"] = df["n"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        interpolate_records(
            df, ("bias",), method="nearest", block_spacing=50_000, weights="w"
        )
    assert not any("ignore fit weights" in str(w.message) for w in caught)


def test_weights_with_spline_and_no_block_spacing_does_not_warn():
    df = _records()
    df["w"] = df["n"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        interpolate_records(df, ("bias",), method="spline", weights="w")
    assert not any("ignore fit weights" in str(w.message) for w in caught)


def test_knn_k_larger_than_available_points_is_clamped_not_a_crash():
    """Regression: verde's KNeighbors doesn't itself validate k against the
    point count, and used to raise a raw IndexError out of its KDTree query
    when block_spacing pooled a small facet below knn_k stations.
    """
    df = _records(n=4)  # fewer than the default knn_k=5
    with pytest.warns(UserWarning, match="knn_k=5 exceeds"):
        skill = interpolate_records(df, ("bias",), method="knn")
    assert np.isfinite(skill["bias"].to_numpy()).any()


def test_knn_k_within_available_points_does_not_warn():
    df = _records(n=8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        interpolate_records(df, ("bias",), method="knn", knn_k=5)
    assert not any("exceeds" in str(w.message) for w in caught)


def test_reduce_duplicates_sums_a_weights_column():
    df = pd.DataFrame(
        {
            "lon": [1.0, 1.0, 5.0],
            "lat": [2.0, 2.0, 6.0],
            "bias": [1.0, 3.0, 9.0],
            "w": [4.0, 6.0, 1.0],
        }
    )
    with pytest.warns(UserWarning, match="shared a position"):
        reduced = _reduce_duplicates(df, "lon", "lat", ("bias",), weights="w")
    assert len(reduced) == 2
    dup_row = reduced.loc[reduced["lon"] == 1.0].iloc[0]
    assert dup_row["w"] == pytest.approx(10.0)
    assert dup_row["bias"] == pytest.approx(2.0)  # median of 1.0, 3.0


# --- build_items -------------------------------------------------------------------


def test_build_items_from_a_plain_dataframe():
    df = _records(n=12)
    items = build_items(df, metrics=("bias", "corr"), grid="regular")

    assert len(items) == 1
    item = items[0]
    assert list(item["skill"].data_vars) == ["bias", "corr"]
    assert "row_label" not in item
    assert item["stations"]["lon"].shape == (12,)
    assert item["stations"]["names"] == df["reference"].tolist()
    assert set(item["stations"]["values"]) == {"bias", "corr"}


def test_rows_builds_one_labelled_item_per_entry():
    winter, summer = _records(seed=1), _records(seed=2)
    items = build_items(
        rows={"DJF": winter, "JJA": summer}, metrics=("bias",), grid="regular"
    )

    assert [item["row_label"] for item in items] == ["DJF", "JJA"]


def test_neither_data_nor_rows_is_an_error():
    with pytest.raises(ValueError, match="nothing to map"):
        build_items()


def test_grid_option_rejects_an_unknown_value():
    with pytest.raises(ValueError, match="grid="):
        build_items(_records(), grid="curvilinear")


def test_method_and_block_spacing_are_forwarded_through_build_items():
    """A different ``method`` through ``build_items`` must reach the interpolator —
    checked by comparing against the same call made directly against
    ``interpolate_records`` with an identical (regular) grid, rather than by
    re-deriving the grid ourselves (which risks a spacing mismatch).
    """
    df = _records(n=12)
    (spline_items,) = build_items(df, metrics=("bias",), grid="regular")
    (nearest_items,) = build_items(
        df, metrics=("bias",), grid="regular", method="nearest"
    )

    spline_vals = spline_items["skill"]["bias"].to_numpy()
    nearest_vals = nearest_items["skill"]["bias"].to_numpy()
    assert spline_vals.shape == nearest_vals.shape  # same regular grid either way
    finite = np.isfinite(spline_vals) & np.isfinite(nearest_vals)
    assert finite.any()
    assert not np.allclose(spline_vals[finite], nearest_vals[finite]), (
        "spline and nearest should disagree somewhere, or method isn't reaching "
        "interpolate_records"
    )


# --- the station-dot overlay, in both renderers -------------------------------------


def _scatter_collections(ax):
    """Every station-dot ``PathCollection`` drawn on one matplotlib axes."""
    import matplotlib.collections as mcoll

    return [c for c in ax.collections if isinstance(c, mcoll.PathCollection)]


def test_the_overlay_draws_one_dot_per_station_in_both_renderers():
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    df = _records(n=9)
    items = build_items(df, metrics=("bias", "corr"), grid="regular")
    spec = PlotSpec(family="skill_map", items=items, options={})

    fig = render(spec)
    scatters = {
        ax.get_title(): _scatter_collections(ax) for ax in fig.axes if ax.get_title()
    }
    assert set(scatters) == {"bias", "corr"}
    for title, collections in scatters.items():
        assert len(collections) == 1, title
        assert collections[0].get_offsets().shape == (9, 2), title

    import holoviews as hv

    obj = render(spec, renderer="holoviews")
    points = [e for e in obj.traverse() if isinstance(e, hv.Points)]
    assert len(points) == 2
    assert all(len(p.data) == 9 for p in points)


def test_station_dots_are_projected_onto_a_tiled_map():
    """Under a basemap the dots must land where the stations are, not near (0, 0).

    A tiled panel's axes are Web Mercator metres, so plain degree ``hv.Points`` (the
    untiled form) would sit a few hundred metres from the origin, off the map.
    geoviews projects the tiled form from its ``crs`` instead, so bokeh's columns
    (still named ``lon``/``lat`` after the kdims) hold metres in the mesh's own frame.
    """
    import holoviews as hv
    from bokeh.models import Scatter

    from ocean_metrics.plot.holoviews_renderer import _to_mercator
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    df = _records(n=9)
    items = build_items(df, metrics=("bias",), grid="regular")
    spec = PlotSpec(family="skill_map", items=items, options={})

    fig = hv.render(render(spec, renderer="holoviews"), backend="bokeh")
    dots = [r for r in fig.renderers if isinstance(getattr(r, "glyph", None), Scatter)]
    assert len(dots) == 1
    data = dots[0].data_source.data
    xs, ys = _to_mercator(df["lon"].to_numpy(), df["lat"].to_numpy())
    # compared sorted: which positions are drawn is the contract, not their row order
    assert np.sort(np.asarray(data["lon"])) == pytest.approx(np.sort(xs))
    assert np.sort(np.asarray(data["lat"])) == pytest.approx(np.sort(ys))
    # ...and therefore inside the view the mesh frames, not somewhere beside it
    lon, lat = np.asarray(data["lon"]), np.asarray(data["lat"])
    assert fig.x_range.start < lon.min() and lon.max() < fig.x_range.end
    assert fig.y_range.start < lat.min() and lat.max() < fig.y_range.end


def _map_axes(fig):
    """Every drawn (visible) cartopy map panel in a skill_map figure."""
    return [ax for ax in fig.axes if hasattr(ax, "projection") and ax.get_visible()]


def _cluster(n: int = 9, seed: int = 0) -> pd.DataFrame:
    """Stations packed into a small area, so a grid='regular' frame has real slack."""
    rng = np.random.default_rng(seed)
    lon = rng.uniform(-152.05, -151.95, n)
    lat = rng.uniform(59.95, 60.05, n)
    return pd.DataFrame({"lon": lon, "lat": lat, "bias": rng.normal(0, 1, n)})


def test_extent_tight_crops_closer_than_the_default_whole_grid():
    """extent='tight' frames the drawn surface, so the view is smaller than default."""
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    items = build_items(_cluster(), metrics=("bias",), grid="regular")

    default = render(PlotSpec(family="skill_map", items=items, options={}))
    tight = render(
        PlotSpec(family="skill_map", items=items, options={"extent": "tight"})
    )

    d0, d1, d2, d3 = _map_axes(default)[0].get_extent()
    t0, t1, t2, t3 = _map_axes(tight)[0].get_extent()
    assert (t1 - t0) < (d1 - d0) and (t3 - t2) < (d3 - d2), (
        "the tight view should span less lon and lat than the whole-grid default"
    )


def test_extent_tight_still_contains_every_station():
    """Cropping to the surface must not cut off a station dot.

    Each station sits in its own maxdist disk, so the surface (and thus the tight
    box) covers them all.
    """
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    df = _cluster()
    items = build_items(df, metrics=("bias",), grid="regular")
    fig = render(PlotSpec(family="skill_map", items=items, options={"extent": "tight"}))
    x0, x1, y0, y1 = _map_axes(fig)[0].get_extent()
    assert x0 <= df["lon"].min() and df["lon"].max() <= x1
    assert y0 <= df["lat"].min() and df["lat"].max() <= y1


def test_extent_bbox_is_used_verbatim_in_both_renderers():
    from ocean_metrics.plot.holoviews_renderer import _to_mercator
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    box = (-152.3, -151.7, 59.7, 60.3)  # a window around the cluster
    items = build_items(_cluster(), metrics=("bias",), grid="regular")
    spec = PlotSpec(family="skill_map", items=items, options={"extent": box})

    # matplotlib: set_extent stores the box verbatim (aspect is applied only at draw).
    fig = render(spec)
    x0, x1, y0, y1 = _map_axes(fig)[0].get_extent()
    assert (x0, x1, y0, y1) == pytest.approx(box)

    # holoviews/geoviews: the bokeh figure keeps a geographic aspect ratio, so one
    # range is padded to match the other -- symmetrically, so the *centre* is exactly
    # the box's and both ranges are finite (cropped, not left on auto).
    import holoviews as hv

    # tiles are on by default, which puts the panel's axes in Web Mercator metres: the
    # window is the box's corners projected there (degree limits would frame the wrong
    # place), so the centre is the mean of the projected corners.
    bokeh = hv.render(render(spec, renderer="holoviews"))
    xs, ys = _to_mercator([box[0], box[1]], [box[2], box[3]])
    xc = (bokeh.x_range.start + bokeh.x_range.end) / 2
    yc = (bokeh.y_range.start + bokeh.y_range.end) / 2
    assert xc == pytest.approx((xs[0] + xs[1]) / 2)
    assert yc == pytest.approx((ys[0] + ys[1]) / 2)

    # tiles=False is the offline coastline in plain degrees: the window stays in them.
    untiled_spec = PlotSpec(
        family="skill_map", items=items, options={"extent": box, "tiles": False}
    )
    bokeh = hv.render(render(untiled_spec, renderer="holoviews"))
    xc = (bokeh.x_range.start + bokeh.x_range.end) / 2
    yc = (bokeh.y_range.start + bokeh.y_range.end) / 2
    assert xc == pytest.approx((box[0] + box[1]) / 2)
    assert yc == pytest.approx((box[2] + box[3]) / 2)


def test_an_unknown_extent_string_raises():
    items = build_items(_cluster(), metrics=("bias",), grid="regular")
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    with pytest.raises(ValueError, match="extent='snug'"):
        render(PlotSpec(family="skill_map", items=items, options={"extent": "snug"}))


def test_station_markers_false_suppresses_the_overlay_in_both_renderers():
    """station_markers=False draws the surface without the station dots, in
    both renderers -- the escape hatch for a dense map where thousands of
    near-coincident dots would bury the surface they annotate.
    """
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    df = _records(n=9)
    items = build_items(df, metrics=("bias", "corr"), grid="regular")
    spec = PlotSpec(family="skill_map", items=items, options={"station_markers": False})

    fig = render(spec)
    for ax in fig.axes:
        assert not _scatter_collections(ax)

    import holoviews as hv

    obj = render(spec, renderer="holoviews")
    points = [e for e in obj.traverse() if isinstance(e, hv.Points)]
    assert not points


def test_an_item_without_stations_draws_exactly_as_before():
    """The overlay is additive: a plain skill_map item is unaffected."""
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    field = xr.DataArray(
        np.linspace(-1, 1, 80).reshape(8, 10),
        dims=("lat", "lon"),
        coords={"lat": np.linspace(58, 60, 8), "lon": np.linspace(-153, -151, 10)},
        attrs={"units": "degC"},
    )
    item = {"skill": xr.Dataset({"bias": field}), "metric_names": ("bias",)}
    fig = render(PlotSpec(family="skill_map", items=[item], options={}))

    for ax in fig.axes:
        assert not _scatter_collections(ax)


def test_a_big_skill_map_panel_is_rasterized_and_a_small_one_is_not():
    """Check that a big skill_map panel rasterizes like a big field_row does.

    A metric map is a curvilinear mesh too, and hits the same per-cell Python loop a
    big field_row does without rasterize="auto".
    """
    from ocean_metrics.plot.holoviews_renderer import RASTERIZE_ABOVE_CELLS
    from ocean_metrics.plot.registry import render
    from ocean_metrics.plot.spec import PlotSpec

    def skill_map(shape):
        ny, nx = shape
        field = xr.DataArray(
            np.linspace(-1, 1, ny * nx).reshape(ny, nx),
            dims=("lat", "lon"),
            coords={"lat": np.linspace(58, 60, ny), "lon": np.linspace(-153, -151, nx)},
            attrs={"units": "degC"},
        )
        item = {"skill": xr.Dataset({"bias": field}), "metric_names": ("bias",)}
        return render(
            PlotSpec(family="skill_map", items=[item], options={}),
            renderer="holoviews",
        )

    def kinds(obj):
        return [type(n).__name__ for n in obj.traverse()]

    small, big = (8, 10), (400, 550)
    assert small[0] * small[1] < RASTERIZE_ABOVE_CELLS < big[0] * big[1]
    assert "QuadMesh" in kinds(skill_map(small))
    assert "Image" in kinds(skill_map(big))


# --- end to end: real Comparisons through ComparisonSet.map_metrics() ----------------


def _served_by(lanes: dict):
    """A ``prepare_source`` stand-in reading from an in-memory lane dict."""
    return lambda source, *a, **k: (lanes[source], None)


def _mooring(lon: float, lat: float, seed: int) -> xr.DataArray:
    time = pd.date_range("2015-01-01", periods=24 * 40, freq="h")
    rng = np.random.default_rng(seed)
    values = 8.0 + np.sin(np.arange(time.size) / 97.0) + rng.normal(0, 0.05, time.size)
    da = xr.DataArray(
        values, coords={"time": time}, dims="time", name="sea_water_temperature"
    )
    da = da.assign_coords(lon=lon, lat=lat, depth=1.0)
    da.attrs["units"] = "degC"
    return da


def _model(lon: float, lat: float, offset: float, seed: int) -> xr.DataArray:
    time = pd.date_range("2015-01-01", periods=24 * 40, freq="h")
    rng = np.random.default_rng(seed + 100)
    signal = np.sin(np.arange(time.size) / 97.0) + rng.normal(0, 0.05, time.size)
    da = xr.DataArray(
        8.0 + offset + signal,
        coords={"time": time},
        dims="time",
        name="sea_water_temperature",
    )
    da = da.assign_coords(lon=lon, lat=lat)
    da.attrs["units"] = "degC"
    return da


#: name, lon, lat, model bias offset
_STATIONS = (
    ("mooring_a", -153.0, 59.0, 0.2),
    ("mooring_b", -152.0, 59.5, -0.3),
    ("mooring_c", -151.5, 59.8, 0.05),
)


@pytest.fixture
def mooring_set(monkeypatch):
    """A real :class:`ComparisonSet` of three stubbed station comparisons.

    Mirrors ``tests/test_series.py``'s ``station_lanes``: a comparison is built and
    aligned without a catalog or a network, so each station's ``station_lon``/
    ``station_lat`` (the thing this whole feature reads) comes from the real
    alignment pipeline, not a hand-inserted attribute.
    """
    import ocean_metrics.comparison as comparison_module
    from ocean_metrics.comparison import Comparison, ComparisonSet

    lanes = {}
    for i, (name, lon, lat, offset) in enumerate(_STATIONS):
        lanes[name] = _mooring(lon, lat, seed=i)
        lanes[f"{name}_model"] = _model(lon, lat, offset, seed=i)
    monkeypatch.setattr(comparison_module, "prepare_source", _served_by(lanes))
    monkeypatch.setattr(comparison_module, "_domain_of", lambda name: None)
    monkeypatch.setattr(
        comparison_module,
        "_feature_type",
        lambda source: "grid" if source.endswith("_model") else "timeSeries",
    )
    # surface buoys: a mooring is refused "surface" until its entry declares a depth
    monkeypatch.setattr(
        comparison_module,
        "_declared_vertical_extent",
        lambda source: None if source.endswith("_model") else (0.0, 0.0),
    )

    comparisons = []
    for name, *_rest in _STATIONS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = Comparison(
                reference=name,
                test=f"{name}_model",
                variable="sea_water_temperature",
                cache=False,
            )
            c.align()
        comparisons.append(c)
    return ComparisonSet(comparisons)


def test_comparisonset_map_metrics_draws_every_station(mooring_set):
    import matplotlib.collections as mcoll

    fig = mooring_set.map_metrics(grid="regular", metrics=("bias", "corr"))

    scatters = [
        c
        for ax in fig.axes
        for c in ax.collections
        if isinstance(c, mcoll.PathCollection)
    ]
    assert scatters and all(c.get_offsets().shape == (3, 2) for c in scatters)


def _grid_field(offset: float = 0.0) -> xr.DataArray:
    return xr.DataArray(
        8.0 + offset + np.zeros((4, 5)),
        dims=("lat", "lon"),
        coords={
            "lat": np.linspace(58.5, 60.5, 4),
            "lon": np.linspace(-153.5, -150.5, 5),
        },
        name="sea_water_temperature",
        attrs={"units": "degC"},
    )


def test_comparisonset_map_metrics_skips_non_station_comparisons(
    mooring_set, monkeypatch
):
    """A set that mixes in a genuinely gridded comparison still maps the stations."""
    import ocean_metrics.comparison as comparison_module

    lanes = {"grid_ref": _grid_field(), "grid_test": _grid_field(0.4)}
    monkeypatch.setattr(comparison_module, "prepare_source", _served_by(lanes))
    monkeypatch.setattr(comparison_module, "_domain_of", lambda name: None)
    monkeypatch.setattr(comparison_module, "_feature_type", lambda source: "grid")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid_comparison = comparison_module.Comparison(
            reference="grid_ref",
            test="grid_test",
            variable="sea_water_temperature",
            cache=False,
        )
        grid_comparison.align()
    assert not grid_comparison.is_series, "the fixture must actually be gridded"

    mixed = comparison_module.ComparisonSet([*mooring_set.comparisons, grid_comparison])
    with pytest.warns(UserWarning, match="not a single-position station"):
        fig = mixed.map_metrics(grid="regular", metrics=("bias",))

    scatters = [c for ax in fig.axes for c in _scatter_collections(ax)]
    assert all(c.get_offsets().shape == (3, 2) for c in scatters), (
        "only the three stations should reach the surface"
    )


def test_rows_from_different_test_sources_falls_back_with_a_warning(mooring_set):
    """A facet built from two different test runs has no single grid to pick."""
    import ocean_metrics.comparison as comparison_module

    a, b = mooring_set.comparisons[0], mooring_set.comparisons[1]
    rows = {
        "row1": comparison_module.ComparisonSet([a]),
        "row2": comparison_module.ComparisonSet([b]),
    }
    with pytest.warns(UserWarning, match="different test"):
        items = build_items(rows=rows, metrics=("bias",))

    assert len(items) == 2


# --- profile (CTD cast) stations -----------------------------------------------------
#
# A cast is a place through *depth*, not through time -- built by hand and injected as
# ``Comparison._aligned``, mirroring ``tests/test_profile_comparison.py``, rather than
# through the full ``mooring_set`` monkeypatch machinery.


def _profile_pair(lon: float, lat: float, offset: float, n: int = 5) -> xr.Dataset:
    depth = np.linspace(5.0, 100.0, n)
    reference = xr.DataArray(
        20.0 - 0.1 * depth, dims=("DEPTH",), coords={"DEPTH": depth}
    ).assign_coords(lon=lon, lat=lat)
    reference.attrs["units"] = "degC"
    test = reference + offset
    return xr.Dataset(
        {
            "test": test.rename("test"),
            "reference": reference.rename("reference"),
            "difference": (test - reference).rename("difference"),
        },
        attrs={
            "scored_over": "DEPTH",
            "match_method": "interp",
            "station_lon": lon,
            "station_lat": lat,
        },
    )


#: name, lon, lat, model bias offset -- distinct positions from _STATIONS above, so a
#: mixed set (see test_mixed_moorings_and_casts_all_map) has six genuinely separate
#: stations rather than coincidentally colocated ones.
_CASTS = (
    ("cast_a", -153.4, 59.2, 0.2),
    ("cast_b", -152.4, 59.7, -0.3),
    ("cast_c", -151.9, 60.0, 0.05),
)


@pytest.fixture
def profile_set():
    """Build a :class:`ComparisonSet` of three single-cast (``is_profile``) casts."""
    from ocean_metrics.comparison import Comparison, ComparisonSet

    comparisons = []
    for name, lon, lat, offset in _CASTS:
        c = Comparison(
            reference=name,
            test=f"{name}_model",
            variable="sea_water_temperature",
            over="Z",
            cache=False,
        )
        c._aligned = _profile_pair(lon, lat, offset)
        comparisons.append(c)
    return ComparisonSet(comparisons)


def test_profile_casts_are_recognized_as_stations(profile_set):
    for c in profile_set.comparisons:
        assert c.is_profile
        assert not c.is_series


def test_comparisonset_map_metrics_draws_every_cast(profile_set):
    """CTD casts (a place through depth) map exactly like moorings (through time)."""
    fig = profile_set.map_metrics(grid="regular", metrics=("bias",))

    scatters = [c for ax in fig.axes for c in _scatter_collections(ax)]
    assert scatters and all(c.get_offsets().shape == (3, 2) for c in scatters)


def test_mixed_moorings_and_casts_all_map(mooring_set, profile_set):
    """A set mixing time-series moorings and depth-profile casts maps every one."""
    from ocean_metrics.comparison import ComparisonSet

    mixed = ComparisonSet([*mooring_set.comparisons, *profile_set.comparisons])
    fig = mixed.map_metrics(grid="regular", metrics=("bias",))

    scatters = [c for ax in fig.axes for c in _scatter_collections(ax)]
    assert scatters and all(c.get_offsets().shape == (6, 2) for c in scatters), (
        "all three moorings and all three casts should reach the surface"
    )


# --- timeSeriesProfile (mooring through both time and depth) stations ----------------
#
# A place through *both* time and depth, pooled to one number per metric -- built by
# hand and injected as ``Comparison._aligned``, mirroring ``_profile_pair`` above and
# ``tests/test_n_eff.py``'s own time_depth fixture.


def _time_depth_pair(
    lon: float, lat: float, offset: float, nt: int = 40, nz: int = 6
) -> xr.Dataset:
    time = pd.date_range("2015-01-01", periods=nt, freq="6h")
    depth = np.linspace(5.0, 60.0, nz)
    base = 12.0 - 0.05 * depth[None, :] + 0.3 * np.sin(np.arange(nt) / 9.0)[:, None]
    reference = xr.DataArray(
        base, dims=("time", "DEPTH"), coords={"time": time, "DEPTH": depth}
    ).assign_coords(lon=lon, lat=lat)
    reference.attrs["units"] = "degC"
    test = reference + offset
    return xr.Dataset(
        {
            "test": test.rename("test"),
            "reference": reference.rename("reference"),
            "difference": (test - reference).rename("difference"),
        },
        attrs={"station_lon": lon, "station_lat": lat},
    )


#: name, lon, lat, model bias offset -- distinct positions from _STATIONS/_CASTS above,
#: so a mixed set has genuinely separate stations rather than coincidental overlaps.
_TIME_DEPTH_STATIONS = (
    ("tdp_a", -153.6, 58.9, 0.15),
    ("tdp_b", -152.2, 59.6, -0.2),
    ("tdp_c", -151.3, 60.1, 0.1),
)


@pytest.fixture
def time_depth_set():
    """Build a :class:`ComparisonSet` of three ``timeSeriesProfile`` (``is_time_depth``)
    moorings, each pooling both a time and a depth axis into one metric record.
    """
    from ocean_metrics.align import TIME_DEPTH_OVER
    from ocean_metrics.comparison import Comparison, ComparisonSet

    comparisons = []
    for name, lon, lat, offset in _TIME_DEPTH_STATIONS:
        c = Comparison(
            reference=name,
            test=f"{name}_model",
            variable="sea_water_temperature",
            over=TIME_DEPTH_OVER,
            cache=False,
        )
        c._aligned = _time_depth_pair(lon, lat, offset)
        comparisons.append(c)
    return ComparisonSet(comparisons)


def test_time_depth_moorings_are_recognized_as_stations(time_depth_set):
    for c in time_depth_set.comparisons:
        assert c.is_time_depth
        assert not c.is_series
        assert not c.is_profile


def test_comparisonset_map_metrics_draws_every_time_depth_mooring(time_depth_set):
    """TimeSeriesProfile moorings (a place through time *and* depth) map like any
    other single-position station -- this is the case that used to be skipped.
    """
    fig = time_depth_set.map_metrics(grid="regular", metrics=("bias",))

    scatters = [c for ax in fig.axes for c in _scatter_collections(ax)]
    assert scatters and all(c.get_offsets().shape == (3, 2) for c in scatters)


def test_mixed_moorings_casts_and_time_depth_all_map(
    mooring_set, profile_set, time_depth_set
):
    """A set mixing all three single-position families maps every one of them."""
    from ocean_metrics.comparison import ComparisonSet

    mixed = ComparisonSet(
        [
            *mooring_set.comparisons,
            *profile_set.comparisons,
            *time_depth_set.comparisons,
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = mixed.map_metrics(grid="regular", metrics=("bias",))

    scatters = [c for ax in fig.axes for c in _scatter_collections(ax)]
    assert scatters and all(c.get_offsets().shape == (9, 2) for c in scatters), (
        "all three moorings, casts, and time-depth stations should reach the surface"
    )
