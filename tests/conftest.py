"""Shared pytest fixtures/config for ocean-metrics."""

from __future__ import annotations

import matplotlib
import pytest

# Set once, at conftest import time -- before pytest collects (imports) a single test
# module, on every worker. That beats the race individual test files used to guard
# against by calling ``matplotlib.use("Agg")`` at their own module top: whichever file
# pytest happened to collect first won the race and fixed the backend for the rest of
# the process. Doing it here removes the race instead of winning it, so every one of
# those per-file calls (module-level and in-body alike) is now redundant and dropped.
matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path):
    """Point the aligned-result cache at a temp dir for *every* test.

    Autouse and unconditional: a test that reached the real user cache could both
    pollute it and — worse — pass by reading an entry a previous run left behind.
    Restores the module's own state afterwards rather than leaving an override set —
    including fsspec's, since ``enable`` now relocates the download cache too and that
    lives in fsspec's process-global config, outside this package.
    """
    import fsspec.config

    from ocean_metrics import cache

    saved = (cache._enabled, cache._override_dir, cache._announced)
    saved_fsspec = {
        p: dict(fsspec.config.conf.get(p, {})) for p in cache._FSSPEC_CACHES
    }
    saved_applied = dict(cache._fsspec_applied)
    cache.enable(tmp_path / "om")
    cache._announced = True  # keep the one-time banner out of test output
    yield cache
    cache._enabled, cache._override_dir, cache._announced = saved
    cache._fsspec_applied.clear()
    cache._fsspec_applied.update(saved_applied)
    for protocol, conf in saved_fsspec.items():
        fsspec.config.conf[protocol] = conf


@pytest.fixture(autouse=True)
def fresh_regridder_memo():
    """Give every test its own empty regridder memo.

    :func:`ocean_metrics.align._regridder_for` keys on grid *content*, so two tests
    that happen to build numerically identical grids would otherwise see each
    other's cached weights — a correct but confusing cross-test coupling, and one
    that would make a test asserting "the regridder was built" fail depending on
    what ran before it. Unlike ``isolated_cache`` above, this module-level dict
    is never reset on its own.
    """
    from ocean_metrics import align

    align.clear_regridder_memo()
    yield
    align.clear_regridder_memo()


@pytest.fixture(autouse=True)
def fresh_open_cache():
    """Give every test its own empty ``om.read`` open memo.

    :func:`ocean_metrics.sources.read` keys its in-process memo on catalog-file
    identity (path/name) plus freshness (mtime/size), which recurs across many
    test modules that write similar temp catalogs at different paths within one
    test but can collide across tests that happen to reuse a path/mtime/size
    combination (a monkeypatched or synthetic entry, most often) -- an object one
    test cached would otherwise leak into the next. Mirrors ``fresh_regridder_memo``
    above.

    ``getattr(..., "cache_clear", None)`` rather than a bare call: several tests
    monkeypatch ``ocean_metrics.sources.read`` itself with a plain lambda for the
    span of the test (``monkeypatch`` restores the real one on its own teardown,
    which runs *after* this fixture's) -- at this fixture's post-yield point
    ``sources.read`` can be that lambda, which has no ``cache_clear`` to call.
    """
    from ocean_metrics import sources

    def _clear() -> None:
        clear = getattr(sources.read, "cache_clear", None)
        if clear is not None:
            clear()

    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True)
def fresh_availability_memo():
    """Give every test its own empty reference-availability memo.

    :func:`ocean_metrics.comparison._variable_available` keys on generic source and
    variable names ("obs", "model", "temperature", ...) that recur across many
    test modules, so a positive result left standing by one test would silently
    short-circuit the read another test means to exercise. Mirrors
    ``fresh_regridder_memo`` above.
    """
    from ocean_metrics import comparison

    comparison.clear_availability_memo()
    yield
    comparison.clear_availability_memo()


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure after each test.

    The backend is already Agg (set at module import time, above); this just keeps
    one test's figures from accumulating into the next -- more likely to matter once
    tests run concurrently under xdist.
    """
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.fixture(autouse=True)
def fast_probe_retries(monkeypatch):
    """Take the sleep out of probe retries so failure-path tests stay instant.

    The build probes with :data:`ocean_metrics.build.PROBE_RETRIES` re-attempts and real
    backoff; a test whose read never recovers would otherwise wait out that backoff.
    Zeroing only the wait keeps the retry *count* — and every assertion about it —
    exactly as in production.
    """
    from ocean_metrics import build

    monkeypatch.setattr(build, "PROBE_RETRY_BACKOFF", 0.0)


@pytest.fixture(autouse=True)
def coarse_auto_coastlines(request, monkeypatch):
    """Let ``coastline_resolution="auto"`` draw the 110m coastline, not the 10m one.

    Nearly every fixture draws an 8x10-degree domain, which cartopy's
    ``AdaptiveScaler`` resolves to the 10m Natural Earth coastline -- about 40% of the
    whole suite's CPU: the static ``FeatureArtist.draw`` spends seconds per multi-panel
    figure, and the interactive path clips the world's 10m coastline to the map once per
    figure (one ``hv.Path`` shared by every panel).
    Pinning the scaler to its coarsest scale changes only *which shapefile* cartopy
    loads. Every line of ``ocean_metrics`` still runs as in production, because both the
    static path (``cfeature.LAND`` / ``ax.coastlines(resolution="auto")`` in
    ``_basemap``) and the interactive one (:func:`ocean_metrics.plot.coastline.
    auto_ne_resolution`, used by ``_offline_coastline``) go through
    ``AdaptiveScaler.scale_from_extent``. An explicit ``"10m"`` / ``"50m"`` or a GSHHS
    scale never asks the scaler, so those requests are untouched.

    A test that asserts the adaptive choice itself opts out with
    ``@pytest.mark.adaptive_coastline`` (or a module-level ``pytestmark``).
    """
    if request.node.get_closest_marker("adaptive_coastline"):
        return
    import cartopy.feature as cfeature

    def _coarsest(self, extent):
        self._scale = self._default_scale  # the bookkeeping the real method does
        return self._scale

    monkeypatch.setattr(cfeature.AdaptiveScaler, "scale_from_extent", _coarsest)


@pytest.fixture
def isolated_catalogs(tmp_path, monkeypatch):
    """Point catalog discovery at an isolated temp dir holding one intake v2 catalog.

    Builds the catalog programmatically (the only correct way to make v2), sets
    ``$OCEAN_METRICS_CATALOGS`` to the temp dir, and chdirs away from the repo's own
    ``./catalogs``. The entry has metadata but is never read. Returns the temp dir.

    Saved as ``example.yaml``, so the catalog's **name** (its file stem, per
    :func:`ocean_metrics.catalog.discover`) is ``"example"`` -- deliberately
    different from its freeform ``title`` metadata, ``"example catalog"``, so a
    test can tell the two apart.

    Discovery's search path also always includes the packaged reference catalogs
    (``ocean_metrics/catalogs/``, unconditionally, so they resolve regardless of
    cwd) -- not something env/cwd can steer away from, unlike the other tiers. A
    test asserting exact discovery contents or exact parse-call counts would
    otherwise also see the real shipped catalogs, so ``search_paths`` is wrapped
    to drop just that one packaged entry. The user and legacy-user tiers are
    redirected into ``tmp_path`` (empty, uncreated -- a test that wants one
    populated just ``mkdir``s it) so a developer's real ``~/.ocean-metrics/catalogs``
    can never leak into a test; ``add_search_path`` registrations are reset to
    empty for the same reason. What's left as ``search_paths`` would actually
    compute it: env var splitting/expanding, cwd walk-up, and tier ordering.
    """
    import intake
    from intake.readers import datatypes, readers

    from ocean_metrics import catalog

    cats = tmp_path / "cats"
    cats.mkdir()

    data = datatypes.HDF5(url=str(tmp_path / "foo.nc"))  # never actually read
    reader = readers.XArrayDatasetReader(data)
    reader.metadata.update(
        {"featureType": "grid", "variables": ["sea_water_temperature"]}
    )
    cat = intake.entry.Catalog(metadata={"title": "example catalog"})
    cat["foo"] = reader
    cat.aliases["foo"] = "foo"
    cat.to_yaml_file(str(cats / "example.yaml"))

    monkeypatch.setenv("OCEAN_METRICS_CATALOGS", str(cats))
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(catalog, "_added_dirs", [])
    monkeypatch.setattr(catalog, "_user_dir", lambda: tmp_path / "user-catalogs")
    monkeypatch.setattr(
        catalog, "_legacy_user_dir", lambda: tmp_path / "legacy-catalogs"
    )

    packaged = catalog.Path(catalog.__file__).parent / "catalogs"
    real_search_paths = catalog.search_paths
    monkeypatch.setattr(
        catalog,
        "search_paths",
        lambda: [p for p in real_search_paths() if p != packaged],
    )
    return cats


@pytest.fixture
def patched_sources(monkeypatch):
    """Patch om.read/catalog.resolve for two distinct named sources."""
    from types import SimpleNamespace

    import ocean_metrics as om
    from ocean_metrics import catalog

    def _patch(sources):
        monkeypatch.setattr(om, "read", lambda name, **kw: sources[name][0])
        monkeypatch.setattr(
            catalog, "resolve", lambda name: SimpleNamespace(metadata=sources[name][1])
        )

    return _patch


@pytest.fixture
def patched_woa(monkeypatch):
    """Patch om.read/catalog.resolve so a real pipeline runs against ``_woa_like``."""
    from types import SimpleNamespace

    import ocean_metrics as om
    from ocean_metrics import catalog
    from tests.test_slab_section import _woa_like

    def _patch(ds=None, *, meta=None):
        ds = _woa_like() if ds is None else ds
        meta = {} if meta is None else meta
        monkeypatch.setattr(om, "read", lambda n, **kw: ds)
        monkeypatch.setattr(
            catalog, "resolve", lambda n: SimpleNamespace(metadata=meta)
        )
        return "woa_x"

    return _patch


@pytest.fixture
def captured(monkeypatch):
    """Stand in for the renderer registry: record the spec, draw nothing."""
    from ocean_metrics.plot import registry

    seen: dict = {}

    def fake_render(spec, **kwargs):
        seen["spec"] = spec
        seen["kwargs"] = kwargs
        return "figure"

    monkeypatch.setattr(registry, "render", fake_render)
    return seen
