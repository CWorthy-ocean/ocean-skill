"""Tests for the one-call catalog builders.

These collapse the repeated "make a catalog, add sources one at a time repeating the
same options, save" sequence. What matters is that the collapse is faithful: shared
options really do reach every entry, a per-source override really does win, and a
long remote build can survive one bad URL without silently producing a short catalog
when you did not ask for that.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import intake
import numpy as np
import pytest
import xarray as xr

from ocean_metrics.build import (
    _reader_for,
    _resolve_files,
    add_catalog,
    add_copernicus_source,
    add_source,
    add_sources,
    build_catalog,
    build_kerchunk,
    detect_concat,
    new_catalog,
)

CHL = "mass_concentration_of_chlorophyll_a_in_sea_water"
SIGMA_THETA = "ocean_mixed_layer_thickness_defined_by_sigma_theta"


@pytest.fixture
def netcdfs(tmp_path):
    """Two tiny CF-attributed NetCDFs standing in for remote products."""
    paths = {}
    for name in ("jan", "feb"):
        path = tmp_path / f"{name}.nc"
        xr.Dataset(
            {
                "chlor_a": (
                    ("lat", "lon"),
                    np.ones((4, 5)),
                    {"standard_name": CHL, "units": "mg m-3"},
                )
            },
            coords={"lat": np.linspace(10, 20, 4), "lon": np.linspace(-100, -90, 5)},
        ).to_netcdf(path)
        paths[name] = str(path)
    return paths


# -- build_catalog / add_sources ----------------------------------------------


def test_build_catalog_writes_every_entry(netcdfs, tmp_path):
    out = build_catalog(
        {"January": netcdfs["jan"], "February": netcdfs["feb"]},
        tmp_path / "modis.yaml",
        title="MODIS Aqua",
    )
    cat = intake.from_yaml_file(str(out))
    assert sorted(cat) == ["February", "January"]
    assert cat.metadata["title"] == "MODIS Aqua"


def test_build_catalog_writes_a_description_too(netcdfs, tmp_path):
    description = "Monthly chlorophyll climatology from MODIS Aqua L3."
    out = build_catalog(
        {"January": netcdfs["jan"]},
        tmp_path / "modis.yaml",
        title="MODIS Aqua",
        description=description,
    )
    cat = intake.from_yaml_file(str(out))
    assert cat.metadata["description"] == description


def test_build_catalog_needs_neither_title_nor_description(netcdfs, tmp_path):
    """The catalog's identity is its file name; title/description are optional."""
    out = build_catalog({"January": netcdfs["jan"]}, tmp_path / "modis.yaml")
    cat = intake.from_yaml_file(str(out))
    assert "title" not in cat.metadata
    assert "description" not in cat.metadata


def test_build_catalog_rejects_a_spaced_file_name(netcdfs, tmp_path):
    """A catalog's name -- its file stem -- is its unique identifier: no spaces."""
    with pytest.raises(ValueError, match="whitespace"):
        build_catalog({"January": netcdfs["jan"]}, tmp_path / "modis aqua.yaml")
    assert not (tmp_path / "modis aqua.yaml").exists()  # fails before any I/O


def test_save_rejects_a_spaced_file_name(tmp_path):
    from ocean_metrics.build import new_catalog, save

    cat = new_catalog(title="Whatever")
    with pytest.raises(ValueError, match="whitespace"):
        save(cat, tmp_path / "my catalog.yaml")


def test_save_prints_a_vocabulary_match_summary_not_a_persisted_map(tmp_path, capsys):
    """The summary is stdout only -- nothing written into the catalog file itself.

    See ocean_metrics.vocabulary.MatchReport on why: a persisted ``{nickname:
    [variables]}`` map would go stale the moment the vocabulary changes and this
    catalog isn't rebuilt.
    """
    path = tmp_path / "ctd.nc"
    xr.Dataset(
        {
            "Temperature_CTD": (
                ("lat", "lon"),
                np.ones((4, 5)),
                {
                    "standard_name": "sea_water_potential_temperature",
                    "units": "degC",
                },
            ),
            "Instrument_Type": (
                ("lat", "lon"),
                np.ones((4, 5)),
                {"standard_name": "instrument_type"},  # not a real CF name
            ),
        },
        coords={"lat": np.linspace(10, 20, 4), "lon": np.linspace(-100, -90, 5)},
    ).to_netcdf(path)

    out_path = build_catalog({"ctd": str(path)}, tmp_path / "ctd_catalog.yaml")

    printed = capsys.readouterr().out
    assert "2 variables across 1 sources: 1 matched, 1 unmatched" in printed
    assert "instrument_type" in printed
    assert "nickname" not in out_path.read_text()
    assert "instrument_type" in out_path.read_text()  # the raw standard_name, fine


def test_shared_options_reach_every_entry(netcdfs, tmp_path):
    """The whole point: state `probe` (or storage_options) once, not per source."""
    out = build_catalog(
        {"January": netcdfs["jan"], "February": netcdfs["feb"]},
        tmp_path / "m.yaml",
        probe=True,
    )
    cat = intake.from_yaml_file(str(out))
    for name in cat:
        assert cat[name].metadata["variables"] == [CHL]


def test_per_source_options_override_the_shared_ones(netcdfs, tmp_path):
    out = build_catalog(
        {
            "January": netcdfs["jan"],
            "February": {"url": netcdfs["feb"], "probe": False},
        },
        tmp_path / "m.yaml",
        probe=True,
    )
    cat = intake.from_yaml_file(str(out))
    assert cat["January"].metadata["variables"] == [CHL]
    assert cat["February"].metadata.get("variables") is None


def test_extra_metadata_is_applied_to_entries(netcdfs, tmp_path):
    out = build_catalog(
        {"January": netcdfs["jan"]}, tmp_path / "m.yaml", institution="NASA OB.DAAC"
    )
    cat = intake.from_yaml_file(str(out))
    assert cat["January"].metadata["institution"] == "NASA OB.DAAC"


def test_a_bad_source_names_itself_in_the_error(netcdfs, tmp_path):
    """'failed adding X' beats a bare traceback when the list is twenty URLs long."""
    with pytest.raises(RuntimeError, match="February"):
        build_catalog(
            {"January": netcdfs["jan"], "February": str(tmp_path / "missing.nc")},
            tmp_path / "m.yaml",
        )


def test_skip_errors_keeps_the_good_entries(netcdfs, tmp_path):
    cat = new_catalog()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        added = add_sources(
            cat,
            {"January": netcdfs["jan"], "broken": str(tmp_path / "missing.nc")},
            skip_errors=True,
        )
    assert list(added) == ["January"]
    assert any("broken" in str(w.message) for w in caught)


def test_a_list_of_pairs_works_too(netcdfs, tmp_path):
    """Order matters for some catalogs, so a sequence has to be accepted."""
    out = build_catalog(
        [("January", netcdfs["jan"]), ("February", netcdfs["feb"])],
        tmp_path / "m.yaml",
    )
    assert len(list(intake.from_yaml_file(str(out)))) == 2


# -- model streams ------------------------------------------------------------


@pytest.fixture
def run_dir(tmp_path):
    """Build a run directory: two output streams plus a separate grid file."""
    run = tmp_path / "output_dt450"
    run.mkdir()
    for stream, n in {"bgc": 2, "his": 3}.items():
        for i in range(n):
            (run / f"output_{stream}.2012010{i + 1}000000.nc").touch()
    (tmp_path / "mygrid.nc").touch()
    return run


def test_globs_resolve_relative_to_root(run_dir):
    files = _resolve_files("output_bgc.*.nc", run_dir)
    assert len(files) == 2
    assert all(f.name.startswith("output_bgc.") for f in files)


def test_absolute_globs_need_no_root(run_dir):
    assert len(_resolve_files(str(run_dir / "output_his.*.nc"), None)) == 3


@pytest.fixture
def segments(tmp_path):
    """A run split into segment folders, one output file in each."""
    for seg, name in {"seg1": "a.nc", "seg2": "b.nc", "other": "c.nc"}.items():
        (tmp_path / seg / "out").mkdir(parents=True)
        (tmp_path / seg / "out" / name).touch()
    return tmp_path


def test_absolute_globs_match_wildcards_in_folders(segments):
    """``.../segment*/output/*.nc`` is how a multi-segment run is globbed."""
    files = _resolve_files(str(segments / "seg*" / "out" / "*.nc"), None)
    assert files == [segments / "seg1/out/a.nc", segments / "seg2/out/b.nc"]


def test_absolute_and_relative_globs_agree(segments):
    for pattern in ("seg*/out/*.nc", "**/*.nc", "seg?/out/[ab].nc"):
        absolute = _resolve_files(str(segments / pattern), None)
        assert absolute == _resolve_files(pattern, segments), pattern
        assert absolute  # each pattern matches something


def test_a_literal_path_resolves_to_itself_or_nothing(segments):
    path = segments / "seg1" / "out" / "a.nc"
    assert _resolve_files(str(path), None) == [path]
    assert _resolve_files("seg1/out/a.nc", segments) == [path]
    assert _resolve_files(str(segments / "seg1" / "out" / "z.nc"), None) == []


def test_a_wildcard_in_root_is_taken_literally(tmp_path):
    """Only the pattern globs; ``root`` is a folder name, brackets and all."""
    root = tmp_path / "run[1]"
    root.mkdir()
    (root / "a.nc").touch()
    assert _resolve_files("*.nc", root) == [root / "a.nc"]


def test_an_explicit_file_list_is_accepted(run_dir):
    """Nothing should force a glob when the caller already has the paths."""
    chosen = sorted(run_dir.glob("output_bgc.*.nc"))[:1]
    assert _resolve_files(chosen, None) == chosen


def test_a_stream_matching_nothing_fails_loudly(run_dir):
    """Silently producing an empty catalog would look like a successful build."""
    with pytest.raises(FileNotFoundError, match="missing"):
        build_kerchunk({"missing": "output_nope.*.nc"}, root=run_dir)


# -- concat detection (replaces per-model presets) ----------------------------


def test_detects_time_axis_of_a_cf_compliant_model(tmp_path):
    """cf-xarray settles any CF-compliant model with no fallback involved."""
    path = tmp_path / "cf.nc"
    xr.Dataset(
        {"thetao": (("time", "lat", "lon"), np.ones((3, 2, 2)))},
        coords={
            "time": (
                "time",
                np.arange(3),
                {"units": "days since 2000-01-01", "axis": "T"},
            ),
            "lat": [1.0, 2.0],
            "lon": [1.0, 2.0],
        },
    ).to_netcdf(path)
    assert detect_concat(path) == ("time", ("time",))


def test_detects_a_time_variable_named_differently_from_its_dimension(tmp_path):
    """ROMS' shape: variable `ocean_time` on dimension `time`, and no coordinates.

    cf-xarray finds nothing here (no coords, non-CF `units="second"`), so this
    exercises the name fallback — and the dimension must come from the variable,
    not from the variable's own name.
    """
    path = tmp_path / "romsish.nc"
    xr.Dataset(
        {
            "ocean_time": (("time",), np.arange(3.0), {"units": "second"}),
            "temp": (("time", "eta_rho"), np.ones((3, 4))),
        }
    ).to_netcdf(path)
    assert detect_concat(path) == ("time", ("ocean_time",))


def test_undetectable_time_raises_rather_than_guessing(tmp_path):
    """Concatenating along the wrong axis silently scrambles record order."""
    path = tmp_path / "odd.nc"
    xr.Dataset({"x": (("record",), np.ones(3))}).to_netcdf(path)
    with pytest.raises(ValueError, match="cannot find a time variable"):
        detect_concat(path)


# -- custom readers -----------------------------------------------------------


def test_a_custom_reader_can_be_named_in_a_spec(tmp_path):
    """Not every source is a URL: a tarball or an ERDDAP table needs its own reader.

    Without this, GLODAP and OOI had to be hand-written or built through separate
    functions, so `build_catalog` covered only part of the catalog surface.
    """
    out = build_catalog(
        {
            "glodap": {
                "reader": "ocean_metrics.readers:PoochTarNetCDF",
                "reader_kwargs": {
                    "url": "https://example.invalid/GLODAP.tar.gz",
                    "member_glob": "*.nc",
                    "var_from_filename": True,
                },
            }
        },
        tmp_path / "g.yaml",
        title="GLODAP",
        probe=False,  # never fetched: this asserts the entry, not the download
    )
    entry = intake.from_yaml_file(str(out))["glodap"]
    assert "PoochTarNetCDF" in str(entry.reader)
    assert entry.kwargs["member_glob"] == "*.nc"


def test_reader_and_url_sources_mix_in_one_catalog(netcdfs, tmp_path):
    """A catalog is a namespace, so it should not care how each entry is read."""
    out = build_catalog(
        {
            "plain": netcdfs["jan"],
            "custom": {
                "reader": "ocean_metrics.readers:PoochTarNetCDF",
                "reader_kwargs": {"url": "https://example.invalid/x.tar.gz"},
                "probe": False,
            },
        },
        tmp_path / "mixed.yaml",
    )
    assert sorted(intake.from_yaml_file(str(out))) == ["custom", "plain"]


# -- add_copernicus_source ----------------------------------------------------


def test_copernicus_source_adds_one_entry_per_chunking(tmp_path):
    """Each ARCO layout becomes its own suffixed, service-tagged entry."""
    cat = new_catalog()
    add_copernicus_source(
        cat,
        "chl_gapfree_my_daily",
        "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D",
        probe=False,  # would need copernicusmarine + a login: assert the entries only
    )
    out = tmp_path / "cmems.yaml"
    from ocean_metrics.build import save

    reloaded = intake.from_yaml_file(str(save(cat, out)))
    assert sorted(reloaded) == [
        "chl_gapfree_my_daily_geo",
        "chl_gapfree_my_daily_timeseries",
    ]

    ts = reloaded["chl_gapfree_my_daily_timeseries"]
    assert "CopernicusMarineReader" in str(ts.reader)
    # the chunking approach is recorded in metadata, and matched by the reader's service
    assert ts.metadata["chunking"] == "time-series"
    assert ts.metadata["service"] == "arco-time-series"
    assert ts.kwargs["service"] == "arco-time-series"
    assert (
        ts.metadata["dataset_id"]
        == "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"
    )

    geo = reloaded["chl_gapfree_my_daily_geo"]
    assert geo.metadata["chunking"] == "geo"
    assert geo.kwargs["service"] == "arco-geo-series"


def test_copernicus_source_can_add_a_single_service(tmp_path):
    cat = new_catalog()
    added = add_copernicus_source(
        cat,
        "glorys_my_daily",
        "cmems_mod_glo_phy_my_0.083deg_P1D-m",
        services=("arco-geo-series",),
        probe=False,
    )
    assert list(added) == ["glorys_my_daily_geo"]


def test_copernicus_source_rejects_an_unknown_service(tmp_path):
    with pytest.raises(ValueError, match="unknown Copernicus service"):
        add_copernicus_source(
            new_catalog(), "x", "some_id", services=("arco-bogus",), probe=False
        )


def test_copernicus_reader_without_the_toolbox_is_a_clear_error():
    """With copernicusmarine absent, reading says exactly what to install/do."""
    from importlib.util import find_spec

    if find_spec("copernicusmarine") is not None:
        pytest.skip("copernicusmarine is installed; cannot test the missing-dep path")

    from ocean_metrics.readers import CopernicusMarineReader

    reader = CopernicusMarineReader(
        dataset_id="cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D",
        service="arco-time-series",
    )
    with pytest.raises(RuntimeError, match="copernicusmarine"):
        reader.read()


def test_a_source_with_neither_url_nor_reader_is_rejected(tmp_path):
    """add_sources wraps the failure so it names which entry was malformed."""
    cat = new_catalog()
    with pytest.raises(RuntimeError, match=r"'nothing'.*url or a reader"):
        add_sources(cat, {"nothing": {}})

    with pytest.raises(TypeError, match="url or a reader"):
        add_source(new_catalog(), "nothing")


# -- an already-built catalog as a source form --------------------------------


@pytest.fixture
def prebuilt(netcdfs, tmp_path):
    """Build a catalog elsewhere, standing in for a discovered ERDDAP catalog."""
    out = build_catalog(
        {"a": netcdfs["jan"], "b": netcdfs["feb"]}, tmp_path / "src.yaml", probe=False
    )
    return intake.from_yaml_file(str(out))


def test_build_catalog_accepts_an_already_built_catalog(prebuilt, tmp_path):
    """The point of unifying: a discovered catalog goes straight in, no adapter.

    discovered = ERDDAPCatalogReader(...).read()
    build_catalog(discovered, "catalogs/ooi_papa.yaml", title="OOI Papa")
    """
    out = build_catalog(prebuilt, tmp_path / "merged.yaml", title="Merged", probe=False)
    merged = intake.from_yaml_file(str(out))
    assert sorted(merged) == ["a", "b"]
    assert merged.metadata["title"] == "Merged"


def test_entries_from_a_catalog_are_probed_like_any_other(prebuilt, tmp_path):
    out = build_catalog(prebuilt, tmp_path / "m.yaml", probe=True)
    merged = intake.from_yaml_file(str(out))
    assert merged["a"].metadata["variables"] == [CHL]


def test_extra_metadata_reaches_catalog_entries(prebuilt, tmp_path):
    out = build_catalog(prebuilt, tmp_path / "m.yaml", probe=False, institution="OOI")
    assert intake.from_yaml_file(str(out))["a"].metadata["institution"] == "OOI"


def test_a_catalog_is_not_mistaken_for_a_spec_mapping(prebuilt):
    """Dispatch has to be unambiguous: a Catalog is not a dict and has no .items()."""
    from ocean_metrics.build import _is_catalog

    assert _is_catalog(prebuilt)
    assert not _is_catalog({"a": "http://x/y.nc"})
    assert not _is_catalog([("a", "http://x/y.nc")])


def test_add_catalog_still_works_and_returns_names(prebuilt):
    cat = new_catalog()
    assert sorted(add_catalog(cat, prebuilt, probe=False)) == ["a", "b"]


# -- read failure vs probe failure --------------------------------------------


def test_an_unreadable_source_is_fatal_not_quietly_banked(netcdfs, tmp_path):
    """A dead path yields a dead entry; keeping it defers the error from its cause."""
    with pytest.raises(RuntimeError, match="broken"):
        build_catalog(
            {"ok": netcdfs["jan"], "broken": str(tmp_path / "missing.nc")},
            tmp_path / "m.yaml",
        )


def test_a_readable_but_unprobeable_source_is_kept_with_a_warning(tmp_path):
    """Undeciphered metadata is not an invalid entry -- it still reads fine.

    The warning blames the caller's own ``build_catalog`` call, not ``build.py``.
    """
    from unittest import mock

    from ocean_metrics import build

    path = tmp_path / "x.nc"
    xr.Dataset({"v": (("i",), np.ones(3))}).to_netcdf(path)
    with mock.patch.object(build, "_probe", side_effect=RuntimeError("no axes")):
        with pytest.warns(UserWarning, match="could not derive metadata") as record:
            out = build_catalog({"odd": str(path)}, tmp_path / "m.yaml")
    assert sorted(intake.from_yaml_file(str(out))) == ["odd"]
    # Blames this test's ``build_catalog`` call: the old fixed stacklevel=3 blamed
    # ``add_sources``, inside build.py.
    derive = [w for w in record if "could not derive metadata" in str(w.message)]
    assert derive, "expected a 'could not derive metadata' warning"
    assert all(w.filename == __file__ for w in derive), (
        f"blamed {[w.filename for w in derive]}, not the calling test file"
    )


def test_add_catalog_tolerates_one_bad_entry_in_a_sweep(prebuilt, tmp_path):
    """A live server sweep always has a few duds; losing the other forty is useless."""
    from unittest import mock

    cat = new_catalog()
    real = type(prebuilt["a"]).read

    def flaky(self, *a, **k):
        raise RuntimeError("server hiccup")

    with mock.patch.object(type(prebuilt["a"]), "read", flaky):
        with pytest.warns(UserWarning):
            added = add_catalog(cat, prebuilt, probe=True)
    assert added == []  # both failed to read, but nothing raised
    type(prebuilt["a"]).read = real


def test_probe_retries_a_transient_read_then_succeeds(tmp_path):
    """A flaky server's read that recovers on a later try must not cost the entry."""
    from ocean_metrics import build

    path = tmp_path / "x.nc"
    xr.Dataset({"v": (("i",), np.ones(3))}).to_netcdf(path)

    cat = new_catalog()
    reader = build._reader_for(str(path))
    real_read = reader.read
    calls = {"n": 0}

    def flaky_then_ok(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:  # first two attempts 500, third succeeds
            raise RuntimeError("server hiccup 500")
        return real_read(*a, **k)

    reader.read = flaky_then_ok
    with pytest.warns(UserWarning, match="retrying"):
        build._attach(cat, "flaky", reader, probe=True, name_map=None, metadata={})

    assert calls["n"] == 3  # two retries, then the read landed
    assert list(cat) == ["flaky"]  # and the entry is in the catalog


def test_probe_retries_are_bounded_then_give_up(tmp_path, monkeypatch):
    """A read that never recovers is retried PROBE_RETRIES times, then propagates."""
    from ocean_metrics import build

    monkeypatch.setattr(build, "PROBE_RETRIES", 2)
    path = tmp_path / "x.nc"
    xr.Dataset({"v": (("i",), np.ones(3))}).to_netcdf(path)

    reader = build._reader_for(str(path))
    calls = {"n": 0}

    def always_fails(*a, **k):
        calls["n"] += 1
        raise RuntimeError("still down")

    reader.read = always_fails
    with pytest.warns(UserWarning, match="retrying"):
        with pytest.raises(RuntimeError, match="still down"):
            build._attach(
                new_catalog(), "dead", reader, probe=True, name_map=None, metadata={}
            )
    assert calls["n"] == 3  # the initial attempt plus PROBE_RETRIES=2 more


def test_time_coverage_falls_back_to_global_attributes(tmp_path):
    """MODIS L3-mapped files carry no time axis but do declare their coverage.

    Reading only the time *axis* left every such entry untimed, so a `time=` search
    could never match them — even though the file says exactly when it is from.
    """
    from ocean_metrics.build import _probe

    path = tmp_path / "l3m.nc"
    xr.Dataset(
        {"chlor_a": (("lat", "lon"), np.ones((2, 2)))},
        coords={"lat": [1.0, 2.0], "lon": [1.0, 2.0]},
        attrs={
            "time_coverage_start": "2003-01-01T00:50:01.000Z",
            "time_coverage_end": "2022-02-01T02:39:59.000Z",
        },
    ).to_netcdf(path)

    md = _probe(xr.open_dataset(path), None)
    assert md["time_coverage_start"] == "2003-01-01"
    assert md["time_coverage_end"] == "2022-02-01"


def test_a_real_time_axis_still_wins_over_global_attributes(tmp_path):
    """The data is the authority; the attribute is only a fallback."""
    from ocean_metrics.build import _probe

    path = tmp_path / "withaxis.nc"
    xr.Dataset(
        {"v": (("time",), np.ones(3))},
        coords={"time": xr.date_range("2015-06-01", periods=3, freq="D")},
        attrs={"time_coverage_start": "1999-01-01", "time_coverage_end": "1999-12-31"},
    ).to_netcdf(path)

    md = _probe(xr.open_dataset(path), None)
    assert md["time_coverage_start"] == "2015-06-01"


# --------------------------------------------- variable -> standard_name resolution


def _glodap_like_dataset():
    """Return a GLODAP-shaped Dataset: raw per-variable names, no standard_name attrs.

    ``Cant``/``OmegaA`` stand in for GLODAP's genuinely un-nameable diagnostics
    (anthropogenic carbon, aragonite saturation state) -- CF has no single
    standard_name for either, so they must stay unmapped either way.
    """
    coord = ("x",)
    data = {
        name: (coord, np.ones(2))
        for name in (
            "NO3",
            "PO4",
            "TAlk",
            "TCO2",
            "oxygen",
            "salinity",
            "silicate",
            "temperature",
            "Cant",
            "OmegaA",
        )
    }
    return xr.Dataset(data, coords={"x": [0, 1]})


def test_probe_falls_back_to_the_vocabulary_when_name_map_misses():
    """GLODAP's raw names resolve via the shared vocabulary with no bespoke name_map.

    Regression guard for the silent partial-mapping bug: building GLODAP with the
    *default* ``ROMS_STANDARD_NAMES`` name_map used to capture only NO3/PO4 (the only
    two names that map coincidentally overlaps), since GLODAP's files carry no
    standard_name attrs and nothing else recognized the rest.
    """
    from ocean_metrics.build import ROMS_STANDARD_NAMES, _probe

    md = _probe(_glodap_like_dataset(), ROMS_STANDARD_NAMES)

    assert md["standard_names"] == {
        "NO3": "mole_concentration_of_nitrate_in_sea_water",
        "PO4": "mole_concentration_of_phosphate_in_sea_water",
        "TAlk": "sea_water_alkalinity_expressed_as_mole_equivalent",
        "TCO2": "mole_concentration_of_dissolved_inorganic_carbon_in_sea_water",
        "oxygen": "mole_concentration_of_dissolved_molecular_oxygen_in_sea_water",
        "salinity": "sea_water_practical_salinity",
        "silicate": "mole_concentration_of_silicate_in_sea_water",
        "temperature": "sea_water_potential_temperature",
    }
    assert "Cant" not in md["standard_names"]
    assert "OmegaA" not in md["standard_names"]


def test_probe_falls_back_to_the_vocabulary_with_no_name_map_at_all():
    """``name_map=None`` skips straight to the vocabulary, not to attrs-only."""
    from ocean_metrics.build import _probe

    md = _probe(_glodap_like_dataset(), None)
    assert md["standard_names"]["temperature"] == "sea_water_potential_temperature"


def test_name_map_still_wins_over_the_vocabulary_on_conflict():
    """The caller's name_map is checked before the shared vocabulary, not after."""
    from ocean_metrics.build import _probe

    ds = xr.Dataset({"NO3": (("x",), np.ones(2))}, coords={"x": [0, 1]})
    md = _probe(ds, {"NO3": "a_custom_standard_name"})
    assert md["standard_names"]["NO3"] == "a_custom_standard_name"


def test_declared_attr_still_wins_over_the_vocabulary():
    """A file's own standard_name attr is authoritative over any fallback tier."""
    from ocean_metrics.build import _probe

    ds = xr.Dataset(
        {"NO3": ("x", np.ones(2), {"standard_name": "a_declared_standard_name"})},
        coords={"x": [0, 1]},
    )
    md = _probe(ds, {"NO3": "would_be_from_name_map"})
    assert md["standard_names"]["NO3"] == "a_declared_standard_name"


# ----------------------------- a caller's standard_names merge over the probed map
#
# The motivating product is the Holte & Talley Argo mixed-layer-depth climatology: it
# sets every variable's ``standard_name`` attribute to the variable's *own* name, the
# probe trusts attributes, and so the probed map is an identity map that has to be
# corrected -- one variable of it, not the whole thing.


def _holte_talley_like(
    path,
    *,
    da_standard_name="mld_da_mean",
    n_months=2,
    month_valued=False,
    fmt=None,
):
    """Write a tiny file shaped like the Holte & Talley Argo MLD climatology.

    Every variable sits on a bare dimension (no coordinate variables), ``lat``/``lon``
    among them as ordinary data variables, and each variable's ``standard_name``
    attribute is the variable's *own* name (``month`` says ``"Month"``). That is what
    the probe trusts, so the probed map is close to an identity map and a caller has to
    correct it. ``da_standard_name`` lets a test have the *other* MLD field claim a
    different name -- say, the one the caller is about to hand to the first.

    ``n_months`` is the length of the month axis (the real file has 12), and
    ``month_valued`` makes every ``mld_dt_mean`` cell equal its own month number so a
    test can tell which month it was handed; ``mld_da_mean`` is that plus 100.
    ``fmt`` is xarray's ``to_netcdf(format=...)`` -- the real file is classic
    (``"NETCDF3_CLASSIC"``), read with the scipy engine.
    """
    grid = ("iMONTH", "iLAT", "iLON")
    shape = (n_months, 3, 4)
    months = np.arange(1, n_months + 1)
    values = (
        np.broadcast_to(months[:, None, None].astype(float), shape).copy()
        if month_valued
        else np.ones(shape)
    )
    xr.Dataset(
        {
            "mld_dt_mean": (
                grid,
                values,
                {"standard_name": "mld_dt_mean", "units": "m"},
            ),
            "mld_da_mean": (
                grid,
                values + 100.0 if month_valued else values,
                {"standard_name": da_standard_name, "units": "m"},
            ),
            "lat": (
                ("iLAT",),
                np.linspace(-60.0, 60.0, 3),
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "lon": (
                ("iLON",),
                np.linspace(0.0, 270.0, 4),
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
            "month": (("iMONTH",), months, {"standard_name": "Month"}),
        }
    ).to_netcdf(path, format=fmt)
    return str(path)


def _entry_metadata(out, name):
    """Return the saved metadata of one entry, read back from the YAML on disk."""
    return intake.from_yaml_file(str(out))[name].metadata


def test_the_hbls_map_entry_is_the_mixing_scheme_name():
    """ROMS' ``hbls`` is a KPP boundary-layer depth, not a threshold-criterion MLD.

    CF has a name for exactly that -- "mixed layer thickness defined by mixing scheme"
    -- so the bare ``ocean_mixed_layer_thickness`` (which any MLD criterion could claim)
    is not what it should be filed under.
    """
    from ocean_metrics.build import ROMS_STANDARD_NAMES

    assert (
        ROMS_STANDARD_NAMES["hbls"]
        == "ocean_mixed_layer_thickness_defined_by_mixing_scheme"
    )


def test_a_caller_standard_name_merges_over_the_probed_map(tmp_path):
    """Correcting one variable leaves the rest of the probed map, and ``variables``.

    ``standard_names`` used to *replace* the probed map wholesale, so the one-line fix
    for a mislabelled variable also threw away ``lat -> latitude`` and every other
    correct entry -- and left ``variables`` advertising the old name. The overlay
    keeps what the probe found, and ``variables`` (which search and the catalog-level
    roll-up read) says what the entry now offers.
    """
    out = build_catalog(
        {
            "holte_talley_mld_clim": {
                "url": _holte_talley_like(tmp_path / "ht.nc"),
                "climatology": True,
                "standard_names": {"mld_dt_mean": SIGMA_THETA},
            }
        },
        tmp_path / "ht.yaml",
        name_map=None,
    )
    md = _entry_metadata(out, "holte_talley_mld_clim")

    assert md["standard_names"] == {
        "mld_dt_mean": SIGMA_THETA,  # the caller's correction ...
        "mld_da_mean": "mld_da_mean",  # ... and everything the probe found survives
        "lat": "latitude",
        "lon": "longitude",
        "month": "Month",
    }
    assert md["variables"] == sorted(
        ["Month", "latitude", "longitude", "mld_da_mean", SIGMA_THETA]
    )
    assert "mld_dt_mean" not in md["variables"]
    assert "duplicate_standard_names" not in md  # nothing was displaced
    assert md["climatology"] is True  # every other key: plain override, untouched

    # the catalog-level roll-up is built from each entry's ``variables``
    rollup = intake.from_yaml_file(str(out)).metadata["standard_names"]
    assert SIGMA_THETA in rollup
    assert "mld_dt_mean" not in rollup


def test_the_merge_also_reaches_entries_taken_from_a_catalog(prebuilt, tmp_path):
    """An already-built catalog's entries go through the same attach step."""
    out = build_catalog(
        prebuilt, tmp_path / "m.yaml", probe=True, standard_names={"chlor_a": "my_chl"}
    )
    md = _entry_metadata(out, "a")
    assert md["standard_names"] == {"chlor_a": "my_chl"}
    assert md["variables"] == ["my_chl"]  # the probed CHL is gone, the caller's is in


def test_a_probed_claim_on_the_callers_name_is_dropped_and_recorded(tmp_path):
    """One variable holds a standard name; the caller decides which.

    Here the file has the *other* MLD field claiming the very name the caller assigns
    to ``mld_dt_mean``. Both cannot be renamed to it (a read skips the second claim),
    so the probed entry is dropped from ``standard_names`` -- but recorded under
    ``duplicate_standard_names``, so it is not silently forgotten -- and the name is
    listed once in ``variables``.
    """
    path = _holte_talley_like(tmp_path / "ht.nc", da_standard_name=SIGMA_THETA)
    out = build_catalog(
        {"ht": {"url": path, "standard_names": {"mld_dt_mean": SIGMA_THETA}}},
        tmp_path / "ht.yaml",
        name_map=None,
    )
    md = _entry_metadata(out, "ht")

    assert md["standard_names"] == {
        "mld_dt_mean": SIGMA_THETA,
        "lat": "latitude",
        "lon": "longitude",
        "month": "Month",
    }
    assert md["duplicate_standard_names"] == {"mld_da_mean": SIGMA_THETA}
    assert md["variables"] == sorted(["Month", "latitude", "longitude", SIGMA_THETA])


def _holte_talley_reader_chain(path):
    """Return the reader chain that gives the H&T file real lat/lon/month axes.

    The file keeps ``lat``/``lon``/``month`` as plain variables on coordinate-less
    dimensions (``iLAT``/``iLON``/``iMONTH``), so a bare URL leaves nothing to select
    on. This is the README's recipe: read it, promote the three to coordinates, and
    swap them in for the index dimensions. The ``HDF5`` datatype is only a vehicle for
    the path -- the classic file is read by the scipy engine.
    """
    from intake.readers import datatypes, readers

    return (
        readers.XArrayDatasetReader(
            datatypes.HDF5(url=path), engine="scipy", decode_times=False, chunks={}
        )
        .set_coords(["lat", "lon", "month"])
        .swap_dims({"iLAT": "lat", "iLON": "lon", "iMONTH": "month"})
    )


def test_a_reader_chain_makes_the_holte_talley_month_axis_selectable(
    isolated_catalogs, tmp_path
):
    """Catalogue the H&T file through a reader chain; ``month`` becomes an axis.

    Build it the README way (a ``set_coords``/``swap_dims`` pipeline passed as
    ``"reader"``), read it back through ocean-metrics's own read path, and pick August:
    the month dimension is gone, the scalar ``month`` is 8, and the cells are the
    August ones.
    """
    from ocean_metrics import operators, sources

    path = _holte_talley_like(
        tmp_path / "ht.nc", n_months=12, month_valued=True, fmt="NETCDF3_CLASSIC"
    )
    out = build_catalog(
        {
            "holte_talley_mld_clim": {
                "reader": _holte_talley_reader_chain(path),
                "standard_names": {"mld_dt_mean": SIGMA_THETA},
                "climatology": True,
                "doi": "10.1002/2017GL073426",
            }
        },
        isolated_catalogs / "mld_climatologies.yaml",
        title="Global mixed layer depth climatologies",
        name_map=None,
    )

    # The saved entry survived a YAML round trip as a pipeline, and the probe saw the
    # promoted axes: only the two MLD fields are variables, and the lat/lon extent is
    # now real rather than missing.
    md = _entry_metadata(out, "holte_talley_mld_clim")
    assert md["variables"] == sorted([SIGMA_THETA, "mld_da_mean"])
    assert md["geospatial_lat_min"] == -60.0 and md["geospatial_lat_max"] == 60.0
    assert md["climatology"] is True
    assert md["doi"] == "10.1002/2017GL073426"

    ds = sources.read("holte_talley_mld_clim")
    assert set(ds.dims) == {"month", "lat", "lon"}
    assert list(ds["month"].values) == list(range(1, 13))
    assert SIGMA_THETA in ds  # the catalog's name, stamped on the read

    august = operators.select(ds, {"month": 8})
    assert "month" not in august.dims
    assert int(august["month"]) == 8
    assert set(august[SIGMA_THETA].dims) == {"lat", "lon"}
    assert bool((august[SIGMA_THETA] == 8.0).all())  # the month-8 slice, nothing else
    assert bool((august["mld_da_mean"] == 108.0).all())


def test_a_bare_url_leaves_the_holte_talley_month_axis_unselectable(
    isolated_catalogs, tmp_path
):
    """The contrast that motivates the reader chain: no coordinates, nothing to pick.

    Without the chain the three axes are ordinary variables on dimensions with no
    coordinate, so ``select={"month": 8}`` matches nothing and quietly returns all
    twelve months.
    """
    from ocean_metrics import operators, sources

    path = _holte_talley_like(
        tmp_path / "ht.nc", n_months=12, month_valued=True, fmt="NETCDF3_CLASSIC"
    )
    build_catalog(
        {
            "ht_bare": {
                "url": path,
                "standard_names": {"mld_dt_mean": SIGMA_THETA},
            }
        },
        isolated_catalogs / "bare.yaml",
        name_map=None,
        reader_kwargs={"engine": "scipy"},
    )
    ds = sources.read("ht_bare")
    assert "month" not in ds.dims and "iMONTH" in ds.dims
    assert "month" not in ds.coords

    picked = operators.select(ds, {"month": 8})
    assert picked.sizes["iMONTH"] == 12  # not narrowed: there was no axis to select on


def test_an_explicit_variables_list_is_kept_verbatim(tmp_path):
    """A caller who passes ``variables`` gets exactly that, order and all.

    The map still merges; it is only the list that the caller has taken over.
    """
    declared = ["some_other_name", SIGMA_THETA]  # deliberately not sorted
    out = build_catalog(
        {
            "ht": {
                "url": _holte_talley_like(tmp_path / "ht.nc"),
                "standard_names": {"mld_dt_mean": SIGMA_THETA},
                "variables": declared,
            }
        },
        tmp_path / "ht.yaml",
        name_map=None,
    )
    md = _entry_metadata(out, "ht")

    assert md["variables"] == declared
    assert md["standard_names"]["mld_dt_mean"] == SIGMA_THETA
    assert md["standard_names"]["lat"] == "latitude"


def test_the_callers_map_stands_alone_when_probing_is_skipped(tmp_path):
    """No probed map to merge over: the caller's is the whole map."""
    out = build_catalog(
        {
            "ht": {
                "url": _holte_talley_like(tmp_path / "ht.nc"),
                "probe": False,
                "standard_names": {"mld_dt_mean": SIGMA_THETA},
            }
        },
        tmp_path / "ht.yaml",
        name_map=None,
    )
    md = _entry_metadata(out, "ht")

    assert md["standard_names"] == {"mld_dt_mean": SIGMA_THETA}
    assert md["variables"] == [SIGMA_THETA]  # the entry still advertises what it names


def test_the_callers_map_stands_alone_when_the_probe_fails(tmp_path):
    """A source that reads but cannot be probed is kept, with the caller's map."""
    from unittest import mock

    from ocean_metrics import build

    path = _holte_talley_like(tmp_path / "ht.nc")
    with (
        mock.patch.object(build, "_probe", side_effect=RuntimeError("no axes")),
        pytest.warns(UserWarning, match="could not derive metadata"),
    ):
        out = build_catalog(
            {"ht": {"url": path, "standard_names": {"mld_dt_mean": SIGMA_THETA}}},
            tmp_path / "ht.yaml",
            name_map=None,
        )
    md = _entry_metadata(out, "ht")

    assert md["standard_names"] == {"mld_dt_mean": SIGMA_THETA}
    assert md["variables"] == [SIGMA_THETA]


@pytest.mark.parametrize("empty", [None, {}])
def test_an_empty_caller_map_leaves_the_probed_map_alone(tmp_path, empty):
    """Neither ``None`` nor ``{}`` reads as "declare no names".

    ``None`` is what an optional pass-through argument looks like; overlaying nothing
    is the only reading of an empty map that a merge can give, and it must not wipe the
    probed map the way the old wholesale replacement did.
    """
    path = _holte_talley_like(tmp_path / "ht.nc")
    out = build_catalog(
        {"ht": {"url": path, "standard_names": empty}},
        tmp_path / "ht.yaml",
        name_map=None,
    )
    md = _entry_metadata(out, "ht")

    assert md["standard_names"]["mld_dt_mean"] == "mld_dt_mean"  # the probed map
    assert md["standard_names"]["lat"] == "latitude"
    assert "mld_dt_mean" in md["variables"]


def test_a_per_source_map_replaces_a_shared_one_before_the_merge(tmp_path):
    """The shared/per-source rule is unchanged: the two maps are not combined.

    Each is merged over the *probe*, never with the other, exactly as any other
    per-source key replaces its shared value.
    """
    out = build_catalog(
        {
            "ht": {
                "url": _holte_talley_like(tmp_path / "ht.nc"),
                "standard_names": {"mld_da_mean": "the_per_source_name"},
            }
        },
        tmp_path / "ht.yaml",
        name_map=None,
        standard_names={"mld_dt_mean": SIGMA_THETA},
    )
    names = _entry_metadata(out, "ht")["standard_names"]

    assert names["mld_da_mean"] == "the_per_source_name"
    assert names["mld_dt_mean"] == "mld_dt_mean"  # the shared map never applied


def test_a_caller_name_leaves_a_roms_sources_derived_velocities_alone(tmp_path):
    """``variables`` is adjusted from the probed list, not rebuilt from the map.

    A ROMS source advertises geographic velocities that no map value carries (they are
    derived at read time from the grid-relative pair), so rebuilding ``variables`` from
    ``standard_names`` would silently drop them. Renaming ``hbls`` must swap that one
    name and leave the derived ones where the probe put them.
    """
    from ocean_metrics import build
    from ocean_metrics.roms import (
        GEOGRAPHIC_VELOCITY_NAMES,
        GRID_RELATIVE_VELOCITY_NAMES,
    )

    path = tmp_path / "his.nc"
    xr.Dataset(
        {
            name: (("ocean_time", "eta_rho", "xi_rho"), np.zeros((1, 4, 5)))
            for name in ("u", "v", "hbls")
        },
        coords={
            "Cs_r": ("s_rho", np.linspace(-1.0, 0.0, 2)),
            "sigma_r": ("s_rho", np.linspace(-1.0, 0.0, 2)),
        },
        attrs={"theta_s": 5.0, "theta_b": 1.0, "hc": 20.0},
    ).to_netcdf(path)

    cat = build.new_catalog(title="t")
    build.add_source(cat, "roms", path, standard_names={"hbls": SIGMA_THETA})
    md = cat["roms"].metadata

    assert md["standard_names"]["hbls"] == SIGMA_THETA
    assert md["variables"] == sorted(
        [*GRID_RELATIVE_VELOCITY_NAMES, *GEOGRAPHIC_VELOCITY_NAMES, SIGMA_THETA]
    )
    assert build.ROMS_STANDARD_NAMES["hbls"] not in md["variables"]


def test_a_caller_name_overlays_a_tabular_sources_probed_map(tmp_path):
    """The overlay works on a table's probed map (column -> unit-stripped name) too.

    Nothing in that map is a standard name until the caller says so, so this is the
    case where the names dropped from ``variables`` are bare column names, not CF ones.
    """
    from intake.readers import datatypes, readers

    csv = tmp_path / "ctd.csv"
    csv.write_text(
        "time,depth (m),lon,lat,Temperature (degC),Salinity (psu)\n"
        "2024-01-01,1,-21.987,64.2638,8.1,34.5\n"
        "2024-01-01,10,-21.987,64.2638,7.9,34.6\n"
    )
    cat = new_catalog(title="t")
    add_source(
        cat,
        "ctd",
        reader=readers.PandasCSV(datatypes.CSV(url=str(csv))),
        name_map=None,
        standard_names={"Temperature (degC)": "sea_water_temperature"},
    )
    md = cat["ctd"].metadata

    assert md["standard_names"]["Temperature (degC)"] == "sea_water_temperature"
    assert md["standard_names"]["Salinity (psu)"] == "Salinity"  # still as probed
    assert md["variables"] == ["Salinity", "sea_water_temperature"]
    assert md["units"]["Temperature (degC)"] == "degC"  # keyed by column: untouched


def test_a_name_the_data_lacks_is_ignored_with_a_warning(tmp_path):
    """A typo'd key is dropped, key by key, not merged into a name never produced.

    ``read()`` renames only variables the file has, so ``mld_dt_maen`` could never
    apply -- but merged blindly it would still put the CF name in ``variables``,
    advertising something the entry cannot deliver. The warning names the near miss,
    and the valid key beside the typo'd one still applies.
    """
    cat = new_catalog(title="t")
    with pytest.warns(
        UserWarning,
        match=r"ignoring standard_names\['mld_dt_maen'\].*Did you mean: mld_dt_mean",
    ):
        add_source(
            cat,
            "ht",
            _holte_talley_like(tmp_path / "ht.nc"),
            name_map=None,
            standard_names={"mld_dt_maen": SIGMA_THETA, "mld_da_mean": "x"},
        )
    md = cat["ht"].metadata

    assert "mld_dt_maen" not in md["standard_names"]
    assert md["standard_names"]["mld_da_mean"] == "x"  # the valid key still applies
    assert md["standard_names"]["mld_dt_mean"] == "mld_dt_mean"  # still as probed
    assert SIGMA_THETA not in md["variables"]
    assert "x" in md["variables"]


# The helper itself, on plain dicts: what the file-backed tests above cannot reach
# without contriving a source for each case.

NITRATE = "mole_concentration_of_nitrate_in_sea_water"
SALINITY = "sea_water_practical_salinity"


def _woa_like_probe():
    """Return a probe result where n_an won the nitrate name and n_mn lost it."""
    return {
        "standard_names": {"n_an": NITRATE, "s_an": SALINITY},
        "duplicate_standard_names": {"n_mn": NITRATE},
        "variables": sorted([NITRATE, SALINITY]),
    }


def test_merge_without_a_caller_map_hands_the_metadata_back_as_it_was():
    from ocean_metrics.build import _merge_standard_names

    caller = {"institution": "NASA OB.DAAC", "variables": ["x"]}
    assert _merge_standard_names(_woa_like_probe(), caller) == caller


def test_a_variable_the_caller_promotes_swaps_places_with_the_probed_winner():
    """Naming ``n_mn`` the nitrate demotes ``n_an``; ``n_mn`` stops being a loser."""
    from ocean_metrics.build import _merge_standard_names

    got = _merge_standard_names(
        _woa_like_probe(), {"standard_names": {"n_mn": NITRATE}}
    )

    assert got["standard_names"] == {"s_an": SALINITY, "n_mn": NITRATE}
    assert got["duplicate_standard_names"] == {"n_an": NITRATE}
    assert got["variables"] == sorted([NITRATE, SALINITY])


def test_a_stale_duplicate_record_is_cleared_rather_than_left_standing():
    """Naming the loser something of its own empties the record, in the entry too.

    An empty mapping is written rather than the key being omitted: omitting it would
    leave the probe's now-untrue record in the reader's metadata.
    """
    from ocean_metrics.build import _merge_standard_names

    got = _merge_standard_names(
        _woa_like_probe(), {"standard_names": {"n_mn": "some_other_name"}}
    )

    assert got["standard_names"] == {
        "n_an": NITRATE,
        "s_an": SALINITY,
        "n_mn": "some_other_name",
    }
    assert got["duplicate_standard_names"] == {}
    assert got["variables"] == sorted([NITRATE, SALINITY, "some_other_name"])


def test_the_probes_existing_duplicates_are_merged_not_overwritten():
    """A displaced entry joins the probe's own duplicates instead of replacing them."""
    from ocean_metrics.build import _merge_standard_names

    got = _merge_standard_names(
        _woa_like_probe(), {"standard_names": {"other": SALINITY}}
    )

    assert got["standard_names"] == {"n_an": NITRATE, "other": SALINITY}
    assert got["duplicate_standard_names"] == {"n_mn": NITRATE, "s_an": SALINITY}
    assert got["variables"] == sorted([NITRATE, SALINITY])


def test_a_caller_supplied_duplicate_record_is_never_overwritten():
    """Only ``standard_names`` merges; another key the caller passed simply wins."""
    from ocean_metrics.build import _merge_standard_names

    got = _merge_standard_names(
        _woa_like_probe(),
        {
            "standard_names": {"other": SALINITY},
            "duplicate_standard_names": {"mine": "kept"},
        },
    )

    assert got["duplicate_standard_names"] == {"mine": "kept"}


# -------------------------------------------- add_erddap_source: the shared attach step
#
# ``add_erddap_source`` used to carry its own copy of the attach step -- read once,
# probe, overlay the caller's metadata -- and so had none of the rules ``_attach`` gives
# every other source: the ``standard_names`` merge, ``featureType`` canonicalization,
# the read retry, and keeping an entry whose probe fails. These pin that it now goes
# through ``_attach`` and shares them.


def _add_erddap_table(monkeypatch, tmp_path, **kw):
    """Add a small Papa-shaped ERDDAP table to a new catalog and return the catalog.

    ``TableDAPReader`` is swapped for the network-free stand-in tests/test_qc.py builds
    over an on-disk CSV. ERDDAP declares no flag metadata here and the table has no
    flag columns, so there is no request and no qc warning. ``kw`` goes to
    ``add_erddap_source``.
    """
    from ocean_metrics.build import add_erddap_source
    from tests.test_qc import _fake_table_dap_reader_factory

    csv = tmp_path / "papa.csv"
    csv.write_text(
        "time (UTC),latitude (degrees_north),longitude (degrees_east),depth (m),"
        "TEMP (degree_Celsius),PSAL (1e-3)\n"
        "2010-01-15T00:00:00Z,50.1,-144.9,1.0,6.401,32.50\n"
        "2010-01-15T01:00:00Z,50.1,-144.9,1.0,6.398,32.51\n"
    )
    monkeypatch.setattr(
        "intake_erddap.erddap.TableDAPReader",
        _fake_table_dap_reader_factory(
            csv, lambda server, dataset_id: {"variables": {}}
        ),
    )
    cat = new_catalog(title="t")
    add_erddap_source(
        cat,
        "papa",
        server="https://data.pmel.noaa.gov/pmel/erddap",
        dataset_id="papa_hourly",
        **kw,
    )
    return cat


def test_a_caller_name_merges_over_an_erddap_sources_probed_map(monkeypatch, tmp_path):
    """Naming one column of an ERDDAP table leaves the rest of the probed map.

    The old ERDDAP path replaced the map wholesale, so the one-line fix for a column
    dropped ``PSAL`` from ``standard_names`` and left ``variables`` advertising the old
    name. Through ``_attach`` it is an overlay, as for every other source.
    """
    cat = _add_erddap_table(
        monkeypatch,
        tmp_path,
        standard_names={"TEMP (degree_Celsius)": "sea_water_temperature"},
    )
    md = cat["papa"].metadata

    assert md["standard_names"] == {
        "TEMP (degree_Celsius)": "sea_water_temperature",
        "PSAL (1e-3)": "PSAL",  # still as probed
    }
    assert md["variables"] == ["PSAL", "sea_water_temperature"]
    assert md["units"]["TEMP (degree_Celsius)"] == "degree_Celsius"  # keyed by column
    assert "duplicate_standard_names" not in md  # nothing was displaced
    assert md["dataset_id"] == "papa_hourly"  # what the source records itself
    assert md["server"] == "https://data.pmel.noaa.gov/pmel/erddap"


def test_an_erddap_feature_type_is_canonicalized_and_marked_declared(
    monkeypatch, tmp_path
):
    """A caller's ``featureType`` is treated as it is for ``add_source``.

    The old ERDDAP path saved the spelling as typed, and left ``featureType_source``
    at the ``"inferred"`` that the probe's own guess had set.
    """
    cat = _add_erddap_table(monkeypatch, tmp_path, featureType="timeseries")
    md = cat["papa"].metadata

    assert md["featureType"] == "timeSeries"
    assert md["featureType_source"] == "declared"


def test_an_erddap_probe_read_that_fails_once_is_retried(monkeypatch, tmp_path):
    """A flaky ERDDAP server's read that recovers on the second try keeps the entry.

    ERDDAP is the server the read retry was written for, but the old path read the
    table once and bare, so the first 500 ended the entry.

    The retry notice blames the caller's own code, not a line inside ``build.py``.
    """
    from unittest import mock

    from intake.readers import readers

    real_read = readers.PandasCSV.read
    calls = {"n": 0}

    def flaky_then_ok(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("server hiccup 500")
        return real_read(self, *a, **k)

    with (
        mock.patch.object(readers.PandasCSV, "read", flaky_then_ok),
        pytest.warns(UserWarning, match="retrying") as record,
    ):
        cat = _add_erddap_table(monkeypatch, tmp_path)

    assert calls["n"] == 2  # the first read failed, the retry landed
    assert list(cat) == ["papa"]
    assert cat["papa"].metadata["variables"] == ["PSAL", "TEMP"]  # probed afterwards
    # Blames ``_add_erddap_table`` (this file): the old fixed stacklevel=3 blamed
    # ``add_erddap_source``, inside build.py.
    retrying = [w for w in record if "retrying" in str(w.message)]
    assert retrying, "expected a 'retrying' warning"
    assert all(w.filename == __file__ for w in retrying), (
        f"blamed {[w.filename for w in retrying]}, not the calling test file"
    )


def test_an_unprobeable_erddap_table_is_kept_with_a_warning(monkeypatch, tmp_path):
    """A table that reads but cannot be probed is kept, as any other source is.

    The old ERDDAP path let the probe's failure propagate, so one odd dataset ended a
    sweep of them; "could not derive metadata" is not "this entry is invalid".
    """
    from unittest import mock

    from ocean_metrics import build

    with (
        mock.patch.object(build, "_probe", side_effect=RuntimeError("no axes")),
        pytest.warns(UserWarning, match="could not derive metadata"),
    ):
        cat = _add_erddap_table(monkeypatch, tmp_path)
    md = cat["papa"].metadata

    assert list(cat) == ["papa"]
    assert md["dataset_id"] == "papa_hourly"  # what the source records itself
    assert "geospatial_lat_min" not in md  # nothing was derived


def test_a_column_named_without_its_units_is_ignored_with_a_hint(monkeypatch, tmp_path):
    """A table's columns keep their units suffix, so a bare ``TEMP`` names nothing.

    The probed map is keyed by the column as the table spells it, ``TEMP
    (degree_Celsius)``, so merging ``TEMP`` in would add a key ``read()`` can never
    rename. It is ignored, and the warning points at the real spelling.
    """
    with pytest.warns(
        UserWarning,
        match=(
            r"ignoring standard_names\['TEMP'\].*"
            r"Did you mean: TEMP \(degree_Celsius\)"
        ),
    ):
        cat = _add_erddap_table(
            monkeypatch, tmp_path, standard_names={"TEMP": "sea_water_temperature"}
        )
    md = cat["papa"].metadata

    assert md["standard_names"] == {
        "TEMP (degree_Celsius)": "TEMP",
        "PSAL (1e-3)": "PSAL",
    }  # exactly as probed
    assert md["variables"] == ["PSAL", "TEMP"]


def test_a_bare_column_name_is_pointed_at_its_units_spelling_not_its_flag():
    """A bare ``TEMP`` is pointed at ``TEMP (degree_Celsius)``, never at ``TEMP_QC``.

    Edit distance favours the short flag column (``TEMP_QC`` scores 0.73 against
    ``TEMP``, ``TEMP (degree_Celsius)`` only 0.32), yet a missing units suffix is the
    likeliest mistake, and a real Papa table carries both. So a column whose
    units-stripped name matches the key is offered first, and alone. Checked on the
    helper directly, with a plain frame, so no reader or qc machinery is involved.
    """
    import pandas as pd

    from ocean_metrics.build import _drop_absent_standard_names

    df = pd.DataFrame(
        columns=[
            "time (UTC)",
            "TEMP (degree_Celsius)",
            "TEMP_QC",
            "PSAL (1e-3)",
            "PSAL_QC",
        ]
    )
    metadata = {
        "standard_names": {"TEMP": "sea_water_temperature"},
        "featureType": "timeSeries",
    }
    # ``$``: the hint ends at the units spelling, with no ``, TEMP_QC`` after it
    with pytest.warns(
        UserWarning,
        match=(
            r"ignoring standard_names\['TEMP'\].*"
            r"Did you mean: TEMP \(degree_Celsius\)\?$"
        ),
    ) as record:
        got = _drop_absent_standard_names("papa", metadata, df)

    assert got["standard_names"] == {}
    assert got["featureType"] == "timeSeries"  # every other key passes through
    assert not any("TEMP_QC" in str(w.message) for w in record)

    # case does not matter either: a hand-typed key is often lower-case
    with pytest.warns(
        UserWarning, match=r"\['temp'\].*Did you mean: TEMP \(degree_Celsius\)\?$"
    ):
        _drop_absent_standard_names("papa", {"standard_names": {"temp": "x"}}, df)


# ----------------------------------------------------------- domain_outline (perimeter)


def test_probe_writes_a_domain_outline_for_a_curvilinear_grid():
    """A 2-D lon/lat grid gets its true grid-edge ring recorded, JSON-plain."""
    from ocean_metrics.build import _probe

    ny, nx = 8, 10
    lon = np.linspace(150.0, 200.0, nx)[None, :] * np.ones((ny, 1))
    lat = np.linspace(-10.0, 10.0, ny)[:, None] * np.ones((1, nx))
    ds = xr.Dataset(
        {"temp": (("eta_rho", "xi_rho"), np.random.rand(ny, nx))},
        coords={
            "lon_rho": (("eta_rho", "xi_rho"), lon),
            "lat_rho": (("eta_rho", "xi_rho"), lat),
        },
    )
    md = _probe(ds, None)
    outline = md["domain_outline"]
    assert isinstance(outline, list)
    assert all(
        isinstance(pt, list) and all(isinstance(v, float) for v in pt) for pt in outline
    )
    # plain floats/lists round-trip through YAML without a custom representer
    import yaml

    assert yaml.safe_load(yaml.safe_dump({"domain_outline": outline})) == {
        "domain_outline": outline
    }


def test_probe_writes_no_domain_outline_for_a_rectilinear_grid():
    """A 1-D lon/lat grid's bbox already is its perimeter -- no separate key needed."""
    from ocean_metrics.build import _probe

    ds = xr.Dataset(
        {"temp": (("lat", "lon"), np.ones((4, 5)))},
        coords={"lon": np.linspace(0.0, 10.0, 5), "lat": np.linspace(0.0, 5.0, 4)},
    )
    md = _probe(ds, None)
    assert "domain_outline" not in md


def test_add_source_extracts_a_domain_outline_from_a_separate_roms_grid(tmp_path):
    """A ROMS entry whose grid never merges into the store still gets an outline.

    ``self_contained_grid`` is false whenever the grid stays a separate file (not
    merged in by ``make_kerchunk``'s ``grid=``) -- the raw probed output then has no
    ``lon_rho``/``lat_rho`` at all, so :func:`_probe` alone cannot derive one. This is
    exactly the ``pac_dt_ramp``-shaped case: the grid file is read again, once, for
    its shape.
    """
    from ocean_metrics import build

    ny, nx = 8, 10
    lon = np.linspace(150.0, 200.0, nx)[None, :] * np.ones((ny, 1))
    lat = np.linspace(-10.0, 10.0, ny)[:, None] * np.ones((1, nx))
    grid_path = tmp_path / "grid.nc"
    xr.Dataset(
        coords={
            "lon_rho": (("eta_rho", "xi_rho"), lon),
            "lat_rho": (("eta_rho", "xi_rho"), lat),
        }
    ).to_netcdf(grid_path)

    out_path = tmp_path / "out.nc"
    out = xr.Dataset(
        {
            "temp": (
                ("ocean_time", "s_rho", "eta_rho", "xi_rho"),
                np.zeros((1, 2, ny, nx)),
            )
        },
        coords={
            "Cs_r": ("s_rho", np.linspace(-1.0, 0.0, 2)),
            "sigma_r": ("s_rho", np.linspace(-1.0, 0.0, 2)),
        },
    )
    out.attrs.update(theta_s=5.0, theta_b=1.0, hc=20.0)
    out.to_netcdf(out_path)

    cat = build.new_catalog(title="t")
    build.add_source(cat, "roms_separate_grid", out_path, grid=str(grid_path))
    md = cat["roms_separate_grid"].metadata
    assert md["self_contained_grid"] is False
    assert "domain_outline" in md
    assert len(md["domain_outline"]) >= 4


def test_a_missing_roms_grid_warns_but_keeps_the_entry(tmp_path):
    """No outline without a real grid file -- but the entry still lands, per pattern."""
    from ocean_metrics import build

    ny, nx = 8, 10
    out_path = tmp_path / "out.nc"
    out = xr.Dataset(
        {
            "temp": (
                ("ocean_time", "s_rho", "eta_rho", "xi_rho"),
                np.zeros((1, 2, ny, nx)),
            )
        },
        coords={
            "Cs_r": ("s_rho", np.linspace(-1.0, 0.0, 2)),
            "sigma_r": ("s_rho", np.linspace(-1.0, 0.0, 2)),
        },
    )
    out.attrs.update(theta_s=5.0, theta_b=1.0, hc=20.0)
    out.to_netcdf(out_path)

    cat = build.new_catalog(title="t")
    with pytest.warns(UserWarning, match="domain outline"):
        build.add_source(cat, "no_grid", out_path, grid=str(tmp_path / "missing.nc"))
    assert "no_grid" in list(cat)
    assert "domain_outline" not in cat["no_grid"].metadata


# --------------------------------------------------------------- kerchunk targets


def test_the_extension_picks_the_kerchunk_format(tmp_path):
    """A ``.json`` path must not be written in parquet format.

    Parquet targets are *directories*, so the mismatch produces a directory named
    ``x.json`` and only fails much later, on read, as ``IsADirectoryError``.
    """
    from ocean_metrics.build import _kerchunk_format

    assert _kerchunk_format(tmp_path / "refs.json") == "json"
    assert _kerchunk_format(tmp_path / "refs.JSON") == "json"
    assert _kerchunk_format(tmp_path / "refs.parquet") == "parquet"
    assert _kerchunk_format(tmp_path / "refs") == "parquet"


def test_a_parquet_reference_opens_whichever_variable_fsspec_visits_first(
    tmp_path, monkeypatch
):
    """A parquet reference opens even when fsspec scans the inlined variable first.

    Without ``remote_protocol``, fsspec's ``ReferenceFileSystem`` scans the references
    for a protocol, visiting variables in ``LazyReferenceMapper.listdir()`` order --
    a ``set``, so the hash seed picks the order at random. A fully inlined variable
    (the loadable ``ocean_time``) has only ``raw`` rows, so reaching it first used to
    run the scan into padded null-path rows and raise ``boolean value of NA is
    ambiguous``. Forcing ``ocean_time`` to come first pins the order the hash seed
    otherwise chooses by chance, so the failure is deterministic here.
    """
    from fsspec.implementations.reference import LazyReferenceMapper

    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"o.{i}.nc", "NETCDF4", value=i + 1, t0=i * 86400.0)
        for i in range(2)
    ]
    out = make_kerchunk(files, tmp_path / "r.parquet")

    orig = LazyReferenceMapper.listdir
    monkeypatch.setattr(
        LazyReferenceMapper,
        "listdir",
        lambda self: sorted(orig(self), key=lambda f: f != "ocean_time"),
    )
    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    got = ds["NO3"].load().values
    assert got.shape == (4, 4, 5)
    assert (got[:2] == 1.0).all()
    assert (got[2:] == 2.0).all()


def test_parquet_padding_is_trimmed_only_past_each_variables_last_chunk(tmp_path):
    """Record files keep exactly the rows up to a variable's last chunk, no fewer.

    Rows inside ``[0, nchunks)`` are never touched, so every chunk lookup (row =
    chunk number % ``record_size``) is unchanged; only the null padding after the
    last chunk goes, which is what fsspec's protocol scan trips over.
    """
    import json

    import kerchunk.df
    import pandas as pd
    from fsspec.implementations.reference import LazyReferenceMapper

    from ocean_metrics.build import _trim_parquet_padding, make_kerchunk

    files = [
        _roms_like(tmp_path / f"o.{i}.nc", "NETCDF4", value=i + 1, t0=i * 86400.0)
        for i in range(4)
    ]
    ref = make_kerchunk(
        files, tmp_path / "r.json", subchunk={"ocean_time": 1}, target_chunk_mb=None
    )
    refs = json.loads(ref.read_text())
    out = tmp_path / "r.parquet"
    kerchunk.df.refs_to_dataframe(refs, url=str(out), record_size=3)
    _trim_parquet_padding(out)

    def nrows(field, n):
        part = out / field / f"refs.{n}.parq"
        return len(pd.read_parquet(part, engine="fastparquet"))

    # NO3: 4 files x 2 records, one chunk each -> 8 chunks -> records of 3, 3, 2 rows
    assert [nrows("NO3", n) for n in range(3)] == [3, 3, 2]
    assert not (out / "NO3" / "refs.3.parq").exists()
    # ocean_time is inlined and a single chunk -> a single row
    assert nrows("ocean_time", 0) == 1

    # no padding left for the protocol scan to hit: every list ref names a path
    mapper = LazyReferenceMapper(str(out))
    for value in mapper.values():
        if isinstance(value, list):
            assert isinstance(value[0], str)

    a = xr.open_dataset(str(ref), engine="kerchunk", chunks={}, decode_times=False)
    b = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    np.testing.assert_array_equal(b["NO3"].values, a["NO3"].values)


def test_a_json_reference_round_trips_as_one_file(tmp_path):
    """End-to-end: build a JSON reference over two files and read the values back."""
    from ocean_metrics.build import make_kerchunk

    paths = []
    for i in range(2):
        path = tmp_path / f"day{i}.nc"
        xr.Dataset(
            {"chlor_a": (("time", "lat", "lon"), np.full((1, 3, 4), float(i)))},
            coords={
                "time": [np.datetime64("2012-01-01") + np.timedelta64(i, "D")],
                "lat": np.linspace(31, 18, 3),
                "lon": np.linspace(-98, -80, 4),
            },
        ).to_netcdf(path)
        paths.append(path)

    out = make_kerchunk(paths, out=tmp_path / "refs.json")

    assert out.is_file(), "a json target must be a file, not a parquet directory"
    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={})
    assert ds.sizes["time"] == 2
    assert float(ds.chlor_a.isel(time=1, lat=0, lon=0)) == 1.0


def test_a_remote_url_survives_path_normalization():
    """``Path("http://h/f.nc")`` collapses the ``//``, which silently breaks URLs."""
    from ocean_metrics.build import _is_remote, _store_for

    url = "https://example.org/data/f.nc"
    assert _is_remote(url)
    key, _store = _store_for(url)
    assert key == url, "the registry key doubles as the URL virtualizarr opens"


# --------------------------------------------------------------- engine selection


def test_reader_for_picks_h5netcdf_remote_and_netcdf4_local(tmp_path):
    """Default engine choice, unchanged by the override support below."""
    local = tmp_path / "f.nc"
    xr.Dataset({"chlor_a": (("lat",), np.ones(3))}).to_netcdf(local)

    remote_reader = _reader_for("https://example.org/data/f.nc")
    assert remote_reader.kwargs["engine"] == "h5netcdf"

    local_reader = _reader_for(str(local))
    assert local_reader.kwargs["engine"] == "netcdf4"


def test_an_explicit_engine_in_reader_kwargs_overrides_the_default(tmp_path):
    """A classic-format (netCDF3) file over a remote-shaped URL needs ``scipy``.

    ``h5netcdf`` only reads netCDF4/HDF5, so the auto-detected default fails on a
    classic-format file no matter the transport. Before the fix, passing
    ``engine`` through ``reader_kwargs`` collided with the ``engine=`` already
    baked into ``_reader_for``'s call and raised
    ``TypeError: got multiple values for keyword argument 'engine'``.
    """
    classic = tmp_path / "classic.nc"
    xr.Dataset({"chlor_a": (("lat", "lon"), np.ones((4, 5)))}).to_netcdf(
        classic, format="NETCDF3_CLASSIC"
    )
    url = "file://" + str(classic)

    cat = new_catalog()
    reader = add_source(
        cat, "classic", url, reader_kwargs={"engine": "scipy"}, probe=False
    )

    assert reader.kwargs["engine"] == "scipy"
    ds = cat["classic"].read()
    assert float(ds.chlor_a.isel(lat=0, lon=0)) == 1.0


# ------------------------------------------------------------- container formats

# "NetCDF" is two unrelated formats sharing one extension: netCDF-4 is HDF5, netCDF-3
# is not. ROMS routinely writes netCDF-4 output beside a netCDF-3 grid file, so a
# single kerchunk store needs both readers. Using HDFParser on a netCDF-3 file fails
# with h5py's "file signature not found", which names neither the file nor the reason.


def _roms_like(path, fmt, value=1.0, t0=0.0):
    """One output file holding two half-daily records starting at ``t0``.

    ``t0`` matters whenever several of these are concatenated: real output files
    continue the series rather than restarting it, and make_kerchunk now warns about
    an axis that does not strictly increase.
    """
    xr.Dataset(
        {"NO3": (("ocean_time", "eta_rho", "xi_rho"), np.full((2, 4, 5), value))},
        coords={"ocean_time": ("ocean_time", [t0, t0 + 43200.0], {"units": "second"})},
    ).to_netcdf(path, format=fmt)
    return path


def _grid(path, fmt):
    xr.Dataset(
        {
            "lon_rho": (
                ("eta_rho", "xi_rho"),
                np.linspace(-160, -140, 20).reshape(4, 5),
            ),
            "lat_rho": (("eta_rho", "xi_rho"), np.linspace(50, 60, 20).reshape(4, 5)),
            "h": (("eta_rho", "xi_rho"), np.full((4, 5), 100.0)),
        }
    ).to_netcdf(path, format=fmt)
    return path


def test_the_container_format_is_sniffed_not_assumed(tmp_path):
    """``.nc`` says nothing about which of the two formats is inside."""
    from ocean_metrics.build import _file_format

    assert _file_format(_roms_like(tmp_path / "n4.nc", "NETCDF4")) == "hdf5"
    assert _file_format(_roms_like(tmp_path / "n3.nc", "NETCDF3_CLASSIC")) == "netcdf3"
    assert _file_format(_roms_like(tmp_path / "n3b.nc", "NETCDF3_64BIT")) == "netcdf3"
    assert _file_format(tmp_path / "does_not_exist.nc") is None


def test_a_netcdf3_grid_merges_into_netcdf4_output(tmp_path):
    """The real ROMS combination, and the one that used to raise OSError."""
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"out.{i}.nc", "NETCDF4", value=i + 1, t0=i * 86400.0)
        for i in range(2)
    ]
    grid = _grid(tmp_path / "grid.nc", "NETCDF3_CLASSIC")

    out = make_kerchunk(files, out=tmp_path / "refs.json", grid=grid)

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 4
    assert {"lon_rho", "lat_rho", "h"} <= set(ds.variables)
    assert np.allclose(ds.lon_rho.values, xr.open_dataset(grid).lon_rho.values)


@pytest.mark.parametrize(
    ("out_fmt", "grid_fmt"),
    [
        ("NETCDF4", "NETCDF4"),
        ("NETCDF4", "NETCDF3_CLASSIC"),
        ("NETCDF3_CLASSIC", "NETCDF3_CLASSIC"),
        ("NETCDF3_64BIT", "NETCDF4"),
    ],
)
def test_every_format_combination_builds(tmp_path, out_fmt, grid_fmt):
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"o.{i}.nc", out_fmt, t0=i * 86400.0) for i in range(2)
    ]
    out = make_kerchunk(
        files, out=tmp_path / "r.json", grid=_grid(tmp_path / "g.nc", grid_fmt)
    )

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 4
    assert "h" in ds.variables


def _cdf5(path):
    """Write a CDF-5 file — netCDF-3's 64-bit-data variant (``ncdump -k``: cdf5)."""
    from netCDF4 import Dataset

    nc = Dataset(path, "w", format="NETCDF3_64BIT_DATA")
    nc.createDimension("eta_rho", 4)
    nc.createDimension("xi_rho", 5)
    nc.createVariable("h", "f8", ("eta_rho", "xi_rho"))[:] = np.full((4, 5), 100.0)
    nc.close()
    return path


def test_cdf5_is_distinguished_from_other_netcdf3(tmp_path):
    from ocean_metrics.build import _file_format

    assert _file_format(_cdf5(tmp_path / "c5.nc")) == "cdf5"
    assert _file_format(_roms_like(tmp_path / "c1.nc", "NETCDF3_CLASSIC")) == "netcdf3"


def _reads_cdf5():
    from ocean_metrics.build import _netcdf3_reads_cdf5

    return _netcdf3_reads_cdf5()


@pytest.mark.skipif(_reads_cdf5(), reason="this virtualizarr's parser reads CDF-5")
def test_cdf5_is_refused_with_the_conversion_command(tmp_path):
    """The kerchunk-backed NetCDF3Parser is scipy-backed, and scipy reads CDF-1/2 only.

    Left to itself it dies with ``IndexError: index 0 is out of bounds`` inside scipy,
    which names neither the file nor the format. A real ROMS grid file hit this.
    """
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"o.{i}.nc", "NETCDF4", t0=i * 86400.0) for i in range(2)
    ]

    with pytest.raises(ValueError, match=r"CDF-5.*cannot kerchunk") as excinfo:
        make_kerchunk(files, out=tmp_path / "r.json", grid=_cdf5(tmp_path / "g.nc"))

    assert "nccopy -k netCDF-4" in str(excinfo.value), (
        "the error must say how to fix it"
    )


@pytest.mark.skipif(
    not _reads_cdf5(), reason="needs virtualizarr's native netCDF3 parser"
)
def test_cdf5_grid_values_survive_the_reference(tmp_path):
    """A CDF-5 grid must come back bit-identical, not merely build without raising.

    The parser's whole job is byte offsets, and a wrong offset does not raise — it
    returns plausible-looking numbers from the wrong part of the file. So this asserts
    values against what the C library reads from the same file, not just that a
    reference was produced.
    """
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"o.{i}.nc", "NETCDF4", t0=i * 86400.0) for i in range(2)
    ]
    grid = _cdf5(tmp_path / "g.nc")

    out = make_kerchunk(files, out=tmp_path / "r.json", grid=grid)

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    expected = xr.open_dataset(grid, engine="netcdf4")
    assert ds.h.dtype == expected.h.dtype
    np.testing.assert_array_equal(ds.h.values, expected.h.values)


# --------------------------------------------------- disordered concat axis

# `combine="nested"` joins in the order given and checks nothing, so globbing two
# output streams into one call yields an axis that runs forward, jumps back, and runs
# forward again — and the store reads back without complaint. The real case mixed ROMS
# `cdr` averages with `rst` restarts: the restarts hold two records each, and their
# second one repeated a cdr timestamp exactly. Averages and instantaneous snapshots
# then share a coordinate, which no later reader can untangle.


def test_a_well_ordered_series_says_nothing(tmp_path):
    """The warning is worthless if the ordinary multi-file build also trips it."""
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"o.{i}.nc", "NETCDF4", t0=i * 86400.0) for i in range(3)
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        make_kerchunk(files, out=tmp_path / "r.json")

    assert not [w for w in caught if "not strictly increasing" in str(w.message)]


def test_two_streams_in_one_reference_are_warned_about(tmp_path):
    """The cdr + rst shape: a second stream repeating the first stream's times.

    ``keep="all"`` here, deliberately: it is the one setting that still leaves the
    disorder untouched to check, since the default ``"unique"`` would otherwise
    collapse these particular duplicates (the fixture gives every file the same
    placeholder value, so nothing here disagrees for it to raise over) before this
    test ever gets to see them.
    """
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"cdr.{i}.nc", "NETCDF4", t0=i * 86400.0)
        for i in range(2)
    ]
    files += [
        _roms_like(tmp_path / f"rst.{i}.nc", "NETCDF4", t0=i * 86400.0)
        for i in range(2)
    ]

    with pytest.warns(UserWarning, match="not strictly increasing") as caught:
        out = make_kerchunk(files, out=tmp_path / "r.json", keep="all")

    message = str(caught[0].message)
    assert "ocean_time" in message, "the offending variable must be named"
    assert "4 files" in message
    assert "one reference per stream" in message, "say what to do about it"

    # Warned about, not repaired: every record is still there, in file order.
    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 8


def test_last_is_the_default_and_collapses_identical_duplicates(tmp_path):
    """The same cdr + rst shape, but under the new default: collapsed, not kept.

    Every file here carries the same placeholder value, so the duplicates truly
    agree and ``keep="last"`` (the default) collapses them quietly.
    """
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"cdr.{i}.nc", "NETCDF4", t0=i * 86400.0)
        for i in range(2)
    ]
    files += [
        _roms_like(tmp_path / f"rst.{i}.nc", "NETCDF4", t0=i * 86400.0)
        for i in range(2)
    ]

    with pytest.warns(UserWarning, match="repeated a timestamp"):
        out = make_kerchunk(files, out=tmp_path / "r.json")

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 4
    assert list(ds.ocean_time.values) == sorted(ds.ocean_time.values)


def test_last_collapses_a_genuine_disagreement_with_a_loud_warning(tmp_path):
    """A rerun that is not bit-reproducible: same stamp, different values.

    The default must not block a legitimate rerun the way ``keep="unique"``
    would -- it keeps the last-globbed (newer) record and says loudly that the
    two disagreed, rather than raising or staying silent.
    """
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / "cdr.nc", "NETCDF4", value=1.0, t0=0.0),
        _roms_like(tmp_path / "rst.nc", "NETCDF4", value=999.0, t0=0.0),
    ]

    # The disorder warning fires first (unconditionally, before dedup runs), so
    # the DISAGREE warning this test cares about is not necessarily caught[0].
    with pytest.warns(UserWarning, match="DISAGREE") as caught:
        out = make_kerchunk(files, out=tmp_path / "r.json")

    message = next(str(w.message) for w in caught if "DISAGREE" in str(w.message))
    assert "NO3" in message
    assert "cdr.nc" in message and "rst.nc" in message
    assert "build_kerchunk" in message, "say what to do about it"
    assert "keep='unique'" in message, "say how to get strict behavior instead"

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert float(ds.NO3.isel(ocean_time=0, eta_rho=0, xi_rho=0)) == 999.0, (
        "the last-globbed (rst) record must win"
    )


def test_first_keeps_the_earlier_globbed_record(tmp_path):
    """The mirror of the default: ``keep="first"`` keeps cdr's value, not rst's."""
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / "cdr.nc", "NETCDF4", value=1.0, t0=0.0),
        _roms_like(tmp_path / "rst.nc", "NETCDF4", value=999.0, t0=0.0),
    ]

    with pytest.warns(UserWarning, match="DISAGREE"):
        out = make_kerchunk(files, out=tmp_path / "r.json", keep="first")

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert float(ds.NO3.isel(ocean_time=0, eta_rho=0, xi_rho=0)) == 1.0, (
        "the first-globbed (cdr) record must win"
    )


def test_unique_raises_when_duplicates_actually_disagree(tmp_path):
    """The strict opt-in: refuse to guess, rather than pick a winner.

    Byte length alone cannot tell this apart from a genuine restart repeat (an
    uncompressed chunk's size is fixed by shape/dtype, not content) -- this is
    exactly why the values themselves are read back and compared.
    """
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / "cdr.nc", "NETCDF4", value=1.0, t0=0.0),
        _roms_like(tmp_path / "rst.nc", "NETCDF4", value=999.0, t0=0.0),
    ]

    with pytest.raises(ValueError, match="disagree") as excinfo:
        make_kerchunk(files, out=tmp_path / "r.json", keep="unique")

    message = str(excinfo.value)
    assert "NO3" in message
    assert "cdr.nc" in message and "rst.nc" in message
    assert "build_kerchunk" in message, "say what to do about it"


def test_a_clean_series_is_left_alone_under_every_dedup_mode(tmp_path):
    """No repeats -> no warning, no change -- dedup costs nothing here."""
    from ocean_metrics.build import make_kerchunk

    for keep in ("last", "first", "unique"):
        files = [
            _roms_like(tmp_path / f"o.{keep}.{i}.nc", "NETCDF4", t0=i * 86400.0)
            for i in range(3)
        ]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = make_kerchunk(files, out=tmp_path / f"r_{keep}.json", keep=keep)

        assert not caught, f"keep={keep!r} warned on a clean series"

        ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
        assert ds.sizes["ocean_time"] == 6


def test_the_warning_names_a_date_not_a_raw_roms_time(tmp_path):
    """ROMS times are seconds since an epoch stated only in the long_name.

    "first at index 4 (410313150.0)" tells you nothing about *when* the axis doubled
    back, which is the one thing you need to identify the offending stream.
    """
    from ocean_metrics.build import make_kerchunk

    def roms_times(path, times):
        xr.Dataset(
            {"NO3": (("ocean_time", "eta_rho", "xi_rho"), np.ones((2, 4, 5)))},
            coords={
                "ocean_time": (
                    "ocean_time",
                    times,
                    {"units": "second", "long_name": "Time since 2000/01/01"},
                )
            },
        ).to_netcdf(path)
        return path

    day = 86400.0
    files = [
        roms_times(tmp_path / "a.nc", [0.0, day]),
        roms_times(tmp_path / "b.nc", [0.0, day]),
    ]

    with pytest.warns(UserWarning, match="not strictly increasing") as caught:
        make_kerchunk(files, out=tmp_path / "r.json")

    assert "2000-01-01T00:00:00" in str(caught[0].message)


# --------------------------------------------------------- keep="latest-per-file"

# A ROMS restart file writes more than one time record (typically two), and under
# cycling restarts (LcycleRST) the newest record is not always written to the last
# slot. Records carry distinct *values* here, not just distinct times, so a test that
# reads back the wrong record is caught, not just one that reads back the wrong count.


def _roms_restart_like(path, fmt, records):
    """A restart file with ``records`` as ``[(time, value), ...]``, one per record."""
    times, values = zip(*records)
    data = np.stack([np.full((4, 5), v) for v in values])
    xr.Dataset(
        {"NO3": (("ocean_time", "eta_rho", "xi_rho"), data)},
        coords={"ocean_time": ("ocean_time", list(times), {"units": "second"})},
    ).to_netcdf(path, format=fmt)
    return path


def test_keep_latest_per_file_drops_the_earlier_record(tmp_path):
    """Two two-record restart files -> one kept record each, from the latest time."""
    from ocean_metrics.build import make_kerchunk

    day = 86400.0
    files = [
        _roms_restart_like(
            tmp_path / f"rst.{i}.nc",
            "NETCDF4",
            [(i * day, 10 * i + 1), (i * day + 43200.0, 10 * i + 2)],
        )
        for i in range(2)
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = make_kerchunk(files, out=tmp_path / "r.json", keep="latest-per-file")

    assert not [w for w in caught if "not strictly increasing" in str(w.message)]

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 2
    assert list(ds.ocean_time.values) == [43200.0, 129600.0]
    assert list(ds.NO3.isel(eta_rho=0, xi_rho=0).values) == [2.0, 12.0]


def test_keep_latest_per_file_uses_the_time_value_not_the_last_slot(tmp_path):
    """Cycling restarts can write the newest record to any slot, not just the last."""
    from ocean_metrics.build import make_kerchunk

    files = [
        # the newer record (later time, value 2) sits in slot 0 here, not slot 1
        _roms_restart_like(tmp_path / "rst.0.nc", "NETCDF4", [(43200.0, 2), (0.0, 1)]),
        _roms_restart_like(
            tmp_path / "rst.1.nc", "NETCDF4", [(86400.0, 3), (129600.0, 4)]
        ),
    ]

    out = make_kerchunk(files, out=tmp_path / "r.json", keep="latest-per-file")

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert list(ds.ocean_time.values) == [43200.0, 129600.0]
    assert list(ds.NO3.isel(eta_rho=0, xi_rho=0).values) == [2.0, 4.0]


def test_keep_latest_per_file_works_on_netcdf3(tmp_path):
    """The classic ROMS restart format, not just netCDF-4."""
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_restart_like(
            tmp_path / f"rst.{i}.nc",
            "NETCDF3_64BIT",
            [(i * 86400.0, 10 * i + 1), (i * 86400.0 + 43200.0, 10 * i + 2)],
        )
        for i in range(2)
    ]

    out = make_kerchunk(files, out=tmp_path / "r.json", keep="latest-per-file")

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 2
    assert list(ds.NO3.isel(eta_rho=0, xi_rho=0).values) == [2.0, 12.0]


def test_keep_latest_per_file_also_collapses_a_between_file_repeat(tmp_path):
    """'latest-per-file' only removes within-file duplication, not between-file.

    The between-file kind (a restart re-covering time the previous one already
    wrote) still goes through the default cross-file dedup, since only
    ``keep="all"`` opts out of it.
    """
    from ocean_metrics.build import make_kerchunk

    files = [
        # kept record here (latest in the file) is (43200.0, 2)
        _roms_restart_like(tmp_path / "rst.0.nc", "NETCDF4", [(0.0, 1), (43200.0, 2)]),
        # restarted from 43200.0, so its own kept record repeats it -- same value
        _roms_restart_like(
            tmp_path / "rst.1.nc", "NETCDF4", [(43200.0, 2), (86400.0, 3)]
        ),
    ]

    out = make_kerchunk(files, out=tmp_path / "r.json", keep="latest-per-file")

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 2
    assert list(ds.ocean_time.values) == [43200.0, 86400.0]


def test_keep_latest_per_file_via_build_kerchunk(tmp_path):
    """The stream-dict wrapper forwards keep= like any other kerchunk kwarg."""
    from ocean_metrics.build import build_kerchunk

    for i in range(2):
        _roms_restart_like(
            tmp_path / f"rst.{i}.nc",
            "NETCDF4",
            [(i * 86400.0, 10 * i + 1), (i * 86400.0 + 43200.0, 10 * i + 2)],
        )

    refs = build_kerchunk(
        {"GOM_rst": "rst.*.nc"},
        root=tmp_path,
        out_dir=tmp_path / "refs",
        keep="latest-per-file",
    )

    ds = xr.open_dataset(
        str(refs["GOM_rst"]),
        engine="kerchunk",
        chunks={},
        decode_times=False,
        storage_options={"remote_protocol": "file"},
    )
    assert ds.sizes["ocean_time"] == 2


def test_an_unrecognized_keep_value_is_rejected(tmp_path):
    from ocean_metrics.build import make_kerchunk

    files = [_roms_like(tmp_path / "o.nc", "NETCDF4")]

    with pytest.raises(ValueError, match="keep"):
        make_kerchunk(files, out=tmp_path / "r.json", keep="every-other")


# ------------------------------------------------------------- tilde expansion

# Path("~/x") keeps the tilde literally. obstore then reports "Unable to canonicalize
# filesystem root: ~/...", which does not hint that the path merely needed expanding.
# `root` and `out_dir` were already expanded; `grid` was not, so it was the one
# argument of the three that rejected a perfectly ordinary "~/..." path.


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """Point HOME at a temp dir, so ``~`` resolves somewhere assertable."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return tmp_path


def test_file_format_expands_tilde(fake_home):
    """A None here would silently downgrade format detection to the HDF default."""
    from ocean_metrics.build import _file_format

    _roms_like(fake_home / "f.nc", "NETCDF4")
    assert _file_format("~/f.nc") == "hdf5"


def test_store_for_expands_tilde(fake_home):
    from ocean_metrics.build import _store_for

    _roms_like(fake_home / "f.nc", "NETCDF4")
    url, _store = _store_for("~/f.nc")
    assert "~" not in url
    assert str(fake_home) in url


def test_build_kerchunk_accepts_tilde_for_every_path(fake_home):
    """root, grid and out_dir all take ``~`` — grid used to be the odd one out."""
    from ocean_metrics.build import build_kerchunk

    (fake_home / "runs").mkdir()
    for i in range(2):
        _roms_like(
            fake_home / "runs" / f"o.{i}.nc", "NETCDF4", value=i + 1, t0=i * 86400.0
        )
    _grid(fake_home / "grid.nc", "NETCDF4")

    # Building at all is the assertion: before the fix this raised obstore's
    # "Unable to canonicalize filesystem root: ~/grid.nc".
    refs = build_kerchunk(
        {"dev": "runs/o.*.nc"},
        root="~/",
        grid="~/grid.nc",
        out_dir="~/refs/",
    )

    built = refs["dev"]
    assert "~" not in str(built)
    assert built.exists()
    assert built.is_relative_to(fake_home / "refs")


def test_build_kerchunk_resolves_relative_paths_against_cwd(tmp_path, monkeypatch):
    """A relative grid reached obstore as ``file://grid.nc``, an empty store root."""
    from ocean_metrics.build import build_kerchunk

    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    for i in range(2):
        _roms_like(
            tmp_path / "runs" / f"o.{i}.nc", "NETCDF4", value=i + 1, t0=i * 86400.0
        )
    _grid(tmp_path / "grid.nc", "NETCDF4")

    # No root=, so the output globs are relative too. Building at all is the
    # assertion; no parquet read-back, for the reason given in the tilde test above.
    refs = build_kerchunk({"dev": "runs/o.*.nc"}, grid="grid.nc", out_dir="refs")

    built = refs["dev"]
    assert built.is_absolute()
    assert built.exists()
    assert built.is_relative_to(tmp_path / "refs")


def test_store_for_anchors_a_relative_path_to_the_cwd(tmp_path, monkeypatch):
    from ocean_metrics.build import _store_for

    monkeypatch.chdir(tmp_path)
    _grid(tmp_path / "grid.nc", "NETCDF4")
    url, _ = _store_for("grid.nc")
    assert url == f"file://{tmp_path / 'grid.nc'}"


# ------------------------------------------------------- missing local files
#
# obstore blames the *parent directory* for a missing file ("Unable to canonicalize
# filesystem root: /home/someone/input-data"), so a grid path copied from another
# machine looked like a broken store rather than an absent file.


def test_store_for_names_the_missing_file(tmp_path):
    from ocean_metrics.build import _store_for

    with pytest.raises(FileNotFoundError, match=r"no such file: .*absent\.nc"):
        _store_for(tmp_path / "absent.nc")


def test_build_kerchunk_rejects_a_missing_grid_before_opening_output(tmp_path):
    """A months-long run should not be virtualized only to trip over the grid path."""
    from ocean_metrics.build import build_kerchunk

    (tmp_path / "runs").mkdir()
    for i in range(2):
        _roms_like(
            tmp_path / "runs" / f"o.{i}.nc", "NETCDF4", value=i + 1, t0=i * 86400.0
        )

    with pytest.raises(FileNotFoundError, match="grid file does not exist"):
        build_kerchunk(
            {"dev": "runs/o.*.nc"},
            root=tmp_path,
            grid="/home/someone-else/input-data/grid.nc",
            out_dir=tmp_path / "refs",
        )


# ------------------------------------------------------ skipping unfinished files
#
# A file still being written by a live model run typically looks either empty
# (created but nothing flushed yet) or truncated (the header promises more bytes
# than have landed on disk) -- both are what h5py raises on for real, not a
# simulation of the failure mode.


def test_a_truncated_file_is_skipped_with_a_warning(tmp_path):
    """The build succeeds from whatever's readable, naming what it skipped."""
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"his.{i}.nc", "NETCDF4", t0=i * 86400.0)
        for i in range(2)
    ]
    bad = _roms_like(tmp_path / "his.2.nc", "NETCDF4", t0=2 * 86400.0)
    data = bad.read_bytes()
    bad.write_bytes(data[: len(data) // 2])
    files.append(bad)

    with pytest.warns(UserWarning, match="his.2.nc"):
        out = make_kerchunk(files, out=tmp_path / "r.json")

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 4  # the two intact files, 2 records each


def test_an_empty_file_is_skipped_with_a_warning(tmp_path):
    """A file created but not yet written to (0 bytes) is the same kind of gap."""
    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"his.{i}.nc", "NETCDF4", t0=i * 86400.0)
        for i in range(2)
    ]
    files.append(tmp_path / "his.2.nc")
    files[-1].touch()

    with pytest.warns(UserWarning, match="empty"):
        out = make_kerchunk(files, out=tmp_path / "r.json")

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 4


def test_min_age_also_excludes_recently_modified_files(tmp_path):
    """min_age=0 (default) only rules out files that fail to open.

    Raising it is the stricter guard for a model that doesn't flush mid-record.
    """
    import os
    import time

    from ocean_metrics.build import make_kerchunk

    files = [
        _roms_like(tmp_path / f"his.{i}.nc", "NETCDF4", t0=i * 86400.0)
        for i in range(3)
    ]
    old = time.time() - 3600
    for p in files[:2]:
        os.utime(p, (old, old))

    out = make_kerchunk(files, out=tmp_path / "r_default.json")
    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 6  # nothing excluded by age alone

    with pytest.warns(UserWarning, match="min_age"):
        out = make_kerchunk(files, out=tmp_path / "r_strict.json", min_age=600)
    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 4  # the untouched (newest) file excluded


def test_every_matched_file_looking_unfinished_raises(tmp_path):
    """Distinct from 'no files matched' -- name that every match is unfinished."""
    (tmp_path / "his.0.nc").touch()
    with pytest.raises(FileNotFoundError, match="unfinished"):
        build_kerchunk({"his": "his.*.nc"}, root=tmp_path, out_dir=tmp_path / "refs")


def test_the_grid_file_is_never_probed_for_unfinished(tmp_path):
    """The unfinished-file skip applies only to the stream's own files, not ``grid=``.

    A broken grid is a real error the caller needs to see, not something to
    silently drop.
    """
    from ocean_metrics.build import make_kerchunk

    his = _roms_like(tmp_path / "his.0.nc", "NETCDF4")
    bad_grid = _grid(tmp_path / "grid.nc", "NETCDF4")
    data = bad_grid.read_bytes()
    bad_grid.write_bytes(data[: len(data) // 2])

    # h5py's own message, surfacing unchanged -- proof the grid file was actually
    # opened (and failed there) rather than silently dropped by the unfinished-file
    # filter, which never even looks at bytes beyond a magic-number sniff for it.
    with pytest.raises(OSError, match="truncated file"):
        make_kerchunk(files=[his], out=tmp_path / "r.json", grid=bad_grid)


# ---------------------------------------------- _netcdf3_expected_size (CDF-1/2/5)
#
# netCDF-3-family files keep no on-disk field recording their true size the way HDF5
# does -- opening one with netCDF4, or even reading a variable's full data back,
# raises nothing for a truncated file; the missing tail just reads as zeros. These
# check the header-derived size computation directly against real
# netCDF4-python-written files (the same three classic-format versions ROMS or its
# grid file can use), byte-for-byte, before trusting it inside _unfinished_reason.


def _classic_nc(path, fmt, *, lone=False, fixed_only=False, nrec=4, attrs=True, t0=0.0):
    """Write a classic-format file exercising fixed vars, record vars, and padding.

    ``eta_rho``/``xi_rho`` = 3x5 = 15 elements, chosen so an ``i2`` slab (30 bytes)
    needs padding (to 32) and an ``i1`` slab (15 bytes) does too (to 16) -- both
    exercise ceil-to-4 rounding, and ``lone`` isolates netCDF-C's one exception to it
    (a single record variable is packed with no per-record padding at all). ``t0``
    matters when several of these are concatenated: real output files continue the
    series rather than restarting it (see ``_roms_like``'s own note on this).
    """
    from netCDF4 import Dataset

    nc = Dataset(path, "w", format=fmt)
    if attrs:
        nc.setncattr("title", "test file")
        nc.setncattr("version", 1.5)
    if not fixed_only:
        nc.createDimension("ocean_time", None)
    nc.createDimension("eta_rho", 3)
    nc.createDimension("xi_rho", 5)
    if lone:
        v = nc.createVariable("flag", "i2", ("ocean_time", "eta_rho", "xi_rho"))
        for i in range(nrec):
            v[i] = i
        nc.close()
        return path
    h = nc.createVariable("h", "f8", ("eta_rho", "xi_rho"))
    if attrs:
        h.setncattr("units", "m")
        h.setncattr("scale_factor", 2.0)
    h[:] = 100.0
    nc.createVariable("mask", "i2", ("eta_rho", "xi_rho"))[:] = 1
    if fixed_only:
        nc.close()
        return path
    t = nc.createVariable("ocean_time", "f8", ("ocean_time",))
    n = nc.createVariable("NO3", "f8", ("ocean_time", "eta_rho", "xi_rho"))
    f = nc.createVariable("flag", "i1", ("ocean_time", "eta_rho", "xi_rho"))
    for i in range(nrec):
        t[i] = t0 + i * 43200.0
        n[i] = float(i + 1)
        f[i] = i
    nc.close()
    return path


_CLASSIC_FORMATS = ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"]


@pytest.mark.parametrize("fmt", _CLASSIC_FORMATS)
@pytest.mark.parametrize(
    "kind, kw",
    [
        ("mixed", {}),
        ("mixed-no-attrs", {"attrs": False}),
        ("lone-record-var", {"lone": True}),
        ("fixed-only", {"fixed_only": True}),
        ("zero-records", {"nrec": 0}),
    ],
)
def test_expected_size_matches_a_finished_file(tmp_path, fmt, kind, kw):
    from ocean_metrics.build import _netcdf3_expected_size

    path = _classic_nc(tmp_path / f"{fmt}_{kind}.nc", fmt, **kw)
    assert _netcdf3_expected_size(path) == path.stat().st_size


@pytest.mark.parametrize("fmt", _CLASSIC_FORMATS)
@pytest.mark.parametrize("cut", [8, 40, 80, 160, 168])
def test_a_truncated_data_section_is_caught(tmp_path, fmt, cut):
    """The exact cuts a real ``netCDF4.Dataset`` open lets through silently.

    Runs across a lone-record-var's own unpadded layout too.
    """
    from ocean_metrics.build import _unfinished_reason

    path = _classic_nc(tmp_path / f"{fmt}.nc", fmt)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) - cut])

    reason = _unfinished_reason(path, min_age=0.0, now=0.0)
    assert reason is not None and "truncated netCDF-3" in reason


def test_a_header_region_cut_is_caught(tmp_path):
    """A short header always raises, unlike the netCDF4-open check this replaces.

    The parser demands every structural field be fully present, no exceptions.
    """
    from ocean_metrics.build import _unfinished_reason

    path = _classic_nc(tmp_path / "g.nc", "NETCDF3_64BIT_DATA")
    data = path.read_bytes()
    path.write_bytes(data[:100])  # well inside the header

    reason = _unfinished_reason(path, min_age=0.0, now=0.0)
    assert reason is not None and "unreadable netCDF-3 header" in reason


def test_extra_trailing_bytes_are_not_flagged(tmp_path):
    """A new record being appended (numrecs not yet bumped) is not a broken file."""
    from ocean_metrics.build import _unfinished_reason

    path = _classic_nc(tmp_path / "g.nc", "NETCDF3_64BIT_DATA")
    path.write_bytes(path.read_bytes() + b"\x00" * 100)

    assert _unfinished_reason(path, min_age=0.0, now=0.0) is None


def test_the_streaming_numrecs_sentinel_is_not_flagged(tmp_path):
    """``numrecs`` with every bit set means "unknown, streaming".

    Nothing to size the record section against, so this can't call the file
    truncated either way.
    """
    import struct

    from ocean_metrics.build import _unfinished_reason

    path = _classic_nc(tmp_path / "g.nc", "NETCDF3_64BIT_DATA")
    data = bytearray(path.read_bytes())
    data[4:12] = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF)  # numrecs, 8 bytes for CDF-5
    path.write_bytes(data)

    assert _unfinished_reason(path, min_age=0.0, now=0.0) is None


def test_a_truncated_file_with_no_record_dimension_is_caught(tmp_path):
    """The grid-file shape: fixed variables only, no unlimited dimension at all."""
    from ocean_metrics.build import _unfinished_reason

    path = _classic_nc(tmp_path / "g.nc", "NETCDF3_64BIT_DATA", fixed_only=True)
    path.write_bytes(path.read_bytes()[:-8])

    reason = _unfinished_reason(path, min_age=0.0, now=0.0)
    assert reason is not None and "truncated netCDF-3" in reason


def test_a_truncated_classic_file_is_skipped_via_make_kerchunk(tmp_path):
    """End to end: readable by the scipy-backed parser this virtualizarr ships with."""
    from ocean_metrics.build import make_kerchunk

    good = [
        _classic_nc(tmp_path / f"o.{i}.nc", "NETCDF3_CLASSIC", nrec=2, t0=i * 86400.0)
        for i in range(2)
    ]
    bad = _classic_nc(tmp_path / "o.2.nc", "NETCDF3_CLASSIC", nrec=2, t0=2 * 86400.0)
    bad.write_bytes(bad.read_bytes()[:-40])

    with pytest.warns(UserWarning, match="o.2.nc"):
        out = make_kerchunk([*good, bad], out=tmp_path / "r.json")

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 4  # the two intact files only


@pytest.mark.skipif(
    not _reads_cdf5(), reason="needs virtualizarr's native netCDF3 parser"
)
def test_a_truncated_cdf5_file_is_skipped_via_make_kerchunk(tmp_path):
    """The user's actual case: ROMS output written as CDF-5."""
    from ocean_metrics.build import make_kerchunk

    good = [
        _classic_nc(
            tmp_path / f"o.{i}.nc", "NETCDF3_64BIT_DATA", nrec=2, t0=i * 86400.0
        )
        for i in range(2)
    ]
    bad = _classic_nc(tmp_path / "o.2.nc", "NETCDF3_64BIT_DATA", nrec=2, t0=2 * 86400.0)
    bad.write_bytes(bad.read_bytes()[:-40])

    with pytest.warns(UserWarning, match="o.2.nc"):
        out = make_kerchunk([*good, bad], out=tmp_path / "r.json")

    ds = xr.open_dataset(str(out), engine="kerchunk", chunks={}, decode_times=False)
    assert ds.sizes["ocean_time"] == 4  # the two intact files only


# --------------------------------------------------------------- discover_opendap_files
#
# The two THREDDS families place data differently: a true THREDDS Data Server (TDS,
# e.g. NCEI) catalogs under /catalog/ but serves data under a separate OPeNDAP
# service base, marking each leaf with a urlPath attribute; Hyrax (e.g. NASA
# oceandata) serves catalog.xml alongside the data and its leaves carry no urlPath.
# Both shapes are canned here so neither can silently regress.

TDS_CATALOG = b"""<?xml version="1.0" encoding="UTF-8"?>
<catalog xmlns="http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0"
         xmlns:xlink="http://www.w3.org/1999/xlink" version="1.2">
  <service name="all" serviceType="compound" base="/thredds-ocean/">
    <service name="dap" serviceType="OPeNDAP" base="/thredds-ocean/dodsC/" />
    <service name="http" serviceType="HTTPServer" base="/thredds-ocean/fileServer/" />
  </service>
  <dataset name="DATA/WHOTS/">
    <dataset name="OS_WHOTS_2024_R_M-1.nc"
             urlPath="ndbc/oceansites/DATA/WHOTS/OS_WHOTS_2024_R_M-1.nc">
      <dataSize units="Kbytes">392.7</dataSize>
    </dataset>
    <dataset name="readme.txt" urlPath="ndbc/oceansites/DATA/WHOTS/readme.txt">
      <dataSize units="Kbytes">1.0</dataSize>
    </dataset>
    <catalogRef xlink:href="sub/catalog.xml" xlink:title="sub" name="" />
  </dataset>
</catalog>"""

TDS_SUBCATALOG = b"""<?xml version="1.0" encoding="UTF-8"?>
<catalog xmlns="http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0"
         xmlns:xlink="http://www.w3.org/1999/xlink" version="1.2">
  <service name="dap" serviceType="OPeNDAP" base="/thredds-ocean/dodsC/" />
  <dataset name="sub/">
    <dataset name="OS_WHOTS_2023_R_M-1.nc"
             urlPath="ndbc/oceansites/DATA/WHOTS/sub/OS_WHOTS_2023_R_M-1.nc">
      <dataSize units="Kbytes">100.0</dataSize>
    </dataset>
  </dataset>
</catalog>"""

HYRAX_CATALOG = b"""<?xml version="1.0" encoding="UTF-8"?>
<thredds:catalog xmlns:thredds="http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0"
                 xmlns:xlink="http://www.w3.org/1999/xlink">
  <thredds:service name="dap" serviceType="OPeNDAP" base="/opendap/hyrax"/>
  <thredds:dataset name="/MODISA/L3SMI/2003/0101">
    <thredds:dataset name="AQUA_MODIS.20030101.L3m.DAY.CHL.chlor_a.9km.nc"
                     ID="/opendap/hyrax/MODISA/L3SMI/2003/0101/AQUA_MODIS.20030101.L3m.DAY.CHL.chlor_a.9km.nc">
      <thredds:dataSize units="bytes">4966941</thredds:dataSize>
      <thredds:access serviceName="dap"
                      urlPath="/MODISA/L3SMI/2003/0101/AQUA_MODIS.20030101.L3m.DAY.CHL.chlor_a.9km.nc"/>
    </thredds:dataset>
  </thredds:dataset>
</thredds:catalog>"""


@pytest.fixture
def fake_thredds(monkeypatch):
    """Serve canned catalog.xml bodies keyed by URL; record what was fetched."""
    import io
    import urllib.request

    pages: dict[str, bytes] = {}
    fetched: list[str] = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(url, timeout=None):
        fetched.append(url)
        if url not in pages:
            raise AssertionError(f"unexpected fetch: {url}")
        return _Resp(pages[url])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return pages, fetched


def test_discover_tds_joins_urlpath_onto_opendap_service(fake_thredds):
    """TDS leaves resolve under /dodsC/, not under the /catalog/ browse path."""
    from ocean_metrics.build import discover_opendap_files

    pages, _ = fake_thredds
    pages[
        "https://www.ncei.noaa.gov/thredds-ocean/catalog/ndbc/oceansites/DATA/WHOTS/catalog.xml"
    ] = TDS_CATALOG

    # The browser URL (catalog.html) is what a person has on hand — pasted as-is.
    urls = discover_opendap_files(
        "https://www.ncei.noaa.gov/thredds-ocean/catalog/ndbc/oceansites/DATA/WHOTS/catalog.html"
    )
    assert urls == [
        "https://www.ncei.noaa.gov/thredds-ocean/dodsC/ndbc/oceansites/DATA/WHOTS/OS_WHOTS_2024_R_M-1.nc"
    ]


def test_discover_tds_recurses_through_catalogref(fake_thredds):
    from ocean_metrics.build import discover_opendap_files

    pages, _ = fake_thredds
    root = "https://www.ncei.noaa.gov/thredds-ocean/catalog/ndbc/oceansites/DATA/WHOTS/"
    pages[root + "catalog.xml"] = TDS_CATALOG
    pages[root + "sub/catalog.xml"] = TDS_SUBCATALOG

    urls = discover_opendap_files(root, recurse=True)
    assert (
        "https://www.ncei.noaa.gov/thredds-ocean/dodsC/ndbc/oceansites/DATA/WHOTS/sub/OS_WHOTS_2023_R_M-1.nc"
        in urls
    )
    assert len(urls) == 2


def test_discover_hyrax_still_joins_directory_with_name(fake_thredds):
    """Hyrax's declared service base is untrustworthy — base+name must survive."""
    from ocean_metrics.build import discover_opendap_files

    pages, _ = fake_thredds
    base = "http://oceandata.sci.gsfc.nasa.gov/opendap/MODISA/L3SMI/2003/0101/"
    pages[base + "catalog.xml"] = HYRAX_CATALOG

    urls = discover_opendap_files(base, pattern="*.chlor_a.9km.nc")
    assert urls == [base + "AQUA_MODIS.20030101.L3m.DAY.CHL.chlor_a.9km.nc"]


# -- add_source: a caller-declared featureType is canonicalized and marked "declared" -


def test_add_source_featuretype_override_is_canonicalized_and_declared(tmp_path):
    """A repeat-visit station has ragged, position-varying rows -- the probe's own
    guess would land on trajectoryProfile. add_source(featureType=...) overrides
    that, and the override should read like any other declared featureType: the
    package's own canonical spelling, and featureType_source: "declared" rather
    than the stale "inferred" the probe's guess left behind.
    """
    from intake.readers import datatypes, readers

    csv = tmp_path / "station.csv"
    csv.write_text(
        "time,depth (m),lon,lat,Temperature (degC)\n"
        "2024-01-01,1,-21.987,64.2638,8.1\n"
        "2024-01-01,10,-21.988,64.2638,7.9\n"
        "2024-02-01,5,-21.9895,64.2638,8.3\n"
    )
    reader = readers.PandasCSV(datatypes.CSV(url=str(csv)))
    cat = new_catalog(title="t")
    add_source(
        cat,
        "hvalfjordur",
        reader=reader,
        name_map=None,
        featureType="timeseriesprofile",
    )
    md = cat["hvalfjordur"].metadata
    assert md["featureType"] == "timeSeriesProfile"
    assert md["featureType_source"] == "declared"


# ----------------------------- a caller's ``units`` map stamps a gridded source's attrs

EAST = "eastward_sea_water_velocity"
CRAVATTE_LON = 189.5


def _cravatte_like(path, *, unit_attr="unit"):
    """Write a tiny file shaped like a Cravatte et al. (2017) mean ADCP section.

    The file is already a longitude-band mean, so it is a bare (DEPTH, LATI) grid with
    no lon and no time -- and its velocity variables spell their units ``unit: "cm/s"``,
    not ``units``, which nothing in the read path looks at. ``value = depth + lat``
    (cm/s) makes every cell tell which one it is. ``U_SADCPD`` is the variable the
    catalog entry gives a standard name; ``U_SADCP`` is left unnamed.
    """
    depth = np.array([50.0, 100.0, 200.0])
    lat = np.arange(-4.0, 5.0, 2.0)
    values = depth[:, None] + lat[None, :]
    attrs = {"long_name": "Zonal velocity from all SADCP data", unit_attr: "cm/s"}
    xr.Dataset(
        {
            "U_SADCP": (("DEPTH", "LATI"), values, attrs),
            "U_SADCPD": (("DEPTH", "LATI"), values + 0.5, attrs),
        },
        coords={
            "DEPTH": (
                "DEPTH",
                depth,
                {
                    "units": "meters",
                    "axis": "Z",
                    "positive": "down",
                    "standard_name": "depth",
                },
            ),
            "LATI": (
                "LATI",
                lat,
                {"units": "degrees_north", "axis": "Y", "standard_name": "latitude"},
            ),
        },
    ).to_netcdf(path, format="NETCDF3_CLASSIC")
    return str(path)


def _cravatte_reader(path):
    """The README recipe's reader chain: give the lon-mean file its one longitude."""
    from intake.readers import datatypes, readers

    return readers.XArrayDatasetReader(
        datatypes.NetCDF3(url=path), engine="scipy", chunks={}
    ).expand_dims(lon=[CRAVATTE_LON])


def _build_cravatte(isolated_catalogs, tmp_path, **entry):
    """Catalogue the Cravatte-like file the README way, as ``cravatte``.

    ``featureType: "grid"`` is declared because the probe cannot tell this one from a
    track: lon is a length-1 axis, so positions vary along lat alone, which reads as a
    ``trajectoryProfile`` -- and ``sources.read`` squeezes a non-grid's size-1 lon down
    to a scalar, taking away the axis the slab's ``{"lon": "mean"}`` needs.
    """
    out = build_catalog(
        {
            "cravatte": {
                "reader": _cravatte_reader(_cravatte_like(tmp_path / "cravatte.cdf")),
                "standard_names": {"U_SADCPD": EAST},
                "units": {"U_SADCP": "cm/s", "U_SADCPD": "cm/s"},
                "featureType": "grid",
                "climatology": True,
                "doi": "10.6096/12",
                **entry,
            }
        },
        isolated_catalogs / "cravatte.yaml",
        name_map=None,
    )
    return out


def test_a_units_map_is_saved_with_the_entry_unchanged(isolated_catalogs, tmp_path):
    """``units`` rides through the build like ``climatology`` and ``doi`` do."""
    out = _build_cravatte(isolated_catalogs, tmp_path)
    md = _entry_metadata(out, "cravatte")
    assert md["units"] == {"U_SADCP": "cm/s", "U_SADCPD": "cm/s"}
    assert md["climatology"] is True
    assert md["doi"] == "10.6096/12"


def test_a_units_map_gives_a_gridded_variable_its_units_on_read(
    isolated_catalogs, tmp_path
):
    """A ``unit`` attribute is invisible to the read path; the catalog's map fixes it.

    Keyed by the *original* name and applied before the standard_names rename, so
    ``U_SADCPD`` is both renamed and given its units, and ``U_SADCP`` (which the entry
    does not rename) is stamped too. The reader chain's one longitude comes through as
    a coordinate.
    """
    from ocean_metrics import sources

    _build_cravatte(isolated_catalogs, tmp_path)
    ds = sources.read("cravatte")

    assert EAST in ds and "U_SADCPD" not in ds
    assert ds[EAST].attrs["units"] == "cm/s"
    assert ds["U_SADCP"].attrs["units"] == "cm/s"
    np.testing.assert_allclose(ds["lon"], [CRAVATTE_LON])
    assert ds[EAST].attrs["unit"] == "cm/s"  # the file's own attribute is left alone


def test_a_units_map_overrides_a_wrong_units_attribute_and_skips_absent_names(
    isolated_catalogs, tmp_path
):
    """The catalog is the authority over the file, and an unknown name is ignored."""
    from ocean_metrics import sources

    path = tmp_path / "cravatte.cdf"
    ds = xr.open_dataset(_cravatte_like(path, unit_attr="units")).load()
    ds["U_SADCP"].attrs["units"] = "m/s"  # wrong: the data are cm/s
    ds.close()
    ds.to_netcdf(tmp_path / "wrong.cdf", format="NETCDF3_CLASSIC")
    build_catalog(
        {
            "wrong": {
                "reader": _cravatte_reader(str(tmp_path / "wrong.cdf")),
                "units": {"U_SADCP": "cm/s", "not_a_variable": "K"},
            }
        },
        isolated_catalogs / "wrong.yaml",
        name_map=None,
    )
    out = sources.read("wrong")
    assert out["U_SADCP"].attrs["units"] == "cm/s"
    assert "not_a_variable" not in out
