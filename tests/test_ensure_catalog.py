"""``ensure_catalog``: build a model catalog once, rebuild only when the output changed.

A sidecar next to the catalog records every matched file's size and mtime plus the
build arguments. An unchanged run skips the (slow) kerchunk step; any change rebuilds
and clears cached comparisons, which may have been computed from the old catalog.
"""

import os
import warnings
from pathlib import Path

import intake
import numpy as np
import pytest
import xarray as xr

import ocean_metrics.build as build_mod
from ocean_metrics.build import ensure_catalog, open_reference

STREAMS = {"his": "model_his.*.nc", "bgc": "model_bgc.*.nc"}


def _write(path, var, step):
    """One CF-compliant file holding the single time step ``step``."""
    xr.Dataset(
        {var: (("time", "lat", "lon"), np.full((1, 2, 2), float(step)))},
        coords={
            "time": (
                "time",
                [step],
                {"units": "days since 2000-01-01", "axis": "T"},
            ),
            "lat": [1.0, 2.0],
            "lon": [1.0, 2.0],
        },
    ).to_netcdf(path)


@pytest.fixture
def run(tmp_path):
    """Build a run dir with two streams (his, bgc) of two files each."""
    d = tmp_path / "run"
    d.mkdir()
    for i in range(2):
        _write(d / f"model_his.000{i}.nc", "temp", i)
        _write(d / f"model_bgc.000{i}.nc", "NO3", i)
    return d


@pytest.fixture
def out(tmp_path):
    return tmp_path / "catalogs" / "model.yaml"


@pytest.fixture
def spies(monkeypatch):
    """Count calls to build_kerchunk (calling through) and cache.clear (returns 0)."""
    calls = {"build": 0, "clear": 0}
    real = build_mod.build_kerchunk

    def build_spy(*a, **k):
        calls["build"] += 1
        return real(*a, **k)

    def clear_spy(*a, **k):
        calls["clear"] += 1
        return 0

    monkeypatch.setattr(build_mod, "build_kerchunk", build_spy)
    monkeypatch.setattr("ocean_metrics.cache.clear", clear_spy)
    return calls


def _sidecar(out):
    return Path(str(out) + ".sources.json")


def _bump(path):
    """Move a file's mtime forward without touching its contents."""
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


def _ensure(run, out, **kw):
    return ensure_catalog(STREAMS, out=out, root=run, **kw)


def test_first_call_builds_refs_catalog_and_sidecar(run, out, tmp_path, spies, capsys):
    """The first call has nothing to compare with, so it builds everything."""
    import json

    result = _ensure(run, out)
    assert result == out
    for name in ("his", "bgc"):
        assert (tmp_path / "refs" / "model" / f"{name}.parquet").exists()
    assert {e for e in intake.from_yaml_file(str(out))} >= {"his", "bgc"}
    rec = json.loads(_sidecar(out).read_text())
    assert {k: len(v) for k, v in rec["streams"].items()} == {"his": 2, "bgc": 2}
    assert spies["build"] == 1
    assert spies["clear"] == 0  # nothing old to invalidate
    assert "building (no catalog yet)" in capsys.readouterr().out


def test_second_call_with_nothing_changed_is_a_no_op(run, out, spies, capsys):
    """The point of the sidecar: an unchanged run costs no kerchunking."""
    _ensure(run, out)
    capsys.readouterr()
    assert _ensure(run, out) == out
    assert spies["build"] == 1
    assert spies["clear"] == 0
    assert "up to date (4 files across 2 streams)" in capsys.readouterr().out


def test_a_rewritten_file_triggers_a_rebuild_naming_it(run, out, spies, capsys):
    """A changed mtime means the model rewrote the file; refs may be stale."""
    _ensure(run, out)
    capsys.readouterr()
    victim = run / "model_his.0001.nc"
    _bump(victim)
    _ensure(run, out)
    text = capsys.readouterr().out
    assert spies["build"] == 2
    assert spies["clear"] == 1
    assert "rewritten" in text
    assert str(victim) in text


def test_an_added_file_triggers_a_rebuild_with_the_new_step(run, out, spies, capsys):
    """A new output file extends the stream's time axis."""
    _ensure(run, out)
    capsys.readouterr()
    _write(run / "model_his.0002.nc", "temp", 2)
    _ensure(run, out)
    text = capsys.readouterr().out
    assert spies["build"] == 2
    assert spies["clear"] == 1
    assert "added" in text
    ref = out.parent.parent / "refs" / "model" / "his.parquet"
    assert open_reference(ref).sizes["time"] == 3


def test_a_changed_build_argument_triggers_a_rebuild(run, out, spies, capsys):
    """Same files but different kerchunk options produce different refs."""
    _ensure(run, out)
    capsys.readouterr()
    _ensure(run, out, keep="first")
    assert spies["build"] == 2
    assert spies["clear"] == 1
    assert "build arguments changed" in capsys.readouterr().out


def test_a_deleted_catalog_is_rebuilt_even_with_the_sidecar(run, out, spies, capsys):
    """The sidecar alone does not make a build current; the catalog must exist."""
    _ensure(run, out)
    capsys.readouterr()
    out.unlink()
    assert _sidecar(out).exists()
    _ensure(run, out)
    assert "up to date" not in capsys.readouterr().out
    assert spies["build"] == 2
    assert spies["clear"] == 1  # the sidecar existed, so old comparisons may linger
    assert out.exists()


def test_a_failed_build_leaves_no_sidecar_and_the_next_call_recovers(
    run, out, spies, monkeypatch
):
    """A sidecar left from before a crashed rebuild would vouch for half-built refs."""
    _ensure(run, out)
    _bump(run / "model_bgc.0000.nc")

    def boom(*a, **k):
        raise RuntimeError("disk full")

    good = build_mod.build_kerchunk
    monkeypatch.setattr(build_mod, "build_kerchunk", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        _ensure(run, out)
    assert not _sidecar(out).exists()

    monkeypatch.setattr(build_mod, "build_kerchunk", good)
    clears = spies["clear"]
    _ensure(run, out)
    assert spies["build"] == 2
    assert spies["clear"] > clears
    assert _sidecar(out).exists()


def test_an_unfinished_file_builds_but_writes_no_sidecar(run, out, spies, capsys):
    """A file still being written must not be recorded as built-from."""
    (run / "model_his.0002.nc").touch()  # zero bytes: created, nothing written yet
    with pytest.warns(UserWarning):
        _ensure(run, out)
    text = capsys.readouterr().out
    assert "looks unfinished" in text
    assert out.exists()
    assert not _sidecar(out).exists()

    with pytest.warns(UserWarning):
        _ensure(run, out)
    text = capsys.readouterr().out
    assert "up to date" not in text
    assert spies["build"] == 2


def test_quiet_mode_prints_and_warns_nothing(run, out, spies, capsys):
    """verbose=False is for library callers: output only through exceptions."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ensure(run, out, verbose=False)
        _bump(run / "model_his.0000.nc")
        _ensure(run, out, verbose=False)
    assert capsys.readouterr().out == ""
    assert [str(w.message) for w in caught] == []
    assert spies["build"] == 2


def test_quiet_mode_swallows_the_unfinished_file_warning(run, out, spies, capsys):
    """The skipped-file warning from the kerchunk step must not escape either."""
    (run / "model_his.0002.nc").touch()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ensure(run, out, verbose=False)
    assert capsys.readouterr().out == ""
    assert [str(w.message) for w in caught] == []
    assert not _sidecar(out).exists()


def test_a_stream_matching_nothing_fails_and_writes_nothing(run, out, spies):
    """An empty match is an error, not an empty catalog with a fresh-looking sidecar."""
    with pytest.raises(FileNotFoundError, match="missing"):
        ensure_catalog({"missing": "model_nope.*.nc"}, out=out, root=run)
    assert not out.exists()
    assert not _sidecar(out).exists()


def test_a_deleted_reference_is_rebuilt_and_says_so(run, out, tmp_path, spies, capsys):
    """A record that still matches vouches for nothing once a ref it names is gone."""
    import shutil

    _ensure(run, out)
    shutil.rmtree(tmp_path / "refs" / "model" / "his.parquet")
    capsys.readouterr()
    _ensure(run, out)
    printed = capsys.readouterr().out
    assert "a reference it points at is missing" in printed
    assert "model output changed" not in printed
    assert spies["build"] == 2
    assert _sidecar(out).is_file()


@pytest.fixture
def segmented(tmp_path):
    """A run split into task segments, one restart-like file in each."""
    d = tmp_path / "segrun"
    for i in range(2):
        (d / "tasks" / f"segment{i + 1}" / "output").mkdir(parents=True)
        _write(d / "tasks" / f"segment{i + 1}" / "output" / f"rst.000{i}.nc", "temp", i)
    return d


def test_an_absolute_glob_through_segment_folders_builds(segmented, out, spies):
    """Wildcards in the folders of an absolute glob match, as in a relative one."""
    import json

    pattern = str(segmented / "tasks" / "segment*" / "output" / "rst.*.nc")
    ensure_catalog({"rst": pattern}, out=out)
    rec = json.loads(_sidecar(out).read_text())
    assert [Path(s["path"]).name for s in rec["streams"]["rst"]] == [
        "rst.0000.nc",
        "rst.0001.nc",
    ]
    assert spies["build"] == 1


def test_the_record_is_the_same_for_an_absolute_or_a_relative_glob(
    segmented, out, spies, capsys
):
    """The sidecar stores resolved file paths, not the pattern that found them."""
    rel = "tasks/segment*/output/rst.*.nc"
    ensure_catalog({"rst": str(segmented / rel)}, out=out)
    capsys.readouterr()
    ensure_catalog({"rst": rel}, out=out, root=segmented)
    assert spies["build"] == 1
    assert "up to date (2 files across 1 streams)" in capsys.readouterr().out
