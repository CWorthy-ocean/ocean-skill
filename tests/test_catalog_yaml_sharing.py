"""A saved catalog writes each repeated part once, and loads exactly as before.

:func:`ocean_metrics.build.save` writes a mapping or list that repeats across entries
(``standard_names``, ``units``, a rename step, ...) once, under a YAML anchor, and
refers back to it with aliases. The file must parse to exactly the document a plain
dump writes, so intake reads every entry the same and
:func:`ocean_metrics.catalog.fingerprint` -- the cache key -- does not move.
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml
from intake.readers import datatypes, readers

import ocean_metrics as om
from ocean_metrics import _catalog_yaml, build, catalog

pytestmark = pytest.mark.usefixtures("isolated_catalogs")

STATIONS = {"A": -150.0, "B": -150.1, "C": -150.2}
SHARED_META = {
    "featureType": "timeSeries",
    "standard_names": {"temp": "sea_water_temperature", "salt": "sea_water_salinity"},
    "units": {"temp": "degC", "salt": "PSU", "Depth[m]": "m"},
    "axes": {"T": "Time_UTC", "X": "Lon", "Y": "Lat", "Z": "Depth[m]"},
}


def _station_catalog(tmp_path: Path) -> Path:
    """One CSV, one entry per station: a rename and a query, the same metadata."""
    rows = [
        (st, f"2024-07-01 {i:02d}:00", lon, 61.0, 1.0 + i, 10.0 + i, 30.0 + i)
        for st, lon in STATIONS.items()
        for i in range(4)
    ]
    columns = ["Station", "Time_UTC", "Lon", "Lat", "Depth[m]", "Temp", "Sal"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "s.csv", index=False)
    cat = build.new_catalog(title="stations")
    for st in STATIONS:
        reader = (
            readers.PandasCSV(datatypes.CSV(url=str(tmp_path / "s.csv")))
            .rename(columns={"Temp": "temp", "Sal": "salt", "Station": "station"})
            .query(f"station == '{st}'")
        )
        build.add_source(cat, f"st_{st}", None, reader=reader, **SHARED_META)
    return build.save(cat, Path(os.environ["OCEAN_METRICS_CATALOGS"]) / "st.yaml")


def _unshared(value):
    """``value`` with no object appearing twice (``copy.deepcopy`` keeps sharing)."""
    if isinstance(value, dict):
        return {k: _unshared(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unshared(v) for v in value]
    return value


def _plain(doc) -> str:
    """``doc`` as intake's own ``to_yaml_file`` writes it: no anchors."""
    return yaml.safe_dump(_unshared(doc))


def _dumped(doc) -> str:
    stream = io.StringIO()
    _catalog_yaml.dump(doc, stream)
    return stream.getvalue()


def test_a_saved_catalog_writes_shared_metadata_and_steps_once(tmp_path):
    text = _station_catalog(tmp_path).read_text()
    for name in ("standard_names", "units", "axes", "rename"):
        assert text.count(f"&{name}\n") == 1, name  # written in full once ...
        assert text.count(f"*{name}\n") == len(STATIONS) - 1, name  # ... then aliased
    doc = yaml.safe_load(text)
    assert len(text.splitlines()) < len(_plain(doc).splitlines())


def test_the_file_parses_to_the_document_a_plain_dump_writes(tmp_path):
    path = _station_catalog(tmp_path)
    doc = yaml.safe_load(path.read_text())
    assert yaml.safe_load(_plain(doc)) == doc
    # what save() was handed, before any YAML: intake's own dict of the catalog
    import intake

    assert intake.from_yaml_file(str(path)).to_dict()["entries"] == doc["entries"]


def test_every_entry_reads_and_describes_as_the_plain_file_does(tmp_path):
    path = _station_catalog(tmp_path)
    shared = {
        name: (om.read(name), str(om.describe(name)), catalog.fingerprint(name))
        for name in (f"st_{st}" for st in STATIONS)
    }
    # the very same catalog, written out in full
    path.write_text(_plain(yaml.safe_load(path.read_text())))
    for name, (frame, text, print_) in shared.items():
        plain = om.read(name)
        pd.testing.assert_frame_equal(frame, plain)
        assert frame.attrs == plain.attrs
        assert str(om.describe(name)) == text
        assert catalog.fingerprint(name) == print_
    assert len(set(p for _, _, p in shared.values())) == len(STATIONS)


def test_fingerprints_do_not_move_so_existing_caches_stay_valid(tmp_path):
    path = _station_catalog(tmp_path)
    doc = yaml.safe_load(path.read_text())
    (tmp_path / "plain").mkdir()
    plain = tmp_path / "plain" / path.name
    plain.write_text(_plain(doc))
    assert "&" not in plain.read_text() and "&" in path.read_text()
    assert catalog._definition_fingerprints(path) == catalog._definition_fingerprints(
        plain
    )


def test_one_sources_metadata_is_its_own(tmp_path):
    """YAML loads an alias as the anchored object itself, shared by every entry."""
    _station_catalog(tmp_path)
    a, b = catalog.resolve("st_A"), catalog.resolve("st_B")
    a.metadata["standard_names"]["temp"] = "changed"
    a.metadata["axes"]["T"] = "changed"
    assert b.metadata["standard_names"]["temp"] == "sea_water_temperature"
    assert b.metadata["axes"]["T"] == "Time_UTC"


def test_equal_in_python_is_not_enough_to_share():
    """``1``, ``1.0`` and ``True`` compare equal but load as different values."""
    doc = {
        "entries": {
            "a": {"x": {"p": 1, "q": 2, "r": 3}},
            "b": {"x": {"p": 1.0, "q": 2, "r": 3}},
            "c": {"x": {"p": True, "q": 2, "r": 3}},
            "d": {"x": [1, 2, 3]},
            "e": {"x": [1, 2, 3]},
        }
    }
    text = _dumped(doc)
    loaded = yaml.safe_load(text)
    assert loaded == doc
    for key in "abc":
        assert type(loaded["entries"][key]["x"]["p"]) is type(
            doc["entries"][key]["x"]["p"]
        )
    assert text.count("&") == 1  # only the two lists are the same value


def test_what_is_left_written_out():
    """Small parts, a pipeline's input step, and the catalog's own metadata."""
    step = ["{data(abc)}", [], {}]
    small = {"same_names": True}
    big = {"one": 1, "two": 2, "three": 3}
    doc = {
        "data": {"d1": {"opts": small}, "d2": {"opts": small}},
        "entries": {
            "e1": {
                "steps": [step, ["{func(m:Method)}", [], {"x": 1}]],
                "metadata": big,
            },
            "e2": {
                "steps": [step, ["{func(m:Method)}", [], {"x": 2}]],
                "metadata": big,
            },
        },
        "metadata": dict(big),
        "version": 2,
    }
    text = _dumped(doc)
    assert yaml.safe_load(text) == doc
    assert text.count("&") == 1 and "metadata: &metadata\n" in text
    assert "metadata: *metadata\n" in text
    assert "\nmetadata:\n  one: 1\n" in text  # the catalog-level copy, in full


def test_anchors_are_named_for_what_they_hold():
    rename = lambda cols: [  # noqa: E731
        "{func(intake.readers.transform:Method)}",
        [],
        {"columns": cols, "method_name": "rename"},
    ]
    to_dt = [
        "{func(intake.readers.convert:GenericFunc)}",
        [],
        {"func": "{func(pandas.core.tools.datetimes:to_datetime)}", "utc": True},
    ]
    first, second = {"a": "x", "b": "y"}, {"a": "x", "c": "z"}
    steps = [
        [rename(first), to_dt],
        [rename(first), to_dt],
        [rename(second)],
        [rename(second)],
    ]
    doc = {
        "entries": {
            f"e{i}": {"steps": [[f"{{data(d{i})}}", [], {}], *after]}
            for i, after in enumerate(steps)
        }
    }
    text = _dumped(doc)
    assert yaml.safe_load(text) == doc
    # two different renames: one is "rename", the other "rename_2", in either order
    assert sorted(re.findall(r"&(\w+)\n", text)) == [
        "rename",
        "rename_2",
        "to_datetime",
    ]
    assert text.count("*rename\n") == text.count("*rename_2\n") == 1
