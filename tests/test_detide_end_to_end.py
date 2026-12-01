"""``detide=`` through the real pipeline: ``compare()`` and ``field()``.

Not just ``ocean_metrics.detide.detide`` called directly (see ``tests/test_detide.py``)
or the normalization/cache-key/identity plumbing checked in isolation (see
``tests/test_detide_plumbing.py``). Mocks only ``om.read``/``catalog.resolve``
(mirroring ``tests/test_tsp_end_to_end.py``'s own pattern), so the real ``_prepare``/
``align`` pipeline runs against two hourly station DataFrames -- a synthetic tide
gauge and a synthetic model run, both carrying the same M2+K1 tidal signal on top of
a slower, shared trend -- and ``detide=True`` has to actually reach through
``Comparison._prepare_lane`` -> ``prepare_source`` -> ``_prepare`` and come out the
other side with the tidal band gone, before ``align`` ever sees the pair.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("oceans", reason="detide needs the 'oceans' package (pl33tn)")

#: The literal variable name tabular.to_dataset derives from the "zeta (m)" column
#: below (unit stripped) -- requested by this same literal spelling, rather than a
#: real CF standard_name, so resolution needs no vocabulary alias/rename step (which
#: om.read ordinarily provides and this fixture's monkeypatch deliberately bypasses,
#: mirroring tests/test_tsp_end_to_end.py's own "Temperature (degC)"/read-bypass
#: pattern) -- see ocean_metrics.units.find_variable's literal-name-first path.
ZETA = "zeta"
N = 800
EDGE = 40


def _signal(offset: float = 0.0, seed: int = 0):
    t_hours = np.arange(0, N, 1.0)
    rng = np.random.default_rng(seed)
    trend = 0.5 * np.sin(2 * np.pi * t_hours / (24 * 10))
    m2 = 1.0 * np.sin(2 * np.pi * t_hours / 12.42)
    k1 = 0.6 * np.sin(2 * np.pi * t_hours / 24.0)
    noise = rng.normal(0, 0.02, N)
    return trend + m2 + k1 + offset + noise


def _frame(offset: float, seed: int) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=N, freq="h")
    return pd.DataFrame(
        {"time": idx, "zeta (m)": _signal(offset, seed), "lon": -122.5, "lat": 45.0}
    )


@pytest.fixture
def tide_gauge_and_model(monkeypatch):
    import ocean_metrics as om
    from ocean_metrics import catalog, comparison

    lanes = {"tide_gauge": _frame(0.0, seed=1), "his": _frame(0.3, seed=2)}
    metas = {"tide_gauge": {}, "his": {}}
    monkeypatch.setattr(om, "read", lambda name, **kw: lanes[name])
    monkeypatch.setattr("ocean_metrics.sources.read", lambda name, **kw: lanes[name])
    monkeypatch.setattr(
        catalog, "resolve", lambda name: SimpleNamespace(metadata=metas[name])
    )
    monkeypatch.setattr(comparison, "_domain_of", lambda name: None)
    monkeypatch.setattr(comparison, "_outline_of", lambda name, convention=None: None)
    return lanes


def _compared(**kwargs):
    """Return ``(ComparisonSet, the one Comparison in it, its aligned pair)``."""
    from ocean_metrics.comparison import compare

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compare(
            reference="tide_gauge",
            test="his",
            variables=[ZETA],
            over="time",
            **kwargs,
        )
    comparisons = list(result)
    assert len(comparisons) == 1
    c = comparisons[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aligned = c.align()
    return result, c, aligned


def test_detide_true_reaches_the_pipeline_and_removes_the_tidal_band(
    tide_gauge_and_model,
):
    _, _, raw = _compared()
    _, _, detided = _compared(detide=True)

    interior = slice(EDGE, -EDGE)
    raw_std = float(raw["reference"].values[interior].std())
    detided_std = float(detided["reference"].values[interior].std())
    # the tidal band (M2 ~1.0 + K1 ~0.6 amplitude) dominates the raw std; once
    # removed, only the slow trend (~0.35 std) plus a little noise should remain
    assert detided_std < 0.6 * raw_std


def test_detide_metrics_carry_a_detided_column(tide_gauge_and_model):
    _, c_raw, _ = _compared()
    _, c_detided, _ = _compared(detide=True)
    assert c_raw.metrics()["detided"] == "raw"
    assert c_detided.metrics()["detided"] == "detided"


def test_raw_and_detided_pool_as_two_distinct_points(tide_gauge_and_model):
    raw_set, _, _ = _compared()
    detided_set, _, _ = _compared(detide=True)
    pooled = raw_set + detided_set
    assert len(list(pooled)) == 2


@pytest.fixture
def tide_gauge_and_chunked_model(monkeypatch):
    """Like ``tide_gauge_and_model``, but the "his" (test/model) lane is a.

    dask-chunked ``xr.Dataset`` -- one/a few time steps per chunk, the shape a
    lazily-read ROMS history file actually has -- rather than a plain pandas
    DataFrame. Reproduces the reported bug: ``detide=True`` against a real ADCP
    comparison raised ``apply_ufunc ... consists of multiple chunks`` from inside
    ``oceans.filters.pl33tn``, because the model lane arrives chunked along time
    and nothing rechunked it before the PL33 filter ran (see
    ``ocean_metrics/detide.py::_pl33_dataarray``).
    """
    pytest.importorskip("dask")
    import xarray as xr

    import ocean_metrics as om
    from ocean_metrics import catalog, comparison

    tide_gauge = _frame(0.0, seed=1)
    his_frame = _frame(0.3, seed=2)
    idx = pd.date_range("2020-01-01", periods=N, freq="h")
    his_ds = xr.Dataset(
        {ZETA: (["time"], his_frame["zeta (m)"].to_numpy())},
        coords={"time": idx, "lon": -122.5, "lat": 45.0},
    ).chunk({"time": 24})
    assert len(his_ds.chunks["time"]) > 1  # actually multiple chunks, not one already

    lanes = {"tide_gauge": tide_gauge, "his": his_ds}
    metas = {"tide_gauge": {}, "his": {}}
    monkeypatch.setattr(om, "read", lambda name, **kw: lanes[name])
    monkeypatch.setattr("ocean_metrics.sources.read", lambda name, **kw: lanes[name])
    monkeypatch.setattr(
        catalog, "resolve", lambda name: SimpleNamespace(metadata=metas[name])
    )
    monkeypatch.setattr(comparison, "_domain_of", lambda name: None)
    monkeypatch.setattr(comparison, "_outline_of", lambda name, convention=None: None)
    return lanes


def test_detide_true_survives_a_dask_chunked_test_lane(tide_gauge_and_chunked_model):
    """The bug this regresses: a test lane chunked along time (a ROMS/model lane,.

    not the tide-gauge DataFrame every other test in this file uses) must not raise
    when ``detide=True``, and the detided result must still show the tidal band
    removed.
    """
    _, c, aligned = _compared(detide=True)
    assert c.metrics()["detided"] == "detided"
    interior = slice(EDGE, -EDGE)
    _, _, raw_aligned = _compared()
    raw_std = float(raw_aligned["test"].values[interior].std())
    detided_std = float(aligned["test"].values[interior].std())
    assert detided_std < 0.6 * raw_std


def test_field_detide_true_reaches_the_pipeline(tide_gauge_and_model):
    from ocean_metrics.field import field

    f_raw = field("tide_gauge", ZETA)
    f_detided = field("tide_gauge", ZETA, detide=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw_data = f_raw.data
        detided_data = f_detided.data
    interior = slice(EDGE, -EDGE)
    assert float(detided_data.values[interior].std()) < 0.6 * float(
        raw_data.values[interior].std()
    )
