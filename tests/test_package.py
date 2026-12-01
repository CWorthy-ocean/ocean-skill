"""Smoke tests: the package imports and exposes its public API."""

from __future__ import annotations

import pytest

import ocean_metrics as om


def test_version():
    assert isinstance(om.__version__, str) and om.__version__


@pytest.mark.parametrize(
    "name", ["read", "compare", "Comparison", "catalogs", "find", "XY", "TS"]
)
def test_public_api_present(name):
    assert hasattr(om, name)


def test_catalogs_repr_does_not_error():
    # Discovery is lazy; repr should work even with no catalogs on the path.
    assert isinstance(repr(om.catalogs), str)
