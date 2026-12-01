"""Missing optional packages give one clear install hint, not a bare import error."""

import sys

import pytest

from ocean_metrics.align import _require_xesmf
from ocean_metrics.plot import registry
from ocean_metrics.plot.registry import get_renderer, side_by_side


def test_missing_xesmf_names_the_conda_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "xesmf", None)
    with pytest.raises(ImportError, match=r"conda install -c conda-forge xesmf") as e:
        _require_xesmf()
    assert "pip" in str(e.value)


@pytest.mark.parametrize("missing", ["holoviews", "hvplot", "panel"])
def test_missing_interactive_extra_names_the_extra(monkeypatch, missing):
    monkeypatch.setitem(sys.modules, missing, None)
    # Another test in this worker may already have loaded (and registered) the
    # holoviews renderer; get_renderer only checks the stack before a first load.
    monkeypatch.delitem(registry._RENDERERS, "holoviews", raising=False)
    with pytest.raises(ImportError, match=r"ocean-metrics\[interactive\]"):
        get_renderer("holoviews")
    with pytest.raises(ImportError, match=r"ocean-metrics\[interactive\]"):
        side_by_side(None)
