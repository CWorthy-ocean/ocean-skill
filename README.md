# ocean-metrics

[![PyPI](https://img.shields.io/pypi/v/ocean-metrics.svg)](https://pypi.org/project/ocean-metrics/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/ocean-metrics.svg)](https://anaconda.org/conda-forge/ocean-metrics)
[![Docs](https://readthedocs.org/projects/ocean-metrics/badge/?version=latest)](https://ocean-metrics.readthedocs.io/en/latest/)
[![Tests](https://github.com/CWorthy-ocean/ocean-metrics/actions/workflows/tests.yaml/badge.svg)](https://github.com/CWorthy-ocean/ocean-metrics/actions/workflows/tests.yaml)
[![codecov](https://codecov.io/gh/CWorthy-ocean/ocean-metrics/branch/main/graph/badge.svg)](https://codecov.io/gh/CWorthy-ocean/ocean-metrics)
[![Python](https://img.shields.io/pypi/pyversions/ocean-metrics.svg)](https://pypi.org/project/ocean-metrics/)

Model–data validation for ocean models. ocean-metrics reads any two sources through
[intake](https://intake.readthedocs.io) catalogs, labels one the `reference` and one the
`test`, aligns them in space and time, computes skill metrics, and plots the comparison
as static or interactive figures. It also checks model runs and their input files, and
runs whole diagnostic reports from a YAML suite.

## Install

```bash
conda install -c conda-forge ocean-metrics    # recommended: everything, incl. regridding and tides
pip install "ocean-metrics[all]"              # pip: no xesmf regridding or pyfes tides
```

A grid-to-grid comparison such as the one below regrids with `xesmf`, which only the
conda install provides.

See [installation](https://ocean-metrics.readthedocs.io/en/latest/installation.html) for
the optional extras and a development setup.

## A first comparison

```python
import ocean_metrics as om

om.find(variable="nitrate")              # search every catalog on the search path
om.describe("woa23_nitrate_month01")     # one source's metadata

comparison = om.compare(
    reference="woa23_nitrate_month01",   # a shipped World Ocean Atlas entry
    test="my_model",                     # your model output, from your own catalog
    variables="nitrate",
    aggregate={"time": "mean"},
)
comparison.plot()                        # static; renderer="holoviews" for interactive
comparison.metrics()                     # a table of scores, one row per comparison
```

The [quickstart](https://ocean-metrics.readthedocs.io/en/latest/quickstart.html) shows
how to catalog your own model output in a few lines.

## Documentation

**https://ocean-metrics.readthedocs.io**

- [Quickstart](https://ocean-metrics.readthedocs.io/en/latest/quickstart.html)
- [User guide](https://ocean-metrics.readthedocs.io/en/latest/guide/concepts.html):
  catalogs, comparisons, fields, plots, metrics tables, run health, suites, caching
- [API reference](https://ocean-metrics.readthedocs.io/en/latest/api.html)
- [Contributing](https://ocean-metrics.readthedocs.io/en/latest/contributing.html)

## License and citation

Apache-2.0; see [LICENSE](LICENSE). To cite ocean-metrics, use
[CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button).
