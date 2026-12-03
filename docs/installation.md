# Installation

ocean-metrics runs on Python 3.12 or later. The scientific stack it relies on (xarray,
cartopy, xesmf, xgcm, intake and others) is easiest to get from conda-forge, which is the
recommended route.

## conda-forge (recommended)

```bash
conda install -c conda-forge ocean-metrics
```

or, with [mamba](https://mamba.readthedocs.io):

```bash
mamba create -n ocean-metrics -c conda-forge ocean-metrics
mamba activate ocean-metrics
```

The conda package installs everything, including the pieces that cannot come from PyPI
(see below): regridding with `xesmf` and tidal analysis with `pyfes`.

:::{note}
Windows is not tested. conda-forge has Windows builds of everything the package needs,
though its `xesmf` there is an older release (0.8). If something fails on Windows, WSL2
with the Linux install is the tested route.
:::

## PyPI

```bash
pip install ocean-metrics
```

The base install includes the catalog readers, the static (matplotlib and cartopy)
plots, the metrics and the kerchunk reading of model output. Optional features come from
extras:

| extra | install | what it adds |
|---|---|---|
| `interactive` | `pip install "ocean-metrics[interactive]"` | the interactive renderer (holoviews, hvplot, bokeh, geoviews, datashader, panel, anywidget) |
| `tides` | `pip install "ocean-metrics[tides]"` | the PL33 tidal low-pass filter behind `om.detide` (`oceans`) |
| `copernicus` | `pip install "ocean-metrics[copernicus]"` | reading Copernicus Marine products (`copernicusmarine`) |
| `all` | `pip install "ocean-metrics[all]"` | all of the above, plus `psutil` for per-page memory in suite logs |
| `dev` | `pip install "ocean-metrics[dev]"` | the test and lint tools, for contributors |
| `docs` | `pip install "ocean-metrics[docs]"` | the tools to build this documentation |

:::{warning}
Two features need packages that only conda-forge provides, so a PyPI install cannot
offer them:

- **Regridding gridded data** (`xesmf`, through `esmpy`). Comparisons that need a
  conservative or bilinear regrid between two grids, such as model against a gridded
  satellite product, need conda. Comparisons against point observations do not.
- **Tidal harmonic analysis** (`pyfes` 2026.2 or newer), used by the `tidal_amplitude` and
  `tidal_phase` calculators. (The `tides` extra covers only the low-pass filter.)

If one of these is missing, ocean-metrics raises an error that names the package at the
moment you ask for the feature, never at import time.
:::

## Development install

To work on the package itself, clone the repository and build the conda environment from
`environment.yml`, which is the source of truth for a complete development environment:

```bash
git clone https://github.com/CWorthy-ocean/ocean-metrics.git
cd ocean-metrics
mamba env create -f environment.yml
mamba activate ocean-metrics
pip install --no-deps -e .
pre-commit install
```

`--no-deps` keeps pip from replacing conda's packages with its own. Check the install
with the test suite (run it from the repository root with `pytest tests`; see
{doc}`contributing`).

## Check that it works

```python
import ocean_metrics as om

om.catalogs         # the catalogs and sources found on this machine
om.cache.info()     # where processed intermediates are stored
```
