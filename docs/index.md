# ocean-metrics

**Model–data validation and analysis for ocean models.**

`ocean-metrics` reads any two things through [intake](https://intake.readthedocs.io)
catalogs, lets you label which one is the `reference` (usually observations) and which is
the `test` (usually model output), **aligns** them in space and time, computes **skill
metrics**, and **plots** the comparison. The same call draws a static figure or an
interactive one. The package is model-agnostic; the ROMS specifics (reading ROMS output,
the s-coordinate depth transform, curvilinear regridding) live behind a thin adapter.

```python
import ocean_metrics as om

om.find(variable="temperature").map()       # which sources have temperature, and where?
om.compare(
    reference="woa23_temperature_annual",   # observations: shipped catalog
    test="my_roms_run",                     # model output: a catalog you built
    variables=["temperature"],
    aggregate={"time": "mean"},
).plot()                                    # test | reference | difference maps
```

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Installation
:link: installation
:link-type: doc

conda-forge, PyPI and a development install, and which features need conda.
:::

:::{grid-item-card} Quickstart
:link: quickstart
:link-type: doc

Find a source, read it, compare it with a model, and plot the result.
:::

:::{grid-item-card} Concepts
:link: guide/concepts
:link-type: doc

Reference and test, entities, and how a source's `featureType` picks the plot.
:::

:::{grid-item-card} User guide
:link: guide/comparisons
:link-type: doc

Comparisons, fields, variable specs, plots, metrics tables, run health and suites.
:::

:::{grid-item-card} API reference
:link: api
:link-type: doc

Every public function and class, grouped by what it is for.
:::

:::{grid-item-card} Suites and the command line
:link: cli
:link-type: doc

Run a whole diagnostic report from one YAML file with `ocean-metrics-run`.
:::
::::

## What it does

1. **Discover and read.** Reference catalogs ship with the package (see
   {doc}`shipped-catalogs`); your own are built with code and found automatically (see
   {doc}`configuration`). `om.read` returns a standardized `xarray.Dataset` or
   `pandas.DataFrame`.
2. **Compare.** `om.compare(reference=..., test=..., variables=[...])` aligns the two
   lanes in space and time (the finer one moves), with explicit control over what is
   selected and what is averaged.
3. **Measure.** Bias, RMSE, correlation, Taylor and target diagrams, and metrics tables
   ready for a paper.
4. **Plot.** Maps, series, profiles, sections and depth–time panels, static or
   interactive, chosen by the shape of the data.
5. **Check runs.** Diagnostics for model runs and their input files: blow-ups, drift,
   restarts, river forcing.
6. **Run suites.** Describe a whole set of pages in YAML and produce a PDF report.

## How to cite

If you use ocean-metrics in published work, please cite it using the metadata in
[`CITATION.cff`](https://github.com/CWorthy-ocean/ocean-metrics/blob/main/CITATION.cff);
GitHub's "Cite this repository" button reads the same file.

```{toctree}
:maxdepth: 2
:caption: Getting started
:hidden:

installation
quickstart
```

```{toctree}
:maxdepth: 2
:caption: User guide
:hidden:

guide/concepts
guide/catalogs
guide/comparisons
guide/fields
guide/variable-specs
guide/plots
guide/plot-styling
guide/metrics-and-tables
guide/run-health
guide/suites
guide/caching
guide/kerchunk
```

```{toctree}
:maxdepth: 2
:caption: Reference
:hidden:

api
cli
configuration
shipped-catalogs
intake-v2
```

```{toctree}
:maxdepth: 2
:caption: Developers
:hidden:

contributing
releases
```
