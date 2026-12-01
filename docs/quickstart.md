# Quickstart

This page takes about ten minutes. You install ocean-metrics, look at the observations
that ship with it, catalog one model run of your own, and compare the two.

## Install

```bash
conda install -c conda-forge ocean-metrics    # recommended
pip install ocean-metrics                     # base install, no regridding or tides
```

See [installation](installation.md) for the optional extras, including the interactive
renderer used below. The model-versus-WOA23 comparison below is grid to grid, so it regrids
with `xesmf`, which only the conda install provides.

## See what is available

The package ships catalogs of observations and reanalyses, such as the World Ocean Atlas
2023 (WOA23). `om.find` returns the names of the sources that match, and `om.describe`
summarizes one:

```python
import ocean_metrics as om

om.catalogs                                    # every discovered catalog
om.find(variable="nitrate", climatology=True)  # source names you can pass to compare()
om.describe("woa23_nitrate_month01")           # variables, extent, grid, time coverage
```

Every filter and what it matches is in [catalogs](guide/catalogs.md#find-a-source).

## Catalog your own model output

A catalog entry tells ocean-metrics how to open your data and what is in it. You build
one with code, which probes the files for their extents and variables. If your run wrote
one file per output time, first turn the files into a single virtual store (a kerchunk
reference), then add that store as a source and save the catalog:

```python
from pathlib import Path

from ocean_metrics import build

files = sorted(Path("/path/to/run").glob("output_bgc.*.nc"))
build.make_kerchunk(files, "refs/my_model.parquet", grid="/path/to/grid.nc")

cat = build.new_catalog(title="My model run")
build.add_source(cat, "my_model", "refs/my_model.parquet")
build.save(cat, "catalogs/my_model.yaml")
```

`build.save` prints what it matched in the vocabulary. The catalog's name is the file stem
(`my_model`). A `catalogs/` directory in your project is found automatically, so the
source `my_model` is now available to `om.find` and `om.compare` with no further setup.
For a single netCDF file or an OPeNDAP URL, skip `make_kerchunk` and pass the path or URL
to `add_source`. See [catalogs](guide/catalogs.md#build-a-catalog) for more.

## Compare model and observations

Name the observations as the `reference` and your source as the `test`. `compare` will
not average for you, so say what to do with the time axis. Here the model's time is
averaged to one map:

```python
comparison = om.compare(
    reference="woa23_nitrate_month01",
    test="my_model",
    variables=["nitrate"],
    aggregate={"time": "mean"},
)
```

The result is a `ComparisonSet` with one member per reference, test, variable and depth
(the surface unless you pass `depths=`). Plot it, with static maps or an interactive
view, and score it:

```python
comparison.plot()                        # test | reference | difference maps
comparison.plot(renderer="holoviews")    # the same, interactive (needs the extra)
comparison.metrics()                     # a table of scores, one row per comparison
```

`metrics()` returns a pandas DataFrame; its columns are listed in
[metrics and tables](guide/metrics-and-tables.md#reading-them).

## Next steps

- [Concepts](guide/concepts.md): how sources, comparisons and metrics fit together.
- [Comparisons](guide/comparisons.md): `select`, `aggregate`, depths and times.
- [Variable specs](guide/variable-specs.md): naming variables and picking definitions.
- [Fields](guide/fields.md): maps, sections and transects of one dataset.
- [Plots](guide/plots.md) and [plot styling](guide/plot-styling.md): both renderers.
- [Metrics and tables](guide/metrics-and-tables.md): scores, seasonal splits, LaTeX.
- [Suites](guide/suites.md): run many comparisons from one YAML file.
- [Run health](guide/run-health.md): check a model run for problems.
- [Caching](guide/caching.md) and [kerchunk](guide/kerchunk.md): speed on large data.
- [API reference](api.md).
