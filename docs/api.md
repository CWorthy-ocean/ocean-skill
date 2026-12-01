# API reference

The public API is the names exported by `import ocean_metrics as om` (`om.__all__`), plus
four modules the guides tell you to import for building catalogs and extending the
package: `ocean_metrics.build`, `ocean_metrics.vocabulary`, `ocean_metrics.operators` and
`ocean_metrics.metrics`. This page groups both by what each name is for. Every entry links
to its full documentation.

Two of the names are objects that act as both a module and a function, so that
`om.plot(...)` and `om.table(...)` work as calls while `om.plot.registry` and
`om.table.MetricsTable` still work as modules. They are documented below through the
functions they call: {func}`om.plot <ocean_metrics.combine.plot>` and
{func}`om.table <ocean_metrics.comparison.table>`.

## Catalogs and discovery

Find what data exists, where it covers, and whether two sources overlap. `om.catalogs`
is a live view of everything discovered on the {doc}`search path <configuration>`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.catalog.find
   ~ocean_metrics.catalog.find_catalogs
   ~ocean_metrics.catalog.describe
   ~ocean_metrics.catalog.match_report
   ~ocean_metrics.catalog.coord_report
   ~ocean_metrics.catalog.overlap
   ~ocean_metrics.catalog.Overlap
   ~ocean_metrics.catalog.add_search_path
   ~ocean_metrics.catalog.search_paths
   ~ocean_metrics.catalog.fingerprint
   ~ocean_metrics.casts.names
   ~ocean_metrics.pick.pick_path
```

`om.cast_names` is {func}`ocean_metrics.casts.names`, and `om.qc` is the module of provider
quality-flag helpers ({doc}`guide/catalogs`).

## Building catalogs

Write a catalog with code instead of by hand. `make_kerchunk` and `build_kerchunk` turn
many output files into one virtual store; `new_catalog`, `add_source` and `save` write the
catalog. Import the module: `from ocean_metrics import build`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.build.make_kerchunk
   ~ocean_metrics.build.build_kerchunk
   ~ocean_metrics.build.new_catalog
   ~ocean_metrics.build.add_source
   ~ocean_metrics.build.add_sources
   ~ocean_metrics.build.add_catalog
   ~ocean_metrics.build.add_boundary_sources
   ~ocean_metrics.build.add_forcing_source
   ~ocean_metrics.build.add_river_source
   ~ocean_metrics.build.add_initial_conditions
   ~ocean_metrics.build.add_erddap_source
   ~ocean_metrics.build.add_copernicus_source
   ~ocean_metrics.build.build_catalog
   ~ocean_metrics.build.ensure_catalog
   ~ocean_metrics.build.open_reference
   ~ocean_metrics.build.save
```

## Vocabulary and extension points

Teach the package a new variable name, derived quantity or score at run time, with no
change to the package itself.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.vocabulary.register
   ~ocean_metrics.vocabulary.add_alias
   ~ocean_metrics.vocabulary.add_pattern
   ~ocean_metrics.operators.register_calculator
   ~ocean_metrics.operators.register_derived
   ~ocean_metrics.metrics.register
```

## Reading

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.sources.read
   ~ocean_metrics.detide.detide
```

## Comparing

`om.compare` is the center of the package. It returns a `Comparison`, or a
`ComparisonSet` when the request fans out over several variables, selections or times.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.comparison.compare
   ~ocean_metrics.comparison.Comparison
   ~ocean_metrics.comparison.ComparisonSet
   ~ocean_metrics.comparison.summary
```

## Fields, extrema and property plots

One source with no reference, and the plots that need two variables of the same source.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.field.field
   ~ocean_metrics.field.Field
   ~ocean_metrics.field.FieldSet
   ~ocean_metrics.field.Cross
   ~ocean_metrics.extrema.Extremum
   ~ocean_metrics.extrema.Extrema
   ~ocean_metrics.xy.XY
   ~ocean_metrics.xy.TS
```

## Run health and inputs

Diagnostics for model runs and the input files that drove them.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.run_health.health
   ~ocean_metrics.run_health.RunHealth
   ~ocean_metrics.river_inputs.rivers
   ~ocean_metrics.river_inputs.RiverInputs
   ~ocean_metrics.input_integrity.input_health
   ~ocean_metrics.input_integrity.InputHealth
```

## Plots and summaries

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.combine.plot
   ~ocean_metrics.plot.map_locations.map_locations
   ~ocean_metrics.plot.map_metrics.map_metrics
```

## Tables

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.comparison.table
   ~ocean_metrics.table.MetricsTable
```

## Caching and outputs

Processed intermediates go to the cache and are safe to delete; figures and metrics go to
the outputs tree, which is yours to keep. See {doc}`configuration` for where each lives.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_metrics.cache.info
   ~ocean_metrics.cache.enable
   ~ocean_metrics.cache.disable
   ~ocean_metrics.cache.enabled
   ~ocean_metrics.cache.base_dir
   ~ocean_metrics.cache.path
   ~ocean_metrics.cache.obs_dir
   ~ocean_metrics.cache.clear
   ~ocean_metrics.cache.verbose
   ~ocean_metrics.outputs.info
   ~ocean_metrics.outputs.base_dir
   ~ocean_metrics.outputs.set_base
   ~ocean_metrics.outputs.project_dir
   ~ocean_metrics.outputs.figures_dir
   ~ocean_metrics.outputs.metrics_dir
```
