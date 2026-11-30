# API reference

The public API is the names exported by `import ocean_metrics as om` (`om.__all__`), plus
four modules the guides tell you to import for building catalogs and extending the
package: `ocean_metrics.build`, `ocean_metrics.vocabulary`, `ocean_metrics.operators` and
`ocean_metrics.metrics`. This page groups both by what each name is for. Every entry links
to its full documentation.

Two of the names are objects that act as both a module and a function, so that
`om.plot(...)` and `om.table(...)` work as calls while `om.plot.registry` and
`om.table.MetricsTable` still work as modules. They are documented below through the
functions they call: {func}`om.plot <ocean_skill.combine.plot>` and
{func}`om.table <ocean_skill.comparison.table>`.

## Catalogs and discovery

Find what data exists, where it covers, and whether two sources overlap. `om.catalogs`
is a live view of everything discovered on the {doc}`search path <configuration>`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.catalog.find
   ~ocean_skill.catalog.find_catalogs
   ~ocean_skill.catalog.describe
   ~ocean_skill.catalog.match_report
   ~ocean_skill.catalog.coord_report
   ~ocean_skill.catalog.overlap
   ~ocean_skill.catalog.Overlap
   ~ocean_skill.catalog.add_search_path
   ~ocean_skill.catalog.search_paths
   ~ocean_skill.catalog.fingerprint
   ~ocean_skill.casts.names
   ~ocean_skill.pick.pick_path
```

`om.cast_names` is {func}`ocean_skill.casts.names`, and `om.qc` is the module of provider
quality-flag helpers ({doc}`guide/catalogs`).

## Building catalogs

Write a catalog with code instead of by hand. `make_kerchunk` and `build_kerchunk` turn
many output files into one virtual store; `new_catalog`, `add_source` and `save` write the
catalog. Import the module: `from ocean_metrics import build`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.build.make_kerchunk
   ~ocean_skill.build.build_kerchunk
   ~ocean_skill.build.new_catalog
   ~ocean_skill.build.add_source
   ~ocean_skill.build.add_sources
   ~ocean_skill.build.add_catalog
   ~ocean_skill.build.add_boundary_sources
   ~ocean_skill.build.add_forcing_source
   ~ocean_skill.build.add_river_source
   ~ocean_skill.build.add_initial_conditions
   ~ocean_skill.build.add_erddap_source
   ~ocean_skill.build.add_copernicus_source
   ~ocean_skill.build.build_catalog
   ~ocean_skill.build.ensure_catalog
   ~ocean_skill.build.open_reference
   ~ocean_skill.build.save
```

## Vocabulary and extension points

Teach the package a new variable name, derived quantity or score at run time, with no
change to the package itself.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.vocabulary.register
   ~ocean_skill.vocabulary.add_alias
   ~ocean_skill.vocabulary.add_pattern
   ~ocean_skill.operators.register_calculator
   ~ocean_skill.operators.register_derived
   ~ocean_skill.metrics.register
```

## Reading

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.sources.read
   ~ocean_skill.detide.detide
```

## Comparing

`om.compare` is the center of the package. It returns a `Comparison`, or a
`ComparisonSet` when the request fans out over several variables, selections or times.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.comparison.compare
   ~ocean_skill.comparison.Comparison
   ~ocean_skill.comparison.ComparisonSet
   ~ocean_skill.comparison.summary
```

## Fields, extrema and property plots

One source with no reference, and the plots that need two variables of the same source.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.field.field
   ~ocean_skill.field.Field
   ~ocean_skill.field.FieldSet
   ~ocean_skill.field.Cross
   ~ocean_skill.extrema.Extremum
   ~ocean_skill.extrema.Extrema
   ~ocean_skill.xy.XY
   ~ocean_skill.xy.TS
```

## Run health and inputs

Diagnostics for model runs and the input files that drove them.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.run_health.health
   ~ocean_skill.run_health.RunHealth
   ~ocean_skill.river_inputs.rivers
   ~ocean_skill.river_inputs.RiverInputs
   ~ocean_skill.input_integrity.input_health
   ~ocean_skill.input_integrity.InputHealth
```

## Plots and summaries

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.combine.plot
   ~ocean_skill.plot.map_locations.map_locations
   ~ocean_skill.plot.map_metrics.map_metrics
```

## Tables

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.comparison.table
   ~ocean_skill.table.MetricsTable
```

## Caching and outputs

Processed intermediates go to the cache and are safe to delete; figures and metrics go to
the outputs tree, which is yours to keep. See {doc}`configuration` for where each lives.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~ocean_skill.cache.info
   ~ocean_skill.cache.enable
   ~ocean_skill.cache.disable
   ~ocean_skill.cache.enabled
   ~ocean_skill.cache.base_dir
   ~ocean_skill.cache.path
   ~ocean_skill.cache.obs_dir
   ~ocean_skill.cache.clear
   ~ocean_skill.cache.verbose
   ~ocean_skill.outputs.info
   ~ocean_skill.outputs.base_dir
   ~ocean_skill.outputs.set_base
   ~ocean_skill.outputs.project_dir
   ~ocean_skill.outputs.figures_dir
   ~ocean_skill.outputs.metrics_dir
```
