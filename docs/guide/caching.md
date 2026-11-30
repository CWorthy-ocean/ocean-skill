# Caching and outputs

Reading a model or an observational product, reducing it, transforming ROMS s-levels to depth and regridding is the slow part of a comparison. The package stores those intermediate results on disk, and reuses them when you ask for the same thing again. Figures and metrics are different: they are deliverables you keep, and they go to their own folder (see [Outputs](#outputs)).

```python
import ocean_metrics as om

physics = om.compare(reference="woa23_nitrate_annual", test="GOM_bgc",
                     variables=["nitrate"], depths=["100"])
physics.plot()      # first run: reads, regrids, caches

# ... restart the kernel, change plot styling, come back tomorrow ...

physics = om.compare(reference="woa23_nitrate_annual", test="GOM_bgc",
                     variables=["nitrate"], depths=["100"])
physics.plot()      # same arguments: served from the cache, nothing is read or regridded
```

The first time the cache is touched in a process it prints where it lives and how to turn it off, so it is never silently working in the background. Repeats inside one session were already free, because a `Comparison` remembers its aligned result in memory. The disk cache adds reuse across processes: a restarted kernel, a rerun script, a second notebook.

## Controls

| What | How |
|---|---|
| Where it lives, how big, how many entries | `om.cache.info()` |
| The folder of one layer | `om.cache.path()` or `om.cache.path("prepared")` |
| Where downloaded sources land | `om.cache.obs_dir()` (never touched by `clear()`; `om.cache.clear("obs")` raises `ValueError`, so delete from that folder by hand) |
| Turn off for this session | `om.cache.disable()` |
| Turn back on | `om.cache.enable()` |
| Move it elsewhere | `om.cache.enable("/path/to/base")`, or set `$OCEAN_METRICS_DIR` |
| Silence the "cache: ... reused ..." lines | `om.cache.verbose(False)` |
| Empty it | `om.cache.clear()` returns the number removed; `om.cache.clear("prepared")` empties one layer |
| Skip it for one call | `om.compare(..., cache=False)` |
| Recompute and overwrite | `om.compare(..., refresh=True)` |
| Pin a suite's cache | `cache_dir:` in the [suite YAML](suites.md#the-suite-file) |

The location resolves as `om.cache.enable(dir)`, then `$OCEAN_METRICS_DIR`, then your platform's user cache directory (in an `ocean-metrics` folder). The directory you give is the **base**: results go under `<base>/cache/`, and downloaded files under `<base>/cache/obs`. An explicit fsspec `cache_storage` setting (in `~/.config/fsspec/*.json` or `$FSSPEC_*`) or a catalog entry's own `cache_dir` is yours, wins over the default, and is never rewritten.

Everything under `om.cache.path()` is reproducible and **safe to delete at any time**, by hand, with `clear()` or by the operating system.

## What is cached

Each kind is a directory of entries, one [zarr](https://zarr.readthedocs.io/) store each (regridder weights are netCDF). A cached result is identical to a fresh one, including coordinates, attributes and variable order.

| Kind | One entry is | Saves |
|---|---|---|
| `prepared` | one source reduced to one comparable field (variable resolved, reduced, vertically interpolated, units converted), keyed on source, variable and selection, with no reference | the most expensive step, the s-level to depth transform. Comparing one model with several references prepares it once |
| `aligned` | one test and reference pair after regridding, with their difference and coverage | everything a repeat plot needs, with no source access. It is four small 2-D fields, so it reloads instantly |
| `weights` | one regridder's weight matrix, keyed on a hash of the two grids' coordinates | rebuilding ESMF weights, which can take minutes on a fine ROMS grid |
| `calculated` | a calculator's expensive intermediate (for example every constituent of a tidal analysis) | drawing K1 then M2 from one analysis |
| `health` | one restart's statistics from [`om.health`](run-health.md) | reading only new restarts on a growing run |
| `inputs` | one input variable's statistics from [`om.input_health`](run-health.md) | rereading forcing files |

Metrics cost milliseconds once the aligned pair exists, and figures would need a key covering every styling option, so neither is cached. A comparison scored `over=` an axis caches the same way, with a larger entry, because it holds every matched step.

## The key is identity, not content

An entry is keyed on a hash of the two source **names**, a fingerprint of each source's catalog **definition**, the variable, the selection and the regrid method. It is deliberately not keyed on the data, because hashing the data would mean reading the files the cache exists to avoid.

The fingerprint, `om.catalog.fingerprint(name)`, is read from the catalog file and never from the data. It covers the reader as written (its class, arguments, URLs and paths, and chained transforms such as `.tail()` or `.sel(...)`) and the metadata that changes what a read returns (`time_zone`, `standard_names`, `axes`, `depth_convention`, ...). Prose such as `description`, `title`, `label` and `tags`, and what the build probe derived from the data, are left out, so re-describing an entry does not throw its results away.

Two things follow:

- **Redefining an entry under the same name misses cleanly.** Rewrite a catalog so `cast0000` points at a different CSV, or `model_win` at a different time window, and the result cached for the old definition is not served. Changing the variable, depth, sources or regrid method also changes the key, and needs no special handling.
- **Rewriting the same file in place is invisible.** If you rerun a model and write new output to the same path, the definition has not changed, so the cache serves the old result.

After rerunning a model in place, clear the cache or refresh the one call:

```python
om.cache.clear()                                   # empty everything
om.compare(reference="woa23_nitrate_annual", test="GOM_bgc",
           variables=["nitrate"], refresh=True)    # recompute and overwrite this call
```

A catalog kept by [`build.ensure_catalog`](catalogs.md#keep-a-model-runs-catalog-current)
does this clear for you when it sees the model output change.

A [suite](suites.md#caching) caches a page's prepared fields only when its time window cannot change as the run grows (`time: latest`, the whole run, or a window that has already closed), and `cache: false` in the YAML turns it off.

## Sharing a cache

The cache has no manifest, so a copy of it, or one directory used by several people, works. Two people can point at one base directory:

```python
om.cache.enable("/shared/project/ocean-metrics")   # the base, not .../cache
```

or set `$OCEAN_METRICS_DIR`. A copied or shared cache hits only where the catalog entries are **identical**, paths included, so the same catalog over the same paths shares every hit. Data at different paths misses and is recomputed, which is slower and never wrong. `weights` entries are keyed on grid content and are always shareable. Make the directory writable by everyone who uses it. Entries are written atomically, so a reader never sees a partial one.

## Casts, moorings and stations: variants come from saved matches

A comparison against a point-like reference (a CTD cast, a mooring or station, or repeat casts at one station) reads the model only once. The first comparison against that reference saves the **basic** comparison, the model matched to the observations at their own times and depths with nothing averaged. Every later variant is worked out from those saved matches without touching the model:

```python
om.compare(reference="ctd_0412", test="his", variables=["temp"])
# reads the model at the cast's depths and time; saves the matches

om.compare(reference="ctd_0412", test="his", variables=["temp"],
           depths=[{"min": 0, "max": 10}, {"min": 50, "max": 100}],
           aggregate={"Z": "mean"})
# 0-10 m and 50-100 m layer means, from the saved matches: no model read
```

| Variant | Worked out as |
|---|---|
| a time window or instants | the matches inside it |
| a list of depths the observations have | the matches at those depths |
| depth layers with `{"Z": "mean"}` | the plain mean of the matches inside each layer, on both sides alike |
| time reductions, `resample`, climatologies | applied to both sides of the matches, then the difference recomputed |
| `detide` | the PL33 filter on both sides of the matched series (needs roughly hourly regular sampling, otherwise it warns and leaves the series as is) |
| `subtract_mean`, `qc` | as before; a different `qc` rebuilds the matches, but the model lane underneath is still a hit |

- **`"surface"` is for data that has one.** Against a cast, a repeat-visit station or a mooring at depth it is an error naming the depths the data does have. A dataset counts as at the surface when its catalog entry says `depth_convention: {support: surface}` or its declared depth is within 1 m of the top. A mooring's depth comes from `nominal_depth_m` (or `depth`), else `geospatial_vertical_min/max`.
- **A layer with no observations in it is empty.** That is an error naming the depths the data has. In a `compare()` over several references it is skipped with a warning.
- **A depth between an ADCP's bins** is answered from the saved matches. `depth_method="nearest"` (default) uses the nearest sampled depth and says which. `depth_method="interp"` interpolates linearly between the two bins around it (example below).
- **Averages are taken over the matches.** A layer mean of the model is the mean of the model at the observation's depths, not a thickness-weighted mean over the model's own levels.
- **The first comparison against a mooring reads its whole record,** even for one month, so later windows can be served from it.

```python
om.compare(reference="adcp_A", test="his", variables=["u"], select={"depth": 10},
           depth_method="interp")
```

Density and mixed-layer-depth calculators, the tidal calculators, gridded references, area means and trajectories still go through the model. A result records how it was made in its attrs: `derived_from` is `"pairs"` or `"lanes"`, and `derived_reason` says why.

### Seeing when the cache was used

Each comparison that used a saved result prints one line:

```
ocean-metrics: cache: his vs ctd_0412 (sea_water_temperature) -- reused the saved comparison
ocean-metrics: cache: his vs ctd_0412 (sea_water_temperature) -- derived from saved model-data matches (model not read)
ocean-metrics: cache: his vs woa23_temperature_annual (sea_water_temperature) -- reused the saved model lane
```

A comparison computed entirely fresh prints nothing. `om.cache.verbose(False)` silences these lines and the banner.

## If something goes wrong

A cache must never break a pipeline that would otherwise have worked. A corrupt or half-written entry warns, is deleted and recomputed. An unwritable cache directory warns once per save and returns the correctly computed result. Entries are written to a temporary path and moved into place, so an interrupted write leaves nothing a later run would read. The key embeds a format version, so when what is stored changes shape, old entries are orphaned and `om.cache.clear()` reclaims them.

## Outputs

Metrics and figures are deliverables. They go to a visible, project-scoped folder, not into the cache, because the cache lives where the operating system may reclaim it.

```
~/.cache/ocean-metrics/cache/      # regenerable, hash-named, safe to delete (path varies by platform)
        prepared/<hash>.zarr
        aligned/<hash>.zarr

./output/<project>/                # deliverables, named by you, meant to be kept
        figures/<stem>.png
        metrics/<stem>.csv  (+ .txt)
```

```python
physics = om.compare(reference="woa23_nitrate_annual", test="GOM_bgc", variables=["nitrate"])
physics.save("gom_nutrients")      # -> output/gom_nutrients/{figures,metrics}/
# writes both, prints where, and returns {"figure": Path, "metrics": Path}
```

`save()` is on `Comparison`, `ComparisonSet` and `Field`. It forwards extra keyword arguments to the renderer, so every [styling option](plot-styling.md) works there. `figure=False` or `metrics=False` writes only one of the two.

| What | How |
|---|---|
| What has been written | `om.outputs.info()` |
| The output root | `om.outputs.set_base("/path")`, then `$OCEAN_METRICS_OUTPUT`, then `./output` |
| A project's folders | `om.outputs.figures_dir("gom_nutrients")`, `om.outputs.metrics_dir("gom_nutrients")` |

A [suite](suites.md#output) writes its own report folder, `<output_dir>/<name>/`, with the PDF, figures, metrics and a manifest.
