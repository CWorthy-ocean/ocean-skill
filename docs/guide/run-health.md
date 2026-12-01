# Run health and input checks

Three functions check a ROMS run without any observations. They answer "is this run still sane?" and "were the model's inputs sane to begin with?". Each makes one streaming pass over catalog sources, never holds a whole file in memory, and returns an object you read as a table, a list of problems or report figures.

| You want to check | Call | Reads |
|---|---|---|
| the model output: blow-ups, drift, restarts | `om.health(source)` | a run's restart or history files |
| the river forcing | `om.rivers(source)` | a roms-tools river-forcing file |
| every input file of a run | `om.input_health([...])` | initial conditions, boundaries, surface forcing, restoring files |

The sources are catalog nicknames for your own run's files; the [shipped catalogs](../shipped-catalogs.md) hold observation products only. [Catalogs](catalogs.md) explains how to build them with code, and a suite's `refresh:` block builds them for a C-Star run. In a [suite](suites.md) each is a page kind (`health:`, `rivers:`, `inputs:`), so a whole check runs from YAML.

## Model output: `om.health`

```python
import ocean_metrics as om

h = om.health("my_run", time={"min": "2011-01-01"})
h.problems()               # what is wrong, most severe first
h.table()                  # a row per variable: its worst case over the run
h.drift()                  # percent change per year of each inventory
for suffix, fig in h.figures("summary"):
    fig.savefig(f"health{suffix}.png")
```

`source` is a ROMS run, typically its restart files. `time` picks the steps to scan: `None` (all), `"latest"`, or `{"min": ..., "max": ...}` with either key optional. `joins=` takes the start dates of the run's job segments, used only to shade segments on the inventory figures and to say a step falls at a segment join.

For every step and every 2-D and 3-D variable on rho, u or v points, it records:

- how many ocean cells are NaN or infinite, negative, or outside physical bounds (temperature and salinity ranges, speed and free-surface limits, pH, boundary-layer depths, and non-negative for any concentration);
- where the minimum and maximum are (lon, lat, depth);
- whether the field is zero everywhere, or an exact copy of another variable (an `ALK_ALT_CO2` identical to `ALK` means the perturbation never entered);
- the volume integral of every 3-D tracer, plus derived series: kinetic energy, the volume of hypoxic and suboxic water, the deep (below 1000 m) mean of temperature, salinity, oxygen and DIC, and the added-alkalinity or extra-carbon inventory of a CDR run.

Everything is masked with `mask_rho`, and layer thickness follows the free surface.

`problems()` returns plain dicts with a `kind` (`nonfinite`, `all_nan`, `negative`, `out_of_bounds`, `copy`, `all_zero`, `step` or `repeat`), a `variable`, a plain-words `message` and the numbers behind it. A sudden step means a change at least 20 times the series' median rate between adjacent restarts. Plankton pools are exempt, because a cold start's first days are spin-up. A variable negative in under 0.1% of its ocean cells at every step appears only in `table()`.

### The four figures

`figures(draw)` returns a list of `(suffix, Figure)` pairs, with `""` then `"-2"` and so on for a figure that spans pages.

| `draw` | Shows |
|---|---|
| `"summary"` | problems first, then the largest drifts, as text |
| `"integrity"` | a table per variable of its worst case, newest restart and extremes |
| `"inventory"` | series of every tracer inventory, kinetic energy, low-oxygen volumes, deep means and CDR differences |
| `"plankton"` | each plankton group's carbon, chlorophyll, phosphorus and iron and their ratios (empty for a run without them) |

### Cost and caching

The scan reads a block of levels at a time and reduces it in numpy, in a pool of threads, so memory stays at the cell volumes plus one block per thread. Each step's table is stored in the `health` [cache](caching.md) under a key that includes a sample of the step's data, so rerunning on a growing run reads only the new restarts, and a restart rewritten in place misses. `cache=False` recomputes everything.

Under `--smoke` (see [Suites](suites.md#checking-a-suite)) the grid is strided and restarts are thinned, so every figure says it is a test and the numbers are not physical.

## River forcing: `om.rivers`

A river-forcing file is indexed by river, not by grid cell, and a large domain has 100,000 or more rivers. `om.rivers` never loads the tracer array whole: it reads it in slabs and keeps what each figure needs.

```python
r = om.rivers("river_forcing", time="2011-06-15")
r.problems()               # out-of-range discharge or concentrations, as dicts
r.table()                  # each varying tracer's highest concentrations, over all times
for name, fig in r.figures("map"):
    fig.savefig(f"{name}.png")
```

`source` is a catalog entry made for a river file with `ocean_metrics.build.add_river_source`, or by a suite's `refresh:` block with `kind: river`. `time` is the forcing time shown in the histograms (the nearest step), or `None` for the first.

Real files are mostly rivers with no water or no grid cell, and the zero-flow ones carry absurd concentrations. So `r.classes()` sorts every river into active (a mouth and positive mean discharge), mouth but no flow, flow but no grid cell, or neither, and every concentration view uses active rivers at steps where they flow. A river's mouth is the weighted mean position of its grid cells, averaged on the circle so a river at the dateline is placed correctly.

| `draw` | Shows |
|---|---|
| `"map"` | river mouths over the domain, sized and colored by mean discharge, with the sample and extreme rivers tagged |
| `"histograms"` | log-scale histograms of discharge and every varying tracer, with the count outside the plausible range; constant tracers are listed in a note |
| `"sample"` | twelve rivers chosen by discharge (three small, three medium, three large, the three largest) through time |
| `"extremes"` | a table of each tracer's three highest concentrations over all times, and any below its lower bound |

`r.constant_tracers()` and `r.identical_tracers()` list tracers that are the same everywhere or equal to each other.

## Input files: `om.input_health`

`om.input_health` is the input-side twin of `om.health`. For every data variable of every source it reports the range, NaN, negative and out-of-bounds counts, whether it is all zero or constant, and whether it is a copy of another variable of the file.

```python
ih = om.input_health(["surface", "bry_south", {"name": "ic", "label": "Initial conditions"}],
                     time="2011-01", max_steps=200)
ih.table()                 # a row per source and variable
ih.problems()
for name, fig in ih.figures("integrity"):
    fig.savefig(f"{name}.png")
```

`sources` is a catalog name or a list of them. An element may be a mapping `{"name": ..., "label": ..., "vars": [...]}`, where `label` names the source on a figure and `vars` restricts the variables scanned. Nested lists are flattened. `time` takes `None`, `"latest"`, a date string (a year, month or day) or `{"min": ..., "max": ...}`, and is ignored by a climatology, which is always scanned whole. `max_steps=` thins each source's window to at most that many evenly spread steps, keeping the first and last.

Files from roms-tools and UCLA-ROMS do not apply `mask_rho` to their fields, so land holds junk. The statistics are masked with it anyway. A boundary entry carries the grid's own edge row or column, so its mask is that edge, and a source with no mask is scanned over every cell, which the figure says. Each variable's table is stored in the `inputs` cache, so a rerun reads none of the data again and a file rewritten in place misses.

The `table()` columns include `bound`, `n_steps`, `first_time`, `last_time`, `worst_pct_bad`, `worst_pct_neg`, the run-wide `min` and `max` with their locations, `mean`, `std`, `n_nonfinite`, `zero_steps`, `is_constant`, `copy_of` and a text `flags` column (`all zero`, `copy of X`, and so on).
