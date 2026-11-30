# Concepts

ocean-metrics reads two things, lines them up in space and time, scores the match, and
draws it. This page names the parts so the rest of the guide reads easily.

## Reference and test

Every comparison has two sides, and you label them when you call `om.compare`, not in
a catalog:

- **`reference`** is what you trust: observations, a climatology, a baseline run.
- **`test`** is what you are judging: your model output.

The roles decide three things:

- the sign of the difference, always `test - reference`;
- which side is moved onto the other during alignment (the one on the finer grid,
  whichever that is, is regridded to the coarser one);
- the styling: reference solid, test dashed.

Because roles are set per call, comparing two model runs is the same call with a model
as the reference:

```python
import ocean_metrics as om

runs = om.compare(
    reference="run_baseline", test="run_new",
    variables=["nitrate"], aggregate={"time": "mean"},
)
```

A single source with nothing to compare against is a [field](fields.md): same
pipeline, no reference.

## The pipeline

Every call runs the same four stages. Each stage has one job and hands a standard
object to the next.

| Stage | What happens | You steer it with |
|---|---|---|
| **read** | Open a catalog entry and standardize it: CF names, a depth axis, a land mask. ROMS output gets its s-coordinate depths and curvilinear grid from a thin adapter. | the [catalog](catalogs.md) entry |
| **select / reduce** | Narrow each side (a month, a depth, a box) and collapse axes you don't want standing (a time mean). | `select=`, `aggregate=`, `depths=`, `times=` |
| **align** | Put the two sides on one grid and one set of times. Gridded data is regridded with xESMF; station data is sampled at its position. | `method=`, `time_method=`, `depth_method=` |
| **metrics, plot** | Score the aligned pair (bias, RMSE, correlation, ...) and draw it. | `.metrics()`, `.plot()` |

Two things follow from this shape:

- **Nothing is reduced unless you ask.** `om.compare` needs one map (or one line) to
  score, so if a side still has a time axis it stops and tells you to choose,
  rather than averaging behind your back. See [comparisons](comparisons.md).
- **The kind of source picks the figure.** A catalog entry declares a CF
  `featureType` (`grid`, `timeSeries`, `profile`, `trajectoryProfile`,
  `timeSeriesProfile`, ...). Together with what your `select` leaves standing, that
  chooses the plot family: maps for a grid, lines for a mooring, a depth profile for a
  cast. Each comparison records its reason in `family_reason`.

## Sources, variables and names

A **source** is one catalog entry, addressed by name (`"woa23_nitrate_month01"`).
`om.find` searches sources; `om.read` opens one as an `xarray.Dataset` or a pandas
`DataFrame` (for tables). A **variable** is asked for by whatever name you know it
by. The package resolves it through a shared [vocabulary](variable-specs.md), so
`"nitrate"`, `"NO3"` and the CF standard name all find the same thing, in WOA (per unit
mass) and in a ROMS run (per unit volume) alike, with the units converted for you.

## Static and interactive output

Every plot goes through one description of the figure, drawn by one of two renderers.
Switching is one argument and nothing else changes:

```python
comparison.plot()                       # matplotlib: a static figure
comparison.plot(renderer="holoviews")   # the same plot, interactive (hover, zoom)
comparison.plot(renderer="both")        # static and interactive side by side
```

`renderer=` is accepted by `.plot()`, `.movie()`, `.summary()` and the other drawing
methods on comparisons, fields and sets. See [plots](plots.md) for what each family looks
like and how to style it.

## Lazy and cached evaluation

Reading and aligning are the costly steps, so the package is careful about when it
does them:

- **Opening is lazy.** `om.read` and `om.field` hand back arrays that load only what a
  later step needs.
- **`om.compare` aligns and caches.** It reads both sides, reduces and regrids them,
  and stores the small aligned result on disk. A repeat call with the same sources,
  variable and selection, from a new kernel or tomorrow, is a read rather than a
  recompute. `.plot()` and `.metrics()` then work from that result.
- **The cache is keyed on identity, not file contents.** It records which catalog entry
  and which selection, not the bytes. If you rerun a model in place under the same
  name, clear the cache or pass `refresh=True`. See [caching](caching.md).

```python
om.cache.info()        # where the cache lives and how big it is
om.cache.clear()       # empty it; everything in it is reproducible
```

## Next

- [Catalogs](catalogs.md): where sources come from, and how to add yours.
- [Comparisons](comparisons.md): `om.compare` in full.
- [Variable specs](variable-specs.md): names, combinations and calculators.
