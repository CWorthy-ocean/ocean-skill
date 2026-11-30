# Comparisons

`om.compare` pairs a `reference` with a `test`, aligns them, and returns a
`ComparisonSet` you can plot, score and save. This page covers the arguments that decide
*what* gets compared. For how the result looks, see [plots](plots.md); for the numbers,
see [metrics and tables](metrics-and-tables.md).

## The basic call

Source names such as `GOM_bgc`, `run_new` and `his` stand for catalog entries you built
for your own model output (see [catalogs](catalogs.md#build-a-catalog)). Names such as
`woa23_nitrate_month01` are in the shipped catalogs.

```python
import ocean_metrics as om

comparison = om.compare(
    reference="woa23_nitrate_month01",   # observations
    test="GOM_bgc",                      # model output
    variables=["nitrate"],
    depths=["surface"],
)
comparison.plot()          # test | reference | difference maps
comparison.metrics()       # one row per comparison (see "Reading them" in metrics-and-tables)
```

`reference`, `test`, `variables` and `depths` each take a list, and `compare` fans over
all of them: one comparison per reference x test x variable x depth. `variables` is
required. A single name is the same as a one-element list.

The result is always a `ComparisonSet`, even for one member. It indexes like a list
(`comparison[0]` is a `Comparison`), plots as stacked rows, and has one metrics table for
the lot. A pair whose variable is missing, or whose catalog extents cannot overlap, is
skipped with a message instead of failing the call; pass `skip_missing=False` to raise.

## Nothing is reduced unless you ask

`compare` needs a single map (or line) to score. If a side still has a time axis, it
stops and tells you to choose, rather than averaging for you:

```python
om.compare(reference="woa23_nitrate_month01", test="GOM_bgc", variables=["nitrate"])
# ValueError: the test field still has ['time'] beyond its horizontal axes, so it is not
#   a single map. Collapse it with aggregate= (e.g. {"time": "mean"}) or narrow it with
#   select= (e.g. {"time": "2012-01"}); ...
```

The one default is vertical: an unset `depths=` means the surface. Everything else you
say with `select=` (narrow) and `aggregate=` (collapse).

## `select`: narrow an axis

`select` maps an axis name to what to keep:

```python
om.compare(
    reference="woa23_nitrate_month01", test="GOM_bgc", variables=["nitrate"],
    select={"time": "2012-01", "lon": {"min": -98, "max": -85}, "lat": {"min": 22, "max": 30}},
)
```

| Axis key | Accepts |
|---|---|
| `time` | a date string (`"2012-01"` selects the month), a `slice`, a list, or `"latest"` (the newest step of the test source) |
| `depth` | metres, `"surface"`, `"column"`, a `{"min", "max"}` band, or a list |
| `lon`, `lat` | a number, or a `{"min", "max"}` box |
| `month` | `1` to `12`, for a climatology's calendar axis |
| `transect` | a vertical section through the model; see [fields](fields.md#sections-and-transects) |

`depths=` is shorthand for `select={"depth": ...}` that also fans: `depths=("surface", 50,
100)` gives three comparisons. A depth band is a layer **average**; `{"min": 0, "max": 5,
"average": False}` keeps the observed levels unaveraged, for station references.

A `select` that narrows both horizontal axes to one lon/lat draws as lines, because there
is no map left to draw. The reference's grid decides the exact position (its nearest cell,
or its interpolated value with `method="bilinear"`), and the test is sampled there too.

## `aggregate`: collapse an axis

`aggregate` maps an axis to a reduction. The simple form is a name:

```python
om.compare(reference="woa23_temperature_monthly", test="all_the_rest",
           variables=["temperature"], aggregate={"time": "mean"})
```

Reductions are the names of xarray's reduction methods (`mean`, `median`, `min`, `max`,
`std`, `var`, `sum`, ...) plus `range` (max minus min). Aggregates run per side on the native grid *before* regridding. Reducing
both horizontal axes with `"mean"` is one area-weighted mean of the whole domain.

A dict form bins the time axis instead of collapsing it:

| Form | Result |
|---|---|
| `{"resample": "1MS", "reduce": "mean"}` | consecutive periods (`Jan 2012`, `Feb 2012`, ...) |
| `{"groupby": "month", "reduce": "mean"}` | a climatology: every January in one bin. `month`, `season` and any other `.dt` field work |

### Chains: statistics of a climatology

An axis's value may be a **list of steps**, applied in order, each acting on the axis the
previous one left. The variance of the seasonal cycle is "mean by month, then the variance
of those twelve":

```python
om.compare(
    reference="woa23_temperature_monthly", test="all_the_rest", variables=["temperature"],
    aggregate={"time": [{"groupby": "month", "reduce": "mean"}, "var"]},
)
```

| You want | `aggregate={"time": ...}` |
|---|---|
| Seasonal-cycle variance or std | `[{groupby: month, reduce: mean}, var]` (or `std`) |
| Seasonal range | `[{groupby: month, reduce: mean}, range]` |
| Interannual variability | `[{resample: 1YS, reduce: mean}, std]` |
| Variance of monthly means, interannual included | `[{resample: 1MS, reduce: mean}, var]` |
| Mean annual maximum (winter MLD, bloom peak) | `[{resample: 1YS, reduce: max}, mean]` |
| Mean diurnal range | `[{resample: 1D, reduce: range}, mean]` |
| Month-balanced annual mean with seasonal std | `[{groupby: month, reduce: mean}, {reduce: mean, spread: std}]` |

The table drops the quotes, as a suite YAML does; in Python write
`{"groupby": "month", "reduce": "mean"}`. The rules that keep a chain meaningful:

- a one-element list is the bare step, and an empty list is an error;
- `spread` belongs on the last step only;
- nothing can `groupby` or `resample` after a `groupby` (there is no time left to bin),
  and nothing can follow a step that collapsed the axis;
- the whole chain is checked before any data is read, and a month `groupby` followed by
  another step warns when fewer than twelve months are present.

Units follow the statistic: a variance is in squared units (`degC` becomes `delta_degC^2`,
drawn as `°C²`), and a std or range is in the *difference* of the field's units. Titles
lead with what was computed (`variance of monthly means over 2012-01-01 to 2012-12-31`),
and `title=` replaces any of it.

### Several statistics in one call

A **list of whole specs** (not the list of steps under one axis) fans like `variables=`
and `depths=`: one member per spec, crossed with the other fans. The mean and the
seasonal-cycle variance, at the surface and at 200 m, is four members and one plot:

```python
om.compare(
    reference="woa23_temperature_monthly", test="all_the_rest",
    variables=["temperature"], depths=["surface", 200],
    aggregate=[{"time": "mean"},
               {"time": [{"groupby": "month", "reduce": "mean"}, "var"]}],
).plot()
```

Each member is labeled by its statistic. Exact repeats are dropped with a note, and `[]`
is an error.

## `times`: one comparison per time bin

`aggregate` collapses time. `times=` keeps it as a fan, giving one comparison per bin so
the set plots (and plays) month by month:

```python
months = om.compare(
    reference="GOM_bgc_hindcast", test="GOM_bgc_forecast", variables=["nitrate"],
    times={"resample": "1MS", "reduce": "mean"},
)
months.plot()                  # one row per month actually present
months.movie(save="months.mp4")
months.metrics_series()        # RMSE and bias through time
```

`times=` also takes `{"groupby": "month" | "season", ...}` or an explicit list of times.
`"reduce": "pool"` keeps each bin's steps as samples of one score instead of averaging
them. The bins come from the **test** source's calendar, so `times=` suits two sources that
share one (two model runs, a model against a satellite record). Against a climatology
with no decoded calendar, use the pair-spec form below.

## `over`: keep an axis and score along it

When the reference varies in time as well as space (a satellite record, not a climatology),
averaging time away answers a different question. Name the axis and every metric is
computed cell by cell along it:

```python
scored = om.compare(
    reference="modis_chl_daily", test="GOM_bgc", variables=["chlorophyll"],
    select={"time": slice("2012-01", "2012-06")},
    over="time",                      # keep the axis and score against it
)
scored.plot()                              # bias | crmsd | corr | sigma_ratio, as maps
scored[0].pointwise_metrics("rmse", "n")   # any registered metric, as an xr.Dataset
scored.metrics()                           # the same numbers over space and time
```

`over` is `"time"` or `"Z"` (depth). You rarely need to spell it out: a station reference
implies it, and so does a `select` pinning both horizontal axes to a point. See
[skill maps](plots.md#skill-maps) for the per-cell maps.

## Station, profile and transect references

When the reference is a **place** rather than a field, there is no map: the comparison is
that place through time. The catalog already says so (`featureType: timeSeries`), and each
comparison records what decided its figure in `family_reason`.

```python
papa = om.compare(
    reference="ooi-gp03flma-rim01-02-ctdmog040",   # a Station Papa CTD
    test="oceansoda",                          # a monthly gridded product
    variables=["temperature"],
    aggregate={"time": {"resample": "MS", "reduce": "mean"}},
)
papa.plot()                  # reference solid, test dashed, on one time axis
papa[0].family_reason        # why this drew as lines and not as maps
```

The model side is *sampled at the station*: the nearest cell by default, or
`method="bilinear"` to interpolate. The offset between station and grid is reported in the
aligned result's attrs. Left alone, a 15-minute mooring is coarsened into the product's own
months with a warning; saying so in `aggregate` records the choice.

For vertical references:

- A `profile` reference (a cast, WHOTS, Argo) implies `over="Z"`. The test is put on the
  reference's own levels, taking the model level nearest each one at every time step, or
  interpolating with `depth_method="interp"`.
- A `timeSeriesProfile` reference has both axes. Pin a depth to one number and you get a
  mooring series; pin a time to one instant (or one entry of `times=[...]`) and you get a
  cast. Narrow *neither* and both stay standing, every sampled `(time, depth)` pair is
  matched and pooled into one metric, and it draws as `time_depth`.
- `depths=` is unnecessary for these: left unset, `compare` reads the reference's own
  levels off the source.
- A `trajectoryProfile` (a CTD line) compares as one transect; see
  [catalogs](catalogs.md#ctd-transects).
- Matching a model **section** against a dataset works the same way: the reference is
  sampled at exactly the points the model's path resolved to. It needs an explicit
  `select={"depth": [...]}` list. See [fields](fields.md#sections-and-transects) for the
  transect forms.

## Pair-specs: different recipes per side

A **pair-spec** is `{"test": ..., "reference": ...}`. Use it where the two sides genuinely
need different recipes for the same quantity. It works on `variables`, `select`,
`aggregate`, `qc`, `subtract_mean` and `detide`.

**Variable.** A model computes mixed layer depth from temperature and salinity; an
observational climatology ships it as a plain field:

```python
om.compare(
    reference="holte_talley_mld_clim", test="GOM_his",
    variables=[{
        "test": {"calculate": "mld", "method": "density_threshold"},
        "reference": "mld_by_sigma_theta",
    }],
    select={"test": {"time": "2010-08"}, "reference": {"month": 8}},
    aggregate={"test": {"time": "mean"}, "reference": {}},
)
```

Both sides resolve to the same criterion, so this scores like against like. The sides are
narrowed differently because they are different kinds of time: the model run is a record
(August 2010, averaged), and the Argo product is a climatology whose axis is the calendar
`month`. Without a `standard_name` in the spec, a pair-spec is assumed to score a quantity
against itself, so a mismatch between what its two sides resolve to is a warning. Set
`"standard_name"` to say the difference is intended, or to name the figure.

**Select and aggregate.** When the *axes* don't match, give each side its own. A multi-year
model against a WOA monthly climatology (whose `time` is read undecoded, since it has no
calendar year):

```python
om.compare(
    reference="woa23_nitrate_month01", test="GOM_bgc", variables=["nitrate"],
    aggregate={"test": {"time": {"groupby": "month", "reduce": "mean"}},
               "reference": {"time": "mean"}},
    select={"test": {"month": 1}, "reference": {}},
)
```

The model needs a monthly climatology of its own, then one month picked out. The reference
just has its one step meaned away. `select={"month": 1}` is deferred until the aggregate has
created that axis. `depths=` and `select={"depth": ...}` still apply to both sides at once.
A one-sided dict in `select` or `aggregate` is refused as a likely typo, but a one-sided
`subtract_mean={"test": True}` is accepted, with the other side defaulting to `False`.

## `selects`: labeled selections in one call

`selects={label: select}` fans one comparison per labeled select, merged over the shared
`select=`. An entry may be `{"select": ..., "aggregate": ...}` to carry its own aggregate,
which is how a lon-mean slab sits beside a plain transect:

```python
om.compare(
    reference="woa23_temperature_monthly", test="his",
    variables=["temperature"], select={"depth": [0, 50, 100, 200]},
    aggregate={"time": "mean"},
    selects={
        "Equator": {"transect": {"lat": 0}},
        "180-160W": {
            "select": {"lon": {"min": 180, "max": 200}, "lat": {"min": -30, "max": 30}},
            "aggregate": {"time": "mean", "lon": "mean"},
        },
    },
).plot()          # section rows, titled by the labels
```

## Removing a lane's mean or the tide

`subtract_mean` removes a scalar offset (a datum, a model's drift) from either lane or both
before scoring. `detide` removes the tide with the PL33 low-pass filter (a 33-hour
half-amplitude FIR), run on each lane at its native sample rate before alignment:

```python
raw = om.compare(reference="tide_gauge", test="his", variables=["zeta"])
demeaned = om.compare(reference="tide_gauge", test="his", variables=["zeta"],
                      subtract_mean=True)
detided = om.compare(reference="tide_gauge", test="his", variables=["zeta"],
                     detide={"T": 72})        # a 3-day low-pass instead of 33 h
(raw + demeaned + detided).target()
```

Both take `True` (both lanes), `"test"` or `"reference"`, or a pair-spec; `detide` also
takes `{"T": hours}`. They show up in `.metrics()` as the always-present `demeaned` and
`detided` columns (and `subtracted_mean_*`), and what was removed is never drawn on the
figure. `subtract_mean` shares its raw twin's cache entry. `detide` changes the data, so it
is part of the cache key. A demeaned point lands on the *same spot* as its raw twin on a
Taylor diagram (centered moments are blind to an offset) but apart on a target diagram, whose
axis is bias.

The filter is also available on its own, for a time series or a time-by-depth dataset:

```python
subtidal = om.detide(om.read("tide_gauge"))            # DataFrame in, DataFrame out
tidal = om.detide(ds["zeta"], component="tidal")       # the removed tide itself
```

Edges are NaN: the centered window has no full window within about `T` hours of either end.

## Alignment options

| Argument | Controls |
|---|---|
| `method` | regridding: `"conservative_normed"` (default), `"conservative"`, `"bilinear"`, `"nearest"`. Against a station it is read as `"nearest"` unless you ask for interpolation. |
| `time_method` | how kept time axes are matched: `"auto"` (default), `"mean"`, `"nearest"`, `"exact"`; `"interp"` for stations and profiles |
| `depth_method` | model to target depths: `"nearest"` (default) or `"interp"` |
| `tolerance` | widens a nearest match in time or position |
| `min_coverage` | minimum valid fraction a regridded cell needs (default 0.5) |
| `min_pairs` | minimum matched steps per cell under `over=` before pointwise metrics are reported (default 5) |
| `metrics` | which metrics the maps and diagrams draw (default `bias`, `crmsd`, `corr`, `sigma_ratio`); `.metrics()` always reports all of them ([metrics](metrics-and-tables.md)) |
| `depth_origin` | how observed depths are referenced; overrides the catalog ([depth conventions](catalogs.md#depth-conventions-and-time-zones)) |
| `cache`, `refresh` | per-call cache control ([caching](caching.md)) |
| `notes` | free text shown in the "User notes" column of a metrics table; not part of the cache key |

When the two sides are on different grids, the one on the finer grid is regridded onto the
coarser one.

## Working with a set

A `ComparisonSet` is the unit you plot, score and combine:

```python
runs = om.compare(reference="run_baseline", test="run_new", variables=["nitrate"],
                  aggregate={"time": "mean"})
runs.summary()                # Taylor + target diagrams side by side
runs.metrics()                # one tidy row per comparison
runs.write_metrics("out")             # tidy CSV at out/metrics/metrics.csv
runs.save("run_check")        # figure + metrics under output/run_check/
```

**Pool sets you already have** onto one diagram, without rebuilding them. A pool may span
several references or aggregations, and may mix a station series with a gridded field,
since a metrics record is a handful of scalars either way:

```python
om.summary([nutrients, depths, one_off])              # Taylor + target, pooled
om.summary({"hindcast": nutrients, "forecast": v2})   # or name the groups yourself
om.summary(nutrients, kind="taylor")                  # just one diagram
pooled = nutrients + depths                           # a real set: .metrics(), .save()
```

Points are named by whatever varies across the pool (variable, depth, model, reference).

**Combine members within a set** with `average` and `pool`. They both fold a group into one
comparison and differ in what the members are to each other:

- `average(by=...)` treats members as the same thing observed in several places and
  averages them point by point, so a station's identity is gone before scoring.
- `pool(by=...)` treats every matched pair as a **sample** and scores the pile. Six pairs
  from two stations make six samples, so the correlation also reflects how the stations
  differ from each other. This is what "station average" usually means for a score.

`by` is `"variable"` (the default), `"depth"`, `"time"`, `"test"`, `"reference"`,
`"demeaned"`, `"detided"`, or a list of them.

**Select and rename.** `sel(...)` narrows a set to members matching every filter
(`variable`, `source`/`test`, `reference`, `depth`, `time`, ...; a list matches any of
them), and `relabel(depth=..., time=...)` renames the labels the records carry, in every
place a label is read:

```python
pooled = comp.pool(by=["variable", "depth", "time"]).relabel(
    time={"MAMJJASON": "Mar-Nov"},
    depth={"0-5 m": "Surface", "20-65 m": "Deep"},
)
pooled.sel(depth="Surface").summary(color_by="variable", marker_by="time")
```

`variable=` in `sel` matches through the [vocabulary](variable-specs.md), so `"temp"`,
`"temperature"` and the CF name pick the same members, and a broad name such as `"mld"`
also picks its specific definitions. In `compare(reference=om.find(...), test="his")`, the
stations are the *reference* lane, so narrow to one with `.sel(reference="HV1")`.

Other set methods (`movie`, `taylor`, `target`, `portrait`, `table`, `metrics_series`,
`map_metrics`, `map_locations`) are covered in [plots](plots.md) and
[metrics and tables](metrics-and-tables.md).
