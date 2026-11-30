# Metrics and tables

Every comparison is scored once the two sides are [aligned](comparisons.md). This page lists the metrics that come out, how to read them as numbers, and how to turn them into a table for a paper.

```python
import ocean_metrics as om

comparison = om.compare(reference="woa23_nitrate_month01", test="GOM_bgc",
                        variables=["nitrate"], depths=["surface"])
comparison.metrics()       # a DataFrame, one row per comparison
comparison.save("gom_nutrients")   # figure + metrics CSV under the outputs tree
```

## The metrics

All metrics come from one registry (computed with xskillscore), so a number in the CSV, a point on a Taylor diagram and a cell of a skill map are the same statistic. Differences are always `test − reference`.

| Name | Meaning | Units |
|---|---|---|
| `bias` | mean error, `test − reference` | the variable's |
| `rmse` | root-mean-square error | the variable's |
| `mae` | mean absolute error | the variable's |
| `crmsd` | centered RMS difference, `sqrt(rmse² − bias²)` | the variable's |
| `corr` | Pearson correlation | none |
| `r2` | squared Pearson correlation, `corr²` | none |
| `sigma_ratio` | standard deviation of test over reference (NaN where the reference is flat) | none |
| `std_test`, `std_reference` | standard deviation of each side | the variable's |
| `mean_test`, `mean_reference` | mean of each side | the variable's |
| `n` | number of valid pairs | count |

`r2` is the share of the reference's variance the test tracks. It is not the coefficient of determination `1 − SSE/SST`, which can go negative and counts bias against the model.

Only cells finite in both lanes are used, so every metric describes the same sample. A gridded pair is weighted by `cos(latitude)`. Stations, profiles, sections and pooled sets are unweighted, and `n` counts time steps, levels or section cells rather than map cells. A record with fewer than 30 samples warns that its metrics are weakly constrained.

### Reading them

`compare()` returns a `ComparisonSet`, and its `.metrics()` returns a pandas DataFrame with one row per comparison and a column for every metric in the table above. A single `Comparison` (`comparison[0]`) returns its row as a dict. Beside the metrics each row carries identifying columns:

| Column | Holds |
|---|---|
| `variable`, `test`, `reference` | what was compared |
| `depth`, `time` | the selection, spelled the way the figure titles it |
| `regrid` | the regrid method |
| `weighted` | whether the metrics were area-weighted |
| `n_eff` | the effective number of independent samples, from lag-1 autocorrelation (series, profiles, time-depth and gridded pairs) |
| `demeaned`, `detided` | always present, so `color_by="demeaned"` splits a pool of raw and processed twins |
| `subtracted_mean_test`, `subtracted_mean_reference` | the offset removed by `subtract_mean=`, when used |
| `station_lon`, `station_lat` | the position of a station comparison |
| `notes` | display text from `compare(notes=...)` |

```python
runs = om.compare(reference="run_baseline", test="run_new", variables=["nitrate"])
runs.metrics()                      # DataFrame, one row per comparison
runs.write_metrics("out/")          # out/metrics/metrics.csv (and a .txt rendering)
runs[0].metrics()                   # a single comparison's record
```

`compare(metrics=(...))` chooses which metrics the maps and diagrams draw; `.metrics()` always reports every one. When `over=` scores an axis, `comparison.pointwise_metrics("rmse", "n")` returns the same metrics as maps in an `xarray.Dataset`, and `.metrics()` is the overall value over space and the axis together (see [skill maps](plots.md#skill-maps)).

### Removing an offset or the tide first

`compare(subtract_mean=True)` removes a scalar offset (a sea-level datum, a model's drift) from either lane or both before scoring. It shares its raw twin's cache entry. `compare(detide=True)` removes the tide with the PL33 low-pass filter (33-hour half amplitude) on each lane at its native sample rate before alignment. `detide={"T": 72}` swaps in a 3-day low-pass. Detiding changes the data, so it joins the cache key. Both accept `True`, `"test"`, `"reference"` or a `{"test": ..., "reference": ...}` pair.

```python
raw = om.compare(reference="tide_gauge", test="his", variables=["zeta"])
detided = om.compare(reference="tide_gauge", test="his", variables=["zeta"], detide=True)
(raw + detided).target()      # the detided point moves off the raw one
```

The same filter runs standalone: `om.detide(om.read("tide_gauge"))`, with `component="tidal"` for the removed tide. Edges are NaN, about one window wide.

### Adding a metric

A new score is one `Metric` registered in `ocean_metrics.metrics.REGISTRY` through `ocean_metrics.metrics.register`, plus a color policy. Both `.metrics()` and the pointwise maps pick it up with no further change.

## Metrics tables

`om.table()` and `ComparisonSet.table()` turn comparisons into a publishable table of selected metrics: one row per variable, station or depth, with optional seasonal sub-rows, several values per cell, a Type column and notes. It is the portrait scoreboard without the picture. It uses the same records, the same pivot and the same number formatting, and it pools its input the way `om.summary` does. That input can be a `Comparison`, any nesting of lists and tuples of comparisons and sets, or a `{name: comparisons}` dict whose names become a `group` field.

```python
om.table([ctd, velocity, alk], metrics=("bias", "rmse", "r2"))
cs.table(metrics=("bias", "rmse"), rows="variable", cols="test", save="skill.tex")
```

### Parameters

| Parameter | Default | Effect |
|---|---|---|
| `metrics` | `bias, rmse, crmsd, corr, sigma_ratio, n` | metrics to show, in column order (`r2` is available). A name no record carries raises |
| `rows` | `"label"` | a record field (`"variable"`, `"depth"`, `"test"`, ...) or `"label"`, the pooled name |
| `cols` | `None` | `None`: the columns are the metrics. A field name (`"test"`): every metric side by side per level |
| `split` | `None` | `{"bias": "time"}` breaks those metrics out by that field's levels (the seasons of a `times={"seasons": [...]}` comparison). The other metrics read the whole-record comparison. One split field per table |
| `split_all` | `None` | text such as `"Mar–Nov"`: adds each split metric's whole-record value as one more line (or column) after the levels |
| `layout` | `"rows"` | how `split=` is drawn: `"rows"` makes merged sub-rows, `"columns"` makes `(metric, level)` column groups that read the same in every format |
| `join` | `None` | `{"r2": "depth"}` puts records that differ only in that field in one cell, joined by ` / `. A missing level shows `–` |
| `join_labels` | built in | `{"depth": ["surface", "column"]}` renames the joined levels |
| `headers` | built in | display names, `{"r2": "R²", "label": "Variable"}` |
| `units` | `True` | units in the header for one variable, or a per-row Units column when they differ |
| `round` | `True` | two decimals for a dimensionless metric, an integer for a count, three significant figures otherwise. `to_dataframe()` is always unrounded |
| `info` | `None` | `{"SST": {"Type": "CTD"}}`: text columns keyed by row label |
| `notes` | `None` | `{"SST": "ice-free months only"}`: the User notes column |
| `auto_notes` | `True` | a generated Notes column (depth, time window, station or sample average, demeaned, detided). `False` drops it, a callable `record -> str` replaces it, a dict overrides rows |
| `save` | `None` | write the table, format by suffix |

Index levels are labeled the way the summary diagrams label them, so a depth band reads `0-100 m`.

`compare(..., notes="...")` stores display text on the comparison and its metrics record, so it travels into any later table. It is not part of the cache key. In a [suite](suites.md#the-compare-page) it is the `notes:` key of a `compare:` page. A `table(notes=...)` entry overrides it.

### A worked example

Variables down the side. Sea surface temperature and salinity get their bias split by season, R² and RMSE are joined as surface / water column in one cell, and velocity and alkalinity have a whole-record row only:

```python
whole = om.compare(reference="ctd_sst", test="his", variables=["temperature"])
seasonal = om.compare(reference="ctd_sst", test="his", variables=["temperature"],
                      times={"seasons": ["MAM", "JJA", "SON"]})
om.table(
    [whole, seasonal, velocity, alk],
    metrics=("r2", "rmse", "bias"),
    split={"bias": "time"},                               # bias by season
    join={"r2": "depth", "rmse": "depth"},                # surface / column in one cell
    join_labels={"depth": ["surface", "column"]},
    headers={"label": "Variable", "bias": "Bias"},
    info={"SST": {"Type": "CTD"}, "Velocity east": {"Type": "ADCP"}},
    notes={"SST": "ice-free months only"},
)
```

`to_markdown()` of such a table (illustrative numbers):

| Variable | R² (surface / column) | RMSE (surface / column) | Season | Bias | Units | Type | User notes |
| :--- | :---: | :---: | :--- | :---: | :--- | :--- | :--- |
| SST | 0.90 / 0.85 | 0.5 / 0.4 | MAM | 0.21 | °C | CTD | ice-free months only |
|  |  |  | JJA | 0.32 |  |  |  |
|  |  |  | SON | -0.13 |  |  |  |
| Velocity east | 0.36 / – | 0.07 / – |  | 0.01 | m/s | ADCP |  |

A row with no seasonal records gets one line holding its whole-record value, and a joined level a row lacks shows `–`. The Units column appears because the rows' units differ.

### Output formats

`table()` returns a `MetricsTable`. Every writer reads one internal layout, so merged cells behave the same everywhere.

| Use | What you get |
|---|---|
| shown in a notebook | a styled HTML table with real merged cells |
| `print(t)` | aligned plain text |
| `t.to_markdown()` | a pipe table; a merged cell is written once, the cells below left blank |
| `t.to_latex()` | a `booktabs` table with `\multirow`; the preamble needs `\usepackage{booktabs,multirow}` |
| `t.to_html()` | the notebook HTML, as a string |
| `t.to_dataframe()` | the underlying DataFrame for more pandas work |
| `t.to_tidy()` | the tidy long form, one line per number |
| `t.to_figures()` | the table drawn as matplotlib figures, for a PDF report |
| `save="x.tex"` or `t.save("x.md")` | `.tex`, `.md`, `.html` or `.csv`, picked by suffix |

In a suite, `summary: {kind: table}` draws the table into the report and writes it to a CSV.

## Pooling stations

A mooring network or a campaign of casts is many separate comparisons. There are two ways to fold them together, and they answer different questions.

| | `ComparisonSet.average(by=...)` | `ComparisonSet.pool(by=...)` |
|---|---|---|
| What it does | lines the members up point by point and averages them into one composite series | puts every matched pair of every member in one pile |
| A station's identity | gone before scoring | kept as samples, so station-to-station differences count |
| Members of different shape | refused | fine (a series, a profile and a single value pool together) |
| Drawable with `.plot()` | yes | no: no time or depth axis is left |
| Use for | a fjord-wide series from several casts | a skill table across stations |

`by=` is one of `"variable"` (default), `"depth"`, `"time"`, `"test"`, `"reference"`, `"demeaned"`, `"detided"`, or a list. Name every dimension that varies across a group, or the pooled record carries only its first member's value for it.

```python
pooled = om.compare(reference=["ctd_station_HV1", "ctd_station_HV5"], test="his",
                    variables=["temperature", "salinity"])
averaged = pooled.average(by="variable")    # one composite series per variable
averaged.plot()
```

"Station average" in a table means pooled samples. A skill table over variable, depth layer and season looks like this:

```python
comp = om.compare(reference="ctd_stations", test="his", variables=["temperature", "salinity"],
                  depths=[{"min": 0, "max": 5}, {"min": 20, "max": 65}],
                  aggregate={"Z": "mean"},
                  times={"seasons": ["MAM", "JJA", "SON"]})
table = comp.pool(by=["variable", "depth", "time"]).metrics()   # one row per variable x layer x season
```

`times={"seasons": [...]}` keeps all of a season's samples, unlike `{"groupby": "season", "reduce": "mean"}`, which gives one value per season. A depth band is a layer average. Add `"average": False` to the band and drop the vertical aggregate to pool every observed level in the layer as its own sample (casts, bottles, ADCPs and moorings, from saved pairs).

A pooled record is a plain pile of samples: unweighted, with no station position and no `n_eff`. It feeds `.metrics()`, `.target()`, `.taylor()` and `om.table`.

### Renaming the levels

`relabel()` renames layers and seasons once, and the new names show in `.metrics()`, `.sel()`, tables and every diagram's legend. `level_labels=` on a summary plot renames for that figure only.

```python
pooled = comp.pool(by=["variable", "depth", "time"]).relabel(
    depth={"0-5 m": "Surface", "20-65 m": "Deep"}, time={"MAMJJASON": "Mar–Nov"})
pooled.sel(depth="Surface").summary(color_by="variable", marker_by="time")
```

The original set is unchanged. Relabel after `pool()`, which is the usual order.
