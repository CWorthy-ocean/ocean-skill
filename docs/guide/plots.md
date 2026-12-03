# Plots and movies

Every result you can hold, a `Field`, a `FieldSet`, a `Comparison` or a `ComparisonSet`, draws itself with `.plot()`. You do not pick a chart type. The data's shape picks the figure, and the same call switches between a static figure and an interactive one.

```python
import ocean_metrics as om

NITRATE = "mole_concentration_of_nitrate_in_sea_water"

comparison = om.compare(
    reference="woa23_nitrate_month01",
    test="GOM_bgc",
    variables=[NITRATE],
    depths=["surface"],
)

comparison.plot()                      # test | reference | difference maps
comparison.plot(renderer="holoviews")  # the same figure, interactive
comparison.plot(save="nitrate.png")    # write it as well as return it
```

This page is about drawing. [Comparisons](comparisons.md) and [fields](fields.md) explain how to build the objects, and [Metrics and tables](metrics-and-tables.md) covers the numbers. [Plot styling](plot-styling.md) lists every option that changes how a figure looks.

## What gets drawn

The family of figure comes from the data's own shape, not from an argument. `Field.family` and `Comparison.family` name it, and `family_reason` says why.

| The data left standing | Figure (family) | Looks like |
|---|---|---|
| lon and lat, maybe one time or depth | maps (`field_facet`, `field_row`, `field_grid`) | one panel per standing time or depth; a comparison is `test \| reference \| difference` |
| one place, time on the axis | `series` | lines over time, reference solid, test dashed |
| one place, depth on the axis | `profile` | value on x, depth on y with the surface at the top |
| one place, time and depth both | `time_depth` | color is the value, time on x, depth on y |
| a path or a box averaged along one axis | `section` | depth against along-path distance, latitude or longitude |
| a scored axis (`over=`) | `skill_map` | one map per metric |

```python
papa = om.compare(
    reference="ooi-gp03flma-rim01-02-ctdmog040",   # a Station Papa CTD
    test="oceansoda_ethz",                          # a monthly gridded product
    variables=["temperature"],
    aggregate={"time": {"resample": "MS", "reduce": "mean"}},
)
papa.plot()                # lines, because the reference is a time series
papa[0].family_reason      # why it drew as lines and not as maps
```

Things that are always true, whichever family draws:

- A selection that narrows both horizontal axes to one lon/lat draws as a line.
- The reference is solid and the test is dashed.
- A bare model grid defaults to its surface for a map. Pass `select={"depth": ...}` for anything else.
- Nothing is reduced unless you ask. A time axis you left standing becomes panels (or frames).

## Renderers

`renderer=` is the only switch between static and interactive output.

| `renderer=` | Output | Notes |
|---|---|---|
| `"matplotlib"` (default) | a static `Figure` | the `*_kwargs` styling dicts apply here only |
| `"holoviews"` | an interactive holoviews/bokeh object | hover, zoom, a basemap under maps (`tiles=`) |
| `"both"` | the two side by side | for checking that a renderer swap changes only the backend |

`title`, `metric_keys`, `vmin`, `vmax` and `shared_limits` are honored by both renderers. Passing a matplotlib-only styling dict to the interactive renderer warns once and drops it. See [Plot styling](plot-styling.md).

`save=` on any `.plot()` writes the figure by file extension. `.save(project)` on a `Comparison`, `ComparisonSet` or `Field` writes the figure and the metrics under the [outputs tree](caching.md#outputs).

## Maps

A model field with a standing time axis becomes one panel per step. `aggregate=` chooses the cadence:

```python
run = om.field(
    "GOM_bgc",
    NITRATE,
    select={"time": slice("2012-01", "2012-06"), "depth": "surface"},
    aggregate={"time": {"resample": "1MS", "reduce": "mean"}},
)
run.plot()    # six monthly means on one shared color scale
```

`resample` gives consecutive periods (`Jan 2012`, `Feb 2012`) and `{"groupby": "month"}` gives a climatology (`Jan`, `Feb`). The panels label themselves differently so the two cannot be confused. A selection that starts or ends mid-period warns, because those panels average over part of a month.

Several depths make the depths the rows and the months the columns. Each row keeps its own color scale unless you pass `shared_limits=True`.

```python
om.field(
    "GOM_bgc",
    NITRATE,
    select={"time": slice("2012-01", "2012-06"), "depth": [0, 50, 100]},
    aggregate={"time": {"resample": "1MS", "reduce": "mean"}},
).plot()    # 3 depths x 6 months
```

`select={"sigma0": [24.5, 25.5, 26.5]}` draws isopycnals instead of depths (ROMS sources only).

A set of comparisons stacks as rows:

```python
depths = om.compare(reference="woa23_nitrate_month01", test="GOM_bgc",
                    variables=[NITRATE], depths=("surface", 50, 100))
depths.plot()    # three rows, stacked
```

Options you will reach for: `robust=True` clips the color range to the central 80%, `domain=` frames a lon/lat box, `ncols=`/`nrows=` shape the grid, and `title=` replaces the default `variable · depth · time` title (`title=""` drops it). Every `compare()` row also prints its bias, RMSE and correlation in a corner box (`metric_keys=` picks which).

### Contour lines over maps and sections

`contours=` draws black, labeled lines of a second field over the fill, in both renderers. Build the overlay the same way as the plotted object so it sits on the same facet axes. It may be a different variable and depth range.

```python
omz = om.field(
    "pacmed_roms",
    {"calculate": "thickness", "variable": "oxygen", "below": 50},
    select={"time": "2012-06"},
)
o2_mean = om.field(
    "pacmed_roms", "oxygen",
    select={"time": "2012-06", "depth": {"min": 200, "max": 500}},
    aggregate={"depth": "mean"},
)
omz.plot(contours=o2_mean, contour_levels=[5, 20, 60], contour_kwargs={"colors": "k"})
```

`contours=True` draws the plotted object's own lines. Over a comparison, the test lines go on the test panel and the reference lines on the reference panel, and the difference panel gets none. Movies, skill maps and time-depth panels refuse `contours=`. `mark="contourf"` fills a section with smooth bands (`fill_levels=` sets their number). See [Plot styling](plot-styling.md#smooth-fills-and-contour-line-overlays-markcontourf-contours) for the full set of options.

## Series, profiles and time-depth

A point selection draws a line over whatever axis survives:

```python
om.field(
    "run_new", NITRATE,
    select={"lon": -144.25, "lat": 50.0, "time": slice("2012-01", "2012-12")},
).plot()    # one solid line
```

A list of variables fans into a `FieldSet` on one figure. Two share a panel with the second on a secondary axis (`secondary_y=False` stacks them), and three or more each get a row.

```python
om.field(
    "run_new", ["temperature", "salinity", "oxygen"],
    select={"depth": ["surface", 100, 200]},
    aggregate={"lon": "mean", "lat": "mean"},
).plot()    # a whole-domain mean: three panels, three lines each
```

Pin one lon/lat and leave depth standing to get a profile. Several times at one place overlay as casts:

```python
om.field(
    "run_new", NITRATE,
    select={"lon": -144.25, "lat": 50.0, "depth": "column",
            "time": ["2013-06-15", "2013-09-15"]},
).plot()    # two casts, one legend entry each
```

`select={"depth": "column"}` reaches every native model level. A comparison against a real profile or a `timeSeriesProfile` station draws the same way and is scored over depth (`over="Z"`, usually inferred).

A station with both time and depth left standing draws one `time_depth` panel. A comparison draws a `test | reference | difference` row of them:

```python
om.field("ctd_station_HV5", "sea_water_temperature").plot()
om.compare(reference="hvalfjordur_hv1", test="run_new", variables=["temperature"]).plot()
```

### Highlight bands on time series

`highlight=` shades labeled stretches of the time axis behind the lines, in both renderers. Colors already mean variable, so the bands are light gray.

```python
series = om.compare(reference="ctd_station_HV1", test="his", variables=["temperature"])
series.plot(highlight="seasons")                           # DJF / MAM / JJA / SON
series.plot(highlight={"seasons": ["AMJ", "JAS", "ON"]})   # your own seasons
series.plot(highlight={"bloom": slice("2024-05-01", "2024-06-15"), "storm": "2024-09"})
```

A spec is anything `select={"time": ...}` accepts, or `{"season": "AMJ"}` / `{"months": [4, 5, 6]}`, which repeat every year. Per-season metrics are not part of the plot. For those use `times={"seasons": [...]}` and [`om.table`](metrics-and-tables.md).

## Sections and transects

A vertical slice draws depth against distance. Name the cut in `select`:

```python
om.field(
    "pac_dt_ramp", NITRATE,
    select={"transect": {"xi_rho": 30}, "time": "2013-06-15"},
).plot()    # native s-levels, no interpolation
```

| Cut | `select={"transect": ...}` |
|---|---|
| a grid row or column | `{"xi_rho": 30}` |
| a fixed longitude or latitude line | `{"lon": 200.0}`, or `{"lat": 0, "lon": {"min": 143, "max": 267}}` |
| waypoints (nearest cell, or `method="bilinear"`) | `{"waypoints": [[150.0, 10.0], [175.0, 15.0], [-160.0, 20.0]]}` |
| two windowed sections through one point | `{"cross": {"lon": 200.0, "lat": 15.0}, "half_width": 10}` |
| the casts of a reference (a CTD transect) | `{"from": "reference"}` |

Give `depth` a list of levels to interpolate onto. A comparison needs that list, because two native verticals share no axis. Waypoints cross the antimeridian without trouble. In a live notebook, `om.pick_path("pac_dt_ramp")` lets you click waypoints and `picker.as_select()` hands them back.

Averaging a lon/lat box along one axis (`aggregate={"lon": "mean"}`) leaves a meridional slab, drawn against latitude. `{"lat": "mean"}` gives the zonal counterpart.

A section built from casts draws dashed cast markers, the model's seafloor and a fill between casts by default. `casts=`, `bathymetry=` and `cast_fill=` turn each off or replace it. See [Plot styling](plot-styling.md#sections-built-from-casts-cast-markers-the-seafloor-and-the-fill-between-casts-casts-bathymetry-cast_fill).

### Several sections on one figure

Build each separately and hand the list to `om.plot`. A `{label: item}` dict names the rows:

```python
depths = [0, 25, 50, 100, 150, 200, 300, 400]
pair = dict(test="all_the_rest", reference="woa23_temperature_annual", variables=["temp"])
box = {"lat": {"min": -30, "max": 30}, "depth": depths}

eq = om.compare(**pair, aggregate={"time": "mean"},
                select={"transect": {"lat": 0, "lon": {"min": 143, "max": 267}},
                        "depth": depths})
b180 = om.compare(**pair, aggregate={"time": "mean", "lon": "mean"},
                  select={**box, "lon": {"min": 180, "max": 200}})

om.plot({"Eq": eq, "180-160": b180}, shared_limits=True)
```

Each row keeps its own x axis, and `shared_limits=True` puts every row on one color scale. `om.plot([...])` is the same as `om.ComparisonSet([...]).plot()` or `om.FieldSet([...]).plot()` without naming the set. Only figures of one kind combine: sections with sections, maps with maps, lines with lines.

## Skill maps

When the reference varies in time as well as space, such as a satellite record, averaging it away answers a different question. `over="time"` keeps the axis and scores against it, so every metric is computed cell by cell and each one is a map:

```python
scored = om.compare(
    reference="modis_chl_daily", test="GOM_bgc", variables=["chlorophyll"],
    select={"time": slice("2012-01", "2012-06"), "depth": "surface"},
    over="time",
)
scored.plot()                              # bias | crmsd | corr | sigma_ratio, as maps
scored[0].pointwise_metrics("rmse", "n")   # any registered metric, as an xr.Dataset
scored.metrics()                           # the same numbers over space and time
```

- The four panels are the quantities the Taylor and target diagrams are built from. RMSE is implied: `rmse² = bias² + crmsd²`. `metric_names=(...)` picks others, and `n` shows coverage against a cloud-gapped product.
- Each panel carries the overall value, the same number that goes in the metrics CSV. Read the map and the number together.
- Cells with fewer than `min_pairs` valid pairs (5 by default) are masked in every panel. How much that removed is a warning, not text on the figure.
- `over="Z"` scores down each water column instead.
- A scored set pools with an unscored one on a Taylor or target diagram. Only the metrics record travels.

How the two sources meet in time follows the same rule as space: the finer lane moves onto the coarser one.

| Situation | What happens |
|---|---|
| test much finer (hourly model, daily product) | test steps are averaged into the reference's bins |
| comparable cadences, offset stamps | steps are paired by nearest match within half a test step |
| reference is instantaneous, not a composite | the test is sampled at those instants; an instant with no test step within half a step (a cruise after the run ends) is dropped, with a warning |
| reference finer than the test (a mooring against a monthly product) | reference steps are averaged into the test's bins, with a warning |

Bin edges come from the coarser lane's stamps, with `bin_anchor="start"`/`"center"` to override. Composite or snapshot is read from `cell_methods`, then the catalog's `period`, and failing both the finer lane is assumed to be a composite, with a warning (`time_method="nearest"` overrides). `tolerance=` (seconds) widens a nearest match. Everything it decided is in `scored[0].aligned.attrs`: `match_method`, `match_reason`, `n_matched`.

### Maps of station metrics

A network of moorings or casts is many separate comparisons, each reduced to one number per metric. `om.map_metrics` fits a smooth surface through the scattered values (a cross-validated spline in a local projection) and draws it as one panel per metric, with the true station values as dots on the same color scale.

```python
mooring_set = om.compare(reference=om.find(featureType="timeSeries", bbox=(-155, 58, -148, 62)),
                         test="ciofs3", variables=["temperature"])
mooring_set.map_metrics()                              # bias, crmsd, corr, sigma_ratio
om.map_metrics(mooring_set, metrics=("corr", "n"))     # the same, as a function
mooring_set.map_metrics(method="nearest")              # Voronoi tiles, no invented gradients
mooring_set.map_metrics(rows={"DJF": winter_set, "JJA": summer_set})   # time slices as rows
```

Things to know:

- Every metric is a full-record statistic, not split by year. Stations with very different record lengths are interpolated as equals, and it warns when the spread is wide.
- `method=` picks the interpolator: `"spline"` (default), `"nearest"`, `"knn"` (`knn_k=`), `"linear"` or `"cubic"`. `block_spacing=` (meters) pools dense clusters first. `weights=` defaults to the effective sample size `n_eff`; `weights=None` is unweighted.
- It does not route around land. Two stations on opposite shores are blended as if the water between were open. `maxdist=` keeps the surface from extrapolating across large gaps.
- A table (for example from a suite's metrics CSV) works too: `om.map_metrics(table, test="ciofs3")`.

Averaging stations into one series is a different operation, covered in [pooling stations](metrics-and-tables.md#pooling-stations).

## Summary diagrams

Taylor and target diagrams, and the portrait scoreboard, read the metrics record of a set, not its maps. A metrics record is a handful of scalars, so a pool may mix a station time series with a gridded field.

```python
runs = om.compare(reference="run_baseline", test="run_new", variables=[NITRATE])
runs.summary()               # Taylor + target side by side
runs.taylor()
runs.target(color_by="test")
runs.portrait()              # heatmap scoreboard: variable down, test across
```

`om.summary` pools comparisons you already have, with no need to rebuild them:

```python
om.summary([nutrients, depths, one_off])               # Taylor + target, pooled
om.summary({"hindcast": nutrients, "forecast": v2})    # name the groups yourself
om.summary(nutrients, kind="taylor")                   # one diagram
om.summary(nutrients, kind="portrait", metric_names="corr")
pooled = nutrients + depths                            # a real set: .metrics(), .save()
```

`kind=` is `"both"` (default), `"taylor"`, `"target"` or `"portrait"`. Points are named by whatever varies across the pool: variable, depth, model or reference. `color_by=`, `marker_by=`, `labels=`, `legend_style=` and `level_labels=` control how they are keyed.

**Drift through time.** A `times=` fan-out is a sequence. `arrows=True` connects each run's points in time order with an arrow, the first point hollow:

```python
months = om.compare(reference="woa23_temperature_annual", test="my_run", variables=["temperature"],
                    times={"resample": "1YS", "reduce": "mean"})
months.target(color_by="test", arrows=True)    # one drift trail per test source
months.metrics_series(metrics=("rmse", "bias"))   # the same fan-out as lines through time
```

`subtract_mean=True` and `detide=True` on `compare()` change what is scored. Pool a comparison with its processed twin to see the effect: they land on the same spot on a Taylor diagram (centered statistics ignore a constant offset) but apart on a target diagram.

## One property against another

`om.XY(members, x=, y=)` plots one variable against another for every data source you hand it, with one panel per region. `om.TS` is the preset with salinity on x and temperature on y, drawing σ₀ density contours by default. A member whose variables sit at one position with only depth left draws as a depth-ordered line. Anything else is a cloud of dots.

```python
box = {"lon": {"min": 156.16, "max": 157.23}, "lat": {"min": 19.32, "max": 20.32}}
TS_VARS = ["temperature", "salinity"]

roms = om.field("all_the_rest", TS_VARS, select=box)                  # dots
woa = om.field(["woa23_temperature_annual", "woa23_salinity_annual"], TS_VARS,
               select={"lon": 156.70, "lat": 19.82})                   # nearest cell: a line

om.TS({"ROMS": roms, "WOA23": woa}).plot(title="North West Pacific water masses")

om.XY({"ROMS": om.field("all_the_rest", ["nitrate", "phosphate"], select=box)},
      x="phosphate", y="nitrate").plot()      # any pair; density contours off
```

`regions=` gives one panel per region and replaces every member's horizontal `select`. `at_center=["WOA23"]` samples those members at the nearest cell to each box center, for coarse products that fall between cell centers. `annotations=` places water-mass names by hand, and `color_by="depth"` colors the cloud by depth. A member that cannot give a panel is dropped from it with a warning that says why. Nothing is read until `.plot()`.

## Where things are

`om.map_locations(...)` and `comparison.map_locations()` draw where data sits, on a map. With a catalog name or `om.find(...)` result it needs metadata only. With a comparison it draws the selection over the model domain outline, including the waypoint path of a transect.

```python
om.map_locations()                              # everything discoverable
om.find(variable="nitrate").map()               # the matches of a search
comparison.map_locations()                      # the selection over the model domain
om.map_locations({"Equator": {"lat": 0, "lon": {"min": 140, "max": 280}},
                  "180-160W": {"lon": {"min": 180, "max": 200},
                               "lat": {"min": -30, "max": 30}}}, legend="annotate")
```

`legend="annotate"` writes the labels in place instead of in a legend. `locations=` on a `Field.plot()` draws the same labeled selections over a bathymetry map.

## Hot spots

A map raises the question where its extreme is. `Field.extremum()` returns the value, the position (lon/lat and grid indices) and the snapshot. `.series()` follows that place through time and `.plot()` draws it:

```python
run = om.field("pac_dt_ramp", NITRATE, select={"time": "2013-06-15", "depth": "surface"})
ext = run.extremum("max")
ext.plot()                                       # a series around that snapshot

hits = run.extremum("min", local=True, n=15, interior=10)   # specks, away from the coast
hits.to_dataframe().query("land_distance > 10")
```

`local=True` scores each wet cell against the median of its wet neighbors, so a feature one cell wide stands out where a coastline would otherwise dominate. Hits are ranked by `z` by default, or by the departure in the field's units with `score="departure"`. In a suite the same chain is a page's `then:` key (see [Suites](suites.md)).

## Movies

A movie is the plot you already have, played rather than laid out. `.movie()` moves the standing axis from the page into time, and each frame is drawn by the same code as the still it would have been.

| | laid out | played |
|---|---|---|
| one model field | `Field.plot()` | `Field.movie()` |
| a comparison set | `ComparisonSet.plot()` | `ComparisonSet.movie()` |

```python
run = om.field("GOM_bgc", "salinity", select={"time": "2012-01", "depth": "surface"})
run.plot()                        # every step as a panel
run.movie(save="salt.mp4")        # every step as a frame
run.movie(renderer="holoviews")   # every step on a slider
```

Nothing is reduced unless you ask, so a month selected is a month of frames. `aggregate=` chooses a coarser cadence:

| `aggregate=` | frames |
|---|---|
| omitted | every step in the selection |
| `{"time": {"resample": "1D", "reduce": "mean"}}` | one per day |
| `{"time": {"resample": "1MS", "reduce": "mean"}}` | one per month |
| `{"time": {"groupby": "month", "reduce": "mean"}}` | twelve, a climatology |
| `{"time": "mean"}` | one: a single map, not a movie |

`every=N` keeps every Nth frame. It thins what is shown, not what was computed, so `{"resample": "1D"}` averages each day while `every=24` keeps one hour a day. A movie plays one axis, so two standing axes (depths beside months) are refused. Use `.plot()`'s grid for those.

For comparisons, `compare(times=...)` gives one comparison per bin, and the same set plots or plays:

```python
months = om.compare(reference="GOM_bgc_hindcast", test="GOM_bgc_forecast",
                    variables=[NITRATE], times={"resample": "1MS", "reduce": "mean"})
months.plot()                          # one row per month actually present
months.movie(save="months.mp4")        # the same months, played
months.movie(renderer="holoviews")     # on a slider
```

`times={"resample": "1YS", "reduce": "pool"}` pools every step of a bin as samples of one score instead of scoring its mean. Against a monthly climatology each bin is scored against its own calendar month. A list, `times=["2012-01", "2012-02"]`, names explicit values.

### Formats and options

The extension of `save=` picks the writer.

| Extension | Writer | Needs |
|---|---|---|
| `.mp4`, `.m4v`, `.mov` | matplotlib `FFMpegWriter` | `ffmpeg` on `PATH` (`conda install -c conda-forge ffmpeg`) |
| `.gif` | matplotlib `PillowWriter` | nothing extra, but larger and no seek bar |
| `.html` with `renderer="holoviews"` | bokeh | nothing extra; every frame's data is embedded, so it grows with the frame count |

Without `save=` nothing is written and the animation is returned. Keep a reference, because a matplotlib animation whose last reference is dropped stops.

#### One color scale for the whole movie

`shared_limits=True` (the default) takes color limits from every frame at once, so a value is the same color throughout and what you see change is the field. `shared_limits=False` derives them from the first frame only. Either way the scale is fixed for the whole movie, in both renderers. `vmin=`/`vmax=` pin it outright.

#### What changes per frame

The figure, layout and colorbars are built once from the first frame. Only the values, the frame label (a monospace timestamp, styled with `frame_label_kwargs` or dropped with `frame_label=False`) and, for comparisons, that frame's own metrics box are redrawn. Keep the default `mark="pcolormesh"`, since a `contourf` mark must be removed and redrawn each frame. A movie over 200 frames warns and suggests `every=`.

#### Static and interactive

| | `renderer="matplotlib"` | `renderer="holoviews"` |
|---|---|---|
| Output | mp4 or gif file | a slider over the frames |
| `fps=` | encoded frame rate | play speed with `widget="player"` |
| Frame label | drawn in the panel | the slider value and panel title |
| Metrics | corner box | in the difference panel's title |

`widget=` picks the interactive control: `"slider"` (default), `"player"` (play, pause, step at `fps`) or `"dropdown"`.

```python
runs.movie(renderer="holoviews", widget="player", fps=12)
runs.movie(renderer="holoviews", save="depths.html")    # a page to send someone
```

Every frame is drawn and embedded up front, so the slider is plain client-side JavaScript. It works in an exported or reopened notebook with no kernel. `hover=False` is the default because hit-testing every cell is cost without benefit on a movie. `rasterize="auto"` switches to a rendered image past about 100,000 cells a frame, which turns a 210 MB page into about 4 MB. `tiles=True` puts a basemap under the field, and `tiles=False` draws an offline outline for a notebook with no network. For anything long, send the mp4: the same frames, much smaller.

Frames play in the set's own order. That is what you want when one thing varies across the set (a depth, a time, a run) and meaningless when several do.

## Styling

| You want | Pass |
|---|---|
| exact color limits | `vmin=`, `vmax=` (on a comparison they pin the test and reference scale; the difference panel keeps its own symmetric scale) |
| ignore outliers | `robust=True` (central 80%) or a float quantile; `colorbar_label_clipped=True` writes the true min and max on the clipped end |
| one scale across panels | `shared_limits=True`, or `"variable"`/`"source"` on grids |
| a different title | `title="..."`; `title=""` drops it |
| everything bigger | `font_scale=1.25`; `size="page"`, `"free"`, `"slide"` or `"column"`; `zoom=` |
| a specific font size or color | the `*_kwargs` dicts (`title_kwargs`, `colorbar_kwargs`, `gridline_kwargs`, ...), static only |
| the coastline | `coastline_resolution=`, `land=` |

Colormaps are chosen for you: variables resolve through their CF standard name (a perceptual map per quantity), and metrics have their own policy. A bias panel is symmetric about zero, correlation is on (−1, 1) and a variability ratio is centered on 1. There is no `cmap=` on map families. Color limits round to clean numbers so every colorbar tick is a round value.

Static figures are laid out for a letter page by default, and a text size follows the figure's geometry, so changing `figsize` or the number of rows resizes everything together. The full list, family by family, is in [Plot styling](plot-styling.md).
