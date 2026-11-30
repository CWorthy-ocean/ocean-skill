# Fields

`om.field` is the same pipeline as `om.compare` with no reference: one source, selected and
reduced, ready to plot. Use it to look at a run on its own, to inspect one dataset before
comparing it, or to find where something extreme happens.

```python
import ocean_metrics as om

run = om.field(
    "GOM_bgc",                                    # a catalog entry for your model output
    "nitrate",
    select={"time": slice("2012-01", "2012-06"), "depth": "surface"},
    aggregate={"time": {"resample": "1MS", "reduce": "mean"}},
)
run.plot()                            # six monthly means, one shared color scale
run.movie(save="nitrate.mp4")         # the same six, played instead of laid out
run.movie(renderer="holoviews")       # or stepped through on a slider
run.data                              # the prepared xarray DataArray
```

`select` and `aggregate` are the same as in [comparisons](comparisons.md), including chains
(`aggregate={"time": [{"groupby": "month", "reduce": "mean"}, "var"]}`) and the other
dict forms. A `Field` is built lazily: nothing is read until you plot, call `.data`, or
ask for an extremum.

`om.field` takes a `source` and a `variable`, plus `select`, `aggregate`, `label` (a
legend/title override), `cache`, `qc` and `detide`. A **list** for `source`, `variable`
or `aggregate` fans into a `FieldSet`, one `Field` per member, sharing everything else.
A `Field` does not accept a `{"test", "reference"}` pair-spec, since it has one source.

## No default reduction

Unlike `compare`, an unset `select` or `aggregate` here leaves everything standing: every
native level and every native step. There is no default aggregation anywhere. Omit
`aggregate` and every step of the selection becomes its own panel or frame.

The one exception is drawing time. `.plot()` and `.movie()` on a catalogued `grid` source
narrow a bare vertical axis to the surface first, since a map has nowhere to put a depth
axis. `.data` is never touched by this. A bare multi-step time axis has no such default
and `.plot()` says so: narrow it with `select`, reduce it with `aggregate`, or call
`.movie()` to play every step.

## The figure follows the data's shape

You never pick a plot type. `.plot()` reads the shape `select` and `aggregate` left, and
`Field.family` / `Field.family_reason` tell you what it chose and why:

| What is left standing | Drawn as |
|---|---|
| a horizontal extent (with a time or depth axis facetting it, or not) | map panels |
| one lon/lat, with time (or depth) remaining | a line series |
| one lon/lat, with **both** time and depth | one `time_depth` panel: color = value, x = time, y = depth (inverted) |
| one lon/lat, depth remaining, time pinned | a `profile`: value on x, depth on y |
| a vertical cut through space (a transect, or a lon- or lat-mean slab) | a `section`: depth against distance, latitude or longitude |

```python
om.field("GOM_bgc", "nitrate",                          # one place, through time
         select={"lon": -144.25, "lat": 50.0, "time": slice("2012-01", "2012-12")}).plot()
om.field("ctd_station_HV5", "sea_water_temperature").plot()   # time_depth, nothing to select
```

### Facets

Several depths or times become panel grids. Each depth row keeps its own color scale,
since nitrate at 100 m and at the surface span unrelated ranges. Pass `shared_limits=True`
if the levels really do share a range.

```python
om.field(
    "GOM_bgc", "nitrate",
    select={"time": slice("2012-01", "2012-06"), "depth": [0, 50, 100]},
    aggregate={"time": {"resample": "1MS", "reduce": "mean"}},
).plot()                              # 3 depths x 6 months
```

`resample` gives consecutive periods (`Jan 2012`, `Feb 2012`, ...); `{"groupby": "month"}`
gives a climatology (`Jan`, ..., every January in one panel). The two label themselves
differently so they can't be confused. A selection that starts or ends mid-period warns,
since those panels average over part of a month but are labeled like whole ones.

A `groupby: "month"` aggregate keeps a `month` axis (Jan to Dec) that plays time's role in
the `time_depth` and series families. Naming an explicit list of months
(`select={"month": [1, 4, 7]}`) fans into one profile line per month instead.

### Isopycnals

Water masses move along surfaces of constant density, not constant depth.
`select={"sigma0": ...}` asks for an isopycnal, faceted like a depth list:

```python
om.field(
    "GOM_bgc", "nitrate",
    select={"time": slice("2012-01", "2012-06"), "sigma0": [24.5, 25.5, 26.5]},
    aggregate={"time": {"resample": "1MS", "reduce": "mean"}},
).plot()                              # 3 isopycnals x 6 months
```

ROMS sources only (the isopycnal is read off the model's own temperature and salinity),
and not together with a `depth` select or `compare`'s `depths=`. `sigma0` is potential
density *anomaly* (density minus 1000 kg/m3, typically 20 to 28). There is no `"rho"` alias,
because ROMS's own `rho` is in-situ density and would silently name a different surface.

## Several variables on one figure

Pass a list of variables. The layout follows the series rule used everywhere in the
package: one variable overlays every source on one panel, two share a panel with the
second on a secondary axis, three or more each get a row.

```python
run = om.field(
    "run_new", ["temperature", "salinity"],
    select={"lon": -144.25, "lat": 50.0, "time": slice("2012-01", "2012-12")},
)
run.plot()                        # one panel, salinity on a secondary y-axis
run.plot(secondary_y=False)       # or two stacked panels
```

**A whole-domain mean through time**, at several depths. `aggregate={"lon": "mean",
"lat": "mean"}` is one area-weighted mean of the domain (true cell area where the grid
carries it, `cos(latitude)` otherwise). A depth *list* keeps one line per level, and
`"surface"` is allowed in it:

```python
om.field(
    "run_new", ["temperature", "salinity", "oxygen"],
    select={"depth": ["surface", 100, 200]},
    aggregate={"lon": "mean", "lat": "mean"},
).plot()                          # three panels, three lines each
```

The panel title says `domain mean`, or `mean over 5-15°N, 165-175°E` when a lon/lat box
was selected first. `encode={"color": "depth", "marker": None}` colors by level instead.

## A single water column

Pin `select` to one lon/lat and leave depth standing, and the field is a `profile`:

```python
om.field(
    "run_new", "nitrate",
    select={"lon": -144.25, "lat": 50.0, "time": "2013-06-15",
            "depth": [0, 10, 25, 50, 100]},
).plot()                              # one cast, five interpolated levels
```

`select={"depth": "column"}` reaches every native model level instead of a fixed list.
Several times at one place overlay as one line per cast. Two variables at one cast merge
onto one panel with the second on a top axis; `secondary_x=False` makes two columns.

## Sections and transects

`select={"transect": ...}` cuts through space instead of narrowing to a place, and draws
as depth (or the model's s-levels) against distance:

```python
om.field(                                   # along one grid line, native s-levels, exact
    "pac_dt_ramp", "nitrate",
    select={"transect": {"xi_rho": 30}, "time": "2013-06-15"},
).plot()

om.field(                                   # interpolated onto fixed depths
    "pac_dt_ramp", "nitrate",
    select={"transect": {"xi_rho": 30}, "depth": [0, 50, 100, 200]},
    aggregate={"time": "mean"},
).plot()
```

| Transect form | Meaning |
|---|---|
| `{"<grid dim>": index}` | a grid-aligned cut, a free `isel` with no interpolation |
| `{"waypoints": [[lon, lat], ...]}` | a path sampled by nearest neighbor (or `method="bilinear"`) |
| `{"lon": 200.0}` or `{"lat": 15.0}` | a fixed longitude or latitude line |
| `{"boundary": ["west", "south"]}` | the outer rows of the named grid sides, joined around the corner |
| `{"cross": {"lon": 200.0, "lat": 15.0}, "half_width": 10}` | two windowed sections through one point, one per grid direction |

```python
om.field(                       # an arbitrary path; crosses the antimeridian without incident
    "pac_dt_ramp", "nitrate",
    select={"transect": {"waypoints": [[150.0, 10.0], [175.0, 15.0], [-160.0, 20.0]]},
            "depth": [0, 50, 100, 200]},
    aggregate={"time": "mean"},
).plot()
```

Waypoints and lines are densified to roughly the grid's own resolution (`spacing_km`
overrides), and a point straying off the domain is dropped with a warning. In a live
notebook, click a path instead of typing coordinates:

```python
picker = om.pick_path("pac_dt_ramp")           # click waypoints on the domain map
om.field("pac_dt_ramp", "nitrate", select=picker.as_select()).plot()
```

`cross` returns an `om.Cross` (two independent `Field`s, `.along` and `.across`) rather than
a `Field`; `half_width` is in grid cells either side of the point and defaults to 15. A
window reaching past the domain edge is clamped with one warning.

**A box averaged along one axis is a section too.** `aggregate={"lon": "mean"}` over a
lon/lat box leaves latitude and depth standing: a meridional slab drawn against latitude,
titled "mean over 180-200°E". `{"lat": "mean"}` is the zonal counterpart. On a curvilinear
grid the cells inside the box are binned along the surviving axis at the grid's own
spacing, then averaged.

**Comparing a section** with a dataset works through `om.compare`: the reference is sampled
at the points the model's path resolved to, and an explicit `select={"depth": [...]}` list is
required (two native verticals share no axis to guess one from). The reference can be a
climatology or another run. See [comparisons](comparisons.md).

**Several sections, one figure.** Build each separately and hand the list to `om.plot`.
Comparisons stack as `test | reference | difference` rows, fields stack one panel per
member, and a `{label: item}` dict names the rows:

```python
depths = [0, 25, 50, 100, 150, 200, 300, 400]
pair = dict(test="all_the_rest", reference="woa23_temperature_annual",
            variables=["temp"])
box = {"lat": {"min": -30, "max": 30}, "depth": depths}

eq   = om.compare(**pair, aggregate={"time": "mean"},
                  select={"transect": {"lat": 0, "lon": {"min": 143, "max": 267}},
                          "depth": depths})
b180 = om.compare(**pair, aggregate={"time": "mean", "lon": "mean"},
                  select={**box, "lon": {"min": 180, "max": 200}})

om.plot({"Eq": eq, "180-200E": b180}, shared_limits=True)
```

Each row keeps its own x axis, and `shared_limits=True` puts every row on one color scale.
Only plots of one kind combine (sections with sections, maps with maps, lines with lines).
See [plots](plots.md).

## Where is the extreme, and how did it get there?

A map raises the question, and `Field.extremum()` answers it: value, position (lon/lat *and*
grid indices) and the snapshot it fell on.

```python
run = om.field("pac_dt_ramp", "nitrate", select={"time": "2013-06-15", "depth": "surface"})
ext = run.extremum("max")
ext
# max nitrate = 31.42 mmol m-3 at lon 214.3800, lat 5.1200 (0-360)
#   grid indices {'eta_rho': 112, 'xi_rho': 387}, time 2013-06-15 00:00:00
#   source='pac_dt_ramp', grid="the source's own grid"
```

`lon` and `lat` are in whatever convention the grid is stored in, named by `ext.lon_convention`
(the `(0-360)` above), so a domain straddling the dateline reports past 180° rather than
silently wrapping. `indices` is keyed by the field's
own dimension names (`eta_rho`/`xi_rho` on ROMS, `lat`/`lon` on a rectilinear grid). Pass
`"min"` for the other extreme. A field faceted over time or depth also reports the facet
coordinate the extremum fell on. A field already reduced to one place has nothing left to
search spatially, and `.extremum()` says so.

`.series()` follows that position through time, a point selection at the extremum's
lon/lat defaulting to 10 steps either side of the snapshot. `.plot()` draws it directly:

```python
ext.plot()                                           # +-10 steps, one line
ext.series(variables=["salinity"]).plot()            # add a line, same place and window
ext.series(time=slice("2013-05", "2013-07")).plot()  # a wider window
```

The figure's suptitle says what the series is a series *of* (for example "Time series at the
surface alkalinity minimum: 126.1 mmol/m^3 at 16.1°N 97.6°E on 2010-10-31"). Pass
`title="..."` to replace it, or `title=""` for none.

### Specks, not just the extreme

On a model field the global min or max is usually a coastline or river-mouth cell. The tiny
minima a `robust=True` colorbar reveals are extreme relative to their *neighbors*, not in
value. `local=True` scores every wet cell against the median of its wet neighbors (a smooth
gradient scores about 0; only a feature one cell wide stands out), and `n=` lists the worst:

```python
hits = run.extremum("min", local=True, n=15)
hits.to_dataframe().query("land_distance > 10")    # well offshore only
hits[0].plot()                                     # each hit follows through time, as above
```

Each hit is an ordinary `Extremum`, so `.series()` and `.plot()` work on it.

| Option | Effect |
|---|---|
| `score="z"` (default for `local`) | rank by the departure in units of how much the neighbors vary *among themselves*, which is large in smooth water and small inside a plume or front |
| `score="departure"` | rank by the departure in the field's own units; every hit reports both as `z` and `anomaly` |
| `interior=k` | drop every cell with land or the grid edge within `k` cells up front; `interior=True` is the window's own reach. Works for a plain global `n=` search too |
| `window=5` | widen the neighborhood from the default 3x3 |
| `separation=` | cells apart hits must be (default: the window; 10 for a plain `n=` search, so one river plume is one place) |

Each hit also reports `land_distance` (cells to the nearest land or grid edge, 1 = touching)
and `wet_neighbors`, so coast and island hits are easy to tell from open-ocean ones. A
field faceted over time is scored one slice at a time, and a persistent speck is reported
once, at the step where it is strongest. A suite page runs this chain with no Python via
`then:`; see [suites](suites.md).
