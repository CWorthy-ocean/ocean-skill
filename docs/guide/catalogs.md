# Catalogs

A **catalog** is a YAML file of named **sources**, written in [intake](https://intake.readthedocs.io)
v2 format. Each source says how to open one dataset and carries the metadata
(variables, extent, `featureType`) that lets you search for it and compare it. This page
covers finding sources, checking what the package knows about one, and building catalogs
for your own data.

For the list of catalogs that ship with the package, see
[shipped catalogs](../shipped-catalogs.md).

## Where catalogs are found

Catalogs are discovered along a search path. **Later entries shadow earlier ones**, so
the narrower the scope, the higher the priority:

| Tier | Location | Use it for |
|---|---|---|
| 1 | the package's own `catalogs/` | the shipped defaults |
| 2 | each directory in `$OCEAN_METRICS_CATALOGS` (separated by `os.pathsep`), then any added with `om.catalog.add_search_path(...)`, then a suite YAML's `catalog_search_paths:` | catalogs a whole team or cluster should see |
| 3 | `~/.ocean-metrics/catalogs/` | catalogs that are just yours |
| 4 | `./catalogs/` in the project (found by walking up from the working directory to the repository root) | catalogs for one project; auto-discovered and usually gitignored |

No config file is needed. Drop a YAML in the right directory and it is found. A catalog
you build for one project always wins in that project, your own win over your team's,
and the team's win over the shipped ones, without editing anything tracked.

```python
import ocean_metrics as om

om.catalog.search_paths()               # what is on the path, lowest to highest priority
om.catalog.add_search_path("/shared/catalogs")   # register a team directory in code
om.catalog.catalog_names()              # every discovered catalog, by name
```

When two catalogs define the same source name, the higher-priority one is used. A bare
lookup of a name that shadows another warns you. Write `"catalog:source"` (for example
`"woa:woa23_nitrate_month01"`) to pick one explicitly.

On a cluster with data staged on a shared filesystem, build a catalog that points at the
local files and save it into a `$OCEAN_METRICS_CATALOGS` directory. It then shadows the
internet-backed entry of the same name, with no code changes for anyone using it.

## Find a source

`om.find` returns the names of matching sources: exactly what `om.read`, `om.describe`
and `om.compare(reference=..., test=...)` take. Every filter you pass is ANDed, and
every one you omit is skipped.

```python
om.find(variable="nitrate")                      # by variable, in any spelling
om.find(variable="nitrate", climatology=True)    # just the climatologies
om.find(name="woa23_nitrate_month*")             # glob over source names
om.find(featureType="timeSeries", bbox=(-160, 40, -140, 55))
om.find(text="modis chl january")                # free text over everything
```

| Filter | Matches |
|---|---|
| `text` | free text over names, catalog name/title/description and metadata; every term must match |
| `name` | the source name **or its catalog's name**: substring, or glob if you type a `*` |
| `catalog` | the catalog's **name** only (its file stem, such as `"ooi_papa"`) |
| `title`, `description` | the catalog's freeform `title` / `description` |
| `variable` | a variable in any spelling the [vocabulary](variable-specs.md) knows |
| `featureType` | `grid`, `timeSeries`, `profile`, `trajectory`, `timeSeriesProfile`, ... |
| `bbox` | `(lon_min, lat_min, lon_max, lat_max)`; tests **overlap**, not containment |
| `time` | `(start, end)`; tests **overlap** |
| `climatology` | `True` / `False`, or a period such as `"January"` |
| `resolution` | grid spacing in km: a number is an upper bound, or a `(low, high)` range |
| `cadence` | time step as seconds, a `(low, high)` range, or a word such as `"daily"` |
| `vertical` | `True` / `False` to require or exclude a depth axis |

A few behaviors worth knowing:

- **A wildcard makes `name` a whole-name glob.** `name="month01"` is a substring;
  `name="month0*"` must match from the start. If you want "contains", leave the `*` out
  or write `"*month0*"`.
- **`name` also matches the catalog's name.** OOI sources are opaque dataset ids inside a
  catalog called `ooi_papa`, so `name="papa"` still finds them. Use `catalog=` to match
  only catalog names.
- **Free text spans conventions.** `text="woa nitrate january"` finds
  `woa23_nitrate_month01` even though the file says `month01`. Month names match
  `january`, `jan` and `month01` interchangeably, in both directions.
- **`variable` matches any equivalent spelling.** WOA declares nitrate per unit mass,
  ROMS and GLODAP per unit volume; `variable="nitrate"` finds all of them, where one exact
  standard name would miss most.
- **A broad name finds its specific definitions, not the reverse.** `variable="mld"` finds
  any mixed layer depth, while `variable="mld_by_sigma_theta"` finds only that
  definition. See [variable specs](variable-specs.md#mixed-layer-depth).
- **A source with no declared extent is kept** by `bbox` and `time`: unknown is not
  outside. Climatologies are skipped by `time=` (they have no date range); use
  `climatology=` for them.

`find` returns a list with two extras: `.catalogs` and `.by_catalog()` say which
catalogs matched, and `.map()` shows where the matches are:

```python
hits = om.find(name="papa")
hits.by_catalog()                  # {'ooi_papa': [...]}
hits.map()                         # every match on one map, from metadata alone
hits.map(renderer="holoviews")     # interactive, with hover for each record
om.map_locations(catalog="ooi_papa")   # or map a whole catalog, or everything
```

Moorings, profiles and tracks draw as markers; gridded datasets draw as dashed extent
boxes. A source with no declared extent is skipped with one warning. Pass `tiles=None`
to the interactive map to work offline.

To search catalogs rather than sources, use `om.find_catalogs`. It takes the same
filters, except that `name=` matches only the catalog name and the rest are "at least
one source matches" tests:

```python
om.find_catalogs(variable="nitrate")       # catalogs holding any nitrate
om.find_catalogs(name="ooi")               # a natural existence check
```

## Check what the package knows

Three read-free calls tell you what a source declares and how it was understood. Run
them before a comparison when something looks off.

```python
d = om.describe("woa23_nitrate_month01")   # metadata for one source or one catalog
d.catalog_path                             # the catalog file it came from
om.match_report("woa23_nitrate_month01")   # which declared variables the vocabulary
                                           # recognizes, and as what
om.coord_report("woa23_nitrate_month01")   # which of T / X / Y / Z it recognizes
om.overlap("woa23_nitrate_month01", "oceansoda")   # do the extents meet?
```

`om.overlap` compares the extents the catalogs declare, so it costs nothing. Each axis
is `True`, `False` (provably disjoint) or `None` (no declared extent, so nothing to
check). `om.compare` runs the same check and skips a pair that cannot overlap, before
opening either source.

`om.describe` also reports stale-coordinate notes and, for a catalog name, the whole
catalog. `om.catalogs` is a dict-like view of every discovered source.

## Build a catalog

You build catalogs with code, not by hand-writing YAML. The helpers in
`ocean_metrics.build` probe the data when you add it (extents, axes, variables, a
`featureType` guess) and write an ordinary intake catalog.

```python
from ocean_metrics import build

cat = build.new_catalog(title="GOM offline run")
build.add_source(cat, "GOM_bgc", "refs/gom_bgc.parquet")     # a reference, OPeNDAP URL, or netCDF
build.save(cat, "catalogs/gom.yaml")                          # the project-local tier
```

The catalog's **name** is the file stem you save under (`gom`). It must be a plain word
with no spaces. `title=` and `description=` are separate freeform fields for reading.

`add_source` takes a URL or path (a list of netCDF files opens as one source, with
`reader_kwargs={"combine": "nested", "concat_dim": "time"}`), or a `reader=` for
anything no URL convention describes. Useful arguments:

| Argument | Effect |
|---|---|
| `probe=False` | Skip opening the source to derive metadata. Faster for a big remote file, but a source that declares no variables will not match `variable=` searches. |
| `name_map=` | Fallback variable-to-standard-name map for data without `standard_name` attributes. Defaults to the ROMS/MARBL table; pass `None` for non-ROMS data. |
| `reader_kwargs=` | Passed to the reader verbatim (`chunks`, `decode_times`, `engine`, ...). |
| `storage_options=` | fsspec options, such as a `simplecache` location. |
| `qc=` | Provider QC flags for a table source. |
| anything else | Saved as entry metadata (`featureType`, `climatology`, `doi`, `institution`, ...). Your value overrides the probed one. |

To add many entries that share options, use `build.add_sources(cat, {name: url, ...})`
or `build.build_catalog({name: url, ...}, "catalogs/x.yaml", title=...)`.
`build.add_catalog` imports another intake catalog, and `build.add_erddap_source` and
`build.add_copernicus_source` add ERDDAP and Copernicus Marine datasets.

### Model output as kerchunk references

Model runs write one file per output time. `make_kerchunk` turns those files into a
single virtual store, so a few thousand files become one catalog entry:

```python
from ocean_metrics.build import make_kerchunk, new_catalog, add_source, save

make_kerchunk(sorted(run_dir.glob("output_bgc.*.nc")), "refs/gom_bgc.parquet", grid=GRID)

cat = new_catalog(title="GOM offline run")
add_source(cat, "GOM_bgc", "refs/gom_bgc.parquet")
save(cat, "catalogs/gom.yaml")
```

`grid=` merges the run's static grid file in, so the store is self-contained. One call
builds several streams (`build.build_kerchunk({"GOM_bgc": "output_bgc.*.nc", ...},
root=run_dir, grid=GRID)` returns the `{name: reference}` dict that
`build.build_catalog` takes). Restart files hold several time records per file; build
those with `keep="latest-per-file"`. It is safe to point at a run still writing output:
a file that fails to open is skipped with a warning. See [kerchunk](kerchunk.md) for
remote files, chunk sizes and read speed.

### Keep a model run's catalog current

`build.ensure_catalog` builds a run's catalog the first time and rebuilds it only when the
model output changes, so a notebook can call it at the top every time:

```python
from ocean_metrics import build

build.ensure_catalog(
    {"his": "Iceland2_MARBL_2024_his.*.nc", "bgc": "Iceland2_MARBL_2024_bgc.*.nc"},
    root=model_dir, grid=grid_file, out="catalogs/iceland2.yaml",
)
```

The first call runs `build_kerchunk` and `build_catalog`, and records what it built from
(each file's path, size and modification time, the grid, and the arguments) in
`catalogs/iceland2.yaml.sources.json`. Later calls compare against that record:

- **Nothing changed:** it prints `up to date (N files across K streams)` and returns.
- **A file was added, removed or rewritten, or the grid or arguments changed:** it says
  which, rebuilds, and calls `om.cache.clear()`, because the cache is keyed on the catalog
  definition, not the data (see [caching](caching.md#the-key-is-identity-not-content)).
  It also clears when it finds a catalog with no record.
- **A file still being written** is skipped and no record is written, so the next call
  rebuilds.

References go in `refs/<catalog name>/` beside the catalog directory unless you pass
`refs_dir=`; `verbose=False` silences its output (errors still raise). The references and
the record hold absolute local paths, so a project that commits `catalogs/` should
gitignore `refs/` and `catalogs/*.sources.json`. Two calls on the same `out` at once are
not guarded against.

### Fix a product's wrong metadata in the catalog

Correct a dataset in its catalog entry, not in the file. A per-source `standard_names`
map **merges** over what the probe found: your entry wins for the variables it names,
the rest of the probed map stays, and the renamed variable's own `standard_name`
attribute is set to your name when the source is read.

The Holte & Talley Argo mixed-layer-depth climatology needs exactly this. Its attributes
just repeat each variable's own name, and it stores `lat`, `lon` and `month` as plain
variables on index dimensions, so a bare URL leaves nothing to select a month or a box
on. A reader chain promotes them to coordinates and swaps the dimensions:

```python
from intake.readers import datatypes, readers
from ocean_metrics import build

URL = "simplecache::https://mixedlayer.ucsd.edu/data/Argo_mixedlayers_monthlyclim_04142022.nc"
ht = (
    readers.XArrayDatasetReader(
        datatypes.HDF5(url=URL),
        engine="scipy",         # a classic netCDF3 file; h5netcdf can't read it
        decode_times=False,     # `month` is a plain 1-12 axis, not a date
        chunks={},
    )
    .set_coords(["lat", "lon", "month"])
    .swap_dims({"iLAT": "lat", "iLON": "lon", "iMONTH": "month"})
)

build.build_catalog(
    {
        "holte_talley_mld_clim": {
            "reader": ht,
            "standard_names": {
                "mld_dt_mean": "ocean_mixed_layer_thickness_defined_by_sigma_theta",
            },
            "climatology": True,
            "doi": "10.1002/2017GL073426",
        },
    },
    "catalogs/mld_climatologies.yaml",
    title="Global mixed layer depth climatologies",
    name_map=None,                  # not ROMS output: skip the ROMS name fallback
)
```

The chain is saved into the entry as an ordinary intake pipeline, so nothing needs
repeating at read time. `month` is now a selectable axis (`select={"month": 8}`), and
`om.find(variable="mld_by_sigma_theta")` finds the source.

### Remote files and the cache

On a cluster with the data already staged on a shared filesystem, point a catalog straight
at it instead of downloading: `ocean_metrics.readers.PoochTarNetCDF` takes `local_dir=` as
well as `url=`, and the same reader and merge logic runs either way. Save that catalog in a
directory on the search path, and it shadows a shipped entry of the same name.

Remote files are cached under the cache directory; set `$OCEAN_METRICS_DIR` to move it,
or fsspec's own `FSSPEC_SIMPLECACHE_CACHE_STORAGE` to override it outright. A remote
single-file product takes a `simplecache::` prefix on its URL, which downloads it once.
See [caching](caching.md).

## ROMS forcing files (roms-tools)

A run's [roms-tools](https://roms-tools.readthedocs.io) forcing files can be catalogued
to compare two runs' forcing with each other, or a run's boundary and surface forcing
with an observed climatology (WOA23, GLODAP). The files carry no grid, so each entry's
reader merges the run's grid file in, and the entry then reads like ROMS output
(`lon`/`lat`, a land mask, a `z_rho` depth coordinate, decoded times). Every helper takes
the run's roms-tools grid file:

```python
from glob import glob

from ocean_metrics import build

cat = build.new_catalog(title="Forcing of two runs")
for run in ("base", "alt"):
    # boundary physics and BGC: one entry per side, "<name>_<side>"
    build.add_boundary_sources(
        cat, f"{run}_bry",                       # -> base_bry_south, ..., base_bry_west
        sorted(glob(f"{run}/*_boundary-physics_*.nc")),   # a list joins along bry_time
        f"{run}/grid.nc",
    )
    build.add_boundary_sources(
        cat, f"{run}_bgc",
        sorted(glob(f"{run}/*_boundary-bgc-esper-*_*.nc")),
        f"{run}/grid.nc",
        variables=["NO3", "PO4", "SiO3", "O2", "DIC", "ALK"],   # base names; default all
    )
    # 2-D forcing on the grid: surface physics, surface BGC, restoring
    build.add_forcing_source(
        cat, f"{run}_surface", sorted(glob(f"{run}/*_surface-physics_*.nc")), f"{run}/grid.nc"
    )
# a 12-month boundary climatology: month replaces the time axis
build.add_boundary_sources(
    cat, "base_bgc_clim", "base/PACMED12km_boundary-bgc-unified_clim.nc", "base/grid.nc",
    climatology=True,
)
build.save(cat, "catalogs/forcing.yaml")
```

- **Boundary entries** are one-row fields. `select={"transect": {"eta_rho": 0}}` on a
  south entry (`-1` on north; `{"xi_rho": 0}` / `{"xi_rho": -1}` on west / east) is a
  section along the boundary. Two runs on one grid compare directly, and a section
  compares with a climatology along its path. Climatology entries take
  `select={"month": 8}`.
- **Names stay raw.** Variables keep their ROMS names (`temp`, `salt`, `NO3`, `zeta`, ...);
  surface forcing (`Tair`, `swrad`, `uwnd`) stays raw too, since none has a safe CF
  equivalent.
- **`strip=["west", "south"]`** on `add_boundary_sources` also adds `<name>_strip`: the
  west boundary north to south, then the south boundary west to east, the corner once, as
  one section entry.
- **Initial conditions.** `build.add_initial_conditions(cat, "ic", "ic.nc", "grid.nc")`
  makes a roms-tools initial-conditions file read like a restart, so you can select a
  depth on it and compare it with the run's first restart.
- **Rivers.** `build.add_river_source(cat, "rivers", files, "grid.nc")` catalogs a river
  forcing file for `om.rivers`; see [run health](run-health.md).
- **Large file sets.** Pass `ref="refs/bry.parquet"` to build a kerchunk reference once
  and reuse it while the files are unchanged.

Not supported: the boundary velocities (`u`, `v`, `ubar`, `vbar` are grid-relative on
staggered points) and tidal forcing, which has its own recipe below. A suite builds
these entries itself from its `refresh.forcing:` list; see [suites](suites.md).

## Tidal forcing as a reference

A run's roms-tools tidal forcing file (TPXO9 interpolated onto the ROMS grid) is a ready
reference for the run's tidal amplitudes: `ssh_Re` / `ssh_Im` (m) on
`(ntides, eta_rho, xi_rho)`, with constituent names in the `ntides` coordinate. It has no
`lon_rho`/`lat_rho` and is not ROMS output, so the reader chain merges the longitude and
latitude in from the run's grid file and names them `lon`/`lat`:

```python
from intake.readers import datatypes, readers
from ocean_metrics import build

def nc(path):
    return readers.XArrayDatasetReader(datatypes.HDF5(url=path), chunks={})

frc = (
    nc("iceland_tides_frc.nc")
    .merge(other=nc("iceland_grd.nc")[["lon_rho", "lat_rho"]])
    .set_coords(["lon_rho", "lat_rho"])
    .rename({"lon_rho": "lon", "lat_rho": "lat"})
)
build.build_catalog(
    {
        "iceland_tides_frc": {
            "reader": frc,
            "standard_names": {
                "ssh_Re": "sea_surface_height_tidal_harmonic_real_part",
                "ssh_Im": "sea_surface_height_tidal_harmonic_imaginary_part",
            },
        },
    },
    "catalogs/tidal_forcing.yaml",
    title="Tidal forcing references",
    name_map=None,                  # not ROMS output: skip the ROMS name fallback
)
```

Compare the model's tides against it with the `tidal_amplitude` calculator
([variable specs](variable-specs.md#tides)):

```python
om.compare(test="his", reference="iceland_tides_frc",
           variables=[{"calculate": "tidal_amplitude", "constituent": ["K1", "M2"]}]).plot()
```

The forcing amplitudes include the nodal factor at the forcing's start date, so they
match a run started then. Over another period they differ from a harmonic fit to the
run's own output by the nodal modulation.

The raw TPXO9 atlas (`h_tpxo9.v1.nc`-style files: `hRe`/`hIm` on `(nc, nx, ny)`, byte
labels `con`, 2-D `lon_z`/`lat_z`, longitudes 0 to 360) needs no grid file, only the same
promotion and renames, and stays on its own grid:

```python
tpxo = (
    nc("h_tpxo9.v1.nc")
    .set_coords(["con", "lon_z", "lat_z"])
    .swap_dims({"nc": "con"})
    .rename({"lon_z": "lon", "lat_z": "lat"})
)  # then catalog it with the same standard_names, keyed "hRe" / "hIm"
```

## Depth conventions and time zones

A model's depth is a height that rides the tide. An observation's "1 m" is usually 1 m
*below the moving surface* (a CTD cast, a pressure record) and sometimes a position
*fixed in space* (a pier sonde, a bottom-mounted ADCP). A catalog entry says which with
`depth_convention`, and the model side of a comparison follows the **reference's**:

```python
build.add_source(cat, "ctd_casts", url, featureType="profile",
                 depth_convention={"origin": "surface"},        # model target z = zeta - d
                 time_zone="America/Anchorage")                 # naive stamps are local, DST-aware
build.add_source(cat, "pier_sonde", url,
                 depth_convention={"origin": "fixed", "datum_z_m": -2.4},  # z = datum - d
                 utc_offset_h=-9,                               # local standard time all year
                 time_columns=["Date", "Time"], time_format="%m/%d/%Y %H:%M",
                 axes={"Z": "sensor_depth"})                    # this column is the depth
```

`depth_convention` takes these fields:

| Field | Values |
|---|---|
| `origin` | `surface` or `fixed` |
| `positive` | `up` or `down`: the sign of the stored values |
| `units` | `m` or `dbar` (1 dbar is about 1 m) |
| `datum_z_m` | `fixed` only: the observation datum's height in the model's frame (mean sea level = 0) |
| `support` | `point`, or the model's `surface` / `bottom` cell |
| `variables` | per-variable overrides |

What you declare wins. The build-time probe records what it can tell from the data (CF
`positive`, a pressure axis) under `inferred:`. If nothing is declared, a
`profile`/`trajectoryProfile` or pressure-based depth is `surface`, and anything else is
`fixed`. You can override it per call: `select={"depth_origin": "surface"}` for one lane,
or `om.compare(..., depth_origin="surface")` for both. Depths are matched per time step;
a target in the top or bottom half-cell takes that cell's value, and one above the free
surface or below the seafloor is NaN (counted in the result's attrs, with a warning).

**Time zones.** `utc_offset_h` is local clock minus UTC: UTC = naive stamp minus
`utc_offset_h`, so Alaska daylight time is `-8` and local standard time kept year-round
is `-9`. `time_zone` is the DST-aware alternative (an IANA name). Declare one or the
other per entry. Either applies only to naive timestamps; one that carries its own offset
(`...Z`) is converted as written, and a naive stamp with nothing declared is read as UTC.
`time_columns` and `time_format` join a table's separate date and time columns, and
`axes` names which column is each of `T`, `X`, `Y`, `Z` when the probe guessed wrong.

## CTD transects

(A ragged-array layout, CF `sample_dimension`, is not read: it raises an error asking for
the multidimensional or flat layout.)

A ship's CTD line is one file holding many casts, each at its own time and place: CF
`featureType: trajectoryProfile`. Register it as one entry and say how its casts are told
apart. It then compares as one transect, and every cast is also a source of its own,
`"<entry>[<cast id>]"`, that compares exactly like a `profile` registered by hand:

```python
build.add_source(cat, "line_p", url, featureType="trajectoryProfile",
                 casts={"id": "station"},                   # the column that names the casts
                 depth_convention={"origin": "surface"})    # a CTD's depths ride the tide
om.compare(reference="line_p", test="run_new", variables=["temperature"],
           time_method="interp").plot()                    # one transect, drawn as a section
om.cast_names("line_p")               # ['line_p[P1]', 'line_p[P2]', ...], in time order
om.compare(reference=om.cast_names("line_p"), test="run_new", variables=["temperature"],
           time_method="interp")      # one profile comparison per cast
```

The transect is the casts side by side in time order, each column **the model at that
cast's own time and place**. A cast's depths follow its `depth_convention`, and
`time_method="interp"` interpolates between the model's steps onto the cast's instant
(the default takes the nearest step). Nothing is averaged across the line, and the metrics
pool every (cast, level) pair. Each variable's levels are the ones its casts sampled it
at, merged (binned CTD data shares them). Cells where a cast has no sample are NaN in both
sides, and a cast with none at all is left out of that variable's transect with a warning.

Raw, unbinned casts that share almost no levels are refused until you name them:
`select={"depth": [10, 50, 100, 200]}` (or `depths=`) reads each cast at its nearest
sample. A transect of one cast is that cast's profile comparison.

A list of cast names gives one comparison per cast: all of them, some
(`om.cast_names("line_p")[2:]`), or, with
`select={"transect": {"from": "reference"}, "depth": [...]}`, one section of them in the
list's order. `over=` picks the other readings of the entry: `over="Z"` compares it cast
by cast, and any other (`over="time"`) reads it as one moving platform sampled along its
track, which wants `depths=`.

`casts` says where one cast ends and the next begins, by the first of these that applies:

1. `id`: a column (or netCDF variable) whose value names the cast.
2. A netCDF variable with `cf_role: profile_id`, or a profile-by-level file (one cast per
   profile). These two need no `casts=`.
3. Once `casts=` is declared (`{"gap": "15min"}`, say), a pause between consecutive
   samples longer than `gap` (default `"15min"`) or a jump longer than `distance_m`
   (default 200). The casts are then numbered `1`, `2`, ... and a station that comes back
   later is `P1#2`.

Nothing else is guessed. A `trajectoryProfile` with none of these (a glider's table, a
ship's ADCP) is compared as one moving platform, with a warning that says how to declare
its casts (for a glider, `casts={"id": "profile_id"}`), and `om.cast_names` refuses it.
`casts=` on any other featureType is ignored with a warning. A cast's time is its earliest
sample and its position the median of its samples', so a drifting ship is still one place
(`casts={"position": "first"}` or `"mean"` changes that).
