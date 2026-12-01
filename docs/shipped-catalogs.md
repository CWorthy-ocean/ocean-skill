# Shipped catalogs

ocean-metrics ships eight reference catalogs inside the package, so common observational
products work without any setup. They are the lowest-precedence tier of the
{doc}`search path <configuration>`: a catalog of yours with the same entry name takes
precedence. Every entry points at a remote location (HTTPS, ERDDAP or Copernicus
Marine), and nothing in them is machine-specific. Files that must be downloaded are
cached on first read (see {doc}`guide/caching`).

Together the catalogs hold 1,193 entries. Use the package to explore them rather than
reading the YAML:

```python
import ocean_metrics as om

om.find(variable="temperature")     # which entries have it, across every catalog
om.find_catalogs(name="woa")        # search catalog files themselves
om.describe("woa23_oxygen_annual")  # one entry's metadata, or a whole catalog
om.catalogs                         # everything discovered, as a browsable view
```

| catalog | entries | covers |
|---|---:|---|
| [`woa`](#woa) | 84 | World Ocean Atlas 2023 climatologies |
| [`glodap`](#glodap) | 1 | GLODAPv2 mapped climatologies |
| [`oceansoda`](#oceansoda) | 1 | OceanSODA surface carbonate system |
| [`modis_aqua`](#modis_aqua) | 519 | MODIS Aqua chlorophyll a |
| [`coastwatch`](#coastwatch) | 31 | NOAA CoastWatch ERDDAP gridded products |
| [`copernicus`](#copernicus) | 42 | Copernicus Marine products |
| [`ooi_papa`](#ooi_papa) | 41 | OOI Station Papa time series |
| [`whots`](#whots) | 474 | WHOTS mooring (OceanSITES) |

(woa)=
## `woa`: World Ocean Atlas 2023

NOAA NCEI objectively analyzed climatologies at 1 degree: temperature, salinity, oxygen,
nitrate, phosphate and silicate. 84 entries: for each of the six variables, an
`_annual` entry, twelve `_month01` to `_month12` entries, and a `_monthly` entry that
stacks the twelve months along time. Files are downloaded on first read.

Example names: `woa23_temperature_annual`, `woa23_oxygen_month07`,
`woa23_nitrate_monthly`.

(glodap)=
## `glodap`: GLODAPv2

The GLODAPv2.2016b mapped climatologies from NOAA NCEI, on a global grid with depth
(longitude in 0 to 360 form). One entry, named `glodap`; `om.describe("glodap")` lists the
variables it holds.

(oceansoda)=
## `oceansoda`: OceanSODA

Gridded surface-ocean carbonate system, 1982 to 2024 (monthly): temperature, salinity,
total alkalinity, dissolved inorganic carbon, pCO2 and the aragonite and calcite
saturation states, at 1 degree. One entry, named `oceansoda`.

(modis_aqua)=
## `modis_aqua`: MODIS Aqua chlorophyll

MODIS Aqua chlorophyll a at 9 km, 2003 onward. 519 entries, one product per entry:
daily composites (365 entries), 8-day and 32-day rolling composites, and monthly and
seasonal climatologies over multi-year ranges. Entry names spell out the product, for
example `MODIS Aqua chlorophyll a April climatology 2003-2022 9km`; use `om.find` to
search them.

(coastwatch)=
## `coastwatch`: NOAA CoastWatch

Gridded satellite and analysis products served by the NOAA CoastWatch ERDDAP: sea
surface temperature (MUR, OISST, ERSST, VIIRS), chlorophyll (MODIS and VIIRS),
primary productivity, sea ice, winds and wind stress, and waves. 31 entries named by
their ERDDAP dataset ID, for example `jplMURSST41`, `ncdcOisst21Agg` and
`erdMH1chla1day_R2022SQ`.

(copernicus)=
## `copernicus`: Copernicus Marine

Products from the Copernicus Marine Service: GLORYS reanalysis, SST (OSTIA, ESA CCI, C3S),
sea level (DUACS), ocean color and productivity, surface currents, winds and waves. 42
entries, each product in two forms that differ in how the data are chunked on the server: a `_geo`
entry, fast for maps and regional means, and a `_timeseries` entry, fast for long records at
a few locations. Examples:
`glorys_my_daily_geo`, `ssh_duacs_my_daily_geo`, `sst_ostia_nrt_daily_timeseries`.
Reading needs the `copernicus` extra (`pip install "ocean-metrics[copernicus]"`, already
in the conda package) and a free Copernicus Marine account. Log in once with
`copernicusmarine login`; the toolbox keeps the credentials and ocean-metrics checks them
at the first read, raising an error that says so when they are missing or expired.

(ooi_papa)=
## `ooi_papa`: OOI Station Papa

Ocean Observatories Initiative instruments at Global Station Papa (50 N, 145 W, Gulf of
Alaska), 2013 to 2025: CTDs, oxygen, fluorometers (chlorophyll, CDOM), pH and velocity
from moorings and profilers. 41 entries, one per ERDDAP time-series dataset, named by
OOI reference designator, for example `ooi-gp02hypm-wfp02-04-ctdpfl000`.

(whots)=
## `whots`: WHOTS mooring

The WHOI Hawaii Ocean Time-series Site surface mooring, 100 km north of Oahu, from
OceanSITES (NCEI), 2004 to 2024. 474 entries: per-deployment MicroCAT and SeaCAT CTDs
at fixed depths, ADCPs, surface meteorology and velocity, plus merged 2004 to 2021
records. Names encode the deployment and instrument, for example
`WHOTS_200408-202108_D_MLTS-1H` (merged record) and `WHOTS_2024_R_M-1`.
