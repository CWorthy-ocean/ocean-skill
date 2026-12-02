# Variable specs

You ask for a variable by whatever name you know it by, and the package works out what
each source calls it. When a plain name is not enough (a sum of components, a formula, a
different recipe per side), a **variable spec** says how to build the quantity. This
page covers both.

## Names and the vocabulary

`variable=` and `variables=` accept a short key (`"nitrate"`), a CF standard name
(`"mole_concentration_of_nitrate_in_sea_water"`), or any alias (`"NO3"`), in any case. All
of them resolve to one canonical standard name, and `compare` warns once if the name you
gave was not already the canonical form, so it is never unclear which variable was used.

```python
import ocean_metrics as om

om.find(variable="nitrate")
om.find(variable="NO3")                                           # the same sources
om.find(variable="moles_of_nitrate_per_unit_mass_in_sea_water")   # WOA's spelling: same again
```

Products disagree about what a quantity is called: WOA declares nitrate per unit mass,
ROMS and GLODAP per unit volume. The vocabulary treats them as one quantity, and
`compare` converts units between them (WOA's umol/kg to mmol m-3 at a density of
1025 kg m-3).

### The vocabulary files

The vocabulary is data, in `ocean_metrics/vocab/`, as two files.

`vocabulary.yaml` maps each short key to the spellings of a variable name or `standard_name`
attribute. It is written in [cf-xarray](https://cf-xarray.readthedocs.io)'s own
`custom_criteria` shape, so any package can use it as is, with no ocean-metrics code:

```python
import cf_xarray, yaml

criteria = yaml.safe_load(open("vocabulary.yaml"))
with cf_xarray.set_options(custom_criteria=criteria):
    no3 = ds.cf["nitrate"]          # finds NO3, nitrate, mole_concentration_of_nitrate...
```

`units.txt` adds ocean units on top of cf-xarray's unit registry (`equivalent` for
alkalinity, `oxygen_ml_per_l`) and a `seawater` context that converts per-mass to
per-volume concentrations through a density `rho` (kg m-3, default 1025).

Product-specific names (`thetao`, `t_an`) are deliberately absent. A product's own variable
name belongs in its catalog entry's `standard_names`, not in a vocabulary every package
shares. The keys cover nutrients, oxygen, carbon, chlorophyll, temperature, salinity,
currents, wind, sea level and the mixed layer depth family; the file is the authoritative
list.

### Extending it in code

Add to the vocabulary at runtime, with no restart. Nothing is written to the file:

```python
from ocean_metrics import vocabulary

vocabulary.add_alias("chlorophyll", "chlor_a")       # a new spelling for an existing concept
vocabulary.add_pattern("temperature", r"(?:sea_water_)?temp_probe")   # a family of spellings
vocabulary.register("nitrite", "mole_concentration_of_nitrite_in_sea_water", aliases=["NO2"])
vocabulary.resolve_name("nitrite")                    # the canonical standard name
```

A pattern is matched against the **whole** name, case-insensitively, so keep it narrow:
enumerate the decorations, never a trailing `.*`. A name two entries both match is
ambiguous, and the package warns and passes it through instead of guessing. To fix one
product's wrong name, prefer the catalog's `standard_names`
([catalogs](catalogs.md#fix-a-products-wrong-metadata-in-the-catalog)).

## The four shapes of a spec

| Shape | Looks like | Use it for |
|---|---|---|
| a name | `"nitrate"` | almost everything |
| a combination | `{"sum": [...], "standard_name": ...}` | one quantity built from several variables |
| a calculator | `{"calculate": "mld", ...}` | a real formula |
| a pair-spec | `{"test": ..., "reference": ...}` | different recipes for the two sides of a comparison |

A *list* of specs is a different thing: several quantities, one figure. `om.compare`'s
`variables=` fans a list into a `ComparisonSet`, and `om.field`'s `variable=` fans one into a
`FieldSet`. Any shape can be one entry in that list, or in a suite's `variables:`.

### Combinations

A combination sums, differences, multiplies or divides variables into one field. MARBL
splits chlorophyll into three phytoplankton components, while MODIS ships the total under
one CF name:

```python
om.compare(
    reference="modis_chl", test="GOM_bgc",
    variables=[{"sum": ["spChl", "diatChl", "diazChl"],
                "standard_name": "mass_concentration_of_chlorophyll_a_in_sea_water"}],
    aggregate={"time": "mean"},
)
```

The operators are `sum`, `product`, `difference` and `ratio`. Fields with different units
are refused rather than silently added. The `standard_name` is also the fallback: a source
with *none* of the components is taken to use the other convention, and the standard name
is looked up directly. Having *some* components but not all warns loudly, since
three-quarters of a total is a wrong number rather than a smaller one.

A combination you reuse can be named once with
`from ocean_metrics.operators import register_derived`, and then used by that name.
`total_chlorophyll` is built in.

## Calculators

A calculator is a registered function that reads a whole dataset, because a real formula
needs variables and coordinates the spec never names. Select one with `"calculate"`; every
other key is an argument to it.

| Calculator | Gives you | Section |
|---|---|---|
| `mld` | mixed layer depth by a chosen criterion | [below](#mixed-layer-depth) |
| `depth_of` | depth of a column's minimum or maximum | [below](#water-column-calculators) |
| `thickness` | summed thickness of layers below or above a threshold | [below](#water-column-calculators) |
| `horizontal_gradient` | magnitude of a field's horizontal gradient, per km | [below](#horizontal-gradient) |
| `tidal_amplitude`, `tidal_phase` | harmonic constants per constituent | [below](#tides) |
| `baroclinic_pressure_flux` | depth-integrated internal-tide energy flux | [below](#baroclinic-pressure-flux) |

### Mixed layer depth

Mixed layer depth is computed by a chosen criterion, from a ROMS run's temperature (and,
for the density criterion, salinity). Point it at the run's physics output, not a
biogeochemistry file that carries neither:

```python
om.field("GOM_his", {"calculate": "mld", "method": "density_threshold"})
```

`method` is required, because it decides the result's name. The threshold methods are:

| `method` | Criterion | Result name |
|---|---|---|
| `density_threshold` | 0.03 kg m-3 from 10 m | `ocean_mixed_layer_thickness_defined_by_sigma_theta` |
| `temperature_threshold` | 0.2 °C from 10 m | `ocean_mixed_layer_thickness_defined_by_temperature` |

CF names a mixed layer depth by the variable that defines its base, not by the threshold.
`threshold=` and `ref_depth=` in the spec change the numbers, and they ride on the
result's `mld_threshold` and `mld_ref_depth` attrs. The depth is found by linear
interpolation between the two bracketing levels. A column shallower than `ref_depth`, or
mixed to the bottom, is NaN. The Holte and Talley hybrid algorithms
(`density_algorithm`, `temperature_algorithm`) are named but not implemented yet and raise
`NotImplementedError`.

**Broad and specific names.** There is a generic `"mld"` and one name per criterion:
`"mld_by_sigma_theta"`, `"mld_by_sigma_t"`, `"mld_by_temperature"`,
`"mld_by_mixing_scheme"`. `"mld"` finds and compares *any* definition. A specific name asks
for that one, and is never answered by the generic name or by a sibling. Copernicus
`mlotst` and the Holte and Talley climatology are `mld_by_sigma_theta`; ROMS' KPP `hbls` is
`mld_by_mixing_scheme`.

```python
om.find(variable="mld")                  # a mixed layer depth of any definition
om.find(variable="mld_by_sigma_theta")   # only the potential-density ones
```

A plain `variables=["mld"]` comparison can therefore pair two *different* definitions
(KPP `hbls` against a sigma_theta climatology) and warns once when it does, since the bias
partly measures the definitions. The like-for-like route is a pair-spec:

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

Inside one dataset, `"mld"` resolves to the single definition it carries (with a warning
naming it). If it carries several, it warns, names them, and treats the variable as not
available until you ask for one by name. `vocabulary.register(..., broader="mld")` files a
new definition under the broad name, and `vocabulary.narrower_names("mld")` lists them.

### The Holte and Talley recipe

The like-for-like reference for a model's `density_threshold` mixed layer depth is the Holte
and Talley Argo climatology. Its `mld_dt_mean` field is the same 0.03 kg m-3 density
criterion, but the raw file needs a catalog entry that names it
`ocean_mixed_layer_thickness_defined_by_sigma_theta` and promotes `month`, `lat` and `lon` to
coordinates. The full build recipe is in
[catalogs](catalogs.md#fix-a-products-wrong-metadata-in-the-catalog). Once built,
`om.find(variable="mld_by_sigma_theta")` finds it and the pair-spec above reads it by that
name.

### Pair-specs

`{"test": <spec>, "reference": <spec>}` is for the case a `Comparison` cannot otherwise
express: two sides that need genuinely different recipes for the same quantity, as above.
Details and the `select`/`aggregate` forms are in [comparisons](comparisons.md#pair-specs-different-recipes-per-side).
`standard_name` is optional: both sides already agree, and the test side names the figure.
Set it to name the figure yourself, or when the two sides' CF names legitimately differ.
Without one, a mismatch between what the sides resolve to is a warning. Swap the test side
for `temperature_threshold` and it warns, since a temperature-defined mixed layer is not the
density-defined one the climatology holds. `Comparison` accepts a pair-spec; `Field` does
not, since it has no second side.

### Water-column calculators

`depth_of` and `thickness` answer "where, and how thick" for any variable's profile, on
native ROMS output and depth-level products (WOA23, GLODAP) alike, so one spec serves both
sides of a comparison. Each takes a `variable` (any name or spec) and returns one number
per water column:

```python
# depth (m, positive down) of the column's minimum -- or maximum -- of a variable
{"calculate": "depth_of", "variable": "oxygen", "extremum": "min"}
# summed thickness (m) of the layers where the variable is below -- or above -- a
# threshold: mmol m-3 for a concentration whatever the source stores, else the
# variable's own units. This one is the 50 mmol m-3 OMZ.
{"calculate": "thickness", "variable": "oxygen", "below": 50}
```

The same dicts go in a suite's `variables:` list as YAML flow maps. `extremum` is
required, and `thickness` takes exactly one of `below` or `above` (strict `<` and `>`).

- On ROMS the depth of each level is its own `z_rho`, and a layer's thickness is the distance
  between its two interfaces (`z_w`, built from the run's stretching parameters when it
  carries them, otherwise estimated from level centers with a warning). On depth-level data
  a level's thickness runs between the midpoints to its neighbors, the shallowest level
  starts at 0 m, and the deepest extends half a spacing below its depth.
- A tie for the extremum reports the shallowest level. A column with no data (land) is NaN;
  a column with data where nothing qualifies is 0 m thick, not NaN.
- These read the whole column themselves, so they take no `depth` selection. Time still
  works as usual: they are computed at every step, so `aggregate={"time": "mean"}` is the
  *mean depth of the minimum*, which is not the depth of the minimum of the mean profile.
- `aggregate={"depth": "min"}` (or `"max"`) reduces the vertical axis whatever it is called
  (`depth` on WOA, `s_rho` on native ROMS, `Z` works too). A plain `mean` over native levels
  is refused, since their thicknesses are uneven, unless a depth-band selection has attached
  cell weights.

### Horizontal gradient

`horizontal_gradient` works on a *layer*: the magnitude of a field's horizontal gradient,
per km, taken after the depth selection and after any time aggregate (so `{"time": "mean"}`
gives the gradient of the mean field):

```python
om.compare(
    reference="woa23_oxygen_annual", test="my_run",
    variables=[{"calculate": "horizontal_gradient", "variable": "oxygen"}],
    select={"depth": 300}, depth_method="interp", aggregate={"time": "mean"},
)
```

Centered differences use the great-circle distance between neighbors, read off the field's
own lon/lat, so ROMS and WOA are treated alike. A cell without both neighbors (a domain
edge, the edge of a `select` box, next to land) is NaN. On ROMS give
`depth_method="interp"`: `nearest` jumps between s-levels from column to column, which
corrupts a derivative, and warns. Native s-levels left standing are refused.

### Tides

`tidal_amplitude` (m) and `tidal_phase` (Greenwich phase lag, degrees 0 to 360) return a
2-D map per constituent. They work from whichever form the source takes:

- a **real/imaginary pair**, such as a roms-tools tidal forcing file's `ssh_Re`/`ssh_Im` or
  a TPXO atlas's `hRe`/`hIm`: amplitude is `hypot(Re, Im)`, with exact zeros read as land;
- an **SSH time series** (ROMS `zeta`): harmonic analysis with
  [pyFES](https://github.com/CNES/aviso-fes), cell by cell, as a joint least-squares fit over
  several constituents, so K1 is not contaminated by O1. pyFES is optional, needs conda, and
  must be 2026.2 or newer (`conda install -c conda-forge 'pyfes>=2026.2'`).

```python
om.compare(test="his", reference="iceland_tides_frc",
           variables=[{"calculate": "tidal_amplitude", "constituent": ["K1", "M2"]}]).plot()
```

A list of constituents fans into one row each, from one cached analysis. Building the
reference from a forcing file is covered in [catalogs](catalogs.md#tidal-forcing-as-a-reference).
Forcing-file amplitudes include the nodal factor at the forcing's start date.

### Baroclinic pressure flux

`baroclinic_pressure_flux` is the time-mean, depth-integrated baroclinic pressure flux
(the internal-tide energy flux), east or north, rotated to true directions and in W m-1:

```python
om.field("his", {"calculate": "baroclinic_pressure_flux", "component": "eastward"})
```

It needs the model's own `up` and `vp` (UCLA ROMS `calc_pflx` switched on) and the grid's
`angle`. `rho0` (default 1027) converts from the model's pressure/rho0 convention. Computing
the flux offline from 3-D `u`, `v`, T and S is not supported.

### Register your own calculator

`register_calculator` is public API, so any function can be plugged in from a notebook with
no change to the package. The function receives the dataset and the spec's other keys, and
returns a `DataArray`:

```python
from ocean_metrics.operators import register_calculator

@register_calculator("eke")
def eddy_kinetic_energy(ds, **kwargs):
    ...          # read whatever ds carries, return a DataArray
    return da

om.field("GOM_bgc", {"calculate": "eke"})
```

A spec stays data (a name plus keyword arguments, not the function), so it serializes into a
cache key and survives a round trip through YAML. Pass `layer=True` to register a *layer*
calculator, `fn(da, *, variable=None, **kwargs)`, which gets the 2-D layer the depth select
already produced (the right shape for a horizontal operator). Bump `version=` when the
formula changes so cached results are recomputed, and pass `inputs=` (the variable names the
spec needs) so catalog sources can be filtered before anything is read.

## Climatologies as one source

The `woa23_<var>_month01` to `month12` entries each hold one undecoded step.
`woa23_<var>_monthly` (nitrate, oxygen, phosphate, salinity, silicate, temperature) stacks
all twelve into one source with a `month` coordinate attached, so a month `groupby` works on
a time axis that has no calendar to read one from. That is what a question about the seasonal
cycle itself needs. WOA's monthly fields reach 1500 m, deeper than the annual ones usually
get compared. Build the same for another twelve-file product by passing `build.add_source`
the list of files, with `reader_kwargs={"combine": "nested", "concat_dim": "time"}`,
`climatology=True` and `climatology_period="monthly"`.
