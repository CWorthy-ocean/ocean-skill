# Configuration

ocean-metrics reads three environment variables and three folders. Each has a matching
function so a script or notebook can set the same thing in code, and a suite YAML can set
the first two for a whole run. There is no configuration file.

## Environment variables

| variable | what it sets | default |
|---|---|---|
| `OCEAN_METRICS_DIR` | The **base directory** for processed intermediates and downloaded observation files (see [Cache](#cache-and-downloads)). | the user cache directory chosen by [platformdirs](https://platformdirs.readthedocs.io) for the application `ocean-metrics` (for example `~/Library/Caches/ocean-metrics` on macOS and `~/.cache/ocean-metrics` on Linux) |
| `OCEAN_METRICS_CATALOGS` | Extra **catalog directories** to search, separated by the platform path separator (`:` on Linux and macOS, `;` on Windows). Meant for a shared or team catalog folder. | unset |
| `OCEAN_METRICS_OUTPUT` | The root of the **outputs tree** that figures and metrics tables are written to. | `./output`, relative to the working directory |

```bash
export OCEAN_METRICS_DIR=/scratch/me/ocean-metrics-cache
export OCEAN_METRICS_CATALOGS=/shared/team/catalogs:/shared/other/catalogs
export OCEAN_METRICS_OUTPUT=~/validation-output
```

A leading `~` in any of these is expanded.

## Catalogs

Catalogs are native intake v2 YAML files. Every `*.yaml` in a catalog directory is read,
and the entries from all of them are merged into one namespace (`om.catalogs`). When two
catalogs define the same name, the one found later in the search order wins, and
ocean-metrics warns about the collision. The search order, from lowest precedence to
highest, is:

1. **Shipped catalogs**: the reference catalogs inside the installed package (see
   {doc}`shipped-catalogs`).
2. **Shared tier**: the directories in `OCEAN_METRICS_CATALOGS`, in order, then any
   directory registered with {func}`om.catalog.add_search_path <ocean_skill.catalog.add_search_path>`
   (later registrations shadow earlier ones). A suite YAML's `catalog_search_paths:` key
   registers into this tier too.
3. **OS user config directory**: `catalogs/` inside the platformdirs user config
   directory for `ocean-metrics` (for example
   `~/Library/Application Support/ocean-metrics/catalogs` on macOS). This is an older
   location that is still searched.
4. **User directory**: `~/.ocean-metrics/catalogs`.
5. **Project-local**: a `catalogs/` directory in the working directory, or in the nearest
   parent that has one, stopping at the project root (the first parent holding a
   `pyproject.toml` or `.git`). Where both exist, the directory nearest the working
   directory wins.

Ask the package what it is using right now:

```python
import ocean_metrics as om

om.catalog.search_paths()   # the ordered list, lowest precedence first
om.catalogs                 # every source found, by name
```

Catalogs you generate for your own model output are best written to `./catalogs/` for a
project, or `~/.ocean-metrics/catalogs` to use them from anywhere. See
{doc}`guide/catalogs`.

## Cache and downloads

Processed intermediates (aligned comparisons, prepared sources, regridding weights,
calculated fields, run-health scans) are cached so a repeat call reads from disk instead
of recomputing. Observation files that are downloaded over HTTP are kept there too.
Everything in the cache can be regenerated and is safe to delete at any time.

The base directory is chosen in this order:

1. `om.cache.enable("/path/to/base")`, called in code (or `cache_dir:` in a suite YAML,
   which makes that call before the suite touches any source).
2. `OCEAN_METRICS_DIR`.
3. The platformdirs user cache directory for `ocean-metrics`.

Give `enable` the **base** directory, not `.../cache`. Inside it:

| path | holds |
|---|---|
| `<base>/cache/prepared`, `aligned`, `calculated`, `health`, `inputs` | cached results, one folder per kind |
| `<base>/cache/weights` | regridding weights (named by a hash of the two grids, so they are safe to share) |
| `<base>/cache/obs` | downloaded observation files |

The cache is keyed by source *names* (nicknames), not paths, so a cache folder can be
copied to another machine or shared. Turn caching off for the process with
`om.cache.disable()`, or for one call with `cache=False`; `om.cache.info()` reports where
it lives and how large it is. See {doc}`guide/caching`.

## Outputs

Figures and metrics are deliverables, so they do **not** go into the cache. They are
written to a visible, project-scoped tree:

```text
<output base>/<project>/
    figures/<name>.png
    metrics/<name>.csv        (and a .txt rendering)
```

The output base is chosen in this order: `om.outputs.set_base("/path")`, then
`OCEAN_METRICS_OUTPUT`, then `./output`. A suite writes to its own `output_dir:`.
`om.outputs.info()` shows what is there.

## Settings in a suite YAML

A suite file can carry its own versions of the catalog and cache settings, so it behaves
the same when run from cron or handed to a collaborator, where no shell profile has set
the environment variables:

| suite key | same as |
|---|---|
| `catalog_search_paths:` | `OCEAN_METRICS_CATALOGS` / `om.catalog.add_search_path` (relative paths are relative to the suite file) |
| `cache_dir:` | `OCEAN_METRICS_DIR` / `om.cache.enable` (relative to the suite file) |
| `output_dir:` | `OCEAN_METRICS_OUTPUT` / `om.outputs.set_base` |

See {doc}`guide/suites`.

% deprecated names added after the rename
