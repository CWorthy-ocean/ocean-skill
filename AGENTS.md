# AGENTS.md

Instructions for AI coding agents working in this repository. The developer
guide is `docs/contributing.md`.

## Project

ocean-metrics (`ocean_metrics`, imported as `om`; PyPI and conda-forge name
`ocean-metrics`) is model–data validation for ocean models. It reads two things
through intake v2 catalogs, labels one `reference` and one `test`, aligns them
in space and time, computes skill metrics, and plots them with a static
(matplotlib) or interactive (holoviews) renderer. It also checks run health and
model inputs, and runs whole diagnostics from YAML suites (`ocean-metrics-run`).
It is model-agnostic; ROMS specifics live in `ocean_metrics/roms.py`.

## Setup

```bash
mamba env create -f environment.yml   # env name: ocean-metrics
conda activate ocean-metrics
pip install --no-deps -e .
pre-commit install
```

- `environment.yml` is the full stack, including the conda-only xesmf (regridding)
  and pyfes (tides). The pip core in `pyproject.toml` deliberately leaves those out.
- Install other packages with `mamba install -c conda-forge <pkg>`. Use pip only
  for the editable install or a package not on conda-forge: pip can replace
  conda's numpy or netCDF4 with wheels that break compiled packages.
- Ask the user before changing an environment you did not create. An editable
  install points at one checkout; in a worktree, check `pip show ocean-metrics`
  before trusting what is imported.

## Tests

```bash
pytest tests                 # default: skips the slow, render-heavy files
pytest tests -m ""           # everything
pytest tests/test_cache.py   # while iterating, run only what you touched
```

- Always run pytest on `tests/` from this checkout. `tests/conftest.py` points the
  cache at a temp dir for every test (`isolated_cache`); a test run from elsewhere
  can read and pollute the user's real cache, and pass because of it.
- The suite runs under pytest-xdist (`-n auto`); the slow marker covers rendering
  and movies. CI does not run the slow tests: run `pytest tests -m slow` locally
  before finishing a change to plotting, suites or regridding, and report the result.
- An interactive-plot test must render (`hv.render`), not just build the
  holoviews object: some holoviews bugs only appear at bokeh render time.
- Release-script tests live in `ci/` and run with `pytest ci/`.

## Lint

Run `pre-commit run --all-files` before committing: whitespace fixers,
`check-yaml`, `ruff-check --fix`, `ruff-format`, `absolufy-imports`, and
`check-manifest`.

- `pyproject.toml` sets ruff `fix = true`, so `ruff check` rewrites files. To only
  look, use `ruff check --no-fix`.
- Absolute imports only. A dev-only top-level file goes in
  `[tool.check-manifest] ignore`.

## Layout

- `ocean_metrics/catalog.py`: catalog discovery (search tiers), `find`,
  `describe`, `overlap`. `build.py`: building catalogs and kerchunk references
  with code. `catalogs/` and `vocab/` are shipped data, not packages.
- `sources.py`, `readers.py`, `roms.py`: reading and standardizing sources.
- `align.py`, `comparison.py`, `metrics.py`, `combine.py`, `table.py`: the
  comparison pipeline. `field.py`: single-source fields.
- `plot/`: one spec, two renderers (`matplotlib_renderer.py`,
  `holoviews_renderer.py`).
- `cache.py`, `outputs.py`: the result cache and where figures and metrics go.
- `run_health.py`, `river_inputs.py`, `input_integrity.py`: run and input checks.
- `suites/`: YAML suites and the `ocean-metrics-run` / `ocean-metrics-suite` CLIs;
  `suites/templates/` is shipped data.

## Conventions

- A plot change goes in both renderers, static and interactive, every time.
- Heavy or optional libraries (holoviews, xesmf, pyfes, copernicusmarine, ...)
  are imported inside the functions that use them, so `import ocean_metrics`
  works with only the pip core installed.
- Catalogs are built with code (`ocean_metrics.build`), not written by hand.
- Data caveats (for example a partial-period bin) are warnings, not annotations
  on the figure.
- User-visible strings (labels, warnings, errors) use American spelling.
- Keep one source of truth for each name and default; fail fast with a clear
  error instead of a silent default.

## Gotchas

- The cache is keyed by source identity (catalog nicknames and a fingerprint of
  each entry's definition), not by file paths, so a cache can be copied and
  shared. A change to what goes into a key must bump `_FORMAT_VERSION` in
  `cache.py`.
- `_osk_var_order` and `_osk_field_name` in `cache.py` are attribute names stored
  in every cached zarr. Do not rename them.
- Version: an uninstalled checkout reports `9999`; an editable install with no release tag reports `10000.devN+g<hash>`.

## Data safety

Never delete, move, or overwrite model output, source data, a shared cache,
scratch or project storage, or another user's files without the user's explicit
OK, even to start fresh. On a shared machine, give the user the exact command
instead of running it.

## Release notes

A pull request with a user-visible change adds its release note as a file,
`docs/changes/+<name>.<type>.md`, committed with the code (`<name>` is any short
label). The types are the `[[tool.towncrier.type]]` entries in
`pyproject.toml`; `breaking-python` is for changes that break Python code using
the package. Write each note for users in one line, optionally followed by `* `
sub-bullets, one file per note. At release time the pull request number is
filled in and towncrier builds `docs/releases.md` from the files, so do not edit
`docs/releases.md` on a branch. This repository merges pull requests with merge
commits: do not end a commit subject with `(#<issue>)`, because the release
script reads a trailing `(#N)` as the pull request number. Details:
`docs/changes/README.md`.

## Writing docs

Write for an ocean modeler who wants a result. Lead with what the reader does,
show the call and what it returns, and say each thing once and link to it.
Python code blocks in the docs are checked by `tests/test_docs_examples.py`: names and
imports must exist and calls must bind to the real signature, but argument values are
never run. Mark a pseudo-code block `<!-- docs-check: skip -->`.

## Posting on GitHub

This project follows the [C]Worthy AI policy:
https://github.com/CWorthy-ocean/.github/blob/main/AI_POLICY.md

- You may draft pull request descriptions, bug reports, and summaries of test
  results for the user.
- Do not post replies, review comments, answers, or discussion comments on the
  user's behalf, and do not join a discussion on your own. If asked to, tell the
  user that the project asks for replies in their own words, and give them notes
  to write from.
- Fill in `.github/PULL_REQUEST_TEMPLATE.md`, including the `AI disclosure:`
  line: `none`, or `<tool>; <what it did>`.
- Do not add `Co-authored-by`, `Assisted-by`, `Generated-by`, or similar AI
  trailers to commits.
- The user answers for what you open under their account. Tell them plainly what
  you did not run or could not verify.
