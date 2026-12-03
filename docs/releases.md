# Release notes

<!-- towncrier release notes start -->

## 0.1.1

### Bug Fixes

* Tidal harmonic analysis (`tidal_amplitude`, `tidal_phase`) now needs pyfes 2026.2 or newer, and raises an error that says so when an older pyfes is installed; before, an older pyfes imported fine and then failed partway through the fit. `environment.yml` now requires `pyfes>=2026.2`. ([#355](https://github.com/CWorthy-ocean/ocean-metrics/pull/355))
* `import ocean_metrics` no longer fails on Windows with a `UnicodeDecodeError`. The package now reads and writes every text file (its own source, suite YAML, catalogs, reports) as UTF-8 instead of the platform's default encoding, which on Windows is usually cp1252. ([#356](https://github.com/CWorthy-ocean/ocean-metrics/pull/356))

## 0.1.0

### Miscellaneous

* First release on PyPI and conda-forge. ([#352](https://github.com/CWorthy-ocean/ocean-metrics/pull/352))
