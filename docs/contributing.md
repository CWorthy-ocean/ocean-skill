# Contributing

Thank you for helping with ocean-metrics. This page covers setting up, testing, the
checks a pull request has to pass, release notes, releases and building these docs.

Before you open an issue or a pull request, read the
[\[C\]Worthy AI policy](https://github.com/CWorthy-ocean/.github/blob/main/AI_POLICY.md).
Every pull request description carries one `AI disclosure:` line (`none`, or the tool and
what it did), which the pull request template provides. Keep each pull request focused on
one thing, and open an issue first for anything larger than a fix.

## Package layout

```text
ocean_metrics/     the package (flat layout); ocean_metrics/catalogs/ ships the reference catalogs
catalogs/          project-local catalogs you build (auto-discovered; gitignored)
tests/             pytest suite
docs/              this documentation (MyST Markdown); docs/changes/ holds release-note fragments
examples/          short runnable scripts
environment.yml    conda scientific stack (the source of truth for a working environment)
```

## Development environment

```bash
git clone https://github.com/CWorthy-ocean/ocean-metrics.git
cd ocean-metrics
mamba env create -f environment.yml
mamba activate ocean-metrics
pip install --no-deps -e .
pre-commit install
```

`environment.yml` provides the whole scientific stack, including the conda-only packages
(`xesmf`, `pyfes`); see {doc}`installation` for what each extra adds.

## Running the tests

```bash
mamba activate ocean-metrics
pytest tests
```

Run the tests **from the repository root with `pytest tests`, or from inside `tests/`**,
not from a copy of the tree. `tests/conftest.py` points the on-disk cache at a temporary
directory for every test, so the suite never reads or writes your real cache (see
{doc}`configuration`); running it from somewhere else defeats that. A test that needs its
own catalog search path asks for the `isolated_catalogs` fixture; it is not automatic.

The default run skips tests marked `slow` (real data, regridding, heavy rendering) and
runs in parallel with `pytest-xdist`. To run everything, clear the marker filter with an
empty selector, and to run only the slow tests select them:

CI does not run the slow tests (they take over half an hour on GitHub's runners), so run
them yourself before you open or update a pull request that touches plotting, the suites
or regridding:

```bash
pytest tests -m ""        # the full suite
pytest tests -m slow      # only the slow tests
pytest tests/test_docs_examples.py -p no:xdist -o addopts=""   # one file, serially
```

`tests/test_docs_examples.py` checks the Python examples in these docs and in the
README against the package, without running them. Every `om.<name>` and
`from ocean_metrics... import` must resolve; every call must bind to the real signature,
required arguments included; and a method called on what `om.compare`, `om.field` or
`om.health` returns must exist. A block that does not parse fails. It does not check
argument values or that a call works on real data. Put `<!-- docs-check: skip -->` on the
line before a code fence to exempt a block (for instance, pseudo-code).

## Contributing code

Write your change, then run the tests as above. When they pass, run the linters:

```bash
pre-commit run --all-files
```

Some problems are fixed automatically (the ruff linter and formatter); others need a manual
fix. Follow the instructions in the terminal until every check passes, then commit and
push to GitHub.

Write docstrings in the NumPy style, since the {doc}`api` is generated from them.
User-visible messages (labels, warnings, errors) use American spelling.

## Writing a release note

A pull request that changes something users could notice adds a release note: a file in
`docs/changes/` named `+<name>.<type>.md`, where `<name>` is any short label, such as
`+bottom-fill.bugfix.md`. Commit it with your code. The `+` means the pull request number
is filled in at release time, from the merge commit, so the note links to your pull
request. If you already know the number you can use it instead: `<PR number>.<type>.md`.
At release time the notes are collected into `docs/releases.md` and the files are deleted,
so don't edit `docs/releases.md` yourself.

The type decides the section the note appears under:

| type | section | for |
|---|---|---|
| `breaking` | Breaking Changes | a setup that worked now fails or needs an edit: a changed or removed argument or key, input that is now rejected, a YAML or output file that code reading it can no longer use |
| `breaking-python` | Python API Changes | a change to the Python API that breaks code written against it: a renamed or removed function, argument or return type |
| `output` | Changes to Output | the same setup still runs, but what it writes differs: values, file layout, figure or table content |
| `deprecation` | Deprecations | something that still works but will be removed |
| `feature` | New Features | new capabilities |
| `bugfix` | Bug Fixes | code that did not do what it should, and now does |
| `improvement` | Improvements | better behavior, messages or performance of existing code |
| `misc` | Miscellaneous | documentation, CI, packaging and test changes worth mentioning |

Write the note for someone reading the release notes, not for the reviewer: what changed
for them and anything they need to do, in one line. Details for the reviewer go in the
pull request description. If the reader needs more, add `* ` sub-bullets on the following
lines. A change that both breaks code and changes output gets one note of each type. A
deprecation note reads `Deprecated: <what>, removed in <release>; use <replacement>.`

A pull request with nothing for users to read about, such as a test-only change or a typo
fix, needs no note; ask a maintainer to add the `no-changelog` label. The changelog check on
the pull request fails until it has a note or the label.

To preview the notes as they will appear:

```bash
towncrier build --draft --version Unreleased
```

(`towncrier` is installed by the `dev` extra.)

## Making a release

For maintainers:

1. Run the *Finalize Release Notes* workflow from the repository's Actions tab with the
   new version, for example `0.2.0`. It renames each `+<name>` file after the pull request
   that added it, turns the files in `docs/changes/` into a section of `docs/releases.md`,
   deletes them, and opens a *Finalize release notes for 0.2.0* pull request from the
   `next_release_notes` branch.
2. Edit the notes on that pull request if they need it: merge overlapping notes, reorder,
   fix wording.
3. Merge it. This creates the tagged GitHub release with those notes, which publishes the
   package to PyPI.
4. The conda-forge feedstock's bot notices the new PyPI release and opens a pull request
   on the feedstock; merge it once its checks pass, and the conda package follows.

## Building the documentation

The conda environment from `environment.yml` already has the docs tools. Build:

```bash
cd docs
make fresh      # clear the build and the generated API pages
make html
```

Open `docs/_build/html/index.html` in a browser. Read the Docs builds with
warnings treated as errors, so build locally with `make html SPHINXOPTS="-W --keep-going"`
to see what it would reject.

Docs pages are MyST Markdown. Python code blocks are checked by the test suite (above), so
a renamed argument fails the tests rather than silently leaving a broken example.
