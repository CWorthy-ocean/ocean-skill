# Release-note fragments

Every pull request with a user-visible change adds a file here holding its
release note, named `+<name>.<type>.md` (any short `<name>`, for example
`+bottom-fill.bugfix.md`) and committed with the code. The note is one line for
the release reader, optionally followed by `* ` sub-bullets. At release time
each `+<name>` file is renamed after the pull request that added it, then
`towncrier build` turns the fragments into a section of
[`docs/releases.md`](../releases.md) and deletes them.

| Type              | Section in the release notes |
|-------------------|------------------------------|
| `breaking`        | Breaking Changes             |
| `breaking-python` | Python API Changes           |
| `output`          | Changes to Output            |
| `deprecation`     | Deprecations                 |
| `feature`         | New Features                 |
| `bugfix`          | Bug Fixes                    |
| `improvement`     | Improvements                 |
| `misc`            | Miscellaneous                |

The [contributor guide](../contributing.md) has the details and examples.

## Commit subjects and PR numbers

This repository merges pull requests with merge commits, not squash merges.
`ci/number_fragments.py` finds the PR a `+<name>` fragment belongs to from the
commit that added the file: if that commit's subject ends in `(#N)`, `N` is taken
as the PR number, and only otherwise does the script ask the GitHub API which
merged PR contains the commit. So do not end a commit subject with `(#<issue>)`
that refers to an issue: the fragment would be linked to the wrong number.
