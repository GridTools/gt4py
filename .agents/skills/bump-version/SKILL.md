---
name: bump-version
description: Open a PR in GitHub that bumps the GT4Py version in three files and adds a CHANGELOG entry.
---

# bump-version

Bump the GT4Py version and open a PR. For the canonical GT4Py release process,
including how to publish the release tag, see `docs/development/tools/release.md`.

The changelog is edited manually. The remaining version edits are performed by
running:

```bash
./scripts/run update package-version X.Y.Z
```

That script updates both of the following with the same new version `X.Y.Z`:

1. `pyproject.toml` — bump `tool.versioningit.default-version`.
2. `src/gt4py/__about__.py` — bump `on_build_version` to match.

## Inputs

Confirm before starting:

- **Version** to bump to, e.g. `1.1.12`. The project uses a CalVer-style
  sequence (`1.1.N`); the natural next value is `previous + 1`. Read the
  latest release from PyPI, not the local tree, to keep the bump idempotent.
  If a `releasing_v*` branch or an open "Releasing v\*" PR already exists,
  use the version from that in-flight release instead of PyPI. Confirm with
  the user if the bump is not a simple `+1`.
- **Date** in ISO form `YYYY-MM-DD`. Default to today.
- **Changelog entries** grouped under `General`, `Cartesian`, and `Next`.
  Do not invent entries. Each bullet should read like user-facing release
  notes: describe the impact or benefit and avoid implementation details,
  internal class names, or backend-specific mechanics.

## Categorizing changes

Use the PR title scope as the primary signal; fall back to the files touched.

| Scope                                                                                                                                          | Section         |
| ---------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| `feat[next]`, `fix[next]`, `perf[next]`, `refactor[next]`, `test[next]`, `docs[next]`, `build[next]`, `feat[next-dace]`, `fix[next-dace]`, ... | `### Next`      |
| `feat[cartesian]`, `fix[cartesian]`, `perf[cartesian]`, `refactor[cartesian]`, `test[cartesian]`, `build[cartesian]`, `ci[cartesian]`, ...     | `### Cartesian` |
| `fix[eve]`, `feat[eve]`, `refactor[eve]`, `perf[eve]`, `ci:`, `build:`, `chore:`                                                               | `### General`   |

File-location tie-breakers:

- `src/gt4py/cartesian/` → `### Cartesian`
- `src/gt4py/next/` → `### Next`
- `src/gt4py/eve/` → `### General`
- `src/gt4py/storage/` → `### General`

### Section contents

- `### General` — repo-wide changes: CI plumbing, `eve`, Python/NumPy support,
  top-level dependency floors, dev-infra, coding-agents harness.
- `### Cartesian` — user-visible `gt4py.cartesian` changes: stencils,
  backends, frontend syntax, code generation, caching, cartesian dependency
  bumps, and user-visible build/CI changes for cartesian.
- `### Next` — user-visible `gt4py.next` changes: summarize each merged PR
  as a bullet in the same user-facing style as `Cartesian` (impact or
  benefit, no implementation details), grouped under `####` subtopics in
  this order, omitting any with no entries:
  - `#### General` — core `next` changes: common utilities, fields,
    allocators, shared core modules.
  - `#### Frontend` — the DSL: field operators, scan operators, programs,
    named collections, dimensions and slices, type checking and inference
    (`ffront`, `type_system`, `iterator` transforms).
  - `#### Backend` — execution and code generation: gtfn and dace runners
    and the compilation pipeline (`program_processors`, `otf`).
  - `#### Embedded` — embedded in-Python execution and the experimental
    Jax and PyTorch backends (`embedded`,
    `program_processors/runners/experimental`).
  - `#### Other` — everything else: examples, docs-adjacent items,
    anything not fitting the other subtopics.
    Review next PRs both to write their bullets and to ensure none belong in
    `General` or `Cartesian`.

Exclude entirely when purely internal with no user-visible effect:

- Pure refactoring with no behaviour change.
- Pure test code additions/fixes.
- Pure docs/chore with no user-facing impact.

When a PR mixes categories, file it under its primary user-visible effect.

## Step 1 — `CHANGELOG.md`

Insert a new block immediately after the two-line file header and before the
previous release:

```markdown
## [X.Y.Z] - YYYY-MM-DD

### General

- <bullet, once per change, if any>

### Cartesian

- <bullet, once per change, if any>

### Next

#### General

- <bullet, once per change, if any>

#### Frontend

- <bullet, once per change, if any>

#### Backend

- <bullet, once per change, if any>

#### Embedded

- <bullet, once per change, if any>

#### Other

- <bullet, once per change, if any>
```

Rules:

- Headings appear in this order: `General`, `Cartesian`, `Next`.
- `General` is optional; omit it if empty.
- `Next` bullets follow the same user-facing style as `Cartesian`, grouped
  under `####` subtopics (`General`, `Frontend`, `Backend`, `Embedded`,
  `Other`); omit subtopics with no entries. Within a subtopic, order by
  substructure: group changes that touch the same component together
  (e.g. all dace-backend-related changes under `Backend`, all `ffront`
  changes under `Frontend`).
- Use present-tense imperative-ish phrasing for bullets.
- Keep bullets user-focused, not implementation-focused.
- Do not include PR or issue numbers in bullets; the commit/PR history already
  links them.
- Blank lines separate the header, each section, and the previous release.

## Step 2 — Version files

Run the helper script to bump the fallback version in both
`pyproject.toml` and `src/gt4py/__about__.py`:

```bash
./scripts/run update package-version X.Y.Z
```

This preserves the required `+unknown.version.details` local part.

## Step 3 — verify

Confirm all three occurrences use the same `X.Y.Z`:

- `CHANGELOG.md`: `## [X.Y.Z] - ...`
- `pyproject.toml`: `default-version = "X.Y.Z+unknown.version.details"`
- `src/gt4py/__about__.py`: `on_build_version: Final = "X.Y.Z+unknown.version.details"`

## Step 4 — branch, commit, push, PR, and release tag

- **Branch**: `releasing_vX.Y.Z`
- **Commit / PR title**: `Releasing vX.Y.Z` (note the `v` prefix here only)
- **PR body**: `Bump version to X.Y.Z and update CHANGELOG.` (optional)
- **Target**: upstream `main` (`GridTools/gt4py:main`)

If `releasing_vX.Y.Z` already exists, commit on that branch and push; do not
open a duplicate PR.

Stage the changed files, then run:

```
uv run pre-commit run
```

Do not run the full `-a` suite or the test suites for a pure metadata bump.

After the PR is merged, publish the GitHub release and tag `vX.Y.Z` following
the instructions in `docs/development/tools/release.md`.
