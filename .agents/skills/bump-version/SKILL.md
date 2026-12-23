---
name: bump-version
description: Prepare a GT4Py release PR ("Releasing vX.Y.Z") — pick the next version, draft the CHANGELOG entry from the PRs merged since the last release, bump the fallback version and open the PR. Use when asked to cut, prepare or bump a release, or to write a release's changelog. Not for adding a changelog line to an ordinary PR, nor for tagging or publishing to PyPI (see docs/development/tools/release.md).
---

# bump-version

Agent recipe for the release PR. The canonical release process, including the
tag and the publishing after merge, is `docs/development/tools/release.md`.

## Inputs

Confirm before starting:

- **Version** `X.Y.Z`: normally the latest release's patch number + 1
  (e.g. `1.2.6` → `1.2.7`). Take the latest release from GitHub
  (`gh release list -R GridTools/gt4py -L 1`) and PyPI
  (`curl -s https://pypi.org/pypi/gt4py/json | jq -r .info.version`), not
  from the local tree; ask the user if the two disagree. If a
  `releasing_v*` branch or an open release PR exists
  (`gh pr list -R GridTools/gt4py --search "Releasing in:title"`), continue
  that release instead. Confirm with the user if the bump is not patch + 1.
- **Date** `YYYY-MM-DD`, default today.
- **Changes**: the PRs merged since the previous release `vP`:
  `git fetch upstream --tags`, then `git log --oneline vP..upstream/main`. Do
  not invent entries.

## Categorizing changes

PR title scope first, files touched as tie-breaker:

- `next`, `next-*` scopes or `src/gt4py/next/` → `### Next`
- `cartesian` scope or `src/gt4py/cartesian/` → `### Cartesian`
- `eve`, `core` or no scope, or `src/gt4py/{eve,storage,_core}/` →
  `### General`: CI, Python/NumPy support, top-level dependency floors,
  dev-infra, coding-agents harness.

`### Next` is split into `####` subsections, in this order:

- `#### Core` — common utilities, fields, allocators, shared core modules.
- `#### Frontend` — the DSL: field and scan operators, programs, named
  collections, dimensions and slices, type checking and inference (`ffront`,
  `type_system`).
- `#### Backend` — GTIR passes (`iterator/transforms`), gtfn and dace code
  generation and runners, the compilation pipeline (`program_processors`,
  `otf`).
- `#### Embedded` — embedded execution and the experimental JAX and PyTorch
  backends (`embedded`, `program_processors/runners/experimental`).
- `#### Other` — examples, docs-adjacent items, anything else.

Exclude a PR when it has no user-visible effect: pure refactoring, test or
docs/chore changes. File a mixed PR under its primary user-visible effect.

## Step 1 — `CHANGELOG.md`

Insert after the two-line file header, before the previous release:

```markdown
## [X.Y.Z] - YYYY-MM-DD

### General

- <one bullet per change>

### Cartesian

### Next

#### Core

#### Frontend

#### Backend

#### Embedded

#### Other
```

- Omit every empty section and subsection; keep the order above.
- Bullets read like user-facing release notes, in present-tense imperative:
  the impact or benefit, no implementation details, internal class names or
  backend mechanics, no PR or issue numbers.
- Within a subsection, keep bullets on the same component together (e.g. all
  dace changes under `Backend`).

## Step 2 — version files

```bash
./scripts/run update package-version X.Y.Z
```

It rewrites `tool.versioningit.default-version` in `pyproject.toml` and
`on_build_version` in `src/gt4py/__about__.py` to
`X.Y.Z+unknown.version.details`. Check that both match the `CHANGELOG.md`
heading.

## Step 3 — branch and PR

- Branch `releasing_vX.Y.Z`; commit and PR title `Releasing vX.Y.Z` (PR Agent
  skips PRs with this title); target `GridTools/gt4py:main`; body optional,
  e.g. `Bump version to X.Y.Z and update CHANGELOG.`
- If the branch already exists, commit on it and push; never open a second
  PR.
- Stage the changes and run `uv run pre-commit run`. Not `-a` and no test
  suites: a metadata bump needs neither.

Tagging and publishing follow `release.md` after the PR is merged.
