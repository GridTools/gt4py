# GT4Py Changelog

Notable changes to this project will be documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [1.2.8] - 2026-12-22

### General

- Update DaCe to 2.0.0b3.
- Read shared build caches without locking, so that parallel processes starting from the same cache no longer wait for each other.
- Speed up `eve` tree walks and visitors, and support walking trees deeper than the Python recursion limit. `generic_visit` no longer calls `visit` for immutable leaves (e.g. strings, numbers, `None`) that have no visitor method.

### Cartesian

- Support `gtscript.lazy_function`s imported from `__externals__`.

### Next

#### Frontend

- Add a `scan` builtin to scan with a field operator directly at the call site, e.g. `scan(add, axis=KDim, forward=True, init=0.0)(a)`. `scan` is now a reserved name: existing field and scan operators called `scan` must be renamed.
- Allow Cartesian shifts by an `int32` expression known at compile time, e.g. `a(IDim + m)` with `m` a static parameter.

#### Backend

- Reduce the time to translate programs in the GTFN and DaCe backends.
- Stop background compilation processes when the main process ends without a regular shutdown, instead of leaving them running.
- Accept C++ keywords and other names that clash with the generated code (e.g. `new`, `auto`, `main`) as program, parameter and dimension names in the GTFN backend.

#### Embedded

- Handle out-of-range and skip-value entries in connectivities like the compiled backends: they read unspecified values instead of raising an error, and cells whose neighbors are all skip values stay in the result domain.

## [1.2.7] - 2026-12-10

### General

- Require gridtools-cpp>=2.4.0, nanobind>=2.0 and filelock\<3.30.
- Add a `lazy_import_module` utility to `eve` for lazily importing modules and subpackages.

### Next

#### Frontend

- Accept named collections as program arguments.
- Allow open bounds in named slices.
- Add readable infinite ranges, a printed-IR round trip and a `cartesian_shift` helper.
- Rename `NamedIndex` to `Index` and `NamedRange` to `IndexRange`.

#### Backend

- Import `gt4py.next` and compile DaCe CPU programs without creating a GPU device context.
- Keep float32 literals in the field's precision in DaCe programs.
- Fix unit-stride handling for tuple arguments in DaCe programs.
- Default to persistent memory for temporary fields in the DaCe CPU backend.
- Reduce indirect indexing for operators that share an output field.
- Infer static unit strides from the backend allocator layout.
- Include dimensions of unused field parameters in GTFN code generation.
- Avoid name clashes between program parameters and generated wrapper identifiers.

#### Embedded

- Speed up the JAX JIT call path by avoiding runtime-checkable protocol checks.

#### Other

- Ship a shallow-water model example under `examples/next`, executed.

## [1.2.6] - 2026-11-24

### General

- Publish a unified user documentation site covering both `gt4py.cartesian` and `gt4py.next`.

### Next

- Add experimental Jax and PyTorch backends to embedded execution.

## [1.2.5] - 2026-11-17

### General

- Update DaCe to 2.0.0b2.

### Cartesian

- Fix stencil extension modules being built with debug info under setuptools 84+, which inflated the build cache size.
- Reduce compiler memory and time when building stencils with many arguments on C++ backends.

### Next

See commit history.

## [1.2.4] - 2026-11-04

### General

- Update DaCe to 2.0.0b1.

### Cartesian

- Extend the `dtypes` remapping to plain scalar type hints (e.g. `Float`, `Int`) for stencil temporaries.

### Next

See commit history.

## [1.2.3] - 2026-10-05

### General

- Update DaCe to 2.0.0a10.
- Replace `gt4py.eve.extended_typing` with `gt4py.eve.xtyping`, importing typing symbols
  from `typing`, `typing_extensions`, or `collections.abc` directly.
- Speed up `eve` with cheaper `isinstance` checks for nodes and avoid deep copies
  of immutable leaf values.
- Run development scripts in a scripts-only environment, reducing startup from ~6 s to well under a second.
- Remove the Gitpod and devcontainer development setups.

### Cartesian

- Fix the performance regression in the `dace:gpu` backend for stencils with parallel vertical loops.

### Next

See commit history.

## [1.2.2] - 2026-08-31

### General

- Update DaCe to 2.0.0a7.
- Fix `eve` annotation dispatch for modern typing spellings.
- Validate `type[X]` annotations by subclass in `eve`.
- Support recursive type aliases through containers in `eve`.
- Make DaCe node connector ordering deterministic.

### Cartesian

- Remove support for `field[...]` assignment syntax.

### Next

See commit history.

## [1.2.1] - 2026-08-17

### General

- Update `dace` dependency to `2.0.0a6`.
- Support PEP 695 type aliases (`type X = ...`) in annotations, with diagnostics that point at the offending annotation.
- Fix latent bugs surfaced by the Python 3.12 floor and stop re-exporting the deprecated `typing` aliases (`Dict`, `List`, `Set`, `FrozenSet`, `Tuple`, `Type`) from `gt4py.eve`; use the builtin generics instead.

### Cartesian

- Add support for `IntEnum` values in stencil code and as stencil arguments.
- Allow data dimension sizes to be any integer type, not just plain `int`.
- Remove deprecation warnings emitted by the GTScript frontend on Python 3.12 and later.

### Next

See commit history.

## [1.2.0] - 2026-08-05

### General

- Drop support for Python 3.10 and 3.11.
- Update `dace` dependency to `2.0.0a5`.

### Cartesian

- Add `gtscript.lazy_function` decorator that delays parsing of annotated gtscript functions until first use, enabling types that are not fully defined at import time.
- Update the C++ standard to C++20 for generated code.
- Fix derived math functions in the DaCe backend to respect literal float precision, matching Fortran behavior.
- Avoid long compilation times in the DaCe backend by skipping a costly simplification pass.

### Next

See commit history.

## [1.1.12] - 2026-07-10

### Cartesian

- Improve DaCe loop scheduling for CPU and CUDA backends.
- Generate cleaner index-bound expressions in the DaCe backend.
- Use descriptive loop names in the DaCe schedule tree for easier profiling and debugging.
- Fix out-of-bounds reads for stencils using K-axis interfaces without extra vertical padding.

### Next

See commit history.

## [1.1.11] - 2026-06-18

### General

- Add minimal harness for coding agents.
- Improve the infrastructure for development scripts.

### Cartesian

- Add a DaCe GPU backend with `IJK`-loop layout.
- Change DaCe GPU backends to unit alignment, enabling Fortran-style memory mapping and reducing memory footprint.
- Change DaCe backends to nest the sequential vertical `K`-loop inside the parallel `IJ`-kernel on parallel targets.
- Fix format of `extra` flags for device compilation.

### Next

See commit history.

## [1.1.10] - 2026-05-22

### General

- Drop support for NumPy 1.x

### Cartesian

- Front-end improvements to interval parsing.
- Change field indexation to always require full indexation.
- Fix array lifetime for frozen stencil SDFGs.
- Use utf-8 encoding for generated code.
- Fix hashing used in stencil program cache.
- Enforce cartesian layout to be given precedence in allocation striding.
- Bump `pybind11` to `3.0.3` to fix issue in previous `3.x` version.
- Disable OpenMP for GPU backends.
- Fix setting of CXX compiler flags.

### Next

See commit history.

## [1.1.9] - 2026-04-01

### Cartesian

- Fix loop re-ordering in schedule tree.
- Fix scalarization of temporaries
- Redundant region syntax removed.

### Next

See commit history.

## [1.1.8] - 2026-03-25

### Cartesian

- Fix default compile flags for for various compilers.
- Generate numpy >= 2.0 compatible code in the debug backend.
- Support for data dims of size one in dace backends.

### Next

See commit history.

## [1.1.7] - 2026-03-11

### Cartesian

- Leverage unrolling of integer power calls, in dace backends, for exponents 1, 2, and 3.
- Faster SDFG construction in dace backends.
- Introduce default compiler flags.

### Next

See commit history.

## [1.1.6] - 2026-02-27

### Cartesian

- Added a `GT4PY_CARTESIAN_ENABLE_OPENMP` environment variable to disable OpenMP, which allows to support compilers (e.g. `apple-clang`) not shipping with OpenMP by default.
- Fixed issue in the `numpy` backend related to `K`-query expressions, where an internal variable was shadowing any user-provided `k_mask` variable.

### Next

See commit history.

## [1.1.5] - 2026-02-24

### Cartesian

- Switch to DaCe main development branch, which is going to be released as DaCe v2.x.
- Changes in `dace:X` backends to reduce the size of SDFGs saved to disk.
- Fix casting of arguments of power function.

### Next

See commit history.

## [1.1.4] - 2026-02-12

### Cartesian

- Fixed issue in program bindings by locking `pybind11` to `2.x`

### Next

See commit history.

## [1.1.3] - 2026-01-19

### Cartesian

- New features:
  - Support for K iterator access in `numpy` backend
  - New `dace_KJI` backend that operates on fields with Fortran memory layout
  - Automatic match for `dace:X` backends between layout and schedule, cache-optimal by default

## [1.1.2] - 2025-12-08

### General

- Added support for Python 3.14.

### Cartesian

- New feature: Runtime Interval Bounds

## [1.1.1] - 2025-11-13

### Cartesian

- Allow self-assignment with offset in K dimension in sequential vertical loops
- Bug fixes:
  - Skip implicit upcasting in (explicit) cast operations
  - Respect precision of Constants

## [1.1.0] - 2025-11-05

### Cartesian

- New experimental feature: 2D temporaries.
- Removed deprecated `cuda` backend.
- Bug fixes:
  - Absolute field-access in while-condition
  - Upcasting of expressions on the rhs

### Versioning

- Added a fallback version of the form `1.0.10+unknown.version.details`, when no version is available from git.

## [1.0.10] - 2025-10-23

### Cartesian

- New backend `dace:cpu_kfirst`.
- New experimental features:
  - absolute indexing in K.
  - expose K index.
- Fixes and performance improvements in DaCe backends.
- Improved error messages.

### Development

- Enabled DaCe backends on AMD MI300 CI.

### Next

See commit history.

## [1.0.9] - 2025-09-12

### General

- Performance optimizations in `eve.visitors` classes, by caching visitor methods at class level.

### Cartesian

- Some fixes in dace backend.

### Next

See commit history.

## [1.0.8] - 2025-09-03

### Cartesian

- feature: support for `round` and `round_away_from_zero`
- fix: support for np.bool\_ in gtscript ValueInliner

### Development

- Add AMD MI300 system to CSCS CI with testing for HIP

### Next

See commit history.

## [1.0.7] - 2025-08-12

### Cartesian

- Introduce switches for the default `int` and `float` precision.
- Introduce `erf` and `erfc` functions.
- Make CUDA compilation thread-safe.

### Development

- Add MacOS to daily CI.

### Next

See commit history.

## [1.0.6] - 2025-07-30

### Cartesian

- Introduced a debug backend, a plain python backend for debugging and rapid prototyping of features.
- Refactoring of the lowering to SDFG using DaCe ScheduleTree: the current bridge OIR -> TreeIR -> SDFG is replaced with OIR -> TreeIR -> ScheduleTree, then it relies on DaCe to expand ScheduleTree to SDFG.

### Development

- GitHub Actions CI infrastructure updated with (optional) `test-components` exclusions loaded from a dynamically generated JSON file.

### Next

See commit history.

## [1.0.5] - 2025-07-21

### General

- We dropped support for Python < 3.10.
- We moved to versioningit for versioning: each commit will now have a version following the format `{major}.{minor}.{path}[.post{#commits since release}+{rev}[.dirty]]`, see section `[tool.versioningit.format]` in `pyproject.toml`.
- The GridTools C++ library doesn't require Boost anymore, therefore there is no implicit dependency to Boost in GT4Py.

### Cartesian

- New feature: Allow writes with K-offsets in `FORWARD` and `BACKWARD` computations.
- Undeprecated `__INLINED` as no concrete plans exist to implement an alternative.
- Fixes cases with while-loops in conditionals.
- Fix @gtscript.function inlining in while-loops.
- Fixes in CuPy-ROCm storage allocation.
- Improved test coverage for horizontal regions.
- Improved some error messages and warnings.
- Various style modernizations (especially related to dropped support for Python < 3.10)

#### DaCe support in Cartesian

- Expose control flow elements to DaCe
- Fixes argument validation in intersection code of DaCeIR's `DomainInterval`.

### Development

- Switched to `uv` is the standard project management tool.

### Next

See commit history.

## [1.0.4] - 2024-09-20

### License

GT4Py is now licensed under the BSD license. SPDX-License-Identifier: BSD-3-Clause

### Cartesian

- Introduced a `GlobalTable` which is a data dimensions only Field. Access is provided via `.A` which also becomes a way to access data dimensions on regular Field.
- Added an error message if a non existing backend is selected.
- Allow setting compiler optimization level and flags on a per stencil basis
- Added `GT4PY_EXTRA_COMPILE_ARGS`, `GT4PY_EXTRA_LINK_ARGS` and `DACE_DEFAULT_BLOCK_SIZE` environment variables
- Fixes for the DaCe backend
- Various style modernizations

#### Deprecation

- The `cuda` backend is deprecated (enable by setting environment variable `GT4PY_GTC_CUDA_USE=1`), use `gt:gpu` or `dace:gpu` instead.

### Development

- Replaced flake8, black with ruff
- Added CI plan with GH200 GPUs

### Next

See commit history.

## [1.0.3] - 2024-02-07

### General

- Support for Python 3.11 and updated dependencies

### Testing

- Testing of Jupyter notebooks in CI

### Next

See commit history.

## [1.0.2] - 2024-01-24

### Cartesian

- Compatibility of `gt4py.next` Fields with `gt4py.cartesian` computations.
- Fixes for DaCe 0.15.1 compatibility.
- Added `log10` as native function.
- Make `scipy` optional: get `scipy` by installing `gt4py[full]` for best performance with `numpy` backend.

### Storage

- Refactored low-level storage allocation.

### Next

See commit history.

## [1.0.1] - 2023-02-20

First version including the experimental `gt4py.next` aka _Declarative GT4Py_. The `gt4py.next` package is excluded from semantic versioning.

### Cartesian

- Parametrized dtype: see option 4 of [the gtscript concept workshop](https://github.com/GridTools/concepts/blob/master/collaboration/gtscript-workshop/GTScript-Syntax-Discussion.md#gtscript-syntax-discussed-issues-20200829)

## [1.0.0] - 2022-12-21

### Added

- Remove the `Storage` classes and implement the new _"No Storage"_ concept.
- Support interfaces for calling stencils with arbitrary buffer objects (for details see [docs/arrays.rst](docs/gt4py/arrays.rst) and [PR #868](https://github.com/GridTools/gt4py/pull/868)).
- Updated documentation, logo and license headers.

### Changed

- Important `gt4py` package reorganization and modularization.
- Moved most of existing functionality into `gt4py.cartesian`.
- Moved `gtc` package into `gt4py.cartesian`.
- Moved `eve` package into `gt4py`.
- Refactored `gt4py.storage` to avoid dependencies on `gt4py.cartesian`.
- Tests split into sub-packages and reorganized as `unit_tests` and `integration_tests`.

## [0.1.0] - 2022-09-29

Last development version using old-style `Storage` class.
