---
tags: []
---

# Static Scalar Types Without a Mypy Plugin

- **Status**: accepted
- **Authors**: Enrique González Paredes (@egparedes)
- **Created**: 2026-12-09
- **Updated**: 2026-12-09

GT4Py Next ships no mypy plugin. Its types work with any PEP 484 checker, and the scalar
precisions stay statically distinct: `float32` is not `float64`, and `int32` is not
`int64`. Two annotation-only rules keep correct DSL code checking, with the exceptions
listed under *Consequences*:

- type checkers see `gtx.float64` as `float`;
- the operators of `Field` also accept `int`.

## Context

The plugin `gt4py.next.type_system.mypy_plugin` rewrote scalar types in **every**
annotation of a mypy run, in GT4Py code or not: `float`, `np.float32` and `np.float64`
all became `float`, and `int`, `np.int32`, `np.int64`, `np.integer` and
`np.signedinteger` all became `int`. It did so to accept expressions like
`float64_field * 0.5`. This had three costs:

- It hid real DSL errors. `float32_field * 0.5` passed the type check, while the DSL
  rejects it.
- It broke NumPy annotations. `np.dtype[np.float64]` became `np.dtype[float]`, which is
  a `type-var` error.
- It served only mypy. Users of pyright and other checkers never had it.

Since dimensions are classes (see
[ADR 0030](0030-Dimensions_As_Nominal_Types.md)), this blurring of precisions was all
the plugin did.

## Decision

### `float64` is `float` for type checkers

In the DSL `float` and `float64` are the same type, so identifying them statically loses
no precision information. `gt4py._core.types` defines `float64` as `float` under
`typing.TYPE_CHECKING` and as `np.float64` otherwise, and `gtx.float64` re-exports it.
The runtime is unchanged: `gtx.float64 is np.float64`. `float32`, `int32`, `int64` and
the other sized types stay the NumPy types.

In annotations, spell the type `gtx.float64` or `float`, not `np.float64`.

Integers have no such alias, so annotate fields with the sized names, `gtx.int32` or
`gtx.int64`. `int` and `gtx.int64` are different static types, although the DSL treats
the `int` annotation as `int64`.

### `Field` operators also accept `int`

The binary operators of `Field` and `MutableField.__setitem__` take
`Field | ScalarT | int`. An int literal is `int32` in the DSL when it fits, so
`int32_field + 1` is valid, although `int` is not statically `np.int32`. The static
rules follow the DSL:

| Expression in a field operator                       | DSL   | Static check |
| ---------------------------------------------------- | ----- | ------------ |
| `float64_field * 0.5`, annotated `Field[..., float]` | valid | accepted     |
| `float32_field * 0.5`                                | error | rejected     |
| `int32_field + 1`                                    | valid | accepted     |
| `int64_field + 1`                                    | error | accepted     |
| `float64_field * 1`                                  | error | accepted     |

The last two rows are accepted false negatives. `int64_field + 1` stems from the DSL's
own mismatch between integer literals and integer annotations: a literal is `int32`,
while the `int` annotation means `int64`. `float64_field * 1` would be accepted even
without the `int` operands, by the promotion of `int` to `float` that type checkers
apply.

### The plugin module is deleted

There is no compatibility stub. mypy fails on a configured plugin module that does not
exist, so an outdated configuration cannot go unnoticed.

## Alternatives considered

- **Keep the plugin.** It keeps the three costs above.
- **Alias all of `float32`, `float64`, `int32` and `int64` to the builtins.** Any checker
  would accept the same code as with the plugin, and precisions would be lost.
- **Alias `int32` or `int64` to `int`.** Either choice contradicts the DSL in one
  direction, since an int literal is `int32` and the `int` annotation is `int64`.
- **Overload the operators per dtype, without the `float64` alias.** It would still
  reject `x: gtx.float64 = 1.0`.

## Consequences

- **False negatives.** Besides the two rows of the table, `float32_field * 1` is
  accepted, and since every operator accepts `int`, so are operations of an int with a
  `bool` or float field.
- **The static rules follow the DSL, not eager embedded execution.** Outside a field
  operator `float32_field * 0.5` works at runtime, because NumPy keeps `float32`, but it
  is a static error, as is assigning `0.0` into a `float32` field. Write
  `gtx.float32(0.5)`.
- **A sized NumPy scalar on the left of an ordering comparison with a field is a false
  positive.** In `s < f` with `s: gtx.float32`, NumPy's stubs accept the field and type
  the result as a NumPy boolean instead of a `Field`, so the DSL-valid
  `where(s < f, f, s)` is rejected. This holds for `<`, `<=`, `>`, `>=` and the NumPy
  integer and float types, `np.float64` included, but not for values typed `float` or
  `int`, which includes `gtx.float64`. `==` and `!=` are typed `Any`, so they pass
  unchecked, and `+`, `-`, `*`, `/` and `//` give a `Field`. GT4Py cannot change NumPy's
  stubs: put the field on the left (`f > s`).
- **`np.float64` and `gtx.float64` are different static types.** `ScalarT` is invariant,
  so `Field[..., np.float64]` and `Field[..., gtx.float64]` are not interchangeable.
  Making `ScalarT` covariant is not possible, since it appears in parameter positions.
- **A value annotated `gtx.float64` is statically a `float`.** NumPy-only attributes
  such as `x.dtype` or `x.item()` need a `typing.cast`.
- **NumPy interoperability is less precise.** `np.dtype(gtx.float64)` is typed
  `dtype[float64 | Any]`, and `np.zeros(..., dtype=gtx.float64)` gives an array with
  `dtype[Any]`. `isinstance(x, gtx.float64)` narrows like `isinstance(x, float)`, which
  is unsound in the `else` branch: a Python `float` is not an `np.float64` at runtime.
- **GT4Py Cartesian keeps its own spelling.** `gtscript.float64` stays `np.float64` for
  type checkers, while modules importing `float64` from `gt4py._core.types`, such as
  `gt4py.cartesian.gtc.ufuncs`, see the alias.
- **Only mypy is guarded by CI.** That pyright agrees with the typing tests is checked
  by hand.
- **A stricter follow-up is possible.** Operands and results of the operators are bare
  `Field`s, so adding a `float32` field to a `float64` field is not a static error.
  Typing them as `Field[Any, ScalarT]` would catch it.

## Migrating downstream code

Remove `gt4py.next.type_system.mypy_plugin` from the `plugins` entry of the mypy
configuration.

Python float literals keep working wherever `gtx.float64` is expected. What the plugin
used to hide needs a one-time fix:

- An int literal where a sized NumPy integer is annotated (`dict[str, gtx.int32]`,
  `n: gtx.int32 = 0`): annotate as `int | gtx.int32`.
- A sized NumPy scalar on the left of an ordering comparison with a field or a dimension
  (`s32 < f32`, `n32 + 1 <= KDim`): NumPy's stubs claim the comparison and type it as a
  NumPy boolean instead of a `Field` or a `Domain`. Put the field or the dimension on
  the left: `f32 > s32`, `KDim >= n32 + 1`.
- Fields annotated `Field[..., int]`: annotate them `Field[..., gtx.int64]`. The DSL
  means the same, but an `int` field is not accepted where a `gtx.int64` field is
  expected, and it rejects a `gtx.int64` scalar operand.
- NumPy scalars passed where `int` or `float` is annotated: widen the annotation or use
  `typing.cast`. Avoid `float(...)` and `int(...)` wrappers where single precision has
  to be preserved.
- `TypeVar`s constrained to `float` and sized floats may need to become bound
  `TypeVar`s.
- An index from a NumPy integer: write `IDim.at(n)` or `IDim(int(n))`, not `IDim(n)`.
- Eager (non-DSL) code combining a `float32` field with a float literal: write
  `gtx.float32(0.5)`.
- Annotations that meet GT4Py types: spell them `gtx.float64` or `float`, not
  `np.float64`. A `gtx.float64` value is rejected by an `np.float64` parameter.

To estimate the effort, these static rules were tried on the `main` branch of icon4py,
as equivalent patches to GT4Py 1.2.5 rather than this implementation: 259 errors with
the blurring simply removed, 55 with these rules, and none after changes at 33 places in
20 files.

## References

- [ADR 0030](0030-Dimensions_As_Nominal_Types.md): dimensions as types, which removed
  the other half of the plugin.
- The typing tests in `typing_tests/test_next.yaml` state the accepted and rejected
  cases.
