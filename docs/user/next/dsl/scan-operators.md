---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Scan operators

In a field operator the result at a point never depends on the result at another
point, so all the points can be computed in any order. Some computations do not
fit this model: integrating along a column, solving a tridiagonal system, or
letting precipitation fall from one level to the next. In these, the value at a
level depends on the _result_ of the previous level.

A **scan** expresses this kind of dependency along the vertical dimension. It
replaces a loop over the levels.

```{code-cell} ipython3
import numpy as np

import gt4py.next as gtx
from gt4py.next import scan

I = gtx.Dimension("I")
K = gtx.Dimension("K", kind=gtx.DimensionKind.VERTICAL)

KField = gtx.Field[gtx.Dims[K], gtx.float64]
IKField = gtx.Field[gtx.Dims[I, K], gtx.float64]
```

## A first scan

A scan has two parts. The **scan pass** is a field operator describing **one
step** of the iteration, the computation done at a single level. This one adds
the value at the current level to the sum of the levels before:

```{code-cell} ipython3
@gtx.field_operator
def add_level(state: float, value: float) -> float:
    return state + value
```

- The first parameter, the **state**, receives the result of the previous step.
  At the first step of the iteration it receives the value of `init`.
- The other parameters receive the values of the arguments **at the current
  level**. They are scalars, annotated here with `float` (the same as
  `gtx.float64`).
- The returned value is the result at the current level, and it becomes the
  state of the next step.

The `scan` builtin turns the pass into a scan operator, which is called with
fields inside a field operator. The result is a field with the value returned at
every level:

```{code-cell} ipython3
@gtx.field_operator
def cumulative_sum(values: KField, n_levels: gtx.int32) -> KField:
    return scan(add_level, range=(K, 0, n_levels), forward=True, init=0.0)(values)


values = gtx.as_field({K: 5}, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
result = gtx.zeros({K: 5})

cumulative_sum(values, 5, out=result)
print(result.asnumpy())
```

`scan` takes the pass and these keyword arguments:

| Argument  | Meaning                                                                      |
| --------- | ---------------------------------------------------------------------------- |
| `range`   | `(dim, start, stop)`: vertical dimension and half-open range to iterate over |
| `forward` | `True` to go from the first level to the last one, `False` for the opposite  |
| `init`    | Value of the state at the first step. Its type is the type of the state      |

The bounds of `range` can be arguments of the field operator, as `n_levels`
above, so the same operator works for any number of levels. The result is only
defined on this range; reading it outside of the range, for example by writing
it to a larger output domain, is an error.

With `forward=False` the iteration starts at the last level:

```{code-cell} ipython3
@gtx.field_operator
def reversed_cumulative_sum(values: KField, n_levels: gtx.int32) -> KField:
    return scan(add_level, range=(K, 0, n_levels), forward=False, init=0.0)(values)


reversed_cumulative_sum(values, 5, out=result)
print(result.asnumpy())
```

## Fields with horizontal dimensions

Fields with horizontal dimensions are processed column by column, and every
column is independent from the others. Scalar arguments are passed as they are.

```{code-cell} ipython3
@gtx.field_operator
def running_mean(values: IKField, weights: IKField, n_levels: gtx.int32) -> IKField:
    weighted_sum = scan(add_level, range=(K, 0, n_levels), forward=True, init=0.0)(
        weights * values
    )
    weight_sum = scan(add_level, range=(K, 0, n_levels), forward=True, init=0.0)(weights)
    return weighted_sum / weight_sum


values_ik = gtx.as_field({I: 2, K: 5}, np.arange(10.0).reshape(2, 5))
weights_ik = gtx.ones({I: 2, K: 5})
result_ik = gtx.zeros({I: 2, K: 5})

running_mean(values_ik, weights_ik, 5, out=result_ik)
print(result_ik.asnumpy())
```

```{tip}
Keep the scan passes small, with only the part of the computation which really
depends on the previous level, and do everything else in field operators.
```

A scan pass is a function of scalars, not of fields, so it cannot access the
neighbors of a point. If the value of a neighbor is needed, compute it in the
field operator and pass it as one more argument, for example
`scan(my_pass, ...)(values, values(I + 1))`.

## States with several values

When several quantities are carried from level to level, the state needs to be
a tuple or, better, a
[named collection](field-operators.md#named-collections) of scalars. `init` and
the returned value have the same structure:

```{code-cell} ipython3
import typing


class RunningStats(typing.NamedTuple):
    total: float
    largest: float


@gtx.field_operator
def update_stats(state: RunningStats, value: float) -> RunningStats:
    return RunningStats(
        total=state.total + value,
        largest=value if value > state.largest else state.largest,
    )


@gtx.field_operator
def below_running_maximum(values: KField, n_levels: gtx.int32) -> KField:
    stats = scan(
        update_stats,
        range=(K, 0, n_levels),
        forward=True,
        init=RunningStats(total=0.0, largest=0.0),
    )(values)
    return stats.largest - values


below_running_maximum(gtx.as_field({K: 5}, np.array([1.0, 3.0, 2.0, 5.0, 4.0])), 5, out=result)
print(result.asnumpy())
```

The result is zero at the levels where a new maximum is reached, and the
distance to the largest value seen so far at the others.

Since the arguments of the pass are scalars, regular `if` statements and
conditional expressions can be used in its body, as in
`value if value > state.largest else state.largest` above.

The whole state is stored at every level, so the result of the scan is a
`RunningStats` of two fields. The field operator calling it decides which of
them are needed.

## Rules

- The scan pass is a field operator on scalars. Its first parameter is the
  state; the type of the state, of `init` and of the returned value must be the
  same.
- All the parameters of the pass are scalars, or named collections or tuples of
  scalars, and they must be annotated.
- `init` is a constant: a literal, or a tuple or named collection of literals.
- `scan(...)` is called directly with the arguments, as in
  `scan(add_level, range=..., init=...)(values)`; it cannot be stored in a
  variable first.
- A scan needs at least one field argument, which defines the columns it runs
  on.

```{note}
When the range is known when the pass is defined, the pass can be declared with
the `@gtx.scan_operator(range=(K, 0, 5), forward=True, init=0.0)` decorator
instead of `@gtx.field_operator`, and called directly with fields:
`cumulative_sum(values)`.
```
