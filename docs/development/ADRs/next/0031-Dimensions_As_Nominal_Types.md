---
tags: []
---

# Dimensions as Nominal Types

- **Status**: valid
- **Authors**: Enrique González Paredes (@egparedes)
- **Created**: 2026-09-18
- **Updated**: 2026-12-18

A dimension is a **class**, declared by subclassing one of three bases, and never instantiated:
calling it makes an index and subscripting it a range.

```python
class Cell(gtx.Dimension): ...  # a mesh location: not a Cartesian axis


class I(gtx.CartesianDimension): ...


class KHalf(gtx.StaggeredWith["K"], kind=gtx.DimensionKind.VERTICAL, edge=True): ...


class K(gtx.StaggeredWith[KHalf], kind=gtx.DimensionKind.VERTICAL): ...


Cell  # annotated `type[gtx.Dimension]`
I  # annotated `type[gtx.CartesianDimension]`
I(0)  # an `Index[I]`
I[0:10]  # an `IndexRange[I]`
gtx.Field[gtx.Dims[I, K], gtx.float64]  # an ordinary static type
```

## Context

GT4Py Next used to declare dimensions as instances, `IDim = gtx.Dimension("I")`. Two problems
motivate a change:

- **Dimensions were not types.** Annotations such as `Field[[IDim], float64]` needed a dedicated
  mypy plugin, other type checkers could not check them, and no type variable could range over
  dimensions.
- **Names have to agree in too many places.** A neighbor connectivity is spread over four
  independently written strings: the `FieldOffset` tag, the Python variable bound to it, the
  name of its local dimension and the `offset_provider` key. Inferring these names from a
  qualified Python type would let a declaration define them once.

## Decision

### A dimension is a class with value semantics

A dimension is identified by its **id**, `dim.as_tuple()`:

- `tag`: the qualified Python name, `module:qualname`. A class of the same name in another
  module is another dimension.
- `kind`: its `DimensionKind`, horizontal by default.
- `cartesian`: whether it lies on a Cartesian axis alone (`AXIS`), as the point or edge member
  of a staggered pair (`POINT`, `EDGE`), or not at all (`None`).
- `staggered`: the class name of the other member of its staggered pair, or `None`.

Two dimensions are equal, and hash equal, exactly when their ids are. Declaring a dimension
again (a re-run notebook cell, `importlib.reload`) gives an equal class, not the same object;
there is no global registry. Dimension classes are immutable and their body is empty apart from
a docstring: the id holds everything a declaration says.

### Three declaration bases

- **`Dimension`**: no Cartesian geometry, e.g. a mesh location or a local dimension. Neighbors
  come from connectivity tables.
- **`CartesianDimension`**: a Cartesian axis, with integer shifts (`I + 1`).
- **`StaggeredWith[X]`**: a member of a staggered pair (ADR 0026), with integer shifts and
  half-integer shifts to the other member `X` (`K + 0.5`). `edge=True` declares the edge
  member; the default is the point member.

A dimension derives directly from exactly one base, never from another dimension; `kind=` sets
its kind. The members of a pair name each other, the first declared by a string. They must share
module, enclosing scope and kind, and be one point and one edge. This is checked at declaration
when the second names the first as a class, and otherwise when `.staggered` is used.

### Typing of staggered pairs

`K.staggered` is `KHalf`, typed `type[KHalf]`, and the reverse. `StaggeredWith[Any]` is either
member of any pair. An annotation cannot compute the other member from a type variable, so a
generic signature binds it as the argument of `StaggeredWith`:

```python
def flip[X: StaggeredWith[Any]](
    field: Field[Dims[StaggeredWith[X]], float],
) -> Field[Dims[X], float]: ...
```

A type checker such as mypy accepts a field on `K` or `KHalf` and rejects one on an axis
outside a pair. A function that needs both concrete dimensions takes the two classes as
arguments. That a pair is one point and one edge is checked at runtime only.

### One representation, from user code to the backends

The class is used everywhere: user code, embedded execution, type specifications, IR and
backends, with no separate value object to convert to. The textual IR spells the full id, so it
parses back to equal classes:

```text
dim K = model.dims:Kᵥᵃᵖ⇄KHalf;
dim KHalf = model.dims:KHalfᵥᵃᵉ⇄K;
```

Dimensions are pickled by id, and fingerprints include the id. Loading an id
(`common.get_dimension`) returns the declared class if its module is loaded, and otherwise
synthesizes an equal class without importing anything. Notebooks, function-local declarations
and compile workers therefore need no importable declaring module.

## Consequences

- **Identity is not equality.** Compare dimensions with `==`, not `is`.
- **Comparisons and hashes run in Python.** A dictionary lookup keyed by a dimension is about
  three times slower than one keyed by an ordinary class.
- **Moving a declaration to another module changes its tag**, and thus generated identifiers
  and fingerprints, so compiled artifacts are rebuilt.
- **Two different dimensions with the same tag cannot meet in one program**, e.g. after a
  notebook cell is re-run with another `kind`: lowering rejects the program.
- **The members of a staggered pair cannot appear together in a field type.** They lie on the
  same axis, and gtfn emits both as one C++ type on Cartesian grids, so field type specifications and dimension
  promotion reject them together. An embedded `Domain` does not check this.
- **A dimension nested in a class** must be bound to a plain name (`I = Grid.I`) before a field
  operator or program uses it; `Grid.I` is not supported there.

## Alternatives considered

- **A process-wide registry with one class per id.** Identical classes and cheap comparisons,
  at the cost of global mutable state that declaration, synthesis, reloading and both members
  of each pair must keep consistent.
- **Value objects in the toolchain, classes only as user handles.** Two forms of one concept,
  with conversions at every boundary.
- **An index as an instance of its dimension class** (like `enum.Enum` members). `I` would
  annotate both a dimension and an index, and the class would hold per-index state.
- **Equality on the unqualified `(name, kind)`.** This merges independent declarations from
  different modules.

## References

- Supersedes the name-prefix encoding of [ADR 0026](0026-Staggered_Dimensions.md); its indexing
  convention remains.
- Affects the build cache of [ADR 0023](0023-Fingerprinting.md) and the compile workers of
  [ADR 0024](0024-Compilation-Runners.md), which receive dimensions by id.
