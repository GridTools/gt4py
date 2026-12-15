---
tags: []
---

# Dimensions as Nominal Types

- **Status**: valid
- **Authors**: Enrique González Paredes (@egparedes)
- **Created**: 2026-09-18
- **Updated**: 2026-12-14

A concrete dimension becomes a **class**, which is never instantiated. Calling it makes an
index on it, and subscripting it a range on it:

```python
class I(gtx.CartesianDimension): ...


class K(gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL): ...


class Cell(gtx.Dimension): ...  # a mesh location: not a Cartesian axis


I  # the dimension         -- annotated `type[gtx.Dimension]`, i.e. `type[gtx.Dimension]`
I(0)  # an index on it        -- an `Index[I]`
I[0:10]  # a range on it         -- an `IndexRange[I]`
```

so `gtx.Field[gtx.Dims[I], gtx.float64]` is valid for any PEP 484 checker, with no GT4Py
mypy plugin for dimensions.

A dimension is identified by its **id**, the `common.DimensionId(tag, kind, is_cartesian_axis)`:

- `tag` is its qualified Python name, `f"{cls.__module__}:{cls.__qualname__}"`. The same class
  name in another module is another dimension, as for any Python symbol.
- `kind` is its `DimensionKind`.
- `is_cartesian_axis` tells whether it lies on a Cartesian axis (see *Cartesian axes* below).

The base of a staggered dimension is part of its tag, not a fourth component. Each
declaration has exactly one id, and each id has at most one class.

## Context

`Dimension` was a frozen dataclass whose instances are values, not types. Two consequences
drove this change.

**Dimensions were not usable as types.** `Field[[IDim], float64]` needed a dedicated mypy
plugin that substituted four distinct placeholders for dimensions and shared one for the rest,
made `TypeVar`s over dimensions impossible, and served no other checker (see #2503).

**Names need to agree in too many places.** A neighbor connectivity is spread over four
independently authored strings that must match: the `FieldOffset` tag, the Python variable it
is bound to, the local `Dimension`'s name, and the `offset_provider` key. Nothing checks them
against each other at declaration time. A dimension that is a Python type with a qualified name
makes it possible to declare these names once.

## Decision

### One class per id

Two dimensions are the same exactly when their ids are equal. The dimension metaclass keeps a
registry of the classes by id, and declaring a dimension whose id is registered returns the
registered class instead of a new one. So a re-run notebook cell or an `importlib.reload` *is*
the class it redefines, and so is a class the toolchain makes from an id (see *One level*),
whether made before or after the declaration. A field built before a redeclaration works with a
program declared after it, in embedded and compiled execution alike.

Dimension classes therefore compare by identity, like all Python classes: `==`, `is`, `hash`,
`isinstance`, `issubclass`, `match`, dict and set lookups and the `typing` caches
(`Field[Dims[I]]` after a re-run) agree. Comparing by id value instead remains possible
later, since the id fully determines the dimension. A declaration with the same tag but another id, e.g.
another `kind`, makes a different class; both stay registered, and lowering a program that uses
both fails, since they share a tag.

The costs: a dimension class lives as long as the process, and renaming one raises, since its id
is taken at declaration. The registry has no lock: a class is only added with
`dict.setdefault`, which in CPython is a single step, and nothing is built from a class before
it is registered.

### Declaration rules

- A dimension is declared with a `class` statement. A plain call of the metaclass (e.g. in a
  factory function) is rejected: a type checker does not accept its result as a type, and two
  such classes could share a tag while being meant as different dimensions. The check looks for
  the `__qualname__` that a `class` statement provides, so it only guards against accidents. A
  `<locals>` qualname is rejected too, so that a tag names one declaration; a class nested in
  another class body is accepted, and its qualname (`Outer.Inner`) is part of the tag.
- The body is empty, apart from a docstring and `kind`. A dimension is what its id holds, and a
  class rebuilt from the id has nothing else; a new keyword of the `class` statement would
  have to become part of the id.
- A dimension subclasses exactly one of `Dimension` and `CartesianDimension`, which are not
  dimensions themselves, and its `kind` cannot be changed after the declaration.
- GT4Py itself creates two further kinds of dimension class: the staggered partner
  `Staggered[K]`, and the class synthesized from an id where the process has none.
  `class IEdge(Staggered[I])` is rejected.

### One level: classes from user code to the backends

A dimension is represented by its class everywhere: user code, embedded execution, type
specifications, the IR and the backends. They read its id from the class (`tag`, `kind`,
`common.is_cartesian_axis`, `common.as_non_staggered`). A field of a type specification or an IR node that holds a
dimension rejects anything else, including `Dimension` and the other classes dimensions are
declared from, which a `type[Dimension]` annotation accepts. The tag is only the spelling of a
dimension in printed IR and generated code.

Carrying a value of the id instead, and converting at the boundary, was rejected: every helper
shared by embedded execution and type inference would have to accept both, and a class never
equals its id, so a missed conversion makes a lookup fail.

Nothing is imported from a tag. Where the toolchain needs a class for an id spelled out as text,
e.g. in the printed IR, `common.DimensionId.to_dimension` returns the registered class, or
synthesizes and registers one if the process has none; a later declaration returns that class.
The roundtrip backend does so to run the generated program embedded. A dimension class is
pickled the same way, by its id, so one declared in an interactive `__main__` (a notebook, the
REPL, `python -c`) reaches a compile worker without being importable there. Fingerprints use
only the id, whichever of the declaration or the synthesis made the class.

### Cartesian axes are a level of the hierarchy

A Cartesian axis has positions at the integers and at the half-integers between them
(ADR 0026). Shifting by an integer (`D + n`) stays on the same class, and shifting by a
half-integer moves to the other class: `CartesianDimension` is the class of one, and
`Staggered[...]` of the other. Mesh locations have no such shifts; their neighbors come from
connectivity tables.

Two metaclasses implement this: `DimensionMeta` gives every dimension its indexing,
comparisons, `tag` and display, and its subclass `CartesianDimensionMeta` adds `+`, `-`,
`.staggered` and `Staggered[I]` to `AnyCartesianDimension` and the classes below it.

```
Dimension                                 # the root; every `type[Dimension]` keeps its meaning
├── AnyCartesianDimension                 # either cell class of a Cartesian axis
│   ├── CartesianDimension                # a declared cell class: what users subclass
│   └── Staggered[D: CartesianDimension]  # its derived partner
└── (direct subclasses)                   # mesh locations, and index spaces without geometry
```

Both levels sit below `Dimension`, so that `Staggered[K]` stays a `Dimension` and no
`type[Dimension]` annotation or `issubclass(..., Dimension)` guard widens. The bound is on the
*declared* level, and `Staggered[K]` is only an `AnyCartesianDimension`, so these are rejected:

| Rejected                                           | Statically (mypy)                       | At runtime                                    |
| -------------------------------------------------- | --------------------------------------- | --------------------------------------------- |
| `Staggered[Staggered[K]]`, `K.staggered.staggered` | `[type-var]`; `[misc]` for `.staggered` | `TypeError`                                   |
| `Staggered[Cell]`; `Cell.staggered`                | `[type-var]`; `[attr-defined]`          | `TypeError`                                   |
| `Cell + 1`, `Cell - 1`                             | `[operator]`                            | `TypeError`; a `DSLError` in a field operator |

`Staggered[K]` is the same class as `K.staggered`: a real class, made and registered on first
use and kept on `K`, so the partner of a redeclared axis is its existing partner.
`Staggered[D: CartesianDimension]` is an ordinary generic class, so type checkers check the
bound; at runtime `CartesianDimensionMeta.__getitem__` returns the partner class instead of a
`typing` alias. The partner is a *different* dimension: it does not subclass `K`, only inherits
its `kind`, and keeps `K` as its `base`. Its tag is
`gt4py.next.common.dimensions:Staggered[<base tag>]`, so its id can be rebuilt without importing
anything. This replaces the `_Staggered` name prefix of ADR 0026, which cannot name an
importable type or recover the module of the base dimension.

### Indices and ranges are values on a dimension

`Index` and `IndexRange` are generic tuples `(dim, value)`, immutable, compared and hashed by
value, and pickled with the dimension's id. `IndexSelection[D]` is the alias of
`Index[D] | IndexRange[D]`.

- `I(3)` is the point `Index[I]` with `value` 3.
- `I[3]` is the `IndexRange[I]` `[3, 4)` and `I[3:5]` is `[3, 5)`, in absolute coordinates
  and with Python's own range syntax. A
  missing bound is open (`I[3:]`, `I[:5]`, `I[:]`): indexing a field extends it to the field's
  own bound. A step, a bound that is not an integer, and `bool` are rejected.
- `I.staggered(3)` and `I.staggered[3:5]` are the same on the partner; `Staggered[I](3)` also
  works and yields the index `Staggered[I]=3`.

Indexing a field with a point removes its dimension from the result, and indexing it with a
range keeps it.

With an integer, `==` on a dimension builds a `Domain` for `concat_where` (`I == 5` is the range
of `I[5]`), and `I != 5` would be two disjoint domains and raises `NotImplementedError`.

### Display

The tag is identity and IR spelling, not a display name. User-facing diagnostics use
`cls.__qualname__`: `str(I)` is `I[horizontal]`, an index prints as `I=3` and a domain as
`Domain(I=(0:4))`, while `repr(I)` has the full tag and the kind.

## Consequences

- **Cache fingerprints depend on module paths.** A dimension is fingerprinted by its id, so
  moving a declaration to another module invalidates compiled artifacts. Re-running a cell that
  declares the same dimension reuses them, unless the id changed.
- **Generated identifiers need injective mangling.** A tag is not a valid C++, DaCe or Python
  identifier, so the backends and the bindings escape it
  (`gt4py.next.otf.codegen_utils.codegen_name`) without mapping two tags to one identifier.

## Alternatives considered

- **Class identity without a registry.** A re-run makes a new, different dimension. Compiled
  code only sees ids, so compiled backends accept a field built on the old class, while
  embedded execution would reject it, unless every program call checked the class behind every
  id of the program and its arguments. The registry removes the mismatch: the re-run returns
  the old class.
- **Distinct classes that compare by id** (`==` and `hash` on the metaclass follow the id).
  `is`, `isinstance` and `match` still tell a class from its redefinition, so code has to
  compare with `==`; `typing` caches return aliases holding the old class after a re-run; and a
  result may carry either of two equal classes, since some helpers cache their results.
- **Equality on the unqualified `(name, kind)`, with an interning registry.** Two dimensions
  declared independently in different modules under the same name would be one dimension.
- **An index as an instance of its dimension class** (`I(3)` an `I`, as members of an
  `enum.Enum`). The dimension class then holds per-index state and instance methods, and `I`
  annotates both a dimension (`type[I]`) and an index on it. A separate `Index[I]` keeps the
  class free of per-index state.

## References

- Resolves, without a plugin, the static-typing gap reported in #2503 (closed).
- Supersedes the `_Staggered` name-prefix encoding of
  [ADR 0026](0026-Staggered_Dimensions.md); its indexing convention is unchanged.
- Affects the build cache of [ADR 0023](0023-Fingerprinting.md) and the compile workers of
  [ADR 0024](0024-Compilation-Runners.md), which receive dimensions by id.
