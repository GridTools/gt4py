---
tags: []
---

# Dimensions as Nominal Types

- **Status**: accepted
- **Authors**: Enrique González Paredes (@egparedes)
- **Created**: 2026-09-18
- **Updated**: 2026-12-07

A concrete dimension becomes a **class**, and an index along it an **instance** of
that class — the shape `enum.Enum` uses, where the class is the collection and
the instances are its members:

```python
class IDim(gtx.CartesianAxisIndex): ...


class KDim(gtx.CartesianAxisIndex, kind=gtx.DimensionKind.VERTICAL): ...


class Cell(gtx.DimensionIndex): ...  # a mesh location: not a Cartesian axis


IDim  # the dimension    -- annotated `gtx.Dimension`
IDim(0)  # an index into it -- annotated `IDim`
```

so `gtx.Field[gtx.Dims[IDim], gtx.float64]` is valid for any PEP 484 checker with
no GT4Py mypy plugin.

The class statement is the DSL form of one `DimensionDefinition`, the value the toolchain
works with: each declaration defines exactly one, and the class adds nothing to it. As
with any Python symbol, the same name in another module is a different dimension. The rest
of this ADR (equality, pickling, the declaration rules) only aims to keep this
correspondence clear and true in cases where the most heavily dynamic features of the
Python language may break it at runtime (such as re-running notebook cells).

A dimension is identified by its **qualified Python name**, the `tag`
`f"{cls.__module__}:{cls.__qualname__}"` (a staggered dimension embeds its base's full
tag), together with its `kind` and whether it is a Cartesian axis. The tag is also the
string that crosses into the IR and the generated code. Below the frontend a dimension is
a `DimensionDefinition` value holding these (see *Two levels* below). Dimensions on a Cartesian
axis, with index arithmetic and a staggered partner, subclass `CartesianAxisIndex`; mesh
locations subclass `DimensionIndex` directly.

## Context

`Dimension` was a frozen dataclass whose instances are values, not types. Two
consequences drove this change.

**Dimensions were not usable as types.** `Field[[IDim], float64]` needed a
dedicated mypy plugin that substituted at most four distinct placeholders per run,
made `TypeVar`s over dimensions impossible, and served only mypy — no other checker.
See #2503.

**Names need to agree in too many places.** A neighbor connectivity is currently
spread over four independently authored strings that have to match by string equality and
are never checked against each other at declaration time: the `FieldOffset` tag, the
Python variable it is bound to, the local `Dimension`'s name, and the `offset_provider`
key. Whichever one reaches `common.get_offset` depends on the execution path and the
operation. Making a dimension a Python type with a qualified name is the prerequisite
for collapsing those names into one declaration (a follow-up ADR covers the connectivity
half).

## Decision

### Identity is the qualified name; classes compare by definition

Two dimension classes are the same dimension if and only if their definitions are equal:
the same qualified name, `kind`, Cartesian axis flag and staggered base. Usually that is
one class. It is also a class and its redefinition (a re-run notebook cell,
`importlib.reload`), and a class and the stand-in the toolchain makes from its definition
(consequence 1). One rule then holds from user code to the backends, in embedded and
compiled execution alike: a field built before a dimension class was redefined, with
exactly the same definition, works with a program declared after.

Python compares classes by identity, so this rule needs the metaclass: `==`, `!=` and `hash`
between dimension classes follow it, and so do dict and set lookups. `is`, `isinstance`,
`issubclass` and `match` keep Python's meaning: for a redefined `I`, `I_new is I_old` and
`isinstance(I_new(0), I_old)` are false. Code that asks whether two dimensions are the same
uses `==`. After a redefinition a result may carry either of
the two equal classes, also when all its inputs use the new one, since some helpers cache
their results.

A dimension is declared with a `class` statement. A plain call of the metaclass (e.g. in a
factory function) is rejected: two such classes could share a tag while being meant as
different dimensions. This guards against accidents only: a caller that sets `__qualname__`
itself passes, as the toolchain's stand-ins do.

The body of a dimension class is empty, apart from a docstring and `kind`: methods,
attributes and annotations are rejected. A dimension is what its definition holds, and a class
rebuilt from the definition has nothing else. For the same reason, anything a later keyword of the
class statement adds to a dimension has to go into the definition.

Two alternatives were considered and rejected:

- **Class identity** (`==` is `is`). The toolchain compares definitions, so compiled backends
  accept a field built on the old class after a re-run. Rejecting it in user code as well
  needs a separate check at every program call, which has to find the class behind every
  definition of the program and of its arguments. Without that check embedded execution fails
  where compiled execution works.
- **`(name, kind)` equality on the unqualified name, with an interning registry.**
  Dimensions declared independently in two modules under the same name would be
  interchangeable. It needs a name-keyed registry, and cannot give a dimension nested
  inside another declaration a unique name without further convention, which the
  connectivity work requires.

One cost of comparing by definition: `typing` caches `Field[Dims[I]]`, so after `I` is redefined
it returns the alias holding the old class. Type checkers never see this, and the two
classes are the same dimension.

### Two levels: classes in user code, `DimensionDefinition` values in the toolchain

User code, embedded execution and program calls work on classes. Type specifications, the
IR and the backends instead carry a `DimensionDefinition`: an immutable, interned value with the
class's module, qualname,
`kind`, whether it is a Cartesian axis and, for a staggered dimension, its base. The
conversion happens once per class, where classes enter the toolchain (type translation
of annotations and arguments, offset providers, scan axes).

Below the frontend, two definitions are equal if all their fields are: the same qualified
name, `kind`, Cartesian axis flag and staggered base is the same dimension. The IR is therefore
self-contained. Only the connectivities of the offset provider still hold dimension
classes, and a compile task pickles those as definitions (consequence 3).

### Consequences of the tag being a qualified name

1. **Nothing is imported from a tag.** Where the toolchain needs a class for a definition, it
   synthesizes one with that definition, which is equal to the class the definition came from. The
   roundtrip backend does so to run the generated program embedded. Fingerprints use only
   the definition, so the stand-in and the class agree.

2. **Dimensions are declared at module level.** `__init_subclass__` rejects a `<locals>`
   qualname, so that a tag names one declaration.

3. **A dimension class is pickled as its definition.** Loading gives the loaded class with that
   definition if there is one, and else a synthesized, equal one. So a dimension does not have to
   be importable where it is loaded: one declared in an **interactive `__main__`** (a
   notebook, the REPL, `python -c`) reaches a compile worker, or any other process, like
   every other. It needs no registry. Picklers that rebuild a class by value, like
   `cloudpickle`, bypass this and cannot rebuild a dimension: one that travels through
   them (Dask, Ray, joblib) has to be declared in an importable module.

4. **Cache fingerprints depend on module paths.** A dimension is fingerprinted by
   qualified name, `kind` and Cartesian axis flag (a staggered one through its base), so
   moving a declaration to another module invalidates compiled artifacts. Re-running a
   notebook cell that declares the same dimension reuses them, unless one of these changed.

5. **Generated identifiers need injective mangling.** A tag is not a valid C++,
   DaCe or `eve` identifier, so backends escape it, without mapping two tags to
   one identifier.

6. **Staggered dimensions become a real parametrized type.** ADR 0026's
   `_Staggered` *name prefix* cannot survive dimensions being types: `Dimension(f"_Staggered{name}")`
   names no importable type, and the prefix cannot recover the base dimension's
   module. `Staggered[D]` replaces it and supersedes that part of ADR 0026.

   `Staggered[KDim]` is a **real class**, built once when `KDim` is declared and kept on
   it (a PEP 695 generic would give a `typing` alias, not a class). It is a *different*
   dimension, so it does not subclass `KDim` and only inherits its `kind`. It keeps its
   base, and its tag is `<owner tag>[<base tag>]`, so its definition is rebuilt from the tag
   without importing anything.

### Cartesian axes are a level of the hierarchy

A **Cartesian axis** is an oriented integer line, i.e. a two-way infinite path graph: a
0-cell at each integer and a 1-cell between consecutive ones. Integer shifts (`D + n`)
preserve these two *cell classes* and half-integer shifts swap them (ADR 0026); a
`CartesianAxisIndex` names one class and `Staggered[...]` the other. A `Domain` selects a
range of it; periodic grids are not modelled. Mesh locations have no such translation:
their neighbours come from connectivity tables. Loosely, a declared dimension is itself
called "a Cartesian axis". Two levels below the root encode this:

```
DimensionIndex                            # the root; every `type[DimensionIndex]` keeps its meaning
├── AnyCartesianAxisIndex                 # either cell class of a Cartesian axis
│   ├── CartesianAxisIndex                # a declared cell class: what users subclass
│   └── Staggered[D: CartesianAxisIndex]  # its derived partner
└── (direct subclasses)                   # mesh locations, and index spaces without geometry
```

Both levels sit *below* `DimensionIndex`, so `Staggered[K]` stays a `DimensionIndex`
and no annotation or `issubclass` guard in the tree widens. The bound is on the
*declared* level, and `Staggered[K]` is only an `AnyCartesianAxisIndex`, so:

| Rejected                                        | Statically (mypy, pyright) | At runtime                                    |
| ----------------------------------------------- | -------------------------- | --------------------------------------------- |
| `Staggered[Staggered[K]]`                       | `[type-var]`               | `TypeError`                                   |
| `Staggered[Cell]`, staggering a local dimension | `[type-var]`               | `TypeError`                                   |
| `Cell + 1`, `Cell - 1`                          | `[operator]`               | `TypeError`; a `DSLError` in a field operator |

**Open question:** The hierarchy says what a dimension is, not how dimensions relate to
each other: the Cartesian axes `I` and `J` are
orthogonal factors of a product grid, each its own horizontal direction, while the
mesh locations `Cell`, `Edge` and `Vertex` of a typical model are different entity
sets on *one* shared horizontal space. Expressing that relation belongs with a future
entity level (e.g. a `LocationIndex`) and is left to a later ADR.

### `Dimension` is annotation-only

`common.Dimension` becomes an alias for `type[DimensionIndex]`.

### Naming

A dimension's name is `.tag` (typed `common.Tag`) and `.value` keeps its meaning as the
index position, on the *instance*.

### Display uses the unqualified name

The `tag` is qualified, but it is *identity and IR spelling*, not a display name.
User-facing diagnostics use `cls.__qualname__` by default, so a field reads like
`Field[[IDim], float64]`.

### `==` between dimensions

`I == J` is `True` for classes with equal definitions (see Decision). With an integer, `I == 5`
builds a `Domain` instead, for `concat_where`. A class and a `DimensionDefinition` are never
equal: comparing them is a missed conversion and raises `TypeError`, and a class hashes
differently from its definition.

## Alternatives considered

- **Class identity**, and **`(name, kind)` equality with an interning registry.** See
  Decision.

## References

- Resolves, without a plugin, the static-typing gap reported in #2503 (closed).
- Supersedes the `_Staggered` name-prefix mechanism of
  [ADR 0026](0026-Staggered_Dimensions.md); the indexing convention there is
  unchanged.
- Consequence for the build cache of [ADR 0023](0023-Fingerprinting.md).
