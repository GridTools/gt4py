---
tags: []
---

# Dimensions as Nominal Types

- **Status**: accepted
- **Authors**: Enrique González Paredes (@egparedes)
- **Created**: 2026-09-18
- **Updated**: 2026-12-14

A concrete dimension becomes a **class**, which is never instantiated. Calling it makes
an index on it, and subscripting it a range on it:

```python
class IDim(gtx.CartesianDimension): ...


class KDim(gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL): ...


class Cell(gtx.Dimension): ...  # a mesh location: not a Cartesian axis


IDim  # the dimension         -- annotated `type[gtx.Dimension]`
IDim(0)  # an index on it        -- an `Index[IDim]`
IDim[0:10]  # a range on it         -- an `IndexRange[IDim]`
```

so `gtx.Field[gtx.Dims[IDim], gtx.float64]` is valid for any PEP 484 checker, with
no GT4Py mypy plugin for dimensions.

The class statement is the DSL form of one dimension *definition*: its qualified name, `kind`,
whether it is a Cartesian axis and, for a staggered dimension, its base. Each declaration
defines exactly one, each definition has at most one class, and the class adds nothing to it. As
with any Python symbol, the same name in another module is a different dimension.

A dimension is therefore declared in the one way static type checkers understand, a `class`
statement. Python can create classes in many other ways (calling the metaclass, re-running a
notebook cell, unpickling), and each of them has to be detected and either rejected or
mapped to the same class. Much of this ADR (class identity, pickling, the declaration rules)
documents how those cases are handled.

A dimension is identified by its **qualified Python name**, the `tag`
`f"{cls.__module__}:{cls.__qualname__}"` (a staggered dimension embeds its base's full
tag), together with its `kind` and whether it is a Cartesian axis. The tag is also the
string that crosses into the IR and the generated code. Below the frontend a dimension is
still its class (see *One level* below). Declared dimensions on a
Cartesian axis, with index arithmetic and a staggered partner, subclass `CartesianDimension`; mesh
locations subclass `Dimension` directly. `AnyCartesianDimension` is the common base of a
`CartesianDimension` and its staggered partner.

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

### Identity is the qualified name; one class per definition

Two dimensions are the same dimension if and only if their definitions are equal: the same
qualified name, `kind`, Cartesian axis flag and staggered base. A definition has at most one
equivalent Python class: the metaclass keeps a registry of the dimension classes by
definition, and a declaration whose definition is already registered returns the registered
class instead of a new one. So a redefinition with the same definition (a re-run notebook cell,
`importlib.reload`) *is* the class it redefines, and so is the class the toolchain makes from
a definition (consequence 1), whether it is made before or after the declaration. One rule
then holds from user code to the backends, in embedded and compiled execution alike: a field
built before a dimension was redefined, with exactly the same definition, works with a
program declared after.

Dimension classes therefore compare by identity, like all Python classes: `==`, `is`,
`hash`, `isinstance`, `issubclass` and `match` agree, and so do dict and set lookups and the
`typing` caches (`Field[Dims[I]]` after a re-run). A declaration with the same qualified name
and another definition, e.g. another `kind`, makes a different class; both stay registered,
and lowering a program that uses both fails, since they share a tag. The staggered partner of
an axis is made on the first `Staggered[K]` and registered like any dimension, so the partner
of a redeclared axis is its existing partner.

A dimension is declared with a `class` statement. A plain call of the metaclass (e.g. in a
factory function) is rejected: a static type checker does not accept its result as a type,
and two such classes could share a tag while being meant as different dimensions. The check
looks for the `__qualname__` that a `class` statement provides, so it guards against
accidents only. The other dimension classes are made by GT4Py itself: the staggered partner
`Staggered[K]`, and the class the toolchain synthesizes from a definition where the process
has none (consequence 1).

The body of a dimension class is empty, apart from a docstring and `kind`: methods,
attributes and annotations are rejected. A dimension is what its definition holds, and a class
rebuilt from the definition has nothing else. For the same reason, anything a later keyword of the
class statement adds to a dimension has to go into the definition, a dimension subclasses
exactly one of `Dimension` and `CartesianDimension` (which are not dimensions
themselves), and its `kind` cannot be changed after the declaration.

Three alternatives were considered and rejected:

- **Class identity without a registry.** A re-run makes a new class, which would be a new,
  different dimension. Compiled code only sees definitions, so compiled backends accept a
  field built on the old class after a re-run. Rejecting it in user code as well needs a
  separate check at every program call, which has to find the class behind every definition
  of the program and of its arguments. Without that check embedded execution fails where
  compiled execution works. The registry keeps class identity and removes this mismatch: the
  re-run returns the old class.
- **Distinct classes that compare by definition** (`==` and `hash` on the metaclass follow the
  definition). Python's other comparisons do not: `is`, `isinstance` and `match` tell a class
  from its redefinition, so code has to compare dimensions with `==`; `typing` caches return
  aliases holding the old class after a re-run; and a result may carry either of two equal
  classes, since some helpers cache their results.
- **`(name, kind)` equality on the unqualified name, with an interning registry.**
  Dimensions declared independently in two modules under the same name would be
  interchangeable, and a dimension nested inside another declaration cannot get a unique
  name without further convention, which the connectivity work requires. The registry of
  the decision is keyed by the full definition, which holds the qualified name.

The costs of the registry: a dimension class lives as long as the process, and the registry
is shared by all threads. It has no lock: a class is only added with `dict.setdefault`, which
in CPython inserts it or returns the registered one in a single step, and nothing is built from
a class before it is registered. The definition is taken when a dimension is declared, so the
class cannot be renamed afterwards (assigning `__qualname__` raises).

### One level: classes from user code to the backends

User code, embedded execution and program calls work on classes, and so do type
specifications, the IR and the backends: they carry the class itself and read its definition
from it (`tag`, `kind`, `common.is_cartesian_axis`, `common.as_non_staggered`). A field of a
type specification or an IR node that holds a dimension rejects anything else, including the
classes dimensions are declared from, which a `type[Dimension]` annotation accepts.

Below the frontend, two dimensions are therefore equal if they are the same class, which holds
exactly for equal definitions. The IR is still self-contained: nothing below the frontend
imports the module that declared a dimension, and a compile task pickles the classes by
their definition (consequence 3).

### Consequences of the tag being a qualified name

1. **Nothing is imported from a tag.** Where the toolchain needs a class for a definition
   spelled out as text, e.g. in the printed IR, `common.DimensionId.to_dimension` takes the
   registered class with that definition, and synthesizes one if the process has none; a later
   declaration of the dimension returns that synthesized class. The roundtrip backend does so
   to run the generated program embedded. Fingerprints use only the
   definition, so they do not depend on which of the two made the class.

2. **Dimensions are not declared inside functions.** `__init_subclass__` rejects a
   `<locals>` qualname, so that a tag names one declaration. A class nested in another
   class body is accepted: its qualname, e.g. `Outer.Inner`, is part of the tag.

3. **A dimension class is pickled by its definition.** Loading gives the class with that
   definition in the loading process, as in consequence 1: the registered one, or else a
   synthesized one. So a dimension does not have to be importable where it is loaded: one
   declared in an **interactive `__main__`** (a notebook, the REPL, `python -c`) reaches a
   compile worker, or any other process, like every other. Nothing is looked up by name.

4. **Cache fingerprints depend on module paths.** A dimension is fingerprinted by
   qualified name, `kind` and Cartesian axis flag (a staggered one through its base), so
   moving a declaration to another module invalidates compiled artifacts. Re-running a
   notebook cell that declares the same dimension reuses them, unless one of these changed.

5. **Generated identifiers need injective mangling.** A tag is not a valid C++,
   DaCe or Python identifier, so the backends and the bindings escape it
   (`gt4py.next.otf.codegen_utils.codegen_name`), without mapping two tags to one identifier.

6. **Staggered dimensions become a real parametrized type.** ADR 0026's
   `_Staggered` *name prefix* cannot survive dimensions being types: `Dimension(f"_Staggered{name}")`
   names no importable type, and the prefix cannot recover the base dimension's
   module. `Staggered[D]` replaces it and supersedes that part of ADR 0026.

   `Staggered[KDim]`, the same class as `KDim.staggered`, is a **real class**, built and
   registered on first use and kept on `KDim`. `Staggered` is a plain generic class, seen alike
   by type checkers and at runtime, whose bound is checked statically; at runtime the
   subscription of the one dimension metaclass takes precedence over the `typing` one, so it
   gives the class, not a `typing` alias. It is a *different* dimension, so it does not
   subclass `KDim` and only inherits its `kind`. It keeps its base, and its tag is
   `<owner tag>[<base tag>]`, so its definition is rebuilt from the tag and the kind without
   importing anything. Partners cannot be declared by users (`class IEdge(Staggered[I])` is
   rejected).

### Cartesian axes are a level of the hierarchy

A **Cartesian axis** is an oriented integer line, i.e. a two-way infinite path graph: a
0-cell at each integer and a 1-cell between consecutive ones. Integer shifts (`D + n`)
preserve these two *cell classes* and half-integer shifts swap them (ADR 0026); a
`CartesianDimension` names one class and `Staggered[...]` the other. A `Domain` selects a
range of it; periodic grids are not modelled. Mesh locations have no such translation:
their neighbours come from connectivity tables. Loosely, a declared dimension is itself
called "a Cartesian axis". Two levels below the root encode this:

```
Dimension                                 # the root; every `type[Dimension]` keeps its meaning
├── AnyCartesianDimension                 # either cell class of a Cartesian axis
│   ├── CartesianDimension                # a declared cell class: what users subclass
│   └── Staggered[D: CartesianDimension]  # its derived partner
└── (direct subclasses)                   # mesh locations, and index spaces without geometry
```

Both levels sit *below* `Dimension`, so `Staggered[K]` stays a `Dimension`
and no annotation or `issubclass` guard in the tree widens. The bound is on the
*declared* level, and `Staggered[K]` is only an `AnyCartesianDimension`, so:

| Rejected                                                          | Statically (mypy, pyright)              | At runtime                                    |
| ----------------------------------------------------------------- | --------------------------------------- | --------------------------------------------- |
| `Staggered[Staggered[K]]`, `K.staggered.staggered`                | `[type-var]`; `[misc]` for `.staggered` | `TypeError`                                   |
| `Staggered[Cell]`, `Cell.staggered`, staggering a local dimension | `[type-var]`; `[misc]` for `.staggered` | `TypeError`                                   |
| `Cell + 1`, `Cell - 1`                                            | `[operator]`                            | `TypeError`; a `DSLError` in a field operator |

**Open question:** The hierarchy says what a dimension is, not how dimensions relate to
each other: the Cartesian axes `I` and `J` are
orthogonal factors of a product grid, each its own horizontal direction, while the
mesh locations `Cell`, `Edge` and `Vertex` of a typical model are different entity
sets on *one* shared horizontal space. Expressing that relation belongs with a future
entity level (e.g. a `LocationIndex`) and is left to a later ADR.

### Indices and ranges are values on a dimension

`Dimension` is the base class of the dimensions, and a dimension is annotated
`type[Dimension]`. A dimension class is never instantiated: calling it gives an `Index` and
subscripting it an `IndexRange`, two generic tuples `(dim, value)`, immutable, compared and
hashed by value, and pickled with the dimension's definition:

- `I(3)` is the point `Index[I]` with `value` 3.
- `I[3]` is the `IndexRange[I]` `[3, 4)` and `I[3:5]` is `[3, 5)`, in absolute coordinates.
  A missing bound is open (`I[3:]`, `I[:5]`, `I[:]`): indexing a field extends it to the
  field's own bound. A step, a bound that is not an integer, and `bool` are rejected.
- `I.staggered(3)` and `I.staggered[3:5]` are the same on the partner.

### Naming

A dimension's name is `.tag` (typed `common.Tag`); `.value` is the position of an `Index` or the
range of an `IndexRange`, and a dimension class has none.

### Display uses the unqualified name

The `tag` is qualified, but it is *identity and IR spelling*, not a display name.
User-facing diagnostics use `cls.__qualname__`: `str(IDim)` is `IDim[horizontal]` and a field
reads like `Field[[IDim], float64]`, while `repr(IDim)` has the full tag.

### `==` between dimensions

`I == J` is `I is J`, which holds exactly for equal definitions (see Decision). With an
integer, `I == 5` builds a `Domain` instead, for `concat_where`; `I != 5` would be two
disjoint domains and raises `NotImplementedError`. The index-range notation (`I[5]`, `I[1:]`)
describes the same ranges and may replace these operators.

## Alternatives considered

- **Class identity without a registry**, **distinct classes that compare by definition**,
  and **`(name, kind)` equality with an interning registry.** See Decision.
- **Two levels: classes in user code, `DimensionDefinition` values in the toolchain.** Type
  specifications, the IR and the backends would carry an immutable value with the class's
  definition, converted where they are built from a class. Every helper used by both
  embedded execution and type inference has to accept both, and a class and the value
  describing it are never equal, so a missed conversion makes a lookup fail. The class
  already is one object per definition and is pickled by its definition, so the toolchain
  carries it directly.
- **An index as an instance of its dimension class** (`I(3)` an `I`, as members of an
  `enum.Enum`). The dimension class then holds per-index state and instance methods, and `I`
  annotates both a dimension (`type[I]`) and an index on it; a separate `Index[I]` keeps the
  class a pure definition and is faster to hash and compare.
- **`I.at(...)` for points and ranges.** A second spelling next to `I(3)`, whose overloads
  mix points and ranges; `I[a:b]` is Python's own range syntax and is typed `IndexRange[I]`.

## References

- Resolves, without a plugin, the static-typing gap reported in #2503 (closed).
- Supersedes the `_Staggered` name-prefix mechanism of
  [ADR 0026](0026-Staggered_Dimensions.md); the indexing convention there is
  unchanged.
- Consequence for the build cache of [ADR 0023](0023-Fingerprinting.md).
