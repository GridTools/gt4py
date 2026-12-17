---
tags: []
---

# Dimensions as Nominal Types

- **Status**: valid
- **Authors**: Enrique González Paredes (@egparedes)
- **Created**: 2026-09-18
- **Updated**: 2026-12-17

A concrete dimension is a **class** that is never instantiated. Calling the class makes an index on it, and subscripting it makes a range on it:

```python
class I(gtx.CartesianDimension): ...


class KHalf(gtx.CartesianAxisEdge["K"], kind=gtx.DimensionKind.VERTICAL): ...


class K(gtx.CartesianAxisPoint[KHalf], kind=gtx.DimensionKind.VERTICAL): ...


class Cell(gtx.Dimension): ...  # a mesh location: not a Cartesian axis


I  # annotated `type[gtx.Dimension]`
I(0)  # an `Index[I]`
I[0:10]  # an `IndexRange[I]`
```

This makes `gtx.Field[gtx.Dims[I], gtx.float64]` valid for any PEP 484 checker, with no GT4Py Next
mypy plugin for dimensions.

A dimension is identified by its **id**, a `common.DimensionId` containing:

- `tag`: the qualified Python name, `f"{cls.__module__}:{cls.__qualname__}"`. The same class
  name in another module is another dimension, as for any Python symbol.
- `kind`: its `DimensionKind`.
- `is_cartesian_axis`: whether it lies on a Cartesian axis (see *Cartesian axes* below).
- `cartesian_role`: `CartesianRole.POINT` or `CartesianRole.EDGE` for a member of a pair, and no
  role for every other dimension.
- `dual`: the unqualified class name of the other member of a dual pair, in the same enclosing
  scope, or `None` for a dimension without a dual.

The role and dual name are both present in a dual pair and both absent otherwise.

## Context

**Dimensions need to be usable as types.** A frozen dataclass instance cannot make field
annotations static: `Field[[IDim], float64]` requires a dedicated mypy plugin that substitutes
dimension placeholders. Type variables over dimensions are then impossible, and other checkers
cannot check the annotations (see #2503).

**Names need to agree in too many places.** A neighbor connectivity is spread over four
independently authored strings that must match: the `FieldOffset` tag, the Python variable it is
bound to, the local `Dimension` name, and the `offset_provider` key. Inferring these names from a
qualified Python type lets a declaration define them once.

A **staggered dimension** (ADR 0026) sits at the half-integer positions of a point dimension.
Users declare it explicitly, so both members of the pair have independent names, types and
serialization identities.

## Decision

### Dimension classes are value objects

Two dimensions are the same exactly when their ids are equal. A declaration always creates a new
class. Two declarations of one dimension are therefore equal and hash equal, but are not
identical. Redeclaration in a notebook or by `importlib.reload` preserves this behavior and holds
no global class state.

Concrete dimension classes are frozen. Their `tag`, `kind`, role and dual name cannot be changed
after declaration. Equality and inequality compare ids, with an identity fast path and a hash
fast path for different ids. Equality with an integer still builds a `Domain`. The hash is
computed once from the id and kept directly on each class. Dict and set membership, dimension
promotion, domain indexing and annotation caches therefore work by dimension value.
`isinstance` and `issubclass` retain normal Python class semantics; `is` is not a dimension
comparison.

Declaration bases keep ordinary class equality and hashing. Identity and cached hash attributes
are initialized directly on every declaration class so no attribute comes from a base class.

### Declaration rules

- The class body is empty, apart from a docstring and `kind`. The id holds everything the class
  describes. A class built again from its id has the same contents. A dimension cannot derive
  from another concrete dimension.

- A concrete dimension derives from exactly one of `Dimension`, `CartesianDimension`,
  `CartesianAxisPoint` and `CartesianAxisEdge`. Those classes, their common declaration bases,
  and `HasDual` are not dimensions themselves.

- Nested and function-local dimensions are valid. Their qualified names include their enclosing
  scopes. Reexecuting an interactive declaration gives a new, equal class.

- An axis without a dual is a `CartesianDimension`. Half-integer shifts require a dual pair:

```python
class KHalf(gtx.CartesianAxisEdge["K"], kind=gtx.DimensionKind.VERTICAL): ...


class K(gtx.CartesianAxisPoint[KHalf], kind=gtx.DimensionKind.VERTICAL): ...
```

The member declared first names the other by a string in the same enclosing scope. The member
declared second can use either a string or the class object. Both have the same module, scope
and kind. The edge with index `i` is the staggered dimension and sits half a cell below the
point with index `i`.

- A class given as a dual is checked at declaration for the opposite role, module, kind and
  mutual naming. A string cannot be checked at declaration because its class need not exist yet.
- Changing the kind, role or dual in a redeclaration changes the id. A program using two
  dimensions with the same tag but different ids is rejected at lowering.

### One level: classes from user code to the backends

A dimension is represented by its class everywhere: user code, embedded execution, type
specifications, IR and backends. Code reads the id from the class. A field type or IR node that
holds a dimension rejects non-dimensions and the classes used as declaration bases.
`DimensionId.from_dimension` performs this validation. Fingerprints contain the complete id.

`common.DimensionId.to_dimension` supplies one class for an id. It looks at already loaded
modules only, walks the qualified name without importing, and returns a declaration only when
its id matches exactly. Otherwise it synthesizes a class of the right declaration base and kind.
A synthesized class compares and hashes equal to every declaration of that id. Function-local
classes take this path whenever their qualified name cannot be looked up. They also serialize with
`copyreg`, print and parse as IR literals, and generate identifiers by escaping the angle brackets
in `<locals>` with `gt4py.next.otf.codegen_utils.codegen_name`.

A dual is computed from the id of a dimension: the dual class has the same module, enclosing
scope and kind, the opposite role, and names the original dimension back. The result goes through
the same factory, so a declared class is used when available and a matching class is synthesized
otherwise. A per-class cache is just a cache of that value lookup, not pairing state.

Pickling uses the id as a plain Python tuple of values. Enum members are replaced by their
strings. `common.DimensionId.as_plain_values` supplies that tuple, shared by the `copyreg`
reducer and roundtrip-generated code.

`copyreg` is necessary because pickle handles a class as a global reference before consulting
`__reduce__` or `__reduce_ex__`. The reducers are registered for the exact `DimensionMeta` and
`CartesianDimensionMeta`, which covers every concrete axis class. Declaration bases keep ordinary
pickle-by-reference behavior. On load, the plain id goes through the same factory. A module-level
class already present is reused only when its id matches; an unknown or stale declaration produces
a synthesized class. This lets notebooks, the REPL, `python -c` and compile workers exchange
classes without importing their declaring modules.

The IR printer writes the tag, kind and role explicitly. For example:

```text
dim K = model.dims:Kᵥᵃᵖ⇄KHalf;
dim KHalf = model.dims:KHalfᵥᵃᵉ⇄K;
```

The roundtrip backend and the parser rebuild classes from these ids without importing them.

### Cartesian axes and dual pairs

A `CartesianDimension` has integer shifts only. A `CartesianAxisPoint` and a
`CartesianAxisEdge` additionally support half-integer shifts between each other. Mesh locations
have no such shifts; their neighbors come from connectivity tables.

`HasDual[X]` carries the statically typed `.dual` class. The hierarchy is:

```
Dimension
├── CartesianDimension                # integer shifts; a subclass can have no dual
│       └── HasDual[X: ...]           # the typed `.dual` class
│           ├── CartesianAxisPoint[X] # full levels or cells
│           └── CartesianAxisEdge[X]  # half levels or faces, the staggered member
└── (direct subclasses)               # mesh locations or index spaces without geometry
```

All axis classes remain dimensions. `CartesianDimensionMeta` adds arithmetic to
`DimensionMeta`. The operations on `Index` and `IndexRange` remain generic over a concrete
axis class. `is_staggered(dim)` means that `dim` is the edge member of a pair, while
`flip_staggered(dim)` is `dim.dual` and `as_non_staggered` selects the point member.

### Indices and ranges are values on a dimension

`Index` and `IndexRange` are generic tuples `(dim, value)`, immutable, compared and hashed by
value, and pickled with the dimension's id. `IndexSelection[D]` is the alias of
`Index[D] | IndexRange[D]`.

- `I(3)` is the point `Index[I]` with value `3`.
- `I[3]` is `IndexRange[I]` for `[3, 4)` and `I[3:5]` is `[3, 5)`, in absolute coordinates and
  with Python's own range syntax. Missing bounds are open (`I[3:]`, `I[:5]`, `I[:]`). A step, a
  non-integer bound and `bool` are rejected.
- `KHalf(3)` and `KHalf[3:5]` are the same operations on the edge class and print as `KHalf=3`
  or `KHalf=(3:5)`.

Indexing a field with a point removes its dimension from the result. Indexing with a range keeps
it. With an integer, `==` on a dimension builds a `Domain` for `concat_where` (`I == 5` is the
range of `I[5]`), and `I != 5` raises `NotImplementedError` because it would describe two
unconnected ranges.

### Display

The tag is identity and IR spelling, not a display name. User-facing diagnostics use
`cls.__qualname__`: `str(I)` is `I[horizontal]`, an index prints as `I=3` and a domain as
`Domain(I=(0:4))`. `repr(I)` has the full tag and kind.

## Consequences

- **Identity is not equality.** Reexecuting a declaration gives a new class that is equal by id,
  not identical. Code must use `==`, `!=` or id equality instead of comparing class objects with
  `is`. Results can contain either declaration because synthesis and helper results are cached
  only by value where appropriate.
- **Comparisons and hashes execute Python-level metaclass methods.** In the microbenchmark used
  for this design, a dimension-keyed dictionary lookup costs about **33 ns instead of 9 ns**, and
  comparing different dimensions costs about **51 ns instead of 33 ns**. Small embedded field
  operations on a **4×4×4** domain are **3–12% slower**. An identity fast path and cached id hashes
  keep the other costs bounded.
- **Frozen value objects prevent inconsistent identities.** `kind`, role, dual and names stay
  fixed on the class hash and fingerprint. A changed value produces a different dimension.
- **Accessing a dual resolves it by value.** If the qualified name resolves to a dimension with
  exactly the expected id, that class is returned. An unresolved name synthesizes a class, which
  permits a later declaration or a worker without the declaration. A different dimension,
  non-dimension, or stale binding raises `TypeError` with the expected id and the found object.
  Lowering checks shared tags separately, so two different values with one tag are still rejected.
  A class-named dual also receives module, scope, kind and mutual-naming checks at declaration.
- **Loaded declarations are found without importing modules.** Looking up already loaded
  declarations avoids imports. Unknown names and function-local names synthesize equal classes.
  A stale declaration at the same name is ignored.
- **Cross-process code keeps one identity.** Fingerprints use the same complete id in the parent,
  a spawn worker, roundtrip source and loaded artifacts. A declaration moved to another module
  invalidates compiled artifacts.
- **Generated identifiers need injective mangling.** A tag is not a valid C++, DaCe or Python
  identifier. Backends and bindings escape it with
  `gt4py.next.otf.codegen_utils.codegen_name` without mapping two tags to one identifier.

## Alternatives considered

- **A process-wide registry with one class per id.** This provides identical classes and cheap
  comparisons by object identity, at the cost of global mutable lifetime and synchronization
  between declaration, synthesis and reloading. Declared pairs also require state to keep two
  registrations coherent. Immutable value objects avoid both mechanisms, while callers must use
  value comparison rather than object identity.
- **Plain value objects throughout the toolchain, with classes only as user handles.** This
  duplicates the concept in two forms and needs twin accessors and conversions at every boundary.
  Keeping classes throughout gives fields, type specifications, IR and backends one common value.
- **An index as an instance of its dimension class** (`I(3)` an `I`, as members of
  `enum.Enum`). The dimension class then holds per-index state and instance methods, and `I`
  annotates both a dimension (`type[I]`) and an index on it. A separate `Index[I]` keeps the class
  free of per-index state.
- **Equality on the unqualified `(name, kind)`, with an interning registry.** That would merge
  independent declarations from different modules. The full tag and enclosing scope retain their
  Python identity.

## References

- Resolves, without a plugin, the static-typing gap reported in #2503 (closed).
- Supersedes the `_Staggered` name-prefix encoding of
  [ADR 0026](0026-Staggered_Dimensions.md); its indexing convention remains.
- Affects the build cache of [ADR 0023](0023-Fingerprinting.md) and the compile workers of
  [ADR 0024](0024-Compilation-Runners.md), which receive dimensions by id.
