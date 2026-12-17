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

A dimension is identified by its **id**, the tuple `(tag, kind, cartesian, staggered)` returned
by `dim.as_tuple()`:

- `tag`: the qualified Python name, `f"{cls.__module__}:{cls.__qualname__}"`. The same class
  name in another module is another dimension, as for any Python symbol.
- `kind`: its `DimensionKind`.
- `cartesian`: how it lies on a Cartesian axis (see *Cartesian axes* below): `CartesianAxis.AXIS`
  alone, `CartesianAxis.POINT` or `CartesianAxis.EDGE` as a member of a staggered pair, or `None`
  for a dimension that is not on a Cartesian axis.
- `staggered`: the unqualified class name of the other member of a staggered pair, in the same
  enclosing scope, or `None` for a dimension outside a staggered pair.

The staggered name is present exactly for `POINT` and `EDGE`. The items are also class attributes:
`dim.tag`, `dim.kind`, `dim.cartesian` and `dim.staggered_dim_name`.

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

Concrete dimension classes are frozen. Their `tag`, `kind`, Cartesian axis and staggered name
cannot be changed after declaration. Equality and inequality compare ids, with an identity fast
path and a hash fast path for different ids. Equality with an integer still builds a `Domain`.
The hash is computed once from the id and kept directly on each class. Dict and set membership,
dimension promotion, domain indexing and annotation caches therefore work by id.
`isinstance` and `issubclass` retain normal Python class semantics; `is` is not a dimension
comparison.

Abstract dimensions keep ordinary class equality and hashing. The id and hash attributes are
initialized directly on every declaration class so no attribute comes from a base class.

### Declaration rules

- The class body is empty, apart from a docstring and `kind`. The id holds everything the class
  describes. A class built again from its id has the same contents. A dimension cannot derive
  from another concrete dimension.

- A concrete dimension derives from exactly one of `Dimension`, `CartesianDimension`,
  `CartesianAxisPoint` and `CartesianAxisEdge`. Those classes and `Staggerable` are **abstract
  dimensions**: they exist only to be subclassed and are not dimensions themselves.

- Nested and function-local dimensions are valid. Their qualified names include their enclosing
  scopes. Reexecuting an interactive declaration gives a new, equal class.

- An axis outside a staggered pair is a `CartesianDimension`. Half-integer shifts require a
  staggered pair:

```python
class KHalf(gtx.CartesianAxisEdge["K"], kind=gtx.DimensionKind.VERTICAL): ...


class K(gtx.CartesianAxisPoint[KHalf], kind=gtx.DimensionKind.VERTICAL): ...
```

The member declared first names the other by a string in the same enclosing scope. The member
declared second can use either a string or the class object. Both have the same module, scope
and kind. The edge with index `i` is the staggered dimension and sits half a cell below the
point with index `i`.

- A class given as the staggered dimension is checked at declaration for the opposite pair
  member, module, kind and mutual naming. A string cannot be checked at declaration because its
  class need not exist yet.
- Changing the kind, Cartesian axis or staggered name in a redeclaration changes the id. A program
  using two dimensions with the same tag but different ids is rejected at lowering.

### One level: classes from user code to the backends

A dimension is represented by its class everywhere: user code, embedded execution, type
specifications, IR and backends. Code reads the id from the class. A field type or IR node that
holds a dimension rejects non-dimensions and abstract dimensions, with `check_dimension`;
`dim.as_tuple()` also raises for an abstract dimension. Fingerprints contain the complete id.

`common.get_dimension` returns a class for an id. It looks at already loaded
modules only, walks the qualified name without importing, and returns a declaration only when
its id matches exactly. Otherwise it synthesizes a class of the right base class and kind.
A synthesized class compares and hashes equal to every declaration of that id. Function-local
classes take this path whenever their qualified name cannot be looked up. They also serialize with
`copyreg`, print and parse as IR literals, and generate identifiers by escaping the angle brackets
in `<locals>` with `gt4py.next.otf.codegen_utils.codegen_name`.

`.staggered` computes the expected id from the dimension's own: same module, enclosing scope and
kind, the opposite pair member, naming the dimension back. A loaded declaration with exactly that
id is returned; any other object at that name raises `TypeError`. An unresolved name gives a class
from `get_dimension`, cached on the dimension, so `.staggered` works before the other member is
declared or in a worker without the declaration.

Pickling uses the id as a plain Python tuple of values, in which enum members are replaced by
their values. Roundtrip-generated code spells the enum members out instead
(`common.DimensionKind.HORIZONTAL`).

`copyreg` is necessary because pickle handles a class as a global reference before consulting
`__reduce__` or `__reduce_ex__`. The reducers are registered for the exact `DimensionMeta` and
`CartesianDimensionMeta`, which covers every concrete axis class. Abstract dimensions keep ordinary
pickle-by-reference behavior. On load, `get_dimension` rebuilds the class, so notebooks, the REPL,
`python -c` and compile workers exchange classes without importing their declaring modules.

The IR printer writes the tag, kind, Cartesian axis and staggered name explicitly. For example:

```text
dim K = model.dims:Kᵥᵃᵖ⇄KHalf;
dim KHalf = model.dims:KHalfᵥᵃᵉ⇄K;
```

The roundtrip backend and the parser rebuild classes from these ids without importing them.

### Cartesian axes and staggered pairs

A `CartesianDimension` has integer shifts only. A `CartesianAxisPoint` and a
`CartesianAxisEdge` additionally support half-integer shifts between each other. Mesh locations
have no such shifts; their neighbors come from connectivity tables.

`Staggerable[X]` carries the statically typed `.staggered` class. The hierarchy is:

```
Dimension
├── CartesianDimension                # integer shifts; a subclass has no staggered pair
│   └── Staggerable[X: ...]           # the typed `.staggered` class
│       ├── CartesianAxisPoint[X]     # full levels or cells
│       └── CartesianAxisEdge[X]      # half levels or faces, the staggered member
└── (direct subclasses)               # mesh locations or index spaces without geometry
```

All axis classes remain dimensions. `CartesianDimensionMeta` adds arithmetic to
`DimensionMeta`. The operations on `Index` and `IndexRange` remain generic over a concrete
axis class. `is_staggered(dim)` means that `dim` is the edge member of a pair, while
`flip_staggered(dim)` is `dim.staggered` and `as_non_staggered` selects the point member.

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
`Domain(I=(0:4))`. `repr(I)` has the full tag and kind, and `I.description` adds the Cartesian
axis and staggered pair for diagnostics.

## Consequences

- **Identity is not equality.** Reexecuting a declaration gives a new class that is equal by id,
  not identical. Code must use `==` or `!=` instead of comparing class objects with `is`.
- **Comparisons and hashes execute Python-level metaclass methods.** In the microbenchmark used
  for this design, a dimension-keyed dictionary lookup costs about **33 ns instead of 9 ns**, and
  comparing different dimensions costs about **51 ns instead of 33 ns**. Small embedded field
  operations on a **4×4×4** domain are **3–12% slower**. An identity fast path and cached id hashes
  keep the other costs bounded.
- **Frozen classes keep ids stable.** The hash and fingerprint computed from the id stay valid for
  the lifetime of the class; a changed declaration is a different dimension.
- **A staggered pair named by strings is checked late.** A mismatching member is detected only
  when `.staggered` is accessed, and two different dimensions sharing a tag only at lowering.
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
