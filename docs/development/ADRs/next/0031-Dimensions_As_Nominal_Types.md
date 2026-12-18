---
tags: []
---

# Dimensions as Nominal Types

- **Status**: valid
- **Authors**: Enrique González Paredes (@egparedes)
- **Created**: 2026-09-18
- **Updated**: 2026-12-18

A concrete dimension is a **class** that is never instantiated. Calling the class makes an index on it, and subscripting it makes a range on it:

```python
class Cell(gtx.Dimension): ...  # a mesh location: not a Cartesian axis


class I(gtx.CartesianDimension): ...


class KHalf(gtx.CartesianAxisEdge["K"], kind=gtx.DimensionKind.VERTICAL): ...


class K(gtx.CartesianAxisPoint[KHalf], kind=gtx.DimensionKind.VERTICAL): ...


Cell  # annotated `type[gtx.Dimension]`
I  # annotated `type[gtx.CartesianDimension]`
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

The staggered name is present exactly for `POINT` and `EDGE`. The id items are also class
attributes: `dim.tag`, `dim.kind`, `dim.cartesian` and `dim.staggered_dim_name`.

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
ADR 0026 encoded it as a name prefix; here both members of the pair are declared classes.

## Decision

### Dimension classes are value objects

Two dimensions are the same exactly when their ids are equal. A declaration always creates a new
class, so two declarations of one dimension (a re-executed notebook cell, `importlib.reload`) are
equal and hash equal, but not identical. No global class state exists.

Concrete dimension classes are frozen: `tag`, `kind`, Cartesian axis and staggered name cannot
change after declaration. `==`, `!=` and `hash` use the id, so dict and set membership, promotion,
domain indexing and annotation caches work by id. `==` with an integer still builds a `Domain`.
`isinstance` and `issubclass` keep Python semantics.

### Declaration rules

- The class body is empty, apart from a docstring and `kind`: the id holds everything a
  declaration says.

- A concrete dimension derives from exactly one of `Dimension`, `CartesianDimension`,
  `CartesianAxisPoint` and `CartesianAxisEdge`, not from another concrete dimension, and its
  metaclass is exactly `DimensionMeta` or `CartesianDimensionMeta`. Those four classes and
  `StaggeredWith` are **abstract dimensions**: they exist only to be subclassed and are not
  dimensions themselves. They compare and hash as ordinary classes and have no `tag`,
  `cartesian`, `staggered_dim_name` or `staggered`.

- The tag is validated at declaration: the class needs a `__module__`, and the module and each
  part of the qualified name must be identifiers (or `<locals>`); otherwise `TypeError`.

- Nested and function-local dimensions are valid, and their qualified names include their
  enclosing scopes. Inside a field operator or program, a dimension nested in a class must be
  referred to through a module-level or closure name (`I = Grid.I`); `Grid.I` is not supported.

- An axis outside a staggered pair is a `CartesianDimension`; half-integer shifts require a
  staggered pair, declared as in the example above. The member declared first names the other by
  a string; the member declared second may use a string or the class object. Both members have
  the same module, enclosing scope and kind, and neither may name itself. A class object is
  checked at declaration for the opposite pair member, module, kind and mutual naming. A string
  is checked only when `.staggered` is used, since its class may not exist yet.

- Changing the kind, Cartesian axis or staggered name in a redeclaration changes the id. A program
  using two dimensions with the same tag but different ids is rejected at lowering.

### One level: classes from user code to the backends

A dimension is represented by its class everywhere: user code, embedded execution, type
specifications, IR and backends. Code reads the id from the class. A field type or IR node that
holds a dimension rejects non-dimensions and abstract dimensions, with `check_dimension`;
`dim.as_tuple()` also raises for an abstract dimension. Fingerprints contain the complete id.

`common.get_dimension` returns a class for an id. It reads the namespaces of already loaded
modules and classes statically, without importing a module or running user code, and returns a
declaration only when its id matches exactly. Otherwise it synthesizes a class of the right base
class and kind, without the docstring. A synthesized class compares and hashes equal to every
declaration of that id. Function-local classes take this path, since `<locals>` cannot be looked
up. Their tags print and parse as IR literals, and
`gt4py.next.otf.codegen_utils.codegen_name` escapes the angle brackets in generated identifiers.

`.staggered` returns the loaded declaration whose id is the expected one: same module, enclosing
scope and kind, the opposite pair member, naming this dimension back. Any other object at that
name, including `None`, raises `TypeError`. If no declaration is loaded, it returns a class from
`get_dimension`, cached on the dimension, so `.staggered` works before the other member is
declared and in a worker without the declaration.

Dimensions are pickled through `copyreg` as the id, a plain tuple in which enum members are
replaced by their values. `copyreg` is needed because pickle handles a class as a global
reference before consulting `__reduce__`; the reducers are registered for the exact
`DimensionMeta` and `CartesianDimensionMeta`. Loading calls `get_dimension`, so notebooks, the
REPL, `python -c` and compile workers exchange classes without importing their declaring modules.
A dimension declared in a script keeps its tag in `multiprocessing` spawn workers, since
`__mp_main__` is normalized to `__main__`. Abstract dimensions are pickled by reference.

The IR printer writes the tag, kind, Cartesian axis and staggered name explicitly. For example:

```text
dim K = model.dims:Kᵥᵃᵖ⇄KHalf;
dim KHalf = model.dims:KHalfᵥᵃᵉ⇄K;
```

### Cartesian axes and staggered pairs

A `CartesianDimension` has integer shifts only. A `CartesianAxisPoint` and a
`CartesianAxisEdge` additionally support half-integer shifts between each other. Mesh locations
have no such shifts; their neighbors come from connectivity tables.

`StaggeredWith[X]` is the abstract base of a dimension staggered with `X`: its `.staggered` is
typed `type[X]`. `StaggeredWith[Any]` is either member of any pair. The hierarchy is:

```
Dimension
├── CartesianDimension                # integer shifts; a direct subclass has no staggered pair
│   └── StaggeredWith[X]              # a pair member whose `.staggered` is `X`
│       ├── CartesianAxisPoint[X]     # full levels or cells
│       └── CartesianAxisEdge[X]      # half levels or faces, the staggered member
└── (direct subclasses)               # mesh locations or index spaces without geometry
```

The staggered dimension of `K` is the class `K.staggered`, typed `type[KHalf]`. Annotations
cannot compute it from a type variable, so a generic signature binds it as the argument of
`StaggeredWith`:

```python
def flip[X: StaggeredWith[Any]](
    field: Field[Dims[StaggeredWith[X]], float],
) -> Field[Dims[X], float]: ...
```

A field on `K` gives a field on `KHalf` and the reverse; a field on an unpaired axis is rejected.
The signature names the other member `X`, but knows the argument's own dimension only as
`StaggeredWith[X]`. A function that needs both takes the two classes as arguments. Naming both
from one field would need a second type parameter for the class itself
(`CartesianAxisPoint["K", KHalf]`), which is not adopted: every declaration would repeat its own
name.

### Indices and ranges are values on a dimension

`Index` and `IndexRange` are generic tuples `(dim, value)`, immutable, hashed by value and equal
only to a 2-tuple of an equal dimension and an equal value. `IndexSelection[D]` is the alias of
`Index[D] | IndexRange[D]`.

`I(3)` is an `Index[I]`. `I[3]` and `I[3:5]` are an `IndexRange[I]` over `[3, 4)` and `[3, 5)`, in
absolute coordinates; a missing bound is open (`I[3:]`, `I[:5]`, `I[:]`). A step, a non-integer
bound and `bool` are rejected. `I == 5` builds a `Domain` for `concat_where`; `I != 5` raises
`NotImplementedError`, since it would describe two unconnected ranges.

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
  operations on a **4×4×4** domain are **3–12% slower**. An identity fast path and an id hash
  stored on each class keep the other costs bounded.
- **Moving a declaration to another module changes its tag**, so compiled artifacts are rebuilt.
- **Generated identifiers need injective mangling.** Backends and bindings use `codegen_name`,
  which maps distinct tags to distinct identifiers.

## Alternatives considered

- **A process-wide registry with one class per id.** This provides identical classes and cheap
  comparisons by object identity, at the cost of global mutable lifetime and synchronization
  between declaration, synthesis and reloading. Declared pairs also require state to keep two
  registrations coherent.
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

- Supersedes the `_Staggered` name-prefix encoding of
  [ADR 0026](0026-Staggered_Dimensions.md); its indexing convention remains.
- Affects the build cache of [ADR 0023](0023-Fingerprinting.md) and the compile workers of
  [ADR 0024](0024-Compilation-Runners.md), which receive dimensions by id.
