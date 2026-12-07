---
tags: []
---

# Connectivities as Types

- **Status**: proposed
- **Authors**: Enrique González Paredes (@egparedes)
- **Created**: 2026-09-21
- **Updated**: 2026-12-05

A neighbor connectivity is declared as a **class**, and its local dimension as a
class **nested** in it:

```python
class V2E(gtx.NeighborConnectivity[Vertex, Edge], max_neighbors=6, min_neighbors=5):
    class Local(gtx.LocalDimensionIndex): ...


@gtx.field_operator
def f(a: Field[Dims[Edge], float]) -> Field[Dims[Vertex], float]:
    return neighbor_sum(a(V2E), axis=V2E.Local) + a(V2E[0])
```

The declaration is written in DSL code and states the constraints a neighbor
table bound to it has to satisfy. It holds no data. It builds on
[ADR 0030](0030-Dimensions_As_Nominal_Types.md): a connectivity, like a
dimension, is a class at the Python edge and an immutable value below it (a
`ConnectivityRef`, as a dimension is a `DimensionDefinition`), and `V2E.Local`
is an ordinary dimension class with the tag `<module>:V2E.Local`.

## Context

An unstructured connectivity used to be spelled by four independently authored
names that had to agree, none of them checked against the others: the
`FieldOffset` tag, the Python variable it was bound to, the local dimension's
name and the offset-provider key. The `V2EDim = Dimension("V2E")` convention made
all four equal, which hid which one each execution path actually used; the
regression tests in `test_offset_dimensions_names.py` broke the convention one
name at a time. Nothing tied a local dimension to the table it indexes, so the
backends recovered that link by string equality, and the table's shape, codomain
and skip values were never checked against the `FieldOffset` declaration.

## Decision

### The declaration

- `NeighborConnectivity[Domain, Codomain]` is a PEP 695 generic whose direct
  subclasses are declarations: for each `Domain` element, a list of `Codomain`
  neighbors. Its metaclass, `ConnectivityMeta`, forbids instantiation and
  requires a `class` statement at module level, like a dimension (ADR 0030). The
  two dimensions are the class attributes `V2E.domain` and `V2E.codomain`; both
  must be non-local dimensions. They are *equal* to the classes written in the
  bases, not necessarily identical: `NeighborConnectivity[Vertex, Edge]` goes
  through the cached subscription of `typing`, and a re-run `Vertex` with the
  same definition hits the cache entry of the old one. Dimensions with equal
  definitions are the same dimension (ADR 0030), so nothing compares them by
  identity.
- The body of a declaration is its local dimension `Local` and a docstring,
  nothing else. `Local` is required, and must be a dimension of kind `LOCAL`.
- `max_neighbors` and `min_neighbors` are optional class keywords, not type
  parameters: Python has no integer type parameters, and nothing static needs
  the count. A declared count is a constraint on the bound table; an undeclared
  one is taken from the table. `min_neighbors < max_neighbors` means that the
  table must use skip values.
- `common.check_neighbor_table(V2E, table)` checks a table, or just its type
  (which is all an ahead-of-time compilation has), against the declaration, and
  returns the table's `NeighborTableType` (below): the domain is
  `(Domain, V2E.Local)`, the codomain is `Codomain`, the dtype is integral, and
  the neighbor counts and skip values agree. Skip values are checked on the
  table's type: a table with a `skip_value` counts as having skip values whether
  or not an entry uses it. The entry points run the check on the tables they
  are given, see "Offset providers are keyed by the declaration" below.

`Domain` and `Codomain` name the two index spaces the declaration maps between.
A bound table is a field over `(Domain, Local)` with values in `Codomain`, the
same use of the word as `Connectivity.domain`. "Origin" would have been the
other natural name for the first dimension, but gt4py already uses it for the
start of a buffer (`__gt_origin__`).

### The data is on the connectivity, not on the local dimension

A local dimension stays a plain dimension: it records no owner, no sharers, no
neighbor count and no size. Everything a connectivity states -- its dimensions,
its local dimension and its counts -- is on the declaration and on its ref:

- `common.ConnectivityRef` is the immutable, interned description of a
  declaration: its `module` and `qualname`, the `DimensionDefinition`s of its domain,
  codomain and local dimension, and its counts. It is what type specifications,
  `NeighborTableType` and the backends carry; the classes stay at the Python
  edge, as for dimensions.
- A declaration compares, hashes and is fingerprinted by its ref. A
  declaration re-run unchanged (a notebook cell) is the same connectivity; one
  re-run with other dimensions or counts is a different one, so artifacts
  compiled for the old one are not reused.
- Unlike a dimension class (ADR 0030), a declaration has no pickle reducer: it
  is pickled by reference, by its module and qualified name, like any class. So
  a declaration that has since been redefined, and is no longer the object its
  name finds, cannot be pickled. Nothing in the toolchain pickles declarations:
  type specifications carry the `ConnectivityRef`, which is pickled by value,
  and compile tasks carry no declarations at all. A reducer like the
  dimensions' could be added if declarations ever have to travel.

Keeping the local dimension plain has a cost: a dimension declared on its own
(`class LsqCoeff(LocalDimensionIndex)`) cannot be given a size, and a local
dimension cannot tell which connectivities index it. Both are answered by a
connectivity, or by the table bound to it.

### Owner and sharers

The nesting decides what a declaration is named by in the IR, its
`offset_tag`:

- A declaration **owns** its local dimension iff `Local` is nested in it, i.e.
  the local dimension's qualified name is `<declaration's qualname>.Local` in
  the same module (`ConnectivityRef.owns_local`). Its `offset_tag` is the local
  dimension's tag. This is the single string that shifts, neighbor reductions
  and sparse arguments have always used to find the table in the offset
  provider, so a connectivity that owns its local dimension needs nothing new
  from the backends.
- Any other declaration **shares** another connectivity's local dimension
  (`Local: TypeAlias = C2E.Local`) or **adopts** one declared on its own
  (`Local: TypeAlias = LsqCoeff`). Its `offset_tag` is its own tag
  (`<module>:C2CE`): the local dimension's tag already names the owner's table,
  and two connectivities adopting the same local dimension would collide on
  it.

Sharing is the flattened sparse pattern, e.g. cell-to-cell-edge
(`C2CE: Cell -> CellEdge`) indexing the same neighbor axis as `C2E`, so that its
results combine with `C2E`-shaped sparse fields. Connectivities sharing a local
dimension must therefore have the same domain and the same neighbor
*structure*: the same count, and skip values at the same positions. Their
codomains are free.

The rule needs no registry and no state on the local dimension. The price is
that sharers cannot be checked against each other when they are declared: a
declaration does not know the others. They are checked where declarations meet,
when tables are bound to them at an entry point and when a program is lowered
(below): two declarations under one `offset_tag`, a
sharer whose domain differs from another declaration over the same local
dimension, or conflicting declared counts are errors there.

### `LocalDimensionIndex`, and `DimensionKind.LOCAL` stays

`LocalDimensionIndex` is a `DimensionIndex` base class whose `kind` is
`DimensionKind.LOCAL`; declaring a subclass with another `kind=` is a
`TypeError`. It is a convenience, not the test of localness: a dimension is
local iff its `kind` is `LOCAL`, so `class L(DimensionIndex, kind=LOCAL)`, a
`DimensionDefinition` of kind `LOCAL` and a stand-in synthesized from such a
definition (which subclasses `DimensionIndex` directly, ADR 0030) are all local.
Library code never tests `issubclass(dim, LocalDimensionIndex)`.

### `Local` is not annotated anywhere

Neither `NeighborConnectivity` nor `ConnectivityMeta` annotates `Local`, and
that is load-bearing: an annotation makes a declaration's `Local` a *variable*
for the checkers, so `Field[Dims[Vertex, V2E.Local], float]` is rejected by
pyright ("Variable not allowed in type expression") for a nested `Local`, and by
mypy ("not valid as a type") for an adopted or shared one. A real nested `Local`
on the base is not an option either: pyright reports an incompatible override in
every declaration. With no annotation, all three spellings are types for both
checkers, which `typing_tests/pyright_probes.py` pins for pyright and
`typing_tests/test_next.yaml` for mypy.

The cost is that `conn.Local` is not an attribute the checkers know for a
*generic* `conn`. Library code reads it through `common.local_dimension_of(conn)`
instead, and code that has to name a local dimension generically uses a
`TypeVar` bound to `DimensionIndex`. Writing an adopted or shared local as
`Local: TypeAlias = ...` (rather than a plain assignment) is what keeps mypy
treating it as a type.

### The type of a bound table

Transformations and code generation see types, never tables (ADR 0019). The type
of a neighbor table is a `common.NeighborTableType`: `connectivity`, `dtype`,
`skip_value` and `max_neighbors`. The mapping from offset-provider keys to these
records is `common.TableTypes`; `table_types` is its name throughout
(`CompileTimeArgs.table_types`, the IR passes and the code generators), formerly
`offset_provider_type`.

`connectivity` is the `ConnectivityRef` of the declaration the table is bound
to, which then determines `domain` and `codomain`. A table cannot tell which
declaration it is bound to: the table of a sharer (`C2CE`) has the same domain
as its owner's (`C2E`), with another codomain. So a table is bound where both
are known:

- by `check_neighbor_table(C2CE, table)`, or by hand, as a `NeighborTableType`
  whose `connectivity` is the declaration, for ahead-of-time compilation;
- by `offset_provider_to_type(offset_provider, declarations)`, which binds the
  table under each declaration's `offset_tag` to it, checking it. The frontend
  calls it when it lowers a program (`past_to_gtir`), with the declarations the
  program references: the `NeighborConnectivity` classes among its closure
  variables, collected recursively through the field operators it calls, and
  those its field operators reach as attributes of a module or another
  namespace (`a(mesh.V2E)`).

A table bound to no declaration has its structural `common.ConnectivityType`
(domain, codomain, dtype, skip value) as `connectivity`, from which `domain` and
`codomain` are read. That is the case for the table of hand-written IR, and
everywhere below the frontend: the toolchain is called with
the runtime offset provider only, so it types tables structurally.
`NeighborTable.__gt_type__()` likewise returns only what the table knows, the
structural `ConnectivityType`. Both forms give a backend the same domain,
codomain, dtype, skip value and neighbor count, so it does not matter to code
generation which one it sees.

`NeighborConnectivity` is not a `common.Connectivity`: that is a *data*
protocol (`ndarray`, `domain`, `asnumpy`), and a declaration holds no data.
`Field.premap` and `Field.__call__` accept either.

### Backends find a table by its local dimension

Shifts name a table by an offset tag. Reductions, sparse arguments and list
materialization know only a local dimension, and used to look the table up by
its tag, which only names the owner's table. They now take the neighbor count
and skip values from any table over the local dimension
(`common.connectivity_key_over`): the one keyed by the local dimension's tag if
bound, else the one with the smallest key, so the choice does not depend on the
order of the provider. The search is structural, on each table's local
dimension, and needs no declaration. Embedded field view, iterator embedded,
`UnrollReduce`, gtfn and DaCe (which also sizes a field's local dimension from
such a table, `sdfg_args.local_dimension_size`) do so, and a sharer works bound
on its own or together with its owner. `UnrollReduce` takes the table of a
`neighbors` argument from its own offset, and only other lists from the table
over their local dimension.

Since any table over a local dimension may stand for the others, all of them
must have the same domain, the same number of neighbors per element and, all
or none of them, skip values. `common.check_shared_local_dimensions` checks
that structurally, without declarations: `offset_provider_to_type` for every
local dimension, so on every compiled backend, and `connectivity_key_over` for
the one it looks up. Where the skip values are needs the tables' data:
`common.check_shared_skip_positions` compares them where a program is compiled
(`CompiledProgramsPool`, once per compiled variant), never on the call path nor
on traced tables (ADR 0029).

### Frontend integration

A declaration is typed as a shift: `type_translation.from_value(V2E)` is a
`ts.ShiftType`, which takes a field over the codomain to one over the domain,
`Shift[<offset_tag>: Edge -> (Vertex, V2E.Local)]`. `V2E[i]` has the domain
`(Vertex,)`, and so do the Cartesian shifts `KDim + 1` and
`as_offset(KDim, offsets)`, over `KDim` and without a tag. `V2E.Local` inside DSL
code types as that local dimension. Grid-type deduction counts a declaration as
unstructured, and embedded `premap` accepts it, finding its table under its
`offset_tag`.

`V2E[i]` subscripts the metaclass, which forwards type-parameter subscription
(`NeighborConnectivity[V, E]`) to `__class_getitem__`, since a metaclass
`__getitem__` shadows it. In embedded execution it selects the `i`-th neighbor
from the table bound to the declaration; `gt4py.next.common` cannot import the
frontend, so the frontend registers that selection with
`common.connectivities.register_neighbor_selector`.

### Offset providers are keyed by the declaration

Users bind tables to declarations:

```python
program(..., offset_provider={V2E: v2e_table, C2E: c2e_table})
```

Every entry point normalizes such a provider to the form the IR uses
(`common.as_tag_keyed_offset_provider`): each declaration is replaced by its
`offset_tag`. Everything below the entry points -- lowering, the backends,
compiled-program caching, `jax.jit` and `torch.compile` tracing -- therefore
keeps seeing a provider keyed by strings, which is also what hand-written IR
uses.

- The frontend entry points (`Program.__call__`, `FieldOperator.__call__`,
  `compile`, `CompilationOptions.connectivities`) are *strict*: they take
  declaration keys only. Any string key is rejected with a message pointing to
  `{V2E: v2e_table}`: a bare name such as `"V2E"` is the spelling of the removed
  `FieldOffset`, and a tag (`V2E.offset_tag`) is never resolved to the
  declaration it names (nothing is imported from a tag, ADR 0030), so its table
  could not be checked. A dimension (`V2E.Local`) as key is rejected too. No
  entry point hands a normalized provider to another one: below them, the
  embedded runner and the compiled programs take the tag-keyed form through the
  hooks below.
- The IR-level hooks (`embedded.context.update`, the iterator `fendef`, DaCe's
  `get_sdfg_conn_args`) accept any string, because hand-written IR names its
  offsets itself, and do not check the tables under string keys. They normalize
  declaration keys like the frontend.

Where a provider has declaration keys, every entry point, embedded execution
included, checks each table against its declaration (`check_neighbor_table`) and
the tables sharing a local dimension against each other
(`check_shared_local_dimensions`). These checks read only the tables' metadata
(domain, dtype, skip value, shape), never their data, so they are valid on
`jax.jit` and `torch.compile` tracers; and they run before the tracing boundary
anyway, since the provider is normalized before a program is handed to the
embedded runner (ADR 0029). The result is remembered per set of bound tables,
keyed by each declaration's ref and the identity of its table, and a failure is
not remembered. Repeated calls with the same tables skip the checks but still
normalize the keys and build the memo key: a pass over the provider, about half
a microsecond per entry in CPython (some 15 µs for a provider of 30
connectivities, against about 4 µs to hash the compiled-program cache key). The
memo holds the tables weakly, so a table freed and replaced by another one at
the same address is checked anew, and it trusts that a table is not mutated in
place while it is bound, like the compiled-program cache. It is safe to use from
several threads. The positions of the skip values are compared only where a
program is compiled (above).

Table types are keyed, normalized and checked exactly like an offset provider,
so `compile(offset_provider={V2E: NeighborTableType(...)})` rejects table types
that do not match their declarations. Compiling a program variant from table
types alone is not supported yet, though: the compiled-program pool then raises
"Variant compilation of programs with 'TableTypes' is not yet supported", as it
did before; a provider with the tables works.

### `FieldOffset` is removed

`FieldOffset`, `is_cartesian_offset` and their special cases are gone. An
unstructured connectivity is a `NeighborConnectivity`; a Cartesian shift is
`Dim + i`, which the DSL already had; and `as_offset` takes the Cartesian axis to
shift along, `as_offset(KDim, k_offsets)`, instead of a Cartesian `FieldOffset`.
Any other dimension is a `DSLError` in a field operator and a `TypeError` in
embedded execution. This supersedes the `FieldOffset` part of ADR 0019.

`scripts/python/migrate_connectivities.py` (`./scripts/run migrate-connectivities PATHS [--write]`) rewrites dimension and `FieldOffset`
declarations and Cartesian offset uses, renames `offset_provider_type` and the
other renamed names, and reports the provider keys and the other sites it cannot
rewrite from the source alone. It decides per declaration whether a dimension is
a Cartesian axis (`kind=VERTICAL`, a Cartesian offset, `as_offset`, index
arithmetic) or a mesh location (a domain or codomain of a neighbor offset), and
reports a dimension with no evidence, or with evidence for both, instead of
guessing. A neighbor `FieldOffset` becomes a declaration that adopts the
existing local dimension (`Local: TypeAlias = E2CDim`), so it is keyed by its own
tag.

### Positions in a neighborhood

`MultiDimensionIndex[D, *Ls]` is a position in the product of a primary
dimension and local dimensions, e.g. `MultiDimensionIndex(Vertex(3), V2E.Local(1))`,
the second neighbor of vertex 3. It is a tuple of indices, so it indexes a field
or a table directly, compares and hashes like the plain tuple, and survives
pickle and copy. It is a typed convenience for users; nothing in the toolchain
requires it. A `TypeVarTuple` cannot carry a bound, so the constructor checks
the shape: one index into a non-local dimension, then at least one into a local
one (by `kind`, as everywhere). It does not check that a local dimension runs
over the neighbors of the primary one: a local dimension does not know the
connectivities that index it, and finding the declaration around a nested
`Local` by its qualified name would miss shared and adopted local dimensions and
stand-ins, and go stale when the declaration is redefined.

The iterator-level embedded execution keys its positions by
`DimensionDefinition`, as the IR and the types of the tables name dimensions,
and converts the dimension classes of fields and domains where they meet a
position: a class and its definition are never equal, so a dictionary keyed by
one silently misses the other. Positions match on the full definition, its
`kind` and Cartesian-axis flag included, not only on the tag, so a hand-built
definition without the axis flag does not match.
It steps along a field's local dimension with an explicit `SparseAxis(dim)`
offset part. Named offsets still arrive as offset tags and find their tables in
the tag-keyed provider.

## Consequences

- An unstructured connectivity is spelled once. The provider key, the offset tag
  and the local dimension are all derived from the declaration.
- A table bound to a declaration is checked against it at every entry point,
  embedded execution included, and the positions of the skip values of
  connectivities sharing a local dimension when a program is compiled.
- Below the frontend a table is typed by its structure: the binding of a table
  to a declaration is not threaded through `CompileTimeArgs`, so code generation
  cannot tell which declaration a table is bound to, only under which key.
- A declaration is identified by its ref, so redefining it under the same name
  with other dimensions or counts does not reuse artifacts compiled for the old
  one, and re-running it unchanged does.
- Local dimensions carry no connectivity data; a local dimension without a
  table has no size of its own.
- `FieldOffset` is removed, and offset providers are keyed by declarations: a
  breaking change for every unstructured program and every Cartesian
  `FieldOffset`, eased by the migration script.

## Alternatives considered

- **Owner, sharers and counts on the local dimension** (`Local.owner`,
  `Local.sharers`, `LocalDimensionIndex(size=3)`), recorded when a declaration is
  created. It lets a declaration check sharers on the spot, but makes a local
  dimension mutable state that a re-run notebook cell has to re-own, and puts
  connectivity data on a dimension that stand-ins and definitions (ADR 0030)
  cannot carry.
- **A registry of declarations** keyed by tag, from which the toolchain could
  bind tables anywhere. Global state, and stale entries after redefinition;
  finding the declarations through what the program references needs neither.
- **Threading the bound `TableTypes` through `CompileTimeArgs`**, so that the
  backends see the declarations. Possible later; today they gain nothing from it,
  as both forms describe the same table.
- **Localness as the class, removing `DimensionKind.LOCAL`.** A stand-in
  synthesized from a definition cannot subclass the user's base classes, so
  localness has to be data on the definition; the kind already is.
- **The local dimension generated by the metaclass**, e.g. `V2E.Local` created
  from `V2E`'s name. Type checkers cannot see a generated class, so it could not
  be used in `Field[Dims[Vertex, V2E.Local], ...]`.
- **Neighbor counts as type parameters.** Python has no integer type parameters,
  and a `Literal[6]` argument would add a type parameter nothing statically uses.
- **`NeighborConnectivity` as a `Connectivity` subclass.** Mixes the
  declaration with the data protocol; see above.
