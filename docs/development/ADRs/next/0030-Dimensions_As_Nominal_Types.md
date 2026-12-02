---
tags: []
---

# Dimensions as Nominal Types

- **Status**: proposed
- **Authors**: Enrique González Paredes (@egparedes)
- **Created**: 2026-09-18
- **Updated**: 2026-12-02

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
no gt4py mypy plugin.

A dimension's **identity is the Python type** at the Python edge, and its `tag` — the
string that crosses into the IR and the generated code — is its **qualified Python
name**, `f"{cls.__module__}:{cls.__qualname__}"` (a staggered dimension embeds its
base's full tag). Below the frontend a dimension is a `DimensionRef` value naming that
class (see *Two levels* below). Dimensions on a Cartesian axis, with index arithmetic
and a staggered partner, subclass `CartesianAxisIndex`; mesh locations subclass
`DimensionIndex` directly.

## Context

`Dimension` was a frozen dataclass whose instances are values, not types. Two
consequences drove this change.

**Dimensions were not usable as types.** `Field[[IDim], float64]` needed a
dedicated mypy plugin that substituted at most four distinct placeholders per run
(`_DimA`..`_DimD`, then `_AnyDim` for everything after), made `TypeVar`s over
dimensions impossible, and served only mypy — no other checker. See #2503.

**Names are load-bearing in too many places.** A neighbor connectivity is
currently spread over four independently authored strings that must agree by
string equality and are never checked against each other at declaration time: the
`FieldOffset` tag, the Python variable it is bound to, the local `Dimension`'s
name, and the `offset_provider` key. Whichever one reaches
`common.get_offset` depends on the execution path and the operation. Making a
dimension's identity its Python type is the prerequisite for collapsing those
names into one declaration (a follow-up ADR covers the connectivity half).

## Decision

### Identity is the Python type; the tag is the qualified name

Two dimension classes are the same dimension if and only if they are the same
class. The static view (checkers see nominal types) and the runtime view
(equality is `is`) agree by construction, and the tag, unique among importable
classes, is also a valid IR spelling.

The alternative — `(name, kind)` value equality plus an interning registry, so
that independently declared same-named dimensions stay interchangeable — was
considered and rejected. It decouples the Python type's identity from the IR's,
and needs a name-keyed registry and a blanket `copyreg` hook to paper over that gap. It also cannot give a dimension nested inside another
declaration a unique name without further convention, which the connectivity
work requires.

One concrete argument in favour of nominal identity: under `(name, kind)`
equality the `typing` subscription cache aliases `Field[Dims[I]]` and
`Field[Dims[I2]]` for two *distinct* same-named classes, so the static and
runtime views disagree exactly there. Under type identity that aliasing
disappears.

### Two levels: classes at the Python edge, `DimensionRef` values below it

Classes stay the identity in user code, in embedded execution and wherever a call
enters gt4py. Type specifications, the IR and the backends instead carry a
`DimensionRef`: an immutable, interned value with the class's module, qualname,
`kind`, a `DimensionCategory` (Cartesian axis, local, other) and, for a staggered
dimension, its base. The conversion happens once per class, where classes enter
the toolchain (type translation of annotations and arguments, offset providers,
the column axis).

Below the frontend, two refs are equal if all their fields are: the same qualified
name, `kind`, category and staggered base is the same dimension. The IR is therefore
self-contained -- an `AxisLiteral` carries its ref, so kind, category and staggered
base need no import -- and a compile task ships no user classes (except, for now,
inside the offset provider, see below). The pretty printer and the backends read
kind, category and staggered base off the ref, so neither tag parsing nor an
import-free lookup is needed. `pformat` names dimensions by short name and spells each
one in full once, in a `dim` header the parser rebuilds the refs from; `str(node)`
omits the header, so it does not parse back.

Because a re-run notebook cell gives an *equal* ref for a *new* class, the Python
edge still compares by class, in the same `__debug__`-only argument check as the type
check: when a program, or a field operator called as one, receives a field,
named-collection element or connectivity built on a different class of the same
name as a dimension its annotations, scan axis or `FieldOffset`s declare, the call
is rejected, embedded or compiled. Dimensions the definition does not declare and a
field operator's `domain` argument are not compared, and `python -O` disables the check.

A ref never compares equal to a class. Such a comparison is always a missed
conversion; a debug flag (`config.STRICT_DIMENSION_REF_COMPARISON`, on in gt4py's
own tests) makes it raise. Hash-based lookups cannot be guarded.

### Consequences of the tag being a qualified name

1. **Reconstruction from a tag is an exact import, only in the user's process.**
   `gtx.resolve(tag)` imports the module before the `:` and walks the qualname,
   as `pickle` references a class; the separator removes any ambiguity between
   module path and attribute chain. It is used only where code runs in the user's
   process on classes (the roundtrip backend), never on the compile path. It is not
   memoized, so it sees a redefined class, and while a program loads it answers
   with that program's own declared classes.

2. **Types reaching the IR must be importable**, i.e. declared at module level.
   `__init_subclass__` rejects a `<locals>` qualname as an early heuristic; it is
   neither necessary nor sufficient (`type("Dyn", ...)` inside a function passes,
   a class deleted after creation passes), so the authoritative check remains
   pickle's own `save_global`.

   **Interactive `__main__`** -- a notebook, the REPL, `python -c` -- has no
   `__file__` for a worker to re-import, so a class declared there pickles in the
   parent (which has it) and then fails to unpickle in a spawn worker. This is not
   left as a documented limitation: the repository's own Quickstart and workshop
   notebooks declare dimensions interactively and are run in CI. Instead the
   process runner detects a job that references a class from an interactive
   `__main__` and compiles it in the calling thread, with a warning -- the same
   fallback it already takes for an executor that cannot be pickled. With refs
   below the frontend this only triggers for programs whose offset provider holds
   connectivities, which carry their dimension classes. A *script's* `__main__` is
   re-imported by spawn workers as `__mp_main__`. A dimension created there takes
   `__main__` as its module, so its tag and fingerprint are the parent's and scripts keep
   parallel compilation, provided they have the `if __name__ == "__main__":` guard the
   worker pool already requires: while a worker imports the script, its dimensions can be
   neither pickled nor resolved. `(tag, kind)` value identity with a registry
   avoided this by pickling dimensions by value; that is the one case where it
   was strictly more convenient.

3. **No registry and no blanket `copyreg`.** Module-level classes pickle by
   reference, which is correct. A *narrow* `copyreg` registration is still
   required for parametrized dimensions — see Staggered below.

4. **Cache fingerprints depend on module paths.** A dimension is fingerprinted by
   qualified name (a ref, by its fields), so moving a declaration between modules
   invalidates compiled artifacts. Its `kind` is fingerprinted too (by a small dimension-specific deconstructor): it decides a field's
   layout order and the scan axis, so a dimension redefined under the same name with
   another `kind` (a re-run notebook cell) does not reuse artifacts. A staggered
   dimension is fingerprinted through its base, and its base is fixed by interning. This
   is a consequence for the build cache of ADR 0023, not a reversal of it. The strict
   variant rejects only a declared class that is not importable; the lenient one accepts
   it by name.

5. **Generated identifiers need injective mangling.** A tag is not a valid C++,
   DaCe or `eve` identifier, so all backends share one reversible escape
   (`dimension_tags.codegen_name` / `from_codegen_name`).

6. **Staggered dimensions become a real parametrized type.** ADR 0026's
   `_Staggered` *name prefix* cannot survive type identity: `Dimension(f"_Staggered{name}")`
   names no importable type, and the prefix cannot recover the base dimension's
   module. `Staggered[D]` replaces it and supersedes that part of ADR 0026.

   A PEP 695 generic does not work: `Staggered[KDim]` would be a
   `typing._GenericAlias`, not a class, so it fails `issubclass` and eve's
   `type[DimensionIndex]` validation, and its tag cannot name the base. Instead a
   metaclass `__getitem__` builds and **interns a real class**, paired with a
   `TYPE_CHECKING` declaration so checkers still see an ordinary generic:

   - bases are `(Staggered,)` and deliberately **not** `(Staggered, base)`:
     a staggered dimension is a *different* dimension, so
     `issubclass(Staggered[KDim], KDim)` must be false. Only `kind` is inherited.
     `Staggered` itself derives from `AnyCartesianAxisIndex`, and its parameter is
     bounded on `CartesianAxisIndex` (see *Cartesian axes* below).
   - `is_staggered(dim)` is `"base" in dim.__dict__` and
     `as_non_staggered(dim)` is `dim.base` — structural, no string sniffing; on a
     ref, the same is its `base` field. `issubclass(dim, Staggered)` would be
     wrong, because it is also true of the bare base, which has no `base`.
   - `resolve` gains an `<owner tag>[<base tag>]` grammar and evaluates
     `Staggered[resolve(inner)]`, hitting the same intern table, so a staggered
     dimension round-trips through the IR to the *same* class object. Besides a
     loading program's own classes (consequence 1), this is the only place where
     "resolution is an import" is not literally true.
   - the intern table is keyed by a dimension *class*, not by a user-authored
     name. It is memoization of a type constructor, as `typing`'s own
     subscription cache is — not the name-keyed registry this ADR rejects.
   - `Staggered[KDim].__qualname__` contains brackets, which
     `pickle.save_global` cannot look up, so `copyreg` is registered on the
     staggered metaclass. It must fall back to by-reference pickling for the bare
     base, which is also an instance of that metaclass.

### Cartesian axes are a level of the hierarchy

A **Cartesian axis** is an oriented integer line, i.e. a two-way infinite path graph: a
0-cell at each integer and a 1-cell between consecutive ones. Integer shifts (`D + n`)
preserve these two *cell classes* and half-integer shifts swap them (ADR 0026); a
`CartesianAxisIndex` names one class and `Staggered[...]` the other. A `Domain` selects a
range of it; periodic grids are not modelled. "Cartesian" refers to the product structure
(an axis is a line factor of `I × J` or `Cell × K`), not to a metric. Mesh locations have
no such translation: their neighbours come from connectivity tables. Loosely, a declared
dimension is itself called "a Cartesian axis". Two levels below the root encode this:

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

The last row needs `DimensionMeta.__add__` / `__sub__` declared with the self-type
`cls: type[AnyCartesianAxisIndex]`. Both checkers bind it correctly at every call
site and both reject it at the definition site, with different diagnostics (mypy
`[misc]`, pyright `reportGeneralTypeIssues`), so it costs two separately spelled
suppressions. The runtime check covers unannotated code, but not hand-written iterator
IR, a directly built `CartesianConnectivity` or a `CartesianAxisIndex` declared with
`kind=LOCAL`. Comparisons are deliberately *not*
restricted: `D == n` and `D < n` build a `Domain` on every dimension, as `concat_where`
over a mesh location requires.

Being on an axis is a decision per declaration and cannot be derived from `kind`: `IDim`
and `Cell` are both `HORIZONTAL`. Both levels are exported as `gtx.*`.

**Open question (a follow-up, not decided here).** The hierarchy says what a dimension
is, not how dimensions relate to each other: the Cartesian axes `I` and `J` are
orthogonal factors of a product grid, each its own horizontal direction, while the
mesh locations `Cell`, `Edge` and `Vertex` of a typical model are different entity
sets on *one* shared horizontal space. Expressing that relation belongs with a future
entity level (e.g. a `LocationIndex`) and is left to a later ADR.

### `Dimension` is annotation-only

`common.Dimension` becomes a PEP 695 alias for `type[DimensionIndex]`, so the removed
`gtx.Dimension("I")` spelling raises rather than misbehaving: a plain `TypeAlias` for
`type[X]` is a `types.GenericAlias`, and calling one forwards the call to `type(...)`,
so `Dimension("I")` would evaluate to `str` with no error. A `TypeAliasType` is simply
not callable.

Its cost is that `get_origin()` of such an alias is `None`, so a site dispatching
on an annotation's shape must resolve it first (`xtyping.resolve_annotation`,
added in #2841).

### Naming

A dimension's name is `.tag` (typed `common.Tag`, which already existed) and
`.value` keeps its meaning as the index position, on the *instance*. The reverse
split does not type-check at all — an instance attribute cannot shadow a
`ClassVar` — and this direction leaves every index expression untouched.
Reading `.value` on a dimension *class* raises a metaclass `AttributeError`
pointing at `.tag`, rather than returning the `__slots__` member descriptor and
surfacing much later as a missing offset-provider key.

`tag` is a metaclass **property**, so it cannot drift from the type. A class-body
`tag = "..."` would therefore be silently ignored, which is exactly the renaming
pattern downstream code uses — so `__init_subclass__` raises on it.

### Display uses the unqualified name

The `tag` is qualified, but it is *identity and IR spelling*, not a display name.
User-facing diagnostics use `cls.__qualname__` by default, so `Field[[IDim], float64]` reads
the same as before instead of becoming `Field[[pkg.mod.IDim], float64]`. This is
not a third name concept: `__qualname__` is a Python builtin attribute, and for a
nested declaration it is already the readable form (`V2E.Local`). `repr()` shows
the full tag and the kind. Messages about two same-named dimensions (a redefined class,
two refs sharing a tag) use the tag or the `repr()`.

Ordering follows the same rule, and it matters more than it looks: `order_dimensions`
determines a field's *canonical dimension order*. Keying it on `tag` would make
that order depend on **which module each dimension is declared in**, so moving a
declaration would silently reorder a field's dimensions. It is therefore keyed on the
kind and then the `__qualname__` of the non-staggered base, with `tag` only breaking ties
between same-named dimensions from different modules so the order stays total.

### Equality between dimensions is identity

`DimensionMeta.__eq__` stays, for the `I == 5` → `Domain` overload that `concat_where`
uses, but it does not compare dimensions: for a dimension operand it returns
`NotImplemented`, the reflected call does the same, and Python falls back to identity.
So `I == J` is always a `bool`, and it is `True` only for the same class — "equality is
`is`" holds for every dimension operand. The one non-`bool` result is
`dim == <integer>`, which builds a (truthy) `Domain`; `dim != <integer>` raises. A dict
lookup reaches that path only if an integer key and a dimension-class key in one dict have the
same hash, and then silently matches the wrong entry; class-keyed mappings in the tree
(domains, offset providers) mix classes with strings at most, and `str` against a class
compares `False`. That residual hazard is accepted.

`DimensionMeta` must declare `__hash__ = type.__hash__` explicitly: Python sets
`__hash__ = None` on any class body defining `__eq__` without it. Without it every
dimension class is unhashable and `ts.DimensionType` fails at *import*.

## Consequences

- `common.NamedIndex` is deleted; `.dim` and `.value` keep working, on the index
  instance. A range on a dimension, `DimensionRange` (formerly `NamedRange`), has the
  same two fields, so a point and a range are read alike (`DimensionSelection`); both
  are built with `Dim.at(...)` (`IDim.at(3)`, `IDim.at(0, 10)`).
- The dimension half of `mypy_plugin.py` is deleted; only the mixed-precision
  hooks remain. Static checking is now available to pyright as well as mypy.
- Every declaration in the tree — including docs, workshop notebooks and
  `examples/`, which `test_examples` executes — becomes a class statement. There
  is no `dimension(tag, kind)` factory for user code, so there is no minimal
  migration form.
- Test modules that declared dimensions inside test functions must move them to
  module level. Where two same-named function-local dimensions were silently the
  same dimension, they are now distinct — each resulting failure is a real
  finding.
- `repr()` of a dimension is `pkg:I[horizontal]`; `str()` keeps the `I[horizontal]`
  form, so messages change only where the class name differs from the old name string,
  as for staggered dimensions (`Staggered[K][vertical]`). A ref's `str()` is the same
  display form; its `repr()` is distinct (`DimensionRef(pkg:I, horizontal, cartesian_axis)`).
- `symbolic_domain_sizes` takes the dimension class or its tag, no longer a bare name. An
  offset provider is still keyed by offset name; a class key stands for the local
  dimension's tag, so it matches only a `FieldOffset` named by that tag
  (`FieldOffset(V2EDim.tag, ...)`), which is also the name reductions look up.
- Known limitation: a compile task ships a compile-time view of the offset provider, and
  so the classes of its connectivities; see *Interactive `__main__`* above.

## Alternatives considered

- **`(name, kind)` value equality with an interning registry.** See Decision. The
  test-tree consequence of rejecting it is real: many function-local dummy
  dimensions must move to module level.
- **Keeping the mypy plugin.** Serves one checker, caps distinct dimensions at
  four per run, and blocks `TypeVar`s over dimensions.
- **Classes all the way down** (type specifications, the IR and compile tasks
  holding the classes, an `AxisLiteral` resolving its tag by import). Makes the IR
  depend on importing user modules, so compile workers must import them and
  interactive `__main__` cannot compile in parallel at all. Rejected for the two
  levels above. An `AxisLiteral` carrying the *class* was likewise rejected.
- **`Staggered` as a PEP 695 generic.** Does not produce a class; see consequence 6 of the
  tag being a qualified name.
- **A sibling root above `DimensionIndex`** for the staggered dimensions. Gives the
  same static ban on double staggering, but `Staggered[K]` stops being a
  `DimensionIndex`, so every annotation and `issubclass` guard that must accept a
  staggered dimension widens. The axis levels sit below the root instead.
- **A structural discriminator** (a `Protocol` with a `Literal[False]` class
  variable the staggered class overrides). Needs a suppressed incompatible
  override, gives an opaque diagnostic, and buys only the double-staggering ban:
  with no axis concept, `Cell + 1` and `Staggered[Cell]` stay unchecked.
- **`Staggered[D: AnyCartesianAxisIndex]`**, bounding on either cell class. Readmits
  `Staggered[Staggered[K]]`; the bound has to name the declared level.
- **A second partner constructor** for the other alignment (`i + 1/2` instead of
  `i - 1/2`). Gives three cell classes per axis where an axis has two and makes
  `flip_staggered` partial. Either alignment is already reachable by choosing which
  member of the pair to declare.

## References

- Implements the `shared/dimensions-as-types` proposal (gt4py_knowledge#27,
  @havogt) and the `egparedes/connectivities-as-types` proposal
  (gt4py_knowledge#32).
- Resolves, without a plugin, the static-typing gap reported in #2503 (closed).
- Supersedes the `_Staggered` name-prefix mechanism of
  [ADR 0026](0026-Staggered_Dimensions.md); the indexing convention there is
  unchanged.
- Consequence for the build cache of [ADR 0023](0023-Fingerprinting.md).
- The Cartesian axis levels follow the specification in gt4py_knowledge#36.
- An alternative to #2844 (closed, superseded), which implemented the same
  class-shaped dimension with value identity.
