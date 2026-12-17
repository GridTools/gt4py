---
tags: []
---

# Staggered Dimensions

- **Status**: valid
- **Authors**: Till Ehrengruber (@tehrengruber)
- **Created**: 2026-07-08
- **Updated**: 2026-12-02

> The declaration and serialization follow
> [ADR 0030](0030-Dimensions_As_Nominal_Types.md): a staggered dimension is the
> `CartesianAxisEdge` member of a declared dual pair. The half-integer positions,
> shift convention, and gtfn treatment below apply unchanged.

A **staggered dimension** is a dimension sitting at the **half-integer**
positions of a point dimension. For example, in a cell-centered 2D Cartesian grid
with cells located at `I`, `J`, the edges are located at `I − ½`, `J` and
`I`, `J − ½`. Differentiating between staggered and non-staggered dimensions
avoids accidental errors when fields defined on different entities are combined,
and improves readability by staying close to the mathematical formulation.

## Context

Without a distinction between an entity and its staggered counterpart, fields
living on, e.g., cells and on edges share the same dimension and can be combined
silently even though they are geometrically different. We want the type system to
keep them apart, while still letting users move between the two with an intuitive,
mathematically-flavoured syntax.

## Indexing convention

A shift by a **half-integer** offset moves between a dimension and its staggered
counterpart; an integer offset shifts within the (non-staggered) dimension as
usual.

Let `i_field` be a 1D field of cell values defined on `I`, and `IHalf` the
corresponding staggered dimension of the edges between those cells. Then:

- `i_field(IHalf + 0.5)` → maps edges to the cell value above: `(i−½)+½ = i`
- `i_field(IHalf − 0.5)` → maps edges to the cell value below: `(i−½)−½ = i−1`

```
           ┊      ●      ┊       ●      ┊      ●      ┊
 I               -1              0             1
 IHalf    -1½           -½             +½            +1½
```

Symmetrically, let `ihalf_field` be defined on `I − ½` (i.e. on `IHalf`). Then:

- `ihalf_field(I + 0.5)` → maps cells to the edge above: `i+½`
- `ihalf_field(I − 0.5)` → maps cells to the edge below: `i−½`

### Storage

`ihalf_field.ndarray[idx]` holds the value for logical index
`i = domain.start + idx`, which is *interpreted* as sitting at `i − ½`. In the
example above, `IHalf(0)` therefore sits at `0 − ½ = −½`, i.e. it is the index of
the edge just below the cell `I(0)`. The memory layout is identical to any normal
field; the "half" is purely how the index is interpreted geometrically. This
index arithmetic is encoded in `common.cartesian_shift`.

## Encoding

A staggered dimension is the `CartesianAxisEdge` member of a declared dual pair
([ADR 0030](0030-Dimensions_As_Nominal_Types.md)); its dual is a `CartesianAxisPoint`.
Each member's id has the axis role and the unqualified name of its dual. Both members have
ordinary `module:qualname` tags. IR spells the point role as `ᵃᵖ⇄<DualName>` and the edge role
as `ᵃᵉ⇄<DualName>`.

`is_staggered` checks the edge role, `flip_staggered` returns `.dual`, and `as_non_staggered`
selects the point dimension. A `CartesianDimension` without a declared dual and a mesh location
do not support staggered shifts. The member declared first names its dual by a string, and the
member declared second can use a string or the class object. Both declarations have the same
module, enclosing scope and kind.

## Dimension Constraints

**A dimension and its staggered counterpart must not appear together** in the
same field or domain. This follows directly from the geometric meaning of
staggered dimension and is enforced by `check_dims` (`common`), which
raises otherwise. Other functions may select the point member with `as_non_staggered`.

## gtfn backend

In gtfn a staggered dimension is emitted as a C++ `using` alias of its base
dimension's tag (`_collect_tag_definitions` in `itir_to_gtfn_ir.py`): the mangled name of
the staggered tag becomes an alias of the type of the point tag
(`<mangled point tag>_t`, see `codegen_utils.codegen_name`). Axis literals keep the staggered tag, which the alias makes the
same type.

The reason is that gtfn lowers a shift to an integer offset along a SID axis, and
a half-integer shift produces exactly such an offset (see
`cartesian_shift`). But a staggered shift also *relocates* the
field onto the staggered dimension, a different axis identity. If the staggered
dimension were its own C++ axis, reproducing that would require not just shifting the
SID but also *renaming* its axis from the point tag to the staggered tag — which
the gtfn shift primitive cannot do. Aliasing the two tags makes the point and its staggered counterpart
staggered counterpart a single axis, so the relocation collapses into the plain
offset shift and no axis has to be renamed.
