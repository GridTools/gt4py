# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


"""
The foundational concepts of `gt4py.next`, organized in layers.

The package is split in submodules, listed here from the lowest to the highest
layer. Each submodule only imports from the layers below it (apart from
annotation-only imports under `TYPE_CHECKING` and the lazy imports needed by
the operator syntax of `Dimension`, see `dimensions`). `tach.toml` enforces
this rule, although it does not see those lazy imports.

1. `ranges`: unbounded and bounded unit ranges (`Infinity`, `UnitRange`).
2. `dimensions`: `Dimension` and its kinds, ordering and promotion of dimensions,
   staggered dimensions, named ranges and indices.
3. `domains`: `Domain` and `GridType`.
4. `fields`: the `Field` protocols and the primitive value types.
5. `connectivities`: connectivity types and protocols, `CartesianConnectivity`.
6. `offset_providers`: offset provider types and helpers.

All public names are re-exported here, so that `common.X` keeps working
for any `X` defined in one of the submodules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gt4py._core.ndarray_utils import BufferInfo as BufferInfo
from gt4py.next.common.connectivities import (
    _DEFAULT_SKIP_VALUE as _DEFAULT_SKIP_VALUE,
    CartesianConnectivity as CartesianConnectivity,
    Connectivity as Connectivity,
    ConnectivityType as ConnectivityType,
    GatherConnectivity as GatherConnectivity,
    NeighborConnectivityType as NeighborConnectivityType,
    NeighborTable as NeighborTable,
    _connectivity as _connectivity,
    _field as _field,
    connectivity_for_cartesian_shift as connectivity_for_cartesian_shift,
    is_neighbor_table as is_neighbor_table,
)
from gt4py.next.common.dimensions import (
    _DIM_KIND_ORDER as _DIM_KIND_ORDER,
    _STAGGERED_PREFIX as _STAGGERED_PREFIX,
    AbsoluteIndexElement as AbsoluteIndexElement,
    AbsoluteIndexSequence as AbsoluteIndexSequence,
    AnyIndexElement as AnyIndexElement,
    AnyIndexSequence as AnyIndexSequence,
    AnyIndexSpec as AnyIndexSpec,
    Dimension as Dimension,
    DimensionKind as DimensionKind,
    Dims as Dims,
    DimsT as DimsT,
    DimT as DimT,
    DimT_co as DimT_co,
    DomainDimT as DomainDimT,
    FiniteNamedRange as FiniteNamedRange,
    IntIndex as IntIndex,
    NamedIndex as NamedIndex,
    NamedRange as NamedRange,
    NamedSlice as NamedSlice,
    RelativeIndexElement as RelativeIndexElement,
    RelativeIndexSequence as RelativeIndexSequence,
    ShapeTs as ShapeTs,
    Tag as Tag,
    _check_dims as _check_dims,
    _promote_dims as _promote_dims,
    as_any_index_sequence as as_any_index_sequence,
    as_non_staggered as as_non_staggered,
    check_dims as check_dims,
    flip_staggered as flip_staggered,
    is_absolute_index_sequence as is_absolute_index_sequence,
    is_any_index_element as is_any_index_element,
    is_finite_named_range as is_finite_named_range,
    is_int_index as is_int_index,
    is_named_slice as is_named_slice,
    is_relative_index_sequence as is_relative_index_sequence,
    is_staggered as is_staggered,
    named_range as named_range,
    order_dimensions as order_dimensions,
    promote_dims as promote_dims,
)
from gt4py.next.common.domains import (
    Domain as Domain,
    DomainLike as DomainLike,
    FiniteDomain as FiniteDomain,
    GridType as GridType,
    _broadcast_ranges as _broadcast_ranges,
    domain as domain,
)
from gt4py.next.common.fields import (
    NUMERIC_VALUE_TYPES as NUMERIC_VALUE_TYPES,
    PRIMITIVE_VALUE_TYPES as PRIMITIVE_VALUE_TYPES,
    Field as Field,
    GTFieldInterface as GTFieldInterface,
    MutableField as MutableField,
    NumericValue as NumericValue,
    NumericValueT as NumericValueT,
    PrimitiveValue as PrimitiveValue,
)
from gt4py.next.common.offset_providers import (
    OffsetProvider as OffsetProvider,
    OffsetProviderElem as OffsetProviderElem,
    OffsetProviderType as OffsetProviderType,
    OffsetProviderTypeElem as OffsetProviderTypeElem,
    get_offset as get_offset,
    get_offset_type as get_offset_type,
    has_offset as has_offset,
    hash_offset_provider_items_by_id as hash_offset_provider_items_by_id,
    is_offset_provider as is_offset_provider,
    is_offset_provider_type as is_offset_provider_type,
    offset_provider_to_type as offset_provider_to_type,
)
from gt4py.next.common.ranges import (
    FiniteUnitRange as FiniteUnitRange,
    Infinity as Infinity,
    RangeLike as RangeLike,
    UnitRange as UnitRange,
    _as_int as _as_int,
    _Left as _Left,
    _Right as _Right,
    _Rng as _Rng,
    unit_range as unit_range,
)


if TYPE_CHECKING:
    from gt4py.next.common.dimensions import (
        _AnyDim as _AnyDim,
        _DimA as _DimA,
        _DimB as _DimB,
        _DimC as _DimC,
        _DimD as _DimD,
    )
    from gt4py.next.common.fields import (
        _P as _P,
        _R as _R,
        GTBuiltInFuncDispatcher as GTBuiltInFuncDispatcher,
        _Value as _Value,
    )
