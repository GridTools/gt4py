# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


"""
The foundational concepts of `gt4py.next`, organized in layers.

Each submodule only imports from the ones listed before it, which `tach.toml`
enforces. The exceptions are the annotation-only imports under `TYPE_CHECKING`
and the lazy imports used by the `Dimension` operators (see `dimensions`).

1. `ranges`: unbounded and bounded unit ranges (`Infinity`, `UnitRange`).
2. `dimensions`: dimension classes (`DimensionIndex`, `Dimension`) and their definitions, kinds
   and tags, ordering and promotion of dimensions, staggered dimensions, dimension ranges
   and indices.
3. `domains`: `Domain` and `GridType`.
4. `fields`: the `Field` protocols and the primitive value types.
5. `connectivities`: connectivity types and protocols, `CartesianConnectivity`, and the
   `NeighborConnectivity` declarations with their refs.
6. `offset_providers`: offset provider types and helpers.

The names of the submodules are re-exported here, so `common.X` keeps working.
"""

# TODO(egparedes): it is undecided if these re-exports are permanent or clients should import
#   from the submodules, and which names are user-public or only package-public. Being
#   re-exported here does not make a name a user-public interface. To be decided in a
#   later cleanup.
from gt4py._core.ndarray_utils import BufferInfo as BufferInfo
from gt4py.next.common.connectivities import (
    _DEFAULT_SKIP_VALUE as _DEFAULT_SKIP_VALUE,
    CartesianConnectivity as CartesianConnectivity,
    Connectivity as Connectivity,
    ConnectivityMeta as ConnectivityMeta,
    ConnectivityRef as ConnectivityRef,
    ConnectivityType as ConnectivityType,
    GatherConnectivity as GatherConnectivity,
    NeighborConnectivity as NeighborConnectivity,
    NeighborTable as NeighborTable,
    NeighborTableType as NeighborTableType,
    _connectivity as _connectivity,
    _field as _field,
    check_neighbor_table as check_neighbor_table,
    connectivity_for_cartesian_shift as connectivity_for_cartesian_shift,
    connectivity_ref as connectivity_ref,
    is_neighbor_table as is_neighbor_table,
    local_dimension_of as local_dimension_of,
    neighbor_table_type as neighbor_table_type,
)
from gt4py.next.common.dimensions import (
    AbsoluteIndexElement as AbsoluteIndexElement,
    AbsoluteIndexSequence as AbsoluteIndexSequence,
    AnyCartesianAxisIndex as AnyCartesianAxisIndex,
    AnyIndexElement as AnyIndexElement,
    AnyIndexSequence as AnyIndexSequence,
    AnyIndexSpec as AnyIndexSpec,
    CanonicalAbsoluteIndexSequence as CanonicalAbsoluteIndexSequence,
    CartesianAxisIndex as CartesianAxisIndex,
    Dimension as Dimension,
    DimensionDefinition as DimensionDefinition,
    DimensionIndex as DimensionIndex,
    DimensionKind as DimensionKind,
    DimensionLike as DimensionLike,
    DimensionMeta as DimensionMeta,
    DimensionRange as DimensionRange,
    DimensionSelection as DimensionSelection,
    DimensionSlice as DimensionSlice,
    Dims as Dims,
    DimsT as DimsT,
    DimT as DimT,
    DimT_co as DimT_co,
    DomainDimT as DomainDimT,
    FiniteDimensionRange as FiniteDimensionRange,
    IntIndex as IntIndex,
    LocalDimensionIndex as LocalDimensionIndex,
    MultiDimensionIndex as MultiDimensionIndex,
    RelativeIndexElement as RelativeIndexElement,
    RelativeIndexSequence as RelativeIndexSequence,
    ShapeTs as ShapeTs,
    Staggered as Staggered,
    StaggeredMeta as StaggeredMeta,
    Tag as Tag,
    as_any_index_sequence as as_any_index_sequence,
    as_non_staggered as as_non_staggered,
    cartesian_shift as cartesian_shift,
    check_dims as check_dims,
    codegen_name as codegen_name,
    dimension_definition as dimension_definition,
    dimension_definitions as dimension_definitions,
    dimension_range as dimension_range,
    flip_staggered as flip_staggered,
    is_absolute_index_sequence as is_absolute_index_sequence,
    is_any_index_element as is_any_index_element,
    is_cartesian_axis as is_cartesian_axis,
    is_dimension_slice as is_dimension_slice,
    is_finite_dimension_range as is_finite_dimension_range,
    is_int_index as is_int_index,
    is_relative_index_sequence as is_relative_index_sequence,
    is_staggered as is_staggered,
    order_dimensions as order_dimensions,
    promote_dims as promote_dims,
    split_parametrized_tag as split_parametrized_tag,
    synthesize_dimension as synthesize_dimension,
)
from gt4py.next.common.domains import (
    Domain as Domain,
    DomainLike as DomainLike,
    FiniteDomain as FiniteDomain,
    GridType as GridType,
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
    OffsetProviderLike as OffsetProviderLike,
    TableTypes as TableTypes,
    TableTypesLike as TableTypesLike,
    as_tag_keyed_offset_provider as as_tag_keyed_offset_provider,
    check_shared_local_dimensions as check_shared_local_dimensions,
    check_shared_skip_positions as check_shared_skip_positions,
    connectivity_key_over as connectivity_key_over,
    get_offset as get_offset,
    get_offset_type as get_offset_type,
    has_offset as has_offset,
    hash_offset_provider_items_by_id as hash_offset_provider_items_by_id,
    is_offset_provider as is_offset_provider,
    is_table_types as is_table_types,
    normalize_symbolic_domain_sizes as normalize_symbolic_domain_sizes,
    offset_provider_to_type as offset_provider_to_type,
)
from gt4py.next.common.ranges import (
    FiniteUnitRange as FiniteUnitRange,
    Infinity as Infinity,
    RangeLike as RangeLike,
    UnitRange as UnitRange,
    unit_range as unit_range,
)
