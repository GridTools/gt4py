# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Optional, TypeAlias, TypeGuard, TypeVar

from gt4py.next.common import connectivities, dimensions


OffsetProviderElem: TypeAlias = connectivities.NeighborTable


# Note: `OffsetProvider` and `TableTypes` should not be accessed directly,
# use the `get_offset` and `get_offset_type` functions instead.
OffsetProvider: TypeAlias = Mapping[dimensions.Tag, OffsetProviderElem]


#: The types of an offset provider's tables, under the same keys: what transformations and code
#: generation see instead of the tables (ADR 0019).
TableTypes: TypeAlias = Mapping[dimensions.Tag, connectivities.NeighborTableType]


def is_offset_provider(obj: Any) -> TypeGuard[OffsetProvider]:
    if not isinstance(obj, Mapping):
        return False
    return all(isinstance(el, OffsetProviderElem) for el in obj.values())


def is_table_types(obj: Any) -> TypeGuard[TableTypes]:
    if not isinstance(obj, Mapping):
        return False
    return all(isinstance(el, connectivities.NeighborTableType) for el in obj.values())


def _dimension_tag_key(key: str | dimensions.Dimension | dimensions.DimensionRef) -> str:
    """
    Normalize a key of a string-keyed configuration mapping that may name a dimension.

    A dimension class or ref becomes its tag; a string is kept as is.
    """
    if isinstance(key, (dimensions.DimensionMeta, dimensions.DimensionRef)):
        return dimensions.dimension_ref(key).tag
    if not isinstance(key, str):
        raise TypeError(f"Expected a string or a dimension as key, got '{key!r}'.")
    return key


_V = TypeVar("_V")


def normalize_symbolic_domain_sizes(
    sizes: Optional[Mapping[Any, _V]],
) -> Optional[dict[str, _V]]:
    """
    Key `symbolic_domain_sizes` by dimension tag; dimension classes and refs are accepted.

    Every key must name a dimension, so a string that is not a tag (`module:qualname`, e.g. a bare
    name like `"Cell"`) could never match and is rejected rather than silently ignored.
    """
    if sizes is None:
        return None
    result: dict[str, _V] = {}
    for key, value in sizes.items():
        tag = _dimension_tag_key(key)
        if ":" not in tag:
            raise ValueError(
                f"'symbolic_domain_sizes' key '{tag}' is not a dimension tag ('module:qualname')"
                " and would never match; use the dimension class as the key."
            )
        result[tag] = value
    return result


def offset_provider_to_type(
    offset_provider: OffsetProvider | TableTypes,
) -> TableTypes:
    return {
        k: v.__gt_type__() if isinstance(v, connectivities.Connectivity) else v
        for k, v in offset_provider.items()
    }


def get_offset(offset_provider: OffsetProvider, offset_tag: str) -> OffsetProviderElem:
    """
    Get the `OffsetProviderElem` or `NeighborTableType` for the given `offset` string.

    Note: All accesses of `OffsetProvider` or `TableTypes` should go through this function.
    """
    # TODO(havogt): Once we have a custom class for `OffsetProvider`, we can absorb this functionality into it.
    if offset_tag not in offset_provider:
        raise KeyError(f"Offset '{offset_tag}' not found in offset provider.")
    return offset_provider[offset_tag]  # TODO return a valid dimension


get_offset_type: Callable[[TableTypes, str], connectivities.NeighborTableType] = get_offset  # type: ignore[assignment] # overload not possible since OffsetProvider and TableTypes overlap


def has_offset(offset_provider: OffsetProvider | TableTypes, offset_tag: str) -> bool:
    """Determine if offset provider has an element for the given offset tag."""
    try:
        get_offset(offset_provider, offset_tag)  # type: ignore[arg-type]  # implementation is shared with `get_offset_type`, no need to duplicate the function
    except KeyError:
        return False
    return True


def hash_offset_provider_items_by_id(offset_provider: OffsetProvider) -> int:
    """
    Compute hash of an offset provider on the tuples of key and value id.

    This function is unsafe since it uses the `id` of the values in the
    offset provider, which could generate different hashes for two
    offset providers that are semantically equal. It additionally relies
    on the ordering of the items in the mapping, which could also lead to
    different hashes for semantically equal offset providers.
    """
    return hash(tuple((k, id(v)) for k, v in offset_provider.items()))
