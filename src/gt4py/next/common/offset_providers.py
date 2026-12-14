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


OffsetProviderTypeElem: TypeAlias = connectivities.NeighborConnectivityType


# Note: `OffsetProvider` and `OffsetProviderType` should not be accessed directly,
# use the `get_offset` and `get_offset_type` functions instead.
OffsetProvider: TypeAlias = Mapping[dimensions.Tag, OffsetProviderElem]


OffsetProviderType: TypeAlias = Mapping[dimensions.Tag, OffsetProviderTypeElem]


def is_offset_provider(obj: Any) -> TypeGuard[OffsetProvider]:
    if not isinstance(obj, Mapping):
        return False
    return all(isinstance(el, OffsetProviderElem) for el in obj.values())


def is_offset_provider_type(obj: Any) -> TypeGuard[OffsetProviderType]:
    if not isinstance(obj, Mapping):
        return False
    return all(isinstance(el, OffsetProviderTypeElem) for el in obj.values())


def _is_dimension_tag(tag: str) -> bool:
    """Tell whether `tag` has the shape of a dimension tag: `module:qualname`, or `Owner[base tag]`."""
    if (parts := dimensions.split_parametrized_tag(tag)) is not None:
        return all(_is_dimension_tag(part) for part in parts)
    module, sep, qualname = tag.partition(":")
    return bool(sep and module and qualname and ":" not in qualname and not set("[]") & set(tag))


def _dimension_tag_key(key: str | type[dimensions.Dimension]) -> str:
    """
    Normalize a key of a string-keyed configuration mapping that may name a dimension.

    A dimension becomes its tag; a string is kept as is.
    """
    if isinstance(key, dimensions.DimensionMeta):
        return key.tag
    if not isinstance(key, str):
        raise TypeError(f"Expected a string or a dimension as key, got '{key!r}'.")
    return key


_V = TypeVar("_V")


def normalize_symbolic_domain_sizes(
    sizes: Optional[Mapping[str | type[dimensions.Dimension], _V]],
) -> Optional[dict[str, _V]]:
    """
    Key `symbolic_domain_sizes` by dimension tag; a dimension class is accepted in place of its tag.

    Every key must name a dimension, so a string that is not a tag (`module:qualname`, e.g. a bare
    name like `"Cell"`, or one with an empty part or a second colon) could never match and is
    rejected rather than silently ignored.

    Args:
        sizes: The sizes, keyed by dimension class or tag, or `None`.

    Returns:
        The sizes keyed by tag, or `None` if `sizes` is `None`.

    Raises:
        TypeError: If a key is neither a string nor a dimension class.
        ValueError: If a key is a string that is not a dimension tag.
    """
    if sizes is None:
        return None
    result: dict[str, _V] = {}
    for key, value in sizes.items():
        tag = _dimension_tag_key(key)
        if not _is_dimension_tag(tag):
            raise ValueError(
                f"'symbolic_domain_sizes' key '{tag}' is not a dimension tag ('module:qualname')"
                " and would never match; use the dimension class as the key."
            )
        result[tag] = value
    return result


def offset_provider_to_type(
    offset_provider: OffsetProvider | OffsetProviderType,
) -> OffsetProviderType:
    return {
        k: v.__gt_type__() if isinstance(v, connectivities.Connectivity) else v
        for k, v in offset_provider.items()
    }


def get_offset(offset_provider: OffsetProvider, offset_tag: str) -> OffsetProviderElem:
    """
    Get the `OffsetProviderElem` or `OffsetProviderTypeElem` for the given `offset` string.

    Note: All accesses of `OffsetProvider` or `OffsetProviderType` should go through this function.
    """
    # TODO(havogt): Once we have a custom class for `OffsetProvider`, we can absorb this functionality into it.
    if offset_tag not in offset_provider:
        raise KeyError(f"Offset '{offset_tag}' not found in offset provider.")
    return offset_provider[offset_tag]  # TODO return a valid dimension


get_offset_type: Callable[[OffsetProviderType, str], OffsetProviderTypeElem] = get_offset  # type: ignore[assignment] # overload not possible since OffsetProvider and OffsetProviderType overlap


def has_offset(offset_provider: OffsetProvider | OffsetProviderType, offset_tag: str) -> bool:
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
