# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Optional, TypeAlias, TypeGuard, TypeVar, cast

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


def _dimension_tag_key(key: str | dimensions.Dimension | dimensions.DimensionDefinition) -> str:
    """
    Normalize a key of a string-keyed configuration mapping that may name a dimension.

    A dimension class or definition becomes its tag; a string is kept as is.
    """
    if isinstance(key, (dimensions.DimensionMeta, dimensions.DimensionDefinition)):
        return dimensions.dimension_definition(key).tag
    if not isinstance(key, str):
        raise TypeError(f"Expected a string or a dimension as key, got '{key!r}'.")
    return key


_V = TypeVar("_V")


def normalize_symbolic_domain_sizes(
    sizes: Optional[Mapping[Any, _V]],
) -> Optional[dict[str, _V]]:
    """
    Key `symbolic_domain_sizes` by dimension tag; dimension classes and definitions are accepted.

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
    declarations: Iterable[
        type[connectivities.NeighborConnectivity] | connectivities.ConnectivityRef
    ] = (),
) -> TableTypes:
    """
    The types of an offset provider's tables, under the same keys.

    A table bound under the `offset_tag` of one of the `declarations` is checked
    against it (`check_neighbor_table`) and typed by it; every other table is typed by its
    structure (see `NeighborTableType`). A table cannot name its declaration, so only a caller
    that knows the declarations -- the frontend, for those a program references -- can bind
    them.

    Tables over one local dimension are checked to have the same neighbor structure, with or
    without declarations (see `check_shared_local_dimensions`).

    Raises:
        ValueError: If a table does not match its declaration, if the declarations disagree
            (see `_declarations_by_offset_tag`), or if tables over one local dimension do.
    """
    declared = _declarations_by_offset_tag(declarations)
    result: dict[dimensions.Tag, Any] = {}
    for key, value in offset_provider.items():
        table_type: Any
        if isinstance(value, connectivities.NeighborTableType):
            table_type = value
        elif connectivities.is_neighbor_table(value):
            table_type = connectivities.neighbor_table_type(value)
        elif isinstance(value, connectivities.Connectivity):
            table_type = value.__gt_type__()
        else:
            table_type = value
        if (ref := declared.get(key)) is not None:
            table_type = connectivities.check_neighbor_table(ref, table_type)
        result[key] = table_type
    check_shared_local_dimensions(result)
    return cast(TableTypes, result)


def _neighbor_structure(
    value: Any,
) -> Optional[tuple[dimensions.DimensionDefinition, dimensions.DimensionDefinition, int, bool]]:
    """The local dimension, domain, neighbor count and skip flag of a table or its type."""
    if isinstance(value, connectivities.NeighborTableType):
        return value.domain[1], value.domain[0], value.max_neighbors, value.has_skip_values
    if connectivities.is_neighbor_table(value):
        domain, local = value.domain.dims
        return (
            dimensions.dimension_definition(local),
            dimensions.dimension_definition(domain),
            len(value.domain.ranges[1]),
            value.skip_value is not None,
        )
    return None


def check_shared_local_dimensions(
    offset_provider: OffsetProvider | TableTypes, local_dim: Optional[dimensions.Tag] = None
) -> None:
    """
    Check that the tables over one local dimension have the same neighbor structure.

    Neighbor reductions and sparse fields know only their local dimension, and take the neighbor
    count and the skip values from any table over it (see `connectivity_key_over`). So all tables
    over a local dimension -- those of a connectivity and of the connectivities sharing its local
    dimension -- must have the same domain, the same number of neighbors per element and, all or
    none of them, skip values. Where the skip values are is not checked: that needs the tables'
    data.

    Args:
        offset_provider: The tables, or their types.
        local_dim: The tag of the only local dimension to check, or `None` for all of them.

    Raises:
        ValueError: On the first two tables over one local dimension that disagree.
    """
    seen: dict[dimensions.DimensionDefinition, tuple[str, tuple[Any, ...]]] = {}
    for key, value in offset_provider.items():
        if (structure := _neighbor_structure(value)) is None:
            continue
        local, *rest = structure
        if local_dim is not None and local.tag != local_dim:
            continue
        if (first := seen.setdefault(local, (key, tuple(rest)))) == (key, tuple(rest)):
            continue
        other_key, (other_domain, other_count, other_skips) = first
        domain, count, skips = rest
        if domain != other_domain:
            reason = f"have the domains '{other_domain}' and '{domain}'"
        elif count != other_count:
            reason = f"have {other_count} and {count} neighbors per element"
        elif skips != other_skips:
            with_skips, without = (other_key, key) if other_skips else (key, other_key)
            reason = (
                f"only the one under '{with_skips}' has skip values, not the one under '{without}'"
            )
        else:
            continue
        raise ValueError(
            f"The tables bound under '{other_key}' and '{key}' are both over the local dimension"
            f" '{local}', but {reason}. Connectivities sharing a local dimension must have the"
            " same neighbor structure: reductions and sparse fields over it take the neighbor"
            " count and skip values from any of them."
        )


def _declarations_by_offset_tag(
    declarations: Iterable[
        type[connectivities.NeighborConnectivity] | connectivities.ConnectivityRef
    ],
) -> dict[dimensions.Tag, connectivities.ConnectivityRef]:
    """
    Key the declarations by their `offset_tag`, checking that they agree.

    Two different declarations under one offset tag (e.g. a connectivity and its redefinition
    with other counts) cannot both be bound. Declarations over one local dimension must have one
    domain and, where they declare them, the same neighbor counts: reductions and sparse fields
    know only the local dimension, and take the neighbor structure from any table over it (see
    `connectivity_key_over`). A local dimension does not know which connectivities declare it,
    so this is checked here, for the declarations given, and not when they are declared.
    """
    by_offset_tag: dict[dimensions.Tag, connectivities.ConnectivityRef] = {}
    by_local: dict[dimensions.DimensionDefinition, list[connectivities.ConnectivityRef]] = {}
    for connectivity in declarations:
        ref = connectivities.connectivity_ref(connectivity)
        if (other := by_offset_tag.get(ref.offset_tag)) is not None:
            if other != ref:
                raise ValueError(
                    f"Two different declarations of '{ref.qualname}' are bound under the offset"
                    f" tag '{ref.offset_tag}': {other!r} and {ref!r}, with other dimensions or"
                    " counts."
                )
            continue  # the same declaration, given twice
        by_offset_tag[ref.offset_tag] = ref
        sharing = by_local.setdefault(ref.local, [])
        for other in sharing:
            if other.domain != ref.domain:
                raise ValueError(
                    f"'{ref.qualname}' and '{other.qualname}' share the local dimension"
                    f" '{ref.local}', but have the domains '{ref.domain}' and '{other.domain}'."
                )
            for name in ("max_neighbors", "min_neighbors"):
                count, other_count = getattr(ref, name), getattr(other, name)
                if count is not None and other_count is not None and count != other_count:
                    raise ValueError(
                        f"'{ref.qualname}' and '{other.qualname}' share the local dimension"
                        f" '{ref.local}', but declare {name}={count} and {name}={other_count}."
                    )
        sharing.append(ref)
    return by_offset_tag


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


def connectivity_key_over(
    offset_provider: OffsetProvider | TableTypes,
    local_dim: dimensions.Dimension | dimensions.DimensionDefinition | dimensions.Tag,
) -> str:
    """
    The key of a bound table whose local dimension is `local_dim` (a dimension, its definition or
    a tag).

    Neighbor reductions and sparse fields know only their local dimension, and take the neighbor
    count and the skip values from a table over it. That is the table keyed by the local
    dimension's tag, i.e. that of the connectivity declaring it, if bound. Otherwise it is one of
    the tables of connectivities *sharing* the local dimension (see `NeighborConnectivity`), each
    keyed by its own tag; the smallest key is taken, so the choice does not depend on the order
    of the provider. Connectivities sharing a local dimension have the same neighbor structure,
    so which one does not matter.

    The search is structural, on the local dimension of each table, and needs no declaration.
    It checks that the tables over `local_dim` agree (see `check_shared_local_dimensions`), which
    is also how embedded execution, which never types its offset provider, notices tables that
    do not.

    Raises:
        KeyError: If no bound table has `local_dim` as its local dimension.
        ValueError: If the tables over `local_dim` disagree.
    """
    local_definition = (
        None if isinstance(local_dim, str) else dimensions.dimension_definition(local_dim)
    )
    local_tag = local_dim if local_definition is None else local_definition.tag
    assert isinstance(local_tag, str)
    check_shared_local_dimensions(offset_provider, local_tag)
    if local_tag in offset_provider:
        return local_tag
    candidates = [
        key
        for key, value in offset_provider.items()
        if (table_local := _local_dimension_of_table(value)) is not None
        # NOTE: by definition where there is one; the iterator-embedded sparse lists know only
        # the tag
        and (
            table_local == local_definition
            if local_definition is not None
            else table_local.tag == local_tag
        )
    ]
    if not candidates:
        raise KeyError(
            f"No connectivity over the local dimension '{local_tag}' is bound in the offset"
            f" provider, which has {sorted(map(str, offset_provider))}."
        )
    return min(candidates)


def _local_dimension_of_table(value: Any) -> Optional[dimensions.DimensionDefinition]:
    if isinstance(value, connectivities.NeighborTableType):
        return value.domain[1]
    if connectivities.is_neighbor_table(value):
        return dimensions.dimension_definition(value.domain.dims[1])
    return None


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
