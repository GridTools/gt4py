# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Final, Optional, TypeAlias, TypeGuard, TypeVar, cast, overload

from gt4py.next.common import connectivities, dimensions


OffsetProviderElem: TypeAlias = connectivities.NeighborTable


# Note: `OffsetProvider` and `TableTypes` should not be accessed directly,
# use the `get_offset` and `get_offset_type` functions instead.
#: Neighbor tables keyed by the connectivities' offset tags, which is how the IR names them.
OffsetProvider: TypeAlias = Mapping[dimensions.Tag, OffsetProviderElem]


#: The types of an offset provider's tables, under the same keys: what transformations and code
#: generation see instead of the tables (ADR 0019).
TableTypes: TypeAlias = Mapping[dimensions.Tag, connectivities.NeighborTableType]


#: An offset provider as users write it: keyed by `NeighborConnectivity` declarations
#: (`{V2E: v2e_table}`), or by offset tags at the IR level. The entry points of programs and field
#: operators normalize it to an `OffsetProvider` (see `as_tag_keyed_offset_provider`), so
#: everything below them sees tags only.
#: NOTE: `Any` keys, since `Mapping` is invariant in its key type: a provider keyed by
#: declarations is not a `Mapping[type[NeighborConnectivity] | Tag, ...]`. The keys are checked at
#: run time instead.
OffsetProviderLike: TypeAlias = Mapping[Any, OffsetProviderElem]
#: `TableTypes` as users write them, keyed like an `OffsetProviderLike`: for ahead-of-time
#: compilation without the tables.
TableTypesLike: TypeAlias = Mapping[Any, connectivities.NeighborTableType]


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


@overload
def as_tag_keyed_offset_provider(
    offset_provider: OffsetProviderLike, *, strict: bool = True
) -> OffsetProvider: ...
@overload
def as_tag_keyed_offset_provider(
    offset_provider: TableTypesLike, *, strict: bool = True
) -> TableTypes: ...
def as_tag_keyed_offset_provider(
    offset_provider: OffsetProviderLike | TableTypesLike, *, strict: bool = True
) -> OffsetProvider | TableTypes:
    """
    Key an offset provider by offset tags, the form the IR and the backends use.

    A `NeighborConnectivity` key becomes its `offset_tag`, and its table (or the table's type) is
    checked against it (`check_neighbor_table`). The tables over one local dimension are then
    checked to have the same neighbor structure (`check_shared_local_dimensions`), and the
    declarations to agree with each other. None of this reads the tables' data, so it can run on
    tables traced by `jax.jit` or `torch.compile` (ADR 0029); comparing where the skip values
    are needs the data, and is left to `check_shared_skip_positions`, where a program is
    compiled. A provider with the same declarations and tables as one checked before is not
    checked again (see `_CHECKED_OFFSET_PROVIDERS`).

    Args:
        offset_provider: The tables, or their types, keyed by declarations, or, if not `strict`,
            also by offset tags.
        strict: Reject string keys. The user entry points are strict: a provider is keyed by
            the declarations, which is what lets its tables be checked; a string such as `"V2E"`
            is the spelling of the removed `FieldOffset`, and an offset tag cannot be checked,
            since nothing is resolved from a tag. The hooks that take providers for
            hand-written IR are not strict: a string key is taken as an offset tag already,
            and its table is not checked against a declaration.

    Returns:
        `offset_provider` itself if every key is a string (and not `strict`), else a new mapping
        keyed by tags.

    Raises:
        TypeError: For a key that is a dimension (e.g. `V2E.Local`), neither a declaration nor a
            string, or, if `strict`, a string.
        ValueError: If two keys have the same offset tag, if a table does not match its
            declaration, or if declarations or tables over one local dimension disagree.
    """
    if not strict and all(isinstance(key, str) for key in offset_provider):
        return offset_provider
    result: dict[dimensions.Tag, Any] = {}
    #: Flat `key, table` pairs identifying the provider for `_CHECKED_OFFSET_PROVIDERS`: a
    #: declaration by the id of its ref, which is interned and never freed, so the id names one
    #: declaration (a redefined one with other dimensions or counts has another ref); a table by
    #: its id, or a table type by itself. Only ints and strings, so hashing it stays cheap.
    memo_items: list[Any] = []
    #: The tables (not their types) in `memo_items`, to check that a remembered id is still theirs
    tables: list[Any] = []
    declared = False
    for key, value in offset_provider.items():
        if isinstance(key, str):
            if strict:
                raise TypeError(_invalid_key_message(key))
            tag = key
            memo_items.append(key)
        elif isinstance(key, connectivities.ConnectivityMeta):
            # NOTE: `_ref_or_none` first, as this runs per entry on every call; `connectivity_ref`
            # raises for the bare `NeighborConnectivity`, which has no ref
            ref = key._ref_or_none() or connectivities.connectivity_ref(
                cast(type[connectivities.NeighborConnectivity], key)
            )
            tag = ref.offset_tag
            memo_items.append(id(ref))
            declared = True
        else:
            raise TypeError(_invalid_key_message(key))
        if tag in result:
            raise ValueError(
                f"The offset provider binds two tables under the offset tag '{tag}', the second"
                f" one under the key '{key!r}'."
            )
        result[tag] = value
        if isinstance(value, connectivities.NeighborTableType):
            memo_items.append(value)
        else:
            memo_items.append(id(value))
            tables.append(value)
    if not declared:
        return offset_provider
    _check_bound_tables(offset_provider, tuple(memo_items), tables)
    return result


def _invalid_key_message(key: Any) -> str:
    if isinstance(key, (dimensions.DimensionMeta, dimensions.DimensionDefinition)):
        what = (
            "a local dimension"
            if dimensions.dimension_definition(cast(dimensions.Dimension, key)).kind
            is dimensions.DimensionKind.LOCAL
            else "a dimension"
        )
        return (
            f"Invalid offset-provider key '{key}': it is {what}. Offset providers are keyed by"
            " the 'NeighborConnectivity' declarations, e.g. '{V2E: v2e_table}', not by their"
            " local dimensions."
        )
    if isinstance(key, str):
        return (
            f"Invalid offset-provider key {key!r}: offset providers are keyed by the"
            " 'NeighborConnectivity' declarations, e.g. '{V2E: v2e_table}', not by names or"
            " tags. A name such as 'V2E' is the spelling of the removed 'FieldOffset' (see"
            " ADR 0031)."
        )
    return (
        f"Invalid offset-provider key '{key!r}': offset providers are keyed by the"
        " 'NeighborConnectivity' declarations, e.g. '{V2E: v2e_table}'."
    )


#: The offset providers that passed `_check_bound_tables`, keyed as `as_tag_keyed_offset_provider`
#: identifies them (`memo_items`). The value has weak references to their tables, so a hit is
#: taken only if each id is still the same live table: a table freed and replaced by another one
#: at the same address is checked anew. It holds no tables, so it keeps nothing alive, nor
#: anything of a trace (ADR 0029). Bounded, first in first out. Read without a lock (a single
#: `dict.get`); written under `_CHECKED_LOCK`.
_CHECKED_OFFSET_PROVIDERS: Final[dict[tuple[Any, ...], tuple[weakref.ref, ...]]] = {}
_CHECKED_OFFSET_PROVIDERS_MAX: Final = 256
_CHECKED_LOCK: Final = threading.Lock()


def _check_bound_tables(
    offset_provider: OffsetProviderLike | TableTypesLike,
    memo_key: tuple[Any, ...],
    tables: list[Any],
) -> None:
    """Check the tables of a provider keyed (also) by declarations; see `as_tag_keyed_...`."""
    try:
        known = _CHECKED_OFFSET_PROVIDERS.get(memo_key)
    except TypeError:  # an unhashable table type: not remembered
        known, memo_key = None, ()
    if (
        known is not None
        and len(known) == len(tables)
        and all(ref() is table for ref, table in zip(known, tables))
    ):
        return

    declarations = [
        cast(type[connectivities.NeighborConnectivity], key)
        for key in offset_provider
        if isinstance(key, connectivities.ConnectivityMeta)
    ]
    _declarations_by_offset_tag(declarations)
    tag_keyed: dict[dimensions.Tag, Any] = {}
    for key, value in offset_provider.items():
        if isinstance(key, connectivities.ConnectivityMeta):
            value = connectivities.check_neighbor_table(
                cast(type[connectivities.NeighborConnectivity], key), value
            )
            tag_keyed[key.offset_tag] = value
        else:
            tag_keyed[key] = value
    check_shared_local_dimensions(tag_keyed)

    if not memo_key:
        return
    try:
        refs = tuple(weakref.ref(table) for table in tables)
    except TypeError:  # a table that cannot be weakly referenced: not remembered
        return
    with _CHECKED_LOCK:
        _CHECKED_OFFSET_PROVIDERS[memo_key] = refs
        while len(_CHECKED_OFFSET_PROVIDERS) > _CHECKED_OFFSET_PROVIDERS_MAX:
            del _CHECKED_OFFSET_PROVIDERS[next(iter(_CHECKED_OFFSET_PROVIDERS))]


def check_shared_skip_positions(offset_provider: OffsetProvider | TableTypes) -> None:
    """
    Check that the tables over one local dimension have their skip values at the same positions.

    Reductions and sparse fields over a local dimension take the skip values from any table over
    it (see `connectivity_key_over`), so the tables of connectivities sharing a local dimension
    must not only have the same neighbor structure (see `check_shared_local_dimensions`), but
    also skip values at the same positions. That needs the tables' data, which this reads: it is
    called where a program is compiled, not on every call, and never on traced tables (ADR 0029).
    Table types, and tables without skip values, are not compared.

    Raises:
        ValueError: On the first two tables over one local dimension that disagree.
    """
    by_local: dict[
        dimensions.DimensionDefinition, tuple[str, connectivities.NeighborTable, Any]
    ] = {}
    for key, table in offset_provider.items():
        if not connectivities.is_neighbor_table(table) or table.skip_value is None:
            continue
        local = dimensions.dimension_definition(table.domain.dims[1])
        is_skip = table.ndarray == table.skip_value
        if (first := by_local.setdefault(local, (key, table, is_skip)))[0] == key:
            continue
        first_key, first_table, first_is_skip = first
        if first_table.ndarray.shape != table.ndarray.shape:
            raise ValueError(
                f"The tables bound under '{first_key}' and '{key}' are both over the local"
                f" dimension '{local}', but have the shapes {tuple(first_table.ndarray.shape)}"
                f" and {tuple(table.ndarray.shape)}. Connectivities sharing a local dimension"
                " must have the same domain and the same neighbor structure: reductions and"
                " sparse fields over it take the skip values from any of them."
            )
        # NOTE: compared where the tables live, without copying device arrays to the host
        if not bool((first_is_skip == is_skip).all()):
            raise ValueError(
                f"The tables bound under '{first_key}' and '{key}' are both over the local"
                f" dimension '{local}', but have skip values at different positions."
                " Connectivities sharing a local dimension must have the same neighbor"
                " structure: reductions and sparse fields over it take the skip values from any"
                " of them."
            )


def get_offset(offset_provider: OffsetProvider, offset_tag: str) -> OffsetProviderElem:
    """
    Get the `OffsetProviderElem` or `NeighborTableType` for the given `offset` string.

    Note: All accesses of `OffsetProvider` or `TableTypes` should go through this function.
    """
    # TODO(havogt): Once we have a custom class for `OffsetProvider`, we can absorb this functionality into it.
    if offset_tag not in offset_provider:
        raise KeyError(
            f"Offset '{offset_tag}' not found in the offset provider, which has"
            f" {sorted(map(str, offset_provider))}. Offset providers are keyed by the"
            " 'NeighborConnectivity' declarations, e.g. '{V2E: v2e_table}'."
        )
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
