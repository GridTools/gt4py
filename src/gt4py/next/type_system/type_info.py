# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import functools
import itertools
import types
from collections.abc import Callable, Collection, Iterable, Iterator
from typing import Any, Final, Literal, Sequence, Type, TypeGuard, TypeVar, overload

import numpy as np
import typing_extensions

from gt4py._core import definitions as core_defs
from gt4py.eve import utils
from gt4py.next import common, utils as next_utils
from gt4py.next.iterator.type_system import type_specifications as it_ts
from gt4py.next.type_system import type_specifications as ts


def _number_to_ordinal_number(number: int) -> str:
    """
    Convert number into ordinal number.

    >>> for i in range(0, 5):
    ...     print(_number_to_ordinal_number(i))
    0th
    1st
    2nd
    3rd
    4th
    """
    number_as_string = str(number)
    if len(number_as_string) > 1 and number_as_string[-2] == "1":
        return number_as_string + "th"
    last_digit = number_as_string[-1]
    if last_digit == "1":
        return number_as_string + "st"
    if last_digit == "2":
        return number_as_string + "nd"
    if last_digit == "3":
        return number_as_string + "rd"
    return number_as_string + "th"


def is_concrete(symbol_type: ts.TypeSpec) -> TypeGuard[ts.TypeSpec]:
    """Figure out if the foast type is completely deduced."""
    if isinstance(symbol_type, ts.DeferredType):
        return False
    elif isinstance(symbol_type, ts.TypeSpec):
        return True
    return False


def type_class(symbol_type: ts.TypeSpec) -> Type[ts.TypeSpec]:
    """
    Determine which class should be used to create a compatible concrete type.

    Examples:
        >>> type_class(ts.DeferredType(constraint=ts.ScalarType)).__name__
        'ScalarType'

        >>> type_class(ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.BOOL))).__name__
        'FieldType'

        >>> type_class(ts.TupleType(types=[])).__name__
        'TupleType'
    """
    if isinstance(symbol_type, ts.DeferredType):
        constraint = symbol_type.constraint
        if constraint is None:
            raise ValueError(f"No type information available for '{symbol_type}'.")
        elif isinstance(constraint, tuple):
            raise ValueError(f"Not sufficient type information available for '{symbol_type}'.")
        return constraint
    if isinstance(symbol_type, ts.TypeSpec):
        return symbol_type.__class__
    raise ValueError(
        f"Invalid type for TypeInfo: requires '{ts.TypeSpec}', got '{type(symbol_type)}'."
    )


class VarLenTupleElementKey:
    """Path key of the representative element of a `VarLenTupleType` in type traversals."""

    def __repr__(self) -> str:
        return "VAR_LENGTH_TUPLE_ELEMENT"


#: Type traversals (`tree_map_type`, `primitive_constituents`) visit a `VarLenTupleType` as
#: a single representative element (its `element_type`), addressed by this sentinel
#: instead of a position.
VAR_LENGTH_TUPLE_ELEMENT: Final = VarLenTupleElementKey()


@overload
def primitive_constituents(
    symbol_type: ts.TypeSpec, with_path_arg: Literal[False] = False
) -> utils.XIterable[ts.TypeSpec]: ...


@overload
def primitive_constituents(
    symbol_type: ts.TypeSpec, with_path_arg: Literal[True]
) -> utils.XIterable[tuple[ts.TypeSpec, tuple[int | VarLenTupleElementKey, ...]]]: ...


def primitive_constituents(
    symbol_type: ts.TypeSpec, with_path_arg: bool = False
) -> (
    utils.XIterable[ts.TypeSpec]
    | utils.XIterable[tuple[ts.TypeSpec, tuple[int | VarLenTupleElementKey, ...]]]
):
    """
    Return the primitive types contained in a composite type.

    A `VarLenTupleType` is traversed as its single representative element, addressed by
    `VAR_LENGTH_TUPLE_ELEMENT` in paths.

    >>> from gt4py.next import common
    >>> I = common.Dimension(value="I")
    >>> int_type = ts.ScalarType(kind=ts.ScalarKind.INT64)
    >>> field_type = ts.FieldType(dims=[I], dtype=int_type)

    >>> tuple_type = ts.TupleType(types=[int_type, field_type])
    >>> primitive_constituents(tuple_type).to_list()  # doctest: +ELLIPSIS
    [ScalarType(...), FieldType(...)]

    >>> nested_tuple = ts.TupleType(types=[field_type, tuple_type])
    >>> primitive_constituents(nested_tuple).to_list()  # doctest: +ELLIPSIS
    [FieldType(...), ScalarType(...), FieldType(...)]
    """

    def constituents_yielder(
        symbol_type: ts.TypeSpec, path: tuple[int | VarLenTupleElementKey, ...]
    ) -> (
        Iterator[ts.TypeSpec]
        | Iterator[tuple[ts.TypeSpec, tuple[int | VarLenTupleElementKey, ...]]]
    ):
        if isinstance(symbol_type, ts.VarLenTupleType):
            yield from constituents_yielder(
                symbol_type.element_type, (*path, VAR_LENGTH_TUPLE_ELEMENT)
            )
        elif isinstance(symbol_type, ts.FIXED_LENGTH_COLLECTION_TYPE_SPECS):
            for i, el_type in enumerate(symbol_type.types):
                yield from constituents_yielder(el_type, (*path, i))
        else:
            if with_path_arg:
                yield (symbol_type, path)
            else:
                yield symbol_type

    return utils.xiter(constituents_yielder(symbol_type, ()))  # type: ignore[return-value] # why resolved to XIterable[object]?


_T = TypeVar("_T")
_C = TypeVar("_C")


def _tree_map_type_collection_elements(value: ts.TypeSpec) -> Iterable[ts.TypeSpec]:
    if isinstance(value, ts.VarLenTupleType):
        return (value.element_type,)
    assert isinstance(value, ts.FIXED_LENGTH_COLLECTION_TYPE_SPECS)
    return value.types


def _tree_map_type_collection_keys(value: ts.TypeSpec) -> Iterable[Any]:
    if isinstance(value, ts.VarLenTupleType):
        return (VAR_LENGTH_TUPLE_ELEMENT,)
    return itertools.count()


def element_type_from_collection_by_path(
    type_: ts.TypeSpec, path: Iterable[int | VarLenTupleElementKey]
) -> ts.TypeSpec:
    """
    Get the element type of a (nested) collection type by following `path`.

    Since the elements of a variable-length tuple all have the same type, any index into
    one gives its element type, and conversely `VAR_LENGTH_TUPLE_ELEMENT` indexes into a
    fixed-length collection of equal element types.

    Args:
        type_: The (possibly nested) collection type to index into.
        path: The indices to follow, outermost first. Each is an integer position or
            `VAR_LENGTH_TUPLE_ELEMENT`.

    Returns:
        The type found at `path`; `type_` itself for an empty path.

    Raises:
        IndexError: If `path` does not exist in `type_`: an index is out of range, a
            non-collection type is indexed, or `VAR_LENGTH_TUPLE_ELEMENT` indexes a
            fixed-length collection whose element types differ.

    Examples:
        >>> int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
        >>> var_len_tuple = ts.VarLenTupleType(element_type=int_type)
        >>> element_type_from_collection_by_path(
        ...     ts.TupleType(types=[var_len_tuple, int_type]), (0, 3)
        ... )
        ScalarType(kind=<ScalarKind.INT32: 6>, shape=None)
    """
    for idx in path:
        if isinstance(type_, ts.VarLenTupleType):
            type_ = type_.element_type
        elif isinstance(type_, ts.FIXED_LENGTH_COLLECTION_TYPE_SPECS):
            if isinstance(idx, VarLenTupleElementKey):
                if not all(el == type_.types[0] for el in type_.types):
                    raise IndexError(
                        f"All elements of '{type_}' must be equal to address its "
                        "(representative) element."
                    )
                idx = 0
            try:
                type_ = type_.types[idx]
            except IndexError:
                raise IndexError(f"Index '{idx}' does not exist in '{type_}'.") from None
        else:
            raise IndexError(f"Can not index into '{type_}'.")
    return type_


def tree_map_type_constructor(
    value: ts.CollectionTypeSpecT,
    elems: Iterable[ts.DataType | ts.DimensionType | ts.DeferredType],
) -> ts.CollectionTypeSpecT:
    if isinstance(value, ts.VarLenTupleType):
        (element_type,) = elems
        assert isinstance(element_type, (ts.DataType, ts.DeferredType))
        # mypy checks the body against each `CollectionTypeSpecT` constraint separately and
        # does not understand that this branch is only taken for the `VarLenTupleType` one
        return ts.VarLenTupleType(element_type=element_type)  # type: ignore[return-value]
    return (
        ts.NamedCollectionType(
            keys=value.keys, original_python_type=value.original_python_type, types=list(elems)
        )
        if isinstance(value, ts.NamedCollectionType)
        else ts.TupleType(types=list(elems))  # type: ignore[return-value]
    )


@overload
def tree_map_type(
    fun: Callable[..., _T], *, with_path_arg: bool = ..., unpack: bool = ...
) -> Callable[..., _T | ts.CollectionTypeSpec]: ...


@overload
def tree_map_type(
    fun: Callable[..., _T],
    *,
    result_collection_constructor: Callable[..., _C],
    with_path_arg: bool = ...,
    unpack: bool = ...,
) -> Callable[..., _T | _C]: ...


@overload
def tree_map_type(
    *,
    result_collection_constructor: Callable[..., Any] = ...,
    with_path_arg: bool = ...,
    unpack: bool = ...,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...


def tree_map_type(
    fun: Callable[..., _T] | None = None,
    *,
    result_collection_constructor: Callable[..., Any] = tree_map_type_constructor,
    with_path_arg: bool = False,
    unpack: bool = False,
) -> Callable[..., Any]:
    """
    `tree_map` specialized for collection type specs, see `gt4py.next.utils.tree_map`.

    Can be used directly or as a (possibly parametrized) decorator. By default the result
    collection is of the same kind as the traversed collection type spec.
    """
    if fun is None:
        return functools.partial(
            tree_map_type,
            result_collection_constructor=result_collection_constructor,
            with_path_arg=with_path_arg,
            unpack=unpack,
        )
    return next_utils.tree_map(
        fun,
        collection_type=ts.COLLECTION_TYPE_SPECS,
        collection_elements=_tree_map_type_collection_elements,
        collection_keys=_tree_map_type_collection_keys,
        result_collection_constructor=result_collection_constructor,
        with_path_arg=with_path_arg,
        unpack=unpack,
    )


def extract_dtype(symbol_type: ts.TypeSpec) -> ts.ScalarType | ts.ListType:
    """
    Extract the data type from ``symbol_type`` if it is either `FieldType` or `ScalarType`.

    Raise an error if no dtype can be found or the result would be ambiguous.

    Examples:
        >>> print(extract_dtype(ts.ScalarType(kind=ts.ScalarKind.FLOAT64)))
        float64

        >>> print(
        ...     extract_dtype(ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.BOOL)))
        ... )
        bool
    """
    match symbol_type:
        case ts.FieldType(dtype=dtype):
            return dtype
        case ts.ScalarType() as dtype:
            return dtype
    raise ValueError(f"Can not unambiguosly extract data type from '{symbol_type}'.")


def _scalar_kinds(scalar_types: tuple[type, ...]) -> frozenset[ts.ScalarKind]:
    # Derived from the canonical scalar-type tuples in `gt4py._core.definitions` so the two
    # stay in sync; the `int`/`float` builtins collapse onto their fixed-width kind.
    return frozenset(ts.ScalarKind[np.dtype(t).name.upper()] for t in scalar_types)


_FLOATING_POINT_KINDS: Final[frozenset[ts.ScalarKind]] = _scalar_kinds(core_defs.FLOAT_TYPES)
_INTEGRAL_KINDS: Final[frozenset[ts.ScalarKind]] = _scalar_kinds(core_defs.INTEGRAL_TYPES)


def _is_field_or_scalar_of_kind(symbol_type: ts.TypeSpec, kinds: Collection[ts.ScalarKind]) -> bool:
    """Check if ``symbol_type`` is a scalar or a field whose dtype kind is in ``kinds``."""
    if not isinstance(symbol_type, (ts.ScalarType, ts.FieldType)):
        return False
    dtype = extract_dtype(symbol_type)
    return isinstance(dtype, ts.ScalarType) and dtype.kind in kinds


def is_floating_point(symbol_type: ts.TypeSpec) -> bool:
    """
    Check if the dtype of ``symbol_type`` is a floating point type.

    Examples:
        >>> is_floating_point(ts.ScalarType(kind=ts.ScalarKind.FLOAT64))
        True
        >>> is_floating_point(ts.ScalarType(kind=ts.ScalarKind.FLOAT32))
        True
        >>> is_floating_point(ts.ScalarType(kind=ts.ScalarKind.INT32))
        False
        >>> is_floating_point(
        ...     ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32))
        ... )
        True
    """
    return _is_field_or_scalar_of_kind(symbol_type, _FLOATING_POINT_KINDS)


def is_integral_scalar(symbol_type: ts.TypeSpec) -> bool:
    """
    Check if ``symbol_type`` is an integral scalar (rejecting fields).

    Examples:
        >>> is_integral_scalar(ts.ScalarType(kind=ts.ScalarKind.INT32))
        True
        >>> is_integral_scalar(ts.ScalarType(kind=ts.ScalarKind.UINT64))
        True
        >>> is_integral_scalar(ts.ScalarType(kind=ts.ScalarKind.FLOAT32))
        False
        >>> is_integral_scalar(ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.INT32)))
        False
    """
    return isinstance(symbol_type, ts.ScalarType) and symbol_type.kind in _INTEGRAL_KINDS


def is_integral(symbol_type: ts.TypeSpec) -> bool:
    """
    Check if the dtype of ``symbol_type`` is an integral type.

    Examples:
        >>> is_integral(ts.ScalarType(kind=ts.ScalarKind.INT32))
        True
        >>> is_integral(ts.ScalarType(kind=ts.ScalarKind.FLOAT32))
        False
        >>> is_integral(ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.INT32)))
        True
    """
    return _is_field_or_scalar_of_kind(symbol_type, _INTEGRAL_KINDS)


def is_arithmetic_scalar(symbol_type: ts.TypeSpec) -> bool:
    """
    Check if ``symbol_type`` is an arithmetic scalar (rejecting fields).

    Examples:
        >>> is_arithmetic_scalar(ts.ScalarType(kind=ts.ScalarKind.FLOAT64))
        True
        >>> is_arithmetic_scalar(ts.ScalarType(kind=ts.ScalarKind.INT32))
        True
        >>> is_arithmetic_scalar(ts.ScalarType(kind=ts.ScalarKind.BOOL))
        False
        >>> is_arithmetic_scalar(
        ...     ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.INT64))
        ... )
        False
    """
    if not isinstance(symbol_type, ts.ScalarType):
        return False
    return is_arithmetic(symbol_type)


def is_logical(symbol_type: ts.TypeSpec) -> bool:
    """
    Check if the dtype of ``symbol_type`` is a boolean type.

    Examples:
        >>> is_logical(ts.ScalarType(kind=ts.ScalarKind.BOOL))
        True
        >>> is_logical(ts.ScalarType(kind=ts.ScalarKind.INT32))
        False
        >>> is_logical(ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.BOOL)))
        True
    """
    return _is_field_or_scalar_of_kind(symbol_type, (ts.ScalarKind.BOOL,))


def is_arithmetic(symbol_type: ts.TypeSpec) -> bool:
    """
    Check if ``symbol_type`` is compatible with arithmetic operations.

    Examples:
        >>> is_arithmetic(ts.ScalarType(kind=ts.ScalarKind.FLOAT64))
        True
        >>> is_arithmetic(ts.ScalarType(kind=ts.ScalarKind.BOOL))
        False
        >>> is_arithmetic(ts.ScalarType(kind=ts.ScalarKind.STRING))
        False
        >>> is_arithmetic(ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.INT32)))
        True
    """
    return is_floating_point(symbol_type) or is_integral(symbol_type)


def arithmetic_bounds(arithmetic_type: ts.ScalarType) -> tuple[np.number, np.number]:
    assert is_arithmetic(arithmetic_type)
    return {  # type: ignore[return-value] # why resolved to `tuple[object, object]`?
        ts.ScalarKind.FLOAT32: (np.finfo(np.float32).min, np.finfo(np.float32).max),
        ts.ScalarKind.FLOAT64: (np.finfo(np.float64).min, np.finfo(np.float64).max),
        ts.ScalarKind.INT8: (np.iinfo(np.int8).min, np.iinfo(np.int8).max),
        ts.ScalarKind.UINT8: (np.iinfo(np.uint8).min, np.iinfo(np.uint8).max),
        ts.ScalarKind.INT16: (np.iinfo(np.int16).min, np.iinfo(np.int16).max),
        ts.ScalarKind.UINT16: (np.iinfo(np.uint16).min, np.iinfo(np.uint16).max),
        ts.ScalarKind.INT32: (np.iinfo(np.int32).min, np.iinfo(np.int32).max),
        ts.ScalarKind.UINT32: (np.iinfo(np.uint32).min, np.iinfo(np.uint32).max),
        ts.ScalarKind.INT64: (np.iinfo(np.int64).min, np.iinfo(np.int64).max),
        ts.ScalarKind.UINT64: (np.iinfo(np.uint64).min, np.iinfo(np.uint64).max),
    }[arithmetic_type.kind]


def is_type_or_tuple_of_type(type_: ts.TypeSpec, expected_type: type | tuple) -> bool:
    """
    Return True if ``type_`` matches any of the expected or is a tuple of them.

    Examples:
        >>> scalar_type = ts.ScalarType(kind=ts.ScalarKind.INT64)
        >>> field_type = ts.FieldType(dims=[], dtype=scalar_type)
        >>> is_type_or_tuple_of_type(field_type, ts.FieldType)
        True
        >>> is_type_or_tuple_of_type(
        ...     ts.TupleType(types=[scalar_type, field_type]), (ts.ScalarType, ts.FieldType)
        ... )
        True
        >>> is_type_or_tuple_of_type(scalar_type, ts.FieldType)
        False
        >>> is_type_or_tuple_of_type(ts.TupleType(types=[scalar_type, field_type]), ts.FieldType)
        False
    """
    return all(isinstance(t, expected_type) for t in primitive_constituents(type_))


def is_tuple_of_type(type_: ts.TypeSpec, expected_type: type | tuple) -> TypeGuard[ts.TupleType]:
    """
    Return True if ``type_`` matches (nested) tuple of ``expected_type``.

    Examples:
        >>> scalar_type = ts.ScalarType(kind=ts.ScalarKind.INT64)
        >>> field_type = ts.FieldType(dims=[], dtype=scalar_type)
        >>> is_tuple_of_type(field_type, ts.FieldType)
        False
        >>> is_tuple_of_type(
        ...     ts.TupleType(types=[scalar_type, field_type]), (ts.ScalarType, ts.FieldType)
        ... )
        True
        >>> is_tuple_of_type(ts.TupleType(types=[scalar_type]), ts.FieldType)
        False
        >>> is_tuple_of_type(ts.TupleType(types=[scalar_type, field_type]), ts.FieldType)
        False
    """
    return isinstance(type_, ts.TupleType) and is_type_or_tuple_of_type(type_, expected_type)


def extract_dims(symbol_type: ts.TypeSpec) -> list[common.Dimension]:
    """
    Try to extract field dimensions if possible.

    Scalars are treated as zero-dimensional

    Examples:
        >>> extract_dims(ts.ScalarType(kind=ts.ScalarKind.INT64, shape=[3, 4]))
        []
        >>> I = common.Dimension(value="I")
        >>> J = common.Dimension(value="J")
        >>> extract_dims(ts.FieldType(dims=[I, J], dtype=ts.ScalarType(kind=ts.ScalarKind.INT64)))
        [Dimension(value='I', kind=<DimensionKind.HORIZONTAL: 'horizontal'>), Dimension(value='J', kind=<DimensionKind.HORIZONTAL: 'horizontal'>)]
    """
    if isinstance(symbol_type, ts.ScalarType):
        return []
    if isinstance(symbol_type, ts.FieldType):
        return symbol_type.dims
    raise ValueError(f"Can not extract dimensions from '{symbol_type}'.")


def is_local_field(type_: ts.FieldType) -> bool:
    """
    Return if `type_` is a field defined on a local dimension.

    Examples:
        >>> V = common.Dimension(value="V")
        >>> V2E = common.Dimension(value="V2E", kind=common.DimensionKind.LOCAL)
        >>> is_local_field(
        ...     ts.FieldType(dims=[V, V2E], dtype=ts.ScalarType(kind=ts.ScalarKind.INT64))
        ... )
        True
        >>> is_local_field(ts.FieldType(dims=[V], dtype=ts.ScalarType(kind=ts.ScalarKind.INT64)))
        False
    """
    return any(dim.kind == common.DimensionKind.LOCAL for dim in type_.dims)


def contains_local_field(type_: ts.TypeSpec) -> bool:
    """Return if primitive constitutens of `type_` contains a field defined on a local dimension."""
    return any(
        isinstance(t, ts.FieldType) and is_local_field(t) for t in primitive_constituents(type_)
    )


# TODO(tehrengruber): This function has specializations on Iterator types, which are not part of
#  the general / shared type system. This functionality should be moved to the iterator-only
#  type system, but we need some sort of multiple dispatch for that.
# TODO(tehrengruber): Should this have a direction like is_concretizable?
def is_compatible_type(type_a: ts.TypeSpec, type_b: ts.TypeSpec) -> bool:
    """
    Predicate to determine if two types are compatible.

    This function gracefully handles:
     - iterators with unknown positions which are considered compatible to any other positions
       of another iterator.
     - iterators which are defined everywhere, i.e. empty defined dimensions
    Beside that this function simply checks for equality of types.

    >>> bool_type = ts.ScalarType(kind=ts.ScalarKind.BOOL)
    >>> IDim = common.Dimension(value="IDim")
    >>> type_on_i_of_i_it = it_ts.IteratorType(
    ...     position_dims=[IDim], defined_dims=[IDim], element_type=bool_type
    ... )
    >>> type_on_undefined_of_i_it = it_ts.IteratorType(
    ...     position_dims="unknown", defined_dims=[IDim], element_type=bool_type
    ... )
    >>> is_compatible_type(type_on_i_of_i_it, type_on_undefined_of_i_it)
    True

    >>> JDim = common.Dimension(value="JDim")
    >>> type_on_j_of_j_it = it_ts.IteratorType(
    ...     position_dims=[JDim], defined_dims=[JDim], element_type=bool_type
    ... )
    >>> is_compatible_type(type_on_i_of_i_it, type_on_j_of_j_it)
    False
    """
    is_compatible = True

    if isinstance(type_a, it_ts.IteratorType) and isinstance(type_b, it_ts.IteratorType):
        if not any(el_type.position_dims == "unknown" for el_type in [type_a, type_b]):
            is_compatible &= type_a.position_dims == type_b.position_dims
        if type_a.defined_dims and type_b.defined_dims:
            is_compatible &= type_a.defined_dims == type_b.defined_dims
        is_compatible &= type_a.element_type == type_b.element_type
    elif isinstance(type_a, ts.TupleType) and isinstance(type_b, ts.TupleType):
        if len(type_a.types) != len(type_b.types):
            return False
        for el_type_a, el_type_b in zip(type_a.types, type_b.types, strict=True):
            is_compatible &= is_compatible_type(el_type_a, el_type_b)
    elif isinstance(type_a, ts.NamedCollectionType) and isinstance(type_b, ts.NamedCollectionType):
        if type_a.keys != type_b.keys:
            return False
        if (
            not any(
                python_type is ts.ANY_PYTHON_TYPE_NAME
                for python_type in [type_a.original_python_type, type_b.original_python_type]
            )
            and type_a.original_python_type != type_b.original_python_type
        ):
            return False
        for el_type_a, el_type_b in zip(type_a.types, type_b.types, strict=True):
            is_compatible &= is_compatible_type(el_type_a, el_type_b)
    elif isinstance(type_a, ts.FunctionType) and isinstance(type_b, ts.FunctionType):
        for arg_a, arg_b in zip(type_a.pos_only_args, type_b.pos_only_args, strict=True):
            is_compatible &= is_compatible_type(arg_a, arg_b)
        for arg_a, arg_b in zip(
            type_a.pos_or_kw_args.values(), type_b.pos_or_kw_args.values(), strict=True
        ):
            is_compatible &= is_compatible_type(arg_a, arg_b)
        for arg_a, arg_b in zip(
            type_a.kw_only_args.values(), type_b.kw_only_args.values(), strict=True
        ):
            is_compatible &= is_compatible_type(arg_a, arg_b)
        is_compatible &= is_compatible_type(type_a.returns, type_b.returns)
    else:
        is_compatible &= is_concretizable(type_a, type_b)

    return is_compatible


def is_concretizable(symbol_type: ts.TypeSpec, to_type: ts.TypeSpec) -> bool:
    """
    Check if ``symbol_type`` can be concretized to ``to_type``.

    Examples:
        >>> is_concretizable(
        ...     ts.ScalarType(kind=ts.ScalarKind.INT64),
        ...     to_type=ts.ScalarType(kind=ts.ScalarKind.INT64),
        ... )
        True

        >>> is_concretizable(
        ...     ts.ScalarType(kind=ts.ScalarKind.INT64),
        ...     to_type=ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
        ... )
        False

        >>> is_concretizable(
        ...     ts.DeferredType(constraint=None),
        ...     to_type=ts.FieldType(dtype=ts.ScalarType(kind=ts.ScalarKind.BOOL), dims=[]),
        ... )
        True

        >>> is_concretizable(
        ...     ts.DeferredType(constraint=ts.DataType),
        ...     to_type=ts.FieldType(dtype=ts.ScalarType(kind=ts.ScalarKind.BOOL), dims=[]),
        ... )
        True

        >>> is_concretizable(
        ...     ts.DeferredType(constraint=ts.OffsetType),
        ...     to_type=ts.FieldType(dtype=ts.ScalarType(kind=ts.ScalarKind.BOOL), dims=[]),
        ... )
        False

        >>> is_concretizable(
        ...     ts.DeferredType(constraint=ts.TypeSpec),
        ...     to_type=ts.DeferredType(constraint=ts.ScalarType),
        ... )
        True

    """
    if isinstance(symbol_type, ts.DeferredType) and (
        symbol_type.constraint is None
        or (isinstance(to_type, ts.DeferredType) and to_type.constraint is None)
        or issubclass(type_class(to_type), symbol_type.constraint)
    ):
        return True
    if isinstance(symbol_type, ts.VarLenTupleType) and isinstance(to_type, ts.VarLenTupleType):
        return is_concretizable(symbol_type.element_type, to_type.element_type)
    if isinstance(symbol_type, ts.VarLenTupleType) and isinstance(to_type, ts.TupleType):
        # The empty tuple is a valid concretization of any variable-length tuple: there
        # are no elements whose type could conflict with the element type.
        return len(to_type.types) == 0 or (
            all(type_ == to_type.types[0] for type_ in to_type.types)
            and is_concretizable(symbol_type.element_type, to_type.types[0])
        )
    if isinstance(symbol_type, ts.TupleType) and isinstance(to_type, ts.TupleType):
        # Recurse elementwise so that e.g. a variable-length tuple nested inside a
        # fixed-length tuple can be concretized.
        return len(symbol_type.types) == len(to_type.types) and all(
            is_concretizable(el, to_el) for el, to_el in zip(symbol_type.types, to_type.types)
        )
    if is_concrete(symbol_type):
        return symbol_type == to_type
    return False


def promote(
    *types: ts.FieldType | ts.ScalarType | ts.ListType, always_field: bool = False
) -> ts.FieldType | ts.ScalarType | ts.ListType:
    """
    Promote a set of field, scalar or list types to a common type.

    The resulting type is defined on all dimensions of the arguments, respecting
    the individual order of the dimensions of each argument (see
    :func:`common.promote_dims` for more details).

    `ListType`s promote only with each other: their element types must be equal, and an
    `offset_type` of `None` (a list from `make_const_list`) is compatible with any other.

    >>> dtype = ts.ScalarType(kind=ts.ScalarKind.INT64)
    >>> I, J, K = (common.Dimension(value=dim) for dim in ["I", "J", "K"])
    >>> promoted: ts.FieldType = promote(
    ...     ts.FieldType(dims=[I, J], dtype=dtype), ts.FieldType(dims=[I, J, K], dtype=dtype), dtype
    ... )
    >>> promoted.dims == [I, J, K] and promoted.dtype == dtype
    True

    >>> promoted: ts.FieldType = promote(
    ...     ts.FieldType(dims=[I, J], dtype=dtype), ts.FieldType(dims=[K], dtype=dtype)
    ... )
    >>> promoted.dims == [I, J, K] and promoted.dtype == dtype
    True

    >>> V2E = common.Dimension(value="V2E", kind=common.DimensionKind.LOCAL)
    >>> list_dtype = ts.ListType(element_type=dtype, offset_type=V2E)
    >>> promote(
    ...     ts.FieldType(dims=[I], dtype=list_dtype),
    ...     ts.FieldType(dims=[I, J], dtype=list_dtype),
    ... ) == ts.FieldType(dims=[I, J], dtype=list_dtype)
    True

    >>> const_list_dtype = ts.ListType(element_type=dtype, offset_type=None)
    >>> promote(
    ...     ts.FieldType(dims=[I], dtype=const_list_dtype),
    ...     ts.FieldType(dims=[I], dtype=list_dtype),
    ... ) == ts.FieldType(dims=[I], dtype=list_dtype)
    True
    """
    if not always_field and all(isinstance(type_, ts.ScalarType) for type_ in types):
        if not all(type_ == types[0] for type_ in types):
            raise ValueError("Could not promote scalars of different dtype (not implemented).")
        if isinstance(types[0], ts.ScalarType) and types[0].shape is not None:
            raise NotImplementedError("Shape promotion not implemented.")
        return types[0]
    elif not always_field and any(isinstance(type_, ts.ListType) for type_ in types):
        lists = [type_ for type_ in types if isinstance(type_, ts.ListType)]
        if len(lists) != len(types):
            raise ValueError("Could not promote lists together with non-lists.")
        if not all(list_.element_type == lists[0].element_type for list_ in lists):
            raise ValueError("Could not promote lists of different element type (not implemented).")
        offset_types = [list_.offset_type for list_ in lists if list_.offset_type is not None]
        if not all(offset_type == offset_types[0] for offset_type in offset_types):
            raise ValueError("Could not promote lists over different offsets.")
        return ts.ListType(
            element_type=lists[0].element_type,
            offset_type=offset_types[0] if offset_types else None,
        )
    elif all(isinstance(type_, (ts.ScalarType, ts.FieldType)) for type_ in types):
        dims = common.promote_dims(*(extract_dims(type_) for type_ in types))
        dtype = promote(*(extract_dtype(type_) for type_ in types))
        assert isinstance(dtype, (ts.ScalarType, ts.ListType))

        return ts.FieldType(dims=dims, dtype=dtype)
    raise TypeError("Expected a 'FieldType' or 'ScalarType'.")


@functools.singledispatch
def return_type(
    callable_type: ts.CallableType,
    *,
    with_args: Sequence[ts.TypeSpec],
    with_kwargs: dict[str, ts.TypeSpec],
) -> ts.TypeSpec:
    raise NotImplementedError(
        f"Return type deduction of type '{type(callable_type).__name__}' not implemented."
    )


@return_type.register
def return_type_func(
    func_type: ts.FunctionType,
    *,
    with_args: Sequence[ts.TypeSpec],
    with_kwargs: dict[str, ts.TypeSpec],
) -> ts.TypeSpec:
    return func_type.returns


@return_type.register
def return_type_field(
    field_type: ts.FieldType,
    *,
    with_args: Sequence[ts.TypeSpec],
    with_kwargs: dict[str, ts.TypeSpec],
) -> ts.FieldType:
    try:
        accepts_args(
            field_type,
            with_args=with_args,
            with_kwargs=with_kwargs,
            raise_exception=True,
        )
    except ValueError as ex:
        raise ValueError("Could not deduce return type of invalid remap operation.") from ex

    if not isinstance(with_args[0], ts.OffsetType):
        raise ValueError(f"First argument must be of type '{ts.OffsetType}', got '{with_args[0]}'.")

    source_dim = with_args[0].source
    target_dims = with_args[0].target
    new_dims = []
    # TODO: This code does not handle ellipses for dimensions. Fix it.
    assert field_type.dims is not ...
    for d in field_type.dims:
        if d != source_dim:
            new_dims.append(d)
        else:
            new_dims.extend(target_dims)
    return ts.FieldType(dims=new_dims, dtype=field_type.dtype)


@return_type.register
def return_type_constructor(
    constructor_type: ts.ConstructorType,
    *,
    with_args: Sequence[ts.TypeSpec],
    with_kwargs: dict[str, ts.TypeSpec],
) -> ts.TypeSpec:
    return constructor_type.definition.returns


UNDEFINED_ARG = types.new_class("UNDEFINED_ARG")


# TODO(egparedes): replace by `inspect.Signature.bind()`
@functools.singledispatch
def canonicalize_arguments(
    func_type: ts.CallableType,
    args: Sequence,
    kwargs: dict,
    *,
    ignore_errors: bool = False,
) -> tuple[tuple, dict]:
    raise NotImplementedError(f"Not implemented for type '{type(func_type).__name__}'.")


@canonicalize_arguments.register
def canonicalize_function_arguments(
    func_type: ts.FunctionType,
    args: Sequence,
    kwargs: dict,
    *,
    ignore_errors: bool = False,
) -> tuple[tuple, dict]:
    num_pos_only_args = len(func_type.pos_only_args)
    num_pos_or_kw_args = len(func_type.pos_or_kw_args)
    canonical_args = [*args] + (
        [UNDEFINED_ARG] * max(num_pos_only_args + num_pos_or_kw_args - len(args), 0)
    )
    remaining_kwargs = {**kwargs}

    pos_or_kw_args_names = [*func_type.pos_or_kw_args]
    for name in kwargs:
        if name in func_type.pos_or_kw_args:
            args_idx = num_pos_only_args + pos_or_kw_args_names.index(name)
            if canonical_args[args_idx] is UNDEFINED_ARG:
                canonical_args[args_idx] = remaining_kwargs.pop(name)
            elif not ignore_errors:
                raise ValueError(
                    f"Error canonicalizing function arguments. Got multiple values for argument '{name}'."
                )

    missing_kw_args = func_type.kw_only_args.keys() - remaining_kwargs.keys()
    invalid_kw_args = remaining_kwargs.keys() - func_type.kw_only_args.keys()

    if not ignore_errors:
        if missing_kw_args:
            raise ValueError(f"Missing required keyword arguments: {[*missing_kw_args]}.")
        if invalid_kw_args:
            raise ValueError(f"Invalid keyword arguments: {[*invalid_kw_args]}.")

    # Sort remaining keyword arguments in the signature ordering,
    # keeping the invalid ones at the end if 'ignore_errors' is True.
    canonical_kwargs = {
        k: remaining_kwargs[k] for k in func_type.kw_only_args if k in remaining_kwargs
    } | {k: remaining_kwargs[k] for k in invalid_kw_args}

    return tuple(canonical_args), canonical_kwargs


@canonicalize_arguments.register(ts.ConstructorType)
def canonicalize_constructor_arguments(
    constructor_type: ts.ConstructorType,
    args: tuple | list,
    kwargs: dict,
    *,
    ignore_errors: bool = False,
) -> tuple[tuple, dict]:
    return canonicalize_arguments(
        constructor_type.definition,
        args,
        kwargs,
        ignore_errors=ignore_errors,
    )


def structural_function_signature_incompatibilities(
    func_type: ts.FunctionType, args: Sequence, kwargs: dict[str, Any]
) -> Iterator[str]:
    """
    Return structural incompatibilities for a call to ``func_type`` with given arguments.

    This function requires `args` and `kwargs` to be canonicalized using
    `canonicalize_function_arguments`.

    Contrary to `function_signature_incompatibilities` the arguments don't need to be types, but
    can be anything. This function merely checks whether their structure matches (e.g. for every
    parameter in the signature there is a corresponding argument value).
    """
    kwargs = {**kwargs}

    # check positional arguments
    for name in [*kwargs]:
        if name in func_type.pos_or_kw_args:
            args_idx = len(func_type.pos_only_args) + list(func_type.pos_or_kw_args.keys()).index(
                name
            )
            if args_idx < len(args):
                # remove the argument here such that later errors stay comprehensible
                kwargs.pop(name)
                yield f"Got multiple values for argument '{name}'."

    num_pos_params = len(func_type.pos_only_args) + len(func_type.pos_or_kw_args)
    num_pos_args = len(args) - args.count(UNDEFINED_ARG)
    if num_pos_params != num_pos_args:
        if len(kwargs) > 0:
            kwargs_msg = f"positional argument{'s' if num_pos_params != 1 else ''} (and {len(kwargs)} keyword-only argument{'s' if len(kwargs) != 1 else ''}) "
        else:
            kwargs_msg = ""
        yield f"Function takes {num_pos_params} positional argument{'s' if num_pos_params != 1 else ''}, but {num_pos_args} {kwargs_msg}were given."

    missing_positional_args = [
        f"'{arg_type}'"
        for arg, arg_type in zip(
            args[len(func_type.pos_only_args) : num_pos_params],
            func_type.pos_or_kw_args.keys(),
        )
        if arg is UNDEFINED_ARG
    ]

    if missing_positional_args:
        yield f"Missing {len(missing_positional_args)} required positional argument{'s' if len(missing_positional_args) != 1 else ''}: {', '.join(missing_positional_args)}"

    # check for missing or extra keyword arguments
    kw_a_m_b = func_type.kw_only_args.keys() - kwargs.keys()
    if len(kw_a_m_b) > 0:
        yield f"Missing required keyword argument{'s' if len(kw_a_m_b) != 1 else ''} '{', '.join(kw_a_m_b)}'."
    kw_b_m_a = kwargs.keys() - func_type.kw_only_args.keys()
    if len(kw_b_m_a) > 0:
        yield f"Got unexpected keyword argument{'s' if len(kw_b_m_a) != 1 else ''} '{', '.join(kw_b_m_a)}'."


@functools.singledispatch
def function_signature_incompatibilities(
    func_type: ts.CallableType, args: Sequence[ts.TypeSpec], kwargs: dict[str, ts.TypeSpec]
) -> Iterator[str]:
    """
    Return incompatibilities for a call to ``func_type`` with given arguments.

    Note that all types must be concrete/complete.
    """
    raise NotImplementedError(f"Not implemented for type '{type(func_type).__name__}'.")


@function_signature_incompatibilities.register
def function_signature_incompatibilities_func(
    func_type: ts.FunctionType,
    args: Sequence[ts.TypeSpec],
    kwargs: dict[str, ts.TypeSpec],
    *,
    skip_canonicalization: bool = False,
    skip_structural_checks: bool = False,
) -> Iterator[str]:
    if not skip_canonicalization:
        args, kwargs = canonicalize_arguments(func_type, args, kwargs, ignore_errors=True)

    # check for structural errors (e.g. wrong number of arguments)
    if not skip_structural_checks:
        error_list = list(structural_function_signature_incompatibilities(func_type, args, kwargs))
        if len(error_list) > 0:
            yield from error_list
            return

    num_pos_only_args = len(func_type.pos_only_args)
    num_pos_or_kw_args = len(func_type.pos_or_kw_args)
    num_pos_params = num_pos_only_args + num_pos_or_kw_args
    assert len(args) >= num_pos_params
    for i, (a_arg, b_arg) in enumerate(
        zip(list(func_type.pos_only_args) + list(func_type.pos_or_kw_args.values()), args)
    ):
        if b_arg is not UNDEFINED_ARG and a_arg != b_arg and not is_compatible_type(a_arg, b_arg):
            if i < num_pos_only_args:
                arg_repr = f"{_number_to_ordinal_number(i + 1)} argument"
            else:
                arg_repr = (
                    f"argument '{list(func_type.pos_or_kw_args.keys())[i - num_pos_only_args]}'"
                )
            yield f"Expected {arg_repr} to be of type '{a_arg}', got '{b_arg}'."

    for kwarg in func_type.kw_only_args.keys() & kwargs.keys():
        if (a_kwarg := func_type.kw_only_args[kwarg]) != (
            b_kwarg := kwargs[kwarg]
        ) and not is_compatible_type(a_kwarg, b_kwarg):
            yield f"Expected keyword argument '{kwarg}' to be of type '{func_type.kw_only_args[kwarg]}', got '{kwargs[kwarg]}'."


@function_signature_incompatibilities.register
def function_signature_incompatibilities_field(
    field_type: ts.FieldType,
    args: list[ts.TypeSpec],
    kwargs: dict[str, ts.TypeSpec],
) -> Iterator[str]:
    if len(args) < 1:
        yield f"Function takes at least 1 argument, but {len(args)} were given."
        return
    for arg in args:
        if not isinstance(arg, ts.OffsetType):
            yield f"Expected arguments to be of type '{ts.OffsetType}', got '{arg}'."
            return
        if len(args) > 1 and len(arg.target) > 1:
            yield f"Function takes only 1 argument in unstructured case, but {len(args)} were given."
            return

    if kwargs:
        yield f"Got unexpected keyword argument(s) '{', '.join(kwargs.keys())}'."
        return

    source_dim = args[0].source  # type: ignore[attr-defined] # ensured by loop above
    target_dims = args[0].target  # type: ignore[attr-defined] # ensured by loop above
    assert field_type.dims is not ...
    if field_type.dims and source_dim not in field_type.dims:
        yield (
            f"Incompatible offset can not shift field defined on "
            f"{', '.join([dim.value for dim in field_type.dims])} from "
            f"{source_dim.value} to target dim(s): "
            f"{', '.join([dim.value for dim in target_dims])}"
        )


@function_signature_incompatibilities.register
def function_signature_incompatibilities_constructor(
    constructor_type: ts.ConstructorType,
    args: Sequence[ts.TypeSpec],
    kwargs: dict[str, ts.TypeSpec],
) -> Iterator[str]:
    yield from function_signature_incompatibilities_func(constructor_type.definition, args, kwargs)


# TODO(havogt): Consider inlining the usage of this function in the call sites
# to get rid of the `raise_exception` case and because the error message here is possibly too specific.
def accepts_args(
    callable_type: ts.CallableType,
    *,
    with_args: Sequence[ts.TypeSpec],
    with_kwargs: dict[str, ts.TypeSpec],
    raise_exception: bool = False,
) -> bool:
    """
    Check if a function can be called for given arguments.

    If ``raise_exception`` is given a :class:`ValueError` is raised with a
    detailed description of why the function is not callable.

    Note that all types must be concrete/complete.

    Examples:
        >>> bool_type = ts.ScalarType(kind=ts.ScalarKind.BOOL)
        >>> func_type = ts.FunctionType(
        ...     pos_only_args=[bool_type],
        ...     pos_or_kw_args={"foo": bool_type},
        ...     kw_only_args={},
        ...     returns=ts.VoidType(),
        ... )
        >>> accepts_args(func_type, with_args=[bool_type], with_kwargs={"foo": bool_type})
        True
        >>> accepts_args(func_type, with_args=[], with_kwargs={})
        False
    """
    if not isinstance(callable_type, ts.CallableType):
        if raise_exception:
            raise ValueError(f"Expected a callable type, got '{callable_type}'.")
        return False

    errors = function_signature_incompatibilities(callable_type, with_args, with_kwargs)
    if raise_exception:
        if len(error_list := [*errors]) > 0:
            raise ValueError(
                f"Invalid call to function of type '{callable_type}':\n"
                + ("\n".join([f"  - {error}" for error in error_list]))
            )
        return True

    return next(errors, None) is None


def needs_value_extraction(
    type_spec: ts.TypeSpec,
) -> typing_extensions.TypeIs[ts.NamedCollectionType | ts.TupleType | ts.VarLenTupleType]:
    return (
        isinstance(type_spec, ts.NamedCollectionType)
        or (
            isinstance(type_spec, ts.TupleType)
            and any(needs_value_extraction(t) for t in type_spec.types)
        )
        or (
            isinstance(type_spec, ts.VarLenTupleType)
            and needs_value_extraction(type_spec.element_type)
        )
    )
