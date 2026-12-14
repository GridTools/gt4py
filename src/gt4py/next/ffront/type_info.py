# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import inspect
from collections.abc import Callable, Iterable
from typing import Any, Iterator, Optional, Sequence, cast

import gt4py.next.ffront.type_specifications as ts_ffront
import gt4py.next.type_system.type_specifications as ts
from gt4py.eve import SourceLocation, datamodels
from gt4py.next import common, errors, utils
from gt4py.next.ffront.type_specifications import ProgramType
from gt4py.next.type_system import type_info


def _named_collection_to_tuple_type_constructor(
    collection_type: ts.CollectionTypeSpec,
    element_types: Iterable[ts.DataType | ts.DimensionType | ts.DeferredType],
) -> ts.TupleType | ts.VarLenTupleType:
    if isinstance(collection_type, ts.VarLenTupleType):
        (element_type,) = element_types
        assert isinstance(element_type, (ts.DataType, ts.DeferredType))
        return ts.VarLenTupleType(element_type=element_type)
    assert isinstance(collection_type, (ts.TupleType, ts.NamedCollectionType))
    return ts.TupleType(types=list(element_types))


def tuple_element_type(
    tuple_type: ts.TupleType,
    index: Any,
    *,
    location: Optional[SourceLocation],
    index_repr: str,
) -> ts.TypeSpec:
    """
    Return the type of the element of a tuple at `index`, with negative indices counting from the end.

    Args:
        tuple_type: The type of the subscripted tuple.
        index: The value of the index, `None` if it is not a literal.
        location: Location of the subscript, used for the error.
        index_repr: The index as written, used for the error.

    Raises:
        DSLError: If `index` is not a literal integer within the bounds of the tuple.
    """
    size = len(tuple_type.types)
    # `type(...) is int` rejects `bool`
    if type(index) is not int or not -size <= index < size:
        raise errors.DSLError(
            location,
            f"Tuples need to be indexed with literal integers in [-{size}, {size}), "
            f"got '{index_repr}'.",
        )
    return tuple_type.types[index]


named_collections_to_tuple_types = cast(
    Callable[..., ts.TupleType | ts.VarLenTupleType],
    type_info.tree_map_type(
        lambda x: x,
        result_collection_constructor=_named_collection_to_tuple_type_constructor,
    ),
)


def _is_zero_dim_field(field: ts.TypeSpec) -> bool:
    return isinstance(field, ts.FieldType) and len(field.dims) == 0


def promote_zero_dims(
    function_type: ts.FunctionType, args: Sequence[ts.TypeSpec], kwargs: dict[str, ts.TypeSpec]
) -> tuple[tuple, dict]:
    """
    Promote arg types to zero dimensional fields if compatible and required by function signature.

    This function expects the arguments to already be canonicalized using `canonicalize_arguments`.
    """

    def promote_arg(param: ts.TypeSpec, arg: ts.TypeSpec) -> ts.TypeSpec:
        def _as_field(
            arg_el: ts.TypeSpec, path: tuple[int | type_info.VarLenTupleElementKey, ...]
        ) -> ts.TypeSpec:
            try:
                param_el = type_info.element_type_from_collection_by_path(param, path)
            except IndexError:
                # The parameter has a different structure than the actual argument. Just
                # return the argument unpromoted and let the further error handling take
                # care of printing a meaningful error.
                return arg_el

            if _is_zero_dim_field(param_el) and (
                type_info.is_arithmetic_scalar(arg_el) or type_info.is_logical(arg_el)
            ):
                if type_info.extract_dtype(param_el) == type_info.extract_dtype(arg_el):
                    return param_el
                else:
                    raise ValueError(f"'{arg_el}' is not compatible with '{param_el}'.")
            return arg_el

        res = type_info.tree_map_type(_as_field, with_path_arg=True)(arg)
        assert isinstance(res, ts.TypeSpec)
        return res

    new_args = [*args]
    for i, (param, arg) in enumerate(
        zip(
            list(function_type.pos_only_args) + list(function_type.pos_or_kw_args.values()),
            args,
            strict=True,
        )
    ):
        new_args[i] = promote_arg(param, arg)
    new_kwargs = {**kwargs}
    for name in set(function_type.kw_only_args.keys()) & set(kwargs.keys()):
        new_kwargs[name] = promote_arg(function_type.kw_only_args[name], kwargs[name])

    return tuple(new_args), new_kwargs


@type_info.return_type.register
def return_type_fieldop(
    fieldop_type: ts_ffront.FieldOperatorType,
    *,
    with_args: list[ts.TypeSpec],
    with_kwargs: dict[str, ts.TypeSpec],
) -> ts.TypeSpec:
    ret_type = type_info.return_type(
        fieldop_type.definition, with_args=with_args, with_kwargs=with_kwargs
    )
    return ret_type


@type_info.canonicalize_arguments.register(ts_ffront.FieldOperatorType)
@type_info.canonicalize_arguments.register(ts_ffront.ProgramType)
def canonicalize_program_or_fieldop_arguments(
    program_type: ts_ffront.ProgramType,
    args: tuple | list,
    kwargs: dict,
    *,
    ignore_errors: bool = False,
) -> tuple[tuple, dict]:
    return type_info.canonicalize_arguments(
        program_type.definition,
        args,
        kwargs,
        ignore_errors=ignore_errors,
    )


@type_info.canonicalize_arguments.register
def canonicalize_scanop_arguments(
    scanop_type: ts_ffront.ScanOperatorType,
    args: tuple | list,
    kwargs: dict,
    *,
    ignore_errors: bool = False,
) -> tuple[tuple, dict]:
    (_, *cargs), ckwargs = type_info.canonicalize_arguments(
        scanop_type.definition,
        (None, *args),
        kwargs,
        ignore_errors=ignore_errors,
    )
    return tuple(cargs), ckwargs


@type_info.function_signature_incompatibilities.register
def function_signature_incompatibilities_fieldop(
    fieldop_type: ts_ffront.FieldOperatorType,
    args: Sequence[ts.TypeSpec],
    kwargs: dict[str, ts.TypeSpec],
) -> Iterator[str]:
    args, kwargs = type_info.canonicalize_arguments(
        fieldop_type.definition, args, kwargs, ignore_errors=True
    )

    error_list = list(
        type_info.structural_function_signature_incompatibilities(
            fieldop_type.definition, args, kwargs
        )
    )
    if len(error_list) > 0:
        yield from error_list
        return

    new_args, new_kwargs = promote_zero_dims(fieldop_type.definition, args, kwargs)
    yield from type_info.function_signature_incompatibilities_func(
        fieldop_type.definition, new_args, new_kwargs, skip_canonicalization=True
    )


def _tree_map_type_constructor_drop_python_type(
    value: ts.CollectionTypeSpecT,
    elems: Iterable[ts.DataType | ts.DimensionType | ts.DeferredType],
) -> ts.CollectionTypeSpecT:
    result = type_info.tree_map_type_constructor(value, elems)
    if isinstance(value, ts.NamedCollectionType):
        result = datamodels.evolve(result, original_python_type=ts.ANY_PYTHON_TYPE_NAME)
    return result


def _scan_param_promotion(
    param: ts.TypeSpec, arg: ts.TypeSpec
) -> ts.FieldType | ts.TupleType | ts.NamedCollectionType | ts.VarLenTupleType:
    """
    Promote parameter of a scan pass to match dimensions of respective scan operator argument.

    More specifically: Given a scalar type `param` and a field type `arg` return a field with the
    dtype of the `param` and the dimensions of `arg`. If `param` is a composite of scalars
    the promotion is element-wise. If `arg` is a scalar, the result is a 0-d field.

    Example:
    --------
    >>> _scan_param_promotion(
    ...     ts.ScalarType(kind=ts.ScalarKind.INT64),
    ...     ts.FieldType(
    ...         dims=[common.Dimension("I")], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    ...     ),
    ... )
    FieldType(dims=[Dimension(value='I', kind=<DimensionKind.HORIZONTAL: 'horizontal'>)], dtype=ScalarType(kind=<ScalarKind.INT64: 8>, shape=None))
    """

    def _as_field(
        dtype: ts.TypeSpec, path: tuple[int | type_info.VarLenTupleElementKey, ...]
    ) -> ts.FieldType:
        assert isinstance(dtype, ts.ScalarType)
        try:
            el_type = type_info.element_type_from_collection_by_path(arg, path)
            return ts.FieldType(dims=type_info.extract_dims(el_type), dtype=dtype)
        except IndexError:
            # The structure of the scan passes argument and the requested
            # argument type differ. As such we can not extract the dimensions
            # and just return a generic field shown in the error later on.
            # TODO: we want some generic field type here, but our type system does not support it yet.
            return ts.FieldType(dims=[common.Dimension("...")], dtype=dtype)

    # Note: In the promotion of the scalar type to field type we drop the information about
    # the original python type in NamedCollections as we want to be able to express compatibility
    # between named collections of scalars and their structurally equivalent collection of fields.
    # Once we support generic named collections, this special case will disappear.
    res = type_info.tree_map_type(
        _as_field,
        result_collection_constructor=_tree_map_type_constructor_drop_python_type,
        with_path_arg=True,
    )(param)
    assert isinstance(res, (ts.FieldType, ts.TupleType, ts.NamedCollectionType, ts.VarLenTupleType))
    return res


@type_info.function_signature_incompatibilities.register
def function_signature_incompatibilities_scanop(
    scanop_type: ts_ffront.ScanOperatorType, args: list[ts.TypeSpec], kwargs: dict[str, ts.TypeSpec]
) -> Iterator[str]:
    if not all(
        type_info.is_type_or_tuple_of_type(arg, (ts.ScalarType, ts.FieldType)) for arg in args
    ):
        yield "Arguments to scan operator must be fields, scalars or tuples thereof."
        return

    scan_pass_type: ts.FunctionType = scanop_type.definition
    assert len(scan_pass_type.pos_only_args) == 0

    # canonicalize function arguments
    cargs, ckwargs = type_info.canonicalize_arguments(scanop_type, args, kwargs, ignore_errors=True)

    # check for structural errors
    num_pos_args = len(cargs) - cargs.count(type_info.UNDEFINED_ARG)
    if num_pos_args != len(scan_pass_type.pos_or_kw_args) - 1:
        yield f"Scan operator takes {len(scan_pass_type.pos_or_kw_args) - 1} positional arguments, but {num_pos_args} were given."
        return
    error_list = list(
        type_info.structural_function_signature_incompatibilities(
            scan_pass_type, [None, *cargs], ckwargs
        )
    )
    if len(error_list) > 0:
        yield from error_list
        return
    assert ckwargs.keys() == scan_pass_type.kw_only_args.keys()

    # ensure the dimensions of all arguments can be promoted to a common list of dimensions
    arg_dims = [
        type_info.extract_dims(el)
        for arg in [*cargs, *ckwargs.values()]
        for el in type_info.primitive_constituents(arg)
    ]
    try:
        common.promote_dims(*arg_dims)
    except ValueError as e:
        yield e.args[0]

    assert len(scan_pass_type.pos_only_args) == 0

    # promote parameters
    promoted_params = {}
    for (name, param), arg in zip(list(scan_pass_type.pos_or_kw_args.items())[1:], cargs):
        promoted_params[name] = _scan_param_promotion(param, arg)
    promoted_kwparams = {}
    for name, param, arg in zip(
        ckwargs.keys(), scan_pass_type.kw_only_args.values(), ckwargs.values()
    ):
        promoted_kwparams[name] = _scan_param_promotion(param, arg)

    # build a function type to leverage the already existing signature checking capabilities
    function_type = ts.FunctionType(
        pos_only_args=[],
        pos_or_kw_args=promoted_params,
        kw_only_args=promoted_kwparams,
        returns=ts.DeferredType(constraint=None),
    )

    yield from type_info.function_signature_incompatibilities_func(
        function_type,
        *promote_zero_dims(function_type, cargs, ckwargs),
        skip_canonicalization=True,
        skip_structural_checks=True,
    )


@type_info.function_signature_incompatibilities.register
def function_signature_incompatibilities_program(
    program_type: ts_ffront.ProgramType, args: tuple[ts.TypeSpec], kwargs: dict[str, ts.TypeSpec]
) -> Iterator[str]:
    args, kwargs = type_info.canonicalize_arguments(
        program_type.definition, args, kwargs, ignore_errors=True
    )

    error_list = list(
        type_info.structural_function_signature_incompatibilities(
            program_type.definition, args, kwargs
        )
    )
    if len(error_list) > 0:
        yield from error_list
        return

    new_args, new_kwargs = promote_zero_dims(program_type.definition, args, kwargs)
    yield from type_info.function_signature_incompatibilities_func(
        program_type.definition, new_args, new_kwargs, skip_canonicalization=True
    )


@type_info.return_type.register
def return_type_scanop(
    callable_type: ts_ffront.ScanOperatorType,
    *,
    with_args: list[ts.TypeSpec],
    with_kwargs: dict[str, ts.TypeSpec],
) -> ts.TypeSpec:
    carry_dtype = callable_type.definition.returns
    promoted_dims = common.promote_dims(
        *(
            type_info.extract_dims(el)
            for arg in with_args + list(with_kwargs.values())
            for el in type_info.primitive_constituents(arg)
        ),
        # the vertical axis is always added to the dimension of the returned
        #  field
        [callable_type.axis],
    )
    return cast(
        ts.TypeSpec,
        type_info.tree_map_type(lambda arg: ts.FieldType(dims=promoted_dims, dtype=arg))(
            carry_dtype
        ),
    )


def type_in_program_context(callable_type: ts.CallableType) -> ProgramType | ts.FunctionType:
    """
    Return the type of a callable when encountered in context of a program.

    A callable can be a field-, scan-operator or a simple function (though the latter is not
    implemented in the frontent). The program context is either inside of a program or even
    outside the GT4Py where all callables behave as if they were called from inside a program.

    For example a simple field operator like

    ```
    @field_operator
    def identity(a: IField) -> IField: ...
    ```

    has the signature of the following program in the context of a program.

    ```
    @program
    def identity(a: IField, *, out: IField) -> None: ...
    ```
    """
    if isinstance(callable_type, ts_ffront.FieldOperatorType):
        definition = callable_type.definition
        return ProgramType(
            definition=ts.FunctionType(
                pos_only_args=definition.pos_only_args,
                pos_or_kw_args=definition.pos_or_kw_args | {"out": definition.returns},
                kw_only_args=definition.kw_only_args,
                returns=ts.VoidType(),
            )
        )
    elif isinstance(callable_type, ts_ffront.ScanOperatorType):
        as_deferred_type_with_same_structure = type_info.tree_map_type(
            lambda _: ts.DeferredType(constraint=None)
        )
        scan_pass_type = callable_type.definition
        _, *non_carry_args = scan_pass_type.pos_or_kw_args.items()
        pos_or_kw_args = dict(non_carry_args) | {"out": scan_pass_type.returns}
        assert not scan_pass_type.pos_only_args
        return ProgramType(
            ts.FunctionType(
                pos_only_args=[],
                # TODO(tehrengruber): What we actually want is a generic type here, but we don't
                #  have that concept yet.
                pos_or_kw_args={
                    k: as_deferred_type_with_same_structure(t) for k, t in pos_or_kw_args.items()
                },
                kw_only_args={
                    k: as_deferred_type_with_same_structure(t)
                    for k, t in scan_pass_type.kw_only_args.items()
                },
                returns=ts.VoidType(),
            )
        )
    assert isinstance(callable_type, (ts.FunctionType, ts_ffront.ProgramType))
    return callable_type


def signature_in_program_context(
    callable_type: ts.CallableType,
) -> inspect.Signature:
    if isinstance(callable_type, ts_ffront.ProgramType):
        return signature_in_program_context(callable_type.definition)
    elif isinstance(callable_type, ts_ffront.FieldOperatorType | ts_ffront.ScanOperatorType):
        operator_signature = signature_in_program_context(callable_type.definition)
        params = list(operator_signature.parameters.values())
        if isinstance(callable_type, ts_ffront.ScanOperatorType):
            params = params[1:]  # Remove the carry state arg
        return inspect.Signature(
            parameters=[*params, inspect.Parameter("out", inspect.Parameter.KEYWORD_ONLY)],
            return_annotation=inspect.Signature.empty,
        )
    assert isinstance(callable_type, ts.FunctionType)
    return inspect.Signature(
        parameters=(
            [
                *(
                    inspect.Parameter(name=str(i), kind=inspect.Parameter.POSITIONAL_ONLY)
                    for i, type_ in enumerate(callable_type.pos_only_args)
                ),
                *(
                    inspect.Parameter(name=name, kind=inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    for name, type_ in callable_type.pos_or_kw_args.items()
                ),
                *(
                    inspect.Parameter(name=name, kind=inspect.Parameter.KEYWORD_ONLY)
                    for name, type_ in callable_type.kw_only_args.items()
                ),
            ]
        ),
        return_annotation=callable_type.returns,
    )


def make_args_canonicalizer(
    callable_type: ts.CallableType, **kwargs: Any
) -> Callable[..., tuple[tuple, dict[str, Any]]]:
    """
    Create a call arguments canonicalizer function from a given signature.

    See :ref:`utils.make_args_canonicalizer`.
    """
    return utils.make_args_canonicalizer(signature_in_program_context(callable_type), **kwargs)
