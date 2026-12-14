# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import enum
import types
import typing

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py import eve
from gt4py._core import definitions as core_defs
from gt4py.eve import utils as eve_utils, xtyping
from gt4py.next import common
from gt4py.next.type_system import type_specifications as ts, type_translation
from gt4py.next import constructors

from next_tests.artifacts import custom_named_collections as cnc
from next_tests.integration_tests.cases_utils import IDim, JDim


class CustomInt32DType:
    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.int32)


# -- PEP 695 type aliases --
type IFloatFieldAlias = gtx.Field[gtx.Dims[IDim], float]
type ChainedFieldAlias = IFloatFieldAlias
type GenericFieldAlias[T] = gtx.Field[gtx.Dims[IDim], T]
type RecursiveAlias = RecursiveAlias


@pytest.mark.parametrize(
    "value,expected",
    [
        ("float", ts.ScalarKind.FLOAT64),
        (float, ts.ScalarKind.FLOAT64),
        (np.float64, ts.ScalarKind.FLOAT64),
        (np.dtype(float), ts.ScalarKind.FLOAT64),
        (CustomInt32DType(), ts.ScalarKind.INT32),
    ],
)
def test_valid_scalar_kind(value, expected):
    assert type_translation.get_scalar_kind(value) == expected


def test_invalid_scalar_kind():
    with pytest.raises(ValueError, match="Non-trivial dtypes"):
        type_translation.get_scalar_kind(np.dtype("i4, (2,3)f8, f4"))


def _make_type_string_for_container(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


@pytest.mark.parametrize(
    "value,expected",
    [
        (bool, ts.ScalarType(kind=ts.ScalarKind.BOOL)),
        (np.int32, ts.ScalarType(kind=ts.ScalarKind.INT32)),
        (float, ts.ScalarType(kind=ts.ScalarKind.FLOAT64)),
        ("float", ts.ScalarType(kind=ts.ScalarKind.FLOAT64)),
        (
            typing.Tuple[int, float],
            ts.TupleType(
                types=[
                    ts.ScalarType(kind=ts.ScalarKind.INT64),
                    ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
                ]
            ),
        ),
        (
            tuple[bool, typing.Tuple[int, float]],
            ts.TupleType(
                types=[
                    ts.ScalarType(kind=ts.ScalarKind.BOOL),
                    ts.TupleType(
                        types=[
                            ts.ScalarType(kind=ts.ScalarKind.INT64),
                            ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
                        ]
                    ),
                ]
            ),
        ),
        (
            gtx.Field[[IDim], float],
            ts.FieldType(dims=[IDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64)),
        ),
        (
            gtx.Field[[IDim, JDim], float],
            ts.FieldType(
                dims=[IDim, JDim],
                dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
            ),
        ),
        (
            typing.Annotated[
                typing.Callable[["float", int], int], xtyping.CallableKwargsInfo(data={})
            ],
            ts.FunctionType(
                pos_only_args=[
                    ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
                    ts.ScalarType(kind=ts.ScalarKind.INT64),
                ],
                pos_or_kw_args={},
                kw_only_args={},
                returns=ts.ScalarType(kind=ts.ScalarKind.INT64),
            ),
        ),
        (typing.ForwardRef("float"), ts.ScalarType(kind=ts.ScalarKind.FLOAT64)),
        (typing.Annotated[float, "foo"], ts.ScalarType(kind=ts.ScalarKind.FLOAT64)),
        (typing.Annotated["float", "foo", "bar"], ts.ScalarType(kind=ts.ScalarKind.FLOAT64)),
        (
            typing.Annotated[typing.ForwardRef("float"), "foo"],
            ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
        ),
        # Python container types
        (
            cnc.NamedTupleNamedCollection,
            NamedTupleNamedCollectionTypeSpec := ts.NamedCollectionType(
                types=[
                    ts.FieldType(dims=[cnc.TDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32)),
                    ts.FieldType(dims=[cnc.TDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32)),
                ],
                keys=["x", "y"],
                original_python_type=_make_type_string_for_container(cnc.NamedTupleNamedCollection),
            ),
        ),
        (
            cnc.DataclassNamedCollection,
            DataclassNamedCollectionTypeSpec := ts.NamedCollectionType(
                types=[
                    ts.FieldType(dims=[cnc.TDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32)),
                    ts.FieldType(dims=[cnc.TDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32)),
                ],
                keys=["x", "y"],
                original_python_type=_make_type_string_for_container(cnc.DataclassNamedCollection),
            ),
        ),
        (
            cnc.NestedDataclassNamedCollection,
            ts.NamedCollectionType(
                types=[
                    DataclassNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                ],
                keys=["a", "b", "c"],
                original_python_type=_make_type_string_for_container(
                    cnc.NestedDataclassNamedCollection
                ),
            ),
        ),
        (
            cnc.NestedNamedTupleDataclassNamedCollection,
            ts.NamedCollectionType(
                types=[
                    DataclassNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                ],
                keys=["a", "b", "c"],
                original_python_type=_make_type_string_for_container(
                    cnc.NestedNamedTupleDataclassNamedCollection
                ),
            ),
        ),
        (
            cnc.NestedDataclassNamedTupleNamedCollection,
            ts.NamedCollectionType(
                types=[
                    NamedTupleNamedCollectionTypeSpec,
                    NamedTupleNamedCollectionTypeSpec,
                    NamedTupleNamedCollectionTypeSpec,
                ],
                keys=["a", "b", "c"],
                original_python_type=_make_type_string_for_container(
                    cnc.NestedDataclassNamedTupleNamedCollection
                ),
            ),
        ),
        (
            cnc.NestedMixedTupleNamedCollection,
            ts.NamedCollectionType(
                types=[
                    NamedTupleNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                    NamedTupleNamedCollectionTypeSpec,
                ],
                keys=["a", "b", "c"],
                original_python_type=_make_type_string_for_container(
                    cnc.NestedMixedTupleNamedCollection
                ),
            ),
        ),
    ],
)
def test_make_symbol_type_from_typing(value, expected):
    assert type_translation.from_type_hint(value) == expected


def test_generic_tuple_constructor_type():
    # The type of the `tuple` builtin itself: `type[tuple]` (e.g. the symbol `tuple`
    # referenced inside a field operator) maps to a constructor for a generic tuple.
    expected = ts.ConstructorType(
        definition=ts.FunctionType(
            pos_only_args=[ts.DeferredType(constraint=None)],
            pos_or_kw_args={},
            kw_only_args={},
            returns=ts.DeferredType(constraint=ts.VarLenTupleType),
        )
    )
    assert (
        type_translation.make_constructor_type(ts.DeferredType(constraint=ts.TupleType)) == expected
    )
    assert type_translation.from_type_hint(type[tuple]) == expected


def test_invalid_symbol_types():
    # Forward references
    with pytest.raises(ValueError, match="undefined forward references"):
        type_translation.from_type_hint("foo")

    # Tuples
    # Bare `tuple` and `typing.Tuple` (unparameterized) both return a DeferredType.
    assert type_translation.from_type_hint(typing.Tuple) == ts.DeferredType(constraint=ts.TupleType)
    assert type_translation.from_type_hint(tuple) == ts.DeferredType(constraint=ts.TupleType)

    # The empty-tuple annotation is not a valid type annotation.
    with pytest.raises(ValueError, match="Tuple annotation"):
        type_translation.from_type_hint(tuple[()])
    with pytest.raises(ValueError, match="Tuple annotation"):
        type_translation.from_type_hint(typing.Tuple[()])

    # Invalid element annotations are reported as ValueError, not internal errors.
    with pytest.raises(ValueError, match="invalid element type"):
        type_translation.from_type_hint(tuple[tuple, int])
    with pytest.raises(ValueError, match="invalid element type"):
        type_translation.from_type_hint(tuple[tuple, ...])

    # Variadic tuples (`tuple[T, ...]`) are now valid — returns a VarLenTupleType.
    assert type_translation.from_type_hint(tuple[int, ...]) == ts.VarLenTupleType(
        element_type=ts.ScalarType(kind=ts.ScalarKind.INT64)
    )
    assert type_translation.from_type_hint(typing.Tuple["float", ...]) == ts.VarLenTupleType(
        element_type=ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    )

    # Fields
    with pytest.raises(ValueError, match="Field type requires two arguments"):
        type_translation.from_type_hint(common.Field)
    with pytest.raises(ValueError, match="Invalid field dimensions"):
        type_translation.from_type_hint(common.Field[int, int])
    with pytest.raises(ValueError, match="Invalid field dimension"):
        type_translation.from_type_hint(common.Field[[int, int], int])

    with pytest.raises(ValueError, match="Field dtype argument"):
        type_translation.from_type_hint(common.Field[[IDim], str])
    with pytest.raises(ValueError, match="Field dtype argument"):
        type_translation.from_type_hint(common.Field[[IDim], None])

    # Functions
    with pytest.raises(ValueError, match="Unannotated functions are not supported"):
        type_translation.from_type_hint(typing.Callable)

    with pytest.raises(ValueError, match="Invalid callable annotations"):
        type_translation.from_type_hint(typing.Callable[..., float])
    with pytest.raises(ValueError, match="Invalid callable annotations"):
        type_translation.from_type_hint(typing.Callable[[int], str])
    with pytest.raises(ValueError, match="Invalid callable annotations"):
        type_translation.from_type_hint(typing.Callable[[int], float])


@pytest.mark.parametrize(
    "value, expected_dims",
    [
        (common.Dims[IDim, JDim], [IDim, JDim]),
        (common.Dims[IDim, np.float64], ValueError),
        (common.Dims["IDim"], ValueError),
    ],
)
def test_generic_variadic_dims(value, expected_dims):
    if expected_dims == ValueError:
        with pytest.raises(ValueError, match="Invalid field dimension definition"):
            type_translation.from_type_hint(gtx.Field[value, np.int32])
    else:
        assert type_translation.from_type_hint(gtx.Field[value, np.int32]).dims == expected_dims


@pytest.mark.parametrize(
    "dtype",
    [
        core_defs.BoolDType(),
        core_defs.Int32DType(),
        core_defs.Int64DType(),
        core_defs.Float32DType(),
        core_defs.Float64DType(),
    ],
)
def test_as_from_dtype(dtype):
    assert type_translation.as_dtype(type_translation.from_dtype(dtype)) == dtype


_FIELD = constructors.empty({cnc.TDim: 1}, gtx.float32)
_FIELD_TYPE = ts.FieldType(dims=[cnc.TDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32))


class VarLenMemberNamedTuple(typing.NamedTuple):
    tracers: tuple[gtx.Field[gtx.Dims[cnc.TDim], gtx.float32], ...]
    rho: gtx.Field[gtx.Dims[cnc.TDim], gtx.float32]


@dataclasses.dataclass
class VarLenMemberDataclass:
    tracers: tuple[gtx.Field[gtx.Dims[cnc.TDim], gtx.float32], ...]
    rho: gtx.Field[gtx.Dims[cnc.TDim], gtx.float32]


@dataclasses.dataclass
class ScalarMemberDataclass:
    value: gtx.float32


@pytest.mark.parametrize(
    "value,expected",
    [
        # Python container types
        (
            cnc.NamedTupleNamedCollection(x=_FIELD, y=_FIELD),
            NamedTupleNamedCollectionTypeSpec := ts.NamedCollectionType(
                types=[
                    ts.FieldType(dims=[cnc.TDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32)),
                    ts.FieldType(dims=[cnc.TDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32)),
                ],
                keys=["x", "y"],
                original_python_type=_make_type_string_for_container(cnc.NamedTupleNamedCollection),
            ),
        ),
        (
            cnc.DataclassNamedCollection(x=_FIELD, y=_FIELD),
            DataclassNamedCollectionTypeSpec := ts.NamedCollectionType(
                types=[
                    ts.FieldType(dims=[cnc.TDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32)),
                    ts.FieldType(dims=[cnc.TDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT32)),
                ],
                keys=["x", "y"],
                original_python_type=_make_type_string_for_container(cnc.DataclassNamedCollection),
            ),
        ),
        (
            cnc.NestedDataclassNamedCollection(
                a=cnc.DataclassNamedCollection(x=_FIELD, y=_FIELD),
                b=cnc.DataclassNamedCollection(x=_FIELD, y=_FIELD),
                c=cnc.DataclassNamedCollection(x=_FIELD, y=_FIELD),
            ),
            ts.NamedCollectionType(
                types=[
                    DataclassNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                ],
                keys=["a", "b", "c"],
                original_python_type=_make_type_string_for_container(
                    cnc.NestedDataclassNamedCollection
                ),
            ),
        ),
        (
            cnc.NestedNamedTupleDataclassNamedCollection(
                a=cnc.DataclassNamedCollection(x=_FIELD, y=_FIELD),
                b=cnc.DataclassNamedCollection(x=_FIELD, y=_FIELD),
                c=cnc.DataclassNamedCollection(x=_FIELD, y=_FIELD),
            ),
            ts.NamedCollectionType(
                types=[
                    DataclassNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                ],
                keys=["a", "b", "c"],
                original_python_type=_make_type_string_for_container(
                    cnc.NestedNamedTupleDataclassNamedCollection
                ),
            ),
        ),
        (
            cnc.NestedDataclassNamedTupleNamedCollection(
                a=cnc.NamedTupleNamedCollection(x=_FIELD, y=_FIELD),
                b=cnc.NamedTupleNamedCollection(x=_FIELD, y=_FIELD),
                c=cnc.NamedTupleNamedCollection(x=_FIELD, y=_FIELD),
            ),
            ts.NamedCollectionType(
                types=[
                    NamedTupleNamedCollectionTypeSpec,
                    NamedTupleNamedCollectionTypeSpec,
                    NamedTupleNamedCollectionTypeSpec,
                ],
                keys=["a", "b", "c"],
                original_python_type=_make_type_string_for_container(
                    cnc.NestedDataclassNamedTupleNamedCollection
                ),
            ),
        ),
        (
            cnc.NestedMixedTupleNamedCollection(
                a=cnc.NamedTupleNamedCollection(x=_FIELD, y=_FIELD),
                b=cnc.DataclassNamedCollection(x=_FIELD, y=_FIELD),
                c=cnc.NamedTupleNamedCollection(x=_FIELD, y=_FIELD),
            ),
            ts.NamedCollectionType(
                types=[
                    NamedTupleNamedCollectionTypeSpec,
                    DataclassNamedCollectionTypeSpec,
                    NamedTupleNamedCollectionTypeSpec,
                ],
                keys=["a", "b", "c"],
                original_python_type=_make_type_string_for_container(
                    cnc.NestedMixedTupleNamedCollection
                ),
            ),
        ),
        (
            (
                cnc.NamedTupleNamedCollection(x=_FIELD, y=_FIELD),
                cnc.DataclassNamedCollection(x=_FIELD, y=_FIELD),
            ),
            ts.TupleType(
                types=[NamedTupleNamedCollectionTypeSpec, DataclassNamedCollectionTypeSpec]
            ),
        ),
    ],
)
def test_from_value(value, expected):
    assert type_translation.from_value(value) == expected


@pytest.mark.parametrize("container", [VarLenMemberNamedTuple, VarLenMemberDataclass])
def test_from_value_named_collection_var_len_tuple_member(container):
    # the declared type keeps the variable-length tuple ...
    assert type_translation.from_type_hint(container) == ts.NamedCollectionType(
        types=[ts.VarLenTupleType(element_type=_FIELD_TYPE), _FIELD_TYPE],
        keys=["tracers", "rho"],
        original_python_type=_make_type_string_for_container(container),
    )
    # ... while the member types of a value are taken from the runtime members, i.e.
    # the tuple has a concrete length
    value = container(tracers=(_FIELD, _FIELD), rho=_FIELD)
    assert type_translation.from_value(value) == ts.NamedCollectionType(
        types=[ts.TupleType(types=[_FIELD_TYPE, _FIELD_TYPE]), _FIELD_TYPE],
        keys=["tracers", "rho"],
        original_python_type=_make_type_string_for_container(container),
    )


def test_from_value_var_len_tuple_of_named_collections():
    # the declared type is a variable-length tuple of named collections ...
    assert type_translation.from_type_hint(
        tuple[cnc.NamedTupleNamedCollection, ...]
    ) == ts.VarLenTupleType(element_type=NamedTupleNamedCollectionTypeSpec)
    # ... while the type of a value has a concrete length
    value = (
        cnc.NamedTupleNamedCollection(x=_FIELD, y=_FIELD),
        cnc.NamedTupleNamedCollection(x=_FIELD, y=_FIELD),
    )
    assert type_translation.from_value(value) == ts.TupleType(
        types=[NamedTupleNamedCollectionTypeSpec, NamedTupleNamedCollectionTypeSpec]
    )


def test_from_value_named_collection_scalar_member():
    assert type_translation.from_value(
        ScalarMemberDataclass(value=np.float32(0.0))
    ) == ts.NamedCollectionType(
        types=[ts.ScalarType(kind=ts.ScalarKind.FLOAT32)],
        keys=["value"],
        original_python_type=_make_type_string_for_container(ScalarMemberDataclass),
    )


@pytest.mark.skipif(not __debug__, reason="the member compatibility is only checked in debug mode")
def test_from_value_named_collection_incompatible_member():
    # a plain Python 'float' is typed 'float64' by convention, which is incompatible
    # with the member annotation 'float32'; note that this is only checked in debug mode
    with pytest.raises(ValueError, match="Member 'value' of 'ScalarMemberDataclass'"):
        type_translation.from_value(ScalarMemberDataclass(value=0.0))


def test_from_value_namespace_proxy():
    import next_tests.artifacts.dummy_package as dummy_package

    # TODO(egparedes): the following import should not be necessary
    #  but it seems to fail if the import is not here. It should be
    #  investigated.
    import next_tests.artifacts.dummy_package.dummy_module

    assert isinstance(type_translation.from_value(dummy_package), type_translation.NamespaceProxy)
    assert type_translation.from_value(dummy_package).dummy_module.dummy_int == ts.ScalarType(
        kind=ts.ScalarKind.INT32
    )
    assert type_translation.from_value(dummy_package.dummy_module.dummy_int) == ts.ScalarType(
        kind=ts.ScalarKind.INT32
    )

    frozen_namespace = eve_utils.FrozenNamespace(A=10)
    assert isinstance(
        type_translation.from_value(frozen_namespace), type_translation.NamespaceProxy
    )
    assert type_translation.from_value(frozen_namespace).A == ts.ScalarType(
        kind=ts.ScalarKind.INT32
    )

    nested_frozen_namespace = eve_utils.FrozenNamespace(nested=frozen_namespace)
    assert isinstance(
        type_translation.from_value(nested_frozen_namespace), type_translation.NamespaceProxy
    )
    assert type_translation.from_value(nested_frozen_namespace).nested.A == ts.ScalarType(
        kind=ts.ScalarKind.INT32
    )

    class FooEnum(gtx.int64, enum.Enum):
        FOO = 10

    assert isinstance(type_translation.from_value(FooEnum), type_translation.NamespaceProxy)
    assert type_translation.from_value(FooEnum).FOO == ts.ScalarType(kind=ts.ScalarKind.INT64)


class SomeEnum(eve.IntEnum):
    FOO = 1


@pytest.mark.parametrize(
    "value, type_, expected",
    [
        (gtx.int32(1), ts.ScalarType(kind=ts.ScalarKind.INT32), gtx.int32(1)),
        (gtx.int64(1), ts.ScalarType(kind=ts.ScalarKind.INT64), gtx.int64(1)),
        (1.0, ts.ScalarType(kind=ts.ScalarKind.INT64), gtx.int64(1)),
        (1, ts.ScalarType(kind=ts.ScalarKind.INT32), gtx.int32(1)),
        (True, ts.ScalarType(kind=ts.ScalarKind.BOOL), np.bool_(True)),
        (False, ts.ScalarType(kind=ts.ScalarKind.BOOL), np.bool_(False)),
        (SomeEnum.FOO, ts.ScalarType(kind=ts.ScalarKind.INT32), gtx.int32(1)),
        (
            (1, (2.0, gtx.float32(3.0))),
            ts.TupleType(
                types=[
                    ts.ScalarType(kind=ts.ScalarKind.INT32),
                    ts.TupleType(
                        types=[
                            ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
                            ts.ScalarType(kind=ts.ScalarKind.FLOAT32),
                        ]
                    ),
                ]
            ),
            (gtx.float32(1), (gtx.float64(2.0), gtx.float32(3.0))),
        ),
    ],
)
def test_unsafe_cast_to(value, type_, expected):
    result = type_translation.unsafe_cast_to(value, type_)
    assert result == expected
    assert type(result) is type(expected)


def test_type_alias_annotations():
    expected = ts.FieldType(
        dims=[IDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64, shape=None)
    )

    assert type_translation.from_type_hint(IFloatFieldAlias) == expected
    assert type_translation.from_type_hint(ChainedFieldAlias) == expected
    assert type_translation.from_type_hint(GenericFieldAlias[np.float64]) == expected

    # Aliases nested inside another annotation
    assert type_translation.from_type_hint(
        tuple[IFloatFieldAlias, IFloatFieldAlias]
    ) == ts.TupleType(types=[expected, expected])


def test_invalid_type_alias_annotations():
    type LazyAlias = _never_defined  # noqa: F821 [undefined-name]  # intentionally undefined

    with pytest.raises(ValueError, match="undefined forward references"):
        type_translation.from_type_hint(LazyAlias)

    with pytest.raises(ValueError, match="'RecursiveAlias' cannot be resolved"):
        type_translation.from_type_hint(RecursiveAlias)


def test_broken_type_alias_annotation_reports_the_underlying_cause():
    # An alias value is evaluated lazily, so a typo inside it only fails here. It has
    # to arrive as a 'ValueError' like any other bad annotation, otherwise callers
    # cannot turn it into a located diagnostic and the user gets a raw traceback.
    type BrokenAlias = gtx.Field[gtx.Dims[IDim], _empty_module.foat64]  # noqa: F821 [undefined-name]  # defined below

    _empty_module = types.ModuleType("_empty_module")

    with pytest.raises(ValueError, match="'BrokenAlias' cannot be resolved") as exc_info:
        type_translation.from_type_hint(BrokenAlias)

    assert "foat64" in str(exc_info.value)


class _DeferredTypeValue:
    def __gt_type__(self) -> ts.DeferredType:
        return ts.DeferredType(constraint=ts.FunctionType)


def test_from_value_deferred_type():
    with pytest.raises(ValueError, match="Impossible to map"):
        type_translation.from_value(_DeferredTypeValue())

    assert type_translation.from_value(
        _DeferredTypeValue(), allow_deferred=True
    ) == ts.DeferredType(constraint=ts.FunctionType)
