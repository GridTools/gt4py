# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import math
import operator
import pickle
from typing import Callable, Iterable, Optional

import array_api_compat
import array_api_strict
import numpy as np
import pytest

from gt4py._core import definitions as core_defs
from gt4py.next import common, constructors
from gt4py.next.common import (
    Dimension,
    DimensionKind,
    Domain,
    Field,
    Index,
    IndexRange,
    UnitRange,
)
from gt4py.next.embedded import (
    array_ops,
    context as embedded_context,
    exceptions as embedded_exceptions,
    nd_array_field,
)
from gt4py.next.embedded.nd_array_field import _get_slices_from_domain_slice
from gt4py.next.ffront import fbuiltins
from gt4py.next.ffront.experimental import as_offset, concat_where, index

from next_tests.integration_tests.feature_tests.math_builtin_test_data import math_builtin_test_data
from next_tests.unit_tests.conftest import (
    ND_ARRAY_IMPLEMENTATIONS,
    asarray,
    is_array_api_strict,
    is_cupy,
    is_torch,
    strict_array_on_device1,
)


D0 = Dimension("D0")
D1 = Dimension("D1")
D2 = Dimension("D2")


@pytest.fixture(
    params=[
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.mod,
    ]
)
def binary_arithmetic_op(request):
    yield request.param


@pytest.fixture(params=[operator.xor, operator.and_, operator.or_])
def binary_logical_op(request):
    yield request.param


@pytest.fixture(params=[operator.neg, operator.pos])
def unary_arithmetic_op(request):
    yield request.param


@pytest.fixture(params=[operator.invert])
def unary_logical_op(request):
    yield request.param


def _make_default_domain(shape: tuple[int, ...]) -> Domain:
    return common.Domain(
        dims=tuple(Dimension(f"D{i}") for i in range(len(shape))),
        ranges=tuple(UnitRange(0, s) for s in shape),
    )


def _make_field_or_scalar(
    lst: Iterable | core_defs.Scalar, nd_array_implementation, *, domain=None, dtype=None
):
    """Creates a field from an Iterable or returns a scalar."""
    if not dtype:
        dtype = np.float32
    if isinstance(lst, core_defs.SCALAR_TYPES):
        return dtype(lst)
    buffer = asarray(nd_array_implementation, lst, dtype=dtype)
    if domain is None:
        domain = _make_default_domain(buffer.shape)
    return common._field(buffer, domain=domain)


def _np_asarray_or_scalar(value: Iterable | core_defs.Scalar, dtype=None):
    """Creates a numpy array from an Iterable or returns a scalar."""
    if not dtype:
        dtype = np.float32

    return (
        dtype(value)
        if isinstance(value, core_defs.SCALAR_TYPES)
        else np.asarray(value, dtype=dtype)
    )


def are_equal_fields(a: Field, b: Field) -> bool:
    return (a.domain == b.domain) and (a.asnumpy() == b.asnumpy()).all()


def test_nd_array_field_buffer_info(nd_array_implementation):

    data = asarray(nd_array_implementation, [[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    field = common._field(data, domain=common.domain({D0: 2, D1: 2}))
    assert field.array_ns is nd_array_implementation

    field_ndarray = field.ndarray
    buffer_info = field.__gt_buffer_info__
    assert buffer_info == array_ops.of(field_ndarray).buffer_info(field_ndarray)
    assert buffer_info.shape == (2, 2)
    assert buffer_info.dtype == core_defs.dtype(np.float64)

    field[...] = 1.0
    if field.__gt_buffer_info__ is buffer_info:
        # buffer_info can only be a cached property if the field didn't change
        # the backing ndarray
        assert field_ndarray is field.ndarray
        with pytest.raises(dataclasses.FrozenInstanceError):
            field.ndarray = data
    else:
        assert field_ndarray is not field.ndarray


def test_nd_array_field_buffer_info_refreshed_on_buffer_replacement(nd_array_implementation):
    def make_field():
        data = asarray(nd_array_implementation, [[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        return common._field(data, domain=common.domain({D0: 2, D1: 2}))

    exported, not_exported = make_field(), make_field()
    old_buffer = exported.ndarray
    old_data_ptr = exported.__gt_buffer_info__.data_ptr

    exported[...] = 1.0
    not_exported[...] = 1.0

    assert exported.__dict__["__gt_buffer_info__"] == array_ops.of(exported.ndarray).buffer_info(
        exported.ndarray
    )
    if exported.ndarray is not old_buffer:
        assert exported.__gt_buffer_info__.data_ptr != old_data_ptr
    assert "__gt_buffer_info__" not in not_exported.__dict__


_NOT_IN_ARRAY_API = ("fmod", "cbrt", "gamma")


@pytest.mark.parametrize("builtin_name, inputs", math_builtin_test_data())
def test_math_function_builtins(builtin_name: str, inputs, nd_array_implementation):
    if builtin_name == "gamma":
        # numpy has no gamma function
        pytest.xfail("TODO: implement gamma")
        ref_impl: Callable = np.vectorize(math.gamma)
    else:
        ref_impl: Callable = getattr(np, builtin_name)

    expected = ref_impl(*[np.asarray(inp, dtype=np.float32) for inp in inputs])

    field_inputs = [_make_field_or_scalar(inp, nd_array_implementation) for inp in inputs]

    builtin = getattr(fbuiltins, builtin_name)
    if is_array_api_strict(nd_array_implementation) and builtin_name in _NOT_IN_ARRAY_API:
        with pytest.raises(NotImplementedError, match=builtin_name):
            builtin(*field_inputs)
        return
    result = builtin(*field_inputs)

    assert np.allclose(result.ndarray, expected)


def test_where_builtin(nd_array_implementation):
    cond = np.asarray([True, False])
    true_ = np.asarray([1.0, 2.0], dtype=np.float32)
    false_ = np.asarray([3.0, 4.0], dtype=np.float32)

    field_inputs = [
        _make_field_or_scalar(cond, nd_array_implementation, dtype=bool),
        *(_make_field_or_scalar(inp, nd_array_implementation) for inp in [true_, false_]),
    ]
    expected = np.where(cond, true_, false_)

    result = fbuiltins.where(*field_inputs)
    assert np.allclose(result.ndarray, expected)


@pytest.mark.parametrize("condition", [True, False, np.bool_(True)])
@pytest.mark.parametrize("scalar", [5.0, np.float64(5.0)], ids=["python", "numpy"])
def test_where_builtin_scalar_condition(nd_array_implementation, condition, scalar):
    field = _make_field_or_scalar([1.0, 2.0, 3.0], nd_array_implementation, dtype=np.float64)

    result = fbuiltins.where(condition, scalar, field)

    assert result.array_ns is nd_array_implementation
    assert np.array_equal(result.asnumpy(), np.where(condition, 5.0, [1.0, 2.0, 3.0]))


def test_where_builtin_different_domain(nd_array_implementation):
    cond = np.asarray([True, False])
    true_ = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    false_ = np.asarray([7.0, 8.0, 9.0, 10.0], dtype=np.float32)

    cond_field = common._field(
        asarray(nd_array_implementation, cond), domain=common.domain({D1: 2})
    )
    true_field = common._field(
        asarray(nd_array_implementation, true_),
        domain=common.domain({D0: common.UnitRange(0, 2), D1: common.UnitRange(-1, 2)}),
    )
    false_field = common._field(
        asarray(nd_array_implementation, false_),
        domain=common.domain({D1: common.UnitRange(-1, 3)}),
    )

    expected = np.where(cond[np.newaxis, :], true_[:, 1:], false_[np.newaxis, 1:-1])

    result = fbuiltins.where(cond_field, true_field, false_field)
    assert np.allclose(result.ndarray, expected)


def test_where_builtin_with_tuple(nd_array_implementation):
    cond = np.asarray([True, False])
    true0 = np.asarray([1.0, 2.0], dtype=np.float32)
    false0 = np.asarray([3.0, 4.0], dtype=np.float32)
    true1 = np.asarray([11.0, 12.0], dtype=np.float32)
    false1 = np.asarray([13.0, 14.0], dtype=np.float32)

    expected0 = np.where(cond, true0, false0)
    expected1 = np.where(cond, true1, false1)

    cond_field = _make_field_or_scalar(cond, nd_array_implementation, dtype=bool)
    field_true = tuple(
        _make_field_or_scalar(inp, nd_array_implementation) for inp in [true0, true1]
    )
    field_false = tuple(
        _make_field_or_scalar(inp, nd_array_implementation) for inp in [false0, false1]
    )

    result = fbuiltins.where(cond_field, field_true, field_false)
    assert np.allclose(result[0].ndarray, expected0)
    assert np.allclose(result[1].ndarray, expected1)


@pytest.mark.parametrize(
    "lhs, rhs",
    [
        ([-1.0, 4.2, 42], [2.0, 3.0, -3.0]),
        (2.0, [2.0, 3.0, -3.0]),  # scalar with field, tests reverse operators
    ],
)
def test_binary_arithmetic_ops(binary_arithmetic_op, nd_array_implementation, lhs, rhs):
    inputs = [lhs, rhs]

    expected = binary_arithmetic_op(*[_np_asarray_or_scalar(inp) for inp in inputs])

    field_inputs = [_make_field_or_scalar(inp, nd_array_implementation) for inp in inputs]

    result = binary_arithmetic_op(*field_inputs)

    assert np.allclose(result.ndarray, expected)


@pytest.mark.parametrize(
    "lhs, rhs",
    [
        ([True, True, False, False], [True, False, True, False]),
        (True, [True, False]),
        (False, [True, False]),
    ],
)
def test_binary_logical_ops(binary_logical_op, nd_array_implementation, lhs, rhs):
    inputs = [lhs, rhs]

    expected = binary_logical_op(*[_np_asarray_or_scalar(inp, dtype=bool) for inp in inputs])

    field_inputs = [
        _make_field_or_scalar(inp, nd_array_implementation, dtype=bool) for inp in inputs
    ]

    result = binary_logical_op(*field_inputs)

    assert np.allclose(result.ndarray, expected)


def test_unary_logical_ops(unary_logical_op, nd_array_implementation):
    inp = [True, False]

    expected = unary_logical_op(np.asarray(inp))

    field_input = _make_field_or_scalar(inp, nd_array_implementation, dtype=bool)

    result = unary_logical_op(field_input)

    assert np.allclose(result.ndarray, expected)


def test_unary_arithmetic_ops(unary_arithmetic_op, nd_array_implementation):
    inp = [1.0, -2.0, 0.0]

    expected = unary_arithmetic_op(np.asarray(inp, dtype=np.float32))

    field_input = _make_field_or_scalar(inp, nd_array_implementation)

    result = unary_arithmetic_op(field_input)

    assert np.allclose(result.ndarray, expected)


@pytest.mark.parametrize(
    "dims,expected_indices", [((D0,), (slice(5, 10), None)), ((D1,), (None, slice(5, 10)))]
)
def test_binary_operations_with_intersection(binary_arithmetic_op, dims, expected_indices):
    arr1 = np.arange(10)
    arr1_domain = common.Domain(dims=dims, ranges=(UnitRange(0, 10),))

    arr2 = np.ones((5, 5))
    arr2_domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(5, 10), UnitRange(5, 10)))

    field1 = common._field(arr1, domain=arr1_domain)
    field2 = common._field(arr2, domain=arr2_domain)

    op_result = binary_arithmetic_op(field1, field2)
    expected_result = binary_arithmetic_op(arr1[expected_indices[0], expected_indices[1]], arr2)

    assert op_result.ndarray.shape == (5, 5)
    assert np.allclose(op_result.ndarray, expected_result)


def test_as_scalar(nd_array_implementation):
    testee = common._field(
        asarray(nd_array_implementation, 42.0, dtype=np.float32), domain=common.Domain()
    )

    result = testee.as_scalar()
    assert result == 42.0
    assert isinstance(result, np.float32)


def test_0d_array_operand(nd_array_implementation):
    field = _make_field_or_scalar([1.0, 2.0], nd_array_implementation)

    result = field * asarray(nd_array_implementation, 3.0, dtype=np.float32)

    np.testing.assert_array_equal(result.asnumpy(), [3.0, 6.0])
    assert result.asnumpy().dtype == np.float32


def test_setitem_0d_array(nd_array_implementation):
    field = _make_field_or_scalar([1.0, 2.0, 3.0], nd_array_implementation)

    field[field.domain.slice_at[1:2]] = asarray(nd_array_implementation, 7.0, dtype=np.float32)

    np.testing.assert_array_equal(field.asnumpy(), [1.0, 7.0, 3.0])


def test_math_builtins_on_0d_arrays(nd_array_implementation):
    four = asarray(nd_array_implementation, 4.0, dtype=np.float32)
    two = asarray(nd_array_implementation, 2, dtype=np.int32)

    xp = array_ops.of(four).xp
    for result, expected in ((fbuiltins.sqrt(four), 2.0), (fbuiltins.maximum(four, 5.0), 5.0)):
        assert result.ndim == 0 and array_ops.of(result).xp is xp
        assert result.dtype == array_ops.of(four).dtype(np.float32)
        assert float(result) == expected
    as_float = fbuiltins.astype(two, np.float64)
    assert as_float.ndim == 0 and array_ops.of(as_float).xp is xp
    assert as_float.dtype == array_ops.of(as_float).dtype(np.float64)
    assert float(as_float) == 2.0


def test_broadcast_0d_array(nd_array_implementation):
    two = asarray(nd_array_implementation, 2.0, dtype=np.float32)
    field = _make_field_or_scalar([1.0, 2.0, 3.0], nd_array_implementation)

    broadcasted = fbuiltins.broadcast(two, (D0,))

    # as for a scalar: the value itself, which broadcasts in the operations it takes part in
    assert broadcasted is two
    np.testing.assert_array_equal((field * broadcasted).asnumpy(), [2.0, 4.0, 6.0])


def test_where_with_0d_array_branches(nd_array_implementation):
    mask = common._field(
        asarray(nd_array_implementation, [True, False], dtype=np.bool_),
        domain=common.domain({D0: 2}),
    )
    one = asarray(nd_array_implementation, 1.0, dtype=np.float32)

    first, second = fbuiltins.where(mask, (one, 2.0), (3.0, one))

    np.testing.assert_array_equal(first.asnumpy(), [1.0, 3.0])
    np.testing.assert_array_equal(second.asnumpy(), [2.0, 1.0])


def test_astype_tuple_with_0d_array(nd_array_implementation):
    two = asarray(nd_array_implementation, 2, dtype=np.int32)

    as_float, scalar = fbuiltins.astype((two, np.int32(3)), np.float64)

    assert as_float.ndim == 0 and as_float.dtype == array_ops.of(as_float).dtype(np.float64)
    assert scalar == 3.0 and isinstance(scalar, np.float64)


def test_math_builtins_reject_nd_arrays(nd_array_implementation):
    values = asarray(nd_array_implementation, [1.0, 4.0], dtype=np.float32)

    with pytest.raises(AssertionError):
        fbuiltins.sqrt(values)


def product_nd_array_implementation_params():
    for xp1 in ND_ARRAY_IMPLEMENTATIONS:
        for xp2 in ND_ARRAY_IMPLEMENTATIONS:
            marks = ()
            if any(is_cupy(xp) for xp in (xp1, xp2)):
                marks = pytest.mark.requires_gpu
            yield pytest.param((xp1, xp2), id=f"{xp1.__name__}-{xp2.__name__}", marks=marks)


@pytest.fixture(params=product_nd_array_implementation_params())
def product_nd_array_implementation(request):
    yield request.param


def test_mixed_fields(product_nd_array_implementation):
    first_impl, second_impl = product_nd_array_implementation
    if not is_cupy(first_impl) and is_cupy(second_impl):
        pytest.skip("Binary operation between a CPU library and CuPy requires explicit conversion.")

    inp_a = [-1.0, 4.2, 42]
    inp_b = [2.0, 3.0, -3.0]

    expected = np.asarray(inp_a) + np.asarray(inp_b)

    field_inp_a = _make_field_or_scalar(inp_a, first_impl)
    field_inp_b = _make_field_or_scalar(inp_b, second_impl)

    result = field_inp_a + field_inp_b
    assert np.allclose(result.ndarray, expected)


def test_mixed_fields_concat_where(product_nd_array_implementation):
    first_impl, second_impl = product_nd_array_implementation
    if not is_cupy(first_impl) and is_cupy(second_impl):
        pytest.skip("Converting a CuPy array to a CPU library requires an explicit copy.")
    K = Dimension("K")
    domain = common.domain({K: 4})
    true_field = common._field(
        asarray(first_impl, [1.0, 2.0, 3.0, 4.0], dtype=np.float64), domain=domain
    )
    false_field = common._field(
        asarray(second_impl, [10.0, 20.0, 30.0, 40.0], dtype=np.float64), domain=domain
    )

    result = concat_where(common.domain({K: (0, 2)}), true_field, false_field)

    assert result.array_ns is first_impl
    assert np.array_equal(result.asnumpy(), [1.0, 2.0, 30.0, 40.0])


@pytest.mark.parametrize(
    "builtin, expected, expected_bool",
    [
        (fbuiltins.neighbor_sum, [3, 3], [True, False]),
        (fbuiltins.max_over, [2, 3], [True, False]),
        (fbuiltins.min_over, [1, 3], [False, False]),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        "bool",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float32",
        "float64",
    ],
)
def test_neighbor_reduction_keeps_dtype(
    builtin, expected, expected_bool, dtype, nd_array_implementation
):
    E = Dimension("E")
    V = Dimension("V")
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    conn = common._connectivity(
        np.asarray([[0, 1], [1, -1]], dtype=np.int32),
        codomain=V,
        domain={E: 2, E2V: 2},
        skip_value=-1,
    )
    data = [[True, False], [False, True]] if dtype == "bool" else [[1, 2], [3, 4]]
    field = common._field(
        asarray(nd_array_implementation, data, dtype=dtype), domain={E: 2, E2V: 2}
    )

    with embedded_context.update(offset_provider={"E2V": conn}):
        if dtype == "bool" and is_array_api_strict(nd_array_implementation):
            with pytest.raises(TypeError):
                builtin(field, axis=E2V)
            return
        if dtype in ("uint16", "uint32", "uint64") and is_torch(nd_array_implementation):
            # torch has no reductions for these dtypes
            with pytest.raises(NotImplementedError):
                builtin(field, axis=E2V)
            return
        result = builtin(field, axis=E2V)

    assert result.dtype == field.dtype
    assert np.array_equal(result.asnumpy(), expected_bool if dtype == "bool" else expected)


def test_non_dispatched_function():
    @fbuiltins.BuiltInFunction
    def fma(a: common.Field, b: common.Field, c: common.Field, /) -> common.Field:
        return a * b + c

    inp_a = [-1.0, 4.2, 42]
    inp_b = [2.0, 3.0, -3.0]
    inp_c = [-2.0, -3.0, 3.0]

    expected = np.asarray(inp_a) * np.asarray(inp_b) + np.asarray(inp_c)

    field_inp_a = _make_field_or_scalar(inp_a, np)
    field_inp_b = _make_field_or_scalar(inp_b, np)
    field_inp_c = _make_field_or_scalar(inp_c, np)

    result = fma(field_inp_a, field_inp_b, field_inp_c)
    assert np.allclose(result.ndarray, expected)


def test_domain_premap():
    # Translation case
    I = Dimension("I")
    J = Dimension("J")

    N = 10
    data_field = common._field(
        0.1 * np.arange(N * N).reshape((N, N)),
        domain=common.Domain(
            common.IndexRange(I, common.unit_range(N)),
            common.IndexRange(J, common.unit_range(N)),
        ),
    )
    conn = common.CartesianConnectivity.for_translation(J, +1)

    result = data_field.premap(conn)
    expected = common._field(
        data_field.ndarray,
        domain=common.Domain(
            common.IndexRange(I, common.unit_range(N)),
            common.IndexRange(J, common.unit_range((-1, N - 1))),
        ),
    )

    assert result.domain == expected.domain
    assert np.all(result.ndarray == expected.ndarray)

    # Relocation case
    I_half = Dimension("I_half")

    conn = common.CartesianConnectivity.for_relocation(I, I_half)

    result = data_field.premap(conn)
    expected = common._field(
        data_field.ndarray,
        domain=common.Domain(
            dims=(
                I_half,
                J,
            ),
            ranges=(data_field.domain[I].value, data_field.domain[J].value),
        ),
    )

    assert result.domain == expected.domain
    assert np.all(result.ndarray == expected.ndarray)


def test_reshuffling_premap():
    I = Dimension("I")
    J = Dimension("J")

    ij_field = common._field(
        np.asarray([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]),
        domain=common.Domain(dims=(I, J), ranges=(UnitRange(1, 4), UnitRange(2, 5))),
    )

    max_ij_conn = common._connectivity(
        np.asarray([[1, 2, 3], [2, 2, 3], [3, 3, 3]], dtype=int),
        domain=common.Domain(
            dims=ij_field.domain.dims,
            ranges=ij_field.domain.ranges,
        ),
        codomain=I,
    )

    result = ij_field.premap(max_ij_conn)
    expected = common._field(
        np.asarray([[0.0, 4.0, 8.0], [3.0, 4.0, 8.0], [6.0, 7.0, 8.0]]),
        domain=common.Domain(dims=(I, J), ranges=(UnitRange(1, 4), UnitRange(2, 5))),
    )

    assert result.domain == expected.domain
    assert np.all(result.ndarray == expected.ndarray)


def test_remapping_premap():
    V = Dimension("V")
    E = Dimension("E")

    V_START, V_STOP = 2, 7
    E_START, E_STOP = 0, 10
    v_field = common._field(
        -0.1 * np.arange(V_START, V_STOP),
        domain=common.Domain(dims=(V,), ranges=(UnitRange(V_START, V_STOP),)),
    )
    e2v_conn = common._connectivity(
        np.arange(E_START, E_STOP),
        domain=common.Domain(dims=(E,), ranges=[UnitRange(E_START, E_STOP)]),
        codomain=V,
    )

    result = v_field.premap(e2v_conn)
    expected = common._field(
        -0.1 * np.arange(V_START, V_STOP),
        domain=common.Domain(dims=(E,), ranges=(UnitRange(V_START, V_STOP),)),
    )

    assert result.domain == expected.domain
    assert np.all(result.ndarray == expected.ndarray)


def test_remapping_premap_multineighbor():
    V = Dimension("V")
    E = Dimension("E")
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)

    V_START, V_STOP = 2, 7
    v_field = common._field(
        -0.1 * np.arange(V_START, V_STOP),
        domain=common.Domain(dims=(V,), ranges=(UnitRange(V_START, V_STOP),)),
    )
    table = np.asarray([[2, 3], [3, 4], [4, 5]], dtype=int)  # (E, E2V) -> V
    e2v_conn = common._connectivity(
        table,
        domain=common.Domain(dims=(E, E2V), ranges=(UnitRange(0, 3), UnitRange(0, 2))),
        codomain=V,
    )

    result = v_field.premap(e2v_conn)
    expected = common._field(
        -0.1 * table,  # v_field[v] == -0.1 * v
        domain=common.Domain(dims=(E, E2V), ranges=(UnitRange(0, 3), UnitRange(0, 2))),
    )

    assert result.domain == expected.domain
    assert np.all(result.ndarray == expected.ndarray)


def test_remapping_premap_same_dim():
    V = Dimension("V")

    V_START, V_STOP = 2, 7
    v_field = common._field(
        -0.1 * np.arange(V_START, V_STOP),
        domain=common.Domain(dims=(V,), ranges=(UnitRange(V_START, V_STOP),)),
    )
    v2v_conn = common._connectivity(
        np.roll(np.arange(V_START, V_STOP), 1),
        domain=common.Domain(dims=(V,), ranges=[UnitRange(V_START, V_STOP)]),
        codomain=V,
    )

    result = v_field.premap(v2v_conn)
    expected = common._field(
        -0.1 * np.roll(np.arange(V_START, V_STOP), 1),
        domain=common.Domain(dims=(V,), ranges=(UnitRange(V_START, V_STOP),)),
    )

    assert result.domain == expected.domain
    assert np.all(result.ndarray == expected.ndarray)


def test_remapping_premap_same_dim_multineighbor():
    # Regression for #1583: source dim == target dim with a LOCAL neighbor dim (C2E2CO shape).
    V = Dimension("V")
    V2V = Dimension("V2V", kind=DimensionKind.LOCAL)

    V_START, V_STOP = 2, 7
    v_field = common._field(
        -0.1 * np.arange(V_START, V_STOP),
        domain=common.Domain(dims=(V,), ranges=(UnitRange(V_START, V_STOP),)),
    )
    v2v_conn = common._connectivity(
        np.stack(
            [np.roll(np.arange(V_START, V_STOP), 1), np.roll(np.arange(V_START, V_STOP), -1)],
            axis=1,
        ),
        domain=common.Domain(dims=(V, V2V), ranges=[UnitRange(V_START, V_STOP), UnitRange(0, 2)]),
        codomain=V,
    )

    result = v_field.premap(v2v_conn)
    expected = common._field(
        np.stack(
            [
                -0.1 * np.roll(np.arange(V_START, V_STOP), 1),
                -0.1 * np.roll(np.arange(V_START, V_STOP), -1),
            ],
            axis=1,
        ),
        domain=common.Domain(dims=(V, V2V), ranges=(UnitRange(V_START, V_STOP), UnitRange(0, 2))),
    )

    assert result.domain == expected.domain
    assert np.all(result.ndarray == expected.ndarray)


def test_premap_same_dim_multineighbor_with_extra_dim():
    # The actual #1583 bug shape: C2E2CO on a field with an extra (kept) dimension.
    C = Dimension("C")
    K = Dimension("K")
    C2E2CO = Dimension("C2E2CO", kind=DimensionKind.LOCAL)

    NC, NK, NN = 5, 3, 4
    c_field = common._field(
        np.arange(NC * NK).reshape(NC, NK).astype(float),
        domain=common.Domain(dims=(C, K), ranges=(UnitRange(0, NC), UnitRange(0, NK))),
    )
    table = (np.arange(NC)[:, None] + np.arange(NN)[None, :]) % NC  # (C, C2E2CO) -> C
    conn = common._connectivity(
        table,
        domain=common.Domain(dims=(C, C2E2CO), ranges=(UnitRange(0, NC), UnitRange(0, NN))),
        codomain=C,
    )

    result = c_field.premap(conn)

    assert result.domain == common.Domain(
        dims=(C, C2E2CO, K), ranges=(UnitRange(0, NC), UnitRange(0, NN), UnitRange(0, NK))
    )
    assert np.all(result.ndarray == c_field.ndarray[table])  # out[c, n, k] == f[table[c, n], k]


def test_gather_premap_multiple_connectivities():
    # Multiple gather connectivities introducing new dims in a single premap (was unsupported).
    A = Dimension("A")
    B = Dimension("B")
    X = Dimension("X")
    Y = Dimension("Y")

    NA, NB = 3, 4
    f = common._field(
        np.arange(NA * NB).reshape(NA, NB).astype(float),
        domain=common.Domain(dims=(A, B), ranges=(UnitRange(0, NA), UnitRange(0, NB))),
    )
    ca = np.asarray([2, 0, 1], dtype=int)  # (X,) -> A
    cb = np.asarray([1, 2, 3, 0], dtype=int)  # (Y,) -> B
    conn_a = common._connectivity(
        ca, domain=common.Domain(dims=(X,), ranges=(UnitRange(0, NA),)), codomain=A
    )
    conn_b = common._connectivity(
        cb, domain=common.Domain(dims=(Y,), ranges=(UnitRange(0, NB),)), codomain=B
    )

    result = f.premap(conn_a, conn_b)

    assert result.domain == common.Domain(dims=(X, Y), ranges=(UnitRange(0, NA), UnitRange(0, NB)))
    assert np.all(result.ndarray == f.ndarray[np.ix_(ca, cb)])  # out[x, y] == f[ca[x], cb[y]]


def test_gather_premap_reshuffle_multiple_connectivities():
    # Simultaneous multi-axis reshuffle (the multi-axis `as_offset` shape): codomains stay in their
    # own domains, so out[i, j] = f[ci[i, j], cj[i, j]] (not a sequential composition).
    I = Dimension("I")
    J = Dimension("J")

    NI, NJ = 3, 4
    f = common._field(
        np.arange(NI * NJ).reshape(NI, NJ).astype(float),
        domain=common.Domain(dims=(I, J), ranges=(UnitRange(0, NI), UnitRange(0, NJ))),
    )
    ci = np.asarray([[1, 2, 0, 1], [2, 0, 1, 2], [0, 1, 2, 0]], dtype=int)  # (I, J) -> I
    cj = np.asarray([[3, 0, 1, 2], [0, 1, 2, 3], [1, 2, 3, 0]], dtype=int)  # (I, J) -> J
    dom = common.Domain(dims=(I, J), ranges=(UnitRange(0, NI), UnitRange(0, NJ)))
    conn_i = common._connectivity(ci, domain=dom, codomain=I)
    conn_j = common._connectivity(cj, domain=dom, codomain=J)

    result = f.premap(conn_i, conn_j)

    assert result.domain == dom
    assert np.all(result.ndarray == f.ndarray[ci, cj])


def test_gather_premap_two_connectivities_same_new_dim():
    # Two connectivities introducing the *same* new dim -> diagonal gather out[x] = f[ca[x], cb[x]].
    A = Dimension("A")
    B = Dimension("B")
    X = Dimension("X")

    NA, NB = 3, 4
    f = common._field(
        np.arange(NA * NB).reshape(NA, NB).astype(float),
        domain=common.Domain(dims=(A, B), ranges=(UnitRange(0, NA), UnitRange(0, NB))),
    )
    ca = np.asarray([2, 0, 1], dtype=int)
    cb = np.asarray([1, 3, 0], dtype=int)
    conn_a = common._connectivity(
        ca, domain=common.Domain(dims=(X,), ranges=(UnitRange(0, 3),)), codomain=A
    )
    conn_b = common._connectivity(
        cb, domain=common.Domain(dims=(X,), ranges=(UnitRange(0, 3),)), codomain=B
    )

    result = f.premap(conn_a, conn_b)

    assert result.domain == common.Domain(dims=(X,), ranges=(UnitRange(0, 3),))
    assert np.all(result.ndarray == f.ndarray[ca, cb])


def test_gather_premap_reads_non_codomain_field_dim():
    # A connectivity that reads a field dim (B) other than its codomain (A): B is shared/narrowed.
    A = Dimension("A")
    B = Dimension("B")
    L = Dimension("L", kind=DimensionKind.LOCAL)

    NA, NB = 3, 4
    f = common._field(
        np.arange(NA * NB).reshape(NA, NB).astype(float),
        domain=common.Domain(dims=(A, B), ranges=(UnitRange(0, NA), UnitRange(0, NB))),
    )
    table = np.asarray([[2, 0], [0, 1], [1, 2], [2, 0]], dtype=int)  # (B, L) -> A
    conn = common._connectivity(
        table,
        domain=common.Domain(dims=(B, L), ranges=(UnitRange(0, NB), UnitRange(0, 2))),
        codomain=A,
    )

    result = f.premap(conn)

    assert result.domain == common.Domain(dims=(L, B), ranges=(UnitRange(0, 2), UnitRange(0, NB)))
    # out[l, b] = f[table[b, l], b]
    assert np.all(result.ndarray == f.ndarray[table.T, np.arange(NB)[None, :]])


def test_gather_premap_shared_domain_dim():
    # Two connectivities sharing a non-codomain domain dim (S): S is intersected and kept once.
    A = Dimension("A")
    B = Dimension("B")
    S = Dimension("S")
    T = Dimension("T")
    U = Dimension("U")

    NA, NB = 3, 4
    f = common._field(
        np.arange(NA * NB).reshape(NA, NB).astype(float),
        domain=common.Domain(dims=(A, B), ranges=(UnitRange(0, NA), UnitRange(0, NB))),
    )
    c1 = np.asarray([[2, 0, 1], [1, 2, 0]], dtype=int)  # (S, T) -> A
    c2 = np.asarray([[1, 3], [0, 2]], dtype=int)  # (S, U) -> B
    conn_a = common._connectivity(
        c1, domain=common.Domain(dims=(S, T), ranges=(UnitRange(0, 2), UnitRange(0, 3))), codomain=A
    )
    conn_b = common._connectivity(
        c2, domain=common.Domain(dims=(S, U), ranges=(UnitRange(0, 2), UnitRange(0, 2))), codomain=B
    )

    result = f.premap(conn_a, conn_b)

    assert result.domain == common.Domain(
        dims=(S, T, U), ranges=(UnitRange(0, 2), UnitRange(0, 3), UnitRange(0, 2))
    )
    # out[s, t, u] = f[c1[s, t], c2[s, u]]
    assert np.all(result.ndarray == f.ndarray[c1[:, :, None], c2[:, None, :]])


def test_gather_premap_mix_introducing_and_preserving():
    # One connectivity introduces a dim (X), another reshuffles a dim in place (B): allowed together.
    A = Dimension("A")
    B = Dimension("B")
    X = Dimension("X")

    NA, NB = 3, 4
    f = common._field(
        np.arange(NA * NB).reshape(NA, NB).astype(float),
        domain=common.Domain(dims=(A, B), ranges=(UnitRange(0, NA), UnitRange(0, NB))),
    )
    ca = np.asarray([2, 0, 1], dtype=int)  # (X,) -> A  (introduces X)
    cb = np.asarray([1, 2, 3, 0], dtype=int)  # (B,) -> B  (reshuffle)
    conn_a = common._connectivity(
        ca, domain=common.Domain(dims=(X,), ranges=(UnitRange(0, 3),)), codomain=A
    )
    conn_b = common._connectivity(
        cb, domain=common.Domain(dims=(B,), ranges=(UnitRange(0, NB),)), codomain=B
    )

    result = f.premap(conn_a, conn_b)

    assert result.domain == common.Domain(dims=(X, B), ranges=(UnitRange(0, 3), UnitRange(0, NB)))
    # out[x, b] = f[ca[x], cb[b]]
    assert np.all(result.ndarray == f.ndarray[ca[:, None], cb[None, :]])


def test_premap_chained_connectivities_raises():
    # One connectivity reads a dim (B) that another remaps -> unsupported chained composition.
    A = Dimension("A")
    B = Dimension("B")
    L = Dimension("L", kind=DimensionKind.LOCAL)
    M = Dimension("M")

    f = common._field(
        np.arange(12).reshape(3, 4).astype(float),
        domain=common.Domain(dims=(A, B), ranges=(UnitRange(0, 3), UnitRange(0, 4))),
    )
    c1 = common._connectivity(  # (B, L) -> A  (reads B)
        np.asarray([[2, 0], [0, 1], [1, 2], [2, 0]], dtype=int),
        domain=common.Domain(dims=(B, L), ranges=(UnitRange(0, 4), UnitRange(0, 2))),
        codomain=A,
    )
    c2 = common._connectivity(  # (M,) -> B  (remaps B)
        np.asarray([2, 0, 1], dtype=int),
        domain=common.Domain(dims=(M,), ranges=(UnitRange(0, 3),)),
        codomain=B,
    )

    with pytest.raises(ValueError, match="replaces"):
        f.premap(c1, c2)


def test_premap_interior_out_of_range_entry():
    # The domain covers an out-of-range entry in the interior; its value is unspecified.
    V = Dimension("V")
    E = Dimension("E")

    f = common._field(
        np.arange(5).astype(float), domain=common.Domain(dims=(V,), ranges=(UnitRange(0, 5),))
    )
    conn = common._connectivity(
        np.asarray([0, 1, 99, 3, 4], dtype=int),  # value 99 (out of range) sits in the interior
        domain=common.Domain(dims=(E,), ranges=(UnitRange(0, 5),)),
        codomain=V,
    )

    result = f.premap(conn)

    assert result.domain == common.Domain(dims=(E,), ranges=(UnitRange(0, 5),))
    assert np.array_equal(result.ndarray[[0, 1, 3, 4]], [0.0, 1.0, 3.0, 4.0])


def test_premap_disjoint_inverse_image_raises():
    V = Dimension("V")
    E = Dimension("E")

    f = common._field(
        np.arange(5).astype(float), domain=common.Domain(dims=(V,), ranges=(UnitRange(0, 5),))
    )
    conn = common._connectivity(
        np.arange(100, 105, dtype=int),
        domain=common.Domain(dims=(E,), ranges=(UnitRange(0, 5),)),
        codomain=V,
    )

    with pytest.raises(ValueError, match="empty"):
        f.premap(conn)


_C = Dimension("C")
_E = Dimension("E")
_C2E = Dimension("C2E", kind=DimensionKind.LOCAL)


def _c2e(table, xp):
    table = np.asarray(table, dtype=np.int32)
    return common._connectivity(
        asarray(xp, table),
        domain=common.Domain(
            dims=(_C, _C2E), ranges=(UnitRange(0, table.shape[0]), UnitRange(0, table.shape[1]))
        ),
        codomain=_E,
    )


def test_premap_2d_out_of_range_entries(nd_array_implementation):
    # Cells 0, 1 each read one edge outside the field's edge range, with an unspecified value.
    f = common._field(
        asarray(nd_array_implementation, np.arange(2, 8).astype(float)),
        domain=common.Domain(dims=(_E,), ranges=(UnitRange(2, 8),)),
    )
    table = np.asarray([[0, 2, 3], [1, 4, 5], [2, 5, 6], [3, 4, 7]])

    result = f.premap(_c2e(table, nd_array_implementation))

    assert result.domain == common.Domain(
        dims=(_C, _C2E), ranges=(UnitRange(0, 4), UnitRange(0, 3))
    )
    in_range = table >= 2
    assert np.array_equal(result.asnumpy()[in_range], table[in_range].astype(float))


_GV = Dimension("GV")
_GE = Dimension("GE")
_GK = Dimension("GK", kind=DimensionKind.VERTICAL)
_GX = Dimension("GX")
_GE2V = Dimension("GE2V", kind=DimensionKind.LOCAL)
_GV2V = Dimension("GV2V", kind=DimensionKind.LOCAL)


def _gather_case(xp, field_dims, conn_dims, codomain, table, skip_value=None):
    rng = np.random.default_rng(42)
    data = rng.random(tuple(len(r) for _, r in field_dims))
    field = common._field(
        xp.asarray(data),
        domain=common.Domain(
            dims=tuple(d for d, _ in field_dims), ranges=tuple(r for _, r in field_dims)
        ),
    )
    conn = common._connectivity(
        xp.asarray(table),
        domain=common.Domain(
            dims=tuple(d for d, _ in conn_dims), ranges=tuple(r for _, r in conn_dims)
        ),
        codomain=codomain,
        skip_value=skip_value,
    )
    return field, conn, data


@pytest.mark.parametrize("start", [0, 3, -2])
@pytest.mark.parametrize(
    "layout",
    [
        "neighbor_leading",
        "neighbor_trailing",
        "neighbor_middle",
        "one_dim",
        "same_dim",
        "permutation",
    ],
)
def test_gather_premap_single_axis(nd_array_implementation, layout, start):
    NV, NK, NX, NE = 6, 3, 2, 5
    rng = np.random.default_rng(0)
    v_range = UnitRange(start, start + NV)
    k, x = (_GK, UnitRange(0, NK)), (_GX, UnitRange(0, NX))
    if layout == "same_dim":
        conn_dims = [(_GV, v_range), (_GV2V, UnitRange(0, 3))]
    elif layout == "permutation":
        conn_dims = [(_GV, v_range)]
    else:
        conn_dims = [(_GE, UnitRange(0, NE)), (_GE2V, UnitRange(0, 2))]
    field_dims = {
        "neighbor_leading": [(_GV, v_range), k],
        "neighbor_trailing": [k, (_GV, v_range)],
        "neighbor_middle": [x, (_GV, v_range), k],
        "one_dim": [(_GV, v_range)],
        "same_dim": [(_GV, v_range), k],
        "permutation": [(_GV, v_range), k],
    }[layout]
    table_shape = tuple(len(r) for _, r in conn_dims)
    table = (
        start + rng.permutation(NV)
        if layout == "permutation"
        else rng.integers(start, start + NV, size=table_shape)
    ).astype(np.int32)
    field, conn, data = _gather_case(nd_array_implementation, field_dims, conn_dims, _GV, table)

    result = field.premap(conn)

    axis = [d for d, _ in field_dims].index(_GV)
    expected_dims = (
        *(d for d, _ in field_dims[:axis]),
        *(d for d, _ in conn_dims),
        *(d for d, _ in field_dims[axis + 1 :]),
    )
    expected_ranges = (
        *(r for _, r in field_dims[:axis]),
        *(r for _, r in conn_dims),
        *(r for _, r in field_dims[axis + 1 :]),
    )
    assert result.domain == common.Domain(dims=expected_dims, ranges=expected_ranges)
    assert np.array_equal(result.asnumpy(), np.take(data, table - start, axis=axis))


# with 3 neighbors the (GV, GV2V) block is square, so a transposed result has the right shape
@pytest.mark.parametrize("n_neighbors", [3, 4])
def test_gather_premap_codomain_in_non_leading_connectivity_position(
    nd_array_implementation, n_neighbors
):
    # the output keeps the field's dimension order (GV, GV2V, GK), not the connectivity's (GV2V, GV)
    rng = np.random.default_rng(7)
    table = rng.integers(0, 3, size=(n_neighbors, 5)).astype(np.int32)  # (GV2V, GV) -> GV
    field, conn, data = _gather_case(
        nd_array_implementation,
        [(_GV, UnitRange(0, 3)), (_GK, UnitRange(0, 2))],
        [(_GV2V, UnitRange(5, 5 + n_neighbors)), (_GV, UnitRange(0, 5))],
        _GV,
        table,
    )

    result = field.premap(conn)

    assert result.domain == common.Domain(
        dims=(_GV, _GV2V, _GK),
        ranges=(UnitRange(0, 3), UnitRange(5, 5 + n_neighbors), UnitRange(0, 2)),
    )
    expected = np.empty((3, n_neighbors, 2))
    for v in range(3):
        for n in range(n_neighbors):
            expected[v, n, :] = data[table[n, v], :]
    assert np.array_equal(result.asnumpy(), expected)


def test_gather_premap_single_axis_narrowed(nd_array_implementation):
    # the last edge maps entirely outside the field, so the output loses it
    table = np.asarray([[0, 1], [2, 3], [4, 5], [7, 8]], dtype=np.int32)
    field, conn, data = _gather_case(
        nd_array_implementation,
        [(_GV, UnitRange(0, 6)), (_GK, UnitRange(0, 2))],
        [(_GE, UnitRange(0, 4)), (_GE2V, UnitRange(0, 2))],
        _GV,
        table,
    )

    result = field.premap(conn)

    assert result.domain == common.Domain(
        dims=(_GE, _GE2V, _GK), ranges=(UnitRange(0, 3), UnitRange(0, 2), UnitRange(0, 2))
    )
    assert np.array_equal(result.asnumpy(), np.take(data, table[:3], axis=0))


# with start -3 the neighbor 2 becomes the valid index -1, so the skip value must lie outside the
# codomain range there
@pytest.mark.parametrize("start, skip_value", [(0, -1), (5, -1), (8, -1), (-3, -100)])
@pytest.mark.parametrize("with_second_connectivity", [False, True])
def test_gather_premap_skip_values_on_offset_domain(
    nd_array_implementation, start, skip_value, with_second_connectivity
):
    NV, NK = 6, 3
    table = np.asarray([[0, 1], [2, -9], [-9, 5], [3, 4]], dtype=np.int32)
    table = np.where(table == -9, skip_value, table + start).astype(np.int32)
    field, conn, data = _gather_case(
        nd_array_implementation,
        [(_GV, UnitRange(start, start + NV)), (_GK, UnitRange(0, NK))],
        [(_GE, UnitRange(0, 4)), (_GE2V, UnitRange(0, 2))],
        _GV,
        table,
        skip_value=skip_value,
    )
    connectivities = [conn]
    k_table = np.asarray([2, 0, 1], dtype=np.int32)
    if with_second_connectivity:  # also gathers along GK in the same premap
        connectivities.append(
            common._connectivity(
                nd_array_implementation.asarray(k_table),
                domain=common.Domain(dims=(_GX,), ranges=(UnitRange(0, NK),)),
                codomain=_GK,
            )
        )

    result = field.premap(*connectivities)

    is_neighbor = table != skip_value
    expected = np.take(data, np.where(is_neighbor, table - start, 0), axis=0)
    if with_second_connectivity:
        expected = expected[..., k_table]
    assert np.array_equal(result.asnumpy()[is_neighbor], expected[is_neighbor])


def test_gather_premap_out_of_range_entries_merged_axes(nd_array_implementation):
    # The table also reads GK, so GV and GK are gathered as one linear axis: out-of-range entries
    # select an unspecified element of it.
    NV, NK, start = 4, 3, 2
    table = np.asarray([[2, 3, 4], [5, 99, 2], [-5, 3, 2**31 - 1], [4, 5, 3]], dtype=np.int32)
    field, conn, data = _gather_case(
        nd_array_implementation,
        [(_GV, UnitRange(start, start + NV)), (_GK, UnitRange(0, NK))],
        [(_GE, UnitRange(0, 4)), (_GK, UnitRange(0, NK))],
        _GV,
        table,
    )

    result = field.premap(conn)

    assert result.domain == conn.domain
    in_range = (table >= start) & (table < start + NV)
    expected = data[np.clip(table - start, 0, NV - 1), np.arange(NK)]
    assert np.array_equal(result.asnumpy()[in_range], expected[in_range])


def _gather_reference(data, field_domain, connectivities, out_domain):
    """Loop-based simultaneous gather and the mask of output positions without a skipped neighbor."""
    by_codomain = {
        codomain: (table, domain, skip) for table, domain, codomain, skip in connectivities
    }
    out = np.zeros(out_domain.shape)
    valid = np.ones(out_domain.shape, dtype=bool)
    for idx in np.ndindex(*out_domain.shape):
        coord = {nr.dim: nr.value.start + i for nr, i in zip(out_domain, idx)}
        field_idx = []
        for nr in field_domain:
            if nr.dim in by_codomain:
                table, domain, skip = by_codomain[nr.dim]
                value = int(table[tuple(coord[d] - domain[d].value.start for d in domain.dims)])
                if value == skip:
                    valid[idx] = False
                    break
            else:
                value = coord[nr.dim]
            field_idx.append(value - nr.value.start)
        else:
            out[idx] = data[tuple(field_idx)]
    return out, valid


def _table(rng, domain, codomain_range, skip_value=None):
    table = rng.integers(codomain_range.start, codomain_range.stop, size=domain.shape)
    if skip_value is not None:
        table[rng.random(domain.shape) < 0.25] = skip_value
    return table.astype(np.int32)


def _multi_gather_case(name, rng):
    v, k = (_GV, UnitRange(3, 9)), (_GK, UnitRange(2, 6))
    e, e2v, x = (_GE, UnitRange(0, 5)), (_GE2V, UnitRange(0, 2)), (_GX, UnitRange(0, 7))
    if name == "as_offset":  # (GE, GK) -> GK on a (GE, GK) field
        field_dims, conns, out_dims = [e, k], [([e, k], _GK, -1)], [e, k]
    elif name == "neighbor_and_level":  # (GE, GE2V) -> GV and (GE, GE2V, GK) -> GK on (GV, GK)
        field_dims = [v, k]
        conns = [([e, e2v], _GV, -1), ([e, e2v, k], _GK, None)]
        out_dims = [e, e2v, k]
    elif name == "per_level_neighbor":  # (GE, GK) -> GV on a (GV, GK) field
        field_dims, conns, out_dims = [v, k], [([e, k], _GV, -1)], [e, k]
    elif name == "as_offset_narrowed":  # GE and GK narrowed by the table, negative GE start
        field_dims = [(_GE, UnitRange(-2, 3)), k]
        conn_dims = [(_GE, UnitRange(-1, 2)), (_GK, UnitRange(3, 5))]
        conns, out_dims = [(conn_dims, _GK, -1)], conn_dims
    elif name == "neighbor_and_level_narrowed":  # the level table narrows GK
        field_dims = [v, k]
        k_narrowed = (_GK, UnitRange(3, 5))
        conns = [([e, e2v], _GV, -1), ([e, e2v, k_narrowed], _GK, None)]
        out_dims = [e, e2v, k_narrowed]
    elif name == "per_level_neighbor_narrowed":  # the table narrows GK, negative GK starts
        field_dims = [v, (_GK, UnitRange(-3, 2))]
        k_narrowed = (_GK, UnitRange(-2, 1))
        conns, out_dims = [([e, k_narrowed], _GV, -1)], [e, k_narrowed]
    elif name == "disjoint":  # (GE, GE2V) -> GV and a (GK,) -> GK permutation on (GV, GK)
        field_dims = [v, k]
        conns = [([e, e2v], _GV, -1), ([k], _GK, "permutation")]
        out_dims = [e, e2v, k]
    else:
        assert name == "diagonal"  # (GX,) -> GV and (GX,) -> GE on (GV, GE): out[x] = f[a[x], b[x]]
        field_dims = [v, (_GE, UnitRange(-2, 3))]
        conns = [([x], _GV, None), ([x], _GE, None)]
        out_dims = [x]
    field_domain = common.Domain(
        dims=tuple(d for d, _ in field_dims), ranges=tuple(r for _, r in field_dims)
    )
    connectivities = []
    for conn_dims, codomain, skip in conns:
        domain = common.Domain(
            dims=tuple(d for d, _ in conn_dims), ranges=tuple(r for _, r in conn_dims)
        )
        codomain_range = field_domain[codomain].value
        if skip == "permutation":
            table = (codomain_range.start + rng.permutation(len(codomain_range))).astype(np.int32)
            skip = None
        else:
            table = _table(rng, domain, codomain_range, skip)
        connectivities.append((table, domain, codomain, skip))
    out_domain = common.Domain(
        dims=tuple(d for d, _ in out_dims), ranges=tuple(r for _, r in out_dims)
    )
    return field_domain, connectivities, out_domain


@pytest.mark.parametrize(
    "name",
    [
        "as_offset",
        "as_offset_narrowed",
        "neighbor_and_level",
        "neighbor_and_level_narrowed",
        "per_level_neighbor",
        "per_level_neighbor_narrowed",
        "disjoint",
        "diagonal",
    ],
)
def test_gather_premap_multiple_or_reading_connectivities(nd_array_implementation, name):
    rng = np.random.default_rng(1)
    field_domain, connectivities, out_domain = _multi_gather_case(name, rng)
    data = rng.random(field_domain.shape)
    field = common._field(asarray(nd_array_implementation, data), domain=field_domain)
    conn_fields = [
        common._connectivity(
            asarray(nd_array_implementation, table),
            domain=domain,
            codomain=codomain,
            skip_value=skip,
        )
        for table, domain, codomain, skip in connectivities
    ]

    result = field.premap(*conn_fields)

    assert result.domain == out_domain
    expected, valid = _gather_reference(data, field_domain, connectivities, out_domain)
    assert valid.any()
    assert np.array_equal(result.asnumpy()[valid], expected[valid])


@pytest.mark.parametrize(
    "conn_dims, codomains, expected_dims",
    [
        # two connectivities over disjoint ranges of the same new dimension
        ([[(_GX, UnitRange(0, 3))], [(_GX, UnitRange(3, 6))]], [_GV, _GE], (_GX,)),
        # a reshuffle over a range of the field dimension the field does not have
        ([[(_GE, UnitRange(5, 7))]], [_GE], (_GV, _GE)),
    ],
    ids=["disjoint_new_dimension", "outside_field"],
)
def test_gather_premap_empty_output(nd_array_implementation, conn_dims, codomains, expected_dims):
    field_domain = common.Domain(dims=(_GV, _GE), ranges=(UnitRange(3, 9), UnitRange(-2, 3)))
    field = common._field(
        asarray(nd_array_implementation, np.ones(field_domain.shape)), domain=field_domain
    )
    conns = [
        common._connectivity(
            asarray(  # every entry maps into the field, so only the domains are disjoint
                nd_array_implementation,
                np.full([len(r) for _, r in dims], field_domain[codomain].value.start),
                dtype=np.int32,
            ),
            domain=common.Domain(dims=tuple(d for d, _ in dims), ranges=tuple(r for _, r in dims)),
            codomain=codomain,
        )
        for dims, codomain in zip(conn_dims, codomains)
    ]

    result = field.premap(*conns)

    assert result.domain.dims == expected_dims
    assert result.domain.is_empty()
    assert result.asnumpy().shape == result.domain.shape


@pytest.mark.parametrize(
    "reduction, expected",
    [
        (fbuiltins.neighbor_sum, [6.0, 3.0, 7.0]),
        (fbuiltins.max_over, [5.0, 3.0, 7.0]),
        (fbuiltins.min_over, [1.0, 3.0, 7.0]),
    ],
)
def test_neighbor_reduction_with_non_default_skip_value(
    nd_array_implementation, reduction, expected
):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    field = common._field(
        asarray(nd_array_implementation, [1.0, 5.0, 3.0, 7.0], dtype=np.float64),
        domain=common.Domain(dims=(_GV,), ranges=(UnitRange(0, 4),)),
    )
    conn = common._connectivity(
        asarray(nd_array_implementation, [[0, 1], [2, -2], [-2, 3]], dtype=np.int32),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 3), UnitRange(0, 2))),
        codomain=_GV,
        skip_value=-2,
    )

    with embedded_context.update(offset_provider={"E2V": conn}):
        result = reduction(field.premap(conn), axis=E2V)

    assert result.domain == common.Domain(dims=(_GE,), ranges=(UnitRange(0, 3),))
    assert np.array_equal(result.asnumpy(), expected)


_NEIGHBOR_REDUCTIONS = [
    (fbuiltins.neighbor_sum, np.sum),
    (fbuiltins.max_over, np.max),
    (fbuiltins.min_over, np.min),
]


@pytest.mark.parametrize("reduction, np_reduction", _NEIGHBOR_REDUCTIONS)
@pytest.mark.parametrize(
    "table", [[[0, 1], [2, 3]], [[0, -1], [2, 3]]], ids=["no_minus_one", "minus_one"]
)
def test_neighbor_reduction_without_skip_value_masks_nothing(
    nd_array_implementation, reduction, np_reduction, table
):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    values = np.asarray([[1.0, 5.0], [3.0, 7.0]])
    field = common._field(
        asarray(nd_array_implementation, values, dtype=np.float64),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 2), UnitRange(0, 2))),
    )
    conn = common._connectivity(
        asarray(nd_array_implementation, table, dtype=np.int32),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 2), UnitRange(0, 2))),
        codomain=_GV,
        skip_value=None,
    )

    with embedded_context.update(offset_provider={"E2V": conn}):
        result = reduction(field, axis=E2V)

    assert result.domain == common.Domain(dims=(_GE,), ranges=(UnitRange(0, 2),))
    assert np.array_equal(result.asnumpy(), np_reduction(values, axis=1))


@pytest.mark.parametrize("reduction, np_reduction", _NEIGHBOR_REDUCTIONS)
@pytest.mark.parametrize("skip_value", [None, -2])
def test_neighbor_reduction_of_field_broadcast_along_neighbors(
    nd_array_implementation, reduction, np_reduction, skip_value
):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    values = np.asarray([2.0, 3.0, 4.0])
    table = np.asarray([[0, 1], [2, 0 if skip_value is None else skip_value], [1, 2]])
    field = fbuiltins.broadcast(
        common._field(
            asarray(nd_array_implementation, values, dtype=np.float64),
            domain=common.Domain(dims=(_GE,), ranges=(UnitRange(0, 3),)),
        ),
        (_GE, E2V),
    )
    conn = common._connectivity(
        asarray(nd_array_implementation, table, dtype=np.int32),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 3), UnitRange(0, 2))),
        codomain=_GV,
        skip_value=skip_value,
    )

    with embedded_context.update(offset_provider={"E2V": conn}):
        result = reduction(field, axis=E2V)

    is_neighbor = table != skip_value if skip_value is not None else np.ones(table.shape, bool)
    expected = [np_reduction(np.full(int(n.sum()), v)) for v, n in zip(values, is_neighbor)]
    assert result.domain == common.Domain(dims=(_GE,), ranges=(UnitRange(0, 3),))
    assert np.array_equal(result.asnumpy(), expected)


@pytest.mark.parametrize("skip_value", [None, -2])
def test_neighbor_reduction_ignores_field_values_beyond_the_neighbors(
    nd_array_implementation, skip_value
):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    field = common._field(
        asarray(nd_array_implementation, [[1.0, 2.0, 100.0], [3.0, 4.0, 100.0]], dtype=np.float64),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 2), UnitRange(0, 3))),
    )
    conn = common._connectivity(
        asarray(nd_array_implementation, [[0, 1], [1, 0]], dtype=np.int32),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 2), UnitRange(0, 2))),
        codomain=_GV,
        skip_value=skip_value,
    )

    with embedded_context.update(offset_provider={"E2V": conn}):
        result = fbuiltins.neighbor_sum(field, axis=E2V)

    assert result.domain == common.Domain(dims=(_GE,), ranges=(UnitRange(0, 2),))
    assert np.array_equal(result.asnumpy(), [3.0, 7.0])


@pytest.mark.parametrize("reduction, np_reduction", _NEIGHBOR_REDUCTIONS)
@pytest.mark.parametrize("skip_value", [None, -1])
@pytest.mark.parametrize("start", [0, 3])
def test_neighbor_reduction_after_narrowing_premap(
    nd_array_implementation, reduction, np_reduction, skip_value, start
):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    table = np.asarray([[0, 1], [2, 3 if skip_value is None else skip_value], [4, 5], [6, 7]])
    table = np.where(table == skip_value, table, table + start) if skip_value else table + start
    values = np.arange(1.0, 5.0)
    conn = common._connectivity(
        asarray(nd_array_implementation, table, dtype=np.int32),
        domain=common.Domain(
            dims=(_GE, E2V), ranges=(UnitRange(start, start + 4), UnitRange(0, 2))
        ),
        codomain=_GV,
        skip_value=skip_value,
    )
    field = common._field(
        asarray(nd_array_implementation, values, dtype=np.float64),
        domain=common.Domain(dims=(_GV,), ranges=(UnitRange(start, start + 4),)),
    )

    with embedded_context.update(offset_provider={"E2V": conn}):
        result = reduction(field.premap(conn), axis=E2V)

    # only the first two edges have all their neighbors in the field
    expected = [
        np_reduction([values[v - start] for v in row if v != skip_value]) for row in table[:2]
    ]
    assert result.domain == common.Domain(dims=(_GE,), ranges=(UnitRange(start, start + 2),))
    assert np.array_equal(result.asnumpy(), expected)


def test_neighbor_reduction_of_field_broadcast_along_another_dimension(nd_array_implementation):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    K = Dimension("K", kind=DimensionKind.VERTICAL)
    conn = common._connectivity(
        asarray(nd_array_implementation, [[0, 1], [2, -1]], dtype=np.int32),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 2), UnitRange(0, 2))),
        codomain=_GV,
        skip_value=-1,
    )
    field = common._field(
        asarray(nd_array_implementation, [[1.0, 2.0], [4.0, 8.0]], dtype=np.float64),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 2), UnitRange(0, 2))),
    )

    with embedded_context.update(offset_provider={"E2V": conn}):
        result = fbuiltins.neighbor_sum(fbuiltins.broadcast(field, (_GE, E2V, K)), axis=E2V)

    assert result.domain == common.Domain(
        dims=(_GE, K), ranges=(UnitRange(0, 2), UnitRange.infinite())
    )
    assert np.array_equal(result.asnumpy().ravel(), [3.0, 4.0])


_E2V_TABLE = [[0, -1], [1, 2], [3, -1], [4, 5]]


def _e2v_on_edges_0_to_4(nd_array_implementation, neighbor_dim):
    return common._connectivity(
        asarray(nd_array_implementation, _E2V_TABLE, dtype=np.int32),
        domain=common.Domain(dims=(_GE, neighbor_dim), ranges=(UnitRange(0, 4), UnitRange(0, 2))),
        codomain=_GV,
        skip_value=-1,
    )


@pytest.mark.parametrize(
    "edges, expected_edges, expected",
    [((2, 6), (2, 4), [1.0, 30.0]), ((10, 14), (0, 0), [])],
    ids=["overlapping", "disjoint"],
)
def test_neighbor_reduction_reads_where_field_and_table_overlap(
    nd_array_implementation, edges, expected_edges, expected
):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    values = [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0], [1000.0, 2000.0]]
    field = common._field(
        asarray(nd_array_implementation, values, dtype=np.float64),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(*edges), UnitRange(0, 2))),
    )

    with embedded_context.update(
        offset_provider={"E2V": _e2v_on_edges_0_to_4(nd_array_implementation, E2V)}
    ):
        result = fbuiltins.neighbor_sum(field, axis=E2V)

    assert result.domain == common.Domain(dims=(_GE,), ranges=(UnitRange(*expected_edges),))
    assert np.array_equal(result.asnumpy(), expected)


def test_neighbor_reduction_to_an_empty_domain_keeps_the_other_dimensions(nd_array_implementation):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    K = Dimension("K", kind=DimensionKind.VERTICAL)
    field = common._field(
        asarray(nd_array_implementation, np.ones((4, 2, 3)), dtype=np.float32),
        domain=common.Domain(
            dims=(_GE, E2V, K), ranges=(UnitRange(10, 14), UnitRange(0, 2), UnitRange(0, 3))
        ),
    )

    with embedded_context.update(
        offset_provider={"E2V": _e2v_on_edges_0_to_4(nd_array_implementation, E2V)}
    ):
        result = fbuiltins.neighbor_sum(field, axis=E2V)

    assert result.domain == common.Domain(dims=(_GE, K), ranges=(UnitRange(0, 0), UnitRange(0, 3)))
    assert result.asnumpy().shape == (0, 3)
    assert result.dtype == field.dtype


def test_neighbor_sum_over_no_neighbors(nd_array_implementation):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    field = common._field(
        asarray(nd_array_implementation, np.ones((2, 2)), dtype=np.float64),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 2), UnitRange(0, 2))),
    )
    conn = common._connectivity(
        asarray(nd_array_implementation, np.zeros((2, 0)), dtype=np.int32),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 2), UnitRange(0, 0))),
        codomain=_GV,
        skip_value=-1,
    )

    with embedded_context.update(offset_provider={"E2V": conn}):
        result = fbuiltins.neighbor_sum(field, axis=E2V)

    assert result.domain == common.Domain(dims=(_GE,), ranges=(UnitRange(0, 2),))
    assert np.array_equal(result.asnumpy(), [0.0, 0.0])


@pytest.mark.parametrize("broadcast", [True, False], ids=["broadcast", "without_edges"])
def test_neighbor_reduction_of_field_broadcast_along_the_table(nd_array_implementation, broadcast):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    field = common._field(
        asarray(nd_array_implementation, [1.0, 2.0], dtype=np.float64),
        domain=common.Domain(dims=(E2V,), ranges=(UnitRange(0, 2),)),
    )
    if broadcast:
        field = fbuiltins.broadcast(field, (_GE, E2V))

    with embedded_context.update(
        offset_provider={"E2V": _e2v_on_edges_0_to_4(nd_array_implementation, E2V)}
    ):
        result = fbuiltins.neighbor_sum(field, axis=E2V)

    assert result.domain == common.Domain(dims=(_GE,), ranges=(UnitRange(0, 4),))
    assert np.array_equal(result.asnumpy(), [1.0, 3.0, 1.0, 3.0])


@pytest.mark.parametrize("neighbors", [(0, 1), (1, 2), (1, 3)], ids=["fewer", "other", "shifted"])
def test_neighbor_reduction_without_all_neighbors_of_the_table_raises(
    nd_array_implementation, neighbors
):
    E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
    field = common._field(
        asarray(
            nd_array_implementation, np.ones((4, neighbors[1] - neighbors[0])), dtype=np.float64
        ),
        domain=common.Domain(dims=(_GE, E2V), ranges=(UnitRange(0, 4), UnitRange(*neighbors))),
    )

    with embedded_context.update(
        offset_provider={"E2V": _e2v_on_edges_0_to_4(nd_array_implementation, E2V)}
    ):
        with pytest.raises(ValueError, match="neighbors"):
            fbuiltins.neighbor_sum(field, axis=E2V)


def test_as_offset_1d():
    # Dynamic per-point shift along I: out[i] == f[i + off[i]], full domain when all shifts in-bounds.
    I = Dimension("I")
    Ioff = fbuiltins.FieldOffset("Ioff", source=I, target=(I,))

    f = common._field(
        np.arange(10).astype(float), domain=common.Domain(dims=(I,), ranges=(UnitRange(0, 10),))
    )
    off_arr = np.asarray([1, 0, -1, 0, 1, 0, -1, 0, 1, 0], dtype=int)
    off = common._field(off_arr, domain=common.Domain(dims=(I,), ranges=(UnitRange(0, 10),)))

    result = f.premap(as_offset(Ioff, off))

    assert result.domain == common.Domain(dims=(I,), ranges=(UnitRange(0, 10),))
    assert np.all(result.ndarray == f.ndarray[np.arange(10) + off_arr])


def test_as_offset_narrow_offset_dtype_no_wrap():
    # An int8 offset field over a domain larger than 128 must not wrap into the index table.
    I = Dimension("I")
    Ioff = fbuiltins.FieldOffset("Ioff", source=I, target=(I,))

    N = 200
    f = common._field(
        np.arange(N).astype(float), domain=common.Domain(dims=(I,), ranges=(UnitRange(0, N),))
    )
    off_arr = np.zeros(N, dtype=np.int8)
    off = common._field(off_arr, domain=common.Domain(dims=(I,), ranges=(UnitRange(0, N),)))

    result = f.premap(as_offset(Ioff, off))

    assert result.domain == common.Domain(dims=(I,), ranges=(UnitRange(0, N),))
    assert np.all(result.ndarray == f.ndarray)


def test_as_offset_2d_shift_one_keep_other():
    # Shift along I by a per-(i, j) offset, leave J: out[i, j] == f[i + off[i, j], j].
    I = Dimension("I")
    J = Dimension("J")
    Ioff = fbuiltins.FieldOffset("Ioff", source=I, target=(I,))

    NI, NJ = 4, 3
    dom = common.Domain(dims=(I, J), ranges=(UnitRange(0, NI), UnitRange(0, NJ)))
    f = common._field(np.arange(NI * NJ).reshape(NI, NJ).astype(float), domain=dom)
    off_arr = np.asarray([[1, 1, 0], [0, 0, 1], [1, -1, 0], [-1, 0, -1]], dtype=int)
    off = common._field(off_arr, domain=dom)

    result = f.premap(as_offset(Ioff, off))

    assert result.domain == dom
    i = np.arange(NI)[:, None]
    j = np.arange(NJ)[None, :]
    assert np.all(result.ndarray == f.ndarray[i + off_arr, j])


def test_as_offset_boundary_narrows_domain():
    # A uniform out-of-bounds shift narrows the result to the contiguous in-range sub-domain.
    I = Dimension("I")
    Ioff = fbuiltins.FieldOffset("Ioff", source=I, target=(I,))

    f = common._field(
        np.arange(10).astype(float), domain=common.Domain(dims=(I,), ranges=(UnitRange(0, 10),))
    )
    off = common._field(
        np.full(10, -1, dtype=int), domain=common.Domain(dims=(I,), ranges=(UnitRange(0, 10),))
    )

    result = f.premap(as_offset(Ioff, off))

    assert result.domain == common.Domain(dims=(I,), ranges=(UnitRange(1, 10),))
    assert np.all(result.ndarray == f.ndarray[0:9])  # out[i] == f[i - 1]


def test_as_offset_scattered_oob():
    # An out-of-bounds shift in the interior has an unspecified value.
    I = Dimension("I")
    Ioff = fbuiltins.FieldOffset("Ioff", source=I, target=(I,))

    f = common._field(
        np.arange(10).astype(float), domain=common.Domain(dims=(I,), ranges=(UnitRange(0, 10),))
    )
    off = common._field(
        np.asarray([0, 0, 0, 99, 0, 0, 0, 0, 0, 0], dtype=int),
        domain=common.Domain(dims=(I,), ranges=(UnitRange(0, 10),)),
    )

    result = f.premap(as_offset(Ioff, off))

    in_bounds = np.arange(10) != 3
    assert result.domain == f.domain
    assert np.array_equal(result.ndarray[in_bounds], f.ndarray[in_bounds])


def test_as_offset_introduces_dimension():
    # `off` carries a dim the field lacks: the result gains it, out[i, j] == f[i + off[i, j]].
    I = Dimension("I")
    J = Dimension("J")
    Ioff = fbuiltins.FieldOffset("Ioff", source=I, target=(I,))

    f = common._field(
        np.arange(10).astype(float), domain=common.Domain(dims=(I,), ranges=(UnitRange(0, 10),))
    )
    off_arr = np.tile(np.asarray([1, 0, -1, 0, 1, 0, -1, 0, 1, 0], dtype=int)[:, None], (1, 3))
    off = common._field(
        off_arr, domain=common.Domain(dims=(I, J), ranges=(UnitRange(0, 10), UnitRange(0, 3)))
    )

    result = f.premap(as_offset(Ioff, off))

    assert result.domain == common.Domain(dims=(I, J), ranges=(UnitRange(0, 10), UnitRange(0, 3)))
    assert np.all(result.ndarray == f.ndarray[np.arange(10)[:, None] + off_arr])


def test_as_offset_nonzero_origin():
    # Field and offset over a domain that does not start at 0: indices must be shifted by the domain start.
    I = Dimension("I")
    Ioff = fbuiltins.FieldOffset("Ioff", source=I, target=(I,))

    dom = common.Domain(dims=(I,), ranges=(UnitRange(2, 12),))
    f = common._field(np.arange(10).astype(float), domain=dom)
    off_arr = np.asarray([1, 0, -1, 0, 1, 0, -1, 0, 1, 0], dtype=int)
    off = common._field(off_arr, domain=dom)

    result = f.premap(as_offset(Ioff, off))

    assert result.domain == dom
    assert np.all(result.ndarray == f.ndarray[np.arange(10) + off_arr])


def test_as_offset_2d_shift_second_axis():
    # Shift along J (the non-leading axis) by a per-(i, j) offset, leave I: out[i, j] == f[i, j + off[i, j]].
    I = Dimension("I")
    J = Dimension("J")
    Joff = fbuiltins.FieldOffset("Joff", source=J, target=(J,))

    NI, NJ = 3, 4
    dom = common.Domain(dims=(I, J), ranges=(UnitRange(0, NI), UnitRange(0, NJ)))
    f = common._field(np.arange(NI * NJ).reshape(NI, NJ).astype(float), domain=dom)
    off_arr = np.asarray([[1, 1, 0, -1], [0, 0, 1, -1], [1, -1, 0, 0]], dtype=int)
    off = common._field(off_arr, domain=dom)

    result = f.premap(as_offset(Joff, off))

    assert result.domain == dom
    i = np.arange(NI)[:, None]
    j = np.arange(NJ)[None, :]
    assert np.all(result.ndarray == f.ndarray[i, j + off_arr])


def test_as_offset_non_cartesian_offset_raises():
    # `as_offset` only supports Cartesian (self-shift) offsets: single target equal to source.
    I = Dimension("I")
    J = Dimension("J")
    Vertex = Dimension("Vertex", kind=DimensionKind.HORIZONTAL)
    Edge = Dimension("Edge", kind=DimensionKind.HORIZONTAL)
    V2EDim = Dimension("V2EDim", kind=DimensionKind.LOCAL)

    off_I = common._field(
        np.zeros(3, dtype=int), domain=common.Domain(dims=(I,), ranges=(UnitRange(0, 3),))
    )
    off_V = common._field(
        np.zeros(3, dtype=int), domain=common.Domain(dims=(Vertex,), ranges=(UnitRange(0, 3),))
    )

    # 2-element target (neighbor offset)
    V2E = fbuiltins.FieldOffset("V2E", source=Edge, target=(Vertex, V2EDim))
    with pytest.raises(ValueError, match="Cartesian"):
        as_offset(V2E, off_V)

    # 1-element target but source != target[0] (cross-dim)
    IfromJ = fbuiltins.FieldOffset("IfromJ", source=I, target=(J,))
    with pytest.raises(ValueError, match="Cartesian"):
        as_offset(IfromJ, off_I)


@pytest.mark.parametrize(
    "new_dims,field,expected_domain",
    [
        (
            (
                (D0,),
                common._field(
                    np.arange(10), domain=common.Domain(dims=(D0,), ranges=(UnitRange(0, 10),))
                ),
                Domain(dims=(D0,), ranges=(UnitRange(0, 10),)),
            )
        ),
        (
            (
                (D0, D1),
                common._field(
                    np.arange(10), domain=common.Domain(dims=(D0,), ranges=(UnitRange(0, 10),))
                ),
                Domain(dims=(D0, D1), ranges=(UnitRange(0, 10), UnitRange.infinite())),
            )
        ),
        (
            (
                (D0, D1),
                common._field(
                    np.arange(10), domain=common.Domain(dims=(D1,), ranges=(UnitRange(0, 10),))
                ),
                Domain(dims=(D0, D1), ranges=(UnitRange.infinite(), UnitRange(0, 10))),
            )
        ),
        (
            (
                (D0, D1, D2),
                common._field(
                    np.arange(10), domain=common.Domain(dims=(D1,), ranges=(UnitRange(0, 10),))
                ),
                Domain(
                    dims=(D0, D1, D2),
                    ranges=(UnitRange.infinite(), UnitRange(0, 10), UnitRange.infinite()),
                ),
            )
        ),
    ],
)
def test_field_broadcast(new_dims, field, expected_domain):
    result = fbuiltins.broadcast(field, new_dims)
    assert result.domain == expected_domain


@pytest.mark.parametrize(
    "domain_slice",
    [
        (IndexRange(D0, UnitRange(0, 10)),),
        common.Domain(dims=(D0,), ranges=(UnitRange(0, 10),)),
    ],
)
def test_get_slices_with_named_indices_3d_to_1d(domain_slice):
    field_domain = common.Domain(
        dims=(D0, D1, D2), ranges=(UnitRange(0, 10), UnitRange(0, 10), UnitRange(0, 10))
    )
    slices = _get_slices_from_domain_slice(field_domain, domain_slice)
    assert slices == (slice(0, 10, None), slice(None), slice(None))


def test_get_slices_with_named_index():
    field_domain = common.Domain(
        dims=(D0, D1, D2), ranges=(UnitRange(0, 10), UnitRange(0, 10), UnitRange(0, 10))
    )
    named_index = (IndexRange(D0, UnitRange(0, 10)), (D1, 2), (D2, 3))
    slices = _get_slices_from_domain_slice(field_domain, named_index)
    assert slices == (slice(0, 10, None), 2, 3)


def test_get_slices_invalid_type():
    field_domain = common.Domain(
        dims=(D0, D1, D2), ranges=(UnitRange(0, 10), UnitRange(0, 10), UnitRange(0, 10))
    )
    new_domain = ((D0, "1"),)
    with pytest.raises(ValueError):
        _get_slices_from_domain_slice(field_domain, new_domain)


@pytest.mark.parametrize(
    "domain_slice,expected_dimensions,expected_shape",
    [
        (
            (IndexRange(D0, UnitRange(7, 9)), IndexRange(D1, UnitRange(8, 10))),
            (D0, D1, D2),
            (2, 2, 15),
        ),
        (
            (IndexRange(D0, UnitRange(7, 9)), IndexRange(D2, UnitRange(12, 20))),
            (D0, D1, D2),
            (2, 10, 8),
        ),
        (common.Domain(dims=(D0,), ranges=(UnitRange(7, 9),)), (D0, D1, D2), (2, 10, 15)),
        ((Index(D0, 8),), (D1, D2), (10, 15)),
        ((Index(D1, 9),), (D0, D2), (5, 15)),
        ((Index(D2, 11),), (D0, D1), (5, 10)),
        ((Index(D0, 8), IndexRange(D1, UnitRange(8, 10))), (D1, D2), (2, 15)),
        (Index(D0, 5), (D1, D2), (10, 15)),
        (IndexRange(D0, UnitRange(5, 7)), (D0, D1, D2), (2, 10, 15)),
    ],
)
def test_absolute_indexing(domain_slice, expected_dimensions, expected_shape):
    domain = common.Domain(
        dims=(D0, D1, D2), ranges=(UnitRange(5, 10), UnitRange(5, 15), UnitRange(10, 25))
    )
    field = common._field(np.ones((5, 10, 15)), domain=domain)
    indexed_field = field[domain_slice]

    assert isinstance(indexed_field, common.Field)
    assert indexed_field.ndarray.shape == expected_shape
    assert indexed_field.domain.dims == expected_dimensions


def test_absolute_indexing_dim_sliced():
    domain = common.Domain(
        dims=(D0, D1, D2), ranges=(UnitRange(5, 10), UnitRange(5, 15), UnitRange(10, 25))
    )
    field = common._field(np.ones((5, 10, 15)), domain=domain)
    indexed_field_1 = field[D1(8) : D1(10), D0(5) : D0(9)]
    expected = field[
        IndexRange(dim=D0, value=UnitRange(5, 9)),
        IndexRange(dim=D1, value=UnitRange(8, 10)),
    ]

    assert isinstance(indexed_field_1, common.Field)
    assert are_equal_fields(indexed_field_1, expected)


def test_absolute_indexing_dim_sliced_single_slice():
    domain = common.Domain(
        dims=(D0, D1, D2), ranges=(UnitRange(5, 10), UnitRange(5, 15), UnitRange(10, 25))
    )
    field = common._field(np.ones((5, 10, 15)), domain=domain)
    indexed_field_1 = field[D2(11)]
    indexed_field_2 = field[Index(D2, 11)]

    assert isinstance(indexed_field_1, common.Field)
    assert are_equal_fields(indexed_field_1, indexed_field_2)


def test_absolute_indexing_wrong_dim_sliced():
    domain = common.Domain(
        dims=(D0, D1, D2), ranges=(UnitRange(5, 10), UnitRange(5, 15), UnitRange(10, 25))
    )
    field = common._field(np.ones((5, 10, 15)), domain=domain)

    with pytest.raises(IndexError, match="Dimensions slicing mismatch between 'D1' and 'D0'."):
        field[D1(8) : D0(10)]


def _open_index_range(dim: Dimension, start: Optional[int], stop: Optional[int]) -> IndexRange:
    return IndexRange(dim, common.unit_range((start, stop)))


@pytest.mark.parametrize(
    "index, expected",
    [
        (slice(D0(7), None), IndexRange(D0, UnitRange(7, 10))),
        (_open_index_range(D0, 7, None), IndexRange(D0, UnitRange(7, 10))),
        (slice(None, D0(7)), IndexRange(D0, UnitRange(5, 7))),
        (_open_index_range(D0, None, 7), IndexRange(D0, UnitRange(5, 7))),
        (_open_index_range(D0, None, None), IndexRange(D0, UnitRange(5, 10))),
        (
            (slice(D0(7), None), slice(None, D1(8))),
            (IndexRange(D0, UnitRange(7, 10)), IndexRange(D1, UnitRange(5, 8))),
        ),
        (
            (Index(D1, 6), slice(D0(7), None)),
            (Index(D1, 6), IndexRange(D0, UnitRange(7, 10))),
        ),
    ],
)
def test_absolute_indexing_open_bound(index, expected):
    # an open bound extends to the field's own bound, whether spelled as a slice or as an
    # infinite side of an `IndexRange`
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(5, 10), UnitRange(5, 15)))
    field = common._field(np.arange(50).reshape((5, 10)), domain=domain)

    assert are_equal_fields(field[index], field[expected])


def test_absolute_indexing_infinite_domain():
    # every infinite side is an open bound, also when indexing with a `Domain`
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(5, 10), UnitRange(5, 15)))
    field = common._field(np.arange(50).reshape((5, 10)), domain=domain)

    infinite = common.Domain(dims=(D0,), ranges=(UnitRange.infinite(),))
    assert are_equal_fields(field[infinite], field)
    half_open = common.Domain(dims=(D1,), ranges=(UnitRange(7, common.Infinity.POSITIVE),))
    assert are_equal_fields(field[half_open], field[IndexRange(D1, UnitRange(7, 15))])


def test_absolute_indexing_open_bound_on_infinite_field():
    # on an infinite (broadcast) dimension an open bound stays open
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(5, 10), UnitRange.infinite()))
    field = common._field(np.arange(5).reshape((5, 1)), domain=domain)

    result = field[D0(7) :]
    assert result.domain == common.Domain(
        dims=(D0, D1), ranges=(UnitRange(7, 10), UnitRange.infinite())
    )
    assert np.array_equal(result.ndarray, np.arange(2, 5).reshape((3, 1)))


def test_absolute_indexing_open_bound_assignment():
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(5, 10), UnitRange(5, 15)))
    field = common._field(np.zeros((5, 10)), domain=domain)

    field[D0(8) :] = 1.0

    expected = np.zeros((5, 10))
    expected[3:] = 1.0
    assert np.array_equal(field.ndarray, expected)


@pytest.mark.parametrize(
    "index",
    [
        slice(D0(3), None),
        _open_index_range(D0, 11, None),
        slice(None, D0(11)),
        _open_index_range(D0, None, 4),
        slice(D0(6), D0(11)),
        IndexRange(D0, UnitRange(4, 7)),
    ],
)
def test_absolute_indexing_closed_bound_out_of_bounds(index):
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(5, 10), UnitRange(5, 15)))
    field = common._field(np.ones((5, 10)), domain=domain)

    with pytest.raises(embedded_exceptions.IndexOutOfBounds):
        field[index]


def test_absolute_indexing_slice_step():
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(5, 10), UnitRange(5, 15)))
    field = common._field(np.ones((5, 10)), domain=domain)

    assert are_equal_fields(field[D0(6) : D0(8) : 1], field[IndexRange(D0, UnitRange(6, 8))])
    with pytest.raises(IndexError, match="step"):
        field[D0(6) : D0(8) : 2]


def test_absolute_indexing_value_return():
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(10, 20), UnitRange(5, 15)))
    field = common._field(np.reshape(np.arange(100, dtype=np.int32), (10, 10)), domain=domain)

    named_index = (Index(D0, 12), Index(D1, 6))
    assert isinstance(field, common.Field)
    value = field[named_index]

    assert isinstance(value, common.Field)
    assert value.as_scalar() == 21


@pytest.mark.parametrize(
    "index, expected_shape, expected_domain",
    [
        (
            (slice(None, 5), slice(None, 2)),
            (5, 2),
            Domain(IndexRange(D0, UnitRange(5, 10)), IndexRange(D1, UnitRange(2, 4))),
        ),
        (
            (slice(None, 5),),
            (5, 10),
            Domain(IndexRange(D0, UnitRange(5, 10)), IndexRange(D1, UnitRange(2, 12))),
        ),
        ((Ellipsis, 1), (10,), Domain(IndexRange(D0, UnitRange(5, 15)))),
        (
            (slice(2, 3), slice(5, 7)),
            (1, 2),
            Domain(IndexRange(D0, UnitRange(7, 8)), IndexRange(D1, UnitRange(7, 9))),
        ),
        ((slice(1, 2), 0), (1,), Domain(IndexRange(D0, UnitRange(6, 7)))),
    ],
)
def test_relative_indexing_slice_2D(index, expected_shape, expected_domain):
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(5, 15), UnitRange(2, 12)))
    field = common._field(np.ones((10, 10)), domain=domain)
    indexed_field = field[index]

    assert isinstance(indexed_field, common.Field)
    assert indexed_field.ndarray.shape == expected_shape
    assert indexed_field.domain == expected_domain


@pytest.mark.parametrize(
    "index, expected_shape, expected_domain",
    [
        ((1, slice(None), 2), (15,), Domain(dims=(D1,), ranges=(UnitRange(10, 25),))),
        (
            (slice(None), slice(None), 2),
            (10, 15),
            Domain(dims=(D0, D1), ranges=(UnitRange(5, 15), UnitRange(10, 25))),
        ),
        (
            (slice(None),),
            (10, 15, 10),
            Domain(
                dims=(D0, D1, D2), ranges=(UnitRange(5, 15), UnitRange(10, 25), UnitRange(10, 20))
            ),
        ),
        (
            (slice(None), slice(None), slice(None)),
            (10, 15, 10),
            Domain(
                dims=(D0, D1, D2), ranges=(UnitRange(5, 15), UnitRange(10, 25), UnitRange(10, 20))
            ),
        ),
        (
            (slice(None)),
            (10, 15, 10),
            Domain(
                dims=(D0, D1, D2), ranges=(UnitRange(5, 15), UnitRange(10, 25), UnitRange(10, 20))
            ),
        ),
        ((0, Ellipsis, 0), (15,), Domain(dims=(D1,), ranges=(UnitRange(10, 25),))),
        (
            Ellipsis,
            (10, 15, 10),
            Domain(
                dims=(D0, D1, D2), ranges=(UnitRange(5, 15), UnitRange(10, 25), UnitRange(10, 20))
            ),
        ),
    ],
)
def test_relative_indexing_slice_3D(index, expected_shape, expected_domain):
    domain = common.Domain(
        dims=(D0, D1, D2), ranges=(UnitRange(5, 15), UnitRange(10, 25), UnitRange(10, 20))
    )
    field = common._field(np.ones((10, 15, 10)), domain=domain)
    indexed_field = field[index]

    assert isinstance(indexed_field, common.Field)
    assert indexed_field.ndarray.shape == expected_shape
    assert indexed_field.domain == expected_domain


@pytest.mark.parametrize("index, expected_value", [((1, 0), 10), ((0, 1), 1)])
def test_relative_indexing_value_return(index, expected_value):
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(5, 15), UnitRange(2, 12)))
    field = common._field(np.reshape(np.arange(100, dtype=int), (10, 10)), domain=domain)
    indexed_field = field[index]

    assert indexed_field.as_scalar() == expected_value


@pytest.mark.parametrize("lazy_slice", [lambda f: f[13], lambda f: f[:5, :3, :2]])
def test_relative_indexing_out_of_bounds(lazy_slice):
    domain = common.Domain(dims=(D0, D1), ranges=(UnitRange(3, 13), UnitRange(-5, 5)))
    field = common._field(np.ones((10, 10)), domain=domain)

    with pytest.raises((embedded_exceptions.IndexOutOfBounds, IndexError)):
        lazy_slice(field)


@pytest.mark.parametrize("index", [D0, "1", (D0, D1)])
def test_field_unsupported_index(index):
    domain = common.Domain(dims=(D0,), ranges=(UnitRange(0, 10),))
    field = common._field(np.ones((10,)), domain=domain)
    with pytest.raises(IndexError, match="Unsupported index type"):
        field[index]


@pytest.mark.parametrize(
    "index, value",
    [
        ((1, 1), 42.0),
        (
            (1, slice(None)),
            common._field(
                np.ones((10,)) * 42.0, domain=common.Domain(IndexRange(D1, UnitRange(0, 10)))
            ),
        ),
    ],
)
def test_setitem(index, value):
    field = common._field(
        np.arange(100).reshape(10, 10),
        domain=common.Domain(dims=(D0, D1), ranges=(UnitRange(0, 10), UnitRange(0, 10))),
    )

    expected = np.copy(field.asnumpy())
    expected[index] = value.asnumpy() if isinstance(value, common.Field) else value

    field[index] = value

    assert np.allclose(field.ndarray, expected)


_ROW = np.arange(10) * 2.0


@pytest.mark.parametrize(
    "index, source, make_value",
    [
        ((1, 1), 42.0, lambda xp, v: v),
        ((1, 1), 42, lambda xp, v: v),
        ((1, 1), np.float32(42.5), lambda xp, v: v),
        (
            (1, slice(None)),
            _ROW,
            lambda xp, v: common._field(
                asarray(xp, v, dtype=np.float64),
                domain=common.Domain(IndexRange(D1, UnitRange(0, 10))),
            ),
        ),
        (
            (1, slice(None)),
            _ROW,
            lambda xp, v: common._field(
                asarray(xp, v, dtype=np.float32),
                domain=common.Domain(IndexRange(D1, UnitRange(0, 10))),
            ),
        ),
    ],
    ids=[
        "python-float",
        "python-int",
        "numpy-scalar",
        "field",
        "field-other-dtype",
    ],
)
def test_setitem_array_libraries(nd_array_implementation, index, source, make_value):
    xp = nd_array_implementation
    value = make_value(xp, source)
    field = common._field(
        asarray(xp, np.arange(100).reshape(10, 10), dtype=np.float64),
        domain=common.Domain(dims=(D0, D1), ranges=(UnitRange(0, 10), UnitRange(0, 10))),
    )
    expected = np.arange(100, dtype=np.float64).reshape(10, 10)
    expected[index] = source

    field[index] = value

    assert field.array_ns is xp
    assert field.dtype == core_defs.dtype(np.float64)
    assert np.array_equal(field.asnumpy(), expected)


@pytest.mark.parametrize("c_type, expected", [(np.longlong, np.int64), (np.intc, np.int32)])
def test_astype_c_type_alias(nd_array_implementation, c_type, expected):
    field = common._field(
        asarray(nd_array_implementation, [1.0, 2.0], dtype=np.float64),
        domain=common.Domain(IndexRange(D0, UnitRange(0, 2))),
    )

    result = fbuiltins.astype(field, c_type)

    assert result.dtype == core_defs.dtype(expected)
    assert np.array_equal(result.asnumpy(), np.asarray([1, 2], dtype=expected))


def _other_library_pairs():
    for field_xp in ND_ARRAY_IMPLEMENTATIONS:
        for value_xp in ND_ARRAY_IMPLEMENTATIONS:
            if field_xp is not value_xp:
                marks = pytest.mark.requires_gpu if is_cupy(field_xp) or is_cupy(value_xp) else ()
                yield pytest.param(
                    field_xp, value_xp, id=f"{field_xp.__name__}-{value_xp.__name__}", marks=marks
                )


@pytest.mark.parametrize("field_xp, value_xp", _other_library_pairs())
def test_setitem_field_of_other_library_raises(field_xp, value_xp):
    domain = common.Domain(IndexRange(D0, UnitRange(0, 3)))
    field = common._field(asarray(field_xp, np.arange(3), dtype=np.float64), domain=domain)
    value = common._field(asarray(value_xp, np.ones(3), dtype=np.float64), domain=domain)

    with pytest.raises(TypeError, match="Cannot assign"):
        field[...] = value


def test_setitem_plain_array_raises(nd_array_implementation):
    xp = nd_array_implementation
    field = common._field(
        asarray(xp, np.arange(3), dtype=np.float64),
        domain=common.Domain(IndexRange(D0, UnitRange(0, 3))),
    )

    with pytest.raises(TypeError, match=r"ndarray\[\.\.\.\]"):
        field[...] = asarray(xp, np.ones(3), dtype=np.float64)


def test_setitem_wrong_domain():
    field = common._field(
        np.arange(100).reshape(10, 10),
        domain=common.Domain(dims=(D0, D1), ranges=(UnitRange(0, 10), UnitRange(0, 10))),
    )

    value_incompatible = common._field(
        np.ones((10,)) * 42.0, domain=common.Domain(IndexRange(D1, UnitRange(-5, 5)))
    )

    with pytest.raises(ValueError, match=r"Incompatible 'Domain'.*"):
        field[(1, slice(None))] = value_incompatible


def test_nd_array_field_getstate_excludes_cached_properties():
    """Test that __getstate__ only serializes dataclass fields, excluding cached properties."""
    data = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    field = constructors.as_field((D0, D1), data)

    # Access a cached property to populate the cache
    _ = field.__gt_buffer_info__
    assert "__gt_buffer_info__" in field.__dict__

    state = field.__getstate__()

    # State should only contain dataclass instance fields (_domain, _ndarray)
    assert "_domain" in state
    assert "_ndarray" in state
    assert "array_ns" not in state  # ClassVar
    assert "__gt_buffer_info__" not in state
    assert "__dict__" not in state


def test_nd_array_field_pickle_roundtrip():
    """Test that NdArrayField can be pickled and unpickled correctly using getstate/setstate."""
    original = constructors.as_field((D0, D1), np.arange(12.0).reshape(3, 4))

    # Access cached property to ensure it's not included in serialization
    _ = original.__gt_buffer_info__
    assert "__gt_buffer_info__" in original.__dict__

    # Perform a real pickle roundtrip, exercising __getstate__ and __setstate__
    pickled = pickle.dumps(original)
    restored = pickle.loads(pickled)

    # Verify restoration
    assert restored.domain == original.domain
    assert np.array_equal(restored.ndarray, original.ndarray)
    assert restored.dtype == original.dtype
    assert restored.shape == original.shape
    # Cached property should not be present in the restored instance
    assert "__gt_buffer_info__" not in restored.__dict__


def test_nd_array_connectivity_field_buffer_info(nd_array_implementation):

    V = Dimension("V")
    E = Dimension("E")

    V_START, V_STOP = 2, 7
    E_START, E_STOP = 0, 10

    e2v_conn = common._connectivity(
        asarray(nd_array_implementation, np.roll(np.arange(E_START, E_STOP), 1), dtype=np.int32),
        domain=common.domain([common.index_range((E, (E_START, E_STOP)))]),
        codomain=V,
    )
    assert e2v_conn.array_ns is nd_array_implementation

    buffer_info = e2v_conn.__gt_buffer_info__
    assert buffer_info == array_ops.of(e2v_conn.ndarray).buffer_info(e2v_conn.ndarray)
    assert buffer_info.shape == (E_STOP - E_START,)
    assert buffer_info.dtype == core_defs.dtype(np.int32)
    assert buffer_info is e2v_conn.__gt_buffer_info__


def test_nd_array_connectivity_field_getstate_excludes_runtime_caches():
    V = Dimension("V")
    E = Dimension("E")

    e2v_conn = common._connectivity(
        np.asarray([2, 3, 4, 5]),
        domain=common.domain([common.index_range((E, (0, 4)))]),
        codomain=V,
    )

    _ = e2v_conn._inverse_image(UnitRange(2, 5))
    assert "_inverse_image_cache" in e2v_conn.__dict__

    _ = e2v_conn.__gt_buffer_info__
    assert "__gt_buffer_info__" in e2v_conn.__dict__

    state = e2v_conn.__getstate__()
    assert state["_codomain"] == V
    assert state["_skip_value"] is None
    assert "_inverse_image_cache" not in state
    assert "_restrict_cache" not in state
    assert "__gt_buffer_info__" not in state


def test_nd_array_connectivity_field_setstate_restores_state_without_caches():
    V = Dimension("V")
    E = Dimension("E")

    original = common._connectivity(
        np.asarray([2, 3, 4, 5]),
        domain=common.domain([common.index_range((E, (0, 4)))]),
        codomain=V,
        skip_value=-1,
    )
    restored = common._connectivity(
        np.asarray([0, 0, 0, 0]),
        domain=common.domain([common.index_range((E, (0, 4)))]),
        codomain=V,
    )

    restored = pickle.loads(pickle.dumps(original))

    assert restored.codomain == original.codomain
    assert restored.skip_value == original.skip_value
    assert np.array_equal(restored.ndarray, original.ndarray)
    assert "_inverse_image_cache" not in restored.__dict__
    assert "_restrict_cache" not in restored.__dict__
    assert "__gt_buffer_info__" not in restored.__dict__


def test_connectivity_field_inverse_image():
    V = Dimension("V")
    E = Dimension("E")

    V_START, V_STOP = 2, 7
    E_START, E_STOP = 0, 10

    e2v_conn = common._connectivity(
        np.roll(np.arange(E_START, E_STOP), 1),
        domain=common.domain([common.index_range((E, (E_START, E_STOP)))]),
        codomain=V,
    )

    # the table is [9, 0, 1, ..., 8]: values 2..6 sit at positions 3..7
    assert e2v_conn._inverse_image(UnitRange(V_START, V_STOP)) == common.domain({E: (3, 8)})


def test_connectivity_field_inverse_image_2d_domain():
    V = Dimension("V")
    C = Dimension("C")
    C2V = Dimension("C2V")

    V_START, V_STOP = 0, 3
    C_START, C_STOP = 0, 3
    C2V_START, C2V_STOP = 0, 3

    c2v_conn = common._connectivity(
        np.asarray([[0, 0, 2], [1, 1, 2], [2, 2, 2]]),
        domain=common.domain(
            [
                common.index_range((C, (C_START, C_STOP))),
                common.index_range((C2V, (C2V_START, C2V_STOP))),
            ]
        ),
        codomain=V,
    )

    # c2v_conn:
    #  ---C2V----
    #  |[[0 0 2]
    #  C [1 1 2]
    #  | [2 2 2]]

    # Test contiguous and non-contiguous ranges.
    # For the 'c2v_conn' defined above, the only valid range including 2
    # is [0, 3). Otherwise, the inverse image would be non-contiguous.
    image_range = UnitRange(V_START, V_STOP)
    result = c2v_conn._inverse_image(image_range)

    assert len(result) == 2
    assert result[0] == (C, UnitRange(C_START, C_STOP))
    assert result[1] == (C2V, UnitRange(C2V_START, C2V_STOP))

    result = c2v_conn._inverse_image(UnitRange(0, 2))
    assert len(result) == 2
    assert result[0] == (C, UnitRange(0, 2))
    assert result[1] == (C2V, UnitRange(0, 2))

    result = c2v_conn._inverse_image(UnitRange(0, 1))
    assert len(result) == 2
    assert result[0] == (C, UnitRange(0, 1))
    assert result[1] == (C2V, UnitRange(0, 2))

    result = c2v_conn._inverse_image(UnitRange(1, 2))
    assert len(result) == 2
    assert result[0] == (C, UnitRange(1, 2))
    assert result[1] == (C2V, UnitRange(0, 2))

    # the smallest hypercube, with out-of-range entries inside
    result = c2v_conn._inverse_image(UnitRange(1, 3))
    assert result == c2v_conn.domain

    result = c2v_conn._inverse_image(UnitRange(2, 3))
    assert result == c2v_conn.domain


def test_connectivity_field_inverse_image_non_contiguous():
    V = Dimension("V")
    E = Dimension("E")

    V_START, V_STOP = 2, 7
    E_START, E_STOP = 0, 10

    e2v_conn = common._connectivity(
        np.asarray([0, 1, 2, 3, 4, 9, 7, 5, 8, 6]),
        domain=common.domain([common.index_range((E, (E_START, E_STOP)))]),
        codomain=V,
    )

    result = e2v_conn._inverse_image(UnitRange(V_START, 5))
    assert result[0] == (E, UnitRange(V_START, 5))

    # the smallest hypercube, with out-of-range entries inside
    result = e2v_conn._inverse_image(UnitRange(V_START, 6))
    assert result[0] == (E, UnitRange(V_START, 8))

    result = e2v_conn._inverse_image(UnitRange(V_START, V_STOP))
    assert result[0] == (E, UnitRange(V_START, E_STOP))


def test_connectivity_field_inverse_image_2d_domain_skip_values():
    V = Dimension("V")
    C = Dimension("C")
    C2V = Dimension("C2V")

    V_START, V_STOP = 0, 3
    C_START, C_STOP = 0, 4
    C2V_START, C2V_STOP = 0, 4

    c2v_conn = common._connectivity(
        np.asarray([[-1, 0, 2, -1], [1, 1, 2, 2], [2, 2, -1, -1], [-1, 2, -1, -1]]),
        domain=common.domain(
            [
                common.index_range((C, (C_START, C_STOP))),
                common.index_range((C2V, (C2V_START, C2V_STOP))),
            ]
        ),
        codomain=V,
        skip_value=-1,
    )

    # c2v_conn:
    #  ---C2V---------
    #  |[[-1  0  2 -1]
    #  C [ 1  1  2  2]
    #  | [ 2  2 -1 -1]
    #  | [-1  2 -1 -1]]

    # skip values are part of the image: every row and column contains one
    for image_range in [
        UnitRange(V_START, V_STOP),
        *(UnitRange(*r) for r in [(0, 2), (0, 1), (1, 2), (1, 3), (2, 3), (3, 4)]),
    ]:
        assert c2v_conn._inverse_image(image_range) == c2v_conn.domain


@pytest.mark.parametrize(
    "index_array, image_ranges, expected",
    [
        ([0, 0, 1], [(0, 1)], [(0, 2)]),
        ([0, 1, 0], [(0, 1)], [(0, 3)]),
        ([0, -1, 0], [(0, 1)], [(0, 3)]),
        ([-1, 0, 1], [(0, 1)], [(1, 2)]),
        ([-1, 0, 1], [(0, 1), (-1, 0)], [(0, 2)]),
        ([[1, 1, 1], [1, 0, 0]], [(0, 1)], [(1, 2), (1, 3)]),
        ([[1, 0, -1], [1, 0, 0]], [(0, 1)], [(0, 2), (1, 3)]),
        ([[1, 0, -1], [-1, -1, -1]], [(0, 1), (-1, 0)], [(0, 2), (0, 3)]),
        ([[0, 1, 0], [1, 0, 0]], [(0, 1)], [(0, 2), (0, 3)]),
        ([5, 0, 9, 3, 7], [(0, 1), (3, 4)], [(1, 4)]),
        ([1, 2, 3], [(0, 1)], None),
        ([-1, -1, 1], [(0, 1), (-1, 0)], [(0, 2)]),
        ([2, 2, 1], [(0, 1), (-1, 0)], None),
    ],
)
def test_inverse_image_box(index_array, image_ranges, expected):
    index_array = np.asarray(index_array)

    if expected is not None:
        expected = tuple(slice(*e) for e in expected)

    result = nd_array_field._inverse_image_box(
        index_array, [common.UnitRange(*r) for r in image_ranges], np
    )

    assert result == expected


@pytest.mark.uses_concat_where
@pytest.mark.parametrize(
    "cond, true_data, false_data, expected",
    [
        (D0 == 0, ([0, 0], None), ([1, 1], None), ([0, 1], None)),
        (D0 == -1, ([0, 0], {D0: (-1, 1)}), ([1, 1], {D0: (0, 2)}), ([0, 1, 1], {D0: (-1, 2)})),
        (D0 < 0, ([0, 0], {D0: (-2, 0)}), ([1, 1], {D0: (0, 2)}), ([0, 0, 1, 1], {D0: (-2, 2)})),
        (D0 == 1, ([0, 0, 0], None), ([1, 1, 1], None), ([1, 0, 1], None)),
        # non-contiguous domain
        (D0 <= 0, ([0, 0], {D0: (-2, 0)}), ([1, 1], {D0: (0, 2)}), None),
        # empty result domain
        (
            D0 < 0,
            ([0, 0], {D0: (0, 2)}),
            ([1, 1], {D0: (-2, 0)}),
            ([], {D0: (0, 0)}),
        ),
        # broadcasting from scalar (needs infinite domain support)
        pytest.param(
            D0 == 0,
            ([0, 0], None),
            (1, None),
            ([0, 1], None),
            marks=[
                pytest.mark.embedded_concat_where_infinite_domain,
                pytest.mark.xfail(reason="requires infinite domain support"),
            ],
        ),
    ],
)
def test_concat_where(
    nd_array_implementation,
    cond: common.Domain,
    true_data: tuple[list[int], Optional[common.DomainLike]],
    false_data: tuple[list[int], Optional[common.DomainLike]],
    expected: Optional[tuple[list[int], Optional[common.DomainLike]]],
):
    true_lst, true_domain = true_data
    false_lst, false_domain = false_data

    true_field = _make_field_or_scalar(
        true_lst,
        nd_array_implementation=nd_array_implementation,
        domain=common.domain(true_domain) if true_domain is not None else None,
        dtype=np.int32,
    )
    false_field = _make_field_or_scalar(
        false_lst,
        nd_array_implementation=nd_array_implementation,
        domain=common.domain(false_domain) if false_domain is not None else None,
        dtype=np.int32,
    )

    if expected is None:
        with pytest.raises(embedded_exceptions.NonContiguousDomain):
            nd_array_field._concat_where(cond, true_field, false_field)
    else:
        expected_lst, expected_domain_like = expected
        expected_array = np.asarray(expected_lst)
        expected_domain = (
            common.domain(expected_domain_like)
            if expected_domain_like is not None
            else _make_default_domain(expected_array.shape)
        )

        result = nd_array_field._concat_where(cond, true_field, false_field)

        assert expected_domain == result.domain
        np.testing.assert_allclose(result.asnumpy(), expected_array)


@pytest.mark.parametrize(
    "domain, expected",
    [
        # finite domain → two complement regions (left and right of the domain)
        (
            common.Domain(dims=(D0,), ranges=(UnitRange(2, 5),)),
            (
                common.Domain(dims=(D0,), ranges=(UnitRange(common.Infinity.NEGATIVE, 2),)),
                common.Domain(dims=(D0,), ranges=(UnitRange(5, common.Infinity.POSITIVE),)),
            ),
        ),
        # single-point domain
        (
            D0 == 3,
            (
                common.Domain(dims=(D0,), ranges=(UnitRange(common.Infinity.NEGATIVE, 3),)),
                common.Domain(dims=(D0,), ranges=(UnitRange(4, common.Infinity.POSITIVE),)),
            ),
        ),
        # open on the left (D0 < 5) → only a right complement
        (
            common.Domain(dims=(D0,), ranges=(UnitRange(common.Infinity.NEGATIVE, 5),)),
            (common.Domain(dims=(D0,), ranges=(UnitRange(5, common.Infinity.POSITIVE),)),),
        ),
        # open on the right (D0 >= 5) → only a left complement
        (
            common.Domain(dims=(D0,), ranges=(UnitRange(5, common.Infinity.POSITIVE),)),
            (common.Domain(dims=(D0,), ranges=(UnitRange(common.Infinity.NEGATIVE, 5),)),),
        ),
        # full line (both infinite) → empty complement
        (
            common.Domain(
                dims=(D0,),
                ranges=(UnitRange(common.Infinity.NEGATIVE, common.Infinity.POSITIVE),),
            ),
            (),
        ),
        # empty domain → complement is the full line
        (
            common.Domain(dims=(D0,), ranges=(UnitRange(3, 3),)),
            (common.Domain(dims=(D0,), ranges=(UnitRange.infinite(),)),),
        ),
    ],
)
def test_invert_domain(domain, expected):
    result = nd_array_field._invert_domain(domain)
    assert result == expected


@pytest.mark.uses_concat_where
@pytest.mark.parametrize(
    "fields_data, dim, expected_data, expect_error",
    [
        # two adjacent fields, already ordered
        (
            [([1, 2], {D0: (0, 2)}), ([3, 4], {D0: (2, 4)})],
            D0,
            ([1, 2, 3, 4], {D0: (0, 4)}),
            None,
        ),
        # two adjacent fields, reverse order → _concat sorts them
        (
            [([3, 4], {D0: (2, 4)}), ([1, 2], {D0: (0, 2)})],
            D0,
            ([1, 2, 3, 4], {D0: (0, 4)}),
            None,
        ),
        # three fields
        (
            [([1], {D0: (0, 1)}), ([2], {D0: (1, 2)}), ([3], {D0: (2, 3)})],
            D0,
            ([1, 2, 3], {D0: (0, 3)}),
            None,
        ),
        # single field (trivial concat)
        (
            [([10, 20, 30], {D0: (5, 8)})],
            D0,
            ([10, 20, 30], {D0: (5, 8)}),
            None,
        ),
        # gap between fields → NonContiguousDomain
        (
            [([1, 2], {D0: (0, 2)}), ([3, 4], {D0: (3, 5)})],
            D0,
            None,
            embedded_exceptions.NonContiguousDomain,
        ),
        # overlapping fields → ValueError
        (
            [([1, 2, 3], {D0: (0, 3)}), ([4, 5, 6], {D0: (2, 5)})],
            D0,
            None,
            ValueError,
        ),
        # three fields: first two overlap, third is disjoint from both
        (
            [
                ([1, 2], {D0: (0, 2)}),
                ([3, 4], {D0: (1, 3)}),
                ([5, 6], {D0: (10, 12)}),
            ],
            D0,
            None,
            ValueError,
        ),
        # negative domain indices
        (
            [([1, 2], {D0: (-3, -1)}), ([3], {D0: (-1, 0)})],
            D0,
            ([1, 2, 3], {D0: (-3, 0)}),
            None,
        ),
    ],
)
def test_concat(fields_data, dim, expected_data, expect_error):
    fields = [
        common._field(np.asarray(data, dtype=np.int32), domain=common.domain(domain))
        for data, domain in fields_data
    ]

    if expect_error is not None:
        with pytest.raises(expect_error):
            nd_array_field._concat(*fields, dim=dim)
    else:
        expected_array = np.asarray(expected_data[0], dtype=np.int32)
        expected_domain = common.domain(expected_data[1])

        result = nd_array_field._concat(*fields, dim=dim)

        assert result.domain == expected_domain
        np.testing.assert_allclose(result.asnumpy(), expected_array)


def test_connectivity_field_setitem_raises():
    conn = common._connectivity(
        np.asarray([[0, 1], [-1, -1]]),
        codomain=D0,
        domain=common.domain({D1: (0, 2), D2: (0, 2)}),
        skip_value=-1,
    )

    with pytest.raises(TypeError, match="item assignment"):
        conn[Index(D1, 1)] = np.asarray([0, 1])


def test_connectivity_field_restrict_keeps_inverse_image_cache(monkeypatch):
    V = Dimension("V")
    E = Dimension("E")
    E2VDim = Dimension("E2V", kind=DimensionKind.LOCAL)
    conn = common._connectivity(
        np.asarray([[0, 1], [1, 2], [2, 3]]),
        codomain=V,
        domain=common.domain({E: (0, 3), E2VDim: (0, 2)}),
    )
    field = common._field(np.asarray([10.0, 20.0]), domain=common.domain({V: (0, 2)}))
    calls = 0
    inverse_image_box = nd_array_field._inverse_image_box

    def counting_inverse_image_box(*args, **kwargs):
        nonlocal calls
        calls += 1
        return inverse_image_box(*args, **kwargs)

    monkeypatch.setattr(nd_array_field, "_inverse_image_box", counting_inverse_image_box)

    for _ in range(3):
        result = field.premap(conn[Index(E2VDim, 0)])

    assert calls == 1
    assert result.domain == common.domain({E: (0, 2)})
    np.testing.assert_array_equal(result.asnumpy(), [10.0, 20.0])


def _scan_cumsum(x, k_dim):
    from gt4py.next.embedded import context as embedded_context, operators

    scan = operators.ScanOperator(lambda state, v: state + v, forward=True, init=0.0, axis=k_dim)
    with embedded_context.update(
        column_ranges=(IndexRange(k_dim, UnitRange(0, 4)),), offset_provider={}
    ):
        return scan(x)


def test_scan_result_in_namespace_and_on_device_of_inputs(nd_array_implementation):
    K = Dimension("K", kind=DimensionKind.VERTICAL)
    data = asarray(nd_array_implementation, np.ones(4), dtype=np.float64)

    result = _scan_cumsum(common._field(data, domain=common.domain({K: 4})), K)

    assert array_api_compat.array_namespace(result.ndarray) is array_api_compat.array_namespace(
        data
    )
    assert array_api_compat.device(result.ndarray) == array_api_compat.device(data)
    np.testing.assert_array_equal(result.asnumpy(), [1.0, 2.0, 3.0, 4.0])


def test_scan_result_on_non_default_device_of_inputs():
    K = Dimension("K", kind=DimensionKind.VERTICAL)
    data = strict_array_on_device1(np.ones(4))

    result = _scan_cumsum(common._field(data, domain=common.domain({K: 4})), K)

    assert result.ndarray.device == data.device
    np.testing.assert_array_equal(result.asnumpy(), [1.0, 2.0, 3.0, 4.0])


def test_index_field_is_unbounded():
    field = index(D0)

    assert field.domain == Domain(IndexRange(D0, UnitRange.infinite()))
    assert field.dtype == core_defs.dtype(fbuiltins.IndexType)
    with pytest.raises(NotImplementedError, match="has no values on the unbounded domain"):
        field.ndarray


def test_index_field_restricted_to_range_and_index():
    field = index(D0)

    on_range = field[IndexRange(D0, UnitRange(-1, 3))]
    assert on_range.domain == common.domain({D0: (-1, 3)})
    assert on_range.dtype == core_defs.dtype(fbuiltins.IndexType)
    np.testing.assert_array_equal(on_range.asnumpy(), [-1, 0, 1, 2])

    # an index of another dimension does not select anything
    assert field[(Index(D1, 0), Index(D0, 5))].as_scalar() == 5
    assert field[Index(D1, 0)].domain == field.domain


def test_index_field_takes_bounds_and_array_library_from_other_field(nd_array_implementation):
    data = asarray(nd_array_implementation, np.full((3, 2), 10, dtype=np.int32))
    field = common._field(data, domain=common.domain({D0: (2, 5), D1: 2}))

    for result in (field + index(D0), index(D0) + field):
        assert isinstance(result, nd_array_field.NdArrayField)
        assert result.domain == field.domain
        assert array_api_compat.array_namespace(result.ndarray) is array_api_compat.array_namespace(
            data
        )
        np.testing.assert_array_equal(result.asnumpy(), [[12, 12], [13, 13], [14, 14]])

    mask = fbuiltins.where(index(D0) < field - 7, field, 0)
    np.testing.assert_array_equal(mask.asnumpy(), [[10, 10], [0, 0], [0, 0]])


def test_operations_on_index_field_without_other_bounds_are_lazy(nd_array_implementation):
    # each of these is unbounded in D0, and gets its values from the field it is combined with last
    data = asarray(nd_array_implementation, np.asarray([10, 20, 30, 40], dtype=np.int32))
    field = common._field(data, domain=common.domain({D0: (1, 5)}))
    per_d1 = common._field(
        asarray(nd_array_implementation, np.asarray([2, 4], dtype=np.int32)),
        domain=common.domain({D1: 2}),
    )

    lazy_fields = {
        "scalar": (index(D0) + 1) * 2,  # 4, 6, 8, 10
        "comparison": index(D0) < 3,  # True, True, False, False
        "astype": fbuiltins.astype(index(D0), np.float64) / 2.0,  # 0.5, 1.0, 1.5, 2.0
        "shift": index(D0)(D0 + 1),  # 2, 3, 4, 5
        "builtin": fbuiltins.maximum(index(D0), 3),  # 3, 3, 3, 4
    }
    for lazy_field in lazy_fields.values():
        assert isinstance(lazy_field, nd_array_field.LazyField)
        assert lazy_field.domain == Domain(IndexRange(D0, UnitRange.infinite()))
    assert lazy_fields["comparison"].dtype == core_defs.dtype(bool)
    assert lazy_fields["astype"].dtype == core_defs.dtype(np.float64)

    np.testing.assert_array_equal((field + lazy_fields["scalar"]).asnumpy(), [14, 26, 38, 50])
    np.testing.assert_array_equal(
        fbuiltins.where(lazy_fields["comparison"], field, 0).asnumpy(), [10, 20, 0, 0]
    )
    np.testing.assert_array_equal(
        (lazy_fields["astype"] * fbuiltins.astype(field, np.float64)).asnumpy(),
        [5.0, 20.0, 45.0, 80.0],
    )
    np.testing.assert_array_equal((field + lazy_fields["shift"]).asnumpy(), [12, 23, 34, 45])
    np.testing.assert_array_equal((field + lazy_fields["builtin"]).asnumpy(), [13, 23, 33, 44])

    # a field without D0 does not bound it: the mask of the levels below a per-column depth
    below = index(D0) < per_d1
    assert isinstance(below, nd_array_field.LazyField)
    assert below.domain == Domain(
        IndexRange(D0, UnitRange.infinite()), IndexRange(D1, UnitRange(0, 2))
    )
    result = fbuiltins.where(below, field, 0)
    assert isinstance(result, nd_array_field.NdArrayField)
    assert array_api_compat.array_namespace(result.ndarray) is array_api_compat.array_namespace(
        data
    )
    np.testing.assert_array_equal(result.asnumpy(), [[10, 10], [0, 20], [0, 30], [0, 0]])


def test_broadcast_index_field():
    field = fbuiltins.broadcast(index(D0), (D0, D1))

    assert field.domain == Domain(
        IndexRange(D0, UnitRange.infinite()), IndexRange(D1, UnitRange.infinite())
    )
    ones = common._field(np.ones((2, 3), dtype=np.int32), domain=common.domain({D0: 2, D1: 3}))
    np.testing.assert_array_equal((field * ones).asnumpy(), [[0, 0, 0], [1, 1, 1]])


def test_assign_index_field(nd_array_implementation):
    target = common._field(
        asarray(nd_array_implementation, np.zeros((3, 2), dtype=np.int32)),
        domain=common.domain({D0: (2, 5), D1: 2}),
    )
    domain = common.domain({D0: (3, 5)})

    target[(IndexRange(D0, UnitRange(3, 5)), Index(D1, 1))] = (index(D0) * 10)[domain]

    np.testing.assert_array_equal(target.asnumpy(), [[0, 0], [0, 30], [0, 40]])


def test_index_field_unsupported_operations():
    field = index(D0)

    with pytest.raises(NotImplementedError, match="has no values on the unbounded domain"):
        field[0]
    with pytest.raises(NotImplementedError, match="has no values on the unbounded domain"):
        (field + 1)[IndexRange(D0, UnitRange(0, common.Infinity.POSITIVE))].ndarray
    with pytest.raises(NotImplementedError, match="has no values on the unbounded domain"):
        concat_where(D0 < 2, field, common._field(np.ones(4), domain=common.domain({D0: 4})))
