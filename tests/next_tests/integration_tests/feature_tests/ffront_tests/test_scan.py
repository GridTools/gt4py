# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from functools import reduce

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import common, errors, float64, int32, neighbor_sum, scan
from gt4py.next.embedded import exceptions as embedded_exceptions
from gt4py.next.experimental import concat_where
from gt4py.next.ffront.decorator import program, scan_operator

from next_tests.integration_tests import cases
from next_tests.integration_tests.cases import (
    Edge,
    IDim,
    JDim,
    KDim,
    KHalfDim,
    V2E,
    V2EDim,
    Vertex,
    cartesian_case,
    unstructured_case,
    unstructured_case_3d,
)
from next_tests.integration_tests.cases_utils import (
    exec_alloc_descriptor,
    mesh_descriptor,
)


@pytest.mark.uses_scan
def test_scalar_scan(cartesian_case):
    @gtx.scan_operator(
        range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=(0.0)
    )
    def testee_scan(state: float, qc_in: float, scalar: float) -> float:
        qc = qc_in + state + scalar
        return qc

    @gtx.program
    def testee(qc: cases.IKFloatField, scalar: float):
        testee_scan(qc, scalar, out=qc)

    qc = cases.allocate(cartesian_case, testee, "qc").zeros()()
    scalar = 1.0
    isize = cartesian_case.default_sizes[IDim]
    ksize = cartesian_case.default_sizes[KDim]
    expected = np.full((isize, ksize), np.arange(start=1, stop=ksize + 1, step=1).astype(float64))

    cases.verify(cartesian_case, testee, qc, scalar, inout=qc, ref=expected)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_tuple_args
def test_tuple_scalar_scan(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def testee_scan(
        state: float, qc_in: float, tuple_scalar: tuple[float, tuple[float, float]]
    ) -> float:
        return (qc_in + state + tuple_scalar[1][0] + tuple_scalar[1][1]) / tuple_scalar[0]

    @gtx.field_operator
    def testee_op(
        qc: cases.IKFloatField, tuple_scalar: tuple[float, tuple[float, float]]
    ) -> cases.IKFloatField:
        return testee_scan(qc, tuple_scalar)

    qc = cases.allocate(cartesian_case, testee_op, "qc").zeros()()
    tuple_scalar = (1.0, (1.0, 0.0))
    isize = cartesian_case.default_sizes[IDim]
    ksize = cartesian_case.default_sizes[KDim]
    expected = np.full((isize, ksize), np.arange(start=1.0, stop=ksize + 1), dtype=float)
    cases.verify(cartesian_case, testee_op, qc, tuple_scalar, out=qc, ref=expected)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_tuple_returns
def test_scan_with_let_bound_field_inputs(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def testee_scan(state: float, a: float, b: float, c: float) -> float:
        return a * state + b - c

    @gtx.field_operator
    def assemble(
        x: cases.IKFloatField,
    ) -> tuple[cases.IKFloatField, cases.IKFloatField, cases.IKFloatField]:
        a = 2.0 * x
        c = 3.0 * x
        return a, x - a - c, c

    @gtx.field_operator
    def testee(x: cases.IKFloatField) -> cases.IKFloatField:
        a, b, c = assemble(x)
        return testee_scan(a, b + 1.0, c)

    x = cases.allocate(cartesian_case, testee, "x")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()

    x_np = x.asnumpy()
    a, c = 2.0 * x_np, 3.0 * x_np
    b = x_np - a - c + 1.0
    expected = np.zeros_like(x_np)
    state = np.zeros(x_np.shape[0])
    for k in range(x_np.shape[1]):
        state = a[:, k] * state + b[:, k] - c[:, k]
        expected[:, k] = state

    cases.verify(cartesian_case, testee, x, out=out, ref=expected)


@pytest.mark.uses_cartesian_shift
@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scalar_scan_vertical_offset(cartesian_case):
    @gtx.scan_operator(
        range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=(0.0)
    )
    def testee_scan(state: float, inp: float) -> float:
        return inp

    @gtx.field_operator
    def testee(inp: gtx.Field[[KDim], float]) -> gtx.Field[[KDim], float]:
        return testee_scan(inp(KDim + 1))

    inp = cases.allocate(
        cartesian_case,
        testee,
        "inp",
        extend={KDim: (0, 1)},
        strategy=cases.UniqueInitializer(start=2),
    )()
    out = cases.allocate(cartesian_case, testee, "inp").zeros()()
    ksize = cartesian_case.default_sizes[KDim]
    expected = np.full((ksize), np.arange(start=3, stop=ksize + 3, step=1).astype(float64))

    cases.verify(cartesian_case, testee, inp, out=out, ref=expected)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_unused_parameter(cartesian_case):
    @gtx.scan_operator(
        range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=(0.0)
    )
    def testee_scan(state: float, inp: float, unused: float) -> float:
        return state + inp

    @gtx.field_operator
    def testee(
        inp: gtx.Field[[KDim], float], unused: gtx.Field[[KDim], float]
    ) -> gtx.Field[[KDim], float]:
        return testee_scan(inp, unused)

    inp = cases.allocate(cartesian_case, testee, "inp")()
    unused = cases.allocate(cartesian_case, testee, "unused")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    cases.verify(
        cartesian_case,
        testee,
        inp,
        unused,
        out=out,
        ref=np.cumsum(inp.asnumpy(), axis=0),
    )


@pytest.mark.uses_scan
def test_scans_on_different_axes_in_program(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def scan_k(state: float, inp: float) -> float:
        return state + inp

    @gtx.scan_operator(
        range=(KHalfDim, 0, cartesian_case.default_sizes[KHalfDim]), forward=False, init=0.0
    )
    def scan_khalf(state: float, inp: float) -> float:
        return state + inp

    @gtx.program
    def testee(
        a: gtx.Field[[IDim, KDim], float],
        b: gtx.Field[[IDim, KHalfDim], float],
        out_a: gtx.Field[[IDim, KDim], float],
        out_b: gtx.Field[[IDim, KHalfDim], float],
    ):
        scan_k(a, out=out_a)
        scan_khalf(b, out=out_b)

    a = cases.allocate(cartesian_case, testee, "a")()
    b = cases.allocate(cartesian_case, testee, "b")()
    out_a = cases.allocate(cartesian_case, testee, "out_a").zeros()()
    out_b = cases.allocate(cartesian_case, testee, "out_b").zeros()()

    cases.run(cartesian_case, testee, a, b, out_a, out_b)

    np.testing.assert_allclose(out_a.asnumpy(), np.cumsum(a.asnumpy(), axis=1))
    np.testing.assert_allclose(
        out_b.asnumpy(), np.flip(np.cumsum(np.flip(b.asnumpy(), axis=1), axis=1), axis=1)
    )


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_tuple_returns
@pytest.mark.uses_scalar_in_domain
def test_scan_with_tuple_domain_on_different_vertical_dims(cartesian_case):
    @gtx.scan_operator(
        range=(KHalfDim, 0, cartesian_case.default_sizes[KHalfDim]), forward=True, init=0.0
    )
    def cumsum(state: float, inp: float) -> float:
        return state + inp

    @gtx.field_operator
    def testee_op(
        a: gtx.Field[[IDim, KHalfDim], float], b: cases.IKFloatField
    ) -> tuple[gtx.Field[[IDim, KHalfDim], float], cases.IKFloatField]:
        return cumsum(a), b + 1.0

    @gtx.program
    def testee(
        a: gtx.Field[[IDim, KHalfDim], float],
        b: cases.IKFloatField,
        out_a: gtx.Field[[IDim, KHalfDim], float],
        out_b: cases.IKFloatField,
        isize: int32,
        ksize: int32,
    ):
        testee_op(
            a,
            b,
            out=(out_a, out_b),
            domain=(
                {IDim: (0, isize), KHalfDim: (0, ksize)},
                {IDim: (0, isize), KDim: (0, ksize)},
            ),
        )

    isize = cartesian_case.default_sizes[IDim]
    ksize = cartesian_case.default_sizes[KHalfDim]
    a = cases.allocate(cartesian_case, testee, "a")()
    b = cases.allocate(cartesian_case, testee, "b")()
    out_a = cases.allocate(cartesian_case, testee, "out_a").zeros()()
    out_b = cases.allocate(cartesian_case, testee, "out_b").zeros()()

    cases.run(cartesian_case, testee, a, b, out_a, out_b, isize, ksize)

    np.testing.assert_allclose(
        out_a.asnumpy()[:, :ksize], np.cumsum(a.asnumpy()[:, :ksize], axis=1)
    )
    np.testing.assert_allclose(out_b.asnumpy()[:, :ksize], b.asnumpy()[:, :ksize] + 1.0)


@pytest.mark.uses_scan
def test_scan_over_axis_not_in_inputs(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def cumsum(state: float, inp: float) -> float:
        return state + inp

    @gtx.program
    def testee(a: cases.IFloatField, out: cases.IKFloatField):
        cumsum(a, out=out)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, "out").zeros()()
    ksize = cartesian_case.default_sizes[KDim]

    cases.verify(
        cartesian_case,
        testee,
        a,
        out,
        inout=out,
        ref=a.asnumpy()[:, np.newaxis] * np.arange(1, ksize + 1),
    )


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_over_axis_not_in_inputs_combined_with_field(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def cumsum(state: float, inp: float) -> float:
        return state + inp

    @gtx.field_operator
    def testee(a: cases.IFloatField, b: cases.IKFloatField) -> cases.IKFloatField:
        return cumsum(a) + b

    ksize = cartesian_case.default_sizes[KDim]

    cases.verify_with_default_data(
        cartesian_case,
        testee,
        ref=lambda a, b: a[:, np.newaxis] * np.arange(1, ksize + 1) + b,
    )


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_combined_with_field_on_another_vertical_dim(cartesian_case):
    LDim = gtx.Dimension("LDim", kind=gtx.DimensionKind.VERTICAL)

    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def cumsum(state: float, inp: float) -> float:
        return state + inp

    @gtx.field_operator
    def testee(
        a: cases.IKFloatField, b: gtx.Field[[IDim, KDim, LDim], float]
    ) -> gtx.Field[[IDim, KDim, LDim], float]:
        return cumsum(a) + b

    isize, ksize, lsize = cartesian_case.default_sizes[IDim], cartesian_case.default_sizes[KDim], 3
    a = cartesian_case.as_field([IDim, KDim], np.random.rand(isize, ksize))
    b = cartesian_case.as_field([IDim, KDim, LDim], np.random.rand(isize, ksize, lsize))
    out = cartesian_case.as_field([IDim, KDim, LDim], np.zeros((isize, ksize, lsize)))

    cases.verify(
        cartesian_case,
        testee,
        a,
        b,
        out=out,
        ref=np.cumsum(a.asnumpy(), axis=1)[:, :, np.newaxis] + b.asnumpy(),
    )


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_cartesian_shift
@pytest.mark.uses_concat_where
def test_scan_on_shifted_input_in_concat_where(cartesian_case):
    @gtx.scan_operator(range=(KDim, 1, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def cumsum(state: float, inp: float) -> float:
        return state + inp

    @gtx.field_operator
    def testee(a: cases.IKFloatField) -> cases.IKFloatField:
        return concat_where(KDim > 0, cumsum(a(KDim - 1)), -a)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    def ref(a):
        res = -a.copy()
        res[:, 1:] = np.cumsum(a[:, :-1], axis=1)
        return res

    cases.verify(cartesian_case, testee, a, out=out, ref=ref(a.asnumpy()))


@pytest.mark.uses_scan
@pytest.mark.uses_scan_without_field_args
@pytest.mark.parametrize("forward", [True, False])
def test_fieldop_from_scan(cartesian_case, forward):
    init = 1.0
    expected = np.arange(init + 1.0, init + 1.0 + cartesian_case.default_sizes[KDim], 1)
    out = cartesian_case.as_field([KDim], np.zeros((cartesian_case.default_sizes[KDim],)))

    if not forward:
        expected = np.flip(expected)

    @gtx.field_operator
    def add(carry: float, foo: float) -> float:
        return carry + foo

    @gtx.scan_operator(
        range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=forward, init=init
    )
    def simple_scan_operator(carry: float) -> float:
        return add(carry, 1.0)

    cases.verify(cartesian_case, simple_scan_operator, out=out, ref=expected)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_nested
@pytest.mark.uses_scan_in_field_operator
def test_solve_triag(cartesian_case):
    @gtx.scan_operator(
        range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=(0.0, 0.0)
    )
    def tridiag_forward(
        state: tuple[float, float], a: float, b: float, c: float, d: float
    ) -> tuple[float, float]:
        return (c / (b - a * state[0]), (d - a * state[1]) / (b - a * state[0]))

    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=False, init=0.0)
    def tridiag_backward(x_kp1: float, cp: float, dp: float) -> float:
        return dp - cp * x_kp1

    @gtx.field_operator
    def solve_tridiag(
        a: cases.IJKFloatField,
        b: cases.IJKFloatField,
        c: cases.IJKFloatField,
        d: cases.IJKFloatField,
    ) -> cases.IJKFloatField:
        cp, dp = tridiag_forward(a, b, c, d)
        return tridiag_backward(cp, dp)

    def expected(a, b, c, d):
        shape = tuple(cartesian_case.default_sizes[dim] for dim in [IDim, JDim, KDim])
        matrices = np.zeros(shape + shape[-1:])
        i = np.arange(shape[2])
        matrices[:, :, i[1:], i[:-1]] = a[:, :, 1:]
        matrices[:, :, i, i] = b
        matrices[:, :, i[:-1], i[1:]] = c[:, :, :-1]
        # Changed in NumPY version 2.0: In a linear matrix equation ax = b, the b array
        # is only treated as a shape (M,) column vector if it is exactly 1-dimensional.
        # In all other instances it is treated as a stack of (M, K) matrices. Therefore
        # below we add an extra dimension (K) of size 1. Previously b would be treated
        # as a stack of (M,) vectors if b.ndim was equal to a.ndim - 1.
        # Refer to https://numpy.org/doc/2.0/reference/generated/numpy.linalg.solve.html
        d_ext = np.empty(shape=(*shape, 1))
        d_ext[:, :, :, 0] = d
        x = np.linalg.solve(matrices, d_ext)
        return x[:, :, :, 0]

    cases.verify_with_default_data(cartesian_case, solve_tridiag, ref=expected)


@pytest.mark.uses_scan_carry_in_control_flow
@pytest.mark.uses_scan
def test_ternary_scan(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def simple_scan_operator(carry: float, a: float) -> float:
        return carry if carry > a else carry + 1.0

    k_size = cartesian_case.default_sizes[KDim]
    a = cartesian_case.as_field([KDim], 4.0 * np.ones((k_size,)))
    out = cartesian_case.as_field([KDim], np.zeros((k_size,)))

    cases.verify(
        cartesian_case,
        simple_scan_operator,
        a,
        out=out,
        ref=np.asarray([i if i <= 4.0 else 4.0 + 1 for i in range(1, k_size + 1)]),
    )


@pytest.mark.parametrize("forward", [True, False])
@pytest.mark.uses_scan
@pytest.mark.uses_scan_without_field_args
@pytest.mark.uses_tuple_returns
def test_scan_nested_tuple_output(forward, cartesian_case):
    init = (1, (2, 3))
    k_size = cartesian_case.default_sizes[KDim]
    expected = np.arange(1, 1 + k_size, 1, dtype=int32)
    if not forward:
        expected = np.flip(expected)

    @gtx.scan_operator(
        range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=forward, init=init
    )
    def simple_scan_operator(
        carry: tuple[int32, tuple[int32, int32]],
    ) -> tuple[int32, tuple[int32, int32]]:
        return (carry[0] + 1, (carry[1][0] + 1, carry[1][1] + 1))

    @gtx.program
    def testee(out: tuple[cases.KField, tuple[cases.KField, cases.KField]]):
        simple_scan_operator(out=out)

    cases.verify_with_default_data(
        cartesian_case,
        testee,
        ref=lambda: (expected + 1.0, (expected + 2.0, expected + 3.0)),
        comparison=lambda ref, out: (
            np.all(out[0] == ref[0])
            and np.all(out[1][0] == ref[1][0])
            and np.all(out[1][1] == ref[1][1])
        ),
    )


@pytest.mark.uses_scan
@pytest.mark.uses_tuple_args
def test_scan_nested_tuple_input(cartesian_case):
    init = 1.0
    k_size = cartesian_case.default_sizes[KDim]

    inp1_np = np.ones((k_size,))
    inp2_np = np.arange(0.0, k_size, 1)
    inp1 = cartesian_case.as_field([KDim], inp1_np)
    inp2 = cartesian_case.as_field([KDim], inp2_np)
    out = cartesian_case.as_field([KDim], np.zeros((k_size,)))

    def prev_levels_iterator(i):
        return range(i + 1)

    expected = np.asarray(
        [
            reduce(lambda prev, i: prev + inp1_np[i] + inp2_np[i], prev_levels_iterator(i), init)
            for i in range(k_size)
        ]
    )

    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=init)
    def simple_scan_operator(carry: float, a: tuple[float, float]) -> float:
        return carry + a[0] + a[1]

    cases.verify(cartesian_case, simple_scan_operator, (inp1, inp2), out=out, ref=expected)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_tuple_args
def test_scan_different_domain_in_tuple(cartesian_case):
    init = 1.0
    i_size = cartesian_case.default_sizes[IDim]
    k_size = cartesian_case.default_sizes[KDim]

    inp1_np = np.ones((i_size + 1, k_size))  # i_size bigger than in the other argument
    inp2_np = np.fromfunction(lambda i, k: k, shape=(i_size, k_size), dtype=float)
    inp1 = cartesian_case.as_field([IDim, KDim], inp1_np)
    inp2 = cartesian_case.as_field([IDim, KDim], inp2_np)
    out = cartesian_case.as_field([IDim, KDim], np.zeros((i_size, k_size)))

    def prev_levels_iterator(i):
        return range(i + 1)

    expected = np.asarray(
        [
            reduce(
                lambda prev, k: prev + inp1_np[:-1, k] + inp2_np[:, k],
                prev_levels_iterator(k),
                init,
            )
            for k in range(k_size)
        ]
    ).transpose()

    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=init)
    def scan_op(carry: float, a: tuple[float, float]) -> float:
        return carry + a[0] + a[1]

    @gtx.field_operator
    def foo(
        inp1: gtx.Field[[IDim, KDim], float], inp2: gtx.Field[[IDim, KDim], float]
    ) -> gtx.Field[[IDim, KDim], float]:
        return scan_op((inp1, inp2))

    cases.verify(cartesian_case, foo, inp1, inp2, out=out, ref=expected)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_tuple_args
def test_scan_tuple_field_scalar_mixed(cartesian_case):
    init = 1.0
    i_size = cartesian_case.default_sizes[IDim]
    k_size = cartesian_case.default_sizes[KDim]

    inp2_np = np.fromfunction(lambda i, k: k, shape=(i_size, k_size), dtype=float)
    inp2 = cartesian_case.as_field([IDim, KDim], inp2_np)
    out = cartesian_case.as_field([IDim, KDim], np.zeros((i_size, k_size)))

    def prev_levels_iterator(i):
        return range(i + 1)

    expected = np.asarray(
        [
            reduce(lambda prev, k: prev + 1.0 + inp2_np[:, k], prev_levels_iterator(k), init)
            for k in range(k_size)
        ]
    ).transpose()

    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=init)
    def scan_op(carry: float, a: tuple[float, float]) -> float:
        return carry + a[0] + a[1]

    @gtx.field_operator
    def foo(inp1: float, inp2: gtx.Field[[IDim, KDim], float]) -> gtx.Field[[IDim, KDim], float]:
        return scan_op((inp1, inp2))

    cases.verify(cartesian_case, foo, 1.0, inp2, out=out, ref=expected)


@pytest.mark.uses_scan
def test_scan_wrong_return_type(cartesian_case):
    with pytest.raises(
        errors.DSLError,
        match=(
            r"Argument 'state' to scan operator 'testee_scan' must have same type as its return"
        ),
    ):

        @scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0)
        def testee_scan(state: int32) -> float:
            return 1.0

        @program
        def testee(qc: cases.IKFloatField, param_1: int32, param_2: float, scalar: float):
            testee_scan(qc, param_1, param_2, scalar, out=(qc, param_1, param_2))


@pytest.mark.uses_scan
def test_scan_wrong_init_type(cartesian_case):
    with pytest.raises(
        errors.DSLError,
        match=(
            r"Argument 'init' to scan operator 'testee_scan' must have same type as 'state' argument"
        ),
    ):

        @scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0)
        def testee_scan(state: float) -> float:
            return 1.0

        @program
        def testee(qc: cases.IKFloatField, param_1: int32, param_2: float, scalar: float):
            testee_scan(qc, param_1, param_2, scalar, out=(qc, param_1, param_2))


@pytest.mark.uses_scan
def test_scan_without_carry(cartesian_case):
    with pytest.raises(
        errors.DSLError,
        match=r"Scan operator 'testee_scan' must have at least one argument",
    ):

        @scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0)
        def testee_scan() -> float:
            return 1.0


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_call(cartesian_case):
    @gtx.field_operator
    def add(carry: float, inp: float) -> float:
        return carry + inp

    @gtx.field_operator
    def testee(inp: cases.IKFloatField) -> cases.IKFloatField:
        return scan(add, range=(KDim, 0, 9), forward=True, init=1.0)(inp)

    inp = cases.allocate(cartesian_case, testee, "inp")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    cases.verify(cartesian_case, testee, inp, out=out, ref=1.0 + np.cumsum(inp.asnumpy(), axis=1))


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_call_backward(cartesian_case):
    @gtx.field_operator
    def add(carry: float, inp: float, scalar: float) -> float:
        return carry + inp * scalar

    @gtx.field_operator
    def testee(inp: cases.IKFloatField, scalar: float) -> cases.IKFloatField:
        return scan(add, range=(KDim, 0, 9), forward=False, init=-1.0)(inp, scalar) + inp

    inp = cases.allocate(cartesian_case, testee, "inp")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()
    inp_np = inp.asnumpy()
    backward_cumsum = np.flip(np.cumsum(np.flip(2.0 * inp_np, axis=1), axis=1), axis=1)

    cases.verify(cartesian_case, testee, inp, 2.0, out=out, ref=backward_cumsum - 1.0 + inp_np)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_call_keyword_args(cartesian_case):
    @gtx.field_operator
    def add(carry: float, inp: float, scalar: float) -> float:
        return carry + inp * scalar

    @gtx.field_operator
    def testee(inp: cases.IKFloatField, scalar: float) -> cases.IKFloatField:
        return scan(add, range=(KDim, 0, 9), init=0.0)(scalar=scalar, inp=inp)

    inp = cases.allocate(cartesian_case, testee, "inp")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    cases.verify(
        cartesian_case, testee, inp, 2.0, out=out, ref=np.cumsum(2.0 * inp.asnumpy(), axis=1)
    )


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_call_over_axis_not_in_inputs_combined_with_field(cartesian_case):
    @gtx.field_operator
    def add(carry: float, inp: float) -> float:
        return carry + inp

    @gtx.field_operator
    def testee(a: cases.IFloatField, b: cases.IKFloatField) -> cases.IKFloatField:
        return scan(add, range=(KDim, 0, 9), init=0.0)(a) + b

    ksize = cartesian_case.default_sizes[KDim]

    cases.verify_with_default_data(
        cartesian_case,
        testee,
        ref=lambda a, b: a[:, np.newaxis] * np.arange(1, ksize + 1) + b,
    )


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_tuple_args
def test_scan_call_tuple_arg(cartesian_case):
    @gtx.field_operator
    def add_pair(carry: float, pair: tuple[float, float]) -> float:
        return carry + pair[0] * pair[1]

    @gtx.field_operator
    def testee(a: cases.IKFloatField, b: cases.IKFloatField) -> cases.IKFloatField:
        return scan(add_pair, range=(KDim, 0, 9))((a, b))

    a = cases.allocate(cartesian_case, testee, "a")()
    b = cases.allocate(cartesian_case, testee, "b")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    cases.verify(
        cartesian_case, testee, a, b, out=out, ref=np.cumsum(a.asnumpy() * b.asnumpy(), axis=1)
    )


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_tuple_returns
def test_scan_call_tuple_carry(cartesian_case):
    @gtx.field_operator
    def sum_and_count(carry: tuple[float, int32], inp: float) -> tuple[float, int32]:
        return carry[0] + inp, carry[1] + int32(1)

    @gtx.field_operator
    def testee(inp: cases.IKFloatField) -> tuple[cases.IKFloatField, cases.IKField]:
        return scan(sum_and_count, range=(KDim, 0, 9), init=(0.0, int32(0)))(inp)

    inp = cases.allocate(cartesian_case, testee, "inp")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()
    isize = cartesian_case.default_sizes[IDim]
    ksize = cartesian_case.default_sizes[KDim]

    cases.verify(
        cartesian_case,
        testee,
        inp,
        out=out,
        ref=(
            np.cumsum(inp.asnumpy(), axis=1),
            np.full((isize, ksize), np.arange(1, ksize + 1, dtype=np.int32)),
        ),
    )


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_concat_where
@pytest.mark.parametrize("k_start", [0, 2])
def test_scan_range_under_concat_where(cartesian_case, k_start):
    """The scan covers exactly its range, whatever part of it the consumer reads."""

    @gtx.field_operator
    def add(carry: float, inp: float) -> float:
        return carry + inp

    @gtx.field_operator
    def testee(inp: cases.IKFloatField, k_start: int32) -> cases.IKFloatField:
        return concat_where(
            KDim >= 2, scan(add, range=(KDim, k_start, 9), forward=True, init=0.0)(inp), -inp
        )

    inp = cases.allocate(cartesian_case, testee, "inp")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()
    inp_np = inp.asnumpy()
    ref = -inp_np.copy()
    ref[:, 2:] = np.cumsum(inp_np[:, k_start:], axis=1)[:, 2 - k_start :]

    cases.verify(cartesian_case, testee, inp, k_start, out=out, ref=ref)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_concat_where
def test_scan_range_runtime_bounds_backward(cartesian_case):
    @gtx.field_operator
    def add(carry: float, inp: float) -> float:
        return carry + inp

    @gtx.field_operator
    def testee(inp: cases.IKFloatField, k_start: int32, k_end: int32) -> cases.IKFloatField:
        return concat_where(
            (KDim >= k_start) & (KDim < k_end),
            scan(add, range=(KDim, k_start, k_end), forward=False, init=0.0)(inp),
            inp,
        )

    inp = cases.allocate(cartesian_case, testee, "inp")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()
    inp_np = inp.asnumpy()
    ref = inp_np.copy()
    ref[:, 3:7] = np.flip(np.cumsum(np.flip(inp_np[:, 3:7], axis=1), axis=1), axis=1)

    cases.verify(cartesian_case, testee, inp, 3, 7, out=out, ref=ref)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_range_larger_than_output(cartesian_case):
    @gtx.field_operator
    def add(carry: float, inp: float) -> float:
        return carry + inp

    @gtx.field_operator
    def testee(inp: cases.IKFloatField) -> cases.IKFloatField:
        return scan(add, range=(KDim, 0, 9), forward=True, init=0.0)(inp)

    @gtx.program
    def prog(inp: cases.IKFloatField, out: cases.IKFloatField):
        testee(inp, out=out, domain={IDim: (0, 5), KDim: (2, 5)})

    inp = cases.allocate(cartesian_case, prog, "inp")()
    out = cases.allocate(cartesian_case, prog, "out").zeros()()
    ref = np.zeros_like(inp.asnumpy())
    ref[:, 2:5] = np.cumsum(inp.asnumpy(), axis=1)[:, 2:5]

    cases.verify(cartesian_case, prog, inp, out, inout=out, ref=ref)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_range_smaller_than_output(cartesian_case):
    if not cases.runs_embedded(cartesian_case):
        pytest.skip(
            "Compiled backends check reads outside of the scan range only for static domains."
        )

    @gtx.field_operator
    def add(carry: float, inp: float) -> float:
        return carry + inp

    @gtx.field_operator
    def testee(inp: cases.IKFloatField) -> cases.IKFloatField:
        return scan(add, range=(KDim, 2, 5), forward=True, init=0.0)(inp)

    inp = cases.allocate(cartesian_case, testee, "inp")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()

    with pytest.raises(embedded_exceptions.IndexOutOfBounds):
        cases.run(cartesian_case, testee, inp, out=out)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan_range_bound_named_like_pass_parameter(cartesian_case):
    @gtx.field_operator
    def add(carry: float, k_start: float) -> float:
        return carry + k_start

    @gtx.field_operator
    def testee(inp: cases.IKFloatField, k_start: int32) -> cases.IKFloatField:
        return scan(add, range=(KDim, k_start, 9), forward=True, init=0.0)(inp)

    @gtx.program
    def prog(inp: cases.IKFloatField, k_start: int32, out: cases.IKFloatField):
        testee(inp, k_start, out=out, domain={IDim: (0, 5), KDim: (2, 9)})

    inp = cases.allocate(cartesian_case, prog, "inp")()
    out = cases.allocate(cartesian_case, prog, "out").zeros()()
    ref = np.zeros_like(inp.asnumpy())
    ref[:, 2:] = np.cumsum(inp.asnumpy()[:, 2:], axis=1)

    cases.verify(cartesian_case, prog, inp, 2, out, inout=out, ref=ref)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.parametrize("computed_input", [False, True])
def test_scans_with_shared_computed_range_bound(cartesian_case, computed_input):
    @gtx.field_operator
    def add(carry: float, inp: float) -> float:
        return carry + inp

    @gtx.field_operator
    def add_twice(carry: float, inp: float) -> float:
        return carry + 2.0 * inp

    @gtx.field_operator
    def scans(inp: cases.IKFloatField, k_start: int32) -> cases.IKFloatField:
        start = k_start + 1
        return scan(add, range=(KDim, start, 9), forward=True, init=0.0)(inp) + scan(
            add_twice, range=(KDim, start, 9), forward=True, init=0.0
        )(inp)

    @gtx.field_operator
    def scans_of_computed_input(inp: cases.IKFloatField, k_start: int32) -> cases.IKFloatField:
        shifted = inp + 1.0
        return scans(shifted, k_start) + shifted

    @gtx.program
    def prog_of_input(inp: cases.IKFloatField, k_start: int32, out: cases.IKFloatField):
        scans(inp, k_start, out=out, domain={IDim: (0, 5), KDim: (2, 9)})

    @gtx.program
    def prog_of_computed_input(inp: cases.IKFloatField, k_start: int32, out: cases.IKFloatField):
        scans_of_computed_input(inp, k_start, out=out, domain={IDim: (0, 5), KDim: (2, 9)})

    prog = prog_of_computed_input if computed_input else prog_of_input

    inp = cases.allocate(cartesian_case, prog, "inp")()
    out = cases.allocate(cartesian_case, prog, "out").zeros()()
    scan_inp = inp.asnumpy() + 1.0 if computed_input else inp.asnumpy()
    ref = np.zeros_like(scan_inp)
    ref[:, 2:] = 3.0 * np.cumsum(scan_inp[:, 2:], axis=1) + (
        scan_inp[:, 2:] if computed_input else 0.0
    )

    cases.verify(cartesian_case, prog, inp, 1, out, inout=out, ref=ref)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_tuple_returns
@pytest.mark.uses_program_with_sliced_out_arguments
def test_scan_range_tuple_outputs_on_different_domains(cartesian_case):
    @gtx.field_operator
    def sum_and_double(carry: tuple[float, float], inp: float) -> tuple[float, float]:
        return carry[0] + inp, carry[1] + 2.0 * inp

    @gtx.field_operator
    def testee(inp: cases.IKFloatField) -> tuple[cases.IKFloatField, cases.IKFloatField]:
        return scan(sum_and_double, range=(KDim, 0, 9), forward=True, init=(0.0, 0.0))(inp)

    @gtx.program
    def prog(inp: cases.IKFloatField, out1: cases.IKFloatField, out2: cases.IKFloatField):
        testee(inp, out=(out1, out2[:, 2:7]))

    inp = cases.allocate(cartesian_case, prog, "inp")()
    out1 = cases.allocate(cartesian_case, prog, "out1").zeros()()
    out2 = cases.allocate(cartesian_case, prog, "out2").zeros()()
    cumsum = np.cumsum(inp.asnumpy(), axis=1)
    ref2 = np.zeros_like(cumsum)
    ref2[:, 2:7] = 2.0 * cumsum[:, 2:7]

    cases.verify(
        cartesian_case,
        prog,
        inp,
        out1,
        out2,
        inout=(out1, out2),
        ref=(cumsum, ref2),
        comparison=lambda ref, out: all(np.allclose(r, o) for r, o in zip(ref, out)),
    )


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_unstructured_shift
@pytest.mark.uses_scan_with_unstructured_shift
def test_scan_range_unstructured_backward(unstructured_case_3d):
    @gtx.field_operator
    def add(carry: float, inp: float) -> float:
        return carry + inp

    @gtx.field_operator
    def testee(
        e: gtx.Field[[Edge, KDim], float64], k_start: int32, k_end: int32
    ) -> gtx.Field[[Vertex, KDim], float64]:
        s = scan(add, range=(KDim, k_start, k_end), forward=False, init=0.0)(e)
        return neighbor_sum(s(V2E), axis=V2EDim)

    e = cases.allocate(unstructured_case_3d, testee, "e")()
    out = cases.allocate(unstructured_case_3d, testee, cases.RETURN).zeros()()
    v2e_table = unstructured_case_3d.offset_provider["V2E"].asnumpy()
    backward_cumsum = np.flip(np.cumsum(np.flip(e.asnumpy(), axis=1), axis=1), axis=1)
    ref = np.sum(
        backward_cumsum[v2e_table],
        axis=1,
        initial=0,
        where=(v2e_table != common._DEFAULT_SKIP_VALUE)[:, :, np.newaxis],
    )

    cases.verify(unstructured_case_3d, testee, e, 0, 10, out=out, ref=ref)
