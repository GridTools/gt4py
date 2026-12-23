# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import Field, broadcast, errors, field_operator, float64, int32

from next_tests.integration_tests import cases
from next_tests.integration_tests.cases import (
    IDim,
    JDim,
    cartesian_case,
    unstructured_case,
)
from next_tests.integration_tests.cases_utils import (
    exec_alloc_descriptor,
)


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition", [True, False])
@pytest.mark.uses_if_stmts
def test_simple_if(condition, cartesian_case):
    @field_operator
    def simple_if(a: cases.IField, b: cases.IField, condition: bool) -> cases.IField:
        if condition:
            result = a
        else:
            result = b
        return result

    a = cases.allocate(cartesian_case, simple_if, "a")()
    b = cases.allocate(cartesian_case, simple_if, "b")()
    out = cases.allocate(cartesian_case, simple_if, cases.RETURN)()

    cases.verify(cartesian_case, simple_if, a, b, condition, out=out, ref=a if condition else b)


@gtx.field_operator
def _static_condition(a: cases.IField, b: cases.IField, condition: bool) -> cases.IField:
    tmp = a + b
    return a if condition else tmp * tmp


@gtx.program
def _static_condition_program(a: cases.IField, b: cases.IField, condition: bool, out: cases.IField):
    _static_condition(a, b, condition, out=out)


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition", [True, False])
def test_static_condition(condition, cartesian_case):
    program = _static_condition_program.with_static_params("condition")
    a = cases.allocate(cartesian_case, program, "a")()
    b = cases.allocate(cartesian_case, program, "b")()
    out = cases.allocate(cartesian_case, program, "out")()
    tmp = a.asnumpy() + b.asnumpy()

    cases.verify(
        cartesian_case,
        program,
        a,
        b,
        condition,
        out,
        inout=out,
        ref=a.asnumpy() if condition else tmp * tmp,
    )


# TODO(tehrengruber): test with fields on different domains
@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition1", [True, False])
@pytest.mark.parametrize("condition2", [True, False])
@pytest.mark.uses_if_stmts
def test_simple_if_conditional(condition1, condition2, cartesian_case):
    @field_operator
    def simple_if(
        a: cases.IField, b: cases.IField, condition1: bool, condition2: bool
    ) -> cases.IField:
        if condition1:
            result1 = a
            result2 = a + 1
        else:
            result1 = b
            result2 = b + 1
        return result1 if condition2 else result2

    a = cases.allocate(cartesian_case, simple_if, "a")()
    b = cases.allocate(cartesian_case, simple_if, "b")()
    out = cases.allocate(cartesian_case, simple_if, cases.RETURN)()

    cases.verify(
        cartesian_case,
        simple_if,
        a,
        b,
        condition1,
        condition2,
        out=out,
        ref=(a if condition1 else b) + (0 if condition2 else 1),
    )


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition", [True, False])
@pytest.mark.uses_if_stmts
def test_local_if(cartesian_case, condition):
    @field_operator
    def local_if(a: cases.IField, b: cases.IField, condition: bool) -> cases.IField:
        if condition:
            tmp = a
            result = tmp
        else:
            result = b
        return result

    a = cases.allocate(cartesian_case, local_if, "a")()
    b = cases.allocate(cartesian_case, local_if, "b")()
    out = cases.allocate(cartesian_case, local_if, cases.RETURN)()

    cases.verify(cartesian_case, local_if, a, b, condition, out=out, ref=(a if condition else b))


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition", [True, False])
@pytest.mark.uses_if_stmts
def test_temporary_if(cartesian_case, condition):
    @field_operator
    def temporary_if(a: cases.IField, b: cases.IField, condition: bool) -> cases.IField:
        if condition:
            tmp1 = a
            result = tmp1
        else:
            tmp2 = b
            result = tmp2
        return result

    a = cases.allocate(cartesian_case, temporary_if, "a")()
    b = cases.allocate(cartesian_case, temporary_if, "b")()
    out = cases.allocate(cartesian_case, temporary_if, cases.RETURN)()

    cases.verify(
        cartesian_case, temporary_if, a, b, condition, out=out, ref=(a if condition else b)
    )


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition", [True, False])
@pytest.mark.uses_if_stmts
def test_if_return(cartesian_case, condition):
    @field_operator
    def temporary_if(a: cases.IField, b: cases.IField, condition: bool) -> cases.IField:
        if condition:
            tmp1 = a
            return tmp1
        else:
            tmp2 = b
            return tmp2
        return a + b

    a = cases.allocate(cartesian_case, temporary_if, "a")()
    b = cases.allocate(cartesian_case, temporary_if, "b")()
    out = cases.allocate(cartesian_case, temporary_if, cases.RETURN)()

    cases.verify(
        cartesian_case, temporary_if, a, b, condition, out=out, ref=(a if condition else b)
    )


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition", [True, False])
@pytest.mark.uses_if_stmts
def test_if_stmt_if_branch_returns(cartesian_case, condition):
    @field_operator
    def if_branch_returns(a: cases.IField, b: cases.IField, condition: bool) -> cases.IField:
        if condition:
            tmp1 = a
            return tmp1
        return b

    a = cases.allocate(cartesian_case, if_branch_returns, "a")()
    b = cases.allocate(cartesian_case, if_branch_returns, "b")()
    out = cases.allocate(cartesian_case, if_branch_returns, cases.RETURN)()

    cases.verify(
        cartesian_case, if_branch_returns, a, b, condition, out=out, ref=(a if condition else b)
    )


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition", [True, False])
@pytest.mark.uses_if_stmts
def test_if_stmt_else_branch_returns(cartesian_case, condition):
    @field_operator
    def else_branch_returns(a: cases.IField, b: cases.IField, condition: bool) -> cases.IField:
        if condition:
            pass
        else:
            tmp1 = b
            return tmp1
        return a

    a = cases.allocate(cartesian_case, else_branch_returns, "a")()
    b = cases.allocate(cartesian_case, else_branch_returns, "b")()
    out = cases.allocate(cartesian_case, else_branch_returns, cases.RETURN)()

    cases.verify(
        cartesian_case, else_branch_returns, a, b, condition, out=out, ref=(a if condition else b)
    )


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition", [True, False])
@pytest.mark.uses_if_stmts
def test_if_stmt_both_branches_return(cartesian_case, condition):
    @field_operator
    def both_branches_return(a: cases.IField, b: cases.IField, condition: bool) -> cases.IField:
        if condition:
            tmp1 = a
            return tmp1
        else:
            tmp2 = b
            return tmp2

    a = cases.allocate(cartesian_case, both_branches_return, "a")()
    b = cases.allocate(cartesian_case, both_branches_return, "b")()
    out = cases.allocate(cartesian_case, both_branches_return, cases.RETURN)()

    cases.verify(
        cartesian_case, both_branches_return, a, b, condition, out=out, ref=(a if condition else b)
    )


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition1", [True, False])
@pytest.mark.parametrize("condition2", [True, False])
@pytest.mark.uses_if_stmts
def test_nested_if_stmt_conditional(cartesian_case, condition1, condition2):
    @field_operator
    def nested_if_conditional_return(
        inp: cases.IField, condition1: bool, condition2: bool
    ) -> cases.IField:
        if condition1:
            tmp1 = inp
            if condition2:
                return tmp1 + 1
            result = tmp1 + 2
        else:
            result = inp + 3
        return result

    inp = cases.allocate(cartesian_case, nested_if_conditional_return, "inp")()
    out = cases.allocate(cartesian_case, nested_if_conditional_return, cases.RETURN)()

    ref = {
        (True, True): inp.asnumpy() + 1,
        (True, False): inp.asnumpy() + 2,
        (False, True): inp.asnumpy() + 3,
        (False, False): inp.asnumpy() + 3,
    }

    cases.verify(
        cartesian_case,
        nested_if_conditional_return,
        inp,
        condition1,
        condition2,
        out=out,
        ref=ref[(condition1, condition2)],
    )


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition", [True, False])
@pytest.mark.uses_if_stmts
def test_nested_if(cartesian_case, condition):
    @field_operator
    def nested_if(a: cases.IField, b: cases.IField, condition: bool) -> cases.IField:
        if condition:
            if not condition:
                inner = a
            else:
                inner = a + 1
            result = inner
        else:
            result = b
            if condition:
                another_inner = 3
            else:
                another_inner = 5
            result = result + another_inner
        return result

    a = cases.allocate(cartesian_case, nested_if, "a")()
    b = cases.allocate(cartesian_case, nested_if, "b")()
    out = cases.allocate(cartesian_case, nested_if, cases.RETURN)()

    cases.verify(
        cartesian_case,
        nested_if,
        a,
        b,
        condition,
        out=out,
        ref=a.asnumpy() + 1 if condition else b.asnumpy() + 5,
    )


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("condition1", [True, False])
@pytest.mark.parametrize("condition2", [True, False])
@pytest.mark.uses_if_stmts
def test_if_without_else(cartesian_case, condition1, condition2):
    @field_operator
    def if_without_else(
        a: cases.IField, b: cases.IField, condition1: bool, condition2: bool
    ) -> cases.IField:
        result = b + 1

        if condition1:
            if not condition2:
                inner = a
            else:
                inner = a + 2
            result = inner
        return result

    a = cases.allocate(cartesian_case, if_without_else, "a")()
    b = cases.allocate(cartesian_case, if_without_else, "b")()
    out = cases.allocate(cartesian_case, if_without_else, cases.RETURN)()

    ref = {
        (True, True): a.asnumpy() + 2,
        (True, False): a.asnumpy(),
        (False, True): b.asnumpy() + 1,
        (False, False): b.asnumpy() + 1,
    }

    cases.verify(
        cartesian_case,
        if_without_else,
        a,
        b,
        condition1,
        condition2,
        out=out,
        ref=ref[(condition1, condition2)],
    )


def test_if_non_scalar_condition():
    with pytest.raises(errors.DSLError, match="Condition for 'if' must be scalar"):

        @field_operator
        def if_non_scalar_condition(
            a: Field[[IDim, JDim], float64], b: Field[[IDim, JDim], float64], condition: bool
        ):
            result = a
            if a == b:
                result = b
            return result


def test_if_non_boolean_condition():
    with pytest.raises(errors.DSLError, match="Condition for 'if' must be of boolean type"):

        @field_operator
        def if_non_boolean_condition(
            a: Field[[IDim, JDim], float64], b: Field[[IDim, JDim], float64], condition: float64
        ):
            if condition:
                result = b
            else:
                result = a
            return result


def test_if_inconsistent_types():
    with pytest.raises(
        errors.DSLError, match="Inconsistent types between two branches for variable"
    ):

        @field_operator
        def if_inconsistent_types(
            a: Field[[IDim, JDim], float64], b: Field[[IDim, JDim], float64], condition: bool
        ):
            if condition:
                result = 1
            else:
                result = 2.0
            return result


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("left, right", [(2, 3), (3, 2)])
def test_ternary_operator(cartesian_case, left, right):
    @gtx.field_operator
    def testee(a: cases.IField, b: cases.IField, left: int32, right: int32) -> cases.IField:
        return a if left < right else b

    a = cases.allocate(cartesian_case, testee, "a")()
    b = cases.allocate(cartesian_case, testee, "b")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()

    cases.verify(cartesian_case, testee, a, b, left, right, out=out, ref=(a if left < right else b))

    @gtx.field_operator
    def testee(left: int32, right: int32) -> cases.IField:
        return broadcast(3, (IDim,)) if left > right else broadcast(4, (IDim,))

    e = a if left < right else b
    cases.verify(
        cartesian_case,
        testee,
        left,
        right,
        out=out,
        ref=(np.full(e.shape, 3) if left > right else np.full(e.shape, 4)),
    )


@pytest.mark.uses_scalar_in_control_flow
@pytest.mark.parametrize("left, right", [(2, 3), (3, 2)])
@pytest.mark.uses_tuple_returns
def test_ternary_operator_tuple(cartesian_case, left, right):
    @gtx.field_operator
    def testee(
        a: cases.IField, b: cases.IField, left: int32, right: int32
    ) -> tuple[cases.IField, cases.IField]:
        return (a, b) if left < right else (b, a)

    a = cases.allocate(cartesian_case, testee, "a")()
    b = cases.allocate(cartesian_case, testee, "b")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()

    cases.verify(
        cartesian_case, testee, a, b, left, right, out=out, ref=((a, b) if left < right else (b, a))
    )
