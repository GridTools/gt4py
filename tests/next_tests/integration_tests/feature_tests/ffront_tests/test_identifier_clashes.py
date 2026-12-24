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
from gt4py.next import float64

from next_tests.integration_tests import cases
from next_tests.integration_tests.cases import KDim, cartesian_case
from next_tests.integration_tests.cases_utils import exec_alloc_descriptor


@pytest.mark.uses_cpp_keywords_as_names
def test_program_parameters(cartesian_case):
    @gtx.field_operator
    def testee_op(
        a: cases.IFloatField,
        b: cases.IFloatField,
        c: cases.IFloatField,
        d: cases.IFloatField,
        e: cases.IFloatField,
        f: cases.IFloatField,
        g: cases.IFloatField,
    ) -> cases.IFloatField:
        return a + b + c + d + e + f + g

    @gtx.program
    def testee(
        backend: cases.IFloatField,
        new: cases.IFloatField,
        auto: cases.IFloatField,
        ArgT0: cases.IFloatField,
        tmp_alloc__: cases.IFloatField,
        connectivities__: cases.IFloatField,
        _gt_backend: cases.IFloatField,
        out: cases.IFloatField,
    ):
        testee_op(backend, new, auto, ArgT0, tmp_alloc__, connectivities__, _gt_backend, out=out)

    cases.verify_with_default_data(cartesian_case, testee, ref=lambda *args: sum(args))


@pytest.mark.uses_parameter_named_like_dimension
def test_program_parameter_named_like_dimension(cartesian_case):
    @gtx.field_operator
    def testee_op(a: cases.IFloatField) -> cases.IFloatField:
        return a + 1.0

    @gtx.program
    def testee(IDim: cases.IFloatField, out: cases.IFloatField):
        testee_op(IDim, out=out)

    cases.verify_with_default_data(cartesian_case, testee, ref=lambda a: a + 1.0)


@pytest.mark.uses_scan
@pytest.mark.uses_cpp_keywords_as_names
def test_scan_operator_parameters_and_local_names(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def testee_scan(new: float64, auto: float64) -> float64:
        this = auto * 2.0
        return new + this * this

    @gtx.program
    def testee(a: gtx.Field[[KDim], float64], out: gtx.Field[[KDim], float64]):
        testee_scan(a, out=out)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, "out").zeros()()

    cases.verify(cartesian_case, testee, a, out=out, ref=np.cumsum((2.0 * a.asnumpy()) ** 2))


@pytest.mark.uses_scan
def test_scan_operator_parameter_named_like_builtin(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def testee_scan(state: float64, log: float64) -> float64:
        return state + log

    @gtx.program
    def testee(a: gtx.Field[[KDim], float64], out: gtx.Field[[KDim], float64]):
        testee_scan(a, out=out)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, "out").zeros()()

    cases.verify(cartesian_case, testee, a, out=out, ref=np.cumsum(a.asnumpy()))


@pytest.mark.parametrize("name", ["new", "backend", "tmp_alloc__"])
def test_dimension_names(cartesian_case, name):
    Dim = gtx.Dimension(name)
    Field = gtx.Field[gtx.Dims[Dim], float64]

    @gtx.field_operator
    def testee_op(a: Field) -> Field:
        return a + 1.0

    @gtx.program
    def testee(a: Field, out: Field):
        testee_op(a, out=out)

    a = gtx.as_field([Dim], np.arange(5.0), allocator=cartesian_case.allocator)
    out = gtx.zeros({Dim: 5}, allocator=cartesian_case.allocator)

    cases.verify(cartesian_case, testee, a, out=out, ref=a.asnumpy() + 1.0)


def test_dimension_names_differing_by_type_suffix(cartesian_case):
    X = gtx.Dimension("X")
    X_t = gtx.Dimension("X_t")
    Field = gtx.Field[gtx.Dims[X, X_t], float64]

    @gtx.field_operator
    def testee_op(a: Field) -> Field:
        return a + 1.0

    @gtx.program
    def testee(a: Field, out: Field):
        testee_op(a, out=out)

    a = gtx.as_field([X, X_t], np.arange(12.0).reshape(3, 4), allocator=cartesian_case.allocator)
    out = gtx.zeros({X: 3, X_t: 4}, allocator=cartesian_case.allocator)

    cases.verify(cartesian_case, testee, a, out=out, ref=a.asnumpy() + 1.0)


def test_program_names(cartesian_case):
    @gtx.field_operator
    def testee_op(a: cases.IFloatField) -> cases.IFloatField:
        return a + 1.0

    @gtx.program
    def new(a: cases.IFloatField, out: cases.IFloatField):
        testee_op(a, out=out)

    @gtx.program
    def main(a: cases.IFloatField, out: cases.IFloatField):
        testee_op(a, out=out)

    for testee in (new, main):
        cases.verify_with_default_data(cartesian_case, testee, ref=lambda a: a + 1.0)
