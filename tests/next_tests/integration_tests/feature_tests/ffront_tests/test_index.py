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
from gt4py.next import astype, float64, int32, scan, where
from gt4py.next.experimental import index

from next_tests.integration_tests import cases
from next_tests.integration_tests.cases import IDim, KDim, cartesian_case
from next_tests.integration_tests.cases_utils import (
    exec_alloc_descriptor,
)


pytestmark = pytest.mark.uses_index_fields


def _levels(field: gtx.Field) -> np.ndarray:
    """The level of each point of an `(IDim, KDim)` field."""
    return np.broadcast_to(np.arange(field.shape[1], dtype=np.int32), field.shape)


def test_index_in_arithmetic(cartesian_case):
    @gtx.field_operator
    def testee(a: cases.IKField) -> cases.IKField:
        return a + index(KDim)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    cases.verify(cartesian_case, testee, a, out=out, ref=a.asnumpy() + _levels(a))


def test_index_of_horizontal_dimension(cartesian_case):
    @gtx.field_operator
    def testee(a: cases.IKField) -> cases.IKField:
        return index(IDim) - a

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    ref = np.arange(a.shape[0], dtype=np.int32)[:, np.newaxis] - a.asnumpy()
    cases.verify(cartesian_case, testee, a, out=out, ref=ref)


def test_index_compared_with_field(cartesian_case):
    # the levels below a start level given per column
    @gtx.field_operator
    def testee(a: cases.IKFloatField, k_start: cases.IKField) -> cases.IKFloatField:
        return where(index(KDim) < k_start, 0.0, a)

    a = cases.allocate(cartesian_case, testee, "a")()
    k_start = cases.allocate(cartesian_case, testee, "k_start").strategy(
        cases.ConstInitializer(3)
    )()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    ref = np.where(_levels(a) < 3, 0.0, a.asnumpy())
    cases.verify(cartesian_case, testee, a, k_start, out=out, ref=ref)


def test_index_compared_with_scalar(cartesian_case):
    @gtx.field_operator
    def testee(a: cases.IKFloatField, k_start: int32) -> cases.IKFloatField:
        return where(index(KDim) < k_start, 0.0, a)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    ref = np.where(_levels(a) < 3, 0.0, a.asnumpy())
    cases.verify(cartesian_case, testee, a, 3, out=out, ref=ref)


def test_index_compared_with_field_without_the_dimension(cartesian_case):
    # the levels below a depth given per column, which does not bound the index field
    @gtx.field_operator
    def testee(a: cases.IKFloatField, depth: cases.IField) -> cases.IKFloatField:
        return where(index(KDim) < depth, a, 0.0)

    a = cases.allocate(cartesian_case, testee, "a")()
    depth = cases.allocate(cartesian_case, testee, "depth")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    ref = np.where(_levels(a) < depth.asnumpy()[:, np.newaxis], a.asnumpy(), 0.0)
    cases.verify(cartesian_case, testee, a, depth, out=out, ref=ref)


def test_index_in_scalar_arithmetic_and_astype(cartesian_case):
    @gtx.field_operator
    def testee(a: cases.IKFloatField) -> cases.IKFloatField:
        return a * astype(2 * index(KDim) + 1, float64)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    cases.verify(cartesian_case, testee, a, out=out, ref=a.asnumpy() * (2 * _levels(a) + 1))


@pytest.mark.uses_cartesian_shift
def test_index_shifted(cartesian_case):
    @gtx.field_operator
    def testee(a: cases.IKField) -> cases.IKField:
        return a + index(KDim)(KDim + 1)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    cases.verify(cartesian_case, testee, a, out=out, ref=a.asnumpy() + _levels(a) + 1)


def test_index_as_result(cartesian_case):
    @gtx.field_operator
    def testee(a: cases.KField) -> cases.KField:
        return index(KDim)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    cases.verify(cartesian_case, testee, a, out=out, ref=np.arange(out.shape[0], dtype=np.int32))


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_index_as_scan_argument(cartesian_case):
    # a running sum that starts at a given level, without a level counter in the carry
    @gtx.field_operator
    def sum_from(carry: float, a: float, level: int32, k_start: int32) -> float:
        return carry + a if level >= k_start else carry

    @gtx.field_operator
    def testee(a: cases.IKFloatField, k_start: int32) -> cases.IKFloatField:
        return scan(sum_from, axis=KDim, forward=True, init=0.0)(a, index(KDim), k_start)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    ref = np.cumsum(np.where(_levels(a) >= 2, a.asnumpy(), 0.0), axis=1)
    cases.verify(cartesian_case, testee, a, 2, out=out, ref=ref)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_index_as_only_field_argument_with_scan_dimension(cartesian_case):
    @gtx.field_operator
    def weighted(carry: float, a: float, level: int32) -> float:
        return carry + a * astype(level, float64)

    @gtx.field_operator
    def testee(a: cases.IFloatField) -> cases.IKFloatField:
        return scan(weighted, axis=KDim, forward=True, init=0.0)(a, index(KDim))

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN).zeros()()

    ref = a.asnumpy()[:, np.newaxis] * np.cumsum(np.arange(out.shape[1], dtype=np.float64))
    cases.verify(cartesian_case, testee, a, out=out, ref=ref)
