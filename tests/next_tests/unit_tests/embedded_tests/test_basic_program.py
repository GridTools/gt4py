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
from gt4py.next.embedded import exceptions as embedded_exceptions
from next_tests.integration_tests.cases_utils import IDim, KDim


@gtx.field_operator
def fop(
    a: gtx.Field[[IDim], gtx.float64], b: gtx.Field[[IDim], gtx.float64]
) -> gtx.Field[[IDim], gtx.float64]:
    return a(IDim + 1) + b


@gtx.program
def prog(
    a: gtx.Field[[IDim], gtx.float64],
    b: gtx.Field[[IDim], gtx.float64],
    out: gtx.Field[[IDim], gtx.float64],
):
    fop(a, b, out=out)


def test_basic():
    a = gtx.as_field([(IDim, gtx.common.UnitRange(1, 5))], np.asarray([0.0, 1.0, 2.0, 3.0]))
    b = gtx.as_field([(IDim, gtx.common.UnitRange(0, 4))], np.asarray([0.0, 1.0, 2.0, 3.0]))
    out = gtx.as_field([(IDim, gtx.common.UnitRange(0, 4))], np.asarray([0.0, 0.0, 0.0, 0.0]))

    prog(a, b, out)
    assert out.domain == b.domain
    assert np.allclose(out.ndarray, a.ndarray + b.ndarray)


@gtx.scan_operator(range=(KDim, 1, 4), forward=True, init=0.0)
def cumsum(state: gtx.float64, inp: gtx.float64) -> gtx.float64:
    return state + inp


@gtx.field_operator
def scan_twice(
    a: gtx.Field[[KDim], gtx.float64],
) -> tuple[gtx.Field[[KDim], gtx.float64], gtx.Field[[KDim], gtx.float64]]:
    return cumsum(a), a


@gtx.program
def prog_scan_on_differing_domains(
    a: gtx.Field[[KDim], gtx.float64],
    out1: gtx.Field[[KDim], gtx.float64],
    out2: gtx.Field[[KDim], gtx.float64],
):
    scan_twice(a, out=(out1, out2), domain=({KDim: (1, 4)}, {KDim: (0, 4)}))


@gtx.program
def prog_scan_outside_of_range(
    a: gtx.Field[[KDim], gtx.float64],
    out: gtx.Field[[KDim], gtx.float64],
):
    cumsum(a, out=out, domain={KDim: (0, 4)})


def test_scan_on_differing_domains():
    a = gtx.as_field([KDim], np.asarray([1.0, 2.0, 3.0, 4.0]))
    out1, out2 = (gtx.as_field([KDim], np.zeros(4)) for _ in range(2))

    prog_scan_on_differing_domains(a, out1, out2)

    np.testing.assert_array_equal(out1.asnumpy(), [0.0, 2.0, 5.0, 9.0])
    np.testing.assert_array_equal(out2.asnumpy(), a.asnumpy())


def test_scan_outside_of_range_raises():
    a = gtx.as_field([KDim], np.ones(4))
    out = gtx.as_field([KDim], np.zeros(4))

    with pytest.raises(embedded_exceptions.IndexOutOfBounds):
        prog_scan_outside_of_range(a, out)
