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
from gt4py.next import errors


IDim = gtx.Dimension("IDim")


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


KDim = gtx.Dimension("KDim", kind=gtx.DimensionKind.VERTICAL)


@gtx.scan_operator(axis=KDim, forward=True, init=0.0)
def cumsum(state: gtx.float64, inp: gtx.float64) -> gtx.float64:
    return state + inp


@gtx.field_operator
def scan_twice(
    a: gtx.Field[[KDim], gtx.float64],
) -> tuple[gtx.Field[[KDim], gtx.float64], gtx.Field[[KDim], gtx.float64]]:
    return cumsum(a), a


@gtx.program
def prog_scan_with_differing_ranges(
    a: gtx.Field[[KDim], gtx.float64],
    out1: gtx.Field[[KDim], gtx.float64],
    out2: gtx.Field[[KDim], gtx.float64],
):
    scan_twice(a, out=(out1, out2), domain=({KDim: (0, 4)}, {KDim: (1, 4)}))


def test_scan_with_differing_ranges_of_scan_axis_raises():
    a, out1, out2 = (gtx.as_field([KDim], np.ones(4)) for _ in range(3))

    with pytest.raises(errors.exceptions.EmbeddedExecutionError, match="Scan axis"):
        prog_scan_with_differing_ranges(a, out1, out2)
