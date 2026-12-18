# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

from gt4py import next as gtx

from next_tests.unit_tests.common_tests.dims import IDim, JDim


def test_gt_dims_are_unqualified_names():
    """
    `__gt_dims__` is the interop protocol with `gt4py.cartesian`, which names axes by their bare
    names (`"I"`, `"J"`, `"K"`). A dimension's `tag` is its qualified name (ADR 0031), which
    cartesian would not recognize, and would then transpose the array wrongly.
    """
    field = gtx.as_field([IDim, JDim], np.zeros((2, 3)))
    assert field.__gt_dims__ == ("IDim", "JDim")


def test_gt_dims_use_the_name_for_nested_and_local_dimensions():
    class Grid:
        class Inner(gtx.Dimension): ...

    class Local(gtx.Dimension): ...

    field = gtx.as_field([Grid.Inner, Local], np.zeros((2, 3)))
    assert field.__gt_dims__ == ("Inner", "Local")
