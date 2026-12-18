# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Dimensions and parametrization data shared by the tests of the `common` package."""

from gt4py.next.common import Dimension, DimensionKind, StaggeredWith


class IHalfDim(StaggeredWith["IDim"], edge=True): ...


class IDim(StaggeredWith[IHalfDim]): ...


class JHalfDim(StaggeredWith["JDim"], edge=True): ...


class JDim(StaggeredWith[JHalfDim]): ...


class KHalfDim(StaggeredWith["KDim"], kind=DimensionKind.VERTICAL, edge=True): ...


class KDim(StaggeredWith[KHalfDim], kind=DimensionKind.VERTICAL): ...


class ECDim(Dimension): ...


#: `(dim, offset, expected codomain, expected index offset)` of Cartesian shifts.
CARTESIAN_SHIFT_CASES = [
    (IDim, 3, IDim, 3),
    (IDim, 2.0, IDim, 2),
    (IDim, 0.5, IHalfDim, 1),
    (IDim, -0.5, IHalfDim, 0),
    (IDim, 1.5, IHalfDim, 2),
    (IDim, -1.5, IHalfDim, -1),
    (IHalfDim, 0.5, IDim, 0),
    (IHalfDim, -0.5, IDim, -1),
]
