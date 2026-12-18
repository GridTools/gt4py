# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Dimensions and parametrization data shared by the tests of the `common` package."""

from gt4py.next.common import CartesianAxisEdge, CartesianAxisPoint, Dimension, DimensionKind


class IHalfDim(CartesianAxisEdge["IDim"]): ...


class IDim(CartesianAxisPoint[IHalfDim]): ...


class JHalfDim(CartesianAxisEdge["JDim"]): ...


class JDim(CartesianAxisPoint[JHalfDim]): ...


class KHalfDim(CartesianAxisEdge["KDim"], kind=DimensionKind.VERTICAL): ...


class KDim(CartesianAxisPoint[KHalfDim], kind=DimensionKind.VERTICAL): ...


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
