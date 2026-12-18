# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Dimensions that `test_redefined_dimensions` redefines with `importlib.reload`."""

import gt4py.next as gtx


class IHalfDim(gtx.StaggeredWith["IDim"], edge=True): ...


class IDim(gtx.StaggeredWith[IHalfDim]): ...


class KDim(gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL): ...


class Vertex(gtx.Dimension): ...


class V2EDim(gtx.Dimension, kind=gtx.DimensionKind.LOCAL): ...
