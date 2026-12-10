# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Dimensions and a connectivity that `test_redefined_dimensions` redefines with `importlib.reload`."""

import gt4py.next as gtx


class IDim(gtx.CartesianIndex): ...


class KDim(gtx.CartesianIndex, kind=gtx.DimensionKind.VERTICAL): ...


class Vertex(gtx.Index): ...


class Edge(gtx.Index): ...


class V2E(gtx.NeighborConnectivity[Vertex, Edge]):
    class Local(gtx.LocalIndex): ...


V2EDim = V2E.Local
