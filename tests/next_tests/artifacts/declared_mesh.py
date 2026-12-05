# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Connectivity declarations used through the module, as `declared_mesh.V2E`."""

import gt4py.next as gtx


class Vertex(gtx.DimensionIndex): ...


class Edge(gtx.DimensionIndex): ...


class V2E(gtx.NeighborConnectivity[Vertex, Edge], max_neighbors=4, min_neighbors=4):
    class Local(gtx.LocalDimensionIndex): ...
