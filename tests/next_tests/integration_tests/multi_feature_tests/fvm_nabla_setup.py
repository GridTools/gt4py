# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import functools
import math
import pathlib

import numpy as np

from gt4py import next as gtx


Vertex = gtx.Dimension("Vertex")
Edge = gtx.Dimension("Edge")
V2EDim = gtx.Dimension("V2E", kind=gtx.DimensionKind.LOCAL)
E2VDim = gtx.Dimension("E2V", kind=gtx.DimensionKind.LOCAL)

V2E = gtx.FieldOffset("V2E", source=Edge, target=(Vertex, V2EDim))
E2V = gtx.FieldOffset("E2V", source=Vertex, target=(Edge, E2VDim))

# Generated with atlas4py by `generate_fvm_nabla_mesh.py`.
_MESH_FILE = pathlib.Path(__file__).parent / "fvm_nabla_mesh_O32.npz"

_RADIUS = 6371.22e03
_DEG2RAD = math.pi / 180.0


def assert_close(expected, actual):
    assert np.allclose(expected, actual), "expected={}, actual={}".format(expected, actual)


@functools.cache
def _load_mesh() -> dict[str, np.ndarray]:
    with np.load(_MESH_FILE) as data:
        return {key: data[key] for key in data.files}


class nabla_setup:
    def __init__(self, *, allocator):
        self.allocator = allocator
        mesh = _load_mesh()
        self.e2v = mesh["e2v"]
        self.v2e = mesh["v2e"]
        self.lonlat = mesh["lonlat"]
        self.dual_volumes = mesh["dual_volumes"]
        self.dual_normals = mesh["dual_normals"]
        self.is_pole_edge = mesh["is_pole_edge"]
        self.edges_per_node = self.v2e.shape[1]

    @property
    def edges2node_connectivity(self) -> gtx.Connectivity:
        return gtx.as_connectivity(
            domain={Edge: self.edges_size, E2VDim: 2},
            codomain=Vertex,
            data=self.e2v,
            allocator=self.allocator,
        )

    @property
    def nodes2edge_connectivity(self) -> gtx.Connectivity:
        return gtx.as_connectivity(
            domain={Vertex: self.nodes_size, V2EDim: self.edges_per_node},
            codomain=Edge,
            data=self.v2e,
            allocator=self.allocator,
        )

    @property
    def nodes_size(self):
        return self.v2e.shape[0]

    @property
    def edges_size(self):
        return self.e2v.shape[0]

    @property
    def is_pole_edge_field(self) -> gtx.Field:
        return gtx.as_field([Edge], self.is_pole_edge, allocator=self.allocator)

    @property
    def sign_field(self) -> gtx.Field:
        node2edge_sign = np.zeros((self.nodes_size, self.edges_per_node))
        for jnode in range(self.nodes_size):
            for jedge, iedge in enumerate(self.v2e[jnode]):
                if iedge == -1:
                    break
                if jnode == self.e2v[iedge, 0] or self.is_pole_edge[iedge]:
                    node2edge_sign[jnode, jedge] = 1.0
                else:
                    node2edge_sign[jnode, jedge] = -1.0
        return gtx.as_field([Vertex, V2EDim], node2edge_sign, allocator=self.allocator)

    @property
    def S_fields(self) -> tuple[gtx.Field, gtx.Field]:
        S_MXX = self.dual_normals[:, 0] * _RADIUS * _DEG2RAD
        S_MYY = self.dual_normals[:, 1] * _RADIUS * _DEG2RAD

        assert math.isclose(min(S_MXX), -103437.60479272791)
        assert math.isclose(max(S_MXX), 340115.33913622628)
        assert math.isclose(min(S_MYY), -2001577.7946404363)
        assert math.isclose(max(S_MYY), 2001577.7946404363)

        return gtx.as_field([Edge], S_MXX, allocator=self.allocator), gtx.as_field(
            [Edge], S_MYY, allocator=self.allocator
        )

    @property
    def vol_field(self) -> gtx.Field:
        # dual_volumes 4.6510228700066421    68.891611253882218    12.347560975609632
        assert_close(4.6510228700066421, min(self.dual_volumes))
        assert_close(68.891611253882218, max(self.dual_volumes))

        vol = self.dual_volumes * _DEG2RAD**2 * _RADIUS**2
        # VOL(min/max):  57510668192.214096    851856184496.32886
        assert_close(57510668192.214096, min(vol))
        assert_close(851856184496.32886, max(vol))
        return gtx.as_field([Vertex], vol, allocator=self.allocator)

    @property
    def input_field(self) -> gtx.Field:
        zh0 = 2000.0
        zrad = 3.0 * math.pi / 4.0 * _RADIUS
        zeta = math.pi / 16.0 * _RADIUS
        zlatc = 0.0
        zlonc = 3.0 * math.pi / 2.0

        zlon = self.lonlat[:, 0] * _DEG2RAD
        zlat = self.lonlat[:, 1] * _DEG2RAD
        zdist = _RADIUS * np.arccos(
            math.sin(zlatc) * np.sin(zlat) + math.cos(zlatc) * np.cos(zlat) * np.cos(zlon - zlonc)
        )
        rzs = np.where(
            zdist < zrad,
            0.5
            * zh0
            * (1.0 + np.cos(math.pi * zdist / zrad))
            * np.cos(math.pi * zdist / zeta) ** 2,
            0.0,
        )

        assert_close(0.0000000000000000, min(rzs))
        assert_close(1965.4980340735883, max(rzs))

        return gtx.as_field([Vertex], rzs, allocator=self.allocator)
