# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["atlas4py==0.41.1.dev5", "numpy"]
#
# [[tool.uv.index]]
# name = "test.pypi"
# url = "https://test.pypi.org/simple"
# explicit = true
#
# [tool.uv.sources]
# atlas4py = { index = "test.pypi" }
# ///

"""Generate `fvm_nabla_mesh_O32.npz`, the mesh used by the fvm nabla tests.

Run with `uv run generate_fvm_nabla_mesh.py`.
"""

import pathlib

import numpy as np
from atlas4py import (
    Config,
    IrregularConnectivity,
    StructuredGrid,
    StructuredMeshGenerator,
    Topology,
    build_edges,
    build_median_dual_mesh,
    build_node_to_edge_connectivity,
    functionspace,
)


SKIP_VALUE = -1


def connectivity_table(connectivity, n_rows: int) -> np.ndarray:
    table = np.full((n_rows, connectivity.maxcols), SKIP_VALUE, dtype=np.int64)
    for i in range(n_rows):
        n_cols = (
            connectivity.cols(i)
            if isinstance(connectivity, IrregularConnectivity)
            else connectivity.maxcols
        )
        for j in range(n_cols):
            table[i, j] = connectivity[i, j]
    return table


def main() -> None:
    config = Config()
    config["triangulate"] = True
    config["angle"] = 20.0
    mesh = StructuredMeshGenerator(config).generate(StructuredGrid("O32"))

    fs_edges = functionspace.EdgeColumns(mesh, halo=1)
    fs_nodes = functionspace.NodeColumns(mesh, halo=1)
    build_edges(mesh)
    build_node_to_edge_connectivity(mesh)
    build_median_dual_mesh(mesh)

    n_nodes, n_edges = fs_nodes.size, fs_edges.size
    edge_flags = np.array(mesh.edges.flags(), copy=False)

    np.savez_compressed(
        pathlib.Path(__file__).parent / "fvm_nabla_mesh_O32.npz",
        e2v=connectivity_table(mesh.edges.node_connectivity, n_edges),
        v2e=connectivity_table(mesh.nodes.edge_connectivity, n_nodes),
        lonlat=np.array(mesh.nodes.field("lonlat"), copy=False)[:n_nodes, :2].copy(),
        dual_volumes=np.array(mesh.nodes.field("dual_volumes"), copy=False)[:n_nodes].copy(),
        dual_normals=np.array(mesh.edges.field("dual_normals"), copy=False)[:n_edges, :2].copy(),
        is_pole_edge=np.array(
            [Topology.check(edge_flags[e], Topology.POLE) for e in range(n_edges)], dtype=bool
        ),
    )


if __name__ == "__main__":
    main()
