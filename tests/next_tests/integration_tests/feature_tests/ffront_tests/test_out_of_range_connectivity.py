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
from gt4py.next import neighbor_sum

from next_tests import definitions as test_definitions
from next_tests.integration_tests.cases_utils import exec_alloc_descriptor


class Cell(gtx.Dimension): ...


class Edge(gtx.Dimension): ...


class E2CDim(gtx.Dimension, kind=gtx.DimensionKind.LOCAL): ...


class C2EDim(gtx.Dimension, kind=gtx.DimensionKind.LOCAL): ...


E2C = gtx.FieldOffset(E2CDim.tag, source=Cell, target=(Edge, E2CDim))
C2E = gtx.FieldOffset(C2EDim.tag, source=Edge, target=(Cell, C2EDim))

# edges 0, 1 are boundary edges (one skip neighbor); cells 0, 1 each own one of them
E2C_TABLE = np.asarray(
    [[0, -1], [1, -1], [0, 2], [0, 3], [1, 3], [1, 2], [2, 3], [2, 3]], dtype=np.int32
)
C2E_TABLE = np.asarray([[0, 2, 3], [1, 4, 5], [2, 5, 6], [3, 4, 7]], dtype=np.int32)
THETA = np.asarray([1.0, 3.0, 7.0, 15.0])
GEOFAC = np.arange(12, dtype=float).reshape(4, 3) / 10.0 + 1.0


@gtx.field_operator
def _nabla(
    theta: gtx.Field[gtx.Dims[Cell], float], geofac: gtx.Field[gtx.Dims[Cell, C2EDim], float]
) -> gtx.Field[gtx.Dims[Cell], float]:
    # `z` reads a skip value on the boundary edges, which only cells 0, 1 read
    z = theta(E2C[1]) - theta(E2C[0])
    return neighbor_sum(z(C2E) * geofac, axis=C2EDim)


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def nabla_interior(
    theta: gtx.Field[gtx.Dims[Cell], float],
    geofac: gtx.Field[gtx.Dims[Cell, C2EDim], float],
    out: gtx.Field[gtx.Dims[Cell], float],
):
    _nabla(theta, geofac, out=out, domain={Cell: (2, 4)})


def _backend(exec_alloc_descriptor):
    if isinstance(exec_alloc_descriptor, test_definitions.EmbeddedDummyBackend):
        return None
    return exec_alloc_descriptor


def _run_nabla(exec_alloc_descriptor):
    allocator = exec_alloc_descriptor.allocator
    out = gtx.as_field([Cell], np.full(4, -1.0), allocator=allocator)
    nabla_interior.with_backend(_backend(exec_alloc_descriptor))(
        gtx.as_field([Cell], THETA, allocator=allocator),
        gtx.as_field([Cell, C2EDim], GEOFAC, allocator=allocator),
        out,
        offset_provider={
            E2CDim.tag: gtx.as_connectivity(
                [Edge, E2CDim], Cell, data=E2C_TABLE, skip_value=-1, allocator=allocator
            ),
            C2EDim.tag: gtx.as_connectivity(
                [Cell, C2EDim], Edge, data=C2E_TABLE, allocator=allocator
            ),
        },
    )
    return out.asnumpy()


def _nabla_reference(cells):
    return np.asarray(
        [
            sum(
                GEOFAC[c, j]
                * (THETA[E2C_TABLE[C2E_TABLE[c, j], 1]] - THETA[E2C_TABLE[C2E_TABLE[c, j], 0]])
                for j in range(3)
            )
            for c in cells
        ]
    )


@pytest.mark.uses_unstructured_shift
@pytest.mark.uses_mesh_with_skip_values
def test_out_of_range_entries_not_read(exec_alloc_descriptor):
    result = _run_nabla(exec_alloc_descriptor)

    assert np.array_equal(result[:2], [-1.0, -1.0])
    assert np.allclose(result[2:], _nabla_reference([2, 3]))


@gtx.field_operator
def _sum_c2e(z: gtx.Field[gtx.Dims[Edge], float]) -> gtx.Field[gtx.Dims[Cell], float]:
    return neighbor_sum(z(C2E), axis=C2EDim)


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def sum_c2e(z: gtx.Field[gtx.Dims[Edge], float], out: gtx.Field[gtx.Dims[Cell], float]):
    _sum_c2e(z, out=out)


@pytest.mark.uses_unstructured_shift
@pytest.mark.uses_mesh_with_skip_values
@pytest.mark.uses_neighbor_list_of_only_skip_values
def test_skip_values_only(exec_alloc_descriptor):
    # cell 0 and neighbor 2 of every cell have skip values only
    allocator = exec_alloc_descriptor.allocator
    table = np.asarray([[-1, -1, -1], [0, 1, -1], [2, 3, -1]], dtype=np.int32)
    z = gtx.as_field([Edge], np.asarray([1.0, 10.0, 100.0, 1000.0]), allocator=allocator)
    out = gtx.as_field([Cell], np.full(3, -1.0), allocator=allocator)

    sum_c2e.with_backend(_backend(exec_alloc_descriptor))(
        z,
        out,
        offset_provider={
            C2EDim.tag: gtx.as_connectivity(
                [Cell, C2EDim], Edge, data=table, skip_value=-1, allocator=allocator
            )
        },
    )

    assert np.array_equal(out.asnumpy(), [0.0, 11.0, 1100.0])
