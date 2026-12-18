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
from gt4py.next import common, neighbor_sum
from gt4py.next.embedded import nd_array_field
from gt4py.next.program_processors.runners import gtfn

from next_tests.integration_tests.cases import IDim, JDim
from next_tests.integration_tests.cases_utils import V2E, Edge, V2EDim, Vertex


def test_different_buffer_sizes():
    """
    Ensure correct bindings are generated for buffers of different sizes (strides).

    Note:
      gridtools::sid::composite share the same runtime strides if they are of the same kind at compile-time.
      This test would fail if the same strides kind is used for both storages.
    """
    nx = 6
    ny = 7
    out_nx = 5
    out_ny = 5

    inp = gtx.as_field([IDim, JDim], np.reshape(np.arange(nx * ny, dtype=np.int32), (nx, ny)))
    out = gtx.as_field([IDim, JDim], np.zeros((out_nx, out_ny), dtype=np.int32))

    @gtx.field_operator(backend=gtfn.run_gtfn)
    def copy(inp: gtx.Field[[IDim, JDim], gtx.int32]) -> gtx.Field[[IDim, JDim], gtx.int32]:
        return inp

    copy(inp, out=out, offset_provider={})

    assert np.allclose(inp[:out_nx, :out_ny].asnumpy(), out.asnumpy())


def test_backend_allocator_layout_cartesian():
    """
    On a cartesian grid, the backend allocator gives unit stride to the first
    horizontal dimension only.

    The assumption must match the memory layout of the arguments,
    which the nanobind adapter checks at runtime.
    """
    nx = 6
    ny = 7
    backend = gtfn.make_gtfn_toolchain(
        gtfn.GTFNConfig(use_backend_allocator_layout=True),
        name_postfix="_backend_allocator_layout",
    )

    # column-major buffers have unit stride on the first dimension, like the backend allocator
    inp = nd_array_field.NdArrayField.from_array(
        np.asfortranarray(np.arange(nx * ny, dtype=np.int32).reshape((nx, ny))),
        domain=common.domain({IDim: range(nx), JDim: range(ny)}),
    )
    out = nd_array_field.NdArrayField.from_array(
        np.zeros((nx, ny), dtype=np.int32, order="F"),
        domain=common.domain({IDim: range(nx), JDim: range(ny)}),
    )

    @gtx.field_operator(backend=backend)
    def copy(inp: gtx.Field[[IDim, JDim], gtx.int32]) -> gtx.Field[[IDim, JDim], gtx.int32]:
        return inp

    copy(inp, out=out, offset_provider={})

    assert np.array_equal(inp.ndarray, out.ndarray)


def test_backend_allocator_layout_opt_out():
    """Without the layout assumption, arguments in any layout are accepted."""
    nx = 6
    ny = 7
    backend = gtfn.make_gtfn_toolchain(
        gtfn.GTFNConfig(use_backend_allocator_layout=False),
        name_postfix="_no_backend_allocator_layout",
    )

    @gtx.field_operator(backend=backend)
    def copy(inp: gtx.Field[[IDim, JDim], gtx.int32]) -> gtx.Field[[IDim, JDim], gtx.int32]:
        return inp

    for order in ("C", "F"):
        inp = nd_array_field.NdArrayField.from_array(
            np.array(np.arange(nx * ny, dtype=np.int32).reshape((nx, ny)), order=order),
            domain=common.domain({IDim: range(nx), JDim: range(ny)}),
        )
        out = nd_array_field.NdArrayField.from_array(
            np.zeros((nx, ny), dtype=np.int32, order=order),
            domain=common.domain({IDim: range(nx), JDim: range(ny)}),
        )

        copy(inp, out=out, offset_provider={})

        assert np.array_equal(inp.ndarray, out.ndarray)


def test_backend_allocator_layout_cartesian_mismatch():
    """The nanobind adapter rejects arguments whose layout does not match the assumption."""
    nx = 6
    ny = 7
    backend = gtfn.make_gtfn_toolchain(
        gtfn.GTFNConfig(use_backend_allocator_layout=True),
        name_postfix="_backend_allocator_layout_mismatch",
    )

    # row-major buffers have unit stride on the last dimension
    inp = nd_array_field.NdArrayField.from_array(
        np.arange(nx * ny, dtype=np.int32).reshape((nx, ny)),
        domain=common.domain({IDim: range(nx), JDim: range(ny)}),
    )
    out = nd_array_field.NdArrayField.from_array(
        np.zeros((nx, ny), dtype=np.int32),
        domain=common.domain({IDim: range(nx), JDim: range(ny)}),
    )

    @gtx.field_operator(backend=backend)
    def copy(inp: gtx.Field[[IDim, JDim], gtx.int32]) -> gtx.Field[[IDim, JDim], gtx.int32]:
        return inp

    with pytest.raises(ValueError, match="doesn't match dynamic stride"):
        copy(inp, out=out, offset_provider={})
    assert np.all(out.ndarray == 0)  # the program did not run


def test_backend_allocator_layout_connectivity_mismatch():
    """Connectivity tables are part of the layout assumption, too."""
    backend = gtfn.make_gtfn_toolchain(
        gtfn.GTFNConfig(use_backend_allocator_layout=True),
        name_postfix="_backend_allocator_layout_connectivity",
    )

    @gtx.field_operator(backend=backend)
    def v2e_sum(edge_field: gtx.Field[[Edge], gtx.float64]) -> gtx.Field[[Vertex], gtx.float64]:
        return neighbor_sum(edge_field(V2E), axis=V2EDim)

    def v2e_connectivity(allocator):
        # with `allocator=np` the table is row-major, so its unit stride is on the
        # local dimension, while the backend allocator gives it to the horizontal one
        table = np.array([[0, 1], [1, 2], [2, 0]], dtype=gtx.IndexType)
        return gtx.as_connectivity([Vertex, V2EDim], codomain=Edge, data=table, allocator=allocator)

    edge_field = gtx.as_field([Edge], np.arange(3.0))

    out = gtx.zeros({Vertex: 3})
    v2e_sum(edge_field, out=out, offset_provider={V2E.value: v2e_connectivity(backend)})
    assert np.array_equal(out.asnumpy(), [1.0, 3.0, 2.0])

    out = gtx.zeros({Vertex: 3})
    with pytest.raises(ValueError, match="doesn't match dynamic stride"):
        v2e_sum(edge_field, out=out, offset_provider={V2E.value: v2e_connectivity(np)})
    assert np.all(out.asnumpy() == 0)  # the program did not run
