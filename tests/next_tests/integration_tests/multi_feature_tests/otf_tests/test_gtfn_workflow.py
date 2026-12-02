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
from gt4py.next import common
from gt4py.next.embedded import nd_array_field
from gt4py.next.program_processors.runners import gtfn

from next_tests.integration_tests.cases import IDim, JDim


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
