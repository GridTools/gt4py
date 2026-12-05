# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import numpy as np

import gt4py.next as gtx
from gt4py.next import backend as next_backend
from gt4py.next import broadcast, astype, common, int32, neighbor_sum

from next_tests import definitions as test_defs, integration_tests
from next_tests.artifacts import declared_mesh
from next_tests.integration_tests import cases, cases_utils
from next_tests.integration_tests.cases import cartesian_case, unstructured_case, IDim, KDim

from next_tests.integration_tests.cases_utils import (
    exec_alloc_descriptor,
    mesh_descriptor,
)


@pytest.mark.uses_scalar_in_domain
def test_import_dims_module(cartesian_case):
    @gtx.field_operator
    def mod_op(f: cases.IField) -> cases.IKField:
        f_i_k = broadcast(f, (cases.IDim, cases.KDim))
        return f_i_k

    @gtx.program
    def mod_prog(f: cases.IField, isize: int32, ksize: int32, out: cases.IKField):
        mod_op(
            f,
            out=out,
            domain={
                integration_tests.cases.IDim: (
                    0,
                    isize,
                ),  # Nested import done on purpose, do not change
                cases.KDim: (0, ksize),
            },
        )

    f = cases.allocate(cartesian_case, mod_prog, "f")()
    out = cases.allocate(cartesian_case, mod_prog, "out")()
    expected = np.zeros_like(out.asnumpy())
    isize = cartesian_case.default_sizes[IDim] - 1
    ksize = cartesian_case.default_sizes[KDim] - 2
    expected[0:isize, 0:ksize] = np.reshape(
        np.repeat(f.asnumpy(), out.shape[1], axis=0), out.shape
    )[0:isize, 0:ksize]

    cases.verify(cartesian_case, mod_prog, f, isize, ksize, out=out, ref=expected)


@pytest.mark.uses_unstructured_shift
def test_import_offset_module_unstructured_shift(unstructured_case):
    @gtx.field_operator
    def testee(a: cases.EField) -> cases.VField:
        return neighbor_sum(a(cases.V2E), axis=cases.V2EDim)

    v2e_table = unstructured_case.offset_provider[cases.V2EDim.tag].asnumpy()
    cases.verify_with_default_data(
        unstructured_case,
        testee,
        ref=lambda a: np.sum(a[v2e_table], axis=1, where=v2e_table != common._DEFAULT_SKIP_VALUE),
    )


@pytest.mark.uses_unstructured_shift
def test_import_offset_module_sparse_shift(unstructured_case):
    @gtx.field_operator
    def testee(a: cases.VField) -> cases.EField:
        return a(cases.E2V[0])

    cases.verify_with_default_data(
        unstructured_case,
        testee,
        ref=lambda a: a[unstructured_case.offset_provider[cases.E2VDim.tag].asnumpy()[:, 0]],
    )


@pytest.mark.uses_unstructured_shift
@pytest.mark.parametrize("columns", [4, 3])
def test_import_connectivity_declaration_module(exec_alloc_descriptor, columns):
    """A declaration reached through its module is checked against its table, too."""
    if isinstance(
        exec_alloc_descriptor, (test_defs.EmbeddedDummyBackend, next_backend.EmbeddedBackend)
    ):
        pytest.skip("Embedded execution does not lower programs, so does not check tables.")
    mesh = cases_utils.simple_mesh(exec_alloc_descriptor.allocator)
    v2e_arr = mesh.offset_provider[cases_utils.V2EDim.tag].asnumpy()[:, :columns]
    table = gtx.as_connectivity(
        domain={declared_mesh.Vertex: v2e_arr.shape[0], declared_mesh.V2E.Local: columns},
        codomain=declared_mesh.Edge,
        data=np.ascontiguousarray(v2e_arr),
        allocator=exec_alloc_descriptor.allocator,
    )
    case = cases.Case(
        exec_alloc_descriptor,
        offset_provider={declared_mesh.V2E.offset_tag: table},
        default_sizes={
            declared_mesh.Vertex: mesh.num_vertices,
            declared_mesh.Edge: mesh.num_edges,
        },
        grid_type=common.GridType.UNSTRUCTURED,
        allocator=exec_alloc_descriptor.allocator,
    )

    @gtx.field_operator
    def testee(
        a: gtx.Field[gtx.Dims[declared_mesh.Edge], gtx.float64],
    ) -> gtx.Field[gtx.Dims[declared_mesh.Vertex], gtx.float64]:
        return neighbor_sum(a(declared_mesh.V2E), axis=declared_mesh.V2E.Local)

    if columns == 4:
        cases.verify_with_default_data(case, testee, ref=lambda a: np.sum(a[v2e_arr], axis=1))
    else:
        a = cases.allocate(case, testee, "a")()
        out = cases.allocate(case, testee, cases.RETURN)()
        with pytest.raises(ValueError, match="does not match its declaration"):
            cases.run(case, testee, a, out=out)


# TODO: these set of features should be allowed as module imports in a later PR
def test_import_module_errors_future_allowed(cartesian_case):
    from ....artifacts.dummy_package import dummy_module

    with pytest.raises(gtx.errors.DSLError):

        @gtx.field_operator
        def field_op(f: cases.IField):
            f_i_k = gtx.broadcast(f, (cases.IDim, cases.KDim))
            return f_i_k

    with pytest.raises(gtx.errors.DSLError):

        @gtx.field_operator
        def field_op(f: cases.IField):
            type_ = gtx.int32
            return astype(f, type_)

    with pytest.raises(gtx.errors.DSLError):

        @gtx.field_operator
        def field_op(f: cases.IField):
            f_new = dummy_module.field_op_sample(f)
            return f_new

    with pytest.raises(gtx.errors.DSLError):

        @gtx.field_operator
        def field_op(f: cases.IField):
            return f

        @gtx.program
        def field_op(f: cases.IField):
            dummy_module.field_op_sample(f, out=f, offset_provider={})
