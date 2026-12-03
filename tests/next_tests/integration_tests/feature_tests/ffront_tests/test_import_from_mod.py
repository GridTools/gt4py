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
from gt4py.next import broadcast, astype, common, int32, neighbor_sum

from next_tests import integration_tests
from next_tests.integration_tests import cases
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


def test_import_module_prefixed_builtin(cartesian_case):
    @gtx.field_operator
    def mod_op(f: cases.IField) -> cases.IKField:
        f_i_k = gtx.broadcast(f, (cases.IDim, cases.KDim))
        return f_i_k

    f = cases.allocate(cartesian_case, mod_op, "f")()
    out = cases.allocate(cartesian_case, mod_op, cases.RETURN)()
    ref = np.reshape(np.repeat(f.asnumpy(), out.shape[1], axis=0), out.shape)
    cases.verify(cartesian_case, mod_op, f, out=out, ref=ref)


def test_import_module_prefixed_field_operator(cartesian_case):
    from ....artifacts.dummy_package import dummy_module

    @gtx.field_operator
    def field_op(f: cases.IKField) -> cases.IKField:
        f_new = dummy_module.field_op_sample(f)
        return f_new

    cases.verify_with_default_data(cartesian_case, field_op, ref=lambda f: f)


@pytest.mark.uses_unstructured_shift
def test_import_offset_module_unstructured_shift(unstructured_case):
    @gtx.field_operator
    def testee(a: cases.EField) -> cases.VField:
        return neighbor_sum(a(cases.V2E), axis=cases.V2EDim)

    v2e_table = unstructured_case.offset_provider["V2E"].asnumpy()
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
        ref=lambda a: a[unstructured_case.offset_provider["E2V"].asnumpy()[:, 0]],
    )


def test_import_module_prefixed_field_operator_in_program(cartesian_case):
    from ....artifacts.dummy_package import dummy_module

    @gtx.program
    def prog(f: cases.IKField, out: cases.IKField):
        dummy_module.field_op_sample(f, out=out)

    f = cases.allocate(cartesian_case, prog, "f")()
    out = cases.allocate(cartesian_case, prog, "out")()
    cases.verify(cartesian_case, prog, f, out, inout=out, ref=f.asnumpy())


# TODO: these set of features should be allowed as module imports in a later PR
def test_import_module_errors_future_allowed(cartesian_case):
    with pytest.raises(gtx.errors.DSLError):

        @gtx.field_operator
        def field_op(f: cases.IField):
            type_ = gtx.int32
            return astype(f, type_)
