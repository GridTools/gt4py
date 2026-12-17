# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.next import common, utils
from gt4py.next.type_system import type_specifications as ts
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.transforms import dead_code_elimination

TDim = common.Dimension(value="TDim")
int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
field_type = ts.FieldType(dims=[TDim], dtype=int_type)


def program_factory(expr: itir.Expr) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("inp1", field_type),
            im.sym("inp2", field_type),
            im.sym("out", field_type),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                target=im.ref("out"),
                domain=im.domain(common.GridType.CARTESIAN, {TDim: (0, 1)}),
            )
        ],
    )


@pytest.mark.parametrize(
    "input,expected",
    [
        (im.let("val", "inp1")(im.if_(True, "val", "inp2")), im.ref("inp1")),
        (im.let("val", "inp1")(im.if_(im.and_(True, True), "val", "inp2")), im.ref("inp1")),
    ],
)
def test_let_constant_foldable_if(
    input: itir.Expr, expected: itir.Expr, uids: utils.IDGeneratorPool
):
    input_program = program_factory(input)
    inlined = dead_code_elimination.dead_code_elimination(
        input_program, offset_provider_type={}, uids=uids
    )
    assert inlined == program_factory(expected)


def test_constant_exposed_by_inlining_lambda_args(uids: utils.IDGeneratorPool):
    # `f(1)` only becomes a call to a lambda after inlining `f`, so `m` is replaced by `1` only
    # when inlining the lambda arguments, after constant folding
    testee = im.let(
        "f",
        im.lambda_("m")(
            im.let("tmp", im.op_as_fieldop("plus")("inp1", "inp2"))(
                im.if_(im.eq("m", 1), "inp1", im.op_as_fieldop("plus")("tmp", "tmp"))
            )
        ),
    )(im.call("f")(1))
    actual = dead_code_elimination.dead_code_elimination(
        program_factory(testee), offset_provider_type={}, uids=uids
    )
    assert actual == program_factory(im.ref("inp1"))
