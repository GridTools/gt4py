# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import gt4py.next as gtx
from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.program_processors.codegens.gtfn import gtfn_ir, itir_to_gtfn_ir as it2gtfn
from gt4py.next.type_system import type_specifications as ts


Cell = gtx.Dimension("Cell")
Vertex = gtx.Dimension("Vertex")
KDim = gtx.Dimension("KDim", kind=gtx.DimensionKind.VERTICAL)


def test_funcall_to_op():
    testee = itir.FunCall(
        fun=itir.SymRef(id="plus"), args=[itir.SymRef(id="foo"), itir.SymRef(id="bar")]
    )
    expected = gtfn_ir.BinaryExpr(
        op="+", lhs=gtfn_ir.SymRef(id="foo"), rhs=gtfn_ir.SymRef(id="bar")
    )

    actual = it2gtfn.GTFN_lowering(
        grid_type=gtx.GridType.CARTESIAN, offset_provider_type={}, column_axis=None
    ).visit(testee)

    assert expected == actual


def test_unapplied_funcall_to_function_object():
    testee = itir.SymRef(id="plus")
    expected = gtfn_ir.SymRef(id="plus")

    actual = it2gtfn.GTFN_lowering(
        grid_type=gtx.GridType.CARTESIAN, offset_provider_type={}, column_axis=None
    ).visit(testee)

    assert expected == actual


def test_get_domains():
    domain = im.call("cartesian_domain")(im.named_range(itir.AxisLiteral(value="D"), 1, 2))
    testee = itir.Program(
        id="foo",
        function_definitions=[],
        params=[itir.Sym(id="bar")],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.as_fieldop("deref")(),
                domain=domain,
                target=itir.SymRef(id="bar"),
            )
        ],
    )

    result = list(it2gtfn._get_domains(testee.body))
    assert result == [domain]


@pytest.mark.parametrize(
    "dim, alias", [(Vertex, it2gtfn._horizontal_dimension), (KDim, it2gtfn._vertical_dimension)]
)
def test_unstructured_param_dimension_tag(dim, alias):
    # `dim` only appears in the type of the unused parameter, i.e. neither in the output domain
    # nor in an offset. The gtfn bindings still refer to the tag of this dimension.
    int32 = ts.ScalarType(kind=ts.ScalarKind.INT32)
    domain = im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 10)})
    testee = itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("unused", ts.FieldType(dims=[dim], dtype=int32)),
            im.sym("out", ts.FieldType(dims=[Cell], dtype=int32)),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.as_fieldop(im.lambda_()(im.literal("1", "int32")), domain)(),
                domain=domain,
                target=im.ref("out"),
            )
        ],
    )
    result = it2gtfn.GTFN_lowering.apply(testee, offset_provider_type={}, column_axis=None)
    aliases = {str(tag.name.id): tag.alias for tag in result.offset_definitions}
    assert aliases[dim.value] == alias
