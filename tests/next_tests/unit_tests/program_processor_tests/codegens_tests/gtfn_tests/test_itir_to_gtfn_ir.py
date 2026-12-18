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
from gt4py.next.otf import codegen_utils
from gt4py.next.program_processors.codegens.gtfn import gtfn_ir, itir_to_gtfn_ir as it2gtfn
from gt4py.next.type_system import type_specifications as ts


class Cell(gtx.Dimension): ...


class Vertex(gtx.Dimension): ...


class KDim(gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL): ...


def test_funcall_to_op():
    testee = itir.FunCall(
        fun=itir.SymRef(id="plus"), args=[itir.SymRef(id="foo"), itir.SymRef(id="bar")]
    )
    expected = gtfn_ir.BinaryExpr(
        op="+", lhs=gtfn_ir.SymRef(id="foo"), rhs=gtfn_ir.SymRef(id="bar")
    )

    actual = it2gtfn.GTFN_lowering(grid_type=gtx.GridType.CARTESIAN, offset_provider_type={}).visit(
        testee
    )

    assert expected == actual


def test_unapplied_funcall_to_function_object():
    testee = itir.SymRef(id="plus")
    expected = gtfn_ir.SymRef(id="plus")

    actual = it2gtfn.GTFN_lowering(grid_type=gtx.GridType.CARTESIAN, offset_provider_type={}).visit(
        testee
    )

    assert expected == actual


def test_shift_by_literal_is_integral_constant():
    testee = im.shift("V2E", 1)("it")
    expected = gtfn_ir.FunCall(
        fun=gtfn_ir.SymRef(id="shift"),
        args=[
            gtfn_ir.SymRef(id="it"),
            gtfn_ir.OffsetLiteral(value="V2E"),
            gtfn_ir.IntegralConstant(value=1),
        ],
    )

    actual = it2gtfn.GTFN_lowering(
        grid_type=gtx.GridType.UNSTRUCTURED, offset_provider_type={}
    ).visit(testee)

    assert expected == actual


def test_shift_by_dynamic_value():
    testee = im.shift("IOff", "offset")("it")
    expected = gtfn_ir.FunCall(
        fun=gtfn_ir.SymRef(id="shift"),
        args=[
            gtfn_ir.SymRef(id="it"),
            gtfn_ir.OffsetLiteral(value="IOff"),
            gtfn_ir.SymRef(id="offset"),
        ],
    )

    actual = it2gtfn.GTFN_lowering(grid_type=gtx.GridType.CARTESIAN, offset_provider_type={}).visit(
        testee
    )

    assert expected == actual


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
    result = it2gtfn.GTFN_lowering.apply(testee, offset_provider_type={})
    aliases = {str(tag.name.id): tag.alias for tag in result.offset_definitions}
    assert aliases[codegen_utils.codegen_name(dim.tag)] == alias


def _scan_execution(axis: str, output: str) -> gtfn_ir.ScanExecution:
    return gtfn_ir.ScanExecution(
        backend=gtfn_ir.Backend(domain=gtfn_ir.SymRef(id="domain")),
        scans=[
            gtfn_ir.Scan(
                function=gtfn_ir.SymRef(id="scan_pass"),
                output=0,
                inputs=[1],
                init=gtfn_ir.Literal(value="0.0", type="float64"),
            )
        ],
        args=[gtfn_ir.SymRef(id=output), gtfn_ir.SymRef(id="inp")],
        axis=gtfn_ir.SymRef(id=axis),
    )


def test_merge_scans_on_same_axis():
    merged = it2gtfn.GTFN_lowering._merge_scans(
        [_scan_execution("K", "out_a"), _scan_execution("K", "out_b")]
    )

    assert len(merged) == 1
    assert len(merged[0].scans) == 2


def test_no_merge_of_scans_on_different_axes():
    executions = [_scan_execution("K", "out_a"), _scan_execution("L", "out_b")]

    assert it2gtfn.GTFN_lowering._merge_scans(executions) == executions
