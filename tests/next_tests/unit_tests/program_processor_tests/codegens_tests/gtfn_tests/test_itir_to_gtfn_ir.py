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
    assert aliases[dim.value] == alias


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


def _scan_program(seed_type: ts.DataType) -> itir.Program:
    float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    column_type = ts.FieldType(dims=[Cell, KDim], dtype=float64)
    domain = im.domain(common.GridType.CARTESIAN, {Cell: (0, 10), KDim: (0, 5)})
    scan_pass = im.lambda_("carry", "a")(im.plus("carry", im.deref("a")))
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("seed", seed_type), im.sym("a", column_type), im.sym("out", column_type)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.as_fieldop(im.scan(scan_pass, True, KDim), domain)("seed", "a"),
                domain=domain,
                target=im.ref("out"),
            )
        ],
    )


def test_scan_scalar_seed():
    float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)

    result = it2gtfn.GTFN_lowering.apply(_scan_program(float64), offset_provider_type={})

    (scan_def,) = (
        f for f in result.function_definitions if isinstance(f, gtfn_ir.ScanPassDefinition)
    )
    (execution,) = result.executions
    assert scan_def.prologue is None
    assert [str(p.id) for p in scan_def.params] == ["carry", "a"]
    assert execution.scans[0].init == gtfn_ir.SymRef(id="seed")
    assert execution.args[1:] == [gtfn_ir.SymRef(id="a")]


def test_scan_field_seed():
    float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    seed_type = ts.FieldType(dims=[Cell], dtype=float64)

    result = it2gtfn.GTFN_lowering.apply(_scan_program(seed_type), offset_provider_type={})

    (scan_def,) = (
        f for f in result.function_definitions if isinstance(f, gtfn_ir.ScanPassDefinition)
    )
    (execution,) = result.executions
    (scan,) = execution.scans
    # the seed is the last input, read by the prologue on the first level
    assert scan.init is None
    assert execution.args[1:] == [gtfn_ir.SymRef(id="a"), gtfn_ir.SymRef(id="seed")]
    assert scan.inputs == [1, 2]
    assert [str(p.id) for p in scan_def.params] == ["carry", "a", "__scan_seed"]
    assert scan_def.prologue == it2gtfn.GTFN_lowering(
        grid_type=gtx.GridType.CARTESIAN, offset_provider_type={}
    ).visit(
        im.let("__scan_seed_value", im.deref("__scan_seed"))(
            im.let("carry", "__scan_seed_value")(im.plus("carry", im.deref("a")))
        )
    )


def test_scan_tuple_field_seed():
    float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    seed_type = ts.TupleType(
        types=[ts.FieldType(dims=[Cell], dtype=float64), ts.TupleType(types=[float64, float64])]
    )
    column_type = ts.FieldType(dims=[Cell, KDim], dtype=float64)
    domain = im.domain(common.GridType.CARTESIAN, {Cell: (0, 10), KDim: (0, 5)})
    testee = itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("seed", seed_type),
            im.sym("a", column_type),
            im.sym(
                "out",
                ts.TupleType(types=[column_type, ts.TupleType(types=[column_type, column_type])]),
            ),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                # the pass returns a part of the carry unchanged
                expr=im.as_fieldop(
                    im.scan(
                        im.lambda_("carry", "a")(
                            im.make_tuple(
                                im.plus(im.tuple_get(0, "carry"), im.deref("a")),
                                im.tuple_get(1, "carry"),
                            )
                        ),
                        True,
                        KDim,
                    ),
                    domain,
                )("seed", "a"),
                domain=domain,
                target=im.ref("out"),
            )
        ],
    )

    result = it2gtfn.GTFN_lowering.apply(testee, offset_provider_type={})

    (scan_def,) = (
        f for f in result.function_definitions if isinstance(f, gtfn_ir.ScanPassDefinition)
    )
    # the carry is a copy of the seed values, not the tuple of references `deref` returns
    copied_seed = scan_def.prologue.fun.expr.args[0]
    lowering = it2gtfn.GTFN_lowering(grid_type=gtx.GridType.CARTESIAN, offset_provider_type={})
    assert copied_seed == lowering.visit(
        im.make_tuple(
            im.tuple_get(0, "__scan_seed_value"),
            im.make_tuple(
                im.tuple_get(0, im.tuple_get(1, "__scan_seed_value")),
                im.tuple_get(1, im.tuple_get(1, "__scan_seed_value")),
            ),
        )
    )
