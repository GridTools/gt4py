# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""`pparse` is meant to invert `pformat`; this asserts that it does.

`test_pretty_printer.py` and `test_pretty_parser.py` each check one direction
against a hand-written expectation and neither imports the other's module, so a
token added to the printer alone goes unnoticed by both.  The cases here are the
union of the terms those two files use, plus the ones that exposed a gap.
"""

import pytest

import gt4py.next as gtx
from gt4py.next import common
from gt4py.next.iterator import builtins, ir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.pretty_parser import pparse
from gt4py.next.iterator.pretty_printer import pformat
from gt4py.next.type_system import type_specifications as ts


class I(gtx.CartesianDimension): ...


class J(gtx.CartesianDimension): ...


class KHalfDim(gtx.StaggeredWith["KDim"], kind=gtx.DimensionKind.VERTICAL, edge=True): ...


class KDim(gtx.StaggeredWith[KHalfDim], kind=gtx.DimensionKind.VERTICAL): ...


class Vertex(gtx.Dimension): ...


class V2EDim(gtx.Dimension, kind=gtx.DimensionKind.LOCAL): ...


_SET_AT = ir.SetAt(expr=im.ref("x"), domain=im.call("cartesian_domain")(), target=im.ref("y"))


def _cartesian_vertical_dimension(
    module: str,
    qualname: str,
    kind: common.DimensionKind = common.DimensionKind.VERTICAL,
    is_cartesian_axis: bool = True,
    staggered: str | None = None,
) -> type[common.Dimension]:
    """A dimension with the given tag, by default a vertical Cartesian axis."""
    if staggered is not None:
        cartesian = common.CartesianAxis.POINT
    else:
        cartesian = common.CartesianAxis.AXIS if is_cartesian_axis else None
    return common.get_dimension(f"{module}:{qualname}", kind, cartesian, staggered)


def _axes(*dims: type[common.Dimension]) -> ir.FunCall:
    return im.make_tuple(*(ir.AxisLiteral(dim=dim) for dim in dims))


_LONG_NAME = (
    "very_loooooooooooooooooooong_condition_to_force_a_line_break_and_test_alignment_of_branches"
)


ROUNDTRIP_CASES = [
    pytest.param(im.ref("x"), id="symref"),
    pytest.param(im.lambda_("x")(im.ref("x")), id="lambda"),
    pytest.param(ir.OffsetLiteral(value="I"), id="offset_literal"),
    pytest.param(
        im.divides_(
            im.multiplies_(
                im.plus(im.literal("1", "int64"), im.literal("2", "int64")),
                im.literal("3", "int64"),
            ),
            im.literal("4", "int64"),
        ),
        id="arithmetic",
    ),
    pytest.param(
        im.plus(
            im.plus(im.literal("1", "int64"), im.literal("2", "int64")),
            im.plus(im.literal("3", "int64"), im.literal("4", "int64")),
        ),
        id="associativity",
    ),
    pytest.param(im.deref("x"), id="deref"),
    pytest.param(im.call("lift")("x"), id="lift"),
    pytest.param(im.call("as_fieldop")("x"), id="as_fieldop"),
    pytest.param(
        im.not_(im.or_(im.not_("a"), im.and_("b", im.or_("c", "d")))),
        id="bool_arithmetic",
    ),
    pytest.param(
        im.call("shift")(im.ensure_offset("I"), im.ensure_offset_index(1)),
        id="shift",
    ),
    pytest.param(
        ir.CartesianOffset(domain=ir.AxisLiteral(dim=I), codomain=ir.AxisLiteral(dim=J)),
        id="cartesian_offset",
    ),
    pytest.param(
        im.tuple_get(im.literal("42", builtins.INTEGER_INDEX_BUILTIN), "x"), id="tuple_get"
    ),
    pytest.param(im.make_tuple("x", "y"), id="make_tuple"),
    pytest.param(ir.AxisLiteral(dim=I), id="axis_literal"),
    pytest.param(ir.AxisLiteral(dim=Vertex), id="axis_literal_location"),
    pytest.param(ir.AxisLiteral(dim=KHalfDim), id="axis_literal_staggered"),
    pytest.param(
        ir.AxisLiteral(
            dim=common.get_dimension("not.imported:Outer.Local", common.DimensionKind.LOCAL)
        ),
        id="axis_literal_not_importable",
    ),
    pytest.param(
        _axes(
            _cartesian_vertical_dimension("a.dims", "K"),
            _cartesian_vertical_dimension("b.dims", "K"),
            KDim,
        ),
        id="colliding_qualnames",
    ),
    pytest.param(
        _axes(
            *(
                common.flip_staggered(_cartesian_vertical_dimension(module, "K", staggered="KHalf"))
                for module in ("a.dims", "b.dims")
            )
        ),
        id="colliding_staggered_qualnames",
    ),
    pytest.param(
        _axes(
            _cartesian_vertical_dimension("a", "K"),
            _cartesian_vertical_dimension("a", "K", common.DimensionKind.HORIZONTAL),
        ),
        id="dimensions_sharing_their_tag",
    ),
    pytest.param(ir.AxisLiteral(dim=V2EDim), id="axis_literal_local"),
    pytest.param(
        im.call("broadcast")(
            "a", im.make_tuple(ir.AxisLiteral(dim=Vertex), ir.AxisLiteral(dim=V2EDim))
        ),
        id="broadcast_to_local_dimension",
    ),
    pytest.param(
        im.call("shift")(
            im.ensure_offset("Δx"),
            im.call("named_range")(
                ir.AxisLiteral(dim=_cartesian_vertical_dimension("maillage.géo", "Ωz")), "x", "y"
            ),
            ir.AxisLiteral(
                dim=_cartesian_vertical_dimension(
                    "maillage.géo", "_Ñ1", common.DimensionKind.LOCAL, is_cartesian_axis=False
                )
            ),
        ),
        id="non_ascii_names",
    ),
    pytest.param(
        _axes(
            _cartesian_vertical_dimension("maillage.géo", "Δx"),
            _cartesian_vertical_dimension(
                "other.géo", "Δx"
            ),  # collides: told apart by non-ASCII module parts
            common.flip_staggered(
                _cartesian_vertical_dimension("maillage.géo", "Ωz", staggered="ΩzHalf")
            ),
            _cartesian_vertical_dimension(
                "maillage.géo", "_Ñ1", common.DimensionKind.LOCAL, is_cartesian_axis=False
            ),
        ),
        id="non_ascii_identifiers",
    ),
    pytest.param(
        im.domain(common.GridType.CARTESIAN, {I: (0, 1), KHalfDim: ("x", "y")}),
        id="cartesian_domain_with_dimensions",
    ),
    pytest.param(im.named_range(ir.AxisLiteral(dim=I), "x", "y"), id="named_range"),
    pytest.param(im.call("cartesian_domain")("x"), id="cartesian_domain"),
    pytest.param(im.call("unstructured_domain")("x"), id="unstructured_domain"),
    pytest.param(im.if_("x", "y", "z"), id="if_short"),
    pytest.param(im.if_(_LONG_NAME, "y", "z"), id="if_long"),
    pytest.param(im.call("f")("x"), id="fun_call"),
    pytest.param(im.call(im.lambda_("x")(im.ref("x")))("x"), id="lambda_call"),
    pytest.param(
        ir.FunctionDefinition(id="f", params=[im.sym("x")], expr=im.ref("x")),
        id="function_definition",
    ),
    pytest.param(
        ir.Temporary(
            id="t", domain=im.ref("domain"), dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
        ),
        id="temporary",
    ),
    pytest.param(_SET_AT, id="set_at"),
    pytest.param(
        ir.IfStmt(
            cond=im.ref("cond"),
            true_branch=[
                _SET_AT,
                ir.IfStmt(cond=im.ref("cond"), true_branch=[_SET_AT], false_branch=[]),
            ],
            false_branch=[_SET_AT],
        ),
        id="if_stmt",
    ),
    pytest.param(
        ir.Program(
            id="f",
            function_definitions=[
                ir.FunctionDefinition(id="g", params=[im.sym("x")], expr=im.ref("x"))
            ],
            params=[im.sym("d"), im.sym("x"), im.sym("y")],
            declarations=[
                ir.Temporary(
                    id="tmp",
                    domain=im.call("cartesian_domain")(),
                    dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
                )
            ],
            body=[_SET_AT],
        ),
        id="program",
    ),
    pytest.param(
        ir.Program(
            id="f",
            function_definitions=[],
            params=[im.sym("x"), im.sym("y")],
            declarations=[],
            body=[
                ir.SetAt(
                    expr=im.ref("x"),
                    domain=im.domain(common.GridType.UNSTRUCTURED, {Vertex: (0, 1), KDim: (0, 2)}),
                    target=im.ref("y"),
                )
            ],
        ),
        id="program_with_dimensions",
    ),
    pytest.param(im.literal("1.0", "float32"), id="literal_float32"),
    pytest.param(im.literal("1", "int64"), id="literal_int64"),
    pytest.param(im.literal("1", "int8"), id="literal_int8"),
    pytest.param(im.literal("1", "int16"), id="literal_int16"),
    pytest.param(im.literal("True", "bool"), id="literal_bool"),
    pytest.param(
        ir.Temporary(
            id="t",
            domain=im.ref("domain"),
            dtype=ts.TupleType(
                types=[
                    ts.ScalarType(kind=ts.ScalarKind.BOOL),
                    ts.ScalarType(kind=ts.ScalarKind.INT16),
                ]
            ),
        ),
        id="temporary_tuple_dtype",
    ),
    pytest.param(
        ir.Temporary(
            id="t",
            domain=im.ref("domain"),
            dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64, shape=[3]),
        ),
        id="temporary_shaped_dtype",
    ),
    pytest.param(ir.InfinityLiteral.POSITIVE, id="infinity_positive"),
    pytest.param(ir.InfinityLiteral.NEGATIVE, id="infinity_negative"),
    pytest.param(
        im.named_range(
            ir.AxisLiteral(dim=KDim),
            ir.InfinityLiteral.NEGATIVE,
            im.literal("5", "int32"),
        ),
        id="named_range_unbounded",
    ),
    pytest.param(im.less_equal("a", "b"), id="less_equal"),
    pytest.param(im.greater_equal("a", "b"), id="greater_equal"),
]


@pytest.mark.parametrize("testee", ROUNDTRIP_CASES)
def test_pformat_pparse_roundtrip(testee):
    assert pparse(pformat(testee)) == testee


def test_function_local_dimension_roundtrip():
    axis = ir.AxisLiteral(dim=common.get_dimension("__main__:make.<locals>.L", "horizontal"))
    assert pparse(pformat(axis)) == axis
