# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from gt4py import next as gtx
from gt4py._core import definitions as core_defs
from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im, misc
from gt4py.next.iterator.transforms import inline_lambdas
from gt4py.next.type_system import type_specifications as ts


@pytest.mark.parametrize(
    "value,expected",
    [
        (itir.Literal(value="True", type=ts.ScalarType(kind=ts.ScalarKind.BOOL)), True),
        (itir.Literal(value="False", type=ts.ScalarType(kind=ts.ScalarKind.BOOL)), False),
        (itir.Literal(value="1", type=ts.ScalarType(kind=ts.ScalarKind.INT8)), gtx.int8(1)),
        (itir.Literal(value="1", type=ts.ScalarType(kind=ts.ScalarKind.UINT8)), gtx.uint8(1)),
        (itir.Literal(value="1", type=ts.ScalarType(kind=ts.ScalarKind.INT16)), gtx.int16(1)),
        (itir.Literal(value="1", type=ts.ScalarType(kind=ts.ScalarKind.UINT16)), gtx.uint16(1)),
        (itir.Literal(value="1", type=ts.ScalarType(kind=ts.ScalarKind.INT32)), gtx.int32(1)),
        (itir.Literal(value="1", type=ts.ScalarType(kind=ts.ScalarKind.UINT32)), gtx.uint32(1)),
        (itir.Literal(value="1", type=ts.ScalarType(kind=ts.ScalarKind.INT64)), gtx.int64(1)),
        (itir.Literal(value="1", type=ts.ScalarType(kind=ts.ScalarKind.UINT64)), gtx.uint64(1)),
        (
            itir.Literal(value="0.1", type=ts.ScalarType(kind=ts.ScalarKind.FLOAT32)),
            gtx.float32("0.1"),
        ),
        (
            itir.Literal(value="0.1", type=ts.ScalarType(kind=ts.ScalarKind.FLOAT64)),
            gtx.float64("0.1"),
        ),
        (
            itir.Literal(value="1", type=ts.ScalarType(kind=ts.ScalarKind.FLOAT64)),
            gtx.float64("1.0"),
        ),
    ],
    ids=lambda param: (
        f"Literal[{param.value}, {param.type}]" if isinstance(param, itir.Literal) else str(param)
    ),
)
def test_value_from_literal(value, expected):
    result = misc.value_from_literal(value)

    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "expr,  expected_expr",
    [
        (
            im.let("a", "b")(im.make_tuple(im.tuple_get(0, "a"), im.tuple_get(42, "a"))),
            im.ref("b"),
        ),
        (
            im.tuple_get(1, im.ref("a")),
            im.ref("a"),
        ),
        (
            im.make_tuple(im.tuple_get(0, im.ref("a")), im.tuple_get(42, im.ref("a"))),
            im.ref("a"),
        ),
        (
            im.make_tuple(
                im.tuple_get(1, im.ref("a")),
                im.make_tuple(im.tuple_get(2, im.ref("a")), im.tuple_get(0, im.ref("a"))),
            ),
            im.ref("a"),
        ),
        (
            im.tuple_get(3, im.tuple_get(0, im.ref("a"))),
            im.ref("a"),
        ),
        (
            im.tuple_get(
                1,
                im.as_fieldop("scan")(
                    im.lambda_("state", "val")(
                        im.make_tuple("val", im.plus(im.tuple_get(0, "state"), "val"))
                    )
                ),
            ),
            im.as_fieldop("scan")(
                im.lambda_("state", "val")(
                    im.make_tuple("val", im.plus(im.tuple_get(0, "state"), "val"))
                )
            ),
        ),
        (
            im.plus(im.ref("a"), im.ref("b")),
            im.plus(im.ref("a"), im.ref("b")),
        ),
        (
            im.call("as_fieldop")(im.ref("a")),
            im.call("as_fieldop")(im.ref("a")),
        ),
    ],
)
def test_extract_projector(expr, expected_expr):
    actual_projector, actual_expr = misc.extract_projector(expr)
    assert actual_expr == expected_expr

    if expr == expected_expr:
        assert actual_projector is None

    if actual_projector is not None:
        applied_projector = im.call(actual_projector)(actual_expr)

        # simplify original expression and applied projector for comparison
        applied_projector = inline_lambdas.InlineLambdas.apply(applied_projector)
        inlined_expr = inline_lambdas.InlineLambdas.apply(expr)
        assert applied_projector == inlined_expr


class IHalfDim(gtx.StaggeredWith["IDim"], edge=True): ...


class IDim(gtx.StaggeredWith[IHalfDim]): ...


class JDim(gtx.CartesianDimension): ...


def test_check_consistent_dimensions_rejects_a_shared_tag():
    redefined = common.get_dimension(
        IDim.tag, common.DimensionKind.VERTICAL, cartesian=common.CartesianAxis.AXIS
    )
    misc.check_consistent_dimensions([IDim, IDim, JDim])
    with pytest.raises(ValueError, match="share the tag"):
        misc.check_consistent_dimensions([IDim, redefined])
    # a staggered pair refers to its partner, also where the partner itself is absent
    with pytest.raises(ValueError, match=f"share the tag '{IDim.tag}'"):
        misc.check_consistent_dimensions([common.flip_staggered(IDim), redefined])


def test_mismatched_string_named_staggered_pair_is_rejected():
    class Point(gtx.StaggeredWith["Edge"]): ...

    class Edge(gtx.StaggeredWith["Other"], edge=True): ...

    with pytest.raises(ValueError, match="share the tag") as error:
        misc.check_consistent_dimensions([Point, Edge])
    message = str(error.value)
    assert "edge of the staggered pair with" in message
    assert Edge.tag in message


class Vertex(gtx.Dimension): ...


class Edge(gtx.Dimension): ...


class E2VDim(gtx.Dimension, kind=gtx.DimensionKind.LOCAL): ...


def _vertical(dim: type[common.Dimension]) -> type[common.Dimension]:
    """The dimension with the tag of `dim`, but another kind."""
    return common.get_dimension(dim.tag, common.DimensionKind.VERTICAL, common.CartesianAxis.AXIS)


def _program(
    param_dims: list[list[type[common.Dimension]]],
    axis_literals: list[type[common.Dimension]],
) -> itir.Program:
    float_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym(f"f{i}", ts.FieldType(dims=dims, dtype=float_type))
            for i, dims in enumerate(param_dims)
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.ref("f0"),
                domain=im.call("cartesian_domain")(
                    *(im.named_range(itir.AxisLiteral(dim=dim), 0, 1) for dim in axis_literals)
                ),
                target=im.ref("f0"),
            )
        ],
    )


def _connectivity_type(local_dim: type[common.Dimension]) -> common.NeighborConnectivityType:
    return common.NeighborConnectivityType(
        domain=(Edge, local_dim),
        codomain=Vertex,
        skip_value=None,
        dtype=core_defs.dtype(np.int32),
        max_neighbors=2,
    )


def test_check_program_dimensions_accepts_consistent_dimensions():
    program = _program(param_dims=[[IDim, JDim], [IDim]], axis_literals=[IDim, JDim])
    misc.check_program_dimensions(program, {E2VDim.tag: _connectivity_type(E2VDim)})
    misc.check_program_dimensions(program, {})


def test_check_program_dimensions_collects_the_axis_literals():
    program = _program(param_dims=[[IDim]], axis_literals=[IDim, _vertical(IDim)])
    with pytest.raises(ValueError, match=f"share the tag '{IDim.tag}'"):
        misc.check_program_dimensions(program, {})


def test_check_program_dimensions_collects_the_parameter_types():
    program = _program(param_dims=[[IDim], [_vertical(IDim)]], axis_literals=[IDim])
    with pytest.raises(ValueError, match=f"share the tag '{IDim.tag}'"):
        misc.check_program_dimensions(program, {})


def test_check_program_dimensions_collects_the_offset_provider_types():
    program = _program(param_dims=[[Edge]], axis_literals=[Edge])
    clashing_type = common.NeighborConnectivityType(
        domain=(_vertical(Edge), E2VDim),
        codomain=Vertex,
        skip_value=None,
        dtype=core_defs.dtype(np.int32),
        max_neighbors=2,
    )
    with pytest.raises(ValueError, match=f"share the tag '{Edge.tag}'"):
        misc.check_program_dimensions(program, {E2VDim.tag: clashing_type})
