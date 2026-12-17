# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py import eve
from gt4py.next import common
from gt4py.next.iterator import ir


def test_noninstantiable():
    with pytest.raises(TypeError, match="non-instantiable"):
        ir.Node()
    with pytest.raises(TypeError, match="non-instantiable"):
        ir.Expr()


def test_str():
    testee = ir.Lambda(params=[ir.Sym(id="x")], expr=ir.SymRef(id="x"))
    expected = "λ(x) → x"
    actual = str(testee)
    assert actual == expected


def test_fingerprint():
    loc1 = eve.SourceLocation(filename="loc1", line=1, column=1)
    loc2 = eve.SourceLocation(filename="loc2", line=1, column=1)
    node1 = ir.SymRef(id="abc", location=loc1)
    node2 = ir.SymRef(id="abc", location=loc2)
    node3 = ir.SymRef(id="abcd", location=loc1)
    assert ir.lenient_ir_fingerprinter(node1) == ir.lenient_ir_fingerprinter(node2)
    assert ir.lenient_ir_fingerprinter(node1) != ir.lenient_ir_fingerprinter(node3)


def test_fingerprint_nested():
    def node_maker(fun: str, filename: str):
        loc = eve.SourceLocation(filename=filename, line=1, column=1)
        return ir.FunCall(
            fun=ir.SymRef(id=fun, location=loc),
            args=[ir.SymRef(id="arg", location=loc)],
            location=loc,
        )

    node1 = node_maker("f1", "loc1")
    node2 = node_maker("f1", "loc2")
    node3 = node_maker("f3", "loc1")
    assert ir.lenient_ir_fingerprinter(node1) == ir.lenient_ir_fingerprinter(node2)
    assert ir.lenient_ir_fingerprinter(node1) != ir.lenient_ir_fingerprinter(node3)


class IDim(common.CartesianDimension): ...


class KDim(common.CartesianDimension, kind=common.DimensionKind.VERTICAL): ...


def test_axis_literal_holds_a_dimension():
    axis = ir.AxisLiteral(dim=KDim)
    assert axis.dim is KDim
    assert axis.value == KDim.tag
    assert axis.kind is common.DimensionKind.VERTICAL


@pytest.mark.parametrize(
    "value",
    [common.Dimension, common.CartesianDimension, IDim.tag, IDim(3), 3, None],
    ids=["abstract_dimension", "cartesian_abstract_dimension", "tag", "index", "int", "none"],
)
def test_axis_literal_rejects_what_is_not_a_dimension(value):
    with pytest.raises(TypeError):
        ir.AxisLiteral(dim=value)
