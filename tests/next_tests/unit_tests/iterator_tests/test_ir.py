# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py import eve
from gt4py.next import fingerprinting
from gt4py.next.iterator import ir
from gt4py.next.type_system import type_specifications as ts


@pytest.fixture(
    params=[ir.lenient_ir_fingerprinter, fingerprinting.strict_fingerprinter],
    ids=["lenient_ir", "strict"],
)
def fingerprinter(request):
    return request.param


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


def test_fingerprint(fingerprinter):
    loc1 = eve.SourceLocation(filename="loc1", line=1, column=1)
    loc2 = eve.SourceLocation(filename="loc2", line=1, column=1)
    node1 = ir.SymRef(id="abc", location=loc1)
    node2 = ir.SymRef(id="abc", location=loc2)
    node3 = ir.SymRef(id="abcd", location=loc1)
    assert fingerprinter(node1) == fingerprinter(node2)
    assert fingerprinter(node1) != fingerprinter(node3)


def test_fingerprint_nested(fingerprinter):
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
    assert fingerprinter(node1) == fingerprinter(node2)
    assert fingerprinter(node1) != fingerprinter(node3)


def test_type_in_strict_fingerprint_only():
    node1 = ir.SymRef(id="abc", type=ts.ScalarType(kind=ts.ScalarKind.FLOAT64))
    node2 = ir.SymRef(id="abc", type=ts.ScalarType(kind=ts.ScalarKind.FLOAT32))
    assert fingerprinting.strict_fingerprinter(node1) != fingerprinting.strict_fingerprinter(node2)
    assert ir.lenient_ir_fingerprinter(node1) == ir.lenient_ir_fingerprinter(node2)
