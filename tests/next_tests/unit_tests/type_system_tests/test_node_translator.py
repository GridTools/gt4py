# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from gt4py import eve
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.type_system import node_translator


def test_type_specs_are_shared():
    expr = im.call(im.ref("f", "float64"))(im.ref("a", "float64"))
    expr.type = im.ensure_type("float64")

    translated = node_translator.TypeSpecPreservingTranslator().visit(expr)
    copied = eve.NodeTranslator().visit(expr)

    assert translated == expr
    for path in (lambda e: e, lambda e: e.fun, lambda e: e.args[0]):
        assert path(translated) is not path(expr)
        assert path(translated).type is path(expr).type
        assert path(copied).type is not path(expr).type
