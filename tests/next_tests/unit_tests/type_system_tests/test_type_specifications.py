# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy

import pytest

from gt4py import eve
from gt4py.next import common
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.type_system import type_specifications as ts


@pytest.mark.parametrize(
    "constraint",
    [
        None,
        ts.ScalarType,
        ts.TypeSpec,
        (ts.ScalarType,),
        (ts.ScalarType, ts.FieldType),
    ],
)
def test_deferred_type_accepts_type_spec_constraints(constraint):
    assert ts.DeferredType(constraint=constraint).constraint is constraint


@pytest.mark.parametrize("constraint", [int, ts.ScalarType(kind=ts.ScalarKind.INT32)])
def test_deferred_type_rejects_non_type_spec_constraint(constraint):
    # 'constraint' is annotated as 'type[TypeSpec] | tuple[type[TypeSpec], ...] | None',
    # which is checked with 'issubclass()' and not just with "is a class at all".
    with pytest.raises(TypeError, match="constraint"):
        ts.DeferredType(constraint=constraint)


def test_deferred_type_rejects_non_type_spec_constraint_in_tuple():
    with pytest.raises(TypeError, match="constraint"):
        ts.DeferredType(constraint=(ts.ScalarType, int))


def test_type_specs_are_strictly_immutable():
    scalar = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    field = ts.FieldType(dims=[common.Dimension("I")], dtype=scalar)  # lists are coerced

    assert isinstance(field.dims, tuple)
    assert copy.copy(field) is field
    assert copy.deepcopy(field) is field


def test_type_specs_are_shared_by_translators():
    expr = im.call(im.ref("f", "float64"))(im.ref("a", "float64"))
    expr.type = im.ensure_type("float64")

    translated = eve.NodeTranslator().visit(expr)

    assert translated == expr
    for path in (lambda e: e, lambda e: e.fun, lambda e: e.args[0]):
        assert path(translated) is not path(expr)
        assert path(translated).type is path(expr).type
