# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy

import pytest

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


def test_copies_share_type_specs():
    from gt4py import eve
    from gt4py.next import common
    from gt4py.next.iterator.ir_utils import ir_makers as im

    type_ = ts.FieldType(
        dims=[common.Dimension("I")], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    )
    node = im.plus(im.ref("a", type_), im.ref("b", type_))

    assert copy.copy(type_) is type_
    assert copy.deepcopy(type_) is type_
    assert copy.deepcopy(node).args[0].type is type_
    assert eve.NodeTranslator().visit(node).args[1].type is type_
