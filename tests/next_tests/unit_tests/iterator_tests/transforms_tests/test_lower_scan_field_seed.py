# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from gt4py.next import common
from gt4py.next.iterator.ir_utils import domain_utils, ir_makers as im
from gt4py.next.iterator.transforms.lower_scan_field_seed import lower_scan_field_seed
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_specifications as ts


IDim = common.Dimension("IDim")
KDim = common.Dimension("KDim", kind=common.DimensionKind.VERTICAL)
float_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
column_field_type = ts.FieldType(dims=[IDim, KDim], dtype=float_type)
seed_field_type = ts.FieldType(dims=[IDim], dtype=float_type)
domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 3), KDim: (0, 5)})


def _scan_pass():
    return im.lambda_("acc", "a")(im.plus("acc", im.deref("a")))


def _infer(expr):
    return type_inference.infer(expr, offset_provider_type={}, allow_undeclared_symbols=True)


def test_field_seed():
    testee = _infer(
        im.as_fieldop(im.scan(_scan_pass(), True, KDim), domain)(
            im.ref("seed", seed_field_type), im.ref("a", column_field_type)
        )
    )

    expected = im.tuple_get(
        1,
        im.as_fieldop(
            im.scan(
                im.lambda_("acc", "a", "__scan_seed")(
                    im.let(
                        "__scan_state",
                        im.if_(
                            im.tuple_get(0, "acc"),
                            im.tuple_get(1, "acc"),
                            im.deref("__scan_seed"),
                        ),
                    )(im.make_tuple(True, im.call(_scan_pass())("__scan_state", "a")))
                ),
                True,
                KDim,
            ),
            domain,
        )(im.make_tuple(False, 0.0), "a", "seed"),
    )

    actual = lower_scan_field_seed(testee)
    assert actual == expected
    assert _infer(actual).type == column_field_type


def test_seed_names_do_not_capture():
    scan_pass = im.lambda_("acc", "__scan_seed")(im.plus("acc", im.deref("__scan_seed")))
    testee = _infer(
        im.as_fieldop(im.scan(scan_pass, True, KDim), domain)(
            im.ref("seed", seed_field_type), im.ref("a", column_field_type)
        )
    )

    actual = lower_scan_field_seed(testee)

    flagged_pass = actual.args[1].fun.args[0].args[0]
    assert [str(p.id) for p in flagged_pass.params] == ["acc", "__scan_seed", "__scan_seed_"]


def test_tuple_seed_with_field():
    seed_type = ts.TupleType(types=[seed_field_type, float_type])
    testee = _infer(
        im.as_fieldop(
            im.scan(
                im.lambda_("acc", "a")(
                    im.make_tuple(im.plus(im.tuple_get(0, "acc"), im.deref("a")), 1.0)
                ),
                True,
                KDim,
            ),
            domain,
        )(im.ref("seed", seed_type), im.ref("a", column_field_type))
    )

    actual = lower_scan_field_seed(testee)

    flagged_seed = actual.args[1].args[0]
    assert flagged_seed == im.make_tuple(False, im.make_tuple(0.0, 0.0))


def test_scalar_seed_unchanged():
    testee = _infer(
        im.as_fieldop(im.scan(_scan_pass(), True, KDim), domain)(
            im.ref("seed", float_type), im.ref("a", column_field_type)
        )
    )

    assert lower_scan_field_seed(testee) == testee


def test_domain_annex():
    testee = _infer(
        im.as_fieldop(im.scan(_scan_pass(), True, KDim), domain)(
            im.ref("seed", seed_field_type), im.ref("a", column_field_type)
        )
    )
    symbolic_domain = domain_utils.SymbolicDomain.from_expr(domain)
    testee.annex.domain = symbolic_domain

    actual = lower_scan_field_seed(testee)

    assert actual.annex.domain == symbolic_domain
    assert actual.args[1].annex.domain == (symbolic_domain, symbolic_domain)
