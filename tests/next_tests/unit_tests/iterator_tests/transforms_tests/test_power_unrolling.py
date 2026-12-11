# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.eve import SymbolRef
from gt4py.next import common
from gt4py.next.iterator import ir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms import pass_manager
from gt4py.next.iterator.transforms.power_unrolling import PowerUnrolling
from gt4py.next.type_system import type_specifications as ts


IDim = common.Dimension("IDim")
float_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
field_type = ts.FieldType(dims=[IDim], dtype=float_type)
domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5)})


def power_as_fieldop(base: ir.Expr | str, exponent: ir.Expr | str, *domain_args) -> ir.FunCall:
    stencil = im.lambda_("a", "b")(im.call("power")(im.deref("a"), im.deref("b")))
    return im.as_fieldop(stencil, *domain_args)(base, exponent)


def test_power_unrolling_zero():
    pytest.xfail(
        "Not implementeds we don't have an easy way to determine the type of the one literal (type inference is to expensive)."
    )
    testee = im.call("power")("x", 0)
    expected = im.literal_from_value(1)

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_one():
    testee = im.call("power")("x", 1)
    expected = ir.SymRef(id=SymbolRef("x"))

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_two():
    testee = im.call("power")("x", 2)
    expected = im.multiplies_("x", "x")

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_two_x_plus_two():
    testee = im.call("power")(im.plus("x", 2), 2)
    expected = im.let("power_1", im.plus("x", 2))(im.multiplies_("power_1", "power_1"))

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_two_x_plus_one_times_three():
    testee = im.call("power")(im.multiplies_(im.plus("x", 1), 3), 2)
    expected = im.let("power_1", im.multiplies_(im.plus("x", 1), 3))(
        im.multiplies_("power_1", "power_1")
    )

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_three():
    testee = im.call("power")("x", 3)
    expected = im.multiplies_(im.multiplies_("x", "x"), "x")

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_four():
    testee = im.call("power")("x", 4)
    expected = im.let("power_2", im.multiplies_("x", "x"))(im.multiplies_("power_2", "power_2"))

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_five():
    testee = im.call("power")("x", 5)
    tmp2 = im.multiplies_("x", "x")
    expected = im.multiplies_(im.multiplies_(tmp2, tmp2), "x")
    expected = im.let("power_2", im.multiplies_("x", "x"))(
        im.multiplies_(im.multiplies_("power_2", "power_2"), "x")
    )

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_seven():
    testee = im.call("power")("x", 7)
    expected = im.call("power")("x", 7)

    actual = PowerUnrolling.apply(testee, max_unroll=5)
    assert actual == expected


def test_power_unrolling_seven_unrolled():
    testee = im.call("power")("x", 7)
    expected = im.let("power_2", im.multiplies_("x", "x"))(
        im.multiplies_(im.multiplies_(im.multiplies_("power_2", "power_2"), "power_2"), "x")
    )

    actual = PowerUnrolling.apply(testee, max_unroll=7)
    assert actual == expected


def test_power_unrolling_seven_x_plus_one_unrolled():
    testee = im.call("power")(im.plus("x", 1), 7)
    expected = im.let("power_1", im.plus("x", 1))(
        im.let("power_2", im.multiplies_("power_1", "power_1"))(
            im.multiplies_(
                im.multiplies_(im.multiplies_("power_2", "power_2"), "power_2"), "power_1"
            )
        )
    )

    actual = PowerUnrolling.apply(testee, max_unroll=7)
    assert actual == expected


def test_power_unrolling_eight():
    testee = im.call("power")("x", 8)
    expected = im.call("power")("x", 8)

    actual = PowerUnrolling.apply(testee, max_unroll=5)
    assert actual == expected


def test_power_unrolling_eight_unrolled():
    testee = im.call("power")("x", 8)
    expected = im.let("power_2", im.multiplies_("x", "x"))(
        im.let("power_4", im.multiplies_("power_2", "power_2"))(
            im.multiplies_("power_4", "power_4")
        )
    )

    actual = PowerUnrolling.apply(testee, max_unroll=8)
    assert actual == expected


def test_power_unrolling_eight_x_plus_one_unrolled():
    testee = im.call("power")(im.plus("x", 1), 8)
    expected = im.let("power_1", im.plus("x", 1))(
        im.let("power_2", im.multiplies_("power_1", "power_1"))(
            im.let("power_4", im.multiplies_("power_2", "power_2"))(
                im.multiplies_("power_4", "power_4")
            )
        )
    )

    actual = PowerUnrolling.apply(testee, max_unroll=8)
    assert actual == expected


@pytest.mark.parametrize(
    "exponent", [im.literal_from_value(2.0), im.literal("2", "float32"), im.literal("2", "int64")]
)
def test_power_unrolling_typed_literal(exponent):
    testee = im.call("power")("x", exponent)
    expected = im.multiplies_("x", "x")

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


@pytest.mark.parametrize(
    "exponent",
    [
        im.literal_from_value(-2),
        im.literal_from_value(-2.0),
        im.literal_from_value(0),
        im.literal_from_value(2.5),
        im.literal_from_value(6),
        im.ref("n"),
        im.call("neg")(2),
    ],
)
def test_power_unrolling_not_unrolled(exponent):
    testee = im.call("power")("x", exponent)

    actual = PowerUnrolling.apply(testee)
    assert actual == testee


def test_power_unrolling_nested():
    testee = im.call("power")(im.plus(im.call("power")("x", 2), 1), 2)
    expected = im.let("power_1", im.plus(im.multiplies_("x", "x"), 1))(
        im.multiplies_("power_1", "power_1")
    )

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


@pytest.mark.parametrize("domain_args", [(), (domain,)])
def test_power_unrolling_as_fieldop(domain_args):
    testee = power_as_fieldop("x", 3.0, *domain_args)
    expected = im.as_fieldop(
        im.lambda_("a")(
            im.let("power_1", im.deref("a"))(
                im.multiplies_(im.multiplies_("power_1", "power_1"), "power_1")
            )
        ),
        *domain_args,
    )("x")

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_as_fieldop_one():
    testee = power_as_fieldop("x", 1)
    expected = im.as_fieldop(im.lambda_("a")(im.deref("a")))("x")

    actual = PowerUnrolling.apply(testee)
    assert actual == expected


def test_power_unrolling_as_fieldop_preserves_domain_annex():
    testee = power_as_fieldop("x", 2, domain)
    testee.annex.domain = "sentinel"

    actual = PowerUnrolling.apply(testee)
    assert actual.annex.domain == "sentinel"


@pytest.mark.parametrize(
    "exponent", ["n", im.literal_from_value(-2), im.literal_from_value(2.5), 6]
)
def test_power_unrolling_as_fieldop_not_unrolled(exponent):
    testee = power_as_fieldop("x", exponent, domain)

    actual = PowerUnrolling.apply(testee)
    assert actual == testee


def test_power_unrolling_as_fieldop_other_stencil():
    # the literal is not the exponent
    testee = im.as_fieldop(im.lambda_("a", "b")(im.call("power")(im.deref("b"), im.deref("a"))))(
        "x", 2
    )

    actual = PowerUnrolling.apply(testee)
    assert actual == testee


def _program(expr: ir.Expr) -> ir.Program:
    return ir.Program(
        id="power",
        function_definitions=[],
        params=[im.sym("x", field_type), im.sym("n", float_type), im.sym("out", field_type)],
        declarations=[],
        body=[ir.SetAt(expr=expr, domain=domain, target=im.ref("out"))],
    )


def _has_power(node: ir.Node) -> bool:
    return any(ref.id == "power" for ref in node.walk_values().if_isinstance(ir.SymRef).to_list())


@pytest.mark.parametrize(
    "pipeline",
    [
        pass_manager.apply_common_transforms,
        pass_manager.apply_fieldview_transforms,
    ],
)
@pytest.mark.parametrize("exponent, unrolled", [(2, True), (2.0, True), (6, False), ("n", False)])
def test_pipeline_power_unrolled(pipeline, exponent, unrolled):
    program = _program(power_as_fieldop("x", exponent))

    actual = pipeline(program, offset_provider={})
    assert _has_power(actual) != unrolled
