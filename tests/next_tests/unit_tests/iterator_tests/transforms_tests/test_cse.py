# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import textwrap

from gt4py.eve.utils import SequentialIDGenerator
from gt4py.next import common, utils
from gt4py.next.iterator import ir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.type_system import type_specifications as it_ts
from gt4py.next.type_system import type_specifications as ts
from gt4py.next.iterator.transforms.cse import (
    CommonSubexpressionElimination,
    extract_subexpression,
)


@pytest.fixture
def offset_provider_type(request):
    return {"I": common.Dimension("I", kind=common.DimensionKind.HORIZONTAL)}


@pytest.fixture
def opaque_fun(request):
    return im.ref(
        "opaque_fun",
        ts.FunctionType(
            pos_only_args=[],
            pos_or_kw_args={
                "f": ts.DeferredType(constraint=None),
                "g": ts.DeferredType(constraint=None),
            },
            kw_only_args={},
            returns=ts.DeferredType(constraint=None),
        ),
    )


def test_trivial(uids: utils.IDGeneratorPool):
    common = im.plus("x", "y")
    testee = im.plus(common, common)
    expected = im.let("_cs_0", common)(im.plus("_cs_0", "_cs_0"))
    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected


def test_lambda_capture(uids: utils.IDGeneratorPool):
    common = ir.FunCall(fun=ir.SymRef(id="plus"), args=[ir.SymRef(id="x"), ir.SymRef(id="y")])
    testee = ir.FunCall(fun=ir.Lambda(params=[ir.Sym(id="x")], expr=common), args=[common])
    expected = testee
    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected


def test_lambda_no_capture(uids: utils.IDGeneratorPool):
    common = im.plus("x", "y")
    testee = im.call(im.lambda_("z")(im.plus("x", "y")))(im.plus("x", "y"))
    expected = im.let("_cs_0", common)("_cs_0")
    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected


def test_lambda_nested_capture(uids: utils.IDGeneratorPool):
    def common_expr():
        return im.plus("x", "y")

    # (λ(x, y) → x + y)(x + y, x + y)
    testee = im.call(im.lambda_("x", "y")(common_expr()))(common_expr(), common_expr())
    # (λ(_cs_1) → _cs_1 + _cs_1)(x + y)
    expected = im.let("_cs_0", common_expr())(im.plus("_cs_0", "_cs_0"))
    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected


def test_lambda_nested_capture_scoped(uids: utils.IDGeneratorPool):
    def common_expr():
        return im.plus("x", "x")

    # λ(x) → (λ(y) → y + (x + x + (x + x)))(z)
    testee = im.lambda_("x")(im.let("y", "z")(im.plus("y", im.plus(common_expr(), common_expr()))))
    # λ(x) → (λ(_cs_1) → z + (_cs_1 + _cs_1))(x + x)
    expected = im.lambda_("x")(
        im.let("_cs_0", common_expr())(im.plus("z", im.plus("_cs_0", "_cs_0")))
    )
    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected


def test_lambda_redef(uids: utils.IDGeneratorPool):
    def common_expr():
        return im.lambda_("a")(im.plus("a", 1))

    # (λ(f1) → (λ(f2) → f1(2) + f2(3))(λ(a) → a + 1))(λ(a) → a + 1)
    testee = im.let("f1", common_expr())(
        im.let("f2", common_expr())(im.plus(im.call("f1")(2), im.call("f2")(3)))
    )
    # (λ(_cs_1) → _cs_1(2) + _cs_1(3))(λ(a) → a + 1)
    expected = im.let("_cs_0", common_expr())(im.plus(im.call("_cs_0")(2), im.call("_cs_0")(3)))
    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected


def test_lambda_redef_same_arg(uids: utils.IDGeneratorPool):
    def common_expr():
        return im.lambda_("a")(im.plus("a", 1))

    # (λ(f1) → (λ(f2) → f1(2) + f2(2))(λ(a) → a + 1))(λ(a) → a + 1)
    testee = im.let("f1", common_expr())(
        im.let("f2", common_expr())(im.plus(im.call("f1")(2), im.call("f2")(2)))
    )
    # (λ(_cs_1) → (λ(_cs_2) → _cs_2 + _cs_2)(_cs_1(2)))(λ(a) → a + 1)
    expected = im.let("_cs_0", common_expr())(
        im.let("_cs_1", im.call("_cs_0")(2))(im.plus("_cs_1", "_cs_1"))
    )
    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected


def test_lambda_redef_same_arg_scope(uids: utils.IDGeneratorPool):
    pytest.xfail(
        reason="Not implemented. The CSE pass may not extract from a lambda function"
        "unless it knows the function is unconditionally evaluated. For this"
        "case this currently beyond scope."
    )

    def common_expr():
        return im.lambda_("a")(im.plus("a", im.plus(1, 1)))

    # (λ(f1) → (λ(f2) → f1(2) + f2(2))(λ(a) → a + (1 + 1)))(λ(a) → a + (1 + 1)) + (1 + 1 + (1 + 1))
    testee = im.plus(
        im.let("f1", common_expr())(
            im.let("f2", common_expr())(im.plus(im.call("f1")(2), im.call("f2")(2)))
        ),
        im.plus(im.plus(1, 1), im.plus(1, 1)),
    )
    # (λ(_cs_3) → (λ(_cs_1) → (λ(_cs_4) → _cs_4 + _cs_4 + (_cs_3 + _cs_3))(_cs_1(2)))(
    #   λ(a) → a + _cs_3))(1 + 1)
    expected = im.let("_cs_2", im.plus(1, 1))(
        im.let("_cs_0", im.lambda_("a")(im.plus("a", "_cs_2")))(
            im.let("_cs_3", im.call("_cs_0")(2))(
                im.plus(im.plus("_cs_3", "_cs_3"), im.plus("_cs_2", "_cs_2"))
            )
        )
    )
    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected


def test_if_can_deref_no_extraction(offset_provider_type, uids: utils.IDGeneratorPool):
    # Test that a subexpression only occurring in one branch of an `if_` is not moved outside the
    # if statement. A case using `can_deref` is used here as it is common.

    # if can_deref(⟪Iₒ, 1ₒ⟫(it)) then ·⟪Iₒ, 1ₒ⟫(it) + ·⟪Iₒ, 1ₒ⟫(it) else 1
    testee = im.if_(
        im.can_deref(im.shift("I", 1)("it")),
        im.plus(im.deref(im.shift("I", 1)("it")), im.deref(im.shift("I", 1)("it"))),
        # use something more involved where a subexpression can still be eliminated
        im.literal("1", "int32"),
    )
    # (λ(_cs_1) → if can_deref(_cs_1) then (λ(_cs_2) → _cs_2 + _cs_2)(·_cs_1) else 1)(⟪Iₒ, 1ₒ⟫(it))
    expected = im.let("_cs_0", im.shift("I", 1)("it"))(
        im.if_(
            im.can_deref("_cs_0"),
            im.let("_cs_1", im.deref("_cs_0"))(im.plus("_cs_1", "_cs_1")),
            im.literal("1", "int32"),
        )
    )

    actual = CommonSubexpressionElimination.apply(
        testee, offset_provider_type=offset_provider_type, within_stencil=True, uids=uids
    )
    assert actual == expected


def test_if_can_deref_eligible_extraction(offset_provider_type, uids: utils.IDGeneratorPool):
    # Test that a subexpression only occurring in both branches of an `if_` is moved outside the
    # if statement. A case using `can_deref` is used here as it is common.

    # if can_deref(⟪Iₒ, 1ₒ⟫(it)) then ·⟪Iₒ, 1ₒ⟫(it) else ·⟪Iₒ, 1ₒ⟫(it) + ·⟪Iₒ, 1ₒ⟫(it)
    testee = im.if_(
        im.can_deref(im.shift("I", 1)("it")),
        im.deref(im.shift("I", 1)("it")),
        im.plus(im.deref(im.shift("I", 1)("it")), im.deref(im.shift("I", 1)("it"))),
    )
    # (λ(_cs_3) → (λ(_cs_1) → if can_deref(_cs_3) then _cs_1 else _cs_1 + _cs_1)(·_cs_3))(⟪Iₒ, 1ₒ⟫(it))
    expected = im.let("_cs_2", im.shift("I", 1)("it"))(
        im.let("_cs_0", im.deref("_cs_2"))(
            im.if_(im.can_deref("_cs_2"), "_cs_0", im.plus("_cs_0", "_cs_0"))
        )
    )

    actual = CommonSubexpressionElimination.apply(
        testee, offset_provider_type=offset_provider_type, within_stencil=True, uids=uids
    )
    assert actual == expected


def test_if_eligible_extraction(offset_provider_type, uids: utils.IDGeneratorPool):
    # Test that a subexpression only occurring in the condition of an `if_` is moved outside the
    # if statement.

    # if ((a ∧ b) ∧ (a ∧ b)) then c else d
    testee = im.if_(im.and_(im.and_("a", "b"), im.and_("a", "b")), "c", "d")
    # (λ(_cs_1) → if _cs_1 ∧ _cs_1 then c else d)(a ∧ b)
    expected = im.let("_cs_0", im.and_("a", "b"))(im.if_(im.and_("_cs_0", "_cs_0"), "c", "d"))

    actual = CommonSubexpressionElimination.apply(
        testee, offset_provider_type=offset_provider_type, within_stencil=True, uids=uids
    )
    assert actual == expected


def test_extract_subexpression_conversion_to_assignment_stmt_form():
    # TODO(tehrengruber): Remove. This test is too complicated for the little coverage of
    #  `extract_subexpression` it has. Since the algorithm is useful we just leave it here for now.
    # Test `extract_subexpression` component of CSE pass. We start by an ITIR let expression
    #  and rewrite it into an assignment statement based form (e.g. a string of `var = value`
    #  and a return expression). The rewriting is based on the `extract_subexpression` function.
    def is_let(node: ir.Expr):
        return isinstance(node, ir.FunCall) and isinstance(node.fun, ir.Lambda)

    testee = im.plus(
        im.let(("c", im.let(("a", 1), ("b", 2))(im.plus("a", "b"))), ("d", 3))(im.plus("c", "d")), 4
    )

    expected = textwrap.dedent(
        """
        a = 1
        b = 2
        c = a + b
        d = 3
        _let_result_0 = c + d
        return _let_result_0 + 4
    """
    ).strip()

    uid_gen = SequentialIDGenerator(prefix="_let_result")

    def convert_to_assignment_stmt_form(node: ir.Expr) -> tuple[list[tuple[str, ir.Expr]], ir.Expr]:
        assignment_stmts: list[tuple[str, ir.Expr]] = []

        if is_let(node):
            let_expr = node  # just for readability
            for let_param, let_arg in zip(let_expr.fun.params, let_expr.args, strict=True):
                sub_assignments, new_let_arg = convert_to_assignment_stmt_form(let_arg)
                assignment_stmts.extend(sub_assignments)
                assignment_stmts.append((let_param.id, new_let_arg))
            return assignment_stmts, let_expr.fun.expr

        return_expr, let_exprs, _ = extract_subexpression(
            node, lambda subexpr, num_occurences: is_let(subexpr), uid_gen
        )

        if let_exprs:
            for sym, let_expr in let_exprs.items():
                sub_assignments, new_let_expr = convert_to_assignment_stmt_form(let_expr)
                assignment_stmts.extend(sub_assignments)
                assignment_stmts.append((sym.id, new_let_expr))
        return assignment_stmts, return_expr

    def render_stmt_form(assignments: list[tuple[str, ir.Expr]], return_expr: ir.Expr) -> str:
        result = ""
        for var, value in assignments:
            result = result + f"{var} = {value}\n"
        result = result + f"return {return_expr}"
        return result

    actual = render_stmt_form(*convert_to_assignment_stmt_form(testee))
    assert actual == expected


def test_no_extraction_outside_asfieldop(uids: utils.IDGeneratorPool):
    plus_fieldop = im.as_fieldop(
        im.lambda_("x", "y")(im.plus(im.deref("x"), im.deref("y"))), im.call("cartesian_domain")()
    )
    identity_fieldop = im.as_fieldop(im.lambda_("x")(im.deref("x")), im.call("cartesian_domain")())

    field_type = ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.INT32))
    # as_fieldop(λ(x, y) → ·x + ·y, cartesian_domain())(
    #   as_fieldop(λ(x) → ·x, cartesian_domain())(a), as_fieldop(λ(x) → ·x, cartesian_domain())(b)
    # )
    testee = plus_fieldop(
        identity_fieldop(im.ref("a", field_type)), identity_fieldop(im.ref("b", field_type))
    )

    actual = CommonSubexpressionElimination.apply(testee, within_stencil=False, uids=uids)
    assert actual == testee


def test_field_extraction_outside_asfieldop(uids: utils.IDGeneratorPool):
    plus_fieldop = im.as_fieldop(
        im.lambda_("x", "y")(im.plus(im.deref("x"), im.deref("y"))), im.call("cartesian_domain")()
    )
    identity_fieldop = im.as_fieldop(im.lambda_("x")(im.deref("x")), im.call("cartesian_domain")())

    # as_fieldop(λ(x, y) → ·x + ·y, cartesian_domain())(
    #   as_fieldop(λ(x) → ·x, cartesian_domain())(a), as_fieldop(λ(x) → ·x, cartesian_domain())(a)
    # )
    field = im.ref("a", ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.INT32)))
    testee = plus_fieldop(identity_fieldop(field), identity_fieldop(field))

    # (λ(_cs_1) → as_fieldop(λ(x, y) → ·x + ·y, cartesian_domain())(_cs_1, _cs_1))(
    #   as_fieldop(λ(x) → ·x, cartesian_domain())(a)
    # )
    expected = im.let("_cs_0", identity_fieldop(field))(plus_fieldop("_cs_0", "_cs_0"))

    actual = CommonSubexpressionElimination.apply(testee, within_stencil=False, uids=uids)
    assert actual == expected
    # the extracted symbol and its references carry the type of the extracted expression
    assert actual.fun.params[0].type == field.type
    assert all(arg.type == field.type for arg in actual.fun.expr.args)


def test_scalar_extraction_inside_as_fieldop(uids: utils.IDGeneratorPool):
    common_expr = im.plus(1, 2)

    testee = im.as_fieldop(
        im.lambda_()(im.plus(common_expr, common_expr)), im.domain(common.GridType.CARTESIAN, {})
    )()
    expected = im.as_fieldop(
        im.lambda_()(im.let("_cs_0", common_expr)(im.plus("_cs_0", "_cs_0"))),
        im.domain(common.GridType.CARTESIAN, {}),
    )()

    actual = CommonSubexpressionElimination.apply(testee, within_stencil=False, uids=uids)
    assert actual == expected


def test_no_extraction_from_unapplied_lambda(uids: utils.IDGeneratorPool):
    testee = im.if_(
        "cond",
        im.let("f", im.lambda_()(im.deref("guarded_it")))(im.if_("cond2", im.call("f")(), 0)),
        im.deref("guarded_it"),
    )

    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == testee  # no extraction should happen


def test_extraction_from_let_form(uids: utils.IDGeneratorPool):
    common = im.plus(1, 2)
    testee = im.plus(im.let("a", 1)(im.plus("a", common)), im.let("b", 2)(im.plus("b", common)))
    expected = im.let("_cs_0", common)(
        im.plus(im.let("a", 1)(im.plus("a", "_cs_0")), im.let("b", 2)(im.plus("b", "_cs_0")))
    )
    # note: inner occurrences of "_cs_0" are intentionally left as the extracted name;
    # the outer let name was shifted to _cs_0 above and the extraction logic produces consistent names.

    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected


def test_sym_ref_collection_from_lambda(opaque_fun, uids: utils.IDGeneratorPool):
    # This is more a regression than a unit test. When `f` & `g` are collected, we don't want to
    # collect subexpression from their body (as the pass does not recognize them to be evaluated),
    # but still need to respect that `val` is used inside. Hence, when extracting `f` and `g,` the
    # extracted lambda needs to be placed after the definition of `val`.
    testee = im.let("val", 1)(
        im.let(("f", im.lambda_()("val")), ("g", im.lambda_()("val")))(
            im.call(opaque_fun)("f", "g")
        )
    )
    expected = im.let("val", 1)(
        im.let("_cs_0", im.lambda_()("val"))(im.call(opaque_fun)("_cs_0", "_cs_0"))
    )

    actual = CommonSubexpressionElimination.apply(testee, within_stencil=True, uids=uids)
    assert actual == expected  # no extraction should happen


def test_no_extraction_of_lift_stencil(offset_provider_type, uids: utils.IDGeneratorPool):
    I = offset_provider_type["I"]
    x = im.ref(
        "x",
        it_ts.IteratorType(
            position_dims=[I],
            defined_dims=[I],
            element_type=ts.ScalarType(kind=ts.ScalarKind.INT32),
        ),
    )
    stencil = im.lambda_("a")(im.plus(im.deref("a"), 1))
    testee = im.plus(
        im.deref(im.shift(im.cartesian_offset(I, I), 1)(im.lift(stencil)(x))),
        im.deref(im.shift(im.cartesian_offset(I, I), -1)(im.lift(stencil)(x))),
    )
    actual = CommonSubexpressionElimination.apply(
        testee, within_stencil=True, offset_provider_type=offset_provider_type, uids=uids
    )
    assert actual == testee
