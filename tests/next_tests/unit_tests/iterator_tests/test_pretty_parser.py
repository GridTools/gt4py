# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
from lark import exceptions as lark_exceptions

import gt4py.next as gtx
from gt4py.next import common
from gt4py.next.iterator import builtins, ir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.pretty_parser import pparse
from gt4py.next.type_system import type_specifications as ts


class I(gtx.CartesianAxisIndex): ...


class J(gtx.CartesianAxisIndex): ...


class IDim(gtx.CartesianAxisIndex): ...


class KDim(gtx.CartesianAxisIndex, kind=gtx.DimensionKind.VERTICAL): ...


def test_symref():
    testee = "x"
    expected = ir.SymRef(id="x")
    actual = pparse(testee)
    assert actual == expected


def test_lambda():
    testee = "λ(x) → x"
    expected = ir.Lambda(params=[ir.Sym(id="x")], expr=ir.SymRef(id="x"))
    actual = pparse(testee)
    assert actual == expected


def test_arithmetic():
    testee = "(1 + 2) × 3 / 4"
    expected = ir.FunCall(
        fun=ir.SymRef(id="divides"),
        args=[
            ir.FunCall(
                fun=ir.SymRef(id="multiplies"),
                args=[
                    ir.FunCall(
                        fun=ir.SymRef(id="plus"),
                        args=[
                            im.literal("1", "int32"),
                            im.literal("2", "int32"),
                        ],
                    ),
                    im.literal("3", "int32"),
                ],
            ),
            im.literal("4", "int32"),
        ],
    )
    actual = pparse(testee)
    assert actual == expected


def test_comparison():
    def cmp(builtin):
        return ir.FunCall(fun=ir.SymRef(id=builtin), args=[ir.SymRef(id="a"), ir.SymRef(id="b")])

    assert pparse("a < b") == cmp("less")
    assert pparse("a > b") == cmp("greater")
    assert pparse("a <= b") == cmp("less_equal")
    assert pparse("a >= b") == cmp("greater_equal")


def test_typed_literal():
    assert pparse("1.0:f32") == im.literal("1.0", "float32")
    assert pparse("1:i64") == im.literal("1", "int64")
    assert pparse("True:i1") == im.literal("True", "bool")


def test_typed_literal_binds_tighter_than_arithmetic():
    assert pparse("1.0:f32 + 2.0") == ir.FunCall(
        fun=ir.SymRef(id="plus"),
        args=[im.literal("1.0", "float32"), im.literal("2.0", "float64")],
    )


def test_typed_literal_scalar_kind_names_are_not_accepted():
    with pytest.raises(ValueError, match="float32"):
        pparse("1.0:float32")


def test_only_a_literal_can_be_annotated():
    with pytest.raises(ValueError, match="'x'"):
        pparse("x:i32")


def test_typed_literal_does_not_shadow_named_range():
    assert pparse(f"c⟨ {IDim.tag}ₕᵃ: [0:i64, 4:i64[ ⟩") == ir.FunCall(
        fun=ir.SymRef(id="cartesian_domain"),
        args=[
            ir.FunCall(
                fun=ir.SymRef(id="named_range"),
                args=[
                    ir.AxisLiteral(dim=IDim),
                    im.literal("0", "int64"),
                    im.literal("4", "int64"),
                ],
            )
        ],
    )


def test_type_name_lexing_prefers_the_longest_match():
    # `i1` is a proper prefix of `i16`; `TYPE_LITERAL` is a single greedy `CNAME`,
    # so the shorter name must never win.
    assert pparse("1:i1") == im.literal("1", "bool")
    assert pparse("1:i16") == im.literal("1", "int16")
    # `[2]` is a tuple index, not a shape
    assert pparse("1:i16[2]") == ir.FunCall(
        fun=ir.SymRef(id="tuple_get"),
        args=[im.literal("2", "int32"), im.literal("1", "int16")],
    )
    assert pparse("t = temporary(domain=domain, dtype={i1, i16});") == ir.Temporary(
        id="t",
        domain=ir.SymRef(id="domain"),
        dtype=ts.TupleType(
            types=[
                ts.ScalarType(kind=ts.ScalarKind.BOOL),
                ts.ScalarType(kind=ts.ScalarKind.INT16),
            ]
        ),
    )


def test_deref():
    testee = "·x"
    expected = ir.FunCall(fun=ir.SymRef(id="deref"), args=[ir.SymRef(id="x")])
    actual = pparse(testee)
    assert actual == expected


def test_lift():
    testee = "↑x"
    expected = ir.FunCall(fun=ir.SymRef(id="lift"), args=[ir.SymRef(id="x")])
    actual = pparse(testee)
    assert actual == expected


def test_as_fieldop():
    testee = "⇑x"
    expected = ir.FunCall(fun=ir.SymRef(id="as_fieldop"), args=[ir.SymRef(id="x")])
    actual = pparse(testee)
    assert actual == expected


def test_bool_arithmetic():
    testee = "¬(¬a ∨ b ∧ (c ∨ d))"
    expected = ir.FunCall(
        fun=ir.SymRef(id="not_"),
        args=[
            ir.FunCall(
                fun=ir.SymRef(id="or_"),
                args=[
                    ir.FunCall(fun=ir.SymRef(id="not_"), args=[ir.SymRef(id="a")]),
                    ir.FunCall(
                        fun=ir.SymRef(id="and_"),
                        args=[
                            ir.SymRef(id="b"),
                            ir.FunCall(
                                fun=ir.SymRef(id="or_"), args=[ir.SymRef(id="c"), ir.SymRef(id="d")]
                            ),
                        ],
                    ),
                ],
            )
        ],
    )
    actual = pparse(testee)
    assert actual == expected


def test_shift():
    testee = "⟪Iₒ, 1ₒ⟫"
    expected = ir.FunCall(
        fun=ir.SymRef(id="shift"), args=[ir.OffsetLiteral(value="I"), ir.OffsetLiteral(value=1)]
    )
    actual = pparse(testee)
    assert actual == expected


def test_infinity_literal():
    assert pparse("∞") == ir.InfinityLiteral.POSITIVE
    assert pparse("-∞") == ir.InfinityLiteral.NEGATIVE


def test_named_range_unbounded():
    testee = f"{KDim.tag}ᵥᵃ: [-∞, ∞["
    expected = ir.FunCall(
        fun=ir.SymRef(id="named_range"),
        args=[
            ir.AxisLiteral(dim=KDim),
            ir.InfinityLiteral.NEGATIVE,
            ir.InfinityLiteral.POSITIVE,
        ],
    )
    actual = pparse(testee)
    assert actual == expected


@pytest.mark.parametrize(
    "testee, rhs",
    [
        ("a - ∞", ir.InfinityLiteral.POSITIVE),
        ("a -∞", ir.InfinityLiteral.POSITIVE),
        ("a-∞", ir.InfinityLiteral.POSITIVE),
        ("a - -∞", ir.InfinityLiteral.NEGATIVE),
    ],
)
def test_subtraction_of_infinity_is_not_a_negative_literal(testee, rhs):
    expected = ir.FunCall(fun=ir.SymRef(id="minus"), args=[ir.SymRef(id="a"), rhs])
    actual = pparse(testee)
    assert actual == expected


def test_cartesian_offset():
    testee = f"{I.tag}ₕᵃ→{J.tag}ₕᵃ"
    expected = ir.CartesianOffset(domain=ir.AxisLiteral(dim=I), codomain=ir.AxisLiteral(dim=J))
    actual = pparse(testee)
    assert actual == expected


def test_tuple_get():
    testee = "x[42]"
    expected = ir.FunCall(
        fun=ir.SymRef(id="tuple_get"),
        args=[im.literal("42", builtins.INTEGER_INDEX_BUILTIN), ir.SymRef(id="x")],
    )
    actual = pparse(testee)
    assert actual == expected


def test_make_tuple():
    testee = "{x, y}"
    expected = ir.FunCall(
        fun=ir.SymRef(id="make_tuple"), args=[ir.SymRef(id="x"), ir.SymRef(id="y")]
    )
    actual = pparse(testee)
    assert actual == expected


def test_named_range_horizontal():
    testee = f"{IDim.tag}ₕᵃ: [x, y["
    expected = ir.FunCall(
        fun=ir.SymRef(id="named_range"),
        args=[ir.AxisLiteral(dim=IDim), ir.SymRef(id="x"), ir.SymRef(id="y")],
    )
    actual = pparse(testee)
    assert actual == expected


def test_axis_literal_spec_from_suffixes_without_import():
    # the tag and the suffixes rebuild the definition, and nothing is
    # imported (the module does not exist)
    testee = "not.imported:Outer.Localₗ: [x, y["
    expected = ir.FunCall(
        fun=ir.SymRef(id="named_range"),
        args=[
            ir.AxisLiteral(
                dim=common.DimensionDefinition(
                    module="not.imported",
                    qualname="Outer.Local",
                    kind=common.DimensionKind.LOCAL,
                )
            ),
            ir.SymRef(id="x"),
            ir.SymRef(id="y"),
        ],
    )
    actual = pparse(testee)
    assert actual == expected


@pytest.mark.parametrize(
    "testee, expected",
    [
        (
            "maillage.géo:Δxₕ",
            ir.AxisLiteral(
                dim=common.DimensionDefinition(
                    "maillage.géo", "Δx", common.DimensionKind.HORIZONTAL
                )
            ),
        ),
        (
            "maillage.géo:_Ñ1ₗ",
            ir.AxisLiteral(
                dim=common.DimensionDefinition("maillage.géo", "_Ñ1", common.DimensionKind.LOCAL)
            ),
        ),
        ("Ωzₒ", ir.OffsetLiteral(value="Ωz")),
    ],
)
def test_non_ascii_names(testee, expected):
    actual = pparse(testee)
    assert actual == expected


def test_staggered_axis_literal():
    testee = f"{common.Staggered[KDim].tag}ᵥᵃ"
    assert pparse(testee) == ir.AxisLiteral(dim=common.Staggered[KDim])


def test_short_dimension_names_from_the_header():
    testee = f"""
        dim IDim = {IDim.tag}ₕᵃ;
        dim Staggered[KDim] = {common.Staggered[KDim].tag}ᵥᵃ;
        c⟨ IDimₕ: [0, 1[, Staggered[KDim]ᵥ: [0, 2[ ⟩
    """
    assert pparse(testee) == im.domain(
        common.GridType.CARTESIAN, {IDim: (0, 1), common.Staggered[KDim]: (0, 2)}
    )


def test_short_dimension_name_in_a_program():
    testee = f"""
        dim IDim = {IDim.tag}ₕᵃ;
        f(x, y) {{
          y @ c⟨ IDimₕ: [0, 1[ ⟩ ← x;
        }}
    """
    program = pparse(testee)
    assert isinstance(program, ir.Program)
    assert program.body[0].domain == im.domain(common.GridType.CARTESIAN, {IDim: (0, 1)})


def test_header_entries_do_not_have_to_be_used():
    assert pparse(f"dim IDim = {IDim.tag}ₕᵃ; x") == im.ref("x")


def test_cartesian_domain():
    testee = "c⟨ x, y ⟩"
    expected = ir.FunCall(
        fun=ir.SymRef(id="cartesian_domain"), args=[ir.SymRef(id="x"), ir.SymRef(id="y")]
    )
    actual = pparse(testee)
    assert actual == expected


def test_unstructured_domain():
    testee = "u⟨ x, y ⟩"
    expected = ir.FunCall(
        fun=ir.SymRef(id="unstructured_domain"), args=[ir.SymRef(id="x"), ir.SymRef(id="y")]
    )
    actual = pparse(testee)
    assert actual == expected


def test_if():
    testee = "if x then y else z"
    expected = ir.FunCall(
        fun=ir.SymRef(id="if_"), args=[ir.SymRef(id="x"), ir.SymRef(id="y"), ir.SymRef(id="z")]
    )
    actual = pparse(testee)
    assert actual == expected


def test_fun_call():
    testee = "f(x)"
    expected = ir.FunCall(fun=ir.SymRef(id="f"), args=[ir.SymRef(id="x")])
    actual = pparse(testee)
    assert actual == expected


def test_lambda_call():
    testee = "(λ(x) → x)(x)"
    expected = ir.FunCall(
        fun=ir.Lambda(params=[ir.Sym(id="x")], expr=ir.SymRef(id="x")), args=[ir.SymRef(id="x")]
    )
    actual = pparse(testee)
    assert actual == expected


def test_function_definition():
    testee = "f = λ(x) → x;"
    expected = ir.FunctionDefinition(id="f", params=[ir.Sym(id="x")], expr=ir.SymRef(id="x"))
    actual = pparse(testee)
    assert actual == expected


def test_temporary():
    testee = "t = temporary(domain=domain, dtype=f64);"
    float64_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    expected = ir.Temporary(id="t", domain=ir.SymRef(id="domain"), dtype=float64_type)
    actual = pparse(testee)
    assert actual == expected


def test_temporary_compound_dtype():
    assert pparse("t = temporary(domain=domain, dtype={i1, i16});") == ir.Temporary(
        id="t",
        domain=ir.SymRef(id="domain"),
        dtype=ts.TupleType(
            types=[
                ts.ScalarType(kind=ts.ScalarKind.BOOL),
                ts.ScalarType(kind=ts.ScalarKind.INT16),
            ]
        ),
    )
    assert pparse("t = temporary(domain=domain, dtype=f64[3]);") == ir.Temporary(
        id="t",
        domain=ir.SymRef(id="domain"),
        dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64, shape=[3]),
    )


def test_scalar_kind_names_are_not_accepted():
    with pytest.raises(ValueError, match="float64"):
        pparse("t = temporary(domain=domain, dtype=float64);")


def test_set_at():
    testee = "y @ cartesian_domain() ← x;"
    expected = ir.SetAt(
        expr=ir.SymRef(id="x"),
        domain=ir.FunCall(fun=ir.SymRef(id="cartesian_domain"), args=[]),
        target=ir.SymRef(id="y"),
    )
    actual = pparse(testee)
    assert actual == expected


def test_if_stmt():
    testee = """if (cond) { 
      y @ cartesian_domain() ← x;
      if (cond) {
        y @ cartesian_domain() ← x;
      } else {
      }
    } else {
      y @ cartesian_domain() ← x;
    }"""
    stmt = ir.SetAt(
        expr=im.ref("x"),
        domain=im.domain("cartesian_domain", {}),
        target=im.ref("y"),
    )
    expected = ir.IfStmt(
        cond=im.ref("cond"),
        true_branch=[
            stmt,
            ir.IfStmt(
                cond=im.ref("cond"),
                true_branch=[stmt],
                false_branch=[],
            ),
        ],
        false_branch=[stmt],
    )
    actual = pparse(testee)
    assert actual == expected


def test_program():
    testee = "f(d, x, y) {\n  g = λ(x) → x;\n  tmp = temporary(domain=cartesian_domain(), dtype=f64);\n  y @ cartesian_domain() ← x;\n}"
    expected = ir.Program(
        id="f",
        function_definitions=[
            ir.FunctionDefinition(id="g", params=[ir.Sym(id="x")], expr=ir.SymRef(id="x"))
        ],
        params=[ir.Sym(id="d"), ir.Sym(id="x"), ir.Sym(id="y")],
        declarations=[
            ir.Temporary(
                id="tmp",
                domain=ir.FunCall(fun=ir.SymRef(id="cartesian_domain"), args=[]),
                dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
            ),
        ],
        body=[
            ir.SetAt(
                expr=ir.SymRef(id="x"),
                domain=ir.FunCall(fun=ir.SymRef(id="cartesian_domain"), args=[]),
                target=ir.SymRef(id="y"),
            )
        ],
    )
    actual = pparse(testee)
    assert actual == expected


def test_transformer_error_is_not_wrapped():
    with pytest.raises(ValueError, match="nonesuch"):
        pparse("t = temporary(domain=cartesian_domain(), dtype=nonesuch);")


@pytest.mark.parametrize("testee", ["IDimₕ", "pkg.mod.IDimₕ"])
def test_short_dimension_name_without_header_is_rejected(testee):
    # a short name means nothing without its declaration: nothing is imported to guess it
    with pytest.raises(ValueError, match="is not declared"):
        pparse(testee)


@pytest.mark.parametrize(
    "testee",
    [
        pytest.param(f"dim IDim = {IDim.tag}ₕᵃ; IDimᵥ", id="kind"),
        pytest.param(f"dim Cell = pkg:Cellₕ; Cellₕᵃ", id="cartesian_axis"),
    ],
)
def test_short_dimension_name_contradicting_its_declaration_is_rejected(testee):
    with pytest.raises(ValueError, match="does not match the declaration"):
        pparse(testee)


@pytest.mark.parametrize(
    "testee, message",
    [
        (f"dim IDim = {IDim.tag}ₕᵃ; dim IDim = {IDim.tag}ₕᵃ; x", "declared twice"),
        ("dim IDim = Iₕ; x", "must spell the full tag"),
        (f"dim pkg:IDim = {IDim.tag}ₕᵃ; x", "has a module part"),
    ],
)
def test_malformed_dimension_header_is_rejected(testee, message):
    with pytest.raises(ValueError, match=message):
        pparse(testee)


@pytest.mark.parametrize("testee", ["pkg:Other[pkg:K]ᵥᵃ", "pkg:A:Bₕ"])
def test_malformed_dimension_tag_is_rejected(testee):
    with pytest.raises((ValueError, lark_exceptions.LarkError)):
        pparse(testee)
