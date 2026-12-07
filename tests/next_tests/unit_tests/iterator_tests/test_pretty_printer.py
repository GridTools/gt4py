# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import gt4py.next as gtx

from gt4py.next import common
from gt4py.next.iterator import builtins, ir, pretty_printer
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.pretty_printer import PrettyPrinter, pformat
from gt4py.next.type_system import type_specifications as ts


def test_hmerge():
    a = ["This is", "block ‘a’. "]
    b = ["This is", "block ‘b’. "]
    c = ["This is", "block ‘c’. "]
    expected = [
        "This is",
        "block ‘a’. This is",
        "           block ‘b’. This is",
        "                      block ‘c’. ",
    ]
    actual = PrettyPrinter()._hmerge(a, b, c)
    assert actual == expected


def test_vmerge():
    a = ["This is", "block ‘a’."]
    b = ["This is", "block ‘b’."]
    c = ["This is", "block ‘c’."]
    expected = ["This is", "block ‘a’.", "This is", "block ‘b’.", "This is", "block ‘c’."]
    actual = PrettyPrinter()._vmerge(a, b, c)
    assert actual == expected


def test_indent():
    a = ["This is", "block ‘a’."]
    expected = ["  This is", "  block ‘a’."]
    actual = PrettyPrinter()._indent(a)
    assert actual == expected


def test_cost():
    assert PrettyPrinter()._cost(["This is a single line."]) < PrettyPrinter()._cost(
        ["These are", "multiple", "short", "lines."]
    )
    assert PrettyPrinter()._cost(["This is a short line."]) < PrettyPrinter()._cost(
        [
            "This is a very long line; longer than the maximum allowed line length. "
            "So it should get a penalty for its length."
        ]
    )
    assert PrettyPrinter()._cost(
        ["Equal length!", "Equal length!", "Equal length!"]
    ) < PrettyPrinter()._cost(["Unequal length.", "Short…", "Looooooooooooooooooong…"])


def test_optimum():
    assert PrettyPrinter()._optimum(
        ["This is a single line."], ["These are", "multiple", "short", "lines."]
    ) == ["This is a single line."]


def test_prec_parens():
    a = ["This is", "block ‘a’."]
    assert PrettyPrinter()._prec_parens(a, 42, 42) == a
    assert PrettyPrinter()._prec_parens(a, 42, 0) == ["(This is", " block ‘a’.)"]


def test_hinterleave():
    blocks = [["a", "a"], ["b"], ["c"]]
    expected = [["a", "a,"], ["b,"], ["c"]]
    actual = list(PrettyPrinter()._hinterleave(blocks, ","))
    assert actual == expected


def test_hinterleave_indented():
    blocks = [["a", "a"], ["b"], ["c"]]
    expected = [["  a", "  a,"], ["  b,"], ["  c"]]
    actual = list(PrettyPrinter()._hinterleave(blocks, ",", indent=True))
    assert actual == expected


def test_lambda():
    testee = ir.Lambda(params=[ir.Sym(id="x")], expr=ir.SymRef(id="x"))
    expected = "λ(x) → x"
    actual = pformat(testee)
    assert actual == expected


def test_offset_literal():
    testee = ir.OffsetLiteral(value="I")
    expected = "Iₒ"
    actual = pformat(testee)
    assert actual == expected


def test_literal_type_annotation():
    assert pformat(im.literal("1.0", "float32")) == "1.0:f32"
    assert pformat(im.literal("1", "int64")) == "1:i64"
    assert pformat(im.literal("1", "int16")) == "1:i16"
    assert pformat(im.literal("2147483648", "int32")) == "2147483648:i32"


def test_literal_type_annotation_elided_when_implied():
    assert pformat(im.literal("1", "int32")) == "1"
    assert pformat(im.literal("1.0", "float64")) == "1.0"
    assert pformat(im.literal("True", "bool")) == "True"
    assert pformat(im.literal("2147483648", "int64")) == "2147483648"


def test_literal_value_that_is_no_lexeme_is_rejected():
    # A value with no literal spelling would be printed into text that does not parse back
    # (`hello:i32`, `0x10:i32`, `:i32`), so it is rejected instead.
    for value in ("hello", "0x10", ""):
        with pytest.raises(ValueError, match="Invalid literal value"):
            pformat(im.literal(value, "int32"))
        with pytest.raises(ValueError, match="Invalid literal value"):
            pretty_printer.implied_literal_type(value)


def test_implied_literal_type():
    def implied(value):
        return pretty_printer.implied_literal_type(value)

    assert implied("True") == ts.ScalarType(kind=ts.ScalarKind.BOOL)
    assert implied("1") == ts.ScalarType(kind=ts.ScalarKind.INT32)
    assert implied("2147483648") == ts.ScalarType(kind=ts.ScalarKind.INT64)
    assert implied("1.0") == ts.ScalarType(kind=ts.ScalarKind.FLOAT64)


def test_arithmetic():
    testee = ir.FunCall(
        fun=ir.SymRef(id="divides"),
        args=[
            ir.FunCall(
                fun=ir.SymRef(id="multiplies"),
                args=[
                    ir.FunCall(
                        fun=ir.SymRef(id="plus"),
                        args=[
                            im.literal("1", "int64"),
                            im.literal("2", "int64"),
                        ],
                    ),
                    im.literal("3", "int64"),
                ],
            ),
            im.literal("4", "int64"),
        ],
    )
    expected = "(1:i64 + 2:i64) × 3:i64 / 4:i64"
    actual = pformat(testee)
    assert actual == expected


def test_associativity():
    testee = ir.FunCall(
        fun=ir.SymRef(id="plus"),
        args=[
            ir.FunCall(
                fun=ir.SymRef(id="plus"),
                args=[im.literal("1", "int64"), im.literal("2", "int64")],
            ),
            ir.FunCall(
                fun=ir.SymRef(id="plus"),
                args=[im.literal("3", "int64"), im.literal("4", "int64")],
            ),
        ],
    )
    expected = "1:i64 + 2:i64 + (3:i64 + 4:i64)"
    actual = pformat(testee)
    assert actual == expected


def test_deref():
    testee = ir.FunCall(fun=ir.SymRef(id="deref"), args=[ir.SymRef(id="x")])
    expected = "·x"
    actual = pformat(testee)
    assert actual == expected


def test_lift():
    testee = ir.FunCall(fun=ir.SymRef(id="lift"), args=[ir.SymRef(id="x")])
    expected = "↑x"
    actual = pformat(testee)
    assert actual == expected


def test_as_fieldop():
    testee = ir.FunCall(fun=ir.SymRef(id="as_fieldop"), args=[ir.SymRef(id="x")])
    expected = "⇑x"
    actual = pformat(testee)
    assert actual == expected


def test_bool_arithmetic():
    testee = ir.FunCall(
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
    expected = "¬(¬a ∨ b ∧ (c ∨ d))"
    actual = pformat(testee)
    assert actual == expected


def test_shift():
    testee = ir.FunCall(
        fun=ir.SymRef(id="shift"), args=[ir.OffsetLiteral(value="I"), ir.OffsetLiteral(value=1)]
    )
    expected = "⟪Iₒ, 1ₒ⟫"
    actual = pformat(testee)
    assert actual == expected


def test_cartesian_offset():
    testee = ir.CartesianOffset(domain=ir.AxisLiteral(dim=IDim), codomain=ir.AxisLiteral(dim=JDim))
    expected = f"dim IDim = {IDim.tag}ₕᵃ;\ndim JDim = {JDim.tag}ₕᵃ;\nIDimₕ→JDimₕ"
    actual = pformat(testee)
    assert actual == expected


def test_tuple_get():
    testee = ir.FunCall(
        fun=ir.SymRef(id="tuple_get"),
        args=[im.literal("42", builtins.INTEGER_INDEX_BUILTIN), ir.SymRef(id="x")],
    )
    expected = "x[42]"
    actual = pformat(testee)
    assert actual == expected


def test_make_tuple():
    testee = ir.FunCall(fun=ir.SymRef(id="make_tuple"), args=[ir.SymRef(id="x"), ir.SymRef(id="y")])
    expected = "{x, y}"
    actual = pformat(testee)
    assert actual == expected


class IDim(gtx.CartesianAxisIndex): ...


class JDim(gtx.CartesianAxisIndex): ...


class KDim(gtx.CartesianAxisIndex, kind=gtx.DimensionKind.VERTICAL): ...


class Vertex(gtx.DimensionIndex): ...


class LocalDim(gtx.DimensionIndex, kind=gtx.DimensionKind.LOCAL): ...


@pytest.mark.parametrize(
    "dim, suffix", [(IDim, "ₕᵃ"), (KDim, "ᵥᵃ"), (Vertex, "ₕ"), (LocalDim, "ₗ")]
)
def test_axis_literal(dim, suffix):
    # the body names the dimension and its kind; the header spells the tag and all suffixes
    expected = f"dim {dim.__qualname__} = {dim.tag}{suffix};\n{dim.__qualname__}{suffix[0]}"
    assert pformat(ir.AxisLiteral(dim=dim)) == expected


def test_axis_literal_without_header_is_printed_in_full():
    # a printer not run through `apply` assigns no short names
    assert PrettyPrinter().visit(ir.AxisLiteral(dim=IDim), prec=0) == [f"{IDim.tag}ₕᵃ"]


def test_axis_literal_of_unimportable_definition():
    # printing never imports: the literal carries its definition
    definition = common.DimensionDefinition(
        module="not.loaded",
        qualname="KDim",
        kind=common.DimensionKind.VERTICAL,
        is_cartesian_axis=True,
    )
    assert pformat(ir.AxisLiteral(dim=definition)) == "dim KDim = not.loaded:KDimᵥᵃ;\nKDimᵥ"


def test_named_range_horizontal():
    testee = ir.FunCall(
        fun=ir.SymRef(id="named_range"),
        args=[ir.AxisLiteral(dim=IDim), ir.SymRef(id="x"), ir.SymRef(id="y")],
    )
    expected = f"dim IDim = {IDim.tag}ₕᵃ;\nIDimₕ: [x, y["
    actual = pformat(testee)
    assert actual == expected


def test_dimension_header_is_printed_once_at_the_root():
    testee = im.make_tuple(
        im.domain(common.GridType.CARTESIAN, {IDim: (0, 10), common.Staggered[KDim]: (0, 5)}),
        ir.AxisLiteral(dim=IDim),
    )
    expected = (
        f"dim IDim = {IDim.tag}ₕᵃ;\n"
        f"dim Staggered[KDim] = {common.Staggered[KDim].tag}ᵥᵃ;\n"
        "{c⟨ IDimₕ: [0, 10[, Staggered[KDim]ᵥ: [0, 5[ ⟩, IDimₕ}"
    )
    assert pformat(testee) == expected


def _definition(
    module: str,
    qualname: str,
    kind: common.DimensionKind = common.DimensionKind.HORIZONTAL,
    is_cartesian_axis: bool = False,
) -> common.DimensionDefinition:
    return common.DimensionDefinition(module, qualname, kind, is_cartesian_axis)


def test_short_names_are_qualnames_if_unique():
    names = pretty_printer.short_dimension_names(
        [_definition("a.b", "Vertex"), _definition("a.b", "Edge")]
    )
    assert names == {_definition("a.b", "Vertex"): "Vertex", _definition("a.b", "Edge"): "Edge"}


def test_colliding_short_names_get_the_shortest_distinguishing_module_suffix():
    dims = [
        _definition("pkg.x.dims", "Vertex"),
        _definition("pkg.y.dims", "Vertex"),
        _definition("dims", "Vertex"),
    ]
    names = pretty_printer.short_dimension_names(dims)
    assert names == {
        _definition("dims", "Vertex"): "dims.Vertex",
        _definition("pkg.x.dims", "Vertex"): "x.dims.Vertex",
        _definition("pkg.y.dims", "Vertex"): "y.dims.Vertex",
    }
    # deterministic: independent of the order the dimensions are met in
    assert pretty_printer.short_dimension_names(reversed(dims)) == names


def test_colliding_staggered_short_names_are_told_apart_by_their_base():
    vertical = common.DimensionKind.VERTICAL
    k1, k2 = (
        _definition(module, "K", vertical, is_cartesian_axis=True)
        for module in ("pkg.one", "pkg.two")
    )
    k1_half, k2_half = (
        common.DimensionDefinition.from_tag(
            f"gt4py.next.common.dimensions:Staggered[{k.tag}]", vertical, is_cartesian_axis=True
        )
        for k in (k1, k2)
    )
    testee = im.make_tuple(*(ir.AxisLiteral(dim=dim) for dim in (k1, k2, k1_half, k2_half)))
    assert pformat(testee).splitlines()[-1] == (
        "{one.Kᵥ, two.Kᵥ, Staggered[one.K]ᵥ, Staggered[two.K]ᵥ}"
    )


def test_colliding_short_names_in_the_header():
    testee = im.make_tuple(
        ir.AxisLiteral(dim=_definition("pkg.dims", "I")),
        ir.AxisLiteral(dim=_definition("other.dims", "I")),
    )
    assert pformat(testee) == (
        "dim other.dims.I = other.dims:Iₕ;\ndim pkg.dims.I = pkg.dims:Iₕ;\n"
        "{pkg.dims.Iₕ, other.dims.Iₕ}"
    )


def test_dimensions_sharing_their_tag_are_printed_in_full():
    # equal tags, different kinds: no short name tells them apart
    horizontal = _definition("pkg", "X")
    vertical = _definition("pkg", "X", common.DimensionKind.VERTICAL)
    testee = im.make_tuple(ir.AxisLiteral(dim=horizontal), ir.AxisLiteral(dim=vertical))
    assert pformat(testee) == "{pkg:Xₕ, pkg:Xᵥ}"


def test_str_displays_short_names_without_header():
    testee = im.domain(common.GridType.CARTESIAN, {IDim: (0, 10)})
    assert str(testee) == "c⟨ IDimₕ: [0, 10[ ⟩"
    assert pformat(testee, dimension_header=False) == str(testee)
    assert pformat(testee) == f"dim IDim = {IDim.tag}ₕᵃ;\n{testee}"


def test_str_displays_disambiguated_short_names():
    testee = im.make_tuple(
        ir.AxisLiteral(dim=_definition("pkg.dims", "I")),
        ir.AxisLiteral(dim=_definition("other.dims", "I")),
    )
    assert str(testee) == "{pkg.dims.Iₕ, other.dims.Iₕ}"


def test_cartesian_domain():
    testee = ir.FunCall(
        fun=ir.SymRef(id="cartesian_domain"), args=[ir.SymRef(id="x"), ir.SymRef(id="y")]
    )
    expected = "c⟨ x, y ⟩"
    actual = pformat(testee)
    assert actual == expected


def test_unstructured_domain():
    testee = ir.FunCall(
        fun=ir.SymRef(id="unstructured_domain"), args=[ir.SymRef(id="x"), ir.SymRef(id="y")]
    )
    expected = "u⟨ x, y ⟩"
    actual = pformat(testee)
    assert actual == expected


def test_if_short():
    testee = ir.FunCall(
        fun=ir.SymRef(id="if_"), args=[ir.SymRef(id="x"), ir.SymRef(id="y"), ir.SymRef(id="z")]
    )
    expected = "if x then y else z"
    actual = pformat(testee)
    assert actual == expected


def test_if_long():
    testee = ir.FunCall(
        fun=ir.SymRef(id="if_"),
        args=[
            ir.SymRef(
                id="very_loooooooooooooooooooong_condition_to_force_a_line_break_and_test_alignment_of_branches"
            ),
            ir.SymRef(id="y"),
            ir.SymRef(id="z"),
        ],
    )
    expected = "if   very_loooooooooooooooooooong_condition_to_force_a_line_break_and_test_alignment_of_branches\nthen y\nelse z"
    actual = pformat(testee)
    assert actual == expected


def test_fun_call():
    testee = ir.FunCall(fun=ir.SymRef(id="f"), args=[ir.SymRef(id="x")])
    expected = "f(x)"
    actual = pformat(testee)
    assert actual == expected


def test_lambda_call():
    testee = ir.FunCall(
        fun=ir.Lambda(params=[ir.Sym(id="x")], expr=ir.SymRef(id="x")), args=[ir.SymRef(id="x")]
    )
    expected = "(λ(x) → x)(x)"
    actual = pformat(testee)
    assert actual == expected


def test_function_definition():
    testee = ir.FunctionDefinition(id="f", params=[ir.Sym(id="x")], expr=ir.SymRef(id="x"))
    expected = "f = λ(x) → x;"
    actual = pformat(testee)
    assert actual == expected


def test_temporary():
    testee = ir.Temporary(
        id="t", domain=ir.SymRef(id="domain"), dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
    )
    expected = "t = temporary(domain=domain, dtype=f64);"
    actual = pformat(testee)
    assert actual == expected


def test_scalar_type_names_cover_the_type_builtins():
    assert set(pretty_printer.SCALAR_TYPE_NAMES) == {
        getattr(ts.ScalarKind, name.upper()) for name in builtins.TYPE_BUILTINS
    }
    assert ts.ScalarKind.STRING not in pretty_printer.SCALAR_TYPE_NAMES


def test_format_type():
    def scalar(kind, shape=None):
        return pretty_printer.format_type(ts.ScalarType(kind=kind, shape=shape))

    assert scalar(ts.ScalarKind.BOOL) == "i1"
    assert scalar(ts.ScalarKind.INT16) == "i16"
    assert scalar(ts.ScalarKind.UINT8) == "u8"
    assert scalar(ts.ScalarKind.FLOAT32) == "f32"
    assert scalar(ts.ScalarKind.FLOAT64, [3, 4]) == "f64[3, 4]"
    assert (
        pretty_printer.format_type(
            ts.TupleType(
                types=[
                    ts.ScalarType(kind=ts.ScalarKind.BOOL),
                    ts.ScalarType(kind=ts.ScalarKind.INT16),
                ]
            )
        )
        == "{i1, i16}"
    )
    with pytest.raises(NotImplementedError):
        scalar(ts.ScalarKind.STRING)


def test_temporary_compound_dtype():
    def temp(dtype):
        return pformat(ir.Temporary(id="t", domain=ir.SymRef(id="domain"), dtype=dtype))

    assert (
        temp(ts.TupleType(types=[ts.ScalarType(kind=ts.ScalarKind.FLOAT32)]))
        == "t = temporary(domain=domain, dtype={f32});"
    )
    assert (
        temp(ts.ScalarType(kind=ts.ScalarKind.FLOAT64, shape=[3]))
        == "t = temporary(domain=domain, dtype=f64[3]);"
    )


def test_set_at():
    testee = ir.SetAt(
        expr=ir.SymRef(id="x"),
        domain=ir.FunCall(fun=ir.SymRef(id="cartesian_domain"), args=[]),
        target=ir.SymRef(id="y"),
    )
    expected = "y @ cartesian_domain() ← x;"
    actual = pformat(testee)
    assert actual == expected


def test_program():
    testee = ir.Program(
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
    actual = pformat(testee)
    expected = "f(d, x, y) {\n  g = λ(x) → x;\n  tmp = temporary(domain=cartesian_domain(), dtype=f64);\n  y @ cartesian_domain() ← x;\n}"
    assert actual == expected
