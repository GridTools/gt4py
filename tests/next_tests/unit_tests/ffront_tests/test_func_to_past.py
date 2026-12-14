# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import re
from typing import NamedTuple

import pytest

import gt4py.eve as eve
import gt4py.next as gtx
from gt4py.eve.pattern_matching import ObjectPattern as P
from gt4py.next import errors, float64
from gt4py.next.ffront import program_ast as past
from gt4py.next.ffront.func_to_past import ProgramParser
from gt4py.next.type_system import type_specifications as ts

from next_tests.fixtures.past_common import (
    IDim,
    copy_program_def,
    copy_restrict_program_def,
    double_copy_program_def,
    identity_def,
    make_tuple_op,
)


def test_tuple_constructed_in_out(make_tuple_op):
    def tuple_program(
        inp: gtx.Field[[IDim], float64],
        out1: gtx.Field[[IDim], float64],
        out2: gtx.Field[[IDim], float64],
    ):
        make_tuple_op(inp, out=(out1, out2))

    _ = ProgramParser.apply_to_function(tuple_program)


def test_copy_parsing(copy_program_def):
    past_node = ProgramParser.apply_to_function(copy_program_def)

    field_type = ts.FieldType(
        dims=[IDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64, shape=None)
    )
    pattern_node = P(
        past.Program,
        id=eve.SymbolName("copy_program"),
        params=[
            P(past.Symbol, id=eve.SymbolName("in_field"), type=field_type),
            P(past.Symbol, id=eve.SymbolName("out"), type=field_type),
        ],
        body=[
            P(
                past.Call,
                func=P(past.Name, id=past.SymbolRef("identity")),
                args=[P(past.Name, id=past.SymbolRef("in_field"))],
                kwargs={"out": P(past.Name, id=past.SymbolRef("out"))},
            )
        ],
        location=P(past.SourceLocation),
    )
    assert pattern_node.match(past_node, raise_exception=True)


def test_double_copy_parsing(double_copy_program_def):
    past_node = ProgramParser.apply_to_function(double_copy_program_def)

    field_type = ts.FieldType(
        dims=[IDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64, shape=None)
    )
    pattern_node = P(
        past.Program,
        id=eve.SymbolName("double_copy_program"),
        params=[
            P(past.Symbol, id=eve.SymbolName("in_field"), type=field_type),
            P(past.Symbol, id=eve.SymbolName("intermediate_field"), type=field_type),
            P(past.Symbol, id=eve.SymbolName("out"), type=field_type),
        ],
        body=[
            P(
                past.Call,
                func=P(past.Name, id=past.SymbolRef("identity")),
                args=[P(past.Name, id=past.SymbolRef("in_field"))],
                kwargs={"out": P(past.Name, id=past.SymbolRef("intermediate_field"))},
            ),
            P(
                past.Call,
                func=P(past.Name, id=past.SymbolRef("identity")),
                args=[P(past.Name, id=past.SymbolRef("intermediate_field"))],
                kwargs={"out": P(past.Name, id=past.SymbolRef("out"))},
            ),
        ],
    )
    assert pattern_node.match(past_node, raise_exception=True)


def test_undefined_field_program(identity_def):
    identity = gtx.field_operator(identity_def)

    def undefined_field_program(in_field: gtx.Field[[IDim], "float64"]):
        identity(in_field, out=out_field)  # noqa: F821 [undefined-name]

    with pytest.raises(errors.DSLError, match=(r"Undeclared or untyped symbol 'out_field'.")):
        ProgramParser.apply_to_function(undefined_field_program)


def test_program_name_shadows_builtin(identity_def):
    identity = gtx.field_operator(identity_def)

    def minimum(in_field: gtx.Field[[IDim], "float64"], out: gtx.Field[[IDim], "float64"]):
        identity(in_field, out=out)

    with pytest.raises(errors.DSLError, match="reserved GT4Py builtin"):
        ProgramParser.apply_to_function(minimum)


def test_copy_restrict_parsing(copy_restrict_program_def):
    past_node = ProgramParser.apply_to_function(copy_restrict_program_def)

    field_type = ts.FieldType(
        dims=[IDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64, shape=None)
    )
    slice_pattern_node = P(
        past.Slice, lower=P(past.Constant, value=1), upper=P(past.Constant, value=2)
    )
    pattern_node = P(
        past.Program,
        id=eve.SymbolName("copy_restrict_program"),
        params=[
            P(past.Symbol, id=eve.SymbolName("in_field"), type=field_type),
            P(past.Symbol, id=eve.SymbolName("out"), type=field_type),
        ],
        body=[
            P(
                past.Call,
                func=P(past.Name, id=past.SymbolRef("identity")),
                args=[P(past.Name, id=past.SymbolRef("in_field"))],
                kwargs={
                    "out": P(
                        past.Subscript,
                        value=P(past.Name, id=past.SymbolRef("out")),
                        slice_=slice_pattern_node,
                    )
                },
            )
        ],
    )

    pattern_node.match(past_node, raise_exception=True)


@pytest.fixture
def var_len_tuple_scale_op():
    @gtx.field_operator
    def scale(
        tracers: tuple[gtx.Field[[IDim], float64], ...], factor: float64
    ) -> tuple[gtx.Field[[IDim], float64], ...]:
        return tuple(tracer * factor for tracer in tracers)

    return scale


def test_var_len_tuple_subscript_out_exception(var_len_tuple_scale_op):
    scale = var_len_tuple_scale_op

    def var_len_tuple_slice_program(
        tracers: tuple[gtx.Field[[IDim], float64], ...],
        factor: float64,
        out: tuple[gtx.Field[[IDim], float64], ...],
    ):
        scale(tracers, factor, out=out[0:2])

    with pytest.raises(errors.DSLError, match="Subscripting a variable-length tuple"):
        ProgramParser.apply_to_function(var_len_tuple_slice_program)


def test_var_len_tuple_subscript_arg_exception(var_len_tuple_scale_op):
    scale = var_len_tuple_scale_op

    def var_len_tuple_slice_program(
        tracers: tuple[gtx.Field[[IDim], float64], ...],
        factor: float64,
        out: tuple[gtx.Field[[IDim], float64], ...],
    ):
        scale(tracers[0:2], factor, out=out)

    with pytest.raises(errors.DSLError, match="Subscripting a variable-length tuple"):
        ProgramParser.apply_to_function(var_len_tuple_slice_program)


def test_tuple_subscript_out_exception():
    @gtx.field_operator
    def pair(
        a: gtx.Field[[IDim], float64],
    ) -> tuple[gtx.Field[[IDim], float64], gtx.Field[[IDim], float64]]:
        return a, a

    def tuple_slice_program(
        a: gtx.Field[[IDim], float64],
        out: tuple[gtx.Field[[IDim], float64], gtx.Field[[IDim], float64]],
    ):
        pair(a, out=out[0:2])

    with pytest.raises(errors.DSLError, match="Tuples need to be indexed with literal integers"):
        ProgramParser.apply_to_function(tuple_slice_program)


def test_var_len_tuple_per_element_domain_exception(var_len_tuple_scale_op):
    scale = var_len_tuple_scale_op

    def var_len_tuple_domain_program(
        tracers: tuple[gtx.Field[[IDim], float64], ...],
        factor: float64,
        out: tuple[gtx.Field[[IDim], float64], ...],
    ):
        scale(tracers, factor, out=out, domain=({IDim: (0, 2)}, {IDim: (0, 2)}))

    with pytest.raises(errors.DSLError) as exc_info:
        ProgramParser.apply_to_function(var_len_tuple_domain_program)

    assert exc_info.match("Invalid call to 'scale'")
    assert (
        re.search("Per-element domain tuples are not supported", exc_info.value.__cause__.args[0])
        is not None
    )


def test_var_len_tuple_scan_arg():
    # A variable-length tuple program parameter forwarded to a scan operator: the scan
    # signature check runs against the still generic (declared) argument type.
    KDim = gtx.Dimension("KDim", kind=gtx.DimensionKind.VERTICAL)

    @gtx.scan_operator(axis=KDim, forward=True, init=float64(0.0))
    def scan_tracers(carry: float64, tracers: tuple[float64, ...]) -> float64:
        return carry

    def scan_program(
        tracers: tuple[gtx.Field[[KDim], float64], ...],
        out: gtx.Field[[KDim], float64],
    ):
        scan_tracers(tracers, out=out)

    ProgramParser.apply_to_function(scan_program)


def test_domain_exception_1(identity_def):
    domain_format_1 = gtx.field_operator(identity_def)

    def domain_format_1_program(in_field: gtx.Field[[IDim], float64]):
        domain_format_1(in_field, out=in_field, domain=(0, 2))

    with pytest.raises(errors.DSLError) as exc_info:
        ProgramParser.apply_to_function(domain_format_1_program)

    assert exc_info.match("Invalid call to 'domain_format_1'")

    assert (
        re.search("Tuple domain requires tuple output", exc_info.value.__cause__.args[0])
        is not None
    )


def test_domain_exception_2(identity_def):
    domain_format_2 = gtx.field_operator(identity_def)

    def domain_format_2_program(in_field: gtx.Field[[IDim], float64]):
        domain_format_2(in_field, out=in_field, domain={IDim: (0, 1, 2)})

    with pytest.raises(errors.DSLError) as exc_info:
        ProgramParser.apply_to_function(domain_format_2_program)

    assert exc_info.match("Invalid call to 'domain_format_2'")

    assert (
        re.search("Only 2 values allowed in domain range", exc_info.value.__cause__.args[0])
        is not None
    )


def test_domain_exception_3(identity_def):
    domain_format_3 = gtx.field_operator(identity_def)

    def domain_format_3_program(in_field: gtx.Field[[IDim], float64]):
        domain_format_3(in_field, domain={IDim: (0, 2)})

    with pytest.raises(errors.DSLError) as exc_info:
        ProgramParser.apply_to_function(domain_format_3_program)

    assert exc_info.match("Invalid call to 'domain_format_3'")

    assert (
        re.search(r"Missing required keyword argument\ 'out'", exc_info.value.__cause__.args[0])
        is not None
    )


def test_domain_exception_4(identity_def):
    domain_format_4 = gtx.field_operator(identity_def)

    def domain_format_4_program(in_field: gtx.Field[[IDim], float64]):
        domain_format_4(
            in_field, out=(in_field[0:1], (in_field[0:1], in_field[0:1])), domain={IDim: (0, 1)}
        )

    with pytest.raises(errors.DSLError) as exc_info:
        ProgramParser.apply_to_function(domain_format_4_program)

    assert exc_info.match("Invalid call to 'domain_format_4'")

    assert (
        re.search("Either only domain or slicing allowed", exc_info.value.__cause__.args[0])
        is not None
    )


def test_domain_exception_5(identity_def):
    domain_format_5 = gtx.field_operator(identity_def)

    def domain_format_5_program(in_field: gtx.Field[[IDim], float64]):
        domain_format_5(in_field, out=in_field, domain={IDim: ("1.0", 9.0)})

    with pytest.raises(errors.DSLError) as exc_info:
        ProgramParser.apply_to_function(domain_format_5_program)

    assert exc_info.match("Invalid call to 'domain_format_5'")

    assert (
        re.search("Only integer values allowed in domain range", exc_info.value.__cause__.args[0])
        is not None
    )


def test_domain_exception_6(identity_def):
    domain_format_6 = gtx.field_operator(identity_def)

    def domain_format_6_program(in_field: gtx.Field[[IDim], float64]):
        domain_format_6(in_field, out=in_field, domain={})

    with pytest.raises(errors.DSLError) as exc_info:
        ProgramParser.apply_to_function(domain_format_6_program)

    assert exc_info.match("Invalid call to 'domain_format_6'")

    assert re.search("Empty domain not allowed.", exc_info.value.__cause__.args[0]) is not None


def test_tuple_subscript_type(identity_def):
    identity = gtx.field_operator(identity_def)

    def program(
        in_field: gtx.Field[[IDim], float64],
        out: gtx.Field[[IDim], float64],
        t: tuple[tuple[gtx.int32, gtx.int64], gtx.int32],
    ):
        identity(in_field, out=out, domain={IDim: (t[1], t[0][1])})

    past_node = ProgramParser.apply_to_function(program)

    lower, upper = past_node.body[0].kwargs["domain"].values_[0].elts
    assert lower.type == ts.ScalarType(kind=ts.ScalarKind.INT32)
    assert upper.type == ts.ScalarType(kind=ts.ScalarKind.INT64)


_InField = gtx.Field[[IDim], float64]


@gtx.field_operator
def _identity(x: _InField) -> _InField:
    return x


def _non_literal_index(
    in_field: _InField, out: _InField, t: tuple[gtx.int32, gtx.int32], i: gtx.int32
):
    _identity(in_field, out=out, domain={IDim: (t[i], t[1])})


def _out_of_range_index(in_field: _InField, out: _InField, t: tuple[gtx.int32, gtx.int32]):
    _identity(in_field, out=out, domain={IDim: (t[0], t[2])})


def _negative_out_of_range_index(in_field: _InField, out: _InField, t: tuple[gtx.int32, gtx.int32]):
    _identity(in_field, out=out, domain={IDim: (t[-3], t[1])})


class _Bounds(NamedTuple):
    lower: gtx.int32
    upper: gtx.int32


def _named_collection_index(in_field: _InField, out: _InField, d: _Bounds):
    _identity(in_field, out=out, domain={IDim: (d[0], d[1])})


def _bool_index(in_field: _InField, out: _InField, t: tuple[gtx.int32, gtx.int32]):
    _identity(in_field, out=out, domain={IDim: (t[False], t[True])})


def _scalar_index(in_field: _InField, out: _InField, s: gtx.int32):
    _identity(in_field, out=out, domain={IDim: (0, s[0])})


@pytest.mark.parametrize(
    "program, message",
    [
        (_scalar_index, "can not be subscripted"),
        (_non_literal_index, "Tuples need to be indexed with literal integers"),
        (_out_of_range_index, "Tuples need to be indexed with literal integers"),
        (_negative_out_of_range_index, "Tuples need to be indexed with literal integers"),
        (_named_collection_index, "access the fields of named collections by name: lower, upper"),
        (_bool_index, "Tuples need to be indexed with literal integers"),
    ],
)
def test_invalid_collection_element_access(program, message):
    with pytest.raises(errors.DSLError, match=message):
        ProgramParser.apply_to_function(program)


def test_negative_tuple_subscript_type():
    def program(in_field: _InField, out: _InField, t: tuple[gtx.int32, gtx.int64]):
        _identity(in_field, out=out, domain={IDim: (t[-2], t[-1])})

    past_node = ProgramParser.apply_to_function(program)

    lower, upper = past_node.body[0].kwargs["domain"].values_[0].elts
    assert lower.type == ts.ScalarType(kind=ts.ScalarKind.INT32)
    assert upper.type == ts.ScalarType(kind=ts.ScalarKind.INT64)
