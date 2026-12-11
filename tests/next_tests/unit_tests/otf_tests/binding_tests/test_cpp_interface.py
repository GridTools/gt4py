# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import gt4py.next as gtx
import gt4py.next.otf.binding.cpp_interface as cpp
import gt4py.next.type_system.type_specifications as ts
from gt4py.eve import formatting
from gt4py.next.otf.binding import interface


@pytest.fixture
def function_scalar_example():
    return interface.Function(
        name="example",
        parameters=[
            interface.Parameter(name="a", type_=ts.ScalarType(ts.ScalarKind.FLOAT64)),
            interface.Parameter(name="b", type_=ts.ScalarType(ts.ScalarKind.INT64)),
        ],
    )


def test_render_function_declaration_scalar(function_scalar_example):
    rendered = formatting.format_cpp_source(
        cpp.render_function_declaration(function_scalar_example, "return;")
    )
    expected = formatting.format_cpp_source("""\
namespace gt4py_entry {
decltype(auto) _gt_p_example(double _gt_p_a, std::int64_t _gt_p_b) {
        return;
    }
}\
""")
    assert rendered == expected


def test_render_function_call_scalar(function_scalar_example):
    rendered = formatting.format_cpp_source(
        cpp.render_function_call(function_scalar_example, args=["13.6", "get_arg()"])
    )
    expected = formatting.format_cpp_source("""::gt4py_entry::_gt_p_example(13.6, get_arg())""")
    assert rendered == expected


@pytest.fixture
def function_buffer_example():
    return interface.Function(
        name="example",
        parameters=[
            interface.Parameter(
                name="a_buf",
                type_=ts.FieldType(
                    dims=[gtx.Dimension("bar"), gtx.Dimension("foo")],
                    dtype=ts.ScalarType(ts.ScalarKind.FLOAT64),
                ),
            ),
            interface.Parameter(
                name="b_buf",
                type_=ts.FieldType(
                    dims=[gtx.Dimension("bar")], dtype=ts.ScalarType(ts.ScalarKind.INT64)
                ),
            ),
        ],
    )


def test_render_function_declaration_buffer(function_buffer_example):
    rendered = formatting.format_cpp_source(
        cpp.render_function_declaration(function_buffer_example, "return;")
    )
    expected = formatting.format_cpp_source("""\
namespace gt4py_entry {
template <class ArgT0, class ArgT1>
decltype(auto) _gt_p_example(ArgT0&& _gt_p_a_buf, ArgT1&& _gt_p_b_buf) {
        return;
    }
}\
""")
    assert rendered == expected


def test_render_function_call_buffer(function_buffer_example):
    rendered = formatting.format_cpp_source(
        cpp.render_function_call(function_buffer_example, args=["get_arg_1()", "get_arg_2()"])
    )
    expected = formatting.format_cpp_source(
        """::gt4py_entry::_gt_p_example(get_arg_1(), get_arg_2())"""
    )
    assert rendered == expected


@pytest.fixture
def function_tuple_example():
    return interface.Function(
        name="example",
        parameters=[
            interface.Parameter(
                name="a_buf",
                type_=ts.TupleType(
                    types=[
                        ts.FieldType(
                            dims=[gtx.Dimension("bar"), gtx.Dimension("foo")],
                            dtype=ts.ScalarType(ts.ScalarKind.FLOAT64),
                        ),
                        ts.FieldType(
                            dims=[gtx.Dimension("bar"), gtx.Dimension("foo")],
                            dtype=ts.ScalarType(ts.ScalarKind.FLOAT64),
                        ),
                    ]
                ),
            )
        ],
    )


def test_render_function_declaration_tuple(function_tuple_example):
    rendered = formatting.format_cpp_source(
        cpp.render_function_declaration(function_tuple_example, "return;")
    )
    expected = formatting.format_cpp_source("""\
namespace gt4py_entry {
template <class ArgT0>
decltype(auto) _gt_p_example(ArgT0&& _gt_p_a_buf) {
        return;
    }
}\
""")
    assert rendered == expected


def test_render_function_call_tuple(function_tuple_example):
    rendered = formatting.format_cpp_source(
        cpp.render_function_call(function_tuple_example, args=["get_arg_1()"])
    )
    expected = formatting.format_cpp_source("""::gt4py_entry::_gt_p_example(get_arg_1())""")
    assert rendered == expected
