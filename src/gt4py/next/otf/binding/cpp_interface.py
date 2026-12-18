# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Sequence

from gt4py.next.otf import cpp_utils
from gt4py.next.otf.binding import interface
from gt4py.next.type_system import type_info as ti, type_specifications as ts


# Called qualified, so a wrapper parameter with the same C++ name cannot shadow the callee.
ENTRY_POINT_NAMESPACE = "gt4py_entry"


def render_function_declaration(function: interface.Function, body: str) -> str:
    template_params: list[str] = []
    rendered_params: list[str] = []
    for index, param in enumerate(function.parameters):
        if isinstance(param.type_, ts.ScalarType):
            rendered_params.append(
                f"{cpp_utils.pytype_to_cpptype(param.type_)} {cpp_utils.cpp_name(param.name)}"
            )
        elif ti.is_type_or_tuple_of_type(param.type_, (ts.FieldType, ts.ScalarType)):
            template_param = f"ArgT{index}"
            template_params.append(f"class {template_param}")
            rendered_params.append(f"{template_param}&& {cpp_utils.cpp_name(param.name)}")
        else:
            raise ValueError(f"Type '{param.type_}' is not supported in C++ interfaces.")

    rendered_decl = f"""decltype(auto) {cpp_utils.cpp_name(function.name)}({", ".join(rendered_params)}) {{
        {body}
    }}"""
    if template_params:
        rendered_decl = f"template <{', '.join(template_params)}>\n{rendered_decl}"
    return f"namespace {ENTRY_POINT_NAMESPACE} {{\n{rendered_decl}\n}}"


def render_function_call(function: interface.Function, args: Sequence[str]) -> str:
    return f"::{ENTRY_POINT_NAMESPACE}::{cpp_utils.cpp_name(function.name)}({', '.join(args)})"
