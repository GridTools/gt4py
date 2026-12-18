# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Python bindings generator for C++ functions."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection
from typing import Any, Optional, Sequence, TypeVar, Union

import gt4py.eve as eve
from gt4py.eve.codegen import JinjaTemplate as as_jinja, TemplatedGenerator
from gt4py.next import custom_layout_allocators as next_allocators
from gt4py.next.otf import artifacts, cpp_utils
from gt4py.next.otf.binding import cpp_interface, interface
from gt4py.next.type_system import type_specifications as ts


CodeSpecT = TypeVar("CodeSpecT", bound=artifacts.CPPLikeCodeSpec, covariant=True)


class Expr(eve.Node):
    pass


class DimensionSpec(Expr):
    name: str
    static_stride: Optional[int]


class BufferSID(Expr):
    source_buffer: str
    dimensions: Sequence[DimensionSpec]
    scalar_type: ts.ScalarType


class Tuple(Expr):
    elems: list[Union[Expr, str]]


class FunctionCall(Expr):
    target: interface.Function
    args: Sequence[Any]


class ReturnStmt(eve.Node):
    expr: Expr


class ExprStmt(eve.Node):
    expr: Expr


class FunctionParameter(eve.Node):
    name: str
    type_: ts.TypeSpec


class WrapperFunction(eve.Node):
    name: str
    parameters: Sequence[FunctionParameter]
    body: Union[ExprStmt, ReturnStmt]
    on_device: bool = False


class BindingFunction(eve.Node):
    exported_name: str
    wrapper_name: str
    doc: str
    n_params: int


class BindingModule(eve.Node):
    name: str
    doc: str
    functions: Sequence[BindingFunction]


class BindingFile(eve.Node):
    callee_header_file: str
    header_files: Sequence[str]
    wrapper: WrapperFunction
    binding_module: BindingModule


def _type_string(type_: ts.TypeSpec) -> str:
    if isinstance(type_, ts.TupleType):
        return f"std::tuple<{','.join(_type_string(t) for t in type_.types)}>"
    elif isinstance(type_, ts.FieldType):
        ndims = len(type_.dims)
        # cannot be ListType: the concept is represented as Field with local Dimension in this interface
        assert isinstance(type_.dtype, ts.ScalarType)
        dtype = cpp_utils.pytype_to_cpptype(type_.dtype)
        shape = f"nanobind::shape<{', '.join(['gridtools::nanobind::dynamic_size'] * ndims)}>"
        buffer_t = f"nanobind::ndarray<{dtype}, {shape}>"
        origin_t = f"std::tuple<{', '.join(['ptrdiff_t'] * ndims)}>"
        return f"std::pair<{buffer_t}, {origin_t}>"
    elif isinstance(type_, ts.ScalarType):
        return cpp_utils.pytype_to_cpptype(type_)
    else:
        raise ValueError(f"Type '{type_}' is not supported in nanobind interfaces.")


class BindingCodeGenerator(TemplatedGenerator):
    BindingFile = as_jinja(
        """\
        #include "{{callee_header_file}}"

        {% for header_file in header_files: %}\
        #include <{{header_file}}>
        {% endfor %}

        {{wrapper}}

        {{binding_module}}\
        """
    )

    def visit_WrapperFunction(
        self, node: WrapperFunction, **kwargs: Any
    ) -> Union[str, Collection[str]]:
        return_stmt = "return _gt_return;" if isinstance(node.body, ReturnStmt) else ""
        return self.generic_visit(node, return_stmt=return_stmt)

    WrapperFunction = as_jinja(
        """\
        decltype(auto) {{name}}(
            {{"\n,".join(parameters + ["std::optional<nanobind::dict> _gt_exec_info"])}}
        )
        {
            if (!_gt_exec_info.has_value()) {
                {{body}}            
                {{return_stmt}}
            }
            else {
                auto _gt_start = std::chrono::high_resolution_clock::now();
                {{body}}
                {% if _this_node.on_device %}cudaDeviceSynchronize();{% endif %}
                auto _gt_stop = std::chrono::high_resolution_clock::now();
                _gt_exec_info->operator[]("run_cpp_duration") = std::chrono::duration<double>(_gt_stop - _gt_start).count();
                {{return_stmt}}
            }
        }\
        """
    )

    FunctionParameter = as_jinja("{{_this_module._type_string(_this_node.type_)}} {{name}}")

    ExprStmt = as_jinja("""{{expr}};""")

    ReturnStmt = as_jinja("""auto _gt_return = {{expr}};""")

    BindingModule = as_jinja(
        """\
        NB_MODULE({{name}}, module) {
            module.doc() = "{{doc}}";
            {{"\n".join(functions)}}
        }\
        """
    )

    BindingFunction = as_jinja(
        """module.def("{{exported_name}}", &{{wrapper_name}}, "{{doc}}", {{", ".join(["nanobind::arg()"] * _this_node.n_params + ['nanobind::arg("exec_info") = nanobind::none()'])}});"""
    )

    def visit_FunctionCall(self, call: FunctionCall, **kwargs: Any) -> str:
        args = [self.visit(arg) for arg in call.args]
        return cpp_interface.render_function_call(call.target, args)

    def visit_BufferSID(self, sid: BufferSID, **kwargs: Any) -> str:
        pybuffer = f"{sid.source_buffer}.first"
        dims = [self.visit(dim) for dim in sid.dimensions]
        origin = f"{sid.source_buffer}.second"
        stride_spec = [
            "gridtools::nanobind::dynamic_size"
            if dim.static_stride is None
            else str(dim.static_stride)
            for dim in sid.dimensions
        ]
        stride_spec_string = (
            f"gridtools::nanobind::stride_spec<{', '.join(str(s) for s in stride_spec)}>{{}}"
        )

        as_sid = f"gridtools::nanobind::as_sid({pybuffer}, {stride_spec_string})"
        shifted = f"gridtools::sid::shift_sid_origin({as_sid}, {origin})"
        renamed = f"gridtools::sid::rename_numbered_dimensions<{', '.join(dims)}>({shifted})"
        return renamed

    # Not `gridtools::tuple(...)`: class template argument deduction on a single argument that is
    # itself a `gridtools::tuple` deduces the argument's own type, dropping one level of nesting.
    Tuple = as_jinja("""gridtools::fn::make_tuple({{','.join(elems)}})""")

    def visit_DimensionSpec(self, node: DimensionSpec, **kwargs: Any) -> str:
        return f"generated::{cpp_utils.dimension_tag_type(node.name)}"


def _tuple_get(index: int, var: str) -> str:
    return f"gridtools::tuple_util::get<{index}>({var})"


def make_argument(
    name: str,
    type_: ts.TypeSpec,
    layout_mapper: next_allocators.FieldLayoutMapper | None,
) -> str | BufferSID | Tuple:
    if isinstance(type_, ts.FieldType):
        unit_stride_dim = next_allocators.unit_stride_dimension(layout_mapper, type_.dims)
        return BufferSID(
            source_buffer=name,
            dimensions=[
                DimensionSpec(
                    name=dim.value,
                    static_stride=1 if dim == unit_stride_dim else None,
                )
                for dim in type_.dims
            ],
            scalar_type=type_.dtype,
        )
    elif isinstance(type_, ts.TupleType):
        elements = [
            make_argument(_tuple_get(i, name), t, layout_mapper) for i, t in enumerate(type_.types)
        ]
        return Tuple(elems=elements)
    elif isinstance(type_, ts.ScalarType):
        return name
    else:
        raise ValueError(f"Type '{type_}' is not supported in nanobind interfaces.")


def create_bindings(
    program_source: artifacts.ProgramSource[CodeSpecT],
    layout_mapper: next_allocators.FieldLayoutMapper | None,
) -> artifacts.BindingSource[CodeSpecT, artifacts.PythonCodeSpec]:
    """
    Generate Python bindings through which a C++ function can be called.

    Args:
        program_source: The program source for which the bindings are created.
        layout_mapper: Memory layout assumed for the field and connectivity
            arguments: the innermost dimension gets a static unit stride, see
            `custom_layout_allocators.unit_stride_dimension()`. `None` makes no
            assumption.

    Returns:
        The binding source wrapping the program source.

    Raises:
        ValueError: If `program_source` is not a C++-like program source.
    """
    if not isinstance(program_source.code_spec, artifacts.CPPLikeCodeSpec):
        raise ValueError(
            f"Can only create bindings for C++ program sources, received '{program_source.code_spec.source_language}'."
        )
    wrapper_name = program_source.entry_point.name + "_wrapper"
    # Wrapper locals are `_gt_*` but never `_gt_p_*`, so parameters cannot clash with them.
    params = [(cpp_utils.cpp_name(p.name), p.type_) for p in program_source.entry_point.parameters]

    Stmt = ReturnStmt if program_source.entry_point.returns else ExprStmt
    file_binding = BindingFile(
        callee_header_file=f"{program_source.entry_point.name}.{program_source.code_spec.header_extension}",
        header_files=[
            "chrono",
            "optional",
            "nanobind/nanobind.h",
            "nanobind/stl/tuple.h",
            "nanobind/stl/pair.h",
            "nanobind/stl/optional.h",
            "nanobind/ndarray.h",
            "gridtools/sid/composite.hpp",
            "gridtools/sid/unknown_kind.hpp",
            "gridtools/sid/rename_dimensions.hpp",
            "gridtools/common/defs.hpp",
            "gridtools/common/tuple_util.hpp",
            "gridtools/fn/unstructured.hpp",
            "gridtools/fn/cartesian.hpp",
            "gridtools/storage/adapter/nanobind_adapter.hpp",
        ],
        wrapper=WrapperFunction(
            name=wrapper_name,
            parameters=[FunctionParameter(name=name, type_=type_) for name, type_ in params],
            body=Stmt(
                expr=FunctionCall(
                    target=program_source.entry_point,
                    args=[make_argument(name, type_, layout_mapper) for name, type_ in params],
                )
            ),
            on_device=isinstance(
                program_source.code_spec,
                (artifacts.CUDACodeSpec, artifacts.HIPCodeSpec),
            ),
        ),
        binding_module=BindingModule(
            name=program_source.entry_point.name,
            doc="",
            functions=[
                BindingFunction(
                    exported_name=program_source.entry_point.name,
                    wrapper_name=wrapper_name,
                    doc="",
                    n_params=len(program_source.entry_point.parameters),
                )
            ],
        ),
    )

    return artifacts.BindingSource(
        BindingCodeGenerator.apply(file_binding),
        (interface.LibraryDependency("nanobind", "2.0.0"),),
    )


@dataclasses.dataclass(frozen=True)
class ExtensionGenerator:
    """
    Generate a Python extension module that contains the bindings for a C++ function.
    """

    #: Memory layout assumed for the arguments, see `create_bindings()`.
    layout_mapper: next_allocators.FieldLayoutMapper | None = None

    def __call__(
        self, program_source: artifacts.ProgramSource[CodeSpecT]
    ) -> artifacts.ExtensionSource[CodeSpecT, artifacts.PythonCodeSpec]:
        binding_source = create_bindings(program_source, self.layout_mapper)
        return artifacts.ExtensionSource(
            program_source=program_source, binding_source=binding_source
        )
