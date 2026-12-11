# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import ast
import builtins
import functools
import inspect
import pathlib
import symtable
import sys
import textwrap
import types
import typing
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, cast


MISSING_FILENAME = "<string>"


def _global_names_from_source(source: str) -> set[str]:
    """
    Names referenced as globals in the function defined by `source`, including its nested scopes.

    The compiler's own scope analysis decides what is a global, so locals shadowing a
    global name and comprehension targets are never reported.
    """

    def walk(table: symtable.SymbolTable) -> Iterator[str]:
        if isinstance(table, symtable.Function):
            yield from table.get_globals()
        for child in table.get_children():
            yield from walk(child)

    # Analyzed as if under PEP 563 so that annotations contribute no names: Python evaluates
    # parameter and return annotations in the enclosing scope and never evaluates local
    # variable annotations, but only Python 3.14's symtable stops reporting the latter.
    source = "from __future__ import annotations\n" + source
    return set(walk(symtable.symtable(source, MISSING_FILENAME, "exec")))


@functools.cache
def _global_names_of_code(code: types.CodeType) -> frozenset[str]:
    return frozenset(_global_names_from_source(make_source_definition_from_function(code).source))


def _free_variables_from_closure_cells(function: Callable) -> dict[str, Any]:
    # What `inspect.getclosurevars(function).nonlocals` returns, without the disassembly of the
    # whole function that `getclosurevars` does to also find the global names.
    return dict(
        zip(
            function.__code__.co_freevars,
            (cell.cell_contents for cell in function.__closure__ or ()),
        )
    )


def get_closure_vars_from_function(function: Callable) -> dict[str, Any]:
    # `inspect.getclosurevars` only sees the names of the function's own code object, which
    # misses names referenced only inside a nested scope such as a generator expression.
    # Free variables are unaffected (they are cells of the function itself), so only the
    # global names are taken from the source instead.
    nonlocals = _free_variables_from_closure_cells(function)
    global_ns = function.__globals__
    builtin_ns = global_ns.get("__builtins__", builtins.__dict__)
    if inspect.ismodule(builtin_ns):
        builtin_ns = builtin_ns.__dict__

    closure_vars: dict[str, Any] = {}
    for name in _global_names_of_code(function.__code__):
        if name in global_ns:
            closure_vars[name] = global_ns[name]
        elif name in builtin_ns:
            closure_vars[name] = builtin_ns[name]

    # nonlocals override globals, sorted for deterministic results
    return dict(sorted({**closure_vars, **nonlocals}.items()))


def _namespace_annotations(namespace: Mapping[str, Any]) -> Mapping[str, Any]:
    if (annotations := namespace.get("__annotations__")) is not None:
        return annotations
    if sys.version_info >= (3, 14) and (annotate := namespace.get("__annotate__")) is not None:
        import annotationlib

        return annotationlib.call_annotate_function(annotate, annotationlib.Format.FORWARDREF)
    return {}


def _resolve_dotted_name(expr: ast.expr, namespace: Mapping[str, Any]) -> Any:
    if isinstance(expr, ast.Name):
        return namespace.get(expr.id)
    if isinstance(expr, ast.Attribute):
        return getattr(_resolve_dotted_name(expr.value, namespace), expr.attr, None)
    return None


def is_final(namespace: Mapping[str, Any], name: str) -> bool:
    """Whether `name` is annotated as `typing.Final` in the module namespace `namespace`."""
    annotation = _namespace_annotations(namespace).get(name)
    if isinstance(annotation, typing.ForwardRef):
        annotation = annotation.__forward_arg__
    if isinstance(annotation, str):
        # only the outer `Final` is resolved: its type argument may name something that only
        # exists for type checkers, e.g. an import under `TYPE_CHECKING`
        try:
            expr = ast.parse(annotation, mode="eval").body
        except SyntaxError:
            return False
        return (
            _resolve_dotted_name(expr.value if isinstance(expr, ast.Subscript) else expr, namespace)
            is typing.Final
        )
    return annotation is typing.Final or typing.get_origin(annotation) is typing.Final


def get_constant_closure_var_names(function: Callable) -> frozenset[str]:
    """
    Names of the closure variables of `function` whose values may be folded into constants.

    These are the variables captured from an enclosing function and the globals annotated as
    `typing.Final`.
    """
    nonlocal_names = frozenset(function.__code__.co_freevars)
    global_ns = function.__globals__
    final_names = {
        name
        for name in _namespace_annotations(global_ns)
        if name not in nonlocal_names and is_final(global_ns, name)
    }
    return nonlocal_names | final_names


def make_source_definition_from_function(func: Callable | types.CodeType) -> SourceDefinition:
    try:
        filename = str(pathlib.Path(inspect.getabsfile(func)).resolve())
        if not filename:
            raise ValueError(
                "Can not create field operator from a function that is not in a source file."
            )
        source_lines, line_offset = inspect.getsourcelines(func)
        source_code = textwrap.dedent(inspect.getsource(func))
        column_offset = min(
            [len(line) - len(line.lstrip()) for line in source_lines if line.lstrip()], default=0
        )
        return SourceDefinition(source_code, filename, line_offset - 1, column_offset)

    except OSError as err:
        raise ValueError(f"Can not get source code of passed function '{func}'.") from err


def make_symbol_names_from_source(source: str, filename: str = MISSING_FILENAME) -> SymbolNames:
    try:
        mod_st = symtable.symtable(source, filename, "exec")
    except SyntaxError as err:
        raise ValueError(
            f"Unexpected error when parsing provided source code: \n{source}\n"
        ) from err

    assert mod_st.get_type() == "module"
    if len(children := mod_st.get_children()) != 1:
        raise ValueError(
            f"Sources with multiple function definitions are not yet supported: \n{source}\n"
        )

    assert children[0].get_type() == "function"
    func_st: symtable.Function = cast(symtable.Function, children[0])

    param_names: set[str] = set()
    imported_names: set[str] = set()
    local_names: set[str] = set()
    for name in func_st.get_locals():
        if (s := func_st.lookup(name)).is_imported():
            imported_names.add(name)
        elif s.is_parameter():
            param_names.add(name)
        else:
            local_names.add(name)

    # symtable returns regular free (or non-local) variables in 'get_frees()' and
    # the free variables introduced with the 'nonlocal' statement in 'get_nonlocals()'
    nonlocal_names = set(func_st.get_frees()) | set(func_st.get_nonlocals())
    global_names = set(func_st.get_globals())

    return SymbolNames(
        params=param_names,
        locals=local_names,
        imported=imported_names,
        nonlocals=nonlocal_names,
        globals=global_names,
    )


@dataclass(frozen=True)
class SourceDefinition:
    """
    A GT4Py source code definition encoded as a string.

    It can be created from an actual function object using :meth:`from_function()`.
    It also supports unpacking.


    Examples
    --------
    >>> def foo(a):
    ...     return a
    >>> src_def = SourceDefinition.from_function(foo)
    >>> print(src_def)  # doctest:+ELLIPSIS
    SourceDefinition(source='def foo(a):...', filename='...', line_offset=0, column_offset=0)

    >>> source, filename, starting_line = src_def
    >>> print(source)  # doctest:+ELLIPSIS
    def foo(a):
        return a
    ...
    """

    source: str
    filename: str = MISSING_FILENAME
    line_offset: int = 0
    column_offset: int = 0

    def __iter__(self) -> Iterator:
        yield self.source
        yield self.filename
        yield self.line_offset

    from_function = staticmethod(make_source_definition_from_function)


@dataclass(frozen=True)
class SymbolNames:
    """
    Collection of symbol names used in a function classified by kind.

    It can be created directly from source code using :meth:`from_source()`.
    It also supports unpacking.
    """

    params: set[str]
    locals: set[str]  # shadowing a python builtin
    imported: set[str]
    nonlocals: set[str]
    globals: set[str]  # shadowing a python builtin

    @functools.cached_property
    def all_locals(self) -> set[str]:
        return self.params | self.locals | self.imported

    def __iter__(self) -> Iterator[set[str]]:
        yield self.params
        yield self.locals
        yield self.imported
        yield self.nonlocals
        yield self.globals

    from_source = staticmethod(make_symbol_names_from_source)
