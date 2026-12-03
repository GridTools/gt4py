# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import ast
import textwrap
import typing
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Collection, Generic, TypeVar

from gt4py.eve.concepts import SourceLocation
from gt4py.next import errors
from gt4py.next.ffront.ast_passes.fix_missing_locations import FixMissingLocations
from gt4py.next.ffront.ast_passes.remove_docstrings import RemoveDocstrings
from gt4py.next.ffront.source_utils import (
    SourceDefinition,
    get_closure_vars_from_function,
    get_constant_closure_var_names,
)
from gt4py.next.type_system import type_specifications as ts, type_translation


DialectRootT = TypeVar("DialectRootT")


#: Friendly diagnostics for Python constructs that are not part of the DSL subset:
#: maps the offending `ast` node type to a user-facing construct name and hints on
#: what to use instead. Constructs not listed here get a generic message naming
#: the `ast` class. Keep the hints actionable: name the closest supported
#: alternative, not just the restriction.
_UNSUPPORTED_FEATURE_HINTS: dict[type[ast.AST], tuple[str, tuple[str, ...]]] = {
    ast.For: (
        "'for' loop",
        (
            (
                "GT4Py functions describe operations on whole fields without explicit loops. "
                "Use field expressions or built-ins like 'neighbor_sum' instead; for sequential "
                "dependencies along a dimension, use a 'scan_operator'."
            ),
        ),
    ),
    ast.While: (
        "'while' loop",
        (
            (
                "GT4Py functions describe operations on whole fields without explicit loops. "
                "For sequential dependencies along a dimension, use a 'scan_operator'."
            ),
        ),
    ),
    ast.ListComp: (
        "list comprehension",
        ("Operations apply to whole fields at once; use field expressions instead.",),
    ),
    ast.SetComp: ("set comprehension", ()),
    ast.DictComp: ("dictionary comprehension", ()),
    ast.GeneratorExp: ("generator expression", ()),
    ast.Lambda: (
        "'lambda' expression",
        ("Define a separate function decorated with '@field_operator' instead.",),
    ),
    # TODO(egparedes): make these two entries reachable for the common 'except <Type>:'
    # shape. Naming an exception type turns it into a closure variable, and
    # 'func_to_foast.FieldOperatorParser.visit_FunctionDef' types closure variables
    # *before* visiting the body, so 'try: ... except ValueError: ...' fails first with
    # "Unexpected object 'ValueError' of type '<class 'type'>' encountered." Only
    # 'try/finally' and bare 'try/except:' reach this catalogue; 'try*' never does,
    # since 'except*' always names a type. Fixing it means running the
    # unsupported-syntax scan ahead of closure-variable type deduction.
    ast.Try: ("'try' statement", ("Exception handling is not available inside GT4Py functions.",)),
    ast.TryStar: (
        "'try*' statement",
        ("Exception handling is not available inside GT4Py functions.",),
    ),
    ast.Raise: (
        "'raise' statement",
        ("Exception handling is not available inside GT4Py functions.",),
    ),
    ast.With: ("'with' statement", ()),
    ast.Assert: ("'assert' statement", ()),
    ast.ClassDef: ("class definition", ()),
    ast.JoinedStr: ("f-string", ("Strings cannot be computed inside GT4Py functions.",)),
    ast.Match: ("'match' statement", ("Use 'if'/'elif' chains or 'where' instead.",)),
}

#: Same as above, but keyed by node *name*, for constructs introduced after the
#: supported Python floor: naming e.g. 'ast.TemplateStr' (3.14) directly in the
#: catalogue above would raise 'AttributeError' on 3.12 and 3.13. Entries whose node
#: type the running interpreter does not have are skipped, which is harmless: the
#: construct cannot be parsed there in the first place.
_NEWER_UNSUPPORTED_FEATURE_HINTS: dict[str, tuple[str, tuple[str, ...]]] = {
    # PEP 750 t-strings (3.14).
    "TemplateStr": ("t-string", ("Strings cannot be computed inside GT4Py functions.",))
}

_UNSUPPORTED_FEATURE_HINTS.update(
    {
        node_type: entry
        for name, entry in _NEWER_UNSUPPORTED_FEATURE_HINTS.items()
        if (node_type := getattr(ast, name, None)) is not None
    }
)


def _describe_unsupported_feature(node: ast.AST) -> tuple[str, tuple[str, ...]]:
    if (entry := _UNSUPPORTED_FEATURE_HINTS.get(type(node))) is not None:
        return entry
    return f"'{type(node).__module__}.{type(node).__qualname__}'", ()


def parse_source_definition(source_definition: SourceDefinition) -> ast.AST:
    try:
        return ast.parse(textwrap.dedent(source_definition.source)).body[0]
    except SyntaxError as err:
        assert err.lineno
        assert err.offset
        loc = SourceLocation(
            line=err.lineno + source_definition.line_offset,
            column=err.offset + source_definition.column_offset,
            filename=source_definition.filename,
            end_line=(
                err.end_lineno + source_definition.line_offset
                if err.end_lineno is not None
                else None
            ),
            end_column=(
                err.end_offset + source_definition.column_offset
                if err.end_offset is not None
                else None
            ),
        )
        raise errors.DSLError(loc, err.msg).with_traceback(err.__traceback__) from err


def type_from_annotation(
    annotation: Any,
    location: SourceLocation,
    *,
    description: str,
    globalns: dict[str, Any] | None = None,
) -> ts.TypeSpec:
    """Translate a Python annotation into a GT4Py type, reporting failures as a diagnostic.

    Args:
        annotation: The Python type hint written by the user.
        location: The source span the annotation was written at.
        description: How to name the annotation in the message, e.g.
            "type annotation for parameter 'a'".
        globalns: Globals used to resolve names in the annotation.

    Returns:
        The GT4Py type specification for the annotation.

    Raises:
        InvalidAnnotationError: If the annotation is not a valid GT4Py type.
    """
    try:
        return type_translation.from_type_hint(annotation, globalns=globalns)
    except ValueError as error:
        raise errors.InvalidAnnotationError(
            location, annotation, description=description, reason=str(error)
        ) from error


@dataclass(frozen=True, kw_only=True)
class DialectParser(ast.NodeVisitor, Generic[DialectRootT]):
    source_definition: SourceDefinition
    closure_vars: dict[str, Any]
    annotations: dict[str, Any]

    reserved_names: ClassVar[Collection[str]] = ()  # e.g. for dialect builtins

    @classmethod
    def apply(
        cls,
        source_definition: SourceDefinition,
        closure_vars: dict[str, Any],
        annotations: dict[str, Any],
        *,
        constant_closure_var_names: Collection[str] = frozenset(),
    ) -> DialectRootT:
        definition_ast: ast.AST
        definition_ast = parse_source_definition(source_definition)

        definition_ast = RemoveDocstrings.apply(definition_ast)
        definition_ast = FixMissingLocations.apply(definition_ast)
        output_ast = cls._postprocess_dialect_ast(
            cls(
                source_definition=source_definition,
                closure_vars=closure_vars,
                annotations=annotations,
            ).visit(cls._preprocess_definition_ast(definition_ast)),
            closure_vars,
            annotations,
            constant_closure_var_names=frozenset(constant_closure_var_names),
        )

        return output_ast

    @classmethod
    def apply_to_function(cls, function: Callable) -> DialectRootT:
        src = SourceDefinition.from_function(function)
        closure_vars = get_closure_vars_from_function(function)
        annotations = typing.get_type_hints(function)
        return cls.apply(
            src,
            closure_vars,
            annotations,
            constant_closure_var_names=get_constant_closure_var_names(function),
        )

    @classmethod
    def _preprocess_definition_ast(cls, definition_ast: ast.AST) -> ast.AST:
        return definition_ast

    @classmethod
    def _postprocess_dialect_ast(
        cls,
        output_ast: DialectRootT,
        closure_vars: dict[str, Any],
        annotations: dict[str, Any],
        *,
        constant_closure_var_names: frozenset[str],
    ) -> DialectRootT:
        return output_ast

    def generic_visit(self, node: ast.AST) -> None:
        loc = self.get_location(node)
        feature, hints = _describe_unsupported_feature(node)
        raise errors.UnsupportedPythonFeatureError(
            loc,
            feature,
            notes=("Only a subset of Python is valid inside GT4Py functions.",),
            hints=hints,
        )

    def _check_not_a_reserved_name(self, name: str, location: SourceLocation) -> None:
        if name in self.reserved_names:
            raise errors.DSLError(
                location,
                f"Name '{name}' is a reserved GT4Py builtin and cannot be used as the "
                f"name of a function. Please choose a different name.",
            )

    def get_location(self, node: ast.AST) -> SourceLocation:
        file = self.source_definition.filename
        line_offset = self.source_definition.line_offset
        col_offset = self.source_definition.column_offset

        # `FixMissingLocations` ensures that all nodes have the location attributes
        assert hasattr(node, "lineno")
        line = node.lineno + line_offset
        assert hasattr(node, "end_lineno")
        end_line = node.end_lineno + line_offset if node.end_lineno is not None else None
        assert hasattr(node, "col_offset")
        column = 1 + node.col_offset + col_offset
        assert hasattr(node, "end_col_offset")
        end_column = (
            1 + node.end_col_offset + col_offset if node.end_col_offset is not None else None
        )

        loc = SourceLocation(file, line, column, end_line=end_line, end_column=end_column)
        return loc
