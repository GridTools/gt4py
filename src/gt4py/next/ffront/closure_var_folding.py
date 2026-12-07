# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import enum
import hashlib
import types
from typing import Any, ClassVar

from gt4py._core import definitions as core_defs
from gt4py.eve import NodeTranslator, concepts, traits
from gt4py.next import errors, named_collections
from gt4py.next.ffront import dialect_ast_enums, experimental, fbuiltins, gtcallable, source_utils
from gt4py.next.ffront.ast_passes import single_static_assign as ssa
from gt4py.next.type_system import type_translation


_BUILTINS: dict[str, Any] = {
    **fbuiltins.BUILTINS,
    **{name: getattr(experimental, name) for name in experimental.EXPERIMENTAL_FUN_BUILTIN_NAMES},
}

_MISSING = object()


def _builtin_name(value: Any) -> str | None:
    return next((name for name, builtin in _BUILTINS.items() if builtin is value), None)


def _holds_scalar(value: Any) -> bool:
    if core_defs.is_scalar_type(value):
        return True
    if named_collections.is_named_collection_type(type(value)):
        elements = (
            value
            if isinstance(value, tuple)
            else (getattr(value, field.name) for field in dataclasses.fields(value))
        )
        return any(_holds_scalar(element) for element in elements)
    return False


def _reference_name(node: Any, namespace: Any) -> str:
    return node.id if namespace is None else f"{namespace.__name__}.{node.attr}"


def _operator_name(value: Any) -> str | None:
    """A symbol name for a `GTCallable` reached through a module, derived from its definition."""
    if isinstance(value, gtcallable.GTCallable) and (
        definition := getattr(value, "definition", None)
    ):
        return _operator_name_from_definition(definition)
    return None


def _operator_name_from_definition(definition: types.FunctionType) -> str:
    # derived from the import path, not the file path, so the symbol (and with it the IR and
    # the on-disk cache keys) is the same for every checkout of the same code
    key = f"{definition.__module__}.{definition.__qualname__}".encode()
    return f"{definition.__name__}_{hashlib.sha256(key).hexdigest()[:8]}"


@dataclasses.dataclass
class ClosureVarFolding(NodeTranslator, traits.VisitorWithSymbolTableTrait):
    """
    Resolve references to closure variables by value, for the dialect AST module `dialect`.

    A reference is a `Name` of a closure variable or a chain of `Attribute`s on one that
    goes through modules, `FrozenNamespace`s or `Enum`s.

    - A scalar becomes a `Constant` if it is constant: a name in `constant_closure_var_names`,
      a module attribute annotated `Final` in its module, or a member of a `FrozenNamespace` or
      an `Enum`. Any other scalar is an error.
    - A builtin referenced through a module or under another name, and a `GTCallable`
      referenced through a module, become a `Name` of a canonical, value-derived symbol that
      is added to `closure_vars` and to the closure variable symbols of the definition.
    """

    dialect: ClassVar[types.ModuleType]

    closure_vars: dict[str, Any]
    constant_closure_var_names: frozenset[str]
    _added_closure_vars: dict[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def apply(
        cls,
        node: Any,
        closure_vars: dict[str, Any],
        constant_closure_var_names: frozenset[str] = frozenset(),
    ) -> Any:
        return cls(
            closure_vars=closure_vars, constant_closure_var_names=constant_closure_var_names
        ).visit(node)

    def _resolve(
        self, node: Any, current_closure_vars: list[Any], symtable: dict[str, Any]
    ) -> tuple[Any, Any]:
        """The value of a closure variable reference and the namespace it is an attribute of."""
        if isinstance(node, self.dialect.Name):
            if node.id in symtable and symtable[node.id] in current_closure_vars:
                return self.closure_vars[node.id], None
        elif isinstance(node, self.dialect.Attribute):
            namespace, _ = self._resolve(node.value, current_closure_vars, symtable)
            if isinstance(namespace, type_translation.PythonNamespaceObject):
                if not hasattr(namespace, node.attr):
                    raise errors.MissingAttributeError(node.location, node.attr)
                return getattr(namespace, node.attr), namespace
        return _MISSING, None

    def visit_Name(self, node: Any, **kwargs: Any) -> Any:
        return self._fold(node, **kwargs)

    def visit_Attribute(self, node: Any, **kwargs: Any) -> Any:
        return self._fold(node, **kwargs)

    def _fold(
        self, node: Any, current_closure_vars: list[Any], symtable: dict[str, Any], **kwargs: Any
    ) -> Any:
        value, namespace = self._resolve(node, current_closure_vars, symtable)
        if value is _MISSING:
            return self.generic_visit(
                node, current_closure_vars=current_closure_vars, symtable=symtable, **kwargs
            )
        if isinstance(value, enum.Enum):
            value = value.value
        if (name := _builtin_name(value)) is not None:
            if isinstance(node, self.dialect.Name) and name == node.id:
                return node
            return self._reference(name, value, node.location, current_closure_vars, symtable)
        if isinstance(node, self.dialect.Attribute) and (name := _operator_name(value)):
            return self._reference(name, value, node.location, current_closure_vars, symtable)
        if core_defs.is_scalar_type(value):
            self._check_constant(node, namespace)
            return self._constant(value, node.location)
        if _holds_scalar(value) and (namespace is None or isinstance(namespace, types.ModuleType)):
            raise errors.UnsupportedClosureVariableError(
                node.location, _reference_name(node, namespace), type(value).__name__
            )
        return self._fold_other(node, value, namespace)

    def _check_constant(self, node: Any, namespace: Any) -> None:
        if namespace is None:
            if node.id not in self.constant_closure_var_names:
                raise errors.NonConstantClosureVariableError(node.location, node.id)
        elif isinstance(namespace, types.ModuleType):
            if not source_utils.is_final(vars(namespace), node.attr):
                raise errors.NonConstantClosureVariableError(
                    node.location, _reference_name(node, namespace)
                )

    def _constant(self, value: Any, location: concepts.SourceLocation) -> Any:
        return self.dialect.Constant(value=value, location=location)

    def _fold_other(self, node: Any, value: Any, namespace: Any) -> Any:
        """Fold a reference to a value that is neither a scalar nor a callable."""
        return node

    def _reference(
        self,
        name: str,
        value: Any,
        location: concepts.SourceLocation,
        current_closure_vars: list[Any],
        symtable: dict[str, Any],
    ) -> Any:
        if any(
            ssa.original_name(symbol) == name and symtable[symbol] not in current_closure_vars
            for symbol in symtable
        ):
            raise errors.DSLError(
                location,
                f"Reference resolves to '{name}', which is shadowed by a local variable or "
                "parameter of the same name.",
            )
        if name not in self.closure_vars:
            self.closure_vars[name] = value
            self._added_closure_vars[name] = value
        elif self.closure_vars[name] is not value:
            raise errors.DSLError(
                location,
                f"Reference resolves to '{name}', but '{name}' already refers to a different "
                "value in this function.",
            )
        return self.dialect.Name(id=name, location=location)

    def _added_closure_var_symbols(self, location: concepts.SourceLocation) -> list[Any]:
        return [
            self.dialect.Symbol(
                id=name,
                type=type_translation.from_value(value),
                namespace=dialect_ast_enums.Namespace.CLOSURE,
                location=location,
            )
            for name, value in self._added_closure_vars.items()
        ]
