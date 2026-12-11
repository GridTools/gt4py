# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import types
from typing import Any, ClassVar

import gt4py.next.ffront.field_operator_ast as foast
from gt4py.next.ffront import closure_var_folding
from gt4py.next.type_system import type_translation


@dataclasses.dataclass
class ClosureVarFolding(closure_var_folding.ClosureVarFolding):
    """
    Replace references to closure variables or their attributes with constants.

    Besides the references resolved by `closure_var_folding.ClosureVarFolding`, a
    `FrozenNamespace` or an `Enum` and any of their members become a `Constant`.
    """

    dialect: ClassVar[types.ModuleType] = foast

    @classmethod
    def apply(
        cls,
        node: foast.FunctionDefinition | foast.FieldOperator,
        closure_vars: dict[str, Any],
        constant_closure_var_names: frozenset[str] = frozenset(),
    ) -> foast.FunctionDefinition:
        return super().apply(node, closure_vars, constant_closure_var_names)

    def _fold_other(self, node: Any, value: Any, namespace: Any) -> Any:
        if isinstance(value, type_translation.ConstantPythonNamespaceObject) or isinstance(
            namespace, type_translation.ConstantPythonNamespaceObject
        ):
            return foast.Constant(value=value, location=node.location)
        return node

    def visit_FunctionDefinition(
        self, node: foast.FunctionDefinition, **kwargs: Any
    ) -> foast.FunctionDefinition:
        new_node: foast.FunctionDefinition = self.generic_visit(
            node, current_closure_vars=node.closure_vars, **kwargs
        )
        if not self._added_closure_vars:
            return new_node
        return foast.FunctionDefinition(
            id=new_node.id,
            params=new_node.params,
            body=new_node.body,
            closure_vars=[
                *new_node.closure_vars,
                *self._added_closure_var_symbols(new_node.location),
            ],
            type=new_node.type,
            location=new_node.location,
        )
