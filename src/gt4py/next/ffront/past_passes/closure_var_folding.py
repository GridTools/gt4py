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

from gt4py.eve import concepts
from gt4py.next import errors
from gt4py.next.ffront import closure_var_folding, program_ast as past
from gt4py.next.type_system import type_translation


@dataclasses.dataclass
class ClosureVarFolding(closure_var_folding.ClosureVarFolding):
    """Replace references to closure variables or their attributes in a program with constants."""

    dialect: ClassVar[types.ModuleType] = past

    def _constant(self, value: Any, location: concepts.SourceLocation) -> past.Constant:
        return past.Constant(
            value=value, type=type_translation.from_value(value), location=location
        )

    def visit_Call(self, node: past.Call, **kwargs: Any) -> past.Call:
        new_node: past.Call = self.generic_visit(node, **kwargs)
        if not isinstance(new_node.func, past.Name):
            raise errors.DSLError(
                node.location, "Functions must be referenced by their name in function calls."
            )
        return new_node

    def visit_Program(self, node: past.Program, **kwargs: Any) -> past.Program:
        new_node: past.Program = self.generic_visit(
            node, current_closure_vars=node.closure_vars, **kwargs
        )
        if not self._added_closure_vars:
            return new_node
        return past.Program(
            id=new_node.id,
            type=new_node.type,
            params=new_node.params,
            body=new_node.body,
            closure_vars=[
                *new_node.closure_vars,
                *self._added_closure_var_symbols(new_node.location),
            ],
            location=new_node.location,
        )
