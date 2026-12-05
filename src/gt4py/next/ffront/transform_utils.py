# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import collections
from typing import Any, Final, Iterable, Optional

from gt4py import eve
from gt4py.next import common
from gt4py.next.ffront import fbuiltins, field_operator_ast as foast
from gt4py.next.ffront.gtcallable import GTCallable
from gt4py.next.type_system import type_translation


def _get_closure_vars_recursively(closure_vars: dict[str, Any]) -> dict[str, Any]:
    all_closure_vars = collections.ChainMap(closure_vars)

    for closure_var in closure_vars.values():
        if isinstance(closure_var, GTCallable):
            # if the closure ref has closure refs by itself, also add them
            if child_closure_vars := closure_var.__gt_closure_vars__():
                all_child_closure_vars = _get_closure_vars_recursively(child_closure_vars)

                collisions: list[str] = []
                for potential_collision in set(closure_vars) & set(all_child_closure_vars):
                    if (
                        closure_vars[potential_collision]
                        != all_child_closure_vars[potential_collision]
                    ):
                        collisions.append(potential_collision)
                if collisions:
                    raise NotImplementedError(
                        f"Using closure vars with same name but different value "
                        f"across functions is not implemented yet. \n"
                        f"Collisions: '{',  '.join(collisions)}'."
                    )

                all_closure_vars = collections.ChainMap(all_closure_vars, all_child_closure_vars)
    return dict(all_closure_vars)


def _filter_closure_vars_by_type(closure_vars: dict[str, Any], *types: type) -> dict[str, Any]:
    return {name: value for name, value in closure_vars.items() if isinstance(value, types)}


def _deduce_grid_type(
    requested_grid_type: Optional[common.GridType],
    offsets_and_dimensions: Iterable[
        fbuiltins.FieldOffset | type[common.NeighborConnectivity] | common.Dimension
    ],
) -> common.GridType:
    """
    Derive grid type from actually occurring dimensions and check against optional user request.

    Unstructured grid type is consistent with any kind of offset, cartesian
    is easier to optimize for but only allowed in the absence of unstructured
    dimensions and offsets.
    """

    deduced_grid_type = common.GridType.CARTESIAN
    for o in offsets_and_dimensions:
        if isinstance(o, common.ConnectivityMeta) or (
            isinstance(o, fbuiltins.FieldOffset) and not fbuiltins.is_cartesian_offset(o)
        ):
            deduced_grid_type = common.GridType.UNSTRUCTURED
            break
        if isinstance(o, common.DimensionMeta) and o.kind == common.DimensionKind.LOCAL:
            deduced_grid_type = common.GridType.UNSTRUCTURED
            break

    if (
        requested_grid_type == common.GridType.CARTESIAN
        and deduced_grid_type == common.GridType.UNSTRUCTURED
    ):
        raise ValueError(
            "'grid_type == GridType.CARTESIAN' was requested, but unstructured 'FieldOffset' or local 'Dimension' was found."
        )

    return deduced_grid_type if requested_grid_type is None else requested_grid_type


_MISSING: Final = object()


def _python_value(node: foast.Expr) -> Any:
    """The Python object a `Constant`, a namespace `Name` or an attribute chain on them names."""
    match node:
        case foast.Constant():
            return node.value
        case foast.Name(type=type_translation.NamespaceProxy() as proxy):
            return proxy._object
        case foast.Attribute():
            base = _python_value(node.value)
            return _MISSING if base is _MISSING else getattr(base, node.attr, _MISSING)
    return _MISSING


def _connectivity_declarations(
    closure_vars: dict[str, Any], gt_callables: Iterable[GTCallable]
) -> list[type[common.NeighborConnectivity]]:
    """
    The connectivity declarations a program references (ADR 0031).

    Those among its closure variables, and those its field and scan operators reach through an
    attribute of a module or another namespace, like `mesh.V2E`, which is not a closure variable.
    """
    found = list(_filter_closure_vars_by_type(closure_vars, common.ConnectivityMeta).values())
    for gt_callable in gt_callables:
        if (foast_stage := getattr(gt_callable, "foast_stage", None)) is None:
            continue
        for node in eve.walk_values(foast_stage.foast_node).if_isinstance(
            foast.Attribute, foast.Constant
        ):
            if isinstance(value := _python_value(node), common.ConnectivityMeta):
                found.append(value)
    unique: dict[int, type[common.NeighborConnectivity]] = {}
    for declaration in found:
        if declaration is not common.NeighborConnectivity:
            unique.setdefault(id(declaration), declaration)
    return list(unique.values())
