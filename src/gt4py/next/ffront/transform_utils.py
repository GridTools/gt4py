# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any, Iterable, Optional

from gt4py.next import common
from gt4py.next.ffront import fbuiltins
from gt4py.next.ffront.gtcallable import GTCallable


def _get_closure_vars_recursively(closure_vars: dict[str, Any]) -> dict[str, Any]:
    all_closure_vars = dict(closure_vars)
    collisions: set[str] = set()
    for closure_var in closure_vars.values():
        if isinstance(closure_var, GTCallable) and (
            child_closure_vars := closure_var.__gt_closure_vars__()
        ):
            for name, value in _get_closure_vars_recursively(child_closure_vars).items():
                if name not in all_closure_vars:
                    all_closure_vars[name] = value
                # callables are lowered into one namespace and referenced by name, so a name
                # must not stand for two of them anywhere in the call tree
                elif (
                    isinstance(value, GTCallable) or isinstance(all_closure_vars[name], GTCallable)
                ) and all_closure_vars[name] != value:
                    collisions.add(name)
    if collisions:
        raise NotImplementedError(
            "Using closure vars with same name but different value across functions is not "
            f"implemented yet.\nCollisions: '{', '.join(sorted(collisions))}'."
        )
    return all_closure_vars


def _filter_closure_vars_by_type(closure_vars: dict[str, Any], *types: type) -> dict[str, Any]:
    return {name: value for name, value in closure_vars.items() if isinstance(value, types)}


def _deduce_grid_type(
    requested_grid_type: Optional[common.GridType],
    offsets_and_dimensions: Iterable[fbuiltins.FieldOffset | common.Dimension],
) -> common.GridType:
    """
    Derive grid type from actually occurring dimensions and check against optional user request.

    Unstructured grid type is consistent with any kind of offset, cartesian
    is easier to optimize for but only allowed in the absence of unstructured
    dimensions and offsets.
    """

    deduced_grid_type = common.GridType.CARTESIAN
    for o in offsets_and_dimensions:
        if isinstance(o, fbuiltins.FieldOffset) and not fbuiltins.is_cartesian_offset(o):
            deduced_grid_type = common.GridType.UNSTRUCTURED
            break
        if isinstance(o, common.Dimension) and o.kind == common.DimensionKind.LOCAL:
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
