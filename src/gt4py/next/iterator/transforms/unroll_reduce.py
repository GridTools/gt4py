# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
from collections.abc import Iterable, Iterator
from typing import TypeGuard

from gt4py.eve import NodeTranslator, PreserveLocationVisitor
from gt4py.next import common, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.ir_utils.common_pattern_matcher import is_applied_lift
from gt4py.next.type_system import type_specifications as ts


def _is_neighbors(arg: itir.Expr) -> TypeGuard[itir.FunCall]:
    return isinstance(arg, itir.FunCall) and arg.fun == itir.SymRef(id="neighbors")


def _is_neighbors_or_lifted_and_neighbors(arg: itir.Expr) -> TypeGuard[itir.FunCall]:
    return _is_neighbors(arg) or (
        is_applied_lift(arg)
        and any(_is_neighbors_or_lifted_and_neighbors(nested_arg) for nested_arg in arg.args)
    )


def _get_neighbors_args(reduce_args: Iterable[itir.Expr]) -> Iterator[itir.FunCall]:
    flat_reduce_args: list[itir.Expr] = []
    for arg in reduce_args:
        if cpm.is_call_to(arg, "if_"):
            flat_reduce_args.extend(_get_neighbors_args(arg.args[1:3]))
        else:
            flat_reduce_args.append(arg)

    return filter(_is_neighbors_or_lifted_and_neighbors, flat_reduce_args)


def _get_partial_local_dims(
    reduce_args: Iterable[itir.Expr],
) -> Iterable[common.DimensionDefinition]:
    assert all(isinstance(arg.type, ts.ListType) for arg in reduce_args)

    return [
        arg.type.offset_type  # type: ignore[union-attr] # checked in previous lines
        for arg in reduce_args
        if arg.type.offset_type is not None  # type: ignore[union-attr] # checked in previous lines
    ]


def _get_connectivity(
    applied_reduce_node: itir.FunCall,
    offset_provider_type: common.TableTypes,
) -> common.NeighborTableType:
    """Return single connectivity that is compatible with the arguments of the reduce."""
    if not cpm.is_applied_reduce(applied_reduce_node):
        raise ValueError("Expected a call to a 'reduce' object, i.e. 'reduce(...)(...)'.")

    connectivities: list[common.NeighborTableType] = []
    # NOTE: the table of a `neighbors` argument is the one its offset names. Any other list (a
    # sparse field, say) knows only its local dimension, and takes the table over it, which may
    # be keyed by a connectivity sharing it (see `common.connectivity_key_over`).
    neighbors_args = [
        arg
        for arg in applied_reduce_node.args
        if _is_neighbors(arg) and isinstance(arg.args[0], itir.OffsetLiteral)
    ]
    for arg in neighbors_args:
        offset = arg.args[0]
        assert isinstance(offset, itir.OffsetLiteral) and isinstance(offset.value, str)
        conn = common.get_offset_type(offset_provider_type, offset.value)
        assert isinstance(conn, common.NeighborTableType)
        connectivities.append(conn)
    other_args = [
        arg for arg in applied_reduce_node.args if not any(arg is n for n in neighbors_args)
    ]
    for local_dim in _get_partial_local_dims(other_args):
        conn = common.get_offset_type(
            offset_provider_type, common.connectivity_key_over(offset_provider_type, local_dim)
        )
        assert isinstance(conn, common.NeighborTableType)
        connectivities.append(conn)

    if not connectivities:
        raise RuntimeError(
            "Couldn't deduce 'offset_type' in any arguments of 'reduce'. Did you reduce over `make_const_list`s only?"
        )

    if len({(c.max_neighbors, c.has_skip_values) for c in connectivities}) != 1:
        # The condition for this check is required but not sufficient: the actual neighbor tables could still be incompatible.
        raise RuntimeError("Arguments to 'reduce' have incompatible partial shifts.")
    return connectivities[0]


@dataclasses.dataclass(frozen=True)
class UnrollReduce(PreserveLocationVisitor, NodeTranslator):
    # we use one UID generator per instance such that the generated ids are
    # stable across multiple runs (required for caching to properly work)
    uids: utils.IDGeneratorPool = dataclasses.field(repr=False)

    @classmethod
    def apply(
        cls,
        node: itir.Node,
        offset_provider_type: common.TableTypes,
        uids: utils.IDGeneratorPool,
    ) -> itir.Node:
        return cls(uids=uids).visit(node, offset_provider_type=offset_provider_type)

    def _visit_reduce(
        self, node: itir.FunCall, offset_provider_type: common.TableTypes
    ) -> itir.Expr:
        connectivity_type = _get_connectivity(node, offset_provider_type)
        max_neighbors = connectivity_type.max_neighbors
        has_skip_values = connectivity_type.has_skip_values

        acc: str = next(self.uids["_acc"])
        offset: str = next(self.uids["_i"])
        step: str = next(self.uids["_step"])

        assert isinstance(node.fun, itir.FunCall)
        fun, init = node.fun.args

        elems = [im.list_get(offset, arg) for arg in node.args]
        step_fun: itir.Expr = im.call(fun)(acc, *elems)
        if has_skip_values:
            check_arg = next(_get_neighbors_args(node.args))
            offset_tag, it = check_arg.args
            can_deref = im.can_deref(im.shift(offset_tag, offset)(it))
            step_fun = im.if_(can_deref, step_fun, acc)
        step_fun = im.lambda_(acc, offset)(step_fun)
        expr = init
        for i in range(max_neighbors):
            expr = im.call(step)(expr, itir.OffsetLiteral(value=i))
        expr = im.let(step, step_fun)(expr)

        return expr

    def visit_FunCall(self, node: itir.FunCall, **kwargs) -> itir.Expr:
        node = self.generic_visit(node, **kwargs)
        if cpm.is_applied_reduce(node):
            return self._visit_reduce(node, **kwargs)
        return node
