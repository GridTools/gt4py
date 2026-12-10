# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from gt4py import eve
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im, misc
from gt4py.next.iterator.transforms import symbol_ref_utils
from gt4py.next.type_system import type_info, type_specifications as ts, type_translation


def _domain_of_first_leaf(domain: object) -> object:
    while isinstance(domain, tuple):
        domain = domain[0]
    return domain


def _scalar_dtype(type_: ts.TypeSpec) -> ts.ScalarType:
    dtype = type_info.extract_dtype(type_)
    assert isinstance(dtype, ts.ScalarType)
    return dtype


class LowerScanFieldSeed(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """
    Pass the seed of a scan that contains fields as an ordinary argument of its pass.

    For backends that seed a scan with one value for all columns. The seed is read on the first
    level instead, marked by a flag in the carry::

        as_fieldop(scan(λ(acc, a) → f(acc, ·a), fwd, K), d)(seed, a)
        →
        as_fieldop(scan(λ(acc, a, s) → let state = if acc[0] then acc[1] else ·s
                                       in {True, f(state, ·a)}, fwd, K), d)({False, 0}, a, seed)[1]

    where `0` is a zero of the carry type, never read. Seeds without fields are left unchanged.

    Preconditions: the seeds are typed. The rewritten seed is a literal, so the output does not
    match again. Grows each rewritten scan by a constant.
    """

    PRESERVED_ANNEX_ATTRS = ("domain",)

    @classmethod
    def apply(cls, node: itir.Program) -> itir.Program:
        return cls().visit(node)

    def visit_FunCall(self, node: itir.FunCall, **kwargs) -> itir.Expr:
        node = self.generic_visit(node, **kwargs)
        if not (cpm.is_applied_as_fieldop(node) and cpm.is_call_to(node.fun.args[0], "scan")):
            return node
        seed, *args = node.args
        assert isinstance(seed.type, ts.TypeSpec)
        if not any(
            isinstance(t, ts.FieldType) for t in type_info.primitive_constituents(seed.type)
        ):
            return node

        scan_pass, forward, axis = node.fun.args[0].args
        assert isinstance(scan_pass, itir.Lambda)
        carry, *params = (str(p.id) for p in scan_pass.params)
        reserved = {*symbol_ref_utils.collect_symbol_refs(scan_pass), carry, *params}
        seed_param = misc.unique_symbol("__scan_seed", reserved)
        state = misc.unique_symbol("__scan_state", reserved | {seed_param})

        # fresh symbols: the carry changes type and the scan pass's own are typed
        flagged_pass = im.lambda_(carry, *params, seed_param)(
            im.let(
                state,
                im.if_(im.tuple_get(0, carry), im.tuple_get(1, carry), im.deref(seed_param)),
            )(
                im.make_tuple(
                    im.literal_from_value(True),
                    im.call(scan_pass)(state, *params),
                )
            )
        )
        placeholder = type_info.tree_map_type(
            lambda type_: im.literal_from_value(
                type_translation.as_dtype(_scalar_dtype(type_)).scalar_type(0)
            ),
            result_collection_constructor=lambda _, elems: im.make_tuple(*elems),
        )(seed.type)
        flagged_seed = im.make_tuple(im.literal_from_value(False), placeholder)

        flagged_scan = im.as_fieldop(im.scan(flagged_pass, forward, axis), *node.fun.args[1:])(
            flagged_seed, *args, seed
        )
        result = im.tuple_get(1, flagged_scan)
        if hasattr(node.annex, "domain"):
            flagged_scan.annex.domain = (
                _domain_of_first_leaf(node.annex.domain),
                node.annex.domain,
            )
            result.annex.domain = node.annex.domain
        return result


lower_scan_field_seed = LowerScanFieldSeed.apply
