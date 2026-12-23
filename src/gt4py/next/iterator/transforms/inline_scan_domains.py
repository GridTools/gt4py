# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses

from gt4py import eve
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm
from gt4py.next.iterator.transforms import inline_lambdas, symbol_ref_utils


def _scan_domain_refs(node: itir.Node) -> set[str]:
    return {
        ref
        for expr in node.pre_walk_values()
        if cpm.is_applied_scan(expr) and len(expr.fun.args) == 2
        for ref in symbol_ref_utils.collect_symbol_refs(expr.fun.args[1])
    }


@dataclasses.dataclass
class _InlineScanDomains(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """
    Inline the let-bound values that the domain of a scan refers to.

    Domain inference propagates the range of a scan to its inputs, which may be bound outside of
    the `let` that binds a bound of the range. After this pass the domain of a scan only refers
    to symbols that are not let-bound, e.g. program parameters:

        let a = n + 1 in as_fieldop(scan(...), c⟨ K: [a, 10[ ⟩)(x)
        →  as_fieldop(scan(...), c⟨ K: [n + 1, 10[ ⟩)(x)

    The inlined values are scalars or domains, so duplicating them at their other references is
    cheap.
    """

    PRESERVED_ANNEX_ATTRS = ("domain",)

    #: Symbols referenced in the domain of a scan, possibly through an inlined value.
    refs: set[str]

    @classmethod
    def apply(cls, program: itir.Program) -> itir.Program:
        refs = _scan_domain_refs(program)
        if not refs:
            return program
        return cls(refs=refs).visit(program)

    def visit_FunCall(self, node: itir.FunCall) -> itir.Expr:
        # Post-order, so that a value inlined into a scan domain is seen by the enclosing `let`s.
        node = self.generic_visit(node)
        if not cpm.is_let(node):
            return node
        eligible = [param.id in self.refs for param in node.fun.params]
        if not any(eligible):
            return node
        for arg, is_eligible in zip(node.args, eligible, strict=True):
            if is_eligible:
                self.refs |= set(symbol_ref_utils.collect_symbol_refs(arg))
        return inline_lambdas.inline_lambda(node, eligible_params=eligible)


inline_scan_domains = _InlineScanDomains.apply
