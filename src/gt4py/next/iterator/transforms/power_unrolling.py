# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import math

from gt4py import eve
from gt4py.next.iterator import ir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms.inline_lambdas import InlineLambdas
from gt4py.next.type_system import type_info


def _integral_exponent(node: ir.Expr) -> int | None:
    """
    Return the value of `node` if it is a literal with an integral value, e.g. `2` or `2.0`.

    >>> _integral_exponent(im.literal_from_value(2.0))
    2
    >>> _integral_exponent(im.literal_from_value(2.5)) is None
    True
    """
    if not isinstance(node, ir.Literal):
        return None
    if type_info.is_integral(node.type):
        return int(node.value)
    if type_info.is_floating_point(node.type):
        value = float(node.value)
        return int(value) if value.is_integer() else None
    return None


def _compute_integer_power_of_two(exp: int) -> int:
    return math.floor(math.log2(exp))


def _unroll(base: ir.Expr, exponent: int) -> ir.Expr:
    if exponent == 1:
        return base

    # Calculate and store powers of two of the base as long as they are smaller than the exponent.
    # Do the same (using the stored values) with the remainder and multiply computed values.
    pow_cur = _compute_integer_power_of_two(exponent)
    pow_max = pow_cur
    remainder = exponent

    # Build target expression
    ret: ir.Expr = im.ref(f"power_{2**pow_max}")
    remainder -= 2**pow_cur
    while remainder > 0:
        pow_cur = _compute_integer_power_of_two(remainder)
        remainder -= 2**pow_cur

        ret = im.multiplies_(ret, f"power_{2**pow_cur}")

    # Nest target expression to avoid multiple redundant evaluations
    for i in range(pow_max, 0, -1):
        ret = im.let(
            f"power_{2**i}",
            im.multiplies_(f"power_{2 ** (i - 1)}", f"power_{2 ** (i - 1)}"),
        )(ret)
    # only resolves the lets whose value is used once, e.g. `power_2` for an exponent of 2 or 3
    ret = InlineLambdas.apply(ret, opcount_preserving=True)

    if isinstance(base, ir.SymRef):
        return InlineLambdas.apply(im.let("power_1", base)(ret), opcount_preserving=True)
    return im.let("power_1", base)(ret)


@dataclasses.dataclass
class PowerUnrolling(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """
    Rewrite `power(base, n)` for an integral literal `1 <= n <= max_unroll` into multiplications.

    The literal may be of integer or floating-point type, e.g. `2` or `2.0`. Both the scalar form
    and the form produced by the frontend for a field `base`, where the exponent is an argument of
    the `as_fieldop`, are rewritten::

        power(x, 3)  ->  x * x * x
        as_fieldop(λ(a, b) → power(·a, ·b), d)(x, 2.0)
            ->  as_fieldop(λ(a) → let power_1 = ·a in power_1 * power_1, d)(x)

    `power(base, 0)` is not rewritten: the literal `1` would need the type of `base`. Negative,
    non-integral and non-literal exponents are not rewritten, neither are exponents above
    `max_unroll` (cost: the result is `O(log2(n))` multiplications).

    The result contains no `power` call, so a single bottom-up traversal is complete.
    """

    PRESERVED_ANNEX_ATTRS = ("domain",)

    max_unroll: int

    @classmethod
    def apply(cls, node: ir.Node, max_unroll: int = 5) -> ir.Node:
        return cls(max_unroll=max_unroll).visit(node)

    def _unrollable_exponent(self, node: ir.Expr) -> int | None:
        exponent = _integral_exponent(node)
        if exponent is not None and 1 <= exponent <= self.max_unroll:
            return exponent
        return None

    def visit_FunCall(self, node: ir.FunCall, **kwargs) -> ir.Expr:
        node = self.generic_visit(node, **kwargs)

        if cpm.is_call_to(node, "power"):
            base, exponent_expr = node.args
            if (exponent := self._unrollable_exponent(exponent_expr)) is not None:
                return _unroll(base, exponent)

        # `as_fieldop(λ(a, b) → power(·a, ·b), *domain)(base, n)`
        if cpm.is_applied_as_fieldop(node) and len(node.args) == 2:
            stencil = node.fun.args[0]
            if (
                isinstance(stencil, ir.Lambda)
                and len(stencil.params) == 2
                and cpm.is_call_to(stencil.expr, "power")
                and all(
                    cpm.is_call_to(arg, "deref") and cpm.is_ref_to(arg.args[0], param.id)
                    for arg, param in zip(stencil.expr.args, stencil.params, strict=True)
                )
                and (exponent := self._unrollable_exponent(node.args[1])) is not None
            ):
                base_param = stencil.params[0]
                new_stencil = im.lambda_(base_param)(_unroll(im.deref(base_param.id), exponent))
                new_node = im.as_fieldop(new_stencil, *node.fun.args[1:])(node.args[0])
                if hasattr(node.annex, "domain"):
                    new_node.annex.domain = node.annex.domain
                return new_node

        return node
