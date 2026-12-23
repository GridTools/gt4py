# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

# TODO(SF-N): test scan operator

from typing import Iterable, Literal, Optional

import numpy as np
import pytest

from gt4py import eve
from gt4py.next import common, constructors, utils
from gt4py.next.common import Dimension
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    domain_utils,
    ir_makers as im,
)
from gt4py.next.iterator.transforms import concat_where, infer_domain
from gt4py.next.iterator.transforms.constant_folding import ConstantFolding
from gt4py.next.type_system import type_specifications as ts
from next_tests.integration_tests.cases_utils import IDim, JDim, KDim
from next_tests.toy_connectivity import E2VDim, Edge, Vertex


float_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
float_i_field = ts.FieldType(dims=[IDim], dtype=float_type)
float_ij_field = ts.FieldType(dims=[IDim, JDim], dtype=float_type)
tuple_float_i_field = ts.TupleType(
    types=[ts.FieldType(dims=[IDim], dtype=float_type), ts.FieldType(dims=[IDim], dtype=float_type)]
)
Ioff = im.cartesian_offset(IDim, IDim)
Joff = im.cartesian_offset(JDim, JDim)
Koff = im.cartesian_offset(KDim, KDim)


@pytest.fixture
def unstructured_offset_provider():
    return {
        "E2V": constructors.as_connectivity(
            domain={Edge: 1, E2VDim: 2},
            codomain=Vertex,
            data=np.array([[0, 1]], dtype=np.int32),
        )
    }


def premap_field(
    field: itir.Expr, dim: str, offset: int, domain: Optional[itir.FunCall] = None
) -> itir.Expr:
    return im.as_fieldop(im.lambda_("it")(im.deref(im.shift(dim, offset)("it"))), domain)(field)


def setup_test_as_fieldop(
    stencil: itir.Lambda | Literal["deref"],
    domain: itir.FunCall,
    *,
    expected_domains: Optional[
        dict[str, itir.Expr | dict[Dimension, tuple[itir.Expr, itir.Expr]]]
    ] = None,
    refs: Optional[Iterable[str | itir.SymRef | int]] = None,
) -> tuple[itir.FunCall, itir.FunCall]:
    if refs is None:
        assert isinstance(stencil, itir.Lambda)
        refs = [f"in_field{i + 1}" for i in range(0, len(stencil.params))]

    new_refs = []
    for ref in refs:
        if (
            isinstance(ref, str)
            and expected_domains
            and isinstance(expected_domains[ref], domain_utils.SymbolicDomain)
        ):
            new_refs.append(
                im.ref(
                    ref,
                    # use type as given by expected domain dict
                    ts.FieldType(
                        dims=list(expected_domains[ref].keys()),
                        dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64),
                    ),
                )
            )
        else:
            new_refs.append(ref)

    testee = im.as_fieldop(stencil)(*new_refs)
    expected = im.as_fieldop(stencil, domain)(*new_refs)
    return testee, expected


def run_test_program(
    testee: itir.Program,
    expected: itir.Program,
    offset_provider: common.OffsetProvider | None = None,
) -> None:
    actual_program = infer_domain.infer_program(testee, offset_provider=offset_provider or {})

    folded_program = constant_fold_domain_exprs(actual_program)
    assert folded_program == expected


def run_test_expr(
    testee: itir.FunCall,
    expected: itir.FunCall,
    domain: itir.FunCall,
    expected_domains: dict[str, itir.Expr | dict[Dimension, tuple[itir.Expr, itir.Expr]]],
    offset_provider: common.OffsetProvider | None = None,
    symbolic_domain_sizes: Optional[dict[str, str]] = None,
    allow_uninferred: bool = False,
):
    actual_call, actual_domains = infer_domain.infer_expr(
        testee,
        domain_utils.SymbolicDomain.from_expr(domain),
        offset_provider=offset_provider or {},
        symbolic_domain_sizes=symbolic_domain_sizes,
        allow_uninferred=allow_uninferred,
    )
    folded_call = constant_fold_domain_exprs(actual_call)
    folded_domains = constant_fold_accessed_domains(actual_domains) if actual_domains else None

    grid_type = str(domain.fun.id)

    def canonicalize_domain(d):
        if isinstance(d, dict):
            return im.domain(grid_type, d)
        elif isinstance(d, (itir.FunCall, infer_domain.DomainAccessDescriptor)):
            return d
        raise AssertionError()

    expected_domains = {ref: canonicalize_domain(d) for ref, d in expected_domains.items()}

    assert folded_call == expected
    assert folded_domains == expected_domains


class _ConstantFoldDomainsExprs(eve.NodeTranslator):
    def visit_FunCall(self, node: itir.FunCall):
        if cpm.is_call_to(node, ("cartesian_domain", "unstructured_domain")):
            return ConstantFolding.apply(node)
        return self.generic_visit(node)


def constant_fold_domain_exprs(arg: itir.Node) -> itir.Node:
    return _ConstantFoldDomainsExprs().visit(arg)


def constant_fold_accessed_domains(
    domains: infer_domain.AccessedDomains,
) -> infer_domain.AccessedDomains:
    def fold_domain(
        domain: domain_utils.SymbolicDomain | Literal[infer_domain.DomainAccessDescriptor.NEVER],
    ):
        if isinstance(domain, infer_domain.DomainAccessDescriptor):
            return domain
        return constant_fold_domain_exprs(domain.as_expr())

    return {k: utils.tree_map(fold_domain)(v) for k, v in domains.items()}


def translate_domain(
    domain: itir.FunCall,
    shifts: dict[itir.CartesianOffset, int],
) -> domain_utils.SymbolicDomain:
    # the keys are already `CartesianOffset`s (self-describing offsets); only the integer
    # shift distances need to be wrapped into literals
    shift_tuples = [
        (offset, im.ensure_offset_index(distance)) for offset, distance in shifts.items()
    ]

    shift_list = [item for sublist in shift_tuples for item in sublist]

    # cartesian shifts are self-describing (`CartesianOffset`), so no offset provider is needed
    translated_domain_expr = domain_utils.SymbolicDomain.from_expr(domain).translate(
        shift_list, offset_provider={}
    )

    return constant_fold_domain_exprs(translated_domain_expr.as_expr())


def test_forward_difference_x():
    stencil = im.lambda_("arg0")(im.minus(im.deref(im.shift(Ioff, 1)("arg0")), im.deref("arg0")))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected_domains = {"in_field1": {IDim: (0, 12)}}
    testee, expected = setup_test_as_fieldop(stencil, domain, expected_domains=expected_domains)
    run_test_expr(testee, expected, domain, expected_domains)


def test_shift_by_let_bound_literal():
    stencil = im.lambda_("arg0")(
        im.let("i", 1)(im.minus(im.deref(im.shift(Ioff, "i")("arg0")), im.deref("arg0")))
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected_domains = {"in_field1": {IDim: (0, 12)}}
    testee, expected = setup_test_as_fieldop(stencil, domain, expected_domains=expected_domains)
    run_test_expr(testee, expected, domain, expected_domains)


def test_deref():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected_domains = {"in_field": {IDim: (0, 11)}}
    testee, expected = setup_test_as_fieldop(
        "deref", domain, refs=[im.ref("in_field", float_i_field)]
    )
    run_test_expr(testee, expected, domain, expected_domains)


def test_multi_length_shift():
    stencil = im.lambda_("arg0")(
        im.deref(
            im.call(
                im.call("shift")(
                    im.ensure_offset(Ioff),
                    im.ensure_offset_index(1),
                    im.ensure_offset(Ioff),
                    im.ensure_offset_index(2),
                )
            )("arg0")
        )
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected_domains = {"in_field1": {IDim: (3, 14)}}
    testee, expected = setup_test_as_fieldop(stencil, domain, expected_domains=expected_domains)
    run_test_expr(testee, expected, domain, expected_domains)


def test_unstructured_shift(unstructured_offset_provider):
    stencil = im.lambda_("arg0")(im.deref(im.shift("E2V", 1)("arg0")))
    domain = im.domain(common.GridType.UNSTRUCTURED, {Edge: (0, 1)})
    accessed_vertex = unstructured_offset_provider["E2V"].ndarray[0, 1]
    expected_domains = {"in_field1": {Vertex: (accessed_vertex, accessed_vertex + np.int32(1))}}

    testee, expected = setup_test_as_fieldop(stencil, domain, expected_domains=expected_domains)
    run_test_expr(testee, expected, domain, expected_domains, unstructured_offset_provider)


def test_laplace():
    stencil = im.lambda_("arg0")(
        im.plus(
            im.plus(
                im.plus(
                    im.plus(
                        im.multiplies_(-4.0, im.deref("arg0")),
                        im.deref(im.shift(Ioff, 1)("arg0")),
                    ),
                    im.deref(im.shift(Joff, 1)("arg0")),
                ),
                im.deref(im.shift(Ioff, -1)("arg0")),
            ),
            im.deref(im.shift(Joff, -1)("arg0")),
        )
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11), JDim: (0, 7)})
    expected_domains = {"in_field1": {IDim: (-1, 12), JDim: (-1, 8)}}

    testee, expected = setup_test_as_fieldop(stencil, domain, expected_domains=expected_domains)
    run_test_expr(testee, expected, domain, expected_domains)


def test_shift_x_y_two_inputs():
    stencil = im.lambda_("arg0", "arg1")(
        im.plus(
            im.deref(im.shift(Ioff, -1)("arg0")),
            im.deref(im.shift(Joff, 1)("arg1")),
        )
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11), JDim: (0, 7)})
    expected_domains = {
        "in_field1": {IDim: (-1, 10), JDim: (0, 7)},
        "in_field2": {IDim: (0, 11), JDim: (1, 8)},
    }
    testee, expected = setup_test_as_fieldop(stencil, domain, expected_domains=expected_domains)
    run_test_expr(testee, expected, domain, expected_domains)


def test_shift_x_y_two_inputs_literal():
    stencil = im.lambda_("arg0", "arg1")(
        im.plus(
            im.deref(im.shift(Ioff, -1)("arg0")),
            im.deref(im.shift(Joff, 1)("arg1")),
        )
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11), JDim: (0, 7)})
    expected_domains = {
        "in_field1": {IDim: (-1, 10), JDim: (0, 7)},
    }
    testee, expected = setup_test_as_fieldop(
        stencil,
        domain,
        refs=(im.ref("in_field1", float_ij_field), 2.0),
    )
    run_test_expr(testee, expected, domain, expected_domains)


def test_shift_x_y_z_three_inputs():
    stencil = im.lambda_("arg0", "arg1", "arg2")(
        im.plus(
            im.plus(
                im.deref(im.shift(Ioff, 1)("arg0")),
                im.deref(im.shift(Joff, 1)("arg1")),
            ),
            im.deref(im.shift(Koff, -1)("arg2")),
        )
    )
    domain_dict = {IDim: (0, 11), JDim: (0, 7), KDim: (0, 3)}
    expected_domains = {
        "in_field1": {IDim: (1, 12), JDim: (0, 7), KDim: (0, 3)},
        "in_field2": {IDim: (0, 11), JDim: (1, 8), KDim: (0, 3)},
        "in_field3": {IDim: (0, 11), JDim: (0, 7), KDim: (-1, 2)},
    }
    testee, expected = setup_test_as_fieldop(
        stencil,
        im.domain(common.GridType.CARTESIAN, domain_dict),
        expected_domains=expected_domains,
    )
    run_test_expr(
        testee,
        expected,
        im.domain(common.GridType.CARTESIAN, domain_dict),
        expected_domains,
    )


def test_two_params_same_arg():
    stencil = im.lambda_("arg0", "arg1")(
        im.plus(
            im.deref("arg0"),
            im.deref(im.shift(Ioff, 1)("arg1")),
        )
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected_domains = {
        "in_field": {IDim: (0, 12)},
    }
    testee, expected = setup_test_as_fieldop(
        stencil, domain, refs=[im.ref("in_field", float_i_field), im.ref("in_field", float_i_field)]
    )
    run_test_expr(testee, expected, domain, expected_domains)


def test_nested_stencils():
    inner_stencil = im.lambda_("arg0_tmp", "arg1_tmp")(
        im.plus(
            im.deref(im.shift(Ioff, 1)("arg0_tmp")),
            im.deref(im.shift(Joff, -1)("arg1_tmp")),
        )
    )
    stencil = im.lambda_("arg0", "arg1")(
        im.plus(
            im.deref(im.shift(Ioff, 1)("arg0")),
            im.deref(im.shift(Joff, -1)("arg1")),
        )
    )
    tmp = im.as_fieldop(inner_stencil)(
        im.ref("in_field1", float_ij_field), im.ref("in_field2", float_ij_field)
    )
    testee = im.as_fieldop(stencil)(im.ref("in_field1", float_ij_field), tmp)

    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11), JDim: (0, 7)})
    domain_inner = translate_domain(domain, {Ioff: 0, Joff: -1})

    expected_inner = im.as_fieldop(inner_stencil, domain_inner)(
        im.ref("in_field1", float_ij_field), im.ref("in_field2", float_ij_field)
    )
    expected = im.as_fieldop(stencil, domain)(im.ref("in_field1", float_ij_field), expected_inner)

    expected_domains = {
        "in_field1": im.domain(common.GridType.CARTESIAN, {IDim: (1, 12), JDim: (-1, 7)}),
        "in_field2": translate_domain(domain, {Ioff: 0, Joff: -2}),
    }
    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )
    folded_domains = constant_fold_accessed_domains(actual_domains)
    folded_call = constant_fold_domain_exprs(actual_call)
    assert folded_call == expected
    assert folded_domains == expected_domains


@pytest.mark.parametrize("iterations", [3, 5])
def test_nested_stencils_n_times(iterations):
    stencil = im.lambda_("arg0", "arg1")(
        im.plus(
            im.deref(im.shift(Ioff, 1)("arg0")),
            im.deref(im.shift(Joff, 1)("arg1")),
        )
    )
    assert iterations >= 2

    domain = im.domain(
        common.GridType.CARTESIAN, {IDim: (0, 11), JDim: (iterations - 1, 7 + iterations - 1)}
    )
    testee = im.as_fieldop(stencil)(
        im.ref("in_field1", float_ij_field), im.ref("in_field2", float_ij_field)
    )
    expected = im.as_fieldop(stencil, domain)(
        im.ref("in_field1", float_ij_field), im.ref("in_field2", float_ij_field)
    )

    for n in range(1, iterations):
        domain = im.domain(
            common.GridType.CARTESIAN,
            {IDim: (0, 11), JDim: (iterations - 1 - n, 7 + iterations - 1 - n)},
        )
        testee = im.as_fieldop(stencil)(im.ref("in_field1", float_ij_field), testee)
        expected = im.as_fieldop(stencil, domain)(im.ref("in_field1", float_ij_field), expected)

    testee = testee

    expected_domains = {
        "in_field1": im.domain(
            common.GridType.CARTESIAN, {IDim: (1, 12), JDim: (0, 7 + iterations - 1)}
        ),
        "in_field2": im.domain(
            common.GridType.CARTESIAN, {IDim: (0, 11), JDim: (iterations, 7 + iterations)}
        ),
    }

    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    folded_domains = constant_fold_accessed_domains(actual_domains)
    folded_call = constant_fold_domain_exprs(actual_call)
    assert folded_call == expected
    assert folded_domains == expected_domains


def test_unused_input():
    stencil = im.lambda_("arg0", "arg1")(im.deref("arg0"))

    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected_domains = {
        "in_field1": {IDim: (0, 11)},
        "in_field2": infer_domain.DomainAccessDescriptor.NEVER,
    }
    testee, expected = setup_test_as_fieldop(
        stencil,
        domain,
        refs=[im.ref("in_field1", float_i_field), im.ref("in_field2", float_i_field)],
    )
    run_test_expr(testee, expected, domain, expected_domains)


def test_let_unused_field():
    testee = im.let("a", "c")(im.ref("b", float_i_field))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.let("a", "c")(im.ref("b", float_i_field))
    expected_domains = {"b": {IDim: (0, 11)}, "c": infer_domain.DomainAccessDescriptor.NEVER}

    run_test_expr(testee, expected, domain, expected_domains)


def test_program():
    stencil = im.lambda_("arg0")(im.minus(im.deref(im.shift(Ioff, 1)("arg0")), im.deref("arg0")))

    applied_as_fieldop_tmp = im.as_fieldop(stencil)(im.ref("in_field", float_i_field))
    applied_as_fieldop = im.as_fieldop(stencil)(im.ref("tmp", float_i_field))

    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_tmp = im.domain(common.GridType.CARTESIAN, {IDim: (0, 12)})

    params = [im.sym(name, float_i_field) for name in ["in_field", "out_field"]]

    testee = itir.Program(
        id="forward_diff_with_tmp",
        function_definitions=[],
        params=params,
        declarations=[itir.Temporary(id="tmp", domain=domain_tmp, dtype=float_type)],
        body=[
            itir.SetAt(expr=applied_as_fieldop_tmp, domain=domain_tmp, target=im.ref("tmp")),
            itir.SetAt(expr=applied_as_fieldop, domain=domain, target=im.ref("out_field")),
        ],
    )

    expected_expr_tmp = im.as_fieldop(stencil, domain_tmp)(im.ref("in_field", float_i_field))
    expected_epxr = im.as_fieldop(stencil, domain)(im.ref("tmp", float_i_field))

    expected = itir.Program(
        id="forward_diff_with_tmp",
        function_definitions=[],
        params=params,
        declarations=[itir.Temporary(id="tmp", domain=domain_tmp, dtype=float_type)],
        body=[
            itir.SetAt(expr=expected_expr_tmp, domain=domain_tmp, target=im.ref("tmp")),
            itir.SetAt(expr=expected_epxr, domain=domain, target=im.ref("out_field")),
        ],
    )

    run_test_program(testee, expected)


def test_program_make_tuple():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    params = [im.sym("in_field", float_i_field), im.sym("out_field", tuple_float_i_field)]

    testee = itir.Program(
        id="make_tuple_prog",
        function_definitions=[],
        params=params,
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.make_tuple(
                    im.as_fieldop("deref")(im.ref("in_field", float_i_field)),
                    im.ref("in_field", float_i_field),
                ),
                domain=domain,
                target=im.ref("out_field"),
            ),
        ],
    )

    expected = itir.Program(
        id="make_tuple_prog",
        function_definitions=[],
        params=params,
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.make_tuple(
                    im.as_fieldop("deref", domain)(im.ref("in_field", float_i_field)),
                    im.ref("in_field", float_i_field),
                ),
                domain=domain,
                target=im.ref("out_field"),
            ),
        ],
    )

    run_test_program(testee, expected)


def test_cond():
    stencil1 = im.lambda_("arg0")(im.minus(im.deref(im.shift(Ioff, 1)("arg0")), im.deref("arg0")))
    field_1 = im.as_fieldop(stencil1)(im.ref("in_field1", float_i_field))
    tmp_stencil2 = im.lambda_("arg0_tmp", "arg1_tmp")(
        im.plus(
            im.deref(im.shift(Ioff, 1)("arg0_tmp")),
            im.deref(im.shift(Ioff, -1)("arg1_tmp")),
        )
    )
    stencil2 = im.lambda_("arg0", "arg1")(
        im.plus(
            im.deref(im.shift(Ioff, 1)("arg0")),
            im.deref(im.shift(Ioff, -1)("arg1")),
        )
    )
    tmp2 = im.as_fieldop(tmp_stencil2)(
        im.ref("in_field1", float_i_field), im.ref("in_field2", float_i_field)
    )
    field_2 = im.as_fieldop(stencil2)(im.ref("in_field2", float_i_field), tmp2)

    cond = im.deref("cond_")

    testee = im.if_(cond, field_1, field_2)

    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_tmp = translate_domain(domain, {Ioff: -1})
    expected_domains_dict = {"in_field1": {IDim: (0, 12)}, "in_field2": {IDim: (-2, 12)}}
    expected_tmp2 = im.as_fieldop(tmp_stencil2, domain_tmp)(
        im.ref("in_field1", float_i_field), im.ref("in_field2", float_i_field)
    )
    expected_field_1 = im.as_fieldop(stencil1, domain)(im.ref("in_field1", float_i_field))
    expected_field_2 = im.as_fieldop(stencil2, domain)(
        im.ref("in_field2", float_i_field), expected_tmp2
    )

    expected = im.if_(cond, expected_field_1, expected_field_2)

    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    folded_domains = constant_fold_accessed_domains(actual_domains)
    expected_domains = {
        ref: im.domain(common.GridType.CARTESIAN, d) for ref, d in expected_domains_dict.items()
    }
    folded_call = constant_fold_domain_exprs(actual_call)
    assert folded_call == expected
    assert folded_domains == expected_domains


def test_let_scalar_expr():
    testee = im.let("a", 1)(
        im.op_as_fieldop(im.plus)(im.ref("a", float_i_field), im.ref("b", float_i_field))
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.let("a", 1)(
        im.op_as_fieldop(im.plus, domain)(im.ref("a", float_i_field), im.ref("b", float_i_field))
    )
    expected_domains = {"b": {IDim: (0, 11)}}

    run_test_expr(testee, expected, domain, expected_domains)


def test_simple_let():
    testee = im.let("a", premap_field(im.ref("in_field", float_i_field), Ioff, 1))("a")
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.let("a", premap_field(im.ref("in_field", float_i_field), Ioff, 1, domain))("a")

    expected_domains = {"in_field": translate_domain(domain, {Ioff: 1})}
    run_test_expr(testee, expected, domain, expected_domains)


def test_simple_let2():
    testee = im.let("a", im.ref("in_field", float_i_field))(premap_field("a", Ioff, 1))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.let("a", im.ref("in_field", float_i_field))(
        premap_field(im.ref("a", float_i_field), Ioff, 1, domain)
    )

    expected_domains = {"in_field": translate_domain(domain, {Ioff: 1})}
    run_test_expr(testee, expected, domain, expected_domains)


def test_let():
    testee = im.let(
        "a",
        premap_field(im.ref("in_field", float_i_field), Ioff, 1),
    )(premap_field("a", Ioff, 1))
    testee2 = premap_field(premap_field(im.ref("in_field", float_i_field), Ioff, 1), Ioff, 1)
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_a = translate_domain(domain, {Ioff: 1})
    expected = im.let(
        "a",
        premap_field(im.ref("in_field", float_i_field), Ioff, 1, domain_a),
    )(premap_field("a", Ioff, 1, domain))
    expected2 = premap_field(
        premap_field(im.ref("in_field", float_i_field), Ioff, 1, domain_a), Ioff, 1, domain
    )
    expected_domains = {"in_field": translate_domain(domain, {Ioff: 2})}
    run_test_expr(testee, expected, domain, expected_domains)

    expected_domains_sym = {"in_field": translate_domain(domain, {Ioff: 2})}
    actual_call2, actual_domains2 = infer_domain.infer_expr(
        testee2, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )
    folded_domains2 = constant_fold_accessed_domains(actual_domains2)
    folded_call2 = constant_fold_domain_exprs(actual_call2)
    assert folded_call2 == expected2
    assert expected_domains_sym == folded_domains2


def test_let_two_inputs():
    multiply_stencil = im.lambda_("it1", "it2")(im.multiplies_(im.deref("it1"), im.deref("it2")))

    testee = im.let(
        ("inner1", premap_field(im.ref("in_field1", float_i_field), Ioff, 1)),
        ("inner2", premap_field(im.ref("in_field2", float_i_field), Ioff, -1)),
    )(im.as_fieldop(multiply_stencil)("inner1", "inner2"))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_p1 = translate_domain(domain, {Ioff: 1})
    domain_m1 = translate_domain(domain, {Ioff: -1})
    expected = im.let(
        ("inner1", premap_field(im.ref("in_field1", float_i_field), Ioff, 1, domain)),
        ("inner2", premap_field(im.ref("in_field2", float_i_field), Ioff, -1, domain)),
    )(im.as_fieldop(multiply_stencil, domain)("inner1", "inner2"))
    expected_domains = {
        "in_field1": domain_p1,
        "in_field2": domain_m1,
    }
    run_test_expr(testee, expected, domain, expected_domains)


def test_nested_let_in_body():
    testee = im.let("inner1", premap_field(im.ref("outer", float_i_field), Ioff, 1))(
        im.let("inner2", premap_field(im.ref("inner1", float_i_field), Ioff, 1))(
            premap_field(im.ref("inner2", float_i_field), Ioff, 1)
        )
    )

    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_p1 = translate_domain(domain, {Ioff: 1})
    domain_p2 = translate_domain(domain, {Ioff: 2})
    domain_p3 = translate_domain(domain, {Ioff: 3})

    expected = im.let(
        "inner1",
        premap_field(im.ref("outer", float_i_field), Ioff, 1, domain_p2),
    )(
        im.let("inner2", premap_field(im.ref("inner1", float_i_field), Ioff, 1, domain_p1))(
            premap_field(im.ref("inner2", float_i_field), Ioff, 1, domain)
        )
    )
    expected_domains = {"outer": domain_p3}
    run_test_expr(testee, expected, domain, expected_domains)


def test_nested_let_arg():
    testee = im.let("a", im.ref("in_field", float_i_field))(
        im.as_fieldop(
            im.lambda_("it1", "it2")(
                im.multiplies_(im.deref("it1"), im.deref(im.shift(Ioff, 1)("it2")))
            )
        )(im.ref("a", float_i_field), im.ref("in_field", float_i_field))
    )

    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})

    expected = im.let("a", im.ref("in_field", float_i_field))(
        im.as_fieldop(
            im.lambda_("it1", "it2")(
                im.multiplies_(im.deref("it1"), im.deref(im.shift(Ioff, 1)("it2")))
            ),
            domain,
        )(im.ref("a", float_i_field), im.ref("in_field", float_i_field))
    )
    expected_domains = {"in_field": {IDim: (0, 12)}}
    run_test_expr(testee, expected, domain, expected_domains)


def test_nested_let_arg_shadowed():
    testee = im.let("a", premap_field(im.ref("in_field", float_i_field), Ioff, 3))(
        im.let("a", premap_field(im.ref("a", float_i_field), Ioff, 2))(
            premap_field(im.ref("a", float_i_field), Ioff, 1)
        )
    )

    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_p1 = translate_domain(domain, {Ioff: 1})
    domain_p3 = translate_domain(domain, {Ioff: 3})
    domain_p6 = translate_domain(domain, {Ioff: 6})

    expected = im.let(
        "a",
        premap_field(im.ref("in_field", float_i_field), Ioff, 3, domain_p3),
    )(
        im.let("a", premap_field(im.ref("a", float_i_field), Ioff, 2, domain_p1))(
            premap_field(im.ref("a", float_i_field), Ioff, 1, domain)
        )
    )
    expected_domains = {"in_field": domain_p6}
    run_test_expr(testee, expected, domain, expected_domains)


def test_nested_let_arg_shadowed2():
    # test that if we shadow `in_field1` its accessed domain is not affected by the accesses
    # on the shadowed field
    testee = im.as_fieldop(
        im.lambda_("it1", "it2")(im.multiplies_(im.deref("it1"), im.deref("it2")))
    )(
        premap_field(
            im.ref("in_field1", float_i_field), Ioff, 1
        ),  # only here we access `in_field1`
        im.let("in_field1", im.ref("in_field2", float_i_field))(
            im.ref("in_field1", float_i_field)
        ),  # here we actually access `in_field2`
    )

    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_p1 = translate_domain(domain, {Ioff: 1})

    expected = im.as_fieldop(
        im.lambda_("it1", "it2")(im.multiplies_(im.deref("it1"), im.deref("it2"))), domain
    )(
        premap_field(im.ref("in_field1", float_i_field), Ioff, 1, domain),
        im.let("in_field1", im.ref("in_field2", float_i_field))(im.ref("in_field1", float_i_field)),
    )
    expected_domains = {"in_field1": domain_p1, "in_field2": domain}
    run_test_expr(testee, expected, domain, expected_domains)


def test_double_nested_let_fun_expr():
    testee = im.let("inner1", premap_field(im.ref("outer", float_i_field), Ioff, 1))(
        im.let("inner2", premap_field(im.ref("inner1", float_i_field), Ioff, -1))(
            im.let("inner3", premap_field(im.ref("inner2", float_i_field), Ioff, -1))(
                premap_field("inner3", Ioff, 3)
            )
        )
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_p1 = translate_domain(domain, {Ioff: 1})
    domain_p2 = translate_domain(domain, {Ioff: 2})
    domain_p3 = translate_domain(domain, {Ioff: 3})

    expected = im.let("inner1", premap_field(im.ref("outer", float_i_field), Ioff, 1, domain_p1))(
        im.let("inner2", premap_field(im.ref("inner1", float_i_field), Ioff, -1, domain_p2))(
            im.let("inner3", premap_field(im.ref("inner2", float_i_field), Ioff, -1, domain_p3))(
                premap_field(im.ref("inner3", float_i_field), Ioff, 3, domain)
            )
        )
    )

    expected_domains = {"outer": domain_p2}

    run_test_expr(testee, expected, domain, expected_domains)


def test_nested_let_args():
    testee = im.let(
        "inner",
        im.let("inner_arg", premap_field(im.ref("outer", float_i_field), Ioff, 1))(
            premap_field(im.ref("inner_arg", float_i_field), Ioff, -1)
        ),
    )(premap_field(im.ref("inner", float_i_field), Ioff, -1))

    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_m1 = translate_domain(domain, {Ioff: -1})
    domain_m2 = translate_domain(domain, {Ioff: -2})

    expected = im.let(
        "inner",
        im.let("inner_arg", premap_field(im.ref("outer", float_i_field), Ioff, 1, domain_m2))(
            premap_field(im.ref("inner_arg", float_i_field), Ioff, -1, domain_m1)
        ),
    )(premap_field(im.ref("inner", float_i_field), Ioff, -1, domain))

    expected_domains = {"outer": domain_m1}

    run_test_expr(testee, expected, domain, expected_domains)


def test_program_let():
    stencil_tmp = im.lambda_("arg0")(
        im.minus(im.deref(im.shift(Ioff, -1)("arg0")), im.deref("arg0"))
    )
    let_tmp = im.let("inner", premap_field(im.ref("outer", float_i_field), Ioff, -1))(
        premap_field(im.ref("inner", float_i_field), Ioff, -1)
    )
    as_fieldop = im.as_fieldop(stencil_tmp)(im.ref("tmp", float_i_field))

    domain_lm2_rm1 = im.domain(common.GridType.CARTESIAN, {IDim: (-2, 10)})
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_lm1 = im.domain(common.GridType.CARTESIAN, {IDim: (-1, 11)})

    params = [im.sym(name, float_i_field) for name in ["in_field", "out_field", "outer"]]

    testee = itir.Program(
        id="forward_diff_with_tmp",
        function_definitions=[],
        params=params,
        declarations=[itir.Temporary(id="tmp", domain=domain_lm1, dtype=float_type)],
        body=[
            itir.SetAt(expr=let_tmp, domain=domain_lm1, target=im.ref("tmp")),
            itir.SetAt(expr=as_fieldop, domain=domain, target=im.ref("out_field")),
        ],
    )

    expected_let = im.let(
        "inner", premap_field(im.ref("outer", float_i_field), Ioff, -1, domain_lm2_rm1)
    )(premap_field(im.ref("inner", float_i_field), Ioff, -1, domain_lm1))
    expected_as_fieldop = im.as_fieldop(stencil_tmp, domain)(im.ref("tmp", float_i_field))

    expected = itir.Program(
        id="forward_diff_with_tmp",
        function_definitions=[],
        params=params,
        declarations=[itir.Temporary(id="tmp", domain=domain_lm1, dtype=float_type)],
        body=[
            itir.SetAt(expr=expected_let, domain=domain_lm1, target=im.ref("tmp")),
            itir.SetAt(expr=expected_as_fieldop, domain=domain, target=im.ref("out_field")),
        ],
    )

    run_test_program(testee, expected)


def test_make_tuple():
    testee = im.make_tuple(
        im.as_fieldop("deref")(im.ref("in_field1", float_i_field)),
        im.as_fieldop("deref")(im.ref("in_field2", float_i_field)),
    )
    domain1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain2 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 13)})
    expected = im.make_tuple(
        im.as_fieldop("deref", domain1)(im.ref("in_field1", float_i_field)),
        im.as_fieldop("deref", domain2)(im.ref("in_field2", float_i_field)),
    )
    expected_domains_dict = {"in_field1": {IDim: (0, 11)}, "in_field2": {IDim: (0, 13)}}
    expected_domains = {
        ref: im.domain(common.GridType.CARTESIAN, d) for ref, d in expected_domains_dict.items()
    }

    actual, actual_domains = infer_domain.infer_expr(
        testee,
        (
            domain_utils.SymbolicDomain.from_expr(domain1),
            domain_utils.SymbolicDomain.from_expr(domain2),
        ),
        offset_provider={},
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_tuple_get_1_make_tuple():
    testee = im.tuple_get(
        1,
        im.make_tuple(
            im.ref("a", float_i_field), im.ref("b", float_i_field), im.ref("c", float_i_field)
        ),
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.tuple_get(
        1,
        im.make_tuple(
            im.ref("a", float_i_field), im.ref("b", float_i_field), im.ref("c", float_i_field)
        ),
    )
    expected_domains = {
        "a": infer_domain.DomainAccessDescriptor.NEVER,
        "b": im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)}),
        "c": infer_domain.DomainAccessDescriptor.NEVER,
    }

    actual, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_tuple_get_1_nested_make_tuple():
    testee = im.tuple_get(
        1,
        im.make_tuple(
            im.ref("a", float_i_field),
            im.make_tuple(im.ref("b", float_i_field), im.ref("c", float_i_field)),
        ),
    )
    domain1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain2 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 12)})
    expected = im.tuple_get(
        1,
        im.make_tuple(
            im.ref("a", float_i_field),
            im.make_tuple(im.ref("b", float_i_field), im.ref("c", float_i_field)),
        ),
    )
    expected_domains = {"a": infer_domain.DomainAccessDescriptor.NEVER, "b": domain1, "c": domain2}

    actual, actual_domains = infer_domain.infer_expr(
        testee,
        (
            domain_utils.SymbolicDomain.from_expr(domain1),
            domain_utils.SymbolicDomain.from_expr(domain2),
        ),
        offset_provider={},
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_tuple_get_let_arg_make_tuple():
    testee = im.tuple_get(
        1,
        im.let("a", im.make_tuple(im.ref("b", float_i_field), im.ref("c", float_i_field)))(
            im.ref("d", tuple_float_i_field)
        ),
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.tuple_get(
        1,
        im.let("a", im.make_tuple(im.ref("b", float_i_field), im.ref("c", float_i_field)))(
            im.ref("d", tuple_float_i_field)
        ),
    )
    expected_domains = {
        "b": infer_domain.DomainAccessDescriptor.NEVER,
        "c": infer_domain.DomainAccessDescriptor.NEVER,
        "d": (infer_domain.DomainAccessDescriptor.NEVER, domain),
    }

    actual, actual_domains = infer_domain.infer_expr(
        testee,
        domain_utils.SymbolicDomain.from_expr(
            im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
        ),
        offset_provider={},
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_tuple_get_let_make_tuple():
    testee = im.tuple_get(
        1, im.let("a", "b")(im.make_tuple(im.ref("c", float_i_field), im.ref("d", float_i_field)))
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.tuple_get(
        1, im.let("a", "b")(im.make_tuple(im.ref("c", float_i_field), im.ref("d", float_i_field)))
    )
    expected_domains = {
        "c": infer_domain.DomainAccessDescriptor.NEVER,
        "d": domain,
        "b": infer_domain.DomainAccessDescriptor.NEVER,
    }

    actual, actual_domains = infer_domain.infer_expr(
        testee,
        domain_utils.SymbolicDomain.from_expr(domain),
        offset_provider={},
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_nested_make_tuple():
    testee = im.make_tuple(
        im.make_tuple(im.ref("a", float_i_field), im.ref("b", tuple_float_i_field)),
        im.ref("c", float_i_field),
    )
    domain1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain2_1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 12)})
    domain2_2 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 13)})
    domain3 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 14)})
    expected = im.make_tuple(
        im.make_tuple(im.ref("a", float_i_field), im.ref("b", tuple_float_i_field)),
        im.ref("c", float_i_field),
    )
    expected_domains = {"a": domain1, "b": (domain2_1, domain2_2), "c": domain3}

    actual, actual_domains = infer_domain.infer_expr(
        testee,
        (
            (
                domain_utils.SymbolicDomain.from_expr(domain1),
                (
                    domain_utils.SymbolicDomain.from_expr(domain2_1),
                    domain_utils.SymbolicDomain.from_expr(domain2_2),
                ),
            ),
            domain_utils.SymbolicDomain.from_expr(domain3),
        ),
        offset_provider={},
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_tuple_get_1():
    testee = im.tuple_get(1, im.ref("a", tuple_float_i_field))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.tuple_get(1, im.ref("a", tuple_float_i_field))
    expected_domains = {"a": (infer_domain.DomainAccessDescriptor.NEVER, domain)}

    actual, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_domain_tuple():
    testee = im.ref("a", tuple_float_i_field)
    domain1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain2 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 12)})
    expected = im.ref("a", tuple_float_i_field)
    expected_domains = {"a": (domain1, domain2)}

    actual, actual_domains = infer_domain.infer_expr(
        testee,
        (
            domain_utils.SymbolicDomain.from_expr(domain1),
            domain_utils.SymbolicDomain.from_expr(domain2),
        ),
        offset_provider={},
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_as_fieldop_tuple_get():
    testee = im.op_as_fieldop(im.plus)(
        im.tuple_get(0, im.ref("a", tuple_float_i_field)),
        im.tuple_get(1, im.ref("a", tuple_float_i_field)),
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.op_as_fieldop(im.plus, domain)(
        im.tuple_get(0, im.ref("a", tuple_float_i_field)),
        im.tuple_get(1, im.ref("a", tuple_float_i_field)),
    )
    expected_domains = {"a": (domain, domain)}

    actual, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_make_tuple_2tuple_get():
    testee = im.make_tuple(
        im.tuple_get(0, im.ref("a", tuple_float_i_field)),
        im.tuple_get(1, im.ref("a", tuple_float_i_field)),
    )
    domain1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain2 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.make_tuple(
        im.tuple_get(0, im.ref("a", tuple_float_i_field)),
        im.tuple_get(1, im.ref("a", tuple_float_i_field)),
    )
    expected_domains = {"a": (domain1, domain2)}

    actual, actual_domains = infer_domain.infer_expr(
        testee,
        (
            domain_utils.SymbolicDomain.from_expr(domain1),
            domain_utils.SymbolicDomain.from_expr(domain2),
        ),
        offset_provider={},
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_make_tuple_non_tuple_domain():
    testee = im.make_tuple(
        im.as_fieldop("deref")(im.ref("in_field1", float_i_field)),
        im.as_fieldop("deref")(im.ref("in_field2", float_i_field)),
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})

    expected = im.make_tuple(
        im.as_fieldop("deref", domain)("in_field1"),
        im.as_fieldop("deref", domain)(im.ref("in_field2", float_i_field)),
    )
    expected_domains = {"in_field1": domain, "in_field2": domain}

    actual, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    assert expected == actual
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_arithmetic_builtin():
    testee = im.plus(im.ref("alpha"), im.ref("beta", float_i_field))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    expected = im.plus(im.ref("alpha"), im.ref("beta", float_i_field))
    expected_domains = {}

    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )
    folded_call = constant_fold_domain_exprs(actual_call)

    assert folded_call == expected
    assert actual_domains == expected_domains


def test_scan():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    testee = im.as_fieldop(
        im.scan(im.lambda_("init", "it")(im.deref(im.shift(Ioff, 1)("it"))), True, 0.0, KDim)
    )(im.ref("a", float_i_field))
    expected = im.as_fieldop(
        im.scan(im.lambda_("init", "it")(im.deref(im.shift(Ioff, 1)("it"))), True, 0.0, KDim),
        domain,
    )(im.ref("a", float_i_field))

    run_test_expr(
        testee,
        expected,
        domain,
        {"a": im.domain(common.GridType.CARTESIAN, {IDim: (1, 12)})},
    )


@pytest.mark.parametrize("accessed_range", [(2, 4), (0, 10)])
def test_scan_pinned_vertical_range(accessed_range):
    float_ik_field = ts.FieldType(dims=[IDim, KDim], dtype=float_type)
    stencil = im.scan(im.lambda_("carry", "it")(im.plus("carry", im.deref("it"))), True, 0.0, KDim)
    pinned = im.domain(
        common.GridType.CARTESIAN,
        {IDim: (itir.InfinityLiteral.NEGATIVE, itir.InfinityLiteral.POSITIVE), KDim: (0, 10)},
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: accessed_range})
    testee = im.as_fieldop(stencil, pinned)(im.ref("a", float_ik_field))
    inferred = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (0, 10)})
    expected = im.as_fieldop(stencil, inferred)(im.ref("a", float_ik_field))

    run_test_expr(testee, expected, domain, {"a": inferred})


def _scan_with_pinned_range(
    vertical_range: tuple[itir.Expr | int, itir.Expr | int] = (2, 5),
) -> itir.FunCall:
    float_ik_field = ts.FieldType(dims=[IDim, KDim], dtype=float_type)
    stencil = im.scan(im.lambda_("carry", "it")(im.plus("carry", im.deref("it"))), True, 0.0, KDim)
    pinned = im.domain(
        common.GridType.CARTESIAN,
        {
            IDim: (itir.InfinityLiteral.NEGATIVE, itir.InfinityLiteral.POSITIVE),
            KDim: vertical_range,
        },
    )
    return im.as_fieldop(stencil, pinned)(im.ref("a", float_ik_field))


@pytest.mark.parametrize("accessed_range", [(0, 2), (5, 7)])
def test_scan_access_outside_pinned_vertical_range(accessed_range):
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: accessed_range})

    with pytest.raises(
        ValueError,
        match=rf"KDim.*accessed \[{accessed_range[0]}, {accessed_range[1]}\), "
        r"scan range \[2, 5\)",
    ):
        infer_domain.infer_expr(
            _scan_with_pinned_range(),
            domain_utils.SymbolicDomain.from_expr(domain),
            offset_provider={},
        )


@pytest.mark.parametrize(
    "ranges",
    [
        {IDim: (0, 5), KDim: (6, 6)},
        {IDim: (0, 0), KDim: (5, 7)},
        {IDim: (0, 1), KDim: (0, im.ref("n", ts.ScalarType(kind=ts.ScalarKind.INT32)))},
    ],
)
def test_scan_possibly_empty_access_outside_pinned_vertical_range(ranges):
    domain = im.domain(common.GridType.CARTESIAN, ranges)

    infer_domain.infer_expr(
        _scan_with_pinned_range(),
        domain_utils.SymbolicDomain.from_expr(domain),
        offset_provider={},
    )


def test_scan_access_shifted_outside_pinned_vertical_range():
    shifted = im.as_fieldop(im.lambda_("it")(im.deref(im.shift(Koff, 1)("it"))))(
        _scan_with_pinned_range()
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (1, 5)})

    with pytest.raises(ValueError, match=r"KDim.*accessed \[2, 6\), scan range \[2, 5\)"):
        infer_domain.infer_expr(
            shifted,
            domain_utils.SymbolicDomain.from_expr(domain),
            offset_provider={},
        )


def test_scan_access_clipped_by_concat_where():
    float_ik_field = ts.FieldType(dims=[IDim, KDim], dtype=float_type)
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (0, 5)})
    cond = im.domain(common.GridType.CARTESIAN, {KDim: (2, itir.InfinityLiteral.POSITIVE)})
    testee = im.concat_where(
        cond, _scan_with_pinned_range(), im.as_fieldop("deref")(im.ref("a", float_ik_field))
    )

    actual, _ = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    expected = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (2, 5)})
    assert actual.args[1].fun.args[1] == expected

    lowered = concat_where.transform_to_as_fieldop(actual)
    infer_domain.infer_expr(
        lowered,
        domain_utils.SymbolicDomain.from_expr(domain),
        offset_provider={},
        keep_existing_domains=True,
    )


def test_scan_tuple_access_outside_pinned_vertical_range():
    float_ik_field = ts.FieldType(dims=[IDim, KDim], dtype=float_type)
    stencil = im.scan(
        im.lambda_("carry", "it")(
            im.make_tuple(
                im.plus(im.tuple_get(0, "carry"), im.deref("it")),
                im.plus(im.tuple_get(1, "carry"), im.deref("it")),
            )
        ),
        True,
        im.make_tuple(0.0, 0.0),
        KDim,
    )
    pinned = im.domain(
        common.GridType.CARTESIAN,
        {
            IDim: (itir.InfinityLiteral.NEGATIVE, itir.InfinityLiteral.POSITIVE),
            KDim: (2, 5),
        },
    )
    testee = im.as_fieldop(stencil, pinned)(im.ref("a", float_ik_field))
    inside = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (2, 5)})
    outside = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (5, 7)})

    with pytest.raises(ValueError, match=r"KDim.*accessed \[5, 7\), scan range \[2, 5\)"):
        infer_domain.infer_expr(
            testee,
            (
                domain_utils.SymbolicDomain.from_expr(inside),
                domain_utils.SymbolicDomain.from_expr(outside),
            ),
            offset_provider={},
        )


def test_scan_access_with_symbolic_bound():
    index_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
    scan = _scan_with_pinned_range((im.ref("k_start", index_type), 5))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (0, 2)})

    infer_domain.infer_expr(scan, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={})


def test_scan_access_with_infinite_bounds():
    domain = im.domain(
        common.GridType.CARTESIAN,
        {
            IDim: (0, 5),
            KDim: (itir.InfinityLiteral.NEGATIVE, itir.InfinityLiteral.POSITIVE),
        },
    )

    infer_domain.infer_expr(
        _scan_with_pinned_range(),
        domain_utils.SymbolicDomain.from_expr(domain),
        offset_provider={},
    )


@pytest.mark.parametrize(
    "scan_domain, error",
    [
        (
            im.ref("d", ts.DomainType(dims=[IDim, KDim])),
            "must be a call to 'cartesian_domain' or 'unstructured_domain'",
        ),
        (im.domain(common.GridType.CARTESIAN, {IDim: (0, 5)}), "range on the scan axis 'KDim'"),
    ],
)
def test_scan_domain_without_scan_range(scan_domain, error):
    float_ik_field = ts.FieldType(dims=[IDim, KDim], dtype=float_type)
    stencil = im.scan(im.lambda_("carry", "it")(im.plus("carry", im.deref("it"))), True, 0.0, KDim)
    testee = im.as_fieldop(stencil, scan_domain)(im.ref("a", float_ik_field))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (0, 5)})

    with pytest.raises(ValueError, match=error):
        infer_domain.infer_expr(
            testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
        )


def test_symbolic_domain_sizes(unstructured_offset_provider):
    stencil = im.lambda_("arg0")(im.deref(im.shift("E2V", 1)("arg0")))
    domain = im.domain(common.GridType.UNSTRUCTURED, {Edge: (0, 1)})
    symbolic_domain_sizes = {"Vertex": "num_vertices"}
    expected_domains = {"in_field1": {Vertex: (0, im.ref("num_vertices"))}}
    testee, expected = setup_test_as_fieldop(
        stencil,
        domain,
        expected_domains=expected_domains,
    )
    run_test_expr(
        testee,
        expected,
        domain,
        expected_domains,
        unstructured_offset_provider,
        symbolic_domain_sizes,
    )


def test_unknown_domain():
    stencil = im.lambda_("arg0", "arg1")(im.deref(im.shift(Ioff, im.deref("arg1"))("arg0")))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 10)})
    expected_domains = {
        "in_field1": infer_domain.DomainAccessDescriptor.UNKNOWN,
        "in_field2": {IDim: (0, 10)},
    }
    testee, expected = setup_test_as_fieldop(stencil, domain, expected_domains=expected_domains)
    run_test_expr(testee, expected, domain, expected_domains)


def test_never_accessed_domain():
    stencil = im.lambda_("arg0", "arg1")(im.deref("arg0"))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 10)})
    expected_domains = {
        "in_field1": {IDim: (0, 10)},
        "in_field2": infer_domain.DomainAccessDescriptor.NEVER,
    }
    testee, expected = setup_test_as_fieldop(stencil, domain, expected_domains=expected_domains)
    run_test_expr(testee, expected, domain, expected_domains)


def test_never_accessed_domain_tuple():
    testee = im.tuple_get(
        0, im.make_tuple(im.ref("in_field1", float_i_field), im.ref("in_field2", float_i_field))
    )
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 10)})
    expected_domains = {
        "in_field1": {IDim: (0, 10)},
        "in_field2": infer_domain.DomainAccessDescriptor.NEVER,
    }
    run_test_expr(testee, testee, domain, expected_domains)


def test_concat_where():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 11)})
    domain_cond = im.domain(common.GridType.CARTESIAN, {IDim: (itir.InfinityLiteral.NEGATIVE, 4)})
    domain1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 4)})
    domain2 = im.domain(common.GridType.CARTESIAN, {IDim: (4, 11)})
    testee = im.concat_where(
        domain_cond, im.as_fieldop("deref")("in_field1"), im.as_fieldop("deref")("in_field2")
    )

    expected = im.concat_where(
        domain_cond,
        im.as_fieldop("deref", domain1)("in_field1"),
        im.as_fieldop("deref", domain2)("in_field2"),
    )
    expected_domains = {"in_field1": domain1, "in_field2": domain2}

    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    folded_call = constant_fold_domain_exprs(actual_call)
    assert expected == folded_call
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_concat_where_two_dimensions():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 20), JDim: (10, 30)})
    domain_cond = im.domain(common.GridType.CARTESIAN, {IDim: (itir.InfinityLiteral.NEGATIVE, 10)})
    domain1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 10), JDim: (10, 30)})
    domain2 = im.domain(common.GridType.CARTESIAN, {IDim: (10, 20), JDim: (10, 30)})
    testee = im.concat_where(
        domain_cond, im.as_fieldop("deref")("in_field1"), im.as_fieldop("deref")("in_field2")
    )

    expected = im.concat_where(
        domain_cond,
        im.as_fieldop("deref", domain1)("in_field1"),
        im.as_fieldop("deref", domain2)("in_field2"),
    )
    expected_domains = {"in_field1": domain1, "in_field2": domain2}

    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    folded_call = constant_fold_domain_exprs(actual_call)
    assert expected == folded_call
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_concat_where_two_dimensions_J():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 20), JDim: (10, 30)})
    domain_cond = im.domain(common.GridType.CARTESIAN, {JDim: (20, itir.InfinityLiteral.POSITIVE)})
    domain1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 20), JDim: (20, 30)})
    domain2 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 20), JDim: (10, 20)})
    testee = im.concat_where(
        domain_cond, im.as_fieldop("deref")("in_field1"), im.as_fieldop("deref")("in_field2")
    )

    expected = im.concat_where(
        domain_cond,
        im.as_fieldop("deref", domain1)("in_field1"),
        im.as_fieldop("deref", domain2)("in_field2"),
    )
    expected_domains = {"in_field1": domain1, "in_field2": domain2}

    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    folded_call = constant_fold_domain_exprs(actual_call)
    assert expected == folded_call
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_nested_concat_where_two_dimensions():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 30), JDim: (0, 20)})
    domain_cond1 = im.domain(common.GridType.CARTESIAN, {JDim: (10, itir.InfinityLiteral.POSITIVE)})
    domain_cond2 = im.domain(common.GridType.CARTESIAN, {IDim: (itir.InfinityLiteral.NEGATIVE, 20)})
    domain1 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 20), JDim: (10, 20)})
    domain2 = im.domain(common.GridType.CARTESIAN, {IDim: (20, 30), JDim: (10, 20)})
    domain3 = im.domain(common.GridType.CARTESIAN, {IDim: (0, 30), JDim: (0, 10)})
    testee = im.concat_where(
        domain_cond1,
        im.concat_where(
            domain_cond2, im.as_fieldop("deref")("in_field1"), im.as_fieldop("deref")("in_field2")
        ),
        im.as_fieldop("deref")("in_field3"),
    )

    expected = im.concat_where(
        domain_cond1,  # 0, 30; 10,20
        im.concat_where(
            domain_cond2,
            im.as_fieldop("deref", domain1)("in_field1"),
            im.as_fieldop("deref", domain2)("in_field2"),
        ),
        im.as_fieldop("deref", domain3)("in_field3"),
    )
    expected_domains = {"in_field1": domain1, "in_field2": domain2, "in_field3": domain3}

    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    folded_call = constant_fold_domain_exprs(actual_call)
    assert expected == folded_call
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_concat_where_shift_in_never_selected_branch():
    # Regression test for #2205: the never-selected `K >= 10` branch has an empty domain `[10, 10)`;
    # its shifted access `a[K+1]` must not over-extend `a` from `[0, 10)` to `[0, 11)`, which can
    # happen if the accessed domain is computed naively by deriving the domain union of `[10, 10)`
    # `[11, 11)` as ``[min(10, 11), max(10, 11))``.
    domain = im.domain(common.GridType.CARTESIAN, {KDim: (0, 10)})
    cond_lt = im.domain(common.GridType.CARTESIAN, {KDim: (itir.InfinityLiteral.NEGATIVE, 9)})
    cond_ge = im.domain(common.GridType.CARTESIAN, {KDim: (10, itir.InfinityLiteral.POSITIVE)})
    diff = im.lambda_("t")(im.minus(im.deref("t"), im.deref(im.shift(Koff, 1)("t"))))

    domain_lt = im.domain(common.GridType.CARTESIAN, {KDim: (0, 9)})
    domain_never = im.domain(common.GridType.CARTESIAN, {KDim: (10, 10)})  # empty
    domain_eq = im.domain(common.GridType.CARTESIAN, {KDim: (9, 10)})

    testee = im.concat_where(
        cond_lt,
        im.as_fieldop(diff)("a"),
        im.concat_where(cond_ge, im.as_fieldop(diff)("a"), im.as_fieldop("deref")("a")),
    )
    expected = im.concat_where(
        cond_lt,
        im.as_fieldop(diff, domain_lt)("a"),
        im.concat_where(
            cond_ge,
            im.as_fieldop(diff, domain_never)("a"),
            im.as_fieldop("deref", domain_eq)("a"),
        ),
    )
    expected_domains = {"a": domain}  # `[0, 10)`, not the over-extended `[0, 11)`

    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    folded_call = constant_fold_domain_exprs(actual_call)
    assert expected == folded_call
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_concat_where_shift_in_never_selected_branch_shared():
    # Regression test for #2205, `let`-bound variant: the shifted value is shared via a `let` and
    # referenced from the never-selected `K >= 10` branch (empty domain `[10, 10)`), which must not
    # over-extend `a` from `[0, 10)` to `[0, 11)`.
    domain = im.domain(common.GridType.CARTESIAN, {KDim: (0, 10)})
    cond_lt = im.domain(common.GridType.CARTESIAN, {KDim: (itir.InfinityLiteral.NEGATIVE, 9)})
    cond_ge = im.domain(common.GridType.CARTESIAN, {KDim: (10, itir.InfinityLiteral.POSITIVE)})
    diff = im.lambda_("t")(im.minus(im.deref("t"), im.deref(im.shift(Koff, 1)("t"))))

    domain_diff = im.domain(common.GridType.CARTESIAN, {KDim: (0, 9)})
    domain_eq = im.domain(common.GridType.CARTESIAN, {KDim: (9, 10)})

    testee = im.let("diff", im.as_fieldop(diff)("a"))(
        im.concat_where(
            cond_lt,
            "diff",
            im.concat_where(cond_ge, "diff", im.as_fieldop("deref")("a")),
        )
    )
    expected = im.let("diff", im.as_fieldop(diff, domain_diff)("a"))(
        im.concat_where(
            cond_lt,
            "diff",
            im.concat_where(cond_ge, "diff", im.as_fieldop("deref", domain_eq)("a")),
        )
    )
    expected_domains = {"a": domain}  # `[0, 10)`, not the over-extended `[0, 11)`

    actual_call, actual_domains = infer_domain.infer_expr(
        testee, domain_utils.SymbolicDomain.from_expr(domain), offset_provider={}
    )

    folded_call = constant_fold_domain_exprs(actual_call)
    assert expected == folded_call
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_concat_where_unstructured_shift_in_never_selected_branch(unstructured_offset_provider):
    # Regression test for #2205, unstructured variant: shifting the never-selected branch's empty
    # `Edge: [1, 1)` range must not raise.
    domain = im.domain(common.GridType.UNSTRUCTURED, {Edge: (0, 1)})
    cond = im.domain(common.GridType.UNSTRUCTURED, {Edge: (1, itir.InfinityLiteral.POSITIVE)})
    stencil_e2v = im.lambda_("it")(im.deref(im.shift("E2V", 0)("it")))

    domain_empty = im.domain(common.GridType.UNSTRUCTURED, {Edge: (1, 1)})
    domain_a = im.domain(common.GridType.UNSTRUCTURED, {Vertex: (0, 0)})
    domain_b = im.domain(common.GridType.UNSTRUCTURED, {Edge: (0, 1)})

    testee = im.concat_where(cond, im.as_fieldop(stencil_e2v)("a"), im.as_fieldop("deref")("b"))
    expected = im.concat_where(
        cond, im.as_fieldop(stencil_e2v, domain_empty)("a"), im.as_fieldop("deref", domain_b)("b")
    )
    expected_domains = {
        "a": domain_a,
        "b": domain_b,
    }

    actual_call, actual_domains = infer_domain.infer_expr(
        testee,
        domain_utils.SymbolicDomain.from_expr(domain),
        offset_provider=unstructured_offset_provider,
    )

    folded_call = constant_fold_domain_exprs(actual_call)
    assert expected == folded_call
    assert expected_domains == constant_fold_accessed_domains(actual_domains)


def test_broadcast():
    testee = im.call("broadcast")("in_field", im.make_tuple(itir.AxisLiteral(value="IDim")))
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 10)})
    expected_domains = {
        "in_field": {IDim: (0, 10)},
    }
    run_test_expr(testee, testee, domain, expected_domains)
