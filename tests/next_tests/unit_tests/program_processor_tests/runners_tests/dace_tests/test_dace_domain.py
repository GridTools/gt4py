# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Test domain-related helper functions of the dace backend module."""

import dace
import pytest

from gt4py.next import common as gtx_common
from gt4py.next.program_processors.runners.dace.lowering import (
    gtir_domain as gtx_dace_domain,
)
from gt4py.next.program_processors.runners.dace import sdfg_args as gtx_dace_args
from gt4py.next.iterator.ir_utils import domain_utils, ir_makers as im

from next_tests.integration_tests.cases_utils import (
    Cell,
    KDim,
    Vertex,
)


def test_symbolic_domain():
    domain = domain_utils.SymbolicDomain.from_expr(
        im.get_field_domain(gtx_common.GridType.UNSTRUCTURED, "arg", [Vertex, KDim])
    )

    assert gtx_dace_domain.get_field_domain(domain) == [
        gtx_dace_domain.FieldopDomainRange(
            gtx_common.dimension_definition(Vertex),
            dace.symbolic.SymExpr(gtx_dace_args.range_start_symbol("arg", Vertex)),
            dace.symbolic.SymExpr(gtx_dace_args.range_stop_symbol("arg", Vertex)),
        ),
        gtx_dace_domain.FieldopDomainRange(
            gtx_common.dimension_definition(KDim),
            dace.symbolic.SymExpr(gtx_dace_args.range_start_symbol("arg", KDim)),
            dace.symbolic.SymExpr(gtx_dace_args.range_stop_symbol("arg", KDim)),
        ),
    ]
