# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Test utility functions of the dace backend module."""

import dace
import numpy as np
import pytest

from gt4py._core import definitions as core_defs
from gt4py.next import common as gtx_common
from gt4py.next.program_processors.runners.dace import sdfg_args
from gt4py.next.program_processors.runners.dace.lowering import gtir_to_sdfg_utils


def test_safe_replace_symbolic():
    assert gtir_to_sdfg_utils.safe_replace_symbolic(
        dace.symbolic.pystr_to_symbolic("x*x + y"), symbol_mapping={"x": "y", "y": "x"}
    ) == dace.symbolic.pystr_to_symbolic("y*y + x")


class _IDim(gtx_common.CartesianDimension): ...


def test_as_map_variable():
    assert gtir_to_sdfg_utils.as_map_variable(_IDim) == gtir_to_sdfg_utils.get_map_variable(_IDim)
    assert gtir_to_sdfg_utils.as_map_variable("i_j") == "i_j"


class _Vertex(gtx_common.Dimension): ...


class _V2EDim(gtx_common.Dimension, kind=gtx_common.DimensionKind.LOCAL): ...


class _Edge(gtx_common.Dimension): ...


_OFFSET_PROVIDER_TYPE = {
    _V2EDim.tag: gtx_common.NeighborConnectivityType(
        domain=(_Vertex, _V2EDim),
        codomain=_Edge,
        skip_value=None,
        dtype=core_defs.dtype(np.int32),
        max_neighbors=2,
    )
}


def test_connectivity_identifier_is_found_in_the_offset_provider_type():
    name = sdfg_args.connectivity_identifier(_V2EDim.tag)
    assert sdfg_args.is_connectivity_identifier(name, _OFFSET_PROVIDER_TYPE)
    assert sdfg_args._connectivity_offset(name, _OFFSET_PROVIDER_TYPE) == _V2EDim.tag


@pytest.mark.parametrize(
    "name",
    [
        "not_a_connectivity",
        "gt_conn_",  # no offset
        "gt_conn_V2E",  # not the mangling of a tag
        "gt_conn__uzzz",  # not an escape sequence
        sdfg_args.connectivity_identifier("another.module:V2EDim"),  # not in the offset provider
    ],
)
def test_connectivity_identifier_that_is_not_in_the_offset_provider_type(name):
    assert not sdfg_args.is_connectivity_identifier(name, _OFFSET_PROVIDER_TYPE)
