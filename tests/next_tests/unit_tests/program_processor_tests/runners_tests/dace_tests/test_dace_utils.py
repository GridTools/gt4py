# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Test utility functions of the dace backend module."""

import dace
import pytest

from gt4py.next import common as gtx_common
from gt4py.next.program_processors.runners.dace.lowering import gtir_to_sdfg_utils


def test_safe_replace_symbolic():
    assert gtir_to_sdfg_utils.safe_replace_symbolic(
        dace.symbolic.pystr_to_symbolic("x*x + y"), symbol_mapping={"x": "y", "y": "x"}
    ) == dace.symbolic.pystr_to_symbolic("y*y + x")


def test_local_dimension_size():
    import numpy as np

    from gt4py._core import definitions as core_defs
    from gt4py.next import common
    from gt4py.next.program_processors.runners.dace import sdfg_args

    from next_tests.toy_connectivity import V2EDim, Vertex, Edge

    def conn_type(max_neighbors: int) -> common.NeighborTableType:
        dtype = core_defs.dtype(np.int32)
        return common.NeighborTableType(
            connectivity=common.ConnectivityType(
                domain=(Vertex, V2EDim), codomain=Edge, skip_value=None, dtype=dtype
            ),
            skip_value=None,
            dtype=dtype,
            max_neighbors=max_neighbors,
        )

    sharer_tag = "some.module:V2EShared"
    owner_only, sharer_only = {V2EDim.tag: conn_type(4)}, {sharer_tag: conn_type(5)}
    # a field finds the size in the table keyed by the local dimension
    assert sdfg_args.local_dimension_size("a_field", V2EDim, owner_only) == 4
    # a field over a local dimension bound only through a sharing connectivity
    assert sdfg_args.local_dimension_size("a_field", V2EDim, sharer_only) == 5
    # NOTE: the counts differ, which `offset_provider_to_type` rejects, so that the assertions
    # below tell which table the size comes from.
    mismatching = {**owner_only, **sharer_only}
    # a connectivity array has its own
    conn_array = sdfg_args.connectivity_identifier(sharer_tag)
    assert sdfg_args.local_dimension_size(conn_array, V2EDim, mismatching) == 5
    # a field takes it from any table over its local dimension, which must therefore agree
    with pytest.raises(ValueError, match="same neighbor structure"):
        sdfg_args.local_dimension_size("a_field", V2EDim, mismatching)
    with pytest.raises(KeyError, match="No connectivity over the local dimension"):
        sdfg_args.local_dimension_size("a_field", V2EDim, {})


class _IDim(gtx_common.CartesianAxisIndex): ...


def test_as_map_variable():
    for dim in (_IDim, gtx_common.dimension_definition(_IDim)):  # a class or a definition
        assert gtir_to_sdfg_utils.as_map_variable(dim) == gtir_to_sdfg_utils.get_map_variable(dim)
    assert gtir_to_sdfg_utils.as_map_variable("i_j") == "i_j"
