# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import types

import dace
import numpy as np

from gt4py._core import definitions as core_defs
from gt4py.next import common, custom_layout_allocators
from gt4py.next.iterator import ir as itir
from gt4py.next.program_processors.runners.dace.workflow import translation
from gt4py.next.type_system import type_specifications as ts


Vertex = common.Dimension("Vertex")
Edge = common.Dimension("Edge")
K = common.Dimension("K", kind=common.DimensionKind.VERTICAL)
V2E = common.Dimension("V2E", kind=common.DimensionKind.LOCAL)

_FLOAT = ts.ScalarType(ts.ScalarKind.FLOAT64)


def _find_constant_symbols(layout_mapper):
    # `find_constant_symbols()` only reads the program parameters and the SDFG arrays
    ir = types.SimpleNamespace(
        params=[
            itir.Sym(id="a", type=ts.FieldType(dims=[Vertex, K], dtype=_FLOAT)),
            itir.Sym(id="b", type=ts.FieldType(dims=[K, Edge], dtype=_FLOAT)),
            itir.Sym(id="c", type=ts.FieldType(dims=[K], dtype=_FLOAT)),
            itir.Sym(id="s", type=_FLOAT),
        ]
    )
    offset_provider_type = {
        "V2E": common.NeighborConnectivityType(
            domain=(Vertex, V2E),
            codomain=Edge,
            skip_value=None,
            dtype=core_defs.dtype(np.int32),
            max_neighbors=4,
        )
    }
    sdfg = dace.SDFG("find_constant_symbols")
    sdfg.add_array("gt_conn_V2E", (10, 4), dace.int32, transient=False)

    return translation.find_constant_symbols(
        ir,
        sdfg,
        offset_provider_type,
        disable_field_origin_on_program_arguments=False,
        layout_mapper=layout_mapper,
    )


def test_find_constant_symbols_without_layout():
    assert _find_constant_symbols(None) == {}


def test_find_constant_symbols_with_backend_allocator_layout():
    constant_symbols = _find_constant_symbols(
        custom_layout_allocators.horizontal_first_layout_mapper
    )

    assert constant_symbols == {
        "__a_Vertex_stride": 1,
        "__b_Edge_stride": 1,
        "__c_K_stride": 1,
        "__gt_conn_V2E_source_stride": 1,
    }
