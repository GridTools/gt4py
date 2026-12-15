# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dace
import numpy as np
from dace.sdfg import nodes as dace_nodes
from dace.sdfg.memlet_access_policies import LoopCursor
from dace.sdfg.state import LoopRegion

from gt4py.next.program_processors.runners.dace import transformations as gtx_transformations
from gt4py.next.program_processors.runners.dace.lowering import gtir_to_sdfg_types


def _make_sdfg(
    inner_schedule: dace.ScheduleType = dace.ScheduleType.Sequential,
) -> dace.SDFG:
    """`B[i, k] = 2 * (A[i, k] + 1)` with an inner map over `k`, through `T[k]`.

    `T` is a register transient indexed by the inner map parameter.
    """
    sdfg = dace.SDFG("loop_cursors")
    for name in "AB":
        sdfg.add_array(name, (10, 20), dace.float64)
    sdfg.add_array("T", (20,), dace.float64, transient=True, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    a, b = state.add_access("A"), state.add_access("B")
    outer_me, outer_mx = state.add_map("outer", {"i": "0:10"})
    inner_me, inner_mx = state.add_map("inner", {"k": "0:20"}, schedule=inner_schedule)
    tlet1 = state.add_tasklet("t1", {"_a"}, {"_t"}, "_t = _a + 1.0")
    tmp = state.add_access("T")
    tlet2 = state.add_tasklet("t2", {"_t"}, {"_b"}, "_b = 2.0 * _t")
    state.add_memlet_path(
        a, outer_me, inner_me, tlet1, dst_conn="_a", memlet=dace.Memlet("A[i, k]")
    )
    state.add_edge(tlet1, "_t", tmp, None, dace.Memlet("T[k]"))
    state.add_edge(tmp, None, tlet2, "_t", dace.Memlet("T[k]"))
    state.add_memlet_path(
        tlet2, inner_mx, outer_mx, b, src_conn="_b", memlet=dace.Memlet("B[i, k]")
    )
    sdfg.validate()
    return sdfg


def _policies(sdfg: dace.SDFG) -> dict[str, list]:
    result: dict[str, list] = {}
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for edge in state.edges():
                if edge.data.data is not None:
                    result.setdefault(edge.data.data, []).append(edge.data.access_policy)
    return result


def test_loop_cursors_on_sequential_map():
    sdfg = _make_sdfg()

    assigned = gtx_transformations.gt_assign_loop_cursors(sdfg, gpu=False, validate_all=True)
    sdfg.validate()

    # The sequential map was turned into a loop.
    assert not any(
        isinstance(node, dace_nodes.MapEntry) and node.map.label == "inner"
        for node, _ in sdfg.all_nodes_recursive()
    )
    assert any(
        isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True)
    )

    # Only the global arrays got a cursor, with the width of `INDEX_DTYPE`.
    assert assigned == 2
    policies = _policies(sdfg)
    for name in "AB":
        cursors = [p for p in policies[name] if isinstance(p, LoopCursor)]
        assert len(cursors) == 1
        assert cursors[0].cursor_type == gtir_to_sdfg_types.INDEX_DTYPE
    assert all(p.is_default for p in policies["T"])

    ref = np.random.rand(10, 20)
    res = np.zeros_like(ref)
    sdfg(A=ref, B=res)
    assert np.allclose(res, 2.0 * (ref + 1.0))


def test_loop_cursors_ignore_parallel_map():
    sdfg = _make_sdfg(inner_schedule=dace.ScheduleType.Default)

    assigned = gtx_transformations.gt_assign_loop_cursors(sdfg, gpu=False, validate_all=True)

    assert assigned == 0
    assert sum(isinstance(node, dace_nodes.MapEntry) for node, _ in sdfg.all_nodes_recursive()) == 2
    assert all(p.is_default for ps in _policies(sdfg).values() for p in ps)
