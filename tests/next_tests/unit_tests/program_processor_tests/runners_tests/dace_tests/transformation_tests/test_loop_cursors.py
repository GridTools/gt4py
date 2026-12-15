# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dace
import numpy as np
import pytest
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


_I = "i_IDim_gtx_horizontal"
_K = "i_KDim_gtx_vertical"


def _make_vertical_sdfg(params: list[str]) -> dace.SDFG:
    """`B = A + 1` with a single Map over `params`, one per dimension of `A` and `B`."""
    sdfg = dace.SDFG("vertical_split")
    shape = tuple(10 if p == _I else 20 for p in params)
    for name in "AB":
        sdfg.add_array(name, shape, dace.float64)
    state = sdfg.add_state()
    index = ", ".join(params)
    state.add_mapped_tasklet(
        "compute",
        map_ranges={p: f"0:{s}" for p, s in zip(params, shape)},
        inputs={"_a": dace.Memlet(f"A[{index}]")},
        code="_b = _a + 1.0",
        outputs={"_b": dace.Memlet(f"B[{index}]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def _maps(sdfg: dace.SDFG) -> list[dace_nodes.Map]:
    return [
        node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace_nodes.MapEntry)
    ]


@pytest.mark.parametrize("params", [[_I, _K], [_K, _I]])
def test_split_vertical_maps(params: list[str]):
    sdfg = _make_vertical_sdfg(params)

    assert gtx_transformations.gt_split_vertical_maps(sdfg, validate_all=True) == 1
    sdfg.validate()

    (state,) = sdfg.states()
    scope_dict = state.scope_dict()
    outer, inner = sorted(
        (node for node in state.nodes() if isinstance(node, dace_nodes.MapEntry)),
        key=lambda node: scope_dict[node] is not None,
    )
    assert scope_dict[inner] is outer
    assert outer.map.params == [_I]
    assert outer.map.schedule == dace.ScheduleType.Default
    assert inner.map.params == [_K]
    assert inner.map.schedule == dace.ScheduleType.Sequential

    # The vertical Map is then turned into a loop with cursors.
    assert gtx_transformations.gt_assign_loop_cursors(sdfg, gpu=False, validate_all=True) == 2
    assert [m.params for m in _maps(sdfg)] == [[_I]]

    ref = np.random.rand(*(10 if p == _I else 20 for p in params))
    res = np.zeros_like(ref)
    sdfg(A=ref, B=res)
    assert np.allclose(res, ref + 1.0)


def test_split_vertical_maps_ignores_vertical_only_map():
    sdfg = _make_vertical_sdfg([_K])

    assert gtx_transformations.gt_split_vertical_maps(sdfg) == 0
    assert [(m.params, m.schedule) for m in _maps(sdfg)] == [([_K], dace.ScheduleType.Default)]
