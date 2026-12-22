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


def _make_multidimensional_cpu_sdfg(
    dynamic_ranges: bool = False,
    schedule: dace.ScheduleType = dace.ScheduleType.CPU_Multicore,
    inside_map: bool = False,
) -> dace.SDFG:
    """`B[j, i] = 2 * (A[j, i] + 1)` through a scoped register transient."""
    sdfg = dace.SDFG(
        f"horizontal_loop_cursors_{schedule.name}{'_dynamic' if dynamic_ranges else ''}"
    )
    for name in "AB":
        sdfg.add_array(name, (10, 20), dace.float64)
    sdfg.add_array(
        "T",
        (10, 20),
        dace.float64,
        transient=True,
        storage=dace.StorageType.Register,
        lifetime=dace.AllocationLifetime.Scope,
    )
    state = sdfg.add_state()
    a, b = state.add_access("A"), state.add_access("B")
    map_ranges = {"j": "j0:j1", "i": "i0:i1"} if dynamic_ranges else {"j": "0:10", "i": "0:20"}
    map_entry, map_exit = state.add_map(
        "horizontal",
        map_ranges,
        schedule=schedule,
    )
    if dynamic_ranges:
        for name in ("j0", "j1", "i0", "i1"):
            sdfg.add_scalar(name, dace.int64)
            map_entry.add_in_connector(name)
            state.add_edge(state.add_read(name), None, map_entry, name, dace.Memlet(f"{name}[0]"))
    if inside_map:
        outer_entry, outer_exit = state.add_map("outer", {"o": "0:1"})
    producer = state.add_tasklet("producer", {"_a"}, {"_t"}, "_t = _a + 1.0")
    tmp = state.add_access("T")
    consumer = state.add_tasklet("consumer", {"_t"}, {"_b"}, "_b = 2.0 * _t")
    if inside_map:
        state.add_memlet_path(
            a, outer_entry, map_entry, producer, dst_conn="_a", memlet=dace.Memlet("A[j, i]")
        )
    else:
        state.add_memlet_path(a, map_entry, producer, dst_conn="_a", memlet=dace.Memlet("A[j, i]"))
    state.add_edge(producer, "_t", tmp, None, dace.Memlet("T[j, i]"))
    state.add_edge(tmp, None, consumer, "_t", dace.Memlet("T[j, i]"))
    if inside_map:
        state.add_memlet_path(
            consumer, map_exit, outer_exit, b, src_conn="_b", memlet=dace.Memlet("B[j, i]")
        )
    else:
        state.add_memlet_path(consumer, map_exit, b, src_conn="_b", memlet=dace.Memlet("B[j, i]"))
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

    ref = np.random.default_rng(0).random((10, 20))
    res = np.zeros_like(ref)
    sdfg(A=ref, B=res)
    assert np.allclose(res, 2.0 * (ref + 1.0))


def test_loop_cursors_in_nested_sdfg():
    nested_sdfg = _make_sdfg()
    sdfg = dace.SDFG("nested_loop_cursors")
    for name in "AB":
        sdfg.add_array(name, (10, 20), dace.float64)
    state = sdfg.add_state()
    nested_node = state.add_nested_sdfg(nested_sdfg, inputs={"A"}, outputs={"B"})
    state.add_edge(state.add_read("A"), None, nested_node, "A", dace.Memlet("A[0:10, 0:20]"))
    state.add_edge(nested_node, "B", state.add_write("B"), None, dace.Memlet("B[0:10, 0:20]"))
    sdfg.validate()

    assigned = gtx_transformations.gt_assign_loop_cursors(sdfg, gpu=False, validate_all=True)
    sdfg.validate()

    # DaCe assigns cursors recursively; nested Maps must therefore be converted too.
    assert assigned == 2
    assert any(
        isinstance(region, LoopRegion)
        for region in nested_sdfg.all_control_flow_regions(recursive=True)
    )
    policies = _policies(sdfg)
    for name in "AB":
        assert sum(isinstance(p, LoopCursor) for p in policies[name]) == 1
    assert all(p.is_default for p in policies["T"])

    ref = np.random.default_rng(0).random((10, 20))
    res = np.zeros_like(ref)
    sdfg(A=ref, B=res)
    assert np.allclose(res, 2.0 * (ref + 1.0))


@pytest.mark.parametrize("dynamic_ranges", [False, True])
@pytest.mark.parametrize("schedule", [dace.ScheduleType.Default, dace.ScheduleType.CPU_Multicore])
def test_loop_cursors_on_multidimensional_cpu_map(
    dynamic_ranges: bool, schedule: dace.ScheduleType
):
    sdfg = _make_multidimensional_cpu_sdfg(dynamic_ranges, schedule)

    assigned = gtx_transformations.gt_assign_loop_cursors(sdfg, gpu=False, validate_all=True)

    if dynamic_ranges:
        # Dynamic inner maps are left unchanged; no loop cursors can be assigned.
        assert assigned == 0
        maps = [
            node.map
            for node, _ in sdfg.all_nodes_recursive()
            if isinstance(node, dace_nodes.MapEntry)
        ]
        assert [map_.params for map_ in maps] == [["j"], ["i"]]
        assert all(p.is_default for ps in _policies(sdfg).values() for p in ps)
        return

    sdfg.validate()

    # Only the outer parallel map remains; the inner sequential map became a loop.
    maps = [
        node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace_nodes.MapEntry)
    ]
    assert len(maps) == 1
    assert maps[0].params == ["j"]
    assert maps[0].schedule == schedule
    assert any(
        isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True)
    )

    # Only the program arguments get a cursor; the register transient keeps the default policy.
    assert assigned == 2
    policies = _policies(sdfg)
    for name in "AB":
        assert sum(isinstance(p, LoopCursor) for p in policies[name]) == 1
    assert all(p.is_default for p in policies["T"])

    ref = np.random.default_rng(0).random((10, 20))
    res = np.zeros_like(ref)
    sdfg(A=ref, B=res)
    assert np.allclose(res, 2.0 * (ref + 1.0))


def test_loop_cursors_do_not_expand_multidimensional_cpu_map_inside_another_map():
    sdfg = _make_multidimensional_cpu_sdfg(inside_map=True)

    assigned = gtx_transformations.gt_assign_loop_cursors(sdfg, gpu=False, validate_all=True)
    sdfg.validate()

    assert assigned == 0
    maps = {
        node.map.label: node.map
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace_nodes.MapEntry)
    }
    assert maps["horizontal"].params == ["j", "i"]
    assert all(p.is_default for ps in _policies(sdfg).values() for p in ps)


def test_loop_cursors_do_not_expand_multidimensional_cpu_map_when_disabled():
    sdfg = _make_multidimensional_cpu_sdfg()

    assigned = gtx_transformations.gt_assign_loop_cursors(
        sdfg,
        gpu=False,
        validate_all=True,
        expand_multidimensional_cpu_maps=False,
    )
    sdfg.validate()

    assert assigned == 0
    maps = [
        node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace_nodes.MapEntry)
    ]
    assert len(maps) == 1
    assert maps[0].params == ["j", "i"]
    assert maps[0].schedule == dace.ScheduleType.CPU_Multicore
    assert all(p.is_default for ps in _policies(sdfg).values() for p in ps)


def test_loop_cursors_do_not_expand_multidimensional_cpu_map_for_gpu():
    sdfg = _make_multidimensional_cpu_sdfg()

    assigned = gtx_transformations.gt_assign_loop_cursors(sdfg, gpu=True, validate_all=True)

    assert assigned == 0
    maps = [
        node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace_nodes.MapEntry)
    ]
    assert len(maps) == 1
    assert maps[0].params == ["j", "i"]
    assert maps[0].schedule == dace.ScheduleType.CPU_Multicore
    assert all(p.is_default for ps in _policies(sdfg).values() for p in ps)


def test_loop_cursors_ignore_parallel_map():
    sdfg = _make_sdfg(inner_schedule=dace.ScheduleType.Default)

    assigned = gtx_transformations.gt_assign_loop_cursors(sdfg, gpu=False, validate_all=True)

    assert assigned == 0
    assert sum(isinstance(node, dace_nodes.MapEntry) for node, _ in sdfg.all_nodes_recursive()) == 2
    assert all(p.is_default for ps in _policies(sdfg).values() for p in ps)
