# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Pointer incrementation (loop cursors) for loops in the SDFG.

See `gt_assign_loop_cursors()` for more.
"""

import itertools
from typing import Final

import dace
from dace import data as dace_data
from dace.sdfg import nodes as dace_nodes
from dace.sdfg.memlet_access_policies import CopyOnAccess
from dace.transformation import dataflow as dace_dataflow
from dace.transformation.passes.memlet_access_policies import AssignLoopCursors

from gt4py.next.program_processors.runners.dace.lowering import gtir_to_sdfg_types


_GLOBAL_MEMORY_STORAGES: Final[frozenset[dace.StorageType]] = frozenset(
    {
        dace.StorageType.GPU_Global,
        dace.StorageType.CPU_Heap,
        dace.StorageType.CPU_Pinned,
    }
)
"""Storage types of transients that are considered to be in global memory."""


def gt_assign_loop_cursors(
    sdfg: dace.SDFG,
    gpu: bool,
    validate_all: bool = False,
    expand_multidimensional_cpu_maps: bool = True,
) -> int:
    """Enables pointer incrementation for global-memory accesses inside loops.

    On CPU, the function can first turn multidimensional parallel Maps into nested
    one-dimensional Maps using DaCe's `MapExpansion` transformation. The outer
    parallel Map is preserved and the inner Maps are sequential. Then it turns
    every sequential, one dimensional Map, for example the inner Map created by
    `LoopBlocking`, into a `LoopRegion`, using DaCe's `MapToForLoop`
    transformation. It then runs DaCe's `AssignLoopCursors` pass, which attaches
    a `LoopCursor` access policy to every memlet whose address is affine in the
    induction variable of an enclosing `LoopRegion`. This applies to these loops
    and to the scan loops. Code generation then lowers these policies into a
    loop-carried offset that is incremented on every iteration, instead of
    recomputing the full offset on every access.

    Only memlets that access global memory get a policy: program arguments and
    transients whose storage is global memory, see `_GLOBAL_MEMORY_STORAGES`.
    Arrays in registers or on the stack keep the default policy, because a
    dynamic index into them would force them out of registers. The cursors have
    the integer width of `INDEX_DTYPE`.

    Args:
        sdfg: The SDFG to process in place.
        gpu: If `True`, only assign cursors inside GPU kernels, otherwise assign
            cursors inside any loop.
        validate_all: Validate the SDFG after every conversion of a Map.
        expand_multidimensional_cpu_maps: If `True`, expand multidimensional CPU
            parallel Maps before converting sequential Maps into loops. Has no
            effect if `gpu` is `True`.

    Returns:
        The number of memlets that got a loop cursor.
    """
    if not gpu and expand_multidimensional_cpu_maps:
        _gt_expand_multidimensional_cpu_maps(sdfg, validate_all)
    _gt_sequential_maps_to_loops(sdfg, validate_all, allow_dynamic_ranges=not gpu)

    AssignLoopCursors(
        scope="gpu" if gpu else "all",
        cursor_type=gtir_to_sdfg_types.INDEX_DTYPE,
    ).apply_pass(sdfg, {})

    # `AssignLoopCursors` can only filter arrays by name, but the same name can
    #  refer to global memory in one nested SDFG and to a register array in
    #  another one. So the policies on non-global arrays are reset afterwards.
    assigned = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for edge in state.edges():
                memlet = edge.data
                if memlet.access_policy.is_default:
                    continue
                if _is_global_memory(nsdfg, memlet.data):
                    assigned += 1
                else:
                    memlet.access_policy = CopyOnAccess()
    return assigned


def _gt_expand_multidimensional_cpu_maps(sdfg: dace.SDFG, validate_all: bool) -> None:
    """Exposes the inner dimensions of multidimensional CPU parallel Maps as sequential Maps."""
    candidates = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace_nodes.MapEntry)
        and (
            node.map.schedule in dace.dtypes.CPU_SCHEDULES
            or node.map.schedule == dace.ScheduleType.Default
        )
        and len(node.map.params) > 1
    ]
    for map_entry, state in candidates:
        dace_dataflow.MapExpansion.apply_to(
            sdfg=state.sdfg,
            map_entry=map_entry,
            inner_schedule=dace.ScheduleType.Sequential,
            verify=False,
        )
        if validate_all:
            sdfg.validate()


def _gt_sequential_maps_to_loops(
    sdfg: dace.SDFG, validate_all: bool, allow_dynamic_ranges: bool = False
) -> None:
    """Turns sequential, one dimensional Maps into `LoopRegion`s."""
    while True:
        candidate = next(
            (
                (node, state)
                for node, state in sdfg.all_nodes_recursive()
                if isinstance(node, dace_nodes.MapEntry)
                and node.map.schedule == dace.ScheduleType.Sequential
                and len(node.map.params) == 1
                # Dynamic Map ranges are read through connectors not starting with `IN_`.
                and (
                    allow_dynamic_ranges
                    or all(conn.startswith("IN_") for conn in node.in_connectors)
                )
            ),
            None,
        )
        if candidate is None:
            return
        map_entry, state = candidate
        dace_dataflow.MapToForLoop.apply_to(sdfg=state.sdfg, map_entry=map_entry, verify=False)
        if validate_all:
            sdfg.validate()


def _is_global_memory(sdfg: dace.SDFG, data: str) -> bool:
    """Tests if `data` in `sdfg` is located in global memory.

    Non-transient arrays of a nested SDFG are followed to the data container
    bound to them in the parent SDFG.
    """
    desc = sdfg.arrays[data]
    if not isinstance(desc, dace_data.Array) or isinstance(desc, dace_data.View):
        return False
    if desc.transient:
        return desc.storage in _GLOBAL_MEMORY_STORAGES
    nsdfg_node = sdfg.parent_nsdfg_node
    if nsdfg_node is None:
        return True  # Program argument.
    parent_state = sdfg.parent
    outer_edge = next(
        itertools.chain(
            (e for e in parent_state.in_edges(nsdfg_node) if e.dst_conn == data),
            (e for e in parent_state.out_edges(nsdfg_node) if e.src_conn == data),
        ),
        None,
    )
    if outer_edge is None or outer_edge.data.data is None:
        return False
    return _is_global_memory(parent_state.sdfg, outer_edge.data.data)
