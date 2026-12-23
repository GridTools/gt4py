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
from dace.sdfg.memlet_access_policies import CopyOnAccess, LoopCursor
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
    """Enables pointer incrementation for affine global-memory accesses inside loops.

    Sequential, one-dimensional Maps are converted to `LoopRegion`s. DaCe's
    `AssignLoopCursors` then attaches a `LoopCursor` policy to each memlet whose
    address advances by a fixed amount on every iteration of an enclosing loop. Code
    generation lowers the policy to a loop-carried offset that is incremented on
    every iteration, instead of recomputing the full offset on every access. On
    GPU, cursor assignment is restricted to GPU kernels.

    Only program arguments and transients in global memory get a cursor. The
    generated cursor variables use the integer type derived from GT4Py's
    `next.iterator.builtins.INTEGER_INDEX_BUILTIN`.

    On CPU, multidimensional parallel Maps at the top-level in each nested SDFG
    can optionally be expanded first into nested one-dimensional Maps. The outer
    parallel Map is preserved and the inner sequential Maps are converted to
    loops as described above.

    Args:
        sdfg: The SDFG to process in place.
        gpu: Assign cursors only inside GPU kernels.
        validate_all: Validate the SDFG after every conversion of a Map.
        expand_multidimensional_cpu_maps: Expand multidimensional CPU parallel Maps
            before converting sequential Maps into loops. Ignored if `gpu` is `True`.

    Returns:
        The number of memlets that got a loop cursor.
    """
    # `AssignLoopCursors` processes nested SDFGs recursively, so the Map
    # conversions and access-policy filtering must cover the same scopes.
    if not gpu and expand_multidimensional_cpu_maps:
        _gt_expand_multidimensional_cpu_maps(sdfg, validate_all)
    _gt_sequential_maps_to_loops(sdfg, validate_all)

    AssignLoopCursors(
        scope="gpu" if gpu else "all",
        cursor_type=gtir_to_sdfg_types.INDEX_DTYPE,
    ).apply_pass(sdfg, {})

    global_arrays = {
        nsdfg: {data for data in nsdfg.arrays if _is_global_memory(nsdfg, data)}
        for nsdfg in sdfg.all_sdfgs_recursive()
    }
    # Refine the access policies of memlets that got a cursor.
    # Only memlets accessing global arrays keep the cursor and are counted.
    # The rest are reverted to the default `CopyOnAccess` policy.
    assigned = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for edge in state.edges():
                memlet = edge.data
                if not isinstance(memlet.access_policy, LoopCursor):
                    continue
                if memlet.data in global_arrays[nsdfg]:
                    assigned += 1
                else:
                    # Remove the cursor from non-global arrays because dynamic indexing would force
                    # register and stack arrays out of registers.
                    memlet.access_policy = CopyOnAccess()
    return assigned


def _gt_expand_multidimensional_cpu_maps(sdfg: dace.SDFG, validate_all: bool) -> None:
    """Expands multidimensional CPU parallel Maps at the SDFG top level."""
    candidates = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace_nodes.MapEntry)
        and state.scope_dict()[node] is None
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


def _gt_sequential_maps_to_loops(sdfg: dace.SDFG, validate_all: bool) -> None:
    """Turns sequential, one-dimensional Maps with static ranges into `LoopRegion`s.

    Maps with dynamic ranges are left unchanged because `MapToForLoop` does not support
    scalar range inputs.
    """
    candidates = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace_nodes.MapEntry)
        and node.map.schedule == dace.ScheduleType.Sequential
        and len(node.map.params) == 1
        # Dynamic Map ranges are read through connectors not starting with `IN_`.
        and all(conn.startswith("IN_") for conn in node.in_connectors)
    ]
    for map_entry, state in candidates:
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
