# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Pointer incrementation (loop cursors) for loops in the SDFG.

See `LoopCursorsMode` in `auto_optimize.py`, `gt_split_vertical_maps()` and
`gt_assign_loop_cursors()` for more.
"""

import itertools
from typing import Final

import dace
from dace import data as dace_data
from dace.sdfg import nodes as dace_nodes
from dace.sdfg.memlet_access_policies import CopyOnAccess
from dace.transformation import dataflow as dace_dataflow
from dace.transformation.passes.memlet_access_policies import AssignLoopCursors

from gt4py.next import common as gtx_common
from gt4py.next.program_processors.runners.dace.lowering import gtir_to_sdfg_types


_VERTICAL_MAP_VARIABLE_SUFFIX: Final[str] = f"_gtx_{gtx_common.DimensionKind.VERTICAL}"
"""Suffix of the Map variables of vertical dimensions, see `get_map_variable()`."""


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
) -> int:
    """Enables pointer incrementation for global-memory accesses inside loops.

    The function first turns every sequential, one dimensional Map, for example
    the inner Map created by `LoopBlocking`, into a `LoopRegion`, using DaCe's
    `MapToForLoop` transformation. Then it runs DaCe's `AssignLoopCursors` pass,
    which attaches a `LoopCursor` access policy to every memlet whose address is
    affine in the induction variable of an enclosing `LoopRegion`. This applies
    to these loops and to the scan loops. Code generation then lowers these
    policies into a loop-carried offset that is incremented on every iteration,
    instead of recomputing the full offset on every access.

    Only memlets that access global memory get a policy: program arguments and
    transients whose storage is global memory, see `_GLOBAL_MEMORY_STORAGES`.
    Arrays in registers or on the stack keep the default policy, because a
    dynamic index into them would force them out of registers. The cursors have
    the integer width of `INDEX_DTYPE`.

    Args:
        sdfg: The SDFG to process in place.
        gpu: If `True`, only assign cursors inside GPU kernels, otherwise inside
            any loop.
        validate_all: Validate the SDFG after every conversion of a Map.

    Returns:
        The number of memlets that got a loop cursor.
    """
    _gt_sequential_maps_to_loops(sdfg, validate_all)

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


def gt_split_vertical_maps(sdfg: dace.SDFG, validate_all: bool = False) -> int:
    """Moves the vertical dimension of the top-level Maps into a sequential inner Map.

    Every Map in the states of `sdfg`, that is not nested inside another Map or
    inside a nested SDFG, and that iterates over a vertical dimension and at
    least one other dimension, is split into an outer Map over the other
    dimensions, with the original schedule, and an inner sequential Map over the
    vertical dimension. Maps that only iterate over the vertical dimension are
    not modified, because on GPU they would no longer run in a kernel.

    The function has to run before the GPU transformation, such that the GPU
    block size is selected for the remaining dimensions.

    Args:
        sdfg: The SDFG to process in place.
        validate_all: Validate the SDFG after every split.

    Returns:
        The number of Maps that were split.
    """
    nb_split = 0
    for state in sdfg.states():
        scope_dict = state.scope_dict()
        for map_entry in [
            node
            for node in state.nodes()
            if isinstance(node, dace_nodes.MapEntry) and scope_dict[node] is None
        ]:
            params = map_entry.map.params
            vertical_params = [p for p in params if p.endswith(_VERTICAL_MAP_VARIABLE_SUFFIX)]
            if len(vertical_params) != 1 or len(params) < 2:
                continue
            vertical_param = vertical_params[0]
            schedule = map_entry.map.schedule

            # Move the vertical dimension first and split it off into an outer Map,
            #  then swap the two Maps, such that the vertical Map is the inner one.
            dace_dataflow.MapDimShuffle.apply_to(
                sdfg=sdfg,
                options={
                    "parameters": [vertical_param, *(p for p in params if p != vertical_param)]
                },
                map_entry=map_entry,
            )
            dace_dataflow.MapExpansion.apply_to(
                sdfg=sdfg,
                options={"expansion_limit": 1, "inner_schedule": schedule},
                map_entry=map_entry,
            )
            inner_map_entry = next(iter(state.out_edges(map_entry))).dst
            assert isinstance(inner_map_entry, dace_nodes.MapEntry)
            dace_dataflow.MapInterchange.apply_to(
                sdfg=sdfg,
                outer_map_entry=map_entry,
                inner_map_entry=inner_map_entry,
            )
            # `MapInterchange` swaps the positions of the two Maps.
            assert map_entry.map.params == [vertical_param]
            map_entry.map.schedule = dace.ScheduleType.Sequential
            inner_map_entry.map.schedule = schedule
            nb_split += 1
            if validate_all:
                sdfg.validate()
    return nb_split


def _gt_sequential_maps_to_loops(sdfg: dace.SDFG, validate_all: bool) -> None:
    """Turns sequential, one dimensional Maps with a static range into `LoopRegion`s."""
    while True:
        candidate = next(
            (
                (node, state)
                for node, state in sdfg.all_nodes_recursive()
                if isinstance(node, dace_nodes.MapEntry)
                and node.map.schedule == dace.ScheduleType.Sequential
                and len(node.map.params) == 1
                # Dynamic Map ranges are read through connectors not starting with `IN_`.
                and all(conn.startswith("IN_") for conn in node.in_connectors)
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
