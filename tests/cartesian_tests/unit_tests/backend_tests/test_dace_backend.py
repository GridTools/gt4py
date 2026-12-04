# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import os
import re

import pytest

from dace import config as dace_config, nodes
from dace.sdfg.state import LoopRegion
import dace.sdfg.analysis.schedule_tree.treenodes as tn

from gt4py.cartesian import backend
from gt4py.cartesian.backend.dace_backend import DaCeExtGenerator, SDFGManager
from gt4py.cartesian.gtscript import computation, PARALLEL, interval, Field, tan
from gt4py.cartesian.stencil_builder import StencilBuilder
from gt4py.cartesian.gtc.dace.treeir import Axis

# Because "dace tests" filter by `uses_dace`, we still need to add the marker.
# This global variable adds the marker to all test functions in this module.
pytestmark = pytest.mark.uses_dace


class OMPNumThreads:
    """Swap OMP_NUM_THREADS for a given value"""

    def __init__(self, threads: int) -> None:
        self.threads = str(threads)
        self._original_threads = None

    def __enter__(self) -> None:
        self._original_threads = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = self.threads

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        if self._original_threads is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = self._original_threads


@pytest.mark.parametrize(
    ["name", "device"],
    [
        ("dace:cpu", "cpu"),
        ("dace:cpu_kfirst", "cpu"),
        ("dace:cpu_KJI", "cpu"),
        pytest.param("dace:gpu", "gpu", marks=[pytest.mark.requires_gpu]),
    ],
)
def test_dace_backend(name: str, device: str):
    dace_backend = backend.from_name(name)

    assert dace_backend.storage_info["device"] == device


def copy_stencil(
    in_field: Field[float],  # type: ignore
    out_field: Field[float],  # type: ignore
):
    with computation(PARALLEL), interval(...):
        out_field = in_field


def copy_forward_stencil(
    in_field: Field[float],  # type: ignore
    out_field: Field[float],  # type: ignore
):
    with computation(FORWARD), interval(...):
        out_field = in_field


def copy_forward_stencil_2(
    in_field: Field[float],  # type: ignore
    out_field: Field[float],  # type: ignore
):
    with computation(FORWARD), interval(...):
        out_field = in_field * 2


def test_default_schedule_is_KJI():
    builder = StencilBuilder(copy_stencil, backend="dace:cpu")
    manager = SDFGManager(builder)

    stree = manager.schedule_tree()

    expected_K_map = stree.get_root().children[0]

    assert (
        isinstance(expected_K_map, tn.MapScope)
        and len(expected_K_map.node.params) == 1
        and expected_K_map.node.params[0].startswith(Axis.K.iteration_symbol())
    )

    expected_JI = expected_K_map.children[0]

    assert (
        isinstance(expected_JI, tn.MapScope)
        and len(expected_JI.node.params) == 2
        and expected_JI.node.params[0].startswith(Axis.J.iteration_symbol())
        and expected_JI.node.params[1].startswith(Axis.I.iteration_symbol())
    )


def test_dace_cpu_loop_structure():
    builder = StencilBuilder(copy_stencil, backend="dace:cpu")
    manager = SDFGManager(builder)

    sdfg = manager.sdfg_via_schedule_tree()
    state = next(iter(sdfg.states()))

    loop_indices = [node.map.params for node in state.nodes() if isinstance(node, nodes.MapEntry)]
    assert loop_indices[0] == [
        Axis.K.iteration_symbol(),
        Axis.I.iteration_symbol(),
        Axis.J.iteration_symbol(),
    ]


def test_dace_cpu_kfirst_loop_structure():
    builder = StencilBuilder(copy_stencil, backend="dace:cpu_kfirst")
    manager = SDFGManager(builder)

    sdfg = manager.sdfg_via_schedule_tree()
    state = next(iter(sdfg.states()))

    loop_indices = [node.map.params for node in state.nodes() if isinstance(node, nodes.MapEntry)]
    assert loop_indices[0] == [
        Axis.I.iteration_symbol(),
        Axis.J.iteration_symbol(),
        Axis.K.iteration_symbol(),
    ]

    builder = StencilBuilder(copy_forward_stencil, backend="dace:cpu_kfirst")
    manager = SDFGManager(builder)

    sdfg = manager.sdfg_via_schedule_tree()
    assert len(list(sdfg.states())) == 1, "expect one state"
    state = next(iter(sdfg.states()))

    # Expect a Map for IJ outside
    map_entry_nodes = [node for node in state.nodes() if isinstance(node, nodes.MapEntry)]
    assert len(map_entry_nodes) == 1, "expect one MapEntry node"
    assert map_entry_nodes[0].map.params == ["__i", "__j"]

    # Expect LoopRegion for K inside map
    nsdfg_nodes = [node for node in state.nodes() if isinstance(node, nodes.NestedSDFG)]
    assert len(nsdfg_nodes) == 1
    for_nested_nodes = nsdfg_nodes[0].sdfg.nodes()
    assert len(for_nested_nodes) == 1
    loop_region = for_nested_nodes[0]
    assert isinstance(loop_region, LoopRegion)
    assert loop_region.loop_variable == "__k"


def test_dace_cpu_KJI_loop_structure():
    """
    Testing that non-parallel target (e.g. CPU without threading) will respect layout.
    """
    with OMPNumThreads(1):
        builder = StencilBuilder(copy_stencil, backend="dace:cpu_KJI")
        manager = SDFGManager(builder)

        sdfg = manager.sdfg_via_schedule_tree()
        state = next(iter(sdfg.states()))

        loop_indices = [
            node.map.params for node in state.nodes() if isinstance(node, nodes.MapEntry)
        ]
        assert loop_indices[0] == [
            Axis.K.iteration_symbol(),
            Axis.J.iteration_symbol(),
            Axis.I.iteration_symbol(),
        ]

        builder = StencilBuilder(copy_forward_stencil, backend="dace:cpu_KJI")
        manager = SDFGManager(builder)

        sdfg = manager.sdfg_via_schedule_tree()

        # Expect LoopRegion for K outside
        loop_region: LoopRegion = list(sdfg.all_control_flow_blocks())[0]
        assert loop_region.loop_variable == Axis.K.iteration_symbol()

        # Expect JI Map and in loop_body state (#2)
        state = loop_region.start_block
        assert [node.map.params for node in state.nodes() if isinstance(node, nodes.MapEntry)] == [
            [Axis.J.iteration_symbol(), Axis.I.iteration_symbol()],
        ]


def test_dace_cpu_KJI_loop_structure_parallel():
    """
    Testing that parallel target (e.g. GPU or CPU with threading) will push the sequential
    loop inside the parallel kernel.
    """
    with OMPNumThreads(2):
        builder = StencilBuilder(copy_forward_stencil_2, backend="dace:cpu_KJI")
        manager = SDFGManager(builder)

        sdfg = manager.sdfg_via_schedule_tree()
        assert len(list(sdfg.states())) == 1, "expect one state"
        state = next(iter(sdfg.states()))

        # Expect a Map for IJ outside
        map_entry_nodes = [node for node in state.nodes() if isinstance(node, nodes.MapEntry)]
        assert len(map_entry_nodes) == 1, "expect one MapEntry node"
        assert map_entry_nodes[0].map.params == [
            Axis.J.iteration_symbol(),
            Axis.I.iteration_symbol(),
        ]

        # Expect LoopRegion for K inside map
        nsdfg_nodes = [node for node in state.nodes() if isinstance(node, nodes.NestedSDFG)]
        assert len(nsdfg_nodes) == 1
        for_nested_nodes = nsdfg_nodes[0].sdfg.nodes()
        assert len(for_nested_nodes) == 1
        loop_region = for_nested_nodes[0]
        assert isinstance(loop_region, LoopRegion)
        assert loop_region.loop_variable == Axis.K.iteration_symbol()


def test_dace_gpu_codegen_initializes_gpu_context():
    # Code generation only: no GPU needed.
    builder = StencilBuilder(copy_stencil, backend="dace:gpu")
    sources = DaCeExtGenerator("Copy", "m_copy", builder.backend)()
    code = sources["computation"]["computation.hpp"]

    # The generated program reads its streams from `__state->gpu_context`, which the wrapper
    # must set up because it never calls `__dace_init_<name>()`.
    match = re.search(r"new\s+dace::cuda::Context\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", code)
    assert match is not None
    context_init = f"dace::cuda::Context gpu_context({match.group(1)}, {match.group(2)});"
    context_attach = "dace_handle.gpu_context = &gpu_context;"
    program_call = code.rindex("__program_copy_stencil(")
    assert code.index(context_init) < code.index(context_attach) < program_call
    assert "gpu_context.lasterror" in code[program_call:]


def offset_j_in_temporary_stencil(
    in_field: Field[float],  # type: ignore
    out_field: Field[float],  # type: ignore
):
    with computation(PARALLEL), interval(...):
        # `tan` prevents the temporary from being inlined.
        tmp = tan(in_field)
        out_field = tmp[0, 1, 0]


def test_dace_gpu_splits_parallel_vertical_map(tmp_path):
    # A J-offset read of a temporary needs a sync between the two horizontal maps. Each must be
    # its own kernel, since the GPU codegen does not support device maps nested in a kernel.
    # Code generation only: no GPU needed.
    builder = StencilBuilder(offset_j_in_temporary_stencil, backend="dace:gpu").with_caching(
        "nocaching", output_path=tmp_path
    )
    sdfg = SDFGManager(builder).sdfg_via_schedule_tree()

    for map_entry, state in sdfg.all_nodes_recursive():
        if isinstance(map_entry, nodes.MapEntry):
            assert state.entry_node(map_entry) is None
            assert map_entry.map.params == ["__k", "__j", "__i"]

    DaCeExtGenerator("OffsetJ", "m_offset_j", builder.backend)()


def test_dace_gpu_codegen_is_asynchronous():
    # Stencil calls must not synchronize the GPU stream on exit.
    # Code generation only: no GPU needed.
    builder = StencilBuilder(copy_stencil, backend="dace:gpu")
    with dace_config.temporary_config():
        # The backend must disable it regardless of the user's DaCe config.
        dace_config.Config.set("compiler", "cuda", "synchronize_on_exit", value=True)
        sources = DaCeExtGenerator("Copy", "m_copy", builder.backend)()
    code = sources["computation"]["computation.hpp"]

    assert re.search(r"\b(cuda|hip)StreamSynchronize\b", code) is None
