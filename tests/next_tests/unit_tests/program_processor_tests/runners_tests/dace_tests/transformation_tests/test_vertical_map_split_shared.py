# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy
from contextlib import nullcontext

import dace
import numpy as np
import pytest
from dace.sdfg import nodes as dace_nodes

from gt4py.next.program_processors.runners.dace import transformations as gtx_transformations
from gt4py.next.program_processors.runners.dace.transformations import map_fusion_extended

from . import util


def _make_sdfg(
    *, upper_consumer=True, later_state=False, consumer_start=1, upper_start=3, indexed_reader=None
):
    sdfg = dace.SDFG("shared_output_bands")
    for name in ("input", "theta", "rho", "wind"):
        sdfg.add_array(name, [6, 12], dace.float64)
    state = sdfg.add_state()
    access = {name: state.add_access(name) for name in sdfg.arrays}
    _, producer, producer_exit = state.add_mapped_tasklet(
        "producer",
        {"i": "1:5", "k": "0:12"},
        {"a": dace.Memlet("input[i,k]")},
        "t = a + 1; r = a * 2",
        {"t": dace.Memlet("theta[i,k]"), "r": dace.Memlet("rho[i,k]")},
        input_nodes={access["input"]},
        output_nodes={access["theta"], access["rho"]},
        external_edges=True,
    )
    consumers = []
    for name, bounds, factor in [("lower", "0:3", 3), ("upper", f"{upper_start}:12", 4)]:
        if name == "upper" and not upper_consumer:
            continue
        inputs = {"t": dace.Memlet("theta[i,k]")}
        input_nodes = {access["theta"]}
        code = f"w = t * {factor}"
        if name == indexed_reader:
            inputs["values"] = dace.Memlet("input[0:6,0:12]")
            input_nodes.add(access["input"])
            code = "w = values[int(t) % 6, k]"
        _, entry, _ = state.add_mapped_tasklet(
            name,
            {"i": f"{consumer_start}:5", "k": bounds},
            inputs,
            code,
            {"w": dace.Memlet("wind[i,k]")},
            input_nodes=input_nodes,
            output_nodes={access["wind"]},
            external_edges=True,
        )
        consumers.append(entry)
    if later_state:
        sdfg.add_array("later", [6, 12], dace.float64)
        following = sdfg.add_state_after(state)
        following.add_mapped_tasklet(
            "read_external_output",
            {"i": "0:6", "k": "0:12"},
            {"t": dace.Memlet("theta[i,k]")},
            "out = t + 7",
            {"out": dace.Memlet("later[i,k]")},
            external_edges=True,
        )
    sdfg.validate()
    return sdfg, state, access, producer, producer_exit, consumers


@pytest.mark.parametrize("allow_shared_output", [False, True])
@pytest.mark.parametrize("fuse_map_fragments", [False, True])
@pytest.mark.parametrize("upper_consumer", [False, True])
def test_shared_output_split_preserves_values(
    allow_shared_output, fuse_map_fragments, upper_consumer
):
    sdfg, state, _, _, _, _ = _make_sdfg(upper_consumer=upper_consumer, later_state=True)
    external_descriptors = {name: desc.to_json() for name, desc in sdfg.arrays.items()}
    res, ref = util.make_sdfg_args(sdfg)
    util.compile_and_run_sdfg(sdfg, **ref)
    gtx_transformations.gt_vertical_map_split_fusion(
        sdfg,
        run_simplify=False,
        run_map_fusion=not fuse_map_fragments,
        consolidate_edges_only_if_not_extending=True,
        fuse_map_fragments=fuse_map_fragments,
        allow_shared_output=allow_shared_output,
        validate=True,
        validate_all=True,
    )
    maps = [node for node in state.nodes() if isinstance(node, dace_nodes.MapEntry)]
    assert len(maps) == (2 if allow_shared_output else 2 + upper_consumer)
    if allow_shared_output:
        assert {str(node.map.range) for node in maps} == {"1:5, 0:3", "1:5, 3:12"}
    for name, desc in external_descriptors.items():
        assert sdfg.arrays[name].to_json() == desc

    util.compile_and_run_sdfg(sdfg, **res)
    assert util.compare_sdfg_res(ref=ref, res=res)
    # Compare whole arrays so writes outside the transformed bands are checked too.
    for name in ref:
        np.testing.assert_allclose(res[name], ref[name], rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    "unsafe",
    [
        "shifted_read",
        "crossing_consumer",
        "overlapping_writes",
        "alias",
        "other_access",
        "dynamic",
        "reduction",
        "nonstandard_read_connector",
        "empty_read",
        "empty_write",
    ],
)
def test_shared_output_split_rejects_unsafe_partition(unsafe):
    sdfg, state, access, _, producer_exit, consumers = _make_sdfg()
    theta = access["theta"]
    if unsafe == "shifted_read":
        outer = next(edge for edge in state.out_edges(theta) if edge.dst is consumers[0])
        outer.data.subset = dace.subsets.Range.from_string("1:5, 1:4")
        for edge in state.out_edges_by_connector(consumers[0], "OUT_" + outer.dst_conn[3:]):
            edge.data.subset = dace.subsets.Range.from_string("i, k+1")
    elif unsafe == "crossing_consumer":
        sdfg.add_array("extra", [6, 12], dace.float64)
        state.add_mapped_tasklet(
            "crossing",
            {"i": "1:5", "k": "2:4"},
            {"t": dace.Memlet("theta[i,k]")},
            "out = t",
            {"out": dace.Memlet("extra[i,k]")},
            input_nodes={theta},
            external_edges=True,
        )
    elif unsafe == "overlapping_writes":
        state.add_mapped_tasklet(
            "overlap",
            {"i": "1:5", "k": "0:1"},
            {},
            "out = 0",
            {"out": dace.Memlet("theta[i,k]")},
            output_nodes={theta},
            external_edges=True,
        )
    elif unsafe == "alias":
        sdfg.arrays["theta"].may_alias = True
    elif unsafe == "other_access":
        state.add_access("theta")
    elif unsafe == "dynamic":
        next(iter(state.out_edges(theta))).data.dynamic = True
    elif unsafe == "reduction":
        next(iter(state.in_edges(theta))).data.wcr = "lambda a, b: a + b"
    elif unsafe == "nonstandard_read_connector":
        outer = next(edge for edge in state.out_edges(theta) if edge.dst is consumers[0])
        consumers[0].remove_in_connector(outer.dst_conn)
        consumers[0].add_in_connector("XX_theta")
        outer.dst_conn = "XX_theta"
    elif unsafe in ("empty_read", "empty_write"):
        inner_edges = (
            state.in_edges(producer_exit)
            if unsafe == "empty_write"
            else state.out_edges(consumers[0])
        )
        next(edge for edge in inner_edges if edge.data.data == "theta").data = dace.Memlet()
    before = sdfg.to_json()
    assert not map_fusion_extended.VerticalSplitMapRange.can_be_applied_to(
        sdfg,
        options={"allow_shared_output": True},
        first_map_exit=producer_exit,
        access_node=theta,
        second_map_entry=consumers[0],
    )
    assert sdfg.to_json() == before


def test_shared_output_split_respects_callback():
    sdfg, _, _, _, _, _ = _make_sdfg()
    before = sdfg.to_json()
    assert (
        gtx_transformations.gt_vertical_map_split_fusion(
            sdfg,
            run_simplify=False,
            run_map_fusion=False,
            consolidate_edges_only_if_not_extending=True,
            fuse_map_fragments=True,
            allow_shared_output=True,
            check_split_callback=lambda *args: False,
        )
        == 0
    )
    assert sdfg.to_json() == before


@pytest.mark.parametrize(
    "upper_first, lower_eligible, indexed_reader, expected_remainder",
    [
        (False, True, None, "1:5, 3:12"),
        (True, True, None, "1:5, 0:7"),
        (False, False, None, "1:5, 0:7"),
        (False, True, "lower", "1:5, 0:7"),
        (True, True, "upper", "1:5, 3:12"),
    ],
)
def test_shared_output_consumer_order(
    upper_first, lower_eligible, indexed_reader, expected_remainder
):
    # Leave a gap between the two consumers so their splits produce different map ranges.
    sdfg, state, access, _, _, consumers = _make_sdfg(upper_start=7, indexed_reader=indexed_reader)
    if not lower_eligible:
        # This consumer also needs a horizontal split. Only k splits are enabled below.
        consumers[0].map.range = dace.subsets.Range.from_string("2:5, 0:3")
        dace.sdfg.propagation.propagate_memlets_state(sdfg, state)
    if upper_first:
        lower = state.out_edges(access["theta"])[0]
        state.remove_edge(lower)
        state.add_edge(lower.src, lower.src_conn, lower.dst, lower.dst_conn, lower.data)

    gtx_transformations.gt_vertical_map_split_fusion(
        sdfg,
        run_simplify=False,
        run_map_fusion=False,
        consolidate_edges_only_if_not_extending=True,
        fuse_map_fragments=True,
        allow_shared_output=True,
        shared_output_split_dimension="k",
        validate_all=True,
    )
    maps = [node.map for node in state.nodes() if isinstance(node, dace_nodes.MapEntry)]
    assert expected_remainder in {str(map_.range) for map_ in maps}


def _first_temporary_split(sdfg, monkeypatch):
    applied = []
    apply = map_fusion_extended.VerticalSplitMapRange.apply

    def record_split(transformation, graph, sdfg):
        applied.append(transformation.second_map_entry)
        return apply(transformation, graph, sdfg)

    # Both readers can eventually fuse, so the final map count cannot tell us which went first.
    monkeypatch.setattr(map_fusion_extended.VerticalSplitMapRange, "apply", record_split)
    gtx_transformations.gt_vertical_map_split_fusion(
        sdfg,
        run_simplify=False,
        run_map_fusion=False,
        consolidate_edges_only_if_not_extending=True,
        fuse_map_fragments=True,
        validate_all=True,
    )
    return applied[0]


@pytest.mark.parametrize("indexed_reader", ["lower", "upper"])
def test_temporary_consumer_order(indexed_reader, monkeypatch):
    sdfg, _, _, _, _, readers = _make_sdfg(upper_start=7, indexed_reader=indexed_reader)
    sdfg.arrays["theta"].transient = True
    assert _first_temporary_split(sdfg, monkeypatch) is (
        readers[1] if indexed_reader == "lower" else readers[0]
    )


@pytest.mark.parametrize(
    "opaque_readers, expected",
    [
        ((), "upper"),
        (("upper",), "third"),
        (("upper", "third"), "lower"),
    ],
)
def test_tied_reader_scores(opaque_readers, expected, monkeypatch):
    sdfg, state, access, _, _, readers = _make_sdfg(upper_start=7, indexed_reader="lower")
    sdfg.arrays["theta"].transient = True
    sdfg.add_array("extra", [6, 12], dace.float64)
    _, third, _ = state.add_mapped_tasklet(
        "third",
        {"i": "1:5", "k": "7:12"},
        {"t": dace.Memlet("theta[i,k]")},
        "w = t",
        {"w": dace.Memlet("extra[i,k]")},
        input_nodes={access["theta"]},
        external_edges=True,
    )
    readers_by_name = {"lower": readers[0], "upper": readers[1], "third": third}
    # The heuristic can inspect Python tasklets only.
    for name in opaque_readers:
        (tasklet,) = state.scope_subgraph(
            readers_by_name[name], include_entry=False, include_exit=False
        ).nodes()
        tasklet.code = dace.properties.CodeBlock("w = t;", language=dace.Language.CPP)

    assert _first_temporary_split(sdfg, monkeypatch) is readers_by_name[expected]


def test_shared_output_split_can_be_selected_by_optimizer_hook():
    sdfg, state, _, _, _, _ = _make_sdfg()
    selected = []

    def select_theta(transformation, first_map, second_map, graph, sdfg):
        transformation.allow_shared_output = transformation.access_node.data == "theta"
        if transformation.allow_shared_output:
            selected.append(transformation.access_node.data)
        return True

    gtx_transformations.gt_auto_optimize(
        sdfg,
        gpu=False,
        optimization_hooks={
            gtx_transformations.GT4PyAutoOptHook.TopLevelDataFlowVerticalSplitCallBack: select_theta
        },
        validate=True,
        validate_all=True,
    )
    assert selected
    assert len([node for node in state.nodes() if isinstance(node, dace_nodes.MapEntry)]) == 2


@pytest.mark.parametrize(
    "enabled, selected, expected_maps",
    [
        (None, None, 3),
        (False, ["theta"], 3),
        (True, None, 2),
        (True, ["theta"], 2),
        (True, ["rho"], 3),
        (True, [], 3),
    ],
)
def test_shared_output_split_auto_optimizer_option(tmp_path, enabled, selected, expected_maps):
    sdfg, state, _, _, _, _ = _make_sdfg()
    options = {} if enabled is None else {"vertical_split_allow_shared_output": enabled}
    if selected is not None:
        options["vertical_split_shared_output_data"] = selected
    expected_warning = (
        "Shared-output selection is ignored"
        if not enabled and selected is not None
        else "no data is eligible for shared-output splitting"
        if selected == []
        else None
    )
    with pytest.warns(UserWarning, match=expected_warning) if expected_warning else nullcontext():
        gtx_transformations.gt_auto_optimize(
            sdfg, gpu=False, validate=True, validate_all=True, **options
        )
    assert sum(isinstance(node, dace_nodes.MapEntry) for node in state.nodes()) == expected_maps
    assert all(not sdfg.arrays[name].transient for name in ("theta", "rho", "wind"))
    rng = np.random.default_rng(42)
    args = {name: rng.random((6, 12)) for name in ("input", "theta", "rho", "wind")}
    expected = copy.deepcopy(args)
    expected["theta"][1:5] = args["input"][1:5] + 1
    expected["rho"][1:5] = args["input"][1:5] * 2
    expected["wind"][1:5, :3] = expected["theta"][1:5, :3] * 3
    expected["wind"][1:5, 3:] = expected["theta"][1:5, 3:] * 4
    sdfg.build_folder = str(tmp_path / "build")
    sdfg.compile()(**args)
    for name in expected:
        np.testing.assert_allclose(args[name], expected[name], rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    "dimension, consumer_start, expected",
    [("k", 1, 2), ("k", 2, 3), ("i", 1, 3), ("missing", 1, 3)],
)
def test_shared_output_split_dimension_selection(dimension, consumer_start, expected):
    sdfg, state, _, _, _, _ = _make_sdfg(consumer_start=consumer_start)
    gtx_transformations.gt_auto_optimize(
        sdfg,
        gpu=False,
        vertical_split_allow_shared_output=True,
        vertical_split_shared_output_data=("theta",),
        vertical_split_shared_output_dimension=dimension,
        validate=True,
        validate_all=True,
    )
    assert sum(isinstance(node, dace_nodes.MapEntry) for node in state.nodes()) == expected


@pytest.mark.parametrize("transient", [False, True])
def test_split_rejects_aliasing_arrays(transient):
    sdfg, _, access, _, producer_exit, consumers = _make_sdfg()
    sdfg.arrays["theta"].transient = transient
    sdfg.arrays["theta"].may_alias = True
    before = sdfg.to_json()
    assert not map_fusion_extended.VerticalSplitMapRange.can_be_applied_to(
        sdfg,
        options={"allow_shared_output": True},
        first_map_exit=producer_exit,
        access_node=access["theta"],
        second_map_entry=consumers[0],
    )
    assert sdfg.to_json() == before


def test_shared_output_translated_indices_remain_unchanged():
    sdfg, state, _, _, _, _ = _make_sdfg()
    for node in state.nodes():
        if isinstance(node, dace_nodes.MapEntry):
            node.map.range = dace.subsets.Range(
                [
                    (start + 50, end + 50, step) if index == 0 else (start, end, step)
                    for index, (start, end, step) in enumerate(node.map.range)
                ]
            )
    for edge in state.edges():
        for name in ("subset", "other_subset"):
            subset = getattr(edge.data, name)
            if subset is not None and "i" in str(subset):
                setattr(
                    edge.data,
                    name,
                    dace.subsets.Range.from_string(str(subset).replace("i", "(i-50)")),
                )
    sdfg.validate()
    before = sdfg.to_json()
    assert (
        gtx_transformations.gt_vertical_map_split_fusion(
            sdfg,
            run_simplify=False,
            run_map_fusion=False,
            consolidate_edges_only_if_not_extending=True,
            fuse_map_fragments=True,
            allow_shared_output=True,
        )
        == 0
    )
    assert sdfg.to_json() == before


@pytest.mark.parametrize("alias", [None, "rho"])
def test_shared_output_multiple_connecting_arrays(alias):
    sdfg, state, access, _, producer_exit, consumers = _make_sdfg()
    for entry, factor in zip(consumers, (3, 4), strict=True):
        tasklet = next(
            node
            for node in state.scope_subgraph(entry).nodes()
            if isinstance(node, dace_nodes.Tasklet)
        )
        tasklet.add_in_connector("r")
        state.add_memlet_path(
            access["rho"], entry, tasklet, dst_conn="r", memlet=dace.Memlet("rho[i,k]")
        )
        tasklet.code = dace.properties.CodeBlock(f"w = t * {factor} + r")
    if alias:
        sdfg.arrays[alias].may_alias = True
        before = sdfg.to_json()
        assert not map_fusion_extended.VerticalSplitMapRange.can_be_applied_to(
            sdfg,
            options={"allow_shared_output": True},
            first_map_exit=producer_exit,
            access_node=access["theta"],
            second_map_entry=consumers[0],
        )
        assert sdfg.to_json() == before
        return
    sdfg.validate()
    res, ref = util.make_sdfg_args(sdfg)
    util.compile_and_run_sdfg(sdfg, **ref)
    gtx_transformations.gt_vertical_map_split_fusion(
        sdfg,
        run_simplify=False,
        run_map_fusion=False,
        consolidate_edges_only_if_not_extending=True,
        fuse_map_fragments=True,
        allow_shared_output=True,
        validate=True,
        validate_all=True,
    )
    assert len(util.count_nodes(sdfg, dace_nodes.MapEntry, return_nodes=True)) == 2
    util.compile_and_run_sdfg(sdfg, **res)
    for name in ref:
        np.testing.assert_allclose(res[name], ref[name], rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"shared_output_data": ["theta"]}, "Shared-output selection is ignored"),
        ({"shared_output_split_dimension": "k"}, "Shared-output selection is ignored"),
        (
            {"allow_shared_output": True, "shared_output_data": []},
            "no data is eligible for shared-output splitting",
        ),
    ],
)
def test_shared_output_direct_options_warn_once(options, message):
    with pytest.warns(UserWarning, match=message) as warnings:
        transform = map_fusion_extended.VerticalSplitMapRange(**options)
    assert len(warnings) == 1
    assert not transform.allow_shared_output
