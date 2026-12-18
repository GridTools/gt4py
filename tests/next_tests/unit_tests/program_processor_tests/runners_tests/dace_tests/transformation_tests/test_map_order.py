# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import itertools

import dace
import pytest
import numpy as np

from gt4py.next import common as gtx_common
from gt4py.next.program_processors.runners.dace import (
    lowering as gtx_dace_lowering,
    transformations as gtx_transformations,
)

from gt4py.next.program_processors.runners.dace.transformations import auto_optimize

from . import util


class IHalfDim(gtx_common.StaggeredWith["IDim"], edge=True): ...


class IDim(gtx_common.StaggeredWith[IHalfDim]): ...


class JDim(gtx_common.CartesianDimension): ...


class KDim(gtx_common.CartesianDimension, kind=gtx_common.DimensionKind.VERTICAL): ...


class EDim(gtx_common.Dimension): ...


class VDim(gtx_common.Dimension): ...


class X(gtx_common.Dimension): ...


class XY(gtx_common.Dimension): ...


# names that need escaping in a map variable
class X_Y(gtx_common.Dimension): ...


class i_(gtx_common.Dimension): ...


def _perform_reorder_test(
    sdfg: dace.SDFG,
    unit_strides_dim: list[str],
    expected_order: list[str],
) -> None:
    """Performs the reorder transformation and test it.

    If `expected_order` is the empty list, then the transformation should not apply.
    """
    map_entries: list[dace.nodes.MapEntry] = util.count_nodes(sdfg, dace.nodes.MapEntry, True)
    assert len(map_entries) == 1
    map_entry: dace.nodes.MapEntry = map_entries[0]
    old_map_params = map_entry.map.params.copy()

    apply_count = sdfg.apply_transformations_repeated(
        gtx_transformations.MapIterationOrder(
            unit_strides_dims=unit_strides_dim,
        ),
        validate=True,
        validate_all=True,
    )
    new_map_params = map_entry.map.params.copy()

    if len(expected_order) == 0:
        assert apply_count == 0, (
            f"Expected that the transformation was not applied. New map order: {map_entry.map.params}"
        )
        return
    else:
        assert apply_count > 0, (
            f"Expected that the transformation was applied. Old map order: {map_entry.map.params}; Expected order: {expected_order}"
        )
        assert len(expected_order) == len(new_map_params)

    assert expected_order == new_map_params, (
        f"Expected map order {expected_order} but got {new_map_params} instead."
    )


def _make_test_sdfg(map_params: list[str]) -> dace.SDFG:
    """Generate an SDFG for the test."""
    sdfg = dace.SDFG(util.unique_name("gpu_promotable_sdfg"))
    state: dace.SDFGState = sdfg.add_state("state", is_start_block=True)
    dim = len(map_params)
    for aname in ["a", "b"]:
        sdfg.add_array(aname, shape=((4,) * dim), dtype=dace.float64, transient=False)

    state.add_mapped_tasklet(
        "mapped_tasklet",
        map_ranges=[(map_param, "0:4") for map_param in map_params],
        inputs={"__in": dace.Memlet("a[" + ",".join(map_params) + "]")},
        code="__out = __in + 1",
        outputs={"__out": dace.Memlet("b[" + ",".join(map_params) + "]")},
        external_edges=True,
    )
    sdfg.validate()

    return sdfg


def test_map_order_unit_strides_kind_1():
    e_param, k_param, v_param = (
        gtx_dace_lowering.get_map_variable(dim) for dim in (EDim, KDim, VDim)
    )
    sdfg = _make_test_sdfg([e_param, k_param, v_param])
    map_entrie: dace.nodes.MapEntry = util.count_nodes(sdfg, dace.nodes.MapEntry, True)[0]
    original_map_order = map_entrie.map.params.copy()
    assert not original_map_order[0].endswith("_vertical")

    gtx_transformations.gt_set_iteration_order(
        sdfg=sdfg,
        unit_strides_kind=gtx_common.DimensionKind.HORIZONTAL,
    )
    new_map_order = map_entrie.map.params.copy()

    # The first horizontal dimension has the smallest stride, so it must be innermost.
    assert new_map_order == [k_param, v_param, e_param]


@pytest.mark.parametrize("dims", itertools.permutations([IDim, JDim, KDim]))
def test_map_order_unit_strides_kind_first_dimension(dims):
    """The first dimension of the kind is innermost, independent of the initial order."""
    sdfg = _make_test_sdfg([gtx_dace_lowering.get_map_variable(dim) for dim in dims])
    map_entry: dace.nodes.MapEntry = util.count_nodes(sdfg, dace.nodes.MapEntry, True)[0]

    # Also ensures that the transformation is idempotent.
    for _ in range(2):
        gtx_transformations.gt_set_iteration_order(
            sdfg=sdfg, unit_strides_kind=gtx_common.DimensionKind.HORIZONTAL
        )
        assert map_entry.map.params == [
            gtx_dace_lowering.get_map_variable(dim) for dim in (KDim, JDim, IDim)
        ]


def test_map_order_unit_strides_kind_matches_canonical_order():
    """The order is given by the dimension names, also if one is the prefix of another."""
    dims = gtx_common.order_dimensions([XY, X])
    sdfg = _make_test_sdfg([gtx_dace_lowering.get_map_variable(dim) for dim in dims])
    map_entry: dace.nodes.MapEntry = util.count_nodes(sdfg, dace.nodes.MapEntry, True)[0]

    gtx_transformations.gt_set_iteration_order(
        sdfg=sdfg, unit_strides_kind=gtx_common.DimensionKind.HORIZONTAL
    )

    assert map_entry.map.params == [
        gtx_dace_lowering.get_map_variable(dim) for dim in reversed(dims)
    ]


def test_map_order_unit_strides_kind_2():
    sdfg = _make_test_sdfg(["EDim_horizontal", "VDim_horizontal"])
    map_entrie: dace.nodes.MapEntry = util.count_nodes(sdfg, dace.nodes.MapEntry, True)[0]
    original_map_order = map_entrie.map.params.copy()
    assert not original_map_order[0].endswith("_vertical")

    nb_applies = gtx_transformations.gt_set_iteration_order(
        sdfg=sdfg,
        unit_strides_kind=gtx_common.DimensionKind.VERTICAL,
    )
    new_map_order = map_entrie.map.params.copy()

    # Because there is no vertical, the transformation should not apply.
    assert nb_applies == 0
    assert original_map_order == new_map_order


@pytest.mark.parametrize("dim", [IDim, KDim, X_Y, i_, IHalfDim])
def test_get_dimension_tag_from_map_variable(dim):
    map_variable = gtx_dace_lowering.get_map_variable(dim)
    tag = gtx_dace_lowering.get_dimension_tag_from_map_variable(map_variable, dim.kind)
    assert tag == gtx_common.as_non_staggered(dim).tag


def test_map_order_unit_strides_kind_blocked_dimension():
    """The prefix added by `LoopBlocking` does not change the order."""
    sdfg = _make_test_sdfg(
        ["__gtx_coarse_" + gtx_dace_lowering.get_map_variable(IDim)]
        + [gtx_dace_lowering.get_map_variable(dim) for dim in (JDim, KDim)]
    )
    map_entry: dace.nodes.MapEntry = util.count_nodes(sdfg, dace.nodes.MapEntry, True)[0]
    i_param, j_param, k_param = map_entry.map.params

    gtx_transformations.gt_set_iteration_order(
        sdfg=sdfg, unit_strides_kind=gtx_common.DimensionKind.HORIZONTAL
    )

    assert map_entry.map.params == [k_param, j_param, i_param]


def test_map_order_unit_strides_dim_1():
    sdfg = _make_test_sdfg(["EDim", "KDim", "VDim"])
    _perform_reorder_test(sdfg, ["EDim", "VDim"], ["KDim", "VDim", "EDim"])


def test_map_order_unit_strides_dim_2():
    sdfg = _make_test_sdfg(["VDim", "KDim"])
    _perform_reorder_test(sdfg, ["EDim", "VDim"], ["KDim", "VDim"])


def test_map_order_unit_strides_dim_3():
    sdfg = _make_test_sdfg(["EDim", "KDim"])
    _perform_reorder_test(sdfg, ["EDim", "VDim"], ["KDim", "EDim"])


def test_map_order_unit_strides_dim_4():
    sdfg = _make_test_sdfg(["CDim", "KDim"])
    _perform_reorder_test(sdfg, ["EDim", "VDim"], [])


@pytest.mark.parametrize("gpu", [False, True])
def test_unit_strides_kind_map_order_matches_transient_strides(gpu, monkeypatch):
    """The inner most Map parameter indexes the axis of the transient with stride 1."""
    monkeypatch.setattr(gtx_transformations, "gt_gpu_transformation", lambda *_, **__: None)
    dims = (IDim, JDim, KDim)
    shape = (4, 5, 6)
    params = [gtx_dace_lowering.get_map_variable(dim) for dim in dims]
    index = ",".join(params)
    map_ranges = [(param, f"0:{size}") for param, size in zip(params, shape)]

    sdfg = dace.SDFG(util.unique_name("unit_strides_kind"))
    for name in ["a", "b", "t"]:
        sdfg.add_array(name, shape=shape, dtype=dace.float64, transient=(name == "t"))
    state = sdfg.add_state(is_start_block=True)
    for i, (src, dst) in enumerate([("a", "t"), ("t", "b")]):
        if i > 0:
            state = sdfg.add_state_after(state)
        state.add_mapped_tasklet(
            f"copy_{i}",
            map_ranges=map_ranges,
            inputs={"__in": dace.Memlet(f"{src}[{index}]")},
            code="__out = __in",
            outputs={"__out": dace.Memlet(f"{dst}[{index}]")},
            external_edges=True,
        )
    sdfg.validate()

    auto_optimize._gt_auto_configure_maps_and_strides(
        sdfg=sdfg,
        gpu=gpu,
        unit_strides_kind=gtx_common.DimensionKind.HORIZONTAL,
        gpu_block_size=None,
        gpu_launch_bounds=None,
        gpu_launch_factor=None,
        gpu_maxnreg=None,
        optimization_hooks={},
        gpu_block_size_spec=None,
        validate_all=False,
    )

    map_entries = util.count_nodes(sdfg, dace.nodes.MapEntry, True)
    assert len(map_entries) == 2
    assert all(me.map.params == [params[2], params[1], params[0]] for me in map_entries)
    assert sdfg.arrays["t"].strides == (1, 4, 20)
