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

from gt4py.next import common as gtx_common
from gt4py.next.program_processors.runners.dace import (
    lowering as gtx_dace_lowering,
    transformations as gtx_transformations,
)


IDim = gtx_common.Dimension("IDim")
JDim = gtx_common.Dimension("JDim")
KDim = gtx_common.Dimension("KDim", kind=gtx_common.DimensionKind.VERTICAL)

_sdfg_counter = itertools.count()


def _make_transient_access_sdfg(
    shape: tuple[int, ...],
    dims: list[gtx_common.Dimension],
) -> tuple[dace.SDFG, str]:
    """Create an SDFG with a transient array accessed by a Map over `dims`.

    The Map parameters and the Memlet subsets follow the GT4Py naming
    conventions, so they look like the output of the lowering.
    """
    sdfg = dace.SDFG(f"change_strides_sdfg_{next(_sdfg_counter)}")
    state = sdfg.add_state("state", is_start_block=True)
    sdfg.add_array("tmp", shape=shape, dtype=dace.float64, transient=True)

    map_ranges = [
        (gtx_dace_lowering.get_map_variable(dim), f"0:{size}") for dim, size in zip(dims, shape)
    ]
    memlet_idx = ",".join(var for var, _ in map_ranges)
    state.add_mapped_tasklet(
        "compute",
        map_ranges=map_ranges,
        inputs={"__in": dace.Memlet(f"tmp[{memlet_idx}]")},
        code="__out = __in + 1",
        outputs={"__out": dace.Memlet(f"tmp[{memlet_idx}]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, "tmp"


def _strides_of(sdfg: dace.SDFG, name: str) -> tuple[int, ...]:
    return tuple(int(stride) for stride in sdfg.arrays[name].strides)


def test_change_strides_unit_strides_dim():
    """The axis of the given dimension becomes the fastest varying one."""
    sdfg, tmp = _make_transient_access_sdfg(shape=(4, 5, 6), dims=[IDim, JDim, KDim])

    gtx_transformations.gt_change_strides(sdfg, unit_strides_dim=JDim)

    # JDim (axis 1) has stride 1, the other axes keep their relative order
    assert _strides_of(sdfg, tmp) == (5, 1, 20)
    sdfg.validate()


def test_change_strides_unit_strides_dim_not_accessed():
    """A transient that is not accessed along the given dimension keeps its strides."""
    # the Map only ranges over IDim and JDim, so KDim does not appear
    sdfg, tmp = _make_transient_access_sdfg(shape=(4, 5), dims=[IDim, JDim])
    strides_before = _strides_of(sdfg, tmp)

    gtx_transformations.gt_change_strides(sdfg, unit_strides_dim=KDim)

    # KDim is vertical: without access information the strides stay unchanged
    assert _strides_of(sdfg, tmp) == strides_before
    sdfg.validate()


def test_change_strides_unit_strides_dim_horizontal_fallback():
    """A horizontal dimension falls back to the kind-based layout without access information."""
    sdfg, tmp = _make_transient_access_sdfg(shape=(4, 5), dims=[IDim, JDim])

    # no access refers to the connectivity-like dimension 'CDim'
    c_dim = gtx_common.Dimension("CDim")
    gtx_transformations.gt_change_strides(sdfg, unit_strides_dim=c_dim)

    # fallback for horizontal dimensions: Fortran order, IDim is the first horizontal
    assert _strides_of(sdfg, tmp) == (1, 4)
    sdfg.validate()


def test_change_strides_prefered_direction_kind_horizontal():
    """The kind-based variant keeps its behaviour: transients are flipped to Fortran order."""
    sdfg, tmp = _make_transient_access_sdfg(shape=(4, 5, 6), dims=[IDim, JDim, KDim])

    gtx_transformations.gt_change_strides(
        sdfg, prefered_direction_kind=gtx_common.DimensionKind.HORIZONTAL
    )

    assert _strides_of(sdfg, tmp) == (1, 4, 20)
    sdfg.validate()


def test_change_strides_mutually_exclusive():
    sdfg, _ = _make_transient_access_sdfg(shape=(4, 5), dims=[IDim, JDim])

    with pytest.raises(ValueError, match="Specify either"):
        gtx_transformations.gt_change_strides(
            sdfg,
            prefered_direction_kind=gtx_common.DimensionKind.HORIZONTAL,
            unit_strides_dim=IDim,
        )
    with pytest.raises(ValueError, match="Specify either"):
        gtx_transformations.gt_change_strides(sdfg)


def test_gt_auto_optimize_mutually_exclusive():
    sdfg, _ = _make_transient_access_sdfg(shape=(4, 5), dims=[IDim, JDim])

    with pytest.raises(ValueError, match="Specified both"):
        gtx_transformations.gt_auto_optimize(
            sdfg,
            gpu=False,
            unit_strides_kind=gtx_common.DimensionKind.HORIZONTAL,
            unit_strides_dimension=IDim,
        )
