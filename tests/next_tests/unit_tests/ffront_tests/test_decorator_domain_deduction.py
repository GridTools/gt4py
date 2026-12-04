# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import gt4py.next as gtx
from gt4py.next.ffront.transform_utils import _deduce_grid_type


class HDim(gtx.CartesianAxisIndex, kind=gtx.DimensionKind.HORIZONTAL): ...


class VDim(gtx.CartesianAxisIndex, kind=gtx.DimensionKind.VERTICAL): ...


class Dim(gtx.DimensionIndex): ...


class UnstructuredOffset(gtx.NeighborConnectivity[Dim, Dim]):
    class Local(gtx.LocalDimensionIndex): ...


LocalDim = UnstructuredOffset.Local


class CrossKind(gtx.NeighborConnectivity[HDim, VDim]):
    class Local(gtx.LocalDimensionIndex): ...


def test_domain_deduction_cartesian():
    assert _deduce_grid_type(None, {HDim, VDim}) == gtx.GridType.CARTESIAN
    assert _deduce_grid_type(None, {Dim}) == gtx.GridType.CARTESIAN


def test_domain_deduction_unstructured():
    assert _deduce_grid_type(None, {UnstructuredOffset}) == gtx.GridType.UNSTRUCTURED
    assert _deduce_grid_type(None, {LocalDim}) == gtx.GridType.UNSTRUCTURED
    # a connectivity is unstructured even between Cartesian axes
    assert _deduce_grid_type(None, {CrossKind}) == gtx.GridType.UNSTRUCTURED


def test_domain_complies_with_request_cartesian():
    assert _deduce_grid_type(gtx.GridType.CARTESIAN, {HDim}) == gtx.GridType.CARTESIAN
    for offset_or_dim in (UnstructuredOffset, LocalDim):
        with pytest.raises(ValueError, match="'NeighborConnectivity' or a local dimension"):
            _deduce_grid_type(gtx.GridType.CARTESIAN, {offset_or_dim})


def test_domain_complies_with_request_unstructured():
    assert (
        _deduce_grid_type(gtx.GridType.UNSTRUCTURED, {UnstructuredOffset})
        == gtx.GridType.UNSTRUCTURED
    )
    # unstructured is ok, even if we don't have unstructured offsets
    assert _deduce_grid_type(gtx.GridType.UNSTRUCTURED, {HDim}) == gtx.GridType.UNSTRUCTURED
