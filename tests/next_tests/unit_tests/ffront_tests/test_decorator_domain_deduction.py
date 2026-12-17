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


class HDim(gtx.CartesianDimension, kind=gtx.DimensionKind.HORIZONTAL): ...


class VDim(gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL): ...


class Dim(gtx.Dimension): ...


class LocalDim(gtx.Dimension, kind=gtx.DimensionKind.LOCAL): ...


CartesianOffset = gtx.FieldOffset("CartesianOffset", source=Dim, target=(Dim,))
UnstructuredOffset = gtx.FieldOffset(LocalDim.tag, source=Dim, target=(Dim, LocalDim))


def test_domain_deduction_cartesian():
    assert _deduce_grid_type(None, {CartesianOffset}) == gtx.GridType.CARTESIAN
    assert _deduce_grid_type(None, {Dim}) == gtx.GridType.CARTESIAN


def test_domain_deduction_unstructured():
    assert _deduce_grid_type(None, {UnstructuredOffset}) == gtx.GridType.UNSTRUCTURED
    assert _deduce_grid_type(None, {LocalDim}) == gtx.GridType.UNSTRUCTURED
    # source and target are different dimensions -> not Cartesian
    CrossKindOffset = gtx.FieldOffset("CrossKind", source=HDim, target=(VDim,))
    assert _deduce_grid_type(None, {CrossKindOffset}) == gtx.GridType.UNSTRUCTURED
    # source and target share the tag but differ in kind: different dimensions
    SameTagVDim = gtx.common.get_dimension(
        HDim.tag, gtx.DimensionKind.VERTICAL, cartesian=gtx.common.CartesianAxis.AXIS
    )
    SameTagOffset = gtx.FieldOffset("SameTag", source=HDim, target=(SameTagVDim,))
    assert _deduce_grid_type(None, {SameTagOffset}) == gtx.GridType.UNSTRUCTURED
    # LOCAL self-loop is unstructured
    LocalSelfOffset = gtx.FieldOffset("LocalSelf", source=LocalDim, target=(LocalDim,))
    assert _deduce_grid_type(None, {LocalSelfOffset}) == gtx.GridType.UNSTRUCTURED


def test_domain_complies_with_request_cartesian():
    assert _deduce_grid_type(gtx.GridType.CARTESIAN, {CartesianOffset}) == gtx.GridType.CARTESIAN
    with pytest.raises(ValueError, match="unstructured.*FieldOffset.*found"):
        _deduce_grid_type(gtx.GridType.CARTESIAN, {UnstructuredOffset})
        _deduce_grid_type(gtx.GridType.CARTESIAN, {LocalDim})


def test_domain_complies_with_request_unstructured():
    assert (
        _deduce_grid_type(gtx.GridType.UNSTRUCTURED, {UnstructuredOffset})
        == gtx.GridType.UNSTRUCTURED
    )
    # unstructured is ok, even if we don't have unstructured offsets
    assert (
        _deduce_grid_type(gtx.GridType.UNSTRUCTURED, {CartesianOffset}) == gtx.GridType.UNSTRUCTURED
    )
