# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Literal

from gt4py.eve import datamodels as eve_datamodels
from gt4py.next import common
from gt4py.next.type_system import type_specifications as ts


# Magic local dimension for the result of a `make_const_list`.
# A clean implementation will probably involve to tag the `make_const_list`
# with the neighborhood it is meant to be used with.
class ConstListDim(common.Dimension, kind=common.DimensionKind.LOCAL): ...


class NamedRangeType(ts.TypeSpec):
    dim: type[common.Dimension] = ts.dimension_field()


class OffsetLiteralType(ts.TypeSpec):
    value: ts.ScalarType | str


class CartesianOffsetType(ts.TypeSpec):
    domain: type[common.Dimension] = ts.dimension_field()
    codomain: type[common.Dimension] = ts.dimension_field()


class IteratorType(ts.DataType, ts.CallableType):
    position_dims: list[type[common.Dimension]] | Literal["unknown"] = eve_datamodels.field(
        converter=lambda dims: dims if dims == "unknown" else list(dims),
        validator=ts.check_dimensions,
    )
    defined_dims: list[type[common.Dimension]] = ts.dimension_list_field()
    element_type: ts.DataType


class ProgramType(ts.TypeSpec):
    params: dict[str, ts.DataType]
