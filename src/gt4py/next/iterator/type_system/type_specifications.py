# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Iterable, Literal

import frozendict

from gt4py.eve import datamodels as eve_datamodels
from gt4py.next import common
from gt4py.next.type_system import type_specifications as ts


class NamedRangeType(ts.TypeSpec):
    dim: common.Dimension


class OffsetLiteralType(ts.TypeSpec):
    value: str


class CartesianOffsetType(ts.TypeSpec):
    domain: common.Dimension
    codomain: common.Dimension


def _position_dims_converter(
    dims: Iterable[common.Dimension] | Literal["unknown"],
) -> tuple[common.Dimension, ...] | Literal["unknown"]:
    return dims if isinstance(dims, str) else tuple(dims)


class IteratorType(ts.DataType, ts.CallableType):
    position_dims: tuple[common.Dimension, ...] | Literal["unknown"] = eve_datamodels.field(
        converter=_position_dims_converter
    )
    defined_dims: eve_datamodels.Coerced[tuple[common.Dimension, ...]]
    element_type: ts.DataType


class ProgramType(ts.TypeSpec):
    params: eve_datamodels.Coerced[frozendict.frozendict[str, ts.DataType]]
