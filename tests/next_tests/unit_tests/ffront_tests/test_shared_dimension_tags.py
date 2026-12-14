# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Two different dimensions with one tag cannot be used in one program."""

import pytest

import gt4py.next as gtx
from gt4py.next import common


class IDim(gtx.CartesianDimension): ...


# the same tag as `IDim`, but another kind: what a re-run notebook cell declares after changing it
IDimVertical = common.DimensionId(
    IDim.tag, common.DimensionKind.VERTICAL, is_cartesian_axis=True
).to_dimension()


@gtx.field_operator
def copy(x: gtx.Field[gtx.Dims[IDim], gtx.float64]) -> gtx.Field[gtx.Dims[IDim], gtx.float64]:
    return x


@gtx.field_operator
def copy_vertical(
    x: gtx.Field[gtx.Dims[IDimVertical], gtx.float64],
) -> gtx.Field[gtx.Dims[IDimVertical], gtx.float64]:
    return x


@gtx.program
def one_dimension(x: gtx.Field[gtx.Dims[IDim], gtx.float64]):
    copy(x, out=x)


@gtx.program
def both_in_the_parameters(
    x: gtx.Field[gtx.Dims[IDim], gtx.float64], y: gtx.Field[gtx.Dims[IDimVertical], gtx.float64]
):
    copy(x, out=x)


@gtx.program
def both_in_the_parameters_and_the_calls(
    x: gtx.Field[gtx.Dims[IDim], gtx.float64], y: gtx.Field[gtx.Dims[IDimVertical], gtx.float64]
):
    copy(x, out=x)
    copy_vertical(y, out=y)


def test_the_dimensions_are_different():
    assert IDim is not IDimVertical
    assert IDim.tag == IDimVertical.tag


def test_a_program_on_one_of_them_is_lowered():
    assert one_dimension.gtir.id == "one_dimension"


@pytest.mark.parametrize(
    "program",
    [both_in_the_parameters, both_in_the_parameters_and_the_calls],
    ids=lambda p: p.__name__,
)
def test_a_program_on_both_cannot_be_lowered(program):
    with pytest.raises(ValueError, match=f"share the tag '{IDim.tag}'"):
        program.gtir
