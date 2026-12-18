# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import re
from typing import Optional, Pattern

import pytest

import gt4py.next.common as common
from gt4py.next.common import (
    Dimension,
    DimensionKind,
    Domain,
    Infinity,
    UnitRange,
    index_range,
    promote_dims,
)

from next_tests.unit_tests.common_tests.dims import CARTESIAN_SHIFT_CASES, IDim, JDim, KDim

V2E = Dimension("V2E", kind=DimensionKind.LOCAL)
E2C2V = Dimension("E2C2V", kind=DimensionKind.LOCAL)


@pytest.mark.parametrize(
    "index_range_like", [(IDim, (2, 4)), (IDim, range(2, 4)), (IDim, UnitRange(2, 4))]
)
def test_index_range_like(index_range_like):
    assert index_range(index_range_like) == (IDim, UnitRange(2, 4))


@pytest.mark.parametrize(
    "obj, expected",
    [
        (slice(IDim(1), IDim(3)), True),
        (slice(IDim(1), IDim(3), 1), True),
        (slice(IDim(1), None), True),
        (slice(None, IDim(3)), True),
        (slice(None, None), False),
        (slice(IDim(1), 7), False),
        (slice(IDim(1), IDim(3), 2), False),
        (IDim(1), False),
    ],
)
def test_is_index_slice(obj, expected):
    assert common.is_index_slice(obj) is expected


def dimension_promotion_cases() -> list[
    tuple[list[list[Dimension]], list[Dimension] | None, None | Pattern]
]:
    raw_list = [
        # list of list of dimensions, expected result, expected error message
        ([[IDim, JDim], [IDim]], [IDim, JDim], None),
        ([[JDim], [IDim, JDim]], [IDim, JDim], None),
        ([[JDim, KDim], [IDim, JDim]], [IDim, JDim, KDim], None),
        (
            [[IDim, JDim], [JDim, IDim]],
            None,
            "Dimensions 'JDim[horizontal], IDim[horizontal]' are not ordered correctly, expected 'IDim[horizontal], JDim[horizontal]'.",
        ),
        ([[JDim, KDim], [IDim, KDim]], [IDim, JDim, KDim], None),
        (
            [[KDim, JDim], [IDim, KDim]],
            None,
            "Dimensions 'KDim[vertical], JDim[horizontal]' are not ordered correctly, expected 'JDim[horizontal], KDim[vertical]'.",
        ),
        (
            [[JDim, V2E], [IDim, E2C2V, KDim]],
            None,
            "There are more than one dimension with DimensionKind 'LOCAL'.",
        ),
        ([[JDim, V2E], [IDim, KDim]], [IDim, JDim, V2E, KDim], None),
        # a dimension and its staggered counterpart must not be promoted into the same field
        (
            [[IDim], [common.flip_staggered(IDim)]],
            None,
            "staggered counterpart must not appear together",
        ),
    ]
    return [
        ([[el for el in arg] for arg in args], [el for el in result] if result else result, msg)
        for args, result, msg in raw_list
    ]


@pytest.mark.parametrize("dim_list,expected_result,expected_error_msg", dimension_promotion_cases())
def test_dimension_promotion(
    dim_list: list[list[Dimension]],
    expected_result: Optional[list[Dimension]],
    expected_error_msg: Optional[str],
):
    if expected_result:
        assert promote_dims(*dim_list) == expected_result
    else:
        with pytest.raises(Exception) as exc_info:
            promote_dims(*dim_list)

        assert exc_info.match(re.escape(expected_error_msg))


def test_dimension_promotion_repeated_calls():
    I, K = Dimension("I"), Dimension("K", kind=DimensionKind.VERTICAL)

    first = promote_dims([I], [K])
    first.append(Dimension("J"))

    assert promote_dims([I], [K]) == [I, K]
    for _ in range(2):
        with pytest.raises(ValueError, match="not ordered correctly"):
            promote_dims([K, I])
        with pytest.raises(ValueError, match="not ordered correctly"):
            common.check_dims([K, I])


@pytest.mark.parametrize("dim, offset, exp_codomain, exp_offset", CARTESIAN_SHIFT_CASES)
def test_cartesian_shift(dim, offset, exp_codomain, exp_offset):
    shift_offset, codomain = common.cartesian_shift(dim, offset)
    assert codomain == exp_codomain
    assert shift_offset == exp_offset and type(shift_offset) is int


class TestDimensionComparisonOperators:
    """Test Dimension comparison operators return correct Domain objects."""

    def test_gt(self):
        result = IDim > 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(4, Infinity.POSITIVE),))

    def test_ge(self):
        result = IDim >= 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(3, Infinity.POSITIVE),))

    def test_lt(self):
        result = IDim < 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(Infinity.NEGATIVE, 3),))

    def test_le(self):
        result = IDim <= 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(Infinity.NEGATIVE, 4),))

    def test_eq_int(self):
        result = IDim == 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(3, 4),))

    def test_ne_int(self):
        """Dimension.__ne__ with int raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            IDim != 3

    def test_reverse_gt(self):
        assert (5 > IDim) == (IDim < 5)

    def test_reverse_ge(self):
        assert (5 >= IDim) == (IDim <= 5)

    def test_reverse_lt(self):
        assert (5 < IDim) == (IDim > 5)

    def test_reverse_le(self):
        assert (5 <= IDim) == (IDim >= 5)

    def test_reverse_eq(self):
        assert (3 == IDim) == (IDim == 3)

    def test_reverse_ne(self):
        with pytest.raises(NotImplementedError):
            3 != IDim
