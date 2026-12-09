# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import operator

import pytest

from gt4py.next.common import Infinity, UnitRange, unit_range


@pytest.fixture(params=[Infinity.POSITIVE, Infinity.NEGATIVE])
def unbounded(request):
    yield request.param


def test_unbounded_add_sub(unbounded):
    assert unbounded + 1 == unbounded
    assert unbounded - 1 == unbounded


@pytest.mark.parametrize("value", [-1, 0, 1])
@pytest.mark.parametrize("op", [operator.le, operator.lt])
def test_unbounded_comparison_less(value, op):
    assert not op(Infinity.POSITIVE, value)
    assert op(value, Infinity.POSITIVE)

    assert op(Infinity.NEGATIVE, value)
    assert not op(value, Infinity.NEGATIVE)

    assert op(Infinity.NEGATIVE, Infinity.POSITIVE)


@pytest.mark.parametrize("value", [-1, 0, 1])
@pytest.mark.parametrize("op", [operator.ge, operator.gt])
def test_unbounded_comparison_greater(value, op):
    assert op(Infinity.POSITIVE, value)
    assert not op(value, Infinity.POSITIVE)

    assert not op(Infinity.NEGATIVE, value)
    assert op(value, Infinity.NEGATIVE)

    assert not op(Infinity.NEGATIVE, Infinity.POSITIVE)


def test_unbounded_eq(unbounded):
    assert unbounded == unbounded
    assert unbounded <= unbounded
    assert unbounded >= unbounded
    assert not unbounded < unbounded
    assert not unbounded > unbounded


@pytest.mark.parametrize("value", [-1, 0, 1])
def test_unbounded_max_min(value):
    assert max(Infinity.POSITIVE, value) == Infinity.POSITIVE
    assert min(Infinity.POSITIVE, value) == value
    assert max(Infinity.NEGATIVE, value) == value
    assert min(Infinity.NEGATIVE, value) == Infinity.NEGATIVE


def test_unbounded_str_and_repr():
    assert str(Infinity.POSITIVE) == "inf"
    assert str(Infinity.NEGATIVE) == "-inf"
    # the repr is the expression that evaluates to the member
    assert repr(Infinity.POSITIVE) == "Infinity.POSITIVE"
    assert repr(Infinity.NEGATIVE) == "Infinity.NEGATIVE"


@pytest.mark.parametrize(
    "rng, expected_str, expected_repr",
    [
        (UnitRange(0, 3), "(0:3)", "UnitRange(0, 3)"),
        (UnitRange.infinite(), "(-inf:inf)", "UnitRange(Infinity.NEGATIVE, Infinity.POSITIVE)"),
        (UnitRange(2, Infinity.POSITIVE), "(2:inf)", "UnitRange(2, Infinity.POSITIVE)"),
        (UnitRange(Infinity.NEGATIVE, 2), "(-inf:2)", "UnitRange(Infinity.NEGATIVE, 2)"),
    ],
)
def test_unit_range_str_and_repr(rng, expected_str, expected_repr):
    assert str(rng) == expected_str
    assert repr(rng) == expected_repr
    assert eval(repr(rng)) == rng


@pytest.mark.parametrize("empty_range", [UnitRange(1, 0), UnitRange(1, -1)])
def test_empty_range(empty_range):
    expected = UnitRange(0, 0)

    assert empty_range == expected
    assert empty_range.is_empty()


@pytest.fixture
def rng():
    return UnitRange(-5, 5)


def test_unit_range_length(rng):
    assert rng.start == -5
    assert rng.stop == 5
    assert len(rng) == 10


@pytest.mark.parametrize(
    "rng_like, expected",
    [
        ((2, 4), UnitRange(2, 4)),
        (range(2, 4), UnitRange(2, 4)),
        (UnitRange(2, 4), UnitRange(2, 4)),
        ((None, None), UnitRange(Infinity.NEGATIVE, Infinity.POSITIVE)),
        ((2, None), UnitRange(2, Infinity.POSITIVE)),
        ((None, 4), UnitRange(Infinity.NEGATIVE, 4)),
        (None, UnitRange(Infinity.NEGATIVE, Infinity.POSITIVE)),
    ],
)
def test_unit_range_like(rng_like, expected):
    assert unit_range(rng_like) == expected


def test_unit_range_repr(rng):
    assert repr(rng) == "UnitRange(-5, 5)"


def test_unit_range_iter(rng):
    actual = []
    expected = list(range(-5, 5))

    for elt in rng:
        actual.append(elt)

    assert actual == expected


def test_unit_range_get_item(rng):
    assert rng[-1] == 4
    assert rng[0] == -5
    assert rng[0:4] == UnitRange(-5, -1)
    assert rng[-4:] == UnitRange(1, 5)


def test_unit_range_index_error(rng):
    with pytest.raises(IndexError):
        rng[10]


def test_unit_range_slice_error(rng):
    with pytest.raises(ValueError):
        rng[1:2:5]


@pytest.mark.parametrize(
    "rng1, rng2, expected",
    [
        (UnitRange(0, 5), UnitRange(10, 15), UnitRange(0, 0)),
        (UnitRange(0, 5), UnitRange(5, 10), UnitRange(5, 5)),
        (UnitRange(0, 5), UnitRange(3, 7), UnitRange(3, 5)),
        (UnitRange(0, 5), UnitRange(1, 6), UnitRange(1, 5)),
        (UnitRange(0, 5), UnitRange(-5, 5), UnitRange(0, 5)),
        (UnitRange(0, 0), UnitRange(0, 5), UnitRange(0, 0)),
        (UnitRange(0, 0), UnitRange(0, 0), UnitRange(0, 0)),
    ],
)
def test_unit_range_intersection(rng1, rng2, expected):
    result = rng1 & rng2
    assert result == expected


@pytest.mark.parametrize(
    "rng1, rng2, expected",
    [
        (UnitRange(20, Infinity.POSITIVE), UnitRange(10, 15), UnitRange(0, 0)),
        (UnitRange(Infinity.NEGATIVE, 0), UnitRange(5, 10), UnitRange(0, 0)),
        (UnitRange(Infinity.NEGATIVE, 0), UnitRange(-10, 0), UnitRange(-10, 0)),
        (UnitRange(0, Infinity.POSITIVE), UnitRange(Infinity.NEGATIVE, 5), UnitRange(0, 5)),
        (
            UnitRange(Infinity.NEGATIVE, 0),
            UnitRange(Infinity.NEGATIVE, 5),
            UnitRange(Infinity.NEGATIVE, 0),
        ),
        (
            UnitRange(Infinity.NEGATIVE, Infinity.POSITIVE),
            UnitRange(Infinity.NEGATIVE, Infinity.POSITIVE),
            UnitRange(Infinity.NEGATIVE, Infinity.POSITIVE),
        ),
    ],
)
def test_unit_range_unbounded_intersection(rng1, rng2, expected):
    result = rng1 & rng2
    assert result == expected


@pytest.mark.parametrize(
    "rng",
    [
        UnitRange(Infinity.NEGATIVE, 0),
        UnitRange(0, Infinity.POSITIVE),
        UnitRange(Infinity.NEGATIVE, Infinity.POSITIVE),
    ],
)
def test_positive_infinite_range_len(rng):
    with pytest.raises(ValueError, match=r".*open.*"):
        len(rng)


def test_range_contains():
    assert 1 in UnitRange(0, 2)
    assert 1 not in UnitRange(0, 1)
    assert 1 in UnitRange(0, Infinity.POSITIVE)
    assert 1 in UnitRange(Infinity.NEGATIVE, 2)
    assert 1 in UnitRange(Infinity.NEGATIVE, Infinity.POSITIVE)
    assert "s" not in UnitRange(Infinity.NEGATIVE, Infinity.POSITIVE)


@pytest.mark.parametrize(
    "op, rng1, rng2, expected",
    [
        (operator.le, UnitRange(-1, 2), UnitRange(-2, 3), True),
        (operator.le, UnitRange(Infinity.NEGATIVE, 2), UnitRange(Infinity.NEGATIVE, 3), True),
        (operator.ge, UnitRange(-2, 3), UnitRange(-1, 2), True),
        (operator.ge, UnitRange(Infinity.NEGATIVE, 3), UnitRange(Infinity.NEGATIVE, 2), True),
        (operator.lt, UnitRange(-1, 2), UnitRange(-2, 2), True),
        (operator.lt, UnitRange(-2, 1), UnitRange(-2, 2), True),
        (operator.lt, UnitRange(Infinity.NEGATIVE, 2), UnitRange(Infinity.NEGATIVE, 3), True),
        (operator.gt, UnitRange(-2, 2), UnitRange(-1, 2), True),
        (operator.gt, UnitRange(-2, 2), UnitRange(-2, 1), True),
        (operator.gt, UnitRange(Infinity.NEGATIVE, 3), UnitRange(Infinity.NEGATIVE, 2), True),
        (operator.eq, UnitRange(Infinity.NEGATIVE, 2), UnitRange(Infinity.NEGATIVE, 2), True),
        (operator.ne, UnitRange(Infinity.NEGATIVE, 2), UnitRange(Infinity.NEGATIVE, 3), True),
        (operator.ne, UnitRange(Infinity.NEGATIVE, 2), UnitRange(Infinity.NEGATIVE, 2), False),
    ],
)
def test_range_comparison(op, rng1, rng2, expected):
    assert op(rng1, rng2) == expected
