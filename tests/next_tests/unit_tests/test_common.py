# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import io
import itertools
import operator
import pickle
import types
import re
from typing import Optional, Pattern

import numpy as np
import pytest

import gt4py.next.common as common
from gt4py import next as gtx
from gt4py._core import definitions as core_defs, ndarray_utils as core_ndarray_utils
from gt4py.next.common import (
    CartesianAxisIndex,
    Dimension,
    DimensionIndex,
    DimensionKind,
    DimensionRange,
    Domain,
    Infinity,
    UnitRange,
    dimension_range,
    domain,
    promote_dims,
    unit_range,
)
from gt4py.next.embedded import array_ops


class X(CartesianAxisIndex): ...


class Y(CartesianAxisIndex): ...


class Z(CartesianAxisIndex): ...


class Foo(DimensionIndex): ...


class J(CartesianAxisIndex): ...


class K(CartesianAxisIndex): ...


class I(common.CartesianAxisIndex): ...


class I_half(common.CartesianAxisIndex): ...


class C2E(DimensionIndex, kind=DimensionKind.LOCAL): ...


class V2E(DimensionIndex, kind=DimensionKind.LOCAL): ...


class E2V(DimensionIndex, kind=DimensionKind.LOCAL): ...


class E2C(DimensionIndex, kind=DimensionKind.LOCAL): ...


class E2C2V(DimensionIndex, kind=DimensionKind.LOCAL): ...


class ECDim(DimensionIndex): ...


class IDim(CartesianAxisIndex): ...


class JDim(CartesianAxisIndex): ...


class KDim(CartesianAxisIndex, kind=DimensionKind.VERTICAL): ...


IHalfDim = common.flip_staggered(IDim)


@pytest.fixture
def a_domain():
    return Domain(
        DimensionRange(IDim, UnitRange(0, 10)),
        DimensionRange(JDim, UnitRange(5, 15)),
        DimensionRange(KDim, UnitRange(20, 30)),
    )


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


@pytest.mark.parametrize(
    "dimension_range_like", [(IDim, (2, 4)), (IDim, range(2, 4)), (IDim, UnitRange(2, 4))]
)
def test_dimension_range_like(dimension_range_like):
    assert dimension_range(dimension_range_like) == (IDim, UnitRange(2, 4))


@pytest.mark.parametrize(
    "selection, expected",
    [
        (IDim(3), "IDim=3"),
        (IDim.at(0, 9), "IDim=(0:9)"),
        (IDim.at(None, 3), "IDim=(-inf:3)"),
        (IDim.at(3, None), "IDim=(3:inf)"),
    ],
)
def test_dimension_selection_str(selection, expected):
    # a point and a range print alike, by the dimension's short name
    assert str(selection) == expected


class TestDimensionAt:
    def test_one_integer_is_a_point(self):
        point = IDim.at(3)
        assert point == IDim(3) and type(point) is IDim

    @pytest.mark.parametrize("value", [0, -3, np.int32(5)])
    def test_point_is_absolute(self, value):
        assert IDim.at(value) == IDim(int(value))

    def test_point_on_a_staggered_dimension(self):
        assert type(common.Staggered[IDim].at(1)) is common.Staggered[IDim]

    @pytest.mark.parametrize(
        "args, expected",
        [
            ((0, 10), UnitRange(0, 10)),
            ((-5, -2), UnitRange(-5, -2)),
            ((None, 10), UnitRange(Infinity.NEGATIVE, 10)),
            ((0, None), UnitRange(0, Infinity.POSITIVE)),
            ((None, None), UnitRange.infinite()),
            ((UnitRange(2, 4),), UnitRange(2, 4)),
            ((range(2, 4),), UnitRange(2, 4)),
            ((range(2, 4, 1),), UnitRange(2, 4)),
        ],
    )
    def test_range(self, args, expected):
        assert IDim.at(*args) == DimensionRange(IDim, expected)

    @pytest.mark.parametrize("args", [(), (0, 1, 2), (slice(0, 1),), ("0",), (1.0,), (0, "1")])
    def test_invalid_arguments(self, args):
        with pytest.raises(TypeError, match=r"'IDim.at\(\)' takes"):
            IDim.at(*args)

    def test_range_with_step(self):
        with pytest.raises(ValueError, match="step"):
            IDim.at(range(0, 10, 2))

    def test_not_visible_on_an_index(self):
        assert not hasattr(IDim(3), "at")

    def test_cannot_be_shadowed(self):
        with pytest.raises(TypeError, match="'at'"):

            class _Shadowing(DimensionIndex):
                def at(self) -> None: ...


class TestDimensionSelection:
    """A point (a `DimensionIndex` instance) and a range on a dimension are read alike."""

    @pytest.mark.parametrize(
        "selection, value",
        [(IDim(3), 3), (IDim.at(3), 3), (IDim.at(0, 10), UnitRange(0, 10))],
    )
    def test_dim_and_value(self, selection, value):
        assert selection.dim is IDim and selection.value == value

    def test_dimension_slice(self):
        assert common.is_dimension_slice(slice(IDim(0), IDim(10)))
        assert common.is_dimension_slice(slice(IDim(0), None))
        assert common.is_dimension_slice(slice(None, IDim(10)))
        assert common.is_dimension_slice(slice(IDim(0), IDim(10), 1))
        assert not common.is_dimension_slice(slice(IDim(0), IDim(10), 2))
        assert not common.is_dimension_slice(slice(0, 10))
        assert not common.is_dimension_slice(slice(None))
        assert not common.is_dimension_slice(slice(IDim(0), 10))
        assert not common.is_dimension_slice(IDim(0))

    def test_dimension_slice_alias_is_lazy(self):
        # `slice` is not subscriptable at runtime, so the alias must never be evaluated
        assert common.DimensionSlice.__name__ == "DimensionSlice"
        assert common.DimensionSlice[IDim] is not None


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
def test_is_dimension_slice(obj, expected):
    assert common.is_dimension_slice(obj) is expected


def test_domain_length(a_domain):
    assert len(a_domain) == 3


@pytest.mark.parametrize(
    "empty_domain, expected",
    [
        (Domain(), False),
        (Domain(DimensionRange(IDim, UnitRange(0, 10))), False),
        (Domain(DimensionRange(IDim, UnitRange(0, 0))), True),
        (
            Domain(DimensionRange(IDim, UnitRange(0, 0)), DimensionRange(JDim, UnitRange(0, 1))),
            True,
        ),
        (
            Domain(DimensionRange(IDim, UnitRange(0, 1)), DimensionRange(JDim, UnitRange(0, 0))),
            True,
        ),
    ],
)
def test_empty_domain(empty_domain, expected):
    assert empty_domain.is_empty() == expected


@pytest.mark.parametrize(
    "domain_like",
    [
        (Domain(dims=(IDim, JDim), ranges=(UnitRange(2, 4), UnitRange(3, 5)))),
        ((IDim, (2, 4)), (JDim, (3, 5))),
        ({IDim: (2, 4), JDim: (3, 5)}),
    ],
)
def test_domain_like(domain_like):
    assert domain(domain_like) == Domain(
        dims=(IDim, JDim), ranges=(UnitRange(2, 4), UnitRange(3, 5))
    )


def test_domain_iteration(a_domain):
    iterated_values = [val for val in a_domain]
    assert iterated_values == list(zip(a_domain.dims, a_domain.ranges))


def test_domain_contains_dimension_range(a_domain):
    assert (IDim, UnitRange(0, 10)) in a_domain
    assert (IDim, UnitRange(-5, 5)) not in a_domain


@pytest.mark.parametrize(
    "second_domain, expected",
    [
        (
            Domain(dims=(IDim, JDim), ranges=(UnitRange(2, 12), UnitRange(7, 17))),
            Domain(
                dims=(IDim, JDim, KDim),
                ranges=(UnitRange(2, 10), UnitRange(7, 15), UnitRange(20, 30)),
            ),
        ),
        (
            Domain(dims=(IDim, KDim), ranges=(UnitRange(2, 12), UnitRange(7, 27))),
            Domain(
                dims=(IDim, JDim, KDim),
                ranges=(UnitRange(2, 10), UnitRange(5, 15), UnitRange(20, 27)),
            ),
        ),
        (
            Domain(dims=(JDim, KDim), ranges=(UnitRange(2, 12), UnitRange(4, 27))),
            Domain(
                dims=(IDim, JDim, KDim),
                ranges=(UnitRange(0, 10), UnitRange(5, 12), UnitRange(20, 27)),
            ),
        ),
    ],
)
def test_domain_intersection_different_dimensions(a_domain, second_domain, expected):
    result_domain = a_domain & second_domain
    print(result_domain)

    assert result_domain == expected


@pytest.mark.parametrize(
    "index, expected",
    [
        (0, (IDim, UnitRange(0, 10))),
        (1, (JDim, UnitRange(5, 15))),
        (2, (KDim, UnitRange(20, 30))),
        (-1, (KDim, UnitRange(20, 30))),
        (-2, (JDim, UnitRange(5, 15))),
    ],
)
def test_domain_integer_indexing(a_domain, index, expected):
    result = a_domain[index]
    assert result == expected


@pytest.mark.parametrize(
    "slice_obj, expected",
    [
        (slice(0, 2), ((IDim, UnitRange(0, 10)), (JDim, UnitRange(5, 15)))),
        (slice(1, None), ((JDim, UnitRange(5, 15)), (KDim, UnitRange(20, 30)))),
    ],
)
def test_domain_slice_indexing(a_domain, slice_obj, expected):
    result = a_domain[slice_obj]
    assert isinstance(result, Domain)
    assert len(result) == len(expected)
    assert all(res == exp for res, exp in zip(result, expected))


@pytest.mark.parametrize(
    "index, expected_result", [(JDim, (JDim, UnitRange(5, 15))), (KDim, (KDim, UnitRange(20, 30)))]
)
def test_domain_dimension_indexing(a_domain, index, expected_result):
    result = a_domain[index]
    assert result == expected_result


def test_domain_indexing_dimension_missing(a_domain):
    with pytest.raises(KeyError, match=r"No Dimension of type .* is present in the Domain."):
        a_domain[ECDim]


def test_domain_indexing_invalid_type(a_domain):
    with pytest.raises(
        KeyError, match="Invalid index type, must be either int, slice, or Dimension."
    ):
        a_domain["foo"]


def test_domain_repeat_dims():
    dims = (IDim, JDim, IDim)
    ranges = (UnitRange(0, 5), UnitRange(0, 8), UnitRange(0, 3))
    with pytest.raises(NotImplementedError, match=r"Domain dimensions must be unique, not .*"):
        Domain(dims=dims, ranges=ranges)


def test_domain_dims_ranges_length_mismatch():
    with pytest.raises(
        ValueError,
        match=r"Number of provided dimensions \(\d+\) does not match number of provided ranges \(\d+\)",
    ):
        dims = [X, Y, Z]
        ranges = [UnitRange(0, 1), UnitRange(0, 1)]
        Domain(dims=dims, ranges=ranges)


def test_domain_slice_at():
    # Create a sample domain
    domain = Domain(
        DimensionRange(IDim, UnitRange(0, 10)),
        DimensionRange(JDim, UnitRange(5, 15)),
        DimensionRange(KDim, UnitRange(20, 30)),
    )

    # Test indexing with slices
    result = domain.slice_at[slice(2, 5), slice(5, 7), slice(7, 10)]
    expected_result = Domain(
        DimensionRange(IDim, UnitRange(2, 5)),
        DimensionRange(JDim, UnitRange(10, 12)),
        DimensionRange(KDim, UnitRange(27, 30)),
    )
    assert result == expected_result

    # Test indexing with out-of-range slices
    result = domain.slice_at[slice(2, 15), slice(5, 7), slice(7, 10)]
    expected_result = Domain(
        DimensionRange(IDim, UnitRange(2, 10)),
        DimensionRange(JDim, UnitRange(10, 12)),
        DimensionRange(KDim, UnitRange(27, 30)),
    )
    assert result == expected_result

    # Test indexing with incorrect types
    with pytest.raises(TypeError):
        domain.slice_at["a", 7, 25]

    # Test indexing with incorrect number of indices
    with pytest.raises(ValueError, match="not match the number of dimensions"):
        domain.slice_at[slice(2, 5), slice(7, 10)]


def test_domain_dim_index():
    dims = [X, Y, Z]
    ranges = [UnitRange(0, 1), UnitRange(0, 1), UnitRange(0, 1)]
    domain = Domain(dims=dims, ranges=ranges)

    assert domain.dim_index(Y) == 1

    assert domain.dim_index(Foo) is None


def test_domain_pop():
    dims = [X, Y, Z]
    ranges = [UnitRange(0, 1), UnitRange(0, 1), UnitRange(0, 1)]
    domain = Domain(dims=dims, ranges=ranges)

    assert domain.pop(X) == Domain(dims=dims[1:], ranges=ranges[1:])

    assert domain.pop(0) == Domain(dims=dims[1:], ranges=ranges[1:])

    assert domain.pop(-1) == Domain(dims=dims[:-1], ranges=ranges[:-1])


@pytest.mark.parametrize(
    "index, dimension_ranges, domain, expected",
    [
        # Valid index and dimension ranges
        (
            0,
            [DimensionRange(X, UnitRange(100, 110))],
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(J, UnitRange(0, 10)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
            Domain(
                DimensionRange(X, UnitRange(100, 110)),
                DimensionRange(J, UnitRange(0, 10)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
        ),
        (
            1,
            [DimensionRange(X, UnitRange(100, 110))],
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(J, UnitRange(0, 10)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(X, UnitRange(100, 110)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
        ),
        (
            -1,
            [DimensionRange(X, UnitRange(100, 110))],
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(J, UnitRange(0, 10)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(J, UnitRange(0, 10)),
                DimensionRange(X, UnitRange(100, 110)),
            ),
        ),
        (
            J,
            [
                DimensionRange(X, UnitRange(100, 110)),
                DimensionRange(Z, UnitRange(100, 110)),
            ],
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(J, UnitRange(0, 10)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(X, UnitRange(100, 110)),
                DimensionRange(Z, UnitRange(100, 110)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
        ),
        # Invalid indices
        (
            3,
            [DimensionRange(X, UnitRange(100, 110))],
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(J, UnitRange(0, 10)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
            IndexError,
        ),
        (
            -4,
            [DimensionRange(X, UnitRange(100, 110))],
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(J, UnitRange(0, 10)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
            IndexError,
        ),
        (
            Foo,
            [DimensionRange(X, UnitRange(100, 110))],
            Domain(
                DimensionRange(I, UnitRange(0, 10)),
                DimensionRange(J, UnitRange(0, 10)),
                DimensionRange(K, UnitRange(0, 10)),
            ),
            ValueError,
        ),
    ],
)
def test_domain_replace(index, dimension_ranges, domain, expected):
    if expected is ValueError:
        with pytest.raises(ValueError):
            domain.replace(index, *dimension_ranges)
    elif expected is IndexError:
        with pytest.raises(IndexError):
            domain.replace(index, *dimension_ranges)
    else:
        new_domain = domain.replace(index, *dimension_ranges)
        assert new_domain == expected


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
    I, K = IDim, KDim

    first = promote_dims([I], [K])
    first.append(JDim)

    assert promote_dims([I], [K]) == [I, K]
    for _ in range(2):
        with pytest.raises(ValueError, match="not ordered correctly"):
            promote_dims([K, I])
        with pytest.raises(ValueError, match="not ordered correctly"):
            common.check_dims([K, I])


def _read_only(array):
    array = array.copy()
    array.flags.writeable = False
    return array


def _buffer_info(array) -> common.BufferInfo:
    return array_ops.of(array).buffer_info(array)


_BASE = np.arange(5 * 6 * 7, dtype=np.float64).reshape(5, 6, 7)


class TestBufferInfo:
    @pytest.mark.parametrize(
        "array",
        [
            _BASE,
            _BASE[1:4, 2:, 3:5],
            _BASE.transpose(2, 0, 1),
            _BASE[::-1, :, ::-2],
            np.asfortranarray(_BASE.astype(np.float32)),
            np.asarray(3.0),
            _BASE > 3,
            np.arange(10, dtype=np.int32),
            np.arange(10, dtype=np.uint16),
            _read_only(_BASE),
        ],
        ids=[
            "contiguous",
            "view",
            "transposed",
            "negative_strides",
            "fortran_float32",
            "0d",
            "bool",
            "int32",
            "uint16",
            "read_only",
        ],
    )
    def test_numpy(self, array):
        buffer_info = _buffer_info(array)

        assert buffer_info.data_ptr == array.__array_interface__["data"][0]
        assert buffer_info.shape == array.shape
        assert buffer_info.elem_strides == tuple(s // array.itemsize for s in array.strides)
        assert buffer_info.dtype == core_defs.dtype(array.dtype)
        assert buffer_info.device == core_defs.Device(core_defs.DeviceType.CPU, 0)

    def test_array_api_strict(self):
        import array_api_strict as xps

        array = xps.reshape(xps.arange(5 * 6 * 7, dtype=xps.float64), (5, 6, 7))[1:4, 2:, 3:5]
        # The wrapped NumPy array is the only witness that does not go through DLPack.
        wrapped = array._array

        buffer_info = _buffer_info(array)

        assert buffer_info.data_ptr == wrapped.__array_interface__["data"][0]
        assert buffer_info.shape == wrapped.shape
        assert buffer_info.elem_strides == tuple(s // wrapped.itemsize for s in wrapped.strides)
        assert buffer_info.dtype == core_defs.dtype(np.float64)
        assert buffer_info.device == core_defs.Device(core_defs.DeviceType.CPU, 0)

    @pytest.mark.requires_gpu
    @pytest.mark.parametrize(
        "key",
        [
            (slice(None),),
            (slice(1, 4), slice(2, None), slice(3, 5)),
            (slice(None, None, -1), slice(None), slice(None, None, -2)),
        ],
        ids=["contiguous", "view", "negative_strides"],
    )
    def test_cupy(self, key):
        cp = pytest.importorskip("cupy")
        array = cp.arange(5 * 6 * 7, dtype=cp.float64).reshape(5, 6, 7)[key]

        try:
            buffer_info = _buffer_info(array)
        except BufferError:
            # CuPy before cupy#10228 exports negative strides divided as unsigned integers.
            assert any(s < 0 for s in array.strides)
            return

        assert buffer_info.data_ptr == array.data.ptr
        assert buffer_info.shape == array.shape
        assert buffer_info.elem_strides == tuple(s // array.itemsize for s in array.strides)
        assert buffer_info.dtype == core_defs.dtype(np.float64)
        assert buffer_info.device == core_defs.Device(core_defs.CUPY_DEVICE_TYPE, array.device.id)

    @pytest.mark.parametrize(
        "platform", ["cpu", pytest.param("gpu", marks=pytest.mark.requires_gpu)]
    )
    def test_jax(self, platform):
        jax = pytest.importorskip("jax")
        devices = [d for d in jax.devices() if d.platform == platform] or (
            jax.devices("cpu") if platform == "cpu" else []
        )
        if not devices:
            pytest.skip(f"JAX has no '{platform}' device")
        array = jax.device_put(jax.numpy.zeros((5, 6, 7), dtype=jax.numpy.int32), devices[0])

        buffer_info = _buffer_info(array)

        assert buffer_info.data_ptr == array.unsafe_buffer_pointer()
        assert buffer_info.shape == (5, 6, 7)
        assert buffer_info.elem_strides == (42, 7, 1)
        assert buffer_info.dtype == core_defs.dtype(np.int32)
        assert buffer_info.device == core_defs.Device(*array.__dlpack_device__())

    @pytest.mark.parametrize(
        "platform", ["cpu", pytest.param("gpu", marks=pytest.mark.requires_gpu)]
    )
    def test_jax_non_default_layout(self, platform):
        jax = pytest.importorskip("jax")
        jax_layout = pytest.importorskip("jax.experimental.layout")
        devices = [d for d in jax.devices() if d.platform == platform] or (
            jax.devices("cpu") if platform == "cpu" else []
        )
        if not devices:
            pytest.skip(f"JAX has no '{platform}' device")
        array = jax.device_put(
            jax.numpy.arange(24, dtype=jax.numpy.float32).reshape(2, 3, 4),
            jax_layout.Format(
                jax_layout.Layout(major_to_minor=(2, 0, 1)),
                jax.sharding.SingleDeviceSharding(devices[0]),
            ),
        )

        buffer_info = _buffer_info(array)

        assert buffer_info.data_ptr == array.unsafe_buffer_pointer()
        assert buffer_info.elem_strides == (3, 1, 6)

    def test_reexported_from_core(self):
        assert common.BufferInfo is core_ndarray_utils.BufferInfo

    @pytest.mark.parametrize("array", [_BASE, _BASE[1:4, ::-1]], ids=["contiguous", "view"])
    def test_array_ops_entry_point_is_from_dlpack(self, array):
        assert _buffer_info(array) == core_ndarray_utils.BufferInfo.from_dlpack(array)


#: `(dim, offset, expected codomain, expected index offset)` of Cartesian shifts.
_CARTESIAN_SHIFT_CASES = [
    (IDim, 3, IDim, 3),
    (IDim, 2.0, IDim, 2),
    (IDim, 0.5, IHalfDim, 1),
    (IDim, -0.5, IHalfDim, 0),
    (IDim, 1.5, IHalfDim, 2),
    (IDim, -1.5, IHalfDim, -1),
    (IHalfDim, 0.5, IDim, 0),
    (IHalfDim, -0.5, IDim, -1),
]


class TestCartesianConnectivity:
    def test_for_translation(self):
        offset = 5

        result = common.CartesianConnectivity.for_translation(I, offset)
        assert isinstance(result, common.CartesianConnectivity)
        assert result.domain_dim == I
        assert result.codomain == I
        assert result.offset == offset

    def test_for_relocation(self):

        result = common.CartesianConnectivity.for_relocation(I, I_half)
        assert isinstance(result, common.CartesianConnectivity)
        assert result.domain_dim == I_half
        assert result.codomain == I
        assert result.offset == 0

    @pytest.mark.parametrize("dim, offset, exp_codomain, exp_offset", _CARTESIAN_SHIFT_CASES)
    def test_connectivity_for_cartesian_shift(self, dim, offset, exp_codomain, exp_offset):
        conn = common.connectivity_for_cartesian_shift(dim, offset)
        assert conn.domain_dim == dim
        assert conn.codomain == exp_codomain
        assert conn.offset == exp_offset


@pytest.mark.parametrize("dim, offset, exp_codomain, exp_offset", _CARTESIAN_SHIFT_CASES)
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


class TestDomainAndOperator:
    """Test Domain.__and__ (intersection)."""

    def test_same_dim(self):
        d1 = Domain(dims=(IDim,), ranges=(UnitRange(0, 5),))
        d2 = Domain(dims=(IDim,), ranges=(UnitRange(3, 8),))
        assert (d1 & d2) == Domain(dims=(IDim,), ranges=(UnitRange(3, 5),))

    def test_different_dims(self):
        d1 = Domain(dims=(IDim,), ranges=(UnitRange(0, 5),))
        d2 = Domain(dims=(JDim,), ranges=(UnitRange(2, 4),))
        result = d1 & d2
        assert result == Domain(dims=(IDim, JDim), ranges=(UnitRange(0, 5), UnitRange(2, 4)))


class TestDomainOrOperator:
    """Test Domain.__or__ (union) — 1D only."""

    def test_same_dim_overlapping(self):
        d1 = Domain(dims=(IDim,), ranges=(UnitRange(0, 5),))
        d2 = Domain(dims=(IDim,), ranges=(UnitRange(3, 8),))
        result = d1 | d2
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(0, 8),))

    def test_same_dim_disjoint_raises(self):
        d1 = Domain(dims=(IDim,), ranges=(UnitRange(0, 3),))
        d2 = Domain(dims=(IDim,), ranges=(UnitRange(5, 8),))
        with pytest.raises(NotImplementedError):
            d1 | d2

    def test_multidim_raises(self):
        d1 = Domain(dims=(IDim, JDim), ranges=(UnitRange(0, 3), UnitRange(0, 3)))
        d2 = Domain(dims=(IDim, JDim), ranges=(UnitRange(5, 8), UnitRange(5, 8)))
        with pytest.raises(NotImplementedError):
            d1 | d2

    def test_different_dims_raises(self):
        d1 = Domain(dims=(IDim,), ranges=(UnitRange(0, 5),))
        d2 = Domain(dims=(JDim,), ranges=(UnitRange(3, 10),))
        with pytest.raises(NotImplementedError, match="different dimensions"):
            d1 | d2


def test_gt_dims_are_unqualified_names():
    """
    `__gt_dims__` is the interop protocol with `gt4py.cartesian`, which names axes by their bare
    names (`"I"`, `"J"`, `"K"`). A dimension's `tag` is its qualified name (ADR 0030), which
    cartesian would not recognize, and would then transpose the array wrongly.
    """
    field = gtx.as_field([IDim, JDim], np.zeros((2, 3)))
    assert field.__gt_dims__ == ("IDim", "JDim")


class TestStaggered:
    def test_interned(self):
        assert common.Staggered[KDim] is common.Staggered[KDim]
        assert common.is_staggered(common.Staggered[KDim])
        assert common.flip_staggered(common.Staggered[KDim]) is KDim

    def test_a_dimension_cannot_be_staggered_twice(self):
        with pytest.raises(TypeError, match="is already staggered"):
            common.Staggered[common.Staggered[KDim]]
        with pytest.raises(TypeError, match="is already staggered"):
            common.Staggered[KDim][KDim]

    @pytest.mark.parametrize(
        "dim, match",
        [
            (ECDim, "is not a declared Cartesian axis"),  # a mesh location
            (V2E, "is not a declared Cartesian axis"),  # a local dimension
            (DimensionIndex, "is not a declared Cartesian axis"),
            (common.AnyCartesianAxisIndex, "is not a declared Cartesian axis"),
        ],
    )
    def test_only_a_declared_axis_can_be_staggered(self, dim, match):
        with pytest.raises(TypeError, match=match):
            common.Staggered[dim]

    def test_a_staggered_dimension_is_an_axis_but_not_a_declared_one(self):
        assert issubclass(common.Staggered[KDim], common.AnyCartesianAxisIndex)
        assert not issubclass(common.Staggered[KDim], common.CartesianAxisIndex)
        assert not issubclass(common.Staggered[KDim], KDim)

    def test_pickles_through_its_base(self):
        staggered = common.Staggered[KDim]
        assert pickle.loads(pickle.dumps(staggered)) is staggered
        assert pickle.loads(pickle.dumps(common.Staggered)) is common.Staggered
        field = gtx.as_field([staggered], np.arange(3.0))
        assert pickle.loads(pickle.dumps(field)).domain.dims == (staggered,)


class TestDimensionDefinition:
    def test_tag_format(self):
        assert IDim.tag == f"{__name__}:IDim"
        assert common.Staggered[KDim].tag == f"gt4py.next.common.dimensions:Staggered[{KDim.tag}]"

    def test_computed_once_per_class(self):
        assert common.dimension_definition(IDim) is common.dimension_definition(IDim)

    def test_fields(self):
        definition = common.dimension_definition(common.Staggered[KDim])
        assert definition.kind is common.DimensionKind.VERTICAL
        assert definition.is_cartesian_axis is True
        assert definition.base == common.dimension_definition(KDim)
        assert common.dimension_definition(ECDim).is_cartesian_axis is False

    def test_staggered_helpers_on_definitions(self):
        k = common.dimension_definition(KDim)
        assert common.flip_staggered(k) == common.dimension_definition(common.Staggered[KDim])
        assert common.flip_staggered(common.flip_staggered(k)) == k
        assert common.as_non_staggered(common.flip_staggered(k)) == k
        with pytest.raises(TypeError, match="is not a declared Cartesian axis"):
            common.flip_staggered(common.dimension_definition(ECDim))

    def test_from_tag_roundtrip(self):
        for dim in (IDim, common.Staggered[KDim], ECDim):
            definition = common.dimension_definition(dim)
            assert (
                common.DimensionDefinition.from_tag(
                    definition.tag, definition.kind, is_cartesian_axis=definition.is_cartesian_axis
                )
                == definition
            )

    def test_pickles_by_value(self):
        definition = common.dimension_definition(common.Staggered[KDim])
        data = pickle.dumps(definition)
        assert __name__.encode() in data  # the tag is a string in the stream...
        assert pickle.loads(data) == definition

        class _NoGlobals(pickle.Unpickler):
            def find_class(self, module, name):
                # ...and no class other than the definition's own machinery is referenced
                assert module.startswith("gt4py.") or module in ("builtins", "copyreg"), module
                return super().find_class(module, name)

        assert _NoGlobals(io.BytesIO(data)).load() == definition

    def test_is_cartesian_axis(self):
        assert common.is_cartesian_axis(IDim)
        assert common.is_cartesian_axis(common.dimension_definition(IDim))
        assert not common.is_cartesian_axis(common.dimension_definition(V2E))

    def test_a_cartesian_axis_is_not_local(self):
        with pytest.raises(TypeError, match="cannot have kind 'local'"):
            exec(
                "class LocalAxis(CartesianAxisIndex, kind=DimensionKind.LOCAL): ...",
                {"CartesianAxisIndex": CartesianAxisIndex, "DimensionKind": common.DimensionKind},
            )

    def test_must_be_declared_at_module_level(self):
        with pytest.raises(TypeError, match="must be declared at module level"):

            class _Local(CartesianAxisIndex): ...

    @pytest.mark.parametrize(
        "make",
        [
            lambda: common.DimensionMeta("Made", (CartesianAxisIndex,), {}),
            lambda: type(IDim)("Made", (DimensionIndex,), {"__module__": __name__}),
            lambda: types.new_class("Made", (DimensionIndex,)),
        ],
    )
    def test_must_be_declared_with_a_class_statement(self, make):
        with pytest.raises(TypeError, match="must be declared with a 'class' statement"):
            make()

    @pytest.mark.parametrize(
        "body, match",
        [
            ("def helper(self): ...", "declares 'helper'"),
            ("size = 3", "declares 'size'"),
            ("x: int", "declares '__annotat"),
            ("__slots__ = ('x',)", "cannot declare '__slots__'"),
        ],
    )
    def test_body_must_be_empty(self, body, match):
        with pytest.raises(TypeError, match=match):
            _redeclare(f"class Redeclared(CartesianAxisIndex):\n    {body}")

    def test_body_may_have_a_docstring_and_the_kind(self):
        dim = _redeclare(
            "class Redeclared(CartesianAxisIndex):\n"
            "    'A documented dimension.'\n"
            "    kind = DimensionKind.VERTICAL\n"
            "    __slots__ = ()"
        )
        assert dim.kind is common.DimensionKind.VERTICAL

    def test_kind_is_normalized_and_fixed(self):
        dim = _redeclare("class Redeclared(DimensionIndex, kind='local'): ...")
        assert dim.kind is common.DimensionKind.LOCAL
        with pytest.raises(ValueError, match="not a valid DimensionKind"):
            _redeclare("class Redeclared(DimensionIndex, kind='diagonal'): ...")
        with pytest.raises(AttributeError, match="cannot be changed"):
            dim.kind = common.DimensionKind.VERTICAL

    @pytest.mark.parametrize(
        "bases",
        ["IDim", "Mixin, DimensionIndex", "AnyCartesianAxisIndex", "Staggered"],
    )
    def test_must_subclass_one_declaration_base(self, bases):
        with pytest.raises(
            TypeError, match="must subclass exactly one|cannot subclass a staggered"
        ):
            _redeclare(f"class Mixin: ...\nclass Redeclared({bases}): ...")

    @pytest.mark.parametrize(
        "base", [DimensionIndex, common.AnyCartesianAxisIndex, CartesianAxisIndex, common.Staggered]
    )
    def test_declaration_bases_are_not_dimensions(self, base):
        from gt4py.next import fingerprinting

        with pytest.raises(TypeError, match="not a dimension"):
            common.dimension_definition(base)
        with pytest.raises(ValueError, match="not their base classes"):
            Domain(dims=(base,), ranges=(UnitRange(0, 3),))
        assert base == base and base != IDim and hash(base) == hash(base)
        assert str(base) == repr(base) == f"<class '{base.__module__}.{base.__qualname__}'>"
        # e.g. in an annotation of a fingerprinted function
        assert fingerprinting.strict_fingerprinter(base)
        assert fingerprinting.strict_fingerprinter(type[base])
        assert fingerprinting.strict_fingerprinter(list[type[base]])
        assert pickle.loads(pickle.dumps(base)) is base

    def test_declaration_bases_cannot_be_staggered(self):
        with pytest.raises(TypeError, match="cannot be staggered"):
            common.Staggered[CartesianAxisIndex]
        with pytest.raises(TypeError, match="not a Cartesian axis"):
            CartesianAxisIndex + 1


def _redeclare(source: str = "class Redeclared(CartesianAxisIndex): ...") -> common.Dimension:
    """Declare `Redeclared` as a re-run notebook cell would: a new class each time, same tag."""
    namespace = {
        "__name__": __name__,
        "CartesianAxisIndex": CartesianAxisIndex,
        "DimensionIndex": DimensionIndex,
        "DimensionKind": common.DimensionKind,
        "AnyCartesianAxisIndex": common.AnyCartesianAxisIndex,
        "Staggered": common.Staggered,
        "IDim": IDim,
    }
    exec(source, namespace)
    return namespace["Redeclared"]


class TestDimensionEquality:
    def test_a_redeclared_dimension_is_the_same_dimension(self):
        first, second = _redeclare(), _redeclare()
        assert first is not second
        assert first == second and not first != second
        assert hash(first) == hash(second)
        assert {first: 1}[second] == 1
        assert first(3) == second(3) and hash(first(3)) == hash(second(3))
        assert common.Staggered[first] == common.Staggered[second]
        assert common.Staggered[first] != first

    @pytest.mark.parametrize(
        "source",
        [
            "class Redeclared(CartesianAxisIndex, kind=DimensionKind.VERTICAL): ...",
            "class Redeclared(DimensionIndex): ...",
        ],
    )
    def test_a_different_kind_or_axis_is_a_different_dimension(self, source):
        first, other = _redeclare(), _redeclare(source)
        assert first != other and not first == other
        assert first(3) != other(3)

    def test_a_different_name_is_a_different_dimension(self):
        assert IDim != JDim and not IDim == JDim
        assert IDim != common.Staggered[IDim]

    def test_pickled_as_its_definition(self):
        # the loaded class where there is one, also for a staggered or nested dimension
        for dim in (IDim, common.Staggered[IDim], V2E):
            assert pickle.loads(pickle.dumps(dim)) is dim
        assert pickle.loads(pickle.dumps(DimensionIndex)) is DimensionIndex
        # a class its module does not (or no longer) have is rebuilt as an equal one
        first, second = _redeclare(), _redeclare()
        for dim in (first, common.Staggered[first]):
            loaded = pickle.loads(pickle.dumps(dim))
            assert loaded is not dim and loaded == dim
        field = gtx.as_field([second], np.arange(3.0))
        assert pickle.loads(pickle.dumps(field)).domain == field.domain

    def test_a_class_does_not_hash_like_its_definition(self):
        # a class and its definition are not interchangeable: caches keyed by both keep them apart
        assert hash(IDim) != hash(common.dimension_definition(IDim))
        assert common.dimension_definition(IDim) not in {IDim}

    def test_repr_is_distinct_from_the_class(self):
        definition = common.dimension_definition(IDim)
        assert repr(definition) == f"DimensionDefinition({IDim.tag}, horizontal, cartesian_axis)"
        assert repr(definition) != repr(IDim)
        assert str(definition) == str(IDim) == "IDim[horizontal]"  # the display form is shared

    @pytest.mark.parametrize(
        "comparison",
        [
            lambda r, c: r == c,
            lambda r, c: c == r,
            lambda r, c: r != c,
            lambda r, c: c != r,
            lambda r, c: c in [r],
        ],
    )
    def test_ref_vs_class_comparison_raises(self, comparison):
        with pytest.raises(TypeError, match="missing a conversion"):
            comparison(common.dimension_definition(IDim), IDim)

    def test_hash_based_lookups_cannot_be_guarded(self):
        # documented limitation: the hashes differ, so `__eq__` is never consulted
        definition = common.dimension_definition(IDim)
        assert IDim not in {definition}
        assert {definition: 1}.get(IDim) is None

    def test_interned(self):
        definition = common.dimension_definition(common.Staggered[KDim])
        fields = {f.name: getattr(definition, f.name) for f in dataclasses.fields(definition)}
        assert common.DimensionDefinition(**fields) is definition
        assert pickle.loads(pickle.dumps(definition)) is definition
        assert (
            common.DimensionDefinition.from_tag(
                definition.tag, definition.kind, is_cartesian_axis=True
            )
            is definition
        )
        assert dataclasses.replace(definition) is definition

    def test_rejected_construction_leaves_the_interned_ref_intact(self):
        definition = common.dimension_definition(IDim)
        # a string kind is coerced *before* the lookup: same interned object, still an enum
        assert (
            common.DimensionDefinition(definition.module, definition.qualname, "horizontal", True)
            is definition
        )
        assert definition.kind is common.DimensionKind.HORIZONTAL
        with pytest.raises(ValueError):
            common.DimensionDefinition(definition.module, definition.qualname, "sideways", True)
        with pytest.raises(ValueError, match="cannot have kind 'local'"):
            common.DimensionDefinition(definition.module, definition.qualname, "local", True)
        with pytest.raises(TypeError, match="must be a 'bool'"):
            common.DimensionDefinition(
                definition.module, definition.qualname, "horizontal", "cartesian_axis"
            )
        assert definition.kind is common.DimensionKind.HORIZONTAL
        assert definition.is_cartesian_axis is True
        assert common.dimension_definition(IDim) is definition

    def test_interning_under_contention(self):
        import concurrent.futures
        import threading

        barrier = threading.Barrier(8)

        def build(i: int) -> common.DimensionDefinition:
            barrier.wait()
            return common.DimensionDefinition(
                "contention_mod", f"Dim{i // 8}", "horizontal"
            )  # 8 threads race on each name

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            definitions = list(pool.map(build, range(8 * 50)))
        for i in range(0, len(definitions), 8):
            assert all(r is definitions[i] for r in definitions[i : i + 8])

    def test_hash_is_not_pickled_or_fingerprinted(self):
        from gt4py.next import fingerprinting

        definition = common.dimension_definition(IDim)
        assert [f.name for f in dataclasses.fields(definition)] == [
            "module",
            "qualname",
            "kind",
            "is_cartesian_axis",
            "base",
        ]
        assert b"_hash" not in pickle.dumps(definition)
        assert hash(definition) == hash(pickle.loads(pickle.dumps(definition)))
        assert fingerprinting.make_fingerprinter()(definition)  # deterministic, by fields

    def test_content_hash_does_not_depend_on_construction(self):
        from gt4py.eve import utils as eve_utils
        from gt4py.next.type_system import type_specifications as ts

        dtype = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
        definition = common.dimension_definition(IDim)
        parsed = common.DimensionDefinition.from_tag(
            definition.tag, definition.kind, is_cartesian_axis=True
        )
        assert eve_utils.content_hash([ts.FieldType(dims=[IDim], dtype=dtype), definition]) == (
            eve_utils.content_hash([ts.FieldType(dims=[parsed], dtype=dtype), parsed])
        )

    def test_from_tag_only_staggered_is_parametrized(self):
        with pytest.raises(ValueError, match="only 'Staggered' is parametrized"):
            common.DimensionDefinition.from_tag(
                f"pkg:Other[{KDim.tag}]",
                common.DimensionKind.VERTICAL,
                is_cartesian_axis=True,
            )

    @pytest.mark.parametrize(
        "change",
        [
            {"module": "pkg"},
            {"qualname": "Staggered[Other]"},
            {"kind": common.DimensionKind.HORIZONTAL},
        ],
    )
    def test_staggered_ref_is_validated_against_its_base(self, change):
        definition = common.dimension_definition(common.Staggered[KDim])
        fields = {f.name: getattr(definition, f.name) for f in dataclasses.fields(definition)}
        with pytest.raises(ValueError, match="is not the staggered dimension"):
            common.DimensionDefinition(**(fields | change))


class TestCodegenName:
    """`codegen_name` must be injective: a collision means two dimensions sharing a symbol."""

    @pytest.mark.parametrize(
        "tag, expected",
        [
            ("IDim", "IDim"),
            ("mod.V2E.Local", "mod_dV2E_dLocal"),
            ("mod:V2E.Local", "mod_cV2E_dLocal"),
            ("a.b_c", "a_db_uc"),
            ("a_b.c", "a_ub_dc"),
            ("my__mod.X", "my_u_umod_dX"),
            ("_CONST_DIM", "_uCONST_uDIM"),
            # a parametrized tag: the brackets must not survive into the identifier
            (
                "gt4py.next.common.dimensions:Staggered[pkg:K]",
                "gt4py_dnext_dcommon_ddimensions_cStaggered_lpkg_cK_r",
            ),
        ],
    )
    def test_known_values(self, tag, expected):
        assert common.codegen_name(tag) == expected

    def test_injective_on_escape_lookalikes(self):
        """Tags that look like the escape sequences themselves must still be told apart."""
        tags = ["_u", "_d", "_c", "_l", "_r", "a_ud.b", "_ud_du", "..", "__", "[]", "a[b.c]"]
        tags += ["_l[_r]", "a:_c", "u", ".", "_"]
        assert len({common.codegen_name(tag) for tag in tags}) == len(tags)

    def test_output_is_a_valid_identifier(self):
        for tag in ["mod.V2E.Local", "a.b_c", "_CONST_DIM", "pkg.sub.Dim", "mod.Staggered[mod.K]"]:
            assert re.fullmatch(r"[A-Za-z_]\w*", common.codegen_name(tag)), tag

    def test_injective_exhaustively(self):
        """
        Exhaustive over the characters that can actually collide, to a length that covers
        every interaction between them.

        The naive scheme -- `_` -> `__` then `.` -> `_` -- fails this with 686 collisions,
        because a dot becomes a single underscore and `'..'` collides with an escaped `'_'`.
        """
        # every character a tag can contain that needs escaping, plus the escape letters
        alphabet = "a._:[]udclr"
        seen: dict[str, str] = {}
        for length in range(1, 5):
            for tag in map("".join, itertools.product(alphabet, repeat=length)):
                mangled = common.codegen_name(tag)
                assert mangled not in seen, (
                    f"collision: {seen.get(mangled)!r} and {tag!r} both map to {mangled!r}"
                )
                seen[mangled] = tag
        assert len(seen) == sum(len(alphabet) ** n for n in range(1, 5))


class TestDimensionKeyedConfiguration:
    """String-keyed configuration naming dimensions: `symbolic_domain_sizes`."""

    def test_symbolic_domain_sizes_accept_dimensions(self):
        sizes = common.normalize_symbolic_domain_sizes(
            {ECDim: "n_cells", common.dimension_definition(IDim): "n_i", KDim.tag: "n_k"}
        )
        assert sizes == {ECDim.tag: "n_cells", IDim.tag: "n_i", KDim.tag: "n_k"}

    @pytest.mark.parametrize("key", ["Cell", "pkg.mod.Cell"])  # bare names never match a tag
    def test_symbolic_domain_sizes_reject_keys_that_never_match(self, key):
        with pytest.raises(ValueError, match="symbolic_domain_sizes"):
            common.normalize_symbolic_domain_sizes({key: "n"})

    def test_gtfn_symbolic_domain_sizes_are_normalized(self):
        from gt4py._core import definitions as core_defs
        from gt4py.next.program_processors.codegens.gtfn import gtfn_module

        step = gtfn_module.GTFNTranslationStep(
            device_type=core_defs.DeviceType.CPU, symbolic_domain_sizes={ECDim: "n_cells"}
        )
        assert step.symbolic_domain_sizes == {ECDim.tag: "n_cells"}
        with pytest.raises(ValueError, match="never match"):
            gtfn_module.GTFNTranslationStep(
                device_type=core_defs.DeviceType.CPU, symbolic_domain_sizes={"Cell": "n_cells"}
            )


class TestCartesianAxisIndex:
    def test_axis_levels(self):
        assert issubclass(IDim, common.CartesianAxisIndex)
        assert issubclass(common.CartesianAxisIndex, common.AnyCartesianAxisIndex)
        assert issubclass(common.AnyCartesianAxisIndex, DimensionIndex)
        assert not issubclass(ECDim, common.AnyCartesianAxisIndex)

    @pytest.mark.parametrize("dim", [IDim, IHalfDim])
    def test_shift_along_an_axis(self, dim):
        assert (dim + 1).codomain is dim
        assert (dim - 1).codomain is dim
        assert (dim + 0.5).codomain is common.flip_staggered(dim)

    @pytest.mark.parametrize("dim", [ECDim, V2E])
    @pytest.mark.parametrize("op", [lambda d: d + 1, lambda d: d - 1, lambda d: d + 0.5])
    def test_no_index_arithmetic_off_an_axis(self, dim, op):
        with pytest.raises(TypeError, match="is not a Cartesian axis"):
            op(dim)

    def test_comparisons_stay_on_every_dimension(self):
        # `concat_where(EdgeDim < n, ...)` over a mesh location must keep working
        assert (ECDim < 5) == Domain(
            dims=(ECDim,), ranges=(UnitRange(common.Infinity.NEGATIVE, 5),)
        )
        assert (ECDim == 3) == Domain(dims=(ECDim,), ranges=(UnitRange(3, 4),))


def test_a_dimension_fingerprint_includes_its_definition():
    # `kind` sets the layout order and a Cartesian axis allows index arithmetic, so a dimension
    # redefined under the same name with another one (a re-run notebook cell) must not reuse
    # cached stages or artifacts; a staggered dimension follows its base.
    from gt4py.next import fingerprinting

    def declare(source: str) -> type:
        namespace = {"__name__": __name__, "common": common}
        exec(source, namespace)
        return namespace["Redefined"]

    horizontal = declare("class Redefined(common.CartesianAxisIndex): ...")
    vertical = declare(
        "class Redefined(common.CartesianAxisIndex, kind=common.DimensionKind.VERTICAL): ..."
    )
    fingerprint = fingerprinting.lenient_fingerprinter
    assert fingerprint(horizontal) != fingerprint(vertical)
    assert fingerprint(horizontal) != fingerprint(
        declare("class Redefined(common.DimensionIndex): ...")
    )
    assert fingerprint(horizontal) == fingerprint(
        declare("class Redefined(common.CartesianAxisIndex): ...")
    )
    assert fingerprint(common.Staggered[horizontal]) != fingerprint(common.Staggered[vertical])
    assert fingerprinting.strict_fingerprinter(KDim) == fingerprinting.strict_fingerprinter(KDim)
