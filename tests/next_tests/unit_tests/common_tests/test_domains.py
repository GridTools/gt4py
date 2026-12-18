# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.next.common import Dimension, Domain, IndexRange, UnitRange, domain

from next_tests.unit_tests.common_tests.dims import IDim, JDim, KDim

ECDim = Dimension("ECDim")


@pytest.fixture
def a_domain():
    return Domain(
        IndexRange(IDim, UnitRange(0, 10)),
        IndexRange(JDim, UnitRange(5, 15)),
        IndexRange(KDim, UnitRange(20, 30)),
    )


def test_domain_length(a_domain):
    assert len(a_domain) == 3


@pytest.mark.parametrize(
    "empty_domain, expected",
    [
        (Domain(), False),
        (Domain(IndexRange(IDim, UnitRange(0, 10))), False),
        (Domain(IndexRange(IDim, UnitRange(0, 0))), True),
        (
            Domain(IndexRange(IDim, UnitRange(0, 0)), IndexRange(JDim, UnitRange(0, 1))),
            True,
        ),
        (
            Domain(IndexRange(IDim, UnitRange(0, 1)), IndexRange(JDim, UnitRange(0, 0))),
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


def test_domain_contains_index_range(a_domain):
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
        dims = [Dimension("X"), Dimension("Y"), Dimension("Z")]
        ranges = [UnitRange(0, 1), UnitRange(0, 1)]
        Domain(dims=dims, ranges=ranges)


def test_domain_slice_at():
    # Create a sample domain
    domain = Domain(
        IndexRange(IDim, UnitRange(0, 10)),
        IndexRange(JDim, UnitRange(5, 15)),
        IndexRange(KDim, UnitRange(20, 30)),
    )

    # Test indexing with slices
    result = domain.slice_at[slice(2, 5), slice(5, 7), slice(7, 10)]
    expected_result = Domain(
        IndexRange(IDim, UnitRange(2, 5)),
        IndexRange(JDim, UnitRange(10, 12)),
        IndexRange(KDim, UnitRange(27, 30)),
    )
    assert result == expected_result

    # Test indexing with out-of-range slices
    result = domain.slice_at[slice(2, 15), slice(5, 7), slice(7, 10)]
    expected_result = Domain(
        IndexRange(IDim, UnitRange(2, 10)),
        IndexRange(JDim, UnitRange(10, 12)),
        IndexRange(KDim, UnitRange(27, 30)),
    )
    assert result == expected_result

    # Test indexing with incorrect types
    with pytest.raises(TypeError):
        domain.slice_at["a", 7, 25]

    # Test indexing with incorrect number of indices
    with pytest.raises(ValueError, match="not match the number of dimensions"):
        domain.slice_at[slice(2, 5), slice(7, 10)]


def test_domain_dim_index():
    dims = [Dimension("X"), Dimension("Y"), Dimension("Z")]
    ranges = [UnitRange(0, 1), UnitRange(0, 1), UnitRange(0, 1)]
    domain = Domain(dims=dims, ranges=ranges)

    domain.dim_index(Dimension("Y")) == 1

    domain.dim_index(Dimension("Foo")) == None


def test_domain_pop():
    dims = [Dimension("X"), Dimension("Y"), Dimension("Z")]
    ranges = [UnitRange(0, 1), UnitRange(0, 1), UnitRange(0, 1)]
    domain = Domain(dims=dims, ranges=ranges)

    domain.pop(Dimension("X")) == Domain(dims=dims[1:], ranges=ranges[1:])

    domain.pop(0) == Domain(dims=dims[1:], ranges=ranges[1:])

    domain.pop(-1) == Domain(dims=dims[:-1], ranges=ranges[:-1])


@pytest.mark.parametrize(
    "index, index_ranges, domain, expected",
    [
        # Valid indices and index ranges
        (
            0,
            [IndexRange(Dimension("X"), UnitRange(100, 110))],
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("J"), UnitRange(0, 10)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
            Domain(
                IndexRange(Dimension("X"), UnitRange(100, 110)),
                IndexRange(Dimension("J"), UnitRange(0, 10)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
        ),
        (
            1,
            [IndexRange(Dimension("X"), UnitRange(100, 110))],
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("J"), UnitRange(0, 10)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("X"), UnitRange(100, 110)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
        ),
        (
            -1,
            [IndexRange(Dimension("X"), UnitRange(100, 110))],
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("J"), UnitRange(0, 10)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("J"), UnitRange(0, 10)),
                IndexRange(Dimension("X"), UnitRange(100, 110)),
            ),
        ),
        (
            Dimension("J"),
            [
                IndexRange(Dimension("X"), UnitRange(100, 110)),
                IndexRange(Dimension("Z"), UnitRange(100, 110)),
            ],
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("J"), UnitRange(0, 10)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("X"), UnitRange(100, 110)),
                IndexRange(Dimension("Z"), UnitRange(100, 110)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
        ),
        # Invalid indices
        (
            3,
            [IndexRange(Dimension("X"), UnitRange(100, 110))],
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("J"), UnitRange(0, 10)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
            IndexError,
        ),
        (
            -4,
            [IndexRange(Dimension("X"), UnitRange(100, 110))],
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("J"), UnitRange(0, 10)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
            IndexError,
        ),
        (
            Dimension("Foo"),
            [IndexRange(Dimension("X"), UnitRange(100, 110))],
            Domain(
                IndexRange(Dimension("I"), UnitRange(0, 10)),
                IndexRange(Dimension("J"), UnitRange(0, 10)),
                IndexRange(Dimension("K"), UnitRange(0, 10)),
            ),
            ValueError,
        ),
    ],
)
def test_domain_replace(index, index_ranges, domain, expected):
    if expected is ValueError:
        with pytest.raises(ValueError):
            domain.replace(index, *index_ranges)
    elif expected is IndexError:
        with pytest.raises(IndexError):
            domain.replace(index, *index_ranges)
    else:
        new_domain = domain.replace(index, *index_ranges)
        assert new_domain == expected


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
