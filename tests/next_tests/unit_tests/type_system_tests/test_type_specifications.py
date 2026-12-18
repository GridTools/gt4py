# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.next import common
from gt4py.next.ffront import type_specifications as ts_ffront
from gt4py.next.iterator.type_system import type_specifications as it_ts
from gt4py.next.type_system import type_specifications as ts


@pytest.mark.parametrize(
    "constraint",
    [
        None,
        ts.ScalarType,
        ts.TypeSpec,
        (ts.ScalarType,),
        (ts.ScalarType, ts.FieldType),
    ],
)
def test_deferred_type_accepts_type_spec_constraints(constraint):
    assert ts.DeferredType(constraint=constraint).constraint is constraint


@pytest.mark.parametrize("constraint", [int, ts.ScalarType(kind=ts.ScalarKind.INT32)])
def test_deferred_type_rejects_non_type_spec_constraint(constraint):
    # 'constraint' is annotated as 'type[TypeSpec] | tuple[type[TypeSpec], ...] | None',
    # which is checked with 'issubclass()' and not just with "is a class at all".
    with pytest.raises(TypeError, match="constraint"):
        ts.DeferredType(constraint=constraint)


def test_deferred_type_rejects_non_type_spec_constraint_in_tuple():
    with pytest.raises(TypeError, match="constraint"):
        ts.DeferredType(constraint=(ts.ScalarType, int))


class IDim(common.CartesianDimension): ...


class JDim(common.CartesianDimension): ...


class Vertex(common.Dimension): ...


FLOAT = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)

#: What no dimension field accepts: an abstract dimension, and what is no class.
NOT_DIMENSIONS = [
    pytest.param(common.Dimension, id="abstract_dimension"),
    pytest.param(common.CartesianDimension, id="cartesian_abstract_dimension"),
    pytest.param("IDim", id="name"),
    pytest.param(IDim(3), id="index"),
    pytest.param(IDim[0:3], id="index_range"),
    pytest.param(3, id="int"),
]

#: Constructors of the type specifications that hold one dimension, given the value of it.
SINGLE_DIMENSION_SPECS = {
    "DimensionType": lambda dim: ts.DimensionType(dim=dim),
    "IndexType": lambda dim: ts.IndexType(dim=dim),
    "OffsetType.source": lambda dim: ts.OffsetType(source=dim, target=(IDim,)),
    "ListType": lambda dim: ts.ListType(element_type=FLOAT, offset_type=dim),
    "ScanOperatorType": lambda dim: ts_ffront.ScanOperatorType(
        axis=dim, definition=ts.FunctionType([], {}, {}, FLOAT)
    ),
    "NamedRangeType": lambda dim: it_ts.NamedRangeType(dim=dim),
    "CartesianOffsetType.domain": lambda dim: it_ts.CartesianOffsetType(domain=dim, codomain=IDim),
    "CartesianOffsetType.codomain": lambda dim: it_ts.CartesianOffsetType(
        domain=IDim, codomain=dim
    ),
}


@pytest.mark.parametrize("spec", SINGLE_DIMENSION_SPECS)
def test_single_dimension_fields_accept_a_dimension(spec):
    assert SINGLE_DIMENSION_SPECS[spec](IDim) is not None


@pytest.mark.parametrize("value", NOT_DIMENSIONS)
def test_check_dimensions_rejects_what_is_not_a_dimension(value):
    with pytest.raises(TypeError):
        ts.check_dimensions(None, None, value)


@pytest.mark.parametrize("spec", SINGLE_DIMENSION_SPECS)
def test_single_dimension_fields_reject_what_is_not_a_dimension(spec):
    with pytest.raises(TypeError):
        SINGLE_DIMENSION_SPECS[spec](common.Dimension)


def test_list_type_without_an_offset_type():
    # `make_const_list` has no offset dimension
    assert ts.ListType(element_type=FLOAT, offset_type=None).offset_type is None


def test_offset_type_target_is_a_tuple_of_dimensions():
    assert ts.OffsetType(source=Vertex, target=[IDim, JDim]).target == (IDim, JDim)
    with pytest.raises(TypeError):
        ts.OffsetType(source=Vertex, target=(IDim, common.Dimension))


@pytest.mark.parametrize("dims", [[IDim, JDim], (IDim, JDim), iter([IDim, JDim])])
def test_dimension_lists_become_lists(dims):
    assert ts.FieldType(dims=dims, dtype=FLOAT).dims == [IDim, JDim]
    assert it_ts.IteratorType(position_dims=dims, defined_dims=dims, element_type=FLOAT)


@pytest.mark.parametrize("value", NOT_DIMENSIONS)
def test_dimension_lists_reject_what_is_not_a_dimension(value):
    with pytest.raises(TypeError):
        ts.FieldType(dims=[IDim, value], dtype=FLOAT)
    with pytest.raises(TypeError):
        it_ts.IteratorType(position_dims=[IDim], defined_dims=[value], element_type=FLOAT)
    with pytest.raises(TypeError):
        it_ts.IteratorType(position_dims=[value], defined_dims=[IDim], element_type=FLOAT)


def test_a_field_type_cannot_have_unknown_dimensions():
    # `...` and "unknown" are not lists of dimensions
    with pytest.raises(TypeError):
        ts.FieldType(dims=..., dtype=FLOAT)
    with pytest.raises(TypeError):
        ts.FieldType(dims="unknown", dtype=FLOAT)


def test_iterator_type_may_have_unknown_position_dims():
    iterator = it_ts.IteratorType(position_dims="unknown", defined_dims=[IDim], element_type=FLOAT)
    assert iterator.position_dims == "unknown"
    with pytest.raises(TypeError):
        it_ts.IteratorType(position_dims="unknown", defined_dims="unknown", element_type=FLOAT)


def test_field_type_string():
    assert str(ts.FieldType(dims=[IDim, JDim], dtype=FLOAT)) == "Field[[IDim, JDim], float64]"
