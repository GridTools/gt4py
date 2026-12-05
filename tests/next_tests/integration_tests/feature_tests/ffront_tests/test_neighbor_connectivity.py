# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""A `NeighborConnectivity` declaration used directly in DSL code, on every backend."""

import dataclasses
import typing

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import Dims, Field, common, constructors, neighbor_sum

from next_tests import definitions as test_defs
from next_tests.integration_tests import cases, cases_utils
from next_tests.integration_tests.cases_utils import (  # noqa: F401 [unused-import] # fixture
    exec_alloc_descriptor,
)


class V(gtx.DimensionIndex): ...


class E(gtx.DimensionIndex): ...


class V2E(gtx.NeighborConnectivity[V, E], max_neighbors=4, min_neighbors=4):
    class Local(gtx.LocalDimensionIndex): ...


#: A second connectivity over the same neighbor axis, bound to a different table.
class V2EShared(gtx.NeighborConnectivity[V, E]):
    Local: typing.TypeAlias = V2E.Local


@pytest.fixture
def case(exec_alloc_descriptor):
    mesh = cases_utils.simple_mesh(exec_alloc_descriptor.allocator)
    v2e_arr = mesh.offset_provider[cases_utils.V2EDim.tag].asnumpy()
    table = constructors.as_connectivity(
        domain={V: v2e_arr.shape[0], V2E.Local: v2e_arr.shape[1]},
        codomain=E,
        data=v2e_arr,
        skip_value=None,
        allocator=exec_alloc_descriptor.allocator,
    )
    common.check_neighbor_table(V2E, table)
    shared_table = constructors.as_connectivity(
        domain={V: v2e_arr.shape[0], V2E.Local: v2e_arr.shape[1]},
        codomain=E,
        data=np.ascontiguousarray(v2e_arr[:, ::-1]),
        skip_value=None,
        allocator=exec_alloc_descriptor.allocator,
    )
    common.check_neighbor_table(V2EShared, shared_table)
    return cases.Case(
        (
            None
            if isinstance(exec_alloc_descriptor, test_defs.EmbeddedDummyBackend)
            else exec_alloc_descriptor
        ),
        # NOTE: offset providers are keyed by strings: each table under its declaration's offset tag
        offset_provider={V2E.offset_tag: table, V2EShared.offset_tag: shared_table},
        default_sizes={V: mesh.num_vertices, E: mesh.num_edges, V2E.Local: v2e_arr.shape[1]},
        grid_type=common.GridType.UNSTRUCTURED,
        allocator=exec_alloc_descriptor.allocator,
    )


def _table(case: cases.Case, connectivity=V2E) -> np.ndarray:
    return case.offset_provider[connectivity.offset_tag].asnumpy()


@pytest.mark.uses_unstructured_shift
def test_shift(case):
    @gtx.field_operator
    def testee(a: Field[Dims[E], float]) -> Field[Dims[V], float]:
        return a(V2E[1])

    cases.verify_with_default_data(case, testee, lambda a: a[_table(case)[:, 1]])


@pytest.mark.uses_unstructured_shift
def test_reduction(case):
    @gtx.field_operator
    def testee(a: Field[Dims[E], float]) -> Field[Dims[V], float]:
        return neighbor_sum(a(V2E), axis=V2E.Local)

    cases.verify_with_default_data(case, testee, lambda a: np.sum(a[_table(case)], axis=1))


@pytest.mark.uses_unstructured_shift
def test_sparse_argument(case):
    @gtx.field_operator
    def testee(
        s: Field[Dims[V, V2E.Local], float], a: Field[Dims[E], float]
    ) -> Field[Dims[V], float]:
        return neighbor_sum(s * a(V2E), axis=V2E.Local)

    cases.verify_with_default_data(case, testee, lambda s, a: np.sum(s * a[_table(case)], axis=1))


@pytest.mark.uses_unstructured_shift
def test_program(case):
    @gtx.field_operator
    def shift_by_one(a: Field[Dims[E], float]) -> Field[Dims[V], float]:
        return a(V2E[0])

    @gtx.program
    def testee(a: Field[Dims[E], float], out: Field[Dims[V], float]):
        shift_by_one(a, out=out)

    cases.verify_with_default_data(case, testee, lambda a: a[_table(case)[:, 0]])


@pytest.mark.uses_unstructured_shift
def test_shift_through_a_shared_local_dimension(case):
    @gtx.field_operator
    def testee(a: Field[Dims[E], float]) -> Field[Dims[V], float]:
        return a(V2EShared[1])

    cases.verify_with_default_data(case, testee, lambda a: a[_table(case, V2EShared)[:, 1]])


@pytest.mark.uses_unstructured_shift
def test_reduction_through_a_shared_local_dimension(case):
    @gtx.field_operator
    def testee(
        s: Field[Dims[V, V2E.Local], float], a: Field[Dims[E], float]
    ) -> Field[Dims[V], float]:
        # combines a sparse field on the shared axis with each connectivity's neighbors
        return neighbor_sum(s * a(V2EShared) - a(V2E), axis=V2E.Local)

    cases.verify_with_default_data(
        case,
        testee,
        lambda s, a: np.sum(s * a[_table(case, V2EShared)] - a[_table(case)], axis=1),
    )


@pytest.fixture
def case_without_owner(case):
    """Only the sharing connectivity is bound: enough for a shift, which needs only its table."""
    return dataclasses.replace(
        case, offset_provider={V2EShared.offset_tag: case.offset_provider[V2EShared.offset_tag]}
    )


@pytest.mark.uses_unstructured_shift
def test_shift_through_a_shared_local_dimension_without_its_owner(case_without_owner):
    @gtx.field_operator
    def testee(a: Field[Dims[E], float]) -> Field[Dims[V], float]:
        return a(V2EShared[1])

    cases.verify_with_default_data(
        case_without_owner, testee, lambda a: a[_table(case_without_owner, V2EShared)[:, 1]]
    )


@pytest.mark.uses_unstructured_shift
def test_reduction_through_a_shared_local_dimension_without_its_owner(case_without_owner):
    @gtx.field_operator
    def testee(
        s: Field[Dims[V, V2E.Local], float], a: Field[Dims[E], float]
    ) -> Field[Dims[V], float]:
        return neighbor_sum(s * a(V2EShared), axis=V2E.Local)

    cases.verify_with_default_data(
        case_without_owner,
        testee,
        lambda s, a: np.sum(s * a[_table(case_without_owner, V2EShared)], axis=1),
    )


@pytest.mark.uses_unstructured_shift
@pytest.mark.uses_if_stmts
@pytest.mark.uses_scalar_in_control_flow
def test_if_over_a_shared_local_dimension_without_its_owner(case_without_owner):
    @gtx.field_operator
    def testee(a: Field[Dims[E], float], flag: bool) -> Field[Dims[V], float]:
        if flag:
            s = a(V2EShared)
        else:
            s = a(V2EShared) * 2.0
        return neighbor_sum(s, axis=V2E.Local)

    cases.verify_with_default_data(
        case_without_owner,
        testee,
        lambda a, flag: (
            np.sum(a[_table(case_without_owner, V2EShared)], axis=1) * (1.0 if flag else 2.0)
        ),
    )


# -- Tables sharing a local dimension must have the same neighbor structure ---------------


@pytest.mark.uses_unstructured_shift
@pytest.mark.parametrize(
    "columns, skip_value, reason",
    [(3, None, "neighbors per element"), (4, common._DEFAULT_SKIP_VALUE, "skip values")],
)
def test_shared_tables_with_another_structure_are_rejected(case, columns, skip_value, reason):
    """Silently reading the owner's count or skip values for the sharer would be wrong."""
    owner_table = case.offset_provider[V2E.offset_tag]
    v2e_arr = owner_table.asnumpy()
    shared_table = constructors.as_connectivity(
        domain={V: v2e_arr.shape[0], V2E.Local: columns},
        codomain=E,
        data=np.ascontiguousarray(v2e_arr[:, :columns]),
        skip_value=skip_value,
        allocator=case.allocator,
    )
    mismatching = dataclasses.replace(
        case,
        offset_provider={V2E.offset_tag: owner_table, V2EShared.offset_tag: shared_table},
    )

    @gtx.field_operator
    def testee(a: Field[Dims[E], float]) -> Field[Dims[V], float]:
        return neighbor_sum(a(V2EShared), axis=V2E.Local)

    a = cases.allocate(mismatching, testee, "a")()
    out = cases.allocate(mismatching, testee, cases.RETURN)()
    with pytest.raises(ValueError, match="same neighbor structure") as info:
        cases.run(mismatching, testee, a, out=out)
    assert reason in str(info.value)


class VSkip(gtx.DimensionIndex): ...


#: Declarations without counts, for tables with skip values.
class V2EWithSkips(gtx.NeighborConnectivity[VSkip, E]):
    class Local(gtx.LocalDimensionIndex): ...


class V2EWithSkipsShared(gtx.NeighborConnectivity[VSkip, E]):
    Local: typing.TypeAlias = V2EWithSkips.Local


@pytest.fixture
def skip_case(exec_alloc_descriptor):
    """Tables with skip values at the same positions, as sharing requires, but other neighbors."""
    mesh = cases_utils.skip_value_mesh(exec_alloc_descriptor.allocator)
    v2e_arr = mesh.offset_provider[cases_utils.V2EDim.tag].asnumpy()
    skips = v2e_arr == common._DEFAULT_SKIP_VALUE
    shared_arr = np.where(skips, v2e_arr, (v2e_arr + 1) % mesh.num_edges).astype(v2e_arr.dtype)

    def table(data):
        return constructors.as_connectivity(
            domain={VSkip: data.shape[0], V2EWithSkips.Local: data.shape[1]},
            codomain=E,
            data=data,
            skip_value=common._DEFAULT_SKIP_VALUE,
            allocator=exec_alloc_descriptor.allocator,
        )

    return cases.Case(
        (
            None
            if isinstance(exec_alloc_descriptor, test_defs.EmbeddedDummyBackend)
            else exec_alloc_descriptor
        ),
        offset_provider={
            V2EWithSkips.offset_tag: table(v2e_arr),
            V2EWithSkipsShared.offset_tag: table(shared_arr),
        },
        default_sizes={VSkip: mesh.num_vertices, E: mesh.num_edges},
        grid_type=common.GridType.UNSTRUCTURED,
        allocator=exec_alloc_descriptor.allocator,
    )


def _masked_sum(values: np.ndarray, table: np.ndarray) -> np.ndarray:
    return np.sum(np.where(table != common._DEFAULT_SKIP_VALUE, values, 0.0), axis=1)


@pytest.mark.uses_unstructured_shift
@pytest.mark.uses_mesh_with_skip_values
def test_reduction_with_skip_values_through_a_shared_local_dimension(skip_case):
    @gtx.field_operator
    def testee(a: Field[Dims[E], float]) -> Field[Dims[VSkip], float]:
        return neighbor_sum(a(V2EWithSkipsShared) - a(V2EWithSkips), axis=V2EWithSkips.Local)

    owner, shared = (
        _table(skip_case, connectivity) for connectivity in (V2EWithSkips, V2EWithSkipsShared)
    )
    cases.verify_with_default_data(
        skip_case, testee, lambda a: _masked_sum(a[shared], shared) - _masked_sum(a[owner], owner)
    )


@pytest.mark.uses_unstructured_shift
@pytest.mark.uses_mesh_with_skip_values
def test_reduction_with_skip_values_through_a_sharer_alone(skip_case):
    sharer_only = dataclasses.replace(
        skip_case,
        offset_provider={
            V2EWithSkipsShared.offset_tag: skip_case.offset_provider[V2EWithSkipsShared.offset_tag]
        },
    )

    @gtx.field_operator
    def testee(a: Field[Dims[E], float]) -> Field[Dims[VSkip], float]:
        return neighbor_sum(a(V2EWithSkipsShared), axis=V2EWithSkips.Local)

    shared = _table(sharer_only, V2EWithSkipsShared)
    cases.verify_with_default_data(sharer_only, testee, lambda a: _masked_sum(a[shared], shared))
