# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pytest
import numpy as np
from typing import NamedTuple

import gt4py.next as gtx
from gt4py.next import common, float32, neighbor_sum, scan
from gt4py.next.ffront import decorator
from gt4py.next.ffront.fbuiltins import where
from gt4py.next.ffront.experimental import concat_where
import dataclasses

from next_tests.integration_tests import cases
from next_tests.integration_tests.cases import (
    IDim,
    JDim,
    KDim,
    V2E,
    V2EDim,
    Vertex,
    cartesian_case,
    unstructured_case,
)
from next_tests.integration_tests.cases_utils import (
    exec_alloc_descriptor,
    mesh_descriptor,
)

# TODO(havogt): Since currently direct field_operator calls and program calls take different code paths the tests are duplicated.
# Remove the program calls, once field_operator calls go via `compiled_program` path.


@dataclasses.dataclass
class DataclassNamedCollection:
    u: gtx.Field[[IDim, JDim], gtx.float32]
    v: gtx.Field[[IDim, JDim], gtx.float32]


class NamedTupleNamedCollection(NamedTuple):
    u: gtx.Field[[IDim, JDim], gtx.float32]
    v: gtx.Field[[IDim, JDim], gtx.float32]


class LocalFieldNamedCollection(NamedTuple):
    neighbors: gtx.Field[[Vertex, V2EDim], np.int32]
    center: gtx.Field[[Vertex], np.int32]


@gtx.field_operator
def constructed_outside_named_tuple(
    vel: NamedTupleNamedCollection,
) -> gtx.Field[[IDim, JDim], gtx.float32]:
    return vel.u + vel.v


@gtx.program
def constructed_outside_named_tuple_program(
    vel: NamedTupleNamedCollection,
    out: gtx.Field[[IDim, JDim], gtx.float32],
):
    constructed_outside_named_tuple(vel, out=out)


@gtx.field_operator
def constructed_outside_dataclass(
    vel: DataclassNamedCollection,
) -> gtx.Field[[IDim, JDim], gtx.float32]:
    return vel.u + vel.v


@gtx.program
def constructed_outside_dataclass_program(
    vel: DataclassNamedCollection,
    out: gtx.Field[[IDim, JDim], gtx.float32],
):
    constructed_outside_dataclass(vel, out=out)


@pytest.mark.parametrize(
    "testee",
    [
        constructed_outside_named_tuple,
        constructed_outside_named_tuple_program,
        constructed_outside_dataclass,
        constructed_outside_dataclass_program,
    ],
)
@pytest.mark.uses_tuple_args
def test_named_tuple_like_constructed_outside(cartesian_case, testee):
    vel = cases.allocate(cartesian_case, testee, "vel")()
    out = cases.allocate(
        cartesian_case, testee, "out" if isinstance(testee, decorator.Program) else cases.RETURN
    )()

    cases.verify(
        cartesian_case,
        testee,
        vel,
        out=out,
        ref=(vel.u + vel.v),
    )


class VarLenMemberNamedTuple(NamedTuple):
    tracers: tuple[gtx.Field[[IDim, JDim], gtx.float32], ...]
    rho: gtx.Field[[IDim, JDim], gtx.float32]


@dataclasses.dataclass
class VarLenMemberDataclass:
    tracers: tuple[gtx.Field[[IDim, JDim], gtx.float32], ...]
    rho: gtx.Field[[IDim, JDim], gtx.float32]


@gtx.field_operator
def add_rho_named_tuple(
    c: VarLenMemberNamedTuple,
) -> tuple[gtx.Field[[IDim, JDim], gtx.float32], ...]:
    return tuple(tracer + c.rho for tracer in c.tracers)


@gtx.field_operator
def add_rho_dataclass(
    c: VarLenMemberDataclass,
) -> tuple[gtx.Field[[IDim, JDim], gtx.float32], ...]:
    return tuple(tracer + c.rho for tracer in c.tracers)


@pytest.mark.parametrize("testee", [add_rho_named_tuple, add_rho_dataclass])
@pytest.mark.uses_tuple_args
def test_named_collection_with_var_len_tuple_member(cartesian_case, testee):
    c = cases.allocate(cartesian_case, testee, "c")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()
    cases.verify(
        cartesian_case,
        testee,
        c,
        out=out,
        ref=tuple(t.asnumpy() + c.rho.asnumpy() for t in c.tracers),
    )


@gtx.field_operator
def sum_named_tuple_elements(
    pairs: tuple[NamedTupleNamedCollection, ...],
) -> tuple[gtx.Field[[IDim, JDim], gtx.float32], ...]:
    return tuple(p.u + p.v for p in pairs)


@gtx.field_operator
def sum_dataclass_elements(
    pairs: tuple[DataclassNamedCollection, ...],
) -> tuple[gtx.Field[[IDim, JDim], gtx.float32], ...]:
    return tuple(p.u + p.v for p in pairs)


@pytest.mark.parametrize("testee", [sum_named_tuple_elements, sum_dataclass_elements])
@pytest.mark.uses_tuple_args
@pytest.mark.uses_tuple_returns
def test_var_len_tuple_of_named_collections(cartesian_case, testee):
    pairs = cases.allocate(cartesian_case, testee, "pairs")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()
    cases.verify(
        cartesian_case,
        testee,
        pairs,
        out=out,
        ref=tuple(p.u.asnumpy() + p.v.asnumpy() for p in pairs),
    )


@dataclasses.dataclass
class PairsContainer:
    pairs: tuple[DataclassNamedCollection, ...]
    offset: gtx.Field[[IDim, JDim], gtx.float32]


@gtx.field_operator
def sum_nested_pairs(c: PairsContainer) -> tuple[gtx.Field[[IDim, JDim], gtx.float32], ...]:
    return tuple(p.u + p.v + c.offset for p in c.pairs)


@pytest.mark.uses_tuple_args
@pytest.mark.uses_tuple_returns
def test_named_collection_with_var_len_tuple_of_named_collections_member(cartesian_case):
    c = cases.allocate(cartesian_case, sum_nested_pairs, "c")()
    out = cases.allocate(cartesian_case, sum_nested_pairs, cases.RETURN)()
    cases.verify(
        cartesian_case,
        sum_nested_pairs,
        c,
        out=out,
        ref=tuple(p.u.asnumpy() + p.v.asnumpy() + c.offset.asnumpy() for p in c.pairs),
    )


@gtx.field_operator
def constructed_inside_named_tuple(
    vel: tuple[gtx.Field[[IDim, JDim], gtx.float32], gtx.Field[[IDim, JDim], gtx.float32]],
) -> NamedTupleNamedCollection:
    return NamedTupleNamedCollection(
        v=vel[0] - vel[1], u=vel[0] + vel[1]
    )  # order swapped to show kwargs work


@gtx.program
def constructed_inside_named_tuple_program(
    vel: tuple[gtx.Field[[IDim, JDim], gtx.float32], gtx.Field[[IDim, JDim], gtx.float32]],
    out: NamedTupleNamedCollection,
):
    constructed_inside_named_tuple(vel, out=out)


@gtx.field_operator
def constructed_inside_dataclass(
    vel: tuple[gtx.Field[[IDim, JDim], gtx.float32], gtx.Field[[IDim, JDim], gtx.float32]],
) -> DataclassNamedCollection:
    return DataclassNamedCollection(
        v=vel[0] - vel[1], u=vel[0] + vel[1]
    )  # order swapped to show kwargs work


@gtx.program
def constructed_inside_dataclass_program(
    vel: tuple[gtx.Field[[IDim, JDim], gtx.float32], gtx.Field[[IDim, JDim], gtx.float32]],
    out: DataclassNamedCollection,
):
    constructed_inside_dataclass(vel, out=out)


@pytest.mark.parametrize(
    "testee",
    [
        constructed_inside_named_tuple,
        constructed_inside_named_tuple_program,
        constructed_inside_dataclass,
        constructed_inside_dataclass_program,
    ],
)
@pytest.mark.uses_tuple_args
@pytest.mark.uses_tuple_returns
def test_named_collection_constructed_inside(cartesian_case, testee):
    vel = cases.allocate(cartesian_case, testee, "vel")()
    out = cases.allocate(
        cartesian_case, testee, "out" if isinstance(testee, decorator.Program) else cases.RETURN
    )()

    cases.verify(
        cartesian_case,
        testee,
        vel,
        out=out,
        ref=out.__class__(u=vel[0] + vel[1], v=vel[0] - vel[1]),
    )


@gtx.program
def constructed_inside_named_tuple_program_with_domain(
    vel: tuple[gtx.Field[[IDim, JDim], gtx.float32], gtx.Field[[IDim, JDim], gtx.float32]],
    i_size: gtx.int32,
    j_size: gtx.int32,
    out: NamedTupleNamedCollection,
):
    constructed_inside_named_tuple(
        vel,
        out=out,
        domain=(
            {IDim: (0, i_size), JDim: (0, j_size)},
            {IDim: (0, i_size - 1), JDim: (0, j_size - 1)},
        ),
    )


@gtx.program
def constructed_inside_dataclass_program_with_domain(
    vel: tuple[gtx.Field[[IDim, JDim], gtx.float32], gtx.Field[[IDim, JDim], gtx.float32]],
    i_size: gtx.int32,
    j_size: gtx.int32,
    out: DataclassNamedCollection,
):
    constructed_inside_dataclass(
        vel,
        out=out,
        domain=(
            {IDim: (0, i_size), JDim: (0, j_size)},
            {IDim: (0, i_size - 1), JDim: (0, j_size - 1)},
        ),
    )


@pytest.mark.uses_scalar_in_domain
@pytest.mark.parametrize(
    "testee",
    [
        constructed_inside_named_tuple_program_with_domain,
        constructed_inside_dataclass_program_with_domain,
    ],
)
@pytest.mark.uses_tuple_args
@pytest.mark.uses_tuple_returns
def test_named_collection_with_multiple_output_domains(cartesian_case, testee):
    vel = cases.allocate(cartesian_case, testee, "vel")()
    out = cases.allocate(
        cartesian_case, testee, "out" if isinstance(testee, decorator.Program) else cases.RETURN
    )()
    container_type = out.__class__
    out = container_type(
        u=cases.allocate(
            cartesian_case,
            testee,
            "vel",
            strategy=cases.ZeroInitializer(),
        )()[0],
        v=cases.allocate(
            cartesian_case,
            testee,
            "vel",
            strategy=cases.ZeroInitializer(),
            extend={IDim: (0, -1), JDim: (0, -1)},
        )()[0],
    )

    cases.verify(
        cartesian_case,
        testee,
        vel,
        cartesian_case.default_sizes[IDim],
        cartesian_case.default_sizes[JDim],
        out=out,
        ref=container_type(
            u=vel[0].asnumpy() + vel[1].asnumpy(), v=(vel[0].asnumpy() - vel[1].asnumpy())[:-1, :-1]
        ),
    )


@dataclasses.dataclass
class NestedNamedCollection:
    a: tuple[gtx.Field[[IDim, JDim], gtx.float32], NamedTupleNamedCollection]
    b: tuple[DataclassNamedCollection, gtx.Field[[IDim, JDim], gtx.float32]]


@gtx.field_operator
def nested_mixed_named_collections(
    inp: tuple[NestedNamedCollection, gtx.Field[[IDim, JDim], gtx.float32]],
) -> tuple[gtx.Field[[IDim, JDim], gtx.float32], NestedNamedCollection]:
    # swap the single fields and the elements of the named collections between a and b
    old_dataclass = inp[0].b[0]
    old_named_tuple = inp[0].a[1]
    new_named_tuple = NamedTupleNamedCollection(u=old_dataclass.u, v=old_dataclass.v)
    new_dataclass = DataclassNamedCollection(u=old_named_tuple.u, v=old_named_tuple.v)
    new_nested_named_collection = NestedNamedCollection(
        a=(inp[0].b[1], new_named_tuple), b=(new_dataclass, inp[0].a[0])
    )
    return (inp[1], new_nested_named_collection)


@gtx.program
def nested_mixed_named_collections_program(
    inp: tuple[NestedNamedCollection, gtx.Field[[IDim, JDim], gtx.float32]],
    out: tuple[gtx.Field[[IDim, JDim], gtx.float32], NestedNamedCollection],
):
    nested_mixed_named_collections(inp, out=out)


@pytest.mark.uses_tuple_args
@pytest.mark.uses_tuple_returns
def test_nested_mixed_named_collections(cartesian_case):
    inp = cases.allocate(cartesian_case, nested_mixed_named_collections_program, "inp")()
    out = cases.allocate(cartesian_case, nested_mixed_named_collections_program, "out")()

    cases.verify(
        cartesian_case,
        nested_mixed_named_collections,
        inp,
        out=out,
        ref=(
            inp[1],
            NestedNamedCollection(
                a=(inp[0].b[1], NamedTupleNamedCollection(u=inp[0].b[0].u, v=inp[0].b[0].v)),
                b=(DataclassNamedCollection(u=inp[0].a[1].u, v=inp[0].a[1].v), inp[0].a[0]),
            ),
        ),
    )


@dataclasses.dataclass
class StateDataclass:
    value: gtx.float32


class StateNamedTuple(NamedTuple):
    value: gtx.float32


@gtx.scan_operator(axis=cases.KDim, forward=True, init=StateDataclass(value=gtx.float32(0.0)))
def scan_dataclass(
    state: StateDataclass,
    inp: gtx.float32,
) -> StateDataclass:
    return StateDataclass(value=inp + state.value)


@gtx.field_operator
def scan_dataclass_wrapper(inp: gtx.Field[[KDim], gtx.float32]) -> gtx.Field[[KDim], gtx.float32]:
    # Note: `scan_dataclass(inp)` is of a (implicit) type `StateDataclass` with `gtx.float32` replaced by `gtx.Field[[...], gtx.float32]`.
    # Consequently, we need to extract the `value` field as we cannot properly annotate the return type.
    return scan_dataclass(inp).value


@gtx.scan_operator(axis=cases.KDim, forward=True, init=StateNamedTuple(value=gtx.float32(0.0)))
def scan_named_tuple(
    state: StateNamedTuple,
    inp: gtx.float32,
) -> StateNamedTuple:
    return StateNamedTuple(value=inp + state.value)


@gtx.field_operator
def scan_named_tuple_wrapper(inp: gtx.Field[[KDim], gtx.float32]) -> gtx.Field[[KDim], gtx.float32]:
    # Note: `scan_named_tuple(inp)` is of a (implicit) type `StateNamedTuple` with `gtx.float32` replaced by `gtx.Field[[...], gtx.float32]`.
    # Consequently, we need to extract the `value` field as we cannot properly annotate the return type.
    return scan_named_tuple(inp).value


@gtx.field_operator
def _add_to_state_dataclass(state: StateDataclass, inp: gtx.float32) -> StateDataclass:
    return StateDataclass(value=inp + state.value)


@gtx.field_operator
def scan_call_dataclass_wrapper(
    inp: gtx.Field[[KDim], gtx.float32],
) -> gtx.Field[[KDim], gtx.float32]:
    return scan(_add_to_state_dataclass, axis=cases.KDim, init=StateDataclass(value=float32(0.0)))(
        inp
    ).value


@pytest.mark.parametrize(
    "testee",
    [scan_named_tuple_wrapper, scan_dataclass_wrapper, scan_call_dataclass_wrapper],
)
@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
def test_scan(cartesian_case, testee):
    inp = cases.allocate(cartesian_case, testee, "inp")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()

    cases.verify(
        cartesian_case,
        testee,
        inp,
        out=out,
        ref=np.cumsum(inp.asnumpy(), axis=0),
    )


@dataclasses.dataclass
class ScalarNamedCollection:
    value: gtx.float32


@dataclasses.dataclass
class FieldNamedCollection:
    value: gtx.Field[[KDim], gtx.float32]


@gtx.scan_operator(axis=cases.KDim, forward=True, init=gtx.float32(0.0))
def scan_with_scalar_named_collection(
    state: gtx.float32,
    inp: ScalarNamedCollection,
    scalar: ScalarNamedCollection,
) -> gtx.float32:
    return inp.value * scalar.value + state


@gtx.field_operator
def scan_with_scalar_named_collection_wrapper(
    inp: FieldNamedCollection,
    scalar: ScalarNamedCollection,
) -> gtx.Field[[KDim], gtx.float32]:
    return scan_with_scalar_named_collection(inp, scalar=scalar)


@pytest.mark.uses_scan
@pytest.mark.uses_scan_in_field_operator
@pytest.mark.uses_tuple_args
def test_scan_with_scalar_named_collection(cartesian_case):
    inp = cases.allocate(cartesian_case, scan_with_scalar_named_collection_wrapper, "inp")()
    out = cases.allocate(cartesian_case, scan_with_scalar_named_collection_wrapper, cases.RETURN)()
    scalar = ScalarNamedCollection(value=gtx.float32(2.0))

    cases.verify(
        cartesian_case,
        scan_with_scalar_named_collection_wrapper,
        inp,
        scalar,
        out=out,
        ref=np.cumsum(inp.value.asnumpy() * 2.0, axis=0),
    )


@pytest.mark.xfail(
    reason="We store the qualified name to the actual Python type in the `NamedTupleType`."
)
def test_locally_defined_named_collection(cartesian_case):
    # We could fix this pattern by storing the actual type (instead of the qualified name).
    @dataclasses.dataclass
    class LocalNamedCollection:  # not at global scope!
        u: gtx.Field[[IDim, JDim], gtx.float32]
        v: gtx.Field[[IDim, JDim], gtx.float32]

    @gtx.field_operator
    def testee(
        vel: tuple[gtx.Field[[IDim, JDim], gtx.float32], gtx.Field[[IDim, JDim], gtx.float32]],
    ) -> DataclassNamedCollection:
        return LocalNamedCollection(v=vel[0] - vel[1], u=vel[0] + vel[1])

    vel = cases.allocate(cartesian_case, testee, "vel")()
    out = cases.allocate(
        cartesian_case, testee, "out" if isinstance(testee, decorator.Program) else cases.RETURN
    )()

    cases.verify(
        cartesian_case,
        testee,
        vel,
        out=out,
        ref=DataclassNamedCollection(u=vel[0] + vel[1], v=vel[0] - vel[1]),
    )


@gtx.field_operator
def where_named_tuple(
    i: cases.IField, interior: NamedTupleNamedCollection, boundary: NamedTupleNamedCollection
) -> NamedTupleNamedCollection:
    return where(i == 0, boundary, interior)


@gtx.field_operator
def where_dataclass(
    i: cases.IField, interior: DataclassNamedCollection, boundary: DataclassNamedCollection
) -> DataclassNamedCollection:
    return where(i == 0, boundary, interior)


@pytest.mark.parametrize("testee", [where_named_tuple, where_dataclass])
@pytest.mark.uses_tuple_returns
@pytest.mark.uses_tuple_args
def test_where(cartesian_case, testee):
    i = cases.allocate(cartesian_case, testee, "i", strategy=cases.IndexInitializer())()
    interior = cases.allocate(cartesian_case, testee, "interior")()
    boundary = cases.allocate(cartesian_case, testee, "boundary")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()

    is_boundary = i.asnumpy()[:, np.newaxis] == 0
    cases.verify(
        cartesian_case,
        testee,
        i,
        interior,
        boundary,
        out=out,
        ref=out.__class__(
            u=np.where(is_boundary, boundary.u.asnumpy(), interior.u.asnumpy()),
            v=np.where(is_boundary, boundary.v.asnumpy(), interior.v.asnumpy()),
        ),
    )


@pytest.mark.uses_tuple_returns
@pytest.mark.uses_unstructured_shift
def test_where_with_local_fields(unstructured_case):
    @gtx.field_operator
    def testee(
        mask: cases.VBoolField, a: cases.EField, b: cases.EField, c: cases.VField, d: cases.VField
    ) -> tuple[cases.VField, cases.VField]:
        t = where(
            mask,
            LocalFieldNamedCollection(neighbors=a(V2E), center=c),
            LocalFieldNamedCollection(neighbors=b(V2E), center=d),
        )
        return neighbor_sum(t.neighbors, axis=V2EDim), t.center

    v2e_table = unstructured_case.offset_provider["V2E"].asnumpy()
    mask = unstructured_case.as_field(
        [Vertex], np.random.choice(a=[False, True], size=unstructured_case.default_sizes[Vertex])
    )
    a, b, c, d = (cases.allocate(unstructured_case, testee, name)() for name in "abcd")
    out = cases.allocate(unstructured_case, testee, cases.RETURN)()

    cases.verify(
        unstructured_case,
        testee,
        mask,
        a,
        b,
        c,
        d,
        out=out,
        ref=(
            np.sum(
                np.where(
                    mask.asnumpy()[:, np.newaxis], a.asnumpy()[v2e_table], b.asnumpy()[v2e_table]
                ),
                axis=1,
                initial=0,
                where=v2e_table != common._DEFAULT_SKIP_VALUE,
            ),
            np.where(mask.asnumpy(), c.asnumpy(), d.asnumpy()),
        ),
    )


@pytest.mark.uses_tuple_returns
@pytest.mark.uses_tuple_args
def test_where_nested(cartesian_case):
    @gtx.field_operator
    def testee(
        i: cases.IField,
        interior0: NamedTupleNamedCollection,
        interior1: NamedTupleNamedCollection,
        boundary0: NamedTupleNamedCollection,
        boundary1: NamedTupleNamedCollection,
    ) -> tuple[NamedTupleNamedCollection, NamedTupleNamedCollection]:
        return where(i == 0, (boundary0, boundary1), (interior0, interior1))

    i = cases.allocate(cartesian_case, testee, "i", strategy=cases.IndexInitializer())()
    interiors = tuple(cases.allocate(cartesian_case, testee, f"interior{i}")() for i in range(2))
    boundaries = tuple(cases.allocate(cartesian_case, testee, f"boundary{i}")() for i in range(2))
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()

    refs = tuple(
        tuple(
            np.where(
                i.asnumpy()[:, np.newaxis] == 0,
                tuple(vel.asnumpy() for vel in (boundary.u, boundary.v)),
                tuple(vel.asnumpy() for vel in (interior.u, interior.v)),
            )
        )
        for boundary, interior in zip(boundaries, interiors)
    )

    cases.verify(
        cartesian_case,
        testee,
        i,
        *interiors,
        *boundaries,
        out=out,
        ref=refs,
    )


@pytest.mark.uses_tuple_returns
@pytest.mark.uses_concat_where
@pytest.mark.uses_tuple_args
def test_concat_where(cartesian_case):
    @gtx.field_operator
    def testee(
        interior: NamedTupleNamedCollection,
        boundary: NamedTupleNamedCollection,
    ) -> NamedTupleNamedCollection:
        return concat_where(IDim == 0, boundary, interior)

    interior = cases.allocate(cartesian_case, testee, f"interior")()
    boundary = cases.allocate(cartesian_case, testee, f"boundary")()
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()
    i = np.arange(cartesian_case.default_sizes[IDim])

    ref = tuple(
        np.where(
            i[:, np.newaxis] == 0,
            tuple(vel.asnumpy() for vel in (boundary.u, boundary.v)),
            tuple(vel.asnumpy() for vel in (interior.u, interior.v)),
        )
    )

    cases.verify(
        cartesian_case,
        testee,
        interior,
        boundary,
        out=out,
        ref=ref,
    )


@pytest.mark.uses_tuple_returns
@pytest.mark.uses_concat_where
@pytest.mark.uses_tuple_args
def test_concat_where_nested(cartesian_case):
    @gtx.field_operator
    def testee(
        interior0: NamedTupleNamedCollection,
        interior1: NamedTupleNamedCollection,
        boundary0: NamedTupleNamedCollection,
        boundary1: NamedTupleNamedCollection,
    ) -> tuple[NamedTupleNamedCollection, NamedTupleNamedCollection]:
        return concat_where(IDim == 0, (boundary0, boundary1), (interior0, interior1))

    interiors = tuple(cases.allocate(cartesian_case, testee, f"interior{i}")() for i in range(2))
    boundaries = tuple(cases.allocate(cartesian_case, testee, f"boundary{i}")() for i in range(2))
    out = cases.allocate(cartesian_case, testee, cases.RETURN)()
    i = np.arange(cartesian_case.default_sizes[IDim])

    refs = tuple(
        tuple(
            np.where(
                i[:, np.newaxis] == 0,
                tuple(vel.asnumpy() for vel in (boundary.u, boundary.v)),
                tuple(vel.asnumpy() for vel in (interior.u, interior.v)),
            )
        )
        for boundary, interior in zip(boundaries, interiors)
    )

    cases.verify(
        cartesian_case,
        testee,
        *interiors,
        *boundaries,
        out=out,
        ref=refs,
    )


@pytest.mark.uses_tuple_returns
@pytest.mark.uses_concat_where
@pytest.mark.uses_unstructured_shift
def test_concat_where_with_local_fields(unstructured_case):
    @gtx.field_operator
    def testee(
        a: cases.EField, b: cases.EField, c: cases.VField, d: cases.VField
    ) -> tuple[cases.VField, cases.VField]:
        t = concat_where(
            Vertex < 2,
            LocalFieldNamedCollection(neighbors=a(V2E), center=c),
            LocalFieldNamedCollection(neighbors=b(V2E), center=d),
        )
        return neighbor_sum(t.neighbors, axis=V2EDim), t.center

    v2e_table = unstructured_case.offset_provider["V2E"].asnumpy()
    vertex_mask = np.arange(unstructured_case.default_sizes[Vertex]) < 2
    cases.verify_with_default_data(
        unstructured_case,
        testee,
        ref=lambda a, b, c, d: (
            np.sum(
                np.where(vertex_mask[:, np.newaxis], a[v2e_table], b[v2e_table]),
                axis=1,
                initial=0,
                where=v2e_table != common._DEFAULT_SKIP_VALUE,
            ),
            np.where(vertex_mask, c, d),
        ),
    )


class IBounds(NamedTuple):
    lower: gtx.int32
    split: gtx.int32
    upper: gtx.int32


class JBounds(NamedTuple):
    lower: gtx.int32
    upper: gtx.int32


class NestedBounds(NamedTuple):
    i: IBounds
    j: JBounds
    scale: gtx.int32


@gtx.field_operator
def split_at_bound(a: cases.IJField, bounds: NestedBounds) -> cases.IJField:
    return concat_where(IDim < bounds.i.split, a, bounds.scale * a)


@gtx.program
def nested_bounds_as_field_operator_arg_program(
    a: cases.IJField, bounds: NestedBounds, out: cases.IJField
):
    split_at_bound(a, bounds, out=out)


@gtx.field_operator
def scale_by_bound(a: cases.IJField, bounds: NestedBounds) -> cases.IJField:
    return bounds.scale * a


@gtx.program
def nested_bounds_as_domain_program(a: cases.IJField, bounds: NestedBounds, out: cases.IJField):
    scale_by_bound(
        a,
        bounds,
        out=out,
        domain={
            IDim: (bounds.i.lower, bounds.i.upper),
            JDim: (bounds.j.lower, bounds.j.upper),
        },
    )


def _nested_bounds(case: cases.Case) -> NestedBounds:
    size_i, size_j = case.default_sizes[IDim], case.default_sizes[JDim]
    return NestedBounds(
        i=IBounds(lower=gtx.int32(1), split=gtx.int32(size_i // 2), upper=gtx.int32(size_i - 1)),
        j=JBounds(lower=gtx.int32(1), upper=gtx.int32(size_j - 1)),
        scale=gtx.int32(2),
    )


def _split_at_bound_ref(a: np.ndarray, bounds: NestedBounds) -> np.ndarray:
    i = np.arange(a.shape[0])[:, np.newaxis]
    return np.where(i < bounds.i.split, a, bounds.scale * a)


@pytest.mark.uses_tuple_args
@pytest.mark.uses_concat_where
@pytest.mark.uses_scalar_in_domain
def test_nested_named_tuple_as_field_operator_arg(cartesian_case):
    bounds = _nested_bounds(cartesian_case)
    a = cases.allocate(cartesian_case, nested_bounds_as_field_operator_arg_program, "a")()
    out = cases.allocate(cartesian_case, nested_bounds_as_field_operator_arg_program, "out")()

    cases.verify(
        cartesian_case,
        nested_bounds_as_field_operator_arg_program,
        a,
        bounds,
        out=out,
        ref=_split_at_bound_ref(a.asnumpy(), bounds),
    )


@pytest.mark.uses_tuple_args
@pytest.mark.uses_scalar_in_domain
@pytest.mark.uses_scalar_in_domain_and_fo
def test_nested_named_tuple_as_domain(cartesian_case):
    bounds = _nested_bounds(cartesian_case)
    a = cases.allocate(cartesian_case, nested_bounds_as_domain_program, "a")()
    out = cases.allocate(cartesian_case, nested_bounds_as_domain_program, "out").zeros()()

    ref = np.zeros_like(out.asnumpy())
    region = (slice(bounds.i.lower, bounds.i.upper), slice(bounds.j.lower, bounds.j.upper))
    ref[region] = bounds.scale * a.asnumpy()[region]

    cases.verify(cartesian_case, nested_bounds_as_domain_program, a, bounds, out=out, ref=ref)


@pytest.mark.uses_tuple_args
@pytest.mark.uses_scalar_in_domain
@pytest.mark.uses_scalar_in_domain_and_fo
def test_nested_named_tuple_subscript(cartesian_case):
    @gtx.field_operator
    def scale_by(a: cases.IJField, scale: gtx.int32) -> cases.IJField:
        return scale * a

    @gtx.program
    def testee(
        a: cases.IJField,
        bounds: tuple[IBounds, tuple[gtx.int32, gtx.int32], gtx.int32],
        out: cases.IJField,
    ):
        scale_by(
            a,
            bounds[-1],
            out=out,
            domain={
                IDim: (bounds[0].lower, bounds[0].upper),
                JDim: (bounds[1][0], bounds[1][-1]),
            },
        )

    nested = _nested_bounds(cartesian_case)
    bounds = (nested.i, tuple(nested.j), nested.scale)
    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, "out").zeros()()

    ref = np.zeros_like(out.asnumpy())
    region = (slice(nested.i.lower, nested.i.upper), slice(nested.j.lower, nested.j.upper))
    ref[region] = nested.scale * a.asnumpy()[region]

    cases.verify(cartesian_case, testee, a, bounds, out=out, ref=ref)
