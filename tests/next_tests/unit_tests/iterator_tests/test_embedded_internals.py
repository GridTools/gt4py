# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

from gt4py.next import common
from gt4py.next.embedded import context as embedded_context
from gt4py.next.iterator import embedded

from next_tests.unit_tests.conftest import strict_array_on_device1


class I(common.CartesianAxisIndex): ...


class K(common.CartesianAxisIndex, kind=common.DimensionKind.VERTICAL): ...


def test_lift_accepts_cartesian_dimension_offset():
    lifted = embedded.lift(lambda *args: 0)()
    lifted.shift(common.CartesianConnectivity(K), 1)  # must not raise


@pytest.mark.parametrize(
    "make_array",
    [
        pytest.param(lambda: np.arange(3.0), id="numpy"),
        pytest.param(
            lambda: strict_array_on_device1(np.arange(3.0)), id="array_api_strict-device1"
        ),
    ],
)
def test_as_fieldop_result_in_namespace_and_on_device_of_inputs(make_array):
    import array_api_compat

    from gt4py.next.iterator import builtins, runtime

    data = make_array()
    inp = common._field(data, domain=common.domain({I: 3}))

    with embedded_context.update(offset_provider={}):
        result = builtins.as_fieldop(builtins.deref, runtime.CartesianDomain({I: range(3)}))(inp)

    assert array_api_compat.array_namespace(result.ndarray) is array_api_compat.array_namespace(
        data
    )
    assert array_api_compat.device(result.ndarray) == array_api_compat.device(data)
    np.testing.assert_array_equal(result.asnumpy(), [0.0, 1.0, 2.0])


@pytest.mark.requires_torch
@pytest.mark.requires_torch_cuda
@pytest.mark.requires_gpu
def test_as_fieldop_result_on_device_of_inputs():
    import torch

    from gt4py.next.iterator import builtins, runtime

    inp = common._field(
        torch.arange(3.0, dtype=torch.float64, device="cuda"), domain=common.domain({I: 3})
    )

    with embedded_context.update(offset_provider={}):
        result = builtins.as_fieldop(builtins.deref, runtime.CartesianDomain({I: range(3)}))(inp)

    assert result.ndarray.device.type == "cuda"
    np.testing.assert_array_equal(result.asnumpy(), [0.0, 1.0, 2.0])


def test_domain_axes_must_be_dimensions():
    from gt4py.next.iterator import runtime

    assert embedded._domain_as_dict(runtime.CartesianDomain({I: range(3)})) == {
        common.dimension_definition(I): range(3)
    }
    with pytest.raises(TypeError, match="Expected a dimension"):
        embedded._domain_as_dict(runtime.CartesianDomain([(I.tag, range(3))]))


def test_neighbor_shift_keys_the_position_by_definitions():
    """A shift's dimensions come from the table's type (definitions), a field's are classes."""
    import gt4py.next as gtx

    from next_tests.toy_connectivity import V2E, Edge, Vertex, v2e_arr, v2e_conn

    edge_field = gtx.as_field([Edge], np.arange(18))
    with embedded_context.update(offset_provider={V2E.offset_tag: v2e_conn}):
        it = embedded.make_in_iterator(
            edge_field, {common.dimension_definition(Vertex): 1}, column_dimension=None
        )
        shifted = it.shift(V2E.offset_tag, 2)
        assert shifted.pos == {common.dimension_definition(Edge): v2e_arr[1][2]}
        assert shifted.deref() == v2e_arr[1][2]


def test_sparse_axis_steps_along_a_local_dimension():
    """`SparseAxis(dim)` is the offset part of a shift along a field's own local dimension."""
    import gt4py.next as gtx

    from next_tests.toy_connectivity import V2E, V2EDim, Vertex, v2e_arr, v2e_conn

    sparse = gtx.as_field([Vertex, V2EDim], v2e_arr)
    with embedded_context.update(offset_provider={V2E.offset_tag: v2e_conn}):
        sparse_iterator = embedded.make_in_iterator(
            sparse, {common.dimension_definition(Vertex): 0}, column_dimension=None
        )
        assert isinstance(sparse_iterator, embedded.SparseListIterator)
        assert sparse_iterator.list_dim == common.dimension_definition(V2EDim)
        # `SparseAxis` fills the sparse entry of the position, which is what derefing a
        # `SparseListIterator` does for each neighbor in turn
        element = sparse_iterator.it.shift(
            embedded.SparseAxis(common.dimension_definition(V2EDim)), 2
        )
        assert element.deref() == v2e_arr[0][2]
        assert tuple(sparse_iterator.deref().values) == tuple(v2e_arr[0])
    with pytest.raises(TypeError, match="DimensionDefinition"):
        embedded.SparseAxis(V2EDim)
