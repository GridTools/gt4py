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


class I(common.CartesianIndex): ...


class K(common.CartesianIndex, kind=common.DimensionKind.VERTICAL): ...


def test_lift_accepts_cartesian_dimension_offset():
    lifted = embedded.lift(lambda *args: 0)()
    lifted.shift(common.CartesianConnectivity(K), 1)  # must not raise


@pytest.mark.parametrize("integer_type", [np.int32, np.int64])
def test_located_field_index_value_from_numpy_integer_is_int(integer_type):
    # a position may hold any integral scalar, while `Index.value` is declared as `int`
    field = embedded.NDArrayLocatedFieldWrapper(
        common._field(np.arange(3.0), domain=common.domain({K: 3}))
    )

    (index,) = field._translate_named_indices({K.tag: integer_type(1)})

    assert type(index.value) is int
    assert field.field_getitem({K.tag: integer_type(1)}) == 1.0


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
