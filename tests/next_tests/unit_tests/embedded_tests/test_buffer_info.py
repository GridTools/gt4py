# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

import gt4py.next.common as common
from gt4py._core import definitions as core_defs, ndarray_utils as core_ndarray_utils
from gt4py.next.embedded import array_ops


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
