# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Test the names exported by the public `gt4py.next` namespace."""

import os
import subprocess
import sys

import pytest

import gt4py.next as gtx
from gt4py.next import backend as gtx_backend
from gt4py.next.program_processors.runners import dace as dace_runners, gtfn as gtfn_runners


def test_backends_are_exported():
    for name in ["gtfn_cpu", "gtfn_gpu", "dace_cpu", "dace_gpu", "itir_python"]:
        assert name in gtx.__all__
        assert name in dir(gtx)
        assert isinstance(getattr(gtx, name), gtx_backend.Backend)


def test_gtfn_backends():
    assert gtx.gtfn_cpu is gtfn_runners.run_gtfn
    assert gtx.gtfn_gpu is gtfn_runners.run_gtfn_gpu


def test_dace_backends():
    assert gtx.dace_cpu is dace_runners.run_dace_cpu
    assert gtx.dace_gpu is dace_runners.run_dace_gpu


def test_dace_backends_target_the_expected_device():
    # Like `gtfn_gpu`, `dace_gpu` can be accessed on machines without a GPU, it only
    # fails when it is used to allocate fields (see `InvalidGPUFieldBufferAllocator`).
    assert gtx.dace_cpu.name == "run_dace_cpu_opt"
    assert gtx.dace_gpu.name == "run_dace_gpu_opt"


def test_dace_noopt_backends_are_not_exported():
    for name in ["dace_cpu_noopt", "dace_gpu_noopt", "run_dace_cpu", "run_dace_gpu"]:
        assert name not in gtx.__all__
        assert not hasattr(gtx, name)


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="no_such_backend"):
        gtx.no_such_backend  # noqa: B018


_OPEN_DEVICE_FILES = """
import os

def open_device_files():
    paths = (os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd"))
    # NVIDIA: /dev/nvidia*; AMD (ROCm): /dev/kfd and /dev/dri/renderD*
    return sorted(p for p in paths if p.startswith(("/dev/nvidia", "/dev/kfd", "/dev/dri/")))

import cupy
"""


@pytest.mark.requires_gpu
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/fd")
def test_import_creates_no_gpu_context():
    # Spawned compile workers import gt4py.next before their initializer hides the GPU,
    # so a GPU context created at import costs one context per worker.
    script = (
        _OPEN_DEVICE_FILES
        + """
import gt4py.next
import gt4py.next.program_processors.runners.dace
print(open_device_files())

cupy.cuda.Device(0).compute_capability
print(open_device_files())
"""
    )
    env = {k: v for k, v in os.environ.items() if k not in ("CUDAARCHS", "HIPARCHS")}
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    )
    after_import, after_device_query = result.stdout.strip().splitlines()

    assert after_import == "[]"
    assert after_device_query != "[]"  # the check can see a context


@pytest.mark.requires_gpu
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/fd")
def test_dace_cpu_program_creates_no_gpu_context(tmp_path):
    script = (
        _OPEN_DEVICE_FILES
        + """
import numpy as np
import gt4py.next as gtx

class I(gtx.CartesianDimension): ...

@gtx.field_operator
def increment(a: gtx.Field[[I], gtx.float64]) -> gtx.Field[[I], gtx.float64]:
    return a + 1.0

@gtx.program(backend=gtx.dace_cpu)
def program(a: gtx.Field[[I], gtx.float64], out: gtx.Field[[I], gtx.float64]):
    increment(a, out=out)

out = gtx.zeros({I: 4}, dtype=gtx.float64)
program(gtx.ones({I: 4}, dtype=gtx.float64), out, offset_provider={})
assert (out.asnumpy() == 2.0).all()
print(open_device_files())

cupy.cuda.Device(0).compute_capability
print(open_device_files())
"""
    )
    env = {k: v for k, v in os.environ.items() if k not in ("CUDAARCHS", "HIPARCHS")}
    env |= {"GT4PY_BUILD_CACHE_DIR": str(tmp_path / "cache"), "GT4PY_BUILD_JOBS_MODE": "serial"}
    script_path = tmp_path / "dace_cpu_program.py"  # gt4py parses the program from its source file
    script_path.write_text(script)
    result = subprocess.run(
        [sys.executable, str(script_path)], env=env, capture_output=True, text=True, check=True
    )

    after_program, after_device_query = result.stdout.strip().splitlines()

    assert after_program == "[]"
    assert after_device_query != "[]"  # the check can see a context
