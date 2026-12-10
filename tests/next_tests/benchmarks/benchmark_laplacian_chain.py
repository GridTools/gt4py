# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Final

import numpy as np
import pytest

from gt4py import next as gtx
from gt4py.next import Dims, gtfn_cpu, gtfn_gpu, typing as gtx_typing

try:
    import cupy as cp
except ImportError:
    cp = None


if TYPE_CHECKING:
    from pytest_benchmark import fixture as ptb_fixture


BACKENDS: Final = [gtfn_cpu, gtfn_gpu] if cp is not None else [gtfn_cpu]
MAX_DEPTH: Final = 6
SIZES: Final = tuple(
    int(s) for s in os.environ.get("GT4PY_BENCHMARK_LAP_SIZES", "128,128,80").split(",")
)

IDim = gtx.Dimension("IDim")
JDim = gtx.Dimension("JDim")
KDim = gtx.Dimension("KDim", kind=gtx.DimensionKind.VERTICAL)
Field3D = gtx.Field[Dims[IDim, JDim, KDim], gtx.float64]


@gtx.field_operator
def lap1(f: Field3D) -> Field3D:
    return -4.0 * f + f(IDim + 1) + f(IDim - 1) + f(JDim + 1) + f(JDim - 1)


@gtx.field_operator
def lap2(f: Field3D) -> Field3D:
    return lap1(lap1(f))


@gtx.field_operator
def lap3(f: Field3D) -> Field3D:
    return lap1(lap2(f))


@gtx.field_operator
def lap4(f: Field3D) -> Field3D:
    return lap1(lap3(f))


@gtx.field_operator
def lap5(f: Field3D) -> Field3D:
    return lap1(lap4(f))


@gtx.field_operator
def lap6(f: Field3D) -> Field3D:
    return lap1(lap5(f))


LAP_N: Final = {1: lap1, 2: lap2, 3: lap3, 4: lap4, 5: lap5, 6: lap6}


def lap_reference(f: np.ndarray, depth: int) -> np.ndarray:
    for _ in range(depth):
        f = -4.0 * f[1:-1, 1:-1] + f[2:, 1:-1] + f[:-2, 1:-1] + f[1:-1, 2:] + f[1:-1, :-2]
    return f


def setup_lap_n(backend: gtx_typing.Backend, depth: int, sizes: tuple[int, int, int] = SIZES):
    ni, nj, nk = sizes
    rng = np.random.default_rng(42)
    domain = {IDim: range(ni), JDim: range(nj), KDim: range(nk)}
    f = gtx.as_field(domain, rng.random((ni, nj, nk)), allocator=backend)
    out = gtx.zeros(domain, dtype=gtx.float64, allocator=backend)
    program = LAP_N[depth].with_backend(backend)
    kwargs = dict(
        out=out,
        domain={IDim: (depth, ni - depth), JDim: (depth, nj - depth), KDim: (0, nk)},
        offset_provider={},
    )
    return program, f, kwargs


@pytest.mark.parametrize("depth", list(LAP_N))
@pytest.mark.parametrize("backend", BACKENDS, ids=lambda b: b.name)
def benchmark_laplacian_chain(
    benchmark: ptb_fixture.BenchmarkFixture, backend: gtx_typing.Backend, depth: int
):
    program, f, kwargs = setup_lap_n(backend, depth)
    program(f, **kwargs)
    d = depth
    np.testing.assert_allclose(
        kwargs["out"].asnumpy()[d:-d, d:-d], lap_reference(f.asnumpy(), depth)
    )

    if cp is not None and backend is gtfn_gpu:

        def run():
            program(f, **kwargs)
            cp.cuda.runtime.deviceSynchronize()

    else:

        def run():
            program(f, **kwargs)

    benchmark(run)
