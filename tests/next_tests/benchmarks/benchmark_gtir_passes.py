# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmarks of the tree handling (frontend, type inference and passes) on small GTIR programs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from gt4py import next as gtx
from gt4py.next import common, neighbor_sum
from gt4py.next.iterator.transforms import apply_common_transforms
from gt4py.next.iterator.type_system import inference


if TYPE_CHECKING:
    from pytest_benchmark import fixture as ptb_fixture

Vertex = gtx.Dimension("Vertex")
Edge = gtx.Dimension("Edge")
V2EDim = gtx.Dimension("V2E", kind=gtx.DimensionKind.LOCAL)
IDim = gtx.Dimension("IDim")
JDim = gtx.Dimension("JDim")
V2E = gtx.FieldOffset("V2E", source=Edge, target=(Vertex, V2EDim))

OFFSET_PROVIDER = {
    "V2E": gtx.as_connectivity(
        [Vertex, V2EDim], codomain=Edge, data=np.zeros((10, 6), dtype=np.int32)
    )
}
OFFSET_PROVIDER_TYPE = common.offset_provider_to_type(OFFSET_PROVIDER)


def _make_programs() -> dict[str, gtx.ffront.decorator.Program]:
    """Create new programs, since the (cached) frontend stages are computed per instance."""

    @gtx.field_operator
    def laplacian(
        f: gtx.Field[[IDim, JDim], float],
    ) -> gtx.Field[[IDim, JDim], float]:
        return 4.0 * f - (f(IDim + 1) + f(IDim - 1) + f(JDim + 1) + f(JDim - 1))

    @gtx.program
    def laplacian_program(f: gtx.Field[[IDim, JDim], float], out: gtx.Field[[IDim, JDim], float]):
        laplacian(f, out=out)

    @gtx.field_operator
    def edge_sum(
        edges: gtx.Field[[Edge], float], weights: gtx.Field[[Vertex, V2EDim], float]
    ) -> gtx.Field[[Vertex], float]:
        return neighbor_sum(edges(V2E) * weights, axis=V2EDim)

    @gtx.program
    def edge_sum_program(
        edges: gtx.Field[[Edge], float],
        weights: gtx.Field[[Vertex, V2EDim], float],
        out: gtx.Field[[Vertex], float],
    ):
        edge_sum(edges, weights, out=out)

    return {"laplacian": laplacian_program, "edge_sum": edge_sum_program}


@pytest.fixture(params=["laplacian", "edge_sum"])
def program_name(request: pytest.FixtureRequest) -> str:
    return request.param


def benchmark_frontend_to_gtir(benchmark: ptb_fixture.BenchmarkFixture, program_name: str):
    benchmark(lambda: _make_programs()[program_name].gtir)


def benchmark_gtir_type_inference(benchmark: ptb_fixture.BenchmarkFixture, program_name: str):
    gtir = _make_programs()[program_name].gtir

    benchmark(inference.ITIRTypeInference.apply, gtir, offset_provider_type=OFFSET_PROVIDER_TYPE)


def benchmark_gtir_transforms(benchmark: ptb_fixture.BenchmarkFixture, program_name: str):
    gtir = _make_programs()[program_name].gtir

    benchmark(apply_common_transforms, gtir, offset_provider=OFFSET_PROVIDER)
