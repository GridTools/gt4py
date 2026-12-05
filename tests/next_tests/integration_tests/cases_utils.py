# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared fixtures and helpers for the gt4py.next test suite.

Holds the backend-matrix fixture (``exec_alloc_descriptor``), the mesh fixture
(``mesh_descriptor``) and the grid / mesh descriptors, plus the common
dimension, offset and field-type aliases used across unit, integration and
regression tests. The ``cases`` framework builds on these; see ``cases.py``.
"""

import types
from typing import Any, Protocol, TypeVar

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py._core import definitions as core_defs
from gt4py.next import (
    backend as next_backend,
    common,
    constructors,
    custom_layout_allocators as next_allocators,
)
from gt4py.next.ffront import decorator

import next_tests

from next_tests.toy_connectivity import C2E, C2EDim, Cell, E2V, E2VDim, Edge, V2E, V2EDim, Vertex


__all__ = [
    "exec_alloc_descriptor",
    "mesh_descriptor",
    "simple_cartesian_grid",
    "debug_itir",
    "size",
    "DimsType",
    "DType",
    "IDim",
    "JDim",
    "KDim",
    "Vertex",
    "Edge",
    "Cell",
    "MeshDescriptor",
    "CartesianGridDescriptor",
]


def _no_backend_executor(*args: Any, **kwargs: Any) -> None:
    raise ValueError("No backend selected! Backend selection is mandatory in tests.")


def _no_backend_allocator(*args: Any, **kwargs: Any) -> None:
    raise ValueError("No backend selected! Backend selection is mandatory in tests.")


class NoBackend(next_backend.Backend):
    """Temporary default backend to not accidentally test the wrong backend."""

    def __call__(self, program, *args, **kwargs) -> None:
        raise ValueError("No backend selected! Backend selection is mandatory in tests.")

    def compile(self, program, compile_time_args):
        raise ValueError("No backend selected! Backend selection is mandatory in tests.")

    def __gt_allocator__(
        self,
    ) -> next_allocators.FieldBufferAllocatorProtocol[core_defs.DeviceTypeT]:
        raise ValueError("No backend selected! Backend selection is mandatory in tests.")


no_backend = NoBackend(
    name="no_backend",
    executor=_no_backend_executor,
    allocator=_no_backend_allocator,
    # TODO(tehrengruber): We don't want any transformations, but since `decorator.FieldOperator`
    #  and `decorator.Program` unconditionally do linting on construction we need the
    #  transformations. When this is up to the backend we can remove this again.
    transforms=next_backend.DEFAULT_TRANSFORMS,
)


@pytest.fixture(
    params=[
        next_tests.definitions.ProgramBackendId.ROUNDTRIP,
        next_tests.definitions.ProgramBackendId.GTIR_EMBEDDED,
        next_tests.definitions.ProgramBackendId.GTFN_CPU,
        pytest.param(
            next_tests.definitions.ProgramBackendId.GTFN_GPU, marks=pytest.mark.requires_gpu
        ),
        # will use the default (embedded) execution, but input/output allocated with the provided allocator
        next_tests.definitions.EmbeddedIds.NUMPY_EXECUTION,
        pytest.param(
            next_tests.definitions.EmbeddedIds.CUPY_EXECUTION, marks=pytest.mark.requires_gpu
        ),
        pytest.param(
            next_tests.definitions.EmbeddedIds.JAX_NUMPY_EXECUTION,
            marks=pytest.mark.requires_jax,
        ),
        next_tests.definitions.EmbeddedIds.ARRAY_API_STRICT_EXECUTION,
        pytest.param(
            next_tests.definitions.EmbeddedIds.TORCH_EXECUTION, marks=pytest.mark.requires_torch
        ),
        pytest.param(
            next_tests.definitions.EmbeddedIds.TORCH_CUDA_EXECUTION,
            marks=(
                pytest.mark.requires_torch,
                pytest.mark.requires_torch_cuda,
                pytest.mark.requires_gpu,
            ),
        ),
        pytest.param(
            next_tests.definitions.OptionalProgramBackendId.JAX_JIT,
            marks=pytest.mark.requires_jax,
        ),
        pytest.param(
            next_tests.definitions.OptionalProgramBackendId.TORCH_COMPILE,
            marks=pytest.mark.requires_torch,
        ),
        pytest.param(
            next_tests.definitions.OptionalProgramBackendId.TORCH_COMPILE_CUDA,
            marks=(
                pytest.mark.requires_torch,
                pytest.mark.requires_torch_cuda,
                pytest.mark.requires_gpu,
            ),
        ),
        pytest.param(
            next_tests.definitions.OptionalProgramBackendId.DACE_CPU,
            marks=pytest.mark.uses_dace,
        ),
        pytest.param(
            next_tests.definitions.OptionalProgramBackendId.DACE_GPU,
            marks=(pytest.mark.uses_dace, pytest.mark.requires_gpu),
        ),
        pytest.param(
            next_tests.definitions.OptionalProgramBackendId.DACE_CPU_NO_OPT,
            marks=pytest.mark.uses_dace,
        ),
    ],
    ids=lambda p: p.short_id(),
)
def exec_alloc_descriptor(request):
    """
    Fixture creating field-view operator backend on-demand for tests.

    Notes:
        Check ADR 15 for details on the test-exclusion matrices.
    """
    backend_id = request.param
    backend = backend_id.load()

    for marker, skip_mark, msg in next_tests.definitions.BACKEND_SKIP_TEST_MATRIX.get(
        backend_id, []
    ):
        if marker == next_tests.definitions.ALL or request.node.get_closest_marker(marker):
            skip_mark(msg.format(marker=marker, backend=backend_id))

    backup_backend = decorator.DEFAULT_BACKEND
    decorator.DEFAULT_BACKEND = no_backend
    yield backend
    decorator.DEFAULT_BACKEND = backup_backend


def debug_itir(tree):
    """Compare tree snippets while debugging."""
    from devtools import debug

    from gt4py.eve import formatting
    from gt4py.next.program_processors import EmbeddedDSL

    debug(formatting.format_python_source(EmbeddedDSL.apply(tree)))


DimsType = TypeVar("DimsType")
DType = TypeVar("DType")


class IDim(gtx.CartesianAxisIndex): ...


IHalfDim = common.flip_staggered(IDim)


class JDim(gtx.CartesianAxisIndex): ...


JHalfDim = common.flip_staggered(JDim)


class KDim(gtx.CartesianAxisIndex, kind=gtx.DimensionKind.VERTICAL): ...


KHalfDim = common.flip_staggered(KDim)


class C2V(gtx.NeighborConnectivity[Cell, Vertex]):
    class Local(gtx.LocalDimensionIndex): ...


C2VDim = C2V.Local

size = 10


class CartesianGridDescriptor(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def sizes(self) -> tuple[int, int, int]: ...

    @property
    def offset_provider(self) -> common.OffsetProviderLike: ...  # keyed by declarations

    @property
    def table_types(self) -> common.TableTypes: ...  # keyed by tags, as the IR-level APIs take


def simple_cartesian_grid(
    sizes: int | tuple[int, int, int, int] = (5, 7, 9),
) -> CartesianGridDescriptor:
    if isinstance(sizes, int):
        sizes = (sizes,) * 3
    assert len(sizes) == 3, "sizes must be a tuple of three integers"

    offset_provider = {}

    return types.SimpleNamespace(
        name="simple_cartesian_grid",
        sizes=sizes,
        offset_provider=offset_provider,
        table_types=common.offset_provider_to_type(
            common.as_tag_keyed_offset_provider(offset_provider)
        ),
    )


@pytest.fixture
def cartesian_grid_descriptor() -> CartesianGridDescriptor:
    return simple_cartesian_grid()


class MeshDescriptor(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def num_vertices(self) -> int: ...

    @property
    def num_cells(self) -> int: ...

    @property
    def num_edges(self) -> int: ...

    @property
    def offset_provider(self) -> common.OffsetProviderLike: ...  # keyed by declarations

    @property
    def table_types(self) -> common.TableTypes: ...  # keyed by tags, as the IR-level APIs take


def simple_mesh(allocator) -> MeshDescriptor:
    num_vertices = 9
    num_cells = 8

    v2e_arr = np.array(
        [
            [0, 15, 2, 9],  # 0
            [1, 16, 0, 10],
            [2, 17, 1, 11],
            [3, 9, 5, 12],  # 3
            [4, 10, 3, 13],
            [5, 11, 4, 14],
            [6, 12, 8, 15],  # 6
            [7, 13, 6, 16],
            [8, 14, 7, 17],
        ],
        dtype=gtx.IndexType,
    )

    c2v_arr = np.array(
        [
            [0, 1, 4, 3],
            [1, 2, 5, 4],
            [3, 4, 7, 6],
            [4, 5, 8, 7],
            [6, 7, 1, 0],
            [7, 8, 2, 1],
            [2, 0, 3, 5],
            [5, 3, 6, 8],
        ],
        dtype=gtx.IndexType,
    )

    c2e_arr = np.array(
        [
            [0, 10, 3, 9],
            [1, 11, 4, 10],
            [3, 13, 6, 12],
            [4, 14, 7, 13],
            [6, 16, 0, 15],
            [7, 17, 1, 16],
            [2, 9, 5, 11],
            [5, 12, 8, 14],
        ],
        dtype=gtx.IndexType,
    )

    # create e2v connectivity by inverting v2e
    num_edges = np.max(v2e_arr) + 1
    e2v_arr = [[] for _ in range(0, num_edges)]
    for v in range(0, v2e_arr.shape[0]):
        for e in v2e_arr[v]:
            e2v_arr[e].append(v)
    assert all(len(row) == 2 for row in e2v_arr)
    e2v_arr = np.asarray(e2v_arr, dtype=gtx.IndexType)

    offset_provider = {
        V2E: constructors.as_connectivity(
            domain={Vertex: v2e_arr.shape[0], V2EDim: 4},
            codomain=Edge,
            data=v2e_arr,
            skip_value=None,
            allocator=allocator,
        ),
        E2V: constructors.as_connectivity(
            domain={Edge: e2v_arr.shape[0], E2VDim: 2},
            codomain=Vertex,
            data=e2v_arr,
            skip_value=None,
            allocator=allocator,
        ),
        C2V: constructors.as_connectivity(
            domain={Cell: c2v_arr.shape[0], C2VDim: 4},
            codomain=Vertex,
            data=c2v_arr,
            skip_value=None,
            allocator=allocator,
        ),
        C2E: constructors.as_connectivity(
            domain={Cell: c2e_arr.shape[0], C2EDim: 4},
            codomain=Edge,
            data=c2e_arr,
            skip_value=None,
            allocator=allocator,
        ),
    }

    return types.SimpleNamespace(
        name="simple_mesh",
        num_vertices=num_vertices,
        num_edges=np.int32(num_edges),
        num_cells=num_cells,
        offset_provider=offset_provider,
        table_types=common.offset_provider_to_type(
            common.as_tag_keyed_offset_provider(offset_provider)
        ),
    )


def skip_value_mesh(allocator) -> MeshDescriptor:
    """Mesh with skip values from the GT4Py quickstart guide."""

    num_vertices = 7
    num_cells = 6
    num_edges = 12

    v2e_arr = np.array(
        [
            [1, 8, 7, 0, common._DEFAULT_SKIP_VALUE],
            [2, 8, 1, common._DEFAULT_SKIP_VALUE, common._DEFAULT_SKIP_VALUE],
            [3, 9, 8, 2, common._DEFAULT_SKIP_VALUE],
            [4, 10, 3, common._DEFAULT_SKIP_VALUE, common._DEFAULT_SKIP_VALUE],
            [5, 11, 4, common._DEFAULT_SKIP_VALUE, common._DEFAULT_SKIP_VALUE],
            [0, 6, 4, common._DEFAULT_SKIP_VALUE, common._DEFAULT_SKIP_VALUE],
            [6, 7, 9, 10, 11],
        ],
        dtype=gtx.IndexType,
    )

    e2v_arr = np.array(
        [
            [0, 5],
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [6, 0],
            [0, 2],
            [2, 6],
            [3, 6],
            [4, 6],
        ],
        dtype=gtx.IndexType,
    )

    c2v_arr = np.array(
        [[0, 6, 5], [0, 2, 6], [0, 1, 2], [2, 3, 6], [3, 4, 6], [4, 5, 6]], dtype=gtx.IndexType
    )

    c2e_arr = np.array(
        [
            [0, 6, 7],  # cell 0 (neighbors: edge 0, edge 6, edge 7)
            [7, 8, 9],  # cell 1
            [1, 2, 8],  # cell 2
            [3, 9, 10],  # cell 3
            [4, 10, 11],  # cell 4
            [5, 6, 11],  # cell 5
        ],
        dtype=gtx.IndexType,
    )

    offset_provider = {
        V2E: constructors.as_connectivity(
            domain={Vertex: v2e_arr.shape[0], V2EDim: 5},
            codomain=Edge,
            data=v2e_arr,
            skip_value=common._DEFAULT_SKIP_VALUE,
            allocator=allocator,
        ),
        E2V: constructors.as_connectivity(
            domain={Edge: e2v_arr.shape[0], E2VDim: 2},
            codomain=Vertex,
            data=e2v_arr,
            skip_value=None,
            allocator=allocator,
        ),
        C2V: constructors.as_connectivity(
            domain={Cell: c2v_arr.shape[0], C2VDim: 3},
            codomain=Vertex,
            data=c2v_arr,
            skip_value=None,
            allocator=allocator,
        ),
        C2E: constructors.as_connectivity(
            domain={Cell: c2e_arr.shape[0], C2EDim: 3},
            codomain=Edge,
            data=c2e_arr,
            skip_value=None,
            allocator=allocator,
        ),
    }

    return types.SimpleNamespace(
        name="skip_value_mesh",
        num_vertices=num_vertices,
        num_edges=num_edges,
        num_cells=num_cells,
        offset_provider=offset_provider,
        table_types=common.offset_provider_to_type(
            common.as_tag_keyed_offset_provider(offset_provider)
        ),
    )


@pytest.fixture(
    params=[
        simple_mesh,
        pytest.param(skip_value_mesh, marks=pytest.mark.uses_mesh_with_skip_values),
    ],
    ids=lambda p: p.__name__,
)
def mesh_descriptor(request, exec_alloc_descriptor) -> MeshDescriptor:
    yield request.param(exec_alloc_descriptor.allocator)


def ir_level(mesh: MeshDescriptor) -> MeshDescriptor:
    """
    A copy of `mesh` whose offset provider is keyed by tags, as the IR-level APIs take it.

    The entry points of programs and field operators normalize a provider keyed by declarations
    themselves; tests that drive the lowering or the backends directly hand them the tag-keyed
    form.
    """
    return types.SimpleNamespace(
        **{
            **vars(mesh),
            "offset_provider": common.as_tag_keyed_offset_provider(mesh.offset_provider),
        }
    )
