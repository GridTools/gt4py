# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Contains definition of test-exclusion matrices, see ADR 15."""

import dataclasses
import enum
import functools
import importlib
import types
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Final, Optional

import array_api_strict
import numpy as np
import pytest

from gt4py._core import definitions as core_defs
from gt4py.next import common, constructors

# Skip definitions
XFAIL = pytest.xfail
SKIP = pytest.skip


# Program processors
class _PythonObjectIdMixin:
    # Only useful for classes inheriting from (str, enum.Enum)
    def __str__(self) -> str:
        assert isinstance(self.value, str)
        return self.value

    def load(self) -> object:
        if make_toolchain := _BACKEND_ALLOCATOR_LAYOUT_TOOLCHAINS.get(self.value):
            return make_toolchain()
        *mods, obj = self.value.split(".")
        globs = {"_m": importlib.import_module(".".join(mods))}
        obj = eval(f"_m.{obj}", globs)
        return obj

    def short_id(self, num_components: int = 2) -> str:
        return ".".join(self.value.split(".")[-num_components:])


class ProgramBackendId(_PythonObjectIdMixin, str, enum.Enum):
    GTFN_CPU = "gt4py.next.program_processors.runners.gtfn.run_gtfn"
    GTFN_CPU_NO_TRANSFORMS = "gt4py.next.program_processors.runners.gtfn.run_gtfn_no_transforms"
    GTFN_GPU = "gt4py.next.program_processors.runners.gtfn.run_gtfn_gpu"
    ROUNDTRIP = "gt4py.next.program_processors.runners.roundtrip.default"
    ROUNDTRIP_NO_TRANSFORMS = "gt4py.next.program_processors.runners.roundtrip.no_transforms"
    GTIR_EMBEDDED = "gt4py.next.program_processors.runners.roundtrip.gtir"
    ROUNDTRIP_WITH_TEMPORARIES = "gt4py.next.program_processors.runners.roundtrip.with_temporaries"
    DOUBLE_ROUNDTRIP = "gt4py.next.program_processors.runners.double_roundtrip.backend"


@dataclasses.dataclass(frozen=True)
class EmbeddedDummyBackend:
    name: str
    allocator: constructors.Allocator
    executor: Final = None


def _optional_module(name: str) -> Optional[ModuleType]:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


numpy_execution = EmbeddedDummyBackend("EmbeddedNumPy", np)
cupy_execution = EmbeddedDummyBackend("EmbeddedCuPy", _optional_module("cupy"))
jax_numpy_execution = EmbeddedDummyBackend("EmbeddedJaxNumPy", _optional_module("jax.numpy"))
array_api_strict_execution = EmbeddedDummyBackend("EmbeddedArrayAPIStrict", array_api_strict)
torch_execution = EmbeddedDummyBackend("EmbeddedTorch", _optional_module("torch"))


def _row_major_layout_mapper(dims: Sequence[common.Dimension]) -> tuple[int, ...]:
    return tuple(range(len(dims)))


class _TorchCUDAAllocator:
    """Allocates torch tensors on a CUDA device given explicitly, not through the torch default device."""

    __gt_device_type__ = core_defs.DeviceType.CUDA

    @property
    def __gt_layout_mapper__(self) -> Callable[[Sequence[common.Dimension]], tuple[int, ...]]:
        # `torch.empty` allocates in row-major order: the last dimension is innermost.
        return _row_major_layout_mapper

    def __gt_allocate__(
        self,
        domain: common.Domain,
        dtype: core_defs.DType,
        device_id: int = 0,
        aligned_index: object = None,
    ) -> types.SimpleNamespace:
        import torch

        return types.SimpleNamespace(
            ndarray=torch.empty(
                domain.shape,
                dtype=getattr(torch, np.dtype(dtype.scalar_type).name),
                device=torch.device("cuda", device_id),
            )
        )


torch_cuda_execution = EmbeddedDummyBackend("EmbeddedTorchCUDA", _TorchCUDAAllocator())


_torch_compile = _optional_module(
    "gt4py.next.program_processors.runners.experimental.torch_compile"
)
torch_compile_cuda = (
    dataclasses.replace(
        _torch_compile.torch_compile, name="torch_compile_cuda", allocator=_TorchCUDAAllocator()
    )
    if _torch_compile is not None
    else None
)


class EmbeddedIds(_PythonObjectIdMixin, str, enum.Enum):
    NUMPY_EXECUTION = "next_tests.definitions.numpy_execution"
    CUPY_EXECUTION = "next_tests.definitions.cupy_execution"
    JAX_NUMPY_EXECUTION = "next_tests.definitions.jax_numpy_execution"
    ARRAY_API_STRICT_EXECUTION = "next_tests.definitions.array_api_strict_execution"
    TORCH_EXECUTION = "next_tests.definitions.torch_execution"
    TORCH_CUDA_EXECUTION = "next_tests.definitions.torch_cuda_execution"


class OptionalProgramBackendId(_PythonObjectIdMixin, str, enum.Enum):
    DACE_CPU = "gt4py.next.program_processors.runners.dace.run_dace_cpu"
    DACE_GPU = "gt4py.next.program_processors.runners.dace.run_dace_gpu"
    DACE_CPU_NO_OPT = "gt4py.next.program_processors.runners.dace.run_dace_cpu_noopt"
    JAX_JIT = "gt4py.next.program_processors.runners.experimental.jax_jit.jax_jit"
    TORCH_COMPILE = "gt4py.next.program_processors.runners.experimental.torch_compile.torch_compile"
    TORCH_COMPILE_CUDA = "next_tests.definitions.torch_compile_cuda"


@functools.cache
def _gtfn_with_backend_allocator_layout(*, gpu: bool, transforms: bool = True) -> object:
    from gt4py.next.program_processors.runners import gtfn

    cfg = gtfn.GTFNConfig(gpu=gpu, use_backend_allocator_layout=True)
    if transforms:
        return gtfn.make_gtfn_toolchain(cfg)
    return gtfn.make_gtfn_toolchain(
        cfg,
        name_postfix="_no_transforms",
        translation=functools.partial(gtfn.make_gtfn_translation, enable_itir_transforms=False),
    )


@functools.cache
def _dace_with_backend_allocator_layout(*, gpu: bool, auto_optimize: bool) -> object:
    from gt4py.next.program_processors.runners.dace.workflow import (
        backend as dace_backend,
        factory as dace_factory,
    )

    return dace_backend.make_dace_toolchain(
        dace_factory.DaCeConfig(
            gpu=gpu, auto_optimize=auto_optimize, use_backend_allocator_layout=True
        )
    )


#: The compiled backends are tested with toolchains that assume the memory layout
#: of the backend allocator for all field and connectivity arguments, see
#: `ToolchainConfig.use_backend_allocator_layout`. These builders are loaded in
#: place of the module-level toolchains of the backend modules: they mirror them,
#: keeping their names, and are cached so that all tests share one instance.
_BACKEND_ALLOCATOR_LAYOUT_TOOLCHAINS: Final[dict[str, Callable[[], object]]] = {
    ProgramBackendId.GTFN_CPU: functools.partial(_gtfn_with_backend_allocator_layout, gpu=False),
    ProgramBackendId.GTFN_CPU_NO_TRANSFORMS: functools.partial(
        _gtfn_with_backend_allocator_layout, gpu=False, transforms=False
    ),
    ProgramBackendId.GTFN_GPU: functools.partial(_gtfn_with_backend_allocator_layout, gpu=True),
    OptionalProgramBackendId.DACE_CPU: functools.partial(
        _dace_with_backend_allocator_layout, gpu=False, auto_optimize=True
    ),
    OptionalProgramBackendId.DACE_GPU: functools.partial(
        _dace_with_backend_allocator_layout, gpu=True, auto_optimize=True
    ),
    OptionalProgramBackendId.DACE_CPU_NO_OPT: functools.partial(
        _dace_with_backend_allocator_layout, gpu=False, auto_optimize=False
    ),
}


class ProgramFormatterId(_PythonObjectIdMixin, str, enum.Enum):
    GTFN_CPP_FORMATTER = "gt4py.next.program_processors.formatters.gtfn.format_cpp"
    ITIR_PRETTY_PRINTER = (
        "gt4py.next.program_processors.formatters.pretty_print.format_itir_and_check"
    )
    LISP_FORMATTER = "gt4py.next.program_processors.formatters.lisp.format_lisp"


# Test markers
# Special marker that skips all tests. This is not a regular pytest marker, but handled explicitly
# to avoid needing to mark all tests.
ALL = "all"
REQUIRES_ATLAS = "requires_atlas"
USES_APPLIED_SHIFTS = "uses_applied_shifts"
USES_CAN_DEREF = "uses_can_deref"
USES_COMPOSITE_SHIFTS = "uses_composite_shifts"
USES_CONSTANT_FIELDS = "uses_constant_fields"
USES_DYNAMIC_OFFSETS = "uses_dynamic_offsets"
USES_FLOORDIV = "uses_floordiv"
USES_IF_STMTS = "uses_if_stmts"
USES_IR_IF_STMTS = "uses_ir_if_stmts"
USES_INDEX_FIELDS = "uses_index_fields"
USES_LIFT = "uses_lift"
USES_NEGATIVE_MODULO = "uses_negative_modulo"
USES_OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM = "uses_offset_tag_differing_from_local_dim"
USES_OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_IN_REDUCTION = (
    "uses_offset_tag_differing_from_local_dim_in_reduction"
)
USES_ORIGIN = "uses_origin"
USES_REDUCE_WITH_LAMBDA = "uses_reduce_with_lambda"
USES_SCAN = "uses_scan"
USES_SCAN_IN_FIELD_OPERATOR = "uses_scan_in_field_operator"
USES_SCAN_WITHOUT_FIELD_ARGS = "uses_scan_without_field_args"
USES_SCAN_NESTED = "uses_scan_nested"
USES_SPARSE_FIELDS = "uses_sparse_fields"
USES_SPARSE_FIELDS_AS_OUTPUT = "uses_sparse_fields_as_output"
USES_REDUCTION_WITH_ONLY_SPARSE_FIELDS = "uses_reduction_with_only_sparse_fields"
USES_STRIDED_NEIGHBOR_OFFSET = "uses_strided_neighbor_offset"
USES_TUPLE_ARGS = "uses_tuple_args"
USES_TUPLES_ARGS_WITH_DIFFERENT_BUT_PROMOTABLE_DIMS = (
    "uses_tuple_args_with_different_but_promotable_dims"
)
USES_TUPLE_ITERATOR = "uses_tuple_iterator"
USES_TUPLE_RETURNS = "uses_tuple_returns"
USES_ZERO_DIMENSIONAL_FIELDS = "uses_zero_dimensional_fields"
USES_CARTESIAN_SHIFT = "uses_cartesian_shift"
USES_UNSTRUCTURED_SHIFT = "uses_unstructured_shift"
USES_MAX_OVER = "uses_max_over"
USES_MATH_OUTSIDE_ARRAY_API = "uses_math_outside_array_api"
USES_MESH_WITH_SKIP_VALUES = "uses_mesh_with_skip_values"
USES_PROGRAM_METRICS = "uses_program_metrics"
USES_SCALAR_IN_DOMAIN_AND_FO = "uses_scalar_in_domain_and_fo"
USES_CONCAT_WHERE = "uses_concat_where"
EMBEDDED_CONCAT_WHERE_INFINITE_DOMAIN = "embedded_concat_where_infinite_domain"
EMBEDDED_CONCAT_WHERE_NON_CONTIGUOUS_DOMAIN = "embedded_concat_where_non_contiguous_domain"
USES_CONCAT_WHERE_NON_CONTIGUOUS_DYNAMIC_DOMAIN = "uses_concat_where_non_contiguous_dynamic_domain"
USES_PROGRAM_WITH_SLICED_OUT_ARGUMENTS = "uses_program_with_sliced_out_arguments"
USES_SCALAR_IN_CONTROL_FLOW = "uses_scalar_in_control_flow"
USES_SCALAR_IN_DOMAIN = "uses_scalar_in_domain"
USES_SCAN_CARRY_IN_CONTROL_FLOW = "uses_scan_carry_in_control_flow"
CHECKS_SPECIFIC_ERROR = "checks_specific_error"

# Skip messages (available format keys: 'marker', 'backend')
UNSUPPORTED_MESSAGE = "'{marker}' tests not supported by '{backend}' backend"
BINDINGS_UNSUPPORTED_MESSAGE = "'{marker}' not supported by '{backend}' bindings"
REDUCTION_WITH_ONLY_SPARSE_FIELDS_MESSAGE = (
    "We cannot unroll a reduction on a sparse field only (not clear if it is legal ITIR)"
)
#: An offset and its local dimension must currently share a name on most backends, because
#: the connectivity is looked up in the offset provider by the *local dimension's* name.
#: Lifted for the gtfn shift path by #1789; see
#: `regression_tests/ffront_tests/test_offset_dimensions_names.py`.
OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_MESSAGE = (
    "'{marker}': '{backend}' looks the connectivity up by the local dimension's name,"
    " so it must equal the offset tag"
)
# Index-only vs. consequential markers:
# A `uses_*` marker only affects execution if it appears in one of the skip lists below (and thus
# in `BACKEND_SKIP_TEST_MATRIX`); such a marker is "consequential" -- it applies the listed
# SKIP/XFAIL on the matching backends. A marker referenced nowhere here is "index-only": it has no
# runtime effect and is purely a queryable feature tag (`pytest -m uses_<feature>`), hence always
# safe to add. Because `xfail_strict` is enabled, adding a consequential marker to a test that
# currently PASSES on a listed backend turns it into an unexpected pass (xpass) and FAILS -- so add
# a consequential marker only once the test genuinely fails on that backend, and validate per-backend.
# `uses_dace` is the one exception to "index-only is safe to add": it selects the nox test matrix
# (`-m "uses_dace"` vs `-m "not uses_dace"` in `noxfile.py`), so tagging a test with it *removes*
# that test from every `internal` session, and untagging removes it from the `dace` ones.

# Common list of feature markers to skip
COMMON_SKIP_TEST_LIST = [
    (USES_APPLIED_SHIFTS, XFAIL, UNSUPPORTED_MESSAGE),
    (USES_NEGATIVE_MODULO, XFAIL, UNSUPPORTED_MESSAGE),
    (USES_REDUCTION_WITH_ONLY_SPARSE_FIELDS, XFAIL, REDUCTION_WITH_ONLY_SPARSE_FIELDS_MESSAGE),
    (USES_SPARSE_FIELDS_AS_OUTPUT, XFAIL, UNSUPPORTED_MESSAGE),
    (USES_TUPLES_ARGS_WITH_DIFFERENT_BUT_PROMOTABLE_DIMS, XFAIL, UNSUPPORTED_MESSAGE),
]
# Markers to skip because of missing features in the domain inference
DOMAIN_INFERENCE_SKIP_LIST = [
    (USES_STRIDED_NEIGHBOR_OFFSET, XFAIL, UNSUPPORTED_MESSAGE),
]
DACE_SKIP_TEST_LIST = (
    COMMON_SKIP_TEST_LIST
    + DOMAIN_INFERENCE_SKIP_LIST
    + [
        (USES_CAN_DEREF, XFAIL, UNSUPPORTED_MESSAGE),
        (USES_COMPOSITE_SHIFTS, XFAIL, UNSUPPORTED_MESSAGE),
        (USES_LIFT, XFAIL, UNSUPPORTED_MESSAGE),
        (USES_REDUCE_WITH_LAMBDA, XFAIL, UNSUPPORTED_MESSAGE),
        (USES_SPARSE_FIELDS, XFAIL, UNSUPPORTED_MESSAGE),
        (USES_TUPLE_ITERATOR, XFAIL, UNSUPPORTED_MESSAGE),
        (
            USES_OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM,
            XFAIL,
            OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_MESSAGE,
        ),
        (
            USES_OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_IN_REDUCTION,
            XFAIL,
            OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_MESSAGE,
        ),
    ]
)
#: With runtime domain bounds, domain inference merges the pieces of a non-contiguous
#: `concat_where` domain into their convex hull, so the branches read their arguments
#: out of bounds. This happens on all backends and the values read out of bounds are
#: overwritten, but with the backend allocator layout DaCe lowers the copy to
#: `cudaMemcpy2DAsync`, which rejects the out-of-range pointer and skips the copy.
#: TODO(edopao): follow up on the fix in https://github.com/GridTools/gt4py/pull/2673.
CONCAT_WHERE_NON_CONTIGUOUS_DYNAMIC_DOMAIN_MESSAGE = (
    "'{marker}': convex hull of the 'concat_where' domain leads to an out-of-bounds"
    " 'cudaMemcpy2DAsync' in '{backend}'"
)
DACE_GPU_SKIP_TEST_LIST = DACE_SKIP_TEST_LIST + [
    (
        USES_CONCAT_WHERE_NON_CONTIGUOUS_DYNAMIC_DOMAIN,
        XFAIL,
        CONCAT_WHERE_NON_CONTIGUOUS_DYNAMIC_DOMAIN_MESSAGE,
    )
]
EMBEDDED_SKIP_LIST = [
    (CHECKS_SPECIFIC_ERROR, XFAIL, UNSUPPORTED_MESSAGE),
    (
        USES_SCAN_WITHOUT_FIELD_ARGS,
        XFAIL,
        UNSUPPORTED_MESSAGE,
    ),  # we can't extract the field type from scan args
    (EMBEDDED_CONCAT_WHERE_INFINITE_DOMAIN, XFAIL, UNSUPPORTED_MESSAGE),
    (EMBEDDED_CONCAT_WHERE_NON_CONTIGUOUS_DOMAIN, XFAIL, UNSUPPORTED_MESSAGE),
    (
        USES_OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_IN_REDUCTION,
        XFAIL,
        OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_MESSAGE,
    ),
]
JAX_EMBEDDED_SKIP_LIST = EMBEDDED_SKIP_LIST + [
    (USES_PROGRAM_WITH_SLICED_OUT_ARGUMENTS, XFAIL, UNSUPPORTED_MESSAGE),
]
#: under a tracing compiler, scalar arguments are traced unless they are in `static_params`
TRACED_SCALARS_SKIP_LIST = [
    (USES_SCALAR_IN_CONTROL_FLOW, XFAIL, UNSUPPORTED_MESSAGE),
    (USES_SCALAR_IN_DOMAIN, XFAIL, UNSUPPORTED_MESSAGE),
    (USES_SCAN_CARRY_IN_CONTROL_FLOW, XFAIL, UNSUPPORTED_MESSAGE),
]
JAX_JIT_SKIP_LIST = JAX_EMBEDDED_SKIP_LIST + TRACED_SCALARS_SKIP_LIST
TORCH_COMPILE_SKIP_LIST = EMBEDDED_SKIP_LIST + TRACED_SCALARS_SKIP_LIST
# TODO(havogt): inductor builds CPU code with `$CXX`, which is `hipcc` on the ROCm CI and fails
TORCH_COMPILE_CPU_MESSAGE = "'torch.compile' on CPU is skipped for now."
ARRAY_API_STRICT_EMBEDDED_SKIP_LIST = EMBEDDED_SKIP_LIST + [
    (USES_MATH_OUTSIDE_ARRAY_API, XFAIL, "Not in the Array API standard."),
]
ROUNDTRIP_SKIP_LIST = DOMAIN_INFERENCE_SKIP_LIST + [
    (USES_PROGRAM_METRICS, XFAIL, UNSUPPORTED_MESSAGE),
    (USES_SPARSE_FIELDS_AS_OUTPUT, XFAIL, UNSUPPORTED_MESSAGE),
    (USES_TUPLES_ARGS_WITH_DIFFERENT_BUT_PROMOTABLE_DIMS, XFAIL, UNSUPPORTED_MESSAGE),
    (USES_CONCAT_WHERE, XFAIL, UNSUPPORTED_MESSAGE),
]
GTIR_EMBEDDED_SKIP_LIST = ROUNDTRIP_SKIP_LIST + [
    # NOTE: not in `ROUNDTRIP_SKIP_LIST`: the roundtrip backend passes this, only the
    # lower-level `iterator/embedded.py` execution keys on the local dimension's name.
    (
        USES_OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_IN_REDUCTION,
        XFAIL,
        OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_MESSAGE,
    ),
]
GTFN_SKIP_TEST_LIST = (
    COMMON_SKIP_TEST_LIST
    + DOMAIN_INFERENCE_SKIP_LIST
    + [
        # floordiv not yet supported, see https://github.com/GridTools/gt4py/issues/1136
        (USES_FLOORDIV, XFAIL, BINDINGS_UNSUPPORTED_MESSAGE),
        (USES_STRIDED_NEIGHBOR_OFFSET, XFAIL, BINDINGS_UNSUPPORTED_MESSAGE),
        # max_over broken, see https://github.com/GridTools/gt4py/issues/1289
        (USES_MAX_OVER, XFAIL, UNSUPPORTED_MESSAGE),
        # NOTE: only the reduction; #1789 lifted this for the shift path.
        (
            USES_OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_IN_REDUCTION,
            XFAIL,
            OFFSET_TAG_DIFFERING_FROM_LOCAL_DIM_MESSAGE,
        ),
    ]
)

#: Skip matrix, contains for each backend processor a list of tuples with following fields:
#: (<test_marker>, <skip_definition, <skip_message>)
BACKEND_SKIP_TEST_MATRIX = {
    EmbeddedIds.NUMPY_EXECUTION: EMBEDDED_SKIP_LIST,
    EmbeddedIds.CUPY_EXECUTION: EMBEDDED_SKIP_LIST,
    EmbeddedIds.JAX_NUMPY_EXECUTION: JAX_EMBEDDED_SKIP_LIST,
    EmbeddedIds.ARRAY_API_STRICT_EXECUTION: ARRAY_API_STRICT_EMBEDDED_SKIP_LIST,
    EmbeddedIds.TORCH_EXECUTION: EMBEDDED_SKIP_LIST,
    EmbeddedIds.TORCH_CUDA_EXECUTION: EMBEDDED_SKIP_LIST,
    OptionalProgramBackendId.DACE_CPU: DACE_SKIP_TEST_LIST,
    OptionalProgramBackendId.DACE_GPU: DACE_GPU_SKIP_TEST_LIST,
    OptionalProgramBackendId.DACE_CPU_NO_OPT: DACE_SKIP_TEST_LIST,
    OptionalProgramBackendId.JAX_JIT: JAX_JIT_SKIP_LIST,
    OptionalProgramBackendId.TORCH_COMPILE: [(ALL, SKIP, TORCH_COMPILE_CPU_MESSAGE)],
    OptionalProgramBackendId.TORCH_COMPILE_CUDA: TORCH_COMPILE_SKIP_LIST,
    ProgramBackendId.GTFN_CPU: GTFN_SKIP_TEST_LIST
    + [(USES_SCAN_NESTED, XFAIL, UNSUPPORTED_MESSAGE)],
    ProgramBackendId.GTFN_GPU: GTFN_SKIP_TEST_LIST
    + [(USES_SCAN_NESTED, XFAIL, UNSUPPORTED_MESSAGE)],
    ProgramFormatterId.GTFN_CPP_FORMATTER: DOMAIN_INFERENCE_SKIP_LIST
    + [
        (USES_REDUCTION_WITH_ONLY_SPARSE_FIELDS, XFAIL, REDUCTION_WITH_ONLY_SPARSE_FIELDS_MESSAGE),
    ],
    ProgramFormatterId.LISP_FORMATTER: DOMAIN_INFERENCE_SKIP_LIST,
    ProgramBackendId.ROUNDTRIP: ROUNDTRIP_SKIP_LIST,
    ProgramBackendId.DOUBLE_ROUNDTRIP: ROUNDTRIP_SKIP_LIST,
    ProgramBackendId.ROUNDTRIP_WITH_TEMPORARIES: ROUNDTRIP_SKIP_LIST
    + [
        (ALL, XFAIL, UNSUPPORTED_MESSAGE),
        (USES_STRIDED_NEIGHBOR_OFFSET, XFAIL, UNSUPPORTED_MESSAGE),
    ],
    ProgramBackendId.GTIR_EMBEDDED: GTIR_EMBEDDED_SKIP_LIST,
}
