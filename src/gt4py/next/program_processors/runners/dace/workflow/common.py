# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import os
from typing import Any, Final, Generator, Optional, TypeAlias

import dace
from typing_extensions import Protocol, runtime_checkable

from gt4py._core import definitions as core_defs
from gt4py.eve import xtyping
from gt4py.next import config as gtx_config
from gt4py.next.otf.compilation import common as gtx_compilation_common


SDFG_ARG_METRIC_LEVEL: Final[str] = "gt_metrics_level"
"""Name of SDFG argument to input the GT4Py metrics level."""


SDFG_ARG_METRIC_LEVEL_DTYPE: Final[dace.dtypes.typeclass] = dace.int32
"""DaCe datatype of `SDFG_ARG_METRIC_LEVEL` argument."""


SDFG_ARG_METRIC_COMPUTE_TIME: Final[str] = "gt_compute_time"
"""Name of SDFG argument to return the total compute time to GT4Py."""


SDFG_ARG_METRIC_COMPUTE_TIME_DTYPE: Final[dace.dtypes.typeclass] = dace.float64
"""DaCe datatype of `SDFG_ARG_METRIC_COMPUTE_TIME` argument."""


SDFG_ARG_EXTERNAL_GPU_STREAM: Final[str] = "gt_external_gpu_stream"
"""Name of SDFG argument to input an external GPU stream to GT4Py."""


SDFG_ARG_EXTERNAL_GPU_STREAM_DTYPE: Final[dace.dtypes.typeclass] = dace.int64
"""DaCe datatype of `SDFG_ARG_EXTERNAL_GPU_STREAM` argument, see `GPUStreamHandle`."""


ExternalWorkspace: TypeAlias = dict[
    core_defs.DeviceType, xtyping.ArrayInterface | xtyping.CUDAArrayInterface
]
""" Mapping from device types to array-like objects.

    The array-like objects must be accepted by `dace.dtypes.array_interface_ptr()`
    as a workspace: a host array exposing `gt4py.eve.xtyping.ArrayInterface`
    or a device array exposing `gt4py.eve.xtyping.CUDAArrayInterface`.
"""


@runtime_checkable
class GPUStream(Protocol):
    """A GPU stream object that exposes its handle, for example `cupy.cuda.Stream`."""

    @property
    def ptr(self) -> int:
        """The pointer value of the stream (`cudaStream_t` or `hipStream_t`)."""
        ...

    def __hash__(self) -> int:
        return self.ptr


GPUStreamHandle: TypeAlias = int | GPUStream
""" Handle of a GPU stream (`cudaStream_t` or `hipStream_t`).

    Either the pointer value of the stream as an integer, or a stream object that
    exposes it as the `ptr` attribute, for example `cupy.cuda.Stream`. It is passed
    to the SDFG at runtime as an integer, see `SDFG_ARG_EXTERNAL_GPU_STREAM` and
    `get_gpu_stream_ptr()`.
"""


DEFAULT_GPU_STREAM: Final[int] = 0
"""The pointer value of the default GPU stream, i.e. `nullptr`."""


def get_gpu_stream_ptr(stream: GPUStreamHandle | None) -> int:
    """Return the pointer value of a GPU stream, as an integer.

    Args:
        stream: The GPU stream handle. `None` selects the default stream.

    Returns:
        The pointer value of the stream, `DEFAULT_GPU_STREAM` for the default stream.

    Raises:
        TypeError: If `stream` is neither an integer nor a stream object that exposes
            the `ptr` attribute.
    """
    if stream is None:
        return DEFAULT_GPU_STREAM
    # NOTE: `bool` is a subclass of `int`, but it is not a valid stream handle.
    if isinstance(stream, int) and not isinstance(stream, bool):
        return stream
    if isinstance(stream, GPUStream) and isinstance(stream.ptr, int):
        return stream.ptr
    raise TypeError(
        f"Invalid GPU stream: should be of type 'int' or a stream object with an integer "
        f"'ptr' attribute, for example 'cupy.cuda.Stream', got '{type(stream).__name__}'."
    )


def set_dace_config(
    device_type: core_defs.DeviceType,
    cmake_build_type: Optional[gtx_config.CMakeBuildType] = None,
) -> None:
    """Set the DaCe configuration as required by GT4Py.

    This function should never be used directly, instead the context manager
    `dace_context()` should be used!
    Furthermore, all changes to `dace.Config` are applied by this function.

    Args:
        device_type: Target device type, needed for compiler config.
        cmake_build_type: CMake build type, needed for compiler config.

    Note:
        For every thread DaCe will maintain a separate set of configuration. Thus,
        the will not influence each other. It is also important that a thread will
        not inherent the configuration of its parent, but it will be initialized
        to the default. This means that this function should be always called.
        When working on DaCe.
    """
    # NOTE: Each thread maintains its own set of configuration, i.e. `dace.Config` is
    #   a thread local variable. This means it is safe to set values that are different
    #   for each thread.

    # We rely on dace cache to avoid recompiling the SDFG.
    #   Note that the workflow step with the persistent `FileCache` store
    #   is translating from `CompilableProgram` (ITIR.Program + CompileTimeArgs)
    #   to `ProgramSource`, so this step is storing in cache only the result
    #   of the SDFG transformations, not the compiled program binary.
    dace.Config.set("compiler.use_cache", value=True)

    # We rely on gt4py function `get_cache_folder` to get a unique build folder
    #   for each program. Within this folder, by setting 'cache=single', dace will
    #   cache the generated code and binary objects for the program SDFG, without
    #   creating any further sub-folder to compile the SDFG.
    dace.Config.set("cache", value="single")

    # Disable detection of the device architecture in DaCe, and instead use the one provided by GT4Py.
    if device_type == core_defs.DeviceType.CUDA:
        if device_arch := gtx_compilation_common.get_device_arch():
            dace.Config.set("compiler.cuda.cuda_arch", value=device_arch)
    elif device_type == core_defs.DeviceType.ROCM:
        if device_arch := gtx_compilation_common.get_device_arch():
            dace.Config.set("compiler.cuda.hip_arch", value=device_arch)

    # Prevents the implicit change of Memlets to Maps. Instead they should be handled by
    #  `gt4py.next.program_processors.runners.dace.transfromations.gpu_utils.gt_gpu_transform_non_standard_memlet()`.
    dace.Config.set("compiler.cuda.allow_implicit_memlet_to_map", value=False)

    if cmake_build_type is not None:
        dace.Config.set("compiler.build_type", value=cmake_build_type.value)

    if cmake_build_type == gtx_config.CMakeBuildType.DEBUG:
        dbginfo = "-g"
        cuda_dbginfo = "--device-debug -Xcompiler -g"
    elif cmake_build_type == gtx_config.CMakeBuildType.REL_WITH_DEB_INFO:
        dbginfo = "-g"
        cuda_dbginfo = "--generate-line-info -Xcompiler -g"
    else:
        dbginfo = ""
        cuda_dbginfo = ""

    # The dace dafault settings use fast-math in both cpu and gpu compilation,
    # we don't use it here.
    if gt_cxxargs := os.environ.get("CXXFLAGS", None):
        dace.Config.set("compiler.cpu.args", value=gt_cxxargs)
    else:
        dace.Config.set(
            "compiler.cpu.args",
            value=f"-fPIC {dbginfo} -O3 -march=native -Wall -Wextra -Wno-unused-parameter -Wno-unused-label",
        )
    if gt_cudaargs := os.environ.get("CUDAFLAGS", None):
        dace.Config.set("compiler.cuda.args", value=gt_cudaargs)
    else:
        dace.Config.set(
            "compiler.cuda.args",
            value=f"{cuda_dbginfo} -O3 -Xcompiler -march=native -Xcompiler -Wno-unused-parameter",
        )
    if gt_hipargs := os.environ.get("HIPFLAGS", None):
        dace.Config.set("compiler.cuda.hip_args", value=gt_hipargs)
    else:
        dace.Config.set(
            "compiler.cuda.hip_args",
            value=f"-fPIC {dbginfo} -O3 -march=native -Wno-unused-parameter",
        )

    # By design, we do not allow converting Memlets to Maps during code generation.
    #  If needed, Memles are converted to Maps explicitly by gt4py in the `gt_auto_optimize`
    #  pipeline, so that the iteration order is configured correctly for the GPU device.
    #  This setting allows to throw an exception if any implicit Copy-Map slips thorugh.
    dace.Config.set("compiler.cuda.allow_implicit_memlet_to_map", value=False)

    # In some stencils, for example `apply_diffusion_to_w`, the cuda codegen messes
    #  up with the cuda streams, i.e. it allocates N streams but uses N+1. The first
    #  idea was to use just one stream. However, even in that case the generator
    #  generated wrong code. The current approach is to use a single stream, i.e.
    #  setting `max_concurrent_streams` to `-1`. With the experimental CUDA codegen
    #  (see below), all GPU work is then scheduled on the streams stored in
    #  `__state->gpu_context->streams`, which are all set to the same stream: the
    #  default stream or an external stream, see `add_external_gpu_stream_arg()`.
    #  The synchronization at the end of the SDFG call is controlled by gt4py, see
    #  `make_sdfg_call_sync()` and [DaCe issue#2120](https://github.com/spcl/dace/issues/2120).
    dace.Config.set("compiler.cuda.max_concurrent_streams", value=-1)

    # Use the experimental CUDA codegen: unlike the legacy one, it launches kernels
    #  and copies on the streams stored in `__state->gpu_context->streams`, even
    #  when `max_concurrent_streams` is `-1`. This allows to replace the default
    #  stream with an external stream, see `add_external_gpu_stream_arg()`.
    dace.Config.set("compiler.cuda.implementation", value="experimental")

    # The experimental CUDA codegen synchronizes the GPU streams at the end of
    #  the SDFG by default, which makes the SDFG call synchronous. We disable it
    #  because, when a synchronous call is requested, gt4py adds the stream
    #  synchronization itself, see `make_sdfg_call_sync()`.
    dace.Config.set("compiler.cuda.synchronize_on_exit", value=False)

    # This assumes that a process will only use one type of GPU.
    if device_type == core_defs.DeviceType.ROCM:
        dace.Config.set("compiler.cuda.backend", value="hip")
    elif device_type == core_defs.DeviceType.CUDA:
        dace.Config.set("compiler.cuda.backend", value="cuda")

    # Instrumentation of SDFG timers
    dace.Config.set("instrumentation", "report_each_invocation", value=False)

    # Do not print the progress of SDFG transformations, nor that of SDFG code generation,
    #  unless enabled through env variable.
    dace.Config.set(
        "progress", value=gtx_config.env_flag_to_bool("DACE_progress", default=gtx_config.DEBUG)
    )

    # Production-mode will only keep the compiled library and SDFG JSON-file.
    dace.Config.set(
        "compiler.build_folder_mode",
        value=("development" if gtx_config.KEEP_DACE_BUILD_FILES else "production"),
    )

    # Do not lift implicit copies to `CopyLibraryNode` instances during code generation.
    #  The lowering and the transformations of the conditional expressions (`if_`) that
    #  GT4Py performs produce direct array-to-array copy edges, inside the branch states
    #  of nested SDFGs, that memlet propagation marks as dynamic. The `CopyLibraryNode`
    #  that the pass inserts for such an edge is expanded into a tasklet, whose dynamic
    #  output write is then silently dropped by the CPU code generator (the write is
    #  supposed to be emitted inline in the tasklet body, but the corresponding code
    #  path calls `TargetCodeGenerator.ptr()` with an outdated signature, raising a
    #  `TypeError` that is swallowed). Keeping the copies implicit makes the code
    #  generator handle them through the array copy path instead, which is correct.
    dace.Config.set("compiler.cpu.explicit_copy", value=False)

    # We are not interested in storing the history of SDFG transformations.
    dace.Config.set("store_history", value=False)


@contextlib.contextmanager
def dace_context(**kwargs: Any) -> Generator[None, None, None]:
    """Create a DaCe configuration context and calls `set_dace_config()`.

    For more information see the description of `set_dace_config()`.
    """
    with dace.config.temporary_config():
        set_dace_config(**kwargs)
        yield


def serialize_sdfg_as_json(sdfg: dace.SDFG) -> dict[str, Any]:
    """
    Serialize an SDFG to JSON while removing ``guid`` keys.

    `guid` is a per-element identity token: it does not affect code generation, and
    `SDFG.from_json()` assigns fresh ids anyway. Keeping it would make the compile
    cache key depend on element creation order, so two structurally identical
    lowerings of the same program would not share a cached build.
    # FIXME(edopao): remove this workaround once the SDFG lowering is stable.

    Note that the recursive implementation to drop ``guid`` keys is 2-3x faster than
    the iterative one, on a large SDFG, and it is also simpler to read.

    Note that we set 'hash=True' to compute the SDFG hash and store it in the JSON
    object. We compute the hash in order to refresh `cfg_list` on the SDFG, which
    makes the JSON serialization stable.
    """
    json_obj = sdfg.to_json(hash=True)

    def _drop_guids(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _drop_guids(v) for k, v in obj.items() if k != "guid"}
        if isinstance(obj, list):
            return [_drop_guids(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_drop_guids(v) for v in obj)
        return obj

    return _drop_guids(json_obj)
