# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Test the bindings stage of the dace backend workflow."""

import dataclasses
import functools
import re
import unittest.mock as mock
from typing import Any

import dace
import numpy as np
import pytest

from gt4py import next as gtx
from gt4py._core import definitions as core_defs
from gt4py.next import config, neighbor_sum
from gt4py.next.embedded import nd_array_field
from gt4py.next.otf import runners, stages
from gt4py.next.otf import workflow as gtx_workflow
from gt4py.next.program_processors.runners.dace import (
    sdfg_utils as dace_sdfg_utils,
    transformations as gtx_transformations,
)
from gt4py.next.program_processors.runners.dace.transformations import (
    auto_optimize as gtx_auto_optimize,
)
from gt4py.next.program_processors.runners.dace.workflow import (
    backend as dace_wf_backend,
    common as dace_wf_common,
    decoration as dace_wf_decoration,
    factory as dace_wf_factory,
    translation as dace_wf_translation,
)

from next_tests.integration_tests import cases, cases_utils
from next_tests.integration_tests.cases_utils import (
    V2E,
    Edge,
    IDim,
    JDim,
    KDim,
    V2EDim,
    Vertex,
)


@pytest.fixture(
    params=[
        pytest.param(core_defs.DeviceType.CPU),
        pytest.param(core_defs.CUPY_DEVICE_TYPE, marks=pytest.mark.requires_gpu),
    ],
    ids=["CPU", "GPU"],
)
def device_type(request) -> gtx.DeviceType:
    return request.param


@pytest.mark.parametrize("auto_optimize", [False, True], ids=["NO_AUTO_OPT", "AUTO_OPT"])
def test_make_backend(auto_optimize, device_type, monkeypatch):
    on_gpu = device_type == core_defs.CUPY_DEVICE_TYPE

    @gtx.field_operator
    def testee_op(a: cases.IJField, b: cases.IJField) -> cases.IJField:
        return a + b

    @gtx.program
    def testee(a: cases.IJField, b: cases.IJField, out: cases.IJField):
        testee_op(a, b, out=out)

    mock_top_level_dataflow_hook1 = mock.create_autospec(gtx_transformations.GT4PyAutoOptHookStage)
    mock_top_level_dataflow_hook2 = mock.create_autospec(gtx_transformations.GT4PyAutoOptHookStage)

    if not auto_optimize:
        optimization_args = {}
    elif on_gpu:
        optimization_args = {
            "transient_memory_mode": gtx_transformations.TransientMemoryMode.POOL,
            "gpu_block_size": (32, 8, 1),
            "gpu_block_size_2d": (20, 20),
            "optimization_hooks": {
                gtx_transformations.GT4PyAutoOptHook.TopLevelDataFlowPost: mock_top_level_dataflow_hook1,
            },
        }
    else:
        optimization_args = {
            "transient_memory_mode": gtx_transformations.TransientMemoryMode.PERSISTENT,
            "blocking_dim": KDim,
            "blocking_size": 10,
            "optimization_hooks": {
                gtx_transformations.GT4PyAutoOptHook.TopLevelDataFlowPost: mock_top_level_dataflow_hook2,
            },
        }

    sdfg: dace.SDFG | None = None
    mock_auto_optimize = mock.MagicMock()
    gt_auto_optimize = gtx_transformations.gt_auto_optimize
    mock_gpu_transformation = mock.MagicMock()
    gt_gpu_transformation = gtx_transformations.gt_gpu_transformation

    def mocked_auto_optimize(*args, **kwargs) -> dace.SDFG:
        nonlocal sdfg
        sdfg = args[0]
        mock_auto_optimize.__call__(*args, **kwargs)
        return gt_auto_optimize(*args, **kwargs)

    def mocked_gpu_transformation(*args, **kwargs) -> dace.SDFG:
        mock_gpu_transformation.__call__(*args, **kwargs)
        return gt_gpu_transformation(*args, **kwargs)

    monkeypatch.setattr(gtx_transformations, "gt_auto_optimize", mocked_auto_optimize)
    monkeypatch.setattr(gtx_transformations, "gt_gpu_transformation", mocked_gpu_transformation)

    # the backend allocator gives unit stride to the first horizontal dimension, i.e. `IDim`
    custom_backend = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(
            gpu=on_gpu,
            auto_optimize=auto_optimize,
            use_backend_allocator_layout=True,
        ),
        translation=functools.partial(
            dace_wf_factory.make_dace_translator,
            auto_optimize_args=optimization_args,
            async_sdfg_call=True,
            use_metrics=True,
        ),
    )
    # The monkeypatched transformation functions exist only in this process, so
    # compilation must not be offloaded to a worker.
    with mock.patch.object(runners, "get_default_runner", return_value=runners.SerialRunner()):
        testee.with_backend(custom_backend).compile(offset_provider={})
        gtx.wait_for_compilation()

    # check call to `gt_gpu_transformation()`
    if on_gpu:
        mock_gpu_transformation.assert_called_once()
    else:
        mock_gpu_transformation.assert_not_called()

    # check call to `gt_auto_optimize()`
    if auto_optimize:
        if on_gpu:
            mock_auto_optimize.assert_called_once_with(
                sdfg,
                gpu=on_gpu,
                constant_symbols={
                    "__a_IDim_stride": 1,
                    "__b_IDim_stride": 1,
                    "__out_IDim_stride": 1,
                },
                transient_memory_mode=optimization_args["transient_memory_mode"],
                gpu_block_size=optimization_args["gpu_block_size"],
                gpu_block_size_2d=optimization_args["gpu_block_size_2d"],
                optimization_hooks=optimization_args["optimization_hooks"],
                unit_strides_kind=gtx.common.DimensionKind.HORIZONTAL,
            )
            mock_top_level_dataflow_hook1.assert_called_once_with(sdfg)
            mock_top_level_dataflow_hook2.assert_not_called()
        else:
            mock_auto_optimize.assert_called_once_with(
                sdfg,
                gpu=on_gpu,
                constant_symbols={
                    "__a_IDim_stride": 1,
                    "__b_IDim_stride": 1,
                    "__out_IDim_stride": 1,
                },
                transient_memory_mode=optimization_args["transient_memory_mode"],
                blocking_dim=optimization_args["blocking_dim"],
                blocking_size=optimization_args["blocking_size"],
                optimization_hooks=optimization_args["optimization_hooks"],
                unit_strides_kind=gtx.common.DimensionKind.HORIZONTAL,
            )
            mock_top_level_dataflow_hook1.assert_not_called()
            mock_top_level_dataflow_hook2.assert_called_once_with(sdfg)
    else:
        mock_auto_optimize.assert_not_called()
        mock_top_level_dataflow_hook1.assert_not_called()
        mock_top_level_dataflow_hook2.assert_not_called()


def _make_external_workspace(
    device_type: core_defs.DeviceType, *, nbytes: int = 2**20
) -> dace_wf_common.ExternalWorkspace:
    """Return a sufficiently large array-like workspace for ``device_type``."""
    if device_type == core_defs.CUPY_DEVICE_TYPE:
        import cupy

        return cupy.empty(nbytes, dtype=cupy.uint8)
    return np.empty(nbytes, dtype=np.uint8)


class _RecordingWorkspace:
    """Minimal picklable array-like workspace for backend-wiring tests.

    Only the identity of the workspace matters here (it is stored on the
    backend instance); the array interface is never consumed by these tests.
    """

    nbytes: int = 1024
    __array_interface__: dict[str, Any] = {"shape": (1024,), "typestr": "|u1", "version": 3}


def test_make_backend_accepts_external_workspace_with_external_mode():
    workspace = _RecordingWorkspace()

    backend = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(external_workspace={core_defs.DeviceType.CPU: workspace}),
        translation=functools.partial(
            dace_wf_factory.make_dace_translator,
            auto_optimize_args={
                "transient_memory_mode": gtx_transformations.TransientMemoryMode.EXTERNAL,
            },
        ),
    )

    assert backend.external_workspace[core_defs.DeviceType.CPU] is workspace


def test_make_backend_infers_external_mode_when_workspace_is_provided():
    workspace = _RecordingWorkspace()

    backend = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(external_workspace={core_defs.DeviceType.CPU: workspace})
    )

    assert (
        backend.executor.translation.step.auto_optimize_args["transient_memory_mode"]
        == gtx_transformations.TransientMemoryMode.EXTERNAL
    )
    assert backend.external_workspace[core_defs.DeviceType.CPU] is workspace


def test_make_backend_warns_external_workspace_without_external_mode():
    workspace = _RecordingWorkspace()

    with pytest.warns(UserWarning, match="External memory workspace provided"):
        backend = dace_wf_backend.make_dace_toolchain(
            dace_wf_factory.DaCeConfig(external_workspace={core_defs.DeviceType.CPU: workspace}),
            translation=functools.partial(
                dace_wf_factory.make_dace_translator,
                auto_optimize_args={
                    "transient_memory_mode": gtx_transformations.TransientMemoryMode.POOL,
                },
            ),
        )

    # Explicit mode stays as requested by the caller; backend only warns.
    assert (
        backend.executor.translation.step.auto_optimize_args["transient_memory_mode"]
        == gtx_transformations.TransientMemoryMode.POOL
    )
    assert backend.external_workspace[core_defs.DeviceType.CPU] is workspace


def test_make_toolchain_derives_workspace_and_memory_mode_from_one_config():
    """The toolchain and its translation step read the workspace from one config."""
    workspace = _RecordingWorkspace()
    cfg = dace_wf_factory.DaCeConfig(external_workspace={core_defs.DeviceType.CPU: workspace})

    backend = dace_wf_backend.make_dace_toolchain(
        cfg, translation=functools.partial(dace_wf_factory.make_dace_translator, use_metrics=False)
    )

    translator = backend.executor.translation.step
    assert translator.use_metrics is False
    assert (
        translator.auto_optimize_args["transient_memory_mode"]
        == gtx_transformations.TransientMemoryMode.EXTERNAL
    )
    assert backend.external_workspace is cfg.external_workspace
    assert backend.executor.compilation.bind_func_name == cfg.bind_func_name


@pytest.mark.parametrize(
    "gpu, expected_mode",
    [
        (False, gtx_transformations.TransientMemoryMode.PERSISTENT),
        (True, gtx_transformations.TransientMemoryMode.POOL),
    ],
    ids=["CPU", "GPU"],
)
def test_translator_default_transient_memory_mode(gpu, expected_mode):
    # Building the translator does not need a GPU, so the GPU case also runs without CuPy.
    translator = dace_wf_factory.make_dace_translator(dace_wf_factory.DaCeConfig(gpu=gpu))

    assert translator.auto_optimize_args["transient_memory_mode"] == expected_mode


@pytest.mark.parametrize("gpu", [False, True], ids=["CPU", "GPU"])
@pytest.mark.parametrize(
    "transient_memory_mode",
    [
        mode
        for mode in gtx_transformations.TransientMemoryMode
        if mode is not gtx_transformations.TransientMemoryMode.EXTERNAL
    ],
)
def test_translator_keeps_explicit_transient_memory_mode(gpu, transient_memory_mode):
    translator = dace_wf_factory.make_dace_translator(
        dace_wf_factory.DaCeConfig(gpu=gpu),
        auto_optimize_args={"transient_memory_mode": transient_memory_mode},
    )

    assert translator.auto_optimize_args["transient_memory_mode"] == transient_memory_mode


def test_make_toolchain_rejects_derived_optimization_args():
    """`unit_strides_kind` is derived from the layout when the allocator layout is assumed."""
    with pytest.raises(ValueError, match="cannot be overridden"):
        dace_wf_backend.make_dace_toolchain(
            dace_wf_factory.DaCeConfig(use_backend_allocator_layout=True),
            translation=functools.partial(
                dace_wf_factory.make_dace_translator,
                auto_optimize_args={"unit_strides_kind": None},
            ),
        )


def test_make_toolchain_accepts_unit_strides_kind_without_layout_assumption():
    toolchain = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(use_backend_allocator_layout=False),
        translation=functools.partial(
            dace_wf_factory.make_dace_translator,
            auto_optimize_args={"unit_strides_kind": gtx.common.DimensionKind.HORIZONTAL},
        ),
    )

    assert (
        toolchain.executor.translation.step.auto_optimize_args["unit_strides_kind"]
        is gtx.common.DimensionKind.HORIZONTAL
    )


def test_make_toolchain_uncached_translation():
    backend = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(cached_translation=False)
    )

    assert isinstance(backend.executor.translation, dace_wf_translation.DaCeTranslator)


def test_make_dace_backend_is_deprecated():
    workspace = {core_defs.DeviceType.CPU: _RecordingWorkspace()}
    with pytest.warns(DeprecationWarning, match="make_dace_toolchain"):
        deprecated = dace_wf_backend.make_dace_backend(
            gpu=False,
            async_sdfg_call=False,
            optimization_args={"blocking_size": 10},
            external_workspace=workspace,
            use_metrics=False,
            use_zero_origin=True,
            use_max_domain_range_on_unstructured_shift=True,
        )
    toolchain = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(external_workspace=workspace),
        translation=functools.partial(
            dace_wf_factory.make_dace_translator,
            auto_optimize_args={"blocking_size": 10},
            async_sdfg_call=False,
            use_metrics=False,
            disable_field_origin_on_program_arguments=True,
            use_max_domain_range_on_unstructured_shift=True,
        ),
    )

    # The cached steps own distinct `FileCache` objects and the bindings are
    # distinct `functools.partial` objects, so compare what they wrap.
    assert deprecated.name == toolchain.name
    assert deprecated.allocator == toolchain.allocator
    assert deprecated.external_workspace is toolchain.external_workspace
    assert deprecated.executor.translation.step == toolchain.executor.translation.step
    assert deprecated.executor.translation.cache.path == toolchain.executor.translation.cache.path
    assert deprecated.executor.bindings.func is toolchain.executor.bindings.func
    assert deprecated.executor.bindings.keywords == toolchain.executor.bindings.keywords
    assert deprecated.executor.compilation == toolchain.executor.compilation


def test_translator_rejects_derived_optimization_args_on_every_route():
    with pytest.raises(ValueError, match="cannot be overridden"):
        dace_wf_translation.DaCeTranslator(
            device_type=core_defs.DeviceType.CPU,
            auto_optimize=False,
            auto_optimize_args={"gpu": True},
            async_sdfg_call=False,
            use_metrics=False,
        )
    translator = dace_wf_backend.run_dace_cpu.executor.translation.step
    with pytest.raises(ValueError, match="cannot be overridden"):
        dataclasses.replace(translator, auto_optimize_args={"constant_symbols": {}})


def test_step_builders_reach_all_step_settings():
    toolchain = dace_wf_backend.make_dace_toolchain(
        translation=functools.partial(
            dace_wf_factory.make_dace_translator, disable_field_origin_on_program_arguments=True
        ),
        compilation=functools.partial(
            dace_wf_factory.make_dace_compiler, add_gpu_trace_markers=True
        ),
    )

    assert toolchain.executor.translation.step.disable_field_origin_on_program_arguments is True
    assert toolchain.executor.compilation.add_gpu_trace_markers is True


def test_unused_optimization_args_warning_points_at_the_caller():
    with pytest.warns(UserWarning, match="auto-optimize is disabled") as record:
        dace_wf_backend.make_dace_toolchain(
            dace_wf_factory.DaCeConfig(auto_optimize=False),
            translation=functools.partial(
                dace_wf_factory.make_dace_translator, auto_optimize_args={"blocking_size": 10}
            ),
        )

    assert record[0].filename == __file__


def test_compile_workflow_without_config_caches_translation():
    workflow = dace_wf_factory.make_dace_compile_workflow()

    assert isinstance(workflow.translation, gtx_workflow.CachedStep)
    assert isinstance(workflow.translation.step, dace_wf_translation.DaCeTranslator)


def _make_mocked_decorated_program(
    sdfg_symbols: dict[str, dace.dtypes.typeclass],
) -> tuple[dace_wf_decoration.DaCeDecoratedProgram, mock.MagicMock]:
    """Return a decorated program wrapping a mocked compiled program, and the mock."""
    sdfg = dace.SDFG("mocked_program")
    for name, dtype in sdfg_symbols.items():
        sdfg.add_symbol(name, dtype)

    compiled_program = mock.MagicMock()
    compiled_program.sdfg_program.sdfg = sdfg
    compiled_program.csdfg_argv = None
    compiled_program.csdfg_init_argv = None

    def construct_arguments(**kwargs: Any) -> None:
        compiled_program.csdfg_argv = []
        compiled_program.csdfg_init_argv = []

    compiled_program.construct_arguments.side_effect = construct_arguments
    # Simulate the first call, where the argument vector is not yet constructed.
    compiled_program.update_sdfg_ctype_arglist.side_effect = TypeError

    return dace_wf_decoration.DaCeDecoratedProgram(compiled_program), compiled_program


@dataclasses.dataclass(frozen=True)
class _GPUStream:
    """Minimal stand-in for a stream object such as `cupy.cuda.Stream`."""

    ptr: Any


@pytest.mark.parametrize(
    "stream, expected_ptr",
    [
        (None, dace_wf_common.DEFAULT_GPU_STREAM),
        (0x1234, 0x1234),
        (_GPUStream(0x1234), 0x1234),
    ],
    ids=["default", "int", "stream_object"],
)
def test_get_gpu_stream_ptr(stream, expected_ptr):
    assert dace_wf_common.get_gpu_stream_ptr(stream) == expected_ptr


@pytest.mark.parametrize(
    "stream",
    ["0x1234", True, 1.0, _GPUStream(None), object()],
    ids=["str", "bool", "float", "stream_object_without_int_ptr", "object"],
)
def test_get_gpu_stream_ptr_rejects_invalid_stream(stream):
    with pytest.raises(TypeError, match="Invalid GPU stream"):
        dace_wf_common.get_gpu_stream_ptr(stream)


def test_make_backend_rejects_invalid_external_gpu_stream():
    with pytest.raises(TypeError, match="Invalid GPU stream"):
        dace_wf_backend.make_dace_backend(gpu=True, auto_optimize=False, external_gpu_stream="0")


@pytest.mark.parametrize(
    "external_gpu_stream, expected_arg",
    [
        (None, dace_wf_common.DEFAULT_GPU_STREAM),
        (0x1234, 0x1234),
        (_GPUStream(0x1234), 0x1234),
    ],
    ids=["default", "int", "stream_object"],
)
def test_decorated_program_passes_external_gpu_stream_arg(external_gpu_stream, expected_arg):
    program, compiled_program = _make_mocked_decorated_program(
        {
            dace_wf_common.SDFG_ARG_EXTERNAL_GPU_STREAM: dace_wf_common.SDFG_ARG_EXTERNAL_GPU_STREAM_DTYPE
        }
    )
    program.set_external_gpu_stream(external_gpu_stream)

    with mock.patch.object(dace_wf_decoration.sdfg_callable, "get_sdfg_args", return_value={}):
        program(offset_provider={})

    compiled_program.construct_arguments.assert_called_once()
    call_kwargs = compiled_program.construct_arguments.call_args.kwargs
    assert call_kwargs[dace_wf_common.SDFG_ARG_EXTERNAL_GPU_STREAM] == expected_arg
    compiled_program.fast_call.assert_called_once()

    # The stream is applied on SDFG initialization, it cannot be changed later.
    with pytest.raises(RuntimeError, match="before the first call"):
        program.set_external_gpu_stream(0x5678)


def test_decorated_program_skips_external_gpu_stream_arg_on_cpu():
    # A CPU SDFG does not have the external GPU stream argument.
    program, compiled_program = _make_mocked_decorated_program({})
    program.set_external_gpu_stream(0x1234)

    with mock.patch.object(dace_wf_decoration.sdfg_callable, "get_sdfg_args", return_value={}):
        program(offset_provider={})

    call_kwargs = compiled_program.construct_arguments.call_args.kwargs
    assert dace_wf_common.SDFG_ARG_EXTERNAL_GPU_STREAM not in call_kwargs


def _parse_generated_code_from_sdfg(sdfg: dace.SDFG, gpu_api_prefix: str) -> str:
    # Helper function to ignore the GPU device initialization code in the generated
    # cuda code, which is not relevant to the test.
    malloc_re = re.compile(
        rf"DACE_GPU_CHECK\(\s*{gpu_api_prefix}Malloc\(\s*\(void \*\*\)\s*&dev_X\s*,\s*1\s*\)\s*\)\s*;"
    )
    free_re = re.compile(rf"DACE_GPU_CHECK\(\s*{gpu_api_prefix}Free\(\s*dev_X\s*\)\s*\)\s*;")

    generated_code = ""
    device_code_language = (
        "cu" if core_defs.CUPY_DEVICE_TYPE == core_defs.DeviceType.CUDA else "cpp"
    )
    for code in sdfg.generate_code():
        if code.name.endswith("_main"):
            pass
        elif code.language == device_code_language:
            clean_code_iter = iter(code.clean_code.splitlines())
            for line in clean_code_iter:
                if malloc_re.match(line.strip()):
                    line = next(clean_code_iter)  # not relevant to this test
                    assert free_re.match(line.strip())
                else:
                    generated_code += line + "\n"
        else:
            generated_code += code.clean_code + "\n"

    return generated_code


@pytest.mark.parametrize("transient_memory_mode", list(gtx_transformations.TransientMemoryMode))
def test_transient_memory_mode(device_type, transient_memory_mode, monkeypatch):
    """Each ``TransientMemoryMode`` reaches codegen with the expected memory API.

    The test inspects the *generated* host/device code (via
    ``sdfg.generate_code()``) for allocation/free markers such as
    ``cudaMalloc``/``cudaFree`` (sync), ``cudaMallocAsync``/``cudaFreeAsync``
    (pool), or ``set_external_memory``/``__dace_get_external_memory_size_``
    (external). These assertions are on DaCe's codegen output and may need to
    be updated if a DaCe upgrade changes the emitted strings.
    """
    on_gpu = device_type == core_defs.CUPY_DEVICE_TYPE
    gpu_api_prefix = "hip" if core_defs.CUPY_DEVICE_TYPE == core_defs.DeviceType.ROCM else "cuda"
    gpu_malloc_marker = f"{gpu_api_prefix}Malloc("
    gpu_malloc_async_marker = f"{gpu_api_prefix}MallocAsync("
    gpu_free_marker = f"{gpu_api_prefix}Free("
    gpu_free_async_marker = f"{gpu_api_prefix}FreeAsync("
    # External mode requires a workspace buffer upfront; other modes do not use one.
    external_workspace = (
        {device_type: _make_external_workspace(device_type)}
        if transient_memory_mode == gtx_transformations.TransientMemoryMode.EXTERNAL
        else None
    )

    custom_backend = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(gpu=on_gpu, external_workspace=external_workspace),
        translation=functools.partial(
            dace_wf_factory.make_dace_translator,
            auto_optimize_args={
                "transient_memory_mode": transient_memory_mode,
            },
            async_sdfg_call=False,
        ),
    )

    @gtx.field_operator
    def testee_op(a: cases.IField, b: cases.IField) -> cases.IField:
        tmp = a + b
        return tmp + 1

    @gtx.program
    def testee(a: cases.IField, b: cases.IField, out: cases.IField):
        testee_op(a, b, out=out)

    test_case = cases.Case.from_cartesian_grid_descriptor(
        cases_utils.simple_cartesian_grid(),
        backend=custom_backend,
        allocator=custom_backend,
    )
    a = cases.allocate(test_case, testee, "a", strategy=cases.UniqueInitializer())()
    b = cases.allocate(test_case, testee, "b", strategy=cases.UniqueInitializer())()
    out = cases.allocate(test_case, testee, "out")()

    captured_sdfg: dace.SDFG | None = None
    translation_step = custom_backend.executor.translation.step

    def mocked_translator(inp: stages.CompilableProgramDef) -> dace.SDFG:
        nonlocal captured_sdfg
        result = translation_step(inp)
        captured_sdfg = dace.SDFG.from_json(result.source_code)
        return result

    custom_backend = dataclasses.replace(
        custom_backend,
        executor=dataclasses.replace(
            custom_backend.executor,
            translation=mocked_translator,
        ),
    )

    def no_op_top_level_map_processing(*, sdfg: dace.SDFG, **kwargs) -> dace.SDFG:
        return sdfg

    monkeypatch.setattr(
        gtx_auto_optimize,
        "_gt_auto_process_top_level_maps",
        no_op_top_level_map_processing,  # we need to keep the intermediate transient array
    )

    # The workspace buffer (if any) lives in the main process, so compilation
    # is forced in-process so the patched translator is observed.
    with mock.patch.object(config, "BUILD_JOBS_MODE", config.BuildJobsMode.SERIAL):
        prog = testee.with_backend(custom_backend).compile(offset_provider={})

    prog(a, b, out=out)
    assert len(prog._compiled_programs.compiled_programs) == 1
    _, decorated_program = next(iter(prog._compiled_programs.compiled_programs.items()))
    assert isinstance(decorated_program, dace_wf_decoration.DaCeDecoratedProgram)

    assert captured_sdfg is not None
    transient_arrays = [
        (aname, adesc)
        for aname, adesc in captured_sdfg.arrays.items()
        if isinstance(adesc, dace.data.Array) and adesc.transient
    ]
    assert len(transient_arrays) == 2

    generated_code = _parse_generated_code_from_sdfg(captured_sdfg, gpu_api_prefix)

    match transient_memory_mode:
        case gtx_transformations.TransientMemoryMode.EXTERNAL:
            assert all(
                tdesc.lifetime == dace.AllocationLifetime.External for _, tdesc in transient_arrays
            )
            # load_artifact injected the backend-level workspace onto the program wrapper.
            assert (
                decorated_program._fun.external_workspace[device_type]
                is external_workspace[device_type]
            )
            # External mode wires explicit workspace API calls in generated host code.
            assert "set_external_memory" in generated_code
            assert "__dace_get_external_memory_size_" in generated_code
            if on_gpu:
                # Workspace must come from the external mapping, not from runtime GPU alloc/free.
                assert not any(
                    marker in generated_code
                    for marker in (gpu_malloc_marker, gpu_malloc_async_marker)
                )
                assert not any(
                    marker in generated_code for marker in (gpu_free_marker, gpu_free_async_marker)
                )
            else:
                # CPU external mode should route transient workspace setup via
                # external-memory API calls rather than host malloc/free calls.
                assert any(marker in generated_code for marker in ("new ", "malloc"))
                assert any(marker in generated_code for marker in ("delete ", "free"))

        case gtx_transformations.TransientMemoryMode.POOL:
            assert all(
                tdesc.pool == on_gpu and tdesc.lifetime == dace.AllocationLifetime.Scope
                for _, tdesc in transient_arrays
            )
            assert "set_external_memory" not in generated_code
            assert "__dace_get_external_memory_size_" not in generated_code
            if on_gpu:
                # Pool mode on GPU should rely on pooled/async allocation APIs.
                assert all(
                    marker in generated_code
                    for marker in (gpu_malloc_async_marker, gpu_free_async_marker)
                )
                assert not any(
                    marker in generated_code for marker in (gpu_malloc_marker, gpu_free_marker)
                )
            else:
                # On CPU, pool mode behaves as regular scoped lifetime.
                assert any(marker in generated_code for marker in ("new ", "malloc"))
                assert any(marker in generated_code for marker in ("delete ", "free"))

        case (
            gtx_transformations.TransientMemoryMode.PERSISTENT,
            gtx_transformations.TransientMemoryMode.SCOPED,
        ):
            expected_lifetime = (
                dace.AllocationLifetime.Persistent
                if transient_memory_mode == gtx_transformations.TransientMemoryMode.PERSISTENT
                else dace.AllocationLifetime.SDFG
            )
            assert all(tdesc.lifetime == expected_lifetime for _, tdesc in transient_arrays)
            # `PERSISTENT` and `SCOPED` mode use the same memory APIs, but in different contexts.
            assert "set_external_memory" not in generated_code
            assert "__dace_get_external_memory_size_" not in generated_code
            if on_gpu:
                # Persistent and scoped mode on GPU should rely on sync allocation APIs.
                assert all(
                    marker in generated_code for marker in (gpu_malloc_marker, gpu_free_marker)
                )
                assert not any(
                    marker in generated_code
                    for marker in (gpu_malloc_async_marker, gpu_free_async_marker)
                )
            else:
                assert any(marker in generated_code for marker in ("new ", "malloc"))
                assert any(marker in generated_code for marker in ("delete ", "free"))

    assert np.allclose(out.asnumpy(), a.asnumpy() + b.asnumpy() + 1)


def _make_unit_stride_copy(auto_optimize: bool, use_backend_allocator_layout: bool = True):
    backend = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(
            auto_optimize=auto_optimize,
            use_backend_allocator_layout=use_backend_allocator_layout,
        ),
        name_postfix=f"_backend_allocator_layout_{use_backend_allocator_layout}_{auto_optimize}",
    )

    @gtx.field_operator(backend=backend)
    def copy(inp: cases.IJField) -> cases.IJField:
        return inp

    return copy


def _make_unit_stride_copy_args(order: str) -> tuple[gtx.Field, gtx.Field]:
    """Input and output fields with unit stride on 'IDim' ('F') or 'JDim' ('C')."""
    shape = (6, 7)
    domain = gtx.common.domain({IDim: shape[0], JDim: shape[1]})
    # `from_array()` wraps the array, while `gtx.as_field()` would change the layout
    inp, out = (
        nd_array_field.NdArrayField.from_array(np.array(array, order=order), domain=domain)
        for array in (
            np.arange(np.prod(shape), dtype=np.int32).reshape(shape),
            np.zeros(shape, dtype=np.int32),
        )
    )
    return inp, out


@pytest.mark.parametrize("auto_optimize", [False, True], ids=["NO_AUTO_OPT", "AUTO_OPT"])
def test_backend_allocator_layout_cartesian(auto_optimize):
    """On a cartesian grid, the backend allocator gives unit stride to the first
    horizontal dimension only."""
    copy = _make_unit_stride_copy(auto_optimize)

    for _ in range(2):  # the second call is a fast call
        inp, out = _make_unit_stride_copy_args("F")
        copy(inp, out=out, offset_provider={})
        assert np.array_equal(inp.ndarray, out.ndarray)


@pytest.mark.parametrize("auto_optimize", [False, True], ids=["NO_AUTO_OPT", "AUTO_OPT"])
def test_backend_allocator_layout_opt_out(auto_optimize):
    """Without the layout assumption, arguments in any layout are accepted."""
    copy = _make_unit_stride_copy(auto_optimize, use_backend_allocator_layout=False)

    for order in ("C", "F"):  # the second call is a fast call, with a different layout
        inp, out = _make_unit_stride_copy_args(order)
        copy(inp, out=out, offset_provider={})
        assert np.array_equal(inp.ndarray, out.ndarray)


@pytest.mark.parametrize("fast_call", [False, True], ids=["FIRST_CALL", "FAST_CALL"])
@pytest.mark.parametrize("auto_optimize", [False, True], ids=["NO_AUTO_OPT", "AUTO_OPT"])
def test_backend_allocator_layout_cartesian_mismatch(auto_optimize, fast_call):
    """
    Arguments whose layout does not match the assumption are rejected with the
    same error, on the first call (checked in Python before the SDFG call) and on
    the later ones (checked in the fast-call bindings).
    """
    copy = _make_unit_stride_copy(auto_optimize)

    if fast_call:
        inp, out = _make_unit_stride_copy_args("F")
        copy(inp, out=out, offset_provider={})

    inp, out = _make_unit_stride_copy_args("C")
    with pytest.raises(RuntimeError) as excinfo:
        copy(inp, out=out, offset_provider={})
    assert str(excinfo.value) == dace_sdfg_utils.stride_mismatch_message("inp", 0, 1, 7)
    assert "use_backend_allocator_layout=False" in str(excinfo.value)
    assert np.all(out.ndarray == 0)  # the program did not run


@pytest.mark.parametrize("fast_call", [False, True], ids=["FIRST_CALL", "FAST_CALL"])
def test_backend_allocator_layout_tuple_arg_mismatch(fast_call):
    """The error names the element of a tuple argument whose layout does not match."""
    backend = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(use_backend_allocator_layout=True),
        name_postfix="_backend_allocator_layout_tuple_arg",
    )

    @gtx.field_operator(backend=backend)
    def add(inp: tuple[cases.IJField, cases.IJField]) -> cases.IJField:
        return inp[0] + inp[1]

    if fast_call:
        (a, out), (b, _) = _make_unit_stride_copy_args("F"), _make_unit_stride_copy_args("F")
        add((a, b), out=out, offset_provider={})

    (a, out), (b, _) = _make_unit_stride_copy_args("F"), _make_unit_stride_copy_args("C")
    with pytest.raises(RuntimeError) as excinfo:
        add((a, b), out=out, offset_provider={})
    assert str(excinfo.value) == dace_sdfg_utils.stride_mismatch_message("inp_1", 0, 1, 7)
    assert np.all(out.ndarray == 0)  # the program did not run


def _make_v2e_connectivity(allocator: Any) -> gtx.common.Connectivity:
    """'V2E' table of a mesh with three vertices and three edges.

    With `allocator=np` the table is row-major, so its unit stride is on the local
    dimension, while the backend allocator gives it to the horizontal one.
    """
    table = np.array([[0, 1], [1, 2], [2, 0]], dtype=gtx.IndexType)
    return gtx.as_connectivity([Vertex, V2EDim], codomain=Edge, data=table, allocator=allocator)


def test_backend_allocator_layout_connectivity_mismatch():
    """Connectivity tables are part of the layout assumption, too."""
    backend = dace_wf_backend.make_dace_toolchain(
        dace_wf_factory.DaCeConfig(use_backend_allocator_layout=True),
        name_postfix="_backend_allocator_layout_connectivity",
    )

    @gtx.field_operator(backend=backend)
    def v2e_sum(edge_field: gtx.Field[[Edge], gtx.float64]) -> gtx.Field[[Vertex], gtx.float64]:
        return neighbor_sum(edge_field(V2E), axis=V2EDim)

    edge_field = gtx.as_field([Edge], np.arange(3.0))

    out = gtx.zeros({Vertex: 3})
    v2e_sum(edge_field, out=out, offset_provider={"V2E": _make_v2e_connectivity(backend)})
    assert np.array_equal(out.asnumpy(), [1.0, 3.0, 2.0])

    # A different connectivity compiles a new program variant, so this is a first call:
    # the fast-call check of the tables is covered in `test_dace_bindings.py`.
    out = gtx.zeros({Vertex: 3})
    with pytest.raises(RuntimeError) as excinfo:
        v2e_sum(edge_field, out=out, offset_provider={"V2E": _make_v2e_connectivity(np)})
    assert str(excinfo.value) == dace_sdfg_utils.stride_mismatch_message(
        "connectivity V2E", 0, 1, 2
    )
    assert np.all(out.asnumpy() == 0)  # the program did not run
