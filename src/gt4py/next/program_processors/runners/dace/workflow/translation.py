# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import collections
import dataclasses
from typing import Any, Final, Literal

import dace

from gt4py._core import definitions as core_defs
from gt4py.next import common, custom_layout_allocators as next_allocators
from gt4py.next.instrumentation import metrics
from gt4py.next.iterator import ir as itir, transforms as itir_transforms
from gt4py.next.iterator.transforms import scan_fusion as gtx_scan_fusion
from gt4py.next.otf import artifacts, stages, workflow
from gt4py.next.otf.binding import interface
from gt4py.next.program_processors.runners.dace import (
    lowering as gtx_dace_lowering,
    sdfg_args as gtx_dace_args,
    transformations as gtx_transformations,
)
from gt4py.next.program_processors.runners.dace.workflow import common as gtx_wfdcommon
from gt4py.next.type_system import type_specifications as ts


def _field_params(ir: itir.Program) -> list[tuple[str, ts.FieldType]]:
    """Collect all fields in the program arguments, including the elements of tuples."""
    field_params: list[tuple[str, ts.FieldType]] = []
    for p in ir.params:
        psymbols = (
            gtx_dace_lowering.flatten_tuple_fields(p.id, p.type)
            if isinstance(p.type, ts.TupleType)
            else [p]
        )
        field_params.extend(
            (str(sym.id), sym.type) for sym in psymbols if isinstance(sym.type, ts.FieldType)
        )
    return field_params


def find_constant_symbols(
    ir: itir.Program,
    sdfg: dace.SDFG,
    offset_provider_type: common.OffsetProviderType,
    disable_field_origin_on_program_arguments: bool,
    layout_mapper: next_allocators.FieldLayoutMapper | None,
) -> dict[str, int]:
    """
    Helper function to find symbols to replace with constant values.

    If `layout_mapper` is given, the fields and connectivity tables passed as
    program arguments are assumed to have that memory layout: the stride of
    their innermost dimension is set to 1.
    """
    constant_symbols: dict[str, int] = {}
    field_params = _field_params(ir)

    if layout_mapper is not None:
        # Search the stride symbols of the dimensions with unit stride
        for name, field_type in field_params:
            if (
                unit_stride_dim := next_allocators.unit_stride_dimension(
                    layout_mapper, field_type.dims
                )
            ) is not None:
                sdfg_stride_symbol = gtx_dace_args.field_stride_symbol(name, unit_stride_dim)
                constant_symbols[sdfg_stride_symbol.name] = 1
        # Same for connectivity tables, whose dimensions are `(source_dim, neighbor_dim)`
        for offset, conn_type in offset_provider_type.items():
            if (
                isinstance(conn_type, common.NeighborConnectivityType)
                and (conn_id := gtx_dace_args.connectivity_identifier(offset)) in sdfg.arrays
            ):
                assert not sdfg.arrays[conn_id].transient
                unit_stride_dim = next_allocators.unit_stride_dimension(
                    layout_mapper, conn_type.domain
                )
                assert unit_stride_dim is not None
                sdfg_stride_symbol = gtx_dace_args.field_stride_symbol(
                    conn_id, unit_stride_dim, offset_provider_type
                )
                constant_symbols[sdfg_stride_symbol.name] = 1

    if disable_field_origin_on_program_arguments:
        # set all range start symbols of the program arguments to constant value 0
        for name, field_type in field_params:
            constant_symbols |= {
                gtx_dace_args.range_start_symbol(name, dim).name: 0 for dim in field_type.dims
            }

    return constant_symbols


def unit_stride_kind(
    ir: itir.Program,
    layout_mapper: next_allocators.FieldLayoutMapper | None,
) -> common.DimensionKind | None:
    """
    Find the dimension kind with unit stride in the fields passed to the program.

    The DaCe optimizer orders the maps and sets the strides of the transients by
    dimension kind, see `gt_auto_optimize()`, because at that stage the map
    parameters can only be associated with a dimension kind. Within a kind, it
    assumes that the first dimension is innermost, as in the layout of
    `custom_layout_allocators.horizontal_first_layout_mapper()`.

    Each field argument votes for the kind of its unit-stride dimension (the
    dimension that `find_constant_symbols()` gives a constant stride of 1), and
    the most common kind wins.

    Only fields with dimensions of at least two different kinds vote, e.g.
    `(Cell, K)`. A field whose dimensions all have the same kind, e.g. a `(K,)`
    coefficient field, says nothing about the layout: its unit-stride dimension
    has that kind whatever the layout is. Counting such fields could let them
    outvote the fields that do show the layout. If no field has dimensions of
    different kinds, all fields vote.

    Returns:
        The most common kind of the unit-stride dimension of the field arguments,
        or `None` if the layout is unknown or the program has no field arguments.
    """
    if layout_mapper is None:
        return None
    unit_stride_dims = [
        (unit_stride_dim, field_type)
        for _, field_type in _field_params(ir)
        if (
            unit_stride_dim := next_allocators.unit_stride_dimension(layout_mapper, field_type.dims)
        )
        is not None
    ]
    informative = [
        (dim, field_type)
        for dim, field_type in unit_stride_dims
        if len({d.kind for d in field_type.dims}) > 1
    ]
    kinds = collections.Counter(dim.kind for dim, _ in (informative or unit_stride_dims))
    return kinds.most_common(1)[0][0] if kinds else None


def _has_gpu_schedule(sdfg: dace.SDFG) -> bool:
    """Check if any node (e.g. maps) of the given SDFG is scheduled on GPU."""
    return any(
        getattr(node, "schedule", dace.dtypes.ScheduleType.Default) in dace.dtypes.GPU_SCHEDULES
        for node, _ in sdfg.all_nodes_recursive()
    )


def _make_if_region_for_metrics_collection(
    name: str,
    metrics_level: str,
    sdfg: dace.SDFG,
) -> tuple[dace.state.ConditionalBlock, dace.state.SDFGState]:
    """
    Helper function to create a conditional block in the given SDFG, with only one
    branch to be executed if 'metric_level >= metrics.PERFORMANCE' is true.
    """
    if_region = dace.sdfg.state.ConditionalBlock(name)
    sdfg.add_node(if_region, ensure_unique_name=True)
    then_body = dace.sdfg.state.ControlFlowRegion(f"{if_region.label}_collect_metrics", sdfg=sdfg)
    then_state = then_body.add_state(f"{if_region.label}_collect_metrics")
    if_region.add_branch(
        dace.sdfg.state.CodeBlock(f"{metrics_level} >= {metrics.PERFORMANCE}"), then_body
    )
    return if_region, then_state


def _get_gpu_backend() -> str:
    """Return the GPU backend, either 'cuda' or 'hip', configured in DaCe."""
    dace_gpu_backend = dace.Config.get("compiler.cuda.backend")
    assert dace_gpu_backend in ["cuda", "hip"], f"GPU backend '{dace_gpu_backend}' is unknown."
    return dace_gpu_backend


def _for_each_sdfg_gpu_stream(statement: str) -> str:
    """Return C++ code that applies `statement` to every GPU stream of the SDFG.

    Args:
        statement: C++ statement, which refers to the current GPU stream as `__stream`.

    Returns:
        A C++ loop over the streams in `__state->gpu_context->streams`.
    """
    return f"""\
for (int __i = 0; __i < __state->gpu_context->num_streams; ++__i) {{
    gpuStream_t& __stream = __state->gpu_context->streams[__i];
    {statement}
}}"""


def add_instrumentation(sdfg: dace.SDFG, gpu: bool) -> None:
    """
    Instrument SDFG with measurement of total execution time.

    We measure the execution time of one GT4Py program by instrumenting the top-level
    SDFG with a cpp timer (std::chrono). This timer measures only the computation
    time, it does not include the overhead of calling the SDFG from Python.

    The execution time is measured in seconds and represented as a 'float64' value.
    It is written to the global array 'SDFG_ARG_METRIC_COMPUTE_TIME'.
    """
    output, _ = sdfg.add_array(gtx_wfdcommon.SDFG_ARG_METRIC_COMPUTE_TIME, [1], dace.float64)
    start_time, _ = sdfg.add_scalar("gt_start_time", dace.int64, transient=True)
    metrics_level = sdfg.add_symbol(
        gtx_wfdcommon.SDFG_ARG_METRIC_LEVEL, gtx_wfdcommon.SDFG_ARG_METRIC_LEVEL_DTYPE
    )

    #### 1. Synchronize the SDFG GPU streams, in order to wait for kernels completion.
    # We synchronize only the streams used by the SDFG, not the entire device, so
    # that the measurement does not wait for unrelated work on other streams, e.g.
    # external workload when the SDFG runs on an external GPU stream.
    # Even when the target device is GPU, it can happen that dace emits code without
    # GPU kernels. In this case, the cuda headers are not imported and the SDFG is
    # compiled as plain C++. Therefore, we also check here the schedule of SDFG maps.
    if gpu and _has_gpu_schedule(sdfg):
        # NOTE: We should actually wrap the `StreamSynchronize` function inside a
        #   `DACE_GPU_CHECK()` macro. However, this only works in GPU context, but
        #   here we are in CPU context. Thus we cannot do it.
        sync_code = _for_each_sdfg_gpu_stream(f"{_get_gpu_backend()}StreamSynchronize(__stream);")
        has_side_effects = True

    else:
        sync_code = "/* The SDFG execution should already be synchronized */"
        has_side_effects = False

    #### 2. Timestamp the SDFG entry point.
    start_block = sdfg.start_block
    entry_if_region, begin_state = _make_if_region_for_metrics_collection(
        "metrics_entry", metrics_level, sdfg
    )
    sdfg.add_edge(entry_if_region, start_block, dace.InterstateEdge())
    sdfg.start_block = sdfg.node_id(entry_if_region)
    assert sdfg.start_block is entry_if_region

    tlet_start_timer = begin_state.add_tasklet(
        "gt_start_timer",
        inputs={},
        outputs={"time": None},
        code=f"""\
{sync_code}
auto now = std::chrono::high_resolution_clock::now();
time = std::chrono::duration_cast<std::chrono::nanoseconds>(
        now.time_since_epoch()
    ).count();
        """,
        language=dace.dtypes.Language.CPP,
        side_effects=has_side_effects,
    )
    begin_state.add_edge(
        tlet_start_timer,
        "time",
        begin_state.add_access(start_time),
        None,
        dace.Memlet(f"{start_time}[0]"),
    )

    #### 3. Collect the SDFG end timestamp and produce the compute metric.
    exit_if_region, end_state = _make_if_region_for_metrics_collection(
        "metrics_exit", metrics_level, sdfg
    )
    for sink_node in sdfg.sink_nodes():
        if sink_node is exit_if_region:
            continue
        sdfg.add_edge(sink_node, exit_if_region, dace.InterstateEdge())
    assert sdfg.in_degree(exit_if_region) > 0

    # Populate the branch that computes the stencil time metric
    tlet_stop_timer = end_state.add_tasklet(
        "gt_stop_timer",
        inputs={"run_cpp_start_time": None},
        outputs={"duration": None},
        code=f"""\
{sync_code}
auto now = std::chrono::high_resolution_clock::now();
auto run_cpp_end_time = std::chrono::duration_cast<std::chrono::nanoseconds>(
        now.time_since_epoch()
    ).count();
duration = static_cast<double>(run_cpp_end_time - run_cpp_start_time) * 1.e-9;
        """,
        language=dace.dtypes.Language.CPP,
        side_effects=has_side_effects,
    )
    end_state.add_edge(
        end_state.add_access(start_time),
        None,
        tlet_stop_timer,
        "run_cpp_start_time",
        dace.Memlet(f"{start_time}[0]"),
    )
    end_state.add_edge(
        tlet_stop_timer,
        "duration",
        end_state.add_access(output),
        None,
        dace.Memlet(f"{output}[0]"),
    )

    # Check SDFG validity after applying the above changes.
    # Normally, we do not call `SDFGState.add_tasklet()` directly, instead we call
    #  the wrapper provided by `DataflowBuilder`, that modifies the tasklet connectors
    #  to avoid name conflicts with program symbols. However, this method is not
    #  available here, so we have to call the underlying DaCe function directly.
    #  We now run `validate()` to make sure that no name conflict was introduced.
    sdfg.validate()


def add_external_gpu_stream_arg(sdfg: dace.SDFG) -> None:
    """Add an SDFG argument to set the GPU stream used for all GPU work of the SDFG.

    Running the SDFG on an external GPU stream allows to synchronize the execution
    of GPU kernels with external workload and to share the stream memory pool.
    The stream handle is a pointer, which in general changes from run to run of
    the application, therefore it cannot be a compile-time value. Instead, it is
    passed as the SDFG argument `SDFG_ARG_EXTERNAL_GPU_STREAM` and applied in the
    SDFG init code, which runs once on the first SDFG call. The value of the
    argument is the pointer value of the stream, see `get_gpu_stream_ptr()`, where
    `DEFAULT_GPU_STREAM` selects the default stream.

    Args:
        sdfg: The SDFG to process, modified in place.
    """
    # NOTE: The argument has to be an SDFG symbol, not a scalar data container,
    #  because DaCe only passes the symbols to the SDFG init functions.
    stream_arg = sdfg.add_symbol(
        gtx_wfdcommon.SDFG_ARG_EXTERNAL_GPU_STREAM,
        gtx_wfdcommon.SDFG_ARG_EXTERNAL_GPU_STREAM_DTYPE,
    )

    # NOTE: `__dace_gpu_set_all_streams()` is defined by DaCe in the GPU code, it
    #  writes the given stream into every entry of `__state->gpu_context->streams`.
    #  The handle `DEFAULT_GPU_STREAM`, i.e. `0`, is cast to `nullptr`, that is
    #  the default stream.
    sdfg.append_init_code(
        f"__dace_gpu_set_all_streams(__state, reinterpret_cast<gpuStream_t>({stream_arg}));\n",
        location="cuda",
    )


def make_sdfg_call_sync(sdfg: dace.SDFG, gpu: bool) -> None:
    """Process the SDFG such that the call is synchronous.

    This means that `CompiledSDFG.fast_call()` will return only after all computations
    have _finished_ and the results are available. This function only has an effect for
    work that runs on the GPU: it synchronizes all GPU streams of the SDFG, which by
    default are the default stream, or an external stream, see `add_external_gpu_stream_arg()`.
    """

    if not gpu:
        # This is only a problem on GPU. Dace uses OpenMP on CPU and
        # the OpenMP parallel region creates a synchronization point.
        return
    elif not _has_gpu_schedule(sdfg):
        # Even when the target device is GPU, it can happen that dace
        # emits code without GPU kernels. In this case, the cuda headers
        # are not imported and the SDFG is compiled as plain C++.
        return

    # We synchronize the GPU streams explicitly at the end of the SDFG. We cannot
    #  use `SDFG.append_exit_code()` because that code is only run at the `exit()`
    #  stage, not after a call. Thus we add an `SDFGState` at the end that contains
    #  a `Tasklet` with the call to GPU stream synchronization.
    sync_state = sdfg.add_state("sync_state")
    for sink_node in sdfg.sink_nodes():
        if sink_node is sync_state:
            continue
        sdfg.add_edge(sink_node, sync_state, dace.InterstateEdge())
    assert sdfg.in_degree(sync_state) > 0

    # NOTE: Since the synchronization is done through the Tasklet explicitly,
    #   we can disable synchronization for the last state. Might be useless.
    sync_state.nosync = True

    # NOTE: We should actually wrap the `StreamSynchronize` function inside a
    #   `DACE_GPU_CHECK()` macro. However, this only works in GPU context, but
    #   here we are in CPU context. Thus we can not do it.
    sync_state.add_tasklet(
        "stream_synchronize",
        inputs={},
        outputs={},
        code=_for_each_sdfg_gpu_stream(f"{_get_gpu_backend()}StreamSynchronize(__stream);"),
        language=dace.dtypes.Language.CPP,
        side_effects=True,
    )


#: The parameters of `gt_auto_optimize()` that the translation step derives from
#: its own configuration, and which therefore cannot be customized.
_DERIVED_OPTIMIZATION_ARGS: Final[frozenset[str]] = frozenset({"gpu", "constant_symbols"})

#: The parameters of `gt_auto_optimize()` that the translation step derives from
#: its configuration only when it assumes a memory layout (`layout_mapper` is set).
_LAYOUT_DERIVED_OPTIMIZATION_ARGS: Final[frozenset[str]] = frozenset({"unit_strides_kind"})

#: The accepted values of the `scan_fusion_scope` option in `auto_optimize_args`.
_SCAN_FUSION_SCOPES: Final[frozenset[str]] = frozenset({"immediate", "field_operator"})


def _preprocess_program(
    ir: itir.Program,
    offset_provider: common.OffsetProvider,
    fuse_scan_inputs: bool,
    scan_fusion_scope: Literal["immediate", "field_operator"],
    use_max_domain_range_on_unstructured_shift: bool | None,
) -> itir.Program:
    """
    Prepare scan producers and normalize field expressions before lowering.

    `fuse_scan_inputs` enables bounded scan-input fusion when auto-optimization
    is enabled. It is implemented as an ITIR transformation, therefore it is applied
    before lowering to SDFG. The `scan_fusion_scope="immediate"` argument considers
    one producer layer; `"field_operator"` first combines local arithmetic within
    function boundaries.
    """
    if fuse_scan_inputs and scan_fusion_scope == "field_operator":
        ir = gtx_scan_fusion.normalize_scan_producers(
            ir, offset_provider_type=common.offset_provider_to_type(offset_provider)
        )

    ir = itir_transforms.apply_fieldview_transforms(
        ir,
        offset_provider=offset_provider,
        use_max_domain_range_on_unstructured_shift=use_max_domain_range_on_unstructured_shift,
    )

    if fuse_scan_inputs:
        offset_provider_type = common.offset_provider_to_type(offset_provider)
        fused = gtx_scan_fusion.fuse_scan_inputs(ir, offset_provider_type=offset_provider_type)
        if fused is not ir:
            # Fusion introduces field expressions whose domains need refreshing.
            ir = itir_transforms.apply_fieldview_transforms(
                fused,
                offset_provider=offset_provider,
                use_max_domain_range_on_unstructured_shift=use_max_domain_range_on_unstructured_shift,
            )

    return ir


@dataclasses.dataclass(frozen=True)
class DaCeTranslator(
    workflow.ChainableWorkflowMixin[
        stages.CompilableProgramDef,
        artifacts.ProgramSource[artifacts.SDFGCodeSpec],
    ],
    workflow.ReplaceEnabledWorkflowMixin[
        stages.CompilableProgramDef,
        artifacts.ProgramSource[artifacts.SDFGCodeSpec],
    ],
):
    """Lower iterator IR and configure the generated SDFG."""

    device_type: core_defs.DeviceType
    auto_optimize: bool
    auto_optimize_args: dict[str, Any] | None
    sync_sdfg_call: bool
    use_metrics: bool

    disable_field_origin_on_program_arguments: bool = False
    use_max_domain_range_on_unstructured_shift: bool | None = None
    use_external_gpu_stream: bool = True
    #: Memory layout assumed for the program arguments, see `find_constant_symbols()`.
    layout_mapper: next_allocators.FieldLayoutMapper | None = None

    def __post_init__(self) -> None:
        if self.auto_optimize_args and (
            derived_args := self.auto_optimize_args.keys() & _DERIVED_OPTIMIZATION_ARGS
        ):
            raise ValueError(
                f"The following optimization arguments cannot be overridden: {derived_args}."
            )
        if (
            self.auto_optimize_args
            and self.layout_mapper is not None
            and (derived_args := self.auto_optimize_args.keys() & _LAYOUT_DERIVED_OPTIMIZATION_ARGS)
        ):
            raise ValueError(
                f"The following optimization arguments cannot be overridden when the"
                f" backend allocator layout is assumed: {derived_args}."
            )
        if (
            self.auto_optimize_args
            and (scope := self.auto_optimize_args.get("scan_fusion_scope", "immediate"))
            not in _SCAN_FUSION_SCOPES
        ):
            raise ValueError(
                f"Invalid 'scan_fusion_scope' {scope!r}, expected one of {sorted(_SCAN_FUSION_SCOPES)}."
            )

    def generate_sdfg(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> dace.SDFG:
        with gtx_wfdcommon.dace_context(device_type=self.device_type):
            return self._generate_sdfg_without_configuring_dace(*args, **kwargs)

    def _generate_sdfg_without_configuring_dace(
        self,
        ir: itir.Program,
        offset_provider: common.OffsetProvider,
    ) -> dace.SDFG:
        offset_provider_type = common.offset_provider_to_type(offset_provider)
        on_gpu = self.device_type != core_defs.DeviceType.CPU

        # `fuse_scan_inputs` enables bounded scan-input fusion when auto-optimization
        # is enabled. It is implemented as an ITIR transformation, therefore it is applied
        # before lowering to SDFG.
        # The corresponding arguments are removed from (a copy of) `auto_optimize_args`
        # to avoid passing them to `gt_auto_optimize()`.
        auto_optimize_args = dict(self.auto_optimize_args or {})
        fuse_scan_inputs = auto_optimize_args.pop("fuse_scan_inputs", False)
        scan_fusion_scope = auto_optimize_args.pop("scan_fusion_scope", "immediate")
        ir = _preprocess_program(
            ir=ir,
            offset_provider=offset_provider,
            fuse_scan_inputs=(self.auto_optimize and fuse_scan_inputs),
            scan_fusion_scope=scan_fusion_scope,
            use_max_domain_range_on_unstructured_shift=self.use_max_domain_range_on_unstructured_shift,
        )

        sdfg = gtx_dace_lowering.lower_program_to_sdfg(ir, offset_provider_type)

        constant_symbols = find_constant_symbols(
            ir,
            sdfg,
            offset_provider_type,
            self.disable_field_origin_on_program_arguments,
            self.layout_mapper,
        )

        if self.auto_optimize:
            if self.layout_mapper is not None:
                auto_optimize_args["unit_strides_kind"] = unit_stride_kind(ir, self.layout_mapper)
            gtx_transformations.gt_auto_optimize(
                sdfg,
                gpu=on_gpu,
                constant_symbols=constant_symbols,
                **auto_optimize_args,
            )
        elif on_gpu:
            # Note that `gt_substitute_compiletime_symbols()` will run `gt_simplify()`
            # at entry, in order to avoid some issue in constant propagatation.
            # Besides, `gt_simplify()` will bring the SDFG into a canonical form
            # that the GPU transformations can handle. This is a workaround for
            # an issue with scalar expressions that are promoted to symbolic expressions
            # and computed on the host (CPU), but the intermediate result is written
            # to a GPU global variable (https://github.com/spcl/dace/issues/1773).
            gtx_transformations.gt_substitute_compiletime_symbols(
                sdfg, constant_symbols, validate=True
            )
            gtx_transformations.gt_gpu_transformation(sdfg, try_removing_trivial_maps=True)

        elif len(constant_symbols) != 0:
            # Target CPU without SDFG transformations, but still replace constant symbols.
            gtx_transformations.gt_substitute_compiletime_symbols(
                sdfg, constant_symbols, validate=True
            )

        if self.sync_sdfg_call:
            make_sdfg_call_sync(sdfg, on_gpu)
        elif on_gpu:
            # All GPU work is scheduled on a single stream and, since we disable the
            #  synchronization of the GPU stream at the SDFG exit, the call to
            #  `CompiledSDFG.fast_call()` is asynchronous, i.e. it just launches the
            #  kernels and exits. This is the default behavior in GT4Py. Note that DaCe
            #  still synchronizes the stream before the host reads data computed on GPU,
            #  see [DaCe issue#2120](https://github.com/spcl/dace/issues/2120).
            assert dace.Config.get("compiler.cuda.max_concurrent_streams") == -1, (
                f"Expected `max_concurrent_streams == -1` but it was `{dace.Config.get('compiler.cuda.max_concurrent_streams')}`."
            )
            assert dace.Config.get("compiler.cuda.synchronize_on_exit") is False, (
                f"Expected `synchronize_on_exit == False` but it was `{dace.Config.get('compiler.cuda.synchronize_on_exit')}`."
            )

        if self.use_metrics:
            add_instrumentation(sdfg, on_gpu)

        if on_gpu and self.use_external_gpu_stream:
            add_external_gpu_stream_arg(sdfg)

        return sdfg

    def __call__(
        self, inp: stages.CompilableProgramDef
    ) -> artifacts.ProgramSource[artifacts.SDFGCodeSpec]:
        """Generate DaCe SDFG file from the GTIR definition."""
        program: itir.Program = inp.data
        assert isinstance(program, itir.Program)

        sdfg = self.generate_sdfg(
            program,
            inp.args.offset_provider,  # TODO(havogt): should be offset_provider_type once the transformation don't require run-time info
        )

        arg_types = inp.args.args

        connectivity_keys = tuple(
            sorted(
                offset
                for offset in inp.args.offset_provider
                if (conn_id := gtx_dace_args.connectivity_identifier(offset)) in sdfg.arrays
                and not sdfg.arrays[conn_id].transient
            )
        )

        program_parameters = tuple(
            interface.Parameter(param.id, arg_type)
            for param, arg_type in zip(program.params, arg_types)
        )

        module: artifacts.ProgramSource[artifacts.SDFGCodeSpec] = artifacts.ProgramSource(
            entry_point=interface.Function(program.id, program_parameters),
            source_code=gtx_wfdcommon.serialize_sdfg_as_json(sdfg),  # type: ignore[arg-type] # The source code is typed as a `str`, but we assign a JSON dictionary.
            library_deps=tuple(),
            code_spec=artifacts.SDFGCodeSpec(connectivity_keys=connectivity_keys),
        )
        return module
