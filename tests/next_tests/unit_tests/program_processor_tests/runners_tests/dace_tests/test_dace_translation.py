# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Test the translation stage of the dace backend workflow."""

import re
import uuid
from typing import Callable
from unittest import mock

import dace
import pytest
from dace import nodes as dace_nodes

from gt4py._core import definitions as core_defs
from gt4py.next import common as gtx_common, custom_layout_allocators, fingerprinting
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.otf import arguments as otf_arguments, workflow as otf_workflow
from gt4py.next.program_processors.runners.dace import (
    lowering as gtx_dace_lowering,
    sdfg_args as gtx_dace_args,
)
from gt4py.next.program_processors.runners.dace.workflow import (
    common as dace_wf_common,
    translation as dace_wf_translation,
)
from gt4py.next.type_system import type_specifications as ts

from next_tests.integration_tests import cases_utils
from next_tests.integration_tests.cases_utils import (
    V2E,
    Edge,
    IDim,
    JDim,
    KDim,
    V2EDim,
    Vertex,
    skip_value_mesh,
)


HORIZONTAL_FIRST = custom_layout_allocators.horizontal_first_layout_mapper

FLOAT_TYPE = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
IFTYPE = ts.FieldType(dims=[IDim], dtype=FLOAT_TYPE)
IJFTYPE = ts.FieldType(dims=[IDim, JDim], dtype=FLOAT_TYPE)


@pytest.fixture(
    params=[
        pytest.param(core_defs.DeviceType.CPU),
        pytest.param(core_defs.DeviceType.CUDA, marks=[pytest.mark.requires_gpu]),
        pytest.param(core_defs.DeviceType.ROCM, marks=[pytest.mark.requires_gpu]),
    ],
    ids=["CPU", "CUDA", "ROCM"],
)
def device_type(request) -> str:
    return request.param


def _translate_gtir_to_sdfg(
    ir: itir.Program,
    offset_provider: gtx_common.OffsetProvider,
    device_type: core_defs.DeviceType,
    auto_optimize: bool,
    async_sdfg_call: bool,
    use_metrics: bool = False,
) -> dace.SDFG:
    with dace.config.set_temporary("cache", value="hash"):
        # we use the SDFG hash in build cache to avoid clashes between CPU and GPU SDFGs
        return dace_wf_translation.DaCeTranslator(
            device_type=device_type,
            auto_optimize=auto_optimize,
            auto_optimize_args=None,
            async_sdfg_call=async_sdfg_call,
            use_metrics=use_metrics,
        ).generate_sdfg(ir, offset_provider=offset_provider)


def _make_unstructured_program(program_id: str) -> itir.Program:
    """Neighbor reduction over 'V2E' on fields with a vertical dimension."""
    ekftype = ts.FieldType(dims=[Edge, KDim], dtype=FLOAT_TYPE)
    vkftype = ts.FieldType(dims=[Vertex, KDim], dtype=FLOAT_TYPE)

    return itir.Program(
        id=program_id,
        function_definitions=[],
        params=[
            itir.Sym(id="x", type=ekftype),
            itir.Sym(id="y", type=vkftype),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.as_fieldop(
                    im.lambda_("it")(im.reduce("plus", im.literal_from_value(1.0))(im.deref("it")))
                )(im.as_fieldop_neighbors(V2E.offset_tag, "x")),
                domain=im.get_field_domain(gtx_common.GridType.UNSTRUCTURED, "y", vkftype.dims),
                target=itir.SymRef(id="y"),
            )
        ],
    )


@pytest.mark.parametrize("layout_mapper", [None, HORIZONTAL_FIRST], ids=["none", "horizontal"])
@pytest.mark.parametrize("disable_field_origin", [False, True])
def test_find_constant_symbols(layout_mapper, disable_field_origin):
    """Unit stride must only be set on the horizontal dimension, not on the vertical one."""
    SKIP_VALUE_MESH = skip_value_mesh(None)
    ir = _make_unstructured_program("find_constant_symbols_sdfg")

    sdfg = _translate_gtir_to_sdfg(
        ir=ir,
        offset_provider=cases_utils.ir_level(SKIP_VALUE_MESH).offset_provider,
        device_type=core_defs.DeviceType.CPU,
        auto_optimize=False,
        async_sdfg_call=False,
    )

    constant_symbols = dace_wf_translation.find_constant_symbols(
        ir=ir,
        sdfg=sdfg,
        table_types=SKIP_VALUE_MESH.table_types,
        disable_field_origin_on_program_arguments=disable_field_origin,
        layout_mapper=layout_mapper,
    )

    expected = {}
    if layout_mapper is not None:
        # The vertical dimension stride symbols must not be set to 1.
        expected |= {
            gtx_dace_args.field_stride_symbol("x", Edge).name: 1,
            gtx_dace_args.field_stride_symbol("y", Vertex).name: 1,
            f"__{gtx_dace_args.connectivity_identifier(V2EDim.tag)}_source_stride": 1,
        }
    if disable_field_origin:
        expected |= {
            gtx_dace_args.range_start_symbol("x", Edge).name: 0,
            gtx_dace_args.range_start_symbol("x", KDim).name: 0,
            gtx_dace_args.range_start_symbol("y", Vertex).name: 0,
            gtx_dace_args.range_start_symbol("y", KDim).name: 0,
        }
    assert constant_symbols == expected


def _make_cartesian_program(program_id: str) -> itir.Program:
    """Point-wise operation on fields with two horizontal dimensions."""
    return itir.Program(
        id=program_id,
        declarations=[],
        function_definitions=[],
        params=[
            itir.Sym(id="x", type=ts.FieldType(dims=[IDim, JDim], dtype=FLOAT_TYPE)),
            itir.Sym(id="y", type=ts.FieldType(dims=[IDim, JDim], dtype=FLOAT_TYPE)),
        ],
        body=[
            itir.SetAt(
                expr=im.op_as_fieldop("plus")("x", 1.0),
                domain=im.get_field_domain(gtx_common.GridType.CARTESIAN, "y", [IDim, JDim]),
                target=itir.SymRef(id="y"),
            ),
        ],
    )


@pytest.mark.parametrize(
    "grid_type, layout_mapper, expected_horizontal_unit_stride",
    [
        (gtx_common.GridType.UNSTRUCTURED, HORIZONTAL_FIRST, True),
        (gtx_common.GridType.UNSTRUCTURED, None, False),
        (gtx_common.GridType.CARTESIAN, None, False),
        # cartesian with several horizontal dimensions: the standard allocator
        # gives unit stride to the first one
        (gtx_common.GridType.CARTESIAN, HORIZONTAL_FIRST, True),
    ],
)
def test_translation_grid_type(grid_type, layout_mapper, expected_horizontal_unit_stride):
    """
    The emitted SDFG has unit stride on the horizontal dimension only for unstructured programs.

    The code spec lists the offset-provider keys of the connectivity tables the SDFG takes.
    """
    if grid_type == gtx_common.GridType.UNSTRUCTURED:
        ir = _make_unstructured_program("translation_unit_strides_unstructured")
        offset_provider = cases_utils.ir_level(skip_value_mesh(None)).offset_provider
        v2e_conn = gtx_dace_args.connectivity_identifier(V2EDim.tag)
        stride = gtx_dace_args.field_stride_symbol
        if expected_horizontal_unit_stride:
            expected_strides = {
                "x": ("1", stride("x", KDim).name),
                "y": ("1", stride("y", KDim).name),
                v2e_conn: ("1", f"__{v2e_conn}_neighbor_stride"),
            }
        else:
            expected_strides = {
                "x": (stride("x", Edge).name, stride("x", KDim).name),
                "y": (stride("y", Vertex).name, stride("y", KDim).name),
                v2e_conn: (f"__{v2e_conn}_source_stride", f"__{v2e_conn}_neighbor_stride"),
            }
        # the mesh provides more offsets, but the program only takes the 'V2E' table
        expected_connectivity_keys = (V2EDim.tag,)
    else:
        ir = _make_cartesian_program("translation_unit_strides_cartesian")
        offset_provider = {}
        stride = gtx_dace_args.field_stride_symbol
        if expected_horizontal_unit_stride:
            expected_strides = {
                "x": ("1", stride("x", JDim).name),
                "y": ("1", stride("y", JDim).name),
            }
        else:
            expected_strides = {
                "x": (stride("x", IDim).name, stride("x", JDim).name),
                "y": (stride("y", IDim).name, stride("y", JDim).name),
            }
        expected_connectivity_keys = ()

    compilable_program = otf_workflow.ConcreteArtifact(
        data=ir,
        args=otf_arguments.CompileTimeArgs(
            args=tuple(param.type for param in ir.params),
            kwargs={},
            offset_provider=offset_provider,
            argument_descriptor_contexts={},
        ),
    )
    translator = dace_wf_translation.DaCeTranslator(
        device_type=core_defs.DeviceType.CPU,
        auto_optimize=False,
        auto_optimize_args=None,
        async_sdfg_call=False,
        use_metrics=False,
        layout_mapper=layout_mapper,
    )

    program_source = translator(compilable_program)

    sdfg = dace.SDFG.from_json(program_source.source_code)
    strides = {
        name: tuple(str(stride) for stride in desc.strides)
        for name, desc in sdfg.arrays.items()
        if not desc.transient
    }
    assert strides == expected_strides
    assert program_source.code_spec.connectivity_keys == expected_connectivity_keys


def test_translation_unit_strides_auto_optimize():
    """With auto-optimization, the Maps are ordered such that the unit-stride
    dimension is associated to the innermost loop."""
    ir = _make_cartesian_program("translation_unit_strides_auto_optimize")
    offset_provider = {}

    compilable_program = otf_workflow.ConcreteArtifact(
        data=ir,
        args=otf_arguments.CompileTimeArgs(
            args=tuple(param.type for param in ir.params),
            kwargs={},
            offset_provider=offset_provider,
            argument_descriptor_contexts={},
        ),
    )
    translator = dace_wf_translation.DaCeTranslator(
        device_type=core_defs.DeviceType.CPU,
        auto_optimize=True,
        auto_optimize_args=None,
        async_sdfg_call=False,
        use_metrics=False,
        layout_mapper=HORIZONTAL_FIRST,
    )

    program_source = translator(compilable_program)

    sdfg = dace.SDFG.from_json(program_source.source_code)
    idim_map_variable = gtx_dace_lowering.get_map_variable(IDim)
    map_params = [
        map_entry.map.params
        for state in sdfg.states()
        for map_entry in state.nodes()
        if isinstance(map_entry, dace_nodes.MapEntry)
    ]
    assert map_params, "expected at least one Map"
    assert all(params[-1] == idim_map_variable for params in map_params)


@pytest.mark.parametrize("layout_mapper", [None, HORIZONTAL_FIRST], ids=["none", "horizontal"])
@pytest.mark.parametrize("disable_field_origin", [False, True])
def test_find_constant_symbols_tuple_args(layout_mapper, disable_field_origin):
    """Fields nested in tuple arguments, both inputs and targets, are also considered."""
    vftype = ts.FieldType(dims=[Vertex], dtype=FLOAT_TYPE)
    domain = im.get_field_domain(
        gtx_common.GridType.UNSTRUCTURED, im.tuple_get(0, "y"), vftype.dims
    )
    ir = itir.Program(
        id="find_constant_symbols_tuple_args_sdfg",
        function_definitions=[],
        params=[
            # the scalar element has no field symbols
            itir.Sym(id="x", type=ts.TupleType(types=[vftype, FLOAT_TYPE])),
            itir.Sym(
                id="y", type=ts.TupleType(types=[vftype, ts.TupleType(types=[vftype, vftype])])
            ),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.make_tuple(
                    im.op_as_fieldop("plus")(im.tuple_get(0, "x"), im.tuple_get(1, "x")),
                    im.make_tuple(im.tuple_get(0, "x"), im.tuple_get(0, "x")),
                ),
                # the domain has the same tuple structure as the target
                domain=im.make_tuple(domain, im.make_tuple(domain, domain)),
                target=itir.SymRef(id="y"),
            )
        ],
    )

    sdfg = dace_wf_translation.DaCeTranslator(
        device_type=core_defs.DeviceType.CPU,
        auto_optimize=False,
        auto_optimize_args=None,
        async_sdfg_call=False,
        use_metrics=False,
        disable_field_origin_on_program_arguments=disable_field_origin,
        layout_mapper=layout_mapper,
    ).generate_sdfg(ir, offset_provider={})

    constant_symbols = dace_wf_translation.find_constant_symbols(
        ir=ir,
        sdfg=sdfg,
        table_types={},
        disable_field_origin_on_program_arguments=disable_field_origin,
        layout_mapper=layout_mapper,
    )

    field_names = ["x_0", "y_0", "y_1_0", "y_1_1"]
    expected = {}
    if layout_mapper is not None:
        expected |= {
            gtx_dace_args.field_stride_symbol(name, Vertex).name: 1 for name in field_names
        }
    if disable_field_origin:
        expected |= {gtx_dace_args.range_start_symbol(name, Vertex).name: 0 for name in field_names}
    assert constant_symbols == expected

    # check that the symbols have been replaced in the translated SDFG
    for name in field_names:
        expected_stride = (
            "1"
            if layout_mapper is not None
            else gtx_dace_args.field_stride_symbol(name, Vertex).name
        )
        assert [str(stride) for stride in sdfg.arrays[name].strides] == [expected_stride]


@pytest.mark.parametrize(
    "param_type, field_names",
    [
        pytest.param(IJFTYPE, ["x"], id="field"),
        pytest.param(ts.TupleType(types=[IFTYPE, IJFTYPE]), ["x_0", "x_1"], id="tuple"),
        pytest.param(
            ts.TupleType(types=[IFTYPE, ts.TupleType(types=[IFTYPE, IJFTYPE])]),
            ["x_0", "x_1_0", "x_1_1"],
            id="nested_tuple",
        ),
    ],
)
def test_find_constant_symbols_multiple_horizontal_dims(param_type, field_names):
    """Unit stride is set on the first one of multiple horizontal dimensions only."""
    ir = itir.Program(
        id="find_constant_symbols_multiple_horizontal_dims",
        function_definitions=[],
        params=[itir.Sym(id="x", type=param_type)],
        declarations=[],
        body=[],
    )
    kwargs = {
        "ir": ir,
        "sdfg": dace.SDFG("find_constant_symbols_multiple_horizontal_dims"),
        "table_types": {},
        "disable_field_origin_on_program_arguments": False,
    }

    assert dace_wf_translation.find_constant_symbols(**kwargs, layout_mapper=HORIZONTAL_FIRST) == {
        gtx_dace_args.field_stride_symbol(name, IDim).name: 1 for name in field_names
    }

    # no symbol is replaced when the memory layout is unknown
    assert dace_wf_translation.find_constant_symbols(**kwargs, layout_mapper=None) == {}


def test_find_constant_symbols_without_horizontal_dim():
    """The innermost dimension of the layout gets unit stride, whatever its kind."""
    ir = itir.Program(
        id="find_constant_symbols_without_horizontal_dim",
        function_definitions=[],
        params=[itir.Sym(id="x", type=ts.FieldType(dims=[KDim], dtype=FLOAT_TYPE))],
        declarations=[],
        body=[],
    )

    assert dace_wf_translation.find_constant_symbols(
        ir=ir,
        sdfg=dace.SDFG("find_constant_symbols_without_horizontal_dim"),
        table_types={},
        disable_field_origin_on_program_arguments=False,
        layout_mapper=HORIZONTAL_FIRST,
    ) == {gtx_dace_args.field_stride_symbol("x", KDim).name: 1}


def _make_program_with_params(*param_types: ts.TypeSpec) -> itir.Program:
    return itir.Program(
        id="unit_stride_kind",
        function_definitions=[],
        params=[itir.Sym(id=f"x{i}", type=t) for i, t in enumerate(param_types)],
        declarations=[],
        body=[],
    )


def test_unit_stride_kind():
    ikftype = ts.FieldType(dims=[IDim, KDim], dtype=FLOAT_TYPE)
    ir = _make_program_with_params(ikftype, ts.TupleType(types=[ikftype, FLOAT_TYPE]))

    assert dace_wf_translation.unit_stride_kind(ir, None) is None
    assert dace_wf_translation.unit_stride_kind(ir, HORIZONTAL_FIRST) is (
        gtx_common.DimensionKind.HORIZONTAL
    )

    def vertical_innermost_layout_mapper(dims):
        is_vertical = [dim.kind is gtx_common.DimensionKind.VERTICAL for dim in dims]
        order = [i for i, v in enumerate(is_vertical) if not v] + [
            i for i, v in enumerate(is_vertical) if v
        ]
        layout_map = [0] * len(dims)
        for pos, i in enumerate(order):
            layout_map[i] = pos
        return tuple(layout_map)

    assert dace_wf_translation.unit_stride_kind(ir, vertical_innermost_layout_mapper) is (
        gtx_common.DimensionKind.VERTICAL
    )

    # without field arguments there is no unit-stride dimension
    assert (
        dace_wf_translation.unit_stride_kind(
            _make_program_with_params(FLOAT_TYPE), HORIZONTAL_FIRST
        )
        is None
    )


def test_unit_stride_kind_position_based_layout():
    """The kind follows the unit-stride dimension of the fields, also for a layout
    mapper that does not order the dimensions by kind."""

    def c_order_layout_mapper(dims):
        return tuple(range(len(dims)))

    kftype = ts.FieldType(dims=[KDim], dtype=FLOAT_TYPE)
    ikftype = ts.FieldType(dims=[IDim, KDim], dtype=FLOAT_TYPE)
    ir = _make_program_with_params(ikftype, ikftype, IFTYPE)

    # the last dimension is innermost: `KDim` in two fields, `IDim` in one
    assert dace_wf_translation.unit_stride_kind(ir, c_order_layout_mapper) is (
        gtx_common.DimensionKind.VERTICAL
    )
    assert (
        dace_wf_translation.unit_stride_kind(
            _make_program_with_params(kftype), c_order_layout_mapper
        )
        is gtx_common.DimensionKind.VERTICAL
    )


def test_unit_stride_kind_vertical_coefficient_fields():
    """
    Fields whose dimensions are all of one kind must not outvote the others.

    The unit-stride dimension of a `(K,)` field is vertical whatever the layout,
    so it carries no information about it, while the horizontal fields need the
    horizontal maps innermost. Otherwise `gt_auto_optimize` would put the K map
    innermost: correct results, but slow, and on GPU a warning that the leading
    dimension is not horizontal.
    """
    vkftype = ts.FieldType(dims=[Vertex, KDim], dtype=FLOAT_TYPE)
    kftype = ts.FieldType(dims=[KDim], dtype=FLOAT_TYPE)
    ir = _make_program_with_params(vkftype, kftype, kftype, kftype, vkftype)

    assert dace_wf_translation.unit_stride_kind(ir, HORIZONTAL_FIRST) is (
        gtx_common.DimensionKind.HORIZONTAL
    )
    # without fields of more than one kind, all fields are considered
    assert dace_wf_translation.unit_stride_kind(
        _make_program_with_params(kftype, kftype, IFTYPE), HORIZONTAL_FIRST
    ) is (gtx_common.DimensionKind.VERTICAL)


def _are_streams_set_to_default_stream(sdfg: dace.SDFG) -> bool:
    if "cuda" not in sdfg.init_code:  # Here 'cuda' equals 'GPU backend'.
        return False

    return (
        re.match(
            r"__dace_gpu_set_all_streams\(__state\s*,\s*(cuda|hip)StreamDefault\);",
            sdfg.init_code["cuda"].as_string,
        )
        is not None
    )


def _are_streams_synchronized(sdfg: dace.SDFG) -> bool:
    re_stream_sync = re.compile(r"\b(cuda|hip)StreamSynchronize\b")
    # The synchronization calls are in the CPU not the GPU code.
    return any(
        re_stream_sync.match(code.clean_code)
        for code in sdfg.generate_code()
        if code.language == "cpp"
    )


def _check_sdfg_with_async_call(sdfg: dace.SDFG) -> None:
    # Because we are using the default stream, the launch is asynchronous. Thus we
    #  have to check if there is no synchronization state. However, we will do a
    #  stronger test. Instead we will make sure that there are no synchronization
    #  calls in the _entire_ generated code.
    # NOTE: Even in asynchronous launch, there might be some need for synchronization,
    #   for example if something is computed in a kernel and used on an interstate
    #   edge. However, we do not have that case.

    assert not any(
        state.label == "sync_state"
        for state in sdfg.sink_nodes()
        if isinstance(state, dace.SDFGState)
    )
    assert not _are_streams_synchronized(sdfg)
    assert _are_streams_set_to_default_stream(sdfg)


def _check_sdfg_without_async_call(sdfg: dace.SDFG) -> None:
    states = list(sdfg.states())
    sink_states = sdfg.sink_nodes()

    # Test if the distinctive sink node is present.
    assert len(sink_states) == 1
    assert len(sink_states) < len(states)
    sync_state = sink_states[0]
    assert isinstance(sync_state, dace.SDFGState)
    assert sync_state.label == "sync_state"
    assert sync_state.nosync == True  # Because sync is done through the tasklet.
    assert sync_state.number_of_nodes() == 1

    sync_tlet = next(iter(sync_state.nodes()))
    assert isinstance(sync_tlet, dace_nodes.Tasklet)
    assert sync_tlet.side_effects
    assert sync_tlet.label == "sync_tlet"

    assert re.match(r"(cuda|hip)StreamSynchronize\(\1StreamDefault\)", sync_tlet.code.as_string)
    assert _are_streams_set_to_default_stream(sdfg)


def _check_cpu_sdfg_call(sdfg: dace.SDFG) -> None:
    # CPU is always synchronous execution, thus we check that there is no sync state.
    assert not any(
        state.label == "sync_state"
        for state in sdfg.sink_nodes()
        if isinstance(state, dace.SDFGState)
    )
    assert not _are_streams_synchronized(sdfg)


@pytest.mark.parametrize(
    "make_async_sdfg_call",
    [False, True],
)
def test_generate_sdfg_async_call(make_async_sdfg_call: bool, device_type: core_defs.DeviceType):
    """Verify that the flag `async_sdfg_call` takes effect on the SDFG generation."""
    program_name = "field_ir_{}_async_call".format("with" if make_async_sdfg_call else "without")

    ir = itir.Program(
        id=program_name,
        declarations=[],
        function_definitions=[],
        params=[
            itir.Sym(id="x", type=IFTYPE),
            itir.Sym(id="y", type=IFTYPE),
        ],
        body=[
            itir.SetAt(
                expr=im.op_as_fieldop("plus")("x", 1.0),
                domain=im.get_field_domain(gtx_common.GridType.CARTESIAN, "y", IFTYPE.dims),
                target=itir.SymRef(id="y"),
            ),
        ],
    )

    sdfg = _translate_gtir_to_sdfg(
        ir=ir,
        offset_provider={},
        device_type=device_type,
        auto_optimize=False,
        async_sdfg_call=make_async_sdfg_call,
    )

    if device_type == core_defs.DeviceType.CPU:
        _check_cpu_sdfg_call(sdfg)
    elif make_async_sdfg_call:
        _check_sdfg_with_async_call(sdfg)
    else:
        _check_sdfg_without_async_call(sdfg)


def test_generate_sdfg_async_call_no_map(device_type: core_defs.DeviceType):
    """Verify that the flag `async_sdfg_call=True` has no effect on an SDFG that does not contain any GPU map."""

    ir = itir.Program(
        id="scalar_ir_with_async_call",
        declarations=[],
        function_definitions=[],
        params=[
            itir.Sym(id="x", type=IFTYPE),
            itir.Sym(id="y", type=IFTYPE),
        ],
        body=[
            itir.SetAt(
                expr=itir.SymRef(id="x"),
                domain=im.get_field_domain(gtx_common.GridType.CARTESIAN, "y", IFTYPE.dims),
                target=itir.SymRef(id="y"),
            ),
        ],
    )

    sdfg = _translate_gtir_to_sdfg(
        ir=ir,
        offset_provider={},
        device_type=device_type,
        auto_optimize=False,
        async_sdfg_call=True,
    )

    if device_type == core_defs.DeviceType.CPU:
        _check_cpu_sdfg_call(sdfg)
    else:
        _check_sdfg_with_async_call(sdfg)


def _make_multi_state_sdfg_0(
    sdfg_name: str = "async_call_multi_state_0",
) -> tuple[dace.SDFG, dace.SDFGState, dace.SDFGState]:
    """Make an SDFG with two states, no data descriptor is accessed on the InterState edge."""
    sdfg = dace.SDFG(sdfg_name)
    R = sdfg.add_symbol("R", dace.int32)
    X_size = sdfg.add_symbol("X_size", dace.int32)
    sdfg.add_scalar("T_GPU", dace.int32, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("T", dace.int32, transient=True)

    X, _ = sdfg.add_array("X", [X_size], dace.int32)

    first_state = sdfg.add_state()
    t_gpu_1 = first_state.add_access("T_GPU")
    t_cpu_1 = first_state.add_access("T")

    first_state.add_mapped_tasklet(
        "write",
        map_ranges={"i": "0"},
        inputs={},
        code="val = 10",
        outputs={"val": dace.Memlet("T_GPU[i]")},
        output_nodes={t_gpu_1},
        external_edges=True,
        schedule=dace.ScheduleType.GPU_Device,
    )
    first_state.add_nedge(t_gpu_1, t_cpu_1, dace.Memlet("T_GPU[0] -> [0]"))

    # The second map does not need to be on GPU, it just has to use the value that is
    #  computed by the first GPU Map.
    second_state = sdfg.add_state_after(first_state)
    second_state.add_mapped_tasklet(
        "compute",
        map_ranges=dict(i=f"0:{R}"),
        code="val = 1.0",
        inputs={},
        outputs={"val": dace.Memlet(data=X, subset="i")},
        external_edges=True,
    )
    sdfg.out_edges(first_state)[0].data.assignments["R"] = "1"
    sdfg.out_edges(first_state)[0].data.assignments["S"] = "False"
    return sdfg, first_state, second_state


def _make_multi_state_sdfg_1(
    sdfg_name: str = "async_call_multi_state_1",
) -> tuple[dace.SDFG, dace.SDFGState, dace.SDFGState]:
    """
    Make an SDFG with two states, the data descriptor 'T' is assigned to 'R'
    on the InterState edge.
    """
    sdfg, first_state, second_state = _make_multi_state_sdfg_0(sdfg_name)
    sdfg.out_edges(first_state)[0].data.assignments["R"] = "T"
    sdfg.out_edges(first_state)[0].data.assignments["S"] = "False"
    return sdfg, first_state, second_state


def _make_multi_state_sdfg_2(
    sdfg_name: str = "async_call_multi_state_2",
) -> tuple[dace.SDFG, dace.SDFGState, dace.SDFGState]:
    """
    Make an SDFG with two states, the data descriptor 'T' is used in comparison condition
    on the InterState edge.
    """
    sdfg, first_state, second_state = _make_multi_state_sdfg_0(sdfg_name)
    sdfg.out_edges(first_state)[0].data.condition = dace.properties.CodeBlock("R > T")
    return sdfg, first_state, second_state


def _make_multi_state_sdfg_3(
    sdfg_name: str = "async_call_multi_state_3",
) -> tuple[dace.SDFG, dace.SDFGState, dace.SDFGState]:
    """
    Essentially like `async_call_multi_state_0`, but this time the CPU data is also
    used inside the first state, thus a sync after the call is needed.
    """
    sdfg, first_state, second_state = _make_multi_state_sdfg_0(sdfg_name)
    sdfg.add_array("U", shape=(1,), dtype=dace.int32, transient=False)

    t_cpu_1 = next(iter(dnode for dnode in first_state.data_nodes() if dnode.data == "T"))
    u_cpu_1 = first_state.add_access("U")
    tlet1 = first_state.add_tasklet(
        "cpu_computation", inputs={"__in"}, code="__out = __in + 1", outputs={"__out"}
    )

    first_state.add_edge(t_cpu_1, None, tlet1, "__in", dace.Memlet("T[0]"))
    first_state.add_edge(tlet1, "__out", u_cpu_1, None, dace.Memlet("U[0]"))

    return sdfg, first_state, second_state


@pytest.mark.parametrize(
    "multi_state_config",
    [
        (True, _make_multi_state_sdfg_0),
        (False, _make_multi_state_sdfg_1),
        (False, _make_multi_state_sdfg_2),
        (False, _make_multi_state_sdfg_3),
    ],
)
def test_generate_sdfg_async_call_multi_state(
    multi_state_config: tuple[bool, Callable], device_type: core_defs.DeviceType
):
    """
    Verify that states are not made async when a data descriptor is accessed
    on an outgoing InterState edge.
    """
    on_gpu = device_type == core_defs.CUPY_DEVICE_TYPE
    expect_async_sdfg_call_on_first_state, make_multi_state_sdfg = multi_state_config
    sdfg, first_state, second_state = make_multi_state_sdfg()

    # NOTE: Here we should use a configuration context. But because of
    #   [DaCe issue#2125](https://github.com/spcl/dace/issues/2125) this is not possible.
    with dace_wf_common.dace_context(device_type=device_type):
        dace_wf_translation.make_sdfg_call_async(sdfg, on_gpu)

    if on_gpu:
        assert _are_streams_set_to_default_stream(sdfg)

    # No synchronization state is added.
    assert sdfg.number_of_nodes() == 2
    assert sdfg.out_degree(first_state) == 1 and sdfg.in_degree(first_state) == 0
    assert sdfg.out_degree(second_state) == 0 and sdfg.in_degree(second_state) == 1

    # We do never a sync.
    assert first_state.nosync == False
    assert second_state.nosync == False

    if device_type == core_defs.DeviceType.CPU:
        _check_cpu_sdfg_call(sdfg)
    elif expect_async_sdfg_call_on_first_state:
        # NOTE: This test is plain wrong! Because there is a dependency between the first and the
        #   second state. This is because the Map in the first state computes something that is
        #   used on the Interstate edge. Thus there should be a sync at the end of the first
        #   state. But as the test bellow shows, there is no sync in the enter CPU code (syncs
        #   are never inside the GPU code). This is plain wrong, but we should not be affected
        #   by this. See https://github.com/spcl/dace/issues/2120 for more.
        #   In the case of `_make_multi_state_sdfg_3()` there would be a sync after the Map, before
        #   the Tasklet, if the default stream was not used!
        assert not _are_streams_synchronized(sdfg)
    else:
        # There is no dependency between the states, so no sync.
        assert not _are_streams_synchronized(sdfg)


def _make_simple_field_operator_compilable_program() -> otf_workflow.ConcreteArtifact:
    """Return a compilable program wrapping a minimal GTIR field operator."""
    ir = itir.Program(
        id="simple_field_operator",
        declarations=[],
        function_definitions=[],
        params=[
            itir.Sym(id="x", type=IFTYPE),
            itir.Sym(id="y", type=IFTYPE),
        ],
        body=[
            itir.SetAt(
                expr=im.op_as_fieldop("plus")("x", 1.0),
                domain=im.get_field_domain(gtx_common.GridType.CARTESIAN, "y", IFTYPE.dims),
                target=itir.SymRef(id="y"),
            ),
        ],
    )
    return otf_workflow.ConcreteArtifact(
        data=ir,
        args=otf_arguments.CompileTimeArgs(
            args=tuple(param.type for param in ir.params),
            kwargs={},
            offset_provider={},
            argument_descriptor_contexts={},
        ),
    )


def _increment_sdfg_guids(sdfg: dace.SDFG) -> None:
    """Increment the `guid` value of every SDFG element by one."""
    if hasattr(sdfg, "guid"):
        guid = uuid.UUID(str(sdfg.guid))
        sdfg.guid = str(uuid.UUID(int=guid.int + 1))
    for state in sdfg.states():
        if hasattr(state, "guid"):
            guid = uuid.UUID(str(state.guid))
            state.guid = str(uuid.UUID(int=guid.int + 1))
        for node in state.nodes():
            if hasattr(node, "guid"):
                guid = uuid.UUID(str(node.guid))
                node.guid = str(uuid.UUID(int=guid.int + 1))


def test_translation_source_code_invariant_under_guid_change():
    """SDFG `guid` changes must not alter the translation cache key.

    `DaCeTranslator.__call__` serializes the SDFG via `serialize_sdfg_as_json`,
    which drops `guid` values, before storing the SDFG JSON in
    mocks `lower_program_to_sdfg` so that the second lowering returns the same
    SDFG with all `guid` values incremented by one, and verifies that the
    resulting `source_code` strings are identical.
    """
    compilable_program = _make_simple_field_operator_compilable_program()

    translator = dace_wf_translation.DaCeTranslator(
        device_type=core_defs.DeviceType.CPU,
        auto_optimize=False,
        auto_optimize_args=None,
        async_sdfg_call=False,
        use_metrics=False,
    )

    # Keep a reference to the real implementation so the mock can return the base
    # SDFG from the real implementation on the first call, then a guid-shifted clone.
    real_build_sdfg = dace_wf_translation.gtx_dace_lowering.lower_program_to_sdfg
    base_sdfg: dace.SDFG | None = None
    call_count = 0

    def _lower_program_to_sdfg_with_guid_change(*args: object, **kwargs: object) -> dace.SDFG:
        nonlocal base_sdfg, call_count
        call_count += 1
        if call_count == 1:
            base_sdfg = real_build_sdfg(*args, **kwargs)
            return base_sdfg
        assert base_sdfg is not None
        modified_sdfg = dace.SDFG.from_json(base_sdfg.to_json())
        _increment_sdfg_guids(modified_sdfg)
        assert modified_sdfg.to_json() != base_sdfg.to_json()
        return modified_sdfg

    with mock.patch.object(
        dace_wf_translation.gtx_dace_lowering,
        "lower_program_to_sdfg",
        side_effect=_lower_program_to_sdfg_with_guid_change,
    ):
        first_source = translator(compilable_program)
        second_source = translator(compilable_program)

    # different object identities, same content
    assert first_source.source_code is not second_source.source_code
    assert first_source.source_code == second_source.source_code

    assert first_source is not second_source
    first_source_fingerprint = fingerprinting.strict_fingerprinter(first_source)
    second_source_fingerprint = fingerprinting.strict_fingerprinter(second_source)
    assert first_source_fingerprint == second_source_fingerprint
