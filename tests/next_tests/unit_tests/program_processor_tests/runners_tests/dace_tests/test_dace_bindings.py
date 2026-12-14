# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Test the bindings stage of the dace backend workflow."""

import functools
import textwrap
import types
from typing import Any

import dace
import numpy as np
import pytest

from gt4py import next as gtx
from gt4py.eve import codegen, formatting
from gt4py.next import common as gtx_common, int32, neighbor_sum
from gt4py.next.otf import artifacts, codegen_utils
from gt4py.next.program_processors.runners import dace as dace_runner
from gt4py.next.program_processors.runners.dace import (
    sdfg_args as gtx_dace_args,
    workflow as dace_workflow,
)
from gt4py.next.program_processors.runners.dace.workflow import bindings as dace_bindings

from next_tests.integration_tests import cases, cases_utils

# the dimensions the `cartesian_case` fixture is sized on
from next_tests.integration_tests.cases import E2V, V2E, E2VDim, IDim, JDim, KDim, V2EDim


_bind_func_name = "update_sdfg_args"


_bind_header = """\
import ctypes

from gt4py.next import common as gtx_common, field_utils


"""


def _binding_source_cartesian(use_metrics: bool) -> str:
    # In this SDFG 'sdfg_call_args[2]' is used to collect the stencil compute time.
    # Note that the position of 'gt_compute_time' in the SDFG arguments list is
    # defined by dace, based on alphabetical order from index 0 ('a', 'b', 'gt_compute_time').
    metrics_arg_index = 2
    idx = [21, 22, 0, 3, 5, 7, 4, 6, 8, 1, 9, 11, 13, 10, 12, 14, 23, 2, 15, 17, 19, 16, 18, 20]
    if use_metrics:
        idx = [idx + 1 if idx >= metrics_arg_index else idx for idx in idx]
    return (
        _bind_header
        + f"""\
def {_bind_func_name}(device, sdfg_argtypes, args, sdfg_call_args, offset_provider):
    (
        args_0,
        args_1,
        args_2,
        args_3,
        args_4,
        args_5,
    ) = args
    (
        args_0_0,
        args_0_1,
    ) = args_0
    sdfg_call_args[{idx[0]}] = ctypes.c_int(args_0_0)
    (
        args_0_1_0,
        args_0_1_1,
        args_0_1_2,
    ) = args_0_1
    sdfg_call_args[{idx[1]}] = ctypes.c_int(args_0_1_0)
    sdfg_call_args[{idx[2]}].value = args_0_1_1.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[3]}] = ctypes.c_int(args_0_1_1.domain.ranges[0].start)
    sdfg_call_args[{idx[4]}] = ctypes.c_int(args_0_1_1.domain.ranges[1].start)
    sdfg_call_args[{idx[5]}] = ctypes.c_int(args_0_1_1.domain.ranges[2].start)
    sdfg_call_args[{idx[6]}] = ctypes.c_int(args_0_1_1.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[7]}] = ctypes.c_int(args_0_1_1.__gt_buffer_info__.elem_strides[1])
    sdfg_call_args[{idx[8]}] = ctypes.c_int(args_0_1_1.__gt_buffer_info__.elem_strides[2])
    (
        args_1_0,
        args_1_1,
    ) = args_1
    (args_1_0_0,) = args_1_0
    sdfg_call_args[{idx[9]}].value = args_1_0_0.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[10]}] = ctypes.c_int(args_1_0_0.domain.ranges[0].start)
    sdfg_call_args[{idx[11]}] = ctypes.c_int(args_1_0_0.domain.ranges[1].start)
    sdfg_call_args[{idx[12]}] = ctypes.c_int(args_1_0_0.domain.ranges[2].start)
    sdfg_call_args[{idx[13]}] = ctypes.c_int(args_1_0_0.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[14]}] = ctypes.c_int(args_1_0_0.__gt_buffer_info__.elem_strides[1])
    sdfg_call_args[{idx[15]}] = ctypes.c_int(args_1_0_0.__gt_buffer_info__.elem_strides[2])
    sdfg_call_args[{idx[16]}] = ctypes.c_int(args_1_1)
    sdfg_call_args[{idx[17]}].value = args_5.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[18]}] = ctypes.c_int(args_5.domain.ranges[0].start)
    sdfg_call_args[{idx[19]}] = ctypes.c_int(args_5.domain.ranges[1].start)
    sdfg_call_args[{idx[20]}] = ctypes.c_int(args_5.domain.ranges[2].start)
    sdfg_call_args[{idx[21]}] = ctypes.c_int(args_5.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[22]}] = ctypes.c_int(args_5.__gt_buffer_info__.elem_strides[1])
    sdfg_call_args[{idx[23]}] = ctypes.c_int(args_5.__gt_buffer_info__.elem_strides[2])
"""
    )


def _binding_source_cartesian_with_zero_origin(use_metrics: bool) -> str:
    # In this SDFG 'sdfg_call_args[2]' is used to collect the stencil compute time.
    # Note that the position of 'gt_compute_time' in the SDFG arguments list is
    # defined by dace, based on alphabetical order from index 0 ('a', 'b', 'gt_compute_time').
    metrics_arg_index = 2
    idx = [12, 13, 0, 3, 4, 5, 1, 6, 7, 8, 14, 2, 9, 10, 11]
    if use_metrics:
        idx = [idx + 1 if idx >= metrics_arg_index else idx for idx in idx]
    return (
        _bind_header
        + f"""\
def {_bind_func_name}(device, sdfg_argtypes, args, sdfg_call_args, offset_provider):
    (
        args_0,
        args_1,
        args_2,
        args_3,
        args_4,
        args_5,
    ) = args
    (
        args_0_0,
        args_0_1,
    ) = args_0
    sdfg_call_args[{idx[0]}] = ctypes.c_int(args_0_0)
    (
        args_0_1_0,
        args_0_1_1,
        args_0_1_2,
    ) = args_0_1
    sdfg_call_args[{idx[1]}] = ctypes.c_int(args_0_1_0)
    sdfg_call_args[{idx[2]}].value = args_0_1_1.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[3]}] = ctypes.c_int(args_0_1_1.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[4]}] = ctypes.c_int(args_0_1_1.__gt_buffer_info__.elem_strides[1])
    sdfg_call_args[{idx[5]}] = ctypes.c_int(args_0_1_1.__gt_buffer_info__.elem_strides[2])
    (
        args_1_0,
        args_1_1,
    ) = args_1
    (args_1_0_0,) = args_1_0
    sdfg_call_args[{idx[6]}].value = args_1_0_0.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[7]}] = ctypes.c_int(args_1_0_0.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[8]}] = ctypes.c_int(args_1_0_0.__gt_buffer_info__.elem_strides[1])
    sdfg_call_args[{idx[9]}] = ctypes.c_int(args_1_0_0.__gt_buffer_info__.elem_strides[2])
    sdfg_call_args[{idx[10]}] = ctypes.c_int(args_1_1)
    sdfg_call_args[{idx[11]}].value = args_5.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[12]}] = ctypes.c_int(args_5.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[13]}] = ctypes.c_int(args_5.__gt_buffer_info__.elem_strides[1])
    sdfg_call_args[{idx[14]}] = ctypes.c_int(args_5.__gt_buffer_info__.elem_strides[2])
"""
    )


# The generated binding names each table variable after the *mangled* offset key -- it has to be
# a valid identifier -- but looks the table up in the offset provider by the real, qualified tag.
_E2V_TABLE = f"table_{codegen_utils.codegen_name(E2VDim.tag)}"
_V2E_TABLE = f"table_{codegen_utils.codegen_name(V2EDim.tag)}"


def _binding_source_unstructured(use_metrics: bool) -> str:
    metrics_arg_index = 2
    idx = [0, 4, 5, 1, 6, 7, 8, 2, 10, 9, 3, 12, 11]
    if use_metrics:
        idx = [idx + 1 if idx >= metrics_arg_index else idx for idx in idx]
    return (
        _bind_header
        + f"""\
def {_bind_func_name}(device, sdfg_argtypes, args, sdfg_call_args, offset_provider):
    (
        args_0,
        args_1,
    ) = args
    sdfg_call_args[{idx[0]}].value = args_0.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[1]}] = ctypes.c_int(args_0.domain.ranges[0].start)
    sdfg_call_args[{idx[2]}] = ctypes.c_int(args_0.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[3]}].value = args_1.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[4]}] = ctypes.c_int(args_1.domain.ranges[0].start)
    sdfg_call_args[{idx[5]}] = ctypes.c_int(args_1.domain.ranges[0].stop)
    sdfg_call_args[{idx[6]}] = ctypes.c_int(args_1.__gt_buffer_info__.elem_strides[0])
    {_E2V_TABLE} = offset_provider["{E2VDim.tag}"]
    sdfg_call_args[{idx[7]}].value = {_E2V_TABLE}.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[8]}] = ctypes.c_int({_E2V_TABLE}.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[9]}] = ctypes.c_int({_E2V_TABLE}.__gt_buffer_info__.elem_strides[1])
    {_V2E_TABLE} = offset_provider["{V2EDim.tag}"]
    sdfg_call_args[{idx[10]}].value = {_V2E_TABLE}.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[11]}] = ctypes.c_int({_V2E_TABLE}.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[12]}] = ctypes.c_int({_V2E_TABLE}.__gt_buffer_info__.elem_strides[1])
"""
    )


def _binding_source_unstructured_with_zero_origin(use_metrics: bool) -> str:
    metrics_arg_index = 2
    idx = [0, 4, 1, 5, 6, 2, 8, 7, 3, 10, 9]
    if use_metrics:
        idx = [idx + 1 if idx >= metrics_arg_index else idx for idx in idx]
    return (
        _bind_header
        + f"""\
def {_bind_func_name}(device, sdfg_argtypes, args, sdfg_call_args, offset_provider):
    (
        args_0,
        args_1,
    ) = args
    sdfg_call_args[{idx[0]}].value = args_0.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[1]}] = ctypes.c_int(args_0.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[2]}].value = args_1.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[3]}] = ctypes.c_int(args_1.domain.ranges[0].stop)
    sdfg_call_args[{idx[4]}] = ctypes.c_int(args_1.__gt_buffer_info__.elem_strides[0])
    {_E2V_TABLE} = offset_provider["{E2VDim.tag}"]
    sdfg_call_args[{idx[5]}].value = {_E2V_TABLE}.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[6]}] = ctypes.c_int({_E2V_TABLE}.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[7]}] = ctypes.c_int({_E2V_TABLE}.__gt_buffer_info__.elem_strides[1])
    {_V2E_TABLE} = offset_provider["{V2EDim.tag}"]
    sdfg_call_args[{idx[8]}].value = {_V2E_TABLE}.__gt_buffer_info__.data_ptr
    sdfg_call_args[{idx[9]}] = ctypes.c_int({_V2E_TABLE}.__gt_buffer_info__.elem_strides[0])
    sdfg_call_args[{idx[10]}] = ctypes.c_int({_V2E_TABLE}.__gt_buffer_info__.elem_strides[1])
"""
    )


# The difference between the two bindings versions is that one uses field domain
# with zero origin, therefore the range-start symbols are not present in the SDFG.
assert _binding_source_cartesian_with_zero_origin != _binding_source_cartesian
assert _binding_source_unstructured_with_zero_origin != _binding_source_unstructured


_dace_compile_call = dace_workflow.compilation.DaCeCompiler.__call__


def mocked_compile_call(
    self,
    inp: artifacts.ExtensionSource[artifacts.SDFGCodeSpec, artifacts.PythonCodeSpec],
    binding_source_ref: str,
):
    assert len(inp.library_deps) == 0

    # ignore assert statements
    binding_source_pruned = "\n".join(
        line
        for line in inp.binding_source.source_code.splitlines()
        if not line.lstrip().startswith("assert")
    )
    # both sides go through the same formatter, so the comparison does not depend on where
    # the long (mangled) connectivity names happen to wrap
    assert formatting.format_python_source(
        binding_source_pruned
    ) == formatting.format_python_source(binding_source_ref)
    return _dace_compile_call(self, inp)


def mocked_compile_call_cartesian(
    self,
    inp: artifacts.ExtensionSource[artifacts.SDFGCodeSpec, artifacts.PythonCodeSpec],
    use_metrics: bool,
    use_zero_origin: bool,
):
    binding_ref_fun = (
        _binding_source_cartesian_with_zero_origin if use_zero_origin else _binding_source_cartesian
    )
    return mocked_compile_call(self, inp, binding_ref_fun(use_metrics))


def mocked_compile_call_unstructured(
    self,
    inp: artifacts.ExtensionSource[artifacts.SDFGCodeSpec, artifacts.PythonCodeSpec],
    use_metrics: bool,
    use_zero_origin: bool,
):
    binding_ref_fun = (
        _binding_source_unstructured_with_zero_origin
        if use_zero_origin
        else _binding_source_unstructured
    )
    return mocked_compile_call(self, inp, binding_ref_fun(use_metrics))


@pytest.mark.parametrize("use_metrics", [False, True], ids=["no_metrics", "use_metrics"])
@pytest.mark.parametrize(
    "use_zero_origin", [False, True], ids=["no_zero_origin", "use_zero_origin"]
)
def test_cartesian_bind_sdfg(use_metrics, use_zero_origin, monkeypatch):
    M, N, K = (30, 20, 10)

    @gtx.field_operator
    def testee_op(
        a: tuple[int32, tuple[int32, cases.IJKField, int32]], b: tuple[tuple[cases.IJKField], int32]
    ) -> cases.IJKField:
        return (
            a[0] + 2 * a[1][0] + 3 * a[1][1] + 4 * b[0][0] + 5 * b[1]
        )  # skip 'a[1][2]' on purpose to cover unused scalar args

    @gtx.program(enable_jit=False)
    def testee(
        a: tuple[int32, tuple[int32, cases.IJKField, int32]],
        b: tuple[tuple[cases.IJKField], int32],  # use 'b_0' to test tuple with single element
        M: int32,
        N: int32,
        K: int32,
        out: cases.IJKField,
    ):
        testee_op(a, b, out=out, domain={IDim: (1, M - 1), JDim: (2, N - 2), KDim: (3, K - 3)})

    # the expected bindings have symbolic strides, independent of the environment
    backend = dace_runner.make_dace_toolchain(
        dace_runner.DaCeConfig(use_backend_allocator_layout=False),
        translation=functools.partial(
            dace_runner.make_dace_translator,
            use_metrics=use_metrics,
            disable_field_origin_on_program_arguments=use_zero_origin,
        ),
    )
    monkeypatch.setattr(
        dace_workflow.compilation.DaCeCompiler,
        "__call__",
        functools.partialmethod(
            mocked_compile_call_cartesian, use_metrics=use_metrics, use_zero_origin=use_zero_origin
        ),
    )

    test_case = cases.Case.from_cartesian_grid_descriptor(
        cases_utils.simple_cartesian_grid(),
        backend=backend,
        allocator=backend,
    )

    sizes = {IDim: M, JDim: N, KDim: K}
    a = cases.allocate(test_case, testee, "a", sizes=sizes, strategy=cases.UniqueInitializer())()
    b = cases.allocate(test_case, testee, "b", sizes=sizes, strategy=cases.UniqueInitializer())()
    c = cases.allocate(test_case, testee, "out", sizes=sizes, strategy=cases.UniqueInitializer())()

    ref = c.asnumpy().copy()
    ref[1 : M - 1, 2 : N - 2, 3 : K - 3] = (
        a[0] + 2 * a[1][0] + 3 * a[1][1].asnumpy() + 4 * b[0][0].asnumpy() + 5 * b[1]
    )[1 : M - 1, 2 : N - 2, 3 : K - 3]

    static_args = {"M": [M], "N": [N], "K": [K]}
    program = (
        testee.with_grid_type(gtx_common.GridType.CARTESIAN)
        .with_backend(backend)
        .compile(offset_provider={}, **static_args)
    )
    program(a, b, out=c, M=M, N=N, K=K)
    assert np.all(c.asnumpy() == ref)


@pytest.mark.parametrize("use_metrics", [False, True], ids=["no_metrics", "use_metrics"])
@pytest.mark.parametrize(
    "use_zero_origin", [False, True], ids=["no_zero_origin", "use_zero_origin"]
)
def test_unstructured_bind_sdfg(use_metrics, use_zero_origin, monkeypatch):
    @gtx.field_operator
    def testee_op(a: cases.VField) -> cases.VField:
        tmp = neighbor_sum(a(E2V), axis=E2VDim)
        tmp_2 = neighbor_sum(tmp(V2E), axis=V2EDim)
        return tmp_2

    @gtx.program(enable_jit=False)
    def testee(a: cases.VField, b: cases.VField):
        testee_op(a, out=b)

    # the expected bindings have symbolic strides, independent of the environment
    backend = dace_runner.make_dace_toolchain(
        dace_runner.DaCeConfig(use_backend_allocator_layout=False),
        translation=functools.partial(
            dace_runner.make_dace_translator,
            use_metrics=use_metrics,
            disable_field_origin_on_program_arguments=use_zero_origin,
        ),
    )
    monkeypatch.setattr(
        dace_workflow.compilation.DaCeCompiler,
        "__call__",
        functools.partialmethod(
            mocked_compile_call_unstructured,
            use_metrics=use_metrics,
            use_zero_origin=use_zero_origin,
        ),
    )

    SIMPLE_MESH = cases_utils.simple_mesh(None)
    offset_provider = SIMPLE_MESH.offset_provider

    test_case = cases.Case.from_mesh_descriptor(SIMPLE_MESH, backend=backend, allocator=backend)

    a = cases.allocate(test_case, testee, "a")()
    b = cases.allocate(test_case, testee, "b")()

    ref = np.sum(
        np.sum(a.asnumpy()[offset_provider[E2VDim.tag].asnumpy()], axis=1, initial=0)[
            offset_provider[V2EDim.tag].asnumpy()
        ],
        axis=1,
    )

    static_args = {}
    program = (
        testee.with_grid_type(gtx_common.GridType.UNSTRUCTURED)
        .with_backend(backend)
        .compile(offset_provider=offset_provider, **static_args)
    )
    program(a, b, offset_provider=offset_provider)
    assert np.all(b.asnumpy() == ref)


def _sdfg_arglist_with_connectivity(
    conn_name: str, source_stride: Any = None
) -> dict[str, dace.data.Data]:
    sdfg = dace.SDFG("connectivity_arg")
    sdfg.add_array(
        conn_name,
        (dace.symbol("n", dace.int32), 4),
        dace.int32,
        strides=(dace.symbol("s0") if source_stride is None else source_stride, dace.symbol("s1")),
    )
    return sdfg.arglist()


def test_parse_gt_connectivities_constant_stride():
    """The fast call checks the constant stride of a connectivity table, naming it."""
    arglist = _sdfg_arglist_with_connectivity(
        gtx_dace_args.connectivity_identifier("V2E"), source_stride=1
    )
    code = codegen.TextBlock()

    dace_bindings._parse_gt_connectivities(code, arglist, connectivity_keys=("V2E",))

    assert "if table_V2E.__gt_buffer_info__.elem_strides[0] != 1:" in code.text
    assert "in dimension 0 of 'connectivity V2E'" in code.text


def test_parse_gt_connectivities_looks_tables_up_by_key():
    # the binding looks the table up by the offset-provider key given by the translation
    arglist = _sdfg_arglist_with_connectivity(gtx_dace_args.connectivity_identifier(V2EDim.tag))
    code = codegen.TextBlock()

    dace_bindings._parse_gt_connectivities(
        code, arglist, connectivity_keys=(E2VDim.tag, V2EDim.tag)
    )

    assert f'{_V2E_TABLE} = offset_provider["{V2EDim.tag}"]' in code.text
    assert E2VDim.tag not in code.text


def test_constant_stride_mismatch_raises():
    # The check must not be an `assert`, which `python -O` would remove.
    sdfg = dace.SDFG("constant_stride_arg")
    sdfg.add_array("a", (dace.symbol("n", dace.int32),), dace.float64, strides=(1,))
    arglist = sdfg.arglist()
    code = codegen.TextBlock()

    dace_bindings._update_sdfg_array_strides(
        code=code, sdfg_arglist=arglist, arg="arg", sdfg_arg_desc=arglist["a"], arg_label="a"
    )

    assert not any(line.lstrip().startswith("assert") for line in code.lines)
    namespace: dict = {}
    exec("def update(arg):\n" + textwrap.indent(code.text, "    "), namespace)

    def make_arg(stride: int) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            __gt_buffer_info__=types.SimpleNamespace(elem_strides=(stride,))
        )

    namespace["update"](make_arg(1))
    with pytest.raises(
        RuntimeError, match="Array stride mismatch in dimension 0 of 'a': expected 1, got 2"
    ):
        namespace["update"](make_arg(2))


def test_parse_gt_connectivities_missing_key():
    arglist = _sdfg_arglist_with_connectivity(gtx_dace_args.connectivity_identifier(V2EDim.tag))

    with pytest.raises(ValueError, match="No offset-provider key for connectivity argument"):
        dace_bindings._parse_gt_connectivities(
            codegen.TextBlock(), arglist, connectivity_keys=(E2VDim.tag,)
        )
