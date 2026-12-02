# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy

from gt4py._core import definitions as gtx_definitions, filecache
import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next.iterator import builtins, ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next import common, fingerprinting
from gt4py.next.otf import arguments, artifacts, stages
from gt4py.next.program_processors.codegens.gtfn import gtfn_module
from gt4py.next.program_processors.runners import gtfn
from gt4py.next.type_system import type_translation
from gt4py.next import custom_layout_allocators as next_allocators

from next_tests.integration_tests import cases
from next_tests.integration_tests.cases import cartesian_case, cartesian_case_no_backend
from next_tests.integration_tests.cases_utils import (
    KDim,
    exec_alloc_descriptor,
)


class IDim(gtx.CartesianAxisIndex): ...


@pytest.fixture
def program_example():
    params = [gtx.as_field([IDim], np.empty((1,), dtype=np.float32)), np.float32(3.14)]
    param_types = [type_translation.from_value(param) for param in params]

    domain = itir.FunCall(
        fun=itir.SymRef(id="cartesian_domain"),
        args=[
            itir.FunCall(
                fun=itir.SymRef(id="named_range"),
                args=[
                    itir.AxisLiteral(dim=IDim),
                    im.literal("0", builtins.INTEGER_INDEX_BUILTIN),
                    im.literal("10", builtins.INTEGER_INDEX_BUILTIN),
                ],
            )
        ],
    )
    program = itir.Program(
        id="example",
        params=[im.sym(name, type_) for name, type_ in zip(("buf", "sc"), param_types)],
        function_definitions=[
            itir.FunctionDefinition(
                id="stencil",
                params=[itir.Sym(id="buf"), itir.Sym(id="sc")],
                expr=im.literal("1", "float32"),
            )
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.as_fieldop(itir.SymRef(id="stencil"), domain)(
                    itir.SymRef(id="buf"), itir.SymRef(id="sc")
                ),
                domain=domain,
                target=itir.SymRef(id="buf"),
            )
        ],
    )
    return program, params


def test_codegen(program_example):
    fencil, parameters = program_example
    module = gtfn_module.translate_program_cpu(
        stages.CompilableProgramDef(
            data=fencil,
            args=arguments.CompileTimeArgs.from_concrete(*parameters, **{"offset_provider": {}}),
        )
    )
    assert module.entry_point.name == fencil.id
    assert any(d.name == "gridtools_cpu" for d in module.library_deps)
    assert isinstance(module.code_spec, artifacts.CPPCodeSpec)


def test_hash_and_diskcache(program_example, tmp_path):
    fencil, parameters = program_example
    compilable_program = stages.CompilableProgramDef(
        data=fencil,
        args=arguments.CompileTimeArgs.from_concrete(*parameters, **{"offset_provider": {}}),
    )
    hash = fingerprinting.strict_fingerprinter(compilable_program)

    cache = filecache.FileCache(tmp_path)
    cache[hash] = compilable_program

    # check content of cash file
    reopened_cache = filecache.FileCache(tmp_path)
    assert hash in reopened_cache
    compilable_program_from_cache = reopened_cache[hash]
    assert compilable_program == compilable_program_from_cache
    del reopened_cache[hash]  # delete data

    # hash creation is deterministic
    assert hash == fingerprinting.strict_fingerprinter(compilable_program)
    assert hash == fingerprinting.strict_fingerprinter(compilable_program_from_cache)

    # hash is different if program changes
    altered_program_id = copy.deepcopy(compilable_program)
    altered_program_id.data.id = "example2"
    assert fingerprinting.strict_fingerprinter(
        compilable_program
    ) != fingerprinting.strict_fingerprinter(altered_program_id)

    altered_program_offset_provider = copy.deepcopy(compilable_program)
    object.__setattr__(altered_program_offset_provider.args, "offset_provider", {"Koff": KDim})
    assert fingerprinting.strict_fingerprinter(
        compilable_program
    ) != fingerprinting.strict_fingerprinter(altered_program_offset_provider)

    altered_program_column_axis = copy.deepcopy(compilable_program)
    object.__setattr__(altered_program_column_axis.args, "column_axis", KDim)
    assert fingerprinting.strict_fingerprinter(
        compilable_program
    ) != fingerprinting.strict_fingerprinter(altered_program_column_axis)


def test_gtfn_file_cache(program_example):
    fencil, parameters = program_example
    compilable_program = stages.CompilableProgramDef(
        data=fencil,
        args=arguments.CompileTimeArgs.from_concrete(*parameters, **{"offset_provider": {}}),
    )
    cached_gtfn_translation_step = gtfn.make_gtfn_compile_workflow(
        gtfn.GTFNConfig(cached_translation=True)
    ).translation

    bare_gtfn_translation_step = gtfn.make_gtfn_compile_workflow(
        gtfn.GTFNConfig(cached_translation=False)
    ).translation

    cache_key = cached_gtfn_translation_step.cache_key(compilable_program)

    # ensure the actual cached step in the backend generates the cache item for the test
    if cache_key in (translation_cache := cached_gtfn_translation_step.cache):
        del translation_cache[cache_key]
    cached_gtfn_translation_step(compilable_program)
    assert bare_gtfn_translation_step(compilable_program) == cached_gtfn_translation_step(
        compilable_program
    )

    assert cache_key in cached_gtfn_translation_step.cache
    assert (
        bare_gtfn_translation_step(compilable_program)
        == cached_gtfn_translation_step.cache[cache_key]
    )


def test_connectivity_parameters_differing_in_case_are_distinct():
    vertex = common.DimensionRef("mesh", "Vertex", "horizontal", "other")
    edge = common.DimensionRef("mesh", "Edge", "horizontal", "other")
    offset_provider_type = {
        f"{module}:V2EDim": common.NeighborConnectivityType(
            domain=(vertex, common.DimensionRef(module, "V2EDim", "local", "local")),
            codomain=edge,
            skip_value=None,
            dtype=gtx_definitions.dtype(np.int32),
            max_neighbors=2,
        )
        for module in ("meshA", "mesha")
    }

    translation = gtfn_module.GTFNTranslationStep(device_type=gtx_definitions.DeviceType.CPU)
    parameters, _ = translation._process_connectivity_args(offset_provider_type)

    assert len({parameter.name for parameter in parameters}) == 2
