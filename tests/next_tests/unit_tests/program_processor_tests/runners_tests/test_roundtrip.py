# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import os

import pytest

from gt4py import next as gtx
from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.program_processors.runners import roundtrip


class D(gtx.CartesianDimension): ...


@pytest.mark.parametrize("debug_order", [(False, True), (True, False)])
def test_generate_source_ignores_debug_flag(debug_order, monkeypatch):
    monkeypatch.setattr(roundtrip, "_SOURCE_CACHE", {})
    domain = im.call("cartesian_domain")(im.named_range(itir.AxisLiteral(dim=D), 0, 1))
    program = itir.Program(
        id="testee",
        function_definitions=[],
        params=[itir.Sym(id="out")],
        declarations=[],
        body=[
            itir.SetAt(expr=im.as_fieldop("deref")(), domain=domain, target=itir.SymRef(id="out"))
        ],
    )
    transform_calls = []

    def transforms(ir, *, offset_provider):
        transform_calls.append(ir)
        return ir

    sources = [
        roundtrip._generate_source(
            program,
            debug=debug,
            use_embedded=True,
            offset_provider={},
            transforms=transforms,
        )
        for debug in debug_order
    ]

    assert sources[0] == sources[1]
    assert sources[0][1] == "testee"
    # The source is generated once and shared by both debug modes.
    assert len(transform_calls) == 1
    assert len(roundtrip._SOURCE_CACHE) == 1


@pytest.mark.parametrize("debug_order", [(False, True), (True, False)])
def test_load_module_caches_by_debug_flag(debug_order, monkeypatch):
    monkeypatch.setattr(roundtrip, "_MODULE_CACHE", {})
    source_code = "VALUE = 42\n"

    modules = {debug: roundtrip._load_module(source_code, debug) for debug in debug_order}
    try:
        assert modules[False] is not modules[True]
        assert modules[False].VALUE == modules[True].VALUE == 42
        # Only the debug module is backed by a real '.py' file.
        assert not hasattr(modules[False], "__file__")
        assert modules[True].__file__.endswith(".py")
        assert os.path.isfile(modules[True].__file__)

        for debug in debug_order:
            assert roundtrip._load_module(source_code, debug) is modules[debug]
    finally:
        os.remove(modules[True].__file__)


def _declare(module: str) -> type[common.Dimension]:
    """Declare a dimension `K` whose module does not need to exist."""
    namespace = {"__name__": module, "gtx": gtx}
    exec("class K(gtx.CartesianDimension): ...", namespace)
    return namespace["K"]


def test_program_on_dimensions_that_cannot_be_imported():
    k = _declare("not.importable")
    domain = im.domain(common.GridType.CARTESIAN, {k: (0, 2)})
    program = itir.Program(
        id="testee",
        function_definitions=[],
        params=[itir.Sym(id="out")],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.as_fieldop("deref", domain)(im.call("index")(itir.AxisLiteral(dim=k))),
                domain=domain,
                target=itir.SymRef(id="out"),
            )
        ],
    )
    source_code, entry_point_name = roundtrip._generate_source(
        program,
        debug=False,
        use_embedded=True,
        offset_provider={},
        transforms=lambda ir, *, offset_provider: ir,
    )
    artifact = roundtrip.RoundtripArtifact(
        source_code, entry_point_name, dispatch_backend=None, debug=False
    )
    out = gtx.zeros({k: (0, 2)}, dtype=gtx.int32)

    artifact.load()(out, offset_provider={})

    assert out.asnumpy().tolist() == [0, 1]


def test_offset_named_common_does_not_shadow_dimension_support():
    domain = im.domain(common.GridType.CARTESIAN, {D: (0, 1)})
    program = itir.Program(
        id="testee",
        function_definitions=[
            itir.FunctionDefinition(id="unused", params=[], expr=itir.OffsetLiteral(value="common"))
        ],
        params=[itir.Sym(id="out")],
        declarations=[],
        body=[itir.SetAt(expr=im.as_fieldop("deref")(), domain=domain, target=im.ref("out"))],
    )
    source_code, _ = roundtrip._generate_source(
        program,
        debug=False,
        use_embedded=True,
        offset_provider={},
        transforms=lambda ir, *, offset_provider: ir,
    )

    assert 'common = offset("common")' in source_code
    assert "from gt4py.next import common as _common" in source_code
    roundtrip._load_module(source_code, debug=False)
