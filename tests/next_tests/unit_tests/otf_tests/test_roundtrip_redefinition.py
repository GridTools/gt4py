# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
The roundtrip backend after a notebook-style redefinition of a dimension.

The re-run returns the existing `KDim` class. A program loaded before the re-run and one loaded
after it both keep working, on fields built before or after it.
"""

import importlib
import sys
import textwrap

import numpy as np

import gt4py.next as gtx
from gt4py.next.program_processors.runners import roundtrip


_SOURCE = textwrap.dedent(
    """
    import gt4py.next as gtx


    class KDim(gtx.CartesianIndex, kind=gtx.DimensionKind.VERTICAL): ...


    @gtx.scan_operator(axis=KDim, forward=True, init=0.0)
    def cumsum(state: float, x: float) -> float:
        return state + x


    @gtx.program
    def prog(x: gtx.Field[gtx.Dims[KDim], float], out: gtx.Field[gtx.Dims[KDim], float]):
        cumsum(x, out=out)
    """
)


def _run(kdim, program) -> np.ndarray:
    x = gtx.as_field([kdim], np.ones(4))
    out = gtx.as_field([kdim], np.zeros(4))
    program(x, out, offset_provider={})
    return out.asnumpy()


def test_rerun_module_with_roundtrip(tmp_path, monkeypatch):
    (tmp_path / "nbmod_spike_scan.py").write_text(_SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "nbmod_spike_scan", raising=False)
    module = importlib.import_module("nbmod_spike_scan")
    first_kdim, first_prog = module.KDim, module.prog.with_backend(roundtrip.default)
    assert np.allclose(_run(first_kdim, first_prog), [1, 2, 3, 4])

    module = importlib.reload(module)  # the notebook re-run: same definition, so the same class
    assert module.KDim is first_kdim
    second_prog = module.prog.with_backend(roundtrip.default)
    assert np.allclose(_run(module.KDim, second_prog), [1, 2, 3, 4])
    # the program loaded in the first run is still alive, and the two programs can be mixed
    assert np.allclose(_run(first_kdim, first_prog), [1, 2, 3, 4])
    assert np.allclose(_run(first_kdim, second_prog), [1, 2, 3, 4])
    assert np.allclose(_run(module.KDim, first_prog), [1, 2, 3, 4])
