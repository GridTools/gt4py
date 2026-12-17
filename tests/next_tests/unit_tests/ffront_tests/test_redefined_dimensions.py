# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Reloading a module that declares dimensions gives equal dimension classes.

A notebook cell re-run declares a dimension again with the same kind, so the declaration has the
tag, kind and axis flag of the existing class and compares equal to it. A field built before the
re-run therefore works with a program declared after it. The dimensions come from another
module, `_redefinable_dims`, which is reloaded (the "re-run") after the field was built.
"""

import importlib

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import common

from . import _redefinable_dims as dims


# --- the first run
_NAMES = ("IDim", "KDim", "Vertex", "V2EDim")
first_classes = {name: getattr(dims, name) for name in _NAMES}
first_i = gtx.as_field([first_classes["IDim"]], np.ones(4))
first_i_half = first_classes["IDim"].staggered

# --- the re-run: the same dimensions; everything below is declared on its classes
dims = importlib.reload(dims)
IDim = dims.IDim


@gtx.field_operator
def fop(x: gtx.Field[gtx.Dims[IDim], gtx.float64]) -> gtx.Field[gtx.Dims[IDim], gtx.float64]:
    return x + 1.0


@gtx.program
def prog(x: gtx.Field[gtx.Dims[IDim], gtx.float64], y: gtx.Field[gtx.Dims[IDim], gtx.float64]):
    fop(x, out=y)


def test_reload_gives_equal_classes():
    for name, first_class in first_classes.items():
        assert getattr(dims, name) == first_class
        assert getattr(dims, name) is not first_class
    assert IDim.staggered == first_i_half
    assert IDim.staggered is not first_i_half
    assert first_i.domain.dims == (IDim,)


@pytest.mark.parametrize(
    "backend", [None, gtx.itir_python, gtx.gtfn_cpu], ids=["embedded", "roundtrip", "gtfn_cpu"]
)
def test_program(backend):
    out = gtx.as_field([IDim], np.zeros(4))
    prog.with_backend(backend)(first_i, out, offset_provider={})
    assert np.allclose(out.asnumpy(), 2.0)


@pytest.mark.parametrize("backend", [gtx.itir_python, gtx.gtfn_cpu])
def test_function_local_dimension(backend):
    class Local(gtx.CartesianDimension): ...

    @gtx.field_operator
    def increment(x: gtx.Field[gtx.Dims[Local], gtx.float64]):
        return x + 1.0

    inp = gtx.as_field([Local], np.arange(3.0))
    out = gtx.zeros({Local: 3})
    increment.with_backend(backend)(inp, out=out, offset_provider={})
    assert np.allclose(out.asnumpy(), np.arange(1.0, 4.0))
