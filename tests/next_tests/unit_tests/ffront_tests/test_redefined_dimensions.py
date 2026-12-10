# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
A redefined dimension is the same dimension: arguments built before the redefinition still work.

A notebook cell re-run declares a dimension again with the same kind, so the declaration has the
`DimensionDefinition` of the existing class and returns that class. Arguments built before the
re-run are accepted by operators declared after it, in embedded and compiled mode alike. The
dimensions come from another module, `_redefinable_dims`, which is reloaded (the "re-run") after
the arguments of the first run were built.
"""

import dataclasses
import importlib

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import common

from . import _redefinable_dims as dims


# --- the first run: data built on the original classes
old = dims
old_classes = {name: getattr(old, name) for name in ("IDim", "KDim", "Vertex", "Edge", "V2EDim")}
old_i = gtx.as_field([old_classes["IDim"]], np.ones(4))
old_k = gtx.as_field([old_classes["KDim"]], np.ones(4))
old_i_half = gtx.as_field([common.Staggered[old_classes["IDim"]]], np.ones(4))

# --- the re-run: the same definitions, so the same classes; everything below is declared on them
dims = importlib.reload(dims)
IDim, KDim, Vertex, Edge, V2EDim = dims.IDim, dims.KDim, dims.Vertex, dims.Edge, dims.V2EDim
V2E = gtx.FieldOffset(V2EDim.tag, source=Edge, target=(Vertex, V2EDim))


def new_i():
    return gtx.as_field([IDim], np.zeros(4))


@gtx.field_operator
def fop(x: gtx.Field[gtx.Dims[IDim], gtx.float64]) -> gtx.Field[gtx.Dims[IDim], gtx.float64]:
    return x + 1.0


@gtx.program
def prog(x: gtx.Field[gtx.Dims[IDim], gtx.float64], y: gtx.Field[gtx.Dims[IDim], gtx.float64]):
    fop(x, out=y)


@gtx.field_operator
def list_form(x: gtx.Field[[IDim], gtx.float64]) -> gtx.Field[[IDim], gtx.float64]:
    return x


@gtx.scan_operator(axis=KDim, forward=True, init=0.0)
def cumsum(state: float, x: float) -> float:
    return state + x


@dataclasses.dataclass
class Pair:
    a: gtx.Field[gtx.Dims[IDim], gtx.float64]
    b: gtx.Field[gtx.Dims[IDim], gtx.float64]


@gtx.field_operator
def sum_pair(p: Pair) -> gtx.Field[gtx.Dims[IDim], gtx.float64]:
    return p.a + p.b


@gtx.program
def pair_prog(p: Pair, out: gtx.Field[gtx.Dims[IDim], gtx.float64]):
    sum_pair(p, out=out)


@gtx.field_operator
def staggered(
    x: gtx.Field[gtx.Dims[common.Staggered[IDim]], gtx.float64],
) -> gtx.Field[gtx.Dims[common.Staggered[IDim]], gtx.float64]:
    return x


@gtx.field_operator
def _first_neighbor(
    e: gtx.Field[gtx.Dims[Edge], gtx.float64],
) -> gtx.Field[gtx.Dims[Vertex], gtx.float64]:
    return e(V2E[0])


@gtx.program
def first_neighbor(
    e: gtx.Field[gtx.Dims[Edge], gtx.float64], out: gtx.Field[gtx.Dims[Vertex], gtx.float64]
):
    _first_neighbor(e, out=out)


BACKENDS = pytest.mark.parametrize(
    "backend", [None, gtx.itir_python], ids=["embedded", "roundtrip"]
)


def test_redefinition_is_the_same_dimension():
    for name, old_class in old_classes.items():
        assert getattr(dims, name) is old_class
    assert common.Staggered[old_classes["IDim"]] is common.Staggered[IDim]
    assert old_i.domain.dims == (IDim,)


@pytest.mark.parametrize(
    "backend", [None, gtx.itir_python, gtx.gtfn_cpu], ids=["embedded", "roundtrip", "gtfn_cpu"]
)
def test_program(backend):
    out = new_i()
    prog.with_backend(backend)(old_i, out, offset_provider={})
    assert np.allclose(out.asnumpy(), 2.0)


@BACKENDS
def test_field_operator(backend):
    out = new_i()
    fop.with_backend(backend)(old_i, out=out, offset_provider={})
    assert np.allclose(out.asnumpy(), 2.0)


@BACKENDS
def test_stale_output(backend):
    out = gtx.as_field([old_classes["IDim"]], np.zeros(4))
    fop.with_backend(backend)(gtx.as_field([IDim], np.ones(4)), out=out, offset_provider={})
    assert np.allclose(out.asnumpy(), 2.0)


@BACKENDS
def test_list_form_annotation(backend):
    out = new_i()
    list_form.with_backend(backend)(old_i, out=out, offset_provider={})
    assert np.allclose(out.asnumpy(), 1.0)


@BACKENDS
def test_scan_operator(backend):
    out = gtx.as_field([KDim], np.zeros(4))
    cumsum.with_backend(backend)(old_k, out=out, offset_provider={})
    assert np.allclose(out.asnumpy(), [1.0, 2.0, 3.0, 4.0])


@BACKENDS
def test_named_collection(backend):
    out = new_i()
    sum_pair.with_backend(backend)(Pair(old_i, new_i()), out=out, offset_provider={})
    assert np.allclose(out.asnumpy(), 1.0)
    pair_prog.with_backend(backend)(Pair(old_i, old_i), out, offset_provider={})
    assert np.allclose(out.asnumpy(), 2.0)


@BACKENDS
def test_staggered(backend):
    out = gtx.as_field([common.Staggered[IDim]], np.zeros(4))
    staggered.with_backend(backend)(old_i_half, out=out, offset_provider={})
    assert np.allclose(out.asnumpy(), 1.0)


@BACKENDS
@pytest.mark.parametrize("stale", ["Edge", "V2EDim"])
def test_connectivity(backend, stale):
    # only the codomain, or only the local dimension, of the table is the old class
    current = {"Edge": Edge, "V2EDim": V2EDim} | {stale: old_classes[stale]}
    e = gtx.as_field([Edge], np.arange(3.0))
    out = gtx.as_field([Vertex], np.zeros(2))
    v2e = gtx.as_connectivity(
        domain={Vertex: 2, current["V2EDim"]: 1},
        codomain=current["Edge"],
        data=np.array([[2], [0]], np.int32),
    )
    first_neighbor.with_backend(backend)(e, out, offset_provider={V2EDim.tag: v2e})
    assert np.allclose(out.asnumpy(), [2.0, 0.0])
