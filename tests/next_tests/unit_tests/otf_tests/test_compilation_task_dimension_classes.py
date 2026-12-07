# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Compilation tasks over dimensions that a worker cannot import.

The `ProcessRunner` compiles in a spawn worker, which cannot import classes declared in an
interactive `__main__` (a notebook). Below the frontend, dimensions are `DimensionDefinition` values;
only the runtime offset provider still holds classes, and the runner ships those as their definitions.
"""

import io
import os
import pickle
import subprocess
import sys
import types
import warnings

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import common
from gt4py.next.otf import arguments, compilation_tasks, runners


def _notebook_dim(name: str, base: type, **kwargs) -> gtx.Dimension:
    # As if declared in a notebook cell: module `__main__`, which a spawn worker cannot import.
    return common.DimensionMeta(
        name, (base,), {"__module__": "__main__", "__qualname__": name, "__slots__": ()}, **kwargs
    )


NbIDim = _notebook_dim("NbIDim", gtx.CartesianAxisIndex)
NbKDim = _notebook_dim("NbKDim", gtx.CartesianAxisIndex, kind=gtx.DimensionKind.VERTICAL)
NbVertex = _notebook_dim("NbVertex", gtx.DimensionIndex)
NbEdge = _notebook_dim("NbEdge", gtx.DimensionIndex)
NbV2EDim = _notebook_dim("NbV2EDim", gtx.DimensionIndex, kind=gtx.DimensionKind.LOCAL)
NbKHalfDim = common.Staggered[NbKDim]

# a declaration adopting `NbV2EDim`, so named by its own tag
NbV2E = types.new_class(
    "NbV2E",
    (gtx.NeighborConnectivity[NbVertex, NbEdge],),
    exec_body=lambda ns: ns.update(
        {"__module__": "__main__", "__qualname__": "NbV2E", "Local": NbV2EDim}
    ),
)


@gtx.field_operator
def _cartesian_shift(
    a: gtx.Field[gtx.Dims[NbIDim, NbKDim], gtx.float64],
) -> gtx.Field[gtx.Dims[NbIDim, NbKDim], gtx.float64]:
    return a(NbIDim + 1) + a(NbKHalfDim + 0.5)(NbKDim - 0.5)


@gtx.program
def cartesian_program(
    a: gtx.Field[gtx.Dims[NbIDim, NbKDim], gtx.float64],
    out: gtx.Field[gtx.Dims[NbIDim, NbKDim], gtx.float64],
):
    _cartesian_shift(a, out=out, domain={NbIDim: (0, 4), NbKDim: (0, 3)})


@gtx.field_operator
def _neighbor_shift(
    e: gtx.Field[gtx.Dims[NbEdge], gtx.float64],
) -> gtx.Field[gtx.Dims[NbVertex], gtx.float64]:
    return e(NbV2E[0])


@gtx.program
def unstructured_program(
    e: gtx.Field[gtx.Dims[NbEdge], gtx.float64],
    out: gtx.Field[gtx.Dims[NbVertex], gtx.float64],
):
    _neighbor_shift(e, out=out)


@pytest.fixture
def interactive_main(monkeypatch):
    main = types.ModuleType("__main__")  # no `__file__`: a notebook / REPL `__main__`
    for dim in (NbIDim, NbKDim, NbVertex, NbEdge, NbV2EDim):
        setattr(main, dim.__qualname__, dim)
    monkeypatch.setitem(sys.modules, "__main__", main)
    return main


def _main_dimensions_referenced(obj: object) -> list[str]:
    found: list[str] = []

    class _Scanner(pickle.Pickler):
        def reducer_override(self, o: object):
            if isinstance(o, common.DimensionMeta) and o.__module__ == "__main__":
                found.append(o.__qualname__)
            return NotImplemented

    _Scanner(io.BytesIO()).dump(obj)
    return found


def _shipped(program, *args, offset_provider):
    task = compilation_tasks.make_compilation_task(
        gtx.gtfn_cpu,
        program.definition_stage,
        arguments.CompileTimeArgs.from_concrete(*args, offset_provider=offset_provider),
    )
    return task.executor, task.compilable


def test_cartesian_task_references_no_dimension_class(interactive_main):
    a = gtx.zeros({NbIDim: 4, NbKDim: 3})
    shipped = _shipped(cartesian_program, a, a, offset_provider={})

    assert _main_dimensions_referenced(shipped) == []
    assert runners._dumps_for_worker(shipped)[1] is None


def _unstructured_args():
    e = gtx.zeros({NbEdge: 3})
    v = gtx.zeros({NbVertex: 2})
    v2e = gtx.as_connectivity(
        domain={NbVertex: 2, NbV2EDim: 1}, codomain=NbEdge, data=np.array([[0], [2]], np.int32)
    )
    return (e, v), {NbV2E.offset_tag: v2e}  # tag-keyed, as `CompileTimeArgs` takes it


def test_unstructured_task_ships_connectivity_dimensions_as_definitions(interactive_main):
    """
    The runtime offset provider is still shipped (`CompileTimeArgs.offset_provider`, needed by
    the worker-side ITIR passes for domain sizes and `prune_empty_concat_where`), and a
    connectivity's `domain` and `codomain` are dimension classes: they go as their definitions.
    """
    args, offset_provider = _unstructured_args()
    executor, compilable = _shipped(unstructured_program, *args, offset_provider=offset_provider)

    assert _main_dimensions_referenced(compilable.data) == []  # the IR is self-contained
    assert _main_dimensions_referenced(compilable.args.args) == []  # so are the arg types
    assert sorted(set(_main_dimensions_referenced(compilable.args.offset_provider))) == [
        "NbEdge",
        "NbV2EDim",
        "NbVertex",
    ]
    blob, main_class = runners._dumps_for_worker((executor, compilable))
    assert main_class is None

    # unpickled where `__main__` does not have them, as in a worker: stand-ins, same definitions
    monkeypatch_main = types.ModuleType("__main__")
    sys.modules["__main__"], saved = monkeypatch_main, sys.modules["__main__"]
    try:
        _, shipped_compilable = pickle.loads(blob)
    finally:
        sys.modules["__main__"] = saved
    connectivity = shipped_compilable.args.offset_provider[NbV2E.offset_tag]
    assert connectivity.domain.dims[0] is not NbVertex
    assert [common.dimension_definition(d) for d in connectivity.domain.dims] == [
        common.dimension_definition(NbVertex),
        common.dimension_definition(NbV2EDim),
    ]


def test_cartesian_task_compiles_in_a_spawn_worker(interactive_main, tmp_path):
    """The real thing: a spawn worker, which cannot import `__main__`, unpickles and compiles."""
    a = gtx.zeros({NbIDim: 4, NbKDim: 3})
    task = compilation_tasks.make_compilation_task(
        gtx.gtfn_cpu,
        cartesian_program.definition_stage,
        arguments.CompileTimeArgs.from_concrete(a, a, offset_provider={}),
    )
    runner = runners.ProcessRunner(max_workers=1, shared_session_cache_dir=str(tmp_path))
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*in the calling thread.*")
            future = runner.submit(task)  # no fallback to the calling thread
        artifact = future.result(timeout=600)
    finally:
        runner.shutdown(wait=True)
    assert artifact is not None
    assert callable(gtx.gtfn_cpu.load_artifact(artifact))


def test_unstructured_task_compiles_in_a_spawn_worker(interactive_main, tmp_path):
    """A connectivity over notebook dimensions no longer keeps the task in the calling thread."""
    args, offset_provider = _unstructured_args()
    task = compilation_tasks.make_compilation_task(
        gtx.gtfn_cpu,
        unstructured_program.definition_stage,
        arguments.CompileTimeArgs.from_concrete(*args, offset_provider=offset_provider),
    )
    runner = runners.ProcessRunner(max_workers=1, shared_session_cache_dir=str(tmp_path))
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*in the calling thread.*")
            future = runner.submit(task)  # no fallback to the calling thread
        artifact = future.result(timeout=600)
    finally:
        runner.shutdown(wait=True)
    assert callable(gtx.gtfn_cpu.load_artifact(artifact))


_GUARDED_SCRIPT = """
import concurrent.futures
import multiprocessing
import warnings

import numpy as np

import gt4py.next as gtx
from gt4py.next import common, fingerprinting


class Vertex(gtx.DimensionIndex): ...
class Edge(gtx.DimensionIndex): ...
class KDim(gtx.CartesianAxisIndex, kind=gtx.DimensionKind.VERTICAL): ...


class E2V(gtx.NeighborConnectivity[Edge, Vertex]):
    class Local(gtx.LocalDimensionIndex): ...


E2VDim = E2V.Local


@gtx.field_operator(backend=gtx.gtfn_cpu)
def first_vertex(v: gtx.Field[gtx.Dims[Vertex], gtx.float64]) -> gtx.Field[gtx.Dims[Edge], gtx.float64]:
    return v(E2V[0])


def describe():
    dims = (Vertex, E2VDim, common.Staggered[KDim])
    return [(common.dimension_definition(d), fingerprinting.strict_fingerprinter(d)) for d in dims]


if __name__ == "__main__":
    warnings.filterwarnings("error", message=".*in the calling thread.*")
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=context) as pool:
        assert pool.submit(describe).result() == describe()
        assert pool.submit(common.dimension_definition, Vertex).result() is common.dimension_definition(Vertex)

    e2v = gtx.as_connectivity([Edge, E2VDim], Vertex, np.array([[1, 0], [2, 1]], np.int32))
    out = gtx.zeros({Edge: 2})
    first_vertex(gtx.as_field([Vertex], np.arange(3.0)), out=out, offset_provider={E2V: e2v})
    assert out.asnumpy().tolist() == [1.0, 2.0]
"""


def test_dimensions_declared_in_a_script_compile_in_a_spawn_worker(tmp_path):
    """
    A spawn worker re-imports a script's `__main__` as `__mp_main__`: its dimensions are the same.

    The IR holds definitions made in the parent, the connectivity's classes are converted in the worker.
    """
    script = tmp_path / "script.py"
    script.write_text(_GUARDED_SCRIPT)
    result = subprocess.run(
        [sys.executable, str(script)],
        env=os.environ
        | {"GT4PY_BUILD_JOBS_MODE": "process", "GT4PY_BUILD_CACHE_DIR": str(tmp_path / "cache")},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
