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
interactive `__main__` (a notebook). The IR, the argument types and the runtime offset provider hold
dimension classes, which are pickled by their tag, kind and axis flag, not by name.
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
from gt4py.next.iterator import ir as itir
from gt4py.next.otf import arguments, compilation_tasks, runners


def _notebook_dim(name: str, base: type, **kwargs) -> type[gtx.Dimension]:
    # As if declared in a notebook cell: module `__main__`, which a spawn worker cannot import.
    return common.DimensionMeta(
        name, (base,), {"__module__": "__main__", "__qualname__": name}, **kwargs
    )


NbIDim = _notebook_dim("NbIDim", gtx.CartesianDimension)
NbKDim = _notebook_dim("NbKDim", gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL)
NbVertex = _notebook_dim("NbVertex", gtx.Dimension)
NbEdge = _notebook_dim("NbEdge", gtx.Dimension)
NbV2EDim = _notebook_dim("NbV2EDim", gtx.Dimension, kind=gtx.DimensionKind.LOCAL)
NbKHalfDim = common.Staggered[NbKDim]

NbV2E = gtx.FieldOffset("NbV2E", source=NbEdge, target=(NbVertex, NbV2EDim))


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


def _names_loaded_from_main(obj: object) -> list[str]:
    """The names that unpickling `obj` looks up in `__main__`, which a spawn worker cannot."""
    found: list[str] = []

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module == "__main__":
                found.append(name)
            return super().find_class(module, name)

    _Unpickler(io.BytesIO(pickle.dumps(obj))).load()
    return found


def _ir_dimensions(program: itir.Program) -> set[type[gtx.Dimension]]:
    return program.walk_values().if_isinstance(itir.AxisLiteral).getattr("dim").to_set()


def _shipped(program, *args, offset_provider):
    task = compilation_tasks.make_compilation_task(
        gtx.gtfn_cpu,
        program.definition_stage,
        arguments.CompileTimeArgs.from_concrete(*args, offset_provider=offset_provider),
    )
    return task.executor, task.compilable


def test_cartesian_task_looks_up_no_dimension_by_name(interactive_main):
    a = gtx.zeros({NbIDim: 4, NbKDim: 3})
    executor, compilable = _shipped(cartesian_program, a, a, offset_provider={})

    assert {NbIDim, NbKDim, NbKHalfDim} <= _ir_dimensions(compilable.data)
    assert _names_loaded_from_main((executor, compilable)) == []


def _unstructured_args():
    e = gtx.zeros({NbEdge: 3})
    v = gtx.zeros({NbVertex: 2})
    v2e = gtx.as_connectivity(
        domain={NbVertex: 2, NbV2EDim: 1}, codomain=NbEdge, data=np.array([[0], [2]], np.int32)
    )
    return (e, v), {"NbV2E": v2e}


def test_unstructured_task_looks_up_no_dimension_by_name(interactive_main):
    """
    The runtime offset provider is shipped too (`CompileTimeArgs.offset_provider`, needed by the
    worker-side ITIR passes for domain sizes and `prune_empty_concat_where`), with the dimension
    classes of its connectivities.
    """
    args, offset_provider = _unstructured_args()
    executor, compilable = _shipped(unstructured_program, *args, offset_provider=offset_provider)

    assert {NbVertex} <= _ir_dimensions(compilable.data)
    assert _names_loaded_from_main((executor, compilable)) == []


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
    """A task with a connectivity over notebook dimensions is compiled in the worker."""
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


class Vertex(gtx.Dimension): ...
class Edge(gtx.Dimension): ...
class E2VDim(gtx.Dimension, kind=gtx.DimensionKind.LOCAL): ...
class KDim(gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL): ...


E2V = gtx.FieldOffset(E2VDim.tag, source=Vertex, target=(Edge, E2VDim))


@gtx.field_operator(backend=gtx.gtfn_cpu)
def first_vertex(v: gtx.Field[gtx.Dims[Vertex], gtx.float64]) -> gtx.Field[gtx.Dims[Edge], gtx.float64]:
    return v(E2V[0])


def describe():
    dims = (Vertex, E2VDim, common.Staggered[KDim])
    return [(d, d.tag, fingerprinting.strict_fingerprinter(d)) for d in dims]


def identity(obj):
    return obj


if __name__ == "__main__":
    warnings.filterwarnings("error", message=".*in the calling thread.*")
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=context) as pool:
        assert pool.submit(describe).result() == describe()
        assert pool.submit(identity, common.Staggered[KDim]).result() is common.Staggered[KDim]

    e2v = gtx.as_connectivity([Edge, E2VDim], Vertex, np.array([[1, 0], [2, 1]], np.int32))
    out = gtx.zeros({Edge: 2})
    first_vertex(gtx.as_field([Vertex], np.arange(3.0)), out=out, offset_provider={E2VDim.tag: e2v})
    assert out.asnumpy().tolist() == [1.0, 2.0]
"""


def test_dimensions_declared_in_a_script_compile_in_a_spawn_worker(tmp_path):
    """
    A spawn worker re-imports a script's `__main__` as `__mp_main__`: its dimensions are the same.

    The classes the parent sends are the classes the worker declares, and come back as themselves.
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
