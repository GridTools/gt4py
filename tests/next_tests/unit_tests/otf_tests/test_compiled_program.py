# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import dataclasses
import collections
import concurrent.futures
import contextvars
import gc
import multiprocessing
import pathlib
import traceback
import warnings
import weakref

import numpy as np
import pytest

from gt4py import eve, next as gtx
from gt4py.next import utils
from gt4py.next import errors, backend, broadcast, common
from gt4py.next.iterator.transforms.collapse_tuple import CollapseTuple
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py._core import definitions as core_defs
from gt4py.next.otf import arguments, compilation_tasks, compiled_program, runners, workflow
from gt4py.next import config, fingerprinting
from gt4py.next.otf.compilation import compiler as gtx_compiler
from gt4py.next.type_system import type_specifications as ts
from gt4py.next.iterator import ir as itir
from gt4py.next.program_processors.runners import gtfn
from gt4py.next.program_processors.codegens.gtfn import gtfn_module
from gt4py.next.iterator.ir_utils import domain_utils
from gt4py.next import neighbor_sum


def test_static_arg_from_enum():
    class SomeEnum(eve.IntEnum):
        FOO = 1

    static_arg = arguments.StaticArg(value=SomeEnum.FOO)
    assert static_arg.value == 1 and type(static_arg.value) is int


def test_static_arg_from_enum_tuple():
    class SomeEnum(eve.IntEnum):
        FOO = 1

    static_arg = arguments.StaticArg(value=(SomeEnum.FOO, SomeEnum.FOO))
    assert static_arg.value == (1, 1) and all(type(val) is int for val in static_arg.value)


def test_static_args_non_scalar_type():
    with pytest.raises(
        errors.DSLTypeError,
        match="only scalars.*can be static",
    ):
        static_arg = arguments.StaticArg(value=1)
        static_arg.validate(
            "foo", ts.FieldType(dims=[], dtype=ts.ScalarType(kind=ts.ScalarKind.INT32))
        )


def test_sanitize_static_args_wrong_type():
    with pytest.raises(
        errors.DSLTypeError,
        match="expected 'int32'.*has.*'int64'",
    ):
        static_arg = arguments.StaticArg(value=gtx.int64(1))
        static_arg.validate("foo", ts.ScalarType(kind=ts.ScalarKind.INT32))


TDim = gtx.Dimension("TDim")


@pytest.fixture
def testee_prog():
    @gtx.field_operator
    def fop(cond: bool):
        return broadcast(cond, (TDim,))

    @gtx.program(backend=gtfn.run_gtfn)
    def prog(
        cond: bool,
        out: gtx.Field[gtx.Dims[TDim], bool],
    ):
        fop(cond, out=out)

    return prog


def _verify_program_has_expected_true_value(program: itir.Program):
    assert isinstance(program.body[0], itir.SetAt)
    assert isinstance(program.body[0].expr, itir.FunCall)
    assert program.body[0].expr.fun == itir.SymRef(id="fop")
    assert isinstance(program.body[0].expr.args[0], itir.Literal)
    assert program.body[0].expr.args[0].value  # is True


def test_inlining_of_scalars_works(testee_prog):
    input_pair = workflow.ConcreteArtifact(
        data=testee_prog.definition_stage,
        args=arguments.CompileTimeArgs(
            args=list(testee_prog.past_stage.past_node.type.definition.pos_or_kw_args.values()),
            kwargs={},
            offset_provider={},
            argument_descriptor_contexts={
                arguments.StaticArg: {"cond": arguments.StaticArg(value=True)}
            },
        ),
    )

    transformed = backend.DEFAULT_TRANSFORMS(input_pair).data
    _verify_program_has_expected_true_value(transformed)


def test_inlining_of_scalar_works_integration(testee_prog):
    """
    Test that `.compile` replaces the scalar arg in the program.
    Unlike the previous test, this test uses a full backend and makes sure the replacement step is there.
    """
    # Note: this is more an integration test, but does not execute a program, like the other integration tests.

    hijacked_program = None

    @dataclasses.dataclass(frozen=True)
    class _NoOpArtifact:
        """A trivial CompilationArtifact that loads to a no-op callable."""

        def load(self):
            return lambda *args, **kwargs: None

    def pirate(program: workflow.ConcreteArtifact):
        # Replaces the gtfn otf_workflow: steals the compilable program, then
        # returns a dummy artifact whose materialization is a no-op callable.
        nonlocal hijacked_program
        hijacked_program = program
        return _NoOpArtifact()

    hacked_gtfn_backend = dataclasses.replace(
        gtfn.make_gtfn_toolchain(name_postfix="_custom"), executor=pirate
    )

    testee = testee_prog.with_backend(hacked_gtfn_backend).compile(cond=[True], offset_provider={})
    testee(
        cond=True,
        out=gtx.zeros(domain={TDim: 1}, dtype=bool),
        offset_provider={},
    )

    _verify_program_has_expected_true_value(hijacked_program.data)


def test_different_static_args_work_after_backend_change(testee_prog):
    prg1 = testee_prog.with_backend(gtfn.run_gtfn)
    prg2 = testee_prog.with_backend(gtfn.run_gtfn)

    # compile with static args
    prg1.compile(cond=[True], offset_provider={})

    # compile without static args
    prg2.compile(offset_provider={})


def test_different_static_args_work_after_static_params_change(testee_prog):
    testee_prog2 = testee_prog.with_compilation_options(static_params=["cond"])

    # compile without static args
    testee_prog.compile(offset_provider={})

    # compile with static args
    testee_prog2.compile(cond=[True], offset_provider={})


def test_different_static_args_break_same_prg_after_static_params_change(testee_prog):
    prg = testee_prog.with_compilation_options(static_params=[])

    # compile without static args
    prg.compile(offset_provider={})

    # compile with different static args
    with pytest.raises(
        ValueError,
        match="Argument descriptor StaticArg must be the same for all compiled programs",
    ):
        prg.compile(cond=[True], offset_provider={})


@dataclasses.dataclass
class _DeferredRunner:
    """A runner handing out futures that the test resolves by hand."""

    futures: list[concurrent.futures.Future] = dataclasses.field(default_factory=list)

    def submit(self, task):
        self.futures.append(concurrent.futures.Future())
        return self.futures[-1]

    def shutdown(self, wait: bool = True) -> None:
        pass


def _route_every_compilation_to(runner, monkeypatch) -> None:
    make_compilation_task = compiled_program.compilation_tasks.make_compilation_task

    def make_compilation_task_without_lookup(*args, **kwargs):
        # A build of the same program left in the cache by another test would
        # otherwise bypass the runner.
        return dataclasses.replace(make_compilation_task(*args, **kwargs), lookup=None)

    monkeypatch.setattr(
        compiled_program.compilation_tasks,
        "make_compilation_task",
        make_compilation_task_without_lookup,
    )
    monkeypatch.setattr(compiled_program.runners, "get_default_runner", lambda: runner)


@pytest.fixture
def deferred_runner(monkeypatch):
    runner = _DeferredRunner()
    _route_every_compilation_to(runner, monkeypatch)
    return runner


class _NoOpRunner:
    """A runner whose artifacts load to a no-op callable, i.e. nothing is really compiled."""

    class _Artifact:
        def load(self):
            return lambda *args, **kwargs: None

    def submit(self, task):
        future = concurrent.futures.Future()
        future.set_result(self._Artifact())
        return future

    def shutdown(self, wait: bool = True) -> None:
        pass


@pytest.fixture
def noop_runner(monkeypatch):
    runner = _NoOpRunner()
    _route_every_compilation_to(runner, monkeypatch)
    return runner


class _RecordingRunner:
    def __init__(self):
        self.tasks = []
        self.calls = []

    def submit(self, task):
        self.tasks.append(task)
        future = concurrent.futures.Future()
        future.set_result(self)
        return future

    def load(self):
        return lambda *args, **kwargs: self.calls.append(kwargs)

    def shutdown(self, wait: bool = True) -> None:
        pass


@pytest.mark.parametrize(
    "xp",
    [np, pytest.param(core_defs.cp, id="cupy", marks=pytest.mark.requires_gpu)],
    ids=lambda xp: getattr(xp, "__name__", "cupy"),
)
def test_variants_compile_against_shared_compile_time_connectivities(testee_prog, monkeypatch, xp):
    runner = _RecordingRunner()
    monkeypatch.setattr(compiled_program.runners, "get_default_runner", lambda: runner)
    LocalDim = gtx.Dimension("Local", kind=gtx.DimensionKind.LOCAL)
    table = np.array([[0, 1], [1, 0]], dtype=np.int32)
    conn = gtx.as_connectivity([TDim, LocalDim], TDim, xp.asarray(table))
    offset_provider = {"T2T": conn}

    testee_prog.compile(cond=[True, False], offset_provider=offset_provider)
    testee_prog(cond=True, out=gtx.zeros({TDim: 2}, dtype=bool), offset_provider=offset_provider)

    first, second = (task.compilable.args.offset_provider["T2T"] for task in runner.tasks)
    assert first is second
    assert type(first) is compilation_tasks._CompileTimeConnectivity
    assert np.array_equal(first.ndarray, table)
    (call,) = runner.calls
    assert call["offset_provider"]["T2T"] is conn


_LOADED_FINGERPRINTS: list[str] = []


@dataclasses.dataclass(frozen=True)
class _FingerprintArtifact:
    fingerprint: str

    def load(self):
        _LOADED_FINGERPRINTS.append(self.fingerprint)
        return lambda *args, **kwargs: None


@dataclasses.dataclass(frozen=True)
class _FingerprintingExecutor:
    def __call__(self, compilable):
        return _FingerprintArtifact(fingerprinting.strict_fingerprinter(compilable))


@pytest.mark.parametrize(
    "xp",
    [np, pytest.param(core_defs.cp, id="cupy", marks=pytest.mark.requires_gpu)],
    ids=lambda xp: getattr(xp, "__name__", "cupy"),
)
def test_compilable_fingerprint_is_independent_of_runner(testee_prog, monkeypatch, tmp_path, xp):
    LocalDim = gtx.Dimension("Local", kind=gtx.DimensionKind.LOCAL)
    table = np.array([[0, 1], [1, 0]], dtype=np.int32)
    offset_provider = {"T2T": gtx.as_connectivity([TDim, LocalDim], TDim, xp.asarray(table))}
    all_runners = [
        runners.SerialRunner(),
        runners.ThreadRunner(max_workers=1),
        runners.ProcessRunner(max_workers=1, shared_session_cache_dir=str(tmp_path)),
    ]
    _LOADED_FINGERPRINTS.clear()
    try:
        for i, runner in enumerate(all_runners):
            monkeypatch.setattr(compiled_program.runners, "get_default_runner", lambda: runner)
            fingerprinting_backend = backend.Backend(
                name=f"fingerprinting_{i}",
                executor=_FingerprintingExecutor(),
                allocator=None,
                transforms=gtfn.run_gtfn.transforms,
            )
            program = testee_prog.with_backend(fingerprinting_backend)
            program.compile(cond=[True], offset_provider=offset_provider)
            program(
                cond=True, out=gtx.zeros({TDim: 2}, dtype=bool), offset_provider=offset_provider
            )
    finally:
        for runner in all_runners:
            runner.shutdown(wait=True)

    assert len(_LOADED_FINGERPRINTS) == 3
    assert len(set(_LOADED_FINGERPRINTS)) == 1


def _translate(compilable) -> str:
    return "translated"


_PERSISTENT_CACHE_HITS: list[bool] = []


@dataclasses.dataclass(frozen=True)
class _LookupArtifact:
    hit: bool

    def load(self):
        _PERSISTENT_CACHE_HITS.append(self.hit)
        return lambda *args, **kwargs: None


@dataclasses.dataclass(frozen=True)
class _PersistentLookupExecutor:
    cache_dir: str

    def __call__(self, compilable):
        step = workflow.CachedStep.persistent(
            _translate,
            input_fingerprinter=fingerprinting.strict_fingerprinter,
            cache=self.cache_dir,
        )
        hit = step.cache_key(compilable) in step.cache
        step(compilable)
        return _LookupArtifact(hit)


@pytest.mark.parametrize(
    "xp",
    [np, pytest.param(core_defs.cp, id="cupy", marks=pytest.mark.requires_gpu)],
    ids=lambda xp: getattr(xp, "__name__", "cupy"),
)
def test_persistent_cache_filled_in_process_mode_hits_in_other_modes(
    testee_prog, monkeypatch, tmp_path, xp
):
    LocalDim = gtx.Dimension("Local", kind=gtx.DimensionKind.LOCAL)
    table = np.asfortranarray(np.array([[0, 1], [1, 0]], dtype=np.int32))
    offset_provider = {"T2T": gtx.as_connectivity([TDim, LocalDim], TDim, xp.asarray(table))}
    all_runners = [
        runners.ProcessRunner(max_workers=1, shared_session_cache_dir=str(tmp_path / "session")),
        runners.ThreadRunner(max_workers=1),
        runners.SerialRunner(),
    ]
    _PERSISTENT_CACHE_HITS.clear()
    try:
        for i, runner in enumerate(all_runners):
            monkeypatch.setattr(compiled_program.runners, "get_default_runner", lambda: runner)
            program = testee_prog.with_backend(
                backend.Backend(
                    name=f"persistent_{i}",
                    executor=_PersistentLookupExecutor(str(tmp_path / "translation_cache")),
                    allocator=None,
                    transforms=gtfn.run_gtfn.transforms,
                )
            )
            program.compile(cond=[True], offset_provider=offset_provider)
            program(
                cond=True, out=gtx.zeros({TDim: 2}, dtype=bool), offset_provider=offset_provider
            )
    finally:
        for runner in all_runners:
            runner.shutdown(wait=True)

    assert _PERSISTENT_CACHE_HITS == [False, True, True]


_TRANSLATED_SOURCES: list[str] = []


@dataclasses.dataclass(frozen=True)
class _SourceArtifact:
    source: str

    def load(self):
        _TRANSLATED_SOURCES.append(self.source)
        return lambda *args, **kwargs: None


@dataclasses.dataclass(frozen=True)
class _TranslatingExecutor:
    def __call__(self, compilable):
        translation = gtfn_module.GTFNTranslationStep(device_type=core_defs.DeviceType.CPU)
        return _SourceArtifact(translation(compilable).source_code)


@pytest.mark.parametrize(
    "xp",
    [np, pytest.param(core_defs.cp, id="cupy", marks=pytest.mark.requires_gpu)],
    ids=lambda xp: getattr(xp, "__name__", "cupy"),
)
def test_translation_against_compile_time_view_matches_runtime_tables(monkeypatch, xp):
    V = gtx.Dimension("V")
    E = gtx.Dimension("E")
    V2EDim = gtx.Dimension("V2E", kind=gtx.DimensionKind.LOCAL)
    E2VDim = gtx.Dimension("E2V", kind=gtx.DimensionKind.LOCAL)
    V2E = gtx.FieldOffset("V2E", source=E, target=(V, V2EDim))
    E2V = gtx.FieldOffset("E2V", source=V, target=(E, E2VDim))
    rng = np.random.default_rng(0)
    e2v = np.asfortranarray(rng.integers(0, 50, size=(80, 2)).astype(np.int32))
    v2e = np.asfortranarray(rng.integers(0, 80, size=(50, 4)).astype(np.int32))
    offset_provider = {
        "V2E": gtx.as_connectivity([V, V2EDim], E, xp.asarray(v2e)),
        "E2V": gtx.as_connectivity([E, E2VDim], V, xp.asarray(e2v)),
    }
    static_translations = []
    translate_statically = domain_utils._unstructured_translate_range_statically

    def counting_translate_statically(*args, **kwargs):
        static_translations.append(type(args[3]).__name__)
        return translate_statically(*args, **kwargs)

    monkeypatch.setattr(
        domain_utils, "_unstructured_translate_range_statically", counting_translate_statically
    )
    monkeypatch.setattr(compiled_program.runners, "get_default_runner", runners.SerialRunner)
    _TRANSLATED_SOURCES.clear()

    for name in ("compile_time_view", "runtime_tables"):
        if name == "runtime_tables":
            monkeypatch.setattr(compilation_tasks, "compile_time_offset_provider", lambda op: op)
        translating_backend = backend.Backend(
            name=name,
            executor=_TranslatingExecutor(),
            allocator=gtfn.run_gtfn.allocator,
            transforms=gtfn.run_gtfn.transforms,
        )

        @gtx.field_operator
        def fop(v: gtx.Field[[V], gtx.int32]) -> gtx.Field[[V], gtx.int32]:
            e = neighbor_sum(v(E2V), axis=E2VDim)
            return neighbor_sum(e(V2E), axis=V2EDim)

        @gtx.program(backend=translating_backend, static_domains=True)
        def prog(v: gtx.Field[[V], gtx.int32], out: gtx.Field[[V], gtx.int32]):
            fop(v, out=out, domain={V: (3, 40)})

        prog(
            gtx.zeros({V: 50}, dtype=np.int32),
            gtx.zeros({V: 50}, dtype=np.int32),
            offset_provider=offset_provider,
        )

    view_source, runtime_source = _TRANSLATED_SOURCES
    assert view_source == runtime_source
    assert "_CompileTimeConnectivity" in static_translations
    assert type(offset_provider["V2E"]).__name__ in static_translations


def _formatted_traceback(error: BaseException) -> str:
    return "".join(traceback.format_exception(type(error), error, error.__traceback__))


def test_dispatch_miss_reports_load_error_as_cause(testee_prog, deferred_runner):
    class _StaleArtifact:
        def load(self):
            raise OSError(116, "Stale file handle")

    testee = testee_prog.compile(cond=[True], offset_provider={})
    (future,) = deferred_runner.futures
    future.set_result(_StaleArtifact())

    with pytest.raises(
        RuntimeError, match="Failed to load the compiled program 'prog'"
    ) as exc_info:
        testee(cond=True, out=gtx.zeros(domain={TDim: 1}, dtype=bool), offset_provider={})

    assert isinstance(exc_info.value.__cause__, OSError)
    assert "KeyError" not in _formatted_traceback(exc_info.value)


def test_dispatch_miss_propagates_compilation_error(testee_prog, deferred_runner):
    class _WorkerError(Exception):
        pass

    testee = testee_prog.compile(cond=[True], offset_provider={})
    (future,) = deferred_runner.futures
    future.set_exception(_WorkerError("compilation failed in the worker"))

    with pytest.raises(_WorkerError) as exc_info:
        testee(cond=True, out=gtx.zeros(domain={TDim: 1}, dtype=bool), offset_provider={})

    assert exc_info.value.__context__ is None
    assert "KeyError" not in _formatted_traceback(exc_info.value)


def test_dispatch_miss_without_jit_names_static_args(testee_prog, deferred_runner):
    testee = testee_prog.with_compilation_options(enable_jit=False).compile(
        cond=[True], offset_provider={}
    )

    with pytest.raises(RuntimeError, match=r"No program compiled.*'prog': cond=False") as exc_info:
        testee(cond=False, out=gtx.zeros(domain={TDim: 1}, dtype=bool), offset_provider={})

    assert "KeyError" not in _formatted_traceback(exc_info.value)


def test_dispatch_miss_without_jit_names_static_domain(testee_prog, noop_runner):
    testee = testee_prog.with_compilation_options(static_domains=True, enable_jit=True)
    testee(cond=True, out=gtx.zeros(domain={TDim: 1}, dtype=bool), offset_provider={})

    object.__setattr__(testee.compilation_options, "enable_jit", False)

    with pytest.raises(RuntimeError, match=r"'prog': \(out\)\.domain=Domain"):
        testee(cond=True, out=gtx.zeros(domain={TDim: 2}, dtype=bool), offset_provider={})


def test_generic_call_key_ignores_argument_object_identity(monkeypatch):
    """Equal argument types give the same variant, however the type objects were built."""
    runner = _RecordingRunner()
    monkeypatch.setattr(compiled_program.runners, "get_default_runner", lambda: runner)

    KDim = gtx.Dimension("KDim", kind=gtx.DimensionKind.VERTICAL)

    @gtx.scan_operator(axis=KDim, forward=True, init=0.0, backend=gtfn.run_gtfn)
    def testee(state: float, inp: float, factor: float) -> float:
        return state + inp * factor

    inp = gtx.zeros({KDim: 3})
    out = gtx.zeros({KDim: 3})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Both calls have the argument types `(Field[[KDim], float64], float64)`, but the
        # type of the python scalar shares its dtype object with the type of the field.
        testee(inp, 1.0, out=out, offset_provider={})
        testee(inp, np.float64(1.0), out=out, offset_provider={})

    assert len(runner.tasks) == 1
    assert len(runner.calls) == 2


def _compile_and_collect_warnings(testee_prog) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        testee_prog(cond=True, out=gtx.zeros(domain={TDim: 1}, dtype=bool), offset_provider={})
    return caught


def test_no_python_debug_mode_warning_when_disabled(testee_prog, noop_runner, monkeypatch):
    """Running without `python -O` is the norm in notebooks and tests: no warning unless asked for."""
    monkeypatch.setattr(config, "WARN_PYTHON_DEBUG_MODE", False)

    caught = _compile_and_collect_warnings(testee_prog)

    assert not [w for w in caught if "optimized mode" in str(w.message)]


@pytest.mark.skipif(not __debug__, reason="The warning is only issued when not running with `-O`.")
def test_python_debug_mode_warning_is_opt_in(testee_prog, noop_runner, monkeypatch):
    monkeypatch.setattr(config, "WARN_PYTHON_DEBUG_MODE", True)

    caught = _compile_and_collect_warnings(testee_prog)

    assert len([w for w in caught if "optimized mode" in str(w.message)]) == 1


def test_dispatch_miss_without_argument_descriptors(testee_prog):
    testee = testee_prog.with_compilation_options(enable_jit=False)

    with pytest.raises(RuntimeError, match=r"arguments of 'prog'\. Note that"):
        testee(cond=True, out=gtx.zeros(domain={TDim: 1}, dtype=bool), offset_provider={})


def _verify_program_has_expected_domain(
    program: itir.Program, expected_domain: gtx.Domain, uids: utils.IDGeneratorPool
):
    assert isinstance(program.body[0], itir.SetAt)
    assert isinstance(program.body[0].expr, itir.FunCall)
    assert program.body[0].expr.fun == itir.SymRef(id="fop")
    domain = CollapseTuple.apply(program.body[0].domain, within_stencil=False, uids=uids)
    assert domain == im.domain(common.GridType.CARTESIAN, expected_domain)


def test_inlining_of_static_domain_works(testee_prog, uids: utils.IDGeneratorPool):
    domain = gtx.Domain(dims=(TDim,), ranges=(gtx.UnitRange(0, 1),))
    input_pair = workflow.ConcreteArtifact(
        data=testee_prog.definition_stage,
        args=arguments.CompileTimeArgs(
            args=list(testee_prog.past_stage.past_node.type.definition.pos_or_kw_args.values()),
            kwargs={},
            offset_provider={},
            argument_descriptor_contexts={
                arguments.FieldDomainDescriptor: {"out": arguments.FieldDomainDescriptor(domain)}
            },
        ),
    )

    transformed = backend.DEFAULT_TRANSFORMS(input_pair).data
    _verify_program_has_expected_domain(transformed, domain, uids)


def test_make_param_context_from_func_type_for_named_collections():
    int32_t, int64_t = (
        ts.ScalarType(kind=ts.ScalarKind.INT32),
        ts.ScalarType(kind=ts.ScalarKind.INT64),
    )

    @dataclasses.dataclass
    class DataclassNamedCollection:
        u: gtx.Field[gtx.Dims[TDim], int32_t]
        v: gtx.Field[gtx.Dims[TDim], int64_t]

    nc_type = ts.NamedCollectionType(
        types=[int32_t, int64_t], keys=["a", "b"], original_python_type="DUMMY"
    )
    func_type = ts.FunctionType(
        pos_only_args=[],
        pos_or_kw_args={"inp": nc_type},
        kw_only_args={},
        returns=nc_type,
    )
    context = compiled_program._make_param_context_from_func_type(func_type)
    # both `extract` and `_make_param_context_from_func_type` need to use the same structure
    assert arguments.extract(DataclassNamedCollection(int32_t, int64_t)) == context["inp"]


class _DummyPool:
    def __init__(self, root):
        self.root = root


def test_metrics_source_key_caches_per_pool_and_key():
    def test_f():
        compiled_program._metrics_source_key_cache.set({})
        pool = _DummyPool(("prog", "backend"))
        key = (("static",), 11, None)

        with compiled_program._pools_per_root_lock:
            _pools_per_root = compiled_program._pools_per_root
            compiled_program._pools_per_root = collections.Counter({("prog", "backend"): 3})
            first = compiled_program.metrics_source_key(pool, key)

            # Change counter after first call; second call must come from cache.
            compiled_program._pools_per_root[pool.root] = 99
            second = compiled_program.metrics_source_key(pool, key)
            _pools_per_root = compiled_program._pools_per_root

        assert first == second
        assert first == f"prog<backend>#3[{hash(key)}]"
        assert compiled_program._metrics_source_key_cache.get()[(id(pool), key)] == first

    contextvars.copy_context().run(test_f)


def test_metrics_source_key_uses_contextvars_isolation():
    ctx = contextvars.copy_context()

    def test_f():
        pool = _DummyPool(("prog", "backend"))
        key = (("static",), 12, None)

        compiled_program._metrics_source_key_cache.set({})
        with compiled_program._pools_per_root_lock:
            _pools_per_root = compiled_program._pools_per_root
            compiled_program._pools_per_root = collections.Counter({pool.root: 1})
            key_in_base = compiled_program.metrics_source_key(pool, key)
            compiled_program._pools_per_root = _pools_per_root

        def _run_in_new_context():
            compiled_program._metrics_source_key_cache.set({})
            with compiled_program._pools_per_root_lock:
                compiled_program._pools_per_root = collections.Counter({pool.root: 7})
                result = compiled_program.metrics_source_key(pool, key)
                compiled_program._pools_per_root = _pools_per_root
                return result

        key_in_other_ctx = contextvars.Context().run(_run_in_new_context)

        assert key_in_base != key_in_other_ctx
        assert key_in_base == f"prog<backend>#1[{hash(key)}]"
        assert key_in_other_ctx == f"prog<backend>#7[{hash(key)}]"
        # Base context cache remains its own value.
        assert compiled_program._metrics_source_key_cache.get()[(id(pool), key)] == key_in_base

    ctx.run(test_f)


def test_metrics_source_key_finalizer_removes_cache_entry_when_pool_is_deleted():
    ctx = contextvars.copy_context()

    def test_f():
        compiled_program._metrics_source_key_cache.set({})
        with compiled_program._pools_per_root_lock:
            _pools_per_root = compiled_program._pools_per_root
            compiled_program._pools_per_root = collections.Counter({("prog", "backend"): 2})
            pool = _DummyPool(("prog", "backend"))
            key = (("static",), 13, None)

            compiled_program.metrics_source_key(pool, key)
            entry = (id(pool), key)
            assert entry in compiled_program._metrics_source_key_cache.get()

            pool_ref = weakref.ref(pool)
            del pool
            gc.collect()

            assert pool_ref() is None
            assert entry not in compiled_program._metrics_source_key_cache.get()
            compiled_program._pools_per_root = _pools_per_root

    ctx.run(test_f)


@pytest.fixture
def persistent_gtfn(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BUILD_CACHE_LIFETIME", config.BuildCacheLifetime.PERSISTENT)
    monkeypatch.setattr(config, "BUILD_CACHE_DIR", tmp_path / ".gt4py_cache")
    runners.reset_default_runner()
    yield gtfn.make_gtfn_toolchain(name_postfix="_persistent")
    runners.reset_default_runner()


def _run_and_check(prog) -> None:
    out = gtx.zeros(domain={TDim: 2}, dtype=bool)
    prog(cond=True, out=out, offset_provider={})
    assert out.asnumpy().all()


def test_warm_cache_starts_no_compilation_workers(testee_prog, persistent_gtfn, monkeypatch):
    monkeypatch.setattr(config, "BUILD_JOBS_MODE", config.BuildJobsMode.PROCESS)
    monkeypatch.setattr(config, "BUILD_JOBS", 1)
    testee_prog.with_backend(persistent_gtfn).compile(cond=[True], offset_provider={})
    compiled_program.wait_for_compilation()
    assert runners._default_runner is None

    warm = testee_prog.with_backend(persistent_gtfn).compile(cond=[True], offset_provider={})

    assert runners._default_runner is None
    assert multiprocessing.active_children() == []
    _run_and_check(warm)


def test_cold_cache_builds_under_the_build_folder_lock(testee_prog, persistent_gtfn, monkeypatch):
    monkeypatch.setattr(config, "BUILD_JOBS_MODE", config.BuildJobsMode.SERIAL)
    locked: list[pathlib.Path] = []
    real_lock = gtx_compiler.locking.lock

    def recording_lock(directory, *args, **kwargs):
        if pathlib.Path(directory).name.startswith("prog_"):
            locked.append(pathlib.Path(directory))
        return real_lock(directory, *args, **kwargs)

    monkeypatch.setattr(gtx_compiler.locking, "lock", recording_lock)

    cold = testee_prog.with_backend(persistent_gtfn).compile(cond=[True], offset_provider={})
    assert len(locked) == 1
    assert locked[0].parent == config.BUILD_CACHE_DIR.resolve()

    warm = testee_prog.with_backend(persistent_gtfn).compile(cond=[True], offset_provider={})
    assert len(locked) == 1
    _run_and_check(cold)
    _run_and_check(warm)
