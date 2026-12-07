# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Runners executing prepared compilation tasks serially, in threads, or in worker processes."""

from __future__ import annotations

import atexit
import concurrent.futures
import dataclasses
import io
import multiprocessing
import os
import pathlib
import pickle
import sys
import threading
import warnings
from typing import Any, Callable, Protocol, runtime_checkable

from gt4py._core import definitions as core_defs
from gt4py.next import common, config
from gt4py.next.otf import artifacts
from gt4py.next.otf.compilation import cache as _cache, common as compilation_common


@dataclasses.dataclass(frozen=True)
class CompilationTask:
    """A task yielding a `CompilationArtifact`, fully prepared by the caller.

    Loading the artifact is the caller's concern; a runner never loads.
    """

    #: Label used in user-facing messages.
    name: str
    #: The program to compile; it must be picklable to cross a process boundary.
    compilable: Any
    #: The artifact-producing step. A runner may execute it anywhere, including
    #: another process; its picklability is the runner's concern.
    executor: Callable[[Any], artifacts.CompilationArtifact]
    #: Reason this task is known not to be shippable to another process, if any.
    no_offload_reason: str | None = None

    def compile(self) -> artifacts.CompilationArtifact:
        return self.executor(self.compilable)


@runtime_checkable
class Runner(Protocol):
    def submit(
        self, task: CompilationTask
    ) -> concurrent.futures.Future[artifacts.CompilationArtifact]:
        """Schedule `task`.

        Returns:
            A future yielding the ``CompilationArtifact``.
        """
        ...

    def shutdown(self, wait: bool = True) -> None:
        """Release the resources backing this runner (workers, threads)."""
        ...


def _run_in_calling_thread(
    task: CompilationTask,
) -> concurrent.futures.Future[artifacts.CompilationArtifact]:
    future: concurrent.futures.Future[artifacts.CompilationArtifact] = concurrent.futures.Future()
    try:
        future.set_result(task.compile())
    except BaseException as exception:  # re-raised via the future
        future.set_exception(exception)
    return future


class SerialRunner:
    """Runs compilation in the calling thread; the returned future is already done."""

    def submit(
        self, task: CompilationTask
    ) -> concurrent.futures.Future[artifacts.CompilationArtifact]:
        return _run_in_calling_thread(task)

    def shutdown(self, wait: bool = True) -> None:
        return None


class ThreadRunner:
    """Compiles in a ``ThreadPoolExecutor``."""

    def __init__(self, max_workers: int) -> None:
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)

    def submit(
        self, task: CompilationTask
    ) -> concurrent.futures.Future[artifacts.CompilationArtifact]:
        return self._pool.submit(task.compile)

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)


def _detect_cuda_archs() -> str | None:
    """CUDA architecture for worker builds (CMake style, e.g. ``"90"``), or None.

    CUDA-only: the worker initializer communicates the value via ``CUDAARCHS``,
    which has no HIP counterpart with settled semantics yet.
    """
    if core_defs.CUPY_DEVICE_TYPE is not core_defs.DeviceType.CUDA:
        return None
    return compilation_common.get_device_arch()


def _pool_worker_initializer(shared_session_cache_dir: str, cuda_archs: str | None) -> None:
    """Prepare a worker process for building without touching the parent's GPU.

    Points the worker's session-lifetime build cache at the main process's temp
    dir: each worker would otherwise create its own ``TemporaryDirectory`` and
    scrub it on exit — taking the compiled artifacts with it before main can
    ``dlopen`` them.

    When the CUDA architectures are known, hides all GPUs from the worker and
    exports ``CUDAARCHS`` instead: GPU builds otherwise probe the device for its
    architecture (gt4py's cmake build system via cupy, dace's CMake via a
    ``try_run`` binary), each probe creating a CUDA context on the GPU of the
    parent — which may be running kernels concurrently.

    TODO(havogt): change the contract of GPU backends to take the device
    architecture as an explicit argument of their compile steps (resolved once
    at backend construction, no detection inside the build). The architecture
    then travels to workers as part of the pickled executor and this
    ``CUDAARCHS`` export becomes obsolete.
    """
    _cache._session_cache_dir_path = pathlib.Path(shared_session_cache_dir)
    if cuda_archs is not None:
        os.environ["CUDAARCHS"] = cuda_archs
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _config_snapshot() -> dict[str, Any]:
    """Capture main's ``gt4py.next.config`` values to ship to a worker.

    ``spawn`` workers only inherit the OS environment at startup, so post-import
    changes to ``config.X`` are invisible without explicit shipment.
    """
    overrides: dict[str, Any] = {}
    for name, value in vars(config).items():
        if not name.isupper() or name.startswith("_"):
            continue
        if callable(value) or isinstance(value, type):
            continue
        overrides[name] = value
    return overrides


def _apply_config_overrides(overrides: dict[str, Any]) -> None:
    for name, value in overrides.items():
        setattr(config, name, value)


# Top-level (must be top-level for pickle).
def _run_compilation_task_in_worker(
    executor_blob: bytes,
    compilable_blob: bytes,
    config_overrides: dict[str, Any],
    recursion_limit: int,
) -> artifacts.CompilationArtifact:
    """Worker entry point: deserialize the executor and the compilable and run it."""
    # `sys.setrecursionlimit` is per-process: a limit the parent raised for
    # deeply nested IR would silently reset to the interpreter default in a
    # `spawn` worker. Adopt the parent's limit, but never lower the worker's.
    sys.setrecursionlimit(max(recursion_limit, sys.getrecursionlimit()))
    _apply_config_overrides(config_overrides)
    executor = pickle.loads(executor_blob)
    # Unpickled here rather than by the pool, so that a failure (e.g. an
    # unreadable connectivity table file) fails this task instead of breaking
    # the pool for all later tasks.
    compilable = pickle.loads(compilable_blob)
    return executor(compilable)


class _WorkerPickler(pickle.Pickler):
    """
    Pickles work for a spawn worker, which cannot import what an interactive `__main__` declares.

    A dimension class is pickled as its definition and rebuilt in the worker, so dimensions declared in
    a notebook compile in a worker like any other. Any other class from
    an interactive `__main__` -- a notebook kernel, the REPL, `python -c`, which have no `__file__`
    to re-import -- is recorded in `main_classes`. A script's `__main__` is re-imported by the
    worker (as `__mp_main__`), so its classes resolve there.
    """

    def __init__(self, file: io.BytesIO) -> None:
        super().__init__(file)
        main = sys.modules.get("__main__")
        self._interactive_main = main is not None and not getattr(main, "__file__", None)
        self.main_classes: list[str] = []

    def reducer_override(self, obj: object) -> Any:
        # consulted for classes too, before the by-reference default
        if isinstance(obj, common.DimensionMeta):
            return NotImplemented  # pickled as its definition, wherever it is declared
        if self._interactive_main and isinstance(obj, type) and obj.__module__ == "__main__":
            self.main_classes.append(obj.__qualname__)
        return NotImplemented


def _dumps_for_worker(obj: object) -> tuple[bytes, str | None]:
    """Pickle `obj` for a worker, and name a class it references that the worker cannot import."""
    buffer = io.BytesIO()
    pickler = _WorkerPickler(buffer)
    pickler.dump(obj)
    return buffer.getvalue(), next(iter(pickler.main_classes), None)


class ProcessRunner:
    """Compiles in a ``ProcessPoolExecutor`` (``spawn``).

    The worker runs the task's executor (post-lowering compile) and returns
    the picklable ``CompilationArtifact``.

    Dimension classes are pickled as their definitions, wherever they are declared. Tasks that
    cannot be offloaded — a known ``no_offload_reason``, an executor that stdlib
    ``pickle`` cannot serialize, or a reference to another class declared in an
    interactive ``__main__`` — are compiled in the calling thread instead (with a
    warning), so they behave as under ``SerialRunner``.
    """

    def __init__(self, max_workers: int, shared_session_cache_dir: str) -> None:
        # spawn (not fork): the parent may already hold running threads (BLAS/OpenMP,
        # this pool's own manager thread), CUDA contexts and MPI state, none of which
        # survive fork safely. The gtfn GPU build even touches CUDA at *compile* time
        # (`build_systems/cmake.py` queries `cp.cuda.Device(0).compute_capability`
        # when `CUDAARCHS` is unset), so a forked worker with an inherited CUDA
        # context would fail right there. Fork also would not relax the picklability
        # requirement: ProcessPoolExecutor pickles every submitted task regardless
        # of start method.
        ctx = multiprocessing.get_context("spawn")
        self._pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=ctx,
            initializer=_pool_worker_initializer,
            initargs=(shared_session_cache_dir, _detect_cuda_archs()),
        )

    def submit(
        self, task: CompilationTask
    ) -> concurrent.futures.Future[artifacts.CompilationArtifact]:
        reason = task.no_offload_reason
        executor_blob: bytes | None = None
        compilable_blob: bytes | None = None
        if reason is None:
            try:
                executor_blob, executor_main_class = _dumps_for_worker(task.executor)
            except Exception as error:  # pickling arbitrary object graphs raises arbitrary errors
                reason = f"its executor is not picklable ({error!s})"
        if reason is None:
            try:
                compilable_blob, compilable_main_class = _dumps_for_worker(task.compilable)
            except Exception as error:  # pickling arbitrary object graphs raises arbitrary errors
                future: concurrent.futures.Future[artifacts.CompilationArtifact] = (
                    concurrent.futures.Future()
                )
                future.set_exception(error)
                return future
            if (name := executor_main_class or compilable_main_class) is not None:
                reason = (
                    f"it references '{name}', declared in an interactive '__main__' (a notebook,"
                    " the REPL or 'python -c'), which a worker process cannot import"
                )
        if reason is not None:
            warnings.warn(
                f"Compiling '{task.name}' in the calling thread instead of a worker process "
                f"because {reason}.",
                stacklevel=2,
            )
            return _run_in_calling_thread(task)

        # set whenever no reason to fall back was found
        assert executor_blob is not None and compilable_blob is not None

        # TODO(egparedes): a script calling a program at module level without an
        #   `if __name__ == "__main__":` guard breaks the pool with an unhelpful
        #   `BrokenProcessPool` (the spawned workers re-import `__main__`).
        #   See https://github.com/GridTools/gt4py/issues/3036.
        return self._pool.submit(
            _run_compilation_task_in_worker,
            executor_blob=executor_blob,
            compilable_blob=compilable_blob,
            config_overrides=_config_snapshot(),
            recursion_limit=sys.getrecursionlimit(),
        )

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)


def from_config() -> Runner:
    """Create a runner as configured by `config.BUILD_JOBS_MODE` and `config.BUILD_JOBS`."""
    mode = config.BUILD_JOBS_MODE
    if mode is config.BuildJobsMode.SERIAL or config.BUILD_JOBS <= 0:
        return SerialRunner()
    if mode is config.BuildJobsMode.THREAD:
        return ThreadRunner(max_workers=config.BUILD_JOBS)
    if mode is config.BuildJobsMode.PROCESS:
        return ProcessRunner(
            max_workers=config.BUILD_JOBS,
            shared_session_cache_dir=str(_cache._session_cache_dir_path),
        )
    raise ValueError(f"Unsupported BUILD_JOBS_MODE={mode!r}.")


_default_runner: Runner | None = None
_default_runner_lock = threading.Lock()


def _is_worker_process() -> bool:
    return multiprocessing.parent_process() is not None


def get_default_runner() -> Runner:
    """Return the process-wide runner, creating it from `gt4py.next.config` on first use.

    Created lazily so that merely importing gt4py never spins up multiprocessing
    machinery (which would leak into unrelated host processes, e.g. mypy loading
    the gt4py mypy plugin). In a worker process the default is always serial:
    nested worker pools must not spawn recursively.
    """
    global _default_runner
    with _default_runner_lock:
        if _default_runner is None:
            _default_runner = SerialRunner() if _is_worker_process() else from_config()
        return _default_runner


def reset_default_runner() -> None:
    """Shut down and discard the default runner, waiting for its ongoing jobs.

    The next `get_default_runner` call creates a fresh runner from the
    current configuration.
    """
    global _default_runner
    with _default_runner_lock:
        if _default_runner is not None:
            _default_runner.shutdown(wait=True)
            _default_runner = None


# Shut down worker pools while the interpreter is still intact; relying on
# garbage collection at teardown leaks the pool's semaphores (with a
# ``resource_tracker`` warning on stderr). Ordering: the temporary directories
# workers read from (the session cache, including the connectivity tables) are removed by
# ``weakref.finalize``, whose exit hook is registered no later than the import
# of `otf.compilation.cache` above — atexit runs LIFO, so this shutdown runs
# before those directories disappear.
atexit.register(reset_default_runner)
