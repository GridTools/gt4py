# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Generic

from gt4py._core import definitions as core_defs, ndarray_utils as core_ndarray_utils
from gt4py.next import config, custom_layout_allocators as next_allocators
from gt4py.next.ffront import (
    foast_to_gtir,
    foast_to_past,
    func_to_foast,
    func_to_past,
    past_process_args,
    past_to_itir,
    stages as ffront_stages,
)
from gt4py.next.ffront.past_passes import linters as past_linters
from gt4py.next.iterator import ir as itir
from gt4py.next.otf import arguments, artifacts, stages, toolchain, workflow


if TYPE_CHECKING:
    from gt4py.next.ffront import decorator as ffront_decorator


def jit_to_aot_args(
    inp: arguments.JITArgs,
) -> arguments.CompileTimeArgs:
    return arguments.CompileTimeArgs.from_concrete(*inp.args, **inp.kwargs)


def adapted_jit_to_aot_args_factory() -> workflow.Workflow[
    stages.ConcreteProgramDef[stages.IRDefinitionT, arguments.JITArgs],
    stages.ConcreteProgramDef[stages.IRDefinitionT, arguments.CompileTimeArgs],
]:
    """Wrap `jit_to_aot` into a workflow adapter to fit into backend transform workflows."""
    return toolchain.ArgsOnlyAdapter(jit_to_aot_args)


@dataclasses.dataclass(frozen=True)
class Transforms(
    workflow.MultiWorkflow[
        stages.ConcreteProgramDef[stages.IRDefinitionT, stages.ArgsDefinitionT],
        stages.CompilableProgramDef,
    ]
):
    """
    Modular workflow for transformations with access to intermediates.

    The set and order of transformation steps depends on the input type.
    Thus this workflow can be applied to DSL field operator and program definitions,
    as well as their AST representations. Even to Iterator IR programs, although in that
    case it will be a no-op.

    The input to the workflow as well as each step must be a `CompilableProgram`. The arguments
    inside the `CompilableProgram` passed to the whole workflow may be concrete (`JITArgs`)
    or compile-time (`CompileTimeArgs`). The individual steps (apart from `.aotify_args`)
    require compile-time arguments. Some of the steps can work with an empty `CompileTimeArgs` instance.
    """

    aotify_args: workflow.Workflow[
        stages.ConcreteProgramDef[stages.IRDefinitionT, arguments.JITArgs],
        stages.ConcreteProgramDef[stages.IRDefinitionT, arguments.CompileTimeArgs],
    ] = dataclasses.field(default_factory=adapted_jit_to_aot_args_factory)

    func_to_foast: workflow.Workflow[
        ffront_stages.ConcreteDSLFieldOperatorDef, ffront_stages.ConcreteFOASTOperatorDef
    ] = dataclasses.field(default_factory=func_to_foast.adapted_func_to_foast_factory)

    func_to_past: workflow.Workflow[
        ffront_stages.ConcreteDSLProgramDef, ffront_stages.ConcretePASTProgramDef
    ] = dataclasses.field(default_factory=func_to_past.adapted_func_to_past_factory)

    foast_to_itir: workflow.Workflow[
        ffront_stages.ConcreteFOASTOperatorDef, itir.FunctionDefinition
    ] = dataclasses.field(default_factory=foast_to_gtir.adapted_foast_to_gtir_factory)

    field_view_op_to_prog: workflow.Workflow[
        ffront_stages.ConcreteFOASTOperatorDef, ffront_stages.ConcretePASTProgramDef
    ] = dataclasses.field(default_factory=foast_to_past.operator_to_program_factory)

    past_lint: workflow.Workflow[
        ffront_stages.ConcretePASTProgramDef, ffront_stages.ConcretePASTProgramDef
    ] = dataclasses.field(default_factory=past_linters.adapted_linter_factory)

    field_view_prog_args_transform: workflow.Workflow[
        ffront_stages.ConcretePASTProgramDef, ffront_stages.ConcretePASTProgramDef
    ] = dataclasses.field(default_factory=past_process_args.transform_program_args_factory)

    past_to_itir: workflow.Workflow[
        ffront_stages.ConcretePASTProgramDef, stages.CompilableProgramDef
    ] = dataclasses.field(default_factory=past_to_itir.past_to_gtir_factory)

    def step_order(self, inp: stages.ConcreteProgramDef) -> list[str]:
        steps: list[str] = []
        if isinstance(inp.args, arguments.JITArgs):
            steps.append("aotify_args")
        match inp.data:
            case ffront_stages.DSLFieldOperatorDef():
                steps.extend(
                    [
                        "func_to_foast",
                        "field_view_op_to_prog",
                        "past_lint",
                        "field_view_prog_args_transform",
                        "past_to_itir",
                    ]
                )
            case ffront_stages.FOASTOperatorDef():
                steps.extend(
                    [
                        "field_view_op_to_prog",
                        "past_lint",
                        "field_view_prog_args_transform",
                        "past_to_itir",
                    ]
                )
            case ffront_stages.DSLProgramDef():
                steps.extend(
                    [
                        "func_to_past",
                        "past_lint",
                        "field_view_prog_args_transform",
                        "past_to_itir",
                    ]
                )
            case ffront_stages.PASTProgramDef():
                steps.extend(["past_lint", "field_view_prog_args_transform", "past_to_itir"])
            case itir.Program():
                pass
            case _:
                raise ValueError("Unexpected input.")
        return steps


DEFAULT_TRANSFORMS: Transforms = Transforms()


# TODO(tehrengruber): Rename class and `executor` & `transforms` attribute. Maybe:
#  `Backend` -> `Toolchain`
#  `transforms` -> `frontend_transforms`
#  `executor` -> `backend_transforms`
@dataclasses.dataclass(frozen=True)
class Backend(Generic[core_defs.DeviceTypeT]):
    name: str
    executor: workflow.Workflow[stages.CompilableProgramDef, artifacts.CompilationArtifact]
    allocator: (
        next_allocators.FieldBufferAllocatorProtocol[core_defs.DeviceTypeT]
        | core_ndarray_utils.ArrayNamespace
    )
    transforms: workflow.Workflow[stages.ConcreteProgramDef, stages.CompilableProgramDef]

    def compile(
        self, program: stages.IRDefinitionT, compile_time_args: arguments.CompileTimeArgs
    ) -> artifacts.ExecutableProgram:
        artifact = self.executor(
            self.transforms(stages.ConcreteProgramDef(data=program, args=compile_time_args))
        )
        return self.load_artifact(artifact)

    def load_artifact(self, artifact: artifacts.CompilationArtifact) -> artifacts.ExecutableProgram:
        """Load an artifact into an executable program.

        Backends may override this method to inject backend-specific runtime data
        into the loaded program.
        """
        return artifact.load()

    @property
    def __gt_allocator__(
        self,
    ) -> (
        next_allocators.FieldBufferAllocatorProtocol[core_defs.DeviceTypeT]
        | core_ndarray_utils.ArrayNamespace
    ):
        return self.allocator


def _not_compiled(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("An embedded backend runs programs embedded; it does not compile them.")


#: added to a tracing compiler's error when a traced argument decides a value needed at compile time
TRACED_ARGUMENT_NOTE = (
    "A value that is needed at compile time, e.g. a shift distance or a domain bound, depends on "
    "a traced argument. Make the argument a static parameter, e.g. with 'with_static_params'."
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class EmbeddedBackend(Backend):
    """
    Runs programs and field operators embedded, on arrays of its allocator's array namespace.

    It does not compile, and it raises for fields of another array library. Subclasses run the
    embedded execution inside the tracing compiler of the library, e.g. `jax.jit`, by
    overriding `wrap`.
    """

    executor: workflow.Workflow[stages.CompilableProgramDef, artifacts.CompilationArtifact] = (
        _not_compiled
    )
    transforms: workflow.Workflow[stages.ConcreteProgramDef, stages.CompilableProgramDef] = (
        DEFAULT_TRANSFORMS
    )

    def runner(self, entry_point: ffront_decorator.GTEntryPoint) -> Callable[..., None]:
        """
        `entry_point` run embedded, wrapped by `wrap`, called as the entry point is.

        Called once per entry point: the result is cached by it.
        """
        from gt4py.next.program_processors.runners.experimental import embedded

        return embedded.runner(entry_point, self.wrap, self.allocator)

    def wrap(
        self, entry: Callable[..., None], signature: inspect.Signature, static_params: Sequence[str]
    ) -> Callable[..., None]:
        """
        `entry`, the embedded execution called as `signature` describes, as the backend runs it.

        Subclasses wrap it in a tracing compiler, with the parameters `static_params` static. The
        arguments are fields, connectivities, scalars and (nested) tuples of them.
        """
        return entry


@dataclasses.dataclass(frozen=True)
class ToolchainConfig:
    """
    Settings that describe what a compiled toolchain builds for.

    A toolchain builder creates every step from one config, so steps that must
    agree on a setting (the target device, the build type, the cache lifetime,
    the data layout) read it from the same place and cannot drift apart.
    Settings that only tune how a single step does its job are not part of the
    config: they are keyword arguments of that step's builder.

    Defaults are read from `gt4py.next.config` when the config is created, not
    when this module is imported, so the toolchains built from a default config
    follow the current user configuration.
    """

    #: Target a GPU (the one CuPy was built for) instead of the CPU.
    gpu: bool = False
    #: Wrap the translation step in a persistent cache.
    cached_translation: bool = True
    cmake_build_type: config.CMakeBuildType = dataclasses.field(
        default_factory=lambda: config.CMAKE_BUILD_TYPE
    )
    cache_lifetime: config.BuildCacheLifetime = dataclasses.field(
        default_factory=lambda: config.BUILD_CACHE_LIFETIME
    )
    #: Assume that all field and connectivity arguments have the memory layout
    #: of the toolchain's allocator, and specialize the generated code for it
    #: (e.g. static unit strides), see `layout_mapper`. Arguments with a
    #: different layout are rejected at call time.
    use_backend_allocator_layout: bool = True

    @property
    def layout_mapper(self) -> next_allocators.FieldLayoutMapper | None:
        """
        Memory layout the compiled code can assume for its arguments.

        This is the layout mapper of the allocator returned by `make_allocator()`
        if `use_backend_allocator_layout` is set, otherwise `None` (no assumption).
        It is a plain function, so the toolchain steps can store it and stay
        picklable and hashable.
        """
        if not self.use_backend_allocator_layout:
            return None
        return next_allocators.get_layout_mapper(self.make_allocator())

    @property
    def device_type(self) -> core_defs.DeviceType:
        if self.gpu:
            return core_defs.CUPY_DEVICE_TYPE or core_defs.DeviceType.CUDA
        return core_defs.DeviceType.CPU

    @property
    def device_name(self) -> str:
        """Device part of the toolchain name."""
        return "gpu" if self.gpu else "cpu"

    def make_allocator(self) -> next_allocators.FieldBufferAllocatorProtocol:
        if self.gpu:
            return next_allocators.StandardGPUFieldBufferAllocator()
        return next_allocators.StandardCPUFieldBufferAllocator()
