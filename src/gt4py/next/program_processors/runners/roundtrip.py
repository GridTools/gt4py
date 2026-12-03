# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import tempfile
import textwrap
import types
from collections.abc import Iterable, Mapping
from typing import Any, Optional

from gt4py.eve import codegen
from gt4py.eve.codegen import FormatTemplate as as_fmt, MakoTemplate as as_mako
from gt4py.next import (
    backend as next_backend,
    common,
    config,
    custom_layout_allocators as next_allocators,
    dimension_tags,
    utils,
)
from gt4py.next.ffront import foast_to_gtir, foast_to_past, past_to_itir
from gt4py.next.iterator import builtins, ir as itir, transforms as itir_transforms
from gt4py.next.otf import artifacts, stages, workflow
from gt4py.next.type_system import type_info, type_specifications as ts


def _create_tmp(axes: str, origin: str, shape: str, dtype: ts.TypeSpec) -> str:
    if isinstance(dtype, ts.TupleType):
        return f"({','.join(_create_tmp(axes, origin, shape, dt) for dt in dtype.types)},)"
    else:
        assert isinstance(dtype, ts.ScalarType)
        return (
            f"gtx.as_field([{axes}], np.empty({shape}, dtype=np.dtype('{dtype}')), origin={origin})"
        )


class EmbeddedDSL(codegen.TemplatedGenerator):
    Sym = as_fmt("{id}")
    SymRef = as_fmt("{id}")

    def visit_Literal(self, node: itir.Literal, **kwargs: Any) -> str:
        if (
            isinstance(node.type, ts.ScalarType)
            and type_info.is_floating_point(node.type)
            and node.value in ["inf", "-inf", "nan"]
        ):
            dtype = node.type.kind.name.lower()
            if node.value == "inf":
                return f"np.{dtype}(np.inf)"
            elif node.value == "-inf":
                return f"-np.{dtype}(np.inf)"
            elif node.value == "nan":
                return f"np.{dtype}(np.nan)"
        return node.value

    # NOTE: a tag is a qualified Python name, which is not a valid Python *identifier*, so the
    # emitted program refers to each axis and offset through its mangled name. The header binds
    # that name to the real object, looked up by the unmangled tag.
    def visit_OffsetLiteral(self, node: itir.OffsetLiteral, **kwargs: Any) -> str:
        # an integer offset literal is a shift amount, not a name
        return (
            dimension_tags.codegen_name(node.value)
            if isinstance(node.value, str)
            else str(node.value)
        )

    def visit_AxisLiteral(self, node: itir.AxisLiteral, **kwargs: Any) -> str:
        return dimension_tags.codegen_name(node.value)

    def visit_CartesianOffset(self, node: itir.CartesianOffset, **kwargs: Any) -> str:
        domain = dimension_tags.codegen_name(node.domain.value)
        codomain = dimension_tags.codegen_name(node.codomain.value)
        return f"gtx.CartesianConnectivity({domain}, codomain={codomain})"

    FunCall = as_fmt("{fun}({','.join(args)})")
    Lambda = as_mako("(lambda ${','.join(params)}: ${expr})")
    FunctionDefinition = as_mako(
        """
@fundef
def ${id}(${','.join(params)}):
    return ${expr}
    """
    )
    Program = as_mako(
        """
${''.join(function_definitions)}
@fendef
def ${id}(${','.join(params)}):
    ${'\\n    '.join(declarations)}
    ${'\\n    '.join(body)}
    """
    )
    SetAt = as_mako("set_at(${expr}, ${domain}, ${target})")
    IfStmt = as_mako("""if_stmt(${cond}, 
        lambda: [${','.join(true_branch)}],
        lambda: [${','.join(false_branch)}]
    )""")

    def visit_Temporary(self, node: itir.Temporary, **kwargs: Any) -> str:
        assert (
            isinstance(node.domain, itir.FunCall)
            and isinstance(node.domain.fun, itir.SymRef)
            and node.domain.fun.id in ("cartesian_domain", "unstructured_domain")
        )
        assert all(
            isinstance(r, itir.FunCall) and r.fun == itir.SymRef(id="named_range")
            for r in node.domain.args
        )
        domain_ranges = [self.visit(r.args) for r in node.domain.args]  # type: ignore[attr-defined] # `node.domain` is `FunCall` checked in previous assert
        axes = ", ".join(label for label, _, _ in domain_ranges)
        origin = "{" + ", ".join(f"{label}: -{start}" for label, start, _ in domain_ranges) + "}"
        shape = "(" + ", ".join(f"{stop}-{start}" for _, start, stop in domain_ranges) + ")"
        assert node.dtype
        return f"{node.id} = {_create_tmp(axes, origin, shape, node.dtype)}"


# Caches the generated source by IR hash so re-codegen is skipped within a process.
_SOURCE_CACHE: dict[int, tuple[str, str, dict[str, common.DimensionRef]]] = {}
# Caches the loaded module by source string, debug flag and the identities of the dimension
# classes bound into it, so re-exec is skipped within a process. A dimension redefined since (a
# re-run notebook cell) has the same tag but a new class, and gets its own module: a cached module
# is never mutated, so a program loaded earlier keeps working with its classes.
_MODULE_CACHE: dict[tuple[str, bool, tuple[int, ...]], types.ModuleType] = {}


def _generate_source(
    ir: itir.Program,
    debug: bool,
    use_embedded: bool,
    offset_provider: common.OffsetProvider,
    transforms: itir_transforms.GTIRTransform,
) -> tuple[str, str, dict[str, common.DimensionRef]]:
    """
    Generate the Python source for an ITIR program.

    Returns ``(source_code, entry_point_name, axis_dims)``: the source refers to each dimension by
    its mangled name, which is bound to a class when the program is called, see `_bind_dimensions`.
    """
    # TODO(tehrengruber): just a temporary solution until we have a proper generic
    #  caching mechanism
    cache_key = hash(
        (
            ir,
            transforms,
            use_embedded,
            tuple(common.offset_provider_to_type(offset_provider).items()),
        )
    )
    if cache_key in _SOURCE_CACHE:
        if debug:
            print(f"Using cached source for key {cache_key}")
        return _SOURCE_CACHE[cache_key]

    ir = transforms(ir, offset_provider=offset_provider)

    program = EmbeddedDSL.apply(ir)

    offset_literals: Iterable[str] = (
        ir.pre_walk_values()
        .if_isinstance(itir.OffsetLiteral)
        .getattr("value")
        .if_isinstance(str)
        .to_set()
    )
    axis_literals_set: Iterable[itir.AxisLiteral] = (
        ir.pre_walk_values().if_isinstance(itir.AxisLiteral).to_set()
    )

    if use_embedded:
        builtins_import = "from gt4py.next.iterator.embedded import *"
    else:
        builtins_import = "from gt4py.next.iterator.builtins import *"

    header = textwrap.dedent(
        f"""
        import numpy as np
        import gt4py.next as gtx
        {builtins_import}
        from gt4py.next.iterator.runtime import *
        """
    )

    offset_literals_src = "\n".join(
        f'{dimension_tags.codegen_name(o)} = offset("{o}")' for o in offset_literals
    )
    axis_dims = {dimension_tags.codegen_name(o.value): o.dim for o in axis_literals_set}
    source_code = f"{header}{offset_literals_src}\n{program}"

    assert isinstance(ir, itir.Program)
    entry_point_name = ir.id

    _SOURCE_CACHE[cache_key] = (source_code, entry_point_name, axis_dims)
    return source_code, entry_point_name, axis_dims


@functools.cache
def _synthesize_dimension(ref: common.DimensionRef) -> common.Dimension:
    """Make a dimension class with the given ref, without importing the one it was made from."""
    assert ref.base is None
    return types.new_class(
        ref.qualname.rpartition(".")[2],
        (common.CartesianAxisIndex if ref.is_cartesian_axis else common.DimensionIndex,),
        {"kind": ref.kind},
        lambda ns: ns.update(__module__=ref.module, __qualname__=ref.qualname),
    )


def _bind_dimensions(
    axis_dims: Mapping[str, common.DimensionRef],
    args: tuple[Any, ...],
    offset_provider: Mapping[str, Any],
) -> dict[str, common.Dimension]:
    """
    Choose the dimension class for each ref of a program, as the program runs embedded on classes.

    It is the class that the fields and connectivities of the call are built on. A dimension that
    none of them has only exists inside the program, so any class with its ref does.
    """
    # `iterator.embedded` uses this class itself
    classes = {common.dimension_ref(builtins.ConstList): builtins.ConstList}
    for value in (*utils.flatten_nested_tuple(args), *offset_provider.values()):
        if not isinstance(value, common.Field):
            continue
        codomain = (value.codomain,) if isinstance(value, common.Connectivity) else ()
        for dim in (*value.domain.dims, *codomain):
            for cls in {dim, common.as_non_staggered(dim)}:
                if classes.setdefault(common.dimension_ref(cls), cls) is not cls:
                    raise ValueError(
                        f"The arguments use two different classes for the dimension '{cls.tag}'."
                        " Was it redefined (e.g. by re-running a notebook cell)?"
                    )
    common.check_consistent_dimension_refs([*axis_dims.values(), *classes])

    def bind(ref: common.DimensionRef) -> common.Dimension:
        if (cls := classes.get(ref)) is not None:
            return cls
        if ref.base is not None:
            return common.flip_staggered(bind(ref.base))
        return _synthesize_dimension(ref)

    return {name: bind(ref) for name, ref in axis_dims.items()}


def _load_module(
    source_code: str, debug: bool, bindings: dict[str, common.Dimension]
) -> types.ModuleType:
    key = (source_code, debug, tuple(id(cls) for cls in bindings.values()))
    if (cached := _MODULE_CACHE.get(key)) is not None:
        return cached

    if debug:
        # Write to a real .py so debuggers/tracebacks have file/line info.
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", encoding="utf-8", delete=False
        ) as source_file:
            source_file.write(source_code)
            source_file_name = source_file.name
        print(source_file_name)
        spec = importlib.util.spec_from_file_location("module.name", source_file_name)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        mod.__dict__.update(bindings)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    else:
        mod = types.ModuleType("roundtrip_module")
        mod.__dict__.update(bindings)
        exec(compile(source_code, "<roundtrip>", "exec"), mod.__dict__)

    return _MODULE_CACHE.setdefault(key, mod)


@dataclasses.dataclass(frozen=True)
class RoundtripArtifact:
    """Source-string artifact for the roundtrip backend.

    The generated Python source is the artifact: picklable, re-execed on
    ``load``. When ``debug`` is true, ``load`` writes a temporary ``.py``
    so debuggers/tracebacks resolve to source lines.
    """

    source_code: str
    entry_point_name: str
    #: Mangled name in `source_code` -> dimension ref, bound to a class by each call.
    axis_dims: dict[str, common.DimensionRef]
    dispatch_backend: next_backend.Backend | None
    debug: bool

    def load(self) -> artifacts.ExecutableProgram:
        def decorated_fencil(
            *args: Any,
            offset_provider: dict[str, common.Connectivity | common.Dimension],
            out: Any = None,
            **kwargs: Any,
        ) -> None:
            if out is not None:
                args = (*args, out)
            bindings = _bind_dimensions(self.axis_dims, args, offset_provider)
            mod = _load_module(self.source_code, self.debug, bindings)
            getattr(mod, self.entry_point_name)(
                *args,
                offset_provider=offset_provider,
                backend=self.dispatch_backend,
                **kwargs,
            )

        return decorated_fencil


@dataclasses.dataclass(frozen=True)
class Roundtrip(workflow.Workflow[stages.CompilableProgramDef, RoundtripArtifact]):
    debug: Optional[bool] = None
    use_embedded: bool = True
    dispatch_backend: Optional[next_backend.Backend] = None
    transforms: itir_transforms.GTIRTransform = itir_transforms.apply_common_transforms  # type: ignore[assignment] # TODO(havogt): cleanup interface of `apply_common_transforms`

    def __call__(self, inp: stages.CompilableProgramDef) -> RoundtripArtifact:
        debug = config.DEBUG if self.debug is None else self.debug

        source_code, entry_point_name, axis_dims = _generate_source(
            inp.data,
            offset_provider=inp.args.offset_provider,
            debug=debug,
            use_embedded=self.use_embedded,
            transforms=self.transforms,
        )

        return RoundtripArtifact(
            source_code=source_code,
            entry_point_name=entry_point_name,
            axis_dims=axis_dims,
            dispatch_backend=self.dispatch_backend,
            debug=debug,
        )


# TODO(tehrengruber): introduce factory
default = next_backend.Backend(
    name="roundtrip",
    executor=Roundtrip(
        transforms=functools.partial(
            itir_transforms.apply_common_transforms,
            extract_temporaries=False,
        )
    ),
    allocator=next_allocators.StandardCPUFieldBufferAllocator(),
    transforms=next_backend.DEFAULT_TRANSFORMS,
)
with_temporaries = next_backend.Backend(
    name="roundtrip_with_temporaries",
    executor=Roundtrip(
        transforms=functools.partial(
            itir_transforms.apply_common_transforms,
            extract_temporaries=True,
        )
    ),
    allocator=next_allocators.StandardCPUFieldBufferAllocator(),
    transforms=next_backend.DEFAULT_TRANSFORMS,
)
no_transforms = next_backend.Backend(
    name="roundtrip",
    executor=Roundtrip(transforms=lambda o, *, offset_provider: o),
    allocator=next_allocators.StandardCPUFieldBufferAllocator(),
    transforms=next_backend.DEFAULT_TRANSFORMS,
)


gtir = next_backend.Backend(
    name="roundtrip_gtir",
    executor=Roundtrip(transforms=itir_transforms.apply_fieldview_transforms),  # type: ignore[arg-type] # don't understand why mypy complains
    allocator=next_allocators.StandardCPUFieldBufferAllocator(),
    transforms=next_backend.Transforms(
        past_to_itir=past_to_itir.past_to_gtir_factory(),
        foast_to_itir=foast_to_gtir.adapted_foast_to_gtir_factory(cached=True),
        field_view_op_to_prog=foast_to_past.operator_to_program_factory(
            foast_to_itir_step=foast_to_gtir.adapted_foast_to_gtir_factory()
        ),
    ),
)
foast_to_gtir_step = foast_to_gtir.adapted_foast_to_gtir_factory(cached=True)
