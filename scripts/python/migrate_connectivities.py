#!/usr/bin/env -S uv run -q --frozen --isolated --python 3.12 --only-group scripts python3
#
# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Migrate gt4py.next user code to dimension and connectivity classes (ADRs 0030, 0031).

Rewrites module-level declarations and the uses of Cartesian offsets:

    KDim = gtx.Dimension("K", kind=gtx.DimensionKind.VERTICAL)
    E2CDim = gtx.Dimension("E2C", gtx.DimensionKind.LOCAL)
    E2C = gtx.FieldOffset("E2C", source=CellDim, target=(EdgeDim, E2CDim))
    Koff = gtx.FieldOffset("Koff", source=KDim, target=(KDim,))
    ... a(Koff[1]) ... as_offset(Koff, k_field) ...

becomes

    class KDim(gtx.CartesianIndex, kind=gtx.DimensionKind.VERTICAL): ...
    class E2CDim(gtx.LocalIndex): ...
    class E2C(gtx.NeighborConnectivity[EdgeDim, CellDim]):
        Local: typing.TypeAlias = E2CDim
    ... a(KDim + 1) ... as_offset(KDim, k_field) ...

Whether a dimension is a Cartesian axis (`CartesianIndex`: index arithmetic, a staggered
partner) or a mesh location (`Index`) is decided per declaration, from the evidence in
all the given modules, in this order:

1. a Cartesian axis if it is `kind=VERTICAL`, is the source of a Cartesian `FieldOffset`, is
   used with `as_offset` or in index arithmetic (`K + 1`), or has a staggered counterpart
   (`flip_staggered(K)`);
2. a mesh location if it is the source or the target dimension of a neighbor `FieldOffset`;
3. otherwise an `Index`, reported: nothing in the source tells a structured horizontal
   axis from a mesh location. A dimension with evidence for both is reported as a conflict.

A dimension of kind `DimensionKind.LOCAL` becomes a `LocalIndex`, which has no size.
`DimensionKind.LOCAL` itself is still a member of `DimensionKind` (a `LocalIndex` has
that kind), so its other uses are left alone.

A neighbor `FieldOffset` becomes a `NeighborConnectivity` that *adopts* the local dimension it
already has (`Local: TypeAlias = E2CDim`), so the names used for local dimensions keep working,
and so do offsets that share a local dimension (`C2CE` with `C2EDim`). Such a declaration is
named in the IR, and in the offset provider, by its own tag (`<module>:E2C`), not by the old
offset name or by the tag of the local dimension. So the offset provider has to be keyed by the
declaration itself: `{E2C: table}`. A Cartesian offset has no declaration any more: `Koff[1]` is
`KDim + 1`, and `Koff` needs no entry in an offset provider.

The types of an offset provider's tables are called `table_types` now: an
`offset_provider_type=` keyword and an `.offset_provider_type` attribute are renamed, and so are
`OffsetProviderType` (now `TableTypes`), `is_offset_provider_type` (now `is_table_types`) and
`NeighborConnectivityType` (now `NeighborTableType`). A `NamedRange` or a `DimensionRange` is an
`IndexRange` now, and its `unit_range` attribute is its `value`; `FiniteNamedRange` and
`FiniteDimensionRange` are `FiniteIndexRange`, and `NamedSlice` and `DimensionSlice` are
`IndexSlice`. A `NamedIndex` has no replacement of that kind: a point on a dimension is an
instance of the dimension class (`IDim(3)`), so its uses are reported.

What cannot be rewritten from the source alone is reported instead (with the line numbers of the
original files): offset providers keyed by strings or by `.value` (`{"E2C": t}`,
`{E2C.value: t}`, `{E2CDim.value: t}`), which have to be keyed by the declaration
(`{E2C: t}`), `.value` on a dimension (its name is `.tag` now), `isinstance` checks against
`Dimension` (a dimension is a class now), reads of `.unit_range` that cannot be told apart from
something else, and declarations that are not module-level statements.

The output is not formatted; run `ruff format` on the changed files afterwards.
"""

from __future__ import annotations

import ast
import dataclasses
import difflib
import pathlib
import re
from collections.abc import Iterable, Iterator
from typing import Any

import typer
from typer.core import TyperGroup


class _DefaultRunGroup(TyperGroup):
    """A command group where `migrate-connectivities PATHS` stands for `... run PATHS`."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        if args and args[0] not in self.commands and args[0] not in ctx.help_option_names:
            args = ["run", *args]
        return super().parse_args(ctx, args)


cli = typer.Typer(
    no_args_is_help=True, name="migrate-connectivities", help=__doc__, cls=_DefaultRunGroup
)


@dataclasses.dataclass(frozen=True)
class Edit:
    """Replace source lines `[start, end)` (0-based) with `text`."""

    start: int
    end: int
    text: str


@dataclasses.dataclass(frozen=True)
class Rewrite:
    """Replace the bytes `[start, end)` of the 0-based `line` with `text`."""

    line: int
    start: int
    end: int
    text: str


def _split_lines(source: str) -> list[str]:
    """The lines of `source`, split like `ast` does (on newlines only), with line endings."""
    return re.findall(r"[^\n]*\n|[^\n]+", source)


def _apply_rewrites(source: str, rewrites: Iterable[Rewrite]) -> str:
    """Apply single-line rewrites, from the right; one overlapping an applied one is dropped."""
    lines = _split_lines(source)
    applied_from: dict[int, int] = {}
    for rewrite in sorted(set(rewrites), key=lambda r: (r.line, r.start, r.end), reverse=True):
        raw = lines[rewrite.line].encode()
        if rewrite.end > applied_from.get(rewrite.line, len(raw)):
            continue
        new = raw[: rewrite.start] + rewrite.text.encode() + raw[rewrite.end :]
        lines[rewrite.line] = new.decode()
        applied_from[rewrite.line] = rewrite.start
    return "".join(lines)


#: Nodes with a position in the source.
_Located = ast.expr | ast.stmt | ast.keyword | ast.alias


@dataclasses.dataclass
class Module:
    path: pathlib.Path
    source: str
    tree: ast.Module
    #: line-based edits, applied last
    edits: list[Edit] = dataclasses.field(default_factory=list)
    #: single-line expression rewrites, applied first, so that line numbers do not change
    rewrites: list[Rewrite] = dataclasses.field(default_factory=list)
    #: `(line, message)`; line 0 is for the whole module
    notes: list[tuple[int, str]] = dataclasses.field(default_factory=list)
    #: Names of `gt4py.next` the migrated declarations use unqualified, to be imported.
    needed: set[str] = dataclasses.field(default_factory=set)
    #: Whether the migrated declarations need `typing` imported (for `Local: TypeAlias = ...`).
    needed_typing: bool = False
    #: The callees (`Dimension`, `FieldOffset`) of the declarations that were migrated.
    migrated_callees: set[int] = dataclasses.field(default_factory=set)

    @property
    def lines(self) -> list[str]:
        return _split_lines(self.source)

    def segment(self, node: ast.AST) -> str:
        segment = ast.get_source_segment(self.source, node)
        assert segment is not None
        return segment

    def note(self, node: _Located, message: str) -> None:
        self.notes.append((node.lineno, message))

    def rewrite(self, node: _Located, start: int, end: int, text: str) -> None:
        """Rewrite the bytes `[start, end)` of the first line of `node`."""
        self.rewrites.append(Rewrite(node.lineno - 1, start, end, text))

    def rewrite_end(self, node: _Located, length: int, text: str) -> None:
        """Rewrite the last `length` bytes of the (last line of the) `node`."""
        assert node.end_lineno is not None and node.end_col_offset is not None
        end = node.end_col_offset
        self.rewrites.append(Rewrite(node.end_lineno - 1, end - length, end, text))


def _callee_name(call: ast.Call) -> tuple[str, str] | None:
    """`(prefix, name)` of a call to `[prefix.]name`, e.g. `("gtx.", "Dimension")`."""
    match call.func:
        case ast.Name(id=name):
            return "", name
        case ast.Attribute(value=value, attr=name):
            return f"{ast.unparse(value)}.", name
    return None


def _keyword(call: ast.Call, name: str, position: int) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return call.args[position] if len(call.args) > position else None


_DECLARATION_CALLEES = ("Dimension", "FieldOffset")


def _imported_aliases(module: Module) -> dict[str, str]:
    """Local names of imported `Dimension` / `FieldOffset`, e.g. `{"FO": "FieldOffset"}`."""
    return {
        alias.asname or alias.name: alias.name
        for statement in ast.walk(module.tree)
        if isinstance(statement, ast.ImportFrom)
        for alias in statement.names
        if alias.name in _DECLARATION_CALLEES
    }


def _gt4py_import_aliases(module: Module) -> list[ast.alias]:
    """The names imported (with `from ... import`) from `gt4py`."""
    return [
        alias
        for statement in ast.walk(module.tree)
        if isinstance(statement, ast.ImportFrom)
        and statement.level == 0
        and (statement.module or "").split(".")[0] == "gt4py"
        for alias in statement.names
    ]


def _declarations(module: Module) -> Iterator[tuple[ast.Assign, str, ast.Call, str, str]]:
    """Module-level `name = [prefix.]Dimension(...)` / `FieldOffset(...)` statements."""
    aliases = _imported_aliases(module)
    for statement in module.tree.body:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and isinstance(statement.value, ast.Call)
            and (callee := _callee_name(statement.value)) is not None
        ):
            prefix, name = callee
            name = aliases.get(name, name) if prefix == "" else name
            if name in _DECLARATION_CALLEES:
                yield statement, statement.targets[0].id, statement.value, prefix, name


def _replace(module: Module, statement: ast.stmt, text: str) -> None:
    assert statement.end_lineno is not None
    module.edits.append(Edit(statement.lineno - 1, statement.end_lineno, text))


def _is_local_kind(module: Module, call: ast.Call) -> bool:
    kind = _keyword(call, "kind", 1)
    return kind is not None and module.segment(kind).split(".")[-1] == "LOCAL"


def _dimension_name(node: ast.expr) -> str | None:
    """`KDim` for `KDim` and `dims.KDim`."""
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return None


def _constant_str(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


@dataclasses.dataclass
class _Evidence:
    """Why a dimension looks like a Cartesian axis, and why like a mesh location."""

    axis: list[str] = dataclasses.field(default_factory=list)
    location: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class _Project:
    """What the declarations of all the given modules say."""

    #: non-local dimension name -> evidence for its base class
    evidence: dict[str, _Evidence] = dataclasses.field(default_factory=dict)
    #: removed Cartesian offset name -> its dimension
    cartesian: dict[str, str] = dataclasses.field(default_factory=dict)
    #: neighbor `FieldOffset` names, which become connectivity classes
    connectivities: set[str] = dataclasses.field(default_factory=set)
    #: local dimension name -> the connectivities that adopt it
    adopters: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    #: neighbor `FieldOffset` name -> the name of its domain (the first target dimension)
    domains: dict[str, str] = dataclasses.field(default_factory=dict)
    #: old string key of an offset provider -> the declarations it named
    offset_keys: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    #: names of the non-local dimensions
    dimension_names: set[str] = dataclasses.field(default_factory=set)


def _classify_dimensions(modules: list[Module]) -> dict[str, _Evidence]:
    """Collect, per non-local dimension name, the evidence for axis and for mesh location."""
    evidence: dict[str, _Evidence] = {}
    for module in modules:
        for _, name, call, _, kind_of_call in _declarations(module):
            if kind_of_call == "Dimension" and not _is_local_kind(module, call):
                found = evidence.setdefault(name, _Evidence())
                if (kind := _keyword(call, "kind", 1)) is not None and module.segment(
                    kind
                ).endswith("VERTICAL"):
                    found.axis.append("kind=VERTICAL")

    def add(node: ast.expr | None, role: str, reason: str) -> None:
        if node is not None and (name := _dimension_name(node)) in evidence:
            getattr(evidence[name], role).append(reason)

    for module in modules:
        for _, name, call, _, kind_of_call in _declarations(module):
            if kind_of_call != "FieldOffset":
                continue
            source, target = _keyword(call, "source", 1), _keyword(call, "target", 2)
            if not isinstance(target, ast.Tuple) or source is None:
                continue
            if len(target.elts) == 1 and module.segment(target.elts[0]) == module.segment(source):
                add(source, "axis", f"Cartesian offset '{name}'")
            elif len(target.elts) == 2:
                add(source, "location", f"neighbor offset '{name}'")
                add(target.elts[0], "location", f"neighbor offset '{name}'")
        for node in ast.walk(module.tree):
            match node:
                case ast.Call(func=func, args=[first, *_]) if _dimension_name(func) in (
                    "as_offset",
                    "flip_staggered",
                ):
                    add(first, "axis", f"'{_dimension_name(func)}'")
                case ast.BinOp(
                    left=left, op=ast.Add() | ast.Sub(), right=ast.Constant(value=int() | float())
                ):
                    add(left, "axis", "index arithmetic")
    return evidence


def _collect(modules: list[Module]) -> _Project:
    """Read the declarations of all modules: what is known before anything is rewritten."""
    project = _Project(evidence=_classify_dimensions(modules))
    local_tags: dict[str, str] = {}  # local dimension name -> its old tag
    neighbor_offsets: list[tuple[str, str | None]] = []  # name, name of the local dimension
    for module in modules:
        for _, name, call, _, kind_of_call in _declarations(module):
            tag = _constant_str(call.args[0]) if call.args else None
            if kind_of_call == "Dimension":
                if not _is_local_kind(module, call):
                    project.dimension_names.add(name)
                elif tag is not None:
                    local_tags[name] = tag
                continue
            source, target = _keyword(call, "source", 1), _keyword(call, "target", 2)
            if source is None or not isinstance(target, ast.Tuple):
                continue
            if len(target.elts) == 1 and module.segment(target.elts[0]) == module.segment(source):
                project.cartesian[name] = _dimension_name(source) or module.segment(source)
            elif len(target.elts) == 2:
                project.connectivities.add(name)
                project.domains[name] = _dimension_name(target.elts[0]) or module.segment(
                    target.elts[0]
                )
                local = _dimension_name(target.elts[1])
                if local is not None:
                    project.adopters.setdefault(local, []).append(name)
                neighbor_offsets.append((name, local))
            else:
                continue
            for key in (name, tag):
                if key is not None:
                    declared = project.offset_keys.setdefault(key, [])
                    if name not in declared:
                        declared.append(name)
    # the old tag of a local dimension named the table of the offsets over it, too
    direct = set(project.offset_keys)
    for name, local in neighbor_offsets:
        if local in local_tags and local_tags[local] not in direct:
            declared = project.offset_keys.setdefault(local_tags[local], [])
            if name not in declared:
                declared.append(name)
    return project


def _migrate_declarations(module: Module, project: _Project) -> None:
    declared_calls = set()
    for statement, name, call, prefix, kind_of_call in _declarations(module):
        declared_calls.add(id(call))
        if kind_of_call == "Dimension":
            kind = _keyword(call, "kind", 1)
            kind_src = module.segment(kind) if kind is not None else None
            dropped = {keyword.arg or "**" for keyword in call.keywords if keyword.arg != "kind"}
            if len(call.args) > 2:
                dropped.add("*")
            if dropped:
                module.note(
                    statement,
                    f"'{name}': dropped the arguments {', '.join(sorted(dropped))}; a dimension"
                    " class has no other property than its kind.",
                )
            if _is_local_kind(module, call):
                base = "LocalIndex"
                text = f"class {name}({prefix}{base}): ...\n"
            else:
                found = project.evidence.get(name, _Evidence())
                if found.axis and found.location:
                    base = "Index"
                    module.note(
                        statement,
                        f"'{name}': conflicting evidence, decide by hand -- a Cartesian axis"
                        f" ({', '.join(found.axis)}) and a mesh location"
                        f" ({', '.join(found.location)}); declared as 'Index'.",
                    )
                elif found.axis:
                    base = "CartesianIndex"
                else:
                    base = "Index"
                    if not found.location:
                        module.note(
                            statement,
                            f"'{name}': declared as 'Index'; declare it as"
                            " 'CartesianIndex' if it is a Cartesian axis (index arithmetic,"
                            " 'Staggered').",
                        )
                kind_arg = f", kind={kind_src}" if kind_src is not None else ""
                text = f"class {name}({prefix}{base}{kind_arg}): ...\n"
            if not prefix:
                module.needed.add(base)
            module.migrated_callees.add(id(call.func))
            _replace(module, statement, text)
            continue

        source, target = _keyword(call, "source", 1), _keyword(call, "target", 2)
        if source is None or not isinstance(target, ast.Tuple):
            module.note(statement, f"'{name}': unrecognized 'FieldOffset' arguments, not migrated.")
            continue
        if len(target.elts) == 2:
            domain, local = (module.segment(element) for element in target.elts)
            text = (
                f"class {name}({prefix}NeighborConnectivity[{domain}, {module.segment(source)}]):\n"
                # NOTE: `TypeAlias`, not a plain assignment: it is what keeps the adopted local
                # dimension a *type* for mypy (see ADR 0031).
                f"    Local: typing.TypeAlias = {local}\n"
            )
            module.needed_typing = True
            sharers = project.adopters.get(_dimension_name(target.elts[1]) or "", [])
            if len(domains := {project.domains.get(sharer) for sharer in sharers}) > 1:
                module.note(
                    statement,
                    f"'{name}': its local dimension '{local}' is shared by connectivities with"
                    f" other domains ({', '.join(sorted(str(d) for d in domains))}):"
                    " connectivities sharing a local dimension must have the same domain, so"
                    " binding their tables raises. Give each domain its own local dimension.",
                )
            if not prefix:
                module.needed.add("NeighborConnectivity")
            module.migrated_callees.add(id(call.func))
            _replace(module, statement, text)
        elif len(target.elts) == 1 and module.segment(target.elts[0]) == module.segment(source):
            # A Cartesian offset has no declaration any more: `Off[i]` is `Dim + i`.
            module.migrated_callees.add(id(call.func))
            _replace(module, statement, "")
        else:
            module.note(statement, f"'{name}': a cross-dimension offset has no class equivalent.")

    # `Dimension(...)` and `FieldOffset(...)` anywhere else are not migrated: a dimension has to
    # be a class at module level (its tag is its qualified name)
    aliases = _imported_aliases(module)
    for node in ast.walk(module.tree):
        if (
            isinstance(node, ast.Call)
            and id(node) not in declared_calls
            and (callee := _callee_name(node)) is not None
        ):
            prefix, name = callee
            if (aliases.get(name, name) if prefix == "" else name) in _DECLARATION_CALLEES:
                module.note(
                    node,
                    f"'{name}(...)' is not a module-level 'name = {name}(...)' statement: not"
                    " migrated; declare dimensions and connectivities as classes at module level.",
                )


def _migrate_imports(module: Module) -> None:
    """Drop imports of `FieldOffset` if unused now; import the class names used unqualified."""
    still_used = {
        node.id
        for node in ast.walk(module.tree)
        if isinstance(node, ast.Name) and id(node) not in module.migrated_callees
    }
    fieldoffset_names = {
        local
        for local, name in _imported_aliases(module).items()
        if name == "FieldOffset" and local not in still_used
    }
    imported = {
        alias.asname or alias.name
        for statement in ast.walk(module.tree)
        if isinstance(statement, ast.ImportFrom)
        for alias in statement.names
    }
    missing = sorted(module.needed - imported)
    typing_missing = module.needed_typing and not any(
        isinstance(statement, ast.Import)
        and any(alias.name == "typing" and alias.asname is None for alias in statement.names)
        for statement in ast.walk(module.tree)
    )
    added = False
    for statement in module.tree.body:
        if not isinstance(statement, ast.ImportFrom):
            continue
        names = {alias.asname or alias.name for alias in statement.names}
        drops = names & fieldoffset_names
        adds_here = (
            bool(missing)
            and not added
            and bool(names & {"Dimension", "DimensionKind", "FieldOffset"})
        )
        if not (drops or adds_here):
            continue
        kept = [
            ast.unparse(alias)
            for alias in statement.names
            if (alias.asname or alias.name) not in fieldoffset_names
        ]
        text = (
            f"from {'.' * statement.level}{statement.module or ''} import {', '.join(kept)}\n"
            if kept
            else ""
        )
        if adds_here:
            text += f"from gt4py.next import {', '.join(missing)}\n"
            added = True
        _replace(module, statement, text)
    if typing_missing:
        # `Local: TypeAlias = ...` needs it. Put it before the first import statement, but after
        # the `__future__` imports, which have to come first.
        imports = [
            statement
            for statement in module.tree.body
            if isinstance(statement, (ast.Import, ast.ImportFrom))
        ]
        regular = [
            statement
            for statement in imports
            if not (isinstance(statement, ast.ImportFrom) and statement.module == "__future__")
        ]
        if regular:
            start = regular[0].lineno - 1
            module.edits.append(Edit(start, start, "import typing\n"))
        elif imports:
            end = imports[-1].end_lineno or imports[-1].lineno
            module.edits.append(Edit(end, end, "import typing\n"))
        else:
            module.notes.append((0, "import 'typing', used by the migrated declarations."))
    if missing and not added:
        module.notes.append(
            (
                0,
                f"import {', '.join(missing)} from 'gt4py.next', used by the migrated declarations.",
            )
        )


class _CartesianUses(ast.NodeVisitor):
    """Rewrite the uses of removed Cartesian offsets, and note the ones it cannot."""

    def __init__(self, module: Module, cartesian: dict[str, str]) -> None:
        self.module = module
        #: the names the module may know a removed offset by, and their dimension
        self.cartesian = cartesian
        self.handled: set[int] = set()
        #: names bound in the enclosing function scopes, which shadow a removed offset
        self.shadowed: list[set[str]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        arguments = node.args
        bound = {
            argument.arg
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *filter(None, (arguments.vararg, arguments.kwarg)),
            )
        } | {
            name.id
            for name in ast.walk(node)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
        }
        self.shadowed.append(bound)
        self.generic_visit(node)
        self.shadowed.pop()

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def _rewrite(self, node: ast.expr, text: str) -> None:
        assert node.end_lineno is not None and node.end_col_offset is not None
        if node.lineno != node.end_lineno:
            self.module.note(node, f"multi-line expression; rewrite by hand as '{text}'.")
            return
        self.module.rewrite(node, node.col_offset, node.end_col_offset, text)

    def _dimension_of(self, node: ast.expr) -> str | None:
        """The dimension replacing `Off` or `module.Off`, qualified like the offset was."""
        match node:
            case ast.Name(id=name, ctx=ast.Load()) if name in self.cartesian and not any(
                name in bound for bound in self.shadowed
            ):
                return self.cartesian[name]
            case ast.Attribute(value=value, attr=name, ctx=ast.Load()) if name in self.cartesian:
                return f"{self.module.segment(value)}.{self.cartesian[name]}"
        return None

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if (dim := self._dimension_of(node.value)) is not None:
            match node.slice:
                case ast.Constant(value=int() as index):
                    text = f"{dim} + {index}" if index >= 0 else f"{dim} - {-index}"
                case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=int() as index)):
                    text = f"{dim} - {index}"
                case ast.Name() | ast.Attribute() | ast.Call() | ast.Subscript():
                    text = f"{dim} + {self.module.segment(node.slice)}"
                case _:
                    text = f"{dim} + ({self.module.segment(node.slice)})"
            self._rewrite(node, text)
            self.handled.add(id(node.value))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if id(node) not in self.handled and (dim := self._dimension_of(node)) is not None:
            # e.g. `as_offset(Koff, field)`, which now takes the dimension
            self._rewrite(node, dim)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if id(node) not in self.handled and (dim := self._dimension_of(node)) is not None:
            self._rewrite(node, dim)
        else:
            self.generic_visit(node)


def _migrate_cartesian_uses(module: Module, project: _Project) -> None:
    cartesian = dict(project.cartesian)
    if not cartesian:
        return
    for statement in module.tree.body:
        if not isinstance(statement, ast.ImportFrom):
            continue
        # `from m import Koff as K` becomes `from m import KDim`, and `K` is rewritten, too
        for alias in statement.names:
            if alias.name in cartesian and alias.asname is not None:
                cartesian[alias.asname] = cartesian[alias.name]
        if any(alias.name in project.cartesian for alias in statement.names):
            names = [project.cartesian.get(alias.name, alias.name) for alias in statement.names]
            _replace(
                module,
                statement,
                " " * statement.col_offset + f"from {'.' * statement.level}{statement.module or ''}"
                f" import {', '.join(dict.fromkeys(names))}\n",
            )
    visitor = _CartesianUses(module, cartesian)
    for statement in module.tree.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            continue
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)]) if name in project.cartesian:
                continue  # the declaration, which is removed
            case ast.Assign(targets=[ast.Name(id="__all__")], value=ast.List(elts=all_names)):
                for entry in all_names:
                    if isinstance(entry, ast.Constant) and entry.value in cartesian:
                        module.note(entry, f"'__all__' lists the removed offset '{entry.value}'.")
        visitor.visit(statement)


#: Renamed names of `gt4py.next`, as keywords, attributes or imported names.
_RENAMED = {
    "offset_provider_type": "table_types",
    "OffsetProviderType": "TableTypes",
    "OffsetProviderTypeElem": "NeighborTableType",
    "is_offset_provider_type": "is_table_types",
    "NeighborConnectivityType": "NeighborTableType",
    "NamedRange": "IndexRange",
    "DimensionRange": "IndexRange",
    "FiniteNamedRange": "FiniteIndexRange",
    "FiniteDimensionRange": "FiniteIndexRange",
    "NamedSlice": "IndexSlice",
    "DimensionSlice": "IndexSlice",
}
#: Those also renamed where they are imported and used unqualified; `offset_provider_type` is not,
#: since a bare name of that spelling is as likely to be a variable of the user's own.
_RENAMED_IMPORTS = set(_RENAMED) - {"offset_provider_type"}
_NAMED_INDEX_NOTE = (
    "'NamedIndex' is removed: a point on a dimension is an instance of the dimension class"
    " ('IDim(3)' for 'NamedIndex(IDim, 3)'). Not rewritten."
)


def _migrate_renamed_names(module: Module) -> None:
    """
    Rename `offset_provider_type` and its relatives where they are keywords or attributes.

    A keyword is left alone, and noted, in a module that defines a function with a parameter of
    that name: the call may be to that function rather than to `gt4py.next`. An imported name is
    renamed where it is imported from `gt4py` (and where it is used, if not under an alias);
    imported from elsewhere, it is noted. `NamedIndex`, which has no new name, is noted.
    """
    own_parameters = {
        argument.arg
        for node in ast.walk(module.tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
    }
    from_gt4py = _gt4py_import_aliases(module)
    renamed_here = {
        alias.name
        for alias in from_gt4py
        if alias.name in _RENAMED_IMPORTS and alias.asname is None
    }
    for node in ast.walk(module.tree):
        match node:
            case ast.keyword(arg=str() as name) if name in _RENAMED:
                if name in own_parameters:
                    module.note(node, f"'{name}=': renamed '{_RENAMED[name]}=' if it is gt4py's.")
                else:
                    module.rewrite(
                        node, node.col_offset, node.col_offset + len(name), _RENAMED[name]
                    )
            case ast.Attribute(attr=name) if name in _RENAMED:
                module.rewrite_end(node, len(name), _RENAMED[name])
            case ast.alias(name="NamedIndex") if any(node is alias for alias in from_gt4py):
                module.note(node, _NAMED_INDEX_NOTE)
            case ast.Attribute(attr="NamedIndex"):
                module.note(node, _NAMED_INDEX_NOTE)
            case ast.alias(name=name) if name in _RENAMED_IMPORTS:
                if any(node is alias for alias in from_gt4py):
                    module.rewrite(
                        node, node.col_offset, node.col_offset + len(name), _RENAMED[name]
                    )
                else:
                    module.note(
                        node,
                        f"'{name}' is imported from outside 'gt4py': rename it '{_RENAMED[name]}'"
                        " if it is gt4py's.",
                    )
            case ast.Name(id=name) if name in renamed_here:
                module.rewrite(node, node.col_offset, node.col_offset + len(name), _RENAMED[name])


def _root_name(node: ast.expr) -> str | None:
    """The first name of a dotted name `a.b.c`, `None` for any other expression."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _defines_unit_range(node: ast.AST) -> bool:
    """Whether `node` is a class defining a member `unit_range`, or an assignment to one."""
    if isinstance(node, ast.Attribute):
        return node.attr == "unit_range" and isinstance(node.ctx, ast.Store)
    if not isinstance(node, ast.ClassDef):
        return False
    for item in node.body:
        match item:
            case ast.AnnAssign(target=ast.Name(id="unit_range")):
                return True
            case ast.Assign(targets=targets) if any(
                isinstance(target, ast.Name) and target.id == "unit_range" for target in targets
            ):
                return True
            case ast.FunctionDef(name="unit_range") | ast.AsyncFunctionDef(name="unit_range"):
                return True
    return False


def _migrate_unit_range(module: Module) -> None:
    """
    Rename the attribute `unit_range` of a named range to `value`, where it is read.

    A call such as `gtx.unit_range(...)` is the function of that name, which still exists. A read
    that may be one of a module (`gtx.unit_range` passed on), or of a class that has its own
    `unit_range`, is noted instead of rewritten.
    """
    imported_roots = {
        (alias.asname or alias.name).split(".")[0]
        for statement in ast.walk(module.tree)
        if isinstance(statement, (ast.Import, ast.ImportFrom))
        for alias in statement.names
    }
    has_own = any(_defines_unit_range(node) for node in ast.walk(module.tree))
    called = {id(node.func) for node in ast.walk(module.tree) if isinstance(node, ast.Call)}
    for node in ast.walk(module.tree):
        match node:
            case ast.Attribute(attr="unit_range", ctx=ast.Load()) if id(node) not in called:
                root = _root_name(node.value)
                if root in imported_roots and isinstance(node.value, (ast.Name, ast.Attribute)):
                    module.note(
                        node,
                        f"'{module.segment(node)}': the function 'unit_range' of a module, or the"
                        " attribute of a named range, which is called 'value' now? Not rewritten.",
                    )
                elif has_own:
                    module.note(
                        node,
                        "'.unit_range': this module defines a member of that name; if it is the"
                        " attribute of a named range, it is called 'value' now. Not rewritten.",
                    )
                else:
                    module.rewrite_end(node, len("unit_range"), "value")
            case ast.Call(keywords=keywords) if any(k.arg == "unit_range" for k in keywords):
                callee = _callee_name(node)
                for keyword in keywords:
                    if keyword.arg != "unit_range":
                        continue
                    if callee is not None and callee[1] in (
                        "NamedRange",
                        "DimensionRange",
                        "IndexRange",
                    ):
                        start = keyword.col_offset
                        module.rewrite(keyword, start, start + len("unit_range"), "value")
                    else:
                        module.note(
                            keyword,
                            "'unit_range=': the field of a named range is called 'value' now;"
                            " rename it if the call builds an 'IndexRange'.",
                        )


def _report(module: Module, project: _Project) -> None:
    """Report what cannot be rewritten from the source: string keys, `.value`, `isinstance`."""
    gt4py_names = {
        alias.asname or alias.name: alias.name for alias in _gt4py_import_aliases(module)
    }

    def keyed_by(declarations: list[str]) -> str:
        shown = ", ".join(f"'{{{name}: table}}'" for name in declarations)
        return f"e.g. {shown}" if len(declarations) == 1 else f"one of {shown}"

    def provider_key(node: ast.expr, text: str, declarations: list[str]) -> None:
        neighbor = [name for name in declarations if name not in project.cartesian]
        if neighbor:
            message = (
                f"offset-provider key {text} is keyed by the connectivity class now,"
                f" {keyed_by(neighbor)}."
            )
        else:
            message = (
                f"offset-provider key {text}: remove the entry, a Cartesian shift"
                f" ('{project.cartesian[declarations[0]]} + i') needs none."
            )
        module.note(node, message)

    def value_of(node: ast.Attribute) -> list[str] | None:
        """The declarations a provider key `name.value` or `name.tag` stands for, if any."""
        name = _dimension_name(node.value)
        if name in project.adopters:
            return project.adopters[name]
        if name in project.connectivities or name in project.cartesian:
            return [name]
        return None

    keys = [
        key
        for node in ast.walk(module.tree)
        if isinstance(node, ast.Dict)
        for key in node.keys
        if key is not None
    ] + [
        node.slice
        for node in ast.walk(module.tree)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, (ast.Constant, ast.Attribute))
    ]
    handled: set[int] = set()
    for key in keys:
        if (text := _constant_str(key)) is not None:
            if text in project.offset_keys:
                provider_key(key, f"'{text}'", project.offset_keys[text])
        elif isinstance(key, ast.Attribute) and key.attr in ("value", "tag"):
            if (declarations := value_of(key)) is not None:
                provider_key(key, f"'{module.segment(key)}'", declarations)
                handled.add(id(key))
    for node in ast.walk(module.tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "value"
            and isinstance(node.ctx, ast.Load)
            and id(node) not in handled
        ):
            name = _dimension_name(node.value)
            if name in project.dimension_names:
                module.note(node, f"'{name}.value': a dimension's name is '{name}.tag' now.")
            elif name in project.adopters:
                module.note(
                    node,
                    f"'{name}.value': a local dimension has no name to find a table by any more;"
                    f" the connectivity is the key ({keyed_by(project.adopters[name])}).",
                )
            elif name in project.connectivities or name in project.cartesian:
                module.note(
                    node,
                    f"'{name}.value': an offset has no 'value' any more; the connectivity class"
                    f" '{name}' stands for itself (its 'offset_tag' is its name in the IR).",
                )
            elif isinstance(node.value, ast.Attribute) and node.value.attr == "dim":
                module.note(
                    node,
                    f"'{module.segment(node)}': if it is the name of a dimension, that is"
                    " '.tag' now ('.value' of a dimension class raises).",
                )
        elif isinstance(node, ast.Call) and _callee_name(node) == ("", "isinstance"):
            if len(node.args) == 2:
                cls = node.args[1]
                candidates = cls.elts if isinstance(cls, ast.Tuple) else [cls]
                if any(
                    (isinstance(c, ast.Attribute) and c.attr == "Dimension")
                    or (isinstance(c, ast.Name) and gt4py_names.get(c.id) == "Dimension")
                    for c in candidates
                ):
                    module.note(
                        node,
                        "'isinstance(..., Dimension)': a dimension is a class now; use"
                        " 'isinstance(obj, gt4py.next.common.DimensionMeta)'.",
                    )


def _apply(module: Module) -> str:
    lines = module.lines
    applied_from = len(lines) + 1
    for edit in sorted(module.edits, key=lambda edit: (edit.start, edit.end), reverse=True):
        if edit.end > applied_from:
            module.notes.append((edit.start + 1, "conflicting edits: not migrated."))
            continue
        lines[edit.start : edit.end] = [edit.text] if edit.text else []
        applied_from = edit.start
    return "".join(lines)


def migrate(sources: dict[pathlib.Path, str]) -> tuple[dict[pathlib.Path, str], list[str]]:
    """Migrate the given modules; return their new sources and what is left to do by hand."""
    modules = [
        Module(path=path, source=source, tree=ast.parse(source)) for path, source in sources.items()
    ]
    project = _collect(modules)

    results: dict[pathlib.Path, str] = {}
    notes: list[str] = []
    for module in modules:
        # First the rewrites of expressions within lines, which keep the line numbers of the
        # notes those of the given source, then the edits of whole lines (declarations, imports).
        _report(module, project)
        _migrate_cartesian_uses(module, project)
        _migrate_renamed_names(module)
        _migrate_unit_range(module)
        module.source = _apply_rewrites(module.source, module.rewrites)
        module.tree = ast.parse(module.source)
        _migrate_declarations(module, project)
        _migrate_imports(module)
        results[module.path] = _apply(module)
        notes += [
            f"{module.path}:{line}: {message}" if line else f"{module.path}: {message}"
            for line, message in sorted(set(module.notes))
        ]
    return results, notes


def _python_files(paths: Iterable[pathlib.Path]) -> Iterator[pathlib.Path]:
    for path in paths:
        if path.is_dir():
            yield from sorted(path.rglob("*.py"))
        else:
            yield path


@cli.callback()
def _callback() -> None:
    """Migrate gt4py.next user code to dimension and connectivity classes."""


@cli.command()
def run(
    paths: list[pathlib.Path],
    write: bool = typer.Option(False, "--write", help="Rewrite files instead of printing a diff."),
) -> None:
    """Migrate the Python files in PATHS (directories are searched recursively)."""
    sources = {path: path.read_text() for path in _python_files(paths)}
    results, notes = migrate(sources)
    for path, new in results.items():
        if new == sources[path]:
            continue
        if write:
            path.write_text(new)
            typer.echo(f"migrated {path}")
        else:
            typer.echo(
                "".join(
                    difflib.unified_diff(
                        sources[path].splitlines(keepends=True),
                        new.splitlines(keepends=True),
                        fromfile=str(path),
                        tofile=str(path),
                    )
                )
            )
    if notes:
        typer.echo("\nLeft to migrate by hand (line numbers of the original files):", err=True)
        for note in notes:
            typer.echo(f"  {note}", err=True)


if __name__ == "__main__":
    cli()
