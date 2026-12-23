# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import importlib.util
import os
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest

from gt4py.next import config, fingerprinting
from gt4py.next.iterator import ir as itir
from gt4py.next.otf import arguments, workflow
from gt4py.next.otf.compilation import cache
from gt4py.next.type_system import type_specifications as ts

from next_tests.unit_tests.otf_tests.compilation_tests.build_systems_tests.conftest import (
    extension_source_example,
    program_source_example,
)


def test_cache_folder_includes_program_name_and_version_id(extension_source_example):
    cache_dir = cache.get_cache_folder(extension_source_example, config.BuildCacheLifetime.SESSION)

    assert extension_source_example.program_source.entry_point.name in cache_dir.name
    assert config.BUILD_CACHE_VERSION_ID in cache_dir.name


def test_version_id_busts_cache_folder(monkeypatch, extension_source_example):
    folder_a = cache.get_cache_folder(extension_source_example, config.BuildCacheLifetime.SESSION)

    monkeypatch.setattr(
        config, "BUILD_CACHE_VERSION_ID", f"{config.BUILD_CACHE_VERSION_ID}-changed"
    )
    folder_b = cache.get_cache_folder(extension_source_example, config.BuildCacheLifetime.SESSION)

    # A different version id must land the build in a different folder, even though the
    # extension source (and therefore its fingerprint) is unchanged.
    assert folder_a != folder_b


def test_pyext_marker_only_when_bindings_present(extension_source_example):
    with_bindings = cache.get_cache_folder(
        extension_source_example, config.BuildCacheLifetime.SESSION
    )
    assert cache.BINDINGS_NAME_SUFFIX in with_bindings.name

    without_bindings = cache.get_cache_folder(
        dataclasses.replace(extension_source_example, binding_source=None),
        config.BuildCacheLifetime.SESSION,
    )
    assert cache.BINDINGS_NAME_SUFFIX not in without_bindings.name


def test_translation_caches_share_one_parent(tmp_path):
    folders = [
        cache.get_translation_cache_folder(tmp_path, backend)
        for backend in cache.TRANSLATION_CACHE_BACKENDS
    ]

    assert len(folders) == len(set(folders))
    assert {folder.parent for folder in folders} == {tmp_path / cache.TRANSLATION_CACHE_DIR_NAME}
    # a translation cache is never mistaken for a build folder of a program
    assert not any(re.fullmatch(cache.CACHE_FOLDER_NAME_PATTERN, f.parent.name) for f in folders)


def test_build_context_id_busts_cache_folder(extension_source_example):
    folder_a = cache.get_cache_folder(extension_source_example, config.BuildCacheLifetime.SESSION)
    folder_b = cache.get_cache_folder(
        extension_source_example, config.BuildCacheLifetime.SESSION, build_context_id="ctx"
    )

    assert folder_a != folder_b
    assert folder_b.name.endswith("_ctx")


@pytest.mark.parametrize("with_bindings", [True, False])
@pytest.mark.parametrize("with_context_id", [True, False])
def test_folder_name_round_trips_through_documented_pattern(
    extension_source_example, with_bindings, with_context_id
):
    """Names built by `get_cache_folder` must parse back through `CACHE_FOLDER_NAME_PATTERN`.

    External tooling (e.g. `scripts/python/dace_determinism.py`) recognizes cached
    program folders and recovers the program name through this pattern, so any
    change to the folder naming scheme must update the pattern together with it.
    """
    ext_source = (
        extension_source_example
        if with_bindings
        else dataclasses.replace(extension_source_example, binding_source=None)
    )
    context_id = (
        fingerprinting.strict_fingerprinter("build configuration") if with_context_id else ""
    )
    folder = cache.get_cache_folder(
        ext_source, config.BuildCacheLifetime.SESSION, build_context_id=context_id
    )

    match = re.fullmatch(cache.CACHE_FOLDER_NAME_PATTERN, folder.name)
    assert match is not None
    expected_name = ext_source.program_source.entry_point.name + ("_pyext" if with_bindings else "")
    assert match["name"] == expected_name
    assert match["version_id"] == config.BUILD_CACHE_VERSION_ID
    assert match["build_context_id"] == (context_id if with_context_id else None)


_PROGRAM_MODULE = """
import gt4py.next as gtx

I = gtx.Dimension("I")
{blank_lines}
@gtx.field_operator
def scale(a: gtx.Field[[I], gtx.float64]) -> gtx.Field[[I], gtx.float64]:
    return a * {factor}


@gtx.program
def prog(a: gtx.Field[[I], gtx.float64], out: gtx.Field[[I], gtx.float64]):
    scale(a, out=out)
"""


def _write_program_module(
    folder: pathlib.Path, *, blank_lines: int = 0, factor: str = "2.0"
) -> pathlib.Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "program_module.py"
    path.write_text(_PROGRAM_MODULE.format(blank_lines="\n" * blank_lines, factor=factor))
    return path


def _lower_program(path: pathlib.Path) -> itir.Program:
    spec = importlib.util.spec_from_file_location(f"program_module_{id(path)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prog.gtir


def _translation_cache_key(
    path: pathlib.Path, args: arguments.CompileTimeArgs | None = None
) -> str:
    translation_cache = cache.persistent_translation_cache(
        _translation_step, "gtfn", config.BuildCacheLifetime.SESSION
    )
    return translation_cache.cache_key(
        workflow.ConcreteArtifact(_lower_program(path), args or arguments.CompileTimeArgs.empty())
    )


def _translation_step(inp):
    return inp


def test_translation_cache_key_ignores_source_location(tmp_path):
    path = _write_program_module(tmp_path / "a")
    shifted_path = _write_program_module(tmp_path / "b", blank_lines=7)
    moved_path = _write_program_module(tmp_path / "moved" / "a")

    key = _translation_cache_key(path)
    assert key == _translation_cache_key(shifted_path)
    assert key == _translation_cache_key(moved_path)

    def locations(p: pathlib.Path) -> set[tuple[str, int]]:
        return {
            (node.location.filename, node.location.line)
            for node in _lower_program(p).pre_walk_values().if_isinstance(itir.Node)
            if node.location is not None
        }

    assert {filename for filename, _ in locations(path)} == {str(path)}
    assert {filename for filename, _ in locations(moved_path)} == {str(moved_path)}
    lines = {line for _, line in locations(path)}
    assert {line for _, line in locations(shifted_path)} == {line + 7 for line in lines}


def test_translation_cache_key_distinguishes_programs(tmp_path):
    key = _translation_cache_key(_write_program_module(tmp_path / "a"))

    assert key != _translation_cache_key(_write_program_module(tmp_path / "b", factor="3.0"))
    other_args = arguments.CompileTimeArgs(
        args=(ts.ScalarType(kind=ts.ScalarKind.FLOAT64),),
        kwargs={},
        offset_provider={},
        argument_descriptor_contexts={},
    )
    assert key != _translation_cache_key(_write_program_module(tmp_path / "c"), other_args)


def test_translation_cache_key_is_reproducible_in_another_process(tmp_path):
    path = _write_program_module(tmp_path / "a")
    shifted_path = _write_program_module(tmp_path / "b", blank_lines=7)
    other_process = textwrap.dedent(
        f"""
        import pathlib
        from {__name__} import _translation_cache_key
        print(_translation_cache_key(pathlib.Path({str(shifted_path)!r})))
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", other_process],
        capture_output=True,
        text=True,
        check=True,
        env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
    )

    assert result.stdout.strip() == _translation_cache_key(path)
