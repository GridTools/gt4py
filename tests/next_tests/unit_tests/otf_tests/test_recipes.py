# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses

from gt4py.next.otf import recipes, workflow


@dataclasses.dataclass(frozen=True)
class _LookupCompiler:
    built: tuple[str, ...]

    def __call__(self, source: str) -> str:
        return source

    def lookup(self, source: str) -> str | None:
        return source if source in self.built else None


def _cached_translation(calls: list[str]) -> workflow.CachedStep:
    def translation(inp: str) -> str:
        calls.append(inp)
        return inp

    return workflow.CachedStep.in_memory(step=translation, input_fingerprinter=lambda x: x)


def test_compile_workflow_lookup_composes_step_lookups():
    calls: list[str] = []
    translation = _cached_translation(calls)
    compile_workflow = recipes.OTFCompileWorkflow(
        translation=translation,
        bindings=lambda src: f"{src}_bound",
        compilation=_LookupCompiler(built=("built_bound", "untranslated_bound")),
    )
    translation("built")
    translation("not_built")

    assert compile_workflow.lookup("built") == "built_bound"
    assert compile_workflow.lookup("not_built") is None
    assert compile_workflow.lookup("untranslated") is None
    assert calls == ["built", "not_built"]


def test_compile_workflow_lookup_needs_lookup_on_every_step():
    translation = _cached_translation([])
    translation("built")
    compile_workflow = recipes.OTFCompileWorkflow(
        translation=translation, bindings=lambda src: src, compilation=lambda src: src
    )

    assert compile_workflow.lookup("built") is None
