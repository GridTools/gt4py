# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses

from gt4py.next.otf import artifacts, stages, workflow


@dataclasses.dataclass(frozen=True)
class OTFCompileWorkflow(
    workflow.NamedStepSequence[stages.CompilableProgramDef, artifacts.CompilationArtifact]
):
    """The typical compiled backend steps composed into a workflow."""

    translation: stages.TranslationStep
    bindings: workflow.Workflow[artifacts.ProgramSource, artifacts.ExtensionSource]
    compilation: workflow.Workflow[artifacts.ExtensionSource, artifacts.CompilationArtifact]

    def lookup(self, inp: stages.CompilableProgramDef) -> artifacts.CompilationArtifact | None:
        """Return the artifact of a completed build of `inp`, or None, without building.

        Requires the `translation` and `compilation` steps to support `lookup`.
        """
        if not (hasattr(self.translation, "lookup") and hasattr(self.compilation, "lookup")):
            return None
        program_source = self.translation.lookup(inp)
        if program_source is None:
            return None
        return self.compilation.lookup(self.bindings(program_source))
