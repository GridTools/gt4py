# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Test utility functions of the dace backend module."""

import dace
import pytest

from gt4py.next import common as gtx_common
from gt4py.next.program_processors.runners.dace.lowering import gtir_to_sdfg_utils


def test_safe_replace_symbolic():
    assert gtir_to_sdfg_utils.safe_replace_symbolic(
        dace.symbolic.pystr_to_symbolic("x*x + y"), symbol_mapping={"x": "y", "y": "x"}
    ) == dace.symbolic.pystr_to_symbolic("y*y + x")


def test_as_map_variable():
    dim = gtx_common.Dimension("IDim")
    assert gtir_to_sdfg_utils.as_map_variable(dim) == gtir_to_sdfg_utils.get_map_variable(dim)
    assert gtir_to_sdfg_utils.as_map_variable("i_j") == "i_j"
