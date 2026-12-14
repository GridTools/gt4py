# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import gt4py.next.common as common

from next_tests.unit_tests.common_tests.dims import CARTESIAN_SHIFT_CASES


class TestCartesianConnectivity:
    def test_for_translation(self):
        offset = 5
        I = common.Dimension("I")

        result = common.CartesianConnectivity.for_translation(I, offset)
        assert isinstance(result, common.CartesianConnectivity)
        assert result.domain_dim == I
        assert result.codomain == I
        assert result.offset == offset

    def test_for_relocation(self):
        I = common.Dimension("I")
        I_half = common.Dimension("I_half")

        result = common.CartesianConnectivity.for_relocation(I, I_half)
        assert isinstance(result, common.CartesianConnectivity)
        assert result.domain_dim == I_half
        assert result.codomain == I
        assert result.offset == 0

    @pytest.mark.parametrize("dim, offset, exp_codomain, exp_offset", CARTESIAN_SHIFT_CASES)
    def test_connectivity_for_cartesian_shift(self, dim, offset, exp_codomain, exp_offset):
        conn = common.connectivity_for_cartesian_shift(dim, offset)
        assert conn.domain_dim == dim
        assert conn.codomain == exp_codomain
        assert conn.offset == exp_offset
