# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import gt4py.next.common as common

from next_tests.unit_tests.common_tests.dims import ECDim, IDim, KDim


class TestDimensionKeyedConfiguration:
    """String-keyed configuration naming dimensions: `symbolic_domain_sizes`."""

    def test_symbolic_domain_sizes_accept_dimensions(self):
        sizes = common.normalize_symbolic_domain_sizes(
            {ECDim: "n_cells", common.dimension_definition(IDim): "n_i", KDim.tag: "n_k"}
        )
        assert sizes == {ECDim.tag: "n_cells", IDim.tag: "n_i", KDim.tag: "n_k"}

    @pytest.mark.parametrize("key", ["Cell", "pkg.mod.Cell"])  # bare names never match a tag
    def test_symbolic_domain_sizes_reject_keys_that_never_match(self, key):
        with pytest.raises(ValueError, match="symbolic_domain_sizes"):
            common.normalize_symbolic_domain_sizes({key: "n"})

    def test_gtfn_symbolic_domain_sizes_are_normalized(self):
        from gt4py._core import definitions as core_defs
        from gt4py.next.program_processors.codegens.gtfn import gtfn_module

        step = gtfn_module.GTFNTranslationStep(
            device_type=core_defs.DeviceType.CPU, symbolic_domain_sizes={ECDim: "n_cells"}
        )
        assert step.symbolic_domain_sizes == {ECDim.tag: "n_cells"}
        with pytest.raises(ValueError, match="never match"):
            gtfn_module.GTFNTranslationStep(
                device_type=core_defs.DeviceType.CPU, symbolic_domain_sizes={"Cell": "n_cells"}
            )
