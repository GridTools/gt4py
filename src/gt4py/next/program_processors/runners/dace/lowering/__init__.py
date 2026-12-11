# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from gt4py.next.program_processors.runners.dace.lowering.gtir_to_sdfg import lower_program_to_sdfg
from gt4py.next.program_processors.runners.dace.lowering.gtir_to_sdfg_utils import (
    as_map_variable,
    flatten_tuple_fields,
    get_dimension_tag_from_map_variable,
    get_map_variable,
    safe_replace_symbolic,
)


__all__ = [
    "as_map_variable",
    "flatten_tuple_fields",
    "get_dimension_tag_from_map_variable",
    "get_map_variable",
    "lower_program_to_sdfg",
    "safe_replace_symbolic",
]
