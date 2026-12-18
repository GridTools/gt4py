# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from gt4py import eve
from gt4py.next.type_system import type_specifications as ts


class ImmutableLeafSharingTranslator(eve.NodeTranslator):
    """`NodeTranslator` returning leaves of `IMMUTABLE_LEAF_TYPES` as-is instead of deep-copying them.

    Instances of these types must never be mutated in place.
    """

    IMMUTABLE_LEAF_TYPES = (*eve.NodeTranslator.IMMUTABLE_LEAF_TYPES, ts.TypeSpec)
