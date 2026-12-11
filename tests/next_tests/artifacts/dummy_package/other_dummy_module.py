# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import gt4py.next as gtx
from next_tests.integration_tests import cases


@gtx.field_operator
def field_op_sample(a: cases.IKField) -> cases.IKField:
    return a + a
