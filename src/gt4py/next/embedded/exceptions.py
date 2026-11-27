# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import functools
import inspect
import pathlib
import sys

import gt4py
from gt4py.eve import SourceLocation
from gt4py.next import common
from gt4py.next.errors import exceptions as gt4py_exceptions


class IndexOutOfBounds(gt4py_exceptions.GT4PyError):
    domain: common.Domain
    indices: common.AnyIndexSpec
    index: common.AnyIndexElement
    dim: common.Dimension

    def __init__(
        self,
        domain: common.Domain,
        indices: common.AnyIndexSpec,
        index: common.AnyIndexElement,
        dim: common.Dimension,
    ):
        super().__init__(
            f"Out of bounds: slicing {domain} with index `{indices}`, `{index}` is out of bounds in dimension `{dim}`."
        )
        self.domain = domain
        self.indices = indices
        self.index = index
        self.dim = dim


class NonContiguousDomain(gt4py_exceptions.GT4PyError):
    """Describes an error where a domain would become non-contiguous after an operation."""

    detail: str

    def __init__(self, detail: str):
        super().__init__(f"Operation would result in a non-contiguous domain: `{detail}`.")
        self.detail = detail


_INTERNAL_FILES_PREFIXES = (str(pathlib.Path(gt4py.__file__).parent), functools.__file__)


def traced_shift_distance(dim: common.Dimension) -> gt4py_exceptions.NonStaticShiftError:
    """The error for a shift along `dim` by a traced value, located at the shift in user code."""
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename.startswith(
        _INTERNAL_FILES_PREFIXES
    ):
        frame = frame.f_back
    pos = inspect.getframeinfo(frame).positions
    location = (
        SourceLocation(
            frame.f_code.co_filename,
            pos.lineno,
            pos.col_offset + 1,
            pos.end_lineno,
            pos.end_col_offset + 1 if pos.end_col_offset is not None else None,
        )
        if pos is not None and pos.lineno is not None and pos.col_offset is not None
        else None
    )
    return gt4py_exceptions.NonStaticShiftError(location, dim.value)
