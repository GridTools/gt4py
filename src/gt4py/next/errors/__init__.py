# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Contains the exception classes and other utilities for error handling."""

from . import excepthook  # Necessary for replacing the sys.excepthook # noqa: F401 [unused-import]
from .exceptions import (
    CompilationError,
    DSLError,
    DSLTypeError,
    InvalidAnnotationError,
    InvalidParameterAnnotationError,
    MissingArgumentError,
    MissingAttributeError,
    MissingParameterAnnotationError,
    NonConstantClosureVariableError,
    UndefinedSymbolError,
    UnsupportedClosureVariableError,
    UnsupportedPythonFeatureError,
)


__all__ = [
    "CompilationError",
    "DSLError",
    "DSLTypeError",
    "InvalidAnnotationError",
    "InvalidParameterAnnotationError",
    "MissingArgumentError",
    "MissingAttributeError",
    "MissingParameterAnnotationError",
    "NonConstantClosureVariableError",
    "UndefinedSymbolError",
    "UnsupportedClosureVariableError",
    "UnsupportedPythonFeatureError",
]
