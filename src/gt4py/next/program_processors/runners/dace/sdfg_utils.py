# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any, Final


#: How to fix an array argument that does not have the constant stride the SDFG
#: was specialized for, see `stride_mismatch_message()`.
STRIDE_MISMATCH_HINT: Final[str] = (
    "The program was compiled for the memory layout of the backend allocator:"
    " allocate the argument with the backend as allocator, or build the toolchain"
    " with 'use_backend_allocator_layout=False'."
)


def stride_mismatch_message(arg_label: str, dim_index: int, expected: int, actual: Any) -> str:
    """Error message for an array argument without the expected constant stride.

    Args:
        arg_label: Name of the program argument, or of the connectivity.
        dim_index: Position of the dimension in the array.
        expected: The constant stride the SDFG was specialized for, in elements.
        actual: The stride of the argument, in elements.
    """
    return (
        f"Array stride mismatch in dimension {dim_index} of '{arg_label}':"
        f" expected {expected}, got {actual}. {STRIDE_MISMATCH_HINT}"
    )


def is_compile_time_size(expr: Any) -> bool:
    """Check whether an expression is a non-negative integer literal.

    A non-negative integer literal can be used as a compile-time size or stride.

    The expression is typically an element of an SDFG array shape or stride:
    either a concrete integer (Python `int`, `numpy` or `sympy` integer) or a
    symbolic expression involving SDFG symbols. Note that negative literals
    (e.g. `-1`) return `False`, which matches the intent of the call sites
    (shapes, strides and iteration counts are non-negative).

    NOTE: The current implementation relies on string conversion, which is much
    cheaper than `dace.symbolic.issymbolic()`. Benchmarking on the optimization
    pipeline showed that the string check is the fastest and most robust way.

    Args:
        expr: The value to check, e.g. an element of an SDFG array shape or stride.

    Returns:
        `True` if `expr` is a non-negative integer literal, `False` if it is
        a symbol or a symbolic expression.

    Examples:
        >>> is_compile_time_size(3)
        True
        >>> is_compile_time_size(1 / 3)
        False
        >>> import sympy
        >>> is_compile_time_size(sympy.Rational(1, 3))
        False
        >>> is_compile_time_size(sympy.Symbol("N"))
        False
    """
    return str(expr).isdigit()
