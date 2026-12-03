# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Dimension tags: their spelling in generated code.

A dimension's tag is its qualified Python name, `module:qualname` (see ADR 0030).
"""

from __future__ import annotations

import re
from typing import Final

from gt4py.next.common import Tag


_CODEGEN_UNESCAPE: Final = {"u": "_", "d": ".", "c": ":", "l": "[", "r": "]"}


def codegen_name(tag: Tag) -> str:
    """
    Mangle a dimension or offset tag into a valid generated identifier.

    Dots, colons and brackets are escaped, and so is the underscore: every `_` in the result
    starts a two-character escape, which keeps the mapping injective.

    Args:
        tag: A dimension or offset tag, i.e. a qualified Python name.

    Returns:
        A valid identifier, unique for each distinct `tag`.

    Examples:
        >>> codegen_name("mod:V2E.Local")
        'mod_cV2E_dLocal'
        >>> codegen_name("a_b.c")
        'a_ub_dc'
        >>> from_codegen_name(codegen_name("my__mod:X"))
        'my__mod:X'
    """
    # `_` first, so the underscores introduced by the other escapes are not re-escaped
    return (
        tag.replace("_", "_u")
        .replace(".", "_d")
        .replace(":", "_c")
        .replace("[", "_l")
        .replace("]", "_r")
    )


def from_codegen_name(name: str) -> Tag:
    """
    Recover a tag from the identifier `codegen_name` produced for it.

    Args:
        name: An identifier produced by `codegen_name`.

    Returns:
        The original tag.

    Examples:
        >>> from_codegen_name("mod_cV2E_dLocal")
        'mod:V2E.Local'
    """
    return re.sub(r"_([udclr])", lambda m: _CODEGEN_UNESCAPE[m.group(1)], name)
