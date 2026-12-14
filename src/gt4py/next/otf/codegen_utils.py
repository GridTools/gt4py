# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from typing import Final

from gt4py.eve import utils as eve_utils
from gt4py.next import common
from gt4py.next.type_system import type_specifications as ts


def pytype_to_cpptype(t: ts.ScalarType | str) -> str:
    if isinstance(t, ts.ScalarType):
        t = t.kind.name.lower()
    try:
        return {
            "float32": "float",
            "float64": "double",
            "int8": "std::int8_t",
            "uint8": "std::uint8_t",
            "int16": "std::int16_t",
            "uint16": "std::uint16_t",
            "int32": "std::int32_t",
            "uint32": "std::uint32_t",
            "int64": "std::int64_t",
            "uint64": "std::uint64_t",
            "bool": "bool",
            "string": "string",
        }[t]
    except KeyError:
        raise TypeError(f"Unsupported type '{t}'.") from None


# The characters a tag may have that are not valid in an identifier, by the letter that follows
# the underscore in their escape. The table must cover every such character a dimension or offset
# tag can contain (`.`, `:`, `[`, `]`, and `_` itself); the tag grammar is defined in
# `gt4py.next.common.dimensions`.
_CODEGEN_NAME_ESCAPER: Final = eve_utils.strings.CharEscaper(
    {"u": "_", "d": ".", "c": ":", "l": "[", "r": "]"}
)


def codegen_name(tag: common.Tag) -> str:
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
    """
    return _CODEGEN_NAME_ESCAPER.escape(tag)


def tag_from_codegen_name(name: str) -> common.Tag:
    """
    Recover the tag mangled by `codegen_name`.

    Examples:
        >>> tag_from_codegen_name("mod_cV2E_dLocal")
        'mod:V2E.Local'
        >>> tag_from_codegen_name(codegen_name("a_b.c"))
        'a_b.c'
    """
    try:
        return _CODEGEN_NAME_ESCAPER.unescape(name)
    except ValueError:
        raise ValueError(f"'{name}' is not a mangled dimension or offset tag.") from None
