# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


import re
from typing import Final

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


# `_` is escaped too, so every `_` in a result starts an escape: the mapping is injective.
_ESCAPES: Final = {"_": "u", ".": "d", ":": "c", "<": "a", ">": "b"}
_TO_NAME: Final = str.maketrans({char: "_" + letter for char, letter in _ESCAPES.items()})
_FROM_NAME: Final = {letter: char for char, letter in _ESCAPES.items()}


def codegen_name(tag: common.Tag) -> str:
    """
    Mangle a dimension or offset tag into a name for generated code.

    `.`, `:`, `<`, `>` and `_` are escaped as `_` plus a letter. Every `_` in the result starts an
    escape, so distinct tags give distinct names. Other characters are kept, so the result is an
    identifier when the rest of the tag is made of identifier characters, as for a dimension tag.
    Nothing else is checked: an offset name such as `class`, `A-B` or `1x` is kept as it is.

    Args:
        tag: A dimension or offset tag.

    Returns:
        A name without `.`, `:`, `<` and `>`, different for each distinct `tag`.

    Examples:
        >>> codegen_name("mod:V2E.Local")
        'mod_cV2E_dLocal'
        >>> codegen_name("a_b.c")
        'a_ub_dc'
    """
    return tag.translate(_TO_NAME)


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
        return re.sub(r"_(.?)", lambda m: _FROM_NAME[m[1]], name, flags=re.DOTALL)
    except KeyError:
        raise ValueError(f"'{name}' is not a mangled dimension or offset tag.") from None
