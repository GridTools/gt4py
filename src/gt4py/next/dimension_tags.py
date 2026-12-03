# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Dimension tags: their spelling in generated code and their resolution back to classes.

A dimension's tag is its qualified Python name, `module:qualname` (see ADR 0030).
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib
import re
from collections.abc import Iterator, Mapping
from typing import Any, Final, Optional, cast

from gt4py.next import common
from gt4py.next.common import Dimension, DimensionRef, Tag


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


#: Set while `bind_dimension_classes` is active: tag -> the class `resolve` must answer with.
_DIMENSION_CLASS_BINDINGS: contextvars.ContextVar[Optional[dict[Tag, Dimension]]] = (
    contextvars.ContextVar("_DIMENSION_CLASS_BINDINGS", default=None)
)


@contextlib.contextmanager
def bind_dimension_classes(classes: Mapping[DimensionRef, Dimension]) -> Iterator[None]:
    """
    Make `resolve` answer with these classes (e.g. a program's own declarations) for their tags.

    A program loaded after its dimensions were redefined (a re-run notebook cell) must run on
    the classes it was declared with, not on whatever its tags import now. Other tags still
    resolve by import.
    """
    token = _DIMENSION_CLASS_BINDINGS.set({ref.tag: cls for ref, cls in classes.items()})
    try:
        yield
    finally:
        _DIMENSION_CLASS_BINDINGS.reset(token)


def resolve(dim: Tag | DimensionRef) -> Dimension:
    """
    Return the dimension class a tag or ref names, by importing it.

    Only for code running in the user's process that needs the class back (the roundtrip backend);
    the compile path works on `DimensionRef` values. Not memoized, so a dimension redefined in a
    re-run notebook cell resolves to the new class. A staggered tag, `<owner tag>[<base tag>]`, is
    resolved by subscripting the owner.

    Args:
        dim: A dimension tag, or a ref (whose kind and category must then match the class).

    Returns:
        The dimension class.

    Raises:
        ValueError: If the module is not importable, the attribute walk fails, or a given ref
            does not describe the class found (e.g. it was redefined with another kind).

    Examples:
        >>> resolve("gt4py.next.common:DimensionIndex") is common.DimensionIndex
        True
    """
    if isinstance(dim, DimensionRef):
        cls = resolve(dim.tag)
        if (found := common.dimension_ref(cls)) != dim:
            raise ValueError(
                f"'{dim.tag}' resolves to '{found!r}', which does not match '{dim!r}'."
            )
        return cls

    tag = dim
    if (bindings := _DIMENSION_CLASS_BINDINGS.get()) is not None and (
        bound := bindings.get(tag)
    ) is not None:
        return bound
    if (parts := common.split_parametrized_tag(tag)) is not None:
        owner_tag, base_tag = parts
        owner = resolve(owner_tag)
        if not isinstance(owner, common.StaggeredMeta):
            raise ValueError(
                f"Cannot resolve tag '{tag}': '{owner_tag}' is not a parametrized dimension."
            )
        return owner[resolve(base_tag)]  # type: ignore[index] # a StaggeredMeta, checked

    module_name, sep, qualname = tag.partition(":")
    if not sep:
        raise ValueError(f"'{tag}' is not a dimension tag ('module:qualname').")
    try:
        obj: Any = importlib.import_module(module_name)
    except ImportError as ex:
        raise ValueError(
            f"Cannot resolve dimension tag '{tag}': module '{module_name}' is not importable. A"
            " dimension referenced from the IR must be declared at module level in an importable"
            " module."
        ) from ex
    for attr in qualname.split("."):
        try:
            obj = getattr(obj, attr)
        except AttributeError as ex:
            raise ValueError(
                f"Cannot resolve dimension tag '{tag}': '{module_name}' has no attribute '{qualname}'."
            ) from ex
    if not isinstance(obj, common.DimensionMeta):
        raise ValueError(f"Tag '{tag}' resolves to '{obj}', which is not a dimension.")
    return cast(Dimension, obj)
