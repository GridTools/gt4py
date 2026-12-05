# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Generator
from typing import Any, TypeVar, overload

import gt4py.eve as eve
import gt4py.next.common as common
import gt4py.next.errors.exceptions as exceptions


_column_ranges: contextvars.ContextVar[tuple[common.DimensionRange, ...]] = contextvars.ContextVar(
    "_column_ranges"
)
_offset_provider: contextvars.ContextVar[common.OffsetProvider] = contextvars.ContextVar(
    "_offset_provider"
)


_T = TypeVar("_T")


_NO_DEFAULT_SENTINEL: Any = object()


@overload
def get_column_ranges() -> tuple[common.DimensionRange, ...]: ...


@overload
def get_column_ranges(default: _T) -> tuple[common.DimensionRange, ...] | _T: ...


def get_column_ranges(
    default: _T = _NO_DEFAULT_SENTINEL,
) -> tuple[common.DimensionRange, ...] | _T:
    """Ranges of the column (scan) dimensions in the current embedded execution context."""
    result = _column_ranges.get(default)
    if result is _NO_DEFAULT_SENTINEL:
        raise exceptions.EmbeddedExecutionError(
            "No column ranges set in the current embedded execution context."
        )
    return result


@overload
def get_offset_provider() -> common.OffsetProvider: ...


@overload
def get_offset_provider(default: _T) -> common.OffsetProvider | _T: ...


def get_offset_provider(default: _T = _NO_DEFAULT_SENTINEL) -> common.OffsetProvider | _T:
    """Offset provider used in the current embedded iterator closure execution context."""
    result = _offset_provider.get(default)
    if result is _NO_DEFAULT_SENTINEL:
        raise exceptions.EmbeddedExecutionError(
            "No offset provider set in the current embedded iterator closure execution context."
        )
    return result


@contextlib.contextmanager
def update(
    *,
    column_ranges: tuple[common.DimensionRange, ...] | eve.NothingType = eve.NOTHING,
    offset_provider: common.OffsetProviderLike | eve.NothingType = eve.NOTHING,
) -> Generator[None, None, None]:
    """
    Context handler updating the current embedded context with the provided values.

    The offset provider is keyed by tags in the context. A provider keyed by declarations is
    normalized, and its tables are checked against them (see
    `common.as_tag_keyed_offset_provider`); string keys are taken as the offset tags of
    hand-written IR.
    """

    column_ranges_token, offset_provider_token = None, None
    if column_ranges is not eve.NOTHING:
        assert not isinstance(column_ranges, eve.NothingType)
        column_ranges_token = _column_ranges.set(column_ranges)
    if offset_provider is not eve.NOTHING:
        assert not isinstance(offset_provider, eve.NothingType)
        offset_provider_token = _offset_provider.set(
            common.as_tag_keyed_offset_provider(offset_provider, strict=False)
        )

    try:
        yield None
    finally:
        if column_ranges is not eve.NOTHING:
            assert column_ranges_token is not None
            _column_ranges.reset(column_ranges_token)
        if offset_provider is not eve.NOTHING:
            assert offset_provider_token is not None
            _offset_provider.reset(offset_provider_token)


def within_valid_context() -> bool:
    return _offset_provider.get(SENTINEL := object()) is not SENTINEL
