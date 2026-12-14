# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import re
from typing import Final, Literal, Optional

import dace

from gt4py.next import common as gtx_common
from gt4py.next.iterator import builtins as gtir_builtins
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.otf import codegen_utils
from gt4py.next.program_processors.runners.dace.lowering import gtir_python_codegen
from gt4py.next.type_system import type_specifications as ts


# arrays for connectivity tables use the following prefix
CONNECTIVITY_INDENTIFIER_PREFIX: Final[str] = "gt_conn_"
CONNECTIVITY_INDENTIFIER_RE: Final[re.Pattern] = re.compile(r"^gt_conn_(\S+)$")

# regex for field size/stride symbol name
FIELD_SYMBOL_RE: Final[re.Pattern] = re.compile(r"^__(\S+)_(\S+)_(size|stride)$")

# element data type for field size/stride symbols
FIELD_SYMBOL_DTYPE: Final[dace.typeclass] = getattr(dace, gtir_builtins.INTEGER_INDEX_BUILTIN)


def as_dace_type(type_: ts.ScalarType) -> dace.typeclass:
    """Converts GT4Py scalar type to corresponding DaCe type."""

    match type_.kind:
        case ts.ScalarKind.BOOL:
            return dace.bool_
        case ts.ScalarKind():
            return getattr(dace, type_.kind.name.lower())
        case _:
            raise ValueError(f"Scalar type '{type_}' not supported.")


def as_itir_type(dtype: dace.typeclass) -> ts.ScalarType:
    """Get GT4Py scalar representation of a DaCe type."""
    type_name = str(dtype.as_numpy_dtype())
    try:
        kind = getattr(ts.ScalarKind, type_name.upper())
    except AttributeError as ex:
        raise ValueError(f"Data type {type_name} not supported.") from ex
    return ts.ScalarType(kind)


def connectivity_identifier(offset: str) -> str:
    """Name of the SDFG array holding the connectivity of an offset-provider key."""
    return f"{CONNECTIVITY_INDENTIFIER_PREFIX}{codegen_utils.codegen_name(offset)}"


def _connectivity_offset(
    name: str, offset_provider_type: gtx_common.OffsetProviderType
) -> Optional[str]:
    """The offset-provider key whose connectivity array is called `name`, if any."""
    if not name.startswith(CONNECTIVITY_INDENTIFIER_PREFIX):
        return None
    try:
        offset = codegen_utils.tag_from_codegen_name(
            name.removeprefix(CONNECTIVITY_INDENTIFIER_PREFIX)
        )
    except ValueError:
        return None
    # `connectivity_identifier(offset) == name`: the inverse accepts only what the mangling produces
    if (
        gtx_common.has_offset(offset_provider_type, offset)
        and connectivity_identifier(offset) == name
    ):
        return offset
    return None


def is_connectivity_identifier(
    name: str, offset_provider_type: gtx_common.OffsetProviderType | None = None
) -> bool:
    if offset_provider_type is None:
        # If no offset provider type is provided, we assume there is a connectivity identifier
        # that matches the CONNECTIVITY_INDENTIFIER_RE.
        return CONNECTIVITY_INDENTIFIER_RE.match(name) is not None
    return _connectivity_offset(name, offset_provider_type) is not None


def _field_symbol(
    field_name: str,
    dim: type[gtx_common.Dimension],
    sym: Literal["size", "stride"],
    offset_provider_type: gtx_common.OffsetProviderType | None,
) -> dace.symbol:
    if CONNECTIVITY_INDENTIFIER_RE.match(field_name) is None:
        name = f"__{field_name}_{codegen_utils.codegen_name(dim.tag)}_{sym}"
    else:  # a connectivity field
        assert offset_provider_type is not None
        offset = _connectivity_offset(field_name, offset_provider_type)
        assert offset is not None
        conn_type = offset_provider_type[offset]
        assert isinstance(conn_type, gtx_common.NeighborConnectivityType)
        if dim == conn_type.source_dim:
            name = f"__{field_name}_source_{sym}"
        elif dim == conn_type.neighbor_dim:
            name = f"__{field_name}_neighbor_{sym}"
        else:
            raise ValueError(f"Unexpect dimension '{dim}' for '{offset}' connectivity.")
    return dace.symbol(name, FIELD_SYMBOL_DTYPE)


def field_size_symbol(
    field_name: str,
    dim: type[gtx_common.Dimension],
    offset_provider_type: gtx_common.OffsetProviderType,
) -> dace.symbol:
    return _field_symbol(field_name, dim, "size", offset_provider_type)


def field_stride_symbol(
    field_name: str,
    dim: type[gtx_common.Dimension],
    offset_provider_type: gtx_common.OffsetProviderType | None = None,
) -> dace.symbol:
    return _field_symbol(field_name, dim, "stride", offset_provider_type)


def _range_symbol_name(field_name: str, dim: type[gtx_common.Dimension]) -> str:
    """Common part of the name for the range start/stop symbols."""
    field_range = im.call("get_domain_range")(field_name, dim)
    return gtir_python_codegen.get_source(field_range)


def range_start_symbol(field_name: str, dim: type[gtx_common.Dimension]) -> dace.symbol:
    """Format name of the start symbol for domain range."""
    name = f"{_range_symbol_name(field_name, dim)}_0"
    return dace.symbol(name, FIELD_SYMBOL_DTYPE)


def range_stop_symbol(field_name: str, dim: type[gtx_common.Dimension]) -> dace.symbol:
    """Format name of the stop symbol for domain range."""
    name = f"{_range_symbol_name(field_name, dim)}_1"
    return dace.symbol(name, FIELD_SYMBOL_DTYPE)


def filter_connectivity_types(
    offset_provider_type: gtx_common.OffsetProviderType,
) -> dict[str, gtx_common.NeighborConnectivityType]:
    """
    Filter offset provider types of type `NeighborConnectivityType`.

    In other words, filter out the cartesian offset providers.
    """
    return {
        offset: conn
        for offset, conn in offset_provider_type.items()
        if isinstance(conn, gtx_common.NeighborConnectivityType)
    }
