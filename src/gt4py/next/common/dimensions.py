# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import dataclasses
import enum
import functools
import types
from collections.abc import Iterable, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    NamedTuple,
    TypeAlias,
    TypeGuard,
    TypeVar,
    TypeVarTuple,
    Unpack,
    cast,
    overload,
)

from gt4py._core import definitions as core_defs
from gt4py.eve import utils
from gt4py.eve.type_definitions import StrEnum
from gt4py.next.common import ranges


if TYPE_CHECKING:
    from gt4py.next.common import connectivities, domains
else:
    # Higher layers, only needed when a `Dimension` operator is called (not seen by `tach`)
    # TODO(egparedes): decide in #2899 if the `Dimension` operators (`I + 1`, `I < 1`) are core
    #   functionality or an embedded implementation. In the latter case, register them lazily
    #   (as done for the fbuiltins) and remove this dependency.
    connectivities = utils.lazy_import_module(".connectivities")
    domains = utils.lazy_import_module(".domains")


DimT = TypeVar("DimT", bound="Dimension")  # , covariant=True)
DimT_co = TypeVar("DimT_co", bound="Dimension", covariant=True)
ShapeTs = TypeVarTuple("ShapeTs")


class Dims(tuple[Unpack[ShapeTs]]): ...


DimsT = TypeVar("DimsT", bound=Dims, covariant=True)


DomainDimT = TypeVar("DomainDimT", bound="Dimension")


Tag: TypeAlias = str


@enum.unique
class DimensionKind(StrEnum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    LOCAL = "local"

    def __str__(self) -> str:
        return self.value


_DIM_KIND_ORDER = {DimensionKind.HORIZONTAL: 0, DimensionKind.LOCAL: 1, DimensionKind.VERTICAL: 2}


@dataclasses.dataclass(frozen=True)
class Dimension:
    value: str
    kind: DimensionKind = dataclasses.field(default=DimensionKind.HORIZONTAL)

    def __str__(self) -> str:
        return f"{self.value}[{self.kind}]"

    def __call__(self, val: int) -> NamedIndex:
        return NamedIndex(self, val)

    def __add__(self, offset: int | float) -> connectivities.Connectivity:
        return connectivities.connectivity_for_cartesian_shift(self, offset)

    def __sub__(self, offset: int | float) -> connectivities.Connectivity:
        return self + (-offset)

    def __gt__(self, value: core_defs.IntegralScalar) -> domains.Domain:
        return domains.Domain(
            dims=(self,), ranges=(ranges.UnitRange(value + 1, ranges.Infinity.POSITIVE),)
        )

    def __ge__(self, value: core_defs.IntegralScalar) -> domains.Domain:
        return domains.Domain(
            dims=(self,), ranges=(ranges.UnitRange(value, ranges.Infinity.POSITIVE),)
        )

    def __lt__(self, value: core_defs.IntegralScalar) -> domains.Domain:
        return domains.Domain(
            dims=(self,), ranges=(ranges.UnitRange(ranges.Infinity.NEGATIVE, value),)
        )

    def __le__(self, value: core_defs.IntegralScalar) -> domains.Domain:
        return domains.Domain(
            dims=(self,), ranges=(ranges.UnitRange(ranges.Infinity.NEGATIVE, value + 1),)
        )

    @overload  # type: ignore[override]  # incompatible with supertype `object.__eq__` which returns `bool`.
    def __eq__(self, value: Dimension) -> bool: ...
    @overload
    def __eq__(self, value: core_defs.IntegralScalar) -> domains.Domain: ...
    def __eq__(self, value: Dimension | core_defs.IntegralScalar) -> bool | domains.Domain:
        if isinstance(value, Dimension):
            return self.value == value.value and self.kind == value.kind
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            return domains.Domain(dims=(self,), ranges=(ranges.UnitRange(value, value + 1),))
        # This will fallback to default identity comparison if reflection also returns `NotImplemented`,
        # which does identity comparison, see https://docs.python.org/3/reference/datamodel.html#object.__eq__.
        return NotImplemented

    @overload  # type: ignore[override]  # incompatible with supertype `object.__ne__` which returns `bool`.
    def __ne__(self, value: Dimension) -> bool: ...
    @overload
    def __ne__(self, value: core_defs.IntegralScalar) -> domains.Domain: ...
    def __ne__(self, value: Dimension | core_defs.IntegralScalar) -> bool | domains.Domain:
        if isinstance(value, Dimension):
            return self.value != value.value or self.kind != value.kind
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            raise NotImplementedError(
                "'Dimension.__ne__' with an integer value produces two disjoint domains, "
                "which is not supported. Use 'concat_where(dim < value, ...) "
                "concat_where(dim > value, ...)' to express the condition, see ADR 22."
            )
        return NotImplemented


if TYPE_CHECKING:
    # These exist as on-the fly replacements for Dimension instances
    # (which are not types) during typechecking (with mypy). We can
    # track up to four distinct dimensions at a time, everything beyond
    # becomes AnyDim

    @dataclasses.dataclass(frozen=True)
    class _DimA(Dimension): ...

    @dataclasses.dataclass(frozen=True)
    class _DimB(Dimension): ...

    @dataclasses.dataclass(frozen=True)
    class _DimC(Dimension): ...

    @dataclasses.dataclass(frozen=True)
    class _DimD(Dimension): ...

    @dataclasses.dataclass(frozen=True)
    class _AnyDim(Dimension): ...


_STAGGERED_PREFIX = "_Staggered"


def is_staggered(dim: Dimension) -> bool:
    """Return whether `dim` is a staggered dimension."""
    return dim.value.startswith(_STAGGERED_PREFIX)


def flip_staggered(dim: Dimension) -> Dimension:
    """Return the staggered counterpart of `dim`."""
    if is_staggered(dim):
        return Dimension(dim.value[len(_STAGGERED_PREFIX) :], dim.kind)
    else:
        return Dimension(f"{_STAGGERED_PREFIX}{dim.value}", dim.kind)


def as_non_staggered(dim: Dimension) -> Dimension:
    """Return the non-staggered base dimension of `dim` (`dim` itself if already non-staggered)."""
    if is_staggered(dim):
        return flip_staggered(dim)
    return dim


def cartesian_shift(dim: Dimension, offset: int | float) -> tuple[int, Dimension]:
    """
    Return the integral index offset and the codomain of shifting `dim` by `offset`.

    An integer `offset` shifts within `dim` (the codomain stays `dim`). A half-integer `offset`
    (fractional part `0.5`) shifts to the staggered counterpart of `dim` (the codomain becomes
    `flip_staggered(dim)`).

    The half-integer case encodes the convention that a staggered index sits half a cell *below*
    its base index (see ADR 0026): `IHalf(0)` is the edge below `I(0)`. Because of this asymmetry,
    shifting out of a non-staggered dimension needs a `+1` index correction that shifting out of a
    staggered dimension does not, e.g. `I + 0.5` maps `I(i)` to `IHalf(i+1)` (position `i+½`) while
    `IHalf + 0.5` maps `IHalf(i)` to `I(i)`.

    Examples:
        >>> I = Dimension("I")
        >>> cartesian_shift(I, 2)
        (2, Dimension(value='I', kind=<DimensionKind.HORIZONTAL: 'horizontal'>))
        >>> cartesian_shift(I, 0.5)
        (1, Dimension(value='_StaggeredI', kind=<DimensionKind.HORIZONTAL: 'horizontal'>))
        >>> cartesian_shift(flip_staggered(I), 0.5)
        (0, Dimension(value='I', kind=<DimensionKind.HORIZONTAL: 'horizontal'>))
    """
    integral_offset, staggered_offset = divmod(offset, 1)
    if staggered_offset == 0.5:
        if not is_staggered(dim):
            integral_offset += 1
        return int(integral_offset), flip_staggered(dim)
    else:
        assert staggered_offset == 0
        return int(integral_offset), dim


def order_dimensions(dims: Iterable[Dimension]) -> list[Dimension]:
    """Find the canonical ordering of the dimensions in `dims`."""
    if sum(1 for dim in dims if dim.kind == DimensionKind.LOCAL) > 1:
        raise ValueError("There are more than one dimension with DimensionKind 'LOCAL'.")
    return sorted(
        dims,
        key=lambda dim: (
            _DIM_KIND_ORDER[dim.kind],
            as_non_staggered(dim).value,
        ),
    )


def check_dims(dims: Sequence[Dimension]) -> None:
    _check_dims(tuple(dims))


@functools.cache
def _check_dims(dims: tuple[Dimension, ...]) -> None:
    # A dimension and its staggered counterpart (i.e. sharing the same non-staggered base dimension)
    # denote different grid locations and must not appear together in the same field/domain: mixing
    # them is ambiguous (it makes `order_dimensions` non-total and produces duplicate backend tags).
    seen: dict[Dimension, Dimension] = {}
    for dim in dims:
        base = as_non_staggered(dim)
        if base in seen:
            raise ValueError(
                f"Dimensions '{seen[base]}' and '{dim}' cannot be combined: a dimension and its "
                f"staggered counterpart must not appear together in the same field or domain."
            )
        seen[base] = dim
    if list(dims) != order_dimensions(dims):
        raise ValueError(
            f"Dimensions '{', '.join(map(str, dims))}' are not ordered correctly, expected '{', '.join(map(str, order_dimensions(dims)))}'."
        )


def promote_dims(*dims_list: Sequence[Dimension]) -> list[Dimension]:
    """
    Find an ordering of multiple lists of dimensions.

    The resulting list contains all unique dimensions from the input lists,
    sorted first by dims_kind_order, i.e., `Dimension.kind` (`HORIZONTAL` < `LOCAL` < `VERTICAL`) and then
    lexicographically by `Dimension.value`.

    Examples:
        >>> from gt4py.next.common import Dimension
        >>> I = Dimension("I", DimensionKind.HORIZONTAL)
        >>> J = Dimension("J", DimensionKind.HORIZONTAL)
        >>> K = Dimension("K", DimensionKind.VERTICAL)
        >>> E2V = Dimension("E2V", kind=DimensionKind.LOCAL)
        >>> E2C = Dimension("E2C", kind=DimensionKind.LOCAL)
        >>> promote_dims([J, K], [I, K]) == [I, J, K]
        True
        >>> promote_dims([K, J], [I, K])
        Traceback (most recent call last):
        ...
        ValueError: Dimensions 'K[vertical], J[horizontal]' are not ordered correctly, expected 'J[horizontal], K[vertical]'.
        >>> promote_dims([I, K], [J, E2V]) == [I, J, E2V, K]
        True
        >>> promote_dims([I, E2C], [E2V, K])
        Traceback (most recent call last):
        ...
        ValueError: There are more than one dimension with DimensionKind 'LOCAL'.
    """
    return list(_promote_dims(tuple(tuple(dims) for dims in dims_list)))


@functools.cache
def _promote_dims(dims_list: tuple[tuple[Dimension, ...], ...]) -> tuple[Dimension, ...]:
    for dims in dims_list:
        check_dims(dims)
    unique_dims = {dim for dims in dims_list for dim in dims}

    promoted_dims = order_dimensions(unique_dims)
    check_dims(promoted_dims)
    return tuple(promoted_dims)


class DimensionRange(NamedTuple, Generic[ranges._Rng]):
    dim: Dimension
    value: ranges._Rng

    def __str__(self) -> str:
        return f"{self.dim}={self.value}"


IntIndex: TypeAlias = int | core_defs.IntegralScalar


class NamedIndex(NamedTuple):
    dim: Dimension
    value: IntIndex

    def __str__(self) -> str:
        return f"{self.dim}={self.value}"


FiniteDimensionRange: TypeAlias = DimensionRange[ranges.FiniteUnitRange]
RelativeIndexElement: TypeAlias = IntIndex | slice | types.EllipsisType
DimensionSlice: TypeAlias = slice  # once slice is generic we should do: slice[NamedIndex | None, NamedIndex | None, Literal[1] | None], see https://peps.python.org/pep-0696/
AbsoluteIndexElement: TypeAlias = NamedIndex | DimensionRange | DimensionSlice
AnyIndexElement: TypeAlias = RelativeIndexElement | AbsoluteIndexElement
AbsoluteIndexSequence: TypeAlias = Sequence[DimensionRange | NamedIndex]
RelativeIndexSequence: TypeAlias = tuple[
    slice | IntIndex | types.EllipsisType, ...
]  # is a tuple but called Sequence for symmetry
AnyIndexSequence: TypeAlias = RelativeIndexSequence | AbsoluteIndexSequence
AnyIndexSpec: TypeAlias = AnyIndexElement | AnyIndexSequence


def is_int_index(p: Any) -> TypeGuard[IntIndex]:
    # should be replaced by isinstance(p, IntIndex), but mypy complains with
    # `Argument 2 to "isinstance" has incompatible type "<typing special form>"; expected "_ClassInfo"  [arg-type]`
    return isinstance(p, (int, core_defs.INTEGRAL_TYPES))


def is_finite_dimension_range(v: DimensionRange) -> TypeGuard[FiniteDimensionRange]:
    return ranges.UnitRange.is_finite(v.value)


def is_dimension_slice(obj: object) -> TypeGuard[DimensionSlice]:
    """
    Check whether `obj` is a `DimensionSlice`.

    That is a slice whose bounds are named indices (or `None` for an open bound, but not
    both) and whose step is `None` or 1.
    """
    if not isinstance(obj, slice) or obj.step not in (None, 1):
        return False
    bounds = (obj.start, obj.stop)
    return any(isinstance(b, NamedIndex) for b in bounds) and all(
        b is None or isinstance(b, NamedIndex) for b in bounds
    )


def is_any_index_element(v: AnyIndexSpec) -> TypeGuard[AnyIndexElement]:
    return is_int_index(v) or isinstance(v, (DimensionRange, NamedIndex, slice)) or v is Ellipsis


def is_absolute_index_sequence(v: AnyIndexSequence) -> TypeGuard[AbsoluteIndexSequence]:
    return isinstance(v, Sequence) and all(isinstance(e, (DimensionRange, NamedIndex)) for e in v)


def is_relative_index_sequence(v: AnyIndexSequence) -> TypeGuard[RelativeIndexSequence]:
    return isinstance(v, tuple) and all(
        isinstance(e, slice) or is_int_index(e) or e is Ellipsis for e in v
    )


def as_any_index_sequence(index: AnyIndexSpec) -> AnyIndexSequence:
    # `cast` because mypy/typing doesn't special case 1-element tuples, i.e. `tuple[A|B] != tuple[A]|tuple[B]`
    return cast(AnyIndexSequence, (index,) if is_any_index_element(index) else index)


def dimension_range(v: tuple[Dimension, ranges.RangeLike]) -> DimensionRange:
    if isinstance(v, DimensionRange):
        return v
    return DimensionRange(v[0], ranges.unit_range(v[1]))
