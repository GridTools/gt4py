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
import math
from collections.abc import Mapping, Sequence
from typing import Any, Generic, Literal, Optional, Self, TypeAlias, TypeGuard, overload

from gt4py._core import definitions as core_defs
from gt4py.eve import utils
from gt4py.eve.type_definitions import StrEnum
from gt4py.next.common import dimensions, ranges as ranges_


@dataclasses.dataclass(frozen=True, init=False)
class Domain(Sequence[dimensions.DimensionRange[ranges_._Rng]], Generic[ranges_._Rng]):
    """Describes the `Domain` of a `Field` as a `Sequence` of `DimensionRange` s."""

    dims: tuple[dimensions.Dimension, ...]
    ranges: tuple[ranges_._Rng, ...]

    def __init__(
        self,
        *args: dimensions.DimensionRange[ranges_._Rng],
        dims: Optional[Sequence[dimensions.Dimension]] = None,
        ranges: Optional[Sequence[ranges_._Rng]] = None,
    ) -> None:
        if dims is not None or ranges is not None:
            if dims is None and ranges is None:
                raise ValueError("Either specify both 'dims' and 'ranges' or neither.")
            if len(args) > 0:
                raise ValueError(
                    "No extra 'args' allowed when constructing from 'dims' and 'ranges'."
                )

            assert dims is not None and ranges is not None  # for mypy
            if not all(isinstance(dim, dimensions.DimensionMeta) for dim in dims):
                raise ValueError(
                    f"'dims' argument needs to be a 'tuple[Dimension, ...]', got '{dims}'."
                )
            if not all(isinstance(rng, ranges_.UnitRange) for rng in ranges):
                raise ValueError(
                    f"'ranges' argument needs to be a 'tuple[UnitRange, ...]', got '{ranges}'."
                )
            if len(dims) != len(ranges):
                raise ValueError(
                    f"Number of provided dimensions ({len(dims)}) does not match number of provided ranges ({len(ranges)})."
                )

            object.__setattr__(self, "dims", tuple(dims))
            object.__setattr__(self, "ranges", tuple(ranges))
        else:
            if not all(isinstance(arg, dimensions.DimensionRange) for arg in args):
                raise ValueError(
                    f"Elements of 'Domain' need to be instances of 'DimensionRange', got '{args}'."
                )
            dims, ranges = zip(*args) if args else ((), ())
            object.__setattr__(self, "dims", tuple(dims))
            object.__setattr__(self, "ranges", tuple(ranges))

        if len(set(self.dims)) != len(self.dims):
            raise NotImplementedError(f"Domain dimensions must be unique, not '{self.dims}'.")

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(r) for r in self.ranges)

    @property
    def size(self) -> Optional[int]:
        return (
            math.prod(self.shape)
            if all(ranges_.UnitRange.is_finite(r) for r in self.ranges)
            else None
        )

    def __len__(self) -> int:
        return len(self.ranges)

    def __str__(self) -> str:
        return f"Domain({', '.join(f'{e}' for e in self)})"

    @overload
    def __getitem__(self, index: int) -> dimensions.DimensionRange: ...

    @overload
    def __getitem__(self, index: slice) -> Self: ...

    @overload
    def __getitem__(
        self, index: dimensions.Dimension | dimensions.DimensionRef
    ) -> dimensions.DimensionRange: ...

    def __getitem__(
        self, index: int | slice | dimensions.Dimension | dimensions.DimensionRef
    ) -> dimensions.DimensionRange | Domain:
        if isinstance(index, (dimensions.DimensionMeta, dimensions.DimensionRef)):
            # a ref (from a type specification) matches the class it describes
            found = self.dim_index(index)
            if found is None:
                raise KeyError(f"No Dimension of type '{index}' is present in the Domain.")
            index = found
        if isinstance(index, int):
            return dimensions.DimensionRange(dim=self.dims[index], value=self.ranges[index])
        if isinstance(index, slice):
            dims_slice = self.dims[index]
            ranges_slice = self.ranges[index]
            return Domain(dims=dims_slice, ranges=ranges_slice)

        raise KeyError("Invalid index type, must be either int, slice, or Dimension.")

    def __and__(self, other: Domain) -> Domain:
        """
        Intersect `Domain`s, missing `Dimension`s are considered infinite.

        Examples:
            >>> from gt4py.next.common import CartesianAxisIndex, DimensionRange, UnitRange
            >>> class I(CartesianAxisIndex): ...
            >>> class J(CartesianAxisIndex): ...

            >>> Domain(DimensionRange(I, UnitRange(-1, 3))) & Domain(
            ...     DimensionRange(I, UnitRange(1, 6))
            ... )
            Domain(dims=(gt4py.next.common.domains:I[horizontal],), ranges=(UnitRange(1, 3),))

            >>> Domain(
            ...     DimensionRange(I, UnitRange(-1, 3)), DimensionRange(J, UnitRange(2, 4))
            ... ) & Domain(DimensionRange(I, UnitRange(1, 6)))
            Domain(dims=(gt4py.next.common.domains:I[horizontal], gt4py.next.common.domains:J[horizontal]), ranges=(UnitRange(1, 3), UnitRange(2, 4)))
        """
        broadcast_dims = tuple(dimensions.promote_dims(self.dims, other.dims))
        intersected_ranges = tuple(
            rng1 & rng2
            for rng1, rng2 in zip(
                _broadcast_ranges(broadcast_dims, self.dims, self.ranges),
                _broadcast_ranges(broadcast_dims, other.dims, other.ranges),
            )
        )
        return Domain(dims=broadcast_dims, ranges=intersected_ranges)

    def __or__(self, other: Domain) -> Domain:
        """
        Union of `Domain`s, currently limited to 1D overlapping or adjacent domains.

        Raises `NotImplementedError` for multidimensional domains or disjoint 1D domains.
        See ADR 22.
        """
        if self.ndim > 1 or other.ndim > 1:
            raise NotImplementedError(
                "Union of multidimensional domains is not supported, see ADR 22."
            )
        if self.ndim == 0:
            return other
        if other.ndim == 0:
            return self
        if self.dims[0] != other.dims[0]:
            raise NotImplementedError(
                f"Union of 1D domains with different dimensions '{self.dims[0]}' and '{other.dims[0]}' is not supported."
            )
        first, second = sorted((self, other), key=lambda x: x.ranges[0].start)
        if first.ranges[0].stop >= second.ranges[0].start:
            return Domain(
                dims=(self.dims[0],),
                ranges=(ranges_.UnitRange(first.ranges[0].start, second.ranges[0].stop),),
            )
        raise NotImplementedError(
            f"Union of disjoint domains '{first}' and '{second}' is not supported. "
            f"Use nested 'concat_where' to express non-contiguous conditions, see ADR 22."
        )

    @functools.cached_property
    def slice_at(self) -> utils.IndexerCallable[slice, Domain]:
        """
        Create a new domain by slicing the domain ranges at the provided relative slices.

        Examples:
            >>> from gt4py.next.common import CartesianAxisIndex, DimensionRange, UnitRange
            >>> class I(CartesianAxisIndex): ...
            >>> class J(CartesianAxisIndex): ...
            >>> domain = Domain(
            ...     DimensionRange(I, UnitRange(0, 10)), DimensionRange(J, UnitRange(5, 15))
            ... )
            >>> domain.slice_at[2:3, 2:5]
            Domain(dims=(gt4py.next.common.domains:I[horizontal], gt4py.next.common.domains:J[horizontal]), ranges=(UnitRange(2, 3), UnitRange(7, 10)))
        """

        def _domain_slicer(*args: slice) -> Domain:
            if not all(isinstance(a, slice) for a in args):
                raise TypeError(f"Indices must be 'slice's but got '{args}'")
            if len(args) != len(self):
                raise ValueError(
                    f"Number of provided slices ({len(args)}) does not match the number of dimensions ({len(self)})."
                )
            return Domain(dims=self.dims, ranges=[r[s] for r, s in zip(self.ranges, args)])

        return utils.IndexerCallable(_domain_slicer)

    @classmethod
    def is_finite(cls, obj: Domain) -> TypeGuard[FiniteDomain]:
        # classmethod since TypeGuards requires the guarded obj as separate argument
        return all(ranges_.UnitRange.is_finite(rng) for rng in obj.ranges)

    def is_empty(self) -> bool:
        return any(rng.is_empty() for rng in self.ranges)

    @overload
    def dim_index(
        self, dim: dimensions.Dimension | dimensions.DimensionRef, *, allow_missing: Literal[False]
    ) -> int: ...

    @overload
    def dim_index(
        self,
        dim: dimensions.Dimension | dimensions.DimensionRef,
        *,
        allow_missing: Literal[True] = True,
    ) -> Optional[int]: ...

    def dim_index(
        self, dim: dimensions.Dimension | dimensions.DimensionRef, *, allow_missing: bool = True
    ) -> Optional[int]:
        if isinstance(dim, dimensions.DimensionRef):
            for i, d in enumerate(self.dims):
                if dimensions.dimension_ref(d) == dim:
                    return i
        elif dim in self.dims:
            return self.dims.index(dim)
        if allow_missing:
            return None
        else:
            raise ValueError(f"Dimension '{dim}' not found in Domain.")

    def pop(self, index: int | dimensions.Dimension = -1) -> Domain:
        return self.replace(index)

    def insert(
        self, index: int | dimensions.Dimension, *dimension_ranges: dimensions.DimensionRange
    ) -> Domain:
        if isinstance(index, int) and index == len(self.dims):
            new_dims, new_ranges = zip(*dimension_ranges)
            return Domain(dims=self.dims + new_dims, ranges=self.ranges + new_ranges)
        else:
            return self.replace(index, *dimension_ranges)

    def replace(
        self, index: int | dimensions.Dimension, *dimension_ranges: dimensions.DimensionRange
    ) -> Domain:
        assert all(isinstance(nr, dimensions.DimensionRange) for nr in dimension_ranges)
        if isinstance(index, dimensions.DimensionMeta):
            dim_index = self.dim_index(index)
            if dim_index is None:
                raise ValueError(f"Dimension '{index}' not found in Domain.")
            index = dim_index
        if not (-len(self.dims) <= index < len(self.dims)):
            raise IndexError(
                f"Index '{index}' out of bounds for Domain of length {len(self.dims)}."
            )
        if index < 0:
            index += len(self.dims)
        new_dims = (arg.dim for arg in dimension_ranges) if len(dimension_ranges) > 0 else ()
        new_ranges = (arg.value for arg in dimension_ranges) if len(dimension_ranges) > 0 else ()
        dims = self.dims[:index] + tuple(new_dims) + self.dims[index + 1 :]
        ranges = self.ranges[:index] + tuple(new_ranges) + self.ranges[index + 1 :]

        return Domain(dims=dims, ranges=ranges)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # remove cached property
        state.pop("slice_at", None)
        return state


FiniteDomain: TypeAlias = Domain[ranges_.FiniteUnitRange]


DomainLike: TypeAlias = (
    Sequence[tuple[dimensions.Dimension, ranges_.RangeLike]]
    | Mapping[dimensions.Dimension, ranges_.RangeLike]
)  # `Domain` is `Sequence[DimensionRange]` and therefore a subset


def domain(domain_like: DomainLike) -> Domain:
    """
    Construct `Domain` from `DomainLike` object.

    Examples:
        >>> from gt4py.next.common import CartesianAxisIndex
        >>> class I(CartesianAxisIndex): ...
        >>> class J(CartesianAxisIndex): ...

        >>> domain(((I, (2, 4)), (J, (3, 5))))
        Domain(dims=(gt4py.next.common.domains:I[horizontal], gt4py.next.common.domains:J[horizontal]), ranges=(UnitRange(2, 4), UnitRange(3, 5)))

        >>> domain({I: (2, 4), J: (3, 5)})
        Domain(dims=(gt4py.next.common.domains:I[horizontal], gt4py.next.common.domains:J[horizontal]), ranges=(UnitRange(2, 4), UnitRange(3, 5)))

        >>> domain(((I, 2), (J, 4)))
        Domain(dims=(gt4py.next.common.domains:I[horizontal], gt4py.next.common.domains:J[horizontal]), ranges=(UnitRange(0, 2), UnitRange(0, 4)))

        >>> domain({I: 2, J: 4})
        Domain(dims=(gt4py.next.common.domains:I[horizontal], gt4py.next.common.domains:J[horizontal]), ranges=(UnitRange(0, 2), UnitRange(0, 4)))
    """
    if isinstance(domain_like, Domain):
        return domain_like
    if isinstance(domain_like, Sequence):
        return Domain(*tuple(dimensions.dimension_range(d) for d in domain_like))
    if isinstance(domain_like, Mapping):
        if all(isinstance(elem, core_defs.INTEGRAL_TYPES) for elem in domain_like.values()):
            return Domain(
                dims=tuple(domain_like.keys()),
                ranges=tuple(ranges_.UnitRange(0, s) for s in domain_like.values()),
            )
        return Domain(
            dims=tuple(domain_like.keys()),
            ranges=tuple(ranges_.unit_range(r) for r in domain_like.values()),
        )
    raise ValueError(f"'{domain_like}' is not 'DomainLike'.")


def _broadcast_ranges(
    broadcast_dims: Sequence[dimensions.Dimension],
    dims: Sequence[dimensions.Dimension],
    ranges: Sequence[ranges_.UnitRange],
) -> tuple[ranges_.UnitRange, ...]:
    return tuple(
        ranges[dims.index(d)] if d in dims else ranges_.UnitRange.infinite() for d in broadcast_dims
    )


@enum.unique
class GridType(StrEnum):
    CARTESIAN = "cartesian"
    UNSTRUCTURED = "unstructured"
