# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import abc
import dataclasses
import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, Never, Optional, TypeGuard, cast

from typing_extensions import Protocol, runtime_checkable

from gt4py._core import definitions as core_defs
from gt4py.next.common import dimensions, domains, fields, ranges


if TYPE_CHECKING:
    import gt4py.next.ffront.fbuiltins as fbuiltins


@dataclasses.dataclass(frozen=True)
class ConnectivityType:  # TODO(havogt): would better live in type_specifications but would have to solve a circular import
    #: Dimension refs; dimension classes passed to the constructor are converted.
    domain: tuple[dimensions.DimensionRef, ...]
    codomain: dimensions.DimensionRef
    skip_value: Optional[core_defs.IntegralScalar]
    dtype: core_defs.DType

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", tuple(dimensions.dimension_refs(self.domain)))
        object.__setattr__(self, "codomain", dimensions.dimension_ref(self.codomain))

    @property
    def has_skip_values(self) -> bool:
        return self.skip_value is not None


@dataclasses.dataclass(frozen=True)
class NeighborConnectivityType(ConnectivityType):
    # TODO(havogt): refactor towards encoding this information in the local dimensions of the ConnectivityType.domain
    max_neighbors: int

    @property
    def source_dim(self) -> dimensions.DimensionRef:
        return self.domain[0]

    @property
    def neighbor_dim(self) -> dimensions.DimensionRef:
        return self.domain[1]


@runtime_checkable
class Connectivity(
    fields.Field[dimensions.DimsT, core_defs.IntegralScalar],
    Protocol[dimensions.DimsT, dimensions.DimT_co],
):
    @property
    @abc.abstractmethod
    def codomain(self) -> dimensions.DimT_co:
        """
        The `codomain` is the set of all indices in a certain `Dimension`.

        We use the `Dimension` itself to describe the (infinite) set of all indices.

        Note:
        We could restrict the infinite codomain to only the indices that are actually contained in the mapping.
        Currently, this would just complicate implementation as we do not use this information.
        """

    def __gt_type__(self) -> ConnectivityType:
        if is_neighbor_table(self):
            return NeighborConnectivityType(
                domain=tuple(dimensions.dimension_refs(self.domain.dims)),
                codomain=dimensions.dimension_ref(self.codomain),
                dtype=self.dtype,
                skip_value=self.skip_value,
                max_neighbors=self.ndarray.shape[1],
            )
        else:
            return ConnectivityType(
                domain=tuple(dimensions.dimension_refs(self.domain.dims)),
                codomain=dimensions.dimension_ref(self.codomain),
                dtype=self.dtype,
                skip_value=self.skip_value,
            )

    @abc.abstractmethod
    def _inverse_image(
        self, image_range: ranges.UnitRange
    ) -> Sequence[dimensions.DimensionRange]: ...

    @property
    @abc.abstractmethod
    def skip_value(self) -> Optional[core_defs.IntegralScalar]: ...

    # Operators
    def __abs__(self) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __neg__(self) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __invert__(self) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __eq__(self, other: Any) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __ne__(self, other: Any) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __add__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __radd__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __sub__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __rsub__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __mul__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __rmul__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __truediv__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __rtruediv__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __floordiv__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __rfloordiv__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __pow__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __lt__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __le__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __gt__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __ge__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __and__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __or__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")

    def __xor__(self, other: fields.Field | core_defs.IntegralScalar) -> Never:
        raise TypeError("'Connectivity' does not support this operation.")


class GatherConnectivity(Connectivity[dimensions.DimsT, dimensions.DimT_co]):
    """A `Connectivity` whose `premap` rearranges data via advanced indexing (a gather).

    The defining contract is that the index map is materializable as an integer index table via
    `ndarray` (table-backed today; in principle a function evaluated over the domain). The gather
    algorithm (`embedded.nd_array_field._gather_premap`) is responsible for laying that table out
    over the output domain. Affine connectivities (cartesian shifts / relocations) are *not*
    `GatherConnectivity`: their `premap` is a compact domain relabel that moves no data and has no
    `ndarray`. The affine-vs-gather distinction has no structural witness (an affine connectivity
    still has an `ndarray` attribute, it just raises), so it is a nominal type, not a `Protocol`.
    """

    # TODO(havogt): This is a bare annotation, not an `@abc.abstractmethod`, on purpose. Making it
    #  abstract would force `NdArrayConnectivityField` abstract too: with `GatherConnectivity` ahead
    #  of `NdArrayField` in the MRO, the abstract `ndarray` shadows `NdArrayField`'s concrete one.
    #  Reordering the bases would fix that but then `NdArrayField`'s arithmetic operators would
    #  shadow `Connectivity`'s raising stubs (connectivities would start accepting `+` etc.). A bare
    #  annotation documents the contract for type checkers with no runtime effect.
    #  See also the TODO on `Field.ndarray`: ideally `ndarray` would not live on the abstract base.
    ndarray: core_defs.NDArrayObject


# Utility function to construct a `Field` from different buffer representations.
# Consider removing this function and using `Field` constructor directly. See also `_connectivity`.
@functools.singledispatch
def _field(
    definition: Any,
    /,
    *,
    domain: Optional[domains.DomainLike] = None,
    dtype: Optional[core_defs.DType] = None,
) -> fields.Field:
    raise NotImplementedError


# See comment for `_field`.
@functools.singledispatch
def _connectivity(
    definition: Any,
    /,
    codomain: dimensions.Dimension,
    *,
    domain: Optional[domains.DomainLike] = None,
    dtype: Optional[core_defs.DType] = None,
    skip_value: Optional[core_defs.IntegralScalar] = None,
) -> Connectivity:
    raise NotImplementedError


@runtime_checkable
class NeighborTable(Connectivity, Protocol):
    # TODO(havogt): work towards encoding this properly in the type
    def __gt_type__(self) -> NeighborConnectivityType: ...

    @property
    def ndarray(self) -> core_defs.NDArrayObject:
        # Note that this property is currently already there from inheriting from `Field`,
        # however this seems wrong, therefore we explicitly introduce it here (or it should come
        # implicitly from the `NdArrayConnectivityField` protocol).
        ...


def is_neighbor_table(obj: Any) -> TypeGuard[NeighborTable]:
    if not isinstance(obj, Connectivity):
        return False
    domain_dims = obj.domain.dims
    return (
        len(domain_dims) == 2
        and domain_dims[0].kind is dimensions.DimensionKind.HORIZONTAL
        and domain_dims[1].kind is dimensions.DimensionKind.LOCAL
    )


#: Numeric value used to represent missing values in connectivities.
#: Equivalent to the `_FillValue` attribute in the UGRID Conventions
#: (see: http://ugrid-conventions.github.io/ugrid-conventions/).
_DEFAULT_SKIP_VALUE: Final[int] = -1


@dataclasses.dataclass(frozen=True, eq=False)
class CartesianConnectivity(Connectivity[dimensions.Dims[dimensions.DomainDimT], dimensions.DimT]):
    domain_dim: dimensions.DomainDimT
    codomain: dimensions.DimT
    offset: int = 0

    def __init__(
        self,
        domain_dim: dimensions.DomainDimT,
        offset: int = 0,
        *,
        codomain: Optional[dimensions.DimT] = None,
    ) -> None:
        object.__setattr__(self, "domain_dim", domain_dim)
        object.__setattr__(self, "codomain", codomain if codomain is not None else domain_dim)
        object.__setattr__(self, "offset", offset)

    @classmethod
    def __gt_builtin_func__(cls, _: fbuiltins.BuiltInFunction) -> Never:  # type: ignore[override]
        raise NotImplementedError()

    @property
    def ndarray(self) -> Never:
        raise NotImplementedError()

    def asnumpy(self) -> Never:
        raise NotImplementedError()

    def as_scalar(self) -> Never:
        raise NotImplementedError()

    @functools.cached_property
    def domain(self) -> domains.Domain:
        return domains.Domain(dims=(self.domain_dim,), ranges=(ranges.UnitRange.infinite(),))

    @property
    def __gt_origin__(self) -> Never:
        raise TypeError("'CartesianConnectivity' does not support this operation.")

    @property
    def dtype(self) -> core_defs.DType[core_defs.IntegralScalar]:
        return core_defs.Int32DType()

    # This is a workaround to make this class concrete, since `codomain` is an
    # abstract property of the `Connectivity` Protocol.
    if not TYPE_CHECKING:

        @functools.cached_property
        def codomain(self) -> dimensions.DimT:
            raise RuntimeError("This property should be always set in the constructor.")

    @property
    def skip_value(self) -> None:
        return None

    @classmethod
    def for_translation(
        cls, dimension: dimensions.DomainDimT, offset: int
    ) -> CartesianConnectivity[dimensions.DomainDimT, dimensions.DomainDimT]:
        return cast(
            CartesianConnectivity[dimensions.DomainDimT, dimensions.DomainDimT],
            cls(dimension, offset),
        )

    @classmethod
    def for_relocation(
        cls, old: dimensions.DimT, new: dimensions.DomainDimT
    ) -> CartesianConnectivity[dimensions.DomainDimT, dimensions.DimT]:
        return cls(new, codomain=old)

    def _inverse_image(self, image_range: ranges.UnitRange) -> Sequence[dimensions.DimensionRange]:
        return (dimensions.dimension_range((self.domain_dim, image_range - self.offset)),)

    def premap(
        self,
        index_field: Connectivity | fbuiltins.FieldOffset,
        *args: Connectivity | fbuiltins.FieldOffset,
    ) -> Connectivity:
        raise NotImplementedError()

    __call__ = premap

    def restrict(self, index: dimensions.AnyIndexSpec) -> Never:
        raise NotImplementedError()  # we could possibly implement with a FunctionField, but we don't have a use-case

    __getitem__ = restrict


def connectivity_for_cartesian_shift(
    dim: dimensions.Dimension, offset: int | float
) -> CartesianConnectivity:
    """
    Build the connectivity that shifts `dim` by `offset`.

    An integer `offset` shifts within `dim` (the codomain stays `dim`). A half-integer `offset`
    (fractional part `0.5`) shifts to the staggered counterpart of `dim` (the codomain becomes
    `flip_staggered(dim)`).

    The half-integer case encodes the convention that a staggered index sits half a cell *below*
    its base index (see ADR 0026): `IHalf(0)` is the edge below `I(0)`. Because of this asymmetry,
    shifting out of a non-staggered dimension needs a `+1` index correction that shifting out of a
    staggered dimension does not, e.g. `I + 0.5` maps `I(i)` to `IHalf(i+1)` (position `i+½`) while
    `IHalf + 0.5` maps `IHalf(i)` to `I(i)`.
    """
    integral_offset, codomain = dimensions.cartesian_shift(dim, offset)
    return CartesianConnectivity(dim, integral_offset, codomain=codomain)
