# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import abc
from collections.abc import Callable
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    NoReturn,
    ParamSpec,
    Self,
    TypeAlias,
    TypeVar,
)

import numpy as np
from typing_extensions import Protocol, runtime_checkable

from gt4py._core import definitions as core_defs
from gt4py.eve import xtyping
from gt4py.next.common import dimensions, domains


if TYPE_CHECKING:
    import gt4py.next.ffront.fbuiltins as fbuiltins
    from gt4py.next.common.connectivities import Connectivity, NeighborConnectivity

    _Value: TypeAlias = "Field" | core_defs.ScalarT
    _P = ParamSpec("_P")
    _R = TypeVar("_R", _Value, tuple[_Value, ...])

    class GTBuiltInFuncDispatcher(Protocol):
        def __call__(self, /, func: fbuiltins.BuiltInFunction[_R, _P]) -> Callable[_P, _R]: ...


# TODO(havogt): we need to describe when this interface should be used instead of the `Field` protocol.
class GTFieldInterface(core_defs.GTDimsInterface, core_defs.GTOriginInterface, Protocol):
    """
    Protocol for object providing the `__gt_domain__` property, specifying the :class:`Domain` of a :class:`Field`.

    Note:
    - A default implementation of the `__gt_dims__` interface from `gt4py.cartesian` is provided.
    - No implementation of `__gt_origin__` is provided because of infinite fields.
    """

    @property
    def __gt_domain__(self) -> domains.Domain:
        # TODO probably should be changed to `DomainLike` (with a new concept `DimensionLike`)
        # to allow implementations without having to import gtx.Domain.
        ...

    @property
    def __gt_dims__(self) -> tuple[str, ...]:
        # NOTE: the unqualified name, not the `tag`. This is the interop protocol with
        # `gt4py.cartesian`, which identifies axes by their bare names (`"I"`, `"J"`, `"K"`); a
        # qualified tag would not match and the axes would be transposed wrongly (ADR 0030).
        return tuple(d.__qualname__ for d in self.__gt_domain__.dims)


@runtime_checkable
class Field(GTFieldInterface, Protocol[dimensions.DimsT, core_defs.ScalarT]):
    __gt_builtin_func__: ClassVar[GTBuiltInFuncDispatcher]

    @property
    def domain(self) -> domains.Domain: ...

    @property
    def __gt_domain__(self) -> domains.Domain:
        return self.domain

    @property
    def codomain(self) -> type[core_defs.ScalarT] | dimensions.Dimension: ...

    @property
    def dtype(self) -> core_defs.DType[core_defs.ScalarT]: ...

    # TODO(havogt)
    # This property is wrong, because for a function field we would not know to which NDArrayObject we want to convert
    # at the very least, we need to take an allocator and rename this to `as_ndarray`.
    @property
    def ndarray(self) -> core_defs.NDArrayObject: ...

    def __str__(self) -> str:
        return f"⟨{self.domain!s} → {self.dtype}⟩"

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "The truth value of a Field is ambiguous. For one element Fields use '.as_scalar()'."
        )

    @abc.abstractmethod
    def asnumpy(self) -> np.ndarray: ...

    @abc.abstractmethod
    def as_scalar(self) -> core_defs.ScalarT: ...

    @abc.abstractmethod
    def premap(
        self, index_field: Connectivity | fbuiltins.FieldOffset | type[NeighborConnectivity]
    ) -> Field: ...

    @abc.abstractmethod
    def restrict(self, item: dimensions.AnyIndexSpec) -> Self: ...
    # Operators
    @abc.abstractmethod
    def __call__(
        self,
        index_field: Connectivity | fbuiltins.FieldOffset | type[NeighborConnectivity],
        *args: Connectivity | fbuiltins.FieldOffset | type[NeighborConnectivity],
    ) -> Field: ...

    @abc.abstractmethod
    def __getitem__(self, item: dimensions.AnyIndexSpec) -> Self: ...

    @abc.abstractmethod
    def __abs__(self) -> Field: ...

    @abc.abstractmethod
    def __neg__(self) -> Field: ...

    @abc.abstractmethod
    def __invert__(self) -> Field:
        """Only defined for `Field` of value type `bool`."""

    @abc.abstractmethod
    def __eq__(self, other: Any) -> Field:  # type: ignore[override] # mypy wants return `bool`
        ...

    @abc.abstractmethod
    def __ne__(self, other: Any) -> Field:  # type: ignore[override] # mypy wants return `bool`
        ...

    @abc.abstractmethod
    def __add__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __radd__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __sub__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __rsub__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __mul__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __rmul__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __floordiv__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __rfloordiv__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __truediv__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __rtruediv__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __pow__(self, other: Field | core_defs.ScalarT) -> Field: ...

    @abc.abstractmethod
    def __lt__(self, other: Field | core_defs.ScalarT) -> Field[Any, bool]: ...

    @abc.abstractmethod
    def __le__(self, other: Field | core_defs.ScalarT) -> Field[Any, bool]: ...

    @abc.abstractmethod
    def __gt__(self, other: Field | core_defs.ScalarT) -> Field[Any, bool]: ...

    @abc.abstractmethod
    def __ge__(self, other: Field | core_defs.ScalarT) -> Field[Any, bool]: ...

    @abc.abstractmethod
    def __and__(self, other: Field | core_defs.ScalarT) -> Field:
        """Only defined for `Field` of value type `bool`."""

    @abc.abstractmethod
    def __or__(self, other: Field | core_defs.ScalarT) -> Field:
        """Only defined for `Field` of value type `bool`."""

    @abc.abstractmethod
    def __xor__(self, other: Field | core_defs.ScalarT) -> Field:
        """Only defined for `Field` of value type `bool`."""


@runtime_checkable
class MutableField(
    Field[dimensions.DimsT, core_defs.ScalarT], Protocol[dimensions.DimsT, core_defs.ScalarT]
):
    @abc.abstractmethod
    def __setitem__(
        self, index: dimensions.AnyIndexSpec, value: Field | core_defs.ScalarT
    ) -> None: ...


#: Type alias for primitive numeric values (i.e. scalars or fields).
NumericValue: TypeAlias = core_defs.Scalar | Field


NumericValueT = TypeVar("NumericValueT", bound=NumericValue)


NUMERIC_VALUE_TYPES: Final[tuple[type[NumericValue], ...]] = xtyping.get_represented_types(
    NumericValue
)


#: Type alias for any kind primitive value understood by GT4Py DSL.
PrimitiveValue: TypeAlias = NumericValue  # For now, only numeric values, in the future it could include functions, enums, ...


PRIMITIVE_VALUE_TYPES: Final[tuple[type[PrimitiveValue], ...]] = xtyping.get_represented_types(
    PrimitiveValue
)
