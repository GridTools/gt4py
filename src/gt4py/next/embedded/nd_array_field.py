# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import collections
import dataclasses
import enum
import functools
import itertools
import math
import operator
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any, Final, Never, Optional, ParamSpec, TypeAlias, TypeVar, cast

import array_api_compat
import numpy as np
from numpy import typing as npt

from gt4py._core import definitions as core_defs
from gt4py.next import common, utils
from gt4py.next.embedded import (
    array_ops,
    common as embedded_common,
    context as embedded_context,
    exceptions as embedded_exceptions,
)
from gt4py.next.ffront import experimental, fbuiltins


def _ops_of(*values: Any) -> array_ops.ArrayOps:
    # TODO(havogt): the first field's array library decides, so mixing libraries depends on the
    #   order of the operands; reject mixed libraries or define a priority instead.
    for v in values:
        if isinstance(v, NdArrayField):
            return array_ops.of(v._ndarray)
    if any(isinstance(v, LazyField) for v in values):
        return array_ops.default()
    raise AssertionError("No 'NdArrayField' found in the arguments.")


def _make_builtin(
    builtin_name: str, array_builtin_name: str, reverse: bool = False
) -> Callable[..., NdArrayField]:
    def _builtin_op(*fields: common.Field | core_defs.Scalar) -> NdArrayField:
        if any(isinstance(f, LazyField) for f in fields):
            return _apply_lazily(_builtin_op, *fields)  # type: ignore[return-value] # the result is a `LazyField` if no field bounds it

        ops = _ops_of(*fields)
        op = ops.elementwise_function(array_builtin_name)

        domain_intersection = embedded_common.domain_intersection(
            *[f.domain for f in fields if isinstance(f, common.Field)]
        )

        arrays: list[core_defs.NDArrayObject] = []
        transformed: list[core_defs.NDArrayObject | core_defs.Scalar] = []
        for f in fields:
            if isinstance(f, common.Field):
                if f.domain == domain_intersection:
                    array = ops.asarray(f.ndarray)
                else:
                    f_broadcasted = _broadcast(f, domain_intersection.dims)
                    f_slices = _get_slices_from_domain_slice(
                        f_broadcasted.domain, domain_intersection
                    )
                    array = ops.asarray(f_broadcasted.ndarray[f_slices])
                arrays.append(array)
                transformed.append(array)
            else:
                assert array_ops.is_scalar_like(f)
                transformed.append(f)
        if len(arrays) < len(transformed):
            transformed = [ops.operand(v, arrays[0]) for v in transformed]
        if reverse:
            transformed.reverse()
        new_data = op(*transformed)
        return NdArrayField.from_array(new_data, domain=domain_intersection)

    _builtin_op.__name__ = builtin_name
    return _builtin_op


def _asarray(
    data: npt.ArrayLike | core_defs.NDArrayObject, dtype: Optional[core_defs.DTypeLike]
) -> core_defs.NDArrayObject:
    try:
        ops = array_ops.of(data)
    except TypeError:
        ops = array_ops.default()
    scalar_type = None if dtype is None else core_defs.dtype(dtype).scalar_type
    array = ops.asarray(data, dtype=scalar_type)
    assert ops.scalar_type(array.dtype) in (
        core_defs.SCALAR_TYPES if scalar_type is None else (scalar_type,)
    )
    return array


_Value: TypeAlias = common.Field | core_defs.ScalarT
_P = ParamSpec("_P")
_R = TypeVar("_R", _Value, tuple[_Value, ...])


class _FieldOperations:
    """The operations of a field that do not depend on how it holds its values."""

    @classmethod
    def __gt_builtin_func__(cls, /, func: fbuiltins.BuiltInFunction[_R, _P]) -> Callable[_P, _R]:
        return _builtin_implementations.get(func, NotImplemented)

    @property
    def codomain(self: common.Field) -> Any:
        return self.dtype.scalar_type

    def __call__(
        self: common.Field,
        index_field: common.Connectivity | fbuiltins.FieldOffset,
        *args: common.Connectivity | fbuiltins.FieldOffset,
    ) -> common.Field:
        return functools.reduce(
            lambda field, current_index_field: field.premap(current_index_field),
            [index_field, *args],
            self,
        )

    __abs__ = _make_builtin("abs", "abs")

    __neg__ = _make_builtin("neg", "negative")

    __add__ = __radd__ = _make_builtin("add", "add")

    __pos__ = _make_builtin("pos", "positive")

    __sub__ = _make_builtin("sub", "subtract")
    __rsub__ = _make_builtin("sub", "subtract", reverse=True)

    __mul__ = __rmul__ = _make_builtin("mul", "multiply")

    __truediv__ = _make_builtin("div", "divide")
    __rtruediv__ = _make_builtin("div", "divide", reverse=True)

    __floordiv__ = _make_builtin("floordiv", "floor_divide")
    __rfloordiv__ = _make_builtin("floordiv", "floor_divide", reverse=True)

    __pow__ = _make_builtin("pow", "power")

    __mod__ = _make_builtin("mod", "mod")
    __rmod__ = _make_builtin("mod", "mod", reverse=True)

    __ne__ = _make_builtin("not_equal", "not_equal")  # type: ignore # mypy wants return `bool`

    __gt__ = _make_builtin("greater", "greater")

    __ge__ = _make_builtin("greater_equal", "greater_equal")

    __lt__ = _make_builtin("less", "less")

    __le__ = _make_builtin("less_equal", "less_equal")

    def __and__(self: common.Field, other: Any) -> common.Field:
        if self.dtype == core_defs.BoolDType():
            return _make_builtin("logical_and", "logical_and")(self, other)
        raise NotImplementedError("'__and__' not implemented for non-'bool' fields.")

    __rand__ = __and__

    def __or__(self: common.Field, other: Any) -> common.Field:
        if self.dtype == core_defs.BoolDType():
            return _make_builtin("logical_or", "logical_or")(self, other)
        raise NotImplementedError("'__or__' not implemented for non-'bool' fields.")

    __ror__ = __or__

    def __xor__(self: common.Field, other: Any) -> common.Field:
        if self.dtype == core_defs.BoolDType():
            return _make_builtin("logical_xor", "logical_xor")(self, other)
        raise NotImplementedError("'__xor__' not implemented for non-'bool' fields.")

    __rxor__ = __xor__

    def __invert__(self: common.Field) -> common.Field:
        if self.dtype == core_defs.BoolDType():
            return _make_builtin("invert", "invert")(self)
        raise NotImplementedError("'__invert__' not implemented for non-'bool' fields.")


@dataclasses.dataclass(frozen=True)
class NdArrayField(_FieldOperations, common.MutableField[common.DimsT, core_defs.ScalarT]):
    """
    Field backed by an array of any Array API compatible library.

    The array operations are taken from the `array_ops.ArrayOps` of the buffer's
    namespace, so one class serves all array libraries.
    """

    _domain: common.Domain
    _ndarray: core_defs.NDArrayObject

    @property
    def array_ns(self) -> ModuleType:
        """The module of the array library holding the buffer, e.g. `numpy`."""
        # TODO(havogt): return the Array API namespace (`array_ops.of(self._ndarray).xp`) instead of the library's
        #   own module; users comparing it to `numpy` should query the device instead.
        return array_ops.of(self._ndarray).array_ns

    def __getstate__(self) -> dict[str, Any]:
        # Serialize only the dataclass fields, excluding cached properties
        # stored in `__dict__` (which may not be picklable).
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def from_array(
        cls,
        data: (
            npt.ArrayLike | core_defs.NDArrayObject
        ),  # TODO: NDArrayObject should be part of ArrayLike
        /,
        *,
        domain: common.DomainLike,
        dtype: Optional[core_defs.DTypeLike] = None,
    ) -> NdArrayField:
        domain = common.domain(domain)
        array = _asarray(data, dtype)

        assert all(isinstance(d, common.Dimension) for d in domain.dims), domain
        assert len(domain) == array.ndim
        assert all(s == 1 or len(r) == s for r, s in zip(domain.ranges, array.shape))

        return cls(domain, array)

    @functools.cached_property
    def __gt_origin__(self) -> tuple[int, ...]:
        assert common.Domain.is_finite(self.domain)
        return tuple(-r.start for r in self.domain.ranges)

    @functools.cached_property
    def __gt_buffer_info__(self) -> common.BufferInfo:
        """
        Interface to retrieve the low-level description of a Field buffer.

        Cached for performance reasons. Assignments into fields of immutable
        array libraries (e.g. JAX) replace the backing ndarray and refresh a cached value.
        """
        return array_ops.of(self._ndarray).buffer_info(self.ndarray)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._ndarray.shape

    @property
    def domain(self) -> common.Domain:
        return self._domain

    @functools.cached_property
    def dtype(self) -> core_defs.DType[core_defs.ScalarT]:
        return core_defs.dtype(array_ops.of(self._ndarray).scalar_type(self._ndarray.dtype))

    @property
    def ndarray(self) -> core_defs.NDArrayObject:
        return self._ndarray

    def asnumpy(self) -> np.ndarray:
        return array_ops.of(self._ndarray).to_numpy(self._ndarray)

    def as_scalar(self) -> core_defs.ScalarT:
        if self.domain.ndim != 0:
            raise ValueError(
                f"'as_scalar' is only valid on 0-dimensional 'Field's, got a {self.domain.ndim}-dimensional 'Field'."
            )
        return array_ops.of(self._ndarray).scalar(self._ndarray)

    def premap(
        self: NdArrayField,
        *connectivities: common.Connectivity | fbuiltins.FieldOffset,
    ) -> NdArrayField:
        """
        Rearrange the field content using the provided connectivities (index mappings).

        This operation is conceptually equivalent to a regular composition of mappings
        `f∘c`, being `c` the `connectivity` argument and `f` the `self` data field.
        Note that the connectivity field appears at the right of the composition
        operator and the data field at the left.

        The composition operation is only well-defined when the codomain of `c: A → B`
        matches the domain of `f: B → ℝ` and it would then result in a new mapping
        `f∘c: A → ℝ` defined as `(f∘c)(x) = f(c(x))`. When remaping a field whose
        domain has multiple dimensions `f: A × B → ℝ`, the domain of the connectivity
        argument used in the right hand side of the operator should therefore have the
        same product of dimensions `c: S × T → A × B`. Such a mapping can also be
        expressed as a pair of mappings `c1: S × T → A` and `c2: S × T → B`, and this
        is actually the only supported form in GT4Py because `Connectivity` instances
        can only deal with a single dimension in its codomain. This approach makes
        connectivities reusable for any combination of dimensions in a field domain
        and matches the NumPy advanced indexing API, which basically is a
        composition of mappings of natural numbers representing tensor indices.

        In general, the `premap()` function is able to deal with data fields with multiple
        dimensions even if only one connectivity is passed. Connectivity arguments are then
        expanded to fully defined connectivities for each dimension in the domain of the
        field according to some rules covering the most common use cases.

        Assuming a field `f: Field[Dims[A, B], DT]` the following cases are supported:

        - If the connectivity domain only contains dimensions which are NOT part of the
          field domain (new dimensions), this function will use the same rules of
          advanced-indexing and replace the connectivity codomain dimension by its domain
          dimensions. A way to think about this is that the data field is transformed into
          a curried mapping whose domain only contains the connectivity codomain dimension,
          then composed as usual with the connectivity, and finally uncurried again:

            `f: A × B → ℝ` => `f': A → (B → ℝ)`
            `c: X × Y → A`
            `(f'∘c): X × Y → (B → ℝ)` => `(f∘c): X × Y × B → ℝ`

        - If the connectivity domain only contains dimensions which are ALREADY part of the
          data field domain, the connectivity field would be interpreted as an homomorphic
          function which preserves the domain dimensions. A way to think about this is that
          the connectivity defines how the current field data gets translated and rearranged
          into new domain ranges, and the mappings for the missing domain dimensions
          are assumed to be identities:

            `f: A × B × C → ℝ`
            `c: A × B → A` => `c0: A × B × C → A`, `c1: A × B × C → B`, `c2: A × B × C → C`
            `(f∘c): A × B × C → ℝ` => `(f∘(c0 × c1 × c2)): A × B × C → ℝ)`

        Note that cartesian shifts (e.g. `I → I_half`, `(I+1): I → I`) are just simpler
        versions of these cases where the internal structure of the data (codomain) is
        preserved and therefore the `premap` operation can be implemented as a compact
        domain translation (i.e. only transform the domain without altering the data). Such affine
        connectivities only relabel the domain; data-rearranging cases are handled as
        advanced-indexing gathers (:class:`common.GatherConnectivity`).

        Args:
            *connectivities: connectivities to be used for the `premap` operation. If only one
                connectivity is passed, it will be expanded to fully defined connectivities for
                each dimension in the domain of the field according to the rules described above.
                If more than one connectivity is passed, they all must satisfy:
                - they are either all affine (domain-only) or all gather connectivities
                - their codomains are pairwise distinct
                - no connectivity reads a dimension that another one replaces (i.e. removes
                  from the field domain by introducing new dimensions in its place)

        """  # noqa: RUF002  # TODO(egparedes): move docstring to the `premap` builtin function when it exists

        conn_fields: list[common.Connectivity] = []
        codomains_counter: collections.Counter[common.Dimension] = collections.Counter()

        for connectivity in connectivities:
            # For neighbor reductions, a FieldOffset is passed instead of an actual Connectivity
            if not isinstance(connectivity, common.Connectivity):
                assert isinstance(connectivity, fbuiltins.FieldOffset)
                connectivity = connectivity.as_connectivity_field()
            assert isinstance(connectivity, common.Connectivity)

            conn_fields.append(connectivity)
            codomains_counter[connectivity.codomain] += 1

        if unknown_dims := [dim for dim in codomains_counter.keys() if dim not in self.domain.dims]:
            raise ValueError(
                f"Incompatible dimensions in the connectivity codomain(s) {unknown_dims}"
                f"while pre-mapping a field with domain {self.domain}."
            )

        if repeated_codomain_dims := [dim for dim, count in codomains_counter.items() if count > 1]:
            raise ValueError(
                "All connectivities must have different codomains but some are repeated:"
                f" {repeated_codomain_dims}."
            )

        is_gather = [isinstance(c, common.GatherConnectivity) for c in conn_fields]
        if any(is_gather) and not all(is_gather):
            raise ValueError(
                "Mixing connectivities that rearrange the data (gather) with connectivities that "
                "only relabel the domain (affine) is not allowed."
            )

        if not any(is_gather):
            return _domain_premap(self, *conn_fields)

        # Reject only order-dependent chains: a connectivity reading a dimension that another
        # one removes (one whose codomain is not in its own domain, so it gets replaced in the
        # output). Connectivities that keep their codomain do not remove any dimension and can
        # always be combined.
        removed = {c.codomain for c in conn_fields if c.codomain not in c.domain.dims}
        for c in conn_fields:
            if reads := removed & ({*c.domain.dims} - {c.codomain}):
                raise ValueError(
                    f"Cannot 'premap' with connectivities where one reads dimension(s) {reads} that "
                    "another replaces; apply such chained remaps in separate 'premap' calls."
                )

        return _gather_premap(self, *cast(list[common.GatherConnectivity], conn_fields))

    def restrict(self, index: common.AnyIndexSpec) -> NdArrayField:
        new_domain, buffer_slice = self._slice(index)
        return self.__class__.from_array(self.ndarray[buffer_slice], domain=new_domain)

    __getitem__ = restrict

    def __setitem__(
        self: NdArrayField[common.DimsT, core_defs.ScalarT],
        index: common.AnyIndexSpec,
        value: common.Field | core_defs.ScalarT,
    ) -> None:
        target_domain, target_slice = self._slice(index, for_assignment=True)

        assigned: core_defs.NDArrayObject | core_defs.Scalar | np.generic
        if isinstance(value, LazyField):
            value = value.values(like=self)
        if isinstance(value, common.Field):
            if not value.domain == target_domain:
                raise ValueError(
                    f"Incompatible 'Domain' in assignment. Source domain = '{value.domain}', target domain = '{target_domain}'."
                )
            assigned = value.ndarray
        elif array_ops.is_scalar_like(value):
            assigned = value
        else:
            raise TypeError(
                f"Cannot assign an object of type '{type(value).__module__}.{type(value).__name__}'"
                " to a 'Field': assign a 'Field' or a scalar, or write the buffer with"
                " 'field.ndarray[...] = ...'."
            )

        new_buffer = array_ops.of(self._ndarray).setitem(self._ndarray, target_slice, assigned)
        if new_buffer is not self._ndarray:
            self._set_buffer(new_buffer)

    def _set_buffer(self, new_buffer: core_defs.NDArrayObject) -> None:
        """Replace the buffer by one of the same shape, for libraries whose arrays are immutable."""
        object.__setattr__(self, "_ndarray", new_buffer)
        # A field whose buffer info was requested is likely exported again.
        if "__gt_buffer_info__" in self.__dict__:
            self.__dict__["__gt_buffer_info__"] = array_ops.of(new_buffer).buffer_info(new_buffer)

    # not inherited: a dataclass replaces an inherited `__eq__`
    __eq__ = _make_builtin("equal", "equal")  # type: ignore[assignment] # mypy wants return `bool`

    def _slice(
        self, index: common.AnyIndexSpec, *, for_assignment: bool = False
    ) -> tuple[common.Domain, common.RelativeIndexSequence]:
        index = embedded_common.canonicalize_any_index_sequence(index)
        new_domain = embedded_common.sub_domain(self.domain, index)

        index_sequence = common.as_any_index_sequence(index)
        if common.is_absolute_index_sequence(index_sequence):
            buffer_slice = _get_slices_from_domain_slice(self.domain, index_sequence)
            if for_assignment:
                # writing the only element of a broadcast axis would change its whole range
                return new_domain, buffer_slice
            return new_domain, _broadcast_axes_slice(buffer_slice, self.domain, self._ndarray.shape)
        assert common.is_relative_index_sequence(index_sequence)
        if len(index_sequence) < self._ndarray.ndim and Ellipsis not in index_sequence:
            return new_domain, (*index_sequence, Ellipsis)
        return new_domain, index_sequence


def _broadcast_axes_slice(
    slice_: common.RelativeIndexSequence, domain: common.Domain, shape: tuple[int, ...]
) -> common.RelativeIndexSequence:
    """`slice_` with every index into a size-1 axis spanning a longer range (a broadcast axis) reading its only element."""
    return tuple(
        (slice(None) if isinstance(s, slice) else 0)
        if size == 1 and not (common.UnitRange.is_finite(rng) and len(rng) == 1)
        else s
        for s, size, rng in zip(slice_, shape, domain.ranges, strict=True)
    )


@dataclasses.dataclass(frozen=True)
class LazyField(_FieldOperations, common.Field):
    """
    Field without a buffer, whose values are computed on the finite domain they are requested on.

    Its domain may be unbounded, as the one of the index field of a dimension. An element-wise
    operation with a `LazyField` gives an `NdArrayField` if a field with a buffer bounds the
    domain of the result, and a `LazyField` otherwise.
    """

    _domain: common.Domain
    #: Computes the values on a finite sub-domain of `_domain`, in the array library and on the
    #: device of the given field
    _values: Callable[[common.Domain, NdArrayField], NdArrayField]

    __eq__ = NdArrayField.__eq__  # type: ignore[assignment] # see `NdArrayField`

    @property
    def domain(self) -> common.Domain:
        return self._domain

    @functools.cached_property
    def dtype(self) -> core_defs.DType:
        # the values on an empty sub-domain have the dtype, without computing anything
        empty_ranges = (
            common.UnitRange(bound, bound)
            for rng in self._domain.ranges
            for bound in [
                next((b for b in (rng.start, rng.stop) if not isinstance(b, common.Infinity)), 0)
            ]
        )
        return self.values(common.Domain(dims=self._domain.dims, ranges=tuple(empty_ranges))).dtype

    @property
    def __gt_origin__(self) -> tuple[int, ...]:
        return self.values().__gt_origin__

    @property
    def ndarray(self) -> core_defs.NDArrayObject:
        return self.values().ndarray

    def asnumpy(self) -> np.ndarray:
        return self.values().asnumpy()

    def as_scalar(self) -> core_defs.Scalar:
        return self.values().as_scalar()

    def values(
        self, domain: Optional[common.Domain] = None, *, like: Optional[NdArrayField] = None
    ) -> NdArrayField:
        """
        Compute the values of the field.

        Args:
            domain: A finite domain inside the domain of the field, by default all of it.
                Dimensions the field does not have are ignored.
            like: Field to take the array library and device from, NumPy if not given.

        Raises:
            NotImplementedError: If the values are requested on an unbounded domain.
        """
        domain = (
            self._domain
            if domain is None
            else common.Domain(*(domain[dim] for dim in self._domain.dims))
        )
        if not common.Domain.is_finite(domain):
            raise NotImplementedError(
                f"A field has no values on the unbounded domain '{domain}': restrict it, or"
                " combine it with a field that bounds it."
            )
        return self._values(domain, _NUMPY_FIELD if like is None else like)

    def restrict(self, index: common.AnyIndexSpec) -> common.Field:  # type: ignore[override] # an `NdArrayField` if a point is selected
        index_sequence = common.as_any_index_sequence(
            embedded_common.canonicalize_any_index_sequence(index)
        )
        if not common.is_absolute_index_sequence(index_sequence):
            return self.values().restrict(index)
        # a point is selected from the values on the range holding it
        selection = [e for e in index_sequence if e.dim in self._domain.dims]
        ranges = [
            common.IndexRange(e.dim, common.UnitRange(e.value, e.value + 1))
            if isinstance(e, common.Index)
            else e
            for e in selection
        ]
        restricted = LazyField(embedded_common.sub_domain(self._domain, ranges), self._values)
        return restricted if ranges == selection else restricted.values()[selection]

    __getitem__ = restrict  # type: ignore[assignment] # see `restrict`

    def premap(self, *connectivities: common.Connectivity | fbuiltins.FieldOffset) -> common.Field:
        if not all(isinstance(c, common.CartesianConnectivity) for c in connectivities):
            return self.values().premap(*connectivities)  # rearranging values needs all of them
        shifts = cast(tuple[common.CartesianConnectivity, ...], connectivities)

        def values(domain: common.Domain, like: NdArrayField) -> NdArrayField:
            image = domain
            for shift in shifts:
                image = image.replace(
                    shift.domain_dim,
                    common.IndexRange(
                        shift.codomain, domain[shift.domain_dim].value + shift.offset
                    ),
                )
            return _domain_premap(self._values(image, like), *shifts)

        return LazyField(_premap_domain(self._domain, *shifts), values)


#: Field for the default of the array library and device of the values of a `LazyField`
_NUMPY_FIELD: Final = NdArrayField.from_array(np.empty(()), domain=common.Domain())


def index_field(dim: common.Dimension) -> LazyField:
    """Return the field of the indices of `dim`, defined on all of them."""
    return LazyField(
        common.Domain(common.IndexRange(dim, common.UnitRange.infinite())),
        lambda domain, like: NdArrayField.from_array(
            _identity_index_array(
                domain,
                dim,
                array_ops.of(like._ndarray),
                like=like.ndarray,
                dtype=fbuiltins.IndexType,
            ),
            domain=domain,
        ),
    )


def _apply_lazily(op: Callable[..., NdArrayField], *args: Any) -> common.Field:
    """
    Apply the element-wise `op` to `args`, of which at least one is a `LazyField`.

    The result is computed if a field with a buffer bounds its domain, and is a `LazyField` otherwise.
    """
    fields = [arg for arg in args if isinstance(arg, common.Field)]
    bounding_field = next((field for field in fields if isinstance(field, NdArrayField)), None)

    def values(domain: common.Domain, like: NdArrayField) -> NdArrayField:
        like = like if bounding_field is None else bounding_field
        return op(
            *(
                arg.values(domain, like=like)
                if isinstance(arg, LazyField)
                else arg[domain]
                if isinstance(arg, common.Field)
                else arg
                for arg in args
            )
        )

    result = LazyField(
        embedded_common.domain_intersection(*(field.domain for field in fields)), values
    )
    is_bounded = bounding_field is not None and common.Domain.is_finite(result.domain)
    return result.values() if is_bounded else result


class StaticValues(enum.Enum):
    """The static values of a connectivity when they are not a separate array."""

    #: the buffer holds them
    IN_BUFFER = enum.auto()
    #: there are none: the values exist only at run time
    RUN_TIME_ONLY = enum.auto()


@dataclasses.dataclass(frozen=True)
class NdArrayConnectivityField(
    common.GatherConnectivity[common.DimsT, common.DimT],
    NdArrayField[common.DimsT, core_defs.IntegralScalar],
):
    _codomain: common.DimT
    _skip_value: Optional[core_defs.IntegralScalar]
    #: The values of the table as an array that can be computed on now, possibly of another
    #: library, for domain inference. A creator sets them for a buffer that is a tracer; they
    #: must be the values of `_ndarray`.
    _static_values: core_defs.NDArrayObject | StaticValues = dataclasses.field(
        default=StaticValues.IN_BUFFER,
        kw_only=True,
        compare=False,
        repr=False,
        metadata=utils.gt4py_metadata(fingerprint=False),
    )

    @classmethod
    def from_array(  # type: ignore[override]
        cls,
        data: npt.ArrayLike | core_defs.NDArrayObject,
        /,
        codomain: common.DimT,
        *,
        domain: common.DomainLike,
        dtype: Optional[core_defs.DTypeLike] = None,
        skip_value: Optional[core_defs.IntegralScalar] = None,
    ) -> NdArrayConnectivityField:
        domain = common.domain(domain)
        array = _asarray(data, dtype)

        assert issubclass(array_ops.of(array).scalar_type(array.dtype), core_defs.INTEGRAL_TYPES)

        assert all(isinstance(d, common.Dimension) for d in domain.dims), domain
        assert len(domain) == array.ndim
        assert all(len(r) == s or s == 1 for r, s in zip(domain.ranges, array.shape))

        assert isinstance(codomain, common.Dimension)

        return cls(domain, array, codomain, _skip_value=skip_value)

    @classmethod
    def __gt_builtin_func__(cls, _: fbuiltins.BuiltInFunction) -> Never:  # type: ignore[override]
        raise NotImplementedError()

    @property
    def codomain(
        self,
    ) -> (
        common.DimT
    ):  # TODO(havogt): instead of inheriting from NdArrayField, steal implementation or common base
        return self._codomain

    @property
    def skip_value(self) -> Optional[core_defs.IntegralScalar]:
        return self._skip_value

    # These embedded run-time caches are only used to speed up repeated calls to
    # `_inverse_image` and `restrict`, and they should not be considered part of
    # the connectivity field definition, and therefore they should not be serialized.
    @functools.cached_property
    def _inverse_image_cache(self) -> dict[common.UnitRange, common.Domain]:
        return {}

    @functools.cached_property
    def _restrict_cache(self) -> dict[Any, tuple[common.Domain, Any, dict, dict]]:
        return {}

    def _inverse_image(self, image_range: common.UnitRange) -> common.Domain:
        if (new_domain := self._inverse_image_cache.get(image_range, None)) is None:
            assert common.UnitRange.is_finite(image_range)

            if self._static_values is StaticValues.RUN_TIME_ONLY:
                # all targets are assumed to be in range; the gather decides what the others read
                box: Optional[tuple[slice, ...]] = (slice(None),) * self._ndarray.ndim
            else:
                values = (
                    self._static_values
                    if self._static_values is not StaticValues.IN_BUFFER
                    else self._ndarray
                )
                image_ranges = [image_range]
                if self.skip_value is not None:
                    # reductions read skip values
                    image_ranges.append(common.UnitRange(self.skip_value, self.skip_value + 1))
                xp = array_ops.of(values).xp
                box = _inverse_image_box(values, image_ranges, xp)
            if box is None:
                raise ValueError("Restriction generates an empty domain.")

            new_domain = self.domain.slice_at[box]
            self._inverse_image_cache[image_range] = new_domain

        return new_domain

    def __setitem__(
        self,
        index: common.AnyIndexSpec,
        value: common.Field | core_defs.NDArrayObject | core_defs.IntegralScalar,
    ) -> Never:
        raise TypeError("'Connectivity' does not support item assignment.")

    def restrict(self, index: common.AnyIndexSpec) -> NdArrayConnectivityField:
        # Connectivities and arrays are not cached: they may belong to a trace that ends before the cache
        if (cached := self._restrict_cache.get(index, None)) is None:
            new_domain, buffer_slice = self._slice(index)
            # the trailing `Ellipsis` makes indexing with integers only return an array, not a scalar
            if Ellipsis not in buffer_slice:
                buffer_slice = (*buffer_slice, Ellipsis)
            cached = self._restrict_cache[index] = (new_domain, buffer_slice, {}, {})
        new_domain, buffer_slice, inverse_image_cache, restrict_cache = cached
        static_values = self._static_values
        if not isinstance(static_values, StaticValues):
            # static values that are not the buffer itself are restricted along with it
            static_values = static_values[buffer_slice]
        restricted_connectivity = dataclasses.replace(
            self,
            _domain=new_domain,
            _ndarray=self._ndarray[buffer_slice],
            _static_values=static_values,
        )
        restricted_connectivity.__dict__["_inverse_image_cache"] = inverse_image_cache
        restricted_connectivity.__dict__["_restrict_cache"] = restrict_cache
        return restricted_connectivity

    __getitem__ = restrict


def _premap_domain(domain: common.Domain, *connectivities: common.Connectivity) -> common.Domain:
    """Domain of a field on `domain` after a `premap` that only transforms the domain."""
    new_domain = domain
    for connectivity in connectivities:
        dim = connectivity.codomain
        dim_idx = domain.dim_index(dim)
        if dim_idx is None:
            raise ValueError(
                f"Incompatible index field expects a data field with dimension '{dim}'"
                f"but got '{domain}'."
            )

        current_range: common.UnitRange = domain[dim_idx].value
        new_ranges = connectivity._inverse_image(current_range)
        new_domain = new_domain.replace(dim_idx, *new_ranges)
    return new_domain


def _domain_premap(data: NdArrayField, *connectivities: common.Connectivity) -> NdArrayField:
    """`premap` implementation transforming only the field domain not the data (i.e. translation and relocation)."""
    return data.__class__.from_array(
        data._ndarray, domain=_premap_domain(data.domain, *connectivities), dtype=data.dtype
    )


def _gather_output_domain(
    field_domain: common.Domain, connectivities: Sequence[common.GatherConnectivity]
) -> common.Domain:
    """Output domain of a simultaneous gather: each codomain is replaced by the dimensions of its
    connectivity's domain; dimensions shared with the field domain are intersected in place."""
    domain = field_domain
    for conn in connectivities:
        cod = conn.codomain
        # the connectivity's domain, restricted to where it maps into the codomain's range
        narrowed = {nr.dim: nr.value for nr in conn._inverse_image(field_domain[cod].value)}
        # dimensions the connectivity adds that are not in the field yet
        introduced = [
            common.IndexRange(dim, rng) for dim, rng in narrowed.items() if dim not in domain.dims
        ]
        result: list[common.IndexRange] = []
        for nr in domain:
            if nr.dim == cod:  # the codomain expands into the connectivity's domain dimensions
                if cod in narrowed:  # keep the codomain itself when it maps to itself
                    result.append(common.IndexRange(cod, nr.value & narrowed[cod]))
                result.extend(introduced)
            elif nr.dim in narrowed:  # a dimension shared with the connectivity: narrow it
                result.append(common.IndexRange(nr.dim, nr.value & narrowed[nr.dim]))
            else:
                result.append(nr)
        domain = common.Domain(*result)
    return domain


def _gather_premap(data: NdArrayField, *connectivities: common.GatherConnectivity) -> NdArrayField:
    """
    `premap` as one `ArrayOps.take` along the field axes the connectivities touch, merged into one.

    The field axes from the first to the last one that is a codomain or is read by a connectivity
    are merged into one axis, indexed by a linear index laid out over the output dimensions that
    replace them. Axes before and after that run pass through unchanged, so a connectivity that
    reads no other field dimension takes along its codomain axis with its own table.
    """
    ops = array_ops.of(data._ndarray)
    xp = ops.xp
    new_domain = _gather_output_domain(data.domain, connectivities)
    if new_domain.is_empty():  # the tables cannot be restricted to an empty range
        empty = xp.empty(
            new_domain.shape,
            dtype=ops.dtype(data.dtype.scalar_type),
            device=ops.device(data._ndarray),
        )
        return data.__class__.from_array(empty, domain=new_domain, dtype=data.dtype)
    conn_by_codomain = {conn.codomain: conn for conn in connectivities}
    read = {*conn_by_codomain, *(dim for conn in connectivities for dim in conn.domain.dims)}
    touched = [i for i, dim in enumerate(data.domain.dims) if dim in read]
    lo, hi = touched[0], touched[-1] + 1
    gathered = new_domain.dims[lo : new_domain.ndim - (data.domain.ndim - hi)]

    buffer = data._ndarray
    indices, offset, stride = [], 0, 1
    for axis in reversed(range(lo, hi)):
        dim = data.domain.dims[axis]
        if dim in conn_by_codomain:
            conn = conn_by_codomain[dim]
            sub_domain = common.Domain(*(new_domain[d] for d in conn.domain.dims))
            conn = conn if sub_domain == conn.domain else conn.restrict(sub_domain)
            index, index_dims = ops.asarray(conn.ndarray), conn.domain.dims
        else:
            unit_range = new_domain[dim].value
            index = xp.arange(unit_range.start, unit_range.stop, device=ops.device(buffer))
            index_dims = (dim,)
        if index_dims != gathered:
            index = _lay_out(index, index_dims, new_domain, gathered, xp)
        if stride != 1:  # in int64, so that the linear index cannot overflow
            index = xp.astype(index, xp.int64) * stride
        indices.append(index)
        offset += data.domain[axis].value.start * stride
        stride *= buffer.shape[axis]

    if hi - lo > 1:
        # the offset is subtracted from the smallest index array only; a skipped neighbor may now
        # select another in-bounds element of the merged axis, which is allowed
        indices.sort(key=lambda index: math.prod(index.shape))
        indices[0] = xp.astype(indices[0], xp.int64)
        buffer = xp.reshape(buffer, (*buffer.shape[:lo], stride, *buffer.shape[hi:]))
    if offset != 0:
        indices[0] = indices[0] - offset
    flat_index = functools.reduce(operator.add, indices)
    new_buffer = ops.take(buffer, flat_index, axis=lo)
    return data.__class__.from_array(new_buffer, domain=new_domain, dtype=data.dtype)


def _lay_out(
    array: core_defs.NDArrayObject,
    dims: Sequence[common.Dimension],
    domain: common.Domain,
    target_dims: Sequence[common.Dimension],
    xp: ModuleType,
) -> core_defs.NDArrayObject:
    """`array` over `dims` laid out over `target_dims` of `domain`, with size-1 axes for the others."""
    order = sorted(range(len(dims)), key=lambda i: target_dims.index(dims[i]))
    if order != list(range(len(dims))):
        array = xp.permute_dims(array, tuple(order))
    shape = tuple(len(domain[d].value) if d in dims else 1 for d in target_dims)
    return xp.reshape(array, shape)


def _aligned_connectivity_table(
    connectivity: common.GatherConnectivity,
    domain: common.Domain,
    ops: array_ops.ArrayOps,
) -> core_defs.NDArrayObject:
    """
    `connectivity`'s index table on `domain`, with one axis per dimension of `domain`.

    The table is restricted to `domain`, which lies within it along the connectivity's dimensions.
    The axes of dimensions the connectivity does not have are of size 1.
    """
    sub_domain = common.Domain(*(domain[d] for d in connectivity.domain.dims))
    conn = connectivity if sub_domain == connectivity.domain else connectivity.restrict(sub_domain)
    return _lay_out(ops.asarray(conn.ndarray), conn.domain.dims, domain, domain.dims, ops.xp)


def _identity_index_array(
    domain: common.Domain,
    dim: common.Dimension,
    ops: array_ops.ArrayOps,
    *,
    like: core_defs.NDArrayObject,
    dtype: Optional[type] = None,
) -> core_defs.NDArrayObject:
    """Index array selecting `dim` unchanged over `domain`, in the field's index space, on the device of `like`."""
    xp = ops.xp
    d_idx = domain.dim_index(dim, allow_missing=False)
    unit_range = domain[d_idx].value
    indices = xp.arange(
        unit_range.start,
        unit_range.stop,
        dtype=None if dtype is None else ops.dtype(dtype),
        device=ops.device(like),
    )
    shape = tuple(len(unit_range) if i == d_idx else 1 for i in range(len(domain)))
    return xp.broadcast_to(xp.reshape(indices, shape), domain.shape)


def _inverse_image_box(
    index_array: core_defs.NDArrayObject,
    image_ranges: Sequence[common.UnitRange],
    xp: ModuleType,
) -> Optional[tuple[slice, ...]]:
    """
    Return the smallest hypercube slice containing all entries of `index_array` that are within one of `image_ranges`.

    Returns `None` if no entry is within `image_ranges`. The hypercube may contain other entries.

    Example:
        index_array =  0  1 -1
                       3  4 -1
                      -1 -1 -1

        With `image_ranges` [0, 5) it selects rows and columns [0, 2), with [0, 5) and [-1, 0)
        rows and columns [0, 3). With [1, 4) it selects rows and columns [0, 2), which also
        contain 0 and 4.
    """
    select_mask = functools.reduce(
        operator.or_, ((index_array >= r.start) & (index_array < r.stop) for r in image_ranges)
    )
    if not xp.any(select_mask):
        return None

    nnz: tuple[core_defs.NDArrayObject, ...] = xp.nonzero(select_mask)

    return tuple(
        slice(int(xp.min(dim_nnz_indices)), int(xp.max(dim_nnz_indices)) + 1)
        for dim_nnz_indices in nnz
    )


# -- Specialized implementations for builtin operations on array fields --


_builtin_implementations: dict[fbuiltins.BuiltInFunction, Callable[..., Any]] = {}


def _register_builtin(builtin: fbuiltins.BuiltInFunction, impl: Callable[..., Any]) -> None:
    """Register `impl` for `builtin`, unless the `ArrayOps` of the first field argument replaces it."""

    def dispatch(*args: Any, **kwargs: Any) -> Any:
        if builtin in _LAZY_BUILTINS and any(isinstance(arg, LazyField) for arg in args):
            return _apply_lazily(functools.partial(dispatch, **kwargs), *args)
        return _ops_of(*args).builtin_overrides.get(builtin, impl)(*args, **kwargs)

    dispatch.__name__ = getattr(impl, "__name__", builtin.name)
    assert builtin not in _builtin_implementations
    _builtin_implementations[builtin] = dispatch


_register_builtin(
    fbuiltins.abs,
    NdArrayField.__abs__,
)
_register_builtin(
    fbuiltins.power,
    NdArrayField.__pow__,
)

for name in (
    fbuiltins.UNARY_MATH_FP_BUILTIN_NAMES
    + fbuiltins.UNARY_MATH_FP_PREDICATE_BUILTIN_NAMES
    + fbuiltins.UNARY_MATH_NUMBER_BUILTIN_NAMES
):
    if name in ["abs", "power"]:
        continue
    _register_builtin(getattr(fbuiltins, name), _make_builtin(name, name))

_register_builtin(
    fbuiltins.minimum,
    _make_builtin("minimum", "minimum"),
)
_register_builtin(
    fbuiltins.maximum,
    _make_builtin("maximum", "maximum"),
)
_register_builtin(
    fbuiltins.fmod,
    _make_builtin("fmod", "fmod"),
)
_register_builtin(fbuiltins.where, _make_builtin("where", "where"))

#: The element-wise builtins, which accept a `LazyField`
_LAZY_BUILTINS: Final = frozenset(
    {
        fbuiltins.where,
        fbuiltins.astype,
        *(getattr(fbuiltins, name) for name in fbuiltins.MATH_BUILTIN_NAMES),
    }
)


def _to_field(value: common.Field | core_defs.Scalar, like: NdArrayField) -> common.Field:
    # TODO(havogt): this function is only to workaround broadcasting of scalars, once we have a ConstantField, we can broadcast to that directly
    return (
        value
        if isinstance(value, common.Field)
        else NdArrayField.from_array(
            array_ops.of(like._ndarray).asarray(value, like=like.ndarray), domain=common.Domain()
        )
    )


def _intersect_fields(
    *fields: common.Field | core_defs.Scalar,
    ignore_dims: Optional[common.Dimension | tuple[common.Dimension, ...]] = None,
) -> tuple[common.Field, ...]:
    # TODO(havogt): this function could be moved to common, but then requires a broadcast implementation for all field implementations;
    # currently blocked, because requiring the `_to_field` function, see comment there.
    like = next(f for f in fields if isinstance(f, NdArrayField))
    promoted_dims = common.promote_dims(
        *(f.domain.dims for f in fields if isinstance(f, common.Field))
    )
    broadcasted_fields = [_broadcast(_to_field(f, like), promoted_dims) for f in fields]

    intersected_domains = embedded_common.restrict_to_intersection(
        *[f.domain for f in broadcasted_fields], ignore_dims=ignore_dims
    )

    ops = array_ops.of(like._ndarray)
    return tuple(
        NdArrayField.from_array(
            ops.asarray(f.ndarray[_get_slices_from_domain_slice(f.domain, intersected_domain)]),
            domain=intersected_domain,
        )
        for f, intersected_domain in zip(broadcasted_fields, intersected_domains, strict=True)
    )


def _stack_domains(*domains: common.Domain, dim: common.Dimension) -> common.Domain:
    if not domains:
        return common.Domain()
    dim_start = domains[0][dim].value.start
    dim_stop = domains[-1][dim].value.stop
    return domains[0].replace(dim, common.IndexRange(dim, common.UnitRange(dim_start, dim_stop)))


def _concat(*fields: common.Field, dim: common.Dimension) -> common.Field:
    # TODO(havogt): this function could be extended to a general concat
    # currently only concatenate along the given dimension
    sorted_fields = sorted(fields, key=lambda f: f.domain[dim].value.start)

    for prev, curr in itertools.pairwise(sorted_fields):
        left = prev.domain[dim].value.stop
        right = curr.domain[dim].value.start
        if left > right:
            raise ValueError("Fields to concatenate must not overlap.")
        if left < right:
            raise embedded_exceptions.NonContiguousDomain(f"Cannot concatenate fields along {dim}.")
    new_domain = _stack_domains(*[f.domain for f in sorted_fields], dim=dim)
    xp = _ops_of(*sorted_fields).xp
    return NdArrayField.from_array(
        xp.concat(
            [xp.broadcast_to(f.ndarray, f.domain.shape) for f in sorted_fields],
            axis=new_domain.dim_index(dim, allow_missing=False),
        ),
        domain=new_domain,
    )


def _invert_domain(domain: common.Domain) -> tuple[common.Domain, ...]:
    assert domain.ndim == 1
    dim = domain.dims[0]
    rng = domain.ranges[0]

    if rng.is_empty():
        return (common.Domain(dims=(dim,), ranges=(common.UnitRange.infinite(),)),)

    result = []
    if rng.start is not common.Infinity.NEGATIVE:
        result.append(
            common.Domain(
                dims=(dim,), ranges=(common.UnitRange(common.Infinity.NEGATIVE, rng.start),)
            )
        )
    if rng.stop is not common.Infinity.POSITIVE:
        result.append(
            common.Domain(
                dims=(dim,), ranges=(common.UnitRange(rng.stop, common.Infinity.POSITIVE),)
            )
        )
    return tuple(result)


def _size0_field(
    like: NdArrayField, dims: tuple[common.Dimension, ...], dtype: core_defs.DType
) -> NdArrayField:
    ops = array_ops.of(like._ndarray)
    return NdArrayField.from_array(
        ops.xp.empty(
            (0,) * len(dims), dtype=ops.dtype(dtype.scalar_type), device=ops.device(like.ndarray)
        ),
        domain=common.Domain(dims=dims, ranges=(common.UnitRange(0, 0),) * len(dims)),
    )


def _concat_where(
    domain: common.Domain,
    true_field: common.Field,
    false_field: common.Field,
) -> common.Field:
    if domain.ndim != 1:
        raise NotImplementedError(
            "'concat_where': Can only concatenate fields with a 1-dimensional domain."
        )
    domain_dim = domain.dims[0]

    # intersect the field in dimensions orthogonal to the domain, then all slices in the domain field have same domain
    t_broadcasted, f_broadcasted = _intersect_fields(
        true_field, false_field, ignore_dims=domain_dim
    )

    true_domain = embedded_common.domain_intersection(t_broadcasted.domain, domain)
    t_slices = () if true_domain.is_empty() else (t_broadcasted[true_domain],)

    inverted_domains = _invert_domain(domain)
    false_domains = tuple(
        intersection
        for d in inverted_domains
        if not (
            intersection := embedded_common.domain_intersection(f_broadcasted.domain, d)
        ).is_empty()
    )
    f_slices = tuple(f_broadcasted[d] for d in false_domains)

    if len(t_slices) + len(f_slices) == 0:
        # no data to concatenate, return an empty field
        like = next(f for f in (true_field, false_field) if isinstance(f, NdArrayField))
        return _size0_field(like, dims=t_broadcasted.domain.dims, dtype=true_field.dtype)
    return _concat(*f_slices, *t_slices, dim=domain_dim)


_register_builtin(experimental.concat_where, _concat_where)


def _as_offset(offset: fbuiltins.FieldOffset, offset_field: NdArrayField) -> common.Connectivity:
    if not fbuiltins.is_cartesian_offset(offset):
        target_dims = ", ".join(d.value for d in offset.target)
        raise ValueError(
            f"'as_offset' is only supported for Cartesian offsets "
            f"(single target dimension equal to source dimension); "
            f"got source '{offset.source.value}' and target ({target_dims})."
        )
    source_dim = offset.source
    coords = _identity_index_array(
        offset_field.domain,
        source_dim,
        array_ops.of(offset_field._ndarray),
        like=offset_field.ndarray,
        dtype=fbuiltins.IndexType,
    )
    return common._connectivity(
        offset_field.ndarray + coords, codomain=source_dim, domain=offset_field.domain
    )


_register_builtin(experimental.as_offset, _as_offset)


def _make_reduction(
    builtin_name: str,
    reduce_op: Callable[[ModuleType, core_defs.NDArrayObject, int], core_defs.NDArrayObject],
    initial_value_op: Callable,
) -> Callable[..., NdArrayField[common.DimsT, core_defs.ScalarT]]:
    def _builtin_op(
        field: NdArrayField[common.DimsT, core_defs.ScalarT], axis: common.Dimension
    ) -> NdArrayField[common.DimsT, core_defs.ScalarT]:
        ops = array_ops.of(field._ndarray)

        if not axis.kind == common.DimensionKind.LOCAL:
            raise ValueError("Can only reduce local dimensions.")
        if axis not in field.domain.dims:
            raise ValueError(f"Field can not be reduced as it doesn't have dimension '{axis}'.")
        if len([d for d in field.domain.dims if d.kind is common.DimensionKind.LOCAL]) > 1:
            raise NotImplementedError(
                "Reducing a field with more than one local dimension is not supported."
            )
        current_offset_provider = embedded_context.get_offset_provider(None)
        assert current_offset_provider is not None
        offset_definition = common.get_offset(
            current_offset_provider, axis.value
        )  # assumes offset and local dimension have same name
        assert common.is_neighbor_table(offset_definition)

        assert isinstance(offset_definition, common.GatherConnectivity)
        # unlike the other dimensions, the neighbor dimension is not intersected: a reduction
        # needs the field at every neighbor of the table
        neighbors, table_neighbors = field.domain[axis], offset_definition.domain[axis]
        if not neighbors.value >= table_neighbors.value:
            raise ValueError(
                f"Field has neighbors '{neighbors}', which do not cover the neighbors "
                f"'{table_neighbors}' of the connectivity."
            )
        # the field and the table are read where both are defined, as in field arithmetic
        domain = embedded_common.domain_intersection(field.domain, offset_definition.domain)
        new_domain = common.Domain(*[nr for nr in domain if nr.dim != axis])
        if new_domain.is_empty():
            shape = tuple(
                len(nr.value) if common.UnitRange.is_finite(nr.value) else 1 for nr in new_domain
            )
            empty = ops.xp.empty(
                shape, dtype=ops.dtype(field.dtype.scalar_type), device=ops.device(field.ndarray)
            )
            return NdArrayField.from_array(empty, domain=new_domain)
        field = cast(NdArrayField, _broadcast(field, domain.dims))
        if domain != field.domain:
            field = field.restrict(domain)
        reduce_dim_index = domain.dims.index(axis)
        if offset_definition.skip_value is None:
            # a field broadcast (size 1) along a dimension of the table is expanded to its extent
            table_shape = tuple(
                len(nr.value) if nr.dim in offset_definition.domain.dims else 1 for nr in domain
            )
            neighbor_values = ops.xp.broadcast_to(
                field.ndarray, np.broadcast_shapes(field.ndarray.shape, table_shape)
            )
        else:
            table = _aligned_connectivity_table(offset_definition, domain, ops)
            neighbor_values = ops.where(
                table != offset_definition.skip_value,
                field.ndarray,
                initial_value_op(field),
            )

        return NdArrayField.from_array(
            reduce_op(ops.xp, neighbor_values, reduce_dim_index), domain=new_domain
        )

    _builtin_op.__name__ = builtin_name
    return _builtin_op


_register_builtin(
    fbuiltins.neighbor_sum,
    _make_reduction(
        "neighbor_sum",
        # without `dtype`, `sum` promotes bool and integers narrower than the default integer
        lambda xp, array, axis: xp.sum(array, axis=axis, dtype=array.dtype),
        lambda x: x.dtype.scalar_type(0),
    ),
)
_register_builtin(
    fbuiltins.max_over,
    _make_reduction(
        "max_over",
        lambda xp, array, axis: xp.max(array, axis=axis),
        lambda x: array_ops.of(x._ndarray).xp.min(x._ndarray),
    ),
)
_register_builtin(
    fbuiltins.min_over,
    _make_reduction(
        "min_over",
        lambda xp, array, axis: xp.min(array, axis=axis),
        lambda x: array_ops.of(x._ndarray).xp.max(x._ndarray),
    ),
)


def _field_from_array(
    data: Any,
    /,
    *,
    domain: Optional[common.DomainLike] = None,
    dtype: Optional[core_defs.DType] = None,
) -> NdArrayField:
    if not array_api_compat.is_array_api_obj(data):
        raise NotImplementedError(f"Cannot construct a 'Field' from '{type(data)}'.")
    assert domain is not None
    return NdArrayField.from_array(data, domain=domain, dtype=dtype)


def _connectivity_from_array(
    data: Any,
    /,
    codomain: common.Dimension,
    *,
    domain: Optional[common.DomainLike] = None,
    dtype: Optional[core_defs.DType] = None,
    skip_value: Optional[core_defs.IntegralScalar] = None,
) -> NdArrayConnectivityField:
    if not array_api_compat.is_array_api_obj(data):
        raise NotImplementedError(f"Cannot construct a 'Connectivity' from '{type(data)}'.")
    assert domain is not None
    return NdArrayConnectivityField.from_array(
        data, codomain, domain=domain, dtype=dtype, skip_value=skip_value
    )


common._field.register(object, _field_from_array)
common._connectivity.register(object, _connectivity_from_array)


def _broadcast(field: common.Field, new_dimensions: Sequence[common.Dimension]) -> common.Field:
    if field.domain.dims == new_dimensions:
        return field
    domain_slice: list[slice | None] = []
    index_ranges = []
    for dim in new_dimensions:
        if (pos := embedded_common._find_index_of_dim(dim, field.domain)) is not None:
            domain_slice.append(slice(None))
            index_ranges.append(common.IndexRange(dim, field.domain[pos].value))
        else:
            domain_slice.append(None)
            index_ranges.append(common.IndexRange(dim, common.UnitRange.infinite()))
    new_domain = common.Domain(*index_ranges)
    if isinstance(field, LazyField):
        values = field.values
        return LazyField(
            new_domain,
            lambda domain, like: cast(
                NdArrayField, _broadcast(values(domain, like=like), new_dimensions)[domain]
            ),
        )
    return common._field(field.ndarray[tuple(domain_slice)], domain=new_domain)


def _builtins_broadcast(
    field: common.Field | core_defs.Scalar, new_dimensions: tuple[common.Dimension, ...]
) -> common.Field:  # separated for typing reasons
    if isinstance(field, common.Field):
        return _broadcast(field, new_dimensions)
    raise AssertionError("Scalar case not reachable from 'fbuiltins.broadcast'.")


_register_builtin(fbuiltins.broadcast, _builtins_broadcast)


def _astype(field: common.Field | core_defs.ScalarT | tuple, type_: type) -> NdArrayField:
    if isinstance(field, NdArrayField):
        ops = array_ops.of(field._ndarray)
        return NdArrayField.from_array(
            ops.xp.astype(field.ndarray, ops.dtype(type_)), domain=field.domain
        )
    raise AssertionError("This is the NdArrayField implementation of 'fbuiltins.astype'.")


_register_builtin(fbuiltins.astype, _astype)  # type: ignore[arg-type]  # because fbuiltins.astype is overloaded


def _get_slices_from_domain_slice(
    domain: common.Domain,
    domain_slice: common.Domain | Sequence[common.IndexRange | common.Index],
) -> common.RelativeIndexSequence:
    """Generate slices for sub-array extraction based on index ranges or indices within a Domain.

    This function generates a tuple of slices that can be used to extract sub-arrays from a field. The provided
    index ranges or indices specify the dimensions and ranges of the sub-arrays to be extracted.

    Args:
        domain (common.Domain): The Domain object representing the original field.
        domain_slice (DomainSlice): A sequence of dimension names and associated ranges.

    Returns:
        tuple[slice | int | None, ...]: A tuple of slices representing the sub-array extraction along each dimension
                                       specified in the Domain. If a dimension is not included in the indices
                                       or ranges, a None is used to indicate expansion along that axis.
    """
    slice_indices: list[slice | common.IntIndex] = []

    for pos_old, (dim, _) in enumerate(domain):
        if (pos := embedded_common._find_index_of_dim(dim, domain_slice)) is not None:
            _, index_or_range = domain_slice[pos]
            slice_indices.append(_compute_slice(index_or_range, domain, pos_old))
        else:
            slice_indices.append(slice(None))
    return tuple(slice_indices)


def _compute_slice(
    rng: common.UnitRange | common.IntIndex, domain: common.Domain, pos: int
) -> slice | common.IntIndex:
    """Compute a slice or integer based on the provided range, domain, and position.

    Args:
        rng (DomainRange): The range to be computed as a slice or integer.
        domain (common.Domain): The domain containing dimension information.
        pos (int): The position of the dimension in the domain.

    Returns:
        slice | int: Slice if `new_rng` is a UnitRange, otherwise an integer.

    Raises:
        ValueError: If `new_rng` is not an integer or a UnitRange.
    """
    if isinstance(rng, common.UnitRange):
        # an open side of `rng` selects up to the field's own bound on that side (`None`)
        start = (
            rng.start - domain.ranges[pos].start
            if common.UnitRange.is_left_finite(domain.ranges[pos])
            and common.UnitRange.is_left_finite(rng)
            else None
        )
        stop = (
            rng.stop - domain.ranges[pos].start
            if common.UnitRange.is_right_finite(domain.ranges[pos])
            and common.UnitRange.is_right_finite(rng)
            else None
        )
        return slice(start, stop)
    elif common.is_int_index(rng):
        assert common.Domain.is_finite(domain)
        return rng - domain.ranges[pos].start
    else:
        raise ValueError(f"Can only use integer or UnitRange ranges, provided type: '{type(rng)}'.")
