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
import numbers
from collections.abc import Callable, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Never,
    NoReturn,
    Optional,
    Self,
    TypeGuard,
    cast,
    get_args,
    get_origin,
    overload,
)

from typing_extensions import Protocol, runtime_checkable

from gt4py._core import definitions as core_defs
from gt4py.next.common import dimensions, domains, fields, ranges


if TYPE_CHECKING:
    import gt4py.next.ffront.fbuiltins as fbuiltins


@dataclasses.dataclass(frozen=True)
class ConnectivityType:  # TODO(havogt): would better live in type_specifications but would have to solve a circular import
    #: Dimension definitions; dimension classes passed to the constructor are converted.
    domain: tuple[dimensions.DimensionDefinition, ...]
    codomain: dimensions.DimensionDefinition
    skip_value: Optional[core_defs.IntegralScalar]
    dtype: core_defs.DType

    def __post_init__(self) -> None:
        object.__setattr__(self, "domain", tuple(dimensions.dimension_definitions(self.domain)))
        object.__setattr__(self, "codomain", dimensions.dimension_definition(self.codomain))

    @property
    def has_skip_values(self) -> bool:
        return self.skip_value is not None


@dataclasses.dataclass(frozen=True)
class NeighborTableType:
    """
    The type of a neighbor table: what transformations and code generation see instead of the
    table (ADR 0019).

    `connectivity` is the `ConnectivityRef` of the `NeighborConnectivity` declaration the table is
    bound to. It determines the table's `domain` -- the declaration's domain extended by its local
    dimension -- and its `codomain`. A table cannot name its declaration: one sharing another
    connectivity's local dimension has a table over the same domain as the other's. So the record
    is bound to a declaration where both are known: by `check_neighbor_table`, by
    `offset_provider_to_type` given the declarations, or by hand for ahead-of-time compilation.

    A table bound to no declaration -- every table of hand-written IR, and every table below the
    frontend -- has the table's own structural `ConnectivityType` as `connectivity` instead, which
    is also what `NeighborTable.__gt_type__()` returns. Both forms give the same `domain` and
    `codomain`.
    """

    #: The declaration the table is bound to, or the table's structure. A declaration class
    #: passed to the constructor is converted to its ref.
    connectivity: ConnectivityRef | ConnectivityType
    dtype: core_defs.DType
    skip_value: Optional[core_defs.IntegralScalar]
    #: The table's number of entries per element. A declaration may leave it to the table; where
    #: it states one, `check_neighbor_table` checks the table against it.
    max_neighbors: int

    def __post_init__(self) -> None:
        if not isinstance(self.connectivity, (ConnectivityRef, ConnectivityType)):
            object.__setattr__(self, "connectivity", connectivity_ref(self.connectivity))
        if isinstance(structure := self.connectivity, ConnectivityType):
            # NOTE: the structure repeats the dtype and the skip value, which a declaration does
            # not have, so both forms keep them here; they must not disagree.
            if len(structure.domain) != 2:
                raise ValueError(
                    f"A neighbor table is two-dimensional, got the domain '{structure.domain}'."
                )
            if structure.dtype != self.dtype or structure.skip_value != self.skip_value:
                raise ValueError(
                    f"The dtype and skip value of a neighbor table type, '{self.dtype}' and"
                    f" '{self.skip_value}', disagree with those of its structure,"
                    f" '{structure.dtype}' and '{structure.skip_value}'."
                )

    @property
    def domain(self) -> tuple[dimensions.DimensionDefinition, dimensions.DimensionDefinition]:
        if isinstance(self.connectivity, ConnectivityType):
            first, second = self.connectivity.domain
            return (first, second)
        return (self.connectivity.domain, self.connectivity.local)

    @property
    def codomain(self) -> dimensions.DimensionDefinition:
        return self.connectivity.codomain

    @property
    def has_skip_values(self) -> bool:
        return self.skip_value is not None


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
        # NOTE: structural, also for a neighbor table: a table cannot tell which declaration it is
        # bound to (see `NeighborTableType`), and `neighbor_table_type` adds its neighbor count.
        return ConnectivityType(
            domain=tuple(dimensions.dimension_definitions(self.domain.dims)),
            codomain=dimensions.dimension_definition(self.codomain),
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
    def __gt_type__(self) -> ConnectivityType: ...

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
        index_field: Connectivity | type[NeighborConnectivity],
        *args: Connectivity | type[NeighborConnectivity],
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

    See `dimensions.cartesian_shift` for the index offset and the codomain of the shift.
    """
    integral_offset, codomain = dimensions.cartesian_shift(dim, offset)
    return CartesianConnectivity(dim, integral_offset, codomain=codomain)


def neighbor_table_type(table: NeighborTable) -> NeighborTableType:
    """The type of `table` bound to no declaration: its structure and its neighbor count."""
    structure = table.__gt_type__()
    return NeighborTableType(
        connectivity=structure,
        dtype=structure.dtype,
        skip_value=structure.skip_value,
        max_neighbors=len(table.domain.ranges[1]),
    )


# -- Connectivity declarations (ADR 0031) --


#: Interned refs: equal refs are the identical object (see `dimensions.DimensionDefinition`).
_CONNECTIVITY_REF_INTERN: Final[dict[tuple[Any, ...], ConnectivityRef]] = {}


class _InternedConnectivityRefMeta(type):
    """Makes `ConnectivityRef(...)` an interning factory, also for unpickling."""

    def __call__(  # a factory with the dataclass's signature
        cls,
        module: str,
        qualname: str,
        domain: dimensions.DimensionDefinition,
        codomain: dimensions.DimensionDefinition,
        local: dimensions.DimensionDefinition,
        max_neighbors: Optional[int] = None,
        min_neighbors: Optional[int] = None,
    ) -> ConnectivityRef:
        if not isinstance(module, str) or not isinstance(qualname, str):
            raise TypeError(f"Invalid connectivity module or qualname: {module!r}, {qualname!r}.")
        key = (module, qualname, domain, codomain, local, max_neighbors, min_neighbors)
        if (ref := _CONNECTIVITY_REF_INTERN.get(key)) is None:
            # validates in `__post_init__`; `setdefault`, so that racing threads get the same ref
            ref = _CONNECTIVITY_REF_INTERN.setdefault(key, super().__call__(*key))
        return ref


@dataclasses.dataclass(frozen=True, eq=False)
class ConnectivityRef(metaclass=_InternedConnectivityRefMeta):
    """
    An immutable, interned value referring to a `NeighborConnectivity` declaration.

    What type specifications, `NeighborTableType` and the backends carry instead of the class,
    as `dimensions.DimensionDefinition` is for a dimension. `connectivity_ref(cls)` creates it. Two
    declarations with equal refs are the same connectivity.

    Examples:
        >>> class Vertex(dimensions.DimensionIndex): ...
        >>> class Edge(dimensions.DimensionIndex): ...
        >>> class V2E(NeighborConnectivity[Vertex, Edge], max_neighbors=6):
        ...     class Local(dimensions.LocalDimensionIndex): ...
        >>> ref = connectivity_ref(V2E)
        >>> ref.tag, ref.offset_tag
        ('gt4py.next.common.connectivities:V2E', 'gt4py.next.common.connectivities:V2E.Local')
        >>> ref.local == dimensions.dimension_definition(V2E.Local), ref.max_neighbors
        (True, 6)
    """

    module: str
    qualname: str
    domain: dimensions.DimensionDefinition
    codomain: dimensions.DimensionDefinition
    #: The local dimension, which the connectivity declares (nested) or shares.
    local: dimensions.DimensionDefinition
    #: Number of entries per element, i.e. the table's second extent, if declared.
    max_neighbors: Optional[int] = None
    #: Least number of *valid* neighbors of any element, if declared. Fewer than `max_neighbors`
    #: means that the table pads with skip values.
    min_neighbors: Optional[int] = None

    def __post_init__(self) -> None:
        for role, dim in (("domain", self.domain), ("codomain", self.codomain)):
            if not isinstance(dim, dimensions.DimensionDefinition) or (
                dim.kind is dimensions.DimensionKind.LOCAL
            ):
                raise TypeError(f"'{self.qualname}': its {role} must be a non-local dimension.")
        if (
            not isinstance(self.local, dimensions.DimensionDefinition)
            or self.local.kind is not dimensions.DimensionKind.LOCAL
        ):
            raise TypeError(f"'{self.qualname}': '{self.local}' is not a local dimension.")
        for name in ("max_neighbors", "min_neighbors"):
            _check_neighbor_count(self.qualname, name, getattr(self, name))
        if (
            self.max_neighbors is not None
            and self.min_neighbors is not None
            and self.min_neighbors > self.max_neighbors
        ):
            raise ValueError(
                f"'{self.qualname}': 'min_neighbors' ({self.min_neighbors}) exceeds"
                f" 'max_neighbors' ({self.max_neighbors})."
            )

    def __reduce__(self) -> tuple[Any, ...]:
        # By value, through the constructor, so an unpickled ref is interned too.
        return (ConnectivityRef, self._identity_key())

    def _identity_key(self) -> tuple[Any, ...]:
        return (
            self.module,
            self.qualname,
            self.domain,
            self.codomain,
            self.local,
            self.max_neighbors,
            self.min_neighbors,
        )

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, ConnectivityRef):
            return self._identity_key() == other._identity_key()
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    # Cached, as for `DimensionDefinition`; not a field, so not pickled or fingerprinted.
    @functools.cached_property
    def _hash(self) -> int:
        return hash(self._identity_key())

    def __hash__(self) -> int:
        return self._hash

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: Any) -> Self:
        return self

    def __str__(self) -> str:
        return self.qualname

    def __repr__(self) -> str:
        return f"ConnectivityRef({self.tag})"

    @functools.cached_property  # not a field: not pickled or fingerprinted
    def tag(self) -> dimensions.Tag:
        """The connectivity's identity: its qualified Python name, `module:qualname`."""
        return f"{self.module}:{self.qualname}"

    @functools.cached_property  # not a field: not pickled or fingerprinted
    def owns_local(self) -> bool:
        """
        Whether the connectivity declares its local dimension, as its nested `Local` class.

        Otherwise it shares the local dimension of another connectivity, or adopts one declared
        on its own.
        """
        return self.local.module == self.module and self.local.qualname == f"{self.qualname}.Local"

    @functools.cached_property  # not a field: not pickled or fingerprinted
    def offset_tag(self) -> dimensions.Tag:
        """
        The name of the connectivity in the IR, and its key in an offset provider.

        The tag of its local dimension if it declares it (see `owns_local`): shifts, neighbor
        reductions and sparse arguments then all find its table under one string. Otherwise its
        own tag, since the local dimension's tag already names the table of the connectivity that
        declares it.
        """
        return self.local.tag if self.owns_local else self.tag


def _check_neighbor_count(qualname: str, name: str, count: Any) -> None:
    if count is None:
        return
    if not isinstance(count, numbers.Integral) or isinstance(count, bool):
        raise TypeError(f"'{qualname}': '{name}' must be an integer, got '{count!r}'.")
    if count < 0:
        raise ValueError(f"'{qualname}': '{name}' must be non-negative, got {count}.")


#: Name of the class attribute holding a declaration's ref.
_CONNECTIVITY_REF_ATTR: Final = "_gt_connectivity_ref_"


def connectivity_ref(
    connectivity: type[NeighborConnectivity] | ConnectivityRef,
) -> ConnectivityRef:
    """
    Return the value referring to `connectivity` (a declaration or already a ref).

    Raises:
        TypeError: If `connectivity` is neither, e.g. the bare `NeighborConnectivity`.
    """
    if isinstance(connectivity, ConnectivityRef):
        return connectivity
    if isinstance(connectivity, ConnectivityMeta) and (
        ref := connectivity.__dict__.get(_CONNECTIVITY_REF_ATTR)
    ):
        return ref
    raise TypeError(
        f"'{connectivity!r}' is not a connectivity declaration; declare one by subclassing"
        " 'NeighborConnectivity[Domain, Codomain]'."
    )


#: Selects the table of `V2E[i]` outside DSL code, i.e. in embedded execution, from the offset
#: provider of the current context. Registered by the frontend (`ffront.fbuiltins`): the embedded
#: context sits above `common`, which cannot import it (see `tach.toml`).
_neighbor_selector: Optional[Callable[[type[NeighborConnectivity], int], Connectivity]] = None


def register_neighbor_selector(
    selector: Callable[[type[NeighborConnectivity], int], Connectivity],
) -> None:
    """Register how `V2E[i]` finds its table in embedded execution; see `_neighbor_selector`."""
    global _neighbor_selector
    _neighbor_selector = selector


class ConnectivityMeta(type):
    """
    Metaclass of `NeighborConnectivity` declarations.

    A declaration is a class that is never instantiated. It is written in DSL code (`a(V2E)`,
    `a(V2E[0])`, `V2E.Local`), and it is what a neighbor table bound to it must match. Like a
    dimension, it compares and hashes by its ref: a redefinition with the same domain, codomain,
    local dimension and counts is the same connectivity. Unlike a dimension, it is pickled by
    reference, like any class, so a declaration that has since been redefined cannot be pickled;
    the toolchain carries its `ConnectivityRef` instead.
    """

    # NOTE: `Local` is deliberately *not* annotated here, nor on `NeighborConnectivity`: an
    # annotated `Local` makes every declaration's nested class a *variable* for the type checkers,
    # so `Field[Dims[V, V2E.Local]]` is rejected (pyright) or "not valid as a type" (mypy, for
    # the assigned form). Library code reads it through `local_dimension_of`.
    domain: dimensions.Dimension
    codomain: dimensions.Dimension

    def __new__(
        mcs, name: str, bases: tuple[type, ...], namespace: dict[str, Any], /, **kwargs: Any
    ) -> ConnectivityMeta:
        # NOTE: as for dimensions: the tag must name one declaration, which a plain call of the
        # metaclass does not.
        if "__qualname__" not in namespace:
            raise TypeError(
                f"Connectivity '{name}' must be declared with a 'class' statement: a"
                " connectivity's tag is its qualified name, which has to name one declaration."
            )
        # NOTE: a connectivity is what its ref holds, so a body with more is silently ignored by
        # its comparisons, in the toolchain and in the caches.
        if namespace.get("__module__") != __name__ and (
            extra := sorted(
                key
                for key in namespace
                if key != "Local" and not (key.startswith("__") and key.endswith("__"))
            )
        ):
            raise TypeError(
                f"Connectivity '{name}' declares {', '.join(map(repr, extra))}: the body of a"
                " connectivity declaration holds its 'Local' dimension and a docstring only."
            )
        return super().__new__(mcs, name, bases, namespace, **kwargs)

    def __call__(cls, *args: Any, **kwargs: Any) -> NoReturn:
        raise TypeError(
            f"'{cls.__qualname__}' is a connectivity declaration and cannot be instantiated;"
            " bind a neighbor table to it through the offset provider."
        )

    def _ref_or_none(cls) -> Optional[ConnectivityRef]:
        return cls.__dict__.get(_CONNECTIVITY_REF_ATTR)

    def __eq__(cls, other: object) -> bool:
        if cls is other:
            return True
        if isinstance(other, ConnectivityMeta):
            ref = cls._ref_or_none()
            return ref is not None and ref == other._ref_or_none()
        return NotImplemented

    def __ne__(cls, other: object) -> bool:
        result = ConnectivityMeta.__eq__(cls, other)
        return result if result is NotImplemented else not result

    def __hash__(cls) -> int:
        # NOTE: not the hash of the ref, as for dimensions: a class and its ref are not
        # interchangeable as keys. The bare `NeighborConnectivity`, which has no ref, hashes by
        # identity.
        if (ref := cls._ref_or_none()) is None:
            return type.__hash__(cls)
        return hash((ConnectivityMeta, ref))

    @property
    def tag(cls) -> dimensions.Tag:
        """The connectivity's identity: its qualified Python name, `module:qualname`."""
        return connectivity_ref(cast(type[NeighborConnectivity], cls)).tag

    @property
    def offset_tag(cls) -> dimensions.Tag:
        """The connectivity's name in the IR and its offset-provider key; see `ConnectivityRef`."""
        return connectivity_ref(cast(type[NeighborConnectivity], cls)).offset_tag

    @overload
    def __getitem__(cls, item: int) -> Connectivity: ...
    @overload
    def __getitem__(cls, item: Any) -> Any: ...
    def __getitem__(cls, item: Any) -> Any:
        # NOTE: `numbers.Integral`, not `int`, so `V2E[np.int32(1)]` does not fall through to
        # type-parameter subscription; `bool` is excluded so `V2E[True]` is an error.
        if isinstance(item, numbers.Integral) and not isinstance(item, bool):
            if _neighbor_selector is None:
                raise RuntimeError(
                    f"'{cls.__qualname__}[{item}]' needs the embedded execution context; import"
                    " 'gt4py.next' first."
                )
            return _neighbor_selector(cast(type[NeighborConnectivity], cls), int(item))
        if cls._ref_or_none() is not None:
            raise TypeError(
                f"'{cls.__qualname__}[{item!r}]': a connectivity is indexed by an integer"
                " neighbor position."
            )
        # A metaclass `__getitem__` shadows `__class_getitem__`, so type-parameter subscription
        # (`NeighborConnectivity[V, E]`) has to be forwarded explicitly.
        return cast(Any, cls).__class_getitem__(item)

    def __repr__(cls) -> str:
        ref = cls._ref_or_none()
        return ref.tag if ref is not None else super().__repr__()

    def __str__(cls) -> str:
        return cls.__qualname__


class NeighborConnectivity[Domain: dimensions.DimensionIndex, Codomain: dimensions.DimensionIndex](
    metaclass=ConnectivityMeta
):
    """
    Declare a neighbor connectivity: for each `Domain` element, a list of `Codomain` neighbors.

    The declaration names the connectivity's local dimension -- its nested `Local` class -- and
    optionally its neighbor counts. It holds no data: the neighbor table is bound at call time
    through the offset provider, under the key `offset_tag`. `check_neighbor_table` checks a
    table against the declaration.

    Instead of declaring its own, a connectivity can share the local dimension of another one
    (`Local: TypeAlias = C2E.Local`), or adopt one declared on its own; it is then named in the IR
    by its own tag (see `ConnectivityRef.offset_tag`).

    `V2E.domain` and `V2E.codomain` are *equal* to the classes in the bases, not necessarily
    identical: the subscription `NeighborConnectivity[Vertex, Edge]` is cached by `typing`, so a
    redefined `Vertex` with the same definition gets the alias holding the old class (ADR 0030).

    Examples:
        >>> class Vertex(dimensions.DimensionIndex): ...
        >>> class Edge(dimensions.DimensionIndex): ...
        >>> class V2E(NeighborConnectivity[Vertex, Edge], max_neighbors=6, min_neighbors=5):
        ...     class Local(dimensions.LocalDimensionIndex): ...
        >>> V2E.domain == Vertex, V2E.codomain == Edge, local_dimension_of(V2E) is V2E.Local
        (True, True, True)
        >>> V2E.offset_tag == V2E.Local.tag
        True
    """

    # NOTE: `Local` is not annotated (see `ConnectivityMeta`); every subclass declares it, as a
    # nested class or as `Local: TypeAlias = <a local dimension>`.
    domain: ClassVar[dimensions.Dimension]
    codomain: ClassVar[dimensions.Dimension]

    def __init_subclass__(
        cls,
        /,
        *,
        max_neighbors: Optional[int] = None,
        min_neighbors: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        name = cls.__qualname__
        if "<locals>" in name:
            raise TypeError(
                f"'{name}' must be declared at module level: a connectivity's tag is its"
                " qualified name, which must name one declaration."
            )
        if cls.__module__ == "__mp_main__":
            # as for dimensions: the tag must be the same in a `multiprocessing` spawn worker
            cls.__module__ = "__main__"
        params = [
            get_args(base)
            for base in cls.__dict__.get("__orig_bases__", ())
            if get_origin(base) is NeighborConnectivity
        ]
        if len(params) != 1 or len(params[0]) != 2:
            raise TypeError(
                f"'{name}' must derive from 'NeighborConnectivity[Domain, Codomain]' directly,"
                " with both dimensions given."
            )
        domain, codomain = params[0]
        for role, dim in (("Domain", domain), ("Codomain", codomain)):
            if (
                not isinstance(dim, dimensions.DimensionMeta)
                or dim.kind is dimensions.DimensionKind.LOCAL
            ):
                raise TypeError(f"'{name}': '{role}' must be a non-local dimension, got '{dim}'.")
        local = cls.__dict__.get("Local")
        # NOTE: by kind, not by `LocalDimensionIndex`: see there.
        if not (
            isinstance(local, dimensions.DimensionMeta)
            and local.kind is dimensions.DimensionKind.LOCAL
        ):
            raise TypeError(
                f"'{name}' must declare its local dimension, either as a nested class"
                " ('class Local(LocalDimensionIndex): ...') or by sharing one"
                " ('Local: TypeAlias = C2E.Local')."
            )
        # NOTE: the ref is set before anything can hash the class (see `ConnectivityMeta`).
        ref = ConnectivityRef(
            module=cls.__module__,
            qualname=name,
            domain=dimensions.dimension_definition(cast(dimensions.Dimension, domain)),
            codomain=dimensions.dimension_definition(cast(dimensions.Dimension, codomain)),
            local=dimensions.dimension_definition(cast(dimensions.Dimension, local)),
            max_neighbors=max_neighbors,
            min_neighbors=min_neighbors,
        )
        type.__setattr__(cls, _CONNECTIVITY_REF_ATTR, ref)
        type.__setattr__(cls, "domain", domain)
        type.__setattr__(cls, "codomain", codomain)
        super().__init_subclass__(**kwargs)


def local_dimension_of(
    connectivity: type[NeighborConnectivity],
) -> type[dimensions.DimensionIndex]:
    """
    The local dimension a connectivity declares, or shares.

    Library code reads `V2E.Local` through this accessor: the attribute is intentionally not
    annotated, so that a declaration's `Local` stays a *type* for the type checkers (see
    `ConnectivityMeta`).

    Raises:
        TypeError: If `connectivity` is not a connectivity declaration.
    """
    connectivity_ref(connectivity)  # raises for anything that is not a declaration
    return cast(type[dimensions.DimensionIndex], connectivity.__dict__["Local"])


def check_neighbor_table(
    connectivity: type[NeighborConnectivity] | ConnectivityRef,
    table: NeighborTable | NeighborTableType,
) -> NeighborTableType:
    """
    Check that a neighbor table matches the connectivity declaration it is bound to.

    Skip values are checked on the table's *type*: a table with a `skip_value` counts as having
    skip values whether or not any entry uses it.

    Args:
        connectivity: The declaration, or its ref.
        table: The bound table, or its type (which is all an ahead-of-time compilation has).

    Returns:
        The type of the table bound to `connectivity`.

    Raises:
        ValueError: On the first mismatch, naming the connectivity and the mismatch.
    """
    ref = connectivity_ref(connectivity)

    def fail(reason: str) -> NoReturn:
        raise ValueError(
            f"The table bound to '{ref.qualname}' does not match its declaration: {reason}."
        )

    if isinstance(table, NeighborTableType):
        table_type = table
    elif is_neighbor_table(table):
        table_type = neighbor_table_type(table)
    else:
        fail(f"expected a neighbor table, got '{table}'")
    if isinstance(table_type.connectivity, ConnectivityRef) and table_type.connectivity != ref:
        fail(f"its type is bound to '{table_type.connectivity.qualname}'")
    expected_domain = (ref.domain, ref.local)
    if table_type.domain != expected_domain:
        fail(
            f"its domain is '({', '.join(map(str, table_type.domain))})',"
            f" expected '({', '.join(map(str, expected_domain))})'"
        )
    if table_type.codomain != ref.codomain:
        fail(f"its codomain is '{table_type.codomain}', expected '{ref.codomain}'")
    if table_type.dtype is None or table_type.dtype.kind not in (
        core_defs.DTypeKind.INT,
        core_defs.DTypeKind.UINT,
    ):
        fail(f"its dtype '{table_type.dtype}' is not integral")
    max_neighbors = table_type.max_neighbors
    if ref.max_neighbors is not None and max_neighbors != ref.max_neighbors:
        fail(
            f"it has {max_neighbors} neighbors per element,"
            f" expected max_neighbors={ref.max_neighbors}"
        )
    if ref.min_neighbors is not None:
        if ref.min_neighbors > max_neighbors:
            fail(
                f"min_neighbors={ref.min_neighbors} exceeds its {max_neighbors} neighbors per element"
            )
        if ref.min_neighbors < max_neighbors and not table_type.has_skip_values:
            fail(
                f"min_neighbors={ref.min_neighbors} < {max_neighbors} requires a skip value,"
                " but the table has none"
            )
        if ref.min_neighbors == max_neighbors and table_type.has_skip_values:
            fail(
                f"min_neighbors == max_neighbors == {max_neighbors} means every element has all"
                f" its neighbors, but the table has skip value {table_type.skip_value}"
            )
    return dataclasses.replace(table_type, connectivity=ref)
