# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import copyreg
import enum
import functools
import sys
import types
from collections.abc import Iterable, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    ForwardRef,
    Generic,
    Literal,
    NamedTuple,
    NoReturn,
    Optional,
    TypeGuard,
    TypeVar,
    TypeVarTuple,
    Unpack,
    cast,
    overload,
)

from typing_extensions import TypeIs

from gt4py._core import definitions as core_defs
from gt4py.eve import utils
from gt4py.next.common import ranges


if TYPE_CHECKING:
    from gt4py.next.common import connectivities, domains
else:
    # An import cycle: the `Dimension` operators build objects of higher layers (`I < 1` a
    # `Domain`, `I + 1` a `Connectivity`). Importing them lazily only hides it (also from `tach`).
    # TODO(egparedes): break the cycle, e.g. by registering the operators from outside, as done
    #   for the fbuiltins.
    connectivities = utils.lazy_import_module(".connectivities")
    domains = utils.lazy_import_module(".domains")


#: A concrete dimension as a type argument, e.g. `Index[DimT]`; the class itself is a `type[DimT]`.
DimT = TypeVar("DimT", bound="Dimension")


DimT_co = TypeVar("DimT_co", bound="Dimension", covariant=True)


ShapeTs = TypeVarTuple("ShapeTs")


class Dims(tuple[Unpack[ShapeTs]]): ...


DimsT = TypeVar("DimsT", bound=Dims, covariant=True)


DomainDimT = TypeVar("DomainDimT", bound="Dimension")


type Tag = str


@enum.unique
class DimensionKind(enum.StrEnum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    LOCAL = "local"


@enum.unique
class CartesianRole(enum.StrEnum):
    """The role of a dimension in a dual pair on a Cartesian axis (see ADR 0026)."""

    POINT = "point"
    EDGE = "edge"


_DIM_KIND_ORDER = {DimensionKind.HORIZONTAL: 0, DimensionKind.LOCAL: 1, DimensionKind.VERTICAL: 2}


def is_valid_tag(tag: Tag) -> bool:
    """Return whether `tag` has the shape `module:qualname` of a dimension."""
    module, sep, qualname = tag.partition(":")
    return bool(
        sep
        and module
        and all(part.isidentifier() for part in module.split("."))
        and qualname
        and ":" not in qualname
        and all(part == "<locals>" or part.isidentifier() for part in qualname.split("."))
    )


def _lookup_tag(tag: Tag) -> Any:
    """Return the object a dimension tag resolves to among loaded modules."""
    module, _, qualname = tag.partition(":")
    obj = sys.modules.get(module)
    for name in qualname.split("."):
        obj = getattr(obj, name, None)
    return obj


class DimensionId(NamedTuple):
    """A dimension as a value: tag, kind, axis flag, role and unqualified dual name.

    The toolchain carries dimension classes, not these values.
    """

    tag: Tag
    kind: DimensionKind
    #: Whether the dimension is on a Cartesian axis, including either member of a dual pair.
    is_cartesian_axis: bool = False
    cartesian_role: Optional[CartesianRole] = None
    dual: Optional[str] = None

    @classmethod
    def from_dimension(cls, dim: Any) -> DimensionId:
        """Return the value of the dimension class `dim`, rejecting anything that is not one."""
        if not isinstance(dim, DimensionMeta):
            raise TypeError(f"Expected a dimension, got '{dim!r}'.")
        if is_declaration_base(dim):
            raise TypeError(
                f"'{dim.__qualname__}' is a base class for declaring dimensions, not a dimension."
            )
        return dim._gt_dimension_key_

    def as_plain_values(self) -> tuple[Tag, str, bool, Optional[str], Optional[str]]:
        """Return the dimension identity as plain values."""
        role = self.cartesian_role.value if self.cartesian_role is not None else None
        return self.tag, self.kind.value, self.is_cartesian_axis, role, self.dual

    def to_dimension(self) -> type[Dimension]:
        """
        Return a dimension class with this value, without importing its module.

        If the qualified name resolves to a dimension with the same value in an already loaded
        module, return it. Otherwise, synthesize a class with the declaration base implied by the
        value.

        The values are validated, since a key can come from IR text or from a pickle (see
        `_reduce_dimension`); `kind` and `cartesian_role` may be enum values as strings.

        Examples:
            >>> class I(CartesianDimension): ...
            >>> DimensionId.from_dimension(I).to_dimension() == I
            True
            >>> DimensionId(I.tag, I.kind, is_cartesian_axis=True).to_dimension() == I
            True
        """
        tag, kind, is_cartesian_axis, cartesian_role, dual = self
        if not isinstance(tag, str):
            raise TypeError(f"A dimension tag must be a 'str', got {tag!r}.")
        if not isinstance(is_cartesian_axis, bool):
            raise TypeError(f"'is_cartesian_axis' must be a 'bool', got {is_cartesian_axis!r}.")
        kind = DimensionKind(kind)
        cartesian_role = CartesianRole(cartesian_role) if cartesian_role is not None else None
        if (cartesian_role is None) != (dual is None):
            raise ValueError("A dimension must give both 'cartesian_role' and 'dual' or neither.")
        if dual is not None:
            if not is_cartesian_axis:
                raise ValueError("A dimension with a dual must be a Cartesian axis.")
            if not isinstance(dual, str):
                raise TypeError(f"A dual name must be a 'str', got {dual!r}.")
            if not dual.isidentifier():
                raise ValueError(f"'{dual}' is not a valid dual identifier.")
        module, _, qualname = tag.partition(":")
        if not is_valid_tag(tag):
            raise ValueError(f"'{tag}' is not a dimension tag ('module:qualname').")
        value = DimensionId(tag, kind, is_cartesian_axis, cartesian_role, dual)
        dim = _lookup_tag(tag)
        if isinstance(dim, DimensionMeta) and not is_declaration_base(dim):
            if DimensionId.from_dimension(dim) == value:
                return cast("type[Dimension]", dim)
        base: Any
        if cartesian_role is CartesianRole.POINT:
            base = types.GenericAlias(CartesianAxisPoint, dual)
        elif cartesian_role is CartesianRole.EDGE:
            base = types.GenericAlias(CartesianAxisEdge, dual)
        else:
            base = CartesianDimension if is_cartesian_axis else Dimension
        # `__init_subclass__` validates the rest, e.g. a local Cartesian axis
        return types.new_class(
            qualname.rpartition(".")[2],
            (base,),
            {"kind": kind},
            lambda ns: ns.update(__module__=module, __qualname__=qualname),
        )


# Names of the class attributes holding each class's own value and hash. Declaration bases have a
# unique object as their value; concrete dimensions have a `DimensionId`.
_KEY_ATTR: Final = "_gt_dimension_key_"
_HASH_ATTR: Final = "_gt_dimension_hash_"


# Name of the attribute that the classes dimensions are declared from set to `True` in their own
# body. `DimensionMeta.__new__` sets it to `False` on every other class.
_DECLARATION_BASE_ATTR: Final = "_gt_declaration_base_"


def is_declaration_base(dim: DimensionMeta) -> bool:
    """Whether `dim` is one of the classes that dimensions are declared from, not a dimension."""
    # NOTE: every class has its own value, see `DimensionMeta.__new__`. Not looked up in
    # `dim.__dict__`: `Domain.__init__` calls this, and `torch.compile` traces it when it unflattens
    # a field, but cannot build the `__dict__` of a class it has no source of.
    return dim._gt_declaration_base_


# The names a dimension declaration may have in its class body, besides those Python sets.
_DECLARATION_NAMES: Final = frozenset(
    {
        "kind",
        "__module__",
        "__qualname__",
        "__doc__",
        "__firstlineno__",
        "__static_attributes__",
        "__classdictcell__",
        "__orig_bases__",
        "__type_params__",
    }
)


class DimensionMeta(type):
    """
    Metaclass of all dimension classes: the operators of a dimension, e.g. `I + 1` or `I[0:5]`.

    A concrete dimension is identified by its tag, kind and whether it is a Cartesian axis.
    Dimension classes with the same value compare and hash equal. With an integer, the ordering
    operators and `==` build a `Domain`, and `!=` raises `NotImplementedError`.
    """

    kind: DimensionKind
    _gt_dimension_key_: Any
    _gt_dimension_hash_: int

    # Whether this is one of the classes dimensions are declared from. `__new__` sets it on every
    # class, so that a dimension does not inherit it from the class it is declared from.
    _gt_declaration_base_: bool

    # NOTE: `__getitem__` takes integers, which would make a dimension iterable through the
    # sequence protocol (indices 0, 1, 2, ...): `list(I)` would never end.
    __iter__: ClassVar[None] = None

    def __new__(
        mcs,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        /,
        **kwargs: Any,
    ) -> DimensionMeta:
        # `False` unless the body sets it. `type.__new__` calls the `__new__` of a more derived
        # metaclass of the bases again with this namespace, so the flag may already be there.
        namespace = {_DECLARATION_BASE_ATTR: False, **namespace}
        # NOTE: a dimension is what its tag, kind and axis flag hold, and a class rebuilt from them
        # (after pickling, or by the toolchain) has nothing else. `tag` has its own error.
        extra = namespace.keys() - _DECLARATION_NAMES - {"tag"}
        if namespace[_DECLARATION_BASE_ATTR] is False:
            extra.discard(_DECLARATION_BASE_ATTR)
        if namespace.get("__module__") != __name__ and extra:
            raise TypeError(
                f"Dimension '{name}' declares {', '.join(sorted(map(repr, extra)))}: the"
                " body of a dimension class must be empty, apart from a docstring and 'kind'."
            )
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)
        if is_declaration_base(cls):
            # A distinct value keeps declaration bases unequal without a comparison special case.
            key = object()
            hash_ = type.__hash__(cls)
        else:
            cartesian_role, dual = _declared_dual(cls)
            tag = f"{cls.__module__}:{cls.__qualname__}"
            key = DimensionId(
                tag, cls.kind, issubclass(cls, AnyCartesianDimension), cartesian_role, dual
            )
            hash_ = hash(key)
        # `typing.Generic` finishes setting its attributes before `type.__new__` returns.
        type.__setattr__(cls, _KEY_ATTR, key)
        type.__setattr__(cls, _HASH_ATTR, hash_)
        return cls

    def __setattr__(cls, name: str, value: Any) -> None:
        if isinstance(cls.__dict__.get(_KEY_ATTR), DimensionId):
            raise AttributeError(f"Dimension '{cls.__qualname__}' is immutable.")
        super().__setattr__(name, value)

    def __delattr__(cls, name: str) -> None:
        if isinstance(cls.__dict__.get(_KEY_ATTR), DimensionId):
            raise AttributeError(f"Dimension '{cls.__qualname__}' is immutable.")
        super().__delattr__(name)

    @property
    def tag(cls) -> Tag:
        """
        The dimension's identity: its qualified Python name, and its spelling in the IR.

        Use `__qualname__` for display, see `__str__`.
        """
        return DimensionId.from_dimension(cls).tag

    def __repr__(cls) -> str:
        if is_declaration_base(cls):
            return type.__repr__(cls)
        return f"{cls.tag}[{cls.kind}]"

    def __str__(cls) -> str:
        # the unqualified name, for readable diagnostics; `repr` has the full tag
        if is_declaration_base(cls):
            return type.__repr__(cls)
        return f"{cls.__qualname__}[{cls.kind}]"

    if not TYPE_CHECKING:
        # Only for their error messages: index arithmetic belongs to the dimensions on a Cartesian
        # axis (see `CartesianDimensionMeta`). Hidden from type checkers, which reject it elsewhere.
        def __add__(cls, offset: Any) -> NoReturn:
            raise _no_index_arithmetic_error(cls)

        __sub__ = __add__

    # NOTE: the self-types below are not supertypes of the metaclass. mypy applies them at the
    # call sites, but rejects the definitions, hence the suppressions.
    def __getitem__[D: Dimension](  # type: ignore[misc]
        cls: type[D], key: IntIndex | slice[IntIndex | None, IntIndex | None, None], /
    ) -> IndexRange[D]:
        """
        Select a range on this dimension, in absolute coordinates.

        `I[3]` is the range of the single index `3` and `I[3:5]` the range `[3, 5)`. A missing
        bound is open: indexing a field with it extends to the field's own bound. A negative
        bound is an absolute coordinate, not counted from the end.

        Raises:
            TypeError: If the key is not an integer or a slice of integers or `None` without a
                step, or if this is one of the classes dimensions are declared from.

        Examples:
            >>> class I(CartesianDimension): ...
            >>> print(I[3], I[0:10])
            I=(3:4) I=(0:10)
            >>> I[5:].value
            UnitRange(5, Infinity.POSITIVE)
            >>> I[0:2] == IndexRange(I, ranges.UnitRange(0, 2))
            True
        """
        if is_declaration_base(cls):
            if cls.__type_params__:
                return types.GenericAlias(cls, key)  # type: ignore[return-value]
            raise TypeError(
                f"'{cls.__qualname__}' is a base class for declaring dimensions, not a dimension."
            )
        if isinstance(key, slice):
            start, stop = key.start, key.stop
            if key.step is None and all(
                b is None or _is_strict_int_index(b) for b in (start, stop)
            ):
                # `UnitRange` turns the bounds into `int`s
                return IndexRange(
                    cls,
                    ranges.UnitRange(
                        ranges.Infinity.NEGATIVE if start is None else start,
                        ranges.Infinity.POSITIVE if stop is None else stop,
                    ),
                )
        elif _is_strict_int_index(key):
            # an `int`, so that `key + 1` cannot overflow a NumPy integer
            key = int(key)
            return IndexRange(cls, ranges.UnitRange(key, key + 1))
        raise TypeError(
            f"'{cls.__qualname__}[...]' takes an integer ('{cls.__qualname__}[3]') or a slice"
            f" of integers without a step ('{cls.__qualname__}[0:10]', '{cls.__qualname__}[5:]'),"
            f" got {key!r}."
        )

    # TODO(egparedes): the comparison operators that build a `Domain` from an integer (`>`, `>=`,
    #   `<`, `<=` and `==` below) might disappear in the future in favour of the direct
    #   index-range notation, e.g. `I[1:]` and `I[:5]`.
    def __gt__(cls: type[Dimension], value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(value + 1, ranges.Infinity.POSITIVE),)
        )

    def __ge__(cls: type[Dimension], value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(value, ranges.Infinity.POSITIVE),)
        )

    def __lt__(cls: type[Dimension], value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(ranges.Infinity.NEGATIVE, value),)
        )

    def __le__(cls: type[Dimension], value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(ranges.Infinity.NEGATIVE, value + 1),)
        )

    @overload  # type: ignore[override]  # incompatible with `type.__eq__`, which returns `bool`.
    def __eq__(cls, value: DimensionMeta) -> bool: ...
    # TODO(egparedes): a dimension compared with an integer is truthy (`I == 3` is a non-empty
    #   `Domain`), so generic comparisons of values holding dimensions, e.g. `[I] == [3]`, are
    #   true. This might be fixed in the future by using the index-range notation (`I[3]`) to
    #   create the ranges for `concat_where()`.
    @overload
    def __eq__(cls, value: core_defs.IntegralScalar) -> domains.Domain: ...
    def __eq__(  # type: ignore[misc]
        cls: type[Dimension], value: DimensionMeta | core_defs.IntegralScalar
    ) -> bool | domains.Domain:
        if cls is value:
            return True
        if isinstance(value, DimensionMeta):
            return (
                cls._gt_dimension_hash_ == value._gt_dimension_hash_
                and cls._gt_dimension_key_ == value._gt_dimension_key_
            )
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            return domains.Domain(dims=(cls,), ranges=(ranges.UnitRange(value, value + 1),))
        return NotImplemented

    @overload  # type: ignore[override]  # incompatible with `type.__ne__`, which returns `bool`.
    def __ne__(cls, value: DimensionMeta) -> bool: ...
    @overload
    def __ne__(cls, value: core_defs.IntegralScalar) -> domains.Domain: ...
    def __ne__(  # type: ignore[misc]
        cls: type[Dimension], value: DimensionMeta | core_defs.IntegralScalar
    ) -> bool | domains.Domain:
        if cls is value:
            return False
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            raise NotImplementedError(
                "'Dimension.__ne__' with an integer value produces two disjoint domains, "
                "which is not supported. Use 'concat_where(dim < value, ...) "
                "concat_where(dim > value, ...)' to express the condition, see ADR 22."
            )
        if isinstance(value, DimensionMeta):
            return (
                cls._gt_dimension_hash_ != value._gt_dimension_hash_
                or cls._gt_dimension_key_ != value._gt_dimension_key_
            )
        return NotImplemented

    def __hash__(cls) -> int:
        return cls._gt_dimension_hash_


def _no_index_arithmetic_error(dim: DimensionMeta) -> TypeError:
    return TypeError(
        f"'{dim.__qualname__}' is not a Cartesian axis: only a dimension declared as"
        " 'CartesianDimension', 'CartesianAxisPoint' or 'CartesianAxisEdge' has index arithmetic."
    )


def _not_staggerable_error(dim: DimensionMeta) -> TypeError:
    return TypeError(
        f"'{dim.__qualname__}' has no declared dual and cannot be staggered: only a dimension"
        " declared as 'CartesianAxisPoint' or 'CartesianAxisEdge' has one."
    )


class CartesianDimensionMeta(DimensionMeta):
    """Metaclass of the dimensions on a Cartesian axis: integer and half-integer index shifts."""

    if TYPE_CHECKING:
        # An integer shift on any Cartesian axis, a half shift only on a dimension of a dual pair.
        # The self-types are not supertypes of the metaclass: mypy applies them at the call sites,
        # but rejects the definitions, hence the suppressions.
        @overload
        def __add__(cls, offset: int) -> connectivities.Connectivity: ...
        @overload
        def __add__(  # type: ignore[misc]
            cls: type[HasDual[Any]], offset: float
        ) -> connectivities.Connectivity: ...
        def __add__(cls, offset: int | float) -> connectivities.Connectivity: ...

        @overload
        def __sub__(cls, offset: int) -> connectivities.Connectivity: ...
        @overload
        def __sub__(  # type: ignore[misc]
            cls: type[HasDual[Any]], offset: float
        ) -> connectivities.Connectivity: ...
        def __sub__(cls, offset: int | float) -> connectivities.Connectivity: ...

    def __add__(  # type: ignore[misc, no-redef]
        cls: type[AnyCartesianDimension], offset: int | float
    ) -> connectivities.Connectivity:
        if is_declaration_base(cls):
            raise _no_index_arithmetic_error(cls)
        return connectivities.connectivity_for_cartesian_shift(cls, offset)

    def __sub__(  # type: ignore[misc, no-redef]
        cls: type[AnyCartesianDimension], offset: int | float
    ) -> connectivities.Connectivity:
        return cls + (-offset)  # type: ignore[operator]


_tuple_new: Final = tuple.__new__


def _new_index[D: Dimension](dim: type[D], value: int) -> Index[D]:
    """Make `dim(value)`: the index, not an instance of the dimension class."""
    # NOTE: built directly, since `NamedTuple.__new__` is a Python function
    return _tuple_new(Index, (dim, value))


class Dimension(metaclass=DimensionMeta):
    """
    The base of all dimensions. A concrete dimension is a *subclass*, which is never instantiated.

    `tag`, its qualified Python name, is how a dimension is spelled in the IR. Calling a dimension
    makes an `Index` on it and subscripting it an `IndexRange`. Annotate a dimension as
    `type[Dimension]`.

    Examples:
        >>> class I(CartesianDimension): ...
        >>> class K(CartesianDimension, kind=DimensionKind.VERTICAL): ...
        >>> str(I), K.kind
        ('I[horizontal]', <DimensionKind.VERTICAL: 'vertical'>)

        `repr` spells the full tag, `module:qualname`, then the kind. In a doctest the module is
        the one the docstring belongs to:

        >>> I
        gt4py.next.common.dimensions:I[horizontal]

        >>> I(0)
        I=0
        >>> I(0).dim is I, I(0).value
        (True, 0)
        >>> print(I[0:5])
        I=(0:5)

        A dimension is identified by its qualified name, kind, Cartesian axis role and dual name.
        Declaring it again, e.g. in a re-run notebook cell, returns an equal but distinct class:

        >>> class I2(CartesianDimension): ...
        >>> I == I, I == I2
        (True, False)
        >>> old_I = I
        >>> class I(CartesianDimension): ...
        >>> old_I == I, old_I is I
        (True, False)
    """

    _gt_declaration_base_: ClassVar[bool] = True
    _gt_dimension_key_: ClassVar[Any]
    _gt_dimension_hash_: ClassVar[int]

    kind: ClassVar[DimensionKind] = DimensionKind.HORIZONTAL

    def __new__[D: Dimension](cls: type[D], value: int) -> Index[D]:  # type: ignore[misc]
        # NOTE: this is the signature of `I(3)` for type checkers, and what runs for the classes
        # dimensions are declared from: each dimension gets `_new_index`, see `__init_subclass__`.
        raise TypeError(
            f"'{cls.__qualname__}' is a base class for declaring dimensions, not a dimension."
        )

    def __init_subclass__(cls, /, kind: Optional[DimensionKind] = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not is_declaration_base(cls):
            # set here and not checked in `__new__`, since creating an index is a hot path
            type.__setattr__(cls, "__new__", staticmethod(_new_index))
        if "tag" in cls.__dict__:
            raise TypeError(
                f"'{cls.__qualname__}' sets 'tag' in its class body, which has no effect:"
                " a dimension's tag is its qualified Python name. Rename the class instead."
            )
        if cls.__module__ == "__mp_main__":
            # The name of a script's `__main__` in a `multiprocessing` spawn worker: the tag and
            # fingerprint must be the same as in the parent process.
            type.__setattr__(cls, "__module__", "__main__")
        if not is_declaration_base(cls) and isinstance(cls, CartesianDimensionMeta) != issubclass(
            cls, AnyCartesianDimension
        ):
            raise TypeError(
                f"'{cls.__qualname__}' has the metaclass of the dimensions on a Cartesian axis but"
                " does not derive from 'CartesianDimension': declare it with 'CartesianDimension'."
            )
        if not is_declaration_base(cls) and not (
            len(cls.__bases__) == 1
            and cls.__bases__[0]
            in (Dimension, CartesianDimension, CartesianAxisPoint, CartesianAxisEdge)
        ):
            # A dimensional value has no room for additional declaration data.
            raise TypeError(
                f"'{cls.__qualname__}' must subclass exactly one of 'Dimension',"
                " 'CartesianDimension', 'CartesianAxisPoint' and 'CartesianAxisEdge': a dimension"
                " cannot derive from another dimension or from other classes."
            )
        if kind is not None and "kind" in cls.__dict__:
            raise TypeError(
                f"'{cls.__qualname__}' gives its kind twice, as a class keyword and in its body."
            )
        type.__setattr__(cls, "kind", DimensionKind(cls.kind if kind is None else kind))
        if cls.kind is DimensionKind.LOCAL and issubclass(cls, AnyCartesianDimension):
            raise TypeError(
                f"'{cls.__qualname__}' is a Cartesian axis and cannot have kind 'local'."
            )


class AnyCartesianDimension(Dimension, metaclass=CartesianDimensionMeta):
    """Any dimension on a Cartesian axis, with or without a declared dual."""

    _gt_declaration_base_: ClassVar[bool] = True


class CartesianDimension(AnyCartesianDimension):
    """
    A dimension on a Cartesian axis: integer index arithmetic.

    Mesh locations (vertices, edges, cells) and index spaces without geometry subclass
    `Dimension` directly. Half-integer shifts require a dual pair declared by `CartesianAxisPoint`
    and `CartesianAxisEdge`.

    Examples:
        >>> class I(CartesianDimension): ...
        >>> (I + 1).codomain is I
        True
        >>> (I + 0.5)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: 'I' has no declared dual and cannot be staggered: ...

        A mesh location is not an axis:

        >>> class Cell(Dimension): ...
        >>> Cell + 1  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: 'Cell' is not a Cartesian axis: ...

    """

    _gt_declaration_base_: ClassVar[bool] = True


_DUAL_ATTR: Final = "_gt_dual_"


class _Dual:
    """Class-level descriptor returning the other member of a dual pair."""

    def __get__[X: CartesianAxisPoint[Any] | CartesianAxisEdge[Any]](
        self, obj: object, owner: type[HasDual[X]]
    ) -> type[X]:
        value = DimensionId.from_dimension(owner)
        if value.cartesian_role is None:
            raise _not_staggerable_error(owner)
        role = (
            CartesianRole.POINT
            if value.cartesian_role is CartesianRole.EDGE
            else CartesianRole.EDGE
        )
        module, _, qualname = value.tag.partition(":")
        scope = qualname.rpartition(".")[0]
        dual_qualname = f"{scope}.{value.dual}" if scope else value.dual
        expected = DimensionId(f"{module}:{dual_qualname}", value.kind, True, role, owner.__name__)
        found = _lookup_tag(expected.tag)
        if found is not None:
            if (
                not isinstance(found, DimensionMeta)
                or is_declaration_base(found)
                or DimensionId.from_dimension(found) != expected
            ):
                raise TypeError(
                    f"Expected dimension '{expected!r}', found '{found!r}' at '{expected.tag}'."
                )
            return cast("type[X]", found)
        dual = getattr(owner, _DUAL_ATTR, None)
        if dual is None:
            dual = expected.to_dimension()
            type.__setattr__(owner, _DUAL_ATTR, dual)
        return cast("type[X]", dual)


class HasDual[X: CartesianAxisPoint[Any] | CartesianAxisEdge[Any]](CartesianDimension):
    """Either member of a dual pair on a Cartesian axis."""

    _gt_declaration_base_: ClassVar[bool] = True

    #: The other member of the dual pair.
    dual = _Dual()


class CartesianAxisPoint[X: CartesianAxisEdge[Any]](HasDual[X]):
    """
    The points (cells, or full levels) of a Cartesian axis whose dual is the edge dimension `X`.

    The edge with index `i` sits half a cell below the point with index `i` (see ADR 0026).

    Examples:
        >>> class KHalf(CartesianAxisEdge["K"], kind=DimensionKind.VERTICAL): ...
        >>> class K(CartesianAxisPoint[KHalf], kind=DimensionKind.VERTICAL): ...
        >>> K.dual == KHalf and KHalf.dual == K
        True
        >>> (K + 0.5).codomain == KHalf
        True
    """

    _gt_declaration_base_: ClassVar[bool] = True


class CartesianAxisEdge[X: CartesianAxisPoint[Any]](HasDual[X]):
    """The edges (faces, or half levels) of a Cartesian axis whose dual is `X`."""

    _gt_declaration_base_: ClassVar[bool] = True


def _declared_dual(
    cls: DimensionMeta,
) -> tuple[Optional[CartesianRole], Optional[str]]:
    """Return the axis role and qualified dual name declared in `cls`'s base."""
    class_base: type[HasDual[Any]]
    if issubclass(cls, CartesianAxisPoint):
        role, class_base = CartesianRole.POINT, CartesianAxisEdge
    elif issubclass(cls, CartesianAxisEdge):
        role, class_base = CartesianRole.EDGE, CartesianAxisPoint
    else:
        return None, None
    orig_bases = cast("Any", cls).__dict__.get("__orig_bases__", ())
    args = cast("Any", orig_bases[0].__args__ if orig_bases else ())
    if len(args) != 1 or (
        isinstance(args[0], (str, ForwardRef))
        and not (args[0] if isinstance(args[0], str) else args[0].__forward_arg__).isidentifier()
    ):
        raise TypeError(
            f"'{cls.__qualname__}' must name its dual with exactly one identifier, got {args!r}."
        )
    arg = args[0]
    if isinstance(arg, (str, ForwardRef)):
        return role, arg if isinstance(arg, str) else arg.__forward_arg__
    if (
        not isinstance(arg, DimensionMeta)
        or is_declaration_base(arg)
        or not issubclass(arg, class_base)
    ):
        raise TypeError(
            f"'{cls.__qualname__}' must name a '{class_base.__name__}' dimension as its dual,"
            f" got {arg!r}."
        )
    if arg.__module__ != cls.__module__:
        raise TypeError(
            f"'{cls.__qualname__}' and its dual '{arg.__qualname__}' must be declared in the same"
            f" module, got '{cls.__module__}' and '{arg.__module__}'."
        )
    if arg.kind != cls.kind:
        raise TypeError(
            f"'{cls.__qualname__}' and its dual '{arg.__qualname__}' must have the same kind,"
            f" got '{cls.kind}' and '{arg.kind}'."
        )
    other = DimensionId.from_dimension(arg)
    if (
        arg.__qualname__.rpartition(".")[0] != cls.__qualname__.rpartition(".")[0]
        or other.dual != cls.__name__
    ):
        raise TypeError(
            f"'{arg.__qualname__}' names '{other.dual}' as its dual in enclosing scope"
            f" '{arg.__qualname__.rpartition('.')[0]}', not '{cls.__qualname__}'."
        )
    return role, arg.__name__


class Index(NamedTuple, Generic[DimT_co]):
    """
    A point on one dimension, in absolute coordinates: `I(3)`.

    A tuple `(dim, value)`, like its range counterpart `IndexRange`: both are an
    `IndexSelection`, and both compare and hash by value.

    `value` is an `int`. Creating an index is a hot path, so `I(3)` keeps what it is given, without
    checking or converting it, and the type of `I(...)` is `int`. A range, `I[3]` or `I[3:5]`,
    converts NumPy integers to `int`.
    """

    dim: type[DimT_co]
    value: int

    def __repr__(self) -> str:
        return f"{self.dim.__qualname__}={self.value}"


class IndexRange(NamedTuple, Generic[DimT_co]):
    """
    A range on one dimension, in absolute coordinates: `I[0:10]`.

    The range counterpart of an `Index`, which is a point on its dimension: both are an
    `IndexSelection`.
    """

    dim: type[DimT_co]
    value: ranges.UnitRange

    def __repr__(self) -> str:
        # the same short form as a point (`I=3`)
        return f"{self.dim.__qualname__}={self.value}"


#: A point or a range on one dimension, in absolute coordinates. Both hold the dimension in
#: `dim` and the selection in `value`, but they index differently: a point removes the
#: dimension from a field, while a range keeps it.
type IndexSelection[D: Dimension] = Index[D] | IndexRange[D]


def _reduce_dimension(cls: DimensionMeta) -> Any:
    """
    Pickle a dimension class by its value, so it need not be importable where it is loaded.

    Loading gives a class with these properties in the loading process, see
    `DimensionId.to_dimension`. The base classes declared in this module are pickled by reference.
    """
    if is_declaration_base(cls):
        return cls.__qualname__
    # The key goes as a plain tuple of plain values, which `to_dimension` takes as well: a
    # `DimensionId` and each enum member would each be reduced again, doubling the pickle.
    key = DimensionId.from_dimension(cls)
    return (DimensionId.to_dimension, (key.as_plain_values(),))


# `copyreg` looks the reduction up by the exact metaclass
copyreg.pickle(DimensionMeta, _reduce_dimension)
copyreg.pickle(CartesianDimensionMeta, _reduce_dimension)


def is_staggered(dim: type[Dimension]) -> bool:
    """Return whether `dim` is the edge dimension of a dual pair."""
    return DimensionId.from_dimension(dim).cartesian_role is CartesianRole.EDGE


def flip_staggered(dim: type[Dimension]) -> type[Dimension]:
    """Return the dual of `dim`: the other dimension of its dual pair."""
    if DimensionId.from_dimension(dim).cartesian_role is None:
        raise _not_staggerable_error(dim)
    return cast("type[HasDual[Any]]", dim).dual


def as_non_staggered(dim: type[Dimension]) -> type[Dimension]:
    """Return the point dimension of `dim`'s pair (`dim` itself if not an edge dimension)."""
    if is_staggered(dim):
        return flip_staggered(dim)
    return dim


def is_cartesian_axis(dim: type[Dimension]) -> bool:
    """Return whether `dim` is either cell class of a Cartesian axis."""
    return DimensionId.from_dimension(dim).is_cartesian_axis


def cartesian_shift(dim: type[Dimension], offset: int | float) -> tuple[int, type[Dimension]]:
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
        >>> class IHalf(CartesianAxisEdge["I"]): ...
        >>> class I(CartesianAxisPoint[IHalf]): ...
        >>> cartesian_shift(I, 2) == (2, I)
        True
        >>> cartesian_shift(I, 0.5) == (1, flip_staggered(I))
        True
        >>> cartesian_shift(flip_staggered(I), 0.5) == (0, I)
        True
    """
    integral_offset, staggered_offset = divmod(offset, 1)
    if staggered_offset == 0.5:
        if not is_staggered(dim):
            integral_offset += 1
        return int(integral_offset), flip_staggered(dim)
    else:
        assert staggered_offset == 0
        return int(integral_offset), dim


def dimension_order_key(tag: Tag, kind: DimensionKind) -> tuple[int, str, str]:
    """
    Return the sort key of the dimension with `tag` and `kind` in `order_dimensions`.

    It needs no dimension class, e.g. for names in generated code that only spell the tag.
    """
    # NOTE: the qualname first, not the tag: moving a declaration to another module must not
    # reorder a field's dimensions. The tag only breaks ties between same-named dimensions.
    return (_DIM_KIND_ORDER[kind], tag.partition(":")[2], tag)


def _dimension_order_key(dim: type[Dimension]) -> tuple[int, str, str]:
    return dimension_order_key(dim.tag, dim.kind)


def order_dimensions(dims: Iterable[type[Dimension]]) -> list[type[Dimension]]:
    """Find the canonical ordering of the dimensions in `dims`."""
    if sum(1 for dim in dims if dim.kind == DimensionKind.LOCAL) > 1:
        raise ValueError("There are more than one dimension with DimensionKind 'LOCAL'.")
    return sorted(dims, key=_dimension_order_key)


def check_dimension(obj: object) -> None:
    """
    Raise `TypeError` if `obj` is not a dimension.

    A dimension is a dimension class, but not one of the base classes dimensions are declared from
    (`Dimension`, `CartesianDimension`, ...): a `type[Dimension]` annotation accepts those too.
    """
    DimensionId.from_dimension(obj)


def check_dims(dims: Sequence[type[Dimension]]) -> None:
    _check_dims(tuple(dims))


@functools.cache
def _check_dims(dims: tuple[type[Dimension], ...]) -> None:
    # A dimension and its staggered counterpart (i.e. sharing the same non-staggered base dimension)
    # denote different grid locations and must not appear together in the same field/domain: mixing
    # them is ambiguous (it makes `order_dimensions` non-total and produces duplicate backend tags).
    seen: dict[type[Dimension], type[Dimension]] = {}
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


def promote_dims(*dims_list: Sequence[type[Dimension]]) -> list[type[Dimension]]:
    """
    Find an ordering of multiple lists of dimensions.

    The resulting list contains all unique dimensions from the input lists,
    sorted first by dims_kind_order, i.e., `Dimension.kind` (`HORIZONTAL` < `LOCAL` < `VERTICAL`) and then
    lexicographically by their unqualified name.

    Examples:
        >>> class I(CartesianDimension, kind=DimensionKind.HORIZONTAL): ...
        >>> class J(CartesianDimension, kind=DimensionKind.HORIZONTAL): ...
        >>> class K(CartesianDimension, kind=DimensionKind.VERTICAL): ...
        >>> class E2V(Dimension, kind=DimensionKind.LOCAL): ...
        >>> class E2C(Dimension, kind=DimensionKind.LOCAL): ...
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
def _promote_dims(
    dims_list: tuple[tuple[type[Dimension], ...], ...],
) -> tuple[type[Dimension], ...]:
    for dims in dims_list:
        check_dims(dims)
    unique_dims = {dim for dims in dims_list for dim in dims}

    promoted_dims = order_dimensions(unique_dims)
    check_dims(promoted_dims)
    return tuple(promoted_dims)


type IntIndex = int | core_defs.IntegralScalar


type RelativeIndexElement = IntIndex | slice | types.EllipsisType


#: Slice syntax for a range on a dimension, `field[I(5):I(10)]`; a missing bound is open, and
#: the only step is 1. Evaluated lazily, because `slice` is not subscriptable at runtime.
type IndexSlice[D: Dimension] = (
    slice[Index[D], Index[D], Literal[1] | None]
    | slice[Index[D], None, Literal[1] | None]
    | slice[None, Index[D], Literal[1] | None]
)


type AbsoluteIndexElement = IndexSelection | IndexSlice


type AnyIndexElement = RelativeIndexElement | AbsoluteIndexElement


type AbsoluteIndexSequence = Sequence[IndexSelection | IndexSlice]


#: An absolute index after `embedded.common.canonicalize_any_index_sequence`: no slices.
type CanonicalAbsoluteIndexSequence = Sequence[IndexSelection]


type RelativeIndexSequence = tuple[
    slice | IntIndex | types.EllipsisType, ...
]  # is a tuple but called Sequence for symmetry


type AnyIndexSequence = RelativeIndexSequence | AbsoluteIndexSequence


type AnyIndexSpec = AnyIndexElement | AnyIndexSequence


def is_int_index(p: Any) -> TypeIs[IntIndex]:
    # should be replaced by isinstance(p, IntIndex), but mypy complains with
    # `Argument 2 to "isinstance" has incompatible type "<typing special form>"; expected "_ClassInfo"  [arg-type]`
    return isinstance(p, (int, core_defs.INTEGRAL_TYPES))


def _is_strict_int_index(value: Any) -> TypeGuard[IntIndex]:
    # `bool` is an `int`, but `I[True]` is a mistake; a plain `int` first, as the common case
    return type(value) is int or (is_int_index(value) and not isinstance(value, bool))


def is_index_slice(obj: object) -> TypeIs[IndexSlice[Any]]:
    """
    Check whether `obj` is an `IndexSlice`.

    That is a slice whose bounds are indices (or `None` for an open bound, but not
    both) and whose step is `None` or 1.
    """
    if not isinstance(obj, slice) or obj.step not in (None, 1):
        return False
    bounds = (obj.start, obj.stop)
    return any(isinstance(b, Index) for b in bounds) and all(
        b is None or isinstance(b, Index) for b in bounds
    )


def is_any_index_element(v: AnyIndexSpec) -> TypeGuard[AnyIndexElement]:
    return is_int_index(v) or isinstance(v, (IndexRange, Index, slice)) or v is Ellipsis


def is_absolute_index_sequence(v: AnyIndexSequence) -> TypeGuard[CanonicalAbsoluteIndexSequence]:
    return isinstance(v, Sequence) and all(isinstance(e, (IndexRange, Index)) for e in v)


def is_relative_index_sequence(v: AnyIndexSequence) -> TypeGuard[RelativeIndexSequence]:
    return isinstance(v, tuple) and all(
        isinstance(e, slice) or is_int_index(e) or e is Ellipsis for e in v
    )


def as_any_index_sequence(index: AnyIndexSpec) -> AnyIndexSequence:
    # `cast` because mypy/typing doesn't special case 1-element tuples, i.e. `tuple[A|B] != tuple[A]|tuple[B]`
    return cast(AnyIndexSequence, (index,) if is_any_index_element(index) else index)


def index_range(v: tuple[type[Dimension], ranges.RangeLike]) -> IndexRange:
    if isinstance(v, IndexRange):
        return v
    return IndexRange(v[0], ranges.unit_range(v[1]))
