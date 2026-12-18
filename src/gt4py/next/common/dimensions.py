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
import re
import sys
import types
from collections.abc import Iterable, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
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
class CartesianAxis(enum.IntEnum):
    """How a dimension lies on a Cartesian axis: alone, or as a member of a staggered pair."""

    #: The point member of a staggered pair (see ADR 0026).
    POINT = 0
    #: The edge member of a staggered pair, at the half-integer positions of the point member.
    EDGE = 1
    #: A Cartesian axis outside a staggered pair.
    AXIS = 2


_DIM_KIND_ORDER = {DimensionKind.HORIZONTAL: 0, DimensionKind.LOCAL: 1, DimensionKind.VERTICAL: 2}


# A Python identifier, Unicode included: a letter or `_`, then word characters. The IR parser uses
# the same rule, so a declared tag always parses back.
_IDENTIFIER = r"[^\W\d]\w*"
# Marks a name that is not bound; `None` can be bound.
_MISSING: Final = object()


def is_valid_tag(tag: Tag) -> bool:
    """Return whether `tag` has the shape `module:qualname` of a dimension."""
    module, sep, qualname = tag.partition(":")
    return bool(
        sep
        and module
        and all(re.fullmatch(_IDENTIFIER, part) for part in module.split("."))
        and qualname
        and ":" not in qualname
        and all(
            part == "<locals>" or re.fullmatch(_IDENTIFIER, part) for part in qualname.split(".")
        )
    )


def _find_dimension_symbol(tag: Tag) -> Any:
    """
    Return the object that `tag` names in the loaded modules, or `_MISSING`.

    Names are read from the namespaces of modules and classes (`vars`), so no module is imported
    and no user code runs. A `<locals>` part never resolves.
    """
    module, _, qualname = tag.partition(":")
    obj = sys.modules.get(module, _MISSING)
    if obj is not _MISSING:
        for name in qualname.split("."):
            if name == "<locals>":
                return _MISSING
            if not isinstance(obj, (types.ModuleType, type)):
                break
            obj = vars(obj).get(name, _MISSING)
            if obj is _MISSING:
                break

    return obj


# See `DimensionMeta._gt_is_abstract_dimension_`.
_ABSTRACT_DIMENSION_ATTR: Final = "_gt_is_abstract_dimension_"


def is_abstract_dimension(dim: DimensionMeta) -> bool:
    """
    Whether `dim` is an abstract dimension: a class that exists only to be subclassed, not a dimension.

    The abstract dimensions are `Dimension`, `CartesianDimension`, `StaggeredWith`,
    `CartesianAxisPoint` and `CartesianAxisEdge`.
    """
    # NOTE: read from the class, not from `dim.__dict__`: `Domain.__init__` calls this, and
    # `torch.compile` cannot build the `__dict__` of a class it has no source for.
    return dim._gt_is_abstract_dimension_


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


type DimDataTuple = tuple[Tag, DimensionKind, Optional[CartesianAxis], Optional[str]]
"""
The id of a dimension: `(tag, kind, cartesian, staggered)`.

- `cartesian` is `None` for a dimension that is not on a Cartesian axis.
- `staggered` is the unqualified name of the other member of a staggered pair, or `None`.
"""


def get_dimension(
    tag: Tag,
    kind: DimensionKind,
    cartesian: Optional[CartesianAxis] = None,
    staggered: Optional[str] = None,
) -> type[Dimension]:
    """
    Return a dimension class with the given id, without importing its module.

    If the qualified name resolves to a dimension with the same id in an already loaded module,
    return it. Otherwise, synthesize a class with the base class implied by the id.

    Arguments from IR text or a pickle are validated and coerced (`kind` from a string,
    `cartesian` from an `int`).

    Raises:
        TypeError: If `tag` or `staggered` is not a string.
        ValueError: If an argument is invalid, e.g. a malformed tag, or a `staggered` name
            inconsistent with `cartesian`.

    Examples:
        >>> class I(CartesianDimension): ...
        >>> get_dimension(*I.as_tuple()) == I
        True
        >>> get_dimension(I.tag, I.kind, CartesianAxis.AXIS) == I
        True
    """
    if not isinstance(tag, str):
        raise TypeError(f"A dimension tag must be a 'str', got {tag!r}.")
    kind = DimensionKind(kind)
    cartesian = CartesianAxis(cartesian) if cartesian is not None else None
    if (cartesian in (CartesianAxis.POINT, CartesianAxis.EDGE)) != (staggered is not None):
        raise ValueError(
            "A dimension gives 'staggered' exactly when it is the 'POINT' or 'EDGE' of a pair."
        )
    if staggered is not None:
        if not isinstance(staggered, str):
            raise TypeError(f"A staggered name must be a 'str', got {staggered!r}.")
        if not re.fullmatch(_IDENTIFIER, staggered):
            raise ValueError(f"'{staggered}' is not a valid identifier for a staggered dimension.")
    module, _, qualname = tag.partition(":")
    if not is_valid_tag(tag):
        raise ValueError(f"'{tag}' is not a dimension tag ('module:qualname').")
    dim = _find_dimension_symbol(tag)
    if isinstance(dim, DimensionMeta) and not is_abstract_dimension(dim):
        if dim.as_tuple() == (tag, kind, cartesian, staggered):
            return cast("type[Dimension]", dim)
    base: Any
    if cartesian is CartesianAxis.POINT:
        base = types.GenericAlias(CartesianAxisPoint, staggered)
    elif cartesian is CartesianAxis.EDGE:
        base = types.GenericAlias(CartesianAxisEdge, staggered)
    else:
        base = Dimension if cartesian is None else CartesianDimension
    # `__init_subclass__` validates the rest, e.g. a local Cartesian axis
    return types.new_class(
        qualname.rpartition(".")[2],
        (base,),
        {"kind": kind},
        lambda ns: ns.update(__module__=module, __qualname__=qualname),
    )


class DimensionMeta(type):
    """
    Metaclass of all dimension classes.

    Dimension classes with the same id compare and hash equal. `I[0:5]` makes a range. With an
    integer, the ordering operators and `==` build a `Domain`, and `!=` raises
    `NotImplementedError`. An abstract dimension has no `tag`, `cartesian`, `staggered_dim_name`
    or `description`.
    """

    kind: DimensionKind
    #: The dimension's identity: its qualified Python name, and its spelling in the IR. Use
    #: `__qualname__` for display, see `__str__`.
    tag: Tag
    #: How the dimension lies on a Cartesian axis, `None` if it does not.
    cartesian: Optional[CartesianAxis]
    #: The unqualified name of the other member of its staggered pair, `None` outside a pair.
    staggered_dim_name: Optional[str]
    #: A one-line description for diagnostics: qualname, kind, Cartesian axis and pair.
    description: str
    # `None` for an abstract dimension.
    _gt_dimension_data_: Optional[DimDataTuple]
    _gt_dimension_hash_: int

    # Whether this is an abstract dimension. `__new__` sets it on every class, so that a concrete
    # dimension does not inherit it from its base.
    _gt_is_abstract_dimension_: bool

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
        namespace = {_ABSTRACT_DIMENSION_ATTR: False, **namespace}
        if not namespace[_ABSTRACT_DIMENSION_ATTR] and "__module__" not in namespace:
            raise TypeError(f"Dimension '{name}' needs a '__module__': its tag is built from it.")
        # NOTE: the id holds everything a declaration says, so the body has nothing else.
        extra = namespace.keys() - _DECLARATION_NAMES
        if namespace[_ABSTRACT_DIMENSION_ATTR] is False:
            extra.discard(_ABSTRACT_DIMENSION_ATTR)
        if namespace.get("__module__") != __name__ and extra:
            raise TypeError(
                f"Dimension '{name}' declares {', '.join(sorted(map(repr, extra)))}: the"
                " body of a dimension class must be empty, apart from a docstring and 'kind'."
            )
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)
        data: Optional[DimDataTuple]
        if is_abstract_dimension(cls):
            data = None
            hash_ = type.__hash__(cls)
        else:
            cartesian, staggered = _declare_staggered_attrs(cls)
            if cartesian is None and issubclass(cls, CartesianDimension):
                cartesian = CartesianAxis.AXIS
            tag = f"{cls.__module__}:{cls.__qualname__}"
            # `...` names the placeholder dimension that diagnostics display (`_UnknownDim`).
            if cls.__qualname__ != "..." and not is_valid_tag(tag):
                raise TypeError(f"'{tag}' is not a dimension tag ('module:qualname').")
            data = (tag, cls.kind, cartesian, staggered)
            hash_ = hash(data)
            axis = ", Cartesian axis" if cartesian is not None else ""
            pair = (
                f", {cartesian.name.lower()} of the staggered pair with '{staggered}'"
                if cartesian is not None and staggered is not None
                else ""
            )
            type.__setattr__(cls, "tag", tag)
            type.__setattr__(cls, "cartesian", cartesian)
            type.__setattr__(cls, "staggered_dim_name", staggered)
            type.__setattr__(cls, "description", f"'{cls.__qualname__}' ({cls.kind}{axis}{pair})")

        # `typing.Generic` finishes setting its attributes before `type.__new__` returns.
        type.__setattr__(cls, "_gt_dimension_data_", data)
        type.__setattr__(cls, "_gt_dimension_hash_", hash_)
        return cls

    def __setattr__(cls, name: str, value: Any) -> None:
        if "_gt_dimension_data_" in cls.__dict__:
            raise AttributeError(f"Dimension '{cls.__qualname__}' is immutable.")
        super().__setattr__(name, value)

    def __delattr__(cls, name: str) -> None:
        if "_gt_dimension_data_" in cls.__dict__:
            raise AttributeError(f"Dimension '{cls.__qualname__}' is immutable.")
        super().__delattr__(name)

    def __repr__(cls) -> str:
        if is_abstract_dimension(cls):
            return type.__repr__(cls)
        return f"{cls.tag}[{cls.kind}]"

    def __str__(cls) -> str:
        # the qualname, for readable diagnostics; `repr` has the full tag
        if is_abstract_dimension(cls):
            return type.__repr__(cls)
        return f"{cls.__qualname__}[{cls.kind}]"

    def as_tuple(cls) -> DimDataTuple:
        """Return the dimension's id: tag, kind, Cartesian axis and staggered name."""
        if cls._gt_dimension_data_ is None:
            if is_abstract_dimension(cls):
                raise TypeError(
                    f"'{cls.__qualname__}' is a base class for declaring dimensions, not a dimension."
                )
            else:
                raise RuntimeError(f"Internal error: '{cls.__qualname__}' has no dimension data.")

        return cls._gt_dimension_data_

    if not TYPE_CHECKING:
        # Only for their error messages: index arithmetic belongs to the dimensions on a Cartesian
        # axis (see `CartesianDimensionMeta`). Hidden from type checkers, which reject it elsewhere.
        def __add__(cls, offset: Any) -> NoReturn:
            raise TypeError(
                f"'{cls.__qualname__}' is not a Cartesian axis: only a dimension declared as"
                " 'CartesianDimension', 'CartesianAxisPoint' or 'CartesianAxisEdge' has index"
                " arithmetic."
            )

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
            TypeError: If the key is not an integer, or a slice with integer or `None` bounds and
                no step, or if this is an abstract dimension.

        Examples:
            >>> class I(CartesianDimension): ...
            >>> print(I[3], I[0:10])
            I=(3:4) I=(0:10)
            >>> I[5:].value
            UnitRange(5, Infinity.POSITIVE)
            >>> I[0:2] == IndexRange(I, ranges.UnitRange(0, 2))
            True
        """
        if is_abstract_dimension(cls):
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
                and cls._gt_dimension_data_ is not None
                and cls._gt_dimension_data_ == value._gt_dimension_data_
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
            return not (cls == value)
        return NotImplemented

    def __hash__(cls) -> int:
        return cls._gt_dimension_hash_


class CartesianDimensionMeta(DimensionMeta):
    """Metaclass of the dimensions on a Cartesian axis: integer and half-integer index shifts."""

    if TYPE_CHECKING:
        # An integer shift on any Cartesian axis, a half shift only on a member of a staggered pair.
        # Self-types as in `DimensionMeta.__getitem__`.
        @overload
        def __add__(cls, offset: int) -> connectivities.Connectivity: ...
        @overload
        def __add__(  # type: ignore[misc]
            cls: type[StaggeredWith[Any]], offset: float
        ) -> connectivities.Connectivity: ...
        def __add__(cls, offset: int | float) -> connectivities.Connectivity: ...

        @overload
        def __sub__(cls, offset: int) -> connectivities.Connectivity: ...
        @overload
        def __sub__(  # type: ignore[misc]
            cls: type[StaggeredWith[Any]], offset: float
        ) -> connectivities.Connectivity: ...
        def __sub__(cls, offset: int | float) -> connectivities.Connectivity: ...

    def __add__(  # type: ignore[misc, no-redef]
        cls: type[CartesianDimension], offset: int | float
    ) -> connectivities.Connectivity:
        if is_abstract_dimension(cls):
            raise TypeError(
                f"'{cls.__qualname__}' is not a Cartesian axis: only a dimension declared as"
                " 'CartesianDimension', 'CartesianAxisPoint' or 'CartesianAxisEdge' has index"
                " arithmetic."
            )
        return connectivities.connectivity_for_cartesian_shift(cls, offset)

    def __sub__(  # type: ignore[misc, no-redef]
        cls: type[CartesianDimension], offset: int | float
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

        Declaring a dimension again, e.g. in a re-run notebook cell, makes an equal but distinct
        class:

        >>> old_I = I
        >>> class I(CartesianDimension): ...
        >>> old_I == I, old_I is I
        (True, False)
    """

    _gt_is_abstract_dimension_: ClassVar[bool] = True
    _gt_dimension_data_: ClassVar[Optional[DimDataTuple]]
    _gt_dimension_hash_: ClassVar[int]

    kind: ClassVar[DimensionKind] = DimensionKind.HORIZONTAL

    def __new__[D: Dimension](cls: type[D], value: int) -> Index[D]:  # type: ignore[misc]
        # NOTE: this is the signature of `I(3)` for type checkers, and what runs for the abstract
        # dimensions: each concrete dimension gets `_new_index`, see `__init_subclass__`.
        raise TypeError(
            f"'{cls.__qualname__}' is a base class for declaring dimensions, not a dimension."
        )

    def __init_subclass__(cls, /, kind: Optional[DimensionKind] = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not is_abstract_dimension(cls):
            # set here and not checked in `__new__`, since creating an index is a hot path
            type.__setattr__(cls, "__new__", staticmethod(_new_index))
        if cls.__module__ == "__mp_main__":
            # The name of a script's `__main__` in a `multiprocessing` spawn worker: the tag and
            # fingerprint must be the same as in the parent process.
            type.__setattr__(cls, "__module__", "__main__")
        if not is_abstract_dimension(cls) and type(cls) not in (
            DimensionMeta,
            CartesianDimensionMeta,
        ):
            raise TypeError(
                f"'{cls.__qualname__}' must have exactly the metaclass 'DimensionMeta' or"
                " 'CartesianDimensionMeta', not a subclass of them."
            )
        if not is_abstract_dimension(cls) and isinstance(cls, CartesianDimensionMeta) != issubclass(
            cls, CartesianDimension
        ):
            raise TypeError(
                f"'{cls.__qualname__}' has the metaclass of the dimensions on a Cartesian axis but"
                " does not derive from 'CartesianDimension': declare it with 'CartesianDimension'."
            )
        if not is_abstract_dimension(cls) and not (
            len(cls.__bases__) == 1
            and cls.__bases__[0]
            in (Dimension, CartesianDimension, CartesianAxisPoint, CartesianAxisEdge)
        ):
            # The id holds everything a dimension declares, so a base class could only add state
            # the id lacks.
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
        if cls.kind is DimensionKind.LOCAL and issubclass(cls, CartesianDimension):
            raise TypeError(
                f"'{cls.__qualname__}' is a Cartesian axis and cannot have kind 'local'."
            )


class CartesianDimension(Dimension, metaclass=CartesianDimensionMeta):
    """
    A dimension on a Cartesian axis: integer index arithmetic.

    Mesh locations (vertices, edges, cells) and index spaces without geometry subclass
    `Dimension` directly. Half-integer shifts require a staggered pair declared by
    `CartesianAxisPoint` and `CartesianAxisEdge`.

    Examples:
        >>> class I(CartesianDimension): ...
        >>> (I + 1).codomain is I
        True
        >>> (I + 0.5)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: 'I' is not part of a staggered pair and cannot be staggered: ...

        A mesh location is not an axis:

        >>> class Cell(Dimension): ...
        >>> Cell + 1  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: 'Cell' is not a Cartesian axis: ...

    """

    _gt_is_abstract_dimension_: ClassVar[bool] = True


class _StaggeredClassDescriptor:
    """Class-level descriptor returning the other member of a staggered pair."""

    def __get__[X: StaggeredWith[Any]](self, obj: object, owner: type[StaggeredWith[X]]) -> type[X]:
        if is_abstract_dimension(owner):
            raise AttributeError(
                f"'{owner.__qualname__}' is a base class for declaring dimensions, not a dimension."
            )
        tag, kind, cartesian, staggered = owner.as_tuple()
        assert staggered is not None  # only concrete pair members have this descriptor
        module, _, qualname = tag.partition(":")
        scope = qualname.rpartition(".")[0]
        staggered_tag = f"{module}:{scope}.{staggered}" if scope else f"{module}:{staggered}"
        expected: DimDataTuple = (
            staggered_tag,
            kind,
            CartesianAxis.POINT if cartesian is CartesianAxis.EDGE else CartesianAxis.EDGE,
            owner.__name__,
        )
        found = _find_dimension_symbol(staggered_tag)
        if found is not _MISSING:
            if (
                not isinstance(found, DimensionMeta)
                or is_abstract_dimension(found)
                or found.as_tuple() != expected
            ):
                details = (
                    found.description
                    if isinstance(found, DimensionMeta) and not is_abstract_dimension(found)
                    else "not a dimension"
                )
                raise TypeError(
                    f"'{owner.__qualname__}' ({kind}) names '{staggered}' as its"
                    f" staggered dimension, but '{staggered_tag}' is {details}: the members of a"
                    " staggered pair must name each other and have the same kind."
                )
            return cast("type[X]", found)
        cached = getattr(owner, "_gt_staggered_", None)
        if cached is None:
            cached = get_dimension(*expected)
            type.__setattr__(owner, "_gt_staggered_", cached)
        return cast("type[X]", cached)


class StaggeredWith[X: StaggeredWith[Any]](CartesianDimension):
    """
    A member of a staggered pair on a Cartesian axis, whose `.staggered` is the dimension `X`.

    `StaggeredWith[Any]` is either member of any pair. In a generic signature, `X` names the
    other member of the argument's pair.

    Examples:
        >>> def flip[X: StaggeredWith[Any]](dim: type[StaggeredWith[X]]) -> type[X]:
        ...     return dim.staggered
    """

    _gt_is_abstract_dimension_: ClassVar[bool] = True

    #: The other member of the staggered pair.
    staggered = _StaggeredClassDescriptor()


class CartesianAxisPoint[X: CartesianAxisEdge[Any]](StaggeredWith[X]):
    """
    The points (cells, or full levels) of a Cartesian axis staggered with the edge dimension `X`.

    The edge with index `i` sits half a cell below the point with index `i` (see ADR 0026).

    Examples:
        >>> class KHalf(CartesianAxisEdge["K"], kind=DimensionKind.VERTICAL): ...
        >>> class K(CartesianAxisPoint[KHalf], kind=DimensionKind.VERTICAL): ...
        >>> K.staggered == KHalf and KHalf.staggered == K
        True
        >>> (K + 0.5).codomain == KHalf
        True
    """

    _gt_is_abstract_dimension_: ClassVar[bool] = True


class CartesianAxisEdge[X: CartesianAxisPoint[Any]](StaggeredWith[X]):
    """
    The edges (faces, or half levels) of a Cartesian axis staggered with the point dimension `X`.

    The edge with index `i` sits half a cell below the point with index `i` (see ADR 0026).
    """

    _gt_is_abstract_dimension_: ClassVar[bool] = True


def _declare_staggered_attrs(
    cls: DimensionMeta,
) -> tuple[Optional[CartesianAxis], Optional[str]]:
    """Return the pair member and the name of the staggered dimension declared in `cls`'s base."""
    class_base: type[StaggeredWith[Any]]
    if issubclass(cls, CartesianAxisPoint):
        member, class_base = CartesianAxis.POINT, CartesianAxisEdge
    elif issubclass(cls, CartesianAxisEdge):
        member, class_base = CartesianAxis.EDGE, CartesianAxisPoint
    else:
        return None, None
    orig_bases = cast("Any", cls).__dict__.get("__orig_bases__", ())
    args = cast("Any", orig_bases[0].__args__ if orig_bases else ())
    if len(args) != 1 or (isinstance(args[0], str) and not re.fullmatch(_IDENTIFIER, args[0])):
        raise TypeError(
            f"'{cls.__qualname__}' must name its staggered dimension with exactly one identifier,"
            f" got {args!r}."
        )
    arg = args[0]
    if isinstance(arg, str):
        if arg == cls.__name__:
            raise TypeError(f"'{cls.__qualname__}' cannot name itself as its staggered dimension.")
        return member, arg
    if (
        not isinstance(arg, DimensionMeta)
        or is_abstract_dimension(arg)
        or not issubclass(arg, class_base)
    ):
        raise TypeError(
            f"'{cls.__qualname__}' must name a '{class_base.__name__}' dimension as its staggered"
            f" dimension, got {arg!r}."
        )
    if arg.__module__ != cls.__module__:
        raise TypeError(
            f"'{cls.__qualname__}' and its staggered dimension '{arg.__qualname__}' must be declared"
            f" in the same module, got '{cls.__module__}' and '{arg.__module__}'."
        )
    if arg.kind != cls.kind:
        raise TypeError(
            f"'{cls.__qualname__}' and its staggered dimension '{arg.__qualname__}' must have the"
            f" same kind, got '{cls.kind}' and '{arg.kind}'."
        )
    if (
        arg.__qualname__.rpartition(".")[0] != cls.__qualname__.rpartition(".")[0]
        or arg.staggered_dim_name != cls.__name__
    ):
        raise TypeError(
            f"'{arg.__qualname__}' names '{arg.staggered_dim_name}' as its staggered dimension in enclosing"
            f" scope '{arg.__qualname__.rpartition('.')[0]}', not '{cls.__qualname__}'."
        )
    return member, arg.__name__


def _index_eq(self: Index | IndexRange, other: object) -> bool:
    # Equal only to a 2-tuple of an equal dimension and an equal value. Tuple equality would
    # compare a dimension with an integer item by building a (truthy) `Domain`.
    return (
        isinstance(other, tuple)
        and len(other) == 2
        and isinstance(other[0], DimensionMeta)
        and self.dim == other[0]
        and self.value == other[1]
    )


class Index(NamedTuple, Generic[DimT_co]):
    """
    A point on one dimension, in absolute coordinates: `I(3)`.

    A tuple `(dim, value)` that equals only a 2-tuple of an equal dimension and an equal value,
    and hashes like it.

    `I(3)` does not validate or convert `value`, because creating an index is a hot path; `I[3]`
    and `I[3:5]` convert NumPy integers to `int`.
    """

    dim: type[DimT_co]
    value: int

    def __eq__(self, other: object) -> bool:
        return _index_eq(self, other)

    def __ne__(self, other: object) -> bool:
        return not _index_eq(self, other)

    def __repr__(self) -> str:
        return f"{self.dim.__qualname__}={self.value}"


class IndexRange(NamedTuple, Generic[DimT_co]):
    """
    A range on one dimension, in absolute coordinates: `I[0:10]`.

    The range counterpart of an `Index`, with the same equality and hash.
    """

    dim: type[DimT_co]
    value: ranges.UnitRange

    def __eq__(self, other: object) -> bool:
        return _index_eq(self, other)

    def __ne__(self, other: object) -> bool:
        return not _index_eq(self, other)

    def __repr__(self) -> str:
        # the same short form as a point (`I=3`)
        return f"{self.dim.__qualname__}={self.value}"


#: A point or a range on one dimension, in absolute coordinates. Both hold the dimension in
#: `dim` and the selection in `value`, but they index differently: a point removes the
#: dimension from a field, while a range keeps it.
type IndexSelection[D: Dimension] = Index[D] | IndexRange[D]


def _reduce_dimension(cls: DimensionMeta) -> Any:
    """
    Pickle a dimension class by its id, so it need not be importable where it is loaded.

    Loading calls `get_dimension`, which returns the declaration with this id if its module is
    already loaded and otherwise synthesizes an equal class. Abstract dimensions are pickled by
    reference.
    """
    if is_abstract_dimension(cls):
        return cls.__qualname__
    # The arguments of `get_dimension` go as plain values: each enum member would be reduced
    # again, doubling the pickle.
    tag, kind, cartesian, staggered = cls.as_tuple()
    plain_cartesian = cartesian.value if cartesian is not None else None
    return (get_dimension, (tag, kind.value, plain_cartesian, staggered))


# `copyreg` looks the reduction up by the exact metaclass
copyreg.pickle(DimensionMeta, _reduce_dimension)
copyreg.pickle(CartesianDimensionMeta, _reduce_dimension)


def is_staggered(dim: type[Dimension]) -> bool:
    """Return whether `dim` is the edge dimension of a staggered pair."""
    return dim.cartesian is CartesianAxis.EDGE


def flip_staggered(dim: type[Dimension]) -> type[Dimension]:
    """Return the other dimension of the staggered pair of `dim`."""
    if dim.staggered_dim_name is None:
        raise TypeError(
            f"'{dim.__qualname__}' is not part of a staggered pair and cannot be staggered:"
            " only a dimension declared as 'CartesianAxisPoint' or 'CartesianAxisEdge' is."
        )
    return cast("type[StaggeredWith[Any]]", dim).staggered


def as_non_staggered(dim: type[Dimension]) -> type[Dimension]:
    """Return the point dimension of `dim`'s pair (`dim` itself if not an edge dimension)."""
    if is_staggered(dim):
        return flip_staggered(dim)
    return dim


def is_cartesian_axis(dim: type[Dimension]) -> bool:
    """Return whether `dim` is on a Cartesian axis."""
    return dim.cartesian is not None


def cartesian_shift(dim: type[Dimension], offset: int | float) -> tuple[int, type[Dimension]]:
    """
    Return the integral index offset and the codomain of shifting `dim` by `offset`.

    An integer `offset` shifts within `dim` (the codomain stays `dim`). A half-integer `offset`
    (fractional part `0.5`) shifts to the other member of the staggered pair of `dim` (the codomain
    becomes `flip_staggered(dim)`).

    The half-integer case encodes the convention that an edge index sits half a cell *below* the
    point index (see ADR 0026): `IHalf(0)` is the edge below `I(0)`. Because of this asymmetry,
    shifting out of a point dimension needs a `+1` index correction that shifting out of an edge
    dimension does not, e.g. `I + 0.5` maps `I(i)` to `IHalf(i+1)` (position `i+½`) while
    `IHalf + 0.5` maps `IHalf(i)` to `I(i)`.

    Raises:
        ValueError: If `offset` is neither an integer nor a half-integer.
        TypeError: If `offset` is a half-integer and `dim` is not part of a staggered pair.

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
    integral_offset, staggered_offset = offset // 1, offset % 1
    if staggered_offset == 0.5:
        if not is_staggered(dim):
            integral_offset += 1
        return int(integral_offset), flip_staggered(dim)
    else:
        if staggered_offset != 0:
            raise ValueError("A Cartesian offset must be an integer or a half-integer.")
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
    dims = tuple(dims)
    if sum(1 for dim in dims if dim.kind == DimensionKind.LOCAL) > 1:
        raise ValueError("There are more than one dimension with DimensionKind 'LOCAL'.")
    return sorted(dims, key=_dimension_order_key)


def check_dimension(obj: object) -> None:
    """
    Raise `TypeError` if `obj` is not a dimension.

    A dimension is a concrete dimension class, not an abstract one (`Dimension`,
    `CartesianDimension`, ...): a `type[Dimension]` annotation accepts those too.
    """
    if not isinstance(obj, DimensionMeta):
        raise TypeError(f"Expected a dimension, got '{obj!r}'.")
    obj.as_tuple()  # raises for an abstract dimension


def check_dims(dims: Sequence[type[Dimension]]) -> None:
    _check_dims(tuple(dims))


@functools.cache
def _check_dims(dims: tuple[type[Dimension], ...]) -> None:
    # The members of a staggered pair lie on the same axis (gtfn aliases their tags to one type),
    # so they must not appear together in the same field or domain.
    seen: dict[type[Dimension], type[Dimension]] = {}
    for dim in dims:
        base = as_non_staggered(dim)
        if base in seen:
            if dim == seen[base]:
                raise ValueError(
                    f"Dimension '{dim.__qualname__}' appears twice in the same field or domain."
                )
            raise ValueError(
                f"Dimensions '{seen[base]}' and '{dim}' cannot be combined: the members of a"
                " staggered pair must not appear together in the same field or domain."
            )
        seen[base] = dim
    if list(dims) != order_dimensions(dims):
        raise ValueError(
            f"Dimensions '{', '.join(map(str, dims))}' are not ordered correctly, expected '{', '.join(map(str, order_dimensions(dims)))}'."
        )


def promote_dims(*dims_list: Sequence[type[Dimension]]) -> list[type[Dimension]]:
    """
    Find an ordering of multiple lists of dimensions.

    The resulting list contains all unique dimensions from the input lists, sorted by
    `Dimension.kind` (`HORIZONTAL` < `LOCAL` < `VERTICAL`), then by qualified class name
    (`__qualname__`), then by tag.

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
