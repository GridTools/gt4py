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
    TypeAlias,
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


Tag: TypeAlias = str


@enum.unique
class DimensionKind(enum.StrEnum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    LOCAL = "local"


_DIM_KIND_ORDER = {DimensionKind.HORIZONTAL: 0, DimensionKind.LOCAL: 1, DimensionKind.VERTICAL: 2}


class DimensionId(NamedTuple):
    """
    What identifies a dimension, by value: the key of the registry `DimensionMeta._registry`.

    The tag holds the qualified name and, for a staggered dimension, the tag of its base. The
    toolchain carries the dimension classes themselves, not their keys.
    """

    tag: Tag
    kind: DimensionKind
    #: Whether it is either cell class of a Cartesian axis: a `CartesianDimension` or a
    #: `Staggered[...]`. Not derivable from `kind`: `IDim` and `Cell` are both `HORIZONTAL`.
    is_cartesian_axis: bool = False

    def to_dimension(self) -> DimensionClass:
        """
        Return the dimension class with this key, without importing its module.

        That is the class declared for this key, or made here earlier. If there is none, a new
        class is made, and a later declaration of the dimension returns it (see
        `DimensionMeta.__new__`). The tag of a staggered dimension is
        `gt4py.next.common.dimensions:Staggered[<base tag>]`, and it is always a Cartesian axis,
        whatever the flag.

        The values are validated, since a key can come from IR text or from a pickle (see
        `_reduce_dimension`); `kind` may be the value of a `DimensionKind`.

        Examples:
            >>> class I(CartesianDimension): ...
            >>> DimensionId.from_dimension(I).to_dimension() is I
            True
            >>> DimensionId(I.tag, I.kind, is_cartesian_axis=True).to_dimension() is I
            True
            >>> staggered = flip_staggered(I)
            >>> staggered.tag
            'gt4py.next.common.dimensions:Staggered[gt4py.next.common.dimensions:I]'
            >>> DimensionId(staggered.tag, I.kind).to_dimension() is staggered
            True
        """
        tag, kind, is_cartesian_axis = self
        if not isinstance(tag, str):
            raise TypeError(f"A dimension tag must be a 'str', got {tag!r}.")
        if not isinstance(is_cartesian_axis, bool):
            raise TypeError(f"'is_cartesian_axis' must be a 'bool', got {is_cartesian_axis!r}.")
        kind = DimensionKind(kind)
        if (parts := split_parametrized_tag(tag)) is not None:
            owner_tag, base_tag = parts
            if owner_tag != f"{Staggered.__module__}:Staggered":
                raise ValueError(
                    f"'{tag}' is not a dimension tag: only 'Staggered' is parametrized."
                )
            base = DimensionId(base_tag, kind, True).to_dimension()
            # not `flip_staggered`, which would unstagger a staggered base
            return cast(type[CartesianDimension], base).staggered
        module, sep, qualname = tag.partition(":")
        if not sep or not module or ":" in qualname or "" in qualname.split("."):
            raise ValueError(f"'{tag}' is not a dimension tag ('module:qualname').")
        if (
            dim := DimensionMeta._registry.get(DimensionId(tag, kind, is_cartesian_axis))
        ) is not None:
            return dim
        # `__init_subclass__` validates the rest, e.g. a local Cartesian axis
        return types.new_class(
            qualname.rpartition(".")[2],
            (CartesianDimension if is_cartesian_axis else Dimension,),
            {"kind": kind, "_synthesized": True},
            lambda ns: ns.update(__module__=module, __qualname__=qualname),
        )

    @classmethod
    def from_dimension(cls, dim: Any) -> DimensionId:
        """Return the key of the dimension class `dim`, rejecting anything that is not one."""
        if not isinstance(dim, DimensionMeta):
            raise TypeError(f"Expected a dimension, got '{dim!r}'.")
        if (key := dim.__dict__.get(_KEY_ATTR)) is None:
            if is_declaration_base(dim):
                raise TypeError(
                    f"'{dim.__qualname__}' is a base class for declaring dimensions,"
                    " not a dimension."
                )
            if is_staggered(cast(DimensionClass, dim)):
                tag = f"{Staggered.__module__}:Staggered[{dim.base.tag}]"  # type: ignore[attr-defined] # staggered
            else:
                tag = f"{dim.__module__}:{dim.__qualname__}"
            key = cls(tag, dim.kind, issubclass(dim, AnyCartesianDimension))
            type.__setattr__(dim, _KEY_ATTR, key)
        return key


# Name of the class attribute holding a dimension class's `DimensionId`.
_KEY_ATTR: Final = "_gt_dimension_key_"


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
# `__classcell__` is not one: CPython requires the cell to hold the class the statement builds,
# which fails when the declaration returns an existing class instead.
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

    A dimension is identified by its tag, kind and whether it is a Cartesian axis, and has one
    class (ADR 0030): declaring a dimension that already has a class, e.g. in a re-run notebook
    cell, returns that class. Dimension classes therefore compare by identity, like other classes.
    With an integer, the ordering operators and `==` build a `Domain`, and `!=` raises
    `NotImplementedError`.
    """

    kind: DimensionKind

    # Whether this is one of the classes dimensions are declared from. `__new__` sets it on every
    # class, so that a dimension does not inherit it from the class it is declared from.
    _gt_declaration_base_: bool

    # The class of each declared or synthesized dimension, by its key. This is not a cache: it is
    # what makes a dimension one class object, however often it is declared, unpickled or
    # synthesized, so that dimensions are compared by identity. A dimension class lives as long as
    # the process.
    # Note there is no lock. Classes are only added with `dict.setdefault` (see `__new__`),
    # which in CPython inserts the key or returns the existing value in one step, so threads
    # racing for a key all get the same class. Nothing is ever built from a class before it is
    # registered (see `CartesianDimensionMeta.staggered`).
    _registry: Final[dict[DimensionId, DimensionClass]] = {}

    # NOTE: `__getitem__` takes integers, which would make a dimension iterable through the
    # sequence protocol (indices 0, 1, 2, ...): `list(I)` would never end.
    __iter__: ClassVar[None] = None

    def __new__(
        mcs,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        /,
        *,
        _synthesized: bool = False,
        **kwargs: Any,
    ) -> DimensionMeta:
        # NOTE: a `class` statement puts `__qualname__` in the namespace, a plain call of the
        # metaclass (e.g. in a factory function) does not. Classes made that way could share a
        # tag while being meant as different dimensions, and a declaration of an existing
        # dimension returns that dimension. This guards against accidents only: a caller that
        # sets `__qualname__` itself passes, as `DimensionId.to_dimension` does.
        if "__qualname__" not in namespace:
            raise TypeError(
                f"Dimension '{name}' must be declared with a 'class' statement: a dimension's"
                " tag is its qualified name, which has to name one declaration."
            )
        # `False` unless the body sets it. `type.__new__` calls the `__new__` of a more derived
        # metaclass of the bases again with this namespace, so the flag may already be there.
        namespace = {_DECLARATION_BASE_ATTR: False, **namespace}
        # NOTE: a dimension is what its tag, kind and axis flag hold, and a class rebuilt from them
        # (after pickling, or by the toolchain) has nothing else. `tag` has its own error.
        extra = namespace.keys() - _DECLARATION_NAMES - {"tag"}
        if namespace[_DECLARATION_BASE_ATTR] is False:
            extra.discard(_DECLARATION_BASE_ATTR)
        if namespace.get("__module__") != __name__ and extra:
            hint = (
                " ('__classcell__' comes from a use of '__class__' or 'super()')"
                if "__classcell__" in extra
                else ""
            )
            raise TypeError(
                f"Dimension '{name}' declares {', '.join(sorted(map(repr, extra)))}{hint}: the"
                " body of a dimension class must be empty, apart from a docstring and 'kind'."
            )
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)
        if is_declaration_base(cls):
            return cls
        # after `__init_subclass__`, which validated the declaration and normalized its module
        dim = mcs._registry.setdefault(DimensionId.from_dimension(cls), cast(DimensionClass, cls))
        if dim is not cls and not _synthesized:
            # A redeclaration: the new class is dropped and the existing one returned, with the
            # new docstring. `type.__call__` then runs `type.__init__` on it, which does nothing.
            # A synthesized class has no docstring of its own, see `DimensionId.to_dimension`.
            type.__setattr__(dim, "__doc__", cls.__doc__)
        return dim

    def _check_not_in_key(cls, name: str) -> None:
        if name in ("kind", "base"):
            # `base` is the staggered base, which is part of the staggered tag; setting it on any
            # other dimension would make it look staggered, see `is_staggered`
            raise AttributeError(
                f"The {name} of dimension '{cls.__qualname__}' cannot be changed after its"
                " declaration."
            )
        if name in ("__module__", "__qualname__", "__name__"):
            # the registry key, and with it the tag, keeps the names of the declaration
            raise AttributeError(
                f"Dimension '{cls.__qualname__}' cannot be renamed after its declaration."
            )

    def __setattr__(cls, name: str, value: Any) -> None:
        cls._check_not_in_key(name)
        super().__setattr__(name, value)

    def __delattr__(cls, name: str) -> None:
        # deleting e.g. `kind` would uncover the inherited value
        cls._check_not_in_key(name)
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
        # Only for their error messages: index arithmetic and staggering belong to the dimensions
        # on a Cartesian axis (see `CartesianDimensionMeta`). They are hidden from the type
        # checkers, which then reject them on any other dimension.
        def __add__(cls, offset: Any) -> NoReturn:
            raise _no_index_arithmetic_error(cls)

        __sub__ = __add__

        @property
        def staggered(cls) -> NoReturn:
            raise _not_staggerable_error(cls)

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
    def __gt__(cls: DimensionClass, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(value + 1, ranges.Infinity.POSITIVE),)
        )

    def __ge__(cls: DimensionClass, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(value, ranges.Infinity.POSITIVE),)
        )

    def __lt__(cls: DimensionClass, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(ranges.Infinity.NEGATIVE, value),)
        )

    def __le__(cls: DimensionClass, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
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
        cls: DimensionClass, value: DimensionMeta | core_defs.IntegralScalar
    ) -> bool | domains.Domain:
        if isinstance(value, DimensionMeta):
            # a dimension has one class, see `__new__`
            return cls is value
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            return domains.Domain(dims=(cls,), ranges=(ranges.UnitRange(value, value + 1),))
        return NotImplemented

    @overload  # type: ignore[override]  # incompatible with `type.__ne__`, which returns `bool`.
    def __ne__(cls, value: DimensionMeta) -> bool: ...
    @overload
    def __ne__(cls, value: core_defs.IntegralScalar) -> domains.Domain: ...
    def __ne__(  # type: ignore[misc]
        cls: DimensionClass, value: DimensionMeta | core_defs.IntegralScalar
    ) -> bool | domains.Domain:
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            raise NotImplementedError(
                "'Dimension.__ne__' with an integer value produces two disjoint domains, "
                "which is not supported. Use 'concat_where(dim < value, ...) "
                "concat_where(dim > value, ...)' to express the condition, see ADR 22."
            )
        if isinstance(value, DimensionMeta):
            return cls is not value
        return NotImplemented

    # restated, since defining `__eq__` sets it to `None`
    __hash__ = type.__hash__


def _no_index_arithmetic_error(dim: DimensionMeta) -> TypeError:
    return TypeError(
        f"'{dim.__qualname__}' is not a Cartesian axis: only a dimension declared as"
        " 'CartesianDimension' (or its 'Staggered[...]' partner) has index arithmetic."
    )


def _not_staggerable_error(dim: DimensionMeta) -> TypeError:
    return TypeError(
        f"'{dim.__qualname__}' is not a declared Cartesian axis and cannot be staggered:"
        " only a dimension declared as 'CartesianDimension' has a staggered partner."
    )


class CartesianDimensionMeta(DimensionMeta):
    """
    Metaclass of the dimensions on a Cartesian axis: index arithmetic and staggering.

    Adds `I + 1`, `I - 0.5`, `I.staggered` and `Staggered[I]` to what every dimension has.
    """

    # NOTE: the self-types below are not supertypes of the metaclass. mypy applies them at the
    # call sites, but rejects the definitions, hence the suppressions.
    @property
    def staggered[D: CartesianDimension](cls: type[D]) -> type[Staggered[D]]:  # type: ignore[misc]
        """
        The staggered partner of this declared Cartesian axis, the same class as `Staggered[cls]`.

        Examples:
            >>> class I(CartesianDimension): ...
            >>> I.staggered is Staggered[I], I.staggered.base is I
            (True, True)
            >>> I.staggered.staggered  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            TypeError: 'Staggered[I]' is already staggered; ...
        """
        if is_staggered(cls):
            raise TypeError(
                f"'{cls.__qualname__}' is already staggered; a dimension cannot be staggered twice."
            )
        if is_declaration_base(cls):
            raise _not_staggerable_error(cls)
        staggered = cls.__dict__.get(_STAGGERED_ATTR)
        if staggered is None:
            # NOTE: made on first use and not when the axis is declared: a class under
            # declaration is not registered yet and may be dropped for an existing one (see
            # `DimensionMeta.__new__`), and its partner would then have a `base` that is not the
            # dimension. Threads racing here get the same class from the registry.
            staggered = _new_staggered(cls)
            type.__setattr__(cls, _STAGGERED_ATTR, staggered)
        return staggered

    @overload
    def __getitem__[D: CartesianDimension](  # type: ignore[misc]
        cls: type[Staggered[Any]], key: type[D], /
    ) -> type[Staggered[D]]: ...
    @overload
    def __getitem__[D: Dimension](  # type: ignore[misc]
        cls: type[D], key: IntIndex | slice[IntIndex | None, IntIndex | None, None], /
    ) -> IndexRange[D]: ...
    def __getitem__(cls, key: Any, /) -> Any:
        """Return `K.staggered` for `Staggered[K]`; on a dimension, a range as on any other."""
        if cls is Staggered:
            if not isinstance(key, DimensionMeta):
                raise TypeError(f"'Staggered' expects a dimension, got '{key!r}'.")
            # the base metaclass raises for a dimension that is not on a Cartesian axis
            return cast(type[CartesianDimension], key).staggered
        return DimensionMeta.__getitem__(cls, key)

    def __add__(  # type: ignore[misc]
        cls: type[AnyCartesianDimension], offset: int | float
    ) -> connectivities.Connectivity:
        if is_declaration_base(cls):
            raise _no_index_arithmetic_error(cls)
        return connectivities.connectivity_for_cartesian_shift(cls, offset)

    def __sub__(  # type: ignore[misc]
        cls: type[AnyCartesianDimension], offset: int | float
    ) -> connectivities.Connectivity:
        return cls + (-offset)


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
    `DimensionClass`.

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

        A dimension is identified by its tag (the qualified name, which holds the base of a
        staggered dimension), its kind and whether it is a Cartesian axis. Declaring it again,
        e.g. in a re-run notebook cell, returns the class declared first, so dimensions compare by
        identity:

        >>> class I2(CartesianDimension): ...
        >>> I == I, I == I2
        (True, False)
        >>> old_I = I
        >>> class I(CartesianDimension): ...
        >>> old_I is I
        True
    """

    _gt_declaration_base_: ClassVar[bool] = True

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
        # Neither compile workers nor pickling need importable classes (see `_reduce_dimension`),
        # only unique tags rely on it.
        if "<locals>" in cls.__qualname__:
            raise TypeError(
                f"'{cls.__qualname__}' must be declared at module level: a dimension's tag is"
                " its qualified name, which must name one declaration."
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
        if not (is_declaration_base(cls) or "base" in cls.__dict__) and not (
            len(cls.__bases__) == 1
            and (cls.__bases__[0] is Dimension or cls.__bases__[0] is CartesianDimension)
        ):
            # A dimension is what its tag, kind and axis flag hold: other bases would add to it.
            raise TypeError(
                f"'{cls.__qualname__}' must subclass exactly one of 'Dimension' and"
                " 'CartesianDimension': a dimension cannot derive from another dimension or"
                " from other classes."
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


#: A dimension as a value, i.e. the class itself: the annotation for a dimension of any kind.
DimensionClass: TypeAlias = type[Dimension]


class AnyCartesianDimension(Dimension, metaclass=CartesianDimensionMeta):
    """
    Either cell class of a Cartesian axis: a declared `CartesianDimension` or its `Staggered[...]`.

    See ADR 0030. Use it in annotations where both are accepted, i.e. for Cartesian shifts;
    declare axes with `CartesianDimension`.
    """

    _gt_declaration_base_: ClassVar[bool] = True


class CartesianDimension(AnyCartesianDimension):
    """
    A declared dimension on a Cartesian axis: integer index arithmetic and one staggered partner.

    Mesh locations (vertices, edges, cells) and index spaces without geometry subclass
    `Dimension` directly. Only a `CartesianDimension` can be staggered.

    Examples:
        >>> class I(CartesianDimension): ...
        >>> (I + 1).codomain is I, (I + 0.5).codomain is Staggered[I]
        (True, True)

        A mesh location is not an axis:

        >>> class Cell(Dimension): ...
        >>> Cell + 1  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: 'Cell' is not a Cartesian axis: ...
        >>> Staggered[Cell]  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: 'Cell' is not a declared Cartesian axis and cannot be staggered: ...
    """

    _gt_declaration_base_: ClassVar[bool] = True


_STAGGERED_TAG_RE: Final = re.compile(r"^(?P<owner>[^\[\]]+)\[(?P<base>.+)\]$")


def split_parametrized_tag(tag: Tag) -> tuple[Tag, Tag] | None:
    """
    Split a parametrized dimension tag `<owner tag>[<base tag>]` into its two tags.

    Returns:
        The owner and base tags, or `None` if `tag` is not parametrized.

    Examples:
        >>> split_parametrized_tag("gt4py.next.common.dimensions:Staggered[my.module:K]")
        ('gt4py.next.common.dimensions:Staggered', 'my.module:K')
        >>> split_parametrized_tag("my.module:K") is None
        True
    """
    if (match := _STAGGERED_TAG_RE.match(tag)) is None:
        return None
    return match["owner"], match["base"]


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


# Name of the class attribute holding a declared axis's staggered partner, once it has been used.
_STAGGERED_ATTR: Final = "_gt_staggered_"


class Staggered[D: CartesianDimension](AnyCartesianDimension):
    """
    A dimension sitting at the half-integer positions of a base dimension (ADR 0026).

    `Staggered[K]`, the same as `K.staggered`, is a real dimension class: it is made on first use
    and the same object afterwards. Its bound rejects doubly staggered dimensions, mesh
    locations and local dimensions, statically and at runtime.
    """

    _gt_declaration_base_: ClassVar[bool] = True

    #: Set on each staggered dimension, see `_new_staggered`. Its presence is what distinguishes a
    #: staggered dimension from the bare `Staggered` base.
    base: ClassVar[type[CartesianDimension]]

    def __init_subclass__(cls, /, **kwargs: Any) -> None:
        # only `_new_staggered` sets `base`
        if "base" not in cls.__dict__:
            raise TypeError(
                f"'{cls.__qualname__}' cannot subclass a staggered dimension directly;"
                " write 'Staggered[BaseDim]'."
            )
        super().__init_subclass__(**kwargs)


def _new_staggered[D: CartesianDimension](base: type[D]) -> type[Staggered[D]]:
    """Create the staggered partner of the declared axis `base`; see `CartesianDimensionMeta.staggered`."""
    return cast(
        "type[Staggered[D]]",  # a string: `Staggered[D]` fails at runtime, `D` is no dimension
        CartesianDimensionMeta(
            f"Staggered[{base.__qualname__}]",
            # not `(Staggered, base)`: `issubclass(Staggered[K], K)` must be false
            (Staggered,),
            {
                "base": base,
                "kind": base.kind,
                "__module__": Staggered.__module__,
                "__qualname__": f"{Staggered.__qualname__}[{base.__qualname__}]",
            },
        ),
    )


def _reduce_dimension(cls: DimensionMeta) -> Any:
    """
    Pickle a dimension class by its tag, kind and axis flag, so that it does not have to be
    importable where it is loaded (e.g. one declared in a notebook) and `Staggered[K]` needs no
    name of its own.

    Loading gives the class with these properties in the loading process, see
    `DimensionId.to_dimension`. The base classes declared in this module are pickled by reference.
    """
    if is_declaration_base(cls):
        return cls.__qualname__
    # The key goes as a plain tuple of plain values, which `to_dimension` takes as well: a
    # `DimensionId` and its enum member would each be reduced again, doubling the pickle.
    key = DimensionId.from_dimension(cls)
    return (DimensionId.to_dimension, ((key.tag, key.kind.value, key.is_cartesian_axis),))


# `copyreg` looks the reduction up by the exact metaclass
copyreg.pickle(DimensionMeta, _reduce_dimension)
copyreg.pickle(CartesianDimensionMeta, _reduce_dimension)


def is_staggered(dim: DimensionClass) -> bool:
    """
    Return whether `dim` is a staggered dimension.

    Not `issubclass(dim, Staggered)`, which is also true for the bare `Staggered`.
    """
    return "base" in dim.__dict__


def flip_staggered(dim: DimensionClass) -> DimensionClass:
    """Return the staggered counterpart of `dim`."""
    if is_staggered(dim):
        return cast(type[Staggered], dim).base
    return cast(type[CartesianDimension], dim).staggered


def as_non_staggered(dim: DimensionClass) -> DimensionClass:
    """Return the non-staggered base dimension of `dim` (`dim` itself if already non-staggered)."""
    if is_staggered(dim):
        return flip_staggered(dim)
    return dim


def is_cartesian_axis(dim: DimensionClass) -> bool:
    """Return whether `dim` is either cell class of a Cartesian axis."""
    return DimensionId.from_dimension(dim).is_cartesian_axis


def cartesian_shift(dim: DimensionClass, offset: int | float) -> tuple[int, DimensionClass]:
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
        >>> class I(CartesianDimension): ...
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
    # reorder a field's dimensions. The tag only breaks ties between same-named dimensions. A
    # staggered dimension is ordered as its base.
    if (parts := split_parametrized_tag(tag)) is not None:
        tag = parts[1]
    return (_DIM_KIND_ORDER[kind], tag.partition(":")[2], tag)


def _dimension_order_key(dim: DimensionClass) -> tuple[int, str, str]:
    return dimension_order_key(dim.tag, dim.kind)


def order_dimensions(dims: Iterable[DimensionClass]) -> list[DimensionClass]:
    """Find the canonical ordering of the dimensions in `dims`."""
    if sum(1 for dim in dims if dim.kind == DimensionKind.LOCAL) > 1:
        raise ValueError("There are more than one dimension with DimensionKind 'LOCAL'.")
    return sorted(dims, key=_dimension_order_key)


def check_dimension(obj: object) -> None:
    """
    Raise `TypeError` if `obj` is not a dimension.

    A dimension is a dimension class, but not one of the base classes dimensions are declared from
    (`Dimension`, `CartesianDimension`, ...): a `DimensionClass` annotation accepts those too.
    """
    DimensionId.from_dimension(obj)


def check_dims(dims: Sequence[DimensionClass]) -> None:
    _check_dims(tuple(dims))


@functools.cache
def _check_dims(dims: tuple[DimensionClass, ...]) -> None:
    # A dimension and its staggered counterpart (i.e. sharing the same non-staggered base dimension)
    # denote different grid locations and must not appear together in the same field/domain: mixing
    # them is ambiguous (it makes `order_dimensions` non-total and produces duplicate backend tags).
    seen: dict[DimensionClass, DimensionClass] = {}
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


def promote_dims(*dims_list: Sequence[DimensionClass]) -> list[DimensionClass]:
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
    dims_list: tuple[tuple[DimensionClass, ...], ...],
) -> tuple[DimensionClass, ...]:
    for dims in dims_list:
        check_dims(dims)
    unique_dims = {dim for dims in dims_list for dim in dims}

    promoted_dims = order_dimensions(unique_dims)
    check_dims(promoted_dims)
    return tuple(promoted_dims)


IntIndex: TypeAlias = int | core_defs.IntegralScalar


RelativeIndexElement: TypeAlias = IntIndex | slice | types.EllipsisType


#: Slice syntax for a range on a dimension, `field[I(5):I(10)]`; a missing bound is open, and
#: the only step is 1. Evaluated lazily, because `slice` is not subscriptable at runtime.
type IndexSlice[D: Dimension] = (
    slice[Index[D], Index[D], Literal[1] | None]
    | slice[Index[D], None, Literal[1] | None]
    | slice[None, Index[D], Literal[1] | None]
)


AbsoluteIndexElement: TypeAlias = IndexSelection | IndexSlice


AnyIndexElement: TypeAlias = RelativeIndexElement | AbsoluteIndexElement


AbsoluteIndexSequence: TypeAlias = Sequence[IndexSelection | IndexSlice]


#: An absolute index after `embedded.common.canonicalize_any_index_sequence`: no slices.
CanonicalAbsoluteIndexSequence: TypeAlias = Sequence[IndexSelection]


RelativeIndexSequence: TypeAlias = tuple[
    slice | IntIndex | types.EllipsisType, ...
]  # is a tuple but called Sequence for symmetry


AnyIndexSequence: TypeAlias = RelativeIndexSequence | AbsoluteIndexSequence


AnyIndexSpec: TypeAlias = AnyIndexElement | AnyIndexSequence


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


def index_range(v: tuple[DimensionClass, ranges.RangeLike]) -> IndexRange:
    if isinstance(v, IndexRange):
        return v
    return IndexRange(v[0], ranges.unit_range(v[1]))
