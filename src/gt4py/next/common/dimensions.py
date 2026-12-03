# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import contextlib
import contextvars
import copyreg
import dataclasses
import enum
import functools
import re
import threading
import types
import weakref
from collections.abc import Iterable, Iterator, Sequence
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
    Self,
    TypeAlias,
    TypeGuard,
    TypeVar,
    TypeVarTuple,
    Unpack,
    cast,
    overload,
)

from typing_extensions import Protocol, TypeIs

from gt4py._core import definitions as core_defs
from gt4py.eve import utils
from gt4py.eve.type_definitions import StrEnum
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


DimT = TypeVar("DimT", bound="Dimension")  # , covariant=True)


DimT_co = TypeVar("DimT_co", bound="Dimension", covariant=True)


ShapeTs = TypeVarTuple("ShapeTs")


class Dims(tuple[Unpack[ShapeTs]]): ...


DimsT = TypeVar("DimsT", bound=Dims, covariant=True)


_T = TypeVar("_T")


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


#: The module in every staggered tag. A literal, not `__name__`: tags must not depend on the
#: submodule that declares `Staggered`.
_STAGGERED_MODULE: Final = "gt4py.next.common"


#: Interned refs: equal refs are the identical object, because pickle memoizes by identity and
#: `pickle`-based content hashes (`eve.utils.content_hash`) would differ otherwise.
_DIMENSION_REF_INTERN: weakref.WeakValueDictionary[tuple[Any, ...], DimensionRef] = (
    weakref.WeakValueDictionary()
)


_DIMENSION_REF_INTERN_LOCK: Final = threading.RLock()


class _InternedDimensionRefMeta(type):
    """
    Makes `DimensionRef(...)` an interning factory, also for `dataclasses.replace` and unpickling.
    """

    def __call__(  # a factory with the dataclass's signature
        cls,
        module: str,
        qualname: str,
        kind: DimensionKind | str,
        is_cartesian_axis: bool = False,
        base: Optional[DimensionRef] = None,
    ) -> DimensionRef:
        if not isinstance(module, str) or not isinstance(qualname, str):
            raise TypeError(f"Invalid dimension module or qualname: {module!r}, {qualname!r}.")
        if not isinstance(is_cartesian_axis, bool):
            raise TypeError(f"'is_cartesian_axis' must be a 'bool', got {is_cartesian_axis!r}.")
        if base is not None and not isinstance(base, DimensionRef):
            raise TypeError(f"Invalid staggered base: {base!r}.")
        key = (module, qualname, DimensionKind(kind), is_cartesian_axis, base)
        with _DIMENSION_REF_INTERN_LOCK:
            if (ref := _DIMENSION_REF_INTERN.get(key)) is None:
                ref = super().__call__(*key)  # validates in `__post_init__`, then registered
                _DIMENSION_REF_INTERN[key] = ref
        return ref


@dataclasses.dataclass(frozen=True, eq=False)
class DimensionRef(metaclass=_InternedDimensionRefMeta):
    """
    An immutable, interned value referring to a dimension, for everything below the frontend.

    Type specifications, the IR and the backends carry it instead of the class, so they do not
    need to import the module that declared the dimension. `dimension_ref(cls)` creates it.

    A ref never compares equal to a dimension class: such a comparison is a missed conversion
    and raises `TypeError`. Hash-based lookups (`cls in {ref}`) cannot be checked and are simply
    misses.

    Examples:
        >>> class I(CartesianAxisIndex): ...
        >>> ref = dimension_ref(I)
        >>> ref
        DimensionRef(gt4py.next.common.dimensions:I, horizontal, cartesian_axis)
        >>> str(ref)  # the display form, same as the class's
        'I[horizontal]'
        >>> flip_staggered(ref) is dimension_ref(Staggered[I])
        True
    """

    module: str
    qualname: str
    kind: DimensionKind
    #: Whether it is either cell class of a Cartesian axis: a `CartesianAxisIndex` or a
    #: `Staggered[...]`. Not derivable from `kind`: `IDim` and `Cell` are both `HORIZONTAL`.
    is_cartesian_axis: bool = False
    #: The base dimension of a staggered dimension, `None` otherwise.
    base: Optional[DimensionRef] = None

    def __post_init__(self) -> None:
        if self.is_cartesian_axis and self.kind is DimensionKind.LOCAL:
            raise ValueError(f"A Cartesian axis cannot have kind 'local': '{self!r}'.")
        if self.base is not None:
            base = self.base
            if base.base is not None or not base.is_cartesian_axis:
                raise TypeError(
                    f"'{base}' is not a declared Cartesian axis and cannot be staggered."
                )
            if (
                self.module != _STAGGERED_MODULE
                or self.qualname != f"Staggered[{base.qualname}]"
                or self.kind is not base.kind
                or not self.is_cartesian_axis
            ):
                raise ValueError(f"'{self!r}' is not the staggered dimension of '{base!r}'.")
        # NOTE: not a dataclass field, so neither pickled (see `__reduce__`) nor fingerprinted.
        object.__setattr__(self, "_hash", hash(self._identity_key()))

    def __reduce__(self) -> tuple[Any, ...]:
        # By value, through the constructor, so an unpickled ref is interned too.
        return (
            DimensionRef,
            (self.module, self.qualname, self.kind, self.is_cartesian_axis, self.base),
        )

    @property
    def tag(self) -> Tag:
        """
        The dimension's IR spelling: `module:qualname`, `<staggered>[<base tag>]` if staggered.
        """
        if self.base is not None:
            return f"{self.module}:Staggered[{self.base.tag}]"
        return f"{self.module}:{self.qualname}"

    # All fields: the same qualified name with e.g. another kind is another dimension.
    def _identity_key(self) -> tuple[Any, ...]:
        return (self.module, self.qualname, self.kind, self.is_cartesian_axis, self.base)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, DimensionRef):
            return self._identity_key() == other._identity_key()
        if isinstance(other, DimensionMeta):
            # One side was not converted: a silent `False` would hide the bug.
            raise TypeError(
                f"Comparing {self!r} with the dimension class {other!r}: one side missed its"
                " conversion at the Python edge (use 'common.dimension_ref(cls)')."
            )
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self) -> int:
        return self._hash  # type: ignore[attr-defined] # set in `__post_init__`

    def __str__(self) -> str:
        # the display form, same as `str()` of the class
        return f"{self.qualname}[{self.kind}]"

    def __repr__(self) -> str:
        # distinct from the class's repr (`pkg:IDim[horizontal]`)
        axis = ", cartesian_axis" if self.is_cartesian_axis else ""
        return f"DimensionRef({self.tag}, {self.kind}{axis})"

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: Any) -> Self:
        return self

    @classmethod
    def from_tag(
        cls, tag: Tag, kind: DimensionKind, *, is_cartesian_axis: bool = False
    ) -> DimensionRef:
        """
        Rebuild a ref from its tag plus the two fields a tag does not spell, without importing.

        Only `gt4py.next.common:Staggered[<base tag>]` is a staggered tag; its base has the same
        kind and is a Cartesian axis by construction.
        """
        if (parts := split_parametrized_tag(tag)) is not None:
            owner_tag, base_tag = parts
            if owner_tag != f"{_STAGGERED_MODULE}:Staggered":
                raise ValueError(
                    f"'{tag}' is not a dimension tag: only 'Staggered' is parametrized."
                )
            base = cls.from_tag(base_tag, kind, is_cartesian_axis=True)
            return _staggered_ref(base)
        module, sep, qualname = tag.partition(":")
        if not sep or not module or not qualname or ":" in qualname:
            raise ValueError(f"'{tag}' is not a dimension tag ('module:qualname').")
        return cls(module=module, qualname=qualname, kind=kind, is_cartesian_axis=is_cartesian_axis)


def _staggered_ref(base: DimensionRef) -> DimensionRef:
    return DimensionRef(
        module=_STAGGERED_MODULE,
        qualname=f"Staggered[{base.qualname}]",
        kind=base.kind,
        is_cartesian_axis=True,
        base=base,
    )


#: The class attribute holding a dimension class's ref, computed once on first access.
_REF_ATTR: Final = "_gt_dimension_ref_"


def dimension_ref(dim: Dimension | DimensionRef) -> DimensionRef:
    """
    Return the value referring to `dim` (a dimension class or already a ref).

    Memoized on the class itself. This is the only conversion point from classes to refs.
    """
    if isinstance(dim, DimensionRef):
        return dim
    if not isinstance(dim, DimensionMeta):
        raise TypeError(f"Expected a dimension, got '{dim!r}'.")
    if (ref := dim.__dict__.get(_REF_ATTR)) is None:
        if "base" in dim.__dict__:  # a staggered dimension, see `is_staggered`
            ref = _staggered_ref(dimension_ref(dim.base))  # type: ignore[attr-defined] # staggered
        else:
            ref = DimensionRef(
                module=dim.__module__,
                qualname=dim.__qualname__,
                kind=dim.kind,
                is_cartesian_axis=issubclass(dim, AnyCartesianAxisIndex),
            )
        type.__setattr__(dim, _REF_ATTR, ref)
    if (sink := _DIMENSION_CLASS_CAPTURE.get()) is not None:
        sink.append((ref, dim))
    return ref


#: Set while `capture_dimension_classes` is active: the `(ref, class)` pairs converted so far.
_DIMENSION_CLASS_CAPTURE: contextvars.ContextVar[Optional[list[tuple[DimensionRef, Dimension]]]] = (
    contextvars.ContextVar("_DIMENSION_CLASS_CAPTURE", default=None)
)


def is_capturing_dimension_classes() -> bool:
    """Whether `capture_dimension_classes` is active (conversion caches must then be bypassed)."""
    return _DIMENSION_CLASS_CAPTURE.get() is not None


def replay_dimension_classes(pairs: Iterable[tuple[DimensionRef, Dimension]]) -> None:
    """Record `(ref, class)` pairs captured earlier (e.g. by a cached conversion), if capturing."""
    if (sink := _DIMENSION_CLASS_CAPTURE.get()) is not None:
        sink.extend(pairs)


@contextlib.contextmanager
def capture_dimension_classes() -> Iterator[list[tuple[DimensionRef, Dimension]]]:
    """
    Record the `(ref, class)` pair of every dimension class converted to a ref in the block.

    Wrapping a type translation (of an annotation or an argument) in this yields exactly the
    classes it used, so that a call can compare dimensions by class identity.
    """
    sink: list[tuple[DimensionRef, Dimension]] = []
    token = _DIMENSION_CLASS_CAPTURE.set(sink)
    try:
        yield sink
    finally:
        _DIMENSION_CLASS_CAPTURE.reset(token)


def dimension_refs(dims: Iterable[Dimension | DimensionRef]) -> list[DimensionRef]:
    """`dimension_ref` over a sequence; a converter for type-specification fields."""
    return [dimension_ref(dim) for dim in dims]


def optional_dimension_ref(dim: Optional[Dimension | DimensionRef]) -> Optional[DimensionRef]:
    return None if dim is None else dimension_ref(dim)


def check_consistent_dimension_refs(refs: Iterable[DimensionRef]) -> None:
    """
    Reject two different refs spelled with the same tag.

    They would collide on every identifier derived from the tag (gtfn tag types, DaCe symbols,
    offset-provider keys). The base of a staggered dimension is checked as well.
    """
    seen: dict[Tag, DimensionRef] = {}
    for ref in (r for top in refs for r in (top, top.base) if r is not None):
        if (other := seen.setdefault(ref.tag, ref)) != ref:
            raise ValueError(
                f"Two different dimensions share the tag '{ref.tag}': {other!r} and {ref!r}."
                " Was a dimension redefined (e.g. a notebook cell re-run with another 'kind')?"
            )


class DimensionMeta(type):
    """
    Metaclass of all dimension classes: the operators of a dimension, e.g. `I + 1` or `I < 5`.
    """

    kind: DimensionKind

    # NOTE: mandatory, Python sets `__hash__ = None` in a class body that only defines `__eq__`.
    __hash__ = type.__hash__

    @property
    def tag(cls) -> Tag:
        """
        The dimension's identity: its qualified Python name, and its spelling in the IR.

        Use `__qualname__` for display, see `__str__`.
        """
        return dimension_ref(cast(Dimension, cls)).tag

    @property
    def value(cls) -> NoReturn:
        """
        Reject `SomeDim.value`: a dimension's name is `tag`, `value` is an index position.

        Without this the read would silently return the slot descriptor of the instance attribute.
        """
        raise AttributeError(
            f"'{cls.__qualname__}' is a dimension and has no 'value': its name is '.tag',"
            f" and an *index* into it -- '{cls.__qualname__}(0)' -- is what has '.value'."
        )

    def __repr__(cls) -> str:
        return f"{cls.tag}[{cls.kind}]"

    def __str__(cls) -> str:
        # the unqualified name, for readable diagnostics; `repr` has the full tag
        return f"{cls.__qualname__}[{cls.kind}]"

    # The self-type is an unbounded `TypeVar` (as in typeshed's `EnumMeta.__iter__`), because mypy
    # rejects a bound one: it is not a supertype of the metaclass.
    @overload
    def at(cls: type[_T], value: IntIndex, /) -> _T: ...
    @overload
    def at(
        cls, start: Optional[IntIndex], stop: Optional[IntIndex], /
    ) -> DimensionRange[ranges.UnitRange]: ...
    @overload
    def at(cls, range_: ranges.UnitRange | range, /) -> DimensionRange[ranges.UnitRange]: ...
    def at(cls, *args: Any) -> Any:
        """
        Select a point or a range on this dimension, in absolute coordinates.

        One integer is always a point; two bounds or a range are a range. Bounds are
        absolute coordinates (a negative number is not counted from the end), and a `None`
        bound is open: indexing a field with it extends to the field's own bound.

        Args:
            *args: Either one integer (a point), two bounds `start, stop` (each an integer
                or `None`), or one `UnitRange` or `range` with step 1.

        Returns:
            The point `cls(value)`, or a `DimensionRange` on `cls`.

        Raises:
            TypeError: If the arguments are none of the forms above.
            ValueError: If a `range` has a step other than 1.

        Examples:
            >>> class I(CartesianAxisIndex): ...
            >>> I.at(3)
            I=3
            >>> I.at(0, 10)
            DimensionRange(dim=gt4py.next.common.dimensions:I[horizontal], value=UnitRange(0, 10))
            >>> I.at(5, None).value
            UnitRange(5, Infinity.POSITIVE)
            >>> I.at(range(2, 4)) == I.at(ranges.UnitRange(2, 4)) == I.at(2, 4)
            True
        """
        dim = cast(Dimension, cls)
        match args:
            case (value,) if is_int_index(value):
                return dim(int(value))
            case (ranges.UnitRange() | range() as rng,):
                return DimensionRange(dim, ranges.unit_range(rng))
            case (start, stop) if all(b is None or is_int_index(b) for b in args):
                return DimensionRange(
                    dim,
                    ranges.UnitRange(
                        ranges.Infinity.NEGATIVE if start is None else start,
                        ranges.Infinity.POSITIVE if stop is None else stop,
                    ),
                )
        raise TypeError(
            f"'{cls.__qualname__}.at()' takes a point ('at(3)'), two bounds ('at(0, 10)',"
            f" 'None' for an open bound) or a range ('at(range(0, 10))'), got {args!r}."
        )

    # NOTE: the self-type restricts index arithmetic to Cartesian axes. mypy and pyright apply it at
    # the call sites, but reject the definition, hence the two suppressions.
    def __add__(  # type: ignore[misc]
        cls: type[AnyCartesianAxisIndex],  # pyright: ignore[reportGeneralTypeIssues]
        offset: int | float,
    ) -> connectivities.Connectivity:
        if not issubclass(cls, AnyCartesianAxisIndex):
            raise TypeError(
                f"'{cls.__qualname__}' is not a Cartesian axis: only a dimension declared as"
                " 'CartesianAxisIndex' (or its 'Staggered[...]' partner) has index arithmetic."
            )
        return connectivities.connectivity_for_cartesian_shift(cls, offset)

    def __sub__(  # type: ignore[misc]
        cls: type[AnyCartesianAxisIndex],  # pyright: ignore[reportGeneralTypeIssues]
        offset: int | float,
    ) -> connectivities.Connectivity:
        return cls + (-offset)

    def __gt__(cls: Dimension, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(value + 1, ranges.Infinity.POSITIVE),)
        )

    def __ge__(cls: Dimension, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(value, ranges.Infinity.POSITIVE),)
        )

    def __lt__(cls: Dimension, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(ranges.Infinity.NEGATIVE, value),)
        )

    def __le__(cls: Dimension, value: core_defs.IntegralScalar) -> domains.Domain:  # type: ignore[misc]
        return domains.Domain(
            dims=(cls,), ranges=(ranges.UnitRange(ranges.Infinity.NEGATIVE, value + 1),)
        )

    @overload  # type: ignore[override]  # incompatible with `type.__eq__`, which returns `bool`.
    def __eq__(cls, value: DimensionMeta) -> bool: ...
    @overload
    def __eq__(cls, value: core_defs.IntegralScalar) -> domains.Domain: ...
    def __eq__(  # type: ignore[misc]
        cls: Dimension, value: DimensionMeta | core_defs.IntegralScalar
    ) -> bool | domains.Domain:
        if isinstance(value, DimensionMeta):
            return NotImplemented  # both sides decline, so Python falls back to identity
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            return domains.Domain(dims=(cls,), ranges=(ranges.UnitRange(value, value + 1),))
        return NotImplemented

    @overload  # type: ignore[override]  # incompatible with `type.__ne__`, which returns `bool`.
    def __ne__(cls, value: DimensionMeta) -> bool: ...
    @overload
    def __ne__(cls, value: core_defs.IntegralScalar) -> domains.Domain: ...
    def __ne__(  # type: ignore[misc]
        cls: Dimension, value: DimensionMeta | core_defs.IntegralScalar
    ) -> bool | domains.Domain:
        if isinstance(value, core_defs.INTEGRAL_TYPES):
            raise NotImplementedError(
                "'Dimension.__ne__' with an integer value produces two disjoint domains, "
                "which is not supported. Use 'concat_where(dim < value, ...) "
                "concat_where(dim > value, ...)' to express the condition, see ADR 22."
            )
        return NotImplemented


class DimensionIndex(metaclass=DimensionMeta):
    """
    A dimension. A concrete dimension is a *subclass*; an index along it an *instance*.

    As in `enum.Enum`, the class is the collection and the instances are its members. `tag`, its
    qualified Python name, is how a dimension is spelled in the IR.

    Examples:
        >>> class I(CartesianAxisIndex): ...
        >>> class K(CartesianAxisIndex, kind=DimensionKind.VERTICAL): ...
        >>> str(I), K.kind
        ('I[horizontal]', <DimensionKind.VERTICAL: 'vertical'>)

        >>> I(0)
        I=0
        >>> I(0).dim is I, I(0).value
        (True, 0)

        Two dimension classes are the same dimension only if they are the same class:

        >>> class I2(CartesianAxisIndex): ...
        >>> I == I2
        False
    """

    kind: ClassVar[DimensionKind] = DimensionKind.HORIZONTAL

    __slots__ = ("value",)

    #: Index position along the dimension. The dimension's *name* is `tag`, on the class.
    value: int

    def __init_subclass__(cls, /, kind: Optional[DimensionKind] = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "tag" in cls.__dict__:
            raise TypeError(
                f"'{cls.__qualname__}' sets 'tag' in its class body, which has no effect:"
                " a dimension's tag is its qualified Python name. Rename the class instead."
            )
        if "at" in cls.__dict__:
            raise TypeError(
                f"'{cls.__qualname__}' defines 'at', which would shadow 'Dimension.at', the"
                " selection of a point or a range on the dimension."
            )
        if "<locals>" in cls.__qualname__:
            raise TypeError(
                f"'{cls.__qualname__}' must be declared at module level: a dimension is"
                " referenced from the IR by its qualified name, which has to be importable."
            )
        if cls.__module__ == "__mp_main__":
            # The name of a script's `__main__` in a `multiprocessing` spawn worker: the tag and
            # fingerprint must be the same as in the parent process.
            cls.__module__ = "__main__"
        if kind is not None:
            cls.kind = kind
        if cls.kind is DimensionKind.LOCAL and issubclass(cls, AnyCartesianAxisIndex):
            raise TypeError(
                f"'{cls.__qualname__}' is a Cartesian axis and cannot have kind 'local'."
            )

    def __init__(self, value: int) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}={self.value}"

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:
        if isinstance(other, DimensionIndex):
            # NOTE: `is`, not `==`: a dimension's identity is its type (ADR 0030).
            return type(self) is type(other) and self.value == other.value
        return NotImplemented

    def __hash__(self) -> int:
        return hash((type(self), self.value))

    @property
    def dim(self) -> Dimension:
        """The dimension this index runs along, i.e. its own class."""
        return type(self)


#: A concrete dimension, i.e. the *class* itself rather than an index into it.
#:
#: NOTE: a `type` statement, not a plain `TypeAlias`, so that `Dimension("I")` raises: calling a
#: plain alias of `type[X]` would return `type("I")`, i.e. `str`. Code that inspects annotations
#: must resolve the alias first, see `xtyping.resolve_annotation`.
type Dimension = type[DimensionIndex]


#: A dimension class (at the Python edge) or its `DimensionRef` (below the frontend).
type DimensionLike = Dimension | DimensionRef


class AnyCartesianAxisIndex(DimensionIndex):
    """
    Either cell class of a Cartesian axis: a declared `CartesianAxisIndex` or its `Staggered[...]`.

    See ADR 0030. Use it in annotations where both are accepted, i.e. for Cartesian shifts;
    declare axes with `CartesianAxisIndex`.
    """

    __slots__ = ()


class CartesianAxisIndex(AnyCartesianAxisIndex):
    """
    A declared dimension on a Cartesian axis: integer index arithmetic and one staggered partner.

    Mesh locations (vertices, edges, cells) and index spaces without geometry subclass
    `DimensionIndex` directly. Only a `CartesianAxisIndex` can be staggered.

    Examples:
        >>> class I(CartesianAxisIndex): ...
        >>> (I + 1).codomain is I, (I + 0.5).codomain is Staggered[I]
        (True, True)

        A mesh location is not an axis:

        >>> class Cell(DimensionIndex): ...
        >>> Cell + 1  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: 'Cell' is not a Cartesian axis: ...
        >>> Staggered[Cell]  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: 'Cell' is not a declared Cartesian axis and cannot be staggered: ...
    """

    __slots__ = ()


_STAGGERED_TAG_RE: Final = re.compile(r"^(?P<owner>[^\[\]]+)\[(?P<base>.+)\]$")


def split_parametrized_tag(tag: Tag) -> tuple[Tag, Tag] | None:
    """
    Split a parametrized dimension tag `<owner tag>[<base tag>]` into its two tags.

    Returns:
        The owner and base tags, or `None` if `tag` is not parametrized.

    Examples:
        >>> split_parametrized_tag("gt4py.next.common:Staggered[my.module:K]")
        ('gt4py.next.common:Staggered', 'my.module:K')
        >>> split_parametrized_tag("my.module:K") is None
        True
    """
    if (match := _STAGGERED_TAG_RE.match(tag)) is None:
        return None
    return match["owner"], match["base"]


_CODEGEN_UNESCAPE: Final = {"u": "_", "d": ".", "c": ":", "l": "[", "r": "]"}


def codegen_name(tag: Tag) -> str:
    """
    Mangle a dimension or offset tag into a valid generated identifier.

    Dots, colons and brackets are escaped, and so is the underscore: every `_` in the result
    starts a two-character escape, which keeps the mapping injective.

    Args:
        tag: A dimension or offset tag, i.e. a qualified Python name.

    Returns:
        A valid identifier, unique for each distinct `tag`.

    Examples:
        >>> codegen_name("mod:V2E.Local")
        'mod_cV2E_dLocal'
        >>> codegen_name("a_b.c")
        'a_ub_dc'
        >>> from_codegen_name(codegen_name("my__mod:X"))
        'my__mod:X'
    """
    # `_` first, so the underscores introduced by the other escapes are not re-escaped
    return (
        tag.replace("_", "_u")
        .replace(".", "_d")
        .replace(":", "_c")
        .replace("[", "_l")
        .replace("]", "_r")
    )


def from_codegen_name(name: str) -> Tag:
    """
    Recover a tag from the identifier `codegen_name` produced for it.

    Args:
        name: An identifier produced by `codegen_name`.

    Returns:
        The original tag.

    Examples:
        >>> from_codegen_name("mod_cV2E_dLocal")
        'mod:V2E.Local'
    """
    return re.sub(r"_([udclr])", lambda m: _CODEGEN_UNESCAPE[m.group(1)], name)


#: The range of a `DimensionRange`: any `UnitRange` (a `Domain` narrows it to an `_Rng`).
_RangeT_co = TypeVar("_RangeT_co", bound="ranges.UnitRange", covariant=True)


_SelectionValueT_co = TypeVar("_SelectionValueT_co", covariant=True)


class DimensionSelection(Protocol[_SelectionValueT_co]):
    """
    A point or a range on one dimension, in absolute coordinates.

    `dim` is the dimension and `value` the selection on it: an `int` for a point (a
    `DimensionIndex` instance, e.g. `IDim(3)`) or a `UnitRange` for a range (a
    `DimensionRange`, e.g. `IDim.at(0, 10)`).

    This unifies *access*, not semantics: indexing a field with a point removes the
    dimension, while indexing it with a range keeps it.
    """

    @property
    def dim(self) -> Dimension: ...

    @property
    def value(self) -> _SelectionValueT_co: ...


class DimensionRange(NamedTuple, Generic[_RangeT_co]):
    """
    A range on one dimension, in absolute coordinates.

    The range counterpart of a `DimensionIndex` instance, which is a point on its dimension:
    both are a `DimensionSelection`. `Dimension.at(start, stop)` builds one.
    """

    dim: Dimension
    value: _RangeT_co

    def __str__(self) -> str:
        # the same short form as a point (`I=3`)
        return f"{self.dim.__qualname__}={self.value}"


#: Interned staggered dimensions, by base dimension class (not by name, see ADR 0030).
_STAGGERED_CACHE: dict[Dimension, Dimension] = {}


class StaggeredMeta(DimensionMeta):
    """
    Metaclass of `Staggered`, whose subscription builds and interns a *real* class.

    With a PEP 695 generic, `Staggered[K]` would not be a class. See ADR 0030.
    """

    #: Set by `__getitem__` on each parametrization. Its presence is what distinguishes a
    #: staggered dimension from the bare `Staggered` base, which is also a `StaggeredMeta`.
    base: Dimension

    def __getitem__(cls, base: Dimension) -> Dimension:
        if "base" in cls.__dict__:
            raise TypeError(
                f"'{cls.__qualname__}' is already staggered; a dimension cannot be staggered twice."
            )
        if not isinstance(base, DimensionMeta):
            raise TypeError(f"'Staggered' expects a dimension, got '{base!r}'.")
        if is_staggered(base):
            raise TypeError(
                f"'{base.__qualname__}' is already staggered; a dimension cannot be staggered twice."
            )
        if not issubclass(base, CartesianAxisIndex):
            raise TypeError(
                f"'{base.__qualname__}' is not a declared Cartesian axis and cannot be staggered:"
                " only a dimension declared as 'CartesianAxisIndex' has a staggered partner."
            )
        if (staggered := _STAGGERED_CACHE.get(base)) is None:
            staggered = cast(
                Dimension,
                StaggeredMeta(
                    f"Staggered[{base.__qualname__}]",
                    # not `(cls, base)`: `issubclass(Staggered[K], K)` must be false
                    (cls,),
                    {
                        "_staggered_base": base,
                        "base": base,
                        "kind": base.kind,
                        "__slots__": (),
                        "__module__": cls.__module__,
                        "__qualname__": f"{cls.__qualname__}[{base.__qualname__}]",
                    },
                ),
            )
            # NOTE: `setdefault`, so that two threads building `Staggered[K]` get the same class.
            staggered = _STAGGERED_CACHE.setdefault(base, staggered)
        return staggered


if TYPE_CHECKING:
    # Type checkers see an ordinary generic. Its bound rejects doubly staggered dimensions,
    # mesh locations and local dimensions.
    class Staggered[D: CartesianAxisIndex](AnyCartesianAxisIndex):
        base: ClassVar[type[CartesianAxisIndex]]

else:

    class Staggered(AnyCartesianAxisIndex, metaclass=StaggeredMeta):
        """
        A dimension sitting at the half-integer positions of a base dimension (ADR 0026).

        `Staggered[K]` is a real, interned dimension class: subscripting the same base twice
        returns the identical object, so it round-trips through the IR by identity.
        """

        # NOTE: pinned, so that the class and its pickles agree with the tags.
        __module__ = _STAGGERED_MODULE
        __slots__ = ()

        def __init_subclass__(cls, /, **kwargs: Any) -> None:
            # the marker is set by the metaclass
            if "_staggered_base" not in cls.__dict__:
                raise TypeError(
                    f"'{cls.__qualname__}' cannot subclass a staggered dimension directly;"
                    " write 'Staggered[BaseDim]'."
                )
            super().__init_subclass__(**kwargs)


def _reduce_staggered(cls: StaggeredMeta) -> Any:
    """
    Pickle a staggered dimension through its base, falling back to by-reference.

    `pickle` cannot look up the brackets in `Staggered[K].__qualname__`. The bare `Staggered` has
    no `base` and is pickled by reference.
    """
    if "base" not in cls.__dict__:
        return cls.__qualname__
    return (_make_staggered, (cls.base,))


def _make_staggered(base: Dimension) -> Dimension:
    return Staggered[base]  # type: ignore[valid-type] # runtime subscription, see StaggeredMeta


copyreg.pickle(StaggeredMeta, _reduce_staggered)


_AnyDimT = TypeVar("_AnyDimT", bound="Dimension | DimensionRef")


def is_staggered(dim: Dimension | DimensionRef) -> bool:
    """
    Return whether `dim` (a class or a ref) is a staggered dimension.

    Not `issubclass(dim, Staggered)`, which is also true for the bare `Staggered`.
    """
    if isinstance(dim, DimensionRef):
        return dim.base is not None
    return "base" in dim.__dict__


@overload
def flip_staggered(dim: DimensionRef) -> DimensionRef: ...
@overload
def flip_staggered(dim: Dimension) -> Dimension: ...
def flip_staggered(dim: Dimension | DimensionRef) -> Dimension | DimensionRef:
    """Return the staggered counterpart of `dim` (a class or a ref, answered in kind)."""
    if isinstance(dim, DimensionRef):
        if dim.base is not None:
            return dim.base
        if not dim.is_cartesian_axis:
            raise TypeError(
                f"'{dim.qualname}' is not a declared Cartesian axis and cannot be staggered:"
                " only a dimension declared as 'CartesianAxisIndex' has a staggered partner."
            )
        return _staggered_ref(dim)
    if is_staggered(dim):
        return cast(Dimension, dim.base)  # type: ignore[attr-defined] # guarded by is_staggered
    return Staggered[dim]  # type: ignore[valid-type] # runtime subscription


@overload
def as_non_staggered(dim: DimensionRef) -> DimensionRef: ...
@overload
def as_non_staggered(dim: Dimension) -> Dimension: ...
def as_non_staggered(dim: Dimension | DimensionRef) -> Dimension | DimensionRef:
    """Return the non-staggered base dimension of `dim` (`dim` itself if already non-staggered)."""
    if is_staggered(dim):
        return flip_staggered(dim)
    return dim


def is_cartesian_axis(dim: Dimension | DimensionRef) -> bool:
    """Return whether `dim` (a class or a ref) is either cell class of a Cartesian axis."""
    return dimension_ref(dim).is_cartesian_axis


@overload
def cartesian_shift(dim: DimensionRef, offset: int | float) -> tuple[int, DimensionRef]: ...
@overload
def cartesian_shift(dim: Dimension, offset: int | float) -> tuple[int, Dimension]: ...
def cartesian_shift(
    dim: Dimension | DimensionRef, offset: int | float
) -> tuple[int, Dimension | DimensionRef]:
    """
    Return the integral index offset and the codomain of shifting `dim` by `offset`.

    Works on a class or a ref alike (answered in kind), so the frontend can type a Cartesian shift
    without building an embedded `CartesianConnectivity`. See `connectivity_for_cartesian_shift`.
    """
    integral_offset, staggered_offset = divmod(offset, 1)
    if staggered_offset == 0.5:
        if not is_staggered(dim):
            integral_offset += 1
        return int(integral_offset), flip_staggered(dim)
    else:
        assert staggered_offset == 0
        return int(integral_offset), dim


def _dimension_order_key(dim: Dimension | DimensionRef) -> tuple[int, str, str]:
    # NOTE: `qualname` first, not `tag`: moving a declaration to another module must not reorder a
    # field's dimensions. `tag` only breaks ties between same-named dimensions.
    base = as_non_staggered(dimension_ref(dim))
    return (_DIM_KIND_ORDER[base.kind], base.qualname, base.tag)


def order_dimensions(dims: Iterable[_AnyDimT]) -> list[_AnyDimT]:
    """Find the canonical ordering of the dimensions in `dims` (classes or refs)."""
    if sum(1 for dim in dims if dim.kind == DimensionKind.LOCAL) > 1:
        raise ValueError("There are more than one dimension with DimensionKind 'LOCAL'.")
    return sorted(dims, key=_dimension_order_key)


def check_dims(dims: Sequence[Dimension] | Sequence[DimensionRef]) -> None:
    _check_dims(tuple(dims))


@functools.cache
def _check_dims(dims: tuple[Dimension, ...] | tuple[DimensionRef, ...]) -> None:
    # A dimension and its staggered counterpart (i.e. sharing the same non-staggered base dimension)
    # denote different grid locations and must not appear together in the same field/domain: mixing
    # them is ambiguous (it makes `order_dimensions` non-total and produces duplicate backend tags).
    seen: dict[DimensionRef, Dimension | DimensionRef] = {}
    for dim in dims:
        base = as_non_staggered(dimension_ref(dim))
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


def promote_dims(*dims_list: Sequence[_AnyDimT]) -> list[_AnyDimT]:
    """
    Find an ordering of multiple lists of dimensions.

    The resulting list contains all unique dimensions from the input lists,
    sorted first by dims_kind_order, i.e., `Dimension.kind` (`HORIZONTAL` < `LOCAL` < `VERTICAL`) and then
    lexicographically by their unqualified name.

    Examples:
        >>> from gt4py.next.common import Dimension
        >>> class I(CartesianAxisIndex, kind=DimensionKind.HORIZONTAL): ...
        >>> class J(CartesianAxisIndex, kind=DimensionKind.HORIZONTAL): ...
        >>> class K(CartesianAxisIndex, kind=DimensionKind.VERTICAL): ...
        >>> class E2V(DimensionIndex, kind=DimensionKind.LOCAL): ...
        >>> class E2C(DimensionIndex, kind=DimensionKind.LOCAL): ...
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
def _promote_dims(dims_list: tuple[tuple[_AnyDimT, ...], ...]) -> tuple[_AnyDimT, ...]:
    for dims in dims_list:
        check_dims(dims)  # type: ignore[arg-type] # homogeneous
    unique_dims = {dim for dims in dims_list for dim in dims}

    promoted_dims = order_dimensions(unique_dims)
    check_dims(promoted_dims)  # type: ignore[arg-type] # homogeneous
    return tuple(promoted_dims)


IntIndex: TypeAlias = int | core_defs.IntegralScalar


FiniteDimensionRange: TypeAlias = DimensionRange[ranges.FiniteUnitRange]


RelativeIndexElement: TypeAlias = IntIndex | slice | types.EllipsisType


#: Slice syntax for a range on a dimension, `field[I(5):I(10)]`; a missing bound is open, and
#: the only step is 1. Evaluated lazily, because `slice` is not subscriptable at runtime.
type DimensionSlice[D: DimensionIndex] = (
    slice[D, D, Literal[1] | None]
    | slice[D, None, Literal[1] | None]
    | slice[None, D, Literal[1] | None]
)


AbsoluteIndexElement: TypeAlias = DimensionSelection | DimensionSlice


AnyIndexElement: TypeAlias = RelativeIndexElement | AbsoluteIndexElement


AbsoluteIndexSequence: TypeAlias = Sequence[DimensionRange | DimensionIndex | DimensionSlice]


#: An absolute index after `embedded.common.canonicalize_any_index_sequence`: no slices.
CanonicalAbsoluteIndexSequence: TypeAlias = Sequence[DimensionRange | DimensionIndex]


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


def is_dimension_slice(obj: object) -> TypeIs[DimensionSlice[DimensionIndex]]:
    """
    Check whether `obj` is a `DimensionSlice`.

    That is a slice whose bounds are dimension indices (or `None` for an open bound, but not
    both) and whose step is `None` or 1.
    """
    if not isinstance(obj, slice) or obj.step not in (None, 1):
        return False
    bounds = (obj.start, obj.stop)
    return any(isinstance(b, DimensionIndex) for b in bounds) and all(
        b is None or isinstance(b, DimensionIndex) for b in bounds
    )


def is_any_index_element(v: AnyIndexSpec) -> TypeGuard[AnyIndexElement]:
    return (
        is_int_index(v) or isinstance(v, (DimensionRange, DimensionIndex, slice)) or v is Ellipsis
    )


def is_absolute_index_sequence(v: AnyIndexSequence) -> TypeGuard[CanonicalAbsoluteIndexSequence]:
    return isinstance(v, Sequence) and all(
        isinstance(e, (DimensionRange, DimensionIndex)) for e in v
    )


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
