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
    # Higher layers, only needed when a `Dimension` operator is called (not seen by `tach`).
    # The comparisons (`I < 1`) are core functionality: they build a `Domain`.
    # TODO(egparedes): `I + 1` is only evaluated in Python, mainly by embedded execution. If
    #   `CartesianConnectivity` moves to `embedded`, register `+` and `-` from there, as done
    #   for the fbuiltins, and remove the dependency on `connectivities`.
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


@enum.unique
class DimensionCategory(StrEnum):
    """
    What a dimension is, beyond its `kind`: a property of each declaration (ADR 0030).

    `IDim` and `Cell` are both `HORIZONTAL`, and only the first is a Cartesian axis, so this
    cannot be derived from `kind`. Below the frontend it replaces `issubclass` checks against
    the dimension class hierarchy; use the predicates `is_cartesian_axis` and
    `is_local_dimension`, which accept a class or a `DimensionRef`.

    Extensible: further categories (slot, label, ...) can be added as members.
    """

    #: Either cell class of a Cartesian axis: a `CartesianAxisIndex` or a `Staggered[...]`.
    CARTESIAN_AXIS = "cartesian_axis"
    # TODO(egparedes): derived from `kind is LOCAL` in this version; a `LocalDimensionIndex` level
    #   in the class hierarchy (later in another PR) will decide it instead.
    #: A local (neighbor) dimension, including `iterator.builtins.ConstList`.
    LOCAL = "local"
    #: Any other direct `DimensionIndex` subclass: mesh locations and index spaces without
    #: geometry.
    OTHER = "other"

    def __str__(self) -> str:
        return self.value


#: The module of the `Staggered` dimension constructor; the module of every staggered tag.
#: NOTE: a literal, not `__name__`: it is part of the tags (and fingerprints), so it must not
#: depend on the submodule that declares `Staggered`.
_STAGGERED_MODULE: Final = "gt4py.next.common"


#: Interned refs, so equal refs are the identical object. This keeps `pickle`-based content
#: hashes (`eve.utils.content_hash`) independent of how a structure was built: pickle memoizes
#: by identity, so two equal-but-distinct refs would serialize differently from a shared one.
_DIMENSION_REF_INTERN: weakref.WeakValueDictionary[tuple[Any, ...], DimensionRef] = (
    weakref.WeakValueDictionary()
)


_DIMENSION_REF_INTERN_LOCK: Final = threading.RLock()


class _InternedDimensionRefMeta(type):
    """
    Makes `DimensionRef(...)` an interning factory.

    Arguments are coerced and checked *before* the lookup, and lookup, creation and registration
    happen under one lock, so an existing ref is never re-initialized and a rejected call never
    touches the table. `dataclasses.replace` and unpickling go through here too.
    """

    def __call__(  # a factory with the dataclass's signature
        cls,
        module: str,
        qualname: str,
        kind: DimensionKind | str,
        category: DimensionCategory | str,
        base: Optional[DimensionRef] = None,
    ) -> DimensionRef:
        if not isinstance(module, str) or not isinstance(qualname, str):
            raise TypeError(f"Invalid dimension module or qualname: {module!r}, {qualname!r}.")
        if base is not None and not isinstance(base, DimensionRef):
            raise TypeError(f"Invalid staggered base: {base!r}.")
        key = (module, qualname, DimensionKind(kind), DimensionCategory(category), base)
        with _DIMENSION_REF_INTERN_LOCK:
            if (ref := _DIMENSION_REF_INTERN.get(key)) is None:
                ref = super().__call__(*key)  # validates in `__post_init__`, then registered
                _DIMENSION_REF_INTERN[key] = ref
        return ref


@dataclasses.dataclass(frozen=True, eq=False)
class DimensionRef(metaclass=_InternedDimensionRefMeta):
    """
    An immutable, interned value referring to a dimension, for everything below the frontend.

    The Python class stays a dimension's identity in user code, in embedded execution and at
    the Python edge; type specifications, the IR and the backends carry this value instead, so
    they are self-contained: kind, category and staggered base are in the value, and nothing
    has to import the module that declared the class to recover them.

    `dimension_ref(cls)` produces it, once per class. Equal refs are the identical object.

    A ref never compares equal to a dimension class. Such a comparison is always a missed
    conversion at the Python edge; with `config.STRICT_DIMENSION_REF_COMPARISON` it raises
    (in both directions, for `==` and `!=`). Hash-based lookups (`cls in {ref}`, a dict keyed by
    refs looked up with a class) never reach `__eq__` when the hashes differ, so they cannot be
    guarded and are simply misses.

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
    category: DimensionCategory
    #: The base dimension of a staggered dimension, `None` otherwise.
    base: Optional[DimensionRef] = None

    def __post_init__(self) -> None:
        if self.category is DimensionCategory.LOCAL and self.kind is not DimensionKind.LOCAL:
            raise ValueError(f"A local dimension must have kind 'local': '{self!r}'.")
        if self.base is not None:
            base = self.base
            if base.base is not None or base.category is not DimensionCategory.CARTESIAN_AXIS:
                raise TypeError(
                    f"'{base}' is not a declared Cartesian axis and cannot be staggered."
                )
            if (
                self.module != _STAGGERED_MODULE
                or self.qualname != f"Staggered[{base.qualname}]"
                or self.kind is not base.kind
                or self.category is not DimensionCategory.CARTESIAN_AXIS
            ):
                raise ValueError(f"'{self!r}' is not the staggered dimension of '{base!r}'.")
        # NOTE: not a dataclass field, so neither pickled (see `__reduce__`) nor fingerprinted.
        object.__setattr__(self, "_hash", hash(self._identity_key()))

    def __reduce__(self) -> tuple[Any, ...]:
        # By value, through the constructor, so an unpickled ref is interned too.
        return (DimensionRef, (self.module, self.qualname, self.kind, self.category, self.base))

    @property
    def tag(self) -> Tag:
        """
        The dimension's IR spelling: `module:qualname`, `<staggered>[<base tag>]` if staggered.

        The colon records where the module path ends, so `resolve` needs no prefix search.
        """
        if self.base is not None:
            return f"{self.module}:Staggered[{self.base.tag}]"
        return f"{self.module}:{self.qualname}"

    # NOTE: the single place deciding what makes two refs the same dimension: all fields. Two
    # declarations with the same qualified name but a different kind or category (a re-run
    # notebook cell) are different dimensions. Return `self.tag` for tag-only identity.
    def _identity_key(self) -> tuple[Any, ...]:
        return (self.module, self.qualname, self.kind, self.category, self.base)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, DimensionRef):
            return self._identity_key() == other._identity_key()
        if isinstance(other, DimensionMeta):
            _check_ref_class_comparison(self, other)
            return False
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
        # Distinct from a class's repr (`pkg:IDim[horizontal]`), so a message mixing the two does
        # not read "IDim vs IDim".
        return f"DimensionRef({self.tag}, {self.kind}, {self.category})"

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: Any) -> Self:
        return self

    @classmethod
    def from_tag(cls, tag: Tag, kind: DimensionKind, category: DimensionCategory) -> DimensionRef:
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
            base = cls.from_tag(base_tag, kind, DimensionCategory.CARTESIAN_AXIS)
            return _staggered_ref(base)
        module, sep, qualname = tag.partition(":")
        if not sep or not module or not qualname or ":" in qualname:
            raise ValueError(f"'{tag}' is not a dimension tag ('module:qualname').")
        return cls(module=module, qualname=qualname, kind=kind, category=category)


def _check_ref_class_comparison(ref: DimensionRef, cls: DimensionMeta) -> None:
    """
    Raise on a comparison of a ref with a class, if `config.STRICT_DIMENSION_REF_COMPARISON` is on.

    They are never equal, so such a comparison is always a bug: one side was not converted with
    `dimension_ref`. Without the flag it is silently `False`.
    """
    # Imported lazily: `config` must stay importable without `common`, and the flag is read at
    # call time so that tests can toggle it.
    # tach-ignore(`config` imports nothing from `gt4py.next.common`; the flag is read at call time)
    from gt4py.next import config

    if config.STRICT_DIMENSION_REF_COMPARISON:
        raise TypeError(
            f"Comparing {ref!r} with the dimension class {cls!r}: one side missed its"
            " conversion at the Python edge (use 'common.dimension_ref(cls)')."
        )


def _staggered_ref(base: DimensionRef) -> DimensionRef:
    return DimensionRef(
        module=_STAGGERED_MODULE,
        qualname=f"Staggered[{base.qualname}]",
        kind=base.kind,
        category=DimensionCategory.CARTESIAN_AXIS,
        base=base,
    )


#: The class attribute holding a dimension class's ref, computed once on first access.
_REF_ATTR: Final = "_gt_dimension_ref_"


def dimension_ref(dim: Dimension | DimensionRef) -> DimensionRef:
    """
    Return the value referring to `dim` (a dimension class or already a ref).

    The conversion point from the Python edge to everything below the frontend. Memoized on
    the class itself, so it is computed once per class (and a redefined class gets its own,
    equal one if nothing but the class object changed).
    """
    if isinstance(dim, DimensionRef):
        return dim
    if not isinstance(dim, DimensionMeta):
        raise TypeError(f"Expected a dimension, got '{dim!r}'.")
    if (ref := dim.__dict__.get(_REF_ATTR)) is None:
        if "base" in dim.__dict__:  # a staggered dimension, see `is_staggered`
            ref = _staggered_ref(dimension_ref(dim.base))  # type: ignore[attr-defined] # staggered
        else:
            if issubclass(dim, AnyCartesianAxisIndex):
                category = DimensionCategory.CARTESIAN_AXIS
            elif dim.kind is DimensionKind.LOCAL:
                category = DimensionCategory.LOCAL
            else:
                category = DimensionCategory.OTHER
            ref = DimensionRef(
                module=dim.__module__, qualname=dim.__qualname__, kind=dim.kind, category=category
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

    `dimension_ref` is *the* conversion point from the Python edge, so wrapping a conversion
    (`type_translation.from_type_hint` of a declaration, `from_value` of an argument) in this
    yields exactly the classes it used, for every annotation and value form the conversion
    supports. The Python edge uses it to compare dimensions by class identity, below which only
    (equal-by-value) refs remain.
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
    offset-provider keys). The base of a staggered dimension counts as well: gtfn aliases the
    staggered tag type to the base's. Arises from a notebook cell re-run with a different `kind`,
    mixed with fields or operators of the previous definition.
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
    Metaclass of all dimension classes: the behaviour of a dimension, which is a class.

    Operators applied to a class object (`I + 1`, `I < 5`) dispatch through its metaclass,
    so this is the only place they can live.
    """

    kind: DimensionKind

    # NOTE: mandatory, not redundant. Python sets `__hash__ = None` on any class body that
    # defines `__eq__` without it -- metaclasses included -- and `__eq__` below stays for the
    # `I == 5` overload. Without this every dimension class is unhashable, which breaks
    # `domain({I: 2})`, dimension-keyed dicts, and eve's validator memoisation on annotation
    # objects (so `ts.DimensionType` would fail at import).
    __hash__ = type.__hash__

    @property
    def tag(cls) -> Tag:
        """
        The dimension's identity: its qualified Python name, and its spelling in the IR.

        A property rather than a settable attribute, so it cannot drift from the type it
        names. Use `__qualname__` for display; see `__str__`. Always the tag of its ref.
        """
        return dimension_ref(cast(Dimension, cls)).tag

    @property
    def value(cls) -> NoReturn:
        """
        Reject `SomeDim.value`: a dimension's name is `tag`, `value` is an index position.

        Without this the read silently returns the `value` slot descriptor of the *instance*
        attribute, a nonsense value that only surfaces much later (e.g. as a missing
        offset-provider key). Instance access (`SomeDim(0).value`) is unaffected: a metaclass
        attribute is not on an instance's lookup path.
        """
        raise AttributeError(
            f"'{cls.__qualname__}' is a dimension and has no 'value': its name is '.tag',"
            f" and an *index* into it -- '{cls.__qualname__}(0)' -- is what has '.value'."
        )

    def __repr__(cls) -> str:
        return f"{cls.tag}[{cls.kind}]"

    def __str__(cls) -> str:
        # NOTE: the unqualified name, so diagnostics stay readable. `tag` is identity, not a
        # display name; `repr` carries the module and disambiguates when it matters.
        return f"{cls.__qualname__}[{cls.kind}]"

    # The self-type is an unbounded `TypeVar`, as in typeshed's `EnumMeta.__iter__`: a bound
    # (`type[_D]` with `_D: DimensionIndex`) is not a supertype of the metaclass, which mypy
    # rejects at the definition. At a call site `_T` still binds to the dimension class.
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

    # NOTE: the self-type restricts index arithmetic to a Cartesian axis for the type checkers:
    # both bind it correctly at every call site (`C + 1` is an error for a mesh location `C`),
    # and both reject it at the definition site, each with its own diagnostic -- mypy `[misc]`
    # ("self" parameter missing) and pyright `reportGeneralTypeIssues` ("must be a supertype of
    # its class") -- hence the two suppressions. The runtime check covers unannotated code.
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
        # NOTE: dimension-vs-dimension comparison is deliberately *not* handled here. A
        # dimension's identity is its type, so `type.__eq__` (identity) is the correct
        # answer; overriding it with `(tag, kind)` equality is what ADR 0030 rejects.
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

    This is the shape `enum.Enum` uses: the class is the collection, the instances are its
    members. A dimension's identity is its type, and `tag` -- its qualified Python name --
    is how it is spelled in the IR. `value` is an index position along it.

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
            # A `multiprocessing` spawn worker re-imports a script's `__main__` under this name and
            # makes `__main__` an alias of it. The dimension must have the same tag and fingerprint
            # there as in the parent process.
            cls.__module__ = "__main__"
        if kind is not None:
            cls.kind = kind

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
#: NOTE: a PEP 695 `type` statement, not a plain `TypeAlias`, so that `Dimension("I")` fails
#: loudly: a plain alias for `type[X]` is a `types.GenericAlias`, and calling one forwards to
#: `type("I")`, i.e. `str`, with no error. A `TypeAliasType` is not callable.
#:
#: The cost is that `get_origin()` of a PEP 695 alias is `None` rather than the aliased
#: origin, so a site dispatching on an annotation's shape must resolve it first (see
#: `xtyping.resolve_annotation`). `eve.datamodels` stores annotations *unresolved*, so this
#: applies to anything reading `__datamodel_fields__[...].type` too.
type Dimension = type[DimensionIndex]


#: A dimension class (at the Python edge) or its `DimensionRef` (below the frontend).
type DimensionLike = Dimension | DimensionRef


class AnyCartesianAxisIndex(DimensionIndex):
    """
    Either cell class of a Cartesian axis: a declared `CartesianAxisIndex` or its `Staggered[...]`.

    An axis is an oriented integer line with two cell classes, its 0-cells and its 1-cells; a
    declared dimension names one and its staggered partner the other (ADR 0030). Only Cartesian
    shifts need this level -- `D + n`, `D - n` and `as_offset` -- while comparisons (`D == n`,
    `D < n`, which build a `Domain`) stay available on every dimension, mesh locations included.

    Annotate with this level where any cell class of an axis is accepted; declare axes with
    `CartesianAxisIndex`.
    """

    __slots__ = ()


class CartesianAxisIndex(AnyCartesianAxisIndex):
    """
    A declared dimension on a Cartesian axis: integer index arithmetic and one staggered partner.

    Mesh locations (vertices, edges, cells) and index spaces without geometry subclass
    `DimensionIndex` directly. Only a `CartesianAxisIndex` can be staggered, so
    `Staggered[Staggered[K]]`, `Staggered[C]` for a mesh location `C` and staggering a local
    dimension are errors for the type checkers and at runtime.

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

    @property
    def unit_range(self) -> _RangeT_co:
        """Alias of `value`."""
        # TODO(egparedes): deprecate once downstream code (ICON4Py) reads `value`.
        return self.value

    def __str__(self) -> str:
        # the same short form as a point (`I=3`)
        return f"{self.dim.__qualname__}={self.value}"


#: Interned staggered dimensions, keyed by their *base dimension class*.
#:
#: NOTE: this is not the name-keyed dimension registry ADR 0030 rejects. It is memoization of
#: a type constructor -- keyed by identity, populated only by `StaggeredMeta.__getitem__`, and
#: never consulted to turn a user-authored name into a class. `typing`'s own subscription cache
#: plays the same role for generic aliases.
_STAGGERED_CACHE: dict[Dimension, Dimension] = {}


class StaggeredMeta(DimensionMeta):
    """
    Metaclass of `Staggered`, whose subscription builds and interns a *real* class.

    A PEP 695 generic cannot be used here: `Staggered[K]` would be a `typing._GenericAlias`,
    not a class, so it would fail `issubclass` and eve's `type[DimensionIndex]` validation,
    and its `tag` could not name the base dimension. See ADR 0030.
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
                    # NOTE: deliberately not `(cls, base)`. A staggered dimension is a
                    # *different* dimension, so `issubclass(Staggered[K], K)` must be false,
                    # or a staggered field would be accepted wherever a base one is required.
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
            # NOTE: `setdefault`, not an assignment: compilation runs in threads, and two of them
            # building `Staggered[K]` at once must still see one class (identity is the dimension).
            staggered = _STAGGERED_CACHE.setdefault(base, staggered)
        return staggered


if TYPE_CHECKING:
    # Checkers see an ordinary generic dimension, so `Staggered[K]` works in an annotation and
    # inside `Field[Dims[Staggered[K]], ...]`. The runtime form below builds a real, interned
    # class so that `issubclass` and eve's `type[...]` validation work. The bound names the
    # *declared* level, and `Staggered[K]` is only an `AnyCartesianAxisIndex`, so a doubly
    # staggered dimension, a staggered mesh location and a staggered local dimension are all
    # `[type-var]` errors. Verified under `mypy --strict` and pyright.
    class Staggered[D: CartesianAxisIndex](AnyCartesianAxisIndex):
        base: ClassVar[type[CartesianAxisIndex]]

else:

    class Staggered(AnyCartesianAxisIndex, metaclass=StaggeredMeta):
        """
        A dimension sitting at the half-integer positions of a base dimension (ADR 0026).

        `Staggered[K]` is a real, interned dimension class: subscripting the same base twice
        returns the identical object, so it round-trips through the IR by identity.
        """

        # NOTE: pinned, so that the class, its refs and its pickles agree with the tags, which
        # name `_STAGGERED_MODULE` (see there), whichever submodule declares it.
        __module__ = _STAGGERED_MODULE
        __slots__ = ()

        def __init_subclass__(cls, /, **kwargs: Any) -> None:
            # NOTE: gate on the namespace marker the metaclass sets, not on a module-level
            # "currently building" flag -- compilation runs in worker processes and threads.
            if "_staggered_base" not in cls.__dict__:
                raise TypeError(
                    f"'{cls.__qualname__}' cannot subclass a staggered dimension directly;"
                    " write 'Staggered[BaseDim]'."
                )
            super().__init_subclass__(**kwargs)


def _reduce_staggered(cls: StaggeredMeta) -> Any:
    """
    Pickle a staggered dimension through its base, falling back to by-reference.

    `Staggered[K].__qualname__` contains brackets, which `pickle.save_global` cannot look up,
    and `copyreg` is the only hook consulted before `save_global` for a class. Reconstruction
    goes through `StaggeredMeta.__getitem__`, so identity is preserved.

    The bare `Staggered` base is also a `StaggeredMeta` instance but has no `base`, so it must
    fall through to ordinary by-reference pickling.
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

    For a class, checks for the marker the metaclass sets, not `issubclass(dim, Staggered)`: the
    latter is also true of the bare `Staggered` base, which has no base dimension to recover.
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
        if dim.category is not DimensionCategory.CARTESIAN_AXIS:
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
    """Return whether `dim` is either cell class of a Cartesian axis (see `DimensionCategory`)."""
    return dimension_ref(dim).category is DimensionCategory.CARTESIAN_AXIS


def is_local_dimension(dim: Dimension | DimensionRef) -> bool:
    """Return whether `dim` (a class or a ref) is a local (neighbor) dimension."""
    return dimension_ref(dim).category is DimensionCategory.LOCAL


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
    # NOTE: `qualname`, not `tag`. The tag is qualified, so ordering by it would make a
    # field's canonical dimension order depend on *which module* each dimension is declared in --
    # moving a declaration would silently reorder a field's dimensions. The unqualified name keeps
    # the ordering a property of the dimensions themselves; `tag` only breaks ties between
    # same-named dimensions from different modules, so the order stays total.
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
    lexicographically by `Dimension.tag`.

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
#: the only step is 1. A PEP 695 alias, evaluated lazily: `slice` is not subscriptable at
#: runtime, so evaluating `DimensionSlice.__value__` raises (nothing needs to).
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
