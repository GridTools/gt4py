# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import copyreg
import dataclasses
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


#: Interned definitions: equal definitions are the identical object. `pickle` memoizes objects by identity, so
#: two equal but distinct definitions would give different `pickle`-based content hashes
#: (`eve.utils.content_hash`) for equal IR.
_DIMENSION_DEFINITION_INTERN: Final[dict[tuple[Any, ...], DimensionDefinition]] = {}


class _InternedDimensionDefinitionMeta(type):
    """
    Makes `DimensionDefinition(...)` an interning factory, also for `dataclasses.replace` and unpickling.
    """

    def __call__(  # a factory with the dataclass's signature
        cls,
        module: str,
        qualname: str,
        kind: DimensionKind | str,
        is_cartesian_axis: bool = False,
        base: Optional[DimensionDefinition] = None,
    ) -> DimensionDefinition:
        if not isinstance(module, str) or not isinstance(qualname, str):
            raise TypeError(f"Invalid dimension module or qualname: {module!r}, {qualname!r}.")
        if not isinstance(is_cartesian_axis, bool):
            raise TypeError(f"'is_cartesian_axis' must be a 'bool', got {is_cartesian_axis!r}.")
        if base is not None and not isinstance(base, DimensionDefinition):
            raise TypeError(f"Invalid staggered base: {base!r}.")
        key = (module, qualname, DimensionKind(kind), is_cartesian_axis, base)
        if (definition := _DIMENSION_DEFINITION_INTERN.get(key)) is None:
            # validates in `__post_init__`; `setdefault`, so that racing threads get the same definition
            definition = _DIMENSION_DEFINITION_INTERN.setdefault(key, super().__call__(*key))
        return definition


@dataclasses.dataclass(frozen=True, eq=False)
class DimensionDefinition(metaclass=_InternedDimensionDefinitionMeta):
    """
    The immutable, interned definition of a dimension, for everything below the frontend.

    Type specifications, the IR and the backends carry it instead of the class, so they do not
    need to import the module that declared the dimension. `dimension_definition(cls)` creates it.

    A definition never compares equal to a dimension class: such a comparison is a missed conversion
    and raises `TypeError`. Hash-based lookups (`cls in {definition}`) cannot be checked and are simply
    misses.

    Examples:
        >>> class I(CartesianAxisIndex): ...
        >>> definition = dimension_definition(I)
        >>> definition
        DimensionDefinition(gt4py.next.common.dimensions:I, horizontal, cartesian_axis)
        >>> str(definition)  # the display form, same as the class's
        'I[horizontal]'
        >>> flip_staggered(definition) is dimension_definition(Staggered[I])
        True
    """

    module: str
    qualname: str
    kind: DimensionKind
    #: Whether it is either cell class of a Cartesian axis: a `CartesianAxisIndex` or a
    #: `Staggered[...]`. Not derivable from `kind`: `IDim` and `Cell` are both `HORIZONTAL`.
    is_cartesian_axis: bool = False
    #: The base dimension of a staggered dimension, `None` otherwise.
    base: Optional[DimensionDefinition] = None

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
                self.module != Staggered.__module__
                or self.qualname != f"Staggered[{base.qualname}]"
                or self.kind is not base.kind
                or not self.is_cartesian_axis
            ):
                raise ValueError(f"'{self!r}' is not the staggered dimension of '{base!r}'.")

    def __reduce__(self) -> tuple[Any, ...]:
        # By value, through the constructor, so an unpickled definition is interned too.
        return (DimensionDefinition, self._identity_key())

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
        if isinstance(other, DimensionDefinition):
            return self._identity_key() == other._identity_key()
        if isinstance(other, DimensionMeta):
            raise TypeError(
                f"Comparing {self!r} with the dimension class {other!r}: missing a conversion"
                " to 'DimensionDefinition'? (use 'common.dimension_definition(cls)')."
            )
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    # Cached, since definitions are hashed often. Not a dataclass field, so it is left out of the
    # pickle (see `__reduce__`) and of the fingerprint.
    @functools.cached_property
    def _hash(self) -> int:
        return hash(self._identity_key())

    def __hash__(self) -> int:
        return self._hash

    def __str__(self) -> str:
        # the display form, same as `str()` of the class
        return f"{self.qualname}[{self.kind}]"

    def __repr__(self) -> str:
        # distinct from the class's repr (`pkg:IDim[horizontal]`)
        axis = ", cartesian_axis" if self.is_cartesian_axis else ""
        return f"DimensionDefinition({self.tag}, {self.kind}{axis})"

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: Any) -> Self:
        return self

    @classmethod
    def from_tag(
        cls, tag: Tag, kind: DimensionKind, *, is_cartesian_axis: bool = False
    ) -> DimensionDefinition:
        """
        Rebuild a definition from its properties.
        """
        if (parts := split_parametrized_tag(tag)) is not None:
            owner_tag, base_tag = parts
            if owner_tag != f"{Staggered.__module__}:Staggered":
                raise ValueError(
                    f"'{tag}' is not a dimension tag: only 'Staggered' is parametrized."
                )
            base = cls.from_tag(base_tag, kind, is_cartesian_axis=True)
            return _staggered_definition(base)
        module, sep, qualname = tag.partition(":")
        if not sep or not module or not qualname or ":" in qualname:
            raise ValueError(f"'{tag}' is not a dimension tag ('module:qualname').")
        return cls(module=module, qualname=qualname, kind=kind, is_cartesian_axis=is_cartesian_axis)


def _staggered_definition(base: DimensionDefinition) -> DimensionDefinition:
    return DimensionDefinition(
        module=Staggered.__module__,
        qualname=f"Staggered[{base.qualname}]",
        kind=base.kind,
        is_cartesian_axis=True,
        base=base,
    )


#: Name of the class attribute holding a dimension class's definition.
_DEFINITION_ATTR: Final = "_gt_dimension_definition_"
#: Name of the class attribute caching a dimension class's hash.
_HASH_ATTR: Final = "_gt_dimension_hash_"


_DECLARATION_BASE_NAMES: Final = frozenset(
    {
        "DimensionIndex",
        "LocalDimensionIndex",
        "AnyCartesianAxisIndex",
        "CartesianAxisIndex",
        "Staggered",
    }
)


def is_declaration_base(dim: DimensionMeta) -> bool:
    """Whether `dim` is one of the classes of this module that dimensions are declared from."""
    return dim.__module__ == __name__ and dim.__qualname__ in _DECLARATION_BASE_NAMES


def dimension_definition(dim: Dimension | DimensionDefinition) -> DimensionDefinition:
    """
    Return the definition of `dim` (a dimension class or already a definition).
    """
    # TODO(egparedes): accept only dimension classes. First split the helpers that both embedded
    # execution (classes) and type inference (definitions) call, such as `promote_dims`,
    # `is_cartesian_axis` and `dimension_definitions`, and convert explicitly where type specifications
    # and IR nodes are built from classes.
    if isinstance(dim, DimensionDefinition):
        return dim
    if not isinstance(dim, DimensionMeta):
        raise TypeError(f"Expected a dimension, got '{dim!r}'.")
    if (definition := dim.__dict__.get(_DEFINITION_ATTR)) is None:
        if is_declaration_base(dim):
            raise TypeError(
                f"'{dim.__qualname__}' is a base class for declaring dimensions, not a dimension."
            )
        if "base" in dim.__dict__:  # a staggered dimension, see `is_staggered`
            definition = _staggered_definition(dimension_definition(dim.base))  # type: ignore[attr-defined] # staggered
        else:
            definition = DimensionDefinition(
                module=dim.__module__,
                qualname=dim.__qualname__,
                kind=dim.kind,
                is_cartesian_axis=issubclass(dim, AnyCartesianAxisIndex),
            )
        type.__setattr__(dim, _DEFINITION_ATTR, definition)
    return definition


def dimension_definitions(
    dims: Iterable[Dimension | DimensionDefinition],
) -> list[DimensionDefinition]:
    """`dimension_definition` over a sequence; a converter for type-specification fields."""
    return [dimension_definition(dim) for dim in dims]


#: The names a dimension declaration may have in its class body, besides those Python sets.
_DECLARATION_NAMES: Final = frozenset(
    {
        "kind",
        "__module__",
        "__qualname__",
        "__doc__",
        "__slots__",
        "__firstlineno__",
        "__static_attributes__",
        "__classcell__",
        "__classdictcell__",
        "__orig_bases__",
        "__type_params__",
    }
)


class DimensionMeta(type):
    """
    Metaclass of all dimension classes: the operators of a dimension, e.g. `I + 1` or `I < 5`.

    Python compares classes by identity. Dimension classes compare by definition instead (ADR 0030):
    `==`, `!=` and `hash` say whether two classes are the same dimension, which also holds for
    a class and its redefinition. `is`, `isinstance`, `issubclass` and `match` keep Python's
    meaning, so compare dimensions with `==`. With an integer, `==` and `!=` build a `Domain`,
    like the ordering operators.
    """

    kind: DimensionKind

    def __new__(
        mcs, name: str, bases: tuple[type, ...], namespace: dict[str, Any], /, **kwargs: Any
    ) -> DimensionMeta:
        # NOTE: a `class` statement puts `__qualname__` in the namespace, a plain call of the
        # metaclass (e.g. in a factory function) does not. Classes made that way could share a
        # tag while being meant as different dimensions, and dimensions with equal definitions
        # are the same one. This guards against accidents only: a caller that sets
        # `__qualname__` itself passes, as `synthesize_dimension` does.
        if "__qualname__" not in namespace:
            raise TypeError(
                f"Dimension '{name}' must be declared with a 'class' statement: a dimension's"
                " tag is its qualified name, which has to name one declaration."
            )
        # NOTE: a dimension is what its definition holds, and a class rebuilt from the definition (after
        # pickling, or by the toolchain) has nothing else. `tag` and `at` have their own errors.
        if namespace.get("__module__") != __name__ and (
            extra := namespace.keys() - _DECLARATION_NAMES - {"tag", "at"}
        ):
            raise TypeError(
                f"Dimension '{name}' declares {', '.join(sorted(map(repr, extra)))}: the body of"
                " a dimension class must be empty, apart from a docstring and 'kind'."
            )
        if namespace.get("__module__") != __name__ and namespace.get("__slots__", ()) != ():
            raise TypeError(f"Dimension '{name}' cannot declare '__slots__' other than '()'.")
        return super().__new__(mcs, name, bases, namespace, **kwargs)

    def __setattr__(cls, name: str, value: Any) -> None:
        if name == "kind":
            raise AttributeError(
                f"The kind of dimension '{cls.__qualname__}' cannot be changed after its declaration."
            )
        super().__setattr__(name, value)

    def __hash__(cls) -> int:
        # NOTE: not the hash of the definition: a class and its definition are not interchangeable, and caches
        # keyed by both must not look one up with the other (see `DimensionDefinition.__eq__`).
        try:
            return cls.__dict__[_HASH_ATTR]
        except KeyError:
            if is_declaration_base(cls):
                # not a dimension: it has no definition and compares by identity
                return type.__hash__(cls)
            hash_ = hash((DimensionMeta, dimension_definition(cast(Dimension, cls))))
            type.__setattr__(cls, _HASH_ATTR, hash_)
            return hash_

    @property
    def tag(cls) -> Tag:
        """
        The dimension's identity: its qualified Python name, and its spelling in the IR.

        Use `__qualname__` for display, see `__str__`.
        """
        return dimension_definition(cast(Dimension, cls)).tag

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
        if is_declaration_base(cls):
            return type.__repr__(cls)
        return f"{cls.tag}[{cls.kind}]"

    def __str__(cls) -> str:
        # the unqualified name, for readable diagnostics; `repr` has the full tag
        if is_declaration_base(cls):
            return type.__repr__(cls)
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
            >>> print(I.at(0, 10))
            I=(0:10)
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

    # NOTE: the self-type restricts index arithmetic to Cartesian axes. mypy applies it at the call
    # sites, but rejects the definition, hence the suppression.
    def __add__(  # type: ignore[misc]
        cls: type[AnyCartesianAxisIndex],
        offset: int | float,
    ) -> connectivities.Connectivity:
        if not issubclass(cls, AnyCartesianAxisIndex) or is_declaration_base(cls):
            raise TypeError(
                f"'{cls.__qualname__}' is not a Cartesian axis: only a dimension declared as"
                " 'CartesianAxisIndex' (or its 'Staggered[...]' partner) has index arithmetic."
            )
        return connectivities.connectivity_for_cartesian_shift(cls, offset)

    def __sub__(  # type: ignore[misc]
        cls: type[AnyCartesianAxisIndex],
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
            # Two classes with equal definitions are the same dimension (ADR 0030), e.g. a dimension and
            # its redefinition by a re-run notebook cell.
            # The (cached) hashes are compared first: most comparisons are of different dimensions
            return cls is value or (
                hash(cls) == hash(value)
                and not is_declaration_base(cls)
                and not is_declaration_base(value)
                and dimension_definition(cls) == dimension_definition(cast(Dimension, value))
            )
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
        if isinstance(value, DimensionMeta):
            return not cls == value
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

        `repr` spells the full tag, `module:qualname`, then the kind. In a doctest the module is
        the one the docstring belongs to:

        >>> I
        gt4py.next.common.dimensions:I[horizontal]

        >>> I(0)
        I=0
        >>> I(0).dim is I, I(0).value
        (True, 0)

        Two dimension classes are the same dimension if their definitions are equal (the qualified
        name, the kind, whether it is a Cartesian axis and the staggered base). Unlike other
        Python classes, which compare by identity, a redefined dimension is equal to the
        class it replaces:

        >>> class I2(CartesianAxisIndex): ...
        >>> I == I, I == I2
        (True, False)
        >>> old_I = I
        >>> class I(CartesianAxisIndex): ...
        >>> old_I == I, old_I is I
        (True, False)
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
        # TODO(egparedes): reconsider this rule. Neither compile workers nor pickling need
        # importable classes (see `_reduce_dimension`): only unique tags rely on it.
        if "<locals>" in cls.__qualname__:
            raise TypeError(
                f"'{cls.__qualname__}' must be declared at module level: a dimension's tag is"
                " its qualified name, which must name one declaration."
            )
        if cls.__module__ == "__mp_main__":
            # The name of a script's `__main__` in a `multiprocessing` spawn worker: the tag and
            # fingerprint must be the same as in the parent process.
            cls.__module__ = "__main__"
        if not (is_declaration_base(cls) or "base" in cls.__dict__) and not (
            len(cls.__bases__) == 1
            and any(
                cls.__bases__[0] is base
                for base in (DimensionIndex, LocalDimensionIndex, CartesianAxisIndex)
            )
        ):
            # A dimension is what its definition holds: other bases would add to it.
            raise TypeError(
                f"'{cls.__qualname__}' must subclass exactly one of 'DimensionIndex',"
                " 'LocalDimensionIndex' and 'CartesianAxisIndex': a dimension cannot derive from"
                " another dimension or from other classes."
            )
        type.__setattr__(cls, "kind", DimensionKind(cls.kind if kind is None else kind))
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
            # NOTE: `==`, not `is`: two classes with equal definitions are the same dimension (ADR 0030)
            return self.dim == other.dim and self.value == other.value
        return NotImplemented

    def __hash__(self) -> int:
        return hash((type(self), self.value))

    @property
    def dim(self) -> Dimension:
        """The dimension this index runs along, i.e. its own class."""
        return type(self)


#: A concrete dimension.
#:
#: NOTE: a `type` statement, not a plain `TypeAlias`, so that `Dimension("I")` raises: calling a
#: plain alias of `type[X]` would return `type("I")`, i.e. `str`. Code that inspects annotations
#: must resolve the alias first, see `xtyping.resolve_annotation`.
type Dimension = type[DimensionIndex]


#: A dimension class (in user code) or its `DimensionDefinition` (in the toolchain).
type DimensionLike = Dimension | DimensionDefinition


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

    def __init_subclass__(cls, /, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # NOTE: built once, when the axis is declared, so that `Staggered[K]` always returns the
        # same class without a global cache.
        type.__setattr__(cls, _STAGGERED_ATTR, _new_staggered(cls))


class LocalDimensionIndex(DimensionIndex):
    """
    A local dimension: the axis that runs over the neighbors of one element.

    A shorthand for a `DimensionIndex` of kind `DimensionKind.LOCAL`. A local dimension is
    recognized by its kind, not by this class: one declared as `DimensionIndex` with
    `kind=DimensionKind.LOCAL`, and the stand-in the toolchain makes from a definition
    (`synthesize_dimension`), are local dimensions too.

    A connectivity declares its local dimension as its nested `Local` class (see
    `NeighborConnectivity`); a local axis that indexes no table, such as the coefficients of a
    fixed-size stencil, is declared on its own.

    Examples:
        >>> class LsqCoeff(LocalDimensionIndex): ...
        >>> LsqCoeff.kind
        <DimensionKind.LOCAL: 'local'>
        >>> str(LsqCoeff)
        'LsqCoeff[local]'
    """

    __slots__ = ()

    kind: ClassVar[DimensionKind] = DimensionKind.LOCAL

    def __init_subclass__(cls, /, kind: Optional[DimensionKind] = None, **kwargs: Any) -> None:
        # NOTE: the kind can also be set in the class body, which the keyword does not see
        for given in (kind, cls.kind):
            if given is not None and DimensionKind(given) is not DimensionKind.LOCAL:
                raise TypeError(
                    f"'{cls.__qualname__}' is a local dimension: its kind is 'local', got '{given}'."
                )
        super().__init_subclass__(**kwargs)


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
    """
    # `_` first, so the underscores introduced by the other escapes are not re-escaped
    return (
        tag.replace("_", "_u")
        .replace(".", "_d")
        .replace(":", "_c")
        .replace("[", "_l")
        .replace("]", "_r")
    )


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


class MultiDimensionIndex[D: DimensionIndex, *Ls](tuple[D, *Ls]):
    """
    A position in the product of a primary dimension and local dimensions.

    For example `MultiDimensionIndex(Vertex(3), V2E.Local(1))`, the entry of the table of `V2E`
    for the second neighbor of vertex 3. It is a tuple of indices, so it indexes a field or a
    neighbor table directly, and it compares and hashes like the plain tuple; tuple operations
    such as slicing return plain tuples. A typed convenience for users: nothing in the toolchain
    requires it.

    It starts with an index into a non-local dimension, followed by at least one index into a
    local dimension, i.e. one of kind `DimensionKind.LOCAL`. Whether a local dimension runs over
    the neighbors of the primary dimension is not checked: a local dimension does not know the
    connectivities that index it (ADR 0031).

    Examples:
        >>> class Vertex(DimensionIndex): ...
        >>> class Neighbor(LocalDimensionIndex): ...
        >>> position = MultiDimensionIndex(Vertex(3), Neighbor(1))
        >>> position
        MultiDimensionIndex(Vertex=3, Neighbor=1)
        >>> position == (Vertex(3), Neighbor(1))
        True
        >>> position.dims == (Vertex, Neighbor)
        True
    """

    __slots__ = ()

    def __new__(cls, index: D, *local_indices: *Ls) -> MultiDimensionIndex[D, *Ls]:
        # NOTE: checked at run time, since a `TypeVarTuple` cannot have a bound
        if not isinstance(index, DimensionIndex) or index.dim.kind is DimensionKind.LOCAL:
            raise TypeError(
                "'MultiDimensionIndex' starts with an index into a non-local dimension, got"
                f" '{index!r}'."
            )
        if not local_indices:
            raise TypeError(
                "'MultiDimensionIndex' is a position in a product: it needs at least one index"
                " into a local dimension."
            )
        for local_index in local_indices:
            if (
                not isinstance(local_index, DimensionIndex)
                or local_index.dim.kind is not DimensionKind.LOCAL
            ):
                raise TypeError(
                    "'MultiDimensionIndex' continues with indices into local dimensions, got"
                    f" '{local_index!r}'."
                )
        return super().__new__(cls, (index, *local_indices))

    def __getnewargs__(self) -> tuple[Any, ...]:
        # NOTE: `tuple`'s own passes the elements as one tuple, which `__new__` does not take
        return tuple(cast(tuple[Any, ...], self))

    @property
    def dims(self) -> tuple[Dimension, ...]:
        """The dimensions of the indices, in order."""
        return tuple(index.dim for index in cast(tuple[DimensionIndex, ...], self))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(map(repr, cast(tuple[Any, ...], self)))})"


#: Name of the class attribute holding a declared axis's staggered partner.
_STAGGERED_ATTR: Final = "_gt_staggered_"


# NOTE: a metaclass rather than a generic `Staggered[D]`, which would make `Staggered[K]` a
# `typing` alias, not a class, and so not a dimension.
class StaggeredMeta(DimensionMeta):
    """Metaclass of `Staggered`: `Staggered[K]` is the staggered partner of the axis `K`."""

    #: Set on each staggered dimension, see `_new_staggered`. Its presence is what distinguishes a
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
        if not issubclass(base, CartesianAxisIndex) or base is CartesianAxisIndex:
            raise TypeError(
                f"'{base.__qualname__}' is not a declared Cartesian axis and cannot be staggered:"
                " only a dimension declared as 'CartesianAxisIndex' has a staggered partner."
            )
        return cast(Dimension, base.__dict__[_STAGGERED_ATTR])


if TYPE_CHECKING:
    # Type checkers see an ordinary generic. Its bound rejects doubly staggered dimensions,
    # mesh locations and local dimensions.
    class Staggered[D: CartesianAxisIndex](AnyCartesianAxisIndex):
        base: ClassVar[type[CartesianAxisIndex]]

else:

    class Staggered(AnyCartesianAxisIndex, metaclass=StaggeredMeta):
        """
        A dimension sitting at the half-integer positions of a base dimension (ADR 0026).

        `Staggered[K]` is a real dimension class: subscripting the same base twice returns the
        same object.
        """

        __slots__ = ()

        def __init_subclass__(cls, /, **kwargs: Any) -> None:
            # only `_new_staggered` sets `base`
            if "base" not in cls.__dict__:
                raise TypeError(
                    f"'{cls.__qualname__}' cannot subclass a staggered dimension directly;"
                    " write 'Staggered[BaseDim]'."
                )
            super().__init_subclass__(**kwargs)


def _new_staggered(base: Dimension) -> Dimension:
    """Create the staggered partner of the declared axis `base`; see `CartesianAxisIndex`."""
    return cast(
        Dimension,
        StaggeredMeta(
            f"Staggered[{base.__qualname__}]",
            # not `(Staggered, base)`: `issubclass(Staggered[K], K)` must be false
            (Staggered,),
            {
                "base": base,
                "kind": base.kind,
                "__slots__": (),
                "__module__": Staggered.__module__,
                "__qualname__": f"{Staggered.__qualname__}[{base.__qualname__}]",
            },
        ),
    )


@functools.cache
def synthesize_dimension(definition: DimensionDefinition) -> Dimension:
    """
    Make a dimension class with the definition `definition`, without importing the class it was made from.

    The class is equal to the one the definition was made from, and the same definition always gives the same
    class.
    """
    if definition.base is not None:
        return flip_staggered(synthesize_dimension(definition.base))
    return types.new_class(
        definition.qualname.rpartition(".")[2],
        (CartesianAxisIndex if definition.is_cartesian_axis else DimensionIndex,),
        {"kind": definition.kind},
        lambda ns: ns.update(__module__=definition.module, __qualname__=definition.qualname),
    )


def _reduce_dimension(cls: DimensionMeta) -> Any:
    """
    Pickle a dimension class as its definition, so that it does not have to be importable where it is
    loaded (e.g. one declared in a notebook) and `Staggered[K]` needs no name of its own.

    The base classes declared in this module are pickled by reference.
    """
    dim = cast(Dimension, cls)
    if is_declaration_base(dim):
        return dim.__qualname__
    return (_dimension_from_definition, (dimension_definition(dim),))


def _dimension_from_definition(definition: DimensionDefinition) -> Dimension:
    """The loaded class with the definition `definition` if there is one, else a synthesized one."""
    if definition.base is not None:
        return flip_staggered(_dimension_from_definition(definition.base))
    # NOTE: looked up, not imported: nothing is imported from a tag (ADR 0030)
    obj: Any = sys.modules.get(definition.module)
    for name in definition.qualname.split("."):
        obj = getattr(obj, name, None)
    if isinstance(obj, DimensionMeta) and dimension_definition(cast(Dimension, obj)) == definition:
        return cast(Dimension, obj)
    return synthesize_dimension(definition)


# `copyreg` looks the reduction up by the exact metaclass
copyreg.pickle(DimensionMeta, _reduce_dimension)
copyreg.pickle(StaggeredMeta, _reduce_dimension)


_AnyDimT = TypeVar("_AnyDimT", bound="Dimension | DimensionDefinition")


def is_staggered(dim: Dimension | DimensionDefinition) -> bool:
    """
    Return whether `dim` (a class or a definition) is a staggered dimension.

    Not `issubclass(dim, Staggered)`, which is also true for the bare `Staggered`.
    """
    if isinstance(dim, DimensionDefinition):
        return dim.base is not None
    return "base" in dim.__dict__


@overload
def flip_staggered(dim: DimensionDefinition) -> DimensionDefinition: ...
@overload
def flip_staggered(dim: Dimension) -> Dimension: ...
def flip_staggered(dim: Dimension | DimensionDefinition) -> Dimension | DimensionDefinition:
    """Return the staggered counterpart of `dim` (a class or a definition, answered in kind)."""
    if isinstance(dim, DimensionDefinition):
        if dim.base is not None:
            return dim.base
        if not dim.is_cartesian_axis:
            raise TypeError(
                f"'{dim.qualname}' is not a declared Cartesian axis and cannot be staggered:"
                " only a dimension declared as 'CartesianAxisIndex' has a staggered partner."
            )
        return _staggered_definition(dim)
    if is_staggered(dim):
        return cast(Dimension, dim.base)  # type: ignore[attr-defined] # guarded by is_staggered
    return Staggered[dim]  # type: ignore[valid-type] # runtime subscription


@overload
def as_non_staggered(dim: DimensionDefinition) -> DimensionDefinition: ...
@overload
def as_non_staggered(dim: Dimension) -> Dimension: ...
def as_non_staggered(dim: Dimension | DimensionDefinition) -> Dimension | DimensionDefinition:
    """Return the non-staggered base dimension of `dim` (`dim` itself if already non-staggered)."""
    if is_staggered(dim):
        return flip_staggered(dim)
    return dim


def is_cartesian_axis(dim: Dimension | DimensionDefinition) -> bool:
    """Return whether `dim` (a class or a definition) is either cell class of a Cartesian axis."""
    return dimension_definition(dim).is_cartesian_axis


@overload
def cartesian_shift(
    dim: DimensionDefinition, offset: int | float
) -> tuple[int, DimensionDefinition]: ...
@overload
def cartesian_shift(dim: Dimension, offset: int | float) -> tuple[int, Dimension]: ...
def cartesian_shift(
    dim: Dimension | DimensionDefinition, offset: int | float
) -> tuple[int, Dimension | DimensionDefinition]:
    """
    Return the integral index offset and the codomain of shifting `dim` by `offset`.

    An integer `offset` shifts within `dim` (the codomain stays `dim`). A half-integer `offset`
    (fractional part `0.5`) shifts to the staggered counterpart of `dim` (the codomain becomes
    `flip_staggered(dim)`). Works on a class or a definition alike (answered in kind).

    The half-integer case encodes the convention that a staggered index sits half a cell *below*
    its base index (see ADR 0026): `IHalf(0)` is the edge below `I(0)`. Because of this asymmetry,
    shifting out of a non-staggered dimension needs a `+1` index correction that shifting out of a
    staggered dimension does not, e.g. `I + 0.5` maps `I(i)` to `IHalf(i+1)` (position `i+½`) while
    `IHalf + 0.5` maps `IHalf(i)` to `I(i)`.

    Examples:
        >>> class I(CartesianAxisIndex): ...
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


def _dimension_order_key(dim: Dimension | DimensionDefinition) -> tuple[int, str, str]:
    # NOTE: `qualname` first, not `tag`: moving a declaration to another module must not reorder a
    # field's dimensions. `tag` only breaks ties between same-named dimensions.
    base = as_non_staggered(dimension_definition(dim))
    return (_DIM_KIND_ORDER[base.kind], base.qualname, base.tag)


def order_dimensions(dims: Iterable[_AnyDimT]) -> list[_AnyDimT]:
    """Find the canonical ordering of the dimensions in `dims` (classes or definitions)."""
    if sum(1 for dim in dims if dim.kind == DimensionKind.LOCAL) > 1:
        raise ValueError("There are more than one dimension with DimensionKind 'LOCAL'.")
    return sorted(dims, key=_dimension_order_key)


def check_dims(dims: Sequence[Dimension] | Sequence[DimensionDefinition]) -> None:
    _check_dims(tuple(dims))


@functools.cache
def _check_dims(dims: tuple[Dimension, ...] | tuple[DimensionDefinition, ...]) -> None:
    # A dimension and its staggered counterpart (i.e. sharing the same non-staggered base dimension)
    # denote different grid locations and must not appear together in the same field/domain: mixing
    # them is ambiguous (it makes `order_dimensions` non-total and produces duplicate backend tags).
    seen: dict[DimensionDefinition, Dimension | DimensionDefinition] = {}
    for dim in dims:
        base = as_non_staggered(dimension_definition(dim))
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
