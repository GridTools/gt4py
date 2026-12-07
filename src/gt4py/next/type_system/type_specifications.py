# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import typing
from typing import Final, Iterator, Optional, Sequence, TypeVar

from gt4py.eve import datamodels as eve_datamodels, type_definitions as eve_types
from gt4py.next import common


class TypeSpec(eve_datamodels.DataModel, kw_only=False, frozen=True): ...  # type: ignore[call-arg]


class DataType(TypeSpec):
    """
    A base type for all types that represent data storage.

    Derive floating point, integral or field types from this class.
    """


class CallableType(TypeSpec):
    """
    A base type for all types are callable.

    Derive other callable types, such as FunctionType or FieldOperatorType from
    this class.
    """


class DeferredType(TypeSpec):
    """Dummy used to represent a type not yet inferred."""

    constraint: Optional[type[TypeSpec] | tuple[type[TypeSpec], ...]]


class VoidType(TypeSpec):
    """
    Return type of a function without return values.

    Note: only useful for stateful dialects.
    """


# NOTE: type specifications store only `common.DimensionDefinition` values. The constructors accept
# dimension classes too and convert them, so that user code can pass what it has.
def dimension_field() -> typing.Any:
    """A datamodel field holding a `common.DimensionDefinition`, converting a dimension class."""
    return eve_datamodels.field(converter=common.dimension_definition)


def _optional_dimension_definition(
    dim: Optional[common.Dimension | common.DimensionDefinition],
) -> Optional[common.DimensionDefinition]:
    return None if dim is None else common.dimension_definition(dim)


def dimension_list_field() -> typing.Any:
    """A datamodel field holding a list of `common.DimensionDefinition`, converting dimension classes."""
    return eve_datamodels.field(converter=_dims_list)


def _dims_list(dims: typing.Any) -> typing.Any:
    # NOTE: `FieldType.dims` may be `...` (see `FieldType.__str__`), which passes through.
    return dims if dims is Ellipsis else common.dimension_definitions(dims)


def _dims_tuple(dims: typing.Iterable[common.Dimension | common.DimensionDefinition]) -> tuple:
    return tuple(common.dimension_definitions(dims))


class DimensionType(TypeSpec):
    dim: common.DimensionDefinition = dimension_field()

    def __str__(self) -> str:
        return str(self.dim)


class IndexType(TypeSpec):
    """
    Represents the type of an index into a dimension.
    """

    dim: common.DimensionDefinition = dimension_field()

    def __str__(self) -> str:
        return f"Index[{self.dim}]"


class ShiftType(TypeSpec):
    """
    The type of a shift: it takes a field over `codomain` to a field over `domain`.

    `domain` has one dimension for a Cartesian shift (`KDim + 1`, `as_offset(KDim, offsets)`)
    and for a single neighbor (`V2E[i]`), and two -- the connectivity's domain and its local
    dimension -- for all neighbors (`V2E`). The type of the *table* bound to a connectivity is a
    `common.NeighborTableType`.
    """

    codomain: common.DimensionDefinition = dimension_field()
    domain: (
        tuple[common.DimensionDefinition]
        | tuple[common.DimensionDefinition, common.DimensionDefinition]
    ) = eve_datamodels.field(converter=_dims_tuple)
    #: The offset-provider key; `None` for the untagged Cartesian `Dim + offset`.
    tag: Optional[common.Tag] = None

    def __str__(self) -> str:
        tag = "" if self.tag is None else f"{self.tag}: "
        domain = (
            str(self.domain[0])
            if len(self.domain) == 1
            else f"({', '.join(str(dim) for dim in self.domain)})"
        )
        return f"Shift[{tag}{self.codomain} -> {domain}]"


class ScalarKind(eve_types.IntEnum):
    BOOL = 1
    INT8 = 2
    UINT8 = 3
    INT16 = 4
    UINT16 = 5
    INT32 = 6
    UINT32 = 7
    INT64 = 8
    UINT64 = 9
    FLOAT32 = 10
    FLOAT64 = 11
    STRING = 12


class ScalarType(DataType):
    kind: ScalarKind
    shape: Optional[list[int]] = None

    def __str__(self) -> str:
        kind_str = self.kind.name.lower()
        if self.shape is None:
            return kind_str
        return f"{kind_str}{self.shape}"


class ListType(DataType):
    """Represents a neighbor list in the ITIR representation.

    Note:
      - not used in the frontend. The concept is represented as Field with local Dimension.
      - `None` is used to describe lists originating from `make_const_list`.
    """

    element_type: DataType
    #: The local dimension the list runs along. `None` where type inference does not know it,
    #: which is how it spells the result of `make_const_list`; embedded execution and the DaCe
    #: lowering use `iterator.builtins.ConstList` for the same thing.
    #: TODO(egparedes): use `iterator.builtins.ConstList` in type inference too, and drop `None`.
    offset_type: common.DimensionDefinition | None = eve_datamodels.field(
        converter=_optional_dimension_definition
    )


class FieldType(DataType, CallableType):
    dims: list[common.DimensionDefinition] = dimension_list_field()
    dtype: ScalarType | ListType

    def __str__(self) -> str:
        dims = (
            "..." if self.dims is Ellipsis else f"[{', '.join(dim.qualname for dim in self.dims)}]"
        )
        return f"Field[{dims}, {self.dtype}]"

    @eve_datamodels.validator("dims")
    def _dims_validator(
        self, attribute: eve_datamodels.Attribute, dims: list[common.DimensionDefinition]
    ) -> None:
        common.check_dims(dims)


class TupleType(DataType):
    # TODO(tehrengruber): Remove `DeferredType` again. This was erroneously
    #  introduced before we checked the annotations at runtime. All attributes of
    #  a type that are types themselves must be concrete.
    types: list[DataType | DimensionType | DeferredType]

    def __str__(self) -> str:
        return f"tuple[{', '.join(map(str, self.types))}]"

    def __iter__(self) -> Iterator[DataType | DimensionType | DeferredType]:
        yield from self.types

    def __len__(self) -> int:
        return len(self.types)


class AnyPythonType:
    """Marker type representing any Python type which cannot be used for instantiation.

    This is used as a workaround for missing generic support in the case of passing
    a named collection of fields to a scan where it becomes a named collection of scalars.
    """

    def __init__(self) -> None:
        raise AssertionError("Internal Error: The 'AnyPythonType' should never be instantiated.")


#: The 'ANY_PYTHON_TYPE_NAME' can be used in 'NamedCollectionType.original_python_type' to indicate
#: that any original python type is acceptable that is structurally compatible.
#: This is used as a workaround for missing generic support in the case of passing
#: a named collection of fields to a scan where it becomes a named collection of scalars.
#: Note: 'Any' cannot be instantiated and therefore should only be used for type-checking,
#: but not in places where the original python type is actually needed,
#: e.g. `make_named_collection_constructor_from_type_spec`.
ANY_PYTHON_TYPE_NAME: Final[str] = "typing:Any"


class NamedCollectionType(DataType):
    types: list[DataType | DimensionType | DeferredType]
    keys: list[str]
    #: The original python type. It should be only used in the boundaries between
    #: Python and GT4Py DSL, that is, `type translation` and in constructor/extractor
    #: steps for custom containers.
    #: It uses the "entry-point"-like format required by `pkgutil.resolve_name()`:
    #:   '__module__:__qualname__'
    original_python_type: (
        str  # Format: '__module__:__qualname__' (as required by `pkgutil.resolve_name()`)
    )

    def __getattr__(self, name: str) -> DataType | DimensionType | DeferredType:
        keys = object.__getattribute__(self, "keys")
        if name in keys:
            return self.types[keys.index(name)]
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def __str__(self) -> str:
        return f"NamedTuple{{{', '.join(f'{k}: {v}' for k, v in zip(self.keys, self.types))}}}"

    def __iter__(self) -> Iterator[DataType | DimensionType | DeferredType]:
        # Note: Unlike `Mapping`s, we iterate the values (not the keys) by default.
        yield from self.types

    def __len__(self) -> int:
        return len(self.types)


CollectionTypeSpecT = TypeVar("CollectionTypeSpecT", TupleType, NamedCollectionType)
CollectionTypeSpec = TupleType | NamedCollectionType
COLLECTION_TYPE_SPECS: Final[tuple[type[CollectionTypeSpec], ...]] = typing.get_args(
    CollectionTypeSpec
)


class FunctionType(CallableType):
    pos_only_args: Sequence[TypeSpec]
    pos_or_kw_args: dict[str, TypeSpec]
    kw_only_args: dict[str, TypeSpec]
    returns: TypeSpec

    def __str__(self) -> str:
        arg_strs = [str(arg) for arg in self.pos_only_args]
        kwarg_strs = [f"{key}: {value}" for key, value in self.pos_or_kw_args.items()]
        args_str = ", ".join((*arg_strs, *kwarg_strs))
        return f"({args_str}) -> {self.returns}"


class ConstructorType(CallableType):
    definition: FunctionType

    @property
    def constructed_type(self) -> TypeSpec:
        return self.definition.returns


class DomainType(DataType):
    dims: list[common.DimensionDefinition] = dimension_list_field()
