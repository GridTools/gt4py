# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import inspect
from builtins import bool, float, int, tuple  # noqa: A004 shadowing a Python built-in
from types import UnionType
from typing import (
    Any,
    Callable,
    Final,
    Generic,
    ParamSpec,
    Tuple,
    TypeAlias,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    overload,
)

from numpy import float32, float64, int8, int16, int32, int64, uint8, uint16, uint32, uint64

from gt4py._core import definitions as core_defs
from gt4py.next import common, errors, named_collections
from gt4py.next.common import Dimension, Field  # noqa: F401 [unused-import] for TYPE_BUILTINS
from gt4py.next.embedded import (
    array_ops,
    context as embedded_context,
    operators as embedded_operators,
)
from gt4py.next.iterator import runtime
from gt4py.next.type_system import type_specifications as ts


__all__ = [  # noqa: RUF022 [unsorted-dunder-all] # type: ignore[attr-defined]
    "bool",
    "float",
    "float32",
    "float64",
    "int",
    "int8",
    "int16",
    "int32",
    "int64",
    "tuple",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "IndexType",
    "neighbor_sum",
    "max_over",
    "min_over",
    "where",
    "broadcast",
    "astype",
    "scan",
    "abs",
    "neg",
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "arcsinh",
    "arccosh",
    "arctanh",
    "sqrt",
    "exp",
    "log",
    "gamma",
    "cbrt",
    "floor",
    "ceil",
    "trunc",
    "minimum",
    "maximum",
    "fmod",
    "power",
    "isfinite",
    "isinf",
    "isnan",
]


PYTHON_TYPE_BUILTINS = [bool, int, float, tuple]
PYTHON_TYPE_BUILTIN_NAMES = [t.__name__ for t in PYTHON_TYPE_BUILTINS]

TYPE_BUILTINS: list[Any] = [
    common.Field,
    common.Dimension,
    int8,
    uint8,
    int16,
    uint16,
    int32,
    uint32,
    int64,
    uint64,
    float32,
    float64,
    *PYTHON_TYPE_BUILTINS,
]  # TODO(tehrengruber): validate matches iterator.builtins.TYPE_BUILTINS?

TYPE_BUILTIN_NAMES = [t.__name__ for t in TYPE_BUILTINS]

# Be aware: Type aliases are not fully supported in the frontend yet, e.g. `IndexType(1)` will not
# work.
IndexType: TypeAlias = int32

TYPE_ALIAS_NAMES = ["IndexType"]

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _type_conversion_helper(t: type) -> type[ts.TypeSpec] | tuple[type[ts.TypeSpec], ...]:
    if t is common.Field:
        return ts.FieldType
    elif t is common.Dimension:
        return ts.DimensionType
    elif t is FieldOffset:
        return ts.ShiftType
    elif t is common.Connectivity:
        return ts.ShiftType
    elif t is core_defs.ScalarT:
        return ts.ScalarType
    elif t is common.Domain:
        return ts.DomainType
    elif t is type:
        return (
            ts.ConstructorType
        )  # our type of type is currently represented by the type constructor function
    elif t is tuple or get_origin(t) is tuple:
        return ts.TupleType
    # 'Union[A, B]' and 'A | B' are different runtime objects: the latter is a
    # 'types.UnionType', which carries no '__origin__' at all.
    elif get_origin(t) in (Union, UnionType):
        member_types = [_type_conversion_helper(e) for e in get_args(t)]
        assert all(type(m) is type and issubclass(m, ts.TypeSpec) for m in member_types)
        # `cast` to break the recursion
        return cast(tuple[type[ts.TypeSpec], ...], tuple(member_types))
    elif t in named_collections.CUSTOM_NAMED_COLLECTION_TYPES:
        return ts.NamedCollectionType
    else:
        raise AssertionError("Illegal type encountered.")


def _type_conversion(t: type) -> ts.DeferredType:
    return ts.DeferredType(constraint=_type_conversion_helper(t))


@dataclasses.dataclass(frozen=True)
class BuiltInFunction(Generic[_R, _P]):
    name: str = dataclasses.field(init=False)
    # `function` can be used to provide a default implementation for all `Field` implementations,
    # e.g. a fused multiply add could have a default implementation as a*b+c, but an optimized implementation for a specific `Field`
    function: Callable[_P, _R]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", f"{self.function.__module__}.{self.function.__name__}")
        object.__setattr__(self, "__doc__", self.function.__doc__)

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        impl = self.dispatch(*args)
        return impl(*args, **kwargs)

    def dispatch(self, *args: Any) -> Callable[_P, _R]:
        arg_types = tuple(type(arg) for arg in args)
        for atype in arg_types:
            # current strategy is to select the implementation of the first arg that supports the operation
            # TODO: define a strategy that converts or prevents conversion
            if (dispatcher := getattr(atype, "__gt_builtin_func__", None)) is not None and (
                op_func := dispatcher(self)
            ) is not NotImplemented:
                return op_func
        else:
            return self.function

    def __gt_type__(self) -> ts.FunctionType:
        signature = inspect.signature(self.function)
        params = signature.parameters

        return ts.FunctionType(
            pos_only_args=[
                _type_conversion(param.annotation)
                for param in params.values()
                if param.kind == inspect.Parameter.POSITIONAL_ONLY
            ],
            pos_or_kw_args={
                k: _type_conversion(v.annotation)
                for k, v in params.items()
                if v.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            },
            kw_only_args={
                k: _type_conversion(v.annotation)
                for k, v in params.items()
                if v.kind == inspect.Parameter.KEYWORD_ONLY
            },
            returns=_type_conversion(signature.return_annotation),
        )


CondT = TypeVar("CondT", bound=Union[common.Field, common.Domain])
FieldT1 = TypeVar(
    "FieldT1",
    bound=Union[common.Field, core_defs.Scalar, Tuple, named_collections.CustomNamedCollection],
)
FieldT2 = TypeVar(
    "FieldT2",
    bound=Union[common.Field, core_defs.Scalar, Tuple, named_collections.CustomNamedCollection],
)


class WhereBuiltinFunction(
    BuiltInFunction[_R, [CondT, FieldT1, FieldT2]],
    Generic[_R, CondT, FieldT1, FieldT2],
):
    @overload  # type: ignore[override] # this technically clashes with the superclass
    def __call__(  # type: ignore[overload-overlap] # without both overloads mypy raises false positives
        self,
        cond: CondT,
        true_field: common.Field | core_defs.ScalarT,
        false_field: common.Field | core_defs.ScalarT,
    ) -> common.Field: ...

    @overload
    def __call__(
        self,
        cond: CondT,
        true_field: Tuple | core_defs.ScalarT,
        false_field: Tuple | core_defs.ScalarT,
    ) -> Tuple: ...

    def __call__(self, cond: CondT, true_field: FieldT1, false_field: FieldT2) -> _R:  # type: ignore[misc] # supposedly this signature does not accept all the possible args allowed by the overloads ??
        if isinstance(true_field, named_collections.CUSTOM_NAMED_COLLECTION_TYPES) or isinstance(
            false_field, named_collections.CUSTOM_NAMED_COLLECTION_TYPES
        ):
            if type(true_field) is not type(false_field):
                raise ValueError(
                    f"Either both or none can be a named collection of the same type in '{true_field=}' and '{false_field=}'."
                )
            return named_collections.tree_map_named_collection(lambda t, f: self(cond, t, f))(  # type: ignore[return-value] # `NamedCollection` is not `_R`
                true_field, false_field
            )
        if isinstance(true_field, tuple) or isinstance(false_field, tuple):
            if not (isinstance(true_field, tuple) and isinstance(false_field, tuple)):
                raise ValueError(
                    # TODO(havogt) find a strategy to unify parsing and embedded error messages
                    f"Either both or none can be tuple in '{true_field=}' and '{false_field=}'."
                )
            if len(true_field) != len(false_field):
                raise ValueError(
                    "Tuple of different size not allowed."
                )  # TODO(havogt) find a strategy to unify parsing and embedded error messages
            return tuple(self(cond, t, f) for t, f in zip(true_field, false_field))  # type: ignore[return-value] # `tuple` is not `_R`
        return super().__call__(cond, true_field, false_field)


@BuiltInFunction
def neighbor_sum(field: common.Field, /, axis: common.Dimension) -> common.Field:
    raise NotImplementedError()


@BuiltInFunction
def max_over(field: common.Field, /, axis: common.Dimension) -> common.Field:
    raise NotImplementedError()


@BuiltInFunction
def min_over(field: common.Field, /, axis: common.Dimension) -> common.Field:
    raise NotImplementedError()


@BuiltInFunction
def broadcast(
    field: common.Field | core_defs.ScalarT, dims: tuple[common.Dimension, ...], /
) -> common.Field:
    assert array_ops.is_scalar_like(
        field
    )  # default implementation for scalars, Fields are handled via dispatch
    # TODO(havogt) implement with FunctionField, the workaround is to ignore broadcasting on scalars as they broadcast automatically, but we lose the check for compatible dimensions
    return field  # type: ignore[return-value] # see comment above


class ScanBuiltinFunction(BuiltInFunction[_R, _P]):
    def __gt_type__(self) -> ts.DeferredType:  # type: ignore[override] # resolved per call
        # The type of `scan` depends on its arguments; it is resolved at each call in type deduction.
        return ts.DeferredType(constraint=ts.FunctionType)


@ScanBuiltinFunction
def scan(
    scan_pass: Callable,
    /,
    *,
    axis: common.Dimension,
    forward: bool = True,
    init: core_defs.Scalar | Tuple = 0.0,
) -> Callable[..., common.Field | Tuple]:
    """
    Create a scan operator from a scan pass, to be called inside a field operator.

    Args:
        scan_pass: Field operator `(carry, *args) -> carry` on scalars (or tuples thereof).
        axis: Vertical dimension to scan along.
        forward: Scan direction.
        init: Initial value of the carry, a compile-time constant.

    Examples:
        >>> scan(my_pass, axis=KDim, forward=True, init=0.0)(a)  # doctest: +SKIP
    """
    return embedded_operators.ScanOperator(scan_pass, forward, init, axis)


SCAN_DEFAULTS: Final[dict[str, Any]] = {
    name: param.default
    for name, param in inspect.signature(scan.function).parameters.items()
    if param.default is not inspect.Parameter.empty
}


@WhereBuiltinFunction
def where(
    mask: common.Field,
    true_field: common.Field | core_defs.ScalarT | Tuple | named_collections.CustomNamedCollection,
    false_field: common.Field | core_defs.ScalarT | Tuple | named_collections.CustomNamedCollection,
    /,
) -> common.Field | Tuple:
    raise NotImplementedError()


@overload
def astype(value: common.Field, type_: type, /) -> common.Field: ...


@overload
def astype(value: core_defs.ScalarT, type_: type, /) -> core_defs.ScalarT: ...


@overload
def astype(value: Tuple, type_: type, /) -> Tuple: ...


@BuiltInFunction
def astype(
    value: common.Field | core_defs.ScalarT | Tuple, type_: type, /
) -> common.Field | core_defs.ScalarT | Tuple:
    if isinstance(value, tuple):
        return tuple(astype(v, type_) for v in value)
    # default implementation for scalars, Fields are handled via dispatch
    assert array_ops.is_scalar_like(value)
    if core_defs.is_scalar_type(value):
        return core_defs.dtype(type_).scalar_type(value)
    ops = array_ops.of(value)
    return ops.xp.astype(value, ops.dtype(type_))


UNARY_MATH_NUMBER_BUILTIN_NAMES: Final = ["abs", "neg"]
UNARY_MATH_FP_BUILTIN_NAMES: Final = [
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "tanh",
    "arcsinh",
    "arccosh",
    "arctanh",
    "sqrt",
    "exp",
    "log",
    "gamma",
    "cbrt",
    "floor",
    "ceil",
    "trunc",
]
UNARY_MATH_FP_PREDICATE_BUILTIN_NAMES: Final = ["isfinite", "isinf", "isnan"]


def _make_unary_math_builtin(name: str) -> BuiltInFunction:
    def impl(value: common.Field | core_defs.ScalarT, /) -> common.Field | core_defs.ScalarT:
        # TODO(havogt): enable tests in `test_math_builtin_execution.py`
        # default implementation for scalars, Fields are handled via dispatch
        assert array_ops.is_scalar_like(value)
        ops = array_ops.default() if core_defs.is_scalar_type(value) else array_ops.of(value)
        return ops.elementwise_function(name)(value)

    impl.__name__ = name
    return BuiltInFunction(impl)


abs = _make_unary_math_builtin("abs")  # noqa: A001 [shadowing]
neg = _make_unary_math_builtin("neg")
sin = _make_unary_math_builtin("sin")
cos = _make_unary_math_builtin("cos")
tan = _make_unary_math_builtin("tan")
arcsin = _make_unary_math_builtin("arcsin")
arccos = _make_unary_math_builtin("arccos")
arctan = _make_unary_math_builtin("arctan")
sinh = _make_unary_math_builtin("sinh")
cosh = _make_unary_math_builtin("cosh")
tanh = _make_unary_math_builtin("tanh")
arcsinh = _make_unary_math_builtin("arcsinh")
arccosh = _make_unary_math_builtin("arccosh")
arctanh = _make_unary_math_builtin("arctanh")
sqrt = _make_unary_math_builtin("sqrt")
exp = _make_unary_math_builtin("exp")
log = _make_unary_math_builtin("log")
gamma = _make_unary_math_builtin("gamma")
cbrt = _make_unary_math_builtin("cbrt")
floor = _make_unary_math_builtin("floor")
ceil = _make_unary_math_builtin("ceil")
trunc = _make_unary_math_builtin("trunc")
isfinite = _make_unary_math_builtin("isfinite")
isinf = _make_unary_math_builtin("isinf")
isnan = _make_unary_math_builtin("isnan")


BINARY_MATH_NUMBER_BUILTIN_NAMES = ["minimum", "maximum", "fmod", "power"]


def _make_binary_math_builtin(name: str) -> BuiltInFunction:
    def impl(
        lhs: common.Field | core_defs.ScalarT, rhs: common.Field | core_defs.ScalarT, /
    ) -> common.Field | core_defs.ScalarT:
        # default implementation for scalars, Fields are handled via dispatch
        assert array_ops.is_scalar_like(lhs) and array_ops.is_scalar_like(rhs)
        if core_defs.is_scalar_type(lhs) and core_defs.is_scalar_type(rhs):
            return array_ops.default().elementwise_function(name)(lhs, rhs)
        array = cast(core_defs.NDArrayObject, rhs if core_defs.is_scalar_type(lhs) else lhs)
        ops = array_ops.of(array)
        return ops.elementwise_function(name)(ops.operand(lhs, array), ops.operand(rhs, array))

    impl.__name__ = name
    return BuiltInFunction(impl)


minimum = _make_binary_math_builtin("minimum")
maximum = _make_binary_math_builtin("maximum")
fmod = _make_binary_math_builtin("fmod")
power = _make_binary_math_builtin("power")


MATH_BUILTIN_NAMES = (
    UNARY_MATH_NUMBER_BUILTIN_NAMES
    + UNARY_MATH_FP_BUILTIN_NAMES
    + UNARY_MATH_FP_PREDICATE_BUILTIN_NAMES
    + BINARY_MATH_NUMBER_BUILTIN_NAMES
)

FUN_BUILTIN_NAMES = [
    "neighbor_sum",
    "max_over",
    "min_over",
    "broadcast",
    "where",
    "astype",
    "scan",
    *MATH_BUILTIN_NAMES,
]

assert all(isinstance(globals()[f], BuiltInFunction) for f in FUN_BUILTIN_NAMES), (
    "Missing builtin function"
)

BUILTIN_NAMES = TYPE_BUILTIN_NAMES + FUN_BUILTIN_NAMES

BUILTINS = {name: globals()[name] for name in BUILTIN_NAMES}

should_export = (set(BUILTIN_NAMES) | set(TYPE_ALIAS_NAMES)) - {"Dimension", "Field"}
actual_export = set(__all__)
assert (diff := should_export - actual_export) == set(), (
    f"Missing symbol(s) in 'fbuiltins.__all__': {diff}"
)
assert (diff := actual_export - should_export) == set(), (
    f"Symbol(s) exported but not defined in 'fbuiltins': {diff}"
)


# TODO(tehrengruber): FieldOffset and runtime.Offset are not an exact conceptual
#  match. Revisit if we want to continue subclassing here. If we split
#  them also check whether Dimension should continue to be the shared or define
#  guidelines for decision.
@dataclasses.dataclass(frozen=True)
class FieldOffset(runtime.Offset):
    #: The tag, i.e. the offset-provider key.
    value: str
    source: common.Dimension
    target: tuple[common.Dimension] | tuple[common.Dimension, common.Dimension]

    def __post_init__(self) -> None:
        if len(self.target) == 2 and self.target[1].kind != common.DimensionKind.LOCAL:
            raise ValueError("Second dimension in offset must be a local dimension.")

    def __gt_type__(self) -> ts.ShiftType:
        return ts.ShiftType(codomain=self.source, domain=self.target, tag=self.value)

    @property
    def Local(self) -> common.Dimension:
        """The local dimension, as `V2E.Local` names it on a `NeighborConnectivity`."""
        if len(self.target) != 2:
            raise AttributeError(
                f"'{self.value}' is a Cartesian offset and has no local dimension."
            )
        return self.target[1]

    def __getitem__(self, offset: int) -> common.Connectivity:
        """Serve as a connectivity factory."""
        assert isinstance(self.value, str)
        current_offset_provider = _offset_provider_for_neighbor_selection(f"{self.value}[{offset}]")
        offset_definition = common.get_offset(current_offset_provider, self.value)

        assert common.is_neighbor_table(offset_definition)
        named_index = (self.target[-1])(offset)
        connectivity = offset_definition[named_index]

        return connectivity

    def as_connectivity_field(self) -> common.Connectivity:
        """Convert to connectivity field using the offset providers in current embedded execution context."""
        assert isinstance(self.value, str)
        current_offset_provider = embedded_context.get_offset_provider(None)
        assert current_offset_provider is not None
        offset_definition = common.get_offset(current_offset_provider, self.value)

        if not isinstance(offset_definition, common.Connectivity):
            raise NotImplementedError()

        return offset_definition


def field_offset_of(connectivity: type[common.NeighborConnectivity]) -> FieldOffset:
    """The `FieldOffset` equivalent to a connectivity declaration, tagged with its `offset_tag`."""
    return FieldOffset(
        connectivity.offset_tag,
        source=connectivity.codomain,
        target=(connectivity.domain, common.local_dimension_of(connectivity)),
    )


def _offset_provider_for_neighbor_selection(expression: str) -> common.OffsetProvider:
    if (offset_provider := embedded_context.get_offset_provider(None)) is None:
        raise errors.exceptions.EmbeddedExecutionError(
            f"'{expression}' selects neighbors from the table in the offset provider of embedded"
            " execution, and there is none: use it in a field operator, or within"
            " 'embedded.context.update(offset_provider=...)'."
        )
    return offset_provider


def _select_neighbor(
    connectivity: type[common.NeighborConnectivity], index: int
) -> common.Connectivity:
    _offset_provider_for_neighbor_selection(f"{connectivity}[{index}]")
    return field_offset_of(connectivity)[index]


# `V2E[i]` outside DSL code, as `FieldOffset[i]`; see `common.connectivities._neighbor_selector`.
common.connectivities.register_neighbor_selector(_select_neighbor)


def is_cartesian_offset(offset: FieldOffset | ts.ShiftType) -> bool:
    shift_type = offset.__gt_type__() if isinstance(offset, FieldOffset) else offset
    return (
        len(shift_type.domain) == 1
        and shift_type.codomain == shift_type.domain[0]
        and shift_type.codomain.kind == shift_type.domain[0].kind
        and shift_type.domain[0].kind != common.DimensionKind.LOCAL
    )
