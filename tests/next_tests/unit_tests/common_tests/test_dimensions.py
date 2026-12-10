# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import io
import itertools
import pickle
import re
import subprocess
import sys
import threading
import types
import uuid
from typing import Optional, Pattern

import numpy as np
import pytest

import gt4py.next.common as common
from gt4py import next as gtx
from gt4py.next.common import (
    CartesianIndex,
    Dimension,
    DimensionKind,
    Domain,
    Index,
    IndexRange,
    Infinity,
    UnitRange,
    index_range,
    promote_dims,
)

from next_tests.unit_tests.common_tests.dims import CARTESIAN_SHIFT_CASES


# The dimensions are declared here, not imported from `dims`, because the tests below check the
# module a dimension is declared in (its tag, and the pickled form of a definition).
class IDim(CartesianIndex): ...


class JDim(CartesianIndex): ...


class KDim(CartesianIndex, kind=DimensionKind.VERTICAL): ...


class ECDim(Index): ...


class V2E(Index, kind=DimensionKind.LOCAL): ...


class E2C2V(Index, kind=DimensionKind.LOCAL): ...


IHalfDim = common.flip_staggered(IDim)


@pytest.mark.parametrize(
    "index_range_like", [(IDim, (2, 4)), (IDim, range(2, 4)), (IDim, UnitRange(2, 4))]
)
def test_index_range_like(index_range_like):
    assert index_range(index_range_like) == (IDim, UnitRange(2, 4))


@pytest.mark.parametrize(
    "selection, expected",
    [
        (IDim(3), "IDim=3"),
        (IDim.at(0, 9), "IDim=(0:9)"),
        (IDim.at(None, 3), "IDim=(-inf:3)"),
        (IDim.at(3, None), "IDim=(3:inf)"),
    ],
)
def test_index_selection_str(selection, expected):
    # a point and a range print alike, by the dimension's short name
    assert str(selection) == expected


class TestDimensionAt:
    def test_one_integer_is_a_point(self):
        point = IDim.at(3)
        assert point == IDim(3) and type(point) is IDim

    @pytest.mark.parametrize("value", [0, -3, np.int32(5)])
    def test_point_is_absolute(self, value):
        assert IDim.at(value) == IDim(int(value))

    def test_point_on_a_staggered_dimension(self):
        assert type(common.Staggered[IDim].at(1)) is common.Staggered[IDim]

    @pytest.mark.parametrize(
        "args, expected",
        [
            ((0, 10), UnitRange(0, 10)),
            ((-5, -2), UnitRange(-5, -2)),
            ((None, 10), UnitRange(Infinity.NEGATIVE, 10)),
            ((0, None), UnitRange(0, Infinity.POSITIVE)),
            ((None, None), UnitRange.infinite()),
            ((UnitRange(2, 4),), UnitRange(2, 4)),
            ((range(2, 4),), UnitRange(2, 4)),
            ((range(2, 4, 1),), UnitRange(2, 4)),
        ],
    )
    def test_range(self, args, expected):
        assert IDim.at(*args) == IndexRange(IDim, expected)

    @pytest.mark.parametrize("args", [(), (0, 1, 2), (slice(0, 1),), ("0",), (1.0,), (0, "1")])
    def test_invalid_arguments(self, args):
        with pytest.raises(TypeError, match=r"'IDim.at\(\)' takes"):
            IDim.at(*args)

    def test_range_with_step(self):
        with pytest.raises(ValueError, match="step"):
            IDim.at(range(0, 10, 2))

    def test_not_visible_on_an_index(self):
        assert not hasattr(IDim(3), "at")

    def test_cannot_be_shadowed(self):
        with pytest.raises(TypeError, match="'at'"):

            class _Shadowing(Index):
                def at(self) -> None: ...


class TestIndexSelection:
    """A point (an `Index` instance) and a range on a dimension are read alike."""

    @pytest.mark.parametrize(
        "selection, value",
        [(IDim(3), 3), (IDim.at(3), 3), (IDim.at(0, 10), UnitRange(0, 10))],
    )
    def test_dim_and_value(self, selection, value):
        assert selection.dim is IDim and selection.value == value

    def test_index_slice(self):
        assert common.is_index_slice(slice(IDim(0), IDim(10)))
        assert common.is_index_slice(slice(IDim(0), None))
        assert common.is_index_slice(slice(None, IDim(10)))
        assert common.is_index_slice(slice(IDim(0), IDim(10), 1))
        assert not common.is_index_slice(slice(IDim(0), IDim(10), 2))
        assert not common.is_index_slice(slice(0, 10))
        assert not common.is_index_slice(slice(None))
        assert not common.is_index_slice(slice(IDim(0), 10))
        assert not common.is_index_slice(IDim(0))

    def test_index_slice_alias_is_lazy(self):
        # `slice` is not subscriptable at runtime, so the alias must never be evaluated
        assert common.IndexSlice.__name__ == "IndexSlice"
        assert common.IndexSlice[IDim] is not None


@pytest.mark.parametrize(
    "obj, expected",
    [
        (slice(IDim(1), IDim(3)), True),
        (slice(IDim(1), IDim(3), 1), True),
        (slice(IDim(1), None), True),
        (slice(None, IDim(3)), True),
        (slice(None, None), False),
        (slice(IDim(1), 7), False),
        (slice(IDim(1), IDim(3), 2), False),
        (IDim(1), False),
    ],
)
def test_is_index_slice(obj, expected):
    assert common.is_index_slice(obj) is expected


def dimension_promotion_cases() -> list[
    tuple[list[list[Dimension]], list[Dimension] | None, None | Pattern]
]:
    raw_list = [
        # list of list of dimensions, expected result, expected error message
        ([[IDim, JDim], [IDim]], [IDim, JDim], None),
        ([[JDim], [IDim, JDim]], [IDim, JDim], None),
        ([[JDim, KDim], [IDim, JDim]], [IDim, JDim, KDim], None),
        (
            [[IDim, JDim], [JDim, IDim]],
            None,
            "Dimensions 'JDim[horizontal], IDim[horizontal]' are not ordered correctly, expected 'IDim[horizontal], JDim[horizontal]'.",
        ),
        ([[JDim, KDim], [IDim, KDim]], [IDim, JDim, KDim], None),
        (
            [[KDim, JDim], [IDim, KDim]],
            None,
            "Dimensions 'KDim[vertical], JDim[horizontal]' are not ordered correctly, expected 'JDim[horizontal], KDim[vertical]'.",
        ),
        (
            [[JDim, V2E], [IDim, E2C2V, KDim]],
            None,
            "There are more than one dimension with DimensionKind 'LOCAL'.",
        ),
        ([[JDim, V2E], [IDim, KDim]], [IDim, JDim, V2E, KDim], None),
        # a dimension and its staggered counterpart must not be promoted into the same field
        (
            [[IDim], [common.flip_staggered(IDim)]],
            None,
            "staggered counterpart must not appear together",
        ),
    ]
    return [
        ([[el for el in arg] for arg in args], [el for el in result] if result else result, msg)
        for args, result, msg in raw_list
    ]


@pytest.mark.parametrize("dim_list,expected_result,expected_error_msg", dimension_promotion_cases())
def test_dimension_promotion(
    dim_list: list[list[Dimension]],
    expected_result: Optional[list[Dimension]],
    expected_error_msg: Optional[str],
):
    if expected_result:
        assert promote_dims(*dim_list) == expected_result
    else:
        with pytest.raises(Exception) as exc_info:
            promote_dims(*dim_list)

        assert exc_info.match(re.escape(expected_error_msg))


def test_dimension_promotion_repeated_calls():
    I, K = IDim, KDim

    first = promote_dims([I], [K])
    first.append(JDim)

    assert promote_dims([I], [K]) == [I, K]
    for _ in range(2):
        with pytest.raises(ValueError, match="not ordered correctly"):
            promote_dims([K, I])
        with pytest.raises(ValueError, match="not ordered correctly"):
            common.check_dims([K, I])


@pytest.mark.parametrize("dim, offset, exp_codomain, exp_offset", CARTESIAN_SHIFT_CASES)
def test_cartesian_shift(dim, offset, exp_codomain, exp_offset):
    shift_offset, codomain = common.cartesian_shift(dim, offset)
    assert codomain == exp_codomain
    assert shift_offset == exp_offset and type(shift_offset) is int


class TestDimensionComparisonOperators:
    """Test Dimension comparison operators return correct Domain objects."""

    def test_gt(self):
        result = IDim > 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(4, Infinity.POSITIVE),))

    def test_ge(self):
        result = IDim >= 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(3, Infinity.POSITIVE),))

    def test_lt(self):
        result = IDim < 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(Infinity.NEGATIVE, 3),))

    def test_le(self):
        result = IDim <= 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(Infinity.NEGATIVE, 4),))

    def test_eq_int(self):
        result = IDim == 3
        assert result == Domain(dims=(IDim,), ranges=(UnitRange(3, 4),))

    def test_ne_int(self):
        """Dimension.__ne__ with int raises NotImplementedError."""
        with pytest.raises(NotImplementedError):
            IDim != 3

    def test_reverse_gt(self):
        assert (5 > IDim) == (IDim < 5)

    def test_reverse_ge(self):
        assert (5 >= IDim) == (IDim <= 5)

    def test_reverse_lt(self):
        assert (5 < IDim) == (IDim > 5)

    def test_reverse_le(self):
        assert (5 <= IDim) == (IDim >= 5)

    def test_reverse_eq(self):
        assert (3 == IDim) == (IDim == 3)

    def test_reverse_ne(self):
        with pytest.raises(NotImplementedError):
            3 != IDim


class TestStaggered:
    def test_interned(self):
        assert common.Staggered[KDim] is common.Staggered[KDim]
        assert common.is_staggered(common.Staggered[KDim])
        assert common.flip_staggered(common.Staggered[KDim]) is KDim

    def test_a_dimension_cannot_be_staggered_twice(self):
        with pytest.raises(TypeError, match="is already staggered"):
            common.Staggered[common.Staggered[KDim]]
        with pytest.raises(TypeError, match="is already staggered"):
            common.Staggered[KDim][KDim]

    @pytest.mark.parametrize(
        "dim, match",
        [
            (ECDim, "is not a declared Cartesian axis"),  # a mesh location
            (V2E, "is not a declared Cartesian axis"),  # a local dimension
            (Index, "is not a declared Cartesian axis"),
            (common.AnyCartesianIndex, "is not a declared Cartesian axis"),
        ],
    )
    def test_only_a_declared_axis_can_be_staggered(self, dim, match):
        with pytest.raises(TypeError, match=match):
            common.Staggered[dim]

    def test_a_staggered_dimension_is_an_axis_but_not_a_declared_one(self):
        assert issubclass(common.Staggered[KDim], common.AnyCartesianIndex)
        assert not issubclass(common.Staggered[KDim], common.CartesianIndex)
        assert not issubclass(common.Staggered[KDim], KDim)

    def test_pickles_through_its_base(self):
        staggered = common.Staggered[KDim]
        assert pickle.loads(pickle.dumps(staggered)) is staggered
        assert pickle.loads(pickle.dumps(common.Staggered)) is common.Staggered
        field = gtx.as_field([staggered], np.arange(3.0))
        assert pickle.loads(pickle.dumps(field)).domain.dims == (staggered,)


class TestDimensionDefinition:
    def test_tag_format(self):
        assert IDim.tag == f"{__name__}:IDim"
        assert common.Staggered[KDim].tag == f"gt4py.next.common.dimensions:Staggered[{KDim.tag}]"

    def test_computed_once_per_class(self):
        assert common.dimension_definition(IDim) is common.dimension_definition(IDim)

    def test_fields(self):
        definition = common.dimension_definition(common.Staggered[KDim])
        assert definition.kind is common.DimensionKind.VERTICAL
        assert definition.is_cartesian_axis is True
        assert definition.base == common.dimension_definition(KDim)
        assert common.dimension_definition(ECDim).is_cartesian_axis is False

    def test_staggered_helpers_on_definitions(self):
        k = common.dimension_definition(KDim)
        assert common.flip_staggered(k) == common.dimension_definition(common.Staggered[KDim])
        assert common.flip_staggered(common.flip_staggered(k)) == k
        assert common.as_non_staggered(common.flip_staggered(k)) == k
        with pytest.raises(TypeError, match="is not a declared Cartesian axis"):
            common.flip_staggered(common.dimension_definition(ECDim))

    def test_from_tag_roundtrip(self):
        for dim in (IDim, common.Staggered[KDim], ECDim):
            definition = common.dimension_definition(dim)
            assert (
                common.DimensionDefinition.from_tag(
                    definition.tag, definition.kind, is_cartesian_axis=definition.is_cartesian_axis
                )
                == definition
            )

    def test_pickles_by_value(self):
        definition = common.dimension_definition(common.Staggered[KDim])
        data = pickle.dumps(definition)
        assert __name__.encode() in data  # the tag is a string in the stream...
        assert pickle.loads(data) == definition

        class _NoGlobals(pickle.Unpickler):
            def find_class(self, module, name):
                # ...and no class other than the definition's own machinery is referenced
                assert module.startswith("gt4py.") or module in ("builtins", "copyreg"), module
                return super().find_class(module, name)

        assert _NoGlobals(io.BytesIO(data)).load() == definition

    def test_is_cartesian_axis(self):
        assert common.is_cartesian_axis(IDim)
        assert common.is_cartesian_axis(common.dimension_definition(IDim))
        assert not common.is_cartesian_axis(common.dimension_definition(V2E))

    def test_a_cartesian_axis_is_not_local(self):
        with pytest.raises(TypeError, match="cannot have kind 'local'"):
            exec(
                "class LocalAxis(CartesianIndex, kind=DimensionKind.LOCAL): ...",
                {"CartesianIndex": CartesianIndex, "DimensionKind": common.DimensionKind},
            )

    def test_must_be_declared_at_module_level(self):
        with pytest.raises(TypeError, match="must be declared at module level"):

            class _Local(CartesianIndex): ...

    @pytest.mark.parametrize(
        "make",
        [
            lambda: common.DimensionMeta("Made", (CartesianIndex,), {}),
            lambda: type(IDim)("Made", (Index,), {"__module__": __name__}),
            lambda: types.new_class("Made", (Index,)),
        ],
    )
    def test_must_be_declared_with_a_class_statement(self, make):
        with pytest.raises(TypeError, match="must be declared with a 'class' statement"):
            make()

    @pytest.mark.parametrize(
        "body, match",
        [
            ("def helper(self): ...", "declares 'helper'"),
            ("size = 3", "declares 'size'"),
            ("x: int", "declares '__annotat"),
            ("__slots__ = ('x',)", "cannot declare '__slots__'"),
        ],
    )
    def test_body_must_be_empty(self, body, match):
        with pytest.raises(TypeError, match=match):
            _redeclare(f"class Redeclared(CartesianIndex):\n    {body}")

    @pytest.mark.parametrize(
        "body",
        [
            "kind = (lambda: __class__, DimensionKind.VERTICAL)[1]",
            "'A documented dimension.'\n    kind = (lambda: super(), DimensionKind.VERTICAL)[1]",
        ],
    )
    def test_body_must_not_refer_to_its_class(self, body):
        # rejected when first declared too: a redeclaration that returns the existing class would
        # otherwise fail in CPython, which checks that the `__class__` cell holds the new class
        for _ in range(2):
            with pytest.raises(
                TypeError, match=r"declares '__classcell__' \('__classcell__' comes"
            ):
                _redeclare(f"class Redeclared(CartesianIndex):\n    {body}")

    def test_body_may_have_a_docstring_and_the_kind(self):
        dim = _redeclare(
            "class Redeclared(CartesianIndex):\n"
            "    'A documented dimension.'\n"
            "    kind = DimensionKind.VERTICAL\n"
            "    __slots__ = ()"
        )
        assert dim.kind is common.DimensionKind.VERTICAL

    def test_kind_is_normalized_and_fixed(self):
        dim = _redeclare("class Redeclared(Index, kind='local'): ...")
        assert dim.kind is common.DimensionKind.LOCAL
        with pytest.raises(ValueError, match="not a valid DimensionKind"):
            _redeclare("class Redeclared(Index, kind='diagonal'): ...")
        with pytest.raises(AttributeError, match="cannot be changed"):
            dim.kind = common.DimensionKind.VERTICAL

    @pytest.mark.parametrize("name", ["__module__", "__qualname__", "__name__"])
    def test_names_are_fixed(self, name):
        dim = _redeclare("class Redeclared(Index): ...")
        tag = dim.tag
        with pytest.raises(AttributeError, match="cannot be renamed"):
            setattr(dim, name, "other")
        with pytest.raises(AttributeError, match="cannot be renamed"):
            delattr(dim, name)
        assert dim.tag == tag and "Redeclared" in repr(dim)

    def test_kind_cannot_be_deleted(self):
        dim = _redeclare("class Redeclared(Index, kind='vertical'): ...")
        with pytest.raises(AttributeError, match="cannot be changed"):
            del dim.kind
        assert dim.kind is common.DimensionKind.VERTICAL

    @pytest.mark.parametrize(
        "bases",
        ["IDim", "Mixin, Index", "AnyCartesianIndex", "Staggered"],
    )
    def test_must_subclass_one_declaration_base(self, bases):
        with pytest.raises(
            TypeError, match="must subclass exactly one|cannot subclass a staggered"
        ):
            _redeclare(f"class Mixin: ...\nclass Redeclared({bases}): ...")

    @pytest.mark.parametrize(
        "base", [Index, common.AnyCartesianIndex, CartesianIndex, common.Staggered]
    )
    def test_declaration_bases_are_not_dimensions(self, base):
        from gt4py.next import fingerprinting

        with pytest.raises(TypeError, match="not a dimension"):
            common.dimension_definition(base)
        with pytest.raises(ValueError, match="not their base classes"):
            Domain(dims=(base,), ranges=(UnitRange(0, 3),))
        assert base == base and base != IDim and hash(base) == hash(base)
        assert str(base) == repr(base) == f"<class '{base.__module__}.{base.__qualname__}'>"
        # e.g. in an annotation of a fingerprinted function
        assert fingerprinting.strict_fingerprinter(base)
        assert fingerprinting.strict_fingerprinter(type[base])
        assert fingerprinting.strict_fingerprinter(list[type[base]])
        assert pickle.loads(pickle.dumps(base)) is base

    def test_declaration_bases_cannot_be_staggered(self):
        with pytest.raises(TypeError, match="cannot be staggered"):
            common.Staggered[CartesianIndex]
        with pytest.raises(TypeError, match="not a Cartesian axis"):
            CartesianIndex + 1


def _redeclare(source: str = "class Redeclared(CartesianIndex): ...") -> common.Dimension:
    """Run the declaration of `Redeclared` again, as a re-run notebook cell would."""
    namespace = {
        "__name__": __name__,
        "CartesianIndex": CartesianIndex,
        "Index": Index,
        "DimensionKind": common.DimensionKind,
        "AnyCartesianIndex": common.AnyCartesianIndex,
        "Staggered": common.Staggered,
        "IDim": IDim,
    }
    exec(source, namespace)
    return namespace["Redeclared"]


def _declare(source: str, name: str, module: str = __name__) -> common.Dimension:
    """Run `source`, a declaration of the class `{name}` in `module`, and return that class."""
    namespace = {
        "__name__": module,
        "CartesianIndex": CartesianIndex,
        "Index": Index,
        "DimensionKind": common.DimensionKind,
    }
    exec(source.format(name=name), namespace)
    return namespace[name]


def _fresh_name() -> str:
    # a strong registry outlives each test: a name no other test (or rerun) has declared
    return f"Fresh_{uuid.uuid4().hex}"


class TestDimensionEquality:
    def test_a_redeclared_dimension_is_the_same_dimension(self):
        first, second = _redeclare(), _redeclare()
        assert first is second
        assert first == second and not first != second
        assert hash(first) == hash(second)
        assert {first: 1}[second] == 1
        assert first(3) == second(3) and hash(first(3)) == hash(second(3))
        assert common.Staggered[first] is common.Staggered[second]
        assert common.Staggered[first] != first

    @pytest.mark.parametrize(
        "source",
        [
            "class Redeclared(CartesianIndex, kind=DimensionKind.VERTICAL): ...",
            "class Redeclared(Index): ...",
        ],
    )
    def test_a_different_kind_or_axis_is_a_different_dimension(self, source):
        first, other = _redeclare(), _redeclare(source)
        assert first is not other
        assert first != other and not first == other
        assert first(3) != other(3)
        # both stay declared: declaring one again returns it, not the other
        assert _redeclare() is first and _redeclare(source) is other

    def test_a_different_name_is_a_different_dimension(self):
        assert IDim != JDim and not IDim == JDim
        assert IDim != common.Staggered[IDim]

    def test_pickled_as_its_definition(self):
        # the loaded class where there is one, also for a staggered or nested dimension
        for dim in (IDim, common.Staggered[IDim], V2E):
            assert pickle.loads(pickle.dumps(dim)) is dim
        assert pickle.loads(pickle.dumps(Index)) is Index
        # also a class that is not an attribute of its module: found by its definition
        dim = _redeclare()
        assert not hasattr(sys.modules[__name__], "Redeclared")
        for d in (dim, common.Staggered[dim]):
            assert pickle.loads(pickle.dumps(d)) is d
        field = gtx.as_field([dim], np.arange(3.0))
        assert pickle.loads(pickle.dumps(field)).domain.dims == (dim,)

    def test_loaded_in_another_process(self):
        # where no class has the definition, loading makes one, and loading again returns it
        dim = _redeclare()
        data = pickle.dumps((dim, common.Staggered[dim], dim))
        script = (
            "import pickle, sys\n"
            "from gt4py.next import common\n"
            "dim, staggered, again = pickle.loads(sys.stdin.buffer.read())\n"
            "assert again is dim and common.Staggered[dim] is staggered\n"
            "assert pickle.loads(pickle.dumps(dim)) is dim\n"
            "print(repr(common.dimension_definition(staggered)))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], input=data, capture_output=True, timeout=300
        )
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == repr(
            common.dimension_definition(common.Staggered[dim])
        )

    def test_compares_and_hashes_by_identity(self):
        assert hash(IDim) == type.__hash__(IDim) and {IDim: 1}[IDim] == 1
        assert IDim == IDim and not IDim != IDim
        # with an integer, a domain
        assert (IDim == 3) == Domain(dims=(IDim,), ranges=(UnitRange(3, 4),))

    def test_a_class_does_not_hash_like_its_definition(self):
        # a class and its definition are not interchangeable: caches keyed by both keep them apart
        assert hash(IDim) != hash(common.dimension_definition(IDim))
        assert common.dimension_definition(IDim) not in {IDim}

    def test_repr_is_distinct_from_the_class(self):
        definition = common.dimension_definition(IDim)
        assert repr(definition) == f"DimensionDefinition({IDim.tag}, horizontal, cartesian_axis)"
        assert repr(definition) != repr(IDim)
        assert str(definition) == str(IDim) == "IDim[horizontal]"  # the display form is shared

    @pytest.mark.parametrize(
        "comparison",
        [
            lambda r, c: r == c,
            lambda r, c: c == r,
            lambda r, c: r != c,
            lambda r, c: c != r,
            lambda r, c: c in [r],
        ],
    )
    def test_ref_vs_class_comparison_raises(self, comparison):
        with pytest.raises(TypeError, match="missing a conversion"):
            comparison(common.dimension_definition(IDim), IDim)

    def test_hash_based_lookups_cannot_be_guarded(self):
        # documented limitation: the hashes differ, so `__eq__` is never consulted
        definition = common.dimension_definition(IDim)
        assert IDim not in {definition}
        assert {definition: 1}.get(IDim) is None

    def test_equal_definitions_need_not_be_the_same_object(self):
        definition = common.dimension_definition(common.Staggered[KDim])
        fields = {f.name: getattr(definition, f.name) for f in dataclasses.fields(definition)}
        rebuilt = [
            common.DimensionDefinition(**fields),
            pickle.loads(pickle.dumps(definition)),
            common.DimensionDefinition.from_tag(
                definition.tag, definition.kind, is_cartesian_axis=True
            ),
            dataclasses.replace(definition),
        ]
        for other in rebuilt:
            assert other is not definition
            assert other == definition and not other != definition
            assert hash(other) == hash(definition) and {definition: 1}[other] == 1

    def test_construction_is_validated(self):
        definition = common.dimension_definition(IDim)
        # a string kind is coerced to the enum
        coerced = common.DimensionDefinition(
            definition.module, definition.qualname, "horizontal", True
        )
        assert coerced == definition and coerced.kind is common.DimensionKind.HORIZONTAL
        assert (
            dataclasses.replace(definition, kind="vertical").kind is common.DimensionKind.VERTICAL
        )
        with pytest.raises(ValueError, match="not a valid DimensionKind"):
            common.DimensionDefinition(definition.module, definition.qualname, "sideways", True)
        with pytest.raises(ValueError, match="cannot have kind 'local'"):
            common.DimensionDefinition(definition.module, definition.qualname, "local", True)
        with pytest.raises(TypeError, match="must be a 'bool'"):
            common.DimensionDefinition(
                definition.module, definition.qualname, "horizontal", "cartesian_axis"
            )
        with pytest.raises(TypeError, match="Invalid dimension module or qualname"):
            common.DimensionDefinition(definition.module, None, "horizontal")
        with pytest.raises(TypeError, match="Invalid staggered base"):
            common.DimensionDefinition(
                definition.module, "Staggered[IDim]", "horizontal", True, IDim
            )

    def test_hash_is_not_pickled_or_fingerprinted(self):
        from gt4py.next import fingerprinting

        definition = common.dimension_definition(IDim)
        assert [f.name for f in dataclasses.fields(definition)] == [
            "module",
            "qualname",
            "kind",
            "is_cartesian_axis",
            "base",
        ]
        assert b"_hash" not in pickle.dumps(definition)
        assert hash(definition) == hash(pickle.loads(pickle.dumps(definition)))
        assert fingerprinting.make_fingerprinter()(definition)  # deterministic, by fields

    def test_content_hash_does_not_depend_on_construction(self):
        from gt4py.eve import utils as eve_utils
        from gt4py.next.type_system import type_specifications as ts

        dtype = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
        definition = common.dimension_definition(IDim)
        parsed = common.DimensionDefinition.from_tag(
            definition.tag, definition.kind, is_cartesian_axis=True
        )
        assert parsed is not definition
        assert eve_utils.content_hash(
            [ts.FieldType(dims=[IDim], dtype=dtype), definition], ignore_identity=True
        ) == eve_utils.content_hash(
            [ts.FieldType(dims=[parsed], dtype=dtype), parsed], ignore_identity=True
        )

    def test_from_tag_only_staggered_is_parametrized(self):
        with pytest.raises(ValueError, match="only 'Staggered' is parametrized"):
            common.DimensionDefinition.from_tag(
                f"pkg:Other[{KDim.tag}]",
                common.DimensionKind.VERTICAL,
                is_cartesian_axis=True,
            )

    @pytest.mark.parametrize(
        "change",
        [
            {"module": "pkg"},
            {"qualname": "Staggered[Other]"},
            {"kind": common.DimensionKind.HORIZONTAL},
        ],
    )
    def test_staggered_ref_is_validated_against_its_base(self, change):
        definition = common.dimension_definition(common.Staggered[KDim])
        fields = {f.name: getattr(definition, f.name) for f in dataclasses.fields(definition)}
        with pytest.raises(ValueError, match="is not the staggered dimension"):
            common.DimensionDefinition(**(fields | change))


class TestDimensionRegistry:
    """A definition has at most one class: declaring it again returns that class."""

    def test_redeclaration_returns_the_same_class(self):
        name = _fresh_name()
        first = _declare("class {name}(CartesianIndex): ...", name)
        second = _declare("class {name}(CartesianIndex): ...", name)
        assert second is first

    def test_a_different_kind_gives_a_different_class(self):
        name = _fresh_name()
        horizontal = _declare("class {name}(CartesianIndex): ...", name)
        vertical = _declare("class {name}(CartesianIndex, kind=DimensionKind.VERTICAL): ...", name)
        assert vertical is not horizontal and vertical.tag == horizontal.tag
        assert common.Staggered[vertical] is not common.Staggered[horizontal]
        assert _declare("class {name}(CartesianIndex): ...", name) is horizontal

    def test_redeclaration_updates_the_docstring(self):
        name = _fresh_name()
        dim = _declare("class {name}(Index):\n    'The first one.'", name)
        assert dim.__doc__ == "The first one."
        assert _declare("class {name}(Index):\n    'The second one.'", name) is dim
        assert dim.__doc__ == "The second one."
        assert _declare("class {name}(Index): ...", name) is dim
        assert dim.__doc__ is None

    def test_staggered_partner_across_a_redeclaration(self):
        name = _fresh_name()
        first = _declare("class {name}(CartesianIndex): ...", name)
        staggered = common.Staggered[first]
        second = _declare("class {name}(CartesianIndex): ...", name)
        assert common.Staggered[second] is staggered
        assert staggered.base is first and common.flip_staggered(staggered) is second
        assert common.synthesize_dimension(common.dimension_definition(staggered)) is staggered

    def test_synthesized_then_declared(self):
        name = _fresh_name()
        definition = common.DimensionDefinition(
            __name__, name, common.DimensionKind.VERTICAL, is_cartesian_axis=True
        )
        synthesized = common.synthesize_dimension(definition)
        assert common.synthesize_dimension(definition) is synthesized
        assert synthesized.__doc__ is None
        declared = _declare(
            "class {name}(CartesianIndex, kind=DimensionKind.VERTICAL):\n    'Declared.'", name
        )
        assert declared is synthesized and declared.__doc__ == "Declared."
        assert common.dimension_definition(declared) == definition

    def test_staggered_synthesized_then_declared(self):
        name = _fresh_name()
        base = common.DimensionDefinition(__name__, name, "horizontal", is_cartesian_axis=True)
        staggered = common.synthesize_dimension(common.flip_staggered(base))
        declared = _declare("class {name}(CartesianIndex): ...", name)
        assert staggered.base is declared and common.Staggered[declared] is staggered

    @pytest.mark.parametrize("first", ["declared", "synthesized"])
    def test_a_spawn_worker_main_is_the_main_module(self, first):
        # a spawn worker runs the script's `__main__` as `__mp_main__`: its declarations must
        # return the classes made from the parent's definitions, so the module is normalized
        # before the definition is taken
        name = _fresh_name()
        if first == "declared":
            dim = _declare("class {name}(CartesianIndex): ...", name, module="__main__")
        else:
            definition = common.DimensionDefinition("__main__", name, "horizontal", True)
            dim = common.synthesize_dimension(definition)
        assert _declare("class {name}(CartesianIndex): ...", name, module="__mp_main__") is dim
        assert dim.__module__ == "__main__"

    def test_declaration_bases_are_not_registered(self):
        for base in (Index, common.AnyCartesianIndex, CartesianIndex, common.Staggered):
            assert base not in common.dimensions._DIMENSIONS.values()

    def test_racing_declarations_share_the_axis_and_its_partner(self, monkeypatch):
        # the first thread stops after its staggered partner is registered, while the second
        # one declares the axis again and takes its partner: both must end up with one axis
        # class and one partner, which is the partner of that axis
        name = _fresh_name()
        race = _Race()
        new_staggered = common.dimensions._new_staggered

        def paused_new_staggered(base):
            partner = new_staggered(base)
            race.pause()
            return partner

        def declare():
            dim = _declare("class {name}(CartesianIndex): ...", name)
            return dim, common.Staggered[dim]

        monkeypatch.setattr(common.dimensions, "_new_staggered", paused_new_staggered)
        (first, first_partner), (second, second_partner) = race.run(declare, declare)
        assert second is first and second_partner is first_partner
        assert first_partner.base is first and common.Staggered[first] is first_partner

    def test_racing_declarations_register_one_class(self, monkeypatch):
        # the first declaration stops with its class built and not registered yet, while the
        # second one is registered: the first one must return the registered class
        name = _fresh_name()
        race = _Race()
        dimension_definition = common.dimensions.dimension_definition

        def paused_dimension_definition(dim):
            definition = dimension_definition(dim)
            race.pause()
            return definition

        monkeypatch.setattr(common.dimensions, "dimension_definition", paused_dimension_definition)
        first, second = race.run(
            lambda: _declare("class {name}(CartesianIndex): ...", name),
            lambda: _declare("class {name}(CartesianIndex): ...", name),
        )
        assert second is first
        assert common.dimensions._DIMENSIONS[dimension_definition(first)] is first

    def test_racing_synthesis_keeps_the_docstring_of_a_declaration(self, monkeypatch):
        # the synthesis stops after its lookup missed, and before it makes the class, while the
        # declaration is registered: the synthesized class is then dropped for the declared one,
        # and must not erase its docstring
        name = _fresh_name()
        race = _Race()
        paused_types = types.ModuleType("types")
        paused_types.__dict__.update(vars(types))

        def paused_new_class(*args, **kwargs):
            race.pause()
            return types.new_class(*args, **kwargs)

        paused_types.new_class = paused_new_class
        monkeypatch.setattr(common.dimensions, "types", paused_types)
        definition = common.DimensionDefinition(__name__, name, "horizontal", True)
        synthesized, declared = race.run(
            lambda: common.synthesize_dimension(definition),
            lambda: _declare("class {name}(CartesianIndex):\n    'Declared.'", name),
        )
        assert declared is synthesized
        assert declared.__doc__ == "Declared."


#: How long the first thread of a `_Race` waits at most for the second one to finish.
_RACE_PAUSE = 0.5
_RACE_TIMEOUT = 30.0


class _Race:
    """
    Run two functions in two threads, the second one while the first one is paused.

    The first thread pauses where the code under test calls `pause()`, until the second thread is
    done or `_RACE_PAUSE` has passed. Every wait has a timeout, so that a test fails rather than
    hangs.
    """

    def __init__(self) -> None:
        self._first_thread: Optional[threading.Thread] = None
        self._first_paused = threading.Event()
        self._second_done = threading.Event()

    def pause(self) -> None:
        if threading.current_thread() is self._first_thread and not self._first_paused.is_set():
            self._first_paused.set()
            self._second_done.wait(timeout=_RACE_PAUSE)

    def run(self, first, second) -> tuple:
        results: dict[str, object] = {}

        def call(key, function, done=None):
            try:
                results[key] = function()
            except BaseException as error:
                results[key] = error
            finally:
                if done is not None:
                    done.set()

        self._first_thread = threading.Thread(target=call, args=("first", first))
        second_thread = threading.Thread(target=call, args=("second", second, self._second_done))
        self._first_thread.start()
        assert self._first_paused.wait(timeout=_RACE_TIMEOUT), "the first thread did not pause"
        second_thread.start()
        for thread in (self._first_thread, second_thread):
            thread.join(timeout=_RACE_TIMEOUT)
            assert not thread.is_alive(), "a racing thread did not finish"
        for result in results.values():
            if isinstance(result, BaseException):
                raise result
        return results["first"], results["second"]


class TestCodegenName:
    """`codegen_name` must be injective: a collision means two dimensions sharing a symbol."""

    @pytest.mark.parametrize(
        "tag, expected",
        [
            ("IDim", "IDim"),
            ("mod.V2E.Local", "mod_dV2E_dLocal"),
            ("mod:V2E.Local", "mod_cV2E_dLocal"),
            ("a.b_c", "a_db_uc"),
            ("a_b.c", "a_ub_dc"),
            ("my__mod.X", "my_u_umod_dX"),
            ("_CONST_DIM", "_uCONST_uDIM"),
            # a parametrized tag: the brackets must not survive into the identifier
            (
                "gt4py.next.common.dimensions:Staggered[pkg:K]",
                "gt4py_dnext_dcommon_ddimensions_cStaggered_lpkg_cK_r",
            ),
        ],
    )
    def test_known_values(self, tag, expected):
        assert common.codegen_name(tag) == expected

    def test_injective_on_escape_lookalikes(self):
        """Tags that look like the escape sequences themselves must still be told apart."""
        tags = ["_u", "_d", "_c", "_l", "_r", "a_ud.b", "_ud_du", "..", "__", "[]", "a[b.c]"]
        tags += ["_l[_r]", "a:_c", "u", ".", "_"]
        assert len({common.codegen_name(tag) for tag in tags}) == len(tags)

    def test_output_is_a_valid_identifier(self):
        for tag in ["mod.V2E.Local", "a.b_c", "_CONST_DIM", "pkg.sub.Dim", "mod.Staggered[mod.K]"]:
            assert re.fullmatch(r"[A-Za-z_]\w*", common.codegen_name(tag)), tag

    def test_injective_exhaustively(self):
        """
        Exhaustive over the characters that can actually collide, to a length that covers
        every interaction between them.

        The naive scheme -- `_` -> `__` then `.` -> `_` -- fails this with 686 collisions,
        because a dot becomes a single underscore and `'..'` collides with an escaped `'_'`.
        """
        # every character a tag can contain that needs escaping, plus the escape letters
        alphabet = "a._:[]udclr"
        seen: dict[str, str] = {}
        for length in range(1, 5):
            for tag in map("".join, itertools.product(alphabet, repeat=length)):
                mangled = common.codegen_name(tag)
                assert mangled not in seen, (
                    f"collision: {seen.get(mangled)!r} and {tag!r} both map to {mangled!r}"
                )
                seen[mangled] = tag
        assert len(seen) == sum(len(alphabet) ** n for n in range(1, 5))


class TestCartesianIndex:
    def test_axis_levels(self):
        assert issubclass(IDim, common.CartesianIndex)
        assert issubclass(common.CartesianIndex, common.AnyCartesianIndex)
        assert issubclass(common.AnyCartesianIndex, Index)
        assert not issubclass(ECDim, common.AnyCartesianIndex)

    @pytest.mark.parametrize("dim", [IDim, IHalfDim])
    def test_shift_along_an_axis(self, dim):
        assert (dim + 1).codomain is dim
        assert (dim - 1).codomain is dim
        assert (dim + 0.5).codomain is common.flip_staggered(dim)

    @pytest.mark.parametrize("dim", [ECDim, V2E])
    @pytest.mark.parametrize("op", [lambda d: d + 1, lambda d: d - 1, lambda d: d + 0.5])
    def test_no_index_arithmetic_off_an_axis(self, dim, op):
        with pytest.raises(TypeError, match="is not a Cartesian axis"):
            op(dim)

    def test_comparisons_stay_on_every_dimension(self):
        # `concat_where(EdgeDim < n, ...)` over a mesh location must keep working
        assert (ECDim < 5) == Domain(
            dims=(ECDim,), ranges=(UnitRange(common.Infinity.NEGATIVE, 5),)
        )
        assert (ECDim == 3) == Domain(dims=(ECDim,), ranges=(UnitRange(3, 4),))


def test_a_dimension_fingerprint_includes_its_definition():
    # `kind` sets the layout order and a Cartesian axis allows index arithmetic, so a dimension
    # redefined under the same name with another one (a re-run notebook cell) must not reuse
    # cached stages or artifacts; a staggered dimension follows its base.
    from gt4py.next import fingerprinting

    def declare(source: str) -> type:
        namespace = {"__name__": __name__, "common": common}
        exec(source, namespace)
        return namespace["Redefined"]

    horizontal = declare("class Redefined(common.CartesianIndex): ...")
    vertical = declare(
        "class Redefined(common.CartesianIndex, kind=common.DimensionKind.VERTICAL): ..."
    )
    fingerprint = fingerprinting.lenient_fingerprinter
    assert fingerprint(horizontal) != fingerprint(vertical)
    assert fingerprint(horizontal) != fingerprint(declare("class Redefined(common.Index): ..."))
    assert fingerprint(horizontal) == fingerprint(
        declare("class Redefined(common.CartesianIndex): ...")
    )
    assert fingerprint(common.Staggered[horizontal]) != fingerprint(common.Staggered[vertical])
    assert fingerprinting.strict_fingerprinter(KDim) == fingerprinting.strict_fingerprinter(KDim)
