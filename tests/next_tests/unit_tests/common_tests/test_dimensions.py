# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import io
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
    CartesianDimension,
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
# module a dimension is declared in (its tag, and its pickled form).
class IDim(CartesianDimension): ...


class JDim(CartesianDimension): ...


class KDim(CartesianDimension, kind=DimensionKind.VERTICAL): ...


class ECDim(Dimension): ...


class V2E(Dimension, kind=DimensionKind.LOCAL): ...


class E2C2V(Dimension, kind=DimensionKind.LOCAL): ...


IHalfDim = common.flip_staggered(IDim)


class Outer:
    class Inner(Dimension): ...


@pytest.mark.parametrize(
    "index_range_like", [(IDim, (2, 4)), (IDim, range(2, 4)), (IDim, UnitRange(2, 4))]
)
def test_index_range_like(index_range_like):
    assert index_range(index_range_like) == (IDim, UnitRange(2, 4))


@pytest.mark.parametrize(
    "selection, expected",
    [
        (IDim(3), "IDim=3"),
        (IDim[3], "IDim=(3:4)"),
        (IDim[0:9], "IDim=(0:9)"),
        (IDim[:3], "IDim=(-inf:3)"),
        (IDim[3:], "IDim=(3:inf)"),
    ],
)
def test_index_selection_str(selection, expected):
    # a point and a range print alike, by the dimension's short name
    assert str(selection) == repr(selection) == expected


class TestIndex:
    """`I(3)`: a point on a dimension, which is not an instance of the dimension class."""

    def test_calling_a_dimension_makes_an_index(self):
        index = IDim(3)
        assert type(index) is Index and index.dim is IDim and index.value == 3
        assert repr(index) == str(index) == "IDim=3"
        assert not isinstance(index, IDim)

    def test_on_a_staggered_dimension(self):
        index = common.Staggered[IDim](1)
        assert index.dim is IDim.staggered and str(index) == "Staggered[IDim]=1"

    def test_compares_and_hashes_by_dimension_and_value(self):
        assert IDim(3) == IDim(3) and hash(IDim(3)) == hash(IDim(3))
        assert IDim(3) != IDim(4) and IDim(3) != JDim(3) and IDim(3) != IDim.staggered(3)
        assert len({IDim(3), IDim(3), JDim(3)}) == 2

    def test_is_immutable(self):
        with pytest.raises(AttributeError):
            IDim(3).value = 4  # type: ignore[misc] # on purpose

    def test_pickles(self):
        for index in (IDim(3), common.Staggered[KDim](-1)):
            assert pickle.loads(pickle.dumps(index)) == index

    def test_copies_are_equal(self):
        for selection in (IDim(3), IDim[0:3]):
            assert copy.copy(selection) == selection == copy.deepcopy(selection)
            assert copy.deepcopy(selection).dim is IDim

    def test_a_dimension_has_no_value(self):
        with pytest.raises(AttributeError):
            IDim.value  # type: ignore[attr-defined] # on purpose


class TestIndexRange:
    """`I[3]` and `I[3:5]`: a range on a dimension."""

    @pytest.mark.parametrize(
        "key, expected",
        [
            (3, UnitRange(3, 4)),
            (-3, UnitRange(-3, -2)),
            (np.int32(5), UnitRange(5, 6)),
            (slice(0, 10), UnitRange(0, 10)),
            (slice(-5, -2), UnitRange(-5, -2)),
            (slice(None, 10), UnitRange(Infinity.NEGATIVE, 10)),
            (slice(0, None), UnitRange(0, Infinity.POSITIVE)),
            (slice(None, None), UnitRange.infinite()),
            (slice(np.int64(1), 4), UnitRange(1, 4)),
        ],
    )
    def test_subscription(self, key, expected):
        assert IDim[key] == IndexRange(IDim, expected)

    @pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64, np.uint32])
    def test_a_numpy_integer_does_not_overflow(self, dtype):
        top = int(np.iinfo(dtype).max)
        assert IDim[dtype(top)] == IndexRange(IDim, UnitRange(top, top + 1))
        assert IDim[dtype(1) : dtype(top)] == IndexRange(IDim, UnitRange(1, top))
        assert type(IDim[dtype(top)].value.stop) is int

    @pytest.mark.parametrize(
        "key",
        [
            slice(0, 10, 1),
            slice(0, 10, 2),
            True,
            slice(True, 3),
            1.0,
            slice(0.0, 1),
            "0",
            slice("0", None),
            None,
            (0, 1),
            JDim,
        ],
    )
    def test_invalid_keys(self, key):
        with pytest.raises(TypeError, match=r"'IDim\[...\]' takes"):
            IDim[key]

    def test_on_a_staggered_dimension(self):
        expected = IndexRange(IDim.staggered, UnitRange(3, 5))
        assert IDim.staggered[3:5] == common.Staggered[IDim][3:5] == expected

    @pytest.mark.parametrize("base", [Dimension, common.AnyCartesianDimension, CartesianDimension])
    def test_declaration_bases_have_no_ranges(self, base):
        with pytest.raises(TypeError, match="not a dimension"):
            base[0:3]

    def test_compares_hashes_and_pickles(self):
        assert IDim[0:3] == IDim[0:3] and hash(IDim[0:3]) == hash(IDim[0:3])
        assert IDim[0:3] != JDim[0:3] and IDim[0:3] != IDim[0:4]
        assert pickle.loads(pickle.dumps(IDim[0:3])) == IDim[0:3]

    def test_unpacks_into_dimension_and_range(self):
        dim, rng = IDim[0:3]
        assert dim is IDim and rng == UnitRange(0, 3)

    def test_a_dimension_is_not_iterable(self):
        # `__getitem__` takes integers, which must not make the class a sequence
        with pytest.raises(TypeError, match="not iterable"):
            list(IDim)
        with pytest.raises(TypeError, match="not iterable"):
            3 in IDim  # type: ignore[operator] # on purpose


class TestIndexSelection:
    """A point (an `Index`) and a range (an `IndexRange`) on a dimension are read alike."""

    @pytest.mark.parametrize(
        "selection, value",
        [(IDim(3), 3), (IDim[0:10], UnitRange(0, 10))],
    )
    def test_dim_and_value(self, selection, value):
        assert selection.dim is IDim and selection.value == value


@pytest.mark.parametrize(
    "obj, expected",
    [
        (slice(IDim(1), IDim(3)), True),
        (slice(IDim(1), IDim(3), 1), True),
        (slice(IDim(1), None), True),
        (slice(None, IDim(3)), True),
        (slice(None, None), False),
        (slice(0, 10), False),
        (slice(IDim(1), 7), False),
        (slice(IDim(1), IDim(3), 2), False),
        (IDim(1), False),
    ],
)
def test_is_index_slice(obj, expected):
    assert common.is_index_slice(obj) is expected


def dimension_promotion_cases() -> list[
    tuple[list[list[type[common.Dimension]]], list[type[common.Dimension]] | None, None | Pattern]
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
    dim_list: list[list[type[common.Dimension]]],
    expected_result: Optional[list[type[common.Dimension]]],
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
    def test_staggered_partner_is_one_class(self):
        assert common.Staggered[KDim] is common.Staggered[KDim] is KDim.staggered
        assert common.is_staggered(common.Staggered[KDim])
        assert common.flip_staggered(common.Staggered[KDim]) is KDim

    def test_a_dimension_cannot_be_staggered_twice(self):
        with pytest.raises(TypeError, match="is already staggered"):
            common.Staggered[common.Staggered[KDim]]
        with pytest.raises(TypeError, match="is already staggered"):
            KDim.staggered.staggered
        with pytest.raises(TypeError, match="takes an integer"):
            common.Staggered[KDim][KDim]

    @pytest.mark.parametrize(
        "dim, match",
        [
            (ECDim, "is not a declared Cartesian axis"),  # a mesh location
            (V2E, "is not a declared Cartesian axis"),  # a local dimension
            (Dimension, "is not a declared Cartesian axis"),
            (common.AnyCartesianDimension, "is not a declared Cartesian axis"),
        ],
    )
    def test_only_a_declared_axis_can_be_staggered(self, dim, match):
        with pytest.raises(TypeError, match=match):
            common.Staggered[dim]
        with pytest.raises(TypeError, match=match):
            dim.staggered

    @pytest.mark.parametrize("key", [3, "K", None])
    def test_staggered_expects_a_dimension(self, key):
        with pytest.raises(TypeError, match="'Staggered' expects a dimension"):
            common.Staggered[key]

    def test_a_staggered_dimension_is_an_axis_but_not_a_declared_one(self):
        assert issubclass(common.Staggered[KDim], common.AnyCartesianDimension)
        assert not issubclass(common.Staggered[KDim], common.CartesianDimension)
        assert not issubclass(common.Staggered[KDim], KDim)

    def test_base_is_fixed(self):
        staggered = KDim.staggered
        with pytest.raises(AttributeError, match=r"base of dimension .* cannot be changed"):
            staggered.base = IDim
        with pytest.raises(AttributeError, match=r"base of dimension .* cannot be changed"):
            del staggered.base
        assert staggered.base is KDim and common.flip_staggered(staggered) is KDim

    def test_base_cannot_be_set_on_another_dimension(self):
        # a `base` would make the dimension look staggered
        dim = _redeclare("class Redeclared(CartesianDimension): ...")
        with pytest.raises(AttributeError, match=r"base of dimension .* cannot be changed"):
            dim.base = IDim
        assert not common.is_staggered(dim)


class TestDimensionDeclaration:
    def test_tag_format(self):
        assert IDim.tag == f"{__name__}:IDim"
        assert common.Staggered[KDim].tag == f"gt4py.next.common.dimensions:Staggered[{KDim.tag}]"

    def test_a_nested_dimension_is_tagged_by_its_qualified_name(self):
        assert Outer.Inner.tag == f"{__name__}:Outer.Inner"
        assert str(Outer.Inner) == "Outer.Inner[horizontal]"
        assert Outer.Inner.__name__ == "Inner"

    def test_a_nested_dimension_is_declared_once(self):
        name = _fresh_name()
        synthesized = common.DimensionId(f"{__name__}:{name}.Inner", "horizontal").to_dimension()
        assert synthesized.__name__ == "Inner" and synthesized.__qualname__ == f"{name}.Inner"
        outer = _declare("class {name}:\n    class Inner(Dimension): ...", name)
        assert outer.Inner is synthesized

    def test_the_tag_cannot_be_set_in_the_body(self):
        with pytest.raises(TypeError, match="sets 'tag' in its class body"):
            _redeclare("class Redeclared(Dimension):\n    tag = 'other:Name'")

    def test_the_kind_is_given_once(self):
        with pytest.raises(TypeError, match="gives its kind twice"):
            _redeclare(
                "class Redeclared(CartesianDimension, kind=DimensionKind.VERTICAL):\n"
                "    kind = DimensionKind.HORIZONTAL"
            )

    def test_the_metaclass_follows_the_base(self):
        assert type(IDim) is common.CartesianDimensionMeta
        assert type(ECDim) is common.DimensionMeta
        with pytest.raises(TypeError, match="has the metaclass of the dimensions on a Cartesian"):
            _redeclare(
                "class Redeclared(Dimension, metaclass=CartesianDimensionMeta): ...",
                CartesianDimensionMeta=common.CartesianDimensionMeta,
            )

    def test_copies_are_the_same_dimension(self):
        for dim in (IDim, common.Staggered[IDim], ECDim):
            assert copy.copy(dim) is dim and copy.deepcopy(dim) is dim

    def test_is_cartesian_axis(self):
        assert common.is_cartesian_axis(IDim)
        assert common.is_cartesian_axis(common.Staggered[KDim])
        assert not common.is_cartesian_axis(V2E)

    def test_a_cartesian_axis_is_not_local(self):
        with pytest.raises(TypeError, match="cannot have kind 'local'"):
            exec(
                "class LocalAxis(CartesianDimension, kind=DimensionKind.LOCAL): ...",
                {"CartesianDimension": CartesianDimension, "DimensionKind": common.DimensionKind},
            )

    def test_must_be_declared_at_module_level(self):
        with pytest.raises(TypeError, match="must be declared at module level"):

            class _Local(CartesianDimension): ...

    @pytest.mark.parametrize(
        "make",
        [
            lambda: common.DimensionMeta("Made", (CartesianDimension,), {}),
            lambda: type(IDim)("Made", (Dimension,), {"__module__": __name__}),
            lambda: types.new_class("Made", (Dimension,)),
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
            ("__slots__ = ()", "declares '__slots__'"),
        ],
    )
    def test_body_must_be_empty(self, body, match):
        with pytest.raises(TypeError, match=match):
            _redeclare(f"class Redeclared(CartesianDimension):\n    {body}")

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
                _redeclare(f"class Redeclared(CartesianDimension):\n    {body}")

    def test_body_may_have_a_docstring_and_the_kind(self):
        dim = _redeclare(
            "class Redeclared(CartesianDimension):\n"
            "    'A documented dimension.'\n"
            "    kind = DimensionKind.VERTICAL\n"
        )
        assert dim.kind is common.DimensionKind.VERTICAL
        assert dim.__doc__ == "A documented dimension."

    def test_kind_is_normalized_and_fixed(self):
        dim = _redeclare("class Redeclared(Dimension, kind='local'): ...")
        assert dim.kind is common.DimensionKind.LOCAL
        with pytest.raises(ValueError, match="not a valid DimensionKind"):
            _redeclare("class Redeclared(Dimension, kind='diagonal'): ...")
        with pytest.raises(AttributeError, match="cannot be changed"):
            dim.kind = common.DimensionKind.VERTICAL

    @pytest.mark.parametrize("name", ["__module__", "__qualname__", "__name__"])
    def test_names_are_fixed(self, name):
        dim = _redeclare("class Redeclared(Dimension): ...")
        tag = dim.tag
        with pytest.raises(AttributeError, match="cannot be renamed"):
            setattr(dim, name, "other")
        with pytest.raises(AttributeError, match="cannot be renamed"):
            delattr(dim, name)
        assert dim.tag == tag and "Redeclared" in repr(dim)

    def test_kind_cannot_be_deleted(self):
        dim = _redeclare("class Redeclared(Dimension, kind='vertical'): ...")
        with pytest.raises(AttributeError, match="cannot be changed"):
            del dim.kind
        assert dim.kind is common.DimensionKind.VERTICAL

    @pytest.mark.parametrize(
        "bases",
        ["IDim", "Mixin, Dimension", "AnyCartesianDimension", "Staggered", "Staggered[IDim]"],
    )
    def test_must_subclass_one_declaration_base(self, bases):
        with pytest.raises(
            TypeError, match=r"must subclass exactly one|cannot subclass a staggered"
        ):
            _redeclare(f"class Mixin: ...\nclass Redeclared({bases}): ...")

    @pytest.mark.parametrize(
        "base", [Dimension, common.AnyCartesianDimension, CartesianDimension, common.Staggered]
    )
    def test_declaration_bases_are_not_dimensions(self, base):
        with pytest.raises(TypeError, match="not a dimension"):
            common.dimensions.check_dimension(base)
        with pytest.raises(TypeError, match="not a dimension"):
            common.DimensionId.from_dimension(base)

    @pytest.mark.parametrize(
        "base", [Dimension, common.AnyCartesianDimension, CartesianDimension, common.Staggered]
    )
    def test_declaration_bases_print_as_classes(self, base):
        assert str(base) == repr(base) == f"<class '{base.__module__}.{base.__qualname__}'>"

    @pytest.mark.parametrize(
        "base", [Dimension, common.AnyCartesianDimension, CartesianDimension, common.Staggered]
    )
    def test_declaration_bases_are_not_dimension_types(self, base):
        from gt4py.next.type_system import type_specifications as ts

        with pytest.raises(TypeError, match="not a dimension"):
            ts.DimensionType(dim=base)

    @pytest.mark.parametrize(
        "base", [Dimension, common.AnyCartesianDimension, CartesianDimension, common.Staggered]
    )
    def test_declaration_bases_are_fingerprinted_in_annotations(self, base):
        from gt4py.next import fingerprinting

        # e.g. in an annotation of a fingerprinted function
        assert fingerprinting.strict_fingerprinter(base)
        assert fingerprinting.strict_fingerprinter(type[base])
        assert fingerprinting.strict_fingerprinter(list[type[base]])

    @pytest.mark.parametrize(
        "base", [Dimension, common.AnyCartesianDimension, CartesianDimension, common.Staggered]
    )
    def test_declaration_bases_pickle_by_reference(self, base):
        assert pickle.loads(pickle.dumps(base)) is base

    def test_declaration_bases_cannot_be_staggered(self):
        with pytest.raises(TypeError, match="cannot be staggered"):
            common.Staggered[CartesianDimension]
        with pytest.raises(TypeError, match="not a Cartesian axis"):
            CartesianDimension + 1


def _declare(
    source: str, name: str, module: str = __name__, **names: object
) -> type[common.Dimension]:
    """Run `source`, a declaration of the class `{name}` in `module`, and return that class."""
    namespace = {
        **names,
        "__name__": module,
        "CartesianDimension": CartesianDimension,
        "Dimension": Dimension,
        "DimensionKind": common.DimensionKind,
        "AnyCartesianDimension": common.AnyCartesianDimension,
        "Staggered": common.Staggered,
        "IDim": IDim,
    }
    exec(source.replace("{name}", name), namespace)
    return namespace[name]


def _redeclare(
    source: str = "class Redeclared(CartesianDimension): ...", **names: object
) -> type[common.Dimension]:
    """Run the declaration of `Redeclared` again, as a re-run notebook cell would."""
    return _declare(source, "Redeclared", **names)


def _fresh_name() -> str:
    # the registry keeps every class for the life of the process: a name no other test (or
    # rerun) has declared
    return f"Fresh_{uuid.uuid4().hex}"


def _fresh_tag() -> str:
    return f"{__name__}:{_fresh_name()}"


class TestDimensionEquality:
    def test_a_mesh_location_is_not_the_cartesian_axis_of_the_same_name(self):
        source = "class Redeclared(Dimension): ..."
        first, other = _redeclare(), _redeclare(source)
        assert first is not other and first.tag == other.tag
        # both stay declared: declaring one again returns it, not the other
        assert _redeclare() is first and _redeclare(source) is other

    def test_a_different_name_is_a_different_dimension(self):
        assert IDim != JDim and not IDim == JDim
        assert IDim != common.Staggered[IDim]

    def test_compares_and_hashes_by_identity(self):
        assert hash(IDim) == type.__hash__(IDim) and {IDim: 1}[IDim] == 1
        assert IDim == IDim and not IDim != IDim


class TestDimensionId:
    """The key of a dimension: `from_dimension` and `to_dimension` are each other's inverse."""

    @pytest.mark.parametrize("dim", [IDim, KDim, ECDim, V2E, Outer.Inner, common.Staggered[KDim]])
    def test_round_trip(self, dim):
        key = common.DimensionId.from_dimension(dim)
        assert key == common.DimensionId(dim.tag, dim.kind, common.is_cartesian_axis(dim))
        assert key.to_dimension() is dim

    def test_from_dimension_rejects_what_is_not_a_dimension(self):
        with pytest.raises(TypeError, match="Expected a dimension"):
            common.DimensionId.from_dimension(IDim(3))
        with pytest.raises(TypeError, match="not a dimension"):
            common.DimensionId.from_dimension(Dimension)

    def test_a_string_kind_is_coerced_to_the_enum(self):
        key = common.DimensionId(IDim.tag, "horizontal", is_cartesian_axis=True)
        assert key.to_dimension() is IDim

    def test_to_dimension_validates_the_kind(self):
        with pytest.raises(ValueError, match="not a valid DimensionKind"):
            common.DimensionId(IDim.tag, "sideways", is_cartesian_axis=True).to_dimension()
        with pytest.raises(TypeError, match="cannot have kind 'local'"):
            common.DimensionId(_fresh_tag(), "local", is_cartesian_axis=True).to_dimension()

    def test_to_dimension_validates_the_types(self):
        with pytest.raises(TypeError, match="must be a 'bool'"):
            common.DimensionId(
                IDim.tag, "horizontal", is_cartesian_axis="cartesian_axis"
            ).to_dimension()
        with pytest.raises(TypeError, match="must be a 'str'"):
            common.DimensionId(None, "horizontal").to_dimension()

    @pytest.mark.parametrize(
        "tag", ["IDim", ":IDim", "mod:", "a:b:c", "mod:A.", "mod:.A", "mod:A..B"]
    )
    def test_to_dimension_validates_the_tag(self, tag):
        with pytest.raises(ValueError, match="is not a dimension tag"):
            common.DimensionId(tag, "horizontal").to_dimension()

    def test_only_staggered_is_parametrized(self):
        with pytest.raises(ValueError, match="only 'Staggered' is parametrized"):
            common.DimensionId(
                f"pkg:Other[{KDim.tag}]", common.DimensionKind.VERTICAL, is_cartesian_axis=True
            ).to_dimension()

    def test_a_staggered_dimension_cannot_be_staggered_again(self):
        with pytest.raises(TypeError, match="already staggered"):
            common.DimensionId(
                f"gt4py.next.common.dimensions:Staggered[{common.Staggered[KDim].tag}]", "vertical"
            ).to_dimension()


class TestDimensionPickling:
    """Dimensions pickle by their key, so that the class need not be importable where it is loaded."""

    @pytest.mark.parametrize("dim", [IDim, common.Staggered[IDim], V2E, Outer.Inner])
    def test_loaded_by_value(self, dim):
        assert pickle.loads(pickle.dumps(dim)) is dim

    def test_only_the_loader_is_referenced_by_name(self):
        data = pickle.dumps(common.Staggered[KDim])
        assert __name__.encode() in data  # the tag is a string in the stream...
        found = []

        class _Globals(pickle.Unpickler):
            def find_class(self, module, name):
                found.append((module, name))
                return super().find_class(module, name)

        assert _Globals(io.BytesIO(data)).load() is common.Staggered[KDim]
        # ...and only the loader is referenced by name: no class, and no nested reduction
        assert found == [("gt4py.next.common.dimensions", "DimensionId.to_dimension")]

    def test_declaration_bases_are_loaded_by_reference(self):
        assert pickle.loads(pickle.dumps(common.Staggered)) is common.Staggered

    def test_a_class_that_is_not_an_attribute_of_its_module(self):
        # found by its tag, kind and axis flag
        dim = _redeclare()
        assert not hasattr(sys.modules[__name__], "Redeclared")
        for d in (dim, common.Staggered[dim]):
            assert pickle.loads(pickle.dumps(d)) is d

    def test_in_a_field(self):
        for dim in (IDim, common.Staggered[IDim], _redeclare()):
            field = gtx.as_field([dim], np.arange(3.0))
            assert pickle.loads(pickle.dumps(field)).domain.dims == (dim,)

    def test_loaded_in_another_process(self):
        # where no class has these properties, loading makes one, and loading again returns it
        dim = _redeclare()
        data = pickle.dumps((dim, common.Staggered[dim], dim))
        script = (
            "import pickle, sys\n"
            "from gt4py.next import common\n"
            "dim, staggered, again = pickle.loads(sys.stdin.buffer.read())\n"
            "assert again is dim and common.Staggered[dim] is staggered\n"
            "assert pickle.loads(pickle.dumps(dim)) is dim\n"
            "print(repr(staggered), common.is_cartesian_axis(staggered))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], input=data, capture_output=True, timeout=300
        )
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == f"{common.Staggered[dim]!r} True"


class TestDimensionRegistry:
    """A dimension has one class: declaring it again returns that class."""

    def test_redeclaration_returns_the_same_class(self):
        name = _fresh_name()
        first = _declare("class {name}(CartesianDimension): ...", name)
        second = _declare("class {name}(CartesianDimension): ...", name)
        assert second is first

    def test_a_different_kind_gives_a_different_class(self):
        name = _fresh_name()
        horizontal = _declare("class {name}(CartesianDimension): ...", name)
        vertical = _declare(
            "class {name}(CartesianDimension, kind=DimensionKind.VERTICAL): ...", name
        )
        assert vertical is not horizontal and vertical.tag == horizontal.tag
        assert common.Staggered[vertical] is not common.Staggered[horizontal]
        assert _declare("class {name}(CartesianDimension): ...", name) is horizontal

    def test_redeclaration_updates_the_docstring(self):
        name = _fresh_name()
        dim = _declare("class {name}(Dimension):\n    'The first one.'", name)
        assert dim.__doc__ == "The first one."
        assert _declare("class {name}(Dimension):\n    'The second one.'", name) is dim
        assert dim.__doc__ == "The second one."
        assert _declare("class {name}(Dimension): ...", name) is dim
        assert dim.__doc__ is None

    def test_staggered_partner_across_a_redeclaration(self):
        name = _fresh_name()
        first = _declare("class {name}(CartesianDimension): ...", name)
        staggered = common.Staggered[first]
        second = _declare("class {name}(CartesianDimension): ...", name)
        assert common.Staggered[second] is staggered
        assert staggered.base is first and common.flip_staggered(staggered) is second
        assert common.DimensionId(staggered.tag, staggered.kind).to_dimension() is staggered

    def test_synthesized_then_declared(self):
        name = _fresh_name()
        tag, kind = f"{__name__}:{name}", common.DimensionKind.VERTICAL
        synthesized = common.DimensionId(tag, kind, is_cartesian_axis=True).to_dimension()
        assert common.DimensionId(tag, kind, is_cartesian_axis=True).to_dimension() is synthesized
        assert synthesized.__doc__ is None
        declared = _declare(
            "class {name}(CartesianDimension, kind=DimensionKind.VERTICAL):\n    'Declared.'", name
        )
        assert declared is synthesized and declared.__doc__ == "Declared."

    def test_staggered_synthesized_then_declared(self):
        name = _fresh_name()
        staggered = common.DimensionId(
            f"gt4py.next.common.dimensions:Staggered[{__name__}:{name}]", "horizontal"
        ).to_dimension()
        declared = _declare("class {name}(CartesianDimension): ...", name)
        assert staggered.base is declared and common.Staggered[declared] is staggered

    @pytest.mark.parametrize("first", ["declared", "synthesized"])
    def test_a_spawn_worker_main_is_the_main_module(self, first):
        # a spawn worker runs the script's `__main__` as `__mp_main__`: its declarations must
        # return the classes made from the parent's pickles, so the module is normalized before
        # the registry key is taken
        name = _fresh_name()
        if first == "declared":
            dim = _declare("class {name}(CartesianDimension): ...", name, module="__main__")
        else:
            dim = common.DimensionId(
                f"__main__:{name}", "horizontal", is_cartesian_axis=True
            ).to_dimension()
        assert _declare("class {name}(CartesianDimension): ...", name, module="__mp_main__") is dim
        assert dim.__module__ == "__main__"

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
            dim = _declare("class {name}(CartesianDimension): ...", name)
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
        dimension_key = common.DimensionId.from_dimension

        def paused_dimension_key(dim):
            key = dimension_key(dim)
            race.pause()
            return key

        monkeypatch.setattr(common.DimensionId, "from_dimension", paused_dimension_key)
        first, second = race.run(
            lambda: _declare("class {name}(CartesianDimension): ...", name),
            lambda: _declare("class {name}(CartesianDimension): ...", name),
        )
        assert second is first
        assert common.DimensionMeta._registry[dimension_key(first)] is first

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
        synthesized, declared = race.run(
            lambda: common.DimensionId(
                f"{__name__}:{name}", "horizontal", is_cartesian_axis=True
            ).to_dimension(),
            lambda: _declare("class {name}(CartesianDimension):\n    'Declared.'", name),
        )
        assert declared is synthesized
        assert declared.__doc__ == "Declared."


# How long the two threads of a `_Race` wait: the first for the second one to finish, and both
# for each other to reach their steps; see `_Race`.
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


class TestCartesianDimension:
    def test_axis_levels(self):
        assert issubclass(IDim, common.CartesianDimension)
        assert issubclass(common.CartesianDimension, common.AnyCartesianDimension)
        assert issubclass(common.AnyCartesianDimension, Dimension)
        assert not issubclass(ECDim, common.AnyCartesianDimension)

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


def test_a_dimension_fingerprint_includes_its_kind_and_axis_flag():
    # `kind` sets the layout order and a Cartesian axis allows index arithmetic, so a dimension
    # redefined under the same name with another one (a re-run notebook cell) must not reuse
    # cached stages or artifacts; a staggered dimension follows its base.
    from gt4py.next import fingerprinting

    def declare(source: str) -> type:
        namespace = {"__name__": __name__, "common": common}
        exec(source, namespace)
        return namespace["Redefined"]

    horizontal = declare("class Redefined(common.CartesianDimension): ...")
    vertical = declare(
        "class Redefined(common.CartesianDimension, kind=common.DimensionKind.VERTICAL): ..."
    )
    fingerprint = fingerprinting.lenient_fingerprinter
    assert fingerprint(horizontal) != fingerprint(vertical)
    assert fingerprint(horizontal) != fingerprint(declare("class Redefined(common.Dimension): ..."))
    assert fingerprint(common.Staggered[horizontal]) != fingerprint(common.Staggered[vertical])


@pytest.mark.parametrize(
    "base",
    [common.Dimension, common.CartesianDimension, common.AnyCartesianDimension, common.Staggered],
)
def test_declaration_base_makes_no_index(base):
    with pytest.raises(TypeError, match="is a base class for declaring dimensions"):
        base(3)
