# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import inspect
import io
import pickle
import re
import subprocess
import sys
import types
import typing
import uuid
from typing import Optional, Pattern

import numpy as np
import pytest

import gt4py.next.common as common
from gt4py import next as gtx
from gt4py.next.common import (
    CartesianAxisEdge,
    CartesianAxisPoint,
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
class IHalfDim(CartesianAxisEdge["IDim"]): ...


class IDim(CartesianAxisPoint[IHalfDim]): ...


class JHalfDim(CartesianAxisEdge["JDim"]): ...


class JDim(CartesianAxisPoint[JHalfDim]): ...


class KHalfDim(CartesianAxisEdge["KDim"], kind=DimensionKind.VERTICAL): ...


class KDim(CartesianAxisPoint[KHalfDim], kind=DimensionKind.VERTICAL): ...


class ECDim(Dimension): ...


class V2E(Dimension, kind=DimensionKind.LOCAL): ...


class E2C2V(Dimension, kind=DimensionKind.LOCAL): ...


class Outer:
    class Inner(Dimension): ...


_ABSTRACT_DIMENSIONS = [
    Dimension,
    CartesianDimension,
    common.StaggeredWith,
    CartesianAxisPoint,
    CartesianAxisEdge,
]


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
        index = IHalfDim(1)
        assert index.dim is IHalfDim and str(index) == "IHalfDim=1"

    def test_compares_and_hashes_by_dimension_and_value(self):
        assert IDim(3) == IDim(3) and hash(IDim(3)) == hash(IDim(3))
        assert IDim(3) != IDim(4) and IDim(3) != JDim(3) and IDim(3) != IHalfDim(3)
        assert len({IDim(3), IDim(3), JDim(3)}) == 2

    @pytest.mark.parametrize(
        "other", [(JDim, 3), (5, 3), (3, IDim), (IDim, 4), (IDim, 3, 0), [IDim, 3]]
    )
    def test_only_equals_a_matching_two_tuple(self, other):
        assert IDim(3) != other and not IDim(3) == other
        assert other != IDim(3) and not other == IDim(3)
        assert IDim(3) == (IDim, 3)
        assert hash(IDim(3)) == hash((IDim, 3))

    def test_is_immutable(self):
        with pytest.raises(AttributeError):
            IDim(3).value = 4  # type: ignore[misc] # on purpose

    def test_pickles(self):
        for index in (IDim(3), KHalfDim(-1)):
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
        expected = IndexRange(IHalfDim, UnitRange(3, 5))
        assert IHalfDim[3:5] == expected

    @pytest.mark.parametrize("base", [Dimension, common.CartesianDimension, CartesianDimension])
    def test_abstract_dimensions_have_no_ranges(self, base):
        with pytest.raises(TypeError, match="not a dimension"):
            base[0:3]

    def test_compares_hashes_and_pickles(self):
        assert IDim[0:3] == IDim[0:3] and hash(IDim[0:3]) == hash(IDim[0:3])
        assert IDim[0:3] != JDim[0:3] and IDim[0:3] != IDim[0:4]
        assert pickle.loads(pickle.dumps(IDim[0:3])) == IDim[0:3]

    @pytest.mark.parametrize(
        "other",
        [(JDim, UnitRange(0, 3)), (5, 3), (3, IDim), (IDim, IDim), [IDim, UnitRange(0, 3)]],
    )
    def test_only_equals_a_matching_two_tuple(self, other):
        assert IDim[0:3] != other and not IDim[0:3] == other
        assert IDim[0:3] == (IDim, UnitRange(0, 3))
        assert hash(IDim[0:3]) == hash((IDim, UnitRange(0, 3)))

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
            "staggered pair must not appear together",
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


def test_order_dimensions_accepts_a_one_shot_iterable():
    assert common.order_dimensions(iter([JDim, IDim, KDim])) == [IDim, JDim, KDim]


def test_check_dims_reports_a_duplicate_dimension():
    with pytest.raises(ValueError, match="Dimension 'IDim' appears twice") as error:
        common.check_dims([IDim, IDim])
    assert "staggered pair" not in str(error.value)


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


@pytest.mark.parametrize("offset", [0.3, -0.25, 1.25, float("nan"), float("inf")])
def test_cartesian_shift_requires_integer_or_half_integer(offset):
    with pytest.raises(ValueError, match="integer or a half-integer"):
        common.cartesian_shift(IDim, offset)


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


class TestStaggeredPair:
    def test_partner(self):
        assert IDim.staggered is IHalfDim and IHalfDim.staggered is IDim
        assert IDim.staggered is IDim.staggered and IHalfDim.staggered is IHalfDim.staggered
        assert common.is_staggered(IHalfDim) and not common.is_staggered(IDim)
        assert common.flip_staggered(IDim) is IHalfDim
        assert common.flip_staggered(IHalfDim) is IDim
        assert common.as_non_staggered(IHalfDim) is IDim
        assert common.as_non_staggered(IDim) is IDim

    def test_half_shifts(self):
        assert (IDim + 0.5).codomain == IHalfDim
        assert (IHalfDim + 0.5).codomain == IDim

        class UnpairedAxis(CartesianDimension): ...

        with pytest.raises(TypeError, match="not part of a staggered pair"):
            UnpairedAxis + 0.5
        with pytest.raises(TypeError, match="not part of a staggered pair"):
            common.flip_staggered(UnpairedAxis)
        with pytest.raises(TypeError, match="not part of a staggered pair"):
            common.flip_staggered(ECDim)

    def test_pair_members_in_the_class_hierarchy(self):
        assert issubclass(IDim, common.CartesianAxisPoint)
        assert issubclass(IHalfDim, common.CartesianAxisEdge)
        assert issubclass(IDim, common.StaggeredWith)
        assert issubclass(IHalfDim, common.CartesianDimension)
        assert not issubclass(IHalfDim, IDim)

    def test_staggered_is_immutable(self):
        with pytest.raises(AttributeError, match="is immutable"):
            IHalfDim.staggered = IDim
        with pytest.raises(AttributeError, match="is immutable"):
            del IHalfDim.staggered
        assert IHalfDim.staggered is IDim


class TestDimensionDeclaration:
    def test_tag_format(self):
        assert IDim.tag == f"{__name__}:IDim"
        assert KHalfDim.tag == f"{__name__}:KHalfDim"

    @pytest.mark.parametrize(
        "module, qualname",
        [("my-mod", "I"), ("module", "A-B"), ("module", "A·B")],
    )
    def test_an_invalid_tag_is_rejected_at_declaration(self, module, qualname):
        with pytest.raises(TypeError, match="is not a dimension tag"):
            common.DimensionMeta(
                "I", (Dimension,), {"__module__": module, "__qualname__": qualname}
            )

    @pytest.mark.parametrize(
        "declare",
        [
            lambda: types.new_class("I", (Dimension,)),
            lambda: common.DimensionMeta("I", (Dimension,), {"__qualname__": "I"}),
        ],
    )
    def test_a_dimension_requires_a_module(self, declare):
        with pytest.raises(TypeError, match="needs a '__module__'"):
            declare()

    def test_the_metaclass_must_be_exact(self):
        class CustomMeta(common.DimensionMeta): ...

        with pytest.raises(TypeError, match="must have exactly the metaclass 'DimensionMeta'"):
            CustomMeta("I", (Dimension,), {"__module__": __name__, "__qualname__": "I"})

    def test_a_nested_dimension_is_tagged_by_its_qualified_name(self):
        assert Outer.Inner.tag == f"{__name__}:Outer.Inner"
        assert str(Outer.Inner) == "Outer.Inner[horizontal]"
        assert Outer.Inner.__name__ == "Inner"

    def test_a_nested_dimension_equals_its_synthesized_class(self):
        name = _fresh_name()
        synthesized = common.get_dimension(f"{__name__}:{name}.Inner", "horizontal")
        assert synthesized.__name__ == "Inner" and synthesized.__qualname__ == f"{name}.Inner"
        outer = _declare("class {name}:\n    class Inner(Dimension): ...", name)
        assert outer.Inner == synthesized and outer.Inner is not synthesized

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
        for dim in (IDim, IHalfDim, ECDim):
            assert copy.copy(dim) is dim and copy.deepcopy(dim) is dim

    def test_is_cartesian_axis(self):
        assert common.is_cartesian_axis(IDim)
        assert common.is_cartesian_axis(KHalfDim)
        assert not common.is_cartesian_axis(V2E)

    def test_a_cartesian_axis_is_not_local(self):
        with pytest.raises(TypeError, match="cannot have kind 'local'"):
            exec(
                "class LocalAxis(CartesianDimension, kind=DimensionKind.LOCAL): ...",
                {"CartesianDimension": CartesianDimension, "DimensionKind": common.DimensionKind},
            )

    def test_a_function_local_dimension(self):
        class Local(CartesianDimension): ...

        assert Local.__module__ == __name__
        assert Local.__qualname__.endswith("test_a_function_local_dimension.<locals>.Local")
        made = common.get_dimension(*Local.as_tuple())
        assert made == Local and made is not Local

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
        with pytest.raises(TypeError, match=r"declares '__classcell__': the body"):
            _redeclare(f"class Redeclared(CartesianDimension):\n    {body}")

    def test_body_may_have_a_docstring_and_the_kind(self):
        dim = _redeclare(
            "class Redeclared(CartesianDimension):\n"
            "    'A documented dimension.'\n"
            "    kind = DimensionKind.VERTICAL\n"
        )
        assert dim.kind is common.DimensionKind.VERTICAL
        assert dim.__doc__ == "A documented dimension."

    def test_kind_is_normalized_and_immutable(self):
        dim = _redeclare("class Redeclared(Dimension, kind='local'): ...")
        assert dim.kind is common.DimensionKind.LOCAL
        with pytest.raises(ValueError, match="not a valid DimensionKind"):
            _redeclare("class Redeclared(Dimension, kind='diagonal'): ...")
        with pytest.raises(AttributeError, match="is immutable"):
            dim.kind = common.DimensionKind.VERTICAL
        with pytest.raises(AttributeError, match="is immutable"):
            del dim.kind
        assert dim.kind is common.DimensionKind.LOCAL

    @pytest.mark.parametrize("name", ["kind", "__module__", "__qualname__", "__name__", "other"])
    def test_all_attributes_are_immutable(self, name):
        dim = _redeclare("class Redeclared(Dimension, kind='vertical'): ...")
        tag = dim.tag
        with pytest.raises(AttributeError, match="is immutable"):
            setattr(dim, name, "other")
        with pytest.raises(AttributeError, match="is immutable"):
            delattr(dim, name)
        assert dim.tag == tag and "Redeclared" in repr(dim)

    @pytest.mark.parametrize(
        "bases",
        [
            "IDim",
            "Mixin, Dimension",
            "StaggeredWith",
            "CartesianAxisPoint, CartesianDimension",
        ],
    )
    def test_must_subclass_one_abstract_dimension(self, bases):
        with pytest.raises(TypeError, match=r"must subclass exactly one"):
            _redeclare(f"class Mixin: ...\nclass Redeclared({bases}): ...")

    @pytest.mark.parametrize("base", _ABSTRACT_DIMENSIONS)
    def test_abstract_dimensions_are_not_dimensions(self, base):
        with pytest.raises(TypeError, match="not a dimension"):
            common.dimensions.check_dimension(base)
        with pytest.raises(TypeError, match="not a dimension"):
            base.as_tuple()

    @pytest.mark.parametrize("base", _ABSTRACT_DIMENSIONS)
    def test_abstract_dimensions_print_as_classes(self, base):
        assert str(base) == repr(base) == f"<class '{base.__module__}.{base.__qualname__}'>"

    def test_abstract_dimensions_keep_class_equality_and_hashing(self):
        for base in _ABSTRACT_DIMENSIONS:
            assert base == base and not base != base
            assert hash(base) == type.__hash__(base)
        assert Dimension != CartesianDimension

    @pytest.mark.parametrize("base", _ABSTRACT_DIMENSIONS)
    def test_abstract_dimensions_are_not_dimension_types(self, base):
        from gt4py.next.type_system import type_specifications as ts

        with pytest.raises(TypeError, match="not a dimension"):
            ts.DimensionType(dim=base)

    @pytest.mark.parametrize("base", _ABSTRACT_DIMENSIONS)
    def test_abstract_dimensions_are_fingerprinted_in_annotations(self, base):
        from gt4py.next import fingerprinting

        # e.g. in an annotation of a fingerprinted function
        assert fingerprinting.strict_fingerprinter(base)
        assert fingerprinting.strict_fingerprinter(type[base])
        assert fingerprinting.strict_fingerprinter(list[type[base]])

    @pytest.mark.parametrize("base", _ABSTRACT_DIMENSIONS)
    def test_abstract_dimensions_pickle_by_reference(self, base):
        assert pickle.loads(pickle.dumps(base)) is base

    def test_an_abstract_dimension_has_no_index_arithmetic(self):
        with pytest.raises(TypeError, match="not a Cartesian axis"):
            CartesianDimension + 1

    @pytest.mark.parametrize("base", _ABSTRACT_DIMENSIONS)
    @pytest.mark.parametrize("name", ["tag", "cartesian", "staggered_dim_name"])
    def test_abstract_dimensions_have_no_dimension_attributes(self, base, name):
        assert not hasattr(base, name)

    def test_the_abstract_staggered_class_has_no_staggered_dimension(self):
        with pytest.raises(AttributeError):
            common.StaggeredWith.staggered
        assert not hasattr(common.StaggeredWith, "staggered")

    @pytest.mark.parametrize("base", _ABSTRACT_DIMENSIONS)
    def test_abstract_dimensions_are_immutable(self, base):
        with pytest.raises(AttributeError, match="is immutable"):
            base.kind = DimensionKind.HORIZONTAL
        with pytest.raises(AttributeError, match="is immutable"):
            del base.kind

    def test_abstract_dimensions_support_introspection(self):
        assert inspect.getmembers(common.StaggeredWith)
        assert typing.get_type_hints(common.StaggeredWith)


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
        "CartesianDimension": common.CartesianDimension,
        "StaggeredWith": common.StaggeredWith,
        "CartesianAxisPoint": CartesianAxisPoint,
        "CartesianAxisEdge": CartesianAxisEdge,
        "IDim": IDim,
        "IHalfDim": IHalfDim,
    }
    exec(source.replace("{name}", name), namespace)
    return namespace[name]


def _redeclare(
    source: str = "class Redeclared(CartesianDimension): ...", **names: object
) -> type[common.Dimension]:
    """Run the declaration of `Redeclared` again, as a re-run notebook cell would."""
    return _declare(source, "Redeclared", **names)


def _fresh_name() -> str:
    return f"Fresh_{uuid.uuid4().hex}"


def _fresh_tag() -> str:
    return f"{__name__}:{_fresh_name()}"


class TestStaggeredPairDeclaration:
    def test_point_declared_first(self):
        class Point(CartesianAxisPoint["Edge"]): ...

        class Edge(CartesianAxisEdge[Point]): ...

        assert Point.staggered == Edge and Edge.staggered == Point
        assert Point.staggered.staggered == Point and Edge.staggered.staggered == Edge

    def test_edge_declared_first(self):
        class Edge(CartesianAxisEdge["Point"]): ...

        class Point(CartesianAxisPoint[Edge]): ...

        assert Point.staggered == Edge and Edge.staggered == Point
        assert common.get_dimension(*Edge.as_tuple()) == Edge
        assert common.get_dimension(*Point.as_tuple()) == Point

    def test_both_pair_members_named_by_strings(self):
        class Point(CartesianAxisPoint["Edge"]): ...

        class Edge(CartesianAxisEdge["Point"]): ...

        assert Point.staggered == Edge and Edge.staggered == Point
        assert Point.staggered_dim_name == "Edge" and Edge.staggered_dim_name == "Point"

    def test_a_dimension_cannot_name_itself_as_staggered(self):
        with pytest.raises(TypeError, match="cannot name itself"):
            _declare("class Self(CartesianAxisPoint['Self']): ...", "Self")

    def test_a_string_staggered_must_match_the_loaded_class(self, monkeypatch):
        name = _fresh_name()
        edge = _declare(
            f"class {name}(CartesianAxisEdge['Point'], kind=DimensionKind.VERTICAL): ...", name
        )
        monkeypatch.setattr(sys.modules[__name__], name, edge, raising=False)
        point = _declare(f"class Point(CartesianAxisPoint['{name}']): ...", "Point")

        with pytest.raises(TypeError, match="must name each other and have the same kind") as error:
            point.staggered
        assert edge.tag in str(error.value)
        assert DimensionKind.VERTICAL.value in str(error.value)

    def test_string_staggered_not_found_then_not_a_dimension(self, monkeypatch):
        name = _fresh_name()
        point = _declare(f"class Point(CartesianAxisPoint['{name}']): ...", "Point")
        staggered = point.staggered
        assert staggered.tag == f"{__name__}:{name}"
        assert staggered.kind is common.DimensionKind.HORIZONTAL
        monkeypatch.setattr(sys.modules[__name__], name, 5, raising=False)
        with pytest.raises(TypeError, match="must name each other and have the same kind"):
            point.staggered

    def test_redeclared_string_staggered_with_another_kind(self, monkeypatch):
        name = _fresh_name()
        edge = _declare(f"class {name}(CartesianAxisEdge['Point']): ...", name)
        monkeypatch.setattr(sys.modules[__name__], name, edge, raising=False)
        point = _declare(f"class Point(CartesianAxisPoint['{name}']): ...", "Point")
        assert point.staggered is edge
        edge = _declare(
            f"class {name}(CartesianAxisEdge['Point'], kind=DimensionKind.VERTICAL): ...", name
        )
        monkeypatch.setattr(sys.modules[__name__], name, edge, raising=False)
        with pytest.raises(TypeError, match="must name each other and have the same kind"):
            point.staggered

    def test_staggered_must_be_the_opposite_pair_member(self):
        class OtherPoint(CartesianAxisPoint["Point"]): ...

        with pytest.raises(TypeError, match="CartesianAxisEdge"):

            class Point(CartesianAxisPoint[OtherPoint]): ...

    def test_staggered_must_be_in_the_same_module(self):
        edge = _declare("class E(CartesianAxisEdge['P']): ...", "E", module="other.module")
        with pytest.raises(TypeError, match="must be declared in the same module"):
            _declare("class P(CartesianAxisPoint[E]): ...", "P", E=edge)

    def test_staggered_must_have_the_same_kind(self):
        with pytest.raises(TypeError, match="must have the same kind"):
            _declare(
                "class E(CartesianAxisEdge['P'], kind=DimensionKind.VERTICAL): ...\n"
                "class P(CartesianAxisPoint[E]): ...",
                "P",
            )

    def test_staggered_must_name_this_dimension(self):
        with pytest.raises(TypeError, match="not 'P'"):
            _declare(
                "class E(CartesianAxisEdge['Q']): ...\nclass P(CartesianAxisPoint[E]): ...", "P"
            )

    @pytest.mark.parametrize("arg_name", ["", "a.b", "1bad identifier"])
    def test_staggered_name_must_be_one_identifier(self, arg_name):
        with pytest.raises(TypeError, match="exactly one identifier"):
            _declare("class P(CartesianAxisPoint[arg_name]): ...", "P", arg_name=arg_name)

    def test_staggered_declaration_has_one_type_argument(self):
        with pytest.raises(TypeError, match="exactly one identifier"):
            _declare("class P(CartesianAxisPoint['A', 'B']): ...", "P")


class TestDimensionEquality:
    def test_a_mesh_location_is_not_the_cartesian_axis_of_the_same_name(self):
        source = "class Redeclared(Dimension): ..."
        first, other = _redeclare(), _redeclare(source)
        assert first != other and first.tag == other.tag
        assert _redeclare() == first and _redeclare(source) == other

    def test_a_different_name_is_a_different_dimension(self):
        assert IDim != JDim and not IDim == JDim
        assert IDim != IHalfDim

    def test_redeclarations_compare_and_hash_by_value(self):
        first, second = _redeclare(), _redeclare()
        assert first is not second
        assert first == second and not first != second
        assert hash(first) == hash(second)
        assert len({first, second}) == 1 and {first: 1}[second] == 1

    def test_a_dimension_does_not_equal_a_non_dimension(self):
        assert IDim != object() and not IDim == object()


class TestDimDataTuple:
    """The dimension id (`as_tuple()`) and `get_dimension`, which rebuilds a class from it."""

    def test_staggered_pair_values(self):
        assert IDim.as_tuple() == (
            IDim.tag,
            DimensionKind.HORIZONTAL,
            common.CartesianAxis.POINT,
            "IHalfDim",
        )
        assert IHalfDim.as_tuple() == (
            IHalfDim.tag,
            DimensionKind.HORIZONTAL,
            common.CartesianAxis.EDGE,
            "IDim",
        )

    @pytest.mark.parametrize("dim", [IDim, KDim, ECDim, V2E, Outer.Inner, KHalfDim])
    def test_round_trip(self, dim):
        key = dim.as_tuple()
        assert common.get_dimension(*key) is dim

    def test_a_staggered_partner_bound_to_none_is_another_object(self, monkeypatch):
        module_name = f"dimensions_{uuid.uuid4().hex}"
        module = types.ModuleType(module_name)
        point = _declare(
            "class Point(CartesianAxisPoint['Edge']): ...", "Point", module=module_name
        )
        module.Point = point
        module.Edge = None
        monkeypatch.setitem(sys.modules, module_name, module)

        with pytest.raises(TypeError, match="is not a dimension"):
            point.staggered

    def test_lookup_does_not_run_dynamic_attribute_access(self, monkeypatch):
        module_name = f"dimensions_{uuid.uuid4().hex}"
        module = types.ModuleType(module_name)

        def fail_lookup(name):
            raise AssertionError(f"dynamic lookup ran for {name}")

        module.__getattr__ = fail_lookup
        monkeypatch.setitem(sys.modules, module_name, module)

        made = common.get_dimension(
            f"{module_name}:Missing", "horizontal", common.CartesianAxis.AXIS
        )
        assert made.tag == f"{module_name}:Missing"

    def test_check_dimension_rejects_what_is_not_a_dimension(self):
        with pytest.raises(TypeError, match="Expected a dimension"):
            common.dimensions.check_dimension(IDim(3))
        with pytest.raises(TypeError, match="not a dimension"):
            common.dimensions.check_dimension(Dimension)

    def test_an_abstract_dimension_has_no_data_tuple(self):
        with pytest.raises(TypeError, match="not a dimension"):
            Dimension.as_tuple()

    def test_a_string_kind_is_coerced_to_the_enum(self):
        assert common.get_dimension(ECDim.tag, "horizontal") is ECDim

    def test_a_stale_loaded_class_is_not_returned(self, monkeypatch):
        name = _fresh_name()
        vertical = _declare(
            "class {name}(CartesianDimension, kind=DimensionKind.VERTICAL): ...", name
        )
        horizontal = _declare("class {name}(CartesianDimension): ...", name)
        monkeypatch.setattr(sys.modules[__name__], name, horizontal, raising=False)

        loaded = common.get_dimension(*vertical.as_tuple())
        assert loaded == vertical and loaded is not horizontal
        assert loaded.kind is common.DimensionKind.VERTICAL

    def test_get_dimension_validates_the_kind(self):
        with pytest.raises(ValueError, match="not a valid DimensionKind"):
            common.get_dimension(IDim.tag, "sideways", cartesian=common.CartesianAxis.AXIS)
        with pytest.raises(TypeError, match="cannot have kind 'local'"):
            common.get_dimension(_fresh_tag(), "local", cartesian=common.CartesianAxis.AXIS)

    def test_get_dimension_validates_the_types(self):
        with pytest.raises(ValueError, match="is not a valid CartesianAxis"):
            common.get_dimension(IDim.tag, "horizontal", cartesian="cartesian_axis")
        with pytest.raises(TypeError, match="must be a 'str'"):
            common.get_dimension(None, "horizontal")

    @pytest.mark.parametrize(
        "value",
        [
            ("pkg:K", "horizontal", common.CartesianAxis.POINT, None),
            ("pkg:K", "horizontal", common.CartesianAxis.AXIS, "KHalf"),
            ("pkg:K", "horizontal", None, "KHalf"),
        ],
    )
    def test_cartesian_and_staggered_must_be_consistent(self, value):
        with pytest.raises(ValueError):
            common.get_dimension(*value)

    @pytest.mark.parametrize("staggered_name", ["", "A.B", "1bad"])
    def test_staggered_identifier(self, staggered_name):
        with pytest.raises(ValueError, match="valid identifier for a staggered dimension"):
            common.get_dimension("pkg:K", "horizontal", 0, staggered_name)

    @pytest.mark.parametrize(
        "tag",
        [
            "IDim",
            ":IDim",
            "mod:",
            "a:b:c",
            "mod:A.",
            "mod:.A",
            "mod:A..B",
            "a:b[c]",
            "a b:c d",
            "mod:bad-name",
        ],
    )
    def test_get_dimension_validates_the_tag(self, tag):
        with pytest.raises(ValueError, match="is not a dimension tag"):
            common.get_dimension(tag, "horizontal")


class TestDimensionPickling:
    """Dimensions pickle by their id, so that the class need not be importable where it is loaded."""

    @pytest.mark.parametrize("dim", [IDim, IHalfDim, V2E, Outer.Inner])
    def test_loaded_by_value(self, dim):
        assert pickle.loads(pickle.dumps(dim)) is dim

    def test_only_the_loader_is_referenced_by_name(self):
        data = pickle.dumps(KHalfDim)
        assert __name__.encode() in data  # the tag is a string in the stream...
        found = []

        class _Globals(pickle.Unpickler):
            def find_class(self, module, name):
                found.append((module, name))
                return super().find_class(module, name)

        assert _Globals(io.BytesIO(data)).load() is KHalfDim
        # ...and only the loader is referenced by name: no class, and no nested reduction
        assert found == [("gt4py.next.common.dimensions", "get_dimension")]

    def test_a_class_that_is_not_an_attribute_of_its_module(self):
        dim = _redeclare()
        assert not hasattr(sys.modules[__name__], "Redeclared")
        loaded = pickle.loads(pickle.dumps(dim))
        assert loaded == dim and loaded is not dim

    def test_a_function_local_pair_is_synthesized(self):
        class LocalHalf(CartesianAxisEdge["Local"]): ...

        class Local(CartesianAxisPoint[LocalHalf]): ...

        for dim in (Local, LocalHalf):
            first = pickle.loads(pickle.dumps(dim))
            second = pickle.loads(pickle.dumps(dim))
            assert first == dim == second
            assert first is not dim and second is not dim and second is not first
            assert hash(first) == hash(dim)
            assert first.staggered == dim.staggered == second.staggered
            assert "<locals>" in first.tag

    def test_in_a_field(self):
        for dim in (IDim, IHalfDim, _redeclare()):
            field = gtx.as_field([dim], np.arange(3.0))
            assert pickle.loads(pickle.dumps(field)).domain.dims == (dim,)

    def test_pair_loaded_in_another_process(self):
        class LocalHalf(CartesianAxisEdge["Local"]): ...

        class Local(CartesianAxisPoint[LocalHalf]): ...

        data = pickle.dumps((Local, LocalHalf, Local))
        script = (
            "import pickle, sys\n"
            "from gt4py.next import common\n"
            "point, edge, again = pickle.loads(sys.stdin.buffer.read())\n"
            "assert again == point and hash(again) == hash(point)\n"
            "assert point.staggered == edge and edge.staggered == point\n"
            "assert pickle.loads(pickle.dumps(edge)) == edge\n"
            "print(repr(edge), common.is_cartesian_axis(edge))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], input=data, capture_output=True, timeout=300
        )
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == f"{LocalHalf!r} True"


class TestDimensionRedeclaration:
    """A redeclaration is a distinct class with its own declaration data."""

    def test_redeclarations_keep_their_own_docstrings(self):
        name = _fresh_name()
        first = _declare("class {name}(Dimension):\n    'The first one.'", name)
        second = _declare("class {name}(Dimension):\n    'The second one.'", name)
        assert first == second and first is not second
        assert first.__doc__ == "The first one." and second.__doc__ == "The second one."

    def test_a_different_kind_is_a_different_dimension(self):
        name = _fresh_name()
        horizontal = _declare("class {name}(CartesianDimension): ...", name)
        vertical = _declare(
            "class {name}(CartesianDimension, kind=DimensionKind.VERTICAL): ...", name
        )
        assert vertical != horizontal and vertical.tag == horizontal.tag
        assert _declare("class {name}(CartesianDimension): ...", name) == horizontal

    def test_one_pair_member_redeclared(self):
        class Point(CartesianAxisPoint["Edge"]): ...

        class Edge(CartesianAxisEdge[Point]): ...

        old_point, old_edge = Point, Edge

        class Edge(CartesianAxisEdge[old_point]): ...

        assert Edge == old_edge and Edge is not old_edge
        assert Point is old_point
        assert Point.staggered == Edge and Edge.staggered == old_point

    def test_both_pair_members_redeclared(self):
        def declare(kind):
            class Half(CartesianAxisEdge["Axis"], kind=kind): ...

            class Axis(CartesianAxisPoint[Half], kind=kind): ...

            return Axis, Half

        first = declare(DimensionKind.HORIZONTAL)
        second = declare(DimensionKind.HORIZONTAL)
        for old, new in zip(first, second, strict=True):
            assert new == old and new is not old
            assert new.staggered == old.staggered
            assert hash(new) == hash(old)
            assert new.staggered.staggered == new
        assert second[0].staggered is not first[0].staggered

        changed = declare(DimensionKind.VERTICAL)
        for old, new in zip(first, changed, strict=True):
            assert new != old and new.tag == old.tag
            assert new.staggered != old.staggered
            assert new.staggered.staggered == new

    def test_synthesized_then_declared(self):
        name = _fresh_name()
        tag, kind = f"{__name__}:{name}", common.DimensionKind.VERTICAL
        synthesized = common.get_dimension(tag, kind, cartesian=common.CartesianAxis.AXIS)
        other = common.get_dimension(tag, kind, cartesian=common.CartesianAxis.AXIS)
        assert other == synthesized and other is not synthesized
        declared = _declare(
            "class {name}(CartesianDimension, kind=DimensionKind.VERTICAL):\n    'Declared.'", name
        )
        assert declared == synthesized and declared is not synthesized
        assert synthesized.__doc__ is None and declared.__doc__ == "Declared."

    @pytest.mark.parametrize("first", ["declared", "synthesized"])
    def test_a_spawn_worker_main_is_the_main_module(self, first):
        name = _fresh_name()
        if first == "declared":
            dim = _declare("class {name}(CartesianDimension): ...", name, module="__main__")
        else:
            dim = common.get_dimension(
                f"__main__:{name}", "horizontal", cartesian=common.CartesianAxis.AXIS
            )
        worker = _declare("class {name}(CartesianDimension): ...", name, module="__mp_main__")
        assert worker == dim and worker is not dim
        assert worker.__module__ == dim.__module__ == "__main__"


class TestCartesianDimension:
    def test_axis_levels(self):
        assert issubclass(IDim, common.CartesianDimension)
        assert isinstance(common.CartesianDimension, common.CartesianDimensionMeta)
        assert issubclass(common.CartesianDimension, Dimension)
        assert not issubclass(ECDim, common.CartesianDimension)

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


def test_a_dimension_fingerprint_includes_its_id():
    # A dimension redeclared with another id (e.g. in a re-run notebook cell) must not reuse
    # cached stages or artifacts.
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


@pytest.mark.parametrize(
    "base",
    _ABSTRACT_DIMENSIONS,
)
def test_abstract_dimension_makes_no_index(base):
    with pytest.raises(TypeError, match="is a base class for declaring dimensions"):
        base(3)
