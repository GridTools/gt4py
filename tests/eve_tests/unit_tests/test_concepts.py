# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import re

import pytest

from gt4py import eve

from .. import definitions


def test_symbol_types():
    from gt4py.eve.concepts import SymbolName

    assert SymbolName("valid_name_01A") == "valid_name_01A"
    assert SymbolName("valid_name_01A") == "valid_name_01A"
    with pytest.raises(ValueError, match="does not satisfies RE constraint"):
        SymbolName("$name_01A")
    with pytest.raises(ValueError, match="does not satisfies RE constraint"):
        SymbolName("0name_01A")
    with pytest.raises(ValueError, match="does not satisfies RE constraint"):
        SymbolName("name_01A ")

    class LettersOnlySymbol(SymbolName, regex=re.compile(r"[a-zA-Z]+$")):
        __slots__ = ()

    assert LettersOnlySymbol("validNAME") == "validNAME"
    with pytest.raises(ValueError, match="does not satisfies RE constraint"):
        LettersOnlySymbol("name_a")
    with pytest.raises(ValueError, match="does not satisfies RE constraint"):
        LettersOnlySymbol("name01")


class TestSourceLocation:
    def test_valid_position(self):
        eve.concepts.SourceLocation(line=1, column=1, filename="source.py")

    def test_invalid_position(self):
        with pytest.raises(ValueError, match="column"):
            eve.concepts.SourceLocation(line=1, column=-1, filename="source.py")

    def test_str(self):
        loc = eve.concepts.SourceLocation(line=1, column=1, filename="dir/source.py")
        assert str(loc) == "<dir/source.py:1:1>"

        loc = eve.concepts.SourceLocation(line=1, column=1, filename="dir/source.py", end_line=2)
        assert str(loc) == "<dir/source.py:1:1 to 2>"

        loc = eve.concepts.SourceLocation(
            line=1, column=1, filename="dir/source.py", end_line=2, end_column=2
        )
        assert str(loc) == "<dir/source.py:1:1 to 2:2>"


class TestSourceLocationGroup:
    def test_valid_locations(self):
        loc1 = eve.concepts.SourceLocation(line=1, column=1, filename="source1.py")
        loc2 = eve.concepts.SourceLocation(line=2, column=2, filename="source2.py")
        eve.concepts.SourceLocationGroup(loc1)
        eve.concepts.SourceLocationGroup(loc1, loc2)
        eve.concepts.SourceLocationGroup(loc1, loc1, loc2, loc2, context="test context")

    def test_invalid_locations(self):
        with pytest.raises(ValueError):
            eve.concepts.SourceLocationGroup()
        loc1 = eve.concepts.SourceLocation(line=1, column=1, filename="source.py")
        with pytest.raises(TypeError):
            eve.concepts.SourceLocationGroup(loc1, "loc2")

    def test_str(self):
        loc1 = eve.concepts.SourceLocation(line=1, column=1, filename="source1.py")
        loc2 = eve.concepts.SourceLocation(line=2, column=2, filename="source2.py")
        loc = eve.concepts.SourceLocationGroup(loc1, loc2, context="some context")
        assert str(loc) == "<#some context#[<source1.py:1:1>, <source2.py:2:2>]>"


class TestNode:
    def test_validation(self, invalid_sample_node_maker):
        with pytest.raises((TypeError, ValueError)):
            invalid_sample_node_maker()

    def test_unique_id(self, sample_node_maker):
        node_a = sample_node_maker()
        node_b = sample_node_maker()
        node_c = sample_node_maker()

        assert id(node_a) != id(node_b) != id(node_c)

    def test_annex(self, sample_node):
        assert isinstance(sample_node.annex, eve.utils.Namespace)

        sample_node.annex.an_int = 32
        assert sample_node.annex.an_int == 32

        sample_node.annex.an_int = -32
        assert sample_node.annex.an_int == -32

        sample_node.annex.a_str = "foo"
        assert sample_node.annex.a_str == "foo"

        assert set(sample_node.annex.keys()) >= {"an_int", "a_str"}

    def test_nested_tuple_of_nodes_field(self):
        # A node holding an arbitrarily nested tuple of other nodes (e.g. the targets of
        # a tuple comprehension) is annotated with the recursive 'NestedTuple' alias.
        class Target(eve.Node):
            name: str

        class Parent(eve.Node):
            targets: eve.xtyping.NestedTuple[Target]

        node = Parent(targets=(Target(name="a"), (Target(name="b"), (Target(name="c"),))))

        assert [target.name for target in eve.walk_values(node).if_isinstance(Target)] == [
            "a",
            "b",
            "c",
        ]

        with pytest.raises((TypeError, ValueError)):
            Parent(targets=(Target(name="a"), ("b",)))

    def test_children(self, sample_node):
        children_names = set(name for name, _ in sample_node.iter_children_items())

        assert not any(name.endswith("__") for name in children_names)
        assert not any(name.endswith("_") for name in children_names)

        assert all(
            node1 is node2
            for (name, node1), node2 in zip(
                sample_node.iter_children_items(), sample_node.iter_children_values()
            )
        )

    def test_node_cannot_be_strict_frozen(self):
        class StrictModel(eve.datamodels.DataModel, frozen="strict"):
            value: int

        with pytest.raises(eve.exceptions.EveTypeError, match="cannot be"):

            class StrictNode(eve.Node, frozen="strict"):
                value: int

        with pytest.raises(eve.exceptions.EveTypeError, match="cannot be"):

            class StrictModelNode(StrictModel, eve.Node):
                other: int

        with pytest.raises(eve.exceptions.EveTypeError, match="cannot be"):

            class NodeStrictModel(eve.Node, StrictModel):
                other: int


class TestNodeInstanceChecks:
    # `Node` uses a metaclass that answers `isinstance()`/`issubclass()` nominally, i.e. like
    #  `type`, instead of the `Protocol` metaclass it inherits from `trees.Tree`.

    def test_instances_and_subclasses(self):
        class Base(eve.Node):
            value: int

        class Derived(Base):
            pass

        assert isinstance(Base(value=1), Base)
        assert isinstance(Derived(value=1), Base)
        assert not isinstance(Base(value=1), Derived)
        assert issubclass(Derived, Base)
        assert issubclass(Base, eve.Node)

    def test_structural_tree_is_not_a_node(self):
        class StructuralTree:
            def iter_children_values(self):
                return iter(())

            def iter_children_items(self):
                return iter(())

        assert not isinstance(StructuralTree(), eve.Node)
        assert not issubclass(StructuralTree, eve.Node)

    def test_node_is_not_an_abc(self):
        # Nothing can be made a `Node` after the fact: the class is not an ABC, so there is no
        #  `register()` and `isinstance()` answers the nominal question, at `type`'s speed.
        assert not hasattr(eve.Node, "register")
        assert type(eve.Node).__instancecheck__ is type.__instancecheck__

    def test_nodes_are_still_trees(self, sample_node: eve.Node):
        from gt4py.eve import trees

        assert isinstance(sample_node, trees.TreeLike)
        assert [id(node) for node in trees.pre_walk_values(sample_node)]
