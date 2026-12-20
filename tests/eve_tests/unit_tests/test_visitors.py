# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pytest

from gt4py import eve

from .. import definitions


def test_annex_preservation(compound_node: eve.Node):
    compound_node.annex.foo = 1
    compound_node.annex.bar = None  # None is easily forgotten so test seperately
    compound_node.annex.baz = 2

    class SampleTranslator(eve.NodeTranslator):
        PRESERVED_ANNEX_ATTRS = ("foo", "bar")

    translated_node = SampleTranslator().visit(compound_node)

    assert translated_node.annex.foo == 1
    assert translated_node.annex.bar is None
    assert not hasattr(translated_node.annex, "baz")


def test_annex_preservation_translated_node(compound_node: eve.Node):
    compound_node.annex.foo = 1
    compound_node.annex.baz = 2

    class SampleTranslator(eve.NodeTranslator):
        PRESERVED_ANNEX_ATTRS = ("foo",)

        def visit_Node(self, node: eve.Node):
            # just return an empty node, we care about the annex only anyway
            return eve.Node()

    translated_node = SampleTranslator().visit(compound_node)

    assert translated_node.annex.foo == 1
    assert not hasattr(translated_node.annex, "baz")


def test_annex_preservation_translated_node_overwritten(compound_node: eve.Node):
    compound_node.annex.foo = "1+1"

    class SampleTranslator(eve.NodeTranslator):
        PRESERVED_ANNEX_ATTRS = ("foo",)

        def visit_Node(self, node: eve.Node):
            # just return an empty node, we care about the annex only anyway
            new_node = eve.Node()
            # the annex value is different, but considered equivalent by this pass
            new_node.annex.foo = "2"
            return new_node

    translated_node = SampleTranslator().visit(compound_node)

    assert translated_node.annex.foo == "2"


def test_immutable_leaves_are_shared(simple_node_with_collections: eve.Node):
    """`NodeTranslator` copies what a pass may mutate; immutable leaves are passed through."""
    translated_node = eve.NodeTranslator().visit(simple_node_with_collections)

    assert translated_node is not simple_node_with_collections
    assert translated_node == simple_node_with_collections
    assert translated_node.loc is simple_node_with_collections.loc
    assert translated_node.int_list is not simple_node_with_collections.int_list
    assert translated_node.str_set is not simple_node_with_collections.str_set
    assert translated_node.str_to_int_dict is not simple_node_with_collections.str_to_int_dict


class Leaves(eve.Node):
    string: str
    symbol: eve.SymbolName
    enum_value: definitions.StrKind
    location: eve.SourceLocation
    locations: eve.SourceLocationGroup


def test_immutable_leaf_types_are_shared():

    node = Leaves(
        string="value",
        symbol=eve.SymbolName("name"),
        enum_value=definitions.StrKind.FOO,
        location=(location := eve.SourceLocation(line=1, column=1, filename="source.py")),
        locations=eve.SourceLocationGroup(location),
    )

    translated_node = eve.NodeTranslator().visit(node)

    assert translated_node == node
    for name, value in node.iter_children_items():
        assert getattr(translated_node, str(name)) is value


def make_leaves() -> Leaves:
    location = eve.SourceLocation(line=1, column=1, filename="source.py")
    return Leaves(
        string="value",
        symbol=eve.SymbolName("name"),
        enum_value=definitions.StrKind.FOO,
        location=location,
        locations=eve.SourceLocationGroup(location),
    )


def test_leaf_visitor_methods_are_dispatched():
    node = make_leaves()

    class Collector(eve.NodeVisitor):
        def __init__(self):
            self.collected = []

        def visit_SymbolName(self, value):
            self.collected.append(value)

        def visit_StrKind(self, value):
            self.collected.append(value)

    for _ in range(2):
        collector = Collector()
        collector.visit([node])
        assert collector.collected == [node.symbol, node.enum_value]

    class Renamer(eve.NodeTranslator):
        def visit_SymbolName(self, value):
            return eve.SymbolName("new_name")

    for _ in range(2):
        assert Renamer().visit(node).symbol == "new_name"


@pytest.mark.parametrize("base", [eve.NodeVisitor, eve.NodeTranslator])
def test_leaves_without_visitor_method_are_not_dispatched(base):
    node = make_leaves()

    class Recorder(base):
        def __init__(self):
            self.visited = []

        def visit(self, node, **kwargs):
            self.visited.append(node)
            return super().visit(node, **kwargs)

        def visit_SymbolName(self, value):
            return value

    Recorder().visit(node)
    recorder = Recorder()
    result = recorder.visit(node)

    assert recorder.visited == [node, node.symbol]
    assert result == (node if base is eve.NodeTranslator else None)


class MutableLeaf:
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, MutableLeaf) and self.value == other.value


class NodeWithMutableLeaf(eve.Node):
    leaf: MutableLeaf


def test_mutable_leaves_are_copied():
    node = NodeWithMutableLeaf(leaf=MutableLeaf([1]))

    for _ in range(2):
        translated_node = eve.NodeTranslator().visit(node)

        assert translated_node.leaf == node.leaf
        assert translated_node.leaf is not node.leaf


class StrictLeaf(eve.datamodels.DataModel, frozen="strict"):
    value: tuple[int, ...]


class DerivedStrictLeaf(StrictLeaf):
    other: int = 0


class FrozenLeaf(eve.datamodels.DataModel, frozen=True):
    value: list[int]


class NodeWithModelLeaves(eve.Node):
    strict: StrictLeaf
    derived: DerivedStrictLeaf
    frozen: FrozenLeaf
    strict_items: list[StrictLeaf]


def test_strict_frozen_datamodel_leaves_are_shared():
    node = NodeWithModelLeaves(
        strict=StrictLeaf(value=(1,)),
        derived=DerivedStrictLeaf(value=(2,), other=3),
        frozen=FrozenLeaf(value=[3]),
        strict_items=[StrictLeaf(value=(4,))],
    )

    for _ in range(2):  # the second visit exercises the visitor method cache
        translated_node = eve.NodeTranslator().visit(node)

        assert translated_node is not node
        assert translated_node.strict is node.strict
        assert translated_node.derived is node.derived
        assert translated_node.strict_items[0] is node.strict_items[0]
        assert translated_node.frozen == node.frozen
        assert translated_node.frozen is not node.frozen
        assert translated_node.frozen.value is not node.frozen.value


def test_strict_frozen_datamodel_visitor_method_is_used():
    class Translator(eve.NodeTranslator):
        def visit_StrictLeaf(self, node: StrictLeaf):
            return StrictLeaf(value=(*node.value, 0))

    node = NodeWithModelLeaves(
        strict=StrictLeaf(value=(1,)),
        derived=DerivedStrictLeaf(value=(2,), other=3),
        frozen=FrozenLeaf(value=[3]),
        strict_items=[StrictLeaf(value=(4,))],
    )

    for _ in range(2):
        translated_node = Translator().visit(node)
        assert translated_node.strict.value == (1, 0)
        assert translated_node.strict_items[0].value == (4, 0)
        assert translated_node.derived is node.derived


def test_strict_frozen_datamodel_leaves_are_dispatched_to_visitor_methods():
    class Collector(eve.NodeVisitor):
        def __init__(self):
            self.values = []

        def visit_StrictLeaf(self, node: StrictLeaf):
            self.values.append(node.value)

    node = NodeWithModelLeaves(
        strict=StrictLeaf(value=(1,)),
        derived=DerivedStrictLeaf(value=(2,), other=3),
        frozen=FrozenLeaf(value=[3]),
        strict_items=[StrictLeaf(value=(4,))],
    )
    for _ in range(2):
        collector = Collector()
        collector.visit(node)
        assert collector.values == [(1,), (4,)]


class IntCollector(eve.NodeVisitor):
    def __init__(self):
        self.collected = []

    def visit_int(self, value):
        self.collected.append(value)

    @classmethod
    def apply(cls, tree):
        collector = cls()
        collector.visit(tree)
        return collector.collected


def test_registered_tree_likes_are_traversed():
    class Box:
        def __init__(self, content):
            self.content = content

    assert IntCollector.apply([Box(1)]) == []

    # first as a leaf, then with children
    for values_fn in (lambda box: iter(()), lambda box: iter([box.content])):
        eve.trees.register_tree_like(
            Box,
            iter_values_fn=values_fn,
            iter_items_fn=lambda box: (("content", value) for value in values_fn(box)),
        )
    assert IntCollector.apply([Box(1), Box(Box(2))]) == [1, 2]


def test_disabled_visitor_cache_sees_new_leaf_visitor_methods():
    class Visitor(eve.NodeVisitor):
        pass

    class Uncached(eve.NodeVisitor):
        _node_visitor_cache_ = None

    for visitor in (eve.NodeVisitor(), Uncached(), Visitor()):
        visitor.visit(["a"])
        visitor.visit(["a"])
        visitor.__class__._node_visitor_cache_ = None

        collected = []
        visitor.visit_str = collected.append
        visitor.visit(["a"])

        assert collected == ["a"]
