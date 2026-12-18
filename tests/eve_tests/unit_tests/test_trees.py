# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import itertools
import sys
from typing import List, Optional, Union

import pytest

from gt4py import eve


class SampleTree(eve.concepts.Node):
    children: List[Union[SampleTree, int]]


def _make_tree(values_list):
    children = [_make_tree(item) if isinstance(item, list) else item for item in values_list]
    SampleTree.update_forward_refs()
    return SampleTree(children=children)


def _collect_shallow_tree_nodes(nodes_list):
    # Collect lower levels of the tree
    collected = []
    for item in nodes_list:
        if isinstance(item, eve.Node) and any(isinstance(c, eve.Node) for c in item.children):
            continue
        if isinstance(item, list) and any(isinstance(c, eve.Node) for c in item):
            continue
        collected.append(item)
    return collected


@pytest.fixture
def dfs_ordered_tree():
    dfs_ordered_values = [
        [[1, 2, 3], [4, 5, 6]],
        [7, [8, 9], 10],
        [11, 12, [13, [14, [15, [16, 17]]], 18]],
    ]
    yield _make_tree(dfs_ordered_values)


@pytest.fixture
def bfs_ordered_tree():
    bfs_ordered_values = [[[1], [2], [3], [4, 5]], [[6, 7], [8]], [[9], [10, 11], [12]]]
    yield _make_tree(bfs_ordered_values)


def test_iter_tree_pre(dfs_ordered_tree):
    values = [
        value for value in eve.trees.pre_walk_values(dfs_ordered_tree) if isinstance(value, int)
    ]
    assert values == list(sorted(values))

    # Test if collected values and nodes are sorted in the right order
    simple_levels = _collect_shallow_tree_nodes(values)
    for i, item in enumerate(simple_levels):
        if isinstance(item, eve.Node):
            assert item.children == simple_levels[i + 1]
        elif isinstance(item, list):
            assert item == simple_levels[i + 1 : i + 1 + len(item)]


def test_iter_tree_post(dfs_ordered_tree):
    values = [
        value for value in eve.trees.post_walk_values(dfs_ordered_tree) if isinstance(value, int)
    ]
    assert values == list(sorted(values))

    # Test if collected values and nodes are sorted in the right order
    simple_levels = _collect_shallow_tree_nodes(values)
    for i, item in enumerate(simple_levels):
        if isinstance(item, eve.Node):
            assert item.children == simple_levels[i - 1]
        elif isinstance(item, list):
            assert item == simple_levels[i - len(item) : i]


def test_iter_tree_levels(bfs_ordered_tree):
    values = [
        value for value in eve.trees.bfs_walk_values(bfs_ordered_tree) if isinstance(value, int)
    ]
    assert values == list(sorted(values))


@pytest.mark.parametrize("tree", [bfs_ordered_tree, dfs_ordered_tree])
def test_iter_tree(tree):
    traversals = []
    for order in eve.trees.TraversalOrder:
        values = [value for value in eve.trees.walk_items(tree, order)]
        assert all(isinstance(v, tuple) for v in values)
        traversals.append(values)
        traversals.append([value for value in eve.trees.walk_values(tree, order)])

    assert all(len(traversals[0]) == len(t) for t in traversals)


def test_walk_items_order():
    tree = _make_tree([[1], 2])
    subtree = tree.children[0]
    pre_order = [
        (None, tree),
        ("children", tree.children),
        (0, subtree),
        ("children", subtree.children),
        (0, 1),
        (1, 2),
    ]
    post_order = [
        (0, 1),
        ("children", subtree.children),
        (0, subtree),
        (1, 2),
        ("children", tree.children),
        (None, tree),
    ]

    assert list(eve.trees.pre_walk_items(tree)) == pre_order
    assert list(eve.trees.pre_walk_values(tree)) == [value for _, value in pre_order]
    assert list(eve.trees.post_walk_items(tree)) == post_order


class Chain(eve.concepts.Node):
    value: int
    next: Optional[Chain] = None


@pytest.fixture
def deep_chain():
    depth = 5 * sys.getrecursionlimit()
    chain = Chain(value=depth - 1)
    for i in reversed(range(depth - 1)):
        chain = Chain(value=i, next=chain)
    Chain.update_forward_refs()
    yield depth, chain


@pytest.mark.parametrize(
    "walk, reverse",
    [
        (eve.trees.pre_walk_values, False),
        (lambda tree: (value for _, value in eve.trees.pre_walk_items(tree)), False),
        (eve.trees.post_walk_values, True),
        (lambda tree: (value for _, value in eve.trees.post_walk_items(tree)), True),
    ],
)
def test_walk_deep_tree(deep_chain, walk, reverse):
    depth, chain = deep_chain
    values = [value.value for value in walk(chain) if isinstance(value, Chain)]

    assert values == (list(reversed(range(depth))) if reverse else list(range(depth)))


class LazyTree:
    def __init__(self, children):
        self.children = children


eve.trees.register_tree_like(
    LazyTree,
    iter_values_fn=lambda tree: tree.children,
    iter_items_fn=lambda tree: enumerate(tree.children),
)


@pytest.mark.parametrize(
    "walk, n_items",
    [(eve.trees.pre_walk_values, 2), (eve.trees.pre_walk_items, 2), (eve.trees.post_walk_items, 1)],
)
def test_walk_pulls_children_lazily(walk, n_items):
    def children():
        yield LazyTree([])
        raise AssertionError("second child requested")

    tree = LazyTree(children())

    assert len(list(itertools.islice(walk(tree), n_items))) == n_items


def test_post_walk_values_treats_none_children_method_as_leaf():
    class NoChildren:
        iter_children_values = None

    leaf = NoChildren()
    assert list(eve.trees.post_walk_values(leaf)) == [leaf]
