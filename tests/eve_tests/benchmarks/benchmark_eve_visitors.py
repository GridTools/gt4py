# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from gt4py import eve
from gt4py.eve import datamodels, visitors

from .. import definitions


if TYPE_CHECKING:
    from pytest_benchmark import fixture as ptb_fixture


@pytest.mark.parametrize("width", [2, 5, 10])
@pytest.mark.parametrize("num_levels", [2, 3, 5])
def benchmark_empty_visit(benchmark: ptb_fixture.BenchmarkFixture, num_levels: int, width: int):
    class DummyVisitor(visitors.NodeVisitor): ...

    tree = definitions.make_recursive_compound_node(num_levels=num_levels, width=width)

    @benchmark
    def traverse():
        DummyVisitor().visit(tree)


@pytest.mark.parametrize("width", [2, 5])
@pytest.mark.parametrize("num_levels", [3, 5])
def benchmark_walk(benchmark: ptb_fixture.BenchmarkFixture, num_levels: int, width: int):
    tree = definitions.make_recursive_compound_node(num_levels=num_levels, width=width)

    @benchmark
    def walk():
        for _ in tree.walk_values():
            pass


@pytest.mark.parametrize("width", [2, 5])
@pytest.mark.parametrize("num_levels", [3, 5])
def benchmark_empty_translate(benchmark: ptb_fixture.BenchmarkFixture, num_levels: int, width: int):
    tree = definitions.make_recursive_compound_node(num_levels=num_levels, width=width)

    @benchmark
    def translate():
        eve.NodeTranslator().visit(tree)


class _StrictLeaf(datamodels.DataModel, frozen="strict"):
    values: tuple[int, ...]


class _FrozenLeaf(datamodels.DataModel, frozen=True):
    values: tuple[int, ...]


class _LeafHolder(eve.Node):
    leaf: Any


def _make_leaf_tree(leaf_type: type, num_leaves: int) -> eve.Node:
    return _LeafHolder(
        leaf=[_LeafHolder(leaf=leaf_type(values=(i, i + 1, i + 2))) for i in range(num_leaves)]
    )


@pytest.mark.parametrize("leaf_type", [_StrictLeaf, _FrozenLeaf], ids=lambda t: t.__name__)
def benchmark_translate_datamodel_leaves(benchmark: ptb_fixture.BenchmarkFixture, leaf_type: type):
    """Translate a tree with non-`Node` datamodel leaves (strict ones are shared, others copied)."""
    tree = _make_leaf_tree(leaf_type, num_leaves=500)

    @benchmark
    def translate():
        eve.NodeTranslator().visit(tree)
