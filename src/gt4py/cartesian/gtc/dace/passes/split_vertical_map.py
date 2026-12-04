# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from copy import deepcopy

from dace.sdfg.analysis.schedule_tree import treenodes as tn

from gt4py.cartesian.gtc.dace.passes import utils


class SplitVerticalMap(tn.ScheduleNodeVisitor):
    """
    Given a schedule tree with K-JI loops, split each parallel vertical map that contains
    more than one horizontal map into one vertical map per horizontal map.

    Expected input is something like

    // parallel vertical map outside
    map k ...
        // horizontal maps inside
        map j,i ...
            // computation here (1)

        map j,i ...
            // computation here (2)

    and the expected output is

    map k ...
        map j,i ...
            // computation here (1)

    map k ...
        map j,i ...
            // computation here (2)

    On GPU, this makes every horizontal map its own kernel (after `MapCollapse`), so the
    dependencies between horizontal maps are resolved by kernel boundaries instead of a grid
    barrier inside one kernel. DaCe's experimental CUDA codegen does not support device maps
    nested in a kernel.

    This differs from DaCe's legacy CUDA codegen, which kept the horizontal maps nested and
    fused them into a single kernel, synchronized by a grid barrier (cooperative launch).

    Splitting is valid because iterations of a parallel vertical map are independent. Vertical
    maps with a single child, or with children other than maps, are left untouched.
    """

    def visit_MapScope(self, node: tn.MapScope) -> None:
        if node.node.map.params[0] != "__k":
            return
        if len(node.children) < 2 or not all(
            isinstance(child, tn.MapScope) for child in node.children
        ):
            return

        grandparent_children = node.parent.children
        k_map_index = utils.list_index(grandparent_children, node)

        new_k_maps = []
        for child in node.children:
            new_k_map = tn.MapScope(node=deepcopy(node.node), children=[child], parent=node.parent)
            child.parent = new_k_map
            new_k_maps.append(new_k_map)

        grandparent_children[k_map_index : k_map_index + 1] = new_k_maps
