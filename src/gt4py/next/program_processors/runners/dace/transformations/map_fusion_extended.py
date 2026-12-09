# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import ast
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, TypeAlias, Union

import dace
from dace import (
    properties as dace_properties,
    subsets as dace_subsets,
    transformation as dace_transformation,
)
from dace.sdfg import (
    graph as dace_graph,
    nodes as dace_nodes,
    propagation as dace_propagation,
    utils as dace_sdutils,
)
from dace.transformation.dataflow import map_fusion_helper as dace_mfhelper
from dace.transformation.passes import analysis as dace_analysis, pattern_matching as dace_matching

from gt4py.next import common as gtx_common
from gt4py.next.program_processors.runners.dace import (
    lowering as gtx_dace_lowering,
    sdfg_args as gtx_dace_args,
    transformations as gtx_transformations,
)
from gt4py.next.program_processors.runners.dace.transformations import (
    map_fusion_utils as gtx_mfutils,
    splitting_tools as gtx_dace_split,
)


VerticalMapSplitCallback: TypeAlias = Callable[
    ["VerticalSplitMapRange", dace_nodes.MapExit, dace_nodes.MapEntry, dace.SDFGState, dace.SDFG],
    bool,
]
"""Callback used to influence the behaviour of `VerticalSplitMapRange`.

The function is used by `can_be_applied()`, before any other check is performed, thus
it might be that the split would not apply. If the function returns `True` then the
transformation will continue and if `False` is returned then the transformation will
not continue. This is similar to the callback function offered by `MapFusionVertical`
or `HorizontalMapSplitCallback`.

It has the following arguments:
- The transformation object itself.
- The MaxExit node of the first Map.
- The MapEntry node of the second Map.
- The SDFGState in which the nodes where found.
- The SDFG itself.
"""


HorizontalMapSplitCallback: TypeAlias = Callable[
    [
        "HorizontalSplitMapRange",
        dace_nodes.MapEntry,
        dace_nodes.MapEntry,
        dace.SDFGState,
        dace.SDFG,
    ],
    bool,
]
"""Callback used to influence the behaviour of `HorizontalSplitMapRange`.

The function is used by `can_be_applied()`, before any other check is performed, thus
it might be that the split would not apply. If the function returns `True` then the
transformation will continue and if `False` is returned then the transformation will
not continue. This is similar to the callback function offered by `MapFusionHorizontal`
or `VerticalMapSplitCallback`.

It has the following arguments:
- The transformation object itself.
- The MapEntry node of the first Map.
- The MapEntry node of the second Map.
- The SDFGState in which the nodes where found.
- The SDFG itself.
"""


def gt_horizontal_map_split_fusion(
    sdfg: dace.SDFG,
    run_simplify: bool,
    fuse_map_fragments: bool,
    consolidate_edges_only_if_not_extending: bool,
    skip: Optional[set[str]] = None,
    run_map_fusion: bool = False,
    check_split_callback: Optional[HorizontalMapSplitCallback] = None,
    check_fusion_callback: Optional["gtx_transformations.HorizontalMapFusionCallback"] = None,
    only_if_common_ancestor: bool = True,
    split_maps_with_nested_sdfg: bool = True,
    validate: bool = True,
    validate_all: bool = False,
) -> int:
    """Performs horizontal map splitting on the provided SDFG.

    This function runs `HorizontalSplitMapRange` transformation until a fix point is
    reached. Due to a limitation that transformation might not fuse all possible
    Maps together. For this case the `run_map_fusion` flag is provided.
    If it is set, then `MapFusionHorizontal` is also called. It is important to
    note that Map fusion operates on all Maps in the SDFG.

    Args:
        sdfg: The SDFG on which we operate.
        run_simplify: Run `gt_simplify()` at the end.
        fuse_map_fragments: Directly fuse the Maps inside `HorizontalSplitMapRange`.
        consolidate_edges_only_if_not_extending: See `MapFusionHorizontal` for more.
        skip: Skip these transformation during simplification.
        run_map_fusion: If `True` also run `MapFusionHorizontal`. Note
            that this will fuse Maps globally.
        check_split_callback: Use this as callback for the split transformation, see
            `HorizontalMapSplitCallback` for more information.
        check_fusion_callback: Use this as callback for the `MapFusionHorizontal`
            transformation, it only has an effect if `run_map_fusion`
            has been set to `True`. Note that this callback is not passed to
            `HorizontalSplitMapRange` thus it can not be used to limit fusion of Maps
            that are created during the splitting, see `fuse_map_fragments`.
        only_if_common_ancestor: Passed to `MapFusionHorizontal` only has an effect
            if `run_map_fusion` is `True`.
        split_maps_with_nested_sdfg: If `False` do not split Maps that contain a
            nested SDFG, see `SplitMapRange` for more.
        validate: Perform validation during the steps.
        validate_all: Perform extensive validation.
    """

    transformations = [
        HorizontalSplitMapRange(
            fuse_map_fragments=fuse_map_fragments,
            only_toplevel_maps=True,
            consolidate_edges_only_if_not_extending=consolidate_edges_only_if_not_extending,
            check_split_callback=check_split_callback,
            split_maps_with_nested_sdfg=split_maps_with_nested_sdfg,
        )
    ]

    if run_map_fusion:
        transformations.append(
            gtx_transformations.MapFusionHorizontal(
                check_fusion_callback=check_fusion_callback,
                only_toplevel_maps=True,
                consolidate_edges_only_if_not_extending=consolidate_edges_only_if_not_extending,
                only_if_common_ancestor=only_if_common_ancestor,
            )
        )

    ret = sdfg.apply_transformations_repeated(
        transformations,
        validate=False,
        validate_all=validate_all,
    )

    if run_simplify:
        if skip is None:
            skip = gtx_transformations.constants.GT_SIMPLIFY_DEFAULT_SKIP_SET
        if not consolidate_edges_only_if_not_extending:
            skip = skip.union(["ConsolidateEdges"])
        gtx_transformations.gt_simplify(
            sdfg=sdfg,
            validate=False,
            validate_all=validate_all,
            skip=skip,
        )
    elif validate and (not validate_all):
        sdfg.validate()

    return ret


def gt_vertical_map_split_fusion(
    sdfg: dace.SDFG,
    run_simplify: bool,
    run_map_fusion: bool,
    consolidate_edges_only_if_not_extending: bool,
    fuse_map_fragments: bool,
    single_use_data: Optional[dict[dace.SDFG, set[str]]] = None,
    skip: Optional[set[str]] = None,
    check_split_callback: Optional[VerticalMapSplitCallback] = None,
    check_fusion_callback: Optional["gtx_transformations.VerticalMapFusionCallback"] = None,
    split_maps_with_nested_sdfg: bool = True,
    validate: bool = True,
    validate_all: bool = False,
    allow_shared_output: bool = False,
    shared_output_data: Optional[Sequence[str]] = None,
    shared_output_split_dimension: Optional[Union[gtx_common.Dimension, str]] = None,
) -> int:
    """Performs vertical map splitting on the provided SDFG.

    The function essentially runs `VerticalSplitMapRange` until a fix point is reached.

    Note that if the function is called with `fuse_map_fragments` set to `True`,
    then the `VerticalSplitMapRange` will also run `MapFusionVertical` and
    `SplitAccessNode` but their activities are restricted to Maps that were created
    by the splitting.
    This is a different behaviour compared to `run_map_fusion` where `MapFusionVertical`
    is run as an independent transformation, which acts on the entire SDFG, it will
    however, respect `check_fusion_callback`.

    Args:
        sdfg: The SDFG on which we operate.
        run_simplify: Run `gt_simplify()` at the end.
        consolidate_edges_only_if_not_extending: See `MapFusionVertical` for more.
        fuse_map_fragments: Run `MapFusionVertical` directly inside the split transformation.
            Note that this is limited to the Maps that are were created. Furthermore,
            `check_fusion_callback` is not used.
        single_use_data: Precomputed single use data.
        allow_shared_output: Allow splitting pointwise external outputs while
            preserving their stores.
        shared_output_data: If given, restrict shared-output splitting to candidates
            connected through these arrays. `None` allows any eligible array; an empty
            sequence disables shared-output splitting. Requires `allow_shared_output=True`.
        shared_output_split_dimension: For shared outputs, allow different map
            ranges only along this dimension. Other ranges must match.
        skip: Skip these transformation during simplification.
        run_map_fusion: Also run `MapFusionVertical`. Note that it acts on the entire SDFG.
            This call uses `check_fusion_callback`.
        check_split_callback: Use this as callback for the split transformation, see
            `VerticalMapSplitCallback` for more information. Without a callback, prefer
            a legal reader with fewer indirect reads, falling back to output edge order.
        check_fusion_callback: Use this as callback for `MapFusionVertical`.
        split_maps_with_nested_sdfg: If `False` do not split Maps that contain a
            nested SDFG, see `SplitMapRange` for more.
        validate: Perform validation during the steps.
        validate_all: Perform extensive validation.

    Note:
        - In previous versions this function also called `MapFusionVertical` and
            `SplitAccessNode` without any restriction, which had the side effect
            that all Maps in the SDFG were subject to Map fusion.
        - Due to a bug in the transformation, not all Maps, that were created by
            the splitting were fused. Especially "chains" might still be present.
    """
    if single_use_data is None:
        find_single_use_data = dace_analysis.FindSingleUseData()
        single_use_data = find_single_use_data.apply_pass(sdfg, None)

    # An explicit split hook can change the options for each match.
    split_type = _OrderedVerticalSplit if check_split_callback is None else VerticalSplitMapRange
    transformations = [
        split_type(
            only_toplevel_maps=True,
            check_split_callback=check_split_callback,
            consolidate_edges_only_if_not_extending=consolidate_edges_only_if_not_extending,
            fuse_map_fragments=fuse_map_fragments,
            single_use_data=single_use_data,
            split_maps_with_nested_sdfg=split_maps_with_nested_sdfg,
            allow_shared_output=allow_shared_output,
            shared_output_data=shared_output_data,
            shared_output_split_dimension=shared_output_split_dimension,
        )
    ]

    if run_map_fusion:
        transformations.append(
            gtx_transformations.MapFusionVertical(
                only_toplevel_maps=True,
                check_fusion_callback=check_fusion_callback,
                consolidate_edges_only_if_not_extending=consolidate_edges_only_if_not_extending,
            )
        )
        transformations[-1]._single_use_data = single_use_data

    ret = sdfg.apply_transformations_repeated(
        transformations,
        validate=False,
        validate_all=validate_all,
    )

    if run_simplify:
        if skip is None:
            skip = gtx_transformations.constants.GT_SIMPLIFY_DEFAULT_SKIP_SET
        if not consolidate_edges_only_if_not_extending:
            skip = skip.union(["ConsolidateEdges"])
        gtx_transformations.gt_simplify(
            sdfg=sdfg,
            validate=validate,
            validate_all=validate_all,
            skip=skip,
        )
    elif validate and (not validate_all):
        sdfg.validate()

    return ret


@dace_properties.make_properties
class SplitMapRange(dace_transformation.SingleStateTransformation):
    """
    Identify overlapping range between maps, and split the maps into
    maps with smaller ranges in order to create two maps with common
    range that can be fused together using the `HorizontalSplitMapRange`
    or `VerticalSplitMapRange` transformations.
    For example, given a map with range [0:10, 14:80] and a second map
    with range [5:15, 0:80], this transformation will split the first map
    into two maps with ranges [0:5, 14:80] and [5:10, 14:80], and the second
    map into four maps with ranges [0:10, 0:14], [0:10, 14:80] [10:15, 0:14]
    and [10:15, 14:80]. This will allow the `HorizontalSplitMapRange` or
    `VerticalSplitMapRange` transformations to fuse the maps together.

    If `split_maps_with_nested_sdfg` is `False`, Maps whose scope contains a nested
    SDFG are not split, because every fragment gets a deep copy of the nested SDFGs,
    which slows down the subsequent transformations and increases the code size.
    """

    only_toplevel_maps = dace_properties.Property(
        dtype=bool,
        default=False,
        desc="Only perform fusing if the Maps are in the top level.",
    )
    split_maps_with_nested_sdfg = dace_properties.Property(
        dtype=bool,
        default=True,
        desc="If `False`, do not split Maps whose scope contains a nested SDFG.",
    )

    def __init__(
        self,
        only_toplevel_maps: Optional[bool] = None,
        split_maps_with_nested_sdfg: Optional[bool] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if only_toplevel_maps is not None:
            self.only_toplevel_maps = only_toplevel_maps
        if split_maps_with_nested_sdfg is not None:
            self.split_maps_with_nested_sdfg = split_maps_with_nested_sdfg

    def split_maps(
        self,
        graph: Union[dace.SDFGState, dace.SDFG],
        sdfg: dace.SDFG,
        first_map_entry: dace_nodes.MapEntry,
        first_map_exit: dace_nodes.MapExit,
        second_map_entry: dace_nodes.MapEntry,
        second_map_exit: dace_nodes.MapExit,
    ) -> tuple[list[dace_nodes.MapEntry], list[dace_nodes.MapEntry]]:
        """Split the map range in order to obtain an overlapping range between the first and second map.

        The function returns a pair of lists. The first `list` contains the new `MapEntry`s that
        were generated by splitting the first Map and the second `list` contains the `MapEntry`s
        generated by splitting the second Map.
        """
        splitted_range = gtx_mfutils.split_overlapping_map_range(
            first_map_entry.map, second_map_entry.map
        )
        assert splitted_range is not None

        scope_dict = graph.scope_dict()
        assert scope_dict[first_map_entry] is scope_dict[second_map_entry]
        containing_scope_or_none = scope_dict[first_map_entry]

        first_map_splitted_range, second_map_splitted_range = splitted_range

        # Resolve the symbols of the state once for all maps split by this transformation:
        # copying a map graph adds data descriptors and nested SDFGs, but none of the symbols
        # the copies need -- they are clones -- so the answer stays valid for the whole loop.
        # However, the cache is only consumed by ``add_nested_sdfg()`` while copying a
        # nested SDFG, so it is only computed if one of the copied scopes actually contains
        # one; splitting tasklet-only maps never resolves the symbols.

        def _scope_contains_nested_sdfg(scope_map_entry: dace_nodes.MapEntry) -> bool:
            return any(
                isinstance(scope_node, dace_nodes.NestedSDFG)
                for scope_node in graph.scope_subgraph(
                    scope_map_entry, include_entry=False, include_exit=False
                ).nodes()
            )

        defined_symbols: Optional[dict[str, Any]] = (
            graph.defined_symbols()
            if _scope_contains_nested_sdfg(first_map_entry)
            or _scope_contains_nested_sdfg(second_map_entry)
            else None
        )

        def _replace_ranged_map(
            map_entry: dace_nodes.MapEntry,
            map_exit: dace_nodes.MapExit,
            new_ranges: list[dace_subsets.Range],
        ) -> list[dace_nodes.MapEntry]:
            """Replace a map with multiple maps based on new_ranges."""
            new_map_entries: list[dace_nodes.MapEntry] = []
            for i, r in enumerate(new_ranges):
                new_map_entry, _ = gtx_mfutils.copy_map_graph_with_new_range(
                    sdfg, graph, map_entry, map_exit, r, str(i), defined_symbols=defined_symbols
                )
                new_map_entries.append(new_map_entry)
            gtx_mfutils.delete_map(graph, map_entry, map_exit)  # remove the original first map
            return new_map_entries

        new_map_entries_from_first = _replace_ranged_map(
            first_map_entry,
            first_map_exit,
            first_map_splitted_range,
        )
        new_map_entries_from_second = _replace_ranged_map(
            second_map_entry,
            second_map_exit,
            second_map_splitted_range,
        )

        # Now we propagate the Memlets. If the original Maps where located at the global
        #  scope we have to propagate the maps from the new ones. However, if they are
        #  not at global scope we simply propagate the surrounding Map, since they are
        #  by assumption inside the same Map.
        if containing_scope_or_none is None:
            for new_map_entry in new_map_entries_from_first + new_map_entries_from_second:
                dace_sdutils.canonicalize_memlet_trees_for_map(graph, new_map_entry)
                dace_propagation.propagate_memlets_map_scope(sdfg, graph, new_map_entry)
        else:
            dace_sdutils.canonicalize_memlet_trees_for_map(graph, containing_scope_or_none)
            dace_propagation.propagate_memlets_map_scope(sdfg, graph, containing_scope_or_none)

        # Workaround to ensure that some cache in DaCe has been cleared.
        # TODO(phimuell, iomaganaris): Before `hash_sdfg()` was used, but this was a
        #   very heavy operation. I think that this is enough.
        sdfg.reset_cfg_list()

        return new_map_entries_from_first, new_map_entries_from_second


@dace_properties.make_properties
class HorizontalSplitMapRange(SplitMapRange):
    """
    Identify overlapping range between parallel maps, and split the range in order
    to promote parallel map fusion. The transformation will merge the Maps that
    were created by the split among themselves.

    Note:
        The automatic fusion of Maps is only among the ones that were created, which
        is a bit different behaviour than for `VerticalSplitMapRange` where also
        possibilities between a newly created and an old map is considered.
    """

    first_map_entry = dace_transformation.PatternNode(dace_nodes.MapEntry)
    second_map_entry = dace_transformation.PatternNode(dace_nodes.MapEntry)

    fuse_map_fragments = dace_properties.Property(
        dtype=bool,
        default=True,
        desc="If `True`, the transformation will try to fuse maps that have the same range together.",
    )
    never_consolidate_edges = dace_properties.Property(
        dtype=bool,
        default=False,
        desc="If `True`, always create a new connector, instead of reusing one that referring to the same data.",
    )
    consolidate_edges_only_if_not_extending = dace_properties.Property(
        dtype=bool,
        default=False,
        desc="Only consolidate if this does not lead to an extension of the subset.",
    )

    _check_split_callback: Optional[HorizontalMapSplitCallback]

    def __init__(
        self,
        fuse_map_fragments: Optional[bool] = None,
        consolidate_edges_only_if_not_extending: Optional[bool] = None,
        never_consolidate_edges: Optional[bool] = None,
        check_split_callback: Optional[HorizontalMapSplitCallback] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if fuse_map_fragments is not None:
            self.fuse_map_fragments = fuse_map_fragments
        if consolidate_edges_only_if_not_extending is not None:
            self.consolidate_edges_only_if_not_extending = consolidate_edges_only_if_not_extending
        if never_consolidate_edges is not None:
            self.never_consolidate_edges = never_consolidate_edges
        self._check_split_callback = check_split_callback
        super().__init__(*args, **kwargs)

    @classmethod
    def expressions(cls) -> Any:
        map_fusion_parallel_match = dace_graph.OrderedMultiDiConnectorGraph()
        map_fusion_parallel_match.add_nodes_from([cls.first_map_entry, cls.second_map_entry])
        return [map_fusion_parallel_match]

    def can_be_applied(
        self,
        graph: dace.SDFGState,
        expr_index: int,
        sdfg: dace.SDFG,
        permissive: bool = False,
    ) -> bool:
        first_map_entry: dace_nodes.MapEntry = self.first_map_entry
        second_map_entry: dace_nodes.MapEntry = self.second_map_entry
        first_map: dace_nodes.Map = first_map_entry.map
        second_map: dace_nodes.Map = second_map_entry.map

        if self._check_split_callback is not None:
            if not self._check_split_callback(self, first_map_entry, second_map_entry, graph, sdfg):
                return False

        # Ensure that the Maps are in the same scope.
        scope_dict = graph.scope_dict()
        if scope_dict[first_map_entry] is not scope_dict[second_map_entry]:
            return False

        # Test if the map is in the right scope.
        map_scope: Union[dace_nodes.Node, None] = scope_dict[first_map_entry]
        if self.only_toplevel_maps and (map_scope is not None):
            return False

        first_map_src_data = {
            iedge.src.label
            for iedge in graph.in_edges(first_map_entry)
            if isinstance(iedge.src, dace_nodes.AccessNode)
        }
        second_map_src_data = {
            iedge.src.label
            for iedge in graph.in_edges(second_map_entry)
            if isinstance(iedge.src, dace_nodes.AccessNode)
        }

        # The pattern matches every pair of Maps in the state, so the cheap checks come
        #  before `is_parallel()`, which traverses the state twice.
        if len(first_map_src_data.intersection(second_map_src_data)) == 0:
            return False

        splitted_range = gtx_mfutils.split_overlapping_map_range(first_map, second_map)
        if splitted_range is None:
            return False

        if not self.split_maps_with_nested_sdfg and gtx_mfutils.map_scope_contains_nested_sdfg(
            graph, [first_map_entry, second_map_entry]
        ):
            return False

        if not dace_mfhelper.is_parallel(
            graph=graph, node1=first_map_entry, node2=second_map_entry
        ):
            return False

        return True

    def apply(
        self,
        graph: dace.SDFGState,
        sdfg: dace.SDFG,
    ) -> None:
        first_map_entry: dace_nodes.MapEntry = self.first_map_entry
        second_map_entry: dace_nodes.MapEntry = self.second_map_entry

        # Now split the first and second Map.
        first_map_fragments, second_map_fragments = self.split_maps(
            graph,
            sdfg,
            first_map_entry,
            graph.exit_node(first_map_entry),
            second_map_entry,
            graph.exit_node(second_map_entry),
        )

        # If we do not want to fuse the maps, we can stop here.
        if not self.fuse_map_fragments:
            return

        # Look which Maps can be fused together. It is important that a Map can be listed multiple
        #  times. However, by fusing we remove them from the state, which is a problem. We solve
        #  this by always using "first Maps" as `to_node`, thus they survive. Furthermore, we
        #  only assign a second Map once.
        # TODO(phimuell, iomaganaris): Check and improve that.
        matched_map_fragments: list[tuple[dace_nodes.MapEntry, dace_nodes.MapEntry]] = []
        unmatched_second_map_fragments = second_map_fragments.copy()
        for first_map_fragment in first_map_fragments:
            for unmatched_second_map_fragment in unmatched_second_map_fragments.copy():
                if first_map_fragment.map.range == unmatched_second_map_fragment.map.range:
                    matched_map_fragments.append(
                        (first_map_fragment, unmatched_second_map_fragment)
                    )
                    unmatched_second_map_fragments.remove(unmatched_second_map_fragment)

        assert len(matched_map_fragments) > 0

        # We have to get the original scope dict before we start mutating the graph. Actually we
        #  would need to obtain the scope dict after every iteration again, which would require
        #  a rescan. But since the operations do not alter the scopes, at least not in a way that
        #  would affect us, we can be more efficient and get the thing at the beginning.
        scope_dict: Dict = graph.scope_dict()

        for first_map_fragment_entry, second_map_fragment_entry in matched_map_fragments:
            first_map_fragment_exit = graph.exit_node(first_map_fragment_entry)
            second_map_fragment_exit = graph.exit_node(second_map_fragment_entry)

            # Before we do anything we perform the renaming, i.e. we will rename the
            #  parameters of the second map such that they match the one of the first map.
            dace_mfhelper.rename_map_parameters(
                first_map=first_map_fragment_entry.map,
                second_map=second_map_fragment_entry.map,
                second_map_entry=second_map_fragment_entry,
                state=graph,
            )

            # Now we relocate all connectors from the second to the first map and remove
            #  the respective node of the second map.
            for to_node, from_node in [
                (first_map_fragment_entry, second_map_fragment_entry),
                (first_map_fragment_exit, second_map_fragment_exit),
            ]:
                dace_mfhelper.relocate_nodes(
                    from_node=from_node,
                    to_node=to_node,
                    state=graph,
                    sdfg=sdfg,
                    scope_dict=scope_dict,
                    never_consolidate_edges=self.never_consolidate_edges,
                    consolidate_edges_only_if_not_extending=self.consolidate_edges_only_if_not_extending,
                )
                # The relocate function does not remove the node, so we must do it.
                graph.remove_node(from_node)


@dace_properties.make_properties
class VerticalSplitMapRange(SplitMapRange):
    """
    Identify overlapping range between serial maps, and split the range in order
    to promote serial map fusion. Furthermore, this transformation also performs
    `SplitAccessNode` on all intermediates of the first and second Map.

    If `fuse_map_fragments` is set to `True`, the default is `False`, then the
    transformation will also perform MapFusionVertical, but limited to the newly
    created Maps.

    Args:
        only_toplevel_maps: Only applies to top level maps.
        check_split_callback: Callback used to check if a split should be performed
            or not, see `VerticalMapSplitCallback` for more.
        fuse_map_fragments: Immediately apply fusion and node splitting on the
            generated Maps.
        single_use_data: Use this as single use data and do not compute it on the fly.
        allow_shared_output: Also split pointwise external outputs. Their data
            descriptors and all stores are preserved. This is opt-in.
        shared_output_data: Restrict shared-output candidates by their connecting array.
            `None` allows any eligible array; an empty sequence disables
            shared-output splitting.
        shared_output_split_dimension: Limit shared-output splitting to this axis;
            all other map ranges must match.

    Note:
        - Even if `fuse_map_fragments` is `True` it might be that some fusion involving
            the split Maps is still possible, this is a bug.
        - Currently all AccessNodes between the first and second Map are subjected to
            `SplitAccessNode`, not just the ones that defined the split. This is a bug.
    """

    # Pattern Matching
    first_map_exit = dace_transformation.PatternNode(dace_nodes.MapExit)
    access_node = dace_transformation.PatternNode(dace_nodes.AccessNode)
    second_map_entry = dace_transformation.PatternNode(dace_nodes.MapEntry)

    fuse_map_fragments = dace_properties.Property(
        dtype=bool,
        default=False,  # NOTE: For backwards compatibility.
        desc="If `True`, the transformation will try to fuse the maps that were generated together.",
    )
    consolidate_edges_only_if_not_extending = dace_properties.Property(
        dtype=bool,
        default=False,
        desc="Only consolidate if this does not lead to an extension of the subset.",
    )

    allow_shared_output = dace_properties.Property(
        dtype=bool,
        default=False,
        desc="Allow splitting pointwise external outputs without removing their stores.",
    )

    _check_split_callback: Optional[VerticalMapSplitCallback]
    _shared_output_data: Optional[frozenset[str]]
    _shared_output_split_parameter: Optional[str]

    # Name of all data that is used at only one place. Is computed by the
    #  `FindSingleUseData` pass and be passed at construction time. Needed until
    #  [issue#1911](https://github.com/spcl/dace/issues/1911) has been solved.
    _single_use_data: Optional[dict[dace.SDFG, set[str]]]

    def __init__(
        self,
        *args: Any,
        check_split_callback: Optional[VerticalMapSplitCallback] = None,
        fuse_map_fragments: Optional[bool] = None,
        allow_shared_output: Optional[bool] = None,
        shared_output_data: Optional[Sequence[str]] = None,
        shared_output_split_dimension: Optional[Union[gtx_common.Dimension, str]] = None,
        single_use_data: Optional[dict[dace.SDFG, set[str]]] = None,
        consolidate_edges_only_if_not_extending: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        if fuse_map_fragments is not None:
            self.fuse_map_fragments = fuse_map_fragments
        if consolidate_edges_only_if_not_extending is not None:
            self.consolidate_edges_only_if_not_extending = consolidate_edges_only_if_not_extending
        self._check_split_callback = check_split_callback
        if allow_shared_output is None:
            allow_shared_output = False
        self.allow_shared_output, shared_output_data, shared_output_split_dimension = (
            _check_shared_output_options(
                allow_shared_output, shared_output_data, shared_output_split_dimension
            )
        )
        self._shared_output_data = (
            None if shared_output_data is None else frozenset(shared_output_data)
        )
        self._shared_output_split_parameter = (
            gtx_dace_lowering.get_map_variable(shared_output_split_dimension)
            if isinstance(shared_output_split_dimension, gtx_common.Dimension)
            else shared_output_split_dimension
        )
        self._single_use_data = single_use_data
        super().__init__(*args, **kwargs)

    @classmethod
    def expressions(cls) -> Any:
        return [
            dace.sdfg.utils.node_path_graph(
                cls.first_map_exit, cls.access_node, cls.second_map_entry
            ),
        ]

    def can_be_applied(
        self,
        graph: dace.SDFGState,
        expr_index: int,
        sdfg: dace.SDFG,
        permissive: bool = False,
    ) -> bool:
        """Check non overlapping range in the first and second map."""
        assert self.expr_index == expr_index

        first_map = self.first_map_exit.map
        first_map_entry: dace_nodes.MapEntry = graph.entry_node(self.first_map_exit)
        second_map = self.second_map_entry.map

        # Check the callback
        if self._check_split_callback is not None:
            if not self._check_split_callback(self, first_map, second_map, graph, sdfg):
                return False

        # Test if the map is in the right scope.
        scope_dict = graph.scope_dict()
        map_scope: Union[dace_nodes.Node, None] = scope_dict[first_map_entry]
        if self.only_toplevel_maps and (map_scope is not None):
            return False

        # More than one array can connect these maps. Check each before splitting.
        for edge in graph.out_edges(self.first_map_exit):
            access = edge.dst
            if isinstance(access, dace_nodes.AccessNode) and any(
                reader.dst is self.second_map_entry for reader in graph.out_edges(access)
            ):
                desc = access.desc(sdfg)
                if (
                    not isinstance(desc, dace.data.Array)
                    or gtx_transformations.utils.is_view(desc, sdfg)
                    or desc.may_alias
                ):
                    return False

        is_shared_output = not self.access_node.desc(sdfg).transient
        if is_shared_output:
            if not self.allow_shared_output:
                return False
            if (
                self._shared_output_data is not None
                and self.access_node.data not in self._shared_output_data
            ):
                return False
            if self._shared_output_split_parameter is not None:
                first = dict(zip(first_map.params, first_map.range, strict=True))
                second = dict(zip(second_map.params, second_map.range, strict=True))
                parameter = self._shared_output_split_parameter
                if first.keys() != second.keys() or parameter not in first:
                    return False
                if first[parameter] == second[parameter] or any(
                    first[p] != second[p] for p in first if p != parameter
                ):
                    return False

        splitted_range = gtx_mfutils.split_overlapping_map_range(first_map, second_map)
        if splitted_range is None:
            return False

        if not self.split_maps_with_nested_sdfg and gtx_mfutils.map_scope_contains_nested_sdfg(
            graph, [first_map_entry, self.second_map_entry]
        ):
            return False

        if is_shared_output:
            # Preview the exact partition before mutating the graph. Every read
            # must remain served by one writer, including other consumers.
            split_ranges = {
                first_map: splitted_range[0],
                second_map: splitted_range[1],
            }
            if self._shared_access_partition(graph, sdfg, self.access_node, split_ranges) is None:
                return False

        # TODO(phimuell): Implement a check that the array is single use data?

        # Check that the data read by the second map from the intermediate AccessNode
        # are not copied to another AccessNode.
        access_node_out_edges = list(graph.out_edges(self.access_node))
        second_map_in_edges = list(graph.in_edges(self.second_map_entry))
        access_node_subset_into_second_map = [
            second_map_edge.data.src_subset
            for second_map_edge in second_map_in_edges
            if second_map_edge.src.data == self.access_node.data
            and second_map_edge.dst_conn.startswith("IN_")
        ]
        if any(
            any(
                gtx_dace_split.are_intersecting(out_edge.data.src_subset, matching_subset)
                for matching_subset in access_node_subset_into_second_map
            )
            for out_edge in access_node_out_edges
            if out_edge.dst != self.second_map_entry
            and isinstance(out_edge.dst, dace_nodes.AccessNode)
            and not out_edge.dst.desc(
                graph
            ).transient  # limit to transient nodes to avoid unnecessary splits in "vertically_implicit_solver_at_{corrector, predictor}_step"
        ):
            return False

        # Avoid spliting maps for fusion that if the second map has a nested map which is a neighbor reduction which
        # accesses the data that got generated by the first map. This is due to the fact that because of the neighbor
        # reduction, the second map might access a wider range of data that its range. This leads to a read-after-write
        # dependency between the first and second map.
        second_map_subgraph = graph.scope_subgraph(
            self.second_map_entry, include_entry=False, include_exit=False
        )
        for second_map_node in second_map_subgraph.nodes():
            if isinstance(second_map_node, dace_nodes.MapEntry):
                nested_map_input_edges_data = [
                    edge.data.data for edge in second_map_subgraph.in_edges(second_map_node)
                ]
                if self.access_node.data in nested_map_input_edges_data and any(
                    gtx_dace_args.is_connectivity_identifier(data)
                    for data in nested_map_input_edges_data
                ):
                    return False

        # TODO: Ensure that the fusion can be performed.

        return True

    @staticmethod
    def _pointwise_access_map(
        graph: dace.SDFGState,
        edge: dace_graph.MultiConnectorEdge,
        desc: dace.data.Array,
        *,
        is_write: bool,
    ) -> Optional[dace_nodes.MapEntry]:
        """Find a top-level map with direct, unit-stride array indexing.

        Translated indices such as `a[i - 50]` are deliberately rejected.
        Supporting them requires translating the split ranges into array coordinates.
        """
        scope_node = edge.src if is_write else edge.dst
        expected_type = dace_nodes.MapExit if is_write else dace_nodes.MapEntry
        connector = edge.src_conn if is_write else edge.dst_conn
        if not isinstance(scope_node, expected_type) or connector is None:
            return None
        if not is_write and not connector.startswith("IN_"):
            return None
        entry = graph.entry_node(scope_node) if is_write else scope_node
        if graph.scope_dict()[entry] is not None:
            return None
        map_ = scope_node.map
        if len(map_.params) != len(desc.shape) or any(step != 1 for _, _, step in map_.range):
            return None
        inner_edges = list(
            graph.in_edges_by_connector(scope_node, "IN_" + connector[4:])
            if is_write
            else graph.out_edges_by_connector(scope_node, "OUT_" + connector[3:])
        )
        if not inner_edges or edge.data.is_empty() or edge.data.dynamic or edge.data.wcr:
            return None
        # Check the edges inside the map: each iteration may only touch its own
        #  element, no shifts or offsets. Below, the outer memlet must also cover
        #  the whole map range. Otherwise, splitting the map range would not split
        #  the array accesses the same way.
        point = dace_subsets.Range.from_string(", ".join(map_.params))
        for inner in inner_edges:
            if inner.data.is_empty():
                return None
            subset = (
                inner.data.get_dst_subset(inner, graph)
                if is_write
                else inner.data.get_src_subset(inner, graph)
            )
            if subset != point or inner.data.dynamic or inner.data.wcr:
                return None
        subset = (
            edge.data.get_dst_subset(edge, graph)
            if is_write
            else edge.data.get_src_subset(edge, graph)
        )
        return entry if subset == map_.range else None

    @staticmethod
    def _shared_access_partition(
        graph: dace.SDFGState,
        sdfg: dace.SDFG,
        access: dace_nodes.AccessNode,
        split_ranges: Optional[dict[dace_nodes.Map, list[dace_subsets.Range]]] = None,
    ) -> Optional[list[tuple[dace_graph.MultiConnectorEdge, list[dace_graph.MultiConnectorEdge]]]]:
        """Check a disjoint pointwise partition without changing storage.

        With `split_ranges`, preview the proposed map split. Otherwise return
        the writer/reader groups for the already split graph. Restrict this
        first implementation to one access node per external array per state,
        top-level maps, unit strides, and identical pointwise indexing.
        """
        desc = access.desc(sdfg)
        if (
            desc.transient
            or not isinstance(desc, dace.data.Array)
            or gtx_transformations.utils.is_view(desc, sdfg)
            or desc.may_alias
            or sum(
                isinstance(node, dace_nodes.AccessNode) and node.data == access.data
                for node in graph.nodes()
            )
            != 1
        ):
            return None
        split_ranges = split_ranges or {}
        parameter_order: Optional[list[str]] = None
        writers: list[tuple[dace_graph.MultiConnectorEdge, dace_subsets.Range]] = []
        readers: list[tuple[dace_graph.MultiConnectorEdge, dace_subsets.Range]] = []
        for is_write, edges, regions in (
            (True, graph.in_edges(access), writers),
            (False, graph.out_edges(access), readers),
        ):
            for edge in edges:
                entry = VerticalSplitMapRange._pointwise_access_map(
                    graph, edge, desc, is_write=is_write
                )
                if entry is None:
                    return None
                map_ = entry.map
                if parameter_order is None:
                    parameter_order = list(map_.params)
                # Ranges are compared directly, without renaming their coordinates.
                if list(map_.params) != parameter_order:
                    return None
                regions.extend((edge, region) for region in split_ranges.get(map_, [map_.range]))
        if len(writers) < 2 or not readers:
            return None
        for i, (_, region) in enumerate(writers):
            if any(
                gtx_dace_split.maybe_intersecting(region, other) for _, other in writers[i + 1 :]
            ):
                return None
        groups: list[tuple[dace_graph.MultiConnectorEdge, list[dace_graph.MultiConnectorEdge]]] = [
            (edge, []) for edge, _ in writers
        ]
        for reader, region in readers:
            # covers() compares bounding boxes. This is exact here because the
            # guards above require unit-stride, pointwise accesses with outer
            # subsets equal to map ranges. Keep those guards when extending this.
            owners = [i for i, (_, written) in enumerate(writers) if written.covers(region)]
            if len(owners) != 1:
                return None
            groups[owners[0]][1].append(reader)
        return groups

    def _split_shared_access(
        self, graph: dace.SDFGState, sdfg: dace.SDFG, access: dace_nodes.AccessNode
    ) -> bool:
        """Separate dependency paths, retaining the original external array."""
        groups = self._shared_access_partition(graph, sdfg, access)
        if groups is None:
            return False
        for writer, readers in groups:
            fragment = graph.add_access(access.data)
            graph.add_edge(writer.src, writer.src_conn, fragment, writer.dst_conn, writer.data)
            for reader in readers:
                graph.add_edge(fragment, reader.src_conn, reader.dst, reader.dst_conn, reader.data)
        graph.remove_node(access)
        return True

    def apply(self, graph: Union[dace.SDFGState, dace.SDFG], sdfg: dace.SDFG) -> None:
        """Split the map range in order to obtain an overlapping range between the first and second map."""

        first_map_entry: dace_nodes.MapEntry = graph.entry_node(self.first_map_exit)
        first_map_exit: dace_nodes.MapExit = self.first_map_exit
        second_map_entry: dace_nodes.MapEntry = self.second_map_entry
        second_map_exit: dace_nodes.MapExit = graph.exit_node(self.second_map_entry)

        intermediates_that_might_need_splitting: list[dace_nodes.AccessNode] = []
        for oedge in graph.out_edges(first_map_exit):
            if isinstance(oedge.dst, dace_nodes.AccessNode) and any(
                ooedge.dst is second_map_entry for ooedge in graph.out_edges(oedge.dst)
            ):
                intermediates_that_might_need_splitting.append(oedge.dst)

        new_first_map_entries, new_second_map_entries = self.split_maps(
            graph,
            sdfg,
            first_map_entry,
            first_map_exit,
            second_map_entry,
            second_map_exit,
        )

        # We always split the AccessNode that are involved, regardless of `fuse_map_fragments`.
        # TODO(phimuell, iomaganaris): Refine this such that only the AccessNodes that
        #   defined the split are actually split and not some other random nodes.
        # TODO(phimuell): Make it possible to pass `self.single_use_data` to transformation.
        has_performed_a_split = False
        for intermediate_to_split in intermediates_that_might_need_splitting:
            if not intermediate_to_split.desc(sdfg).transient:
                if self.allow_shared_output:
                    has_performed_a_split |= self._split_shared_access(
                        graph, sdfg, intermediate_to_split
                    )
            elif gtx_transformations.SplitAccessNode.can_be_applied_to(
                sdfg=sdfg,
                options={},
                access_node=intermediate_to_split,
            ):
                gtx_transformations.SplitAccessNode.apply_to(
                    sdfg=sdfg, options={}, access_node=intermediate_to_split
                )
                has_performed_a_split = True

        if not has_performed_a_split:
            # TODO(phimuell, iomaganaris): Is this an error?
            return

        # If requested perform the fusion.
        if self.fuse_map_fragments:
            assert len(intermediates_that_might_need_splitting) >= 1

            new_second_map_exits = [
                graph.exit_node(new_second_map_entry)
                for new_second_map_entry in new_second_map_entries
            ]

            def _restrict_fusion_to_newly_created_maps(
                this: gtx_transformations.MapFusionVertical,
                first_map_exit: dace_nodes.MapExit,
                second_map_entry: dace_nodes.MapEntry,
                state: dace.SDFGState,
                _sdfg: dace.SDFG,
            ) -> bool:
                # NOTE: For the check we have to use the entry of the first and the
                #   exit of the second Map, although there were not matched. The
                #   reason is that `MapFusionVertical` will remove the matched nodes,
                #   thus we will "loose sight of them". However, the "opposite" nodes
                #   of the Maps should survive, except in strange situation, but this
                #   is why we do not guarantee that everything related to the split
                #   has been merged.
                # NOTE: We use `or` here such that every fusion which involves
                #   a Map is is generated is considered. This should even work over
                #   chains, I guess.
                if (
                    state.entry_node(first_map_exit) in new_first_map_entries
                    or state.exit_node(second_map_entry) in new_second_map_exits
                ):
                    return True
                return False

            # NOTE: After here it is dangerous to access `self.PATTERN_NODE`.
            sdfg.reset_cfg_list()

            trafo = gtx_transformations.MapFusionVertical(
                check_fusion_callback=_restrict_fusion_to_newly_created_maps,
                only_toplevel_maps=self.only_toplevel_maps,
                consolidate_edges_only_if_not_extending=self.consolidate_edges_only_if_not_extending,
            )
            trafo._single_use_data = self._single_use_data

            # This is not efficient, but it is currently the only way to run it
            sdfg.apply_transformations_repeated(trafo, validate=False, validate_all=False)


@dataclass(frozen=True)
class _ReadCost:
    worst: int
    total: int
    complete: bool

    @property
    def key(self) -> tuple[int, int]:
        return self.worst, self.total


def _read_cost(graph: dace.SDFGState, entry: dace_nodes.MapEntry) -> _ReadCost:
    """Score visible tasklet subscripts by worst and total input-dependent axes."""
    worst = total = 0
    complete = True
    for node, _ in graph.scope_subgraph(
        entry, include_entry=False, include_exit=False
    ).all_nodes_recursive():
        if isinstance(node, dace_nodes.LibraryNode):
            complete = False
        if not isinstance(node, dace_nodes.Tasklet):
            continue
        if node.code.language != dace.Language.Python:
            complete = False
            continue
        # Use only straight-line assignments, where the origin of an index is visible.
        statements = node.code.code
        if any(
            not isinstance(s, ast.Assign)
            or len(s.targets) != 1
            or not isinstance(s.targets[0], ast.Name)
            for s in statements
        ):
            complete = False
            continue
        inputs = set(node.in_connectors)
        # If j = k + offset and offset comes from an input, a[j] is still an indirect read.
        dependent = inputs.copy()

        def uses_input(expr: ast.AST, names: set[str]) -> bool:
            return any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(expr))

        for stmt in statements:
            for read in ast.walk(stmt.value):
                if not isinstance(read, ast.Subscript):
                    continue
                if not isinstance(read.value, ast.Name) or read.value.id not in inputs:
                    complete = False
                    continue
                axes = read.slice.elts if isinstance(read.slice, ast.Tuple) else [read.slice]
                count = sum(uses_input(axis, dependent) for axis in axes)
                worst = max(worst, count)
                total += count
            name = stmt.targets[0].id
            if uses_input(stmt.value, dependent):
                dependent.add(name)
            else:
                dependent.discard(name)
    return _ReadCost(worst, total, complete)


class _OrderedVerticalSplit(VerticalSplitMapRange):
    """Choose which consumer map to fuse with the producer map.

    The tasklets inside a consuming map perform the array reads. Here, "reader"
    means the consumer map as a whole. When several maps can fuse with the
    producer, we compare how their tasklets index the input arrays to read data.
    Based on the access pattern, we compute a score for each reader.

    Say a map reads a[k + 1] and b[k + offset], where offset comes from an input
    field. The first read uses k directly, and contributes zero. The second
    needs the value of offset to know where to read. We count one indirect index.

    We also distinguish between complete score and incomplete score for a reader:
    - Complete score: all the reads can be checked, so we compute the exact score.
    - Incomplete score: the map might also call a library routine whose reads we
      can't inspect; we know the minimum score, but the library might add more.

    That is why "complete, zero" and "incomplete, zero" mean different things. The
    first means we could check all array accesses of a reader and found no indirect
    indices. The second means we found none in the graph we could analyze: an
    incomplete score is a lower bound.

    For competing readers, the selection rule is:

        readers = legal readers in the producer's output edge order
        score each reader by (largest count for any one read, sum over all reads)
        find the lowest score among all readers, comparing the largest count first
        if any reader with that score has a complete score:
            choose the first such reader in edge order
        otherwise:
            choose the first reader in readers
    """

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self._options = options

    def apply(self, graph: Union[dace.SDFGState, dace.SDFG], sdfg: dace.SDFG) -> None:
        producer = self.first_map_exit
        readers = dict.fromkeys(
            read.dst
            for write in graph.out_edges(producer)
            if isinstance(write.dst, dace_nodes.AccessNode)
            and (self.allow_shared_output or write.dst.desc(sdfg).transient)
            for read in graph.out_edges(write.dst)
            if isinstance(read.dst, dace_nodes.MapEntry)
        )
        if len(readers) < 2:
            return super().apply(graph, sdfg)

        def is_competitor(
            match: VerticalSplitMapRange,
            _first: dace_nodes.MapExit,
            _second: dace_nodes.MapEntry,
            _state: dace.SDFGState,
            _owner: dace.SDFG,
        ) -> bool:
            return (
                match.first_map_exit is producer
                and match.second_map_entry is not self.second_map_entry
            )

        # Only rank consumers that pass the existing split safety checks.
        legal = {self.second_map_entry: self}
        for match in dace_matching.match_patterns(
            sdfg,
            [VerticalSplitMapRange],
            states=[graph],
            options=[{**self._options, "check_split_callback": is_competitor}],
        ):
            legal.setdefault(match.second_map_entry, match)
        if len(legal) == 1:
            return super().apply(graph, sdfg)

        choices = [entry for entry in readers if entry in legal]
        costs = {entry: _read_cost(graph, entry) for entry in choices}
        lowest = min(cost.key for cost in costs.values())
        best = next(
            (entry for entry, cost in costs.items() if cost.complete and cost.key == lowest),
            choices[0],
        )
        return VerticalSplitMapRange.apply(legal[best], graph, sdfg)


def _check_shared_output_options(
    allow_shared_output: bool,
    shared_output_data: Optional[Sequence[str]],
    split_dimension: Optional[Union[gtx_common.Dimension, str]],
) -> tuple[bool, Optional[Sequence[str]], Optional[Union[gtx_common.Dimension, str]]]:
    """Warn about inactive or empty shared-output selections."""
    if not allow_shared_output and (shared_output_data is not None or split_dimension is not None):
        warnings.warn(
            "Shared-output selection is ignored because shared-output splitting is disabled.",
            stacklevel=2,
        )
        return False, None, None
    if shared_output_data is not None and len(shared_output_data) == 0:
        warnings.warn(
            "The shared-output selection is empty; no data is eligible for shared-output splitting.",
            stacklevel=2,
        )
        return False, None, None
    return allow_shared_output, shared_output_data, split_dimension
