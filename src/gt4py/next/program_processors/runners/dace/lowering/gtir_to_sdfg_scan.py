# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Implements the lowering of scan field operator.

This builtin translator implements the `PrimitiveTranslator` protocol as other
translators in `gtir_to_sdfg_primitives` module. This module implements the scan
translator, separately from the `gtir_to_sdfg_primitives` module, because the
parsing of input arguments as well as the construction of the map scope differ
from a regular field operator, which requires slightly different helper methods.
Besides, the function code is quite large, another reason to keep it separate
from other translators.

The current GTIR representation of the scan operator is based on iterator view.
This is likely to change in the future, to enable GTIR optimizations for scan.
"""

from __future__ import annotations

import copy
from typing import Sequence

import dace
import sympy
from dace import nodes as dace_nodes, subsets as dace_subsets

from gt4py import eve
from gt4py.next import common as gtx_common, utils as gtx_utils
from gt4py.next.iterator import ir as gtir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    domain_utils,
    ir_makers as im,
    misc as ir_misc,
)
from gt4py.next.iterator.transforms import infer_domain
from gt4py.next.program_processors.runners.dace import sdfg_args as gtx_dace_args
from gt4py.next.program_processors.runners.dace.lowering import (
    gtir_domain,
    gtir_to_sdfg,
    gtir_to_sdfg_fieldop,
    gtir_to_sdfg_lambda,
    gtir_to_sdfg_types,
    gtir_to_sdfg_utils,
)
from gt4py.next.type_system import type_info as ti, type_specifications as ts


def _scan_input_name(input_name: str) -> str:
    """
    Helper function to make naming of input connectors in the scan nested SDFG
    consistent throughut this module scope.
    """
    return f"__gtir_scan_input_{input_name}"


def _scan_output_name(input_name: str) -> str:
    """
    Same as above, but for the output connecters in the scan nested SDFG.
    """
    return f"__gtir_scan_output_{input_name}"


def _lower_lambda_to_nested_sdfg(
    lambda_node: gtir.Lambda,
    ctx: gtir_to_sdfg.SubgraphContext,
    sdfg_builder: gtir_to_sdfg.SDFGBuilder,
    field_domain: gtir_domain.FieldopDomain,
    seed: gtir.Sym,
    lambda_params: Sequence[gtir.Sym],
    scan_forward: bool,
    scan_carry_symbol: gtir.Sym,
    scan_dim: gtx_common.Dimension,
) -> tuple[gtir_to_sdfg.SubgraphContext, gtir_to_sdfg_types.FieldopResult]:
    """
    Helper method to lower the lambda node representing the scan stencil dataflow
    inside a separate SDFG.

    In regular field operators, where the computation of a grid point is independent
    from other points, therefore the stencil can be lowered to a mapped tasklet
    dataflow, and the map range is defined on the full domain.
    The scan field operator has to carry an intermediate result while the stencil
    is applied on vertical levels, which is input to the computation of next level
    (an accumulator function, for example). Therefore, the points on the vertical
    dimension are computed inside a `LoopRegion` construct.
    This function creates the `LoopRegion` inside a nested SDFG, which will be
    mapped by the caller to the horizontal domain in the field operator context.

    Args:
        lambda_node: The lambda representing the stencil expression on the scan dimension.
        ctx: The SDFG context where the scan field operator is translated.
        sdfg_builder: The SDFG builder object to access the field operator context.
        field_domain: The field operator domain, with all horizontal and vertical dimensions.
        seed: The parameter of the nested SDFG that initializes the scan carry,
            read once per column.
        lambda_params: List of symbols passed as parameters to the nested SDFG,
            including `seed`.
        scan_forward: When True, the loop should range starting from the origin;
            when False, traverse towards origin.
        scan_carry_symbol: The symbol used in the stencil expression to carry the
            intermediate result along the vertical dimension.
        scan_dim: The dimension along which the scan is computed.

    Returns:
        A tuple of two elements:
          - The subgraph context containing the `LoopRegion` along the vertical
            dimension, to be instantied as a nested SDFG in the field operator context.
          - The inner fields, that is 1d arrays with vertical shape containing
            the output of the stencil computation. These fields will have to be
            mapped to outer arrays by the caller. The caller is responsible to ensure
            that inner and outer arrays use the same strides.
    """

    # We pass an empty set as symbolic arguments, which implies that all scalar
    # inputs of the scan nested SDFG will be represented as scalar data containers.
    # The reason why we do not check for dace symbolic expressions and do not map
    # them to inner symbols is that the scan expression should not contain any domain
    # expression (no field operator inside).
    assert not any(
        eve.walk_values(lambda_node).map(
            lambda node: cpm.is_call_to(node, ("cartesian_domain", "unstructured_domain"))
        )
    )
    # the lambda expression, i.e. body of the scan, will be created inside a nested SDFG.
    lambda_ctx = sdfg_builder.setup_nested_context(
        lambda_node,
        "scan",
        ctx,
        lambda_params,
        symbolic_inputs=set(),
        capture_scope_symbols=False,
    )

    # We set `using_explicit_control_flow=True` because the vertical scan is lowered to a `LoopRegion`.
    # This property is used by pattern matching in SDFG transformation framework
    # to skip those transformations that do not yet support control flow blocks.
    lambda_ctx.sdfg.using_explicit_control_flow = True

    # We use the entry state for initialization of the scan carry variable.
    init_state = lambda_ctx.state

    scan_dim_index = [r.dim for r in field_domain].index(scan_dim)
    scan_domain = field_domain[scan_dim_index]

    # extract the field layout and subset, to be used for the output of the scan operator
    field_dims, field_origin, field_shape = gtir_domain.get_field_layout(field_domain)
    field_subset = gtir_domain.get_element_subset(field_dims, field_origin)

    # extract the scan loop range
    scan_loop_var = gtir_to_sdfg_utils.get_map_variable(scan_domain.dim)

    scan_carry_input = (
        gtir_to_sdfg_utils.make_symbol_tree(scan_carry_symbol.id, scan_carry_symbol.type)
        if isinstance(scan_carry_symbol.type, ts.TupleType)
        else scan_carry_symbol
    )

    # in case the scan operator computes a list (not a scalar), we need to add an extra dimension
    def get_scan_output_shape(scan_carry_sym: gtir.Sym) -> list[dace.symbolic.SymbolicType]:
        if isinstance(scan_carry_sym.type, ts.ScalarType):
            return field_shape
        assert isinstance(scan_carry_sym.type, ts.ListType)
        assert scan_carry_sym.type.offset_type
        offset_type = scan_carry_sym.type.offset_type
        offset_provider_type = sdfg_builder.get_offset_provider_type(offset_type.value)
        assert isinstance(offset_provider_type, gtx_common.NeighborConnectivityType)
        list_size = offset_provider_type.max_neighbors
        # The local (list) dimension of the scan result takes the position that
        # the scan (column) dimension has in the field layout.
        return [
            *field_shape[:scan_dim_index],
            sympy.Integer(list_size),
            *field_shape[scan_dim_index + 1 :],
        ]

    lambda_result_shape = gtx_utils.tree_map(get_scan_output_shape)(scan_carry_input)

    # Create a loop region over the vertical dimension corresponding to the scan column
    if scan_forward:
        scan_loop = dace.sdfg.state.LoopRegion(
            label="scan",
            condition_expr=f"{scan_loop_var} < {scan_domain.stop}",
            loop_var=scan_loop_var,
            initialize_expr=f"{scan_loop_var} = {scan_domain.start}",
            update_expr=f"{scan_loop_var} = {scan_loop_var} + 1",
            inverted=False,
        )
    else:
        scan_loop = dace.sdfg.state.LoopRegion(
            label="scan",
            condition_expr=f"{scan_loop_var} >= {scan_domain.start}",
            loop_var=scan_loop_var,
            initialize_expr=f"{scan_loop_var} = {scan_domain.stop} - 1",
            update_expr=f"{scan_loop_var} = {scan_loop_var} - 1",
            inverted=False,
        )
    lambda_ctx.sdfg.add_node(scan_loop, ensure_unique_name=True)
    lambda_ctx.sdfg.add_edge(init_state, scan_loop, dace.InterstateEdge())

    # Inside the loop region, create a 'compute' and an 'update' state.
    # The body of the 'compute' state implements the stencil expression for one vertical level.
    # The 'update' state writes the value computed by the stencil into the scan carry variable,
    # in order to make it available to the next vertical level.
    compute_state = scan_loop.add_state("scan_compute")
    compute_ctx = gtir_to_sdfg.SubgraphContext(
        lambda_ctx.sdfg, compute_state, lambda_ctx.scope_symbols
    )
    update_state = scan_loop.add_state_after(compute_state, "scan_update")

    # inside the 'compute' state, visit the list of arguments to be passed to the stencil
    stencil_args = [
        gtir_to_sdfg_fieldop.parse_fieldop_arg(
            im.ref(p.id), compute_ctx, sdfg_builder, field_domain, by_value=True
        )
        for p in lambda_node.params
    ]
    # still inside the 'compute' state, generate the dataflow representing the stencil
    # to be applied on the horizontal domain
    lambda_input_edges, lambda_result = gtir_to_sdfg_lambda.translate_lambda_to_dataflow(
        compute_ctx.sdfg, compute_ctx.state, sdfg_builder, lambda_node, stencil_args
    )
    # connect the dataflow input directly to the source data nodes, without passing through a map node;
    # the reason is that the map for horizontal domain is outside the scan loop region
    for edge in lambda_input_edges:
        edge.connect(map_entry=None)

    # Create the body of the initialization state, which copies the seed into the scan
    # carry variable. Note that we do it here, after having visited the lambda node
    # and having built 'compute_state', for a specific reason: the scan carry variable
    # was initially a lambda parameter, and threfore lowered as a non-transient node,
    # but it needs to be changed into transient (see `scan_carry_desc.transient = True`)
    # because it is only used as internal state.
    init_ctx = gtir_to_sdfg.SubgraphContext(lambda_ctx.sdfg, init_state, lambda_ctx.scope_symbols)
    seed_data = sdfg_builder.visit(im.ref(seed.id), ctx=init_ctx)

    def init_scan_carry(seed_leaf: gtir_to_sdfg_types.FieldopData, sym: gtir.Sym) -> None:
        scan_carry_dataname = str(sym.id)
        scan_carry_desc = lambda_ctx.sdfg.data(scan_carry_dataname)
        scan_carry_desc.transient = True
        if isinstance(seed_leaf.gt_type, ts.FieldType):
            # a field seed has one value per column
            seed_view = seed_leaf.get_local_view(field_domain, lambda_ctx.sdfg)
            assert isinstance(seed_view, gtir_to_sdfg_lambda.IteratorExpr)
            seed_subset = seed_view.get_memlet_subset(lambda_ctx.sdfg)
        else:
            seed_subset = dace_subsets.Range.from_array(seed_leaf.dc_node.desc(lambda_ctx.sdfg))
        init_state.add_nedge(
            seed_leaf.dc_node,
            init_state.add_access(scan_carry_dataname),
            dace.Memlet(
                data=seed_leaf.dc_node.data,
                subset=seed_subset,
                other_subset=dace_subsets.Range.from_array(scan_carry_desc),
            ),
        )

    gtx_utils.tree_map(init_scan_carry)(seed_data, scan_carry_input)

    def connect_scan_output(
        scan_output_edge: gtir_to_sdfg_lambda.DataflowOutputEdge,
        scan_output_shape: list[dace.symbolic.SymExpr],
        scan_carry_sym: gtir.Sym,
    ) -> gtir_to_sdfg_types.FieldopData:
        scan_result = scan_output_edge.result
        assert scan_result.gt_dtype == scan_carry_sym.type
        if isinstance(scan_result.gt_dtype, ts.ListType):
            assert len(scan_output_shape) == len(field_subset) + 1
            output_subset = [
                dace_subsets.Range(field_subset[:scan_dim_index]),
                dace_subsets.Range([(0, scan_output_shape[scan_dim_index] - 1, 1)]),
                dace_subsets.Range(field_subset[scan_dim_index:]),
            ]
        else:
            assert isinstance(scan_result.gt_dtype, ts.ScalarType)
            assert len(scan_output_shape) == len(field_subset)
            output_subset = copy.deepcopy(field_subset)
        scan_result_data = scan_result.dc_node.data
        scan_result_desc = scan_result.dc_node.desc(lambda_ctx.sdfg)
        scan_result_subset = dace_subsets.Range.from_array(scan_result_desc)

        # `sym` represents the global output data, that is the nested-SDFG output connector
        scan_carry_data = str(scan_carry_sym.id)
        output = _scan_output_name(scan_carry_data)
        # Note that we set `transient=True` because the lowering expects the dataflow
        # of nested SDDFG to write to some internal temporary nodes. These data elements
        # should be turned into globals by the caller and handled as output connections.
        lambda_ctx.sdfg.add_array(output, scan_output_shape, scan_result_desc.dtype, transient=True)
        output_node = compute_state.add_access(output)

        # in the 'compute' state, we write the current vertical level data to the output field
        # (the output field is mapped to an external array)
        compute_state.add_nedge(
            scan_result.dc_node,
            output_node,
            dace.Memlet(data=output, subset=output_subset, other_subset=scan_result_subset),
        )

        # in the 'update' state, the value of the current vertical level is written
        # to the scan carry variable for the next loop iteration
        update_state.add_nedge(
            update_state.add_access(scan_result_data),
            update_state.add_access(scan_carry_data),
            dace.Memlet(
                data=scan_result_data,
                subset=copy.deepcopy(scan_result_subset),
                other_subset=copy.deepcopy(scan_result_subset),
            ),
        )

        output_type = ts.FieldType(dims=[scan_domain.dim], dtype=scan_result.gt_dtype)
        return gtir_to_sdfg_types.FieldopData(output_node, output_type, origin=(scan_domain.start,))

    # write the stencil result (value on one vertical level) into a 1D field
    # with full vertical shape representing one column
    lambda_output = gtx_utils.tree_map(connect_scan_output)(
        lambda_result, lambda_result_shape, scan_carry_input
    )

    return lambda_ctx, lambda_output


def _handle_dataflow_result_of_nested_sdfg(
    sdfg_builder: gtir_to_sdfg.SDFGBuilder,
    nsdfg_node: dace_nodes.NestedSDFG,
    inner_ctx: gtir_to_sdfg.SubgraphContext,
    outer_ctx: gtir_to_sdfg.SubgraphContext,
    inner_data: gtir_to_sdfg_types.FieldopData,
    output_domain: infer_domain.NonTupleDomainAccess,
    scan_dim: gtx_common.Dimension,
) -> gtir_to_sdfg_lambda.DataflowOutputEdge | None:
    assert isinstance(inner_data.gt_type, ts.FieldType)
    inner_dataname = inner_data.dc_node.data
    inner_desc = inner_ctx.sdfg.data(inner_dataname)
    assert inner_desc.transient

    if isinstance(output_domain, infer_domain.DomainAccessDescriptor):
        # The field is not used outside the nested SDFG. It is likely just storage
        # for some internal state, accessed during column scan, and can be turned
        # into a transient array inside the nested SDFG.
        assert output_domain == infer_domain.DomainAccessDescriptor.NEVER
        nsdfg_node.out_connectors.pop(inner_dataname)
        return None

    # The field is used outside the nested SDFG, therefore it needs to be copied
    # to a temporary array in the parent SDFG (outer context).
    field_dims, _field_origin, field_shape = gtir_domain.get_field_layout(
        gtir_domain.get_field_domain(output_domain)
    )
    scan_dim_index = field_dims.index(scan_dim)
    scan_column_size = field_shape[scan_dim_index]

    if bool(scan_column_size == 1):
        # Special case where we only write the last level of the scan column.
        # The inner result keeps the layout of the field operator domain, but with
        # a single level on the column dimension, and the scan loop overrides it.
        # It remains an array, so that the nested-SDFG connector is equivalent to
        # the outer data connected to it.
        assert isinstance(inner_desc, dace.data.Array)
        inner_desc.set_shape(
            [*inner_desc.shape[:scan_dim_index], 1, *inner_desc.shape[scan_dim_index + 1 :]]
        )
        inner_desc.transient = False
        # We write the result to the output field after the loop region has ended.
        inner_states = list(inner_ctx.sdfg.states())
        if len(inner_states) == 3:
            assert set(st.label for st in inner_states) == {
                "scan_compute",
                "scan_entry",
                "scan_update",
            }
            scan_loop = next(
                node
                for node in inner_ctx.sdfg.nodes()
                if isinstance(node, dace.sdfg.state.LoopRegion)
            )
            last_level_state = inner_ctx.sdfg.add_state_after(scan_loop, "scan_last_level")
        else:
            assert set(st.label for st in inner_states) == {
                "scan_compute",
                "scan_entry",
                "scan_last_level",
                "scan_update",
            }
            last_level_state = next(s for s in inner_states if s.label == "scan_last_level")
        # Move the write of the result from the scan loop to the state after the loop,
        #  so that only the last level is written.
        scan_compute_state = next(s for s in inner_states if s.label == "scan_compute")
        inner_output_node = next(
            n for n in scan_compute_state.data_nodes() if n.data == inner_dataname
        )
        assert (
            scan_compute_state.in_degree(inner_output_node) == 1
            and scan_compute_state.out_degree(inner_output_node) == 0
        )
        inner_write_edge = scan_compute_state.in_edges(inner_output_node)[0]
        assert isinstance(inner_write_edge.src, dace_nodes.AccessNode)
        assert isinstance(inner_write_edge.src.desc(inner_ctx.sdfg), dace.data.Scalar)
        # Same element subset as the write inside the loop, but on the single level.
        last_level_subset = copy.deepcopy(
            inner_write_edge.data.get_dst_subset(inner_write_edge, scan_compute_state)
        )
        last_level_subset[scan_dim_index] = (0, 0, 1)
        scan_compute_state.remove_node(inner_output_node)
        last_level_state.add_nedge(
            last_level_state.add_access(inner_write_edge.src.data),
            last_level_state.add_access(inner_dataname),
            dace.Memlet(data=inner_dataname, subset=last_level_subset, other_subset="0"),
        )
    else:
        inner_desc.transient = False

    outer_dataname, outer_desc = sdfg_builder.add_temp_array_like(outer_ctx.sdfg, inner_desc)
    outer_node = outer_ctx.state.add_access(outer_dataname)

    outer_ctx.state.add_edge(
        nsdfg_node,
        inner_dataname,
        outer_node,
        None,
        dace.Memlet.from_array(outer_dataname, outer_desc),
    )
    output_expr = gtir_to_sdfg_lambda.ValueExpr(outer_node, inner_data.gt_type.dtype)
    return gtir_to_sdfg_lambda.DataflowOutputEdge(outer_ctx.state, output_expr)


def translate_scan_fieldop(
    node: gtir.Node,
    ctx: gtir_to_sdfg.SubgraphContext,
    sdfg_builder: gtir_to_sdfg.SDFGBuilder,
) -> gtir_to_sdfg_types.FieldopResult:
    """
    Generates the dataflow subgraph for the `as_fieldop` builtin with a scan operator.

    It differs from `translate_as_fieldop()` in that the horizontal domain is lowered
    to a map scope, while the scan column computation is lowered to a `LoopRegion`
    on the vertical dimension, that is inside the horizontal map.
    The current design choice is to keep the map scope on the outer level, and
    the `LoopRegion` inside. This choice follows the GTIR representation where
    the `scan` operator is called inside the `as_fieldop` node.

    Implements the `PrimitiveTranslator` protocol.
    """
    assert cpm.is_applied_as_fieldop(node)
    assert isinstance(node.type, (ts.FieldType, ts.TupleType))

    fun_node = node.fun
    if len(fun_node.args) != 2:
        raise ValueError(
            f"'as_fieldop' expects exactly 2 arguments (expression, domain): '{node}'."
        )
    scan_expr, scan_domain_expr = fun_node.args
    assert cpm.is_call_to(scan_expr, "scan")

    # parse the domain of the scan field operator
    assert isinstance(scan_domain_expr.type, ts.DomainType)
    field_domain = gtir_domain.get_field_domain(
        domain_utils.SymbolicDomain.from_expr(scan_domain_expr)
    )

    # parse scan parameters
    assert len(scan_expr.args) == 3
    stencil_expr = scan_expr.args[0]
    assert isinstance(stencil_expr, gtir.Lambda)

    # params[0]: the lambda parameter to propagate the scan carry on the vertical dimension
    scan_carry = stencil_expr.params[0].id
    scan_carry_type = stencil_expr.params[0].type
    assert isinstance(scan_carry_type, ts.DataType)

    # params[1]: boolean flag for forward/backward scan
    assert isinstance(scan_expr.args[1], gtir.Literal) and ti.is_logical(scan_expr.args[1].type)
    scan_forward = scan_expr.args[1].value == "True"

    # params[2]: the scan dimension
    assert isinstance(scan_expr.args[2], gtir.AxisLiteral)
    scan_dim = ir_misc.dim_from_axis_literal(scan_expr.args[2])

    # the first argument of the field operator is the seed of the scan carry
    seed_expr, *arg_exprs = node.args
    assert isinstance(seed_expr.type, ts.DataType)
    seed = im.sym(_scan_input_name(scan_carry), seed_expr.type)
    seed_data = sdfg_builder.visit(seed_expr, ctx=ctx)

    # define the symbols passed as parameter to the nested SDFG, which consists
    # of the carry argument, all lambda function arguments and the seed
    lambda_arg_types: list[ts.DataType] = [scan_carry_type] + [
        arg.type for arg in arg_exprs if isinstance(arg.type, ts.DataType)
    ]
    lambda_params = [
        *(
            im.sym(p.id, arg_type)
            for p, arg_type in zip(stencil_expr.params, lambda_arg_types, strict=True)
        ),
        seed,
    ]

    # lower the scan stencil expression in a separate SDFG context
    lambda_ctx, lambda_output = _lower_lambda_to_nested_sdfg(
        stencil_expr,
        ctx,
        sdfg_builder,
        field_domain,
        seed,
        lambda_params,
        scan_forward,
        im.sym(scan_carry, scan_carry_type),
        scan_dim,
    )

    # visit the arguments to be passed to the lambda expression
    # this must be executed before visiting the lambda expression, in order to populate
    # the data descriptor with the correct field domain offsets for field arguments
    lambda_args = [sdfg_builder.visit(arg, ctx=ctx) for arg in arg_exprs]
    lambda_args_mapping = [(seed, seed_data)] + [
        (gt_symbol, arg)
        for gt_symbol, arg in zip(stencil_expr.params[1:], lambda_args, strict=True)
    ]

    lambda_arg_nodes, symbolic_args = gtir_to_sdfg.flatten_tuple_args(lambda_args_mapping)

    # The lambda expression of a scan field operator should never capture symbols
    # from the ouside scope, therefore we call `add_nested_sdfg()` with `capture_outer_data=False`.
    nsdfg_node, input_memlets, _ = sdfg_builder.add_nested_sdfg(
        node=stencil_expr,
        inner_ctx=lambda_ctx,
        outer_ctx=ctx,
        symbolic_args=symbolic_args,
        data_args=lambda_arg_nodes,
        inner_result=lambda_output,
        capture_outer_data=False,
    )

    # Block the inlining of NestedSDFG containing a scan.
    #  We do this to avoid a bug in DaCe simplify transformations, see
    #  [issue#2182](https://github.com/spcl/dace/issues/2182) for more. Before the bug
    #  was hidden but once we started running `TrivialTaskletElimination` it was no
    #  longer the case. The solution is to block the inlining and keep scans localized
    #  inside their NestedSDFG.
    # NOTE: Currently there is no transformation that takes advantages in any way
    #   of a scan and they are mostly inside Maps anyway, except of unit tests,
    #   where inlining is not possible anyway.
    nsdfg_node.no_inline = True

    input_edges = []
    for input_connector, memlet in input_memlets.items():
        if src_node := lambda_arg_nodes.get(input_connector, None):
            input_edge = gtir_to_sdfg_lambda.MemletInputEdge(
                state=ctx.state,
                source=src_node.dc_node,
                subset=memlet.src_subset,
                dest=nsdfg_node,
                dest_conn=input_connector,
            )
        else:
            assert gtx_dace_args.is_connectivity_identifier(input_connector)
            input_edge = gtir_to_sdfg_lambda.MemletInputEdge(
                state=ctx.state,
                source=ctx.state.add_access(input_connector),
                subset=memlet.src_subset,
                dest=nsdfg_node,
                dest_conn=input_connector,
            )
        input_edges.append(input_edge)

    # for output connections, we create temporary arrays that contain the computation
    # results of a column slice for each point in the horizontal domain
    output_tree = gtx_utils.tree_map(
        lambda output_data, output_domain: _handle_dataflow_result_of_nested_sdfg(
            sdfg_builder=sdfg_builder,
            nsdfg_node=nsdfg_node,
            inner_ctx=lambda_ctx,
            outer_ctx=ctx,
            inner_data=output_data,
            output_domain=output_domain,
            scan_dim=scan_dim,
        )
    )(lambda_output, node.annex.domain)

    # We call a helper method to create a map scope that will compute the entire field.
    # The column dimension is excluded from the map range, because it is traversed by
    # the `LoopRegion` inside the stencil dataflow.
    result = gtir_to_sdfg_fieldop.create_field_operator(
        ctx=ctx,
        domain=field_domain,
        node_type=node.type,
        sdfg_builder=sdfg_builder,
        input_edges=input_edges,
        output=output_tree,
        output_domain=node.annex.domain,
        inner_dims=(scan_dim,),
    )

    return result
