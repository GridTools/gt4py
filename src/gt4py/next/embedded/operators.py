# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
from typing import Any, Callable, Generic, Optional, ParamSpec, Sequence, TypeVar, cast

from typing_extensions import TypeIs

from gt4py._core import definitions as core_defs
from gt4py.eve import xtyping
from gt4py.next import common, errors, field_utils, named_collections, utils
from gt4py.next.embedded import (
    array_ops,
    common as embedded_common,
    context as embedded_context,
    nd_array_field,
)
from gt4py.next.ffront import fbuiltins
from gt4py.next.otf import arguments
from gt4py.next.type_system import type_info, type_specifications as ts, type_translation


_P = ParamSpec("_P")
_R = TypeVar("_R")


@dataclasses.dataclass(frozen=True)
class EmbeddedOperator(Generic[_R, _P]):
    fun: Callable[_P, _R]

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self.fun(*args, **kwargs)


@dataclasses.dataclass(frozen=True)
class ScanOperator(EmbeddedOperator[xtyping.MaybeNestedInTuple[core_defs.ScalarT], _P]):
    forward: bool
    init: xtyping.MaybeNestedInTuple[core_defs.ScalarT | common.Field]
    axis: common.Dimension
    range: Optional[common.UnitRange] = None

    def __call__(  # type: ignore[override]
        self,
        *args: common.Field | core_defs.Scalar,
        **kwargs: common.Field | core_defs.Scalar,
    ) -> (
        common.Field[Any, core_defs.ScalarT]
        | tuple[common.Field[Any, core_defs.ScalarT] | tuple, ...]
    ):
        scan_axis = self.axis
        all_args = [*args, *kwargs.values()]
        domain_intersection = _intersect_scan_args(*all_args, self.init)
        if self.range is not None:
            scan_range = common.NamedRange(scan_axis, self.range)
        else:
            column_ranges = embedded_context.get_column_ranges()
            if scan_axis not in column_ranges.dims:
                raise errors.exceptions.EmbeddedExecutionError(
                    f"Scan axis '{scan_axis}' has no range, or ranges that differ, in the output domain."
                )
            scan_range = column_ranges[scan_axis]
            if scan_axis in domain_intersection.dims:
                scan_range = common.NamedRange(
                    scan_axis, scan_range.unit_range & domain_intersection[scan_axis].unit_range
                )
        non_scan_domain = common.Domain(*[nr for nr in domain_intersection if nr.dim != scan_axis])

        out_domain = common.Domain(
            *[scan_range if nr.dim == scan_axis else nr for nr in domain_intersection]
        )
        if scan_axis not in out_domain.dims:
            # even if the scan dimension is not in the input, we can scan over it
            out_domain = common.Domain(*out_domain, (scan_range))

        init_type = type_info.tree_map_type(
            lambda t: t.dtype if isinstance(t, ts.FieldType) else t
        )(type_translation.from_value(self.init))
        assert isinstance(init_type, ts.TupleType | ts.ScalarType | ts.NamedCollectionType)
        res = field_utils.field_from_typespec(
            init_type,
            out_domain,
            like=field_utils.first_buffer(
                *(arguments.extract(arg) for arg in (*all_args, self.init))
            ),
        )

        def scan_loop(hpos: Sequence[common.NamedIndex]) -> None:
            acc = cast(xtyping.MaybeNestedInTuple[core_defs.ScalarT], _tuple_at(hpos, self.init))
            for k in scan_range.unit_range if self.forward else reversed(scan_range.unit_range):
                pos = (*hpos, common.NamedIndex(scan_axis, k))
                new_args = [_tuple_at(pos, arg) for arg in args]
                new_kwargs = {k: _tuple_at(pos, v) for k, v in kwargs.items()}
                acc = self.fun(acc, *new_args, **new_kwargs)  # type: ignore[arg-type] # need to express that the first argument is the same type as the return
                # convert custom NamedCollections to plain tuples for assignment
                acc_extracted = arguments.extract(acc)
                res_extracted = arguments.extract(res)
                assert _is_maybe_nested_in_tuple_of_scalars(acc_extracted)
                assert xtyping.is_maybe_nested_in_tuple_of(res_extracted, common.MutableField)  # type: ignore[type-abstract]  # MutableField is abstract/generic
                _tuple_assign_value(pos, res_extracted, acc_extracted)

        if len(non_scan_domain) == 0:
            # if we don't have any dimension orthogonal to scan_axis, we need to do one scan_loop
            scan_loop(())
        else:
            for hpos in embedded_common.iterate_domain(non_scan_domain):
                scan_loop(hpos)

        return res


def field_operator_call(op: EmbeddedOperator[_R, _P], args: Any, kwargs: Any) -> Optional[_R]:
    if "out" in kwargs:
        # called from program or direct field_operator as program
        new_context_kwargs = {}
        if embedded_context.within_valid_context():
            # called from program
            assert "offset_provider" not in kwargs
        else:
            # field_operator as program
            if "offset_provider" not in kwargs:
                raise errors.MissingArgumentError(None, "offset_provider", True)
            offset_provider = kwargs.pop("offset_provider", None)

            new_context_kwargs["offset_provider"] = offset_provider

        out = kwargs.pop("out")

        domain = kwargs.pop("domain", None)

        # TODO(havogt): To do the assignment of the resulting fields we extract containers and act on plain tuples.
        # We currently apply the extract on both the rhs (`res`) computed by the operator and the lhs (`out`, provided by the user)
        # without checking if the types are consistent. However, these errors are caught in linting if enabled.
        container_extracted_out = arguments.extract(out)
        assert xtyping.is_maybe_nested_in_tuple_of(
            container_extracted_out,
            common.MutableField,  # type: ignore[type-abstract]  # MutableField is abstract/generic
        )
        out_domain = (
            utils.tree_map(common.domain)(domain)
            if domain is not None
            else utils.tree_map(lambda f: f.domain)(container_extracted_out)
        )

        new_context_kwargs["column_ranges"] = _get_vertical_ranges(out_domain)

        with embedded_context.update(**new_context_kwargs):
            res = op(*args, **kwargs)
        container_extracted_res = arguments.extract(res)  # type: ignore[arg-type] # TODO(havogt): see notes above
        _tuple_assign_field(container_extracted_out, container_extracted_res, domain=out_domain)  # type: ignore[arg-type]
        return None
    else:
        # called from other field_operator or missing `out` argument
        if "offset_provider" in kwargs:
            # assuming we wanted to call the field_operator as program, otherwise `offset_provider` would not be there
            raise errors.MissingArgumentError(None, "out", True)
        return op(*args, **kwargs)


def _get_vertical_ranges(domain: xtyping.MaybeNestedInTuple[common.Domain]) -> common.Domain:
    ranges: dict[common.Dimension, common.NamedRange] = {}
    ambiguous: set[common.Dimension] = set()
    for d in utils.flatten_nested_tuple((domain,)):
        for nr in d:
            if nr.dim.kind == common.DimensionKind.VERTICAL and ranges.setdefault(nr.dim, nr) != nr:
                ambiguous.add(nr.dim)
    return common.Domain(*(nr for dim, nr in ranges.items() if dim not in ambiguous))


def _tuple_assign_field(
    target: xtyping.MaybeNestedInTuple[common.MutableField],
    source: xtyping.MaybeNestedInTuple[common.Field],
    domain: xtyping.MaybeNestedInTuple[common.Domain],
) -> None:
    @named_collections.tree_map_named_collection
    def impl(target: common.MutableField, source: common.Field, domain: common.Domain) -> None:
        if isinstance(source, common.Field):
            target[domain] = source[domain]
        else:
            assert array_ops.is_scalar_like(source)
            target[domain] = source

    if not isinstance(domain, tuple):
        domain = named_collections.tree_map_named_collection(lambda _: domain)(target)  # type: ignore[assignment] # typing not precise enough
    impl(target, source, domain)


def _intersect_scan_args(
    *args: xtyping.MaybeNestedInTuple[core_defs.Scalar | common.Field],
) -> common.Domain:
    return embedded_common.domain_intersection(
        *[arg.domain for arg in utils.flatten_nested_tuple(args) if isinstance(arg, common.Field)]
    )


def _is_maybe_nested_in_tuple_of_scalars(
    value: object,
) -> TypeIs[xtyping.MaybeNestedInTuple[array_ops.NDValue]]:
    """Scalars or 0-d arrays, or (nested) tuples of them."""
    return all(array_ops.is_scalar_like(v) for v in utils.flatten_nested_tuple((value,)))


def _tuple_assign_value(
    pos: Sequence[common.NamedIndex],
    target: xtyping.MaybeNestedInTuple[common.MutableField],
    source: xtyping.MaybeNestedInTuple[array_ops.NDValue],
) -> None:
    @utils.tree_map
    def impl(target: common.MutableField, source: array_ops.NDValue) -> None:
        target[pos] = source

    impl(target, source)


def _tuple_at(
    pos: Sequence[common.NamedIndex],
    field: xtyping.MaybeNestedInTuple[common.Field | array_ops.NDValue],
) -> array_ops.NDValue | tuple[array_ops.NDValue | tuple, ...]:
    @named_collections.tree_map_named_collection
    def impl(field: common.Field | array_ops.NDValue) -> array_ops.NDValue:
        res = (
            field[tuple(p for p in pos if p.dim in field.domain.dims)].as_scalar()
            if isinstance(field, common.Field)
            else field
        )
        assert array_ops.is_scalar_like(res)
        return res

    return impl(field)  # type: ignore[return-value]


def _scan(
    scan_pass: Callable,
    range: tuple[common.Dimension, int, int],  # noqa: A002 # shadowing a Python built-in
    forward: bool,
    init: core_defs.Scalar | tuple,
    /,
    *args: Any,
    **kwargs: Any,
) -> common.Field | tuple:
    axis, start, stop = range
    return ScanOperator(scan_pass, forward, init, axis, common.UnitRange(start, stop))(
        *args, **kwargs
    )


# Registered here, not in `nd_array_field` like the other builtins: `nd_array_field` cannot
# import this module, which depends on it through `field_utils`.
nd_array_field.register_builtin(fbuiltins.scan, _scan)
