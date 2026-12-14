# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Any, Optional, cast

from gt4py.eve import NodeTranslator, traits
from gt4py.next import errors
from gt4py.next.ffront import (
    dialect_ast_enums,
    program_ast as past,
    type_info as ffront_type_info,
    type_specifications as ts_ffront,
)
from gt4py.next.type_system import type_info, type_specifications as ts


def _ensure_no_sliced_field(entry: past.Expr) -> None:
    """
    Check that all arguments are of type past.Name or past.TupleExpr.

    In the latter case, unfold tuple.

    For example, if argument is of type past.Subscript, this function will throw an error as both slicing and domain are being applied
    """
    if not isinstance(entry, past.Name) and not isinstance(entry, past.TupleExpr):
        raise ValueError("Either only domain or slicing allowed.")
    elif isinstance(entry, past.TupleExpr):
        for param in entry.elts:
            _ensure_no_sliced_field(param)


def _is_integral_scalar(expr: past.Expr) -> bool:
    """Check that expression is an integral scalar."""
    return isinstance(expr.type, ts.ScalarType) and type_info.is_integral(expr.type)


def _validate_domain_out(
    dom: past.Dict | past.TupleExpr,
    out: ts.TypeSpec,
    is_nested: bool = False,
) -> None:
    if isinstance(dom, past.Dict):
        # Only reject tuple outputs if nested
        if is_nested and isinstance(out, ts.TupleType):
            raise ValueError("Domain dict cannot map to tuple outputs.")
        assert not (is_nested and isinstance(out, past.TupleExpr))

        if len(dom.keys_) == 0:
            raise ValueError("Empty domain not allowed.")

        for dim in dom.keys_:
            if not isinstance(dim.type, ts.DimensionType):
                raise ValueError(
                    f"Only 'Dimension' allowed in domain dictionary keys, got '{dim}' which is of type '{dim.type}'."
                )

        dict_dims = [cast(ts.DimensionType, dim.type).dim for dim in dom.keys_]

        # the result is irrelevant, the mapped function only validates
        @type_info.tree_map_type(result_collection_constructor=lambda _, elts: None)
        def _validate_field_dims(type_: ts.TypeSpec) -> None:
            # non-field leaves are invalid `out` types, but only rejected later, by the
            # check of the `out` type against the operator return type
            if isinstance(type_, ts.FieldType) and list(type_.dims) != dict_dims:
                raise ValueError(
                    f"Dimensions in out field and field domain are not equivalent: "
                    f"expected '{type_.dims}', got '{dict_dims}'."
                )

        _validate_field_dims(out)

        for domain_values in dom.values_:
            if len(domain_values.elts) != 2:
                raise ValueError(
                    f"Only 2 values allowed in domain range, got {len(domain_values.elts)}."
                )
            if any(not _is_integral_scalar(el) for el in domain_values.elts):
                raise ValueError(
                    f"Only integer values allowed in domain range, got '{domain_values.elts[0].type}' and '{domain_values.elts[1].type}'."
                )

    elif isinstance(dom, past.TupleExpr):
        if isinstance(out, ts.VarLenTupleType):
            # The fixed-length domain tuple would pin the length of the variable-length
            # output, so any call with a different length would break the program.
            raise ValueError(
                f"Per-element domain tuples are not supported for the variable-length tuple "
                f"output '{out}'; use a single domain that applies to every element."
            )
        if isinstance(out, ts.FixedLengthCollectionTypeSpec):
            # TODO(havogt): for NamedCollectionType, we assume the domain tuple is in element order
            out_elts = out.types
        else:
            raise ValueError(f"Tuple domain requires tuple output, got '{out}'.")

        if len(dom.elts) != len(out_elts):
            raise ValueError("Mismatched tuple lengths between domain and output.")

        for d, o in zip(dom.elts, out_elts, strict=True):
            assert isinstance(d, (past.Dict, past.TupleExpr))
            _validate_domain_out(d, o, is_nested=True)

    else:
        raise ValueError(f"'domain' must be Dict or TupleExpr, got {type(dom)}.")


def _validate_operator_call(new_func: past.Name, new_kwargs: dict) -> None:
    """
    Perform checks for domain and output field types.

    Keyword `out` has to be present in function call.

    Domain has to be of type dictionary, including dimensions with values expressed as tuples of 2 numbers.
    """
    if not isinstance(new_func.type, (ts_ffront.FieldOperatorType, ts_ffront.ScanOperatorType)):
        raise ValueError(
            f"Only calls to 'FieldOperators' and 'ScanOperators' "
            f"allowed in 'Program', got '{new_func.type}'."
        )

    if "out" not in new_kwargs:
        raise ValueError("Missing required keyword argument 'out'.")
    if (domain := new_kwargs.get("domain")) is not None:
        _ensure_no_sliced_field(new_kwargs["out"])
        out = new_kwargs["out"]
        assert isinstance(out, past.Expr) and out.type is not None
        _validate_domain_out(domain, out.type)


class ProgramTypeDeduction(traits.VisitorWithSymbolTableTrait, NodeTranslator):
    @classmethod
    def apply(cls, node: past.Program) -> past.Program:
        return cls().visit(node)

    def visit_Program(self, node: past.Program, **kwargs: Any) -> past.Program:
        params = self.visit(node.params, **kwargs)

        definition_type = ts.FunctionType(
            pos_only_args=[],
            pos_or_kw_args={str(param.id): param.type for param in params},
            kw_only_args={},
            returns=ts.VoidType(),
        )
        return past.Program(
            id=self.visit(node.id, **kwargs),
            type=ts_ffront.ProgramType(definition=definition_type),
            params=params,
            body=self.visit(node.body, **kwargs),
            closure_vars=self.visit(node.closure_vars, **kwargs),
            location=node.location,
        )

    def visit_Slice(self, node: past.Slice, **kwargs: Any) -> past.Slice:
        return past.Slice(
            lower=self.visit(node.lower, **kwargs),
            upper=self.visit(node.upper, **kwargs),
            step=self.visit(node.step, **kwargs),
            type=ts.DeferredType(constraint=None),
            location=node.location,
        )

    def visit_Subscript(self, node: past.Subscript, **kwargs: Any) -> past.Subscript:
        value = self.visit(node.value, **kwargs)
        slice_ = self.visit(node.slice_, **kwargs)
        new_type = value.type
        if isinstance(value.type, ts.TupleType):
            new_type = ffront_type_info.tuple_element_type(
                value.type,
                slice_.value if isinstance(slice_, past.Constant) else None,
                location=node.location,
                index_repr=str(node.slice_),
            )
        elif isinstance(value.type, ts.VarLenTupleType):
            raise errors.DSLError(
                node.location,
                f"Subscripting a variable-length tuple is not supported, got '{value.type}'.",
            )
        elif isinstance(value.type, ts.NamedCollectionType):
            raise errors.DSLError(
                node.location,
                f"Values of type '{value.type}' can not be subscripted, access the fields of "
                f"named collections by name: {', '.join(value.type.keys)}.",
            )
        elif not isinstance(value.type, ts.FieldType):
            raise errors.DSLError(
                node.location, f"Values of type '{value.type}' can not be subscripted."
            )
        return past.Subscript(value=value, slice_=slice_, type=new_type, location=node.location)

    def visit_Attribute(self, node: past.Attribute, **kwargs: Any) -> past.Attribute:
        new_value = self.visit(node.value, **kwargs)
        return past.Attribute(
            value=new_value,
            attr=node.attr,
            location=node.location,
            type=getattr(new_value.type, node.attr),
        )

    def visit_Dict(self, node: past.Dict, **kwargs: Any) -> past.Dict:
        # the only supported dict for now is in domain specification
        keys = self.visit(node.keys_, **kwargs)
        assert all(isinstance(key.type, ts.DimensionType) for key in keys)
        return past.Dict(
            keys_=keys,
            values_=self.visit(node.values_, **kwargs),
            location=node.location,
            type=ts.DomainType(dims=[key.type.dim for key in keys]),
        )

    def visit_TupleExpr(self, node: past.TupleExpr, **kwargs: Any) -> past.TupleExpr:
        elts = self.visit(node.elts, **kwargs)
        ttype = ts.TupleType(types=[elt.type for elt in elts])

        return past.TupleExpr(elts=elts, type=ttype, location=node.location)

    def _deduce_binop_type(
        self, node: past.BinOp, *, left: past.Expr, right: past.Expr, **kwargs: Any
    ) -> Optional[ts.TypeSpec]:
        logical_ops = {
            dialect_ast_enums.BinaryOperator.BIT_AND,
            dialect_ast_enums.BinaryOperator.BIT_OR,
        }
        is_compatible = type_info.is_logical if node.op in logical_ops else type_info.is_arithmetic

        # check both types compatible
        for arg in (left, right):
            if not isinstance(arg.type, ts.ScalarType) or not is_compatible(arg.type):
                raise errors.DSLError(
                    arg.location, f"Type '{arg.type}' can not be used in operator '{node.op}'."
                )

        left_type = cast(ts.ScalarType, left.type)
        right_type = cast(ts.ScalarType, right.type)

        if node.op == dialect_ast_enums.BinaryOperator.POW:
            return left_type

        if node.op == dialect_ast_enums.BinaryOperator.MOD and not type_info.is_integral(
            right_type
        ):
            raise errors.DSLError(
                arg.location,
                f"Type '{right_type}' can not be used in operator '{node.op}', it only accepts 'int'.",
            )

        try:
            return type_info.promote(left_type, right_type)
        except ValueError as ex:
            raise errors.DSLError(
                node.location,
                f"Could not promote '{left_type}' and '{right_type}' to common type"
                f" in call to '{node.op}'.",
            ) from ex

    def visit_BinOp(self, node: past.BinOp, **kwargs: Any) -> past.BinOp:
        new_left = self.visit(node.left, **kwargs)
        new_right = self.visit(node.right, **kwargs)
        new_type = self._deduce_binop_type(node, left=new_left, right=new_right)
        return past.BinOp(
            op=node.op, left=new_left, right=new_right, location=node.location, type=new_type
        )

    def visit_Call(self, node: past.Call, **kwargs: Any) -> past.Call:
        new_func = self.visit(node.func, **kwargs)
        new_args = self.visit(node.args, **kwargs)
        new_kwargs = self.visit(node.kwargs, **kwargs)

        try:
            is_operator = isinstance(
                new_func.type, (ts_ffront.FieldOperatorType, ts_ffront.ScanOperatorType)
            )
            if is_operator:
                _validate_operator_call(new_func, new_kwargs)
            arg_types = [arg.type for arg in new_args]
            kwarg_types = {
                name: expr.type
                for name, expr in new_kwargs.items()
                if not (is_operator and name in ["out", "domain"])
            }

            type_info.accepts_args(
                new_func.type, with_args=arg_types, with_kwargs=kwarg_types, raise_exception=True
            )
            return_type = ts.VoidType()
            if is_operator:
                operator_return_type = type_info.return_type(
                    new_func.type, with_args=arg_types, with_kwargs=kwarg_types
                )
                # Not equality: variadic comprehensions give a variable-length tuple return type,
                # while 'out' is a concrete tuple.
                if not type_info.is_compatible_type(operator_return_type, new_kwargs["out"].type):
                    raise ValueError(
                        "Expected keyword argument 'out' to be of "
                        f"type '{operator_return_type}', got "
                        f"'{new_kwargs['out'].type}'."
                    )
            elif new_func.id in ["minimum", "maximum"]:
                if arg_types[0] != arg_types[1]:
                    raise ValueError(
                        f"First and second argument in '{new_func.id}' must be of the same type."
                        f"Got '{arg_types[0]}' and '{arg_types[1]}'."
                    )
                return_type = arg_types[0]
            else:
                raise AssertionError(
                    "Only calls to 'FieldOperator', 'ScanOperator' or 'minimum' and 'maximum' builtins allowed."
                )

        except ValueError as ex:
            raise errors.DSLError(node.location, f"Invalid call to '{node.func.id}'.\n{ex}") from ex

        return past.Call(
            func=new_func,
            args=new_args,
            kwargs=new_kwargs,
            type=return_type,
            location=node.location,
        )

    def visit_Name(self, node: past.Name, **kwargs: Any) -> past.Name:
        symtable = kwargs["symtable"]
        if node.id not in symtable or symtable[node.id].type is None:
            raise errors.DSLError(node.location, f"Undeclared or untyped symbol '{node.id}'.")

        return past.Name(id=node.id, type=symtable[node.id].type, location=node.location)
