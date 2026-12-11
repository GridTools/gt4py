# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import types
from typing import Final, NamedTuple

import numpy as np
import pytest

import gt4py.next as gtx
import gt4py.next.ffront.field_operator_ast as foast
import gt4py.next.ffront.program_ast as past
from gt4py.next import Dims, Dimension, errors, float64, where
from gt4py.next.ffront import closure_var_folding
from gt4py.next.ffront.func_to_foast import FieldOperatorParser
from gt4py.next.ffront.func_to_past import ProgramParser


I = Dimension("I")
IField = gtx.Field[Dims[I], float64]
BField = gtx.Field[Dims[I], bool]


@gtx.field_operator
def helper(a: IField) -> IField:
    return a + 1.0


helper_alias = helper
my_where = where
helpers = types.ModuleType("helpers")
helpers.helper = helper
more_helpers = types.ModuleType("more_helpers")
more_helpers.also_helper = helper
constants = types.ModuleType("constants")
exec(
    "from typing import Final\nFINAL: Final = 2.0\nPLAIN = 3.0\nFINAL_PAIR: Final = (2.0, 3.0)\n",
    vars(constants),
)

FINAL_SCALAR: Final = 2.0
FINAL_STOP: Final = 5
QUOTED_FINAL_SCALAR: "Final[float]" = 3.0
PLAIN_SCALAR = 4.0
PLAIN_STOP = 5


class Params(NamedTuple):
    x: float


@dataclasses.dataclass(frozen=True)
class Config:
    x: float


FINAL_PAIR: Final = (2.0, 3.0)
FINAL_PARAMS: Final = Params(x=2.0)
FINAL_CONFIG: Final = Config(x=2.0)


def _parse(func):
    return FieldOperatorParser.apply_to_function(func)


def _callee(node) -> str:
    return node.pre_walk_values().if_isinstance(foast.Call).to_list()[0].func.id


def _closure_symbol_ids(node) -> set[str]:
    return {symbol.id for symbol in node.closure_vars}


def test_direct_reference_is_kept():
    def testee(a: IField) -> IField:
        return helper(a)

    assert _callee(_parse(testee)) == "helper"


def test_aliased_reference_is_kept():
    def testee(a: IField) -> IField:
        return helper_alias(a)

    assert _callee(_parse(testee)) == "helper_alias"


def test_module_prefixed_builtin_is_canonicalized():
    def testee(cond: BField, a: IField, b: IField) -> IField:
        return gtx.where(cond, a, b)

    node = _parse(testee)
    assert _callee(node) == "where"
    assert "where" in _closure_symbol_ids(node)


def test_aliased_builtin_is_canonicalized():
    def testee(cond: BField, a: IField, b: IField) -> IField:
        return my_where(cond, a, b)

    node = _parse(testee)
    assert _callee(node) == "where"
    assert "where" in _closure_symbol_ids(node)


def test_module_prefixed_operator_gets_a_synthesized_name():
    def testee(a: IField) -> IField:
        return helpers.helper(a)

    def other_testee(a: IField) -> IField:
        return more_helpers.also_helper(a)

    name = closure_var_folding._operator_name(helper)
    assert name.startswith("helper_") and name.isidentifier()
    for func in (testee, other_testee):
        node = _parse(func)
        assert _callee(node) == name
        assert name in _closure_symbol_ids(node)


def test_synthesized_operator_name_does_not_depend_on_the_source_path():
    definition = helper.definition
    moved = types.FunctionType(
        definition.__code__.replace(co_filename="/elsewhere/checkout/helpers.py"),
        definition.__globals__,
    )
    assert (moved.__module__, moved.__qualname__) == (
        definition.__module__,
        definition.__qualname__,
    )
    assert closure_var_folding._operator_name_from_definition(
        moved
    ) == closure_var_folding._operator_name(helper)


def _constant_values(node) -> list:
    return [c.value for c in node.pre_walk_values().if_isinstance(foast.Constant)]


def test_final_global_scalar_is_folded():
    def testee(a: IField) -> IField:
        return a * FINAL_SCALAR + QUOTED_FINAL_SCALAR

    assert _constant_values(_parse(testee)) == [2.0, 3.0]


def test_captured_scalar_is_folded():
    captured = 5.0

    def testee(a: IField) -> IField:
        return a * captured

    assert _constant_values(_parse(testee)) == [5.0]


def test_plain_global_scalar_is_rejected():
    def testee(a: IField) -> IField:
        return a * PLAIN_SCALAR

    with pytest.raises(errors.NonConstantClosureVariableError, match="'PLAIN_SCALAR'"):
        _parse(testee)


def test_final_module_scalar_attribute_is_folded():
    def testee(a: IField) -> IField:
        return a * constants.FINAL

    assert _constant_values(_parse(testee)) == [2.0]


def test_non_final_module_scalar_attribute_is_rejected():
    def testee(a: IField) -> IField:
        return a * constants.PLAIN

    with pytest.raises(errors.NonConstantClosureVariableError, match="'constants.PLAIN'"):
        _parse(testee)


def test_third_party_module_scalar_attribute_is_rejected():
    def testee(a: IField) -> IField:
        return a * np.pi

    with pytest.raises(errors.NonConstantClosureVariableError, match="'numpy.pi'"):
        _parse(testee)


def test_scalar_in_tuple_is_rejected():
    def testee(a: IField) -> IField:
        return a * FINAL_PAIR[0]

    with pytest.raises(
        errors.UnsupportedClosureVariableError, match="'FINAL_PAIR' of type 'tuple'"
    ):
        _parse(testee)


def test_scalar_in_named_tuple_is_rejected():
    def testee(a: IField) -> IField:
        return a * FINAL_PARAMS.x

    with pytest.raises(
        errors.UnsupportedClosureVariableError, match="'FINAL_PARAMS' of type 'Params'"
    ):
        _parse(testee)


def test_scalar_in_dataclass_is_rejected():
    def testee(a: IField) -> IField:
        return a * FINAL_CONFIG.x

    with pytest.raises(
        errors.UnsupportedClosureVariableError, match="'FINAL_CONFIG' of type 'Config'"
    ):
        _parse(testee)


def test_scalar_in_captured_tuple_is_rejected():
    captured = (2.0, 3.0)

    def testee(a: IField) -> IField:
        return a * captured[0]

    with pytest.raises(errors.UnsupportedClosureVariableError, match="'captured'"):
        _parse(testee)


def test_scalar_in_module_tuple_attribute_is_rejected():
    def testee(a: IField) -> IField:
        return a * constants.FINAL_PAIR[0]

    with pytest.raises(errors.UnsupportedClosureVariableError, match="'constants.FINAL_PAIR'"):
        _parse(testee)


def test_program_scalar_in_tuple_is_rejected():
    def testee(a: IField, out: IField):
        helper(a, out=out, domain={I: (0, FINAL_PAIR[0])})

    with pytest.raises(errors.UnsupportedClosureVariableError, match="'FINAL_PAIR'"):
        ProgramParser.apply_to_function(testee)


def test_program_final_global_scalar_is_folded():
    def testee(a: IField, out: IField):
        helper(a, out=out, domain={I: (0, FINAL_STOP)})

    node = ProgramParser.apply_to_function(testee)
    assert [c.value for c in node.pre_walk_values().if_isinstance(past.Constant)] == [0, 5]


def test_program_plain_global_scalar_is_rejected():
    def testee(a: IField, out: IField):
        helper(a, out=out, domain={I: (0, PLAIN_STOP)})

    with pytest.raises(errors.NonConstantClosureVariableError, match="'PLAIN_STOP'"):
        ProgramParser.apply_to_function(testee)


def test_program_module_prefixed_operator_gets_a_synthesized_name():
    def testee(a: IField, out: IField):
        helpers.helper(a, out=out)

    node = ProgramParser.apply_to_function(testee)
    name = closure_var_folding._operator_name(helper)
    assert node.body[0].func.id == name
    assert name in _closure_symbol_ids(node)
