# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import types
from typing import Final

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import errors, where

from next_tests.integration_tests import cases
from next_tests.integration_tests.cases import cartesian_case
from next_tests.integration_tests.cases_utils import exec_alloc_descriptor


def test_constant_closure_vars_with_frozen_namespace(cartesian_case):
    from gt4py.eve.utils import FrozenNamespace

    constants = FrozenNamespace(PI=np.float64(3.142), E=np.float64(2.718))

    @gtx.field_operator
    def consume_constants(input: cases.IFloatField) -> cases.IFloatField:
        return constants.PI * constants.E * input

    cases.verify_with_default_data(
        cartesian_case, consume_constants, ref=lambda input: constants.PI * constants.E * input
    )


def test_constant_closure_vars_with_enums(cartesian_case):
    import enum

    class Constants(np.float64, enum.Enum):
        PI = 3.142
        E = 2.718

    @gtx.field_operator
    def consume_constants(input: cases.IFloatField) -> cases.IFloatField:
        return Constants.PI * Constants.E * input

    cases.verify_with_default_data(
        cartesian_case, consume_constants, ref=lambda input: Constants.PI * Constants.E * input
    )


def test_module_prefixed_builtin(cartesian_case):
    @gtx.field_operator
    def select(a: cases.IFloatField, b: cases.IFloatField) -> cases.IFloatField:
        return gtx.where(a > b, a, b)

    cases.verify_with_default_data(cartesian_case, select, ref=lambda a, b: np.where(a > b, a, b))


def test_aliased_builtin(cartesian_case):
    my_where = where

    @gtx.field_operator
    def select(a: cases.IFloatField, b: cases.IFloatField) -> cases.IFloatField:
        return my_where(a > b, a, b)

    cases.verify_with_default_data(cartesian_case, select, ref=lambda a, b: np.where(a > b, a, b))


def test_module_prefixed_type_constructor(cartesian_case):
    @gtx.field_operator
    def shifted(a: cases.IFloatField) -> cases.IFloatField:
        return a + gtx.float64(1)

    cases.verify_with_default_data(cartesian_case, shifted, ref=lambda a: a + 1.0)


_FINAL_OFFSET: Final = 2.0

#: stand-in for a module of constants ('import constants')
constants_module = types.ModuleType("constants_module")
exec("from typing import Final\nOFFSET: Final = 3.0\n", vars(constants_module))


def test_final_global_scalar(cartesian_case):
    @gtx.field_operator
    def offset(a: cases.IFloatField) -> cases.IFloatField:
        return a + _FINAL_OFFSET

    cases.verify_with_default_data(cartesian_case, offset, ref=lambda a: a + 2.0)


def test_final_module_attribute_scalar(cartesian_case):
    @gtx.field_operator
    def offset(a: cases.IFloatField) -> cases.IFloatField:
        return a + constants_module.OFFSET

    cases.verify_with_default_data(cartesian_case, offset, ref=lambda a: a + 3.0)


def _make_scale(factor: float):
    @gtx.field_operator
    def scale(a: cases.IFloatField) -> cases.IFloatField:
        return a * factor

    return scale


def test_captured_scalar(cartesian_case):
    scale_by_two, scale_by_three = _make_scale(2.0), _make_scale(3.0)
    cases.verify_with_default_data(cartesian_case, scale_by_two, ref=lambda a: a * 2.0)
    cases.verify_with_default_data(cartesian_case, scale_by_three, ref=lambda a: a * 3.0)


def test_captured_scalars_of_two_factory_instances_in_one_program(cartesian_case):
    scale_by_two, scale_by_three = _make_scale(2.0), _make_scale(3.0)

    @gtx.program
    def prog(a: cases.IFloatField, out2: cases.IFloatField, out3: cases.IFloatField):
        scale_by_two(a, out=out2)
        scale_by_three(a, out=out3)

    a = cases.allocate(cartesian_case, prog, "a")()
    out2 = cases.allocate(cartesian_case, prog, "out2")()
    out3 = cases.allocate(cartesian_case, prog, "out3")()
    cases.verify(
        cartesian_case,
        prog,
        a,
        out2,
        out3,
        inout=(out2, out3),
        ref=(a.asnumpy() * 2.0, a.asnumpy() * 3.0),
    )


def _make_wrapper(op):
    @gtx.field_operator
    def wrapper(a: cases.IFloatField) -> cases.IFloatField:
        return op(a)

    return wrapper


def test_captured_operators_of_two_factory_instances_in_one_program_error():
    wrap_increment, wrap_double = _make_wrapper(_increment), _make_wrapper(_double)

    @gtx.program
    def prog(a: cases.IFloatField, out1: cases.IFloatField, out2: cases.IFloatField):
        wrap_increment(a, out=out1)
        wrap_double(a, out=out2)

    with pytest.raises(NotImplementedError, match="Collisions: 'op'"):
        prog.gtir


def test_module_prefixed_operators_of_two_factory_instances_in_one_program_error():
    factory_module = types.ModuleType("factory_module")
    factory_module.scale_by_two = _make_scale(2.0)
    factory_module.scale_by_three = _make_scale(3.0)

    @gtx.field_operator
    def use_two(a: cases.IFloatField) -> cases.IFloatField:
        return factory_module.scale_by_two(a)

    @gtx.field_operator
    def use_three(a: cases.IFloatField) -> cases.IFloatField:
        return factory_module.scale_by_three(a)

    @gtx.program
    def prog(a: cases.IFloatField, out1: cases.IFloatField, out2: cases.IFloatField):
        use_two(a, out=out1)
        use_three(a, out=out2)

    with pytest.raises(NotImplementedError, match="Collisions: 'scale_"):
        prog.gtir


def test_non_final_module_attribute_scalar_error():
    with pytest.raises(errors.NonConstantClosureVariableError, match="'numpy.pi'"):

        @gtx.field_operator
        def offset(a: cases.IFloatField) -> cases.IFloatField:
            return a + np.pi


@gtx.field_operator
def _increment(a: cases.IFloatField) -> cases.IFloatField:
    return a + 1.0


@gtx.field_operator
def _double(a: cases.IFloatField) -> cases.IFloatField:
    return a * 2.0


#: stand-in for a real helper module ('import helpers')
helpers_module = types.ModuleType("helpers_module")
helpers_module.increment = _increment

increment_alias = _increment


def test_module_prefixed_field_operator(cartesian_case):
    @gtx.field_operator
    def wrapper(a: cases.IFloatField) -> cases.IFloatField:
        return helpers_module.increment(a)

    cases.verify_with_default_data(cartesian_case, wrapper, ref=lambda a: a + 1.0)


def test_aliased_field_operator(cartesian_case):
    @gtx.field_operator
    def wrapper(a: cases.IFloatField) -> cases.IFloatField:
        return increment_alias(a)

    cases.verify_with_default_data(cartesian_case, wrapper, ref=lambda a: a + 1.0)


def test_same_field_operator_under_two_names(cartesian_case):
    also_increment = increment_alias

    @gtx.field_operator
    def wrapper(a: cases.IFloatField) -> cases.IFloatField:
        return increment_alias(a) + also_increment(a)

    cases.verify_with_default_data(cartesian_case, wrapper, ref=lambda a: 2 * (a + 1.0))


def test_same_named_field_operators_from_different_modules(cartesian_case):
    from ....artifacts.dummy_package import dummy_module, other_dummy_module

    @gtx.field_operator
    def use_first(a: cases.IKField) -> cases.IKField:
        return dummy_module.field_op_sample(a)

    @gtx.field_operator
    def use_second(a: cases.IKField) -> cases.IKField:
        return other_dummy_module.field_op_sample(a)

    @gtx.program
    def prog(a: cases.IKField, out1: cases.IKField, out2: cases.IKField):
        use_first(a, out=out1)
        use_second(a, out=out2)

    a = cases.allocate(cartesian_case, prog, "a")()
    out1 = cases.allocate(cartesian_case, prog, "out1")()
    out2 = cases.allocate(cartesian_case, prog, "out2")()
    cases.verify(
        cartesian_case,
        prog,
        a,
        out1,
        out2,
        inout=(out1, out2),
        ref=(a.asnumpy(), a.asnumpy() + a.asnumpy()),
    )


def test_aliased_field_operator_in_program(cartesian_case):
    @gtx.program
    def prog(a: cases.IFloatField, out: cases.IFloatField):
        increment_alias(a, out=out)

    a = cases.allocate(cartesian_case, prog, "a")()
    out = cases.allocate(cartesian_case, prog, "out")()
    cases.verify(cartesian_case, prog, a, out, inout=out, ref=a.asnumpy() + 1.0)


@gtx.field_operator
def _identity(a: cases.IField) -> cases.IField:
    return a


_FINAL_STOP: Final = 5


def _verify_identity_up_to(cartesian_case, prog, start: int, stop: int) -> None:
    a = cases.allocate(cartesian_case, prog, "a")()
    out = cases.allocate(cartesian_case, prog, "out")()
    ref = out.asnumpy().copy()
    ref[start:stop] = a.asnumpy()[start:stop]
    cases.verify(cartesian_case, prog, a, out, inout=out, ref=ref)


def test_final_global_scalar_in_program_domain(cartesian_case):
    @gtx.program
    def prog(a: cases.IField, out: cases.IField):
        _identity(a, out=out, domain={cases.IDim: (1, _FINAL_STOP)})

    _verify_identity_up_to(cartesian_case, prog, 1, 5)


def test_enum_members_in_program_domain(cartesian_case):
    import enum

    class Bounds(enum.IntEnum):
        START = 1
        STOP = 4

    @gtx.program
    def prog(a: cases.IField, out: cases.IField):
        _identity(a, out=out, domain={cases.IDim: (Bounds.START, Bounds.STOP)})

    _verify_identity_up_to(cartesian_case, prog, 1, 4)


def _make_program(stop: int):
    @gtx.program
    def prog(a: cases.IField, out: cases.IField):
        _identity(a, out=out, domain={cases.IDim: (0, stop)})

    return prog


def test_captured_scalar_in_program_domain(cartesian_case):
    _verify_identity_up_to(cartesian_case, _make_program(2), 0, 2)
    _verify_identity_up_to(cartesian_case, _make_program(4), 0, 4)


def test_module_prefixed_field_operator_in_program(cartesian_case):
    @gtx.program
    def prog(a: cases.IFloatField, out: cases.IFloatField):
        helpers_module.increment(a, out=out)

    a = cases.allocate(cartesian_case, prog, "a")()
    out = cases.allocate(cartesian_case, prog, "out")()
    cases.verify(cartesian_case, prog, a, out, inout=out, ref=a.asnumpy() + 1.0)


_PLAIN_STOP = 5


def test_plain_global_scalar_in_program_error():
    with pytest.raises(errors.NonConstantClosureVariableError, match="'_PLAIN_STOP'"):

        @gtx.program
        def prog(a: cases.IField, out: cases.IField):
            _identity(a, out=out, domain={cases.IDim: (0, _PLAIN_STOP)})


def test_module_prefixed_builtin_shadowed_by_local_error():
    with pytest.raises(errors.DSLError, match="shadowed"):

        @gtx.field_operator
        def select(a: cases.IFloatField, b: cases.IFloatField) -> cases.IFloatField:
            where = a > b
            return gtx.where(where, a, b)
