# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.next import common
from gt4py.next.otf import codegen_utils
from gt4py.next.otf.binding import nanobind
from gt4py.next.type_system import type_specifications as ts

from next_tests.unit_tests.otf_tests.compilation_tests.build_systems_tests.conftest import (
    program_source_example,
)


def test_bindings(program_source_example):
    module = nanobind.create_bindings(program_source_example, None)
    assert module.library_deps[0].name == "nanobind"


class IDim(common.CartesianDimension): ...


class _Namespace:
    class Nested(common.Dimension): ...  # a dot in the tag


_STAGGERED_IDIM = common.flip_staggered(IDim)  # brackets and colons in the tag
_FLOAT = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)


@pytest.mark.parametrize("dim", [IDim, _Namespace.Nested, _STAGGERED_IDIM])
def test_make_argument_names_the_dimensions_by_their_mangled_tags(dim):
    argument = nanobind.make_argument("field", ts.FieldType(dims=[dim], dtype=_FLOAT), None)

    assert isinstance(argument, nanobind.BufferSID)
    (spec,) = argument.dimensions
    assert spec.name == codegen_utils.codegen_name(dim.tag)
    assert nanobind.BindingCodeGenerator.apply(spec) == f"generated::{spec.name}_t"
    # the mangled tag is an identifier
    assert spec.name.isidentifier()


def test_make_argument_names_the_dimensions_of_the_elements_of_a_tuple():
    type_ = ts.TupleType(
        types=[
            ts.FieldType(dims=[IDim], dtype=_FLOAT),
            ts.FieldType(dims=[_Namespace.Nested], dtype=_FLOAT),
        ]
    )
    argument = nanobind.make_argument("args", type_, None)

    assert isinstance(argument, nanobind.Tuple)
    names = [elem.dimensions[0].name for elem in argument.elems]
    assert names == [
        codegen_utils.codegen_name(IDim.tag),
        codegen_utils.codegen_name(_Namespace.Nested.tag),
    ]
