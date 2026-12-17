# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import itertools
import re

import pytest

from gt4py.next.otf import codegen_utils


class TestCodegenName:
    """`codegen_name` must be injective: a collision means two dimensions sharing a symbol."""

    @pytest.mark.parametrize(
        "tag, expected",
        [
            ("IDim", "IDim"),
            ("mod.V2E.Local", "mod_dV2E_dLocal"),
            ("mod:V2E.Local", "mod_cV2E_dLocal"),
            ("a.b_c", "a_db_uc"),
            ("a_b.c", "a_ub_dc"),
            ("my__mod.X", "my_u_umod_dX"),
            ("_CONST_DIM", "_uCONST_uDIM"),
            # a parametrized tag: the brackets must not survive into the identifier
            (
                "gt4py.next.common.dimensions:Owner[pkg:K]",
                "gt4py_dnext_dcommon_ddimensions_cOwner_lpkg_cK_r",
            ),
        ],
    )
    def test_known_values(self, tag, expected):
        assert codegen_utils.codegen_name(tag) == expected

    def test_injective_on_escape_lookalikes(self):
        """Tags that look like the escape sequences themselves must still be told apart."""
        tags = ["_u", "_d", "_c", "_l", "_r", "a_ud.b", "_ud_du", "..", "__", "[]", "a[b.c]"]
        tags += ["_l[_r]", "a:_c", "u", ".", "_"]
        assert len({codegen_utils.codegen_name(tag) for tag in tags}) == len(tags)

    def test_output_is_an_identifier_for_the_tag_of_a_dimension(self):
        for tag in ["mod:V2E.Local", "a.b_c", "_CONST_DIM", "pkg:sub.Dim", "mod:Owner[mod:K]"]:
            assert re.fullmatch(r"[A-Za-z_]\w*", codegen_utils.codegen_name(tag)), tag

    @pytest.mark.parametrize("name", ["class", "A-B", "1x", "a b"])
    def test_other_characters_are_kept(self, name):
        # the name of an offset is not validated: it only has to avoid the escaped characters
        assert codegen_utils.codegen_name(name) == name

    def test_injective_exhaustively(self):
        """
        Exhaustive over the characters that can actually collide, to a length that covers
        every interaction between them.
        """
        # every character a tag can contain that needs escaping, plus the escape letters
        alphabet = "a._:[]<>budclr"
        seen: dict[str, str] = {}
        for length in range(1, 5):
            for tag in map("".join, itertools.product(alphabet, repeat=length)):
                mangled = codegen_utils.codegen_name(tag)
                assert mangled not in seen, (
                    f"collision: {seen.get(mangled)!r} and {tag!r} both map to {mangled!r}"
                )
                seen[mangled] = tag
        assert len(seen) == sum(len(alphabet) ** n for n in range(1, 5))

    @pytest.mark.parametrize("tag", ["IDim", "a_b.c", "mod:V2E.Local", "pkg:Owner[pkg:K]", ""])
    def test_tag_round_trip(self, tag):
        assert codegen_utils.tag_from_codegen_name(codegen_utils.codegen_name(tag)) == tag

    def test_function_local_dimension_tag_round_trip(self):
        tag = "__main__:make.<locals>.L"
        generated = codegen_utils.codegen_name(tag)
        assert generated.isidentifier()
        assert codegen_utils.tag_from_codegen_name(generated) == tag

    @pytest.mark.parametrize("name", ["a_", "a_x", "a__b"])
    def test_tag_from_an_unmangled_name(self, name):
        with pytest.raises(ValueError, match=f"'{name}' is not a mangled dimension or offset tag"):
            codegen_utils.tag_from_codegen_name(name)
