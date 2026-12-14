# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.eve.utils import strings


ESCAPES = {"u": "_", "d": ".", "c": ":"}


class TestCharEscaper:
    @pytest.fixture
    def escaper(self) -> strings.CharEscaper:
        return strings.CharEscaper(ESCAPES)

    @pytest.mark.parametrize(
        "text, escaped",
        [
            ("", ""),
            ("abc", "abc"),
            ("a_b.c:d", "a_ub_dc_cd"),
            ("_._:", "_u_d_u_c"),
            ("___", "_u_u_u"),
            ("ä_ö.ß", "ä_uö_dß"),
        ],
    )
    def test_round_trip(self, escaper, text, escaped):
        assert escaper.escape(text) == escaped
        assert escaper.unescape(escaped) == text

    @pytest.mark.parametrize("order", [["u", "d", "c"], ["c", "d", "u"], ["d", "u", "c"]])
    def test_escape_char_first_regardless_of_order(self, order):
        escaper = strings.CharEscaper({letter: ESCAPES[letter] for letter in order})
        assert escaper.escape("a_b.c:d") == "a_ub_dc_cd"

    def test_custom_escape_char(self):
        escaper = strings.CharEscaper({"p": "%", "s": " "}, escape_char="%")
        assert escaper.escape("100% sure") == "100%p%ssure"
        assert escaper.unescape("100%p%ssure") == "100% sure"

    @pytest.mark.parametrize("escape_char", ["", "__"])
    def test_invalid_escape_char(self, escape_char):
        with pytest.raises(ValueError, match="single character"):
            strings.CharEscaper({"u": "_"}, escape_char=escape_char)

    @pytest.mark.parametrize("escapes", [{"uu": "_"}, {"": "_"}, {"u": "_", "d": ".."}])
    def test_invalid_letter_or_char(self, escapes):
        with pytest.raises(ValueError, match="single characters"):
            strings.CharEscaper(escapes)

    def test_character_escaped_twice(self):
        with pytest.raises(ValueError, match="more than once"):
            strings.CharEscaper({"u": "_", "d": ".", "p": "."})

    def test_escape_char_not_escaped(self):
        with pytest.raises(ValueError, match="must be escaped"):
            strings.CharEscaper({"d": ".", "c": ":"})

    @pytest.mark.parametrize(
        "escapes", [{"u": "_", "d": ".", "p": "d"}, {"u": "_", "d": "d"}, {"_": "_", "d": "."}]
    )
    def test_escape_letter_is_an_escaped_character(self, escapes):
        with pytest.raises(ValueError, match="letters cannot be escaped characters"):
            strings.CharEscaper(escapes)

    @pytest.mark.parametrize("text", ["a_xb", "a_", "_", "a__b", "a_\nb"])
    def test_unescape_invalid(self, escaper, text):
        with pytest.raises(ValueError, match="Invalid escape"):
            escaper.unescape(text)
