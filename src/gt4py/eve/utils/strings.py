# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""String utilities."""

from __future__ import annotations

import collections.abc
import enum
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Union


AnyWordsIterable = Union[str, Iterable[str]]


class CharEscaper:
    """
    Reversible escaping of single characters as `<escape_char><letter>`.

    The escape character must be one of the escaped characters, and no letter may be an escaped
    character. Then every occurrence of the escape character in the escaped text starts an escape,
    and the escaping is reversible.

    Args:
        escapes: The escaped characters by the letter that follows the escape character in
            their escape, e.g. `{"d": "."}` escapes `.` as `_d`.
        escape_char: The character that starts every escape.

    Raises:
        ValueError: If `escape_char`, a letter or an escaped character is not a single
            character, if a character is escaped twice, if `escape_char` is not escaped, or if a
            letter is also an escaped character.

    Examples:
        >>> escaper = CharEscaper({"u": "_", "d": "."})
        >>> escaper.escape("a_b.c")
        'a_ub_dc'
        >>> escaper.unescape("a_ub_dc")
        'a_b.c'
    """

    __slots__ = ("_pairs", "_pattern", "_unescapes")

    def __init__(self, escapes: Mapping[str, str], *, escape_char: str = "_") -> None:
        if len(escape_char) != 1:
            raise ValueError(f"The escape character must be a single character: '{escape_char}'.")
        for letter, char in escapes.items():
            if len(letter) != 1 or len(char) != 1:
                raise ValueError(
                    f"Escape letters and escaped characters must be single characters: "
                    f"'{letter}' -> '{char}'."
                )
        chars = list(escapes.values())
        if len(set(chars)) != len(chars):
            raise ValueError(f"A character is escaped more than once: {escapes}.")
        if escape_char not in chars:
            raise ValueError(
                f"The escape character '{escape_char}' must be escaped too, "
                f"or the escaping is not reversible: {escapes}."
            )
        # `escape` replaces one character after the other, which would escape such a letter again
        if clashes := sorted(set(escapes) & set(chars)):
            raise ValueError(
                f"Escape letters cannot be escaped characters, or the escaping is not "
                f"reversible: {clashes} in {dict(escapes)}."
            )

        self._unescapes = dict(escapes)
        # The escape character first, so the ones introduced by the other escapes are not escaped.
        self._pairs = tuple(
            (char, f"{escape_char}{letter}")
            for letter, char in sorted(escapes.items(), key=lambda item: item[1] != escape_char)
        )
        self._pattern = re.compile(f"{re.escape(escape_char)}(.?)", re.DOTALL)

    def escape(self, text: str) -> str:
        """Escape the characters of `text` that are in the table."""
        for char, escape in self._pairs:
            text = text.replace(char, escape)
        return text

    def unescape(self, text: str) -> str:
        """
        Revert `escape`.

        Raises:
            ValueError: If `text` has an escape character that does not start an escape of the
                table, e.g. a trailing one.
        """

        def replace(match: re.Match[str]) -> str:
            try:
                return self._unescapes[match[1]]
            except KeyError:
                raise ValueError(f"Invalid escape '{match[0]}' in '{text}'.") from None

        return self._pattern.sub(replace, text)


class CaseStyleConverter:
    """Utility class to convert name strings to different case styles.

    Functionality exposed through :meth:`split()`, :meth:`join()` and
    :meth:`convert()` methods.

    """

    class CASE_STYLE(enum.Enum):
        CONCATENATED = "concatenated"
        CANONICAL = "canonical"
        CAMEL = "camel"
        PASCAL = "pascal"
        SNAKE = "snake"
        KEBAB = "kebab"

    @classmethod
    def split(cls, name: str, case_style: Union[CASE_STYLE, str]) -> list[str]:
        if isinstance(case_style, str):
            case_style = cls.CASE_STYLE(case_style)
        assert isinstance(case_style, cls.CASE_STYLE)
        if case_style == cls.CASE_STYLE.CONCATENATED:
            raise ValueError("Impossible to split a simply concatenated string")

        splitter: Callable[[str], list[str]] = getattr(cls, f"split_{case_style.value}_case")
        return splitter(name)

    @classmethod
    def join(cls, words: AnyWordsIterable, case_style: Union[CASE_STYLE, str]) -> str:
        if isinstance(case_style, str):
            case_style = cls.CASE_STYLE(case_style)
        assert isinstance(case_style, cls.CASE_STYLE)
        if isinstance(words, str):
            words = [words]
        if not isinstance(words, collections.abc.Iterable):
            raise TypeError(f"'{words}' type is not a valid sequence of words")

        joiner: Callable[[AnyWordsIterable], str] = getattr(cls, f"join_{case_style.value}_case")
        return joiner(words)

    @classmethod
    def convert(
        cls, name: str, source_style: Union[CASE_STYLE, str], target_style: Union[CASE_STYLE, str]
    ) -> str:
        return cls.join(cls.split(name, source_style), target_style)

    # Following `join_...`` functions are based on:
    #    https://blog.kangz.net/posts/2016/08/31/code-generation-the-easier-way/
    #
    @staticmethod
    def join_concatenated_case(words: AnyWordsIterable) -> str:
        words = [words] if isinstance(words, str) else words
        return "".join(words).lower()

    @staticmethod
    def join_canonical_case(words: AnyWordsIterable) -> str:
        words = [words] if isinstance(words, str) else words
        return (" ".join(words)).lower()

    @staticmethod
    def join_camel_case(words: AnyWordsIterable) -> str:
        words = [words] if isinstance(words, str) else list(words)
        return words[0].lower() + "".join(word.title() for word in words[1:])

    @staticmethod
    def join_pascal_case(words: AnyWordsIterable) -> str:
        words = [words] if isinstance(words, str) else words
        return "".join(word.title() for word in words)

    @staticmethod
    def join_snake_case(words: AnyWordsIterable) -> str:
        words = [words] if isinstance(words, str) else words
        return "_".join(words).lower()

    @staticmethod
    def join_kebab_case(words: AnyWordsIterable) -> str:
        words = [words] if isinstance(words, str) else words
        return "-".join(words).lower()

    # Following `split_...`` functions are based on:
    #    https://stackoverflow.com/a/29920015/7232525
    #
    @staticmethod
    def split_canonical_case(name: str) -> list[str]:
        return name.split()

    @staticmethod
    def split_camel_case(name: str) -> list[str]:
        matches = re.finditer(".+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)", name)
        return [m.group(0) for m in matches]

    split_pascal_case = split_camel_case

    @staticmethod
    def split_snake_case(name: str) -> list[str]:
        return name.split("_")

    @staticmethod
    def split_kebab_case(name: str) -> list[str]:
        return name.split("-")
