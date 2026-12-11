# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
The list of exception classes used in the library.

Exception classes that represent errors within an IR go here as a subclass of
:class:`DSLError`. Exception classes that represent other errors, like
the builtin ValueError, go here as well, although you should use Python's
builtin error classes if you can. Exception classes that are specific to a
certain submodule and have no use for the entire application may be better off
in that submodule as opposed to being in this file.
"""

from __future__ import annotations

import difflib
from typing import Any, ClassVar, Iterable, Optional, Self, Sequence

from gt4py.eve import SourceLocation
from gt4py.next.errors import formatting


class GT4PyError(Exception):
    @property
    def message(self) -> str:
        return self.args[0]


def _did_you_mean(name: str, candidates: Iterable[str]) -> list[str]:
    """Produce a 'Did you mean ...?' hint if `name` closely matches any candidate."""
    # Never suggest the name the user already wrote (it can appear among the
    # candidates as a same-named symbol from another SSA generation).
    matches = difflib.get_close_matches(name, [c for c in candidates if c != name], n=3, cutoff=0.6)
    if not matches:
        return []
    return [f"Did you mean {' or '.join(f'{m!r}' for m in matches)}?"]


class DSLError(GT4PyError):
    """
    Error in user code of one of the GT4Py-embedded DSLs.

    Besides the message and the primary source location, a diagnostic can carry
    optional structured payload that the formatter renders for the user.

    Attributes:
        label: Short text printed right after the carets, qualifying the marked
            code (e.g. "this has type 'bool'").
        related: Further (location, message) pairs that contribute to the error
            (e.g. the other operand of a type mismatch).
        notes: Factual background ("Note: ..."), explaining why this is an
            error.
        hints: Actionable advice ("Hint: ..."), telling the user what to do
            instead.
        code: A stable, machine-readable identifier of the error category, set
            per subclass; intended for searching documentation and for tooling.
    """

    code: ClassVar[Optional[str]] = None

    location: Optional[SourceLocation]
    label: Optional[str]
    related: list[tuple[SourceLocation, str]]
    notes: list[str]
    hints: list[str]

    def __init__(
        self,
        location: Optional[SourceLocation],
        message: str,
        *,
        label: Optional[str] = None,
        related: Sequence[tuple[SourceLocation, str]] = (),
        notes: Sequence[str] = (),
        hints: Sequence[str] = (),
    ) -> None:
        self.location = location
        self.label = label
        self.related = list(related)
        self.notes = list(notes)
        self.hints = list(hints)
        super().__init__(message)

    def with_location(self, location: Optional[SourceLocation]) -> Self:
        self.location = location
        return self

    def __str__(self) -> str:
        return formatting.format_diagnostic_parts(
            self.message,
            self.location,
            label=self.label,
            related=self.related,
            notes=self.notes,
            hints=self.hints,
        )


class UnsupportedPythonFeatureError(DSLError):
    code: ClassVar[str] = "unsupported-syntax"

    feature: str

    def __init__(
        self,
        location: Optional[SourceLocation],
        feature: str,
        *,
        notes: Sequence[str] = (),
        hints: Sequence[str] = (),
    ) -> None:
        super().__init__(
            location, f"Unsupported Python syntax: {feature}.", notes=notes, hints=hints
        )
        self.feature = feature


class UndefinedSymbolError(DSLError):
    code: ClassVar[str] = "undefined-symbol"

    sym_name: str

    def __init__(
        self,
        location: Optional[SourceLocation],
        name: str,
        *,
        candidates: Iterable[str] = (),
    ) -> None:
        super().__init__(
            location,
            f"Undeclared symbol '{name}'.",
            label="not defined at this point",
            hints=_did_you_mean(name, candidates),
        )
        self.sym_name = name


class NonConstantClosureVariableError(DSLError):
    code: ClassVar[str] = "non-constant-closure-variable"

    sym_name: str

    def __init__(self, location: Optional[SourceLocation], name: str) -> None:
        super().__init__(
            location,
            f"Scalar closure variable '{name}' is not a compile-time constant.",
            label="referenced here",
            notes=[
                (
                    "Scalars are folded into the compiled code, so only globals annotated "
                    "'Final' and variables captured from an enclosing function are accepted."
                )
            ],
            hints=[
                (
                    "Annotate the global as 'Final', or group the constants in a "
                    "'FrozenNamespace' or an 'Enum'."
                )
            ],
        )
        self.sym_name = name


class UnsupportedClosureVariableError(DSLError):
    code: ClassVar[str] = "unsupported-closure-variable"

    sym_name: str

    def __init__(self, location: Optional[SourceLocation], name: str, type_name: str) -> None:
        super().__init__(
            location,
            f"Closure variable '{name}' of type '{type_name}' holds scalars, which is not supported.",
            label="referenced here",
            notes=[
                (
                    "Scalars from the enclosing scope are folded into the compiled code, which "
                    "is done only for a scalar on its own or in a 'FrozenNamespace' or an 'Enum'."
                )
            ],
            hints=[
                (
                    "Group the constants in a 'FrozenNamespace' or an 'Enum', or pass the value "
                    "as an argument."
                )
            ],
        )
        self.sym_name = name


class MissingAttributeError(DSLError):
    attr_name: str

    def __init__(self, location: Optional[SourceLocation], attr_name: str) -> None:
        super().__init__(location, f"Object does not have attribute '{attr_name}'.")
        self.attr_name = attr_name


class MissingArgumentError(DSLError):
    arg_name: str
    is_kwarg: bool

    def __init__(self, location: Optional[SourceLocation], arg_name: str, is_kwarg: bool) -> None:
        super().__init__(
            location, f"Expected {'keyword-' if is_kwarg else ''}argument '{arg_name}'."
        )
        self.attr_name = arg_name
        self.is_kwarg = is_kwarg


class DSLTypeError(DSLError):
    # Note: no '__init__' override, so that subclasses inherit the full structured
    # signature of 'DSLError' ('label', 'related', 'notes', 'hints').
    pass


class MissingParameterAnnotationError(DSLTypeError):
    param_name: str

    def __init__(self, location: Optional[SourceLocation], param_name: str) -> None:
        super().__init__(location, f"Parameter '{param_name}' is missing type annotations.")
        self.param_name = param_name


class InvalidAnnotationError(DSLTypeError):
    code: ClassVar[str] = "invalid-annotation"

    annotation: Any

    def __init__(
        self,
        location: Optional[SourceLocation],
        annotation: Any,
        *,
        description: str = "type annotation",
        reason: Optional[str] = None,
    ) -> None:
        super().__init__(
            location,
            f"Invalid {description}: '{annotation}'.",
            label="not a valid GT4Py type",
            notes=(reason,) if reason else (),
            hints=(
                (
                    "Use a GT4Py type, e.g. a scalar type like 'float64', a "
                    "'Field[Dims[IDim], float64]', or a tuple of those."
                ),
            ),
        )
        self.annotation = annotation


class InvalidParameterAnnotationError(DSLTypeError):
    param_name: str
    annotated_type: Any

    def __init__(self, location: Optional[SourceLocation], param_name: str, type_: Any) -> None:
        super().__init__(
            location, f"Parameter '{param_name}' has invalid type annotation '{type_}'."
        )
        self.param_name = param_name
        self.annotated_type = type_


class CompilationError(GT4PyError):
    def __init__(self, compilation_error: str) -> None:
        super().__init__(f"See attached compilation log.\n{compilation_error}")


class EmbeddedExecutionError(GT4PyError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
