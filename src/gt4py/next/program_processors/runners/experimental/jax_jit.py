# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Embedded execution of programs and field operators under `jax.jit`.

Fields, connectivities and scalars are arguments of the jitted function; the
`Dimension`s of the offset provider and the parameters in `static_params` are static.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Sequence
from typing import Any, cast

import jax
import jax.numpy as jnp

from gt4py._core import ndarray_utils as core_ndarray_utils
from gt4py.next import backend as next_backend
from gt4py.next.embedded import nd_array_field


# `common.Field` and `common.Connectivity` are runtime-checkable protocols: `isinstance` against
# them inspects every protocol member, too slow for a check on each argument of each call.
def _is_field(x: Any) -> bool:
    return isinstance(x, nd_array_field.NdArrayField)


@dataclasses.dataclass(frozen=True)
class _Alias:
    """A field that was passed before, at leaf `index` of the arguments."""

    index: int


jax.tree_util.register_static(_Alias)


def _is_field_or_alias(x: Any) -> bool:
    return isinstance(x, nd_array_field.NdArrayField | _Alias)


def _mark_aliases(tree: Any) -> Any:
    leaves, treedef = jax.tree.flatten(tree, is_leaf=_is_field)
    first: dict[int, int] = {}
    aliased = False
    for i, leaf in enumerate(leaves):
        if _is_field(leaf) and (index := first.setdefault(id(leaf), i)) != i:
            leaves[i] = _Alias(index)
            aliased = True
    return jax.tree.unflatten(treedef, leaves) if aliased else tree


def _resolve_aliases(tree: Any) -> Any:
    leaves, treedef = jax.tree.flatten(tree, is_leaf=_is_field_or_alias)
    return jax.tree.unflatten(
        treedef, [leaves[leaf.index] if isinstance(leaf, _Alias) else leaf for leaf in leaves]
    )


def _assignable_fields(tree: Any) -> list[nd_array_field.NdArrayField]:
    return [
        leaf
        for leaf in jax.tree.leaves(tree, is_leaf=_is_field)
        if _is_field(leaf) and not isinstance(leaf, nd_array_field.NdArrayConnectivityField)
    ]


@dataclasses.dataclass(frozen=True, kw_only=True)
class JaxJitBackend(next_backend.EmbeddedBackend):
    """
    Runs programs and field operators embedded, under `jax.jit`.

    JAX arrays are immutable, so an assignment to an `out` field gives it a new
    buffer: the jitted function returns the new buffer of each field it assigned
    to, and the caller's fields get them. A field passed more than once is one
    field in the trace, so its aliases see the assignment.

    The buffers of the fields in the parameters named in `donate` are donated to
    XLA, which can then write the results into them instead of copying: see
    `with_donation`.
    """

    donate: tuple[str, ...] = ()

    def with_donation(self, *params: str) -> JaxJitBackend:
        """
        Return this backend donating the buffers of the fields in `params`.

        A donated buffer is invalid after the call, so every donated field gets the
        buffer the call returns for it, also when it was not written. Arrays taken
        from a donated field with `ndarray` before the call are invalid afterwards.
        """
        return dataclasses.replace(
            self, name=f"{self.name}[donate={','.join(params)}]", donate=params
        )

    def wrap(
        self,
        entry: Callable[..., None],
        signature: inspect.Signature,
        static_params: Sequence[str],
    ) -> Callable[..., None]:
        if unknown := set(self.donate) - signature.parameters.keys():
            raise ValueError(f"Cannot donate {sorted(unknown)}: not parameters of the entry point.")
        if static := set(self.donate) & set(static_params):
            raise ValueError(f"Cannot donate the static parameters {sorted(static)}.")

        def traced(*args: Any, **kwargs: Any) -> list[Any]:
            fields = _assignable_fields((args, kwargs))
            arguments = signature.bind(*args, **kwargs).arguments
            donated = {
                id(field)
                for field in _assignable_fields(
                    [arguments[name] for name in self.donate if name in arguments]
                )
            }
            buffers = [field.ndarray for field in fields]
            args, kwargs = _resolve_aliases((args, kwargs))
            entry(*args, **kwargs)
            return [
                field.ndarray if field.ndarray is not buffer or id(field) in donated else None
                for field, buffer in zip(fields, buffers, strict=True)
            ]

        traced.__signature__ = signature  # type: ignore[attr-defined] # for `static_argnames`
        jitted = jax.jit(traced, static_argnames=tuple(static_params), donate_argnames=self.donate)

        def run(*args: Any, **kwargs: Any) -> None:
            args, kwargs = _mark_aliases((args, kwargs))
            try:
                new_buffers = jitted(*args, **kwargs)
            except (
                jax.errors.ConcretizationTypeError,
                jax.errors.TracerIntegerConversionError,
            ) as error:
                error.add_note(next_backend.TRACED_ARGUMENT_NOTE)
                raise
            for field, buffer in zip(_assignable_fields((args, kwargs)), new_buffers, strict=True):
                if buffer is not None:
                    field._set_buffer(buffer)

        run.__wrapped__ = jitted  # type: ignore[attr-defined]
        return run


jax_jit = JaxJitBackend(name="jax_jit", allocator=cast(core_ndarray_utils.ArrayNamespace, jnp))
