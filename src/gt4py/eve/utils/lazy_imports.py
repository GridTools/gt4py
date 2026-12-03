# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for importing modules lazily, on first attribute access.

This module is a temporary stand-in for the explicit lazy imports of
Python 3.15 (PEP 810, e.g. `lazy import cupyx.profiler as profiler`), which
are not available in all the Python versions supported by GT4Py. Its
semantics deliberately follow PEP 810, so call sites can be migrated to the
`lazy` keyword once Python 3.15 is the minimum supported version:

- The module is imported on first use with `importlib.import_module()`, as
  a regular import statement would do. Until then it is not in `sys.modules`.
- A failed import is not cached: the next use retries it.

Differences with PEP 810:

- Only module globals bound to the proxy are rebound to the real module on
  first use (see `global_rebind`). Other references to the proxy are not
  replaced: identity checks (`is`, `==`, dict keys) on them need
  `resolve_lazy_module()` and every attribute access goes through the proxy.
- Some attributes probed by introspection tools (e.g. `__wrapped__`)
  are reported as missing instead of triggering the import.
- Availability is checked when the proxy is created (`raise_if_missing`), which
  imports the parent packages if the module is not found statically.
  PEP 810 forbids lazy imports in `try` blocks, so optional dependencies
  will still need an explicit check after migrating.

Unlike `lazy_loader.load()` or `importlib.util.LazyLoader`, the proxy is
never registered in `sys.modules`, where any scan (e.g. `inspect.getmodule()`)
would load it, a broken library would raise its `ImportError` in unrelated
code, and a subpackage could run before its parent package.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import inspect
import sys
import threading
import types
import weakref
from collections.abc import MutableMapping, Sequence
from typing import Any, Final, Literal, Optional, overload


# Sentinel for single `sys.modules` lookups (other threads can modify it)
_NOT_FOUND: Final = object()

# Private proxy attributes: resolved module and namespaces to rebind on first use.
# They shadow attributes with the same name in the real module.
_LAZY_MODULE_SLOT: Final = "_lazy_module_resolved_"
_LAZY_MODULE_REBIND_SLOT: Final = "_lazy_module_rebind_namespaces_"
_LAZY_MODULE_LOCAL_ATTRS: Final = frozenset(
    {"__name__", "__class__", _LAZY_MODULE_SLOT, _LAZY_MODULE_REBIND_SLOT}
)

# Attributes probed on arbitrary objects by introspection tools, which do not trigger the
# import of a proxy: `inspect.unwrap()`, `abc` (class attributes) and `pytest` collection.
_INTROSPECTION_PROBES: Final = frozenset(
    {
        "__bases__",
        "__isabstractmethod__",
        "__test__",
        "__wrapped__",
        "_pytestfixturefunction",  # pytest < 8.4
    }
)


# Proxies not yet resolved, by absolute module name: calls for the same module share the proxy.
# The lock guards the registry, and the rebinding and publication of resolved modules.
_unresolved_proxies: Final[weakref.WeakValueDictionary[str, _LazyModuleProxy]] = (
    weakref.WeakValueDictionary()
)
_unresolved_proxies_lock: Final = threading.RLock()


def _is_initializing(module: Any) -> bool:
    """Check if `module` is still being imported (maybe by another thread)."""
    try:
        # Skip the attribute hooks of the module (e.g. `importlib.util.LazyLoader` modules)
        spec = object.__getattribute__(module, "__spec__")
    except AttributeError:
        return False
    # `ModuleSpec._initializing` is an undocumented CPython attribute
    return bool(getattr(spec, "_initializing", False))


class _LazyModuleProxy(types.ModuleType):
    """Module stand-in importing the real module on first attribute access.

    Only `__name__`, `__class__` and the private proxy attributes are answered
    without importing. Any other access (including `__dict__`, `dir()`,
    assignment and deletion) is forwarded to the real module, except for the
    introspection probes, which are missing until the module is imported.
    """

    def __init__(self, fullname: str) -> None:
        super().__init__(fullname)
        object.__setattr__(self, _LAZY_MODULE_SLOT, None)
        object.__setattr__(self, _LAZY_MODULE_REBIND_SLOT, [])

    def _resolve(self) -> types.ModuleType:
        namespace = types.ModuleType.__getattribute__(self, "__dict__")
        module = namespace[_LAZY_MODULE_SLOT]
        if module is None:
            name = namespace["__name__"]
            module = importlib.import_module(name)
            # Do not cache a module still being initialized (proxy used during its own
            # import): if that import fails, the next access has to retry it.
            if sys.modules.get(name) is module and not _is_initializing(module):
                with _unresolved_proxies_lock:
                    # Rebind before publishing the module, so other threads using a
                    # rebound name do not find the proxy in it afterwards.
                    for target in namespace[_LAZY_MODULE_REBIND_SLOT]:
                        for key, value in list(target.items()):
                            if value is self and target.get(key) is self:
                                target[key] = module
                    namespace[_LAZY_MODULE_REBIND_SLOT] = []
                    namespace[_LAZY_MODULE_SLOT] = module
                    if _unresolved_proxies.get(name) is self:
                        del _unresolved_proxies[name]
        return module

    def __getattribute__(self, name: str) -> Any:
        if name in _LAZY_MODULE_LOCAL_ATTRS:
            return types.ModuleType.__getattribute__(self, name)
        namespace = types.ModuleType.__getattribute__(self, "__dict__")
        if (
            name in _INTROSPECTION_PROBES
            and namespace[_LAZY_MODULE_SLOT] is None
            and (
                (imported := sys.modules.get(namespace["__name__"])) is None
                or _is_initializing(imported)
            )
        ):
            raise AttributeError(name)
        try:
            module = _LazyModuleProxy._resolve(self)
        except (ImportError, AttributeError) as error:
            # Dunder probes (e.g. `hasattr(obj, "__file__")`) on a library failing to
            # import must not crash: report the attribute as missing.
            if len(name) > 4 and name.startswith("__") and name.endswith("__"):
                raise AttributeError(name) from error
            if isinstance(error, AttributeError):
                # `hasattr()` and `getattr()` with a default would hide the failed import
                module_name = namespace["__name__"]
                raise ImportError(
                    f"Lazy import of '{module_name}' failed: {error!r}", name=module_name
                ) from error
            raise
        return getattr(module, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(_LazyModuleProxy._resolve(self), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(_LazyModuleProxy._resolve(self), name)

    def __dir__(self) -> list[str]:
        return dir(_LazyModuleProxy._resolve(self))

    def __repr__(self) -> str:
        namespace = types.ModuleType.__getattribute__(self, "__dict__")
        if (module := namespace[_LAZY_MODULE_SLOT]) is not None:
            return repr(module)
        return f"<lazy module '{namespace['__name__']}' (unloaded)>"


def _find_child_module_spec(
    name: str, search_path: Sequence[str]
) -> importlib.machinery.ModuleSpec | None:
    for finder in sys.meta_path:
        find_spec = getattr(finder, "find_spec", None)
        if find_spec is None:
            continue
        try:
            spec = find_spec(name, search_path)
        except (ImportError, KeyError):
            # Some finders need the parent in `sys.modules` (e.g. `PathFinder` for
            # namespace package portions): the caller falls back to importing it.
            return None
        if spec is not None:
            return spec
    return None


def _import_parent_and_check(parent_name: str, fullname: str) -> bool:
    """Import the parent of `fullname` and check if `fullname` is importable.

    The runtime `__path__` of the parent and the `sys.modules` entries it
    creates (e.g. aliases) can differ from what is statically visible.
    """
    try:
        importlib.import_module(parent_name)
        # Registered by the parent (e.g. as an alias, maybe without `__spec__`)
        if (module := sys.modules.get(fullname, _NOT_FOUND)) is not _NOT_FOUND:
            return module is not None
        return importlib.util.find_spec(fullname) is not None
    except ModuleNotFoundError as error:
        if error.name is not None and (
            fullname == error.name or fullname.startswith(f"{error.name}.")
        ):
            return False
        raise


def _is_module_available(fullname: str) -> bool:
    """Check if `fullname` is importable, executing module code only if needed.

    Imported parents are searched through their runtime `__path__`, the others
    through the search locations of their specs. Only if the module is not
    found below a parent which is not imported (or not a package), the direct
    parent of the module is imported and the lookup retried.

    Raises:
        ImportError: if importing a parent in the fallback fails for a reason
            other than the module not being installed.
    """
    parts = fullname.split(".")
    search_path: Sequence[str] | None = None
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        is_last = i == len(parts)
        if (module := sys.modules.get(name, _NOT_FOUND)) is not _NOT_FOUND:
            if module is None:  # import explicitly blocked
                return False
            search_path = getattr(module, "__path__", None)
            if search_path is None and not is_last:
                # Not a package, but submodules can still be registered in `sys.modules`
                return _import_parent_and_check(fullname.rpartition(".")[0], fullname)
            continue

        if i == 1:
            spec = importlib.util.find_spec(name)
        else:
            assert search_path is not None
            spec = _find_child_module_spec(name, search_path)
            if spec is None:
                return _import_parent_and_check(fullname.rpartition(".")[0], fullname)
        if spec is None:
            return False
        search_path = spec.submodule_search_locations
        if search_path is None and not is_last:
            # Not a package, but its code can still register submodules in `sys.modules`
            return _import_parent_and_check(fullname.rpartition(".")[0], fullname)
    return True


@overload
def lazy_import_module(
    name: str,
    package: Optional[str] = None,
    *,
    raise_if_missing: Literal[True] = True,
    global_rebind: bool | MutableMapping[str, Any] = True,
) -> types.ModuleType: ...


@overload
def lazy_import_module(
    name: str,
    package: Optional[str] = None,
    *,
    raise_if_missing: bool,
    global_rebind: bool | MutableMapping[str, Any] = True,
) -> Optional[types.ModuleType]: ...


def lazy_import_module(
    name: str,
    package: Optional[str] = None,
    *,
    raise_if_missing: bool = True,
    global_rebind: bool | MutableMapping[str, Any] = True,
) -> Optional[types.ModuleType]:
    """Return a proxy of a module which is imported on first attribute access.

    Temporary equivalent of `lazy import <module> as <alias>` (PEP 810),
    see the module docstring. Subpackages (e.g. `"cupyx.profiler"`) need
    their own call, as with regular imports.

    Calls for the same module (after resolving relative names) share the
    proxy while it is not imported.
    The proxy is not the real module: identity checks (`is`, `==`, dict keys)
    and `importlib.reload()` need `resolve_lazy_module()`. Any attribute
    access imports the module, except `__name__`, `__class__` and a few dunder
    attributes probed by introspection tools (e.g. `__wrapped__`), which are
    reported as missing until then. For other dunder attributes, an
    `ImportError` raised by the import is turned into an `AttributeError`;
    for the rest, an `AttributeError` is turned into an `ImportError`.

    Args:
        name: Name of the module, e.g. `"cupy"`, `"jax.numpy"` or, relative to
            `package`, `".sibling"`.
        package: Anchor for relative names, as in `importlib.import_module()`.
            Defaults to the package of the caller.
        raise_if_missing: If the module is not installed, raise
            `ModuleNotFoundError` (`True`) or return `None` (`False`). Errors
            importing an installed module are raised on first access.
        global_rebind: Namespace whose names bound to the proxy are rebound
            to the real module on first use (similarly to PEP 810). `True`
            uses the globals of the caller if the call is made at module
            level (nothing is rebound for calls inside functions or classes),
            `False` disables it, and a mutable mapping is used as given. The
            namespaces of all the calls sharing the proxy are rebound. Copies
            of the proxy stored elsewhere are not replaced.

    Returns:
        A proxy module, the real module if it is already imported, or `None`
        if it is not installed and `raise_if_missing` is `False`.

    Raises:
        ModuleNotFoundError: if the module is not installed and
            `raise_if_missing` is `True`.
        ImportError: if a parent package has to be imported to find the module
            and that import fails, or a relative name cannot be resolved.
        ValueError: if `name` is not a valid module name.
        TypeError: if `global_rebind` is not a `bool` or a mutable mapping.

    Examples:
        >>> np_linalg = lazy_import_module("numpy.linalg")
        >>> int(np_linalg.det([[2.0, 0.0], [0.0, 2.0]]))
        4
        >>> lazy_import_module("not_installed_library", raise_if_missing=False) is None
        True

        Rebinding the names of a namespace on first use (by default, the
        globals of the calling module):

        >>> namespace = {}
        >>> namespace["fractions"] = lazy_import_module("fractions", global_rebind=namespace)
        >>> str(namespace["fractions"].Fraction(1, 2))
        '1/2'
        >>> is_lazy_module(namespace["fractions"])
        False

        For type checkers, call it in the `else` branch of an
        `if TYPE_CHECKING:` block containing the regular `import`.
    """
    caller_globals: Optional[dict[str, Any]] = None
    is_module_level_call = False
    if (frame := inspect.currentframe()) is not None and (caller := frame.f_back) is not None:
        caller_globals = caller.f_globals
        # At module level, the local namespace is the global one
        is_module_level_call = caller.f_locals is caller_globals
        del caller
    del frame

    fullname = name
    if name.startswith("."):
        if package is None and caller_globals is not None:
            package = caller_globals.get("__package__")
        fullname = importlib.util.resolve_name(name, package)
    if "" in fullname.split("."):  # empty or with empty components
        raise ValueError(f"Invalid module name: '{name}'.")

    rebind_namespace: Optional[MutableMapping[str, Any]] = None
    if isinstance(global_rebind, MutableMapping):
        rebind_namespace = global_rebind
    elif not isinstance(global_rebind, bool):
        raise TypeError(
            "Invalid 'global_rebind' value: expected a bool or a mutable mapping,"
            f" got '{type(global_rebind)}'."
        )
    elif global_rebind and is_module_level_call:
        rebind_namespace = caller_globals

    # A module still being imported is not returned: its proxy waits for the import
    if (module := sys.modules.get(fullname)) is not None and not _is_initializing(module):
        return module
    if not _is_module_available(fullname):
        if not raise_if_missing:
            return None
        raise ModuleNotFoundError(f"No module named '{fullname}'.", name=fullname)
    # Maybe imported by the availability check
    if (module := sys.modules.get(fullname)) is not None and not _is_initializing(module):
        return module

    with _unresolved_proxies_lock:
        if (proxy := _unresolved_proxies.get(fullname)) is None:
            proxy = _unresolved_proxies[fullname] = _LazyModuleProxy(fullname)
        if rebind_namespace is not None:
            namespaces = types.ModuleType.__getattribute__(proxy, "__dict__")[
                _LAZY_MODULE_REBIND_SLOT
            ]
            if not any(namespace is rebind_namespace for namespace in namespaces):
                namespaces.append(rebind_namespace)
    return proxy


def is_lazy_module(obj: Any) -> bool:
    """Check if `obj` is a proxy returned by `lazy_import_module()` (imported or not)."""
    return type(obj) is _LazyModuleProxy


def resolve_lazy_module(module: types.ModuleType) -> types.ModuleType:
    """Return the real module of a lazy module proxy, importing it if needed.

    Regular modules are returned unchanged. Needed wherever module identity
    matters (`is`, `==`, `in`, dict keys), since proxies only compare equal to
    themselves.
    """
    if type(module) is _LazyModuleProxy:
        return _LazyModuleProxy._resolve(module)
    return module
