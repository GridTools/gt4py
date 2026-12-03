# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import abc
import importlib
import inspect
import os
import pathlib
import random
import subprocess
import sys
import textwrap
import threading
import time
import types

import pytest

from gt4py import eve
from gt4py.eve.utils import lazy_imports


class TestLazyImportModule:
    """Tests for `lazy_import_module()` using toy packages written to `tmp_path`.

    Every toy module records its execution in `lztrace.ORDER`, so tests can
    check what was executed and in which order.
    """

    @pytest.fixture
    def make_modules(self, tmp_path, monkeypatch):
        """Return a function writing toy modules (`{"pkg/__init__.py": "source"}`) to an import path."""
        saved_modules = dict(sys.modules)
        monkeypatch.syspath_prepend(str(tmp_path))
        (tmp_path / "lztrace.py").write_text("ORDER = []\n")

        def make(files: dict[str, str]) -> pathlib.Path:
            for rel_path, source in files.items():
                path = tmp_path / rel_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(textwrap.dedent(source))
            importlib.invalidate_caches()
            return tmp_path

        yield make

        lazy_imports._unresolved_proxies.clear()
        for name in set(sys.modules) - set(saved_modules):
            del sys.modules[name]
        sys.modules.update(saved_modules)

    TRACE = "import lztrace; lztrace.ORDER.append(__name__)\n"

    @staticmethod
    def trace() -> list[str]:
        import lztrace

        return lztrace.ORDER

    def test_no_code_executed(self, make_modules):
        make_modules(
            {
                "lzpkg/__init__.py": self.TRACE,
                "lzpkg/sub/__init__.py": self.TRACE,
                "lzpkg/sub/leaf.py": self.TRACE,
            }
        )
        modules_before = set(sys.modules)

        proxy = eve.utils.lazy_import_module("lzpkg.sub.leaf")

        assert set(sys.modules) == modules_before
        assert eve.utils.is_lazy_module(proxy)
        assert isinstance(proxy, types.ModuleType)
        assert proxy.__name__ == "lzpkg.sub.leaf"
        assert repr(proxy) == "<lazy module 'lzpkg.sub.leaf' (unloaded)>"
        assert set(sys.modules) == modules_before

        assert proxy.__file__.endswith("leaf.py")
        assert self.trace() == ["lzpkg", "lzpkg.sub", "lzpkg.sub.leaf"]  # parent first
        assert repr(proxy) == repr(sys.modules["lzpkg.sub.leaf"])

    def test_already_imported(self):
        assert eve.utils.lazy_import_module("sys") is sys
        assert eve.utils.lazy_import_module("importlib.util") is importlib.util
        assert not eve.utils.is_lazy_module(sys)
        assert eve.utils.resolve_lazy_module(sys) is sys

    def test_identity(self, make_modules):
        make_modules({"lzpkg/__init__.py": "X = 1\n"})
        proxy = eve.utils.lazy_import_module("lzpkg")
        proxy_hash = hash(proxy)

        real = eve.utils.resolve_lazy_module(proxy)

        assert real is sys.modules["lzpkg"]
        assert proxy is not real
        assert proxy != real
        assert hash(proxy) == proxy_hash
        assert eve.utils.is_lazy_module(proxy)
        assert not eve.utils.is_lazy_module(real)

    def test_attribute_forwarding(self, make_modules):
        make_modules({"lzpkg/__init__.py": "X = 1\n"})
        proxy = eve.utils.lazy_import_module("lzpkg")

        proxy.Y = 2
        real = sys.modules["lzpkg"]
        assert real.Y == 2
        del proxy.X
        assert not hasattr(real, "X")
        assert vars(proxy) is vars(real)
        assert proxy.__dict__ is real.__dict__
        assert "Y" in dir(proxy)

    def test_module_getattr(self, make_modules):
        make_modules(
            {
                "lzpkg/__init__.py": """
                def __getattr__(name):
                    if name == "dynamic":
                        return "from __getattr__"
                    raise AttributeError(name)
                """
            }
        )
        assert eve.utils.lazy_import_module("lzpkg").dynamic == "from __getattr__"

    def test_circular_reexport(self, make_modules):
        # The parent re-exports from the child, while the child imports the parent.
        make_modules(
            {
                "lzpkg/__init__.py": self.TRACE + "from .sub import Y\nZ = Y * 10\n",
                "lzpkg/sub/__init__.py": self.TRACE + "import lzpkg\nY = 2\n",
            }
        )
        child = eve.utils.lazy_import_module("lzpkg.sub")
        parent = eve.utils.lazy_import_module("lzpkg")

        assert child.Y == 2  # touch the child first
        assert parent.Z == 20
        assert self.trace() == ["lzpkg", "lzpkg.sub"]
        assert sys.modules["lzpkg"].sub is eve.utils.resolve_lazy_module(child)

    def test_child_import_side_effects(self, make_modules):
        make_modules(
            {
                "lzpkg/__init__.py": "REGISTRY = []\nfrom . import reg\nN = len(REGISTRY)\n",
                "lzpkg/reg.py": "from . import REGISTRY\nREGISTRY.append(__name__)\n",
            }
        )
        _ = eve.utils.lazy_import_module("lzpkg.reg").__file__

        assert sys.modules["lzpkg"].N == 1

    def test_parent_binding_shadows_child(self, make_modules):
        make_modules(
            {
                "lzpkg/__init__.py": "from .sub import sub\n",
                "lzpkg/sub.py": "def sub(): pass\n",
            }
        )
        _ = eve.utils.lazy_import_module("lzpkg.sub").__file__

        assert isinstance(sys.modules["lzpkg"].sub, types.FunctionType)

    def test_self_replacing_module(self, make_modules):
        make_modules(
            {
                "lzpkg/__init__.py": """
                import sys, types
                sys.modules[__name__] = types.SimpleNamespace(X="wrapped")
                """
            }
        )
        proxy = eve.utils.lazy_import_module("lzpkg")

        assert proxy.X == "wrapped"
        assert proxy.X == "wrapped"

    def test_runtime_package_path(self, make_modules, tmp_path):
        make_modules(
            {
                "lzpkg/__init__.py": f"""
                import os, sys
                __path__.append({str(tmp_path / "extra")!r})
                sys.modules[__name__ + ".alias"] = os
                """,
                "extra/plug.py": "WHERE = 'extra'\n",
            }
        )

        # Not found statically: the parent is imported to look into its runtime `__path__`
        plug = eve.utils.lazy_import_module("lzpkg.plug")
        assert "lzpkg" in sys.modules
        assert plug.WHERE == "extra"

        assert eve.utils.lazy_import_module("lzpkg.alias") is os
        assert eve.utils.lazy_import_module("lzpkg.missing", raise_if_missing=False) is None
        with pytest.raises(ModuleNotFoundError):
            eve.utils.lazy_import_module("lzpkg.missing")

    def test_alias_registered_by_parent(self, make_modules):
        # The alias is looked up before the parent is imported, and it has no `__spec__`.
        make_modules(
            {
                "lzpkg/__init__.py": """
                import sys, types
                sys.modules[__name__ + ".alias"] = ALIAS = types.ModuleType(__name__ + ".alias")
                """
            }
        )
        alias = eve.utils.lazy_import_module("lzpkg.alias")

        assert alias is sys.modules["lzpkg"].ALIAS

    @pytest.mark.parametrize(
        "fullname",
        [
            "lz_not_installed",
            "lz_not_installed.child",
            "lzpkg.missing",
            "lzpkg.missing.child",
            "lzpkg.module.child",  # parent is not a package
            "typing.numpy",  # parent is an imported module, not a package
            "lzblocked",
            "lzblocked.child",
        ],
    )
    def test_missing(self, make_modules, monkeypatch, fullname):
        make_modules({"lzpkg/__init__.py": "", "lzpkg/module.py": ""})
        monkeypatch.setitem(sys.modules, "lzblocked", None)  # standard way to block an import

        assert eve.utils.lazy_import_module(fullname, raise_if_missing=False) is None
        with pytest.raises(ModuleNotFoundError):
            eve.utils.lazy_import_module(fullname)
        with pytest.raises(ModuleNotFoundError):
            eve.utils.lazy_import_module(fullname, raise_if_missing=True)
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(fullname)  # check plain import agrees

    def test_broken_parent_in_fallback(self, make_modules):
        # The child is not found statically, so the broken parent is imported at call time.
        make_modules({"lzpkg/__init__.py": "raise ImportError('broken parent')\n"})

        with pytest.raises(ImportError, match="broken parent"):
            eve.utils.lazy_import_module("lzpkg.missing", raise_if_missing=False)

    def test_broken_library(self, make_modules):
        make_modules({"lzbroken/__init__.py": "A = 1\nraise ImportError('broken library')\n"})
        proxy = eve.utils.lazy_import_module("lzbroken")

        for _ in range(2):  # errors are not cached: every access retries the import
            with pytest.raises(ImportError, match="broken library"):
                _ = proxy.A
            assert "lzbroken" not in sys.modules

        assert not hasattr(proxy, "__file__")
        with pytest.raises(TypeError):
            vars(proxy)
        inspect.stack()
        assert repr(proxy) == "<lazy module 'lzbroken' (unloaded)>"

    def test_half_initialized_module_not_cached(self, make_modules):
        # The module touches its own proxy while it is being imported, then fails.
        make_modules(
            {
                "lzholder.py": "PROXY = None\n",
                "lzhalf/__init__.py": """
                import lzholder
                lzholder.SEEN = getattr(lzholder.PROXY, "GOOD", "not yet")
                GOOD = 1
                raise ImportError("fails after being touched")
                """,
            }
        )
        import lzholder

        lzholder.PROXY = proxy = eve.utils.lazy_import_module("lzhalf")

        for _ in range(2):
            with pytest.raises(ImportError, match="fails after being touched"):
                _ = proxy.GOOD
            assert lzholder.SEEN == "not yet"

    def test_half_initialized_module_not_rebound(self, make_modules):
        make_modules(
            {
                "lzholder.py": "PROXY = None\n",
                "lzhalf/__init__.py": """
                import lzholder
                from gt4py import eve
                lzholder.SEEN = getattr(lzholder.PROXY, "GOOD", "not yet")
                lzholder.STILL_LAZY = eve.utils.is_lazy_module(lzholder.PROXY)
                GOOD = 1
                """,
            }
        )
        import lzholder

        lzholder.PROXY = eve.utils.lazy_import_module("lzhalf", global_rebind=vars(lzholder))

        assert lzholder.PROXY.GOOD == 1
        assert (lzholder.SEEN, lzholder.STILL_LAZY) == ("not yet", True)
        assert lzholder.PROXY is sys.modules["lzhalf"]

    def test_attribute_error_in_import_is_not_masked(self, make_modules):
        make_modules({"lzbroken/__init__.py": "import math\nX = 1\nmath.missing_name\n"})
        proxy = eve.utils.lazy_import_module("lzbroken")

        with pytest.raises(ImportError, match="missing_name"):
            hasattr(proxy, "X")
        with pytest.raises(ImportError, match="missing_name"):
            getattr(proxy, "X", None)
        assert not hasattr(proxy, "__file__")

    def test_module_being_imported_by_another_thread(self, make_modules):
        make_modules({"lzslow.py": "import time\ntime.sleep(0.3)\nX = 1\n"})
        thread = threading.Thread(target=importlib.import_module, args=("lzslow",))
        thread.start()
        while "lzslow" not in sys.modules and thread.is_alive():
            time.sleep(0.001)

        module = eve.utils.lazy_import_module("lzslow")  # import in progress

        assert module.X == 1  # as a plain import, it waits for the other thread
        thread.join()
        assert eve.utils.lazy_import_module("lzslow") is sys.modules["lzslow"]

    def test_invalid_global_rebind(self, make_modules):
        make_modules({"lzpkg/__init__.py": "X = 1\n"})
        with pytest.raises(TypeError, match="global_rebind"):
            eve.utils.lazy_import_module("lzpkg", global_rebind=types.ModuleType("holder"))
        with pytest.raises(TypeError, match="global_rebind"):
            eve.utils.lazy_import_module("lzpkg", global_rebind=vars(int))

    def test_package_below_non_package_parent(self, make_modules, tmp_path):
        (tmp_path / "lzdir").mkdir()
        make_modules(
            {
                "lzdir/leaf.py": "X = 1\n",
                "lzmod.py": f"""
                import sys, types
                child = types.ModuleType(__name__ + ".child")
                child.__path__ = [{str(tmp_path / "lzdir")!r}]
                sys.modules[child.__name__] = child
                """,
            }
        )
        for _ in range(2):  # same answer before and after importing the parent
            assert (
                eve.utils.lazy_import_module("lzmod.child.leaf", raise_if_missing=False) is not None
            )
            assert eve.utils.lazy_import_module("lzmod.child.nope", raise_if_missing=False) is None
        assert eve.utils.lazy_import_module("lzmod.child.leaf").X == 1

    def test_alias_registered_by_intermediate_parent(self, make_modules):
        make_modules(
            {
                "lzpkg/__init__.py": "",
                "lzpkg/ns/mod/__init__.py": """
                import sys, types
                sys.modules[__name__ + ".alias"] = types.ModuleType("alias")
                """,
            }
        )
        for _ in range(2):
            module = eve.utils.lazy_import_module("lzpkg.ns.mod.alias", raise_if_missing=False)
            assert module is sys.modules["lzpkg.ns.mod.alias"]

    @pytest.mark.parametrize("circular", [False, True])
    def test_threads(self, make_modules, circular):
        make_modules(
            {
                "lzpkg/__init__.py": (
                    "import time; time.sleep(0.002)\n"
                    + ("from .sub import Y\n" if circular else "")
                    + "X = 1\n"
                ),
                "lzpkg/sub/__init__.py": (
                    "import time; time.sleep(0.002)\n"
                    + ("import lzpkg\n" if circular else "")
                    + "Y = 2\n"
                ),
            }
        )
        rng = random.Random(42)
        for _ in range(20):
            for name in ("lzpkg.sub", "lzpkg"):
                sys.modules.pop(name, None)
            proxies = [eve.utils.lazy_import_module(name) for name in ("lzpkg", "lzpkg.sub")]
            errors: list[BaseException] = []

            def touch(delay, proxies=proxies, errors=errors):
                time.sleep(delay)
                for proxy in random.sample(proxies, 2):
                    try:
                        getattr(proxy, "X" if proxy.__name__ == "lzpkg" else "Y")
                    except Exception as error:
                        errors.append(error)

            threads = [
                threading.Thread(target=touch, args=(rng.random() / 500,), daemon=True)
                for _ in range(4)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            assert not any(thread.is_alive() for thread in threads), "deadlock"

            if not circular:
                # Concurrent imports of circular packages may fail as with plain imports
                assert not errors
            for proxy in proxies:
                cached = object.__getattribute__(proxy, "__dict__")[lazy_imports._LAZY_MODULE_SLOT]
                assert cached is None or cached is sys.modules[proxy.__name__]

    @pytest.mark.parametrize("parent_init", [False, True])
    def test_namespace_packages(self, make_modules, parent_init):
        # A namespace package (no `__init__.py`) below a parent which is not imported yet:
        # the path finder needs the parent in `sys.modules`, so the parent gets imported.
        files = {"lzns/part/leaf.py": "X = 1\n"}
        if parent_init:
            files["lzns/__init__.py"] = ""
        make_modules(files)

        leaf = eve.utils.lazy_import_module("lzns.part.leaf")  # deepest name first
        assert eve.utils.is_lazy_module(leaf)
        assert "lzns" in sys.modules
        assert "lzns.part.leaf" not in sys.modules
        part = eve.utils.lazy_import_module("lzns.part")
        assert eve.utils.lazy_import_module("lzns.missing", raise_if_missing=False) is None

        assert leaf.X == 1
        assert eve.utils.resolve_lazy_module(part) is sys.modules["lzns.part"]

    def test_target_imported_by_parent_in_fallback(self, make_modules, tmp_path):
        # Only findable through the runtime `__path__` of the parent, which also imports it:
        # the availability check imports the parent, so the real module is returned.
        make_modules(
            {
                "lzpkg/__init__.py": f"""
                __path__.append({str(tmp_path / "extra")!r})
                from . import plug
                """,
                "extra/plug.py": "WHERE = 'extra'\n",
            }
        )
        plug = eve.utils.lazy_import_module("lzpkg.plug")

        assert not eve.utils.is_lazy_module(plug)
        assert plug is sys.modules["lzpkg.plug"]

    @pytest.mark.parametrize("raise_if_missing", [True, False])
    def test_available_module_returns_proxy(self, make_modules, raise_if_missing):
        make_modules({"lzpkg/__init__.py": "X = 1\n"})
        proxy = eve.utils.lazy_import_module("lzpkg", raise_if_missing=raise_if_missing)

        assert eve.utils.is_lazy_module(proxy)
        assert proxy.X == 1

    @pytest.mark.parametrize("fullname", ["", "lzpkg.", "lzpkg..sub", ".lzpkg..sub"])
    def test_invalid_names(self, fullname):
        with pytest.raises(ValueError, match="Invalid module name"):
            eve.utils.lazy_import_module(fullname, "lzpkg", raise_if_missing=False)

    def test_relative_names(self, make_modules):
        make_modules(
            {
                "lzrel/__init__.py": "",
                "lzrel/target.py": self.TRACE + "X = 1\n",
                "lzrel/a.py": """
                from gt4py import eve
                lib = eve.utils.lazy_import_module(".target")
                """,
                "lzrel/sub/__init__.py": "",
                "lzrel/sub/b.py": """
                from gt4py import eve
                lib = eve.utils.lazy_import_module("..target")
                """,
                "lzabs.py": """
                from gt4py import eve
                lib = eve.utils.lazy_import_module("lzrel.target")
                missing = eve.utils.lazy_import_module("lzrel.sub.b", raise_if_missing=False)
                """,
            }
        )
        import lzabs
        import lzrel.a
        import lzrel.sub.b

        # Different names of the same module share the proxy
        proxy = eve.utils.lazy_import_module(".target", "lzrel")
        assert eve.utils.is_lazy_module(proxy) and proxy.__name__ == "lzrel.target"
        assert lzabs.lib is lzrel.a.lib is lzrel.sub.b.lib is proxy
        assert eve.utils.lazy_import_module(".missing", "lzrel", raise_if_missing=False) is None
        assert eve.utils.lazy_import_module(".", "lzrel") is lzrel
        assert self.trace() == []

        assert lzrel.sub.b.lib.X == 1

        real = sys.modules["lzrel.target"]
        assert lzabs.lib is lzrel.a.lib is lzrel.sub.b.lib is real

    def test_unresolvable_relative_names(self, make_modules):
        make_modules(
            {
                "lztop.py": """
                from gt4py import eve
                try:
                    eve.utils.lazy_import_module(".sibling")
                except ImportError as error:
                    ERROR = error
                """,
                "lzrel/__init__.py": "",
            }
        )
        import lztop

        assert isinstance(lztop.ERROR, ImportError)  # top-level modules have no package
        with pytest.raises(ImportError, match="beyond top-level package"):
            eve.utils.lazy_import_module("...target", "lzrel")

    def test_alias_registered_by_non_package_parent(self, make_modules):
        make_modules(
            {
                "lzmod.py": """
                import sys, types
                sys.modules[__name__ + ".child"] = CHILD = types.ModuleType(__name__ + ".child")
                """
            }
        )
        child = eve.utils.lazy_import_module("lzmod.child")

        assert child is sys.modules["lzmod"].CHILD
        assert child is importlib.import_module("lzmod.child")
        assert eve.utils.lazy_import_module("lzmod.missing", raise_if_missing=False) is None

    def test_non_import_errors_propagate(self, make_modules):
        make_modules({"lzbroken/__init__.py": "raise RuntimeError('no device')\n"})
        proxy = eve.utils.lazy_import_module("lzbroken")

        with pytest.raises(RuntimeError, match="no device"):
            _ = proxy.X
        with pytest.raises(RuntimeError, match="no device"):  # not turned into `AttributeError`
            hasattr(proxy, "__file__")
        assert "lzbroken" not in sys.modules

    def test_success_after_failure(self, make_modules, tmp_path):
        flag = tmp_path / "fail_import"
        flag.touch()
        make_modules(
            {
                "lzflaky/__init__.py": f"""
                import pathlib
                if pathlib.Path({str(flag)!r}).exists():
                    raise ImportError("transient failure")
                X = 1
                """
            }
        )
        proxy = eve.utils.lazy_import_module("lzflaky")
        for _ in range(2):
            with pytest.raises(ImportError, match="transient failure"):
                _ = proxy.X

        flag.unlink()

        assert proxy.X == 1
        assert eve.utils.resolve_lazy_module(proxy) is sys.modules["lzflaky"]

    def test_introspection_probes(self, make_modules):
        make_modules({"lzpkg/__init__.py": self.TRACE + "__wrapped__ = 1\n"})
        proxy = eve.utils.lazy_import_module("lzpkg")

        for name in (
            "__bases__",
            "__isabstractmethod__",
            "__test__",
            "__wrapped__",
            "_pytestfixturefunction",
        ):
            assert not hasattr(proxy, name)
        assert inspect.unwrap(proxy) is proxy
        assert not issubclass(type("Holder", (abc.ABC,), {"lib": proxy}), int)
        assert "lzpkg" not in sys.modules

        assert not hasattr(proxy, "__version__")  # any other dunder attribute imports
        assert self.trace() == ["lzpkg"]
        assert proxy.__wrapped__ == 1  # forwarded once imported

    def test_introspection_probes_of_imported_module(self, make_modules):
        make_modules({"lzpkg/__init__.py": "__wrapped__ = 1\n"})
        proxy = eve.utils.lazy_import_module("lzpkg")
        importlib.import_module("lzpkg")  # not through the proxy

        assert proxy.__wrapped__ == 1

    def test_pytest_collection_does_not_import(self, make_modules, tmp_path):
        make_modules(
            {
                "lzpkg/__init__.py": "X = 1\n",
                "lzcollect/test_toy.py": """
                import sys
                from gt4py import eve

                lzpkg = test_lzpkg = eve.utils.lazy_import_module("lzpkg")

                def test_not_imported():
                    assert "lzpkg" not in sys.modules
                    assert eve.utils.is_lazy_module(lzpkg)
                """,
            }
        )
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_toy.py"],
            cwd=tmp_path / "lzcollect",
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])},
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 passed" in result.stdout

    def test_global_rebind(self, make_modules):
        make_modules({"lzpkg/__init__.py": "X = 1\n", "lzother.py": "X = 2\n"})
        other = eve.utils.lazy_import_module("lzother")
        namespace: dict = {"other": other, "unrelated": 42}
        proxy = eve.utils.lazy_import_module("lzpkg", global_rebind=namespace)
        namespace["lzpkg"] = namespace["alias"] = proxy

        assert namespace["lzpkg"].__name__ == "lzpkg"  # no import, no rebinding
        assert namespace["lzpkg"] is proxy
        assert namespace["lzpkg"].X == 1

        real = sys.modules["lzpkg"]
        assert namespace["lzpkg"] is real and namespace["alias"] is real
        assert namespace["other"] is other and namespace["unrelated"] == 42
        assert proxy.X == 1  # copies of the proxy keep working
        assert eve.utils.resolve_lazy_module(proxy) is real

    USER_MODULE = """
        from gt4py import eve

        lib = alias = eve.utils.lazy_import_module("lzpkg")
        not_rebound = eve.utils.lazy_import_module("lzother", global_rebind=False)

        def in_function():
            global from_function
            from_function = eve.utils.lazy_import_module("lzfunc")

        class InClass:
            lib = eve.utils.lazy_import_module("lzclass")

        in_function()
        """

    def test_global_rebind_in_calling_module(self, make_modules):
        make_modules(
            {
                **{f"{name}.py": "X = 1\n" for name in ("lzpkg", "lzother", "lzfunc", "lzclass")},
                "lzuser.py": self.USER_MODULE,
            }
        )
        import lzuser

        names = ("lib", "alias", "not_rebound", "from_function")
        assert all(eve.utils.is_lazy_module(getattr(lzuser, name)) for name in names)
        assert eve.utils.is_lazy_module(lzuser.InClass.lib)
        assert {"lzpkg", "lzother", "lzfunc", "lzclass"}.isdisjoint(sys.modules)

        assert [getattr(lzuser, name).X for name in names] == [1, 1, 1, 1]
        assert lzuser.InClass.lib.X == 1

        assert lzuser.lib is lzuser.alias is sys.modules["lzpkg"]
        # Only calls at module level rebind the globals of the caller
        assert eve.utils.is_lazy_module(lzuser.not_rebound)
        assert eve.utils.is_lazy_module(lzuser.from_function)
        assert eve.utils.is_lazy_module(lzuser.InClass.lib)

    def test_global_rebind_shared_by_calls(self, make_modules):
        user = 'from gt4py import eve\nlib = eve.utils.lazy_import_module("lzpkg")\n'
        make_modules({"lzpkg.py": "X = 1\n", "lzuser1.py": user, "lzuser2.py": user})
        import lzuser1
        import lzuser2

        namespace: dict = {}
        namespace["lib"] = eve.utils.lazy_import_module("lzpkg", global_rebind=namespace)
        unbound = eve.utils.lazy_import_module("lzpkg", global_rebind=False)

        assert eve.utils.is_lazy_module(unbound)
        assert lzuser1.lib is lzuser2.lib is namespace["lib"] is unbound

        assert lzuser2.lib.X == 1

        real = sys.modules["lzpkg"]
        assert lzuser1.lib is lzuser2.lib is namespace["lib"] is real
        assert eve.utils.lazy_import_module("lzpkg") is real
        assert eve.utils.resolve_lazy_module(unbound) is real
        assert "lzpkg" not in lazy_imports._unresolved_proxies

    def test_new_proxy_after_module_removal(self, make_modules):
        make_modules({"lzpkg.py": "X = 1\n"})
        proxy = eve.utils.lazy_import_module("lzpkg")
        first = eve.utils.resolve_lazy_module(proxy)
        del sys.modules["lzpkg"]

        new_proxy = eve.utils.lazy_import_module("lzpkg")

        assert new_proxy is not proxy and eve.utils.is_lazy_module(new_proxy)
        assert eve.utils.resolve_lazy_module(new_proxy) is not first

    def test_global_rebind_before_publishing_module(self, make_modules):
        # Other threads must not find the proxy in a name after using it successfully.
        make_modules({"lzpkg/__init__.py": "X = 1\n"})
        resolved_at_rebind = []

        class Namespace(dict):
            def __setitem__(self, key, value):
                if not eve.utils.is_lazy_module(value):
                    proxy_vars = types.ModuleType.__getattribute__(proxy, "__dict__")
                    resolved_at_rebind.append(proxy_vars[lazy_imports._LAZY_MODULE_SLOT])
                super().__setitem__(key, value)

        namespace = Namespace()
        namespace["lzpkg"] = proxy = eve.utils.lazy_import_module("lzpkg", global_rebind=namespace)

        assert proxy.X == 1
        assert resolved_at_rebind == [None]

    def test_lazy_loader_module_not_loaded(self, make_modules):
        make_modules({"lzpkg/__init__.py": self.TRACE})
        spec = importlib.util.find_spec("lzpkg")
        spec.loader = importlib.util.LazyLoader(spec.loader)
        sys.modules["lzpkg"] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        assert eve.utils.lazy_import_module("lzpkg") is module
        assert self.trace() == []

    def test_introspection_probes_during_import_in_another_thread(self, make_modules):
        make_modules(
            {
                "lzgate.py": "import threading\nEVENT = threading.Event()\n",
                "lzslow.py": "import lzgate\nlzgate.EVENT.wait(30)\nX = 1\n",
            }
        )
        import lzgate

        proxy = eve.utils.lazy_import_module("lzslow")
        thread = threading.Thread(target=importlib.import_module, args=("lzslow",))
        thread.start()
        while "lzslow" not in sys.modules and thread.is_alive():
            time.sleep(0.001)

        assert not hasattr(proxy, "__wrapped__")  # does not wait for the import
        assert thread.is_alive()
        lzgate.EVENT.set()
        thread.join()
        assert proxy.X == 1

    def test_global_rebind_after_failure(self, make_modules, tmp_path):
        flag = tmp_path / "fail_import"
        flag.touch()
        make_modules(
            {
                "lzflaky/__init__.py": f"""
                import pathlib
                if pathlib.Path({str(flag)!r}).exists():
                    raise ImportError("transient failure")
                X = 1
                """
            }
        )
        namespace: dict = {}
        namespace["lzflaky"] = proxy = eve.utils.lazy_import_module(
            "lzflaky", global_rebind=namespace
        )
        with pytest.raises(ImportError, match="transient failure"):
            _ = proxy.X
        assert namespace["lzflaky"] is proxy

        flag.unlink()

        assert proxy.X == 1
        assert namespace["lzflaky"] is sys.modules["lzflaky"]

    def test_global_rebind_name_rebound_by_user(self, make_modules):
        make_modules({"lzpkg/__init__.py": "X = 1\n"})
        namespace: dict = {}
        proxy = eve.utils.lazy_import_module("lzpkg", global_rebind=namespace)
        namespace["lzpkg"] = "something else"

        assert proxy.X == 1
        assert namespace == {"lzpkg": "something else"}

    def test_reload(self, make_modules):
        make_modules({"lzpkg/__init__.py": "X = 1\n"})
        proxy = eve.utils.lazy_import_module("lzpkg")
        _ = proxy.X

        with pytest.raises(ImportError):  # proxies are not in `sys.modules`
            importlib.reload(proxy)
        assert importlib.reload(eve.utils.resolve_lazy_module(proxy)) is sys.modules["lzpkg"]

    def test_concurrent_calls(self, make_modules):
        make_modules(
            {
                "lzpkg/__init__.py": "import time; time.sleep(0.01)\nX = 1\n",
                "lzpkg/sub/__init__.py": "Y = 2\n",
            }
        )
        results: list[object] = []
        errors: list[BaseException] = []

        def call_and_touch(name):
            try:
                proxy = eve.utils.lazy_import_module(name)
                results.append(eve.utils.resolve_lazy_module(proxy))
            except Exception as error:
                errors.append(error)

        names = ["lzpkg", "lzpkg.sub"] * 4
        threads = [threading.Thread(target=call_and_touch, args=(n,), daemon=True) for n in names]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert not any(thread.is_alive() for thread in threads), "deadlock"
        assert not errors
        assert {id(module) for module in results} == {
            id(sys.modules["lzpkg"]),
            id(sys.modules["lzpkg.sub"]),
        }

    def test_introspection_does_not_import(self, make_modules, tmp_path):
        # Run in a subprocess: `inspect.getmodule()` (used by `inspect.stack()`) scans `sys.modules`.
        make_modules({"lzpkg/__init__.py": "raise ImportError('must not be imported')\n"})
        script = textwrap.dedent(
            """
            import inspect, sys
            from gt4py import eve
            proxy = eve.utils.lazy_import_module("lzpkg")
            inspect.stack()
            print("lzpkg" in sys.modules, eve.utils.is_lazy_module(proxy))
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])},
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.split() == ["False", "True"]
