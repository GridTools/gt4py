# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess
import sys

import pytest

from gt4py.next import config


@pytest.fixture
def env_var():
    """Just in case another test will ever use that environment variable."""
    env_var_name = "GT4PY_TEST_ENV_VAR"
    saved = os.environ.get(env_var_name, None)
    yield env_var_name
    if saved is not None:
        os.environ[env_var_name] = saved
    else:
        _ = os.environ.pop(env_var_name, None)


@pytest.mark.parametrize("value", ["False", "false", "0", "off"])
def test_env_flag_to_bool_false(env_var, value):
    os.environ[env_var] = value
    assert config.env_flag_to_bool(env_var, default=True) is False


@pytest.mark.parametrize("value", ["True", "true", "1", "on"])
def test_env_flag_to_bool_true(env_var, value):
    os.environ[env_var] = value
    assert config.env_flag_to_bool(env_var, default=False) is True


def test_env_flag_to_bool_invalid(env_var):
    os.environ[env_var] = "invalid value"
    with pytest.raises(ValueError):
        config.env_flag_to_bool(env_var, default=False)


def test_env_flag_to_bool_unset(env_var):
    _ = os.environ.pop(env_var, None)
    assert config.env_flag_to_bool(env_var, default=False) is False


@pytest.mark.parametrize("value, expected", [(None, "False"), ("1", "True"), ("0", "False")])
def test_use_backend_allocator_layout_from_env(value, expected):
    """The layout assumption is opt-in, until GTFN supports it on all cartesian programs."""
    env = {k: v for k, v in os.environ.items() if k != "GT4PY_USE_BACKEND_ALLOCATOR_LAYOUT"}
    if value is not None:
        env["GT4PY_USE_BACKEND_ALLOCATOR_LAYOUT"] = value
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from gt4py.next import config; print(config.USE_BACKEND_ALLOCATOR_LAYOUT)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == expected


def test_python_debug_mode_warning_is_off_by_default():
    """The `python -O` hint is opt-in: an unset environment variable must disable it."""
    env = {k: v for k, v in os.environ.items() if k != "GT4PY_WARN_PYTHON_DEBUG_MODE"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from gt4py.next import config; print(config.WARN_PYTHON_DEBUG_MODE)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "False"
