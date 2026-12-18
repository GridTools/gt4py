# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import contextlib
import os
import pathlib
import pickle
from typing import Any, Hashable

from gt4py._core import file_utils, locking
from gt4py.eve import utils as eve_utils


class FileCache:
    """
    Dictionary-like object for persistently caching objects on disk.
    """

    path: pathlib.Path

    def __init__(self, path: str | os.PathLike):
        self.path = pathlib.Path(path).resolve()

    def _get_path(self, key: Hashable) -> pathlib.Path:
        """Return the path where an item with `key` is stored."""
        key = eve_utils.content_hash(key)
        path = self.path / f"{key}.pkl"
        return path

    def __getitem__(self, key: Hashable) -> Any:
        # Lock-free: writers replace entries atomically, so a reader opens either a
        # whole entry or none.
        path = self._get_path(key)
        try:
            f = open(path, "rb")
        except OSError as e:
            raise KeyError(key) from e
        with f:
            try:
                opened = os.fstat(f.fileno())
            except OSError as e:
                raise KeyError(key) from e
            try:
                return pickle.load(f)
            except Exception as e:
                # An unreadable entry is a miss: drop it so the caller recomputes it,
                # unless a writer has replaced it in the meantime. Evicting while the
                # file is still open keeps its inode from being reused by such a
                # replacement.
                with contextlib.suppress(OSError):
                    self._evict_if_unchanged(path, opened)
                raise KeyError(key) from e

    def _evict_if_unchanged(self, path: pathlib.Path, opened: os.stat_result) -> None:
        with locking.lock(path):
            current = path.stat()
            if (current.st_dev, current.st_ino) == (opened.st_dev, opened.st_ino):
                path.unlink()

    def __setitem__(self, key: Hashable, value: Any) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        with locking.lock(path := self._get_path(key)):
            file_utils.atomic_write_bytes(path, pickle.dumps(value, protocol=5))

    def __delitem__(self, key: Hashable) -> None:
        if not (path := self._get_path(key)).exists():
            raise KeyError(key)
        with locking.lock(path):
            try:
                path.unlink()
            except FileNotFoundError as e:
                raise KeyError(key) from e

    def __contains__(self, key: Hashable) -> bool:
        return self._get_path(key).exists()
