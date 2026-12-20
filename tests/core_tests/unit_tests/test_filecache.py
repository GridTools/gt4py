# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import tempfile
import shutil

from gt4py._core import filecache


@pytest.fixture
def temp_cache():
    """Fixture to create a temporary FileCache directory and clean it up."""
    tmpdir = tempfile.mkdtemp()
    cache = filecache.FileCache(tmpdir)
    yield cache
    shutil.rmtree(tmpdir)


def test_set_and_get_item(temp_cache):
    key = "foo"
    value = {"a": 1, "b": 2}
    temp_cache[key] = value

    assert key in temp_cache
    assert temp_cache[key] == value


def test_delete_item(temp_cache):
    key = "bar"
    temp_cache[key] = 123
    assert key in temp_cache

    del temp_cache[key]
    assert key not in temp_cache

    with pytest.raises(KeyError):
        _ = temp_cache[key]


def test_keyerror_on_missing(temp_cache):
    with pytest.raises(KeyError):
        _ = temp_cache["does_not_exist"]


# --- Crash consistency ---
# An interrupted write (Ctrl-C / SIGKILL / OOM during ``pickle.dump``) can leave a
# truncated entry on disk. ``__contains__`` still reports a HIT, but reading must
# behave like a cache miss (raise ``KeyError``) instead of propagating an
# unpickling error, and the unusable entry must be evicted so the cache recovers.


def test_truncated_entry_is_treated_as_missing(temp_cache):
    key = "interrupted"
    temp_cache[key] = {"a": 1}

    # Simulate a write killed mid-``pickle.dump``: truncate the payload.
    path = temp_cache._get_path(key)
    path.write_bytes(path.read_bytes()[:4])

    with pytest.raises(KeyError):
        _ = temp_cache[key]


def test_corrupt_entry_self_heals(temp_cache):
    key = "interrupted"
    temp_cache[key] = {"a": 1}

    # A syntactically-invalid pickle (valid proto header, garbage body).
    temp_cache._get_path(key).write_bytes(b"\x80\x05garbage-not-a-pickle")

    with pytest.raises(KeyError):
        _ = temp_cache[key]

    # The unusable entry is evicted, so the cache is writable/usable again.
    assert key not in temp_cache
    temp_cache[key] = {"a": 2}
    assert temp_cache[key] == {"a": 2}


def test_get_item_takes_no_lock(temp_cache, monkeypatch):
    temp_cache["key"] = 1

    def no_lock(*args, **kwargs):
        raise AssertionError("reads must not lock")

    monkeypatch.setattr(filecache.locking, "lock", no_lock)
    assert temp_cache["key"] == 1


def test_get_item_creates_no_lock_file(temp_cache):
    temp_cache["key"] = 1
    for p in temp_cache.path.glob("*.lock"):
        p.unlink()
    before = set(temp_cache.path.iterdir())

    assert temp_cache["key"] == 1
    assert set(temp_cache.path.iterdir()) == before


def test_corrupt_entry_replaced_during_read_is_kept(temp_cache, monkeypatch):
    key = "raced"
    temp_cache[key] = {"a": 1}
    temp_cache._get_path(key).write_bytes(b"\x80\x05garbage-not-a-pickle")
    original_load = filecache.pickle.load

    def load_while_writer_replaces(f):
        temp_cache[key] = {"a": 2}
        return original_load(f)

    monkeypatch.setattr(filecache.pickle, "load", load_while_writer_replaces)
    with pytest.raises(KeyError):
        _ = temp_cache[key]
    monkeypatch.setattr(filecache.pickle, "load", original_load)

    assert temp_cache[key] == {"a": 2}


def test_delete_item_removed_concurrently_raises_keyerror(temp_cache, monkeypatch):
    key = "raced_delete"
    temp_cache[key] = 1
    real_lock = filecache.locking.lock

    def lock_after_concurrent_delete(path):
        temp_cache._get_path(key).unlink()
        return real_lock(path)

    monkeypatch.setattr(filecache.locking, "lock", lock_after_concurrent_delete)
    with pytest.raises(KeyError):
        del temp_cache[key]


def test_failed_eviction_is_still_a_miss(temp_cache, monkeypatch):
    key = "stale"
    temp_cache[key] = {"a": 1}
    temp_cache._get_path(key).write_bytes(b"\x80\x05garbage-not-a-pickle")

    def stale_lock(path):
        raise OSError(116, "Stale file handle")

    monkeypatch.setattr(filecache.locking, "lock", stale_lock)
    with pytest.raises(KeyError):
        _ = temp_cache[key]


def test_entry_raising_any_exception_on_load_is_a_miss(temp_cache):
    key = "undecodable"
    temp_cache[key] = {"a": 1}
    # Short BINUNICODE with invalid UTF-8: raises UnicodeDecodeError on load.
    temp_cache._get_path(key).write_bytes(b"\x80\x05\x8c\x02\xff\xfe.")

    with pytest.raises(KeyError):
        _ = temp_cache[key]
    assert key not in temp_cache


def test_delete_missing_item_creates_nothing(tmp_path):
    cache = filecache.FileCache(tmp_path / "cache")

    with pytest.raises(KeyError):
        del cache["missing"]
    assert not cache.path.exists()
