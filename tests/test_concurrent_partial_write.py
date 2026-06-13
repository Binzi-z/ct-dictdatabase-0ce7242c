"""
Regression tests for concurrent partial-write data corruption.

Covers:
  A. Index correctness after size-changing partial writes (Fix 1)
  B. Index invalidation after full writes (Fix 2)
  C. Concurrent partial writes to different keys — threads & processes
  D. Delete + adjacent key write scenarios
  E. Merge safety (ConcurrencyError)
  F. Lock cleanup after keep-alive refresh

IMPORTANT: SessionFileKey only supports in-place mutation of dict values.
All partial-session tests use dict values and mutate them via val["key"] = ...
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, wait
from multiprocessing.pool import Pool

import pytest

import dictdatabase as DDB
from dictdatabase import indexing, io_unsafe


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _worker_partial_write(db_name: str, key: str, new_payload: dict, cfg) -> bool:
	"""Worker for multiprocessing: partial-write a single key (dict value)."""
	DDB.config.storage_directory = cfg.storage_directory
	DDB.config.use_compression = cfg.use_compression
	DDB.config.use_orjson = cfg.use_orjson
	DDB.config.indent = cfg.indent
	with DDB.at(db_name, key=key).session() as (session, val):
		val.clear()
		val.update(new_payload)
		session.write()
	return True


def _worker_partial_increment(db_name: str, key: str, n: int, cfg) -> bool:
	"""Worker: increment a counter in a key n times via partial sessions."""
	DDB.config.storage_directory = cfg.storage_directory
	DDB.config.use_compression = cfg.use_compression
	DDB.config.use_orjson = cfg.use_orjson
	DDB.config.indent = cfg.indent
	for _ in range(n):
		with DDB.at(db_name, key=key).session() as (session, val):
			val["counter"] = val.get("counter", 0) + 1
			session.write()
	return True


def _worker_full_delete_key(db_name: str, key_to_delete: str, n: int, cfg) -> bool:
	"""Worker: full session write that deletes a key, repeated n times."""
	DDB.config.storage_directory = cfg.storage_directory
	DDB.config.use_compression = cfg.use_compression
	DDB.config.use_orjson = cfg.use_orjson
	DDB.config.indent = cfg.indent
	for _ in range(n):
		with DDB.at(db_name).session() as (session, db):
			db.pop(key_to_delete, None)
			session.write()
	return True


def _index_path(db_name: str) -> str:
	normalized = db_name.replace("/", "___")
	return os.path.join(DDB.config.storage_directory, ".ddb", f"{normalized}.index")


# ===========================================================================
# A. Index Correctness (Fix 1 regression — off-by-one in Indexer.write)
# ===========================================================================


class TestIndexCorrectness:
	"""Verify that Indexer.write() correctly shifts adjacent entries."""

	def test_adjacent_keys_index_shift(self, use_compression, use_orjson, indent):
		"""Partial-write middle key 'b' with a larger value; 'c' must shift."""
		name = "idx_adjacent"
		DDB.at(name).create(
			{"a": {"v": 1}, "b": {"v": 2}, "c": {"v": 3}}, force_overwrite=True
		)

		# Read 'b' via partial session — populates index, then grow it
		with DDB.at(name, key="b").session() as (session, val):
			assert val == {"v": 2}
			val.clear()
			val.update({"nested": list(range(50))})
			session.write()

		# All three keys must be readable correctly
		assert DDB.at(name, key="a").read() == {"v": 1}
		assert DDB.at(name, key="b").read() == {"nested": list(range(50))}
		assert DDB.at(name, key="c").read() == {"v": 3}

	def test_shrinking_value_index_shift(self, use_compression, use_orjson, indent):
		"""Shrink 'a' from a large dict to a tiny one; 'b' and 'c' must shift left."""
		name = "idx_shrink"
		DDB.at(name).create(
			{"a": {"big": list(range(100))}, "b": {"s": "hello"}, "c": {"arr": [1, 2, 3]}},
			force_overwrite=True,
		)

		with DDB.at(name, key="a").session() as (session, val):
			val.clear()
			val["v"] = 42
			session.write()

		assert DDB.at(name, key="a").read() == {"v": 42}
		assert DDB.at(name, key="b").read() == {"s": "hello"}
		assert DDB.at(name, key="c").read() == {"arr": [1, 2, 3]}

	def test_repeated_partial_writes_index_consistency(self, use_compression, use_orjson, indent):
		"""5 writes to 'key_5' with varying sizes; spot-check neighbors after each."""
		name = "idx_repeated"
		data = {f"key_{i}": {"v": f"val_{i}"} for i in range(10)}
		DDB.at(name).create(data, force_overwrite=True)

		sizes = [1, 100, 5, 500, 10]
		for size in sizes:
			new_val = "x" * size
			with DDB.at(name, key="key_5").session() as (session, val):
				val.clear()
				val["data"] = new_val
				session.write()

			# Spot-check neighbors
			assert DDB.at(name, key="key_4").read() == {"v": "val_4"}
			assert DDB.at(name, key="key_5").read() == {"data": new_val}
			assert DDB.at(name, key="key_6").read() == {"v": "val_6"}

	def test_index_entry_boundary_exact(self, use_orjson):
		"""Directly construct a scenario where start_index == old_value_end.
		Pins use_compression=False so we can inspect raw bytes."""
		DDB.config.use_compression = False
		name = "idx_boundary"
		DDB.at(name).create(
			{"a": {"v": "AAAA"}, "b": {"v": "BB"}, "c": {"v": "CC"}},
			force_overwrite=True,
		)

		# Populate index for all keys via partial reads
		assert DDB.at(name, key="a").read() == {"v": "AAAA"}
		assert DDB.at(name, key="b").read() == {"v": "BB"}
		assert DDB.at(name, key="c").read() == {"v": "CC"}

		# Now grow 'b' so 'c' must shift
		with DDB.at(name, key="b").session() as (session, val):
			val.clear()
			val["data"] = "B" * 50
			session.write()

		# Verify all keys are still correct
		assert DDB.at(name, key="a").read() == {"v": "AAAA"}
		assert DDB.at(name, key="b").read() == {"data": "B" * 50}
		assert DDB.at(name, key="c").read() == {"v": "CC"}


# ===========================================================================
# B. Index Invalidation (Fix 2 regression — full write invalidates index)
# ===========================================================================


class TestIndexInvalidation:
	"""Verify that full writes delete the stale .index file."""

	def test_full_write_deletes_index(self, use_compression, use_orjson, indent):
		name = "idx_invalidate"
		DDB.at(name).create({"a": {"v": 1}, "b": {"v": 2}}, force_overwrite=True)

		# Populate index via partial read
		assert DDB.at(name, key="a").read() == {"v": 1}
		assert os.path.exists(_index_path(name)), "Index should exist after partial read"

		# Full session write should invalidate the index
		with DDB.at(name).session() as (session, db):
			db["c"] = {"v": 3}
			session.write()

		assert not os.path.exists(_index_path(name)), "Index should be deleted after full write"

	def test_full_write_then_partial_read_rebuilds(self, use_compression, use_orjson, indent):
		"""Full write deletes key, then partial reads rebuild the index."""
		name = "idx_rebuild"
		DDB.at(name).create(
			{"a": {"v": 1}, "b": {"v": 2}, "c": {"v": 3}}, force_overwrite=True
		)

		# Populate index
		assert DDB.at(name, key="b").read() == {"v": 2}

		# Full write: delete 'b', add 'd'
		with DDB.at(name).session() as (session, db):
			del db["b"]
			db["d"] = {"v": 4}
			session.write()

		# Partial reads should work (index rebuilt lazily)
		assert DDB.at(name, key="a").read() == {"v": 1}
		assert DDB.at(name, key="b").read() is None  # deleted
		assert DDB.at(name, key="c").read() == {"v": 3}
		assert DDB.at(name, key="d").read() == {"v": 4}


# ===========================================================================
# C. Concurrent Partial Writes
# ===========================================================================


class TestConcurrentPartialWrites:
	"""Stress test: multiple threads/processes partial-write different keys."""

	def test_threaded_adjacent_key_writes(self, use_compression, use_orjson, indent):
		"""2 threads partial-write adjacent keys with size changes."""
		name = "conc_thread_adj"
		DDB.at(name).create(
			{"a": {"v": "short_a"}, "b": {"v": "short_b"}, "c": {"v": "short_c"}},
			force_overwrite=True,
		)

		def write_key_a():
			for i in range(10):
				with DDB.at(name, key="a").session() as (session, val):
					val.clear()
					val["data"] = "A" * 100
					val["i"] = i
					session.write()

		def write_key_b():
			for i in range(10):
				with DDB.at(name, key="b").session() as (session, val):
					val.clear()
					val["data"] = "B" * 80
					val["i"] = i
					session.write()

		with ThreadPoolExecutor(max_workers=2) as pool:
			f1 = pool.submit(write_key_a)
			f2 = pool.submit(write_key_b)
			wait([f1, f2])
			f1.result()
			f2.result()

		a_val = DDB.at(name, key="a").read()
		b_val = DDB.at(name, key="b").read()
		assert a_val["data"] == "A" * 100
		assert b_val["data"] == "B" * 80
		assert DDB.at(name, key="c").read() == {"v": "short_c"}

	def test_multiprocess_adjacent_key_writes(self, use_compression, use_orjson):
		"""2 processes partial-write different keys via multiprocessing.Pool."""
		name = "conc_proc_adj"
		DDB.at(name).create(
			{"a": {"v": 1}, "b": {"v": 2}, "c": {"v": 3}}, force_overwrite=True
		)

		pool = Pool(processes=2)
		r1 = pool.apply_async(
			_worker_partial_write,
			args=(name, "a", {"data": "x" * 100}, DDB.config),
		)
		r2 = pool.apply_async(
			_worker_partial_write,
			args=(name, "c", {"data": "z" * 80}, DDB.config),
		)
		assert r1.get(timeout=30) is True
		assert r2.get(timeout=30) is True
		pool.close()
		pool.join()

		assert DDB.at(name, key="a").read() == {"data": "x" * 100}
		assert DDB.at(name, key="b").read() == {"v": 2}
		assert DDB.at(name, key="c").read() == {"data": "z" * 80}

	def test_partial_vs_full_concurrent(self, use_compression, use_orjson):
		"""One process does partial write, another does full write with deletion."""
		name = "conc_mixed"
		DDB.at(name).create(
			{"a": {"v": 0}, "b": {"v": 2}, "c": {"v": 3}, "d": {"v": 4}},
			force_overwrite=True,
		)

		pool = Pool(processes=2)
		r1 = pool.apply_async(
			_worker_partial_increment, args=(name, "a", 5, DDB.config)
		)
		r2 = pool.apply_async(
			_worker_full_delete_key, args=(name, "d", 3, DDB.config)
		)
		r1.get(timeout=30)
		r2.get(timeout=30)
		pool.close()
		pool.join()

		full = DDB.at(name).read()
		assert "a" in full
		assert full["a"].get("counter", 0) >= 1


# ===========================================================================
# D. Delete + Adjacent Write
# ===========================================================================


class TestDeleteAndAdjacentWrite:
	"""Deleting a key and then partial-writing an adjacent key must not corrupt."""

	def test_delete_key_then_write_adjacent(self, use_compression, use_orjson, indent):
		name = "del_adj"
		DDB.at(name).create(
			{"a": {"v": 1}, "b": {"v": 2}, "c": {"v": 3}}, force_overwrite=True
		)

		# Populate index for all keys
		DDB.at(name, key="a").read()
		DDB.at(name, key="b").read()
		DDB.at(name, key="c").read()

		# Full-write to delete 'b'
		with DDB.at(name).session() as (session, db):
			del db["b"]
			session.write()

		# Partial-write 'a' (adjacent to deleted 'b')
		with DDB.at(name, key="a").session() as (session, val):
			val["v"] = 100
			session.write()

		assert DDB.at(name, key="a").read() == {"v": 100}
		assert DDB.at(name, key="b").read() is None
		assert DDB.at(name, key="c").read() == {"v": 3}

	def test_delete_last_key_then_write_predecessor(self, use_compression, use_orjson, indent):
		name = "del_last"
		DDB.at(name).create(
			{"a": {"v": 1}, "b": {"v": 2}, "c": {"v": 3}}, force_overwrite=True
		)

		# Populate index
		DDB.at(name, key="b").read()
		DDB.at(name, key="c").read()

		# Delete 'c' (last in sort order)
		with DDB.at(name).session() as (session, db):
			del db["c"]
			session.write()

		# Partial-write 'b' (predecessor of deleted 'c')
		with DDB.at(name, key="b").session() as (session, val):
			val.clear()
			val["big"] = list(range(30))
			session.write()

		assert DDB.at(name, key="a").read() == {"v": 1}
		assert DDB.at(name, key="b").read() == {"big": list(range(30))}
		assert DDB.at(name, key="c").read() is None


# ===========================================================================
# E. Merge Safety (ConcurrencyError)
# ===========================================================================


class TestMergeSafety:
	"""Verify ConcurrencyError is raised when the file changes between read and write."""

	def test_concurrency_error_on_external_modification(self, use_compression, use_orjson, indent):
		name = "merge_ext"
		DDB.at(name).create({"a": {"v": 1}, "b": {"v": 2}}, force_overwrite=True)

		with DDB.at(name, key="a").session() as (session, val):
			# Simulate external modification (bypass lock for test purposes)
			io_unsafe.write(name, {"a": {"v": 999}, "b": {"v": 2}})

			val["v"] = 100
			with pytest.raises(io_unsafe.ConcurrencyError):
				session.write()

	def test_no_concurrency_error_without_external_change(self, use_compression, use_orjson, indent):
		"""Normal session write should NOT raise ConcurrencyError."""
		name = "merge_ok"
		DDB.at(name).create({"a": {"v": 1}, "b": {"v": 2}}, force_overwrite=True)

		with DDB.at(name, key="a").session() as (session, val):
			val["v"] = 100
			session.write()  # should not raise

		assert DDB.at(name, key="a").read() == {"v": 100}

	def test_full_session_concurrency_error(self, use_compression, use_orjson, indent):
		"""Full session should also detect external modification."""
		name = "merge_full"
		DDB.at(name).create({"a": {"v": 1}, "b": {"v": 2}}, force_overwrite=True)

		with DDB.at(name).session() as (session, db):
			# External write bypasses lock
			io_unsafe.write(name, {"a": {"v": 999}, "b": {"v": 2}})

			db["a"] = {"v": 100}
			with pytest.raises(io_unsafe.ConcurrencyError):
				session.write()


# ===========================================================================
# F. Lock Cleanup
# ===========================================================================


class TestLockCleanup:
	"""Verify no orphan lock files after unlock with keep-alive refresh."""

	def test_unlock_after_keep_alive_refresh(self, use_compression, use_orjson, indent):
		name = "lock_cleanup"
		DDB.at(name).create({"a": {"v": 1}}, force_overwrite=True)

		# Force a very short refresh interval to trigger keep-alive update
		original_interval = DDB.locking.ALIVE_LOCK_REFRESH_INTERVAL_NS
		DDB.locking.ALIVE_LOCK_REFRESH_INTERVAL_NS = 100_000_000  # 0.1 seconds

		try:
			lock = DDB.locking.WriteLock(name)
			lock._lock()

			# Hold the lock long enough for at least one keep-alive refresh
			time.sleep(0.3)

			lock._unlock()

			# Verify no orphaned .lock files for this db
			ddb_dir = os.path.join(DDB.config.storage_directory, ".ddb")
			if os.path.isdir(ddb_dir):
				normalized = name.replace("/", "___").replace(".", "____")
				lock_files = [
					f
					for f in os.listdir(ddb_dir)
					if f.endswith(".lock") and f.startswith(normalized + ".")
				]
				assert lock_files == [], f"Orphaned lock files found: {lock_files}"
		finally:
			DDB.locking.ALIVE_LOCK_REFRESH_INTERVAL_NS = original_interval
