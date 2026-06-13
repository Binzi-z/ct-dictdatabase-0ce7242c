"""
Concurrency regression tests for partial (single-key) data integrity.

These exercise the silent-overwrite bug end to end: several workers increment
per-key counters through PARTIAL (single-key) sessions while a churn worker
rewrites adjacent keys through FULL-file sessions, constantly changing value
lengths so byte offsets shift and the shared on-disk index drifts. Partial
readers race the index at the same time.

The invariants are SOUND -- they never compare two non-atomic reads taken at
different instants (which would be racy and could fail even on correct code):

  (1) Conservation: each worker reports how many increments it committed to each
      key. After every worker has stopped, each key's counter must equal the
      total reported for it. A stale-offset splice that reverts a neighbor (the
      reported bug) shows up here as a lost increment.
  (2) Quiescent consistency: once all writers have stopped, the index-based
      partial read of every key must equal the authoritative full parse, and the
      whole file must still parse as JSON.

Both compression modes are covered. A single database file is used throughout
(multi-file paths hit an unrelated, pre-existing Windows directory-glob lock
issue that is out of scope for this fix).
"""
from __future__ import annotations

import random
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from multiprocessing.pool import Pool

import dictdatabase as DDB

N_KEYS = 8


def _init_db(name: str) -> None:
	DDB.at(name).create({f"k{i}": {"c": 0} for i in range(N_KEYS)}, force_overwrite=True)


def _assert_integrity(name: str, expected: dict) -> None:
	# Authoritative full parse. Reading it at all proves the file still parses.
	final = DDB.at(name).read()
	for i in range(N_KEYS):
		key = f"k{i}"
		# (1) Conservation: no increment was silently reverted by a stale-offset splice.
		assert final[key]["c"] == expected.get(key, 0), (
			f"conservation violated for {key}: counter={final[key]['c']} expected={expected.get(key, 0)}"
		)
		# (2) Quiescent consistency: the fast partial path agrees with the full parse.
		partial = DDB.at(name, key=key).read()
		assert partial == final[key], f"quiescent mismatch for {key}: partial={partial!r} full={final[key]!r}"


########################################################################################
#### Threaded (workers share one process; counts merged under a lock)
########################################################################################


def _t_increment(name: str, seed: int, iters: int, totals: dict, lock: threading.Lock) -> bool:
	rnd = random.Random(seed)
	local: dict[str, int] = defaultdict(int)
	for _ in range(iters):
		key = f"k{rnd.randrange(N_KEYS)}"
		with DDB.at(name, key=key).session() as (session, v):
			v["c"] = v.get("c", 0) + 1
			session.write()
		local[key] += 1
	with lock:
		for k, n in local.items():
			totals[k] += n
	return True


def _t_read(name: str, seed: int, iters: int) -> bool:
	rnd = random.Random(seed)
	for _ in range(iters):
		DDB.at(name, key=f"k{rnd.randrange(N_KEYS)}").read()  # races the shared index
	return True


def _t_churn(name: str, seed: int, iters: int) -> bool:
	rnd = random.Random(seed)
	for _ in range(iters):
		with DDB.at(name).session() as (session, d):
			key = f"k{rnd.randrange(N_KEYS)}"
			d[key]["pad"] = "z" * rnd.randrange(0, 20)  # variable length -> shifts later offsets
			session.write()
	return True


def test_threaded_partial_integrity(use_compression, use_orjson):
	name = "test_threaded_partial_integrity"
	_init_db(name)
	iters = 200
	totals: dict[str, int] = defaultdict(int)
	lock = threading.Lock()
	results = []
	with ThreadPoolExecutor(max_workers=6) as pool:
		for s in range(3):
			results.append(pool.submit(_t_increment, name, s, iters, totals, lock))
		for s in range(2):
			results.append(pool.submit(_t_read, name, 50 + s, iters))
		results.append(pool.submit(_t_churn, name, 999, iters // 4))
	wait(results)
	assert [r.result() for r in results] == [True] * 6
	_assert_integrity(name, totals)


########################################################################################
#### Multiprocessing (workers report their local counts; parent aggregates)
########################################################################################


def _apply_cfg(cfg) -> None:
	DDB.config.storage_directory = cfg.storage_directory
	DDB.config.use_compression = cfg.use_compression
	DDB.config.use_orjson = cfg.use_orjson


def _mp_increment(name: str, seed: int, iters: int, cfg) -> dict:
	_apply_cfg(cfg)
	rnd = random.Random(seed)
	local: dict[str, int] = defaultdict(int)
	for _ in range(iters):
		key = f"k{rnd.randrange(N_KEYS)}"
		with DDB.at(name, key=key).session() as (session, v):
			v["c"] = v.get("c", 0) + 1
			session.write()
		local[key] += 1
	return dict(local)


def _mp_read(name: str, seed: int, iters: int, cfg) -> dict:
	_apply_cfg(cfg)
	rnd = random.Random(seed)
	for _ in range(iters):
		DDB.at(name, key=f"k{rnd.randrange(N_KEYS)}").read()
	return {}


def _mp_churn(name: str, seed: int, iters: int, cfg) -> dict:
	_apply_cfg(cfg)
	rnd = random.Random(seed)
	for _ in range(iters):
		with DDB.at(name).session() as (session, d):
			key = f"k{rnd.randrange(N_KEYS)}"
			d[key]["pad"] = "z" * rnd.randrange(0, 20)
			session.write()
	return {}


def test_multiprocessing_partial_integrity(use_compression, use_orjson):
	name = "test_multiprocessing_partial_integrity"
	_init_db(name)
	iters = 120
	results = []
	pool = Pool(processes=5)
	try:
		for s in range(3):
			results.append(pool.apply_async(_mp_increment, args=(name, s, iters, DDB.config)))
		results.append(pool.apply_async(_mp_read, args=(name, 50, iters, DDB.config)))
		results.append(pool.apply_async(_mp_churn, args=(name, 999, iters // 4, DDB.config)))
		gathered = [r.get() for r in results]
	finally:
		pool.close()
		pool.join()

	totals: dict[str, int] = defaultdict(int)
	for part in gathered:
		for k, n in part.items():
			totals[k] += n
	_assert_integrity(name, totals)
