"""
Deterministic regression tests for partial (single-key) data integrity.

These pin down the two defects behind the silent overwrite reported by users:
  - `Indexer.write` not shifting neighbor offsets on a key's first write.
  - Partial read/write trusting a cached index offset purely on a value-hash
    match, without checking the offset still points at *this* key in the file.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import orjson

import dictdatabase as DDB
from dictdatabase import byte_codes, indexing, io_bytes, utils


@dataclass
class Span:
	start: int
	end: int
	indent_level: int
	indent_with: str
	value_bytes: bytes


def real_value_span(name: str, key: str) -> Span:
	"""Compute the true byte span of a root key's value, mirroring io_unsafe.partial_read."""
	file_bytes = io_bytes.read(name)
	key_start, key_end = utils.find_outermost_key_in_json_bytes(file_bytes, key)
	assert key_end != -1, f"key {key} not found"
	start = key_end + (1 if file_bytes[key_end] == byte_codes.SPACE else 0)
	end = utils.seek_index_through_value_bytes(file_bytes, start)
	indent_level, indent_with = utils.detect_indentation_in_json_bytes(file_bytes, key_start)
	return Span(start, end, indent_level, indent_with, file_bytes[start:end])


def write_index(name: str, data: dict) -> None:
	"""Overwrite the on-disk index file for `name` with `data`."""
	idx = indexing.Indexer(name)
	idx.data = data
	with open(idx.path, "wb") as f:
		f.write(orjson.dumps(data))


def craft_misdirected_index(name: str, victim_key: str, target_key: str) -> None:
	"""
	Make the index entry for `victim_key` point at `target_key`'s value span, but
	carry a hash that matches the bytes living there (the target's value). This is
	the on-disk state a racing reader can leave behind, and it passes the value-hash
	check while pointing at the wrong key.
	"""
	target = real_value_span(name, target_key)
	write_index(
		name,
		{
			victim_key: [
				target.start,
				target.end,
				target.indent_level,
				target.indent_with,
				hashlib.sha256(target.value_bytes).hexdigest(),
			]
		},
	)


########################################################################################
#### Indexer offset-shift (Bug A)
########################################################################################


def test_indexer_write_shifts_neighbors_on_first_write(use_compression, use_orjson, indent):
	"""
	A key's FIRST write must still shift the offsets of keys that come after it when
	its serialized length changes. Previously the shift was gated on the key already
	being present in the index, so first writes silently left neighbor offsets stale.
	"""
	name = "test_indexer_write_shifts_neighbors_on_first_write"
	DDB.at(name).create({"x": 0}, force_overwrite=True)
	idx = indexing.Indexer(name)

	# Seed an entry for a "later" key c at [30, 35].
	idx.write("c", 30, 35, 0, "", "hash_c", old_value_end=35)
	assert idx.get("c") == [30, 35, 0, "", "hash_c"]

	# First-ever write of key b, growing the region before c by +5 bytes
	# (start=10, new end=25, old end on disk was 20 -> delta=+5).
	idx.write("b", 10, 25, 0, "", "hash_b", old_value_end=20)

	# c started after b's old end (20), so it must have shifted by +5.
	assert idx.get("c") == [35, 40, 0, "", "hash_c"]
	# b itself is recorded at the new span.
	assert idx.get("b") == [10, 25, 0, "", "hash_b"]


########################################################################################
#### Stale offset must not be trusted (Bug B / C)
########################################################################################


def test_stale_offset_not_trusted_on_read(use_compression, use_orjson, indent):
	"""
	A partial read must return the value that actually belongs to the key, even when
	the index entry has drifted onto a different (hash-matching) key's value.
	"""
	name = "test_stale_offset_not_trusted_on_read"
	DDB.at(name).create({"a": {"v": 111}, "b": {"v": 222}}, force_overwrite=True)

	# Index claims a lives where b's value is.
	craft_misdirected_index(name, victim_key="a", target_key="b")

	assert DDB.at(name, key="a").read() == {"v": 111}
	assert DDB.at(name, key="b").read() == {"v": 222}
	# Full read is authoritative and must agree.
	assert DDB.at(name).read() == {"a": {"v": 111}, "b": {"v": 222}}


def test_stale_offset_not_trusted_on_write(use_compression, use_orjson, indent):
	"""
	A partial write must not splice the new value into a neighbor's byte range because
	of a drifted index offset. This is the exact "later commit silently reverts an
	earlier one" failure: the victim key would be written, while a different key gets
	clobbered.
	"""
	name = "test_stale_offset_not_trusted_on_write"
	DDB.at(name).create({"a": {"v": 111}, "b": {"v": 222}}, force_overwrite=True)

	# Index claims a lives where b's value is.
	craft_misdirected_index(name, victim_key="a", target_key="b")

	with DDB.at(name, key="a").session() as (session, v):
		v["v"] = 999
		session.write()

	# a must be updated at its real location; b must be untouched.
	assert DDB.at(name).read() == {"a": {"v": 999}, "b": {"v": 222}}


def test_unlocatable_key_raises_and_releases_lock(use_compression, use_orjson, indent):
	"""
	If a partial session is opened on a key that does not exist at the root level, it
	must raise (not write garbage) and release the lock so a later session succeeds.
	"""
	name = "test_unlocatable_key_raises_and_releases_lock"
	DDB.at(name).create({"a": {"v": 1}}, force_overwrite=True)

	import pytest

	with pytest.raises(KeyError):
		with DDB.at(name, key="missing").session() as (session, v):
			session.write()

	# Lock was released: a normal session still works.
	with DDB.at(name, key="a").session() as (session, v):
		v["v"] = 2
		session.write()
	assert DDB.at(name).read() == {"a": {"v": 2}}
