"""
Throwaway reproduction of the silent partial-write data-loss bug.

SOUND invariants (no comparing of two non-atomic reads):
  (1) Conservation: each worker logs how much it added to each key's counter via
      PARTIAL (single-key) sessions. After all workers stop, every key's counter
      must equal the total logged for it. A wrong partial-write splice that reverts
      a neighbor shows up as a lost increment here.
  (2) Quiescent consistency: after workers stop, the index-based partial read of
      every key must equal the authoritative full parse, and the file must parse.

A concurrent worker also appends/deletes adjacent keys via full-file sessions to
keep index offsets shifting.
"""
from __future__ import annotations

import random
import tempfile
import threading
from collections import defaultdict

import dictdatabase as DDB

FILE = "repro"
N_KEYS = 10
ITERS = 300


def setup():
    DDB.at(FILE).create({f"k{i}": {"c": 0} for i in range(N_KEYS)}, force_overwrite=True)


def partial_incrementer(seed, totals, lock):
    rnd = random.Random(seed)
    local = defaultdict(int)
    for _ in range(ITERS):
        key = f"k{rnd.randrange(N_KEYS)}"
        try:
            with DDB.at(FILE, key=key).session() as (session, v):
                v["c"] = v.get("c", 0) + 1
                session.write()
            local[key] += 1
        except KeyError:
            pass
    with lock:
        for k, n in local.items():
            totals[k] += n


def partial_reader(seed):
    rnd = random.Random(seed)
    for _ in range(ITERS):
        key = f"k{rnd.randrange(N_KEYS)}"
        DDB.at(FILE, key=key).read()  # seeds/races the shared index under a read lock


def churn(seed):
    rnd = random.Random(seed)
    for _ in range(ITERS // 5):
        with DDB.at(FILE).session() as (session, d):
            key = f"k{rnd.randrange(N_KEYS)}"
            if key in d:
                d[key]["pad"] = "z" * rnd.randrange(0, 20)
            session.write()


def run_once():
    setup()
    totals = defaultdict(int)
    lock = threading.Lock()
    threads = []
    for t in range(3):
        threads.append(threading.Thread(target=partial_incrementer, args=(t, totals, lock)))
    for t in range(3):
        threads.append(threading.Thread(target=partial_reader, args=(50 + t,)))
    threads.append(threading.Thread(target=churn, args=(999,)))
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    violations = []
    final = DDB.at(FILE).read()
    for i in range(N_KEYS):
        key = f"k{i}"
        expected = totals.get(key, 0)
        got = final.get(key, {}).get("c")
        if got != expected:
            violations.append(f"LOST UPDATE {key}: counter={got} expected={expected}")
        partial = DDB.at(FILE, key=key).read()
        if partial != final.get(key):
            violations.append(f"QUIESCENT MISMATCH {key}: partial={partial!r} full={final.get(key)!r}")
    return violations


def main():
    for compression in (False, True):
        DDB.config.use_compression = compression
        failed = False
        for attempt in range(6):
            v = run_once()
            if v:
                failed = True
                print(f"[compression={compression}] attempt {attempt}: {len(v)} violation(s)")
                for line in v[:6]:
                    print("   ", line)
                break
        if not failed:
            print(f"[compression={compression}] no violations in 6 attempts")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        DDB.config.storage_directory = tmp
        main()
