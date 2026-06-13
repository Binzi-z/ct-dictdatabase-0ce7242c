"""Throwaway diagnostic: localize the compression-only lost update.

Runs three variants under compression to see which worker mix loses increments:
  V1: only partial single-key incrementers
  V2: partial incrementers + full-file churn (variable-length pad)
  V3: partial incrementers + partial readers (seed/raze the index)
Conservation only (sound): final counter must equal increments logged.
"""
from __future__ import annotations

import random
import tempfile
import threading
from collections import defaultdict

import dictdatabase as DDB

FILE = "diag"
N_KEYS = 10
ITERS = 400


def setup():
    DDB.at(FILE).create({f"k{i}": {"c": 0} for i in range(N_KEYS)}, force_overwrite=True)


def incr(seed, totals, lock):
    rnd = random.Random(seed)
    local = defaultdict(int)
    for _ in range(ITERS):
        key = f"k{rnd.randrange(N_KEYS)}"
        try:
            with DDB.at(FILE, key=key).session() as (session, v):
                v["c"] = v.get("c", 0) + 1
                session.write()
            local[key] += 1
        except Exception:
            pass
    with lock:
        for k, n in local.items():
            totals[k] += n


def reader(seed):
    rnd = random.Random(seed)
    for _ in range(ITERS):
        try:
            DDB.at(FILE, key=f"k{rnd.randrange(N_KEYS)}").read()
        except Exception:
            pass


def churn(seed):
    rnd = random.Random(seed)
    for _ in range(ITERS // 4):
        try:
            with DDB.at(FILE).session() as (session, d):
                key = f"k{rnd.randrange(N_KEYS)}"
                d[key]["pad"] = "z" * rnd.randrange(0, 20)
                session.write()
        except Exception:
            pass


def run(variant):
    """Return ('ok'|'lost'|'corrupt') for one run."""
    setup()
    totals = defaultdict(int)
    lock = threading.Lock()
    threads = [threading.Thread(target=incr, args=(t, totals, lock)) for t in range(3)]
    if variant == "V2":
        threads.append(threading.Thread(target=churn, args=(999,)))
    if variant == "V3":
        threads += [threading.Thread(target=reader, args=(50 + t,)) for t in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    try:
        final = DDB.at(FILE).read()
    except Exception:
        return "corrupt"
    for i in range(N_KEYS):
        key = f"k{i}"
        if final.get(key, {}).get("c") != totals.get(key, 0):
            return "lost"
    return "ok"


def main():
    runs = 6
    for compression in (True, False):
        DDB.config.use_compression = compression
        for variant in ("V1", "V2", "V3"):
            outcomes = defaultdict(int)
            for _ in range(runs):
                try:
                    outcomes[run(variant)] += 1
                except Exception:
                    outcomes["worker_exc"] += 1
            print(f"[compression={compression}] {variant}: {dict(outcomes)}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        DDB.config.storage_directory = tmp
        main()
