#!/usr/bin/env python3
"""Generate a randomized operation trace from the ORIGINAL RadixPrefixCache, with the state after every op.

Usage: gen_radix_trace.py <mini-sglang-repo> <page_size> <seed> <num_ops> <out.json>
The original repo is only imported (never modified); see oracle_env.py for the one monkeypatch needed.

Trace entry: {"op": ..., args..., "result": ..., "evictable": int, "protected": int, "tree": <canonical dump>}
`tree` is the full tree as nested [key, value, ref_count, children...] sorted by first-page key, so the C++
replay can compare the *entire structure* after every operation, not just sizes.
Timestamps are not compared (they are wall-clock in the original, a logical clock in C++); instead the trace
records the access order, and the C++ side checks eviction against an LRU model derived from it.
"""
import json, os, random, sys

repo, page_size, seed, n_ops, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle_env
torch = oracle_env.setup(repo)
from minisgl.kvcache.radix_cache import RadixPrefixCache
oracle_env.new_ctx(page_size)

rng = random.Random(seed)
cache = RadixPrefixCache(torch.device("cpu"))
VOCAB = 4  # tiny vocabulary => lots of shared prefixes and splits

def dump(node):
    ch = sorted(node.children.values(), key=lambda c: c._key[:page_size].tolist())
    return [node._key.tolist() if not node.is_root() else [], node._value.tolist() if not node.is_root() else [],
            node.ref_count, [dump(c) for c in ch]]

next_slot = [1000]
# Handles get a stable, monotonically increasing id when created; lock/unlock/drop refer to that id, so the C++
# replay does not have to mirror any pool bookkeeping.
locked = {}          # id -> handle currently locked (so unlock is always legal)
unlocked = {}        # id -> handle obtained but not locked (valid only until the next evict; dropped on evict)
next_hid = [0]
trace = []

def new_handle(h):
    hid = next_hid[0]; next_hid[0] += 1
    unlocked[hid] = h
    return hid

def rand_ids():
    n = rng.randint(1, 12 * page_size)
    return [rng.randrange(VOCAB) for _ in range(n)]

def record(entry):
    si = cache.size_info
    entry.update(evictable=si.evictable_size, protected=si.protected_size, tree=dump(cache.root_node))
    trace.append(entry)

for _ in range(n_ops):
    op = rng.choices(["insert", "match", "lock", "unlock", "evict"], weights=[4, 4, 3, 3, 2])[0]
    if op == "insert":
        ids = rand_ids()
        slots = list(range(next_slot[0], next_slot[0] + len(ids))); next_slot[0] += len(ids)
        r = cache.insert_prefix(torch.tensor(ids, dtype=torch.int32), torch.tensor(slots, dtype=torch.int32))
        record(dict(op="insert", ids=ids, slots=slots, cached_len=r.cached_len, handle_len=r.handle.cached_len,
                    hid=new_handle(r.handle)))
    elif op == "match":
        ids = rand_ids()
        h = cache.match_prefix(torch.tensor(ids, dtype=torch.int32)).cuda_handle
        record(dict(op="match", ids=ids, handle_len=h.cached_len, matched=(h.get_matched_indices().tolist() if h.cached_len > 0 else []),  # original raises on an empty match; callers guard with cached_len>0
                    
                    hid=new_handle(h)))
    elif op == "lock" and unlocked:
        hid = rng.choice(sorted(unlocked)); h = unlocked.pop(hid)
        cache.lock_handle(h); locked[hid] = h
        record(dict(op="lock", hid=hid))
    elif op == "unlock" and locked:
        hid = rng.choice(sorted(locked)); h = locked.pop(hid)
        cache.lock_handle(h, unlock=True); unlocked[hid] = h
        record(dict(op="unlock", hid=hid))
    elif op == "evict":
        ev = cache.size_info.evictable_size
        if ev == 0: continue
        size = rng.randint(1, ev)
        freed = cache.evict(size).tolist()
        # evict invalidates every UNLOCKED handle (original docstring); locked ones stay valid. Record which
        # ids were dropped so the replay discards exactly the same set.
        dropped = sorted(unlocked); unlocked.clear()
        record(dict(op="evict", size=size, freed=freed, dropped=dropped))
    else:
        continue
    # index of handles must be replayable: record the pool contents implicitly via order of creation
json.dump(dict(page_size=page_size, seed=seed, ops=trace), open(out, "w"))
print(f"wrote {len(trace)} ops to {out}")
