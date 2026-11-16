#!/usr/bin/env python3
"""Drive the ORIGINAL scheduler managers (CacheManager/TableManager/PrefillManager/DecodeManager) on CPU with a
randomized workload and record the full observable state after every step.

usage: gen_sched_trace.py <mini-sglang-repo> <page_size> <cache_type> <seed> <num_steps> <out.json>

The step logic mirrors python/minisgl/scheduler/scheduler.py (_schedule_next_batch, _prepare_batch's
allocate_paged, engine.forward_batch's complete_one, _forward's filter_reqs, _process_last_data). The GPU
forward is replaced by "pretend the model produced token X". EOS/finish and aborts are decided by the
generator and recorded as events, so the C++ side replays the identical decisions.
"""
import json, os, random, sys

repo, page_size, cache_type, seed, n_steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle_env
torch = oracle_env.setup(repo)
oracle_env.new_ctx(page_size)
from minisgl.core import Batch, Req, SamplingParams
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import ChunkedReq, PrefillManager
from minisgl.scheduler.table import TableManager

rng = random.Random(seed)
NUM_PAGES = rng.choice([16, 24, 40])
MAX_REQS = rng.choice([3, 4, 6])
# the page table must have room for whole pages: a request's last page is allocated in full
MAX_SEQ = max(96, 2 * page_size)
MAX_SEQ = (MAX_SEQ + page_size - 1) // page_size * page_size   # page-table width (>= a full last page)
PREFILL_BUDGET = rng.choice([8, 16, 32])
VOCAB = 3          # tiny: lots of prefix sharing
EOS = 2

# Engine: self.max_seq_len = min(config.max_seq_len, num_tokens). A request longer than the whole pool could never be
# admitted and would starve the queue (head-of-line), so the original makes that impossible; the oracle inputs must
# obey the same precondition or the comparison is meaningless.
ADMIT_LIMIT = min(MAX_SEQ, NUM_PAGES * page_size)
page_table = torch.zeros((MAX_REQS + 1, MAX_SEQ), dtype=torch.int32)
cm = CacheManager(NUM_PAGES, page_size, page_table, cache_type)
tm = TableManager(MAX_REQS, page_table)
dm = DecodeManager(page_size)
pm = PrefillManager(cm, tm, dm)

class U:  # stands in for UserMsg
    def __init__(self, uid, ids, sp): self.uid, self.input_ids, self.sampling_params = uid, ids, sp

finished_reqs = set()
last = None          # (batch, next_tokens) produced by the previous step, processed in the next one (overlap-style)
next_uid = [0]
trace = []

def free_req_resources(req):
    tm.free(req.table_idx)
    cm.cache_req(req, finished=True)

def snapshot():
    return dict(
        free_slots=cm.free_slots.tolist(),
        page_table=page_table.tolist(),
        token_pool=tm.token_pool.tolist(),
        table_free=sorted(tm._free_slots),
        table_free_order=list(tm._free_slots),
        pending=[dict(uid=p.uid, chunked=None if p.chunked_req is None else
                      dict(table_idx=p.chunked_req.table_idx, cached_len=p.chunked_req.cached_len, device_len=p.chunked_req.device_len))
                 for p in pm.pending_list],
        running=sorted(r.uid for r in dm.running_reqs),
        size_info=[cm.prefix_cache.size_info.evictable_size, cm.prefix_cache.size_info.protected_size],
        idle=(not pm.pending_list and not dm.running_reqs and last is None),
        available=cm.available_size,
        inflight=dm.inflight_tokens,
    )

def req_state(r):
    return dict(uid=r.uid, table_idx=r.table_idx, cached_len=r.cached_len, device_len=r.device_len,
                max_device_len=r.max_device_len, chunked=isinstance(r, ChunkedReq),
                handle_len=r.cache_handle.cached_len, input_ids=r.input_ids.tolist())

for step in range(n_steps):
    events = []
    # 1) external events: arrivals and aborts
    for _ in range(rng.choice([0, 0, 0, 0, 0, 1, 1])):
        n = rng.randint(2, 3 * page_size + 8)
        ids = [rng.randrange(VOCAB) for _ in range(n)]
        sp = SamplingParams(max_tokens=rng.randint(2, 14))
        uid = next_uid[0]; next_uid[0] += 1
        if n + sp.max_tokens > ADMIT_LIMIT: continue
        events.append(dict(kind="arrive", uid=uid, ids=ids, max_tokens=sp.max_tokens))
        pm.add_one_req(U(uid, torch.tensor(ids, dtype=torch.int32), sp))
    abort_uid = None
    if next_uid[0] and rng.random() < 0.12:
        abort_uid = rng.randrange(next_uid[0])
        # KNOWN DEFECT IN THE ORIGINAL (see docs/spikes.md, Phase 2): aborting a request whose previous-step result
        # has not been processed yet can free it twice (abort frees it but does not add it to `finished_reqs`; if
        # that result then finishes the request, _process_last_data frees it again -> the table row lands in the
        # free list twice and two later requests share one page_table row). The C++ port deliberately does not
        # replicate this, so the oracle must not exercise that window; tests/unit/test_sched_core.cpp covers it.
        if last is not None and any(r.uid == abort_uid for r in last[0].reqs):
            abort_uid = None
    if abort_uid is not None:
        events.append(dict(kind="abort", uid=abort_uid))
        r = pm.abort_req(abort_uid)
        r = r or dm.abort_req(abort_uid)
        if r is not None: free_req_resources(r)

    # 2) schedule + prepare (allocate_paged)
    batch = pm.schedule_next_batch(PREFILL_BUDGET) or dm.schedule_next_batch()
    ongoing = None
    if batch is not None:
        cm.allocate_paged(batch.reqs)
        # 3) "forward": engine completes one token for every request, then the scheduler updates the decode set
        tokens = {}
        for r in batch.reqs:
            r.complete_one()
            tokens[r.uid] = 0 if isinstance(r, ChunkedReq) else (EOS if rng.random() < 0.06 else rng.randrange(VOCAB))
        dm.filter_reqs(batch.reqs)
        ongoing = (batch, tokens)
        events.append(dict(kind="batch", phase=batch.phase, uids=[r.uid for r in batch.reqs],
                           reqs=[req_state(r) for r in batch.reqs], tokens=[tokens[r.uid] for r in batch.reqs]))

    # 4) process the PREVIOUS step's results (overlap scheduling: results lag by one step)
    if last is not None:
        lb, ltok = last
        new_finished = set()
        with cm.lazy_free_region():
            for r in lb.reqs:
                if isinstance(r, ChunkedReq): continue
                t = ltok[r.uid]
                r.append_host(torch.tensor([t], dtype=torch.int32))
                finished = not r.can_decode
                finished |= (t == EOS)
                if finished and r not in finished_reqs:
                    dm.remove_req(r)
                    free_req_resources(r)
                    new_finished.add(r)
                elif lb.is_prefill:
                    cm.cache_req(r, finished=False)
        finished_reqs = new_finished
        events.append(dict(kind="processed", uids=[r.uid for r in lb.reqs]))
    last = ongoing

    # The original only calls check_integrity() from run_when_idle(): pages held by in-flight requests are in
    # neither the free list nor the radix tree, so the identity free + cache == total holds only when idle.
    idle = not pm.pending_list and not dm.running_reqs and last is None
    if idle: cm.check_integrity()
    trace.append(dict(step=step, events=events, state=snapshot()))

json.dump(dict(page_size=page_size, cache_type=cache_type, num_pages=NUM_PAGES, max_reqs=MAX_REQS, max_seq=MAX_SEQ, admit_limit=ADMIT_LIMIT,
               prefill_budget=PREFILL_BUDGET, eos=EOS, steps=trace), open(out, "w"))
print(f"wrote {len(trace)} steps (pages={NUM_PAGES} reqs={MAX_REQS} budget={PREFILL_BUDGET}) to {out}")
