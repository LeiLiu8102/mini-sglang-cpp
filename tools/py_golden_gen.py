#!/usr/bin/env python3
"""Run the ORIGINAL Python Engine (single GPU, no CUDA graph, naive cache, no overlap) on fixed token-id prompts and
dump: (a) the TOP-1 (value, index) of the logits at the last prompt position -- not the full vocab-wide vector,
which is ~600KB/case and not needed: the comparison only checks the argmax (see tests/gpu/test_qwen2_oracle.cpp
for why rank >= 2 is not checked), (b) the greedy continuation, (c) the top-1/top-2 margin at every decode step
(so a comparison can tell "noise near a tie" from a real divergence -- see design.md §10.3). Runs on the GPU pod.

usage: py_golden_gen.py <mini-sglang-repo> <model-snapshot-dir> <dtype: bfloat16|float16> <num_prompts> <gen_len> <out-dir>

Prompts are random token-id lists (no tokenizer involved), so the C++ side needs none either.
The driver mirrors scheduler.py::_prepare_batch + engine.forward_batch, minimally.
"""
import json, os, random, sys
repo, snap, dtype_name, n_prompts, gen_len, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(repo, "python"))
import torch
from minisgl.core import Batch, Req, SamplingParams
from minisgl.distributed import DistributedInfo
from minisgl.engine import Engine, EngineConfig

dtype = getattr(torch, dtype_name)
cfg = EngineConfig(model_path=snap, tp_info=DistributedInfo(0, 1), dtype=dtype, max_running_req=4,
                   attention_backend="fa", cuda_graph_bs=[], cuda_graph_max_bs=0, num_page_override=4096, page_size=1)
eng = Engine(cfg)
vocab = cfg.model_config.vocab_size
dev = eng.device
rng = random.Random(1234)

def run_one(prompt, n_gen):
    """Prefill the whole prompt, then n_gen-1 greedy decode steps. Returns (last_logits, tokens)."""
    table_idx = 0
    L = len(prompt)
    total = L + n_gen
    # slot ids 1..total (slot 0 is never used so a zero in the table is recognisable as "unset")
    eng.page_table[table_idx, :total] = torch.arange(1, total + 1, dtype=torch.int32, device=dev)
    req = Req(input_ids=torch.tensor(prompt, dtype=torch.int32), table_idx=table_idx, cached_len=0, output_len=n_gen,
              uid=0, sampling_params=SamplingParams(temperature=0.0, max_tokens=n_gen), cache_handle=None)
    toks, first_top1, margins = [], None, []
    for step in range(n_gen):
        batch = Batch(reqs=[req], phase="prefill" if step == 0 else "decode")
        batch.padded_reqs = batch.reqs
        pos = torch.arange(req.cached_len, req.device_len, dtype=torch.int32, device=dev)
        batch.positions = pos
        batch.input_ids = req.input_ids[req.cached_len:req.device_len].to(dev)
        batch.out_loc = eng.page_table[table_idx][pos.long()]
        eng.attn_backend.prepare_metadata(batch)
        with eng.ctx.forward_batch(batch):
            logits = eng.model.forward()
        top2 = logits[0].float().topk(2)
        if step == 0: first_top1 = [float(top2.values[0]), int(top2.indices[0])]
        margins.append(float(top2.values[0] - top2.values[1]))
        req.complete_one()
        nxt = int(torch.argmax(logits[0]).item())
        toks.append(nxt)
        req.append_host(torch.tensor([nxt], dtype=torch.int32))
    return first_top1, toks, margins

os.makedirs(out, exist_ok=True)
cases = []
for i in range(n_prompts):
    n = rng.randint(3, 40)
    prompt = [rng.randrange(1000, min(vocab, 20000)) for _ in range(n)]
    top1, toks, margins = run_one(prompt, gen_len)
    cases.append(dict(prompt=prompt, first_logit_top1=top1, tokens=toks, margins=margins))
    print(f"case {i}: prompt_len={n} first tokens={toks[:6]}", flush=True)
json.dump(dict(model=snap, dtype=dtype_name, gen_len=gen_len, vocab=vocab, cases=cases),
          open(os.path.join(out, f"qwen25_05b_{dtype_name}.json"), "w"))
print("done")
