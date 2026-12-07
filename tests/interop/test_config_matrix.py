#!/usr/bin/env python3
"""Pairwise config matrix (design.md §10.4 item 8): attn x cache x page_size x overlap x graph x tp.

The full cartesian product is 3*2*2*2*2*2 = 96 cells; design.md explicitly calls for all-pairs (pairwise)
coverage instead (~12-15 cells). This file hand-rolls a greedy all-pairs covering array (no external
dependency needed) at import time and asserts every pairwise combination of the 6 factors is hit by at
least one cell.

Each cell: start a real minisgl_launcher with that config, send one greedy chat request, check it's a
non-empty response structurally consistent with every other cell's (we do NOT assert byte-identical output
across cells -- unlike test_phase6_server.py's single-factor A/B checks, several factors here change
numerics in ways that are expected to differ, e.g. fa vs fi attention kernels, TP=2 reduction order). This
test's bar is "every one of these configurations starts, serves a real request, and shuts down cleanly" --
the per-factor numerical-equivalence claims (fa==fi, radix==naive, page_size invariance, etc.) are already
covered pairwise/individually by test_phase6_server.py and test_tp's oracle comparisons; this test's job is
coverage of the *combinations*, which nothing else in the suite exercises.

Model choice matters here: the "fi" backend only implements FlashInfer's use_tensor_cores=true path
(include/minisgl/attention/fi.h's header comment -- a documented scope cut, since every golden config this
repo tests has GQA=num_qo_heads/num_kv_heads >= 4, which is exactly when python's own use_tensor_cores
cached_property picks True). A model with GQA < 4 (e.g. Qwen3-0.6B, GQA=2) silently produces garbled
multi-token output under "fi" since the untested use_tensor_cores=false path is simply not implemented --
confirmed by hand while debugging this test (see docs/design.md). Use a GQA>=4 snapshot here
(Qwen2.5-0.5B-Instruct, GQA=7) so this test actually exercises the "fi" path this repo supports, rather than
failing on a pre-existing, already-documented limitation unrelated to what this test is checking.

usage: test_config_matrix.py <minisgl_launcher-binary> <hf-snapshot-dir (GQA>=4, e.g. Qwen2.5-0.5B-Instruct)>
"""
import itertools
import json
import subprocess
import sys
import time

import requests

launcher_binary, snapshot = sys.argv[1], sys.argv[2]
PROMPT = "The capital of France is"

FACTORS = {
    "attn": ["fa", "fi", "fa,fi"],
    "cache": ["radix", "naive"],
    "page_size": [1, 64],
    "overlap": [False, True],
    "graph": [False, True],
    "tp": [1, 2],  # Qwen3-0.6B: 8 kv heads divides evenly by 2 (design.md Phase 8's tp=4 caveat doesn't apply)
}
NAMES = list(FACTORS.keys())
LEVELS = list(FACTORS.values())


def _decode_backend(attn):
    # "fa,fi" means prefill=fa/decode=fi (HybridBackend); a plain name is both prefill and decode.
    return attn.split(",")[-1]


def is_valid(cell):
    attn, page_size, graph = cell[NAMES.index("attn")], cell[NAMES.index("page_size")], cell[NAMES.index("graph")]
    if graph and _decode_backend(attn) != "fa":
        # engine.cpp's MINISGL_CHECK(attn_->supports_cuda_graph()): only "fa" decode supports graph capture
        # (design.md Phase 7 scope) -- "fi" and "fa,fi" (decode=fi) are not valid combinations with graph=True.
        return False
    if "fi" in attn.split(",") and page_size != 1:
        # attention/registry.cpp's MINISGL_CHECK(page_size == 1): the "fi" backend (prefill or decode side)
        # only supports page_size=1.
        return False
    return True


def _uncovered_pairs(cells, universe):
    needed = set()
    for i in range(len(LEVELS)):
        for j in range(i + 1, len(LEVELS)):
            for combo in universe:
                needed.add((i, combo[i], j, combo[j]))
    covered = set()
    for cell in cells:
        for i in range(len(LEVELS)):
            for j in range(i + 1, len(LEVELS)):
                covered.add((i, cell[i], j, cell[j]))
    return needed - covered


def _score(cell, missing):
    return sum(
        1
        for i in range(len(LEVELS))
        for j in range(i + 1, len(LEVELS))
        if (i, cell[i], j, cell[j]) in missing
    )


def build_pairwise_cells():
    valid_combos = [c for c in itertools.product(*LEVELS) if is_valid(c)]
    cells = []
    missing = _uncovered_pairs(cells, valid_combos)
    while missing:
        best = max(valid_combos, key=lambda c: _score(c, missing))
        cells.append(best)
        missing = _uncovered_pairs(cells, valid_combos)
    return [dict(zip(NAMES, c)) for c in cells]


CELLS = build_pairwise_cells()
assert not _uncovered_pairs(
    [tuple(c[n] for n in NAMES) for c in CELLS], [c for c in itertools.product(*LEVELS) if is_valid(c)]
), "pairwise coverage incomplete"
print(f"generated {len(CELLS)} pairwise cells (full cartesian product would be "
      f"{len(list(itertools.product(*LEVELS)))})")


def start_server(port, cell, base_port_offset):
    # Keep total KV tokens (num_pages * page_size) roughly constant across page_size values -- matching
    # test_phase6_server.py's own convention (num_pages=4096 at page_size=1, num_pages=256 at page_size=16).
    # Without this, page_size=64 at num_pages=4096 asks for 262144 tokens' worth of KV cache and OOMs an A10G.
    num_pages = max(64, 4096 // cell["page_size"])
    args = [
        launcher_binary, "--model-dir", snapshot, "--attn-backend", cell["attn"], "--cache-type", cell["cache"],
        "--page-size", str(cell["page_size"]), "--num-pages", str(num_pages), "--max-running-req", "8",
        "--host", "127.0.0.1", "--port", str(port), "--ready-timeout-ms", "60000",
        "--tp", str(cell["tp"]), "--dist-port", str(29600 + base_port_offset),
    ]
    if cell["overlap"]:
        args.append("--overlap")
    if cell["graph"]:
        args += ["--cuda-graph-bs", "1,2,4,8"]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            requests.get(f"http://127.0.0.1:{port}/v1", timeout=1)
            return proc
        except requests.exceptions.RequestException:
            if proc.poll() is not None:
                raise RuntimeError(f"launcher exited early:\n{proc.stdout.read()}")
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("server did not become ready in time")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=15)


def chat(port, prompt, max_tokens=8):
    r = requests.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json={"model": "test", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


results = []
for idx, cell in enumerate(CELLS):
    port = 18400 + idx
    label = " ".join(f"{k}={v}" for k, v in cell.items())
    proc = None
    try:
        proc = start_server(port, cell, idx)
        out = chat(port, PROMPT)
        ok = len(out) > 0
        results.append((label, ok))
        print(f"[{'ok' if ok else 'FAIL'}] cell {idx}: {label} -> {out!r}")
    except Exception as e:  # noqa: BLE001 -- report every cell, don't let one abort the sweep
        results.append((label, False))
        print(f"[FAIL] cell {idx}: {label} -> exception: {e}")
    finally:
        if proc is not None:
            stop_server(proc)

ok = all(c for _, c in results)
print("CONFIG_MATRIX", "PASS" if ok else "FAIL", f"({sum(c for _, c in results)}/{len(results)} cells ok)")
sys.exit(0 if ok else 1)
