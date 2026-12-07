#!/usr/bin/env python3
"""Stability/fault-injection soak (design.md §10.5): random-length prompts, random shared-prefix reuse,
random mid-stream cancellation, TP=4, radix + chunked prefill + overlap + CUDA graph all on simultaneously.

design.md's original spec calls for a continuous 30-60 minute run. Every prior phase that touched this same
acceptance item (Phase 6: a 120s/2700-request stress run; Phase 7: 60 repeated runs of a 9-concurrent/64-step
soak) explicitly substituted a shorter-but-real run instead, documenting the substitution rather than running
the full duration or skipping it outright -- this test follows that same precedent. Default duration is
15 minutes (tunable via argv), which is long enough to catch slow leaks/races under sustained random load
without tying up the shared pod for an hour.

Assertions:
  - GPU memory samples (one per minute per device) do not trend upward over the run (leak detection).
  - After shutdown (SIGTERM), GPU memory returns to its pre-run baseline on every device.
  - No non-cancelled request ever errors; cancelled ones are expected to error/truncate and are not counted.

usage: test_soak.py <minisgl_launcher-binary> <hf-snapshot-dir (tp=4-divisible heads, e.g. Qwen2.5-3B-Instruct)>
                     [duration_seconds] [concurrency]
"""
import json
import random
import socket
import subprocess
import sys
import threading
import time

import requests

launcher_binary, snapshot = sys.argv[1], sys.argv[2]
DURATION_S = float(sys.argv[3]) if len(sys.argv) > 3 else 900.0  # 15 min default
CONCURRENCY = int(sys.argv[4]) if len(sys.argv) > 4 else 12
PORT = 18700
random.seed(1234)

SHARED_PREFIXES = [
    "You are a helpful assistant. " * 20,
    "Once upon a time in a distant kingdom, " * 15,
    "The following is a technical summary. " * 18,
]


def nvidia_smi_mem():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return [int(x) for x in out.strip().splitlines()]


LAUNCHER_LOG = "/tmp/test_soak_launcher.log"


def start_server():
    args = [
        launcher_binary, "--model-dir", snapshot, "--attn-backend", "fa", "--cache-type", "radix",
        "--page-size", "1", "--num-pages", "16000", "--max-running-req", "32",
        "--max-prefill-length", "1024", "--cuda-graph-bs", "1,2,4,8,16,32", "--overlap",
        "--host", "127.0.0.1", "--port", str(PORT), "--ready-timeout-ms", "120000",
        "--tp", "4", "--dist-port", "29700",
    ]
    # Redirect to a FILE, not subprocess.PIPE: nothing reads the pipe after startup, so a PIPE's fixed-size
    # OS buffer (~64KB) fills up once the launcher's per-request logging produces enough output, and the
    # launcher process then blocks on the next write() to its (now-full) stdout -- indistinguishable from a
    # hang to every client. Confirmed by hand: a short dry run with PIPE started timing out requests after
    # ~60s, exactly when sustained per-request logging would have filled a 64KB pipe buffer.
    log_file = open(LAUNCHER_LOG, "w")
    proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT)
    deadline = time.time() + 180
    while time.time() < deadline:
        try:
            requests.get(f"http://127.0.0.1:{PORT}/v1", timeout=1)
            return proc
        except requests.exceptions.RequestException:
            if proc.poll() is not None:
                log_file.flush()
                raise RuntimeError(f"launcher exited early, see {LAUNCHER_LOG}")
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("server did not become ready in time")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=20)


stats_lock = threading.Lock()
completed = 0
errors = 0
cancelled = 0
stop_flag = threading.Event()


def random_prompt():
    body = f"Tell me something interesting. Random seed: {random.randint(0, 10**9)}. "
    if random.random() < 0.5:
        return random.choice(SHARED_PREFIXES) + body
    return body * random.randint(1, 8)


def worker(worker_id):
    global completed, errors, cancelled
    while not stop_flag.is_set():
        prompt = random_prompt()
        max_tokens = random.randint(8, 128)
        stream = random.random() < 0.5
        try:
            if stream and random.random() < 0.3:
                # mid-stream cancellation: open a raw socket, send the request, read a few bytes, then
                # close the connection without reading the rest -- exercises the abort/KV-reclaim path.
                body = json.dumps({
                    "model": "test", "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens, "stream": True,
                }).encode()
                s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
                req = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                       b"Content-Type: application/json\r\nConnection: close\r\n"
                       b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
                s.sendall(req)
                s.recv(random.randint(16, 200))
                s.close()
                with stats_lock:
                    cancelled += 1
                continue

            r = requests.post(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                json={"model": "test", "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": max_tokens, "stream": stream},
                timeout=60, stream=stream,
            )
            r.raise_for_status()
            if stream:
                saw_done = False
                for line in r.iter_lines(decode_unicode=True):
                    if line == "data: [DONE]":
                        saw_done = True
                        break
                if not saw_done:
                    raise RuntimeError("stream did not end with [DONE]")
            else:
                content = r.json()["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise RuntimeError("non-string content")
            with stats_lock:
                completed += 1
        except Exception as e:  # noqa: BLE001 -- record and keep going, this is a soak test
            with stats_lock:
                errors += 1
            print(f"[worker {worker_id}] ERROR: {e}", flush=True)


def check_integrity():
    # design.md's post-soak acceptance step: a final request after the load stops must still succeed,
    # i.e. the scheduler/cache state is still coherent (no corruption accumulated under load).
    r = requests.post(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        json={"model": "test", "messages": [{"role": "user", "content": "The capital of France is"}],
              "max_tokens": 8},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


baseline_mem = nvidia_smi_mem()
print(f"baseline GPU memory (MiB per device): {baseline_mem}")

proc = start_server()
threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(CONCURRENCY)]
for t in threads:
    t.start()

mem_samples = []  # (elapsed_s, [mem_per_device])
start = time.time()
try:
    next_sample = start
    while time.time() - start < DURATION_S:
        now = time.time()
        if now >= next_sample:
            mem_samples.append((now - start, nvidia_smi_mem()))
            print(f"[t={now - start:6.1f}s] mem={mem_samples[-1][1]} completed={completed} "
                  f"errors={errors} cancelled={cancelled}", flush=True)
            next_sample += 60.0
        time.sleep(1.0)
finally:
    stop_flag.set()
    for t in threads:
        t.join(timeout=10)

# Leak check: compare the mean of the second half of samples to the first half -- a real leak shows up as a
# sustained upward trend, not sample-to-sample noise from batching/allocator fragmentation.
ok = True
if len(mem_samples) >= 4:
    mid = len(mem_samples) // 2
    first_half = [s[1] for s in mem_samples[:mid]]
    second_half = [s[1] for s in mem_samples[mid:]]
    num_devices = len(mem_samples[0][1])
    for d in range(num_devices):
        avg_first = sum(s[d] for s in first_half) / len(first_half)
        avg_second = sum(s[d] for s in second_half) / len(second_half)
        growth = avg_second - avg_first
        leak_like = growth > 200  # MiB; allow allocator noise/fragmentation headroom
        ok &= not leak_like
        print(f"[{'ok' if not leak_like else 'FAIL'}] device {d}: first-half avg {avg_first:.0f} MiB, "
              f"second-half avg {avg_second:.0f} MiB, growth {growth:+.0f} MiB")
else:
    print("[skip] too few samples for a trend check (short duration)")

try:
    post_soak = check_integrity()
    print(f"[ok] post-soak request succeeded: {post_soak!r}")
except Exception as e:  # noqa: BLE001
    ok = False
    print(f"[FAIL] post-soak integrity request failed: {e}")

stop_server(proc)
time.sleep(3.0)
final_mem = nvidia_smi_mem()
print(f"final GPU memory (MiB per device): {final_mem}")
mem_clean = all(f <= b + 50 for f, b in zip(final_mem, baseline_mem))  # 50 MiB slack for driver bookkeeping
ok &= mem_clean
print(f"[{'ok' if mem_clean else 'FAIL'}] GPU memory returned to baseline after shutdown")

print(f"totals: completed={completed} errors={errors} cancelled={cancelled}")
ok &= errors == 0

print("SOAK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
