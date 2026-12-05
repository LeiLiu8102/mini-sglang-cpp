#!/usr/bin/env python3
"""End-to-end driver for Phase 6's acceptance criteria (design.md Phase 6), run against the real
minisgl_launcher (which spawns the real scheduler/tokenizer and runs the real api_server) over real HTTP.
Covers what test_full_pipeline.py (Phase 5) does not: page_size > 1, cache_type switching, chunked prefill
producing the same output as unchunked, and SSE streaming (incl. disconnect -> AbortMsg -> no GPU-memory leak).

usage: test_phase6_server.py <minisgl_launcher-binary> <hf-snapshot-dir>
"""
import json
import socket
import subprocess
import sys
import time

import requests

launcher_binary, snapshot = sys.argv[1], sys.argv[2]
PROMPT = "The capital of France is"
LONG_PROMPT = (
    "Once upon a time in a faraway kingdom there lived a wise old king who ruled over vast lands "
    "filled with forests rivers and mountains. The king had three sons and each of them wanted to "
    "become the next ruler after him so he devised a challenge to determine who was most worthy."
)


def start_server(port, page_size=1, cache_type="radix", max_prefill_length=8192, num_pages=4096):
    proc = subprocess.Popen([
        launcher_binary, "--model-dir", snapshot, "--attn-backend", "fa", "--cache-type", cache_type,
        "--page-size", str(page_size), "--num-pages", str(num_pages), "--max-running-req", "8",
        "--max-prefill-length", str(max_prefill_length), "--host", "127.0.0.1", "--port", str(port),
        "--ready-timeout-ms", "60000",
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 60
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
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def chat(port, prompt, max_tokens=16, stream=False):
    r = requests.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json={"model": "test", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
              "stream": stream},
        timeout=30,
        stream=stream,
    )
    r.raise_for_status()
    if not stream:
        return r.json()["choices"][0]["message"]["content"]
    out, saw_done = "", False
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        payload = line[len("data: "):]
        if payload == "[DONE]":
            saw_done = True
            break
        delta = json.loads(payload)["choices"][0]["delta"]
        out += delta.get("content", "")
    assert saw_done, "stream did not end with [DONE]"
    return out


results = []


def check(name, cond):
    results.append((name, cond))
    print(f"[{'ok' if cond else 'FAIL'}] {name}")


# 1. page_size=16 (fa backend) produces the same greedy output as the Phase 5 baseline (page_size=1).
proc1 = start_server(18301, page_size=1, num_pages=4096)
try:
    baseline = chat(18301, PROMPT)
finally:
    stop_server(proc1)

proc2 = start_server(18302, page_size=16, num_pages=256)
try:
    ps16 = chat(18302, PROMPT)
    check("page_size=16 matches page_size=1 greedy output", ps16 == baseline and len(baseline) > 0)

    # 2. Repeated identical prompts hit the radix cache (same KV, same greedy decode) without changing output.
    repeat = chat(18302, PROMPT)
    check("radix cache hit on repeated prompt preserves output", repeat == baseline)
finally:
    stop_server(proc2)

# 3. cache_type=naive (never caches) still produces identical greedy output.
proc3 = start_server(18303, page_size=1, cache_type="naive", num_pages=4096)
try:
    naive_out = chat(18303, PROMPT)
    check("cache_type=naive matches radix greedy output", naive_out == baseline)
finally:
    stop_server(proc3)

# 4. chunked prefill (small --max-prefill-length) matches unchunked prefill on a prompt long enough to force
# multiple prefill steps.
proc4 = start_server(18304, page_size=1, max_prefill_length=32, num_pages=4096)
try:
    chunked_out = chat(18304, LONG_PROMPT, max_tokens=20)
finally:
    stop_server(proc4)

proc5 = start_server(18305, page_size=1, max_prefill_length=8192, num_pages=4096)
try:
    unchunked_out = chat(18305, LONG_PROMPT, max_tokens=20)
    check("chunked prefill matches unchunked prefill greedy output",
         chunked_out == unchunked_out and len(unchunked_out) > 0)

    # 5. SSE streaming: concatenated deltas match the non-streaming response for the same prompt.
    streamed_out = chat(18305, PROMPT, stream=True)
    check("SSE streamed output matches non-streaming output", streamed_out == baseline)

    # 6. Disconnecting mid-stream sends AbortMsg to the scheduler (observable as: the server keeps answering
    # new requests afterward, i.e. it didn't hang or leak the slot/table row that the aborted request held).
    body = json.dumps({"model": "test", "messages": [{"role": "user", "content": LONG_PROMPT}],
                       "max_tokens": 500, "stream": True}).encode()
    for _ in range(10):
        s = socket.create_connection(("127.0.0.1", 18305))
        req = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:18305\r\n"
              b"Content-Type: application/json\r\nConnection: close\r\n"
              b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        s.sendall(req)
        s.recv(200)
        s.close()
    time.sleep(0.5)
    post_abort = chat(18305, PROMPT)
    check("server still answers correctly after repeated mid-stream disconnects", post_abort == baseline)
finally:
    stop_server(proc5)

ok = all(c for _, c in results)
print("PHASE6_SERVER", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
