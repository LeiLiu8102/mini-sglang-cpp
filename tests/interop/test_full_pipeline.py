#!/usr/bin/env python3
"""End-to-end: Python driver -> real minisgl_tokenizer -> real minisgl_scheduler -> back through the SAME
tokenizer process (acting as detokenizer, since it's one shared address, matching Python's share_tokenizer=True
default with num_tokenizer=0) -> Python driver, over real ZMQ ipc sockets with real msgpack wire format.
Confirms the whole Phase 5 backend chain (tokenizer process -> scheduler process -> detokenizer reply) works,
not just each piece individually.

usage: test_full_pipeline.py <mini-sglang-repo> <minisgl_tokenizer-binary> <minisgl_scheduler-binary> <hf-snapshot-dir>
"""
import os
import subprocess
import sys
import tempfile
import time

import msgpack
import zmq

repo, tok_binary, sched_binary, snapshot = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(repo, "python"))
from minisgl.core import SamplingParams
from minisgl.message import TokenizeMsg, UserReply
from minisgl.message.frontend import BaseFrontendMsg
from minisgl.message.tokenizer import BaseTokenizerMsg

d = tempfile.mkdtemp()
listen_addr = f"ipc://{d}/listen"       # Python -> tokenizer (TokenizeMsg/DetokenizeMsg/AbortMsg)
backend_addr = f"ipc://{d}/backend"     # tokenizer -> scheduler (UserMsg/AbortBackendMsg)
frontend_addr = f"ipc://{d}/frontend"   # tokenizer -> Python (UserReply)

ctx = zmq.Context()
pull_frontend = ctx.socket(zmq.PULL)
pull_frontend.bind(frontend_addr)
pull_frontend.RCVTIMEO = 15000

tok_proc = subprocess.Popen([
    tok_binary, "--snapshot", snapshot, "--listen", listen_addr, "--create", "1",
    "--backend-addr", backend_addr, "--frontend-addr", frontend_addr,
])
# Scheduler binds `backend_addr` itself (ipc::Bind::Create) and connects OUT to the tokenizer's listen_addr
# (acting as the detokenizer); give the tokenizer a moment to bind backend_addr's PEER side first isn't
# actually required since PUSH/PULL connect is order-independent over ipc://, but give both a moment to come up.
time.sleep(1.0)
sched_proc = subprocess.Popen([
    sched_binary, "--model-dir", snapshot, "--attn-backend", "fa", "--listen", backend_addr,
    "--detok-addr", listen_addr, "--num-pages", "4096", "--max-running-req", "4",
])

push_listen = ctx.socket(zmq.PUSH)
push_listen.connect(listen_addr)

ok = True
try:
    time.sleep(2.0)  # let the scheduler finish loading weights before sending the first request
    push_listen.send(msgpack.packb(
        BaseTokenizerMsg.encoder(TokenizeMsg(uid=1, text="The capital of France is",
                                              sampling_params=SamplingParams(max_tokens=8))),
        use_bin_type=True,
    ))

    output = ""
    finished = False
    while not finished:
        reply = BaseFrontendMsg.decoder(msgpack.unpackb(pull_frontend.recv(), raw=False))
        assert isinstance(reply, UserReply), type(reply)
        output += reply.incremental_output
        finished = reply.finished

    print(f"generated: {output!r}")
    ok = len(output) > 0
    print(f"[{'ok' if ok else 'FAIL'}] full pipeline produced non-empty greedy continuation")
finally:
    sched_proc.terminate()
    tok_proc.terminate()
    sched_proc.wait(timeout=10)
    tok_proc.wait(timeout=10)

print("FULL_PIPELINE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
