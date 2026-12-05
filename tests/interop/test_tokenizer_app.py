#!/usr/bin/env python3
"""Drives the real apps/minisgl_tokenizer.cpp executable over real ZMQ ipc sockets: pushes a TokenizeMsg,
reads back the UserMsg it produces, then streams the resulting token ids back in as DetokenizeMsg and checks
the concatenated incremental output. Uses the ORIGINAL Python msgpack encode/decode (same role as
test_python_cpp_ipc.py) so this is also an end-to-end wire-format check, not just a process-liveness check.

usage: test_tokenizer_app.py <mini-sglang-repo> <minisgl_tokenizer-binary> <hf-snapshot-dir>
Run with the original repo's venv (needs pyzmq, msgpack).
"""
import os
import subprocess
import sys
import tempfile

import msgpack
import zmq

repo, binary, snapshot = sys.argv[1], sys.argv[2], sys.argv[3]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(repo, "python"))
from minisgl.core import SamplingParams
from minisgl.message import DetokenizeMsg, TokenizeMsg, UserReply
from minisgl.message.backend import BaseBackendMsg
from minisgl.message.frontend import BaseFrontendMsg
from minisgl.message.tokenizer import BaseTokenizerMsg

d = tempfile.mkdtemp()
listen_addr, backend_addr, frontend_addr = f"ipc://{d}/listen", f"ipc://{d}/backend", f"ipc://{d}/frontend"

ctx = zmq.Context()
pull_backend = ctx.socket(zmq.PULL)
pull_backend.bind(backend_addr)
pull_frontend = ctx.socket(zmq.PULL)
pull_frontend.bind(frontend_addr)

proc = subprocess.Popen([
    binary, "--snapshot", snapshot, "--listen", listen_addr, "--create", "1",
    "--backend-addr", backend_addr, "--frontend-addr", frontend_addr,
])

push_listen = ctx.socket(zmq.PUSH)
push_listen.connect(listen_addr)

pull_backend.RCVTIMEO = 10000
pull_frontend.RCVTIMEO = 10000

ok = True
try:
    push_listen.send(msgpack.packb(
        BaseTokenizerMsg.encoder(TokenizeMsg(uid=1, text="Hello there", sampling_params=SamplingParams())),
        use_bin_type=True,
    ))
    user_msg = BaseBackendMsg.decoder(msgpack.unpackb(pull_backend.recv(), raw=False))
    ids = user_msg.input_ids.tolist()
    print(f"[{'ok' if len(ids) > 0 else 'FAIL'}] TokenizeMsg -> UserMsg with {len(ids)} ids")
    ok &= len(ids) > 0

    streamed = ""
    for i, tok in enumerate(ids):
        finished = i + 1 == len(ids)
        push_listen.send(msgpack.packb(
            BaseTokenizerMsg.encoder(DetokenizeMsg(uid=1, next_token=tok, finished=finished)), use_bin_type=True
        ))
        reply = BaseFrontendMsg.decoder(msgpack.unpackb(pull_frontend.recv(), raw=False))
        assert isinstance(reply, UserReply)
        streamed += reply.incremental_output

    good = streamed == "Hello there"
    print(f"[{'ok' if good else 'FAIL'}] streamed detokenize: {streamed!r}")
    ok &= good
finally:
    proc.terminate()
    proc.wait(timeout=10)

print("TOKENIZER_APP", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
