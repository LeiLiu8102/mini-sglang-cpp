#!/usr/bin/env python3
"""Scenario A helper for test_mixed_deployment.py (design.md §10.4 item 9): runs the ORIGINAL python
tokenize_worker as the shared tokenizer+detokenizer process, talking to a real C++ minisgl_scheduler
binary over ZMQ ipc. Prints "READY" (via tokenize_worker's own ack_queue hook) once its sockets are up
and the tokenizer/chat-template are loaded.

usage: _mixed_py_tokenizer.py <mini-sglang-repo> <tokenizer_path> <listen_addr> <backend_addr> <frontend_addr>
"""
import os
import sys

repo, tokenizer_path, listen_addr, backend_addr, frontend_addr = sys.argv[1:6]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(repo, "python"))

from minisgl.tokenizer import tokenize_worker


class _PrintAck:
    def put(self, _msg: str) -> None:
        print("READY", flush=True)


tokenize_worker(
    tokenizer_path=tokenizer_path,
    addr=listen_addr,
    create=True,
    backend_addr=backend_addr,
    frontend_addr=frontend_addr,
    local_bs=1,
    tokenizer_id=0,
    ack_queue=_PrintAck(),
)
