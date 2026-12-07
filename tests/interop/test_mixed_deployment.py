#!/usr/bin/env python3
"""True cross-language mixed deployment (design.md §10.4 item 9, §7.2's wire-format-compatibility claim).

Unlike test_full_pipeline.py/test_python_cpp_ipc.py (a Python *test driver* talking to real C++ binaries),
this actually runs one REAL scheduler process and one REAL tokenizer+detokenizer process, each possibly in a
different language, over the same production ZMQ/msgpack wire format (design.md §7):

  scenario cpp_sched_py_tok:  real C++ minisgl_scheduler  <-> real Python tokenize_worker (this repo's python/)
  scenario py_sched_cpp_tok:  real Python Scheduler       <-> real C++ minisgl_tokenizer

In both scenarios this script plays the role of the HTTP/API-server layer (bind the frontend PULL socket,
push a TokenizeMsg, drain the streamed UserReply) -- exactly the interface real api_server.py/http::ApiServer
sit behind, so neither scheduler nor tokenizer can tell whether the request came from a real frontend or not.

usage: test_mixed_deployment.py <mini-sglang-cpp-repo> <mini-sglang-repo> <minisgl_tokenizer-binary>
                                  <minisgl_scheduler-binary> <hf-snapshot-dir> <scenario>
"""
import os
import subprocess
import sys
import tempfile
import time

import msgpack
import zmq

cpp_repo, py_repo, tok_binary, sched_binary, snapshot, scenario = sys.argv[1:7]
assert scenario in ("cpp_sched_py_tok", "py_sched_cpp_tok"), scenario

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(py_repo, "python"))

import torch
from minisgl.core import SamplingParams
from minisgl.distributed import DistributedInfo
from minisgl.message import TokenizeMsg, UserReply
from minisgl.message.frontend import BaseFrontendMsg
from minisgl.message.tokenizer import BaseTokenizerMsg

d = tempfile.mkdtemp()
frontend_addr = f"ipc://{d}/frontend"  # this script's own PULL, stands in for the HTTP layer in both scenarios

ctx = zmq.Context()
pull_frontend = ctx.socket(zmq.PULL)
pull_frontend.bind(frontend_addr)
pull_frontend.RCVTIMEO = 30000

procs = []
ok = True
try:
    if scenario == "cpp_sched_py_tok":
        # real C++ scheduler <-> real Python tokenize_worker, same topology as test_full_pipeline.py
        listen_addr = f"ipc://{d}/listen"    # frontend -> tokenizer (this script pushes TokenizeMsg here)
        backend_addr = f"ipc://{d}/backend"  # tokenizer -> scheduler

        tok_proc = subprocess.Popen(
            [sys.executable, "-I", os.path.join(cpp_repo, "tests/interop/_mixed_py_tokenizer.py"),
             py_repo, snapshot, listen_addr, backend_addr, frontend_addr],
            stdout=subprocess.PIPE, text=True,
        )
        procs.append(tok_proc)
        assert tok_proc.stdout.readline().strip() == "READY", "python tokenize_worker did not become ready"

        sched_proc = subprocess.Popen([
            sched_binary, "--model-dir", snapshot, "--attn-backend", "fa", "--listen", backend_addr,
            "--detok-addr", listen_addr, "--num-pages", "4096", "--max-running-req", "4",
        ])
        procs.append(sched_proc)
        time.sleep(3.0)  # let the C++ scheduler finish loading weights (no --ready-addr wired up here)

        push_listen = ctx.socket(zmq.PUSH)
        push_listen.connect(listen_addr)
        push_listen.send(msgpack.packb(
            BaseTokenizerMsg.encoder(TokenizeMsg(uid=1, text="The capital of France is",
                                                  sampling_params=SamplingParams(max_tokens=8))),
            use_bin_type=True,
        ))
    else:
        # real Python Scheduler <-> real C++ minisgl_tokenizer, driven directly (no launch_server/ServerArgs
        # CLI parsing -- construct the production dataclass exactly like tests/core/test_scheduler.py does).
        import multiprocessing as mp

        from minisgl.scheduler import SchedulerConfig

        cfg = SchedulerConfig(
            model_path=snapshot,
            tp_info=DistributedInfo(0, 1),
            dtype=torch.bfloat16,
            max_running_req=4,
            offline_mode=False,
        )
        # SchedulerConfig.backend_create_detokenizer_link is hardcoded True (it has no tokenizer process in
        # mind at all -- see tests/core/test_scheduler.py). The real multi-process topology (ServerArgs with
        # share_tokenizer=True) needs it False so the C++ tokenizer, not the scheduler, creates/binds that
        # socket. Monkeypatch the one property rather than hand-rolling a second ServerArgs-shaped dataclass.
        type(cfg).backend_create_detokenizer_link = property(lambda self: False)

        backend_addr = cfg.zmq_backend_addr      # scheduler creates/binds this (always, regardless of config)
        detok_addr = cfg.zmq_detokenizer_addr    # C++ tokenizer creates/binds this (shared tok+detok address)

        def _run_scheduler(config, ready_queue):
            from minisgl.scheduler import Scheduler

            with torch.inference_mode():
                s = Scheduler(config)
                ready_queue.put("ready")
                try:
                    s.run_forever()
                except KeyboardInterrupt:
                    s.shutdown()

        # fork (Linux default), not spawn: spawn would re-import this script as __main__ in the child,
        # re-running everything above since this file has no `if __name__ == "__main__":` guard.
        ready_queue = mp.Queue()
        sched_proc = mp.Process(target=_run_scheduler, args=(cfg, ready_queue), daemon=False)
        sched_proc.start()
        procs.append(sched_proc)

        tok_proc = subprocess.Popen([
            tok_binary, "--snapshot", snapshot, "--listen", detok_addr, "--create", "1",
            "--backend-addr", backend_addr, "--frontend-addr", frontend_addr,
        ])
        procs.append(tok_proc)

        ready_queue.get(timeout=120)  # python scheduler's own weight-loading + distributed init
        time.sleep(1.0)  # give the C++ tokenizer a moment to come up and connect out to backend_addr

        push_listen = ctx.socket(zmq.PUSH)
        push_listen.connect(detok_addr)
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

    print(f"[{scenario}] generated: {output!r}")
    ok = len(output) > 0
    print(f"[{'ok' if ok else 'FAIL'}] mixed deployment ({scenario}) produced non-empty greedy continuation")
finally:
    for p in procs:
        if isinstance(p, subprocess.Popen):
            p.terminate()
        else:
            p.terminate()
    for p in procs:
        if isinstance(p, subprocess.Popen):
            p.wait(timeout=10)
        else:
            p.join(timeout=10)

print("MIXED_DEPLOYMENT", scenario, "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
