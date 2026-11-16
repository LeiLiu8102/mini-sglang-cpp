#!/usr/bin/env python3
"""Python original <-> C++ over real ZMQ ipc sockets.

usage: test_python_cpp_ipc.py <mini-sglang-repo> <ipc_echo-binary>
Python PUSHes every backend golden message (encoded by the ORIGINAL serialize_type) to the C++ echo process,
C++ decodes and re-encodes it, Python PULLs it, decodes with the ORIGINAL deserialize_type and compares.
Run with the original repo's venv (needs torch, msgpack, pyzmq).
"""
import os, subprocess, sys, tempfile
repo, echo = sys.argv[1], sys.argv[2]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(repo, "python"))
import torch, zmq, msgpack
from minisgl.core import SamplingParams
from minisgl.message import AbortBackendMsg, BatchBackendMsg, ExitMsg, UserMsg
from minisgl.message.backend import BaseBackendMsg

def t(xs): return torch.tensor(xs, dtype=torch.int32)
sp = SamplingParams(temperature=0.6, top_k=40, top_p=0.9, ignore_eos=True, max_tokens=77)
msgs = [ExitMsg(), AbortBackendMsg(uid=5),
        UserMsg(uid=1, input_ids=t([1, 2, 3]), sampling_params=SamplingParams()),
        UserMsg(uid=2, input_ids=t([]), sampling_params=sp),
        UserMsg(uid=3, input_ids=t(list(range(50000))), sampling_params=sp),
        BatchBackendMsg(data=[UserMsg(uid=4, input_ids=t([9]), sampling_params=sp), ExitMsg(),
                              BatchBackendMsg(data=[AbortBackendMsg(uid=6)])])]

def same(a, b):
    if isinstance(a, torch.Tensor): return torch.equal(a, b)
    if isinstance(a, BatchBackendMsg): return len(a.data) == len(b.data) and all(same(x, y) for x, y in zip(a.data, b.data))
    if type(a) is not type(b): return False
    if isinstance(a, UserMsg): return a.uid == b.uid and torch.equal(a.input_ids, b.input_ids) and a.sampling_params == b.sampling_params
    return a == b

d = tempfile.mkdtemp()
a_in, a_out = f"ipc://{d}/in", f"ipc://{d}/out"
ctx = zmq.Context()
pull = ctx.socket(zmq.PULL); pull.bind(a_out)          # Python owns the reply socket (create=True)
proc = subprocess.Popen([echo, a_in, a_out, str(len(msgs))], stdout=subprocess.PIPE, text=True)
assert proc.stdout.readline().strip() == "READY"
push = ctx.socket(zmq.PUSH); push.connect(a_in)
for m in msgs: push.send(msgpack.packb(BaseBackendMsg.encoder(m), use_bin_type=True))
pull.RCVTIMEO = 5000
ok = True
for i, m in enumerate(msgs):
    back = BaseBackendMsg.decoder(msgpack.unpackb(pull.recv(), raw=False))
    good = same(m, back)
    ok &= good
    print(f"[{'ok' if good else 'FAIL'}] {i}: {type(m).__name__}")
proc.wait(timeout=10)
print("INTEROP", "PASS" if ok and proc.returncode == 0 else "FAIL")
sys.exit(0 if ok and proc.returncode == 0 else 1)
