#!/usr/bin/env python3
"""Generate golden wire-format files from the ORIGINAL Python mini-sglang (the oracle).

Usage: gen_golden.py <path-to-mini-sglang-repo> <python-with-torch-msgpack> <out-dir>
Each case is written as <out>/<name>.bin (raw msgpack bytes) and indexed in <out>/index.json.
Run it with the original repo's own venv, e.g.
  /path/mini-sglang/.venv/bin/python tools/gen_golden.py /path/mini-sglang - tests/golden
The original repo is only imported, never modified.
"""
import json, os, sys

repo, out = sys.argv[1], sys.argv[3]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(repo, "python"))
import msgpack, torch
from minisgl.core import SamplingParams
from minisgl.message import (AbortBackendMsg, AbortMsg, BatchBackendMsg, BatchFrontendMsg, BatchTokenizerMsg,
                             DetokenizeMsg, ExitMsg, TokenizeMsg, UserMsg, UserReply)
from minisgl.message.backend import BaseBackendMsg
from minisgl.message.frontend import BaseFrontendMsg
from minisgl.message.tokenizer import BaseTokenizerMsg

def t(xs): return torch.tensor(xs, dtype=torch.int32)
sp = SamplingParams(temperature=0.6, top_k=40, top_p=0.9, ignore_eos=True, max_tokens=77)
big = list(range(100000))

cases = {
  # name: (family, object)
  "backend_exit": ("backend", ExitMsg()),
  "backend_user_small": ("backend", UserMsg(uid=7, input_ids=t([1, 2, 3]), sampling_params=SamplingParams())),
  "backend_user_empty": ("backend", UserMsg(uid=0, input_ids=t([]), sampling_params=sp)),
  "backend_user_big": ("backend", UserMsg(uid=2**40, input_ids=t(big), sampling_params=sp)),
  "backend_user_neg_ids": ("backend", UserMsg(uid=1, input_ids=t([-1, 2**31 - 1, -2**31]), sampling_params=sp)),
  "backend_abort": ("backend", AbortBackendMsg(uid=12345)),
  "backend_batch": ("backend", BatchBackendMsg(data=[
      UserMsg(uid=1, input_ids=t([5, 6]), sampling_params=sp), AbortBackendMsg(uid=2), ExitMsg(),
      BatchBackendMsg(data=[AbortBackendMsg(uid=3)])])),
  "backend_batch_empty": ("backend", BatchBackendMsg(data=[])),
  # JSON-sourced ints in float fields (temperature=1) must decode as double on the C++ side
  "backend_user_int_in_float": ("backend", UserMsg(uid=9, input_ids=t([1]), sampling_params=SamplingParams(temperature=1, top_p=1))),
  "tok_detok": ("tokenizer", DetokenizeMsg(uid=3, next_token=151645, finished=True)),
  "tok_tokenize_str": ("tokenizer", TokenizeMsg(uid=4, text="hello 你好 \U0001F600 \n\t\"quote\"", sampling_params=sp)),
  "tok_tokenize_chat": ("tokenizer", TokenizeMsg(uid=5, text=[{"role": "system", "content": "be nice"},
                                                               {"role": "user", "content": "你好，世界"}], sampling_params=sp)),
  "tok_tokenize_empty_chat": ("tokenizer", TokenizeMsg(uid=6, text=[], sampling_params=sp)),
  "tok_abort": ("tokenizer", AbortMsg(uid=8)),
  "tok_batch": ("tokenizer", BatchTokenizerMsg(data=[DetokenizeMsg(uid=1, next_token=2, finished=False),
                                                     DetokenizeMsg(uid=3, next_token=4, finished=True)])),
  "front_reply": ("frontend", UserReply(uid=1, incremental_output="héllo 世界 \U0001F600", finished=False)),
  "front_reply_empty": ("frontend", UserReply(uid=2, incremental_output="", finished=True)),
  "front_batch": ("frontend", BatchFrontendMsg(data=[UserReply(uid=1, incremental_output="a", finished=False),
                                                     UserReply(uid=2, incremental_output="b", finished=True)])),
}
ENC = {"backend": BaseBackendMsg.encoder, "tokenizer": BaseTokenizerMsg.encoder, "frontend": BaseFrontendMsg.encoder}
os.makedirs(out, exist_ok=True)
index = {}
for name, (fam, obj) in cases.items():
    raw = msgpack.packb(ENC[fam](obj), use_bin_type=True)
    with open(os.path.join(out, name + ".bin"), "wb") as f: f.write(raw)
    index[name] = {"family": fam, "type": type(obj).__name__, "bytes": len(raw)}
json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1, sort_keys=True)
print(f"wrote {len(cases)} golden cases to {out}")
