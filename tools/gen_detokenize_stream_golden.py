#!/usr/bin/env python3
"""Generates tests/golden/detokenize_stream.json: real BPE token ids for mixed CJK/English/emoji text, plus the
one-shot tokenizer.decode() of the full sequence. design.md §9 Phase 5's second acceptance criterion:
"Detokenizer 中英混合、emoji 的流式输出拼接后 == 一次性 decode 的结果" -- tests/unit/test_detokenize_stream.cpp
replays the ids one-at-a-time through the production DetokenizeManager and checks the concatenated incremental
output against `expected_full_text` byte-for-byte.

usage: gen_detokenize_stream_golden.py <out-file> <model-id>
Requires: pip install transformers (network access).
"""
import json
import sys

from transformers import AutoTokenizer

TEXT = (
    "Hello 世界! 😀 This is a test 测试 with emoji 🎉🎊 and mixed 中英文 content.\n"
    "第二行：more CJK 字符和一些 English words mixed 在一起。"
)

out_path, model_id = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model_id)
ids = tok.encode(TEXT, add_special_tokens=False)
full_text = tok.decode(ids)

with open(out_path, "w", encoding="utf-8") as f:
    json.dump({
        "model_id": model_id,
        "eos_token": tok.eos_token or "",
        "token_ids": ids,
        "expected_full_text": full_text,
    }, f, ensure_ascii=False, indent=1)
print(f"wrote {out_path}: {len(ids)} tokens")
