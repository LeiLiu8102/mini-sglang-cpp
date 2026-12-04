#!/usr/bin/env python3
"""Generates the golden file tests/golden/chat_template.json: transformers.apply_chat_template's exact output
plus tokenizer.encode()'s token ids for a fixed set of multi-turn/system/CJK message lists, for each of the 4
target model families (design.md §9 Phase 5's acceptance criterion: "Chat template 渲染与
transformers.apply_chat_template 对拍...token ids 完全相同"). tests/unit/test_chat_template.cpp replays this
against minja + tokenizers-cpp and diffs -- no network/transformers needed to RUN that test, only to regenerate
this file when a model's template changes.

usage: gen_chat_template_golden.py <out-file> <model-id>[,<model-id>...]
Requires: pip install transformers jinja2>=3.1.6 (network access to download each model's tokenizer files).

meta-llama/Llama-3.1-8B-Instruct is a gated repo (401 without an authenticated+approved HF token); this repo's
checked-in golden file instead uses NousResearch/Meta-Llama-3.1-8B-Instruct, an ungated mirror with the
identical tokenizer.json/tokenizer_config.json content.
"""
import json
import sys

from transformers import AutoTokenizer

CASES = [
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I am doing well, thank you!"},
        {"role": "user", "content": "你好，今天天气怎么样？"},
    ],
    [
        {"role": "user", "content": "What is 2+2?"},
    ],
    [
        {"role": "system", "content": "Respond only in emoji. 😀"},
        {"role": "user", "content": "How's the weather?"},
        {"role": "assistant", "content": "☀️🌤️"},
        {"role": "user", "content": "And tomorrow?"},
        {"role": "assistant", "content": "🌧️"},
        {"role": "user", "content": "Thanks! 谢谢！"},
    ],
]

out_path, model_ids = sys.argv[1], sys.argv[2].split(",")
models = []
for model_id in model_ids:
    tok = AutoTokenizer.from_pretrained(model_id)
    cases = []
    for messages in CASES:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(prompt)
        cases.append({"messages": messages, "expected_prompt": prompt, "expected_ids": ids})
    models.append({
        "model_id": model_id,
        "bos_token": tok.bos_token or "",
        "eos_token": tok.eos_token or "",
        "cases": cases,
    })

with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"models": models}, f, ensure_ascii=False, indent=1)
print(f"wrote {out_path}: {len(models)} models x {len(CASES)} cases")
