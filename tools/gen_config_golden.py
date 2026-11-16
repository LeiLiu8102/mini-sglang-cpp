#!/usr/bin/env python3
"""Parse each tests/golden/configs/*.json with the ORIGINAL ModelConfig.from_hf and write <name>.expected.json.
usage: gen_config_golden.py <mini-sglang-repo> <python-with-transformers>   (needs `transformers`; run on the pod)
"""
import dataclasses, glob, json, os, sys
repo = sys.argv[1]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(repo, "python"))
import tempfile
from transformers import AutoConfig
from minisgl.models.config import ModelConfig

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "golden", "configs")
for f in sorted(glob.glob(os.path.join(here, "*.json"))):
    if f.endswith(".expected.json"): continue
    raw = json.load(open(f))
    # Same path as the original's cached_load_hf_config(): AutoConfig picks the concrete class from model_type.
    with tempfile.TemporaryDirectory() as d:
        json.dump(raw, open(os.path.join(d, "config.json"), "w"))
        hf = AutoConfig.from_pretrained(d)
    hf = type(hf)(**hf.to_dict())
    cfg = ModelConfig.from_hf(hf)
    d = dataclasses.asdict(cfg)
    d["is_moe"] = cfg.is_moe
    json.dump(d, open(f[:-5] + ".expected.json", "w"), indent=1, sort_keys=True)
    print("wrote", os.path.basename(f))
