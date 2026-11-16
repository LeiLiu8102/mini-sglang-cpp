"""Shared setup for driving the ORIGINAL Python mini-sglang scheduler code on CPU as a test oracle.

Never modifies the original repo; everything is done by monkeypatching in this process.

- `fast_compare_key` is a JIT-compiled C++ helper that needs `ninja`; replaced by an exact Python
  equivalent of its std::mismatch (python/minisgl/kernel/csrc/src/radix.cpp). radix_cache.py imports it
  *inside the function* from the `minisgl.kernel` package, so both the package attribute and the
  submodule attribute must be patched.
- `new_ctx(page_size)`: the original keeps a write-once global Context; tests reset it the same way
  tests/core/test_cache_allocate.py does.
"""
import os, sys

def setup(repo):
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(repo, "python"))
    import torch
    import minisgl.kernel as kernel
    import minisgl.kernel.radix as kr

    def fast_compare_key(x, y):
        n = min(len(x), len(y))
        d = (x[:n] != y[:n]).nonzero()
        return int(d[0]) if len(d) else n

    kr.fast_compare_key = fast_compare_key
    kernel.fast_compare_key = fast_compare_key
    return torch

def new_ctx(page_size):
    import minisgl.core as core
    core._GLOBAL_CTX = None
    core.set_global_ctx(core.Context(page_size=page_size))
