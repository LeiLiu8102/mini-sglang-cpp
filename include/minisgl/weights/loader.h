#pragma once
// python/minisgl/models/weight.py (load_weight). Streams tensors out of the safetensors file(s), shards each
// one for THIS rank (python's _shard_tensor, design.md Phase 8 -- a no-op when tp.size == 1), merges
// qkv/gate_up projections, stacks MoE experts, and copies each result into the pre-allocated destination
// tensor the model already owns (design.md §3.4 "one allocation" rule: no merge_buf-sized double allocation
// beyond what a single partial tensor needs). Sharding happens BEFORE merging, same order as python: a
// checkpoint's separate q_proj/k_proj/v_proj tensors are each sharded on their own dim-0 first, then
// concatenated into the local qkv_proj shape.
#include <ATen/ATen.h>

#include <string>
#include <vector>

#include "minisgl/dist/tp_info.h"
#include "minisgl/models/config.h"

namespace minisgl {

class Module;

// Loads every safetensors shard found in `model_dir`, matches each resulting (possibly sharded/merged/stacked)
// tensor against `model`'s named_parameters(), and copy_()s it in (with a dtype cast to `opts.dtype()`).
// Throws minisgl::Error on: a checkpoint key that matches no model parameter, a model parameter left unfilled,
// a shape mismatch, or an incomplete merge/expert group at EOF (mirrors the original's two assertions).
void load_weights_into(Module& model, const ModelConfig& cfg, const std::string& model_dir, at::TensorOptions opts,
                       TpInfo tp = {});

}  // namespace minisgl
