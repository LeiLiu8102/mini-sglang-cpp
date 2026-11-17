#pragma once
// python/minisgl/models/weight.py (load_weight), TP=1: _shard_tensor is skipped (TP sharding deferred to Phase 8;
// the merge-group / expert-stack logic that is independent of TP is kept so adding sharding later only touches
// one function). Streams tensors out of the safetensors file(s), merges qkv/gate_up projections, stacks MoE
// experts, and copies each result into the pre-allocated destination tensor the model already owns (design.md
// §3.4 "one allocation" rule: no merge_buf-sized double allocation beyond what a single partial tensor needs).
#include <ATen/ATen.h>

#include <string>
#include <vector>

#include "minisgl/models/config.h"

namespace minisgl {

class Module;

// Loads every safetensors shard found in `model_dir`, matches each resulting (possibly merged/stacked) tensor
// against `model`'s named_parameters(), and copy_()s it in (with a dtype cast to `opts.dtype()`).
// Throws minisgl::Error on: a checkpoint key that matches no model parameter, a model parameter left unfilled,
// a shape mismatch, or an incomplete merge/expert group at EOF (mirrors the original's two assertions).
void load_weights_into(Module& model, const ModelConfig& cfg, const std::string& model_dir, at::TensorOptions opts);

}  // namespace minisgl
