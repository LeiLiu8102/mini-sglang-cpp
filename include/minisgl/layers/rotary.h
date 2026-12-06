#pragma once
// python/minisgl/layers/rotary.py. Precomputes the cos/sin cache (fp32, as required by kernels::rope_inplace --
// see docs/spikes.md Phase 3a) and applies it in place via sgl_ops. rope_scaling (llama3/yarn, design.md Phase
// 9: Llama-3's long-context configs use "llama3" scaling) adjusts inv_freq before building the cache; any
// other rope_type throws (ModelConfig::from_json_text already rejects unknown types earlier, so this would
// only fire if a new type is added to the config parser without a matching post_process here).
#include <ATen/ATen.h>

#include "minisgl/models/config.h"

namespace minisgl {

class RotaryEmbedding {
 public:
  RotaryEmbedding(const RotaryConfig& cfg, at::Device device);
  // q: [T, nqo*hd], k: [T, nkv*hd]. Both modified in place.
  void forward(const at::Tensor& positions, at::Tensor& q, at::Tensor& k) const;

  int64_t head_size() const { return head_size_; }

 private:
  int64_t head_size_;
  at::Tensor cos_sin_cache_;  // float32, [max_position, rotary_dim]
};

}  // namespace minisgl
