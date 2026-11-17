#pragma once
// python/minisgl/layers/rotary.py. Precomputes the cos/sin cache (fp32, as required by kernels::rope_inplace --
// see docs/spikes.md Phase 3a) and applies it in place via sgl_ops. rope_scaling support (llama3/yarn) is
// deferred to whichever model phase first needs it (none of Qwen2/Llama-3-base/Qwen3-dense require it for the
// configs we target first); `ModelConfig::rotary.scaling` already carries the data when that lands.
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
