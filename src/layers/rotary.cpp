#include "minisgl/layers/rotary.h"

#include "minisgl/common/check.h"
#include "minisgl/common/error.h"
#include "minisgl/kernels/sgl_ops.h"

namespace minisgl {

RotaryEmbedding::RotaryEmbedding(const RotaryConfig& cfg, at::Device device) : head_size_(cfg.head_dim) {
  MINISGL_CHECK(cfg.rotary_dim == cfg.head_dim, "partial rotary_dim is not supported");
  if (cfg.scaling) throw Error("rope_scaling type '" + cfg.scaling->rope_type + "' is not implemented yet");
  auto opts_f = at::TensorOptions().dtype(at::kFloat);
  auto inv_freq = 1.0 / at::pow(cfg.base, at::arange(0, cfg.rotary_dim, 2, opts_f) / static_cast<double>(cfg.rotary_dim));
  auto t = at::arange(cfg.max_position, opts_f);
  auto freqs = at::outer(t, inv_freq);  // [max_position, rotary_dim/2]
  cos_sin_cache_ = at::cat({freqs.cos(), freqs.sin()}, -1).to(device);  // [max_position, rotary_dim], float32
}

void RotaryEmbedding::forward(const at::Tensor& positions, at::Tensor& q, at::Tensor& k) const {
  kernels::rope_inplace(positions, q, k, head_size_, cos_sin_cache_);
}

}  // namespace minisgl
