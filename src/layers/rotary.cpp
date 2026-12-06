#include "minisgl/layers/rotary.h"

#include <cmath>

#include "minisgl/common/check.h"
#include "minisgl/common/error.h"
#include "minisgl/kernels/sgl_ops.h"

namespace minisgl {

namespace {
// python/minisgl/layers/rotary.py::_get_rope's "llama3" post_process: smoothly interpolates inv_freq between
// unscaled (short wavelengths) and divided-by-factor (long wavelengths) based on each frequency's wavelength
// relative to the original context length.
at::Tensor llama3_post_process(at::Tensor inv_freq, const RopeScaling& s) {
  auto wave_len = 2 * M_PI / inv_freq;
  const double orig_max = static_cast<double>(s.original_max_position_embeddings);
  if (s.low_freq_factor == s.high_freq_factor)
    return at::where(wave_len < orig_max / s.high_freq_factor, inv_freq, inv_freq / s.factor);
  const double delta = s.high_freq_factor - s.low_freq_factor;
  auto smooth = ((orig_max / wave_len) - s.low_freq_factor) / delta;
  smooth = at::clamp(smooth, 0.0, 1.0);
  auto factor_t = (1.0 - smooth) / s.factor + smooth;
  return factor_t * inv_freq;
}

// python's "yarn" post_process: a NON-LINEAR ramp (indexed by frequency position, not inv_freq's own value)
// between unscaled and divided-by-factor, with the ramp's [low, high] window derived from beta_fast/beta_slow.
at::Tensor yarn_post_process(at::Tensor inv_freq, const RopeScaling& s, int64_t rotary_dim, double base) {
  auto find_correction_dim = [&](double num_rotations) {
    return static_cast<double>(rotary_dim) *
           std::log(static_cast<double>(s.original_max_position_embeddings) / (num_rotations * 2 * M_PI)) /
           (2 * std::log(base));
  };
  const double low_d = std::max(std::floor(find_correction_dim(s.beta_fast)), 0.0);
  const double high_d = std::min(std::ceil(find_correction_dim(s.beta_slow)), static_cast<double>(rotary_dim / 2 - 1));
  auto opts_f = at::TensorOptions().dtype(at::kFloat);
  auto ramp = at::clamp((at::arange(rotary_dim / 2, opts_f) - low_d) / std::max(high_d - low_d, 1.0), 0.0, 1.0);
  return (inv_freq / s.factor) * ramp + inv_freq * (1.0 - ramp);
}
}  // namespace

RotaryEmbedding::RotaryEmbedding(const RotaryConfig& cfg, at::Device device) : head_size_(cfg.head_dim) {
  MINISGL_CHECK(cfg.rotary_dim == cfg.head_dim, "partial rotary_dim is not supported");
  auto opts_f = at::TensorOptions().dtype(at::kFloat);
  auto inv_freq = 1.0 / at::pow(cfg.base, at::arange(0, cfg.rotary_dim, 2, opts_f) / static_cast<double>(cfg.rotary_dim));
  if (cfg.scaling) {
    const auto& s = *cfg.scaling;
    if (s.rope_type == "llama3") inv_freq = llama3_post_process(inv_freq, s);
    else if (s.rope_type == "yarn") inv_freq = yarn_post_process(inv_freq, s, cfg.rotary_dim, cfg.base);
    else throw Error("rope_scaling type '" + s.rope_type + "' is not implemented yet");
  }
  auto t = at::arange(cfg.max_position, opts_f);
  auto freqs = at::outer(t, inv_freq);  // [max_position, rotary_dim/2]
  cos_sin_cache_ = at::cat({freqs.cos(), freqs.sin()}, -1).to(device);  // [max_position, rotary_dim], float32
}

void RotaryEmbedding::forward(const at::Tensor& positions, at::Tensor& q, at::Tensor& k) const {
  kernels::rope_inplace(positions, q, k, head_size_, cos_sin_cache_);
}

}  // namespace minisgl
