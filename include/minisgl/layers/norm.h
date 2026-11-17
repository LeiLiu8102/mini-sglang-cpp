#pragma once
// python/minisgl/layers/norm.py, backed by sgl_ops::rmsnorm/fused_add_rmsnorm (kernels/sgl_ops.h).
#include <ATen/ATen.h>

#include "minisgl/core/module.h"

namespace minisgl {

// RMSNorm without a residual stream (used for q_norm/k_norm on per-head vectors).
class RMSNorm : public Module {
 public:
  RMSNorm(int64_t size, double eps, at::TensorOptions opts);
  at::Tensor forward(const at::Tensor& x) const;     // out-of-place
  void forward_inplace(at::Tensor& x) const;          // in place (python: forward_inplace(x, out=x))

  at::Tensor weight;
  double eps;
};

// Fuses "residual = x + residual; x = rmsnorm(residual)" into one kernel call, matching the decoder-layer
// pattern `x, residual = norm(x, residual)`.
class RMSNormFused : public Module {
 public:
  RMSNormFused(int64_t size, double eps, at::TensorOptions opts);
  // residual may be an undefined Tensor (first norm in the layer stack): returns (rmsnorm(x), x).
  // Otherwise updates x and residual IN PLACE and returns (x, residual) (matches the original's aliasing).
  std::pair<at::Tensor, at::Tensor> forward(at::Tensor x, at::Tensor residual) const;

  at::Tensor weight;
  double eps;
};

}  // namespace minisgl
