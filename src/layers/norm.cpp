#include "minisgl/layers/norm.h"

#include "minisgl/kernels/sgl_ops.h"

namespace minisgl {

RMSNorm::RMSNorm(int64_t size, double eps_, at::TensorOptions opts) : eps(eps_) {
  weight = at::empty({size}, opts);
  register_param("weight", &weight);
}
at::Tensor RMSNorm::forward(const at::Tensor& x) const {
  auto out = at::empty_like(x);
  kernels::rmsnorm(out, x, weight, eps);
  return out;
}
void RMSNorm::forward_inplace(at::Tensor& x) const { kernels::rmsnorm(x, x, weight, eps); }

RMSNormFused::RMSNormFused(int64_t size, double eps_, at::TensorOptions opts) : eps(eps_) {
  weight = at::empty({size}, opts);
  register_param("weight", &weight);
}
std::pair<at::Tensor, at::Tensor> RMSNormFused::forward(at::Tensor x, at::Tensor residual) const {
  if (!residual.defined()) {
    // First norm in the layer stack: no residual yet. `x` itself becomes the running residual.
    auto out = at::empty_like(x);
    kernels::rmsnorm(out, x, weight, eps);
    return {out, x};
  }
  // residual += x; x = rmsnorm(residual)  -- both mutated in place, matching sgl_kernel's fused_add_rmsnorm.
  kernels::fused_add_rmsnorm(x, residual, weight, eps);
  return {x, residual};
}

}  // namespace minisgl
