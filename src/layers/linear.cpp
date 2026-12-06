#include "minisgl/layers/linear.h"

namespace minisgl {

LinearBase::LinearBase(int64_t in_features, int64_t out_features, bool has_bias, at::TensorOptions opts) {
  weight = at::empty({out_features, in_features}, opts);
  register_param("weight", &weight);
  if (has_bias) {
    bias = at::empty({out_features}, opts);
    register_param("bias", &bias);
  }
}

at::Tensor LinearBase::forward(const at::Tensor& x) const { return at::linear(x, weight, bias.defined() ? bias : at::Tensor()); }

LinearQKVMerged::LinearQKVMerged(int64_t hidden_size, int64_t head_dim, int64_t num_qo_heads, int64_t num_kv_heads,
                                 bool has_bias, at::TensorOptions opts, TpInfo tp)
    : LinearBase(hidden_size,
                 (div_even(num_qo_heads, tp.size) + 2 * div_even(num_kv_heads, tp.size, /*allow_replicate=*/true)) *
                     head_dim,
                 has_bias, opts),
      qo_dim_(div_even(num_qo_heads, tp.size) * head_dim),
      kv_dim_(div_even(num_kv_heads, tp.size, /*allow_replicate=*/true) * head_dim) {}

LinearColParallelMerged::LinearColParallelMerged(int64_t in_features, int64_t out_features_each, bool has_bias,
                                                 at::TensorOptions opts, TpInfo tp)
    : LinearBase(in_features, 2 * div_even(out_features_each, tp.size), has_bias, opts) {}

LinearRowParallel::LinearRowParallel(int64_t in_features, int64_t out_features, bool has_bias, at::TensorOptions opts,
                                     TpInfo tp)
    : LinearBase(div_even(in_features, tp.size), out_features, has_bias, opts), tp_size_(tp.size) {}

at::Tensor LinearRowParallel::forward(const at::Tensor& x, Context& ctx) const {
  at::Tensor y = LinearBase::forward(x);
  if (tp_size_ > 1) y = ctx.tp_comm->all_reduce(y);
  return y;
}

}  // namespace minisgl
