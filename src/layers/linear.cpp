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
                                 bool has_bias, at::TensorOptions opts)
    : LinearBase(hidden_size, (num_qo_heads + 2 * num_kv_heads) * head_dim, has_bias, opts),
      qo_dim_(num_qo_heads * head_dim),
      kv_dim_(num_kv_heads * head_dim) {}

LinearColParallelMerged::LinearColParallelMerged(int64_t in_features, int64_t out_features_each, bool has_bias,
                                                 at::TensorOptions opts)
    : LinearBase(in_features, 2 * out_features_each, has_bias, opts) {}

}  // namespace minisgl
