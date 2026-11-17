#pragma once
// python/minisgl/layers/linear.py, TP=1 only for now (no DistributedCommunicator; design defers TP to Phase 8).
// Still named *Replicated/*Merged to keep the names stable when TP is added -- the fields that matter for TP
// (full vs local sizes) are already distinct so a later patch does not need to touch model files.
#include <ATen/ATen.h>

#include "minisgl/core/module.h"

namespace minisgl {

class LinearBase : public Module {
 public:
  LinearBase(int64_t in_features, int64_t out_features, bool has_bias, at::TensorOptions opts);
  at::Tensor forward(const at::Tensor& x) const;

  at::Tensor weight;             // [out_features, in_features]
  at::Tensor bias;               // [out_features] or undefined
};

// A plain projection, replicated across TP ranks when TP>1 (e.g. the MoE router).
class LinearReplicated : public LinearBase {
 public:
  using LinearBase::LinearBase;
};

// QKV fused into one weight: rows are [q_heads*hd | kv_heads*hd | kv_heads*hd].
class LinearQKVMerged : public LinearBase {
 public:
  LinearQKVMerged(int64_t hidden_size, int64_t head_dim, int64_t num_qo_heads, int64_t num_kv_heads, bool has_bias,
                  at::TensorOptions opts);
  int64_t qo_dim() const { return qo_dim_; }
  int64_t kv_dim() const { return kv_dim_; }

 private:
  int64_t qo_dim_, kv_dim_;
};

// gate_proj/up_proj fused: rows are [intermediate | intermediate].
class LinearColParallelMerged : public LinearBase {
 public:
  LinearColParallelMerged(int64_t in_features, int64_t out_features_each, bool has_bias, at::TensorOptions opts);
};

// o_proj / down_proj: row-parallel in the original (all-reduce after). TP=1 here, so forward() is the bare matmul.
class LinearRowParallel : public LinearBase {
 public:
  using LinearBase::LinearBase;
};

}  // namespace minisgl
