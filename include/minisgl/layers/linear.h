#pragma once
// python/minisgl/layers/linear.py (design.md Phase 8). Every TP-sharded class here takes the FULL (unsharded)
// dimensions, exactly like the original's constructors -- it divides by tp.size itself (python's div_even),
// so callers (models/*.cpp) never need to know this is TP-aware. `tp.size == 1` degenerates every class to
// what it was before Phase 8 (local size == full size, no all_reduce).
#include <ATen/ATen.h>

#include "minisgl/common/div.h"
#include "minisgl/core/context.h"
#include "minisgl/core/module.h"
#include "minisgl/dist/tp_info.h"

namespace minisgl {

class LinearBase : public Module {
 public:
  LinearBase(int64_t in_features, int64_t out_features, bool has_bias, at::TensorOptions opts);
  at::Tensor forward(const at::Tensor& x) const;

  at::Tensor weight;             // [out_features, in_features]
  at::Tensor bias;               // [out_features] or undefined
};

// A plain projection, replicated across TP ranks when TP>1 (e.g. the MoE router): full weight on every rank,
// no sharding, no communication.
class LinearReplicated : public LinearBase {
 public:
  using LinearBase::LinearBase;
};

// QKV fused into one weight: rows are [local_qo_heads*hd | local_kv_heads*hd | local_kv_heads*hd]. KV heads
// are REPLICATED (not sharded) when tp.size > num_kv_heads (python's div_even(..., allow_replicate=True)) --
// every rank with tp.size > num_kv_heads reads the SAME kv head(s), see weights/loader.cpp's _shard_tensor
// port for the matching checkpoint-side replication.
class LinearQKVMerged : public LinearBase {
 public:
  LinearQKVMerged(int64_t hidden_size, int64_t head_dim, int64_t num_qo_heads, int64_t num_kv_heads, bool has_bias,
                  at::TensorOptions opts, TpInfo tp);
  int64_t qo_dim() const { return qo_dim_; }  // LOCAL (this rank's) q dim, == local_num_qo_heads * head_dim
  int64_t kv_dim() const { return kv_dim_; }  // LOCAL kv dim, == local_num_kv_heads * head_dim

 private:
  int64_t qo_dim_, kv_dim_;
};

// gate_proj/up_proj fused: rows are [local_intermediate | local_intermediate] -- column-parallel, no
// communication here; the all_reduce happens once, after down_proj.
class LinearColParallelMerged : public LinearBase {
 public:
  LinearColParallelMerged(int64_t in_features, int64_t out_features_each, bool has_bias, at::TensorOptions opts,
                          TpInfo tp);
};

// o_proj / down_proj: row-parallel (python's LinearOProj/LinearRowParallel -- identical shape/behavior, kept
// as one class here since the original only split them for readability, design.md's port note). `in_features`
// is the FULL (unsharded) input size; the weight's local column count is in_features/tp.size. forward()
// all_reduces the result across TP ranks whenever tp.size > 1 -- every caller MUST pass the Context that was
// used to build the input (ctx.tp/ctx.tp_comm), not just the plain tensor.
class LinearRowParallel : public LinearBase {
 public:
  LinearRowParallel(int64_t in_features, int64_t out_features, bool has_bias, at::TensorOptions opts, TpInfo tp);
  at::Tensor forward(const at::Tensor& x, Context& ctx) const;

 private:
  int64_t tp_size_;
};

}  // namespace minisgl
