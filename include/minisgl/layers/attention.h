#pragma once
// python/minisgl/layers/attention.py (AttentionLayer) + layers/utils.py (RopeAttn). Combines qkv_proj's output
// split, optional q/k norm, rope, the attention backend call, and o_proj -- i.e. the whole self-attention block.
// num_qo_heads/num_kv_heads below are already LOCAL (this rank's share, design.md Phase 8) -- AttentionLayer
// itself issues no communication; o_proj's all_reduce is the attention block's only collective.
#include "minisgl/attention/base.h"
#include "minisgl/common/div.h"
#include "minisgl/core/context.h"
#include "minisgl/dist/tp_info.h"
#include "minisgl/layers/linear.h"
#include "minisgl/layers/norm.h"
#include "minisgl/layers/rotary.h"
#include "minisgl/models/config.h"

namespace minisgl {

class AttentionLayer : public Module {
 public:
  AttentionLayer(const ModelConfig& cfg, int64_t layer_id, bool has_qk_norm, const RotaryEmbedding& rope,
                 at::TensorOptions opts, TpInfo tp);

  // qkv: [T, (nqo+2nkv)*hd], already projected by qkv_proj. Returns attention output [T, nqo*hd] (pre o_proj).
  at::Tensor forward(const at::Tensor& qkv, const at::Tensor& positions, Context& ctx) const;

  int64_t num_qo_heads, num_kv_heads, head_dim;  // LOCAL head counts (already divided by tp.size)
  std::unique_ptr<RMSNorm> q_norm, k_norm;  // null unless has_qk_norm

 private:
  int64_t layer_id_;
  const RotaryEmbedding& rope_;  // owned by the model (shared across layers, like the original's functools.cache)
};

// The full "RopeAttn" block: qkv_proj -> AttentionLayer -> o_proj.
class RopeAttnBlock : public Module {
 public:
  RopeAttnBlock(const ModelConfig& cfg, int64_t layer_id, bool has_attn_bias, bool has_qk_norm,
               const RotaryEmbedding& rope, at::TensorOptions opts, TpInfo tp);
  at::Tensor forward(const at::Tensor& x, const at::Tensor& positions, Context& ctx) const;

  LinearQKVMerged qkv_proj;
  AttentionLayer attn;
  LinearRowParallel o_proj;
};

}  // namespace minisgl
