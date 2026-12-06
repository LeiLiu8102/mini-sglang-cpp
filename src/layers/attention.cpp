#include "minisgl/layers/attention.h"

namespace minisgl {

AttentionLayer::AttentionLayer(const ModelConfig& cfg, int64_t layer_id, RMSNorm* q_norm_in, RMSNorm* k_norm_in,
                               const RotaryEmbedding& rope, at::TensorOptions opts, TpInfo tp)
    : num_qo_heads(div_even(cfg.num_qo_heads, tp.size)),
      num_kv_heads(div_even(cfg.num_kv_heads, tp.size, /*allow_replicate=*/true)),
      head_dim(cfg.head_dim),
      q_norm(q_norm_in),
      k_norm(k_norm_in),
      layer_id_(layer_id),
      rope_(rope) {
  (void)opts;
}

at::Tensor AttentionLayer::forward(const at::Tensor& qkv, const at::Tensor& positions, Context& ctx) const {
  const int64_t qo_dim = num_qo_heads * head_dim, kv_dim = num_kv_heads * head_dim;
  auto parts = qkv.split({qo_dim, kv_dim, kv_dim}, -1);
  at::Tensor q = parts[0], k = parts[1], v = parts[2];

  // sgl_kernel::rmsnorm requires an exactly-2D CONTIGUOUS input (unlike python's flashinfer rmsnorm, which
  // accepts the strided 3D [T, heads, head_dim] view directly). q/k here are views into the fused qkv
  // tensor (row stride = qkv's full width, not qo_dim/kv_dim), so collapsing [T, heads] into one dimension
  // via plain view() is impossible (the per-row gap breaks view's contiguous-subspace requirement, caught
  // directly by the error this comment replaces) -- reshape() falls back to a copy here, and the
  // normalized result must be copied back into q/k's own (still strided) storage for rope_inplace/the attn
  // backend to see it, since forward_inplace normalized the COPY, not q/k's own strided memory.
  if (q_norm) {
    auto qh3 = q.view({-1, num_qo_heads, head_dim});
    auto q_flat = qh3.reshape({-1, head_dim});
    q_norm->forward_inplace(q_flat);
    qh3.copy_(q_flat.view({-1, num_qo_heads, head_dim}));
  }
  if (k_norm) {
    auto kh3 = k.view({-1, num_kv_heads, head_dim});
    auto k_flat = kh3.reshape({-1, head_dim});
    k_norm->forward_inplace(k_flat);
    kh3.copy_(k_flat.view({-1, num_kv_heads, head_dim}));
  }
  rope_.forward(positions, q, k);  // in place

  auto o = ctx.attn_backend->forward(q, k, v, layer_id_, *ctx.batch);
  return o.view({-1, qo_dim});
}

RopeAttnBlock::RopeAttnBlock(const ModelConfig& cfg, int64_t layer_id, bool has_attn_bias, bool has_qk_norm,
                            const RotaryEmbedding& rope, at::TensorOptions opts, TpInfo tp)
    : qkv_proj(cfg.hidden_size, cfg.head_dim, cfg.num_qo_heads, cfg.num_kv_heads, has_attn_bias, opts, tp),
      q_norm(has_qk_norm ? std::make_unique<RMSNorm>(cfg.head_dim, cfg.rms_norm_eps, opts) : nullptr),
      k_norm(has_qk_norm ? std::make_unique<RMSNorm>(cfg.head_dim, cfg.rms_norm_eps, opts) : nullptr),
      attn(cfg, layer_id, q_norm.get(), k_norm.get(), rope, opts, tp),
      // o_proj's `in_features` is the FULL (unsharded) qo dim -- LinearRowParallel divides it by tp.size
      // itself (matching qkv_proj's local qo_dim, which is also cfg.num_qo_heads/tp.size*head_dim).
      o_proj(cfg.num_qo_heads * cfg.head_dim, cfg.hidden_size, /*has_bias=*/false, opts, tp) {
  register_child("qkv_proj", &qkv_proj);
  // python's checkpoint keys are "self_attn.q_norm.weight"/"self_attn.k_norm.weight" (RopeAttn owns them
  // directly, design.md Phase 9 fix) -- register at THIS level, not nested under "attn".
  if (q_norm) register_child("q_norm", q_norm.get());
  if (k_norm) register_child("k_norm", k_norm.get());
  register_child("o_proj", &o_proj);
}

at::Tensor RopeAttnBlock::forward(const at::Tensor& x, const at::Tensor& positions, Context& ctx) const {
  auto qkv = qkv_proj.forward(x);
  auto o = attn.forward(qkv, positions, ctx);
  return o_proj.forward(o, ctx);
}

}  // namespace minisgl
