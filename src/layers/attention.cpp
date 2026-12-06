#include "minisgl/layers/attention.h"

namespace minisgl {

AttentionLayer::AttentionLayer(const ModelConfig& cfg, int64_t layer_id, bool has_qk_norm, const RotaryEmbedding& rope,
                               at::TensorOptions opts, TpInfo tp)
    : num_qo_heads(div_even(cfg.num_qo_heads, tp.size)),
      num_kv_heads(div_even(cfg.num_kv_heads, tp.size, /*allow_replicate=*/true)),
      head_dim(cfg.head_dim),
      layer_id_(layer_id),
      rope_(rope) {
  if (has_qk_norm) {
    q_norm = std::make_unique<RMSNorm>(head_dim, cfg.rms_norm_eps, opts);
    k_norm = std::make_unique<RMSNorm>(head_dim, cfg.rms_norm_eps, opts);
    register_child("q_norm", q_norm.get());
    register_child("k_norm", k_norm.get());
  }
}

at::Tensor AttentionLayer::forward(const at::Tensor& qkv, const at::Tensor& positions, Context& ctx) const {
  const int64_t qo_dim = num_qo_heads * head_dim, kv_dim = num_kv_heads * head_dim;
  auto parts = qkv.split({qo_dim, kv_dim, kv_dim}, -1);
  at::Tensor q = parts[0], k = parts[1], v = parts[2];

  if (q_norm) {
    auto qh = q.view({-1, num_qo_heads, head_dim});
    q_norm->forward_inplace(qh);
  }
  if (k_norm) {
    auto kh = k.view({-1, num_kv_heads, head_dim});
    k_norm->forward_inplace(kh);
  }
  rope_.forward(positions, q, k);  // in place

  auto o = ctx.attn_backend->forward(q, k, v, layer_id_, *ctx.batch);
  return o.view({-1, qo_dim});
}

RopeAttnBlock::RopeAttnBlock(const ModelConfig& cfg, int64_t layer_id, bool has_attn_bias, bool has_qk_norm,
                            const RotaryEmbedding& rope, at::TensorOptions opts, TpInfo tp)
    : qkv_proj(cfg.hidden_size, cfg.head_dim, cfg.num_qo_heads, cfg.num_kv_heads, has_attn_bias, opts, tp),
      attn(cfg, layer_id, has_qk_norm, rope, opts, tp),
      // o_proj's `in_features` is the FULL (unsharded) qo dim -- LinearRowParallel divides it by tp.size
      // itself (matching qkv_proj's local qo_dim, which is also cfg.num_qo_heads/tp.size*head_dim).
      o_proj(cfg.num_qo_heads * cfg.head_dim, cfg.hidden_size, /*has_bias=*/false, opts, tp) {
  register_child("qkv_proj", &qkv_proj);
  register_child("attn", &attn);
  register_child("o_proj", &o_proj);
}

at::Tensor RopeAttnBlock::forward(const at::Tensor& x, const at::Tensor& positions, Context& ctx) const {
  auto qkv = qkv_proj.forward(x);
  auto o = attn.forward(qkv, positions, ctx);
  return o_proj.forward(o, ctx);
}

}  // namespace minisgl
