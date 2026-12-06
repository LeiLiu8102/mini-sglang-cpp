#include "minisgl/layers/moe.h"

#include "minisgl/common/div.h"
#include "minisgl/moe/base.h"

namespace minisgl {

MoELayer::MoELayer(int64_t num_experts, int64_t top_k, int64_t hidden_size, int64_t intermediate_size,
                   bool renormalize, at::TensorOptions opts, TpInfo tp)
    : top_k_(top_k), renormalize_(renormalize), tp_size_(tp.size) {
  const int64_t local_intermediate = div_even(intermediate_size, tp.size);
  gate_up_proj = at::empty({num_experts, 2 * local_intermediate, hidden_size}, opts);
  down_proj = at::empty({num_experts, hidden_size, local_intermediate}, opts);
  register_param("gate_up_proj", &gate_up_proj);
  register_param("down_proj", &down_proj);
}

at::Tensor MoELayer::forward(const at::Tensor& hidden_states, const at::Tensor& router_logits, Context& ctx) const {
  at::Tensor out = ctx.moe_backend->forward(hidden_states, gate_up_proj, down_proj, router_logits, top_k_,
                                            renormalize_, "silu", /*apply_router_weight_on_input=*/false);
  if (tp_size_ > 1) out = ctx.tp_comm->all_reduce(out);
  return out;
}

MoeMLP::MoeMLP(const ModelConfig& cfg, at::TensorOptions opts, TpInfo tp)
    : gate(cfg.hidden_size, cfg.num_experts, /*has_bias=*/false, opts),
      experts(cfg.num_experts, cfg.num_experts_per_tok, cfg.hidden_size, cfg.moe_intermediate_size, cfg.norm_topk_prob,
             opts, tp) {
  register_child("gate", &gate);
  register_child("experts", &experts);
}

at::Tensor MoeMLP::forward(const at::Tensor& x, Context& ctx) const {
  at::Tensor router_logits = gate.forward(x);
  return experts.forward(x, router_logits, ctx);
}

}  // namespace minisgl
