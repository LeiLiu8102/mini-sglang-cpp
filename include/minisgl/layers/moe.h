#pragma once
// python/minisgl/layers/moe.py (MoELayer) + models/utils.py's MoEMLP. design.md §3.5/§5.5.
#include "minisgl/core/context.h"
#include "minisgl/dist/tp_info.h"
#include "minisgl/layers/linear.h"
#include "minisgl/models/config.h"

namespace minisgl {

// Owns the stacked per-expert weights and dispatches to ctx.moe_backend; does its own all_reduce (python's
// MoELayer.forward) since MoeBackend::forward is TP-oblivious.
class MoELayer : public Module {
 public:
  MoELayer(int64_t num_experts, int64_t top_k, int64_t hidden_size, int64_t intermediate_size, bool renormalize,
           at::TensorOptions opts, TpInfo tp);
  at::Tensor forward(const at::Tensor& hidden_states, const at::Tensor& router_logits, Context& ctx) const;

  at::Tensor gate_up_proj;  // [num_experts, 2*local_intermediate, hidden_size]
  at::Tensor down_proj;     // [num_experts, hidden_size, local_intermediate]

 private:
  int64_t top_k_;
  bool renormalize_;
  int64_t tp_size_;
};

// gate (router, replicated) -> MoELayer. Mirrors Qwen3's MoEMLP (models/utils.py): the only MoE-flavored MLP
// this port targets.
class MoeMLP : public Module {
 public:
  MoeMLP(const ModelConfig& cfg, at::TensorOptions opts, TpInfo tp);
  at::Tensor forward(const at::Tensor& x, Context& ctx) const;

  LinearReplicated gate;
  MoELayer experts;
};

}  // namespace minisgl
