#include "minisgl/layers/mlp.h"

#include "minisgl/common/error.h"
#include "minisgl/kernels/sgl_ops.h"

namespace minisgl {

GatedMLP::GatedMLP(const ModelConfig& cfg, at::TensorOptions opts, TpInfo tp)
    : gate_up_proj(cfg.hidden_size, cfg.intermediate_size, /*has_bias=*/false, opts, tp),
      down_proj(cfg.intermediate_size, cfg.hidden_size, /*has_bias=*/false, opts, tp) {
  if (cfg.hidden_act != "silu") throw Error("unsupported hidden_act '" + cfg.hidden_act + "' (only silu is wired up)");
  register_child("gate_up_proj", &gate_up_proj);
  register_child("down_proj", &down_proj);
}

at::Tensor GatedMLP::forward(const at::Tensor& x, Context& ctx) const {
  auto gate_up = gate_up_proj.forward(x);
  auto y = at::empty({gate_up.size(0), gate_up.size(1) / 2}, gate_up.options());
  kernels::silu_and_mul(y, gate_up);
  return down_proj.forward(y, ctx);
}

}  // namespace minisgl
