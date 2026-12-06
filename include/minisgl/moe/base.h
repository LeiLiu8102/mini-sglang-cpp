#pragma once
// python/minisgl/moe/base.py (BaseMoeBackend) + registry (python/minisgl/moe/__init__.py). design.md §3.5/§5.5:
// an open set (like attention backends/models), registered by name, so a future Triton-AOT/CUTLASS backend
// can be added without touching MoELayer.
#include <ATen/ATen.h>

#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include "minisgl/common/registry.h"

namespace minisgl {

class MoeBackend {
 public:
  virtual ~MoeBackend() = default;
  // hidden_states: [T, H]. w1 (gate_up, per-expert fused): [E, 2*I, H]. w2 (down): [E, H, I].
  // gating_output: [T, E] (router logits, pre-softmax). Returns [T, H]. Does not all_reduce -- MoELayer does
  // that itself when tp.size > 1 (mirrors python's MoELayer.forward: the backend is TP-oblivious).
  virtual at::Tensor forward(const at::Tensor& hidden_states, const at::Tensor& w1, const at::Tensor& w2,
                             const at::Tensor& gating_output, int64_t topk, bool renormalize,
                             std::string_view activation, bool apply_router_weight_on_input) = 0;
};

using MoeBackendFactory = std::function<std::unique_ptr<MoeBackend>()>;
struct MoeBackendTag {};
using MoeBackendRegistry = Registry<MoeBackendFactory, MoeBackendTag>;

// Throws minisgl::Error (listing what IS registered) on an unknown name.
std::unique_ptr<MoeBackend> create_moe_backend(const std::string& backend);

}  // namespace minisgl
