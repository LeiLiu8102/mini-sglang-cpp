// python/minisgl/moe/fused.py::FusedMoe, minus the Triton `fused_moe_kernel`/`moe_align_block_size` block
// kernel (design.md §5.5 option B: "按 expert 循环 + libtorch GEMM 的慢速参考实现" -- no Triton in this port).
// Routing (topk_softmax) still comes from sgl_kernel; everything after that is a plain per-expert loop of
// at::linear + silu_and_mul + index_add_, which needs a D2H sync per expert (how many tokens it got) and is
// therefore NOT CUDA-graph-capturable -- exactly the tradeoff design.md documents, used only for correctness.
#include "minisgl/common/error.h"
#include "minisgl/kernels/sgl_ops.h"
#include "minisgl/moe/base.h"

namespace minisgl {

namespace {

class FusedMoe : public MoeBackend {
 public:
  at::Tensor forward(const at::Tensor& hidden_states, const at::Tensor& w1, const at::Tensor& w2,
                     const at::Tensor& gating_output, int64_t topk, bool renormalize, std::string_view activation,
                     bool apply_router_weight_on_input) override {
    if (activation != "silu") throw Error("FusedMoe: unsupported activation '" + std::string(activation) + "'");

    const int64_t num_tokens = hidden_states.size(0);
    const int64_t num_experts = w1.size(0);
    auto device = hidden_states.device();

    // python's fused_topk: topk_softmax(renormalize=renormalize) then, if renormalize, an EXTRA manual
    // re-normalization pass (not redundant: the kernel's own renormalize is a softmax-domain thing, this one
    // re-normalizes the top-k WEIGHTS to sum to 1 after they've been selected).
    at::Tensor topk_weights = at::empty({num_tokens, topk}, at::TensorOptions().dtype(at::kFloat).device(device));
    at::Tensor topk_ids = at::empty({num_tokens, topk}, at::TensorOptions().dtype(at::kInt).device(device));
    kernels::topk_softmax(topk_weights, topk_ids, gating_output.to(at::kFloat), renormalize);
    if (renormalize) topk_weights = topk_weights / (topk_weights.sum(-1, /*keepdim=*/true) + 1e-8);

    // Flatten to one row per (token, chosen-expert) slot -- each flat row is exactly what python's
    // per-(M*topk) intermediate_cache1/cache2/cache3 rows represent, just gathered per-expert instead of
    // computed via a block-sparse kernel.
    at::Tensor token_idx = at::arange(num_tokens, at::TensorOptions().dtype(at::kLong).device(device))
                               .unsqueeze(1)
                               .expand({num_tokens, topk})
                               .reshape({-1});
    at::Tensor expert_flat = topk_ids.reshape({-1}).to(at::kLong);
    at::Tensor weight_flat = topk_weights.reshape({-1}).to(hidden_states.scalar_type());

    at::Tensor output = at::zeros_like(hidden_states);
    for (int64_t e = 0; e < num_experts; ++e) {
      at::Tensor mask = expert_flat.eq(e);
      // D2H sync, once per expert per forward -- the documented, accepted cost of the reference ("option B")
      // implementation (design.md §5.5): a real count is required before index_select can size its output.
      if (mask.sum().item<int64_t>() == 0) continue;
      at::Tensor slot_idx = mask.nonzero().squeeze(-1);
      at::Tensor tok_idx_e = token_idx.index_select(0, slot_idx);
      at::Tensor weight_e = weight_flat.index_select(0, slot_idx).unsqueeze(-1);

      at::Tensor x_e = hidden_states.index_select(0, tok_idx_e);
      if (apply_router_weight_on_input) x_e = x_e * weight_e;

      at::Tensor gate_up = at::linear(x_e, w1[e]);
      at::Tensor inter = at::empty({gate_up.size(0), gate_up.size(1) / 2}, gate_up.options());
      kernels::silu_and_mul(inter, gate_up);
      at::Tensor down = at::linear(inter, w2[e]);
      if (!apply_router_weight_on_input) down = down * weight_e;

      output.index_add_(0, tok_idx_e, down);
    }
    return output;
  }
};

}  // namespace

std::unique_ptr<MoeBackend> create_fused_moe_backend() { return std::make_unique<FusedMoe>(); }

}  // namespace minisgl
