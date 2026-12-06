#pragma once
// python/minisgl/models/utils.py (GatedMLP): gate_up_proj -> silu_and_mul -> down_proj. The all_reduce
// boundary is after down_proj, not after gate_up_proj (design.md Phase 8 / linear.py's layer shapes).
#include "minisgl/core/context.h"
#include "minisgl/dist/tp_info.h"
#include "minisgl/layers/linear.h"
#include "minisgl/models/config.h"

namespace minisgl {

class GatedMLP : public Module {
 public:
  GatedMLP(const ModelConfig& cfg, at::TensorOptions opts, TpInfo tp);
  at::Tensor forward(const at::Tensor& x, Context& ctx) const;

  LinearColParallelMerged gate_up_proj;
  LinearRowParallel down_proj;
};

}  // namespace minisgl
