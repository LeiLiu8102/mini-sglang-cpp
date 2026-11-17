#pragma once
// python/minisgl/models/utils.py (GatedMLP): gate_up_proj -> silu_and_mul -> down_proj.
#include "minisgl/layers/linear.h"
#include "minisgl/models/config.h"

namespace minisgl {

class GatedMLP : public Module {
 public:
  GatedMLP(const ModelConfig& cfg, at::TensorOptions opts);
  at::Tensor forward(const at::Tensor& x) const;

  LinearColParallelMerged gate_up_proj;
  LinearRowParallel down_proj;
};

}  // namespace minisgl
