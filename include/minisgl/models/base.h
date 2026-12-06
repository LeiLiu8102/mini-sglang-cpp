#pragma once
// python/minisgl/models/base.py (BaseLLMModel) + registry (models/register.py), keyed by HF architectures[0].
#include <ATen/ATen.h>

#include <functional>
#include <memory>
#include <string>

#include "minisgl/common/registry.h"
#include "minisgl/core/context.h"
#include "minisgl/core/module.h"
#include "minisgl/dist/tp_info.h"
#include "minisgl/models/config.h"

namespace minisgl {

class LLMModel : public Module {
 public:
  virtual ~LLMModel() = default;
  // Reads ctx.batch->input_ids/positions; returns logits [bs_or_T, vocab_size] (bs during prefill after the
  // LMHead's last-token selection, T during decode).
  virtual at::Tensor forward(Context& ctx) = 0;
};

using ModelFactory = std::function<std::unique_ptr<LLMModel>(const ModelConfig&, at::TensorOptions, TpInfo)>;
struct ModelTag {};
using ModelRegistry = Registry<ModelFactory, ModelTag>;

std::unique_ptr<LLMModel> create_model(const ModelConfig& cfg, at::TensorOptions opts, TpInfo tp = {});

}  // namespace minisgl
