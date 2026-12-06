// Pure lookup; separate from the registration file (same reasoning as src/radix/cache_factory.cpp: if the
// factory lived in the same TU as the registrations, "it happens to work because something references this
// file" would mask the registration-library requirement for every NEW model file added later).
#include "minisgl/common/check.h"
#include "minisgl/models/base.h"

namespace minisgl {

std::unique_ptr<LLMModel> create_model(const ModelConfig& cfg, at::TensorOptions opts, TpInfo tp) {
  MINISGL_CHECK(cfg.architectures.size() > 0, "config has no architectures[] entry");
  return ModelRegistry::instance().at(cfg.architectures[0])(cfg, opts, tp);
}

}  // namespace minisgl
