// Pure lookup; separate from the registration file (same reasoning as src/attention/factory.cpp).
#include "minisgl/moe/base.h"

namespace minisgl {

std::unique_ptr<MoeBackend> create_moe_backend(const std::string& backend) {
  return MoeBackendRegistry::instance().at(backend)();
}

}  // namespace minisgl
