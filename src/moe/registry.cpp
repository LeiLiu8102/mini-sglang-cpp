// python/minisgl/moe/__init__.py's SUPPORTED_MOE_BACKENDS.register("fused"). Kept in its own TU so the linker
// cannot drop it (design.md's registration-library convention, see cmake/Registration.cmake).
#include "minisgl/moe/base.h"

namespace minisgl {

std::unique_ptr<MoeBackend> create_fused_moe_backend();

MINISGL_REGISTER(MoeBackendRegistry, "fused", (MoeBackendFactory)[] { return create_fused_moe_backend(); });

}  // namespace minisgl
