// All attention-backend registrations live in this one translation unit. Nothing references a symbol defined
// here, so it MUST be linked via minisgl_add_registration_library() (see src/attention/CMakeLists.txt); in a
// plain static library the linker would silently drop it (same reasoning as src/radix/cache_registry.cpp).
#include "minisgl/attention/fa.h"
#include "minisgl/attention/fi.h"
#include "minisgl/common/check.h"

namespace minisgl {

MINISGL_REGISTER(AttnBackendRegistry, "fa",
                  [](KVCachePool& kv, int64_t page_size, double scale, at::Tensor* page_table_tokens) -> std::unique_ptr<AttnBackend> {
                    return std::make_unique<FlashAttentionBackend>(kv, page_size, scale, page_table_tokens);
                  });

MINISGL_REGISTER(AttnBackendRegistry, "fi",
                  [](KVCachePool& kv, int64_t page_size, double scale, at::Tensor* page_table_tokens) -> std::unique_ptr<AttnBackend> {
                    // python/minisgl/attention/fi.py::FIMetadata.__post_init__ : "Currently only page_size=1
                    // is supported." The fi.h adapter bakes this in rather than taking page_size as a
                    // parameter; enforce it here so an engine wiring page_size>1 into "fi" fails at backend
                    // construction, not at the first confusing page-table shape mismatch inside forward().
                    MINISGL_CHECK(page_size == 1, "attention backend 'fi' requires page_size == 1, got ", page_size);
                    return std::make_unique<FlashInferBackend>(kv, scale, page_table_tokens);
                  });

}  // namespace minisgl
