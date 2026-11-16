// All prefix-cache registrations live in this one translation unit. Nothing references a symbol defined here, so it
// MUST be linked via minisgl_add_registration_library() (see src/radix/CMakeLists.txt); in a plain static library the
// linker silently drops it. NaivePrefixCache::evict is defined here only to keep the naive cache in one place.
#include "minisgl/common/error.h"
#include "minisgl/radix/naive_cache.h"
#include "minisgl/radix/radix_cache.h"

namespace minisgl {

std::vector<SlotIdx> NaivePrefixCache::evict(int64_t size) {
  if (size == 0) return {};
  throw Error("NaivePrefixCache does not support eviction.");
}

MINISGL_REGISTER(PrefixCacheRegistry, "naive", [](int) -> std::unique_ptr<PrefixCache> { return std::make_unique<NaivePrefixCache>(); });
MINISGL_REGISTER(PrefixCacheRegistry, "radix", [](int page_size) -> std::unique_ptr<PrefixCache> { return std::make_unique<RadixPrefixCache>(page_size); });

}  // namespace minisgl
