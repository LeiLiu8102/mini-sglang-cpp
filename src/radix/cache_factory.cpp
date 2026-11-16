#include "minisgl/radix/prefix_cache.h"

namespace minisgl {

// Pure lookup. The "radix"/"naive" registrations live in cache_registry.cpp, which must be linked through the
// registration library (see cmake/Registration.cmake); if it was dropped, Registry::at() throws with the list of
// what IS registered, which is empty -- an unmistakable message.
std::unique_ptr<PrefixCache> create_prefix_cache(const std::string& type, int page_size) {
  return PrefixCacheRegistry::instance().at(type)(page_size);
}

}  // namespace minisgl
