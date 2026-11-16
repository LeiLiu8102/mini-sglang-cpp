#pragma once
// Registry<Factory>: one mechanism for every "open set" (attention backends, caches, models, MoE).
// Semantics mirror python/minisgl/utils/registry.py: duplicate registration is an error, and a
// failed lookup lists what *is* registered.
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "minisgl/common/error.h"

namespace minisgl {

template <class Factory, class Tag = void>
class Registry {
 public:
  static Registry& instance() {
    static Registry r;  // Meyers singleton: immune to static-init-order problems
    return r;
  }

  // Returns false on duplicate; the MINISGL_REGISTER macro turns that into an abort.
  bool add(std::string name, Factory f) {
    return items_.emplace(std::move(name), std::move(f)).second;
  }

  bool contains(std::string_view name) const { return items_.find(name) != items_.end(); }

  const Factory& at(std::string_view name) const {
    auto it = items_.find(name);
    if (it == items_.end()) {
      std::string msg = "unsupported item '" + std::string(name) + "'; supported: [";
      bool first = true;
      for (const auto& [k, _] : items_) {
        msg += (first ? "" : ", ") + k;
        first = false;
      }
      throw Error(msg + "]");
    }
    return it->second;
  }

  // Sorted (std::map) => deterministic across processes/ranks.
  std::vector<std::string> names() const {
    std::vector<std::string> out;
    out.reserve(items_.size());
    for (const auto& [k, _] : items_) out.push_back(k);
    return out;
  }

 private:
  Registry() = default;
  std::map<std::string, Factory, std::less<>> items_;
};

// Startup assertion: every name the program depends on must be registered. Call it from main() (or the process
// bootstrap) -- a registration lost to the linker then fails loudly and says exactly what is missing.
template <class RegistryT>
void require_registered(const char* what, std::initializer_list<const char*> names) {
  std::string missing;
  for (const char* n : names)
    if (!RegistryT::instance().contains(n)) missing += std::string(missing.empty() ? "" : ", ") + n;
  if (!missing.empty()) {
    std::string have;
    for (const auto& n : RegistryT::instance().names()) have += (have.empty() ? "" : ", ") + n;
    std::fprintf(stderr,
                 "[minisgl] startup check failed: %s not registered: [%s]; registered: [%s]. "
                 "A self-registering .cpp was probably dropped by the linker (put it in a "
                 "minisgl_add_registration_library()).\n",
                 what, missing.c_str(), have.c_str());
    std::abort();
  }
}

}  // namespace minisgl

#define MINISGL_CONCAT_(a, b) a##b
#define MINISGL_CONCAT(a, b) MINISGL_CONCAT_(a, b)
#define MINISGL_UNIQUE(prefix) MINISGL_CONCAT(prefix, __COUNTER__)

// Place in a .cpp. Static libraries drop unreferenced objects, so the .cpp holding registrations must
// be linked via an OBJECT library (see src/CMakeLists.txt) or whole-archive; and the app must assert
// that expected names are present at startup so silent loss becomes a startup crash.
#define MINISGL_REGISTER(RegistryT, name, factory)                                                 \
  [[maybe_unused]] static const bool MINISGL_UNIQUE(minisgl_reg_) = [] {                                            \
    if (!RegistryT::instance().add(name, factory)) {                                               \
      ::std::fprintf(stderr, "[minisgl] duplicate registration: %s\n", name);                      \
      ::std::abort();                                                                              \
    }                                                                                              \
    return true;                                                                                   \
  }()
