// Pure lookup + hybrid-splitting; separate from the registration file (same reasoning as
// src/radix/cache_factory.cpp: keeps "a NEW backend file was added but forgot the registration library" from
// being silently masked by this file happening to be linked in anyway).
#include <sstream>

#include "minisgl/attention/base.h"
#include "minisgl/attention/hybrid.h"
#include "minisgl/common/error.h"

namespace minisgl {

void validate_attn_backend(const std::string& backend) {
  const size_t comma = backend.find(',');
  if (comma != std::string::npos && backend.find(',', comma + 1) != std::string::npos) {
    throw Error("only one comma is allowed in a hybrid attention backend: " + backend);
  }
  std::vector<std::string> names;
  size_t start = 0;
  while (true) {
    const size_t next_comma = backend.find(',', start);
    names.push_back(backend.substr(start, next_comma == std::string::npos ? std::string::npos : next_comma - start));
    if (next_comma == std::string::npos) break;
    start = next_comma + 1;
  }
  for (const auto& n : names) {
    if (AttnBackendRegistry::instance().contains(n)) continue;
    std::ostringstream msg;
    msg << "unsupported attention backend '" << n << "'; supported: [";
    const auto have = AttnBackendRegistry::instance().names();
    for (size_t i = 0; i < have.size(); ++i) msg << (i ? ", " : "") << have[i];
    msg << "]";
    throw Error(msg.str());
  }
}

std::unique_ptr<AttnBackend> create_attention_backend(const std::string& backend, KVCachePool& kv, int64_t page_size,
                                                       double softmax_scale, at::Tensor* page_table_tokens) {
  validate_attn_backend(backend);
  const size_t comma = backend.find(',');
  if (comma == std::string::npos) return AttnBackendRegistry::instance().at(backend)(kv, page_size, softmax_scale, page_table_tokens);

  const std::string p_backend = backend.substr(0, comma);
  const std::string d_backend = backend.substr(comma + 1);
  if (p_backend == d_backend) return AttnBackendRegistry::instance().at(p_backend)(kv, page_size, softmax_scale, page_table_tokens);

  auto prefill = AttnBackendRegistry::instance().at(p_backend)(kv, page_size, softmax_scale, page_table_tokens);
  auto decode = AttnBackendRegistry::instance().at(d_backend)(kv, page_size, softmax_scale, page_table_tokens);
  return std::make_unique<HybridBackend>(std::move(prefill), std::move(decode));
}

}  // namespace minisgl
