#pragma once
// python/minisgl/attention/base.h. AttnMetadata is backend-specific (owned by ForwardBatch for the duration of
// one forward pass); AttnBackend is the open-set abstraction (fa/fi/trtllm/hybrid) registered by name.
#include <ATen/ATen.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "minisgl/common/registry.h"

namespace minisgl {

struct ForwardBatch;  // fwd-declared: core/context.h

class AttnMetadata {
 public:
  virtual ~AttnMetadata() = default;
  // Index into the flattened [total_tokens] axis of the *last* token of each of the first `bs` requests
  // (used by ParallelLMHead to pick out next-token logits during prefill).
  virtual at::Tensor last_token_indices(int64_t bs) const = 0;
};

class AttnBackend {
 public:
  virtual ~AttnBackend() = default;
  // q: [T, nqo*hd], k/v: [T, nkv*hd] (already rope'd). Returns [T, nqo*hd].
  virtual at::Tensor forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t layer_id,
                             ForwardBatch& batch) = 0;
  virtual void prepare_metadata(ForwardBatch& batch) = 0;
  // CUDA graph capture/replay hooks (Phase 7); default no-ops so fa/fi can be used before graph support lands.
  virtual void init_capture_graph(int64_t /*max_seq_len*/, const std::vector<int64_t>& /*bs_list*/) {}
  virtual void prepare_for_capture(ForwardBatch& /*batch*/) {}
  virtual void prepare_for_replay(ForwardBatch& /*batch*/) {}
};

using AttnBackendFactory = std::function<std::unique_ptr<AttnBackend>()>;
struct AttnBackendTag {};
using AttnBackendRegistry = Registry<AttnBackendFactory, AttnBackendTag>;

}  // namespace minisgl
