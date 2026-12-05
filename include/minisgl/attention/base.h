#pragma once
// python/minisgl/attention/base.h. AttnMetadata is backend-specific (owned by ForwardBatch for the duration of
// one forward pass); AttnBackend is the open-set abstraction (fa/fi/trtllm/hybrid) registered by name.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>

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
  // Overlap scheduling only (design.md §4.4/§6.3): this metadata's device tensors are allocated by
  // prepare_metadata() on the scheduler's "meta" stream, then read by the attention kernel on the engine's
  // dedicated compute stream -- the caching allocator tracks "free" by allocation stream, so without calling
  // record_stream(compute_stream) on each of them, their memory could be handed back to another allocation
  // while the compute stream is still reading it (an intermittent illegal-memory-access, design.md §11 risk
  // #2). Default no-op: harmless for the eager non-overlap path, which never crosses streams this way.
  virtual void record_stream(at::cuda::CUDAStream /*compute_stream*/) {}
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
  // True iff the three hooks above are actually implemented (not just inherited no-ops). Engine checks this
  // before enabling CUDA graphs so an unsupported backend (e.g. "fi": its capture path would need flashinfer's
  // own CUDAGraphBatchDecodeWithPagedKVCacheWrapper, not ported -- design.md Phase 7's scope note) fails at
  // construction with a clear message instead of crashing on a null attn_metadata during the first capture.
  virtual bool supports_cuda_graph() const { return false; }
};

class KVCachePool;  // fwd-declared: kvcache/pool.h

// Every registered backend ("fa", "fi", ...) is constructed from the same four dependencies: the KV pool, the
// pool's page size (fi.cpp enforces this must be 1; fa tolerates any value), the attention softmax scale, and
// the engine's token-granular page table. Mirrors python/minisgl/attention/__init__.py's
// `BackendCreator = Protocol[[ModelConfig], BaseAttnBackend]`, except the dependencies are passed explicitly
// instead of being pulled from a global ctx (design.md §4.5).
using AttnBackendFactory =
    std::function<std::unique_ptr<AttnBackend>(KVCachePool&, int64_t page_size, double softmax_scale, at::Tensor*)>;
struct AttnBackendTag {};
using AttnBackendRegistry = Registry<AttnBackendFactory, AttnBackendTag>;

// Splits "fa,fi" into prefill="fa"/decode="fi" and builds a HybridBackend; a plain name builds that backend
// directly. Mirrors python/minisgl/attention/__init__.py::create_attention_backend. Throws minisgl::Error on
// an unregistered name or a backend string with more than one comma.
std::unique_ptr<AttnBackend> create_attention_backend(const std::string& backend, KVCachePool& kv, int64_t page_size,
                                                       double softmax_scale, at::Tensor* page_table_tokens);
// Throws minisgl::Error (listing what IS registered) if any comma-separated component of `backend` is not a
// registered name. Mirrors validate_attn_backend's role in server/args.py: called from CLI argument parsing,
// before any backend is actually constructed.
void validate_attn_backend(const std::string& backend);

}  // namespace minisgl
