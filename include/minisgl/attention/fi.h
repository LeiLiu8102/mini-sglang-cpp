#pragma once
// python/minisgl/attention/fi.py (FlashInferBackend / FIMetadata). Only the use_tensor_cores=true path
// (BatchPrefillWithPagedKVCacheWrapper for both prefill and decode) is implemented -- see kernels/fi_ops.h's
// header comment for why that is the only path every model in this repo's golden configs needs.
// CUDA-graph hooks deferred to Phase 7, same as fa.h.
#include <optional>

#include "minisgl/attention/base.h"
#include "minisgl/kernels/fi_ops.h"
#include "minisgl/kvcache/pool.h"

namespace minisgl {

// python/minisgl/attention/fi.py plans ONCE per batch (cached across all layers via
// FIMetadata.initialized / _initialize_metadata_once), not once per layer -- planning does a pinned-buffer
// write + async H2D copy that would race with itself if re-run while a previous plan's copy is still in
// flight. FIMetadata mirrors that: it carries the host-side staging tensors and a lazily-populated
// kernels::fi::PlanInfo, and FlashInferBackend::forward() plans only on the first layer of a batch.
class FIMetadata final : public AttnMetadata {
 public:
  at::Tensor qo_indptr, kv_indptr;    // [bs+1] int32, device
  at::Tensor kv_indices;              // [sum(device_len)] int32, device (page_size=1: raw token slots)
  at::Tensor last_page_len;           // [bs] int32, device, always ones
  at::Tensor qo_indptr_host, kv_indptr_host, kv_lens_host;  // pinned CPU mirrors, built once in prepare_metadata
  int64_t total_num_rows = 0, batch_size = 0;

  std::optional<kernels::fi::PlanInfo> plan_info;  // filled by FlashInferBackend::forward() on first use

  at::Tensor last_token_indices(int64_t bs) const override { return qo_indptr.slice(0, 1, 1 + bs) - 1; }
  void record_stream(at::cuda::CUDAStream compute_stream) override {
    qo_indptr.record_stream(compute_stream);
    kv_indptr.record_stream(compute_stream);
    kv_indices.record_stream(compute_stream);
    last_page_len.record_stream(compute_stream);
  }
};

class FlashInferBackend final : public AttnBackend {
 public:
  FlashInferBackend(KVCachePool& kv, double softmax_scale, at::Tensor* page_table_tokens);

  at::Tensor forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t layer_id,
                     ForwardBatch& batch) override;
  void prepare_metadata(ForwardBatch& batch) override;

 private:
  KVCachePool& kv_;
  double scale_;
  at::Tensor* page_table_tokens_;  // the engine's [rows, max_seq_len] token-granular page table (not owned)

  // Workspace buffers: owned for the backend's whole lifetime (kernels::fi::plan()/paged_run() require the
  // SAME tensors across the pair of calls -- see fi_ops.h). Allocated lazily on first prepare_metadata(),
  // once the device is known.
  at::Tensor float_workspace_, int_workspace_, pinned_int_workspace_;
  bool workspace_ready_ = false;
  void ensure_workspace(at::Device device);
};

}  // namespace minisgl
