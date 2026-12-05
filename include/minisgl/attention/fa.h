#pragma once
// python/minisgl/attention/fa.py (FlashAttentionBackend / FAMetadata), incl. Phase 7's CUDA-graph hooks.
#include <optional>
#include <vector>

#include "minisgl/attention/base.h"
#include "minisgl/kvcache/pool.h"

namespace minisgl {

class FAMetadata final : public AttnMetadata {
 public:
  at::Tensor cu_seqlens_q, cu_seqlens_k;  // [bs+1] int32
  at::Tensor cache_seqlens;               // [bs] int32 (K length per request, i.e. device_len)
  at::Tensor page_table;                  // [bs, max_pages] int32 (page units, not token units)
  int64_t max_seqlen_q = 0;

  at::Tensor last_token_indices(int64_t bs) const override {
    return cu_seqlens_q.slice(0, 1, 1 + bs) - 1;
  }
  void record_stream(at::cuda::CUDAStream compute_stream) override {
    cu_seqlens_q.record_stream(compute_stream);
    cu_seqlens_k.record_stream(compute_stream);
    cache_seqlens.record_stream(compute_stream);
    page_table.record_stream(compute_stream);
  }
};

// Fixed-size device buffers a captured graph's FAMetadata is built from -- the graph bakes in these tensors'
// addresses at capture time, so replay() must write into the SAME buffers rather than allocate new ones
// (python/minisgl/attention/utils.py's BaseCaptureData, as used by fa.py's FACaptureData).
struct FACaptureData {
  at::Tensor cu_seqlens_k, cu_seqlens_q;  // [max_bs+1] int32, device
  at::Tensor cache_seqlens;               // [max_bs] int32, device
  at::Tensor page_table;                  // [max_bs, max_pages] int32, device

  static FACaptureData create(int64_t max_bs, int64_t max_pages, at::Device device);
};

class FlashAttentionBackend final : public AttnBackend {
 public:
  FlashAttentionBackend(KVCachePool& kv, int64_t page_size, double softmax_scale, at::Tensor* page_table_tokens);

  at::Tensor forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t layer_id,
                     ForwardBatch& batch) override;
  void prepare_metadata(ForwardBatch& batch) override;
  void init_capture_graph(int64_t max_seq_len, const std::vector<int64_t>& bs_list) override;
  void prepare_for_capture(ForwardBatch& batch) override;
  void prepare_for_replay(ForwardBatch& batch) override;
  bool supports_cuda_graph() const override { return true; }

 private:
  KVCachePool& kv_;
  int64_t page_size_;
  double scale_;
  at::Tensor* page_table_tokens_;  // the engine's [rows, max_seq_len] token-granular page table (not owned)

  std::optional<FACaptureData> capture_;
  std::vector<int64_t> capture_bs_;
};

}  // namespace minisgl
