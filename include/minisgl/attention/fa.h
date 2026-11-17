#pragma once
// python/minisgl/attention/fa.py (FlashAttentionBackend / FAMetadata), CUDA-graph hooks deferred to Phase 7.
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
};

class FlashAttentionBackend final : public AttnBackend {
 public:
  FlashAttentionBackend(KVCachePool& kv, int64_t page_size, double softmax_scale, at::Tensor* page_table_tokens);

  at::Tensor forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t layer_id,
                     ForwardBatch& batch) override;
  void prepare_metadata(ForwardBatch& batch) override;

 private:
  KVCachePool& kv_;
  int64_t page_size_;
  double scale_;
  at::Tensor* page_table_tokens_;  // the engine's [rows, max_seq_len] token-granular page table (not owned)
};

}  // namespace minisgl
