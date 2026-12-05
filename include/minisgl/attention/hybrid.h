#pragma once
// python/minisgl/attention/base.py's HybridBackend: routes prefill to one backend and decode to another
// (e.g. "fa,fi" -- fa for prefill, fi for decode). Graph capture/replay/init always go to the decode backend
// (CUDA graphs only ever capture decode batches, design.md §9 Phase 7).
#include <memory>

#include "minisgl/attention/base.h"

namespace minisgl {

class HybridBackend final : public AttnBackend {
 public:
  HybridBackend(std::unique_ptr<AttnBackend> prefill_backend, std::unique_ptr<AttnBackend> decode_backend);

  at::Tensor forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t layer_id,
                     ForwardBatch& batch) override;
  void prepare_metadata(ForwardBatch& batch) override;
  void init_capture_graph(int64_t max_seq_len, const std::vector<int64_t>& bs_list) override;
  void prepare_for_capture(ForwardBatch& batch) override;
  void prepare_for_replay(ForwardBatch& batch) override;
  bool supports_cuda_graph() const override;

 private:
  std::unique_ptr<AttnBackend> prefill_backend_, decode_backend_;
};

}  // namespace minisgl
