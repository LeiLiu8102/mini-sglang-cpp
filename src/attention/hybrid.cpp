#include "minisgl/attention/hybrid.h"

#include "minisgl/core/context.h"

namespace minisgl {

HybridBackend::HybridBackend(std::unique_ptr<AttnBackend> prefill_backend, std::unique_ptr<AttnBackend> decode_backend)
    : prefill_backend_(std::move(prefill_backend)), decode_backend_(std::move(decode_backend)) {}

at::Tensor HybridBackend::forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t layer_id,
                                  ForwardBatch& batch) {
  auto& backend = batch.is_prefill() ? prefill_backend_ : decode_backend_;
  return backend->forward(q, k, v, layer_id, batch);
}

void HybridBackend::prepare_metadata(ForwardBatch& batch) {
  auto& backend = batch.is_prefill() ? prefill_backend_ : decode_backend_;
  backend->prepare_metadata(batch);
}

void HybridBackend::init_capture_graph(int64_t max_seq_len, const std::vector<int64_t>& bs_list) {
  decode_backend_->init_capture_graph(max_seq_len, bs_list);
}
void HybridBackend::prepare_for_capture(ForwardBatch& batch) { decode_backend_->prepare_for_capture(batch); }
void HybridBackend::prepare_for_replay(ForwardBatch& batch) { decode_backend_->prepare_for_replay(batch); }
bool HybridBackend::supports_cuda_graph() const { return decode_backend_->supports_cuda_graph(); }

}  // namespace minisgl
