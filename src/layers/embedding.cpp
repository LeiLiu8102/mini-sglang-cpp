#include "minisgl/layers/embedding.h"

#include "minisgl/common/check.h"

namespace minisgl {

VocabEmbedding::VocabEmbedding(int64_t num_embeddings, int64_t embedding_dim, at::TensorOptions opts) {
  weight = at::empty({num_embeddings, embedding_dim}, opts);
  register_param("weight", &weight);
}
at::Tensor VocabEmbedding::forward(const at::Tensor& ids) const { return at::embedding(weight, ids.to(at::kLong)); }

LMHead::LMHead(int64_t num_embeddings, int64_t hidden_size, bool tie_word_embeddings, VocabEmbedding* tied,
              at::TensorOptions opts)
    : tied_(tied) {
  if (tie_word_embeddings) {
    MINISGL_CHECK(tied != nullptr, "tie_word_embeddings requires a tied embedding");
  } else {
    weight = at::empty({num_embeddings, hidden_size}, opts);
    register_param("weight", &weight);
  }
}

at::Tensor LMHead::forward(const at::Tensor& x, const ForwardBatch& batch) const {
  at::Tensor h = x;
  if (batch.is_prefill()) {
    auto idx = batch.attn_metadata->last_token_indices(static_cast<int64_t>(batch.size()));
    h = h.index_select(0, idx);
  }
  const at::Tensor& w = tied_ ? tied_->weight : weight;
  return at::linear(h, w);
}

}  // namespace minisgl
