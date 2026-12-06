#include "minisgl/layers/embedding.h"

#include "minisgl/common/check.h"
#include "minisgl/common/div.h"

namespace minisgl {

VocabEmbedding::VocabEmbedding(int64_t num_embeddings, int64_t embedding_dim, at::TensorOptions opts, TpInfo tp)
    : num_embeddings_(num_embeddings), tp_size_(tp.size) {
  const int64_t local_vocab = div_ceil(num_embeddings, tp.size);
  vocab_start_ = std::min(local_vocab * tp.rank, num_embeddings);
  const int64_t vocab_end = std::min(vocab_start_ + local_vocab, num_embeddings);
  weight = at::empty({vocab_end - vocab_start_, embedding_dim}, opts);
  register_param("weight", &weight);
}

at::Tensor VocabEmbedding::forward(const at::Tensor& ids, Context& ctx) const {
  at::Tensor ids64 = ids.to(at::kLong);
  if (tp_size_ == 1) return at::embedding(weight, ids64);

  const int64_t local_vocab = weight.size(0);
  at::Tensor local_ids = ids64 - vocab_start_;
  at::Tensor in_range = (local_ids >= 0) & (local_ids < local_vocab);
  at::Tensor safe_ids = local_ids.clamp(0, local_vocab - 1);
  at::Tensor y = at::embedding(weight, safe_ids);
  y = y * in_range.unsqueeze(-1).to(y.scalar_type());  // zero out rows this rank doesn't own (python's vocab_range mask)
  return ctx.tp_comm->all_reduce(y);
}

LMHead::LMHead(int64_t num_embeddings, int64_t hidden_size, bool tie_word_embeddings, VocabEmbedding* tied,
              at::TensorOptions opts, TpInfo tp)
    : num_embeddings_(num_embeddings), tp_size_(tp.size) {
  if (tie_word_embeddings) {
    MINISGL_CHECK(tied != nullptr, "tie_word_embeddings requires a tied embedding");
    tied_ = tied;
    local_vocab_ = tied->local_vocab();
  } else {
    VocabEmbedding sizing(num_embeddings, hidden_size, opts, tp);  // reuse its ceil-division math
    weight = std::move(sizing.weight);
    register_param("weight", &weight);
    local_vocab_ = weight.size(0);
  }
}

at::Tensor LMHead::forward(const at::Tensor& x, const ForwardBatch& batch, Context& ctx) const {
  at::Tensor h = x;
  if (batch.is_prefill()) {
    auto idx = batch.attn_metadata->last_token_indices(static_cast<int64_t>(batch.size()));
    h = h.index_select(0, idx);
  }
  const at::Tensor& w = tied_ ? tied_->weight : weight;
  at::Tensor logits = at::linear(h, w);
  if (tp_size_ == 1) return logits;

  const int64_t bs = logits.size(0);
  at::Tensor gathered = ctx.tp_comm->all_gather(logits);  // [tp_size * bs, local_vocab]
  at::Tensor out = gathered.view({tp_size_, bs, local_vocab_})
                       .permute({1, 0, 2})
                       .contiguous()
                       .view({bs, tp_size_ * local_vocab_});
  return out.slice(1, 0, num_embeddings_);  // drop the ceil-division padding, python's `[:, :num_embeddings]`
}

}  // namespace minisgl
