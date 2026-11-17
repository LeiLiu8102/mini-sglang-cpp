#pragma once
// python/minisgl/layers/embedding.py, TP=1 (VocabParallelEmbedding/ParallelLMHead without the TP-specific gather).
#include <ATen/ATen.h>

#include "minisgl/core/context.h"
#include "minisgl/core/module.h"

namespace minisgl {

class VocabEmbedding : public Module {
 public:
  VocabEmbedding(int64_t num_embeddings, int64_t embedding_dim, at::TensorOptions opts);
  at::Tensor forward(const at::Tensor& ids) const;  // ids: [T] int32/int64 -> [T, embedding_dim]

  at::Tensor weight;  // [num_embeddings, embedding_dim]
};

// LM head. When tie_word_embeddings is set, shares `tied->weight` and owns no parameter of its own (matches the
// original's load_state_dict()/state_dict() override that makes the tied case contribute nothing to the checkpoint).
class LMHead : public Module {
 public:
  LMHead(int64_t num_embeddings, int64_t hidden_size, bool tie_word_embeddings, VocabEmbedding* tied,
         at::TensorOptions opts);
  // x: [T, hidden_size]. During prefill, picks out one row per request (its last prompt position) before the
  // matmul -- mirrors the original's `x[last_token_indices]` so logits are only computed where they are needed.
  at::Tensor forward(const at::Tensor& x, const ForwardBatch& batch) const;

  at::Tensor weight;  // owned only if !tie_word_embeddings
 private:
  VocabEmbedding* tied_ = nullptr;
};

}  // namespace minisgl
