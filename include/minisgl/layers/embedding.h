#pragma once
// python/minisgl/layers/embedding.py (VocabParallelEmbedding/ParallelLMHead, design.md Phase 8). Vocab is split
// by CEIL-division across TP ranks (python's div_ceil, NOT div_even -- the last rank may get a smaller shard
// when num_embeddings isn't a multiple of tp.size), unlike every other TP-sharded dim in this codebase.
#include <ATen/ATen.h>

#include "minisgl/core/context.h"
#include "minisgl/core/module.h"
#include "minisgl/dist/tp_info.h"

namespace minisgl {

class VocabEmbedding : public Module {
 public:
  VocabEmbedding(int64_t num_embeddings, int64_t embedding_dim, at::TensorOptions opts, TpInfo tp);
  // ids: [T] int32/int64, GLOBAL token ids -> [T, embedding_dim]. When tp.size > 1: looks up only the local
  // vocab shard (ids outside [vocab_start, vocab_start+local_vocab) read as zero, python's `indexing(...,
  // vocab_range=...)`), then all_reduces so every rank ends up with the full, correct embedding -- every
  // OTHER rank contributes zero for any id that isn't in ITS shard, so summing reconstructs it exactly.
  at::Tensor forward(const at::Tensor& ids, Context& ctx) const;

  at::Tensor weight;  // [local_vocab, embedding_dim] (== [num_embeddings, embedding_dim] when tp.size == 1)
  int64_t vocab_start() const { return vocab_start_; }
  int64_t local_vocab() const { return weight.size(0); }

 private:
  int64_t num_embeddings_, vocab_start_, tp_size_;
};

// LM head. When tie_word_embeddings is set, shares `tied->weight` and owns no parameter of its own (matches the
// original's load_state_dict()/state_dict() override that makes the tied case contribute nothing to the checkpoint).
class LMHead : public Module {
 public:
  LMHead(int64_t num_embeddings, int64_t hidden_size, bool tie_word_embeddings, VocabEmbedding* tied,
         at::TensorOptions opts, TpInfo tp);
  // x: [T, hidden_size]. During prefill, picks out one row per request (its last prompt position) before the
  // matmul -- mirrors the original's `x[last_token_indices]` so logits are only computed where they are needed.
  // Returns FULL [bs, num_embeddings] logits regardless of tp.size (python's ParallelLMHead.forward: local
  // matmul -> all_gather -> permute/reshape -> drop ceil-division padding -- see embedding.cpp).
  at::Tensor forward(const at::Tensor& x, const ForwardBatch& batch, Context& ctx) const;

  at::Tensor weight;  // owned only if !tie_word_embeddings; [local_vocab, hidden_size]
 private:
  VocabEmbedding* tied_ = nullptr;
  int64_t num_embeddings_, local_vocab_, tp_size_;
};

}  // namespace minisgl
