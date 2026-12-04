#pragma once
// python/minisgl/engine/engine.py::Engine, reduced to what Phase 5's single-rank normal_loop needs: no TP
// (design.md Phase 8), no CUDA graph (Phase 7), no MoE backend (not in any Phase 5 target model), no
// auto-backend-selection _adjust_config (still unimplemented per design.md §9 Phase 4's "尚未做" list -- callers
// pass an explicit attn_backend name). Owns everything a forward pass touches: the model, KV pool, attention
// backend, page table, and the (greedy-only) sampler.
#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <string>

#include "minisgl/attention/base.h"
#include "minisgl/core/context.h"
#include "minisgl/engine/sample.h"
#include "minisgl/kvcache/pool.h"
#include "minisgl/models/base.h"
#include "minisgl/models/config.h"
#include "minisgl/sched_core/req.h"

namespace minisgl {

struct EngineConfig {
  std::string model_dir;
  std::string attn_backend_name = "fa";
  int64_t max_running_req = 256;
  int64_t page_size = 1;
  int64_t num_pages = 0;        // required: Phase 5 does not replicate _determine_num_pages's free-memory probe
  at::ScalarType dtype = at::kBFloat16;
  at::Device device{at::kCUDA, 0};
};

// Mirrors python Engine's division of labor with the scheduler: Engine owns GPU state and runs ONE forward
// pass + sample; everything about WHICH requests go into that pass (admission, cache, paging) is
// SchedulerCore's job (sched_core/core.h), already ported in Phase 2.
class Engine {
 public:
  explicit Engine(const EngineConfig& cfg);

  const ModelConfig& model_config() const { return model_cfg_; }
  int64_t max_seq_len() const { return max_seq_len_; }
  int64_t num_pages() const { return cfg_.num_pages; }
  at::Tensor& page_table_tokens() { return page_table_tokens_; }  // [max_running_req, max_seq_len] int32, device

  // Runs the model forward pass for `batch`, writes the per-request last-token logits' argmax into req order,
  // and returns the sampled token ids as a HOST (CPU) int32 tensor, same order as batch.reqs. Every request in
  // `batch` must have SamplingParams::is_greedy() (see sample.h) -- Phase 5 has no other sampling path.
  at::Tensor forward_and_sample(ForwardBatch& batch);

 private:
  EngineConfig cfg_;
  ModelConfig model_cfg_;
  int64_t max_seq_len_;
  at::Tensor page_table_tokens_;
  std::unique_ptr<KVCachePool> kv_;
  std::unique_ptr<AttnBackend> attn_;
  std::unique_ptr<LLMModel> model_;
  Sampler sampler_;
};

}  // namespace minisgl
