#pragma once
// python/minisgl/engine/engine.py::Engine, reduced to what the single-rank scheduler needs: no TP (design.md
// Phase 8), no MoE backend (not in any target model so far), no auto-backend-selection _adjust_config (still
// unimplemented per design.md §9 Phase 4's "尚未做" list -- callers pass an explicit attn_backend name). Owns
// everything a forward pass touches: the model, KV pool, attention backend, page table, (greedy-only) sampler,
// and (Phase 7) the CUDA graph runner + the dedicated stream every forward pass runs on.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "minisgl/attention/base.h"
#include "minisgl/core/context.h"
#include "minisgl/engine/graph.h"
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
  // Decode-batch sizes to capture a CUDA graph for (design.md Phase 7). Empty (the default) disables graphs
  // entirely -- no auto bs selection, see graph.h's header comment.
  std::vector<int64_t> cuda_graph_bs;
};

// Mirrors python Engine's division of labor with the scheduler: Engine owns GPU state and runs ONE forward
// pass + sample; everything about WHICH requests go into that pass (admission, cache, paging) is
// SchedulerCore's job (sched_core/core.h), already ported in Phase 2.
class Engine {
 public:
  explicit Engine(const EngineConfig& cfg);
  ~Engine();

  const ModelConfig& model_config() const { return model_cfg_; }
  int64_t max_seq_len() const { return max_seq_len_; }
  int64_t num_pages() const { return cfg_.num_pages; }
  at::Tensor& page_table_tokens() { return page_table_tokens_; }  // [max_running_req+1, max_seq_len] int32, device
  at::cuda::CUDAStream stream() const { return stream_; }
  bool cuda_graph_enabled() const { return !cfg_.cuda_graph_bs.empty(); }
  // The one-past-the-end token slot reserved for the CUDA-graph dummy request's KV writes (python's
  // `page_table[dummy].fill_(num_tokens)`, where num_tokens is exactly this value). Only meaningful when
  // cuda_graph_enabled(); callers building out_loc for a padded batch must use this for dummy rows instead
  // of reading the (always-zero, never-written) CPU-side PageTable row sched_core reserves for them --
  // see scheduler.cpp's step().
  int64_t dummy_out_loc() const { return cfg_.num_pages * cfg_.page_size; }
  // Sentinel uid GraphRunner's padding rows carry (matches dummy_req_'s uid); real uids are always >= 0.
  static constexpr int64_t kDummyReqUid = -1;

  // Sets batch.padded_reqs (python's Scheduler._prepare_batch: `self.engine.graph_runner.pad_batch(batch)`,
  // called BEFORE positions/input_ids/out_loc are built -- callers must build those from padded_reqs, not
  // reqs, so the padding rows get real (if discarded) position/input/out_loc entries too). A no-op
  // (padded_reqs = reqs) when CUDA graphs are disabled or the batch isn't graph-eligible.
  void pad_batch(ForwardBatch& batch);

  // Runs the model forward pass for `batch` (replaying a captured graph if eligible -- caller must have
  // already called pad_batch(batch) and built positions/input_ids/out_loc from padded_reqs), writes the
  // per-request last-token logits' argmax into req order, and returns the sampled token ids as a HOST (CPU)
  // int32 tensor, same order as batch.reqs (NOT padded_reqs). Every request in `batch` must have
  // SamplingParams::is_greedy() (see sample.h) -- there is no other sampling path yet.
  at::Tensor forward_and_sample(ForwardBatch& batch);

  // Destroys the CUDA graphs. Idempotent; safe to call before ~Engine (design.md §4.4: CUDA Graph must be
  // destroyed before any NCCL communicator -- not applicable yet since Phase 8 hasn't landed, but the hook
  // exists now so that ordering constraint has somewhere to go).
  void shutdown();

 private:
  EngineConfig cfg_;
  ModelConfig model_cfg_;
  int64_t max_seq_len_;
  at::cuda::CUDAStream stream_;
  at::Tensor page_table_tokens_;
  std::unique_ptr<KVCachePool> kv_;
  std::unique_ptr<AttnBackend> attn_;
  std::unique_ptr<LLMModel> model_;
  Sampler sampler_;
  Context ctx_;  // reused across every forward pass AND graph capture/replay (graph.h's GraphRunner holds a
                 // pointer into this, so its lifetime must enclose graph_runner_'s -- see member order)
  ReqPtr dummy_req_;
  std::unique_ptr<GraphRunner> graph_runner_;
};

}  // namespace minisgl
