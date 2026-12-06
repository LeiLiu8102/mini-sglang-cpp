#pragma once
// python/minisgl/engine/engine.py::Engine, reduced to what the single-rank scheduler needs: no TP (design.md
// Phase 8), no MoE backend (not in any target model so far), no auto-backend-selection _adjust_config (still
// unimplemented per design.md §9 Phase 4's "尚未做" list -- callers pass an explicit attn_backend name). Owns
// everything a forward pass touches: the model, KV pool, attention backend, page table, (greedy-only) sampler,
// and (Phase 7) the CUDA graph runner + the dedicated stream every forward pass runs on.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "minisgl/attention/base.h"
#include "minisgl/core/context.h"
#include "minisgl/dist/cpu_comm.h"
#include "minisgl/dist/init.h"
#include "minisgl/dist/tp_info.h"
#include "minisgl/engine/graph.h"
#include "minisgl/engine/sample.h"
#include "minisgl/kvcache/pool.h"
#include "minisgl/models/base.h"
#include "minisgl/models/config.h"
#include "minisgl/moe/base.h"
#include "minisgl/sched_core/req.h"

namespace minisgl {

struct EngineConfig {
  std::string model_dir;
  std::string attn_backend_name = "fa";
  // Only constructed/used when model_config().is_moe() (design.md §5.5/§9: "auto" always resolves to "fused",
  // the only backend registered so far -- python's own auto-select has the same single option today).
  std::string moe_backend_name = "fused";
  int64_t max_running_req = 256;
  int64_t page_size = 1;
  int64_t num_pages = 0;        // required: Phase 5 does not replicate _determine_num_pages's free-memory probe
  at::ScalarType dtype = at::kBFloat16;
  // Ignored when tp.size > 1 or tp.rank != 0: Engine always binds to cuda:<tp.rank> then (design.md Phase 8,
  // python's `torch.device(f"cuda:{rank}")`), matching the single-process-per-rank deployment model.
  at::Device device{at::kCUDA, 0};
  // Decode-batch sizes to capture a CUDA graph for (design.md Phase 7). Empty (the default) disables graphs
  // entirely -- no auto bs selection, see graph.h's header comment.
  std::vector<int64_t> cuda_graph_bs;

  // --- Tensor parallelism (design.md Phase 8) ---
  TpInfo tp;                            // size == 1 (the default) is the single-GPU path from every prior phase
  std::string dist_host = "127.0.0.1";  // TCPStore rendezvous address -- every rank in the group must agree
  uint16_t dist_port = 29500;           // on BOTH of these (design.md §6.4: python's distributed_addr property)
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
  // The device THIS Engine actually ended up on -- design.md Phase 8: in a TP deployment this is cuda:<rank>,
  // not necessarily EngineConfig::device as originally passed in (see engine.cpp's resolve_device). Callers
  // that build tensors to hand to this Engine (Scheduler) must read this, not their own EngineConfig copy.
  at::Device device() const { return cfg_.device; }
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
  // SamplingParams::is_greedy() (see sample.h) -- there is no other sampling path yet. Synchronous: blocks
  // until the CPU copy is ready. Used by the non-overlap (normal_loop) path only.
  at::Tensor forward_and_sample(ForwardBatch& batch);

  // --- Overlap scheduling only (design.md §6.3's overlap_loop / §4.4's dual-stream plan) ---
  //
  // forward_async launches the SAME work forward_and_sample does, on `compute_stream_`, and returns as soon
  // as the kernels are enqueued -- it does NOT block waiting for them to finish. `next_tokens_gpu` is the
  // sampler's device output; `next_tokens_cpu` is a pinned-memory buffer an async (non_blocking) D2H copy is
  // queued into right after sampling; `copy_done` is a CUDAEvent recorded (on compute_stream_) once that
  // copy is enqueued. The caller must NOT read next_tokens_cpu's contents until copy_done.synchronize()
  // (python's ForwardOutput + `copy_done.synchronize()` in _process_last_data) -- doing so earlier is a race
  // with whatever value the H2D copy hasn't finished writing yet.
  //
  // Unlike forward_and_sample, this does NOT write the sampled token back into `batch`'s own Req objects (no
  // CPU-side req->append_host call happens here -- the caller does that after copy_done synchronizes, same
  // as forward_and_sample's caller does today). It DOES scatter next_tokens_gpu into the GPU-resident
  // token_pool_gpu() at `batch`'s table rows, so the NEXT iteration's gather (building the next decode
  // step's input_ids) can read the just-sampled continuation token without any CPU round-trip -- this is the
  // entire reason overlap scheduling exists: eliminate the sync point normal_loop's HOST next_tokens_cpu
  // forces every single step.
  struct AsyncForwardResult {
    at::Tensor next_tokens_gpu;  // [bs] int32, device (compute_stream_)
    at::Tensor next_tokens_cpu;  // [bs] int32, pinned CPU -- NOT valid to read until copy_done is observed
    at::cuda::CUDAEvent copy_done;
  };
  AsyncForwardResult forward_async(ForwardBatch& batch);

  // GPU-resident mirror of the scheduler's CPU-side token_pool (sched_core's TableManager::token_pool()):
  // [max_running_req+1, max_seq_len] int32, device. Overlap scheduling's whole point is to read the next
  // decode step's input_ids from THIS (never from the CPU) so consecutive steps need no host round-trip;
  // forward_async scatters into it, callers gather from it when building the next ForwardBatch.
  at::Tensor& token_pool_gpu() { return token_pool_gpu_; }

  // The stream every forward pass (sync or async) actually runs its kernels on. Exposed so the scheduler can
  // build its OWN "meta" stream and `wait_stream`/`record_event` against this one (design.md §4.4/§6.3).
  at::cuda::CUDAStream compute_stream() const { return stream_; }

  // design.md Phase 8: the scheduler's message-broadcast/barrier logic (§6.3) needs the SAME CpuComm the
  // Engine already stood up (one TCPStore per process group, not two) -- exposed so Scheduler doesn't have to
  // duplicate init_distributed() or own a second connection to the same store.
  CpuComm& cpu_comm() { return *dist_.cpu_comm; }
  const TpInfo& tp() const { return cfg_.tp; }

  // Destroys the CUDA graphs. Idempotent; safe to call before ~Engine (design.md §4.4: CUDA Graph must be
  // destroyed before any NCCL communicator -- member declaration order below enforces this: dist_ is
  // declared before graph_runner_, so it is destroyed AFTER it).
  void shutdown();

 private:
  EngineConfig cfg_;
  ModelConfig model_cfg_;
  int64_t max_seq_len_;
  at::cuda::CUDAStream stream_;
  at::Tensor page_table_tokens_;
  at::Tensor token_pool_gpu_;  // [max_running_req+1, max_seq_len] int32, device; overlap scheduling only
  // Declared before kv_/attn_/model_/graph_runner_ so it OUTLIVES every one of them (reverse-declaration-order
  // destruction): design.md §4.4's "CUDA Graph destroyed before NCCL communicator" rule, generalized to every
  // GPU resource that might still be using the process group at teardown time.
  DistributedHandles dist_;
  std::unique_ptr<KVCachePool> kv_;
  std::unique_ptr<AttnBackend> attn_;
  std::unique_ptr<MoeBackend> moe_;  // null unless model_cfg_.is_moe()
  std::unique_ptr<LLMModel> model_;
  Sampler sampler_;
  Context ctx_;  // reused across every forward pass AND graph capture/replay (graph.h's GraphRunner holds a
                 // pointer into this, so its lifetime must enclose graph_runner_'s -- see member order)
  ReqPtr dummy_req_;
  std::unique_ptr<GraphRunner> graph_runner_;
};

}  // namespace minisgl
