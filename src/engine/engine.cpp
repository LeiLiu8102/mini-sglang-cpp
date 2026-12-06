#include "minisgl/engine/engine.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <cmath>

#include "minisgl/common/check.h"
#include "minisgl/common/div.h"
#include "minisgl/dist/memory.h"
#include "minisgl/weights/loader.h"

namespace minisgl {

namespace {
int64_t align_up_32(int64_t n) { return (n + 31) / 32 * 32; }

// `at::tensor(vector).to(device, non_blocking=true)` silently degrades to a BLOCKING copy here: non_blocking
// only takes effect when the source is pinned, and at::tensor() never pins. Overlap scheduling's whole point
// is to avoid introducing a new sync point, so this builds the pinned staging tensor explicitly instead.
at::Tensor to_device_i64(const std::vector<int64_t>& v, at::Device device) {
  auto host = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kLong).pinned_memory(true));
  std::copy(v.begin(), v.end(), host.data_ptr<int64_t>());
  return host.to(device, /*non_blocking=*/true);
}

// design.md Phase 8 / python's `self.device = torch.device(f"cuda:{tp_info.rank}")`: in a TP deployment each
// rank owns exactly one GPU, indexed by its own rank -- NOT whatever EngineConfig::device happened to default
// to. TP=1 keeps cfg.device as given (every prior phase's behavior, e.g. tests picking a non-zero GPU).
at::Device resolve_device(const EngineConfig& cfg) {
  return cfg.tp.size > 1 ? at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(cfg.tp.rank)) : cfg.device;
}
}  // namespace

Engine::Engine(const EngineConfig& cfg)
    : cfg_(cfg),
      stream_([&] {
        cfg_.device = resolve_device(cfg);
        c10::cuda::set_device(cfg_.device.index());
        return c10::cuda::getStreamFromPool(false, cfg_.device.index());
      }()) {
  MINISGL_CHECK(cfg_.num_pages > 1, "Engine: num_pages must be > 1, got ", cfg_.num_pages);
  model_cfg_ = ModelConfig::from_file(cfg_.model_dir + "/config.json");
  max_seq_len_ = std::min(model_cfg_.rotary.max_position, cfg_.num_pages * cfg_.page_size);

  // design.md Phase 8: one TCPStore per process group, shared by the NCCL process group (tp_comm) and CpuComm
  // (the scheduler's message-count broadcast, §6.3) -- see dist/init.h's header comment for why this is a
  // single call instead of two separate setups. Blocks until every rank has connected (python's
  // init_process_group rendezvous barrier).
  dist_ = init_distributed(cfg_.tp.rank, cfg_.tp.size, cfg_.dist_host, cfg_.dist_port);

  // python's Engine.__init__ calls _sync_get_memory right after _init_communication, purely to log
  // "free memory before loading model" and as a cross-rank sanity check before doing anything size-dependent
  // -- num_pages is a required, already-fixed EngineConfig field here (design.md Phase 5 never replicated the
  // free-memory-probe path that would have NEEDED this number), so the only thing this call does for us is
  // the acceptance-criteria-relevant part: catch an imbalanced TP deployment (§11 risk table, Phase 8 bullet)
  // before any GPU allocation below could silently diverge between ranks.
  if (cfg_.tp.size > 1) sync_min_max_free_memory(*dist_.cpu_comm);

  const int64_t aligned_max_seq_len = align_up_32(max_seq_len_);
  // +1 row for the dummy request CUDA graph padding reads from (design.md Phase 7; harmless when graphs are
  // disabled -- sched_core/core.cpp reserves the matching +1 row in its own CPU-side page table either way).
  page_table_tokens_ = at::zeros({cfg_.max_running_req + 1, aligned_max_seq_len},
                                 at::TensorOptions().dtype(at::kInt).device(cfg_.device));
  // GPU-resident mirror of sched_core's CPU token_pool (design.md §6.3's overlap scheduling): unused by the
  // non-overlap path, but harmless to always allocate -- same reasoning as the +1 KV page below.
  token_pool_gpu_ = at::zeros({cfg_.max_running_req + 1, aligned_max_seq_len},
                              at::TensorOptions().dtype(at::kInt).device(cfg_.device));

  // +1 page reserved for the CUDA-graph dummy request (design.md Phase 7; harmless overhead when graphs are
  // disabled -- python's Engine.__init__ allocates this unconditionally too, "num_pages=self.num_pages + 1").
  // num_kv_heads is divided by tp.size (allow_replicate=True, design.md Phase 8) -- every rank's local KV pool
  // only ever stores the heads THAT rank's attention actually computes.
  const int64_t local_kv_heads = div_even(model_cfg_.num_kv_heads, cfg_.tp.size, /*allow_replicate=*/true);
  kv_ = std::make_unique<KVCachePool>(local_kv_heads, model_cfg_.num_layers, model_cfg_.head_dim,
                                       cfg_.num_pages + 1, cfg_.page_size, cfg_.dtype, cfg_.device);
  attn_ = create_attention_backend(cfg_.attn_backend_name, *kv_, cfg_.page_size,
                                    std::pow(static_cast<double>(model_cfg_.head_dim), -0.5), &page_table_tokens_);
  // design.md §5.5/§9: python's `if config.model_config.is_moe: self.moe_backend = create_moe_backend(...)`.
  if (model_cfg_.is_moe()) moe_ = create_moe_backend(cfg_.moe_backend_name);

  at::TensorOptions model_opts = at::TensorOptions().dtype(cfg_.dtype).device(cfg_.device);
  model_ = create_model(model_cfg_, model_opts, cfg_.tp);
  load_weights_into(*model_, model_cfg_, cfg_.model_dir, model_opts, cfg_.tp);

  ctx_.page_size = cfg_.page_size;
  ctx_.attn_backend = attn_.get();
  ctx_.kv_cache = kv_.get();
  ctx_.tp = cfg_.tp;
  ctx_.tp_comm = dist_.nccl.get();
  ctx_.moe_backend = moe_.get();

  // design.md §5.5: the reference MoE backend's per-expert loop needs a D2H sync (how many tokens each
  // expert got) that a captured CUDA graph cannot tolerate -- CUDA graphs cannot capture a host-side branch
  // on a just-computed device value. Disabled outright rather than silently falling back per-step.
  if (model_cfg_.is_moe()) MINISGL_CHECK(cfg_.cuda_graph_bs.empty(), "CUDA graph capture is not supported for MoE models (design.md §5.5)");

  if (!cfg_.cuda_graph_bs.empty()) {
    MINISGL_CHECK(attn_->supports_cuda_graph(), "attention backend '", cfg_.attn_backend_name,
                  "' does not support CUDA graph capture (design.md Phase 7 scope)");
    // table_idx == max_running_req: the +1 row reserved above. output_len=1 so it never grows past the
    // single token it starts with; input_ids={0} matches sched_core's own dummy-row convention (token_pool
    // initialized to 0, see managers.h).
    dummy_req_ = std::make_shared<Req>(/*uid=*/-1, static_cast<int32_t>(cfg_.max_running_req), SamplingParams{},
                                       std::vector<TokenId>{0}, /*cached=*/0, /*out_len=*/1, /*handle=*/nullptr,
                                       /*chunked=*/false);
    // Point the dummy row at a page that is never written by a real request. cfg_.num_pages * page_size is
    // one past the end of the real KV pool's token range (python's `page_table[dummy].fill_(num_tokens)`,
    // where num_tokens is likewise exactly the pool's token count) -- any fixed in-range value works equally
    // well since the dummy row's logits are always discarded, but reusing the original's choice keeps this
    // directly comparable to its behavior.
    page_table_tokens_[cfg_.max_running_req].fill_(static_cast<int32_t>(cfg_.num_pages * cfg_.page_size));

    graph_runner_ = std::make_unique<GraphRunner>(stream_, cfg_.device, *model_, ctx_, cfg_.cuda_graph_bs,
                                                  aligned_max_seq_len, model_cfg_.vocab_size, dummy_req_);
  }
}

Engine::~Engine() { shutdown(); }

void Engine::shutdown() {
  if (graph_runner_) graph_runner_->destroy();
}

void Engine::pad_batch(ForwardBatch& batch) {
  if (graph_runner_) graph_runner_->pad_batch(batch);
  else batch.padded_reqs = batch.reqs;
}

namespace {
at::Tensor run_forward(ForwardBatch& batch, AttnBackend& attn, GraphRunner* graph_runner, LLMModel& model,
                       Context& ctx, Sampler& sampler) {
  // prepare_metadata always runs, graph replay or not -- python's _prepare_batch calls it unconditionally,
  // and prepare_for_replay depends on reading what it built (see graph.h's replay() comment).
  attn.prepare_metadata(batch);
  ctx.batch = &batch;

  at::Tensor logits = (graph_runner && graph_runner->can_use_cuda_graph(batch)) ? graph_runner->replay(batch)
                                                                                : model.forward(ctx);
  return sampler.sample(logits);
}
}  // namespace

at::Tensor Engine::forward_and_sample(ForwardBatch& batch) {
  // normal_loop (non-overlap) runs everything on whatever stream is ambient at the call site -- Scheduler::
  // step() never touches CUDA streams, so that is always the default stream, exactly like every tensor
  // step() built batch.positions/out_loc/input_ids on. No stream guard here: forcing this onto stream_ (the
  // engine's OWN dedicated stream, != default) while step()'s tensors stay on the default stream would
  // itself CREATE a cross-stream hazard that does not exist today. Only forward_async (overlap scheduling's
  // entry point, called from a context that explicitly manages streams, see Scheduler::overlap_step) pins
  // itself to stream_.
  at::Tensor next_tokens = run_forward(batch, *attn_, graph_runner_.get(), *model_, ctx_, sampler_);
  return next_tokens.to(at::kCPU);
}

Engine::AsyncForwardResult Engine::forward_async(ForwardBatch& batch) {
  // Self-contained: always runs on stream_ regardless of what's ambient at the call site. Safe even if the
  // caller already switched to stream_ itself (nested CUDAStreamGuard to the same stream is a no-op).
  at::cuda::CUDAStreamGuard guard(stream_);

  // Overlap scheduling's decode path (context.h's gather_rows/gather_cols): read this step's input token
  // straight from the GPU-resident token pool, on THIS stream -- ordered, on the same stream, after the
  // previous forward_async call's scatter write below (program order on one stream is already a dependency,
  // no event needed). This is the entire reason token_pool_gpu_ exists: it is what lets batch.input_ids be
  // ready without ever waiting on last round's next_tokens_cpu (the sync point overlap scheduling removes).
  if (batch.gather_rows.defined()) batch.input_ids = token_pool_gpu_.index({batch.gather_rows, batch.gather_cols});

  at::Tensor next_tokens_gpu = run_forward(batch, *attn_, graph_runner_.get(), *model_, ctx_, sampler_);

  // Scatter the just-sampled tokens into the GPU-resident token pool at each request's NEXT write position
  // (device_len, read BEFORE the caller advances it via SchedulerCore::complete_batch -- same ordering as
  // forward_and_sample's caller uses for the CPU-side token_pool today) so the next decode step's gather can
  // read them with zero CPU round-trip. batch.reqs (not padded_reqs) excludes dummy/padding rows by
  // construction: nothing ever gathers from their slot anyway.
  std::vector<int64_t> row_idx_v, col_idx_v;
  row_idx_v.reserve(batch.reqs.size());
  col_idx_v.reserve(batch.reqs.size());
  for (const auto& r : batch.reqs) {
    row_idx_v.push_back(r->table_idx);
    col_idx_v.push_back(r->device_len);
  }
  token_pool_gpu_.index_put_({to_device_i64(row_idx_v, cfg_.device), to_device_i64(col_idx_v, cfg_.device)},
                             next_tokens_gpu);

  AsyncForwardResult result;
  result.next_tokens_gpu = next_tokens_gpu;
  result.next_tokens_cpu = at::empty_like(next_tokens_gpu, at::TensorOptions().device(at::kCPU).pinned_memory(true));
  result.next_tokens_cpu.copy_(next_tokens_gpu, /*non_blocking=*/true);
  result.copy_done.record(stream_);
  return result;
}

}  // namespace minisgl
