#include "minisgl/engine/engine.h"

#include <algorithm>
#include <cmath>

#include "minisgl/common/check.h"
#include "minisgl/weights/loader.h"

namespace minisgl {

namespace {
int64_t align_up_32(int64_t n) { return (n + 31) / 32 * 32; }
}  // namespace

Engine::Engine(const EngineConfig& cfg) : cfg_(cfg), stream_(c10::cuda::getStreamFromPool(false, cfg.device.index())) {
  MINISGL_CHECK(cfg_.num_pages > 1, "Engine: num_pages must be > 1, got ", cfg_.num_pages);
  model_cfg_ = ModelConfig::from_file(cfg_.model_dir + "/config.json");
  max_seq_len_ = std::min(model_cfg_.rotary.max_position, cfg_.num_pages * cfg_.page_size);

  const int64_t aligned_max_seq_len = align_up_32(max_seq_len_);
  // +1 row for the dummy request CUDA graph padding reads from (design.md Phase 7; harmless when graphs are
  // disabled -- sched_core/core.cpp reserves the matching +1 row in its own CPU-side page table either way).
  page_table_tokens_ = at::zeros({cfg_.max_running_req + 1, aligned_max_seq_len},
                                 at::TensorOptions().dtype(at::kInt).device(cfg_.device));

  // +1 page reserved for the CUDA-graph dummy request (design.md Phase 7; harmless overhead when graphs are
  // disabled -- python's Engine.__init__ allocates this unconditionally too, "num_pages=self.num_pages + 1").
  kv_ = std::make_unique<KVCachePool>(model_cfg_.num_kv_heads, model_cfg_.num_layers, model_cfg_.head_dim,
                                       cfg_.num_pages + 1, cfg_.page_size, cfg_.dtype, cfg_.device);
  attn_ = create_attention_backend(cfg_.attn_backend_name, *kv_, cfg_.page_size,
                                    std::pow(static_cast<double>(model_cfg_.head_dim), -0.5), &page_table_tokens_);

  at::TensorOptions model_opts = at::TensorOptions().dtype(cfg_.dtype).device(cfg_.device);
  model_ = create_model(model_cfg_, model_opts);
  load_weights_into(*model_, model_cfg_, cfg_.model_dir, model_opts);

  ctx_.page_size = cfg_.page_size;
  ctx_.attn_backend = attn_.get();
  ctx_.kv_cache = kv_.get();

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

at::Tensor Engine::forward_and_sample(ForwardBatch& batch) {
  // prepare_metadata always runs, graph replay or not -- python's _prepare_batch calls it unconditionally,
  // and prepare_for_replay below depends on reading what it built (see graph.h's replay() comment).
  attn_->prepare_metadata(batch);
  ctx_.batch = &batch;

  at::Tensor logits;
  if (graph_runner_ && graph_runner_->can_use_cuda_graph(batch)) {
    logits = graph_runner_->replay(batch);
  } else {
    logits = model_->forward(ctx_);
  }
  at::Tensor next_tokens = sampler_.sample(logits);
  return next_tokens.to(at::kCPU);
}

}  // namespace minisgl
