#include "minisgl/engine/engine.h"

#include <algorithm>
#include <cmath>

#include "minisgl/common/check.h"
#include "minisgl/weights/loader.h"

namespace minisgl {

namespace {
int64_t align_up_32(int64_t n) { return (n + 31) / 32 * 32; }
}  // namespace

Engine::Engine(const EngineConfig& cfg) : cfg_(cfg) {
  MINISGL_CHECK(cfg_.num_pages > 1, "Engine: num_pages must be > 1, got ", cfg_.num_pages);
  model_cfg_ = ModelConfig::from_file(cfg_.model_dir + "/config.json");
  max_seq_len_ = std::min(model_cfg_.rotary.max_position, cfg_.num_pages * cfg_.page_size);

  const int64_t aligned_max_seq_len = align_up_32(max_seq_len_);
  page_table_tokens_ =
      at::zeros({cfg_.max_running_req, aligned_max_seq_len}, at::TensorOptions().dtype(at::kInt).device(cfg_.device));

  kv_ = std::make_unique<KVCachePool>(model_cfg_.num_kv_heads, model_cfg_.num_layers, model_cfg_.head_dim,
                                       cfg_.num_pages, cfg_.page_size, cfg_.dtype, cfg_.device);
  attn_ = create_attention_backend(cfg_.attn_backend_name, *kv_, cfg_.page_size,
                                    std::pow(static_cast<double>(model_cfg_.head_dim), -0.5), &page_table_tokens_);

  at::TensorOptions model_opts = at::TensorOptions().dtype(cfg_.dtype).device(cfg_.device);
  model_ = create_model(model_cfg_, model_opts);
  load_weights_into(*model_, model_cfg_, cfg_.model_dir, model_opts);
}

at::Tensor Engine::forward_and_sample(ForwardBatch& batch) {
  attn_->prepare_metadata(batch);

  Context ctx;
  ctx.page_size = cfg_.page_size;
  ctx.attn_backend = attn_.get();
  ctx.kv_cache = kv_.get();
  ctx.batch = &batch;

  at::Tensor logits = model_->forward(ctx);
  at::Tensor next_tokens = sampler_.sample(logits);
  return next_tokens.to(at::kCPU);
}

}  // namespace minisgl
