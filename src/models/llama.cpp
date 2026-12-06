// python/minisgl/models/llama.py: LlamaDecoderLayer / LlamaModel / LlamaForCausalLM.
// Llama-3 specifics vs Qwen2: no QKV bias, no q/k norm; long-context checkpoints set rope_scaling="llama3"
// (rotary.cpp already implements it, design.md Phase 9).
#include "minisgl/common/log.h"
#include "minisgl/layers/attention.h"
#include "minisgl/layers/embedding.h"
#include "minisgl/layers/mlp.h"
#include "minisgl/layers/norm.h"
#include "minisgl/layers/rotary.h"
#include "minisgl/models/base.h"

namespace minisgl {

namespace {

class LlamaDecoderLayer : public Module {
 public:
  LlamaDecoderLayer(const ModelConfig& cfg, int64_t layer_id, const RotaryEmbedding& rope, at::TensorOptions opts,
                    TpInfo tp)
      : self_attn(cfg, layer_id, /*has_attn_bias=*/false, /*has_qk_norm=*/false, rope, opts, tp),
        mlp(cfg, opts, tp),
        input_layernorm(cfg.hidden_size, cfg.rms_norm_eps, opts),
        post_attention_layernorm(cfg.hidden_size, cfg.rms_norm_eps, opts) {
    register_child("self_attn", &self_attn);
    register_child("mlp", &mlp);
    register_child("input_layernorm", &input_layernorm);
    register_child("post_attention_layernorm", &post_attention_layernorm);
  }

  std::pair<at::Tensor, at::Tensor> forward(at::Tensor x, at::Tensor residual, const at::Tensor& positions,
                                            Context& ctx) const {
    std::tie(x, residual) = input_layernorm.forward(std::move(x), std::move(residual));
    x = self_attn.forward(x, positions, ctx);
    std::tie(x, residual) = post_attention_layernorm.forward(std::move(x), std::move(residual));
    x = mlp.forward(x, ctx);
    return {x, residual};
  }

  RopeAttnBlock self_attn;
  GatedMLP mlp;
  RMSNormFused input_layernorm, post_attention_layernorm;
};

class LlamaModel : public Module {
 public:
  LlamaModel(const ModelConfig& cfg, at::TensorOptions opts, TpInfo tp)
      : embed_tokens(cfg.vocab_size, cfg.hidden_size, opts, tp),
        rope(cfg.rotary, opts.device()),
        norm(cfg.hidden_size, cfg.rms_norm_eps, opts) {
    layers.reserve(static_cast<size_t>(cfg.num_layers));
    for (int64_t i = 0; i < cfg.num_layers; ++i)
      layers.push_back(std::make_unique<LlamaDecoderLayer>(cfg, i, rope, opts, tp));
    register_child("embed_tokens", &embed_tokens);
    for (size_t i = 0; i < layers.size(); ++i) register_child("layers." + std::to_string(i), layers[i].get());
    register_child("norm", &norm);
  }

  at::Tensor forward(const at::Tensor& input_ids, const at::Tensor& positions, Context& ctx) const {
    at::Tensor x = embed_tokens.forward(input_ids, ctx);
    at::Tensor residual;  // undefined: first layer has no residual yet
    for (auto& layer : layers) std::tie(x, residual) = layer->forward(std::move(x), std::move(residual), positions, ctx);
    return norm.forward(x, residual).first;
  }

  VocabEmbedding embed_tokens;
  RotaryEmbedding rope;
  std::vector<std::unique_ptr<LlamaDecoderLayer>> layers;
  RMSNormFused norm;
};

class LlamaForCausalLM final : public LLMModel {
 public:
  explicit LlamaForCausalLM(const ModelConfig& cfg, at::TensorOptions opts, TpInfo tp)
      : model(cfg, opts, tp),
        lm_head(cfg.vocab_size, cfg.hidden_size, cfg.tie_word_embeddings, &model.embed_tokens, opts, tp) {
    register_child("model", &model);
    register_child("lm_head", &lm_head);
  }

  at::Tensor forward(Context& ctx) override {
    auto& batch = *ctx.batch;
    auto h = model.forward(batch.input_ids, batch.positions, ctx);
    return lm_head.forward(h, batch, ctx);
  }

  LlamaModel model;
  LMHead lm_head;
};

}  // namespace

MINISGL_REGISTER(ModelRegistry, "LlamaForCausalLM",
                 ([](const ModelConfig& cfg, at::TensorOptions opts, TpInfo tp) -> std::unique_ptr<LLMModel> {
                   return std::make_unique<LlamaForCausalLM>(cfg, opts, tp);
                 }));

}  // namespace minisgl
