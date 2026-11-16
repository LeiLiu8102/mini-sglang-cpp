#pragma once
// python/minisgl/models/config.py -- parsed straight from the HF config.json (no transformers dependency).
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace minisgl {

// rope_scaling is kept as a small tagged struct instead of a free-form dict: unknown rope types must fail at load time.
struct RopeScaling {
  std::string rope_type = "default";  // default | llama3 | yarn
  double factor = 1.0;
  double low_freq_factor = 1.0;
  double high_freq_factor = 1.0;
  int64_t original_max_position_embeddings = 0;
  double beta_fast = 32.0;
  double beta_slow = 1.0;
};

struct RotaryConfig {
  int64_t head_dim = 0;
  int64_t rotary_dim = 0;
  int64_t max_position = 0;
  double base = 10000.0;
  std::optional<RopeScaling> scaling;
};

struct ModelConfig {
  int64_t num_layers = 0;
  int64_t num_qo_heads = 0;
  int64_t num_kv_heads = 0;
  int64_t head_dim = 0;
  int64_t hidden_size = 0;
  int64_t vocab_size = 0;
  int64_t intermediate_size = 0;
  double rms_norm_eps = 1e-6;
  RotaryConfig rotary;
  std::string hidden_act;
  bool tie_word_embeddings = false;
  int64_t num_experts = 0;
  int64_t num_experts_per_tok = 0;
  int64_t moe_intermediate_size = 0;
  bool norm_topk_prob = false;
  std::string model_type;
  std::vector<std::string> architectures;

  bool is_moe() const { return model_type.find("moe") != std::string::npos; }

  // Throws minisgl::Error on missing required fields / unsupported rope scaling.
  static ModelConfig from_json_text(const std::string& text);
  static ModelConfig from_file(const std::string& config_json_path);
};

}  // namespace minisgl
