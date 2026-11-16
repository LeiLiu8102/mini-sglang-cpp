#include "minisgl/models/config.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>

#include "minisgl/common/error.h"

namespace minisgl {

using json = nlohmann::json;

namespace {
template <class T>
T require(const json& j, const char* key) {
  if (!j.contains(key) || j[key].is_null()) throw Error(std::string("config.json: missing required field '") + key + "'");
  return j[key].get<T>();
}
template <class T>
T get_or(const json& j, const char* key, T d) {
  return (j.contains(key) && !j[key].is_null()) ? j[key].get<T>() : d;
}

RopeScaling parse_rope_scaling(const json& j) {
  RopeScaling r;
  // HF has used both "rope_type" and the older "type" key.
  r.rope_type = j.contains("rope_type") ? j["rope_type"].get<std::string>() : get_or<std::string>(j, "type", "default");
  r.factor = get_or<double>(j, "factor", 1.0);
  r.low_freq_factor = get_or<double>(j, "low_freq_factor", 1.0);
  r.high_freq_factor = get_or<double>(j, "high_freq_factor", 1.0);
  r.original_max_position_embeddings = get_or<int64_t>(j, "original_max_position_embeddings", 0);
  r.beta_fast = get_or<double>(j, "beta_fast", 32.0);
  r.beta_slow = get_or<double>(j, "beta_slow", 1.0);
  if (r.rope_type != "default" && r.rope_type != "llama3" && r.rope_type != "yarn")
    throw Error("config.json: unsupported rope_scaling type '" + r.rope_type + "'");
  return r;
}
}  // namespace

ModelConfig ModelConfig::from_json_text(const std::string& text) {
  json top;
  try {
    top = json::parse(text);
  } catch (const json::exception& e) {
    throw Error(std::string("config.json: ") + e.what());
  }
  // Multimodal wrappers nest the language model under text_config; some top-level fields must be inherited.
  json j = top;
  if (top.contains("text_config") && top["text_config"].is_object()) {
    j = top["text_config"];
    for (const char* k : {"architectures", "rope_theta", "rope_scaling"})
      if ((!j.contains(k) || j[k].is_null()) && top.contains(k) && !top[k].is_null()) j[k] = top[k];
  }

  ModelConfig c;
  c.num_layers = require<int64_t>(j, "num_hidden_layers");
  c.num_qo_heads = require<int64_t>(j, "num_attention_heads");
  c.num_kv_heads = get_or<int64_t>(j, "num_key_value_heads", c.num_qo_heads);
  c.hidden_size = require<int64_t>(j, "hidden_size");
  // head_dim may be absent or null; Llama-3.1 omits it, Qwen3 sets it explicitly.
  c.head_dim = (j.contains("head_dim") && !j["head_dim"].is_null()) ? j["head_dim"].get<int64_t>() : c.hidden_size / c.num_qo_heads;
  c.vocab_size = require<int64_t>(j, "vocab_size");
  c.intermediate_size = get_or<int64_t>(j, "intermediate_size", 0);
  c.hidden_act = require<std::string>(j, "hidden_act");
  c.rms_norm_eps = require<double>(j, "rms_norm_eps");
  c.tie_word_embeddings = get_or<bool>(j, "tie_word_embeddings", false);
  c.model_type = get_or<std::string>(j, "model_type", "llama");
  c.num_experts = get_or<int64_t>(j, "num_local_experts", get_or<int64_t>(j, "num_experts", 0));
  c.num_experts_per_tok = get_or<int64_t>(j, "num_experts_per_tok", 0);
  c.moe_intermediate_size = get_or<int64_t>(j, "moe_intermediate_size", 0);
  c.norm_topk_prob = get_or<bool>(j, "norm_topk_prob", false);
  c.architectures = get_or<std::vector<std::string>>(j, "architectures", {"LlamaForCausalLM"});

  c.rotary.head_dim = c.head_dim;
  c.rotary.rotary_dim = c.head_dim;  // full rotary only (the original asserts rotary_dim == head_size)
  c.rotary.max_position = require<int64_t>(j, "max_position_embeddings");
  std::optional<RopeScaling> scaling;
  if (j.contains("rope_scaling") && j["rope_scaling"].is_object()) scaling = parse_rope_scaling(j["rope_scaling"]);
  // Llama/Qwen: rope_theta is a direct attribute; newer Mistral configs keep it inside rope_scaling.
  if (j.contains("rope_theta") && !j["rope_theta"].is_null()) c.rotary.base = j["rope_theta"].get<double>();
  else if (j.contains("rope_scaling") && j["rope_scaling"].is_object() && j["rope_scaling"].contains("rope_theta"))
    c.rotary.base = j["rope_scaling"]["rope_theta"].get<double>();
  else throw Error("config.json: neither rope_theta nor rope_scaling.rope_theta is present");
  // A rope_scaling of type "default" is the same as none.
  if (scaling && scaling->rope_type != "default") c.rotary.scaling = scaling;
  return c;
}

ModelConfig ModelConfig::from_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw Error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return from_json_text(ss.str());
}

}  // namespace minisgl
