// ModelConfig::from_json_text vs the ORIGINAL ModelConfig.from_hf (via transformers AutoConfig), field by field.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>

#include "minisgl/common/error.h"
#include "minisgl/models/config.h"

using namespace minisgl;
using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {
json read_json(const fs::path& p) {
  std::ifstream f(p);
  EXPECT_TRUE(f.good()) << p;
  return json::parse(f);
}
std::string read_text(const fs::path& p) {
  std::ifstream f(p);
  return std::string(std::istreambuf_iterator<char>(f), {});
}
const fs::path kDir = fs::path(MINISGL_GOLDEN_DIR) / "configs";
}  // namespace

class ConfigGolden : public ::testing::TestWithParam<std::string> {};

TEST_P(ConfigGolden, MatchesTheOriginal) {
  const std::string name = GetParam();
  const ModelConfig c = ModelConfig::from_json_text(read_text(kDir / (name + ".json")));
  const json e = read_json(kDir / (name + ".expected.json"));

  EXPECT_EQ(c.num_layers, e["num_layers"].get<int64_t>());
  EXPECT_EQ(c.num_qo_heads, e["num_qo_heads"].get<int64_t>());
  EXPECT_EQ(c.num_kv_heads, e["num_kv_heads"].get<int64_t>());
  EXPECT_EQ(c.head_dim, e["head_dim"].get<int64_t>());
  EXPECT_EQ(c.hidden_size, e["hidden_size"].get<int64_t>());
  EXPECT_EQ(c.vocab_size, e["vocab_size"].get<int64_t>());
  EXPECT_EQ(c.intermediate_size, e["intermediate_size"].get<int64_t>());
  EXPECT_DOUBLE_EQ(c.rms_norm_eps, e["rms_norm_eps"].get<double>());
  EXPECT_EQ(c.hidden_act, e["hidden_act"].get<std::string>());
  EXPECT_EQ(c.tie_word_embeddings, e["tie_word_embeddings"].get<bool>());
  EXPECT_EQ(c.num_experts, e["num_experts"].get<int64_t>());
  EXPECT_EQ(c.num_experts_per_tok, e["num_experts_per_tok"].get<int64_t>());
  EXPECT_EQ(c.moe_intermediate_size, e["moe_intermediate_size"].get<int64_t>());
  EXPECT_EQ(c.norm_topk_prob, e["norm_topk_prob"].get<bool>());
  EXPECT_EQ(c.model_type, e["model_type"].get<std::string>());
  EXPECT_EQ(c.architectures, e["architectures"].get<std::vector<std::string>>());
  EXPECT_EQ(c.is_moe(), e["is_moe"].get<bool>());

  const json& r = e["rotary_config"];
  EXPECT_EQ(c.rotary.head_dim, r["head_dim"].get<int64_t>());
  EXPECT_EQ(c.rotary.rotary_dim, r["rotary_dim"].get<int64_t>());
  EXPECT_EQ(c.rotary.max_position, r["max_position"].get<int64_t>());
  // `base` changes model output, so it is compared exactly -- including the multimodal case where the top-level
  // rope_theta (1e9) must win over the sub-config's default (1e4).
  EXPECT_EQ(c.rotary.base, r["base"].get<double>());

  // Newer transformers fabricates {"rope_type":"default","rope_theta":..} when the file has no rope_scaling.
  // "default" is semantically "no scaling", so normalise before comparing; every real scaling is compared in full.
  const json& s = r["scaling"];
  const bool py_has_scaling = s.is_object() && s.value("rope_type", "default") != "default";
  ASSERT_EQ(c.rotary.scaling.has_value(), py_has_scaling);
  if (py_has_scaling) {
    EXPECT_EQ(c.rotary.scaling->rope_type, s["rope_type"].get<std::string>());
    EXPECT_DOUBLE_EQ(c.rotary.scaling->factor, s.value("factor", 1.0));
    EXPECT_DOUBLE_EQ(c.rotary.scaling->low_freq_factor, s.value("low_freq_factor", 1.0));
    EXPECT_DOUBLE_EQ(c.rotary.scaling->high_freq_factor, s.value("high_freq_factor", 1.0));
    EXPECT_EQ(c.rotary.scaling->original_max_position_embeddings, s.value("original_max_position_embeddings", int64_t{0}));
    EXPECT_DOUBLE_EQ(c.rotary.scaling->beta_fast, s.value("beta_fast", 32.0));
    EXPECT_DOUBLE_EQ(c.rotary.scaling->beta_slow, s.value("beta_slow", 1.0));
  }
}

INSTANTIATE_TEST_SUITE_P(Models, ConfigGolden,
                         ::testing::Values("qwen2_5_0_5b", "llama31_8b", "qwen3_8b", "qwen3_moe", "mistral_rope_in_scaling",
                                           "multimodal_wrapper"));

TEST(ConfigErrors, MissingRequiredFieldNamesTheField) {
  try {
    ModelConfig::from_json_text(R"({"num_hidden_layers": 2})");
    FAIL();
  } catch (const Error& e) {
    EXPECT_NE(std::string(e.what()).find("num_attention_heads"), std::string::npos) << e.what();
  }
}
TEST(ConfigErrors, UnsupportedRopeTypeFailsAtLoad) {
  auto text = read_text(kDir / "llama31_8b.json");
  auto j = json::parse(text);
  j["rope_scaling"]["rope_type"] = "longrope";
  EXPECT_THROW(ModelConfig::from_json_text(j.dump()), Error);
}
TEST(ConfigErrors, NoRopeThetaAnywhere) {
  auto j = read_json(kDir / "qwen2_5_0_5b.json");
  j.erase("rope_theta");
  EXPECT_THROW(ModelConfig::from_json_text(j.dump()), Error);
}
TEST(ConfigErrors, GarbageIsAnErrorNotACrash) {
  EXPECT_THROW(ModelConfig::from_json_text("not json"), Error);
  EXPECT_THROW(ModelConfig::from_json_text(""), Error);
  EXPECT_THROW(ModelConfig::from_json_text("[1,2]"), Error);
}
TEST(ConfigDefaults, HeadDimDerivedWhenAbsentOrNull) {
  auto j = read_json(kDir / "qwen2_5_0_5b.json");
  j["head_dim"] = nullptr;
  EXPECT_EQ(ModelConfig::from_json_text(j.dump()).head_dim, 896 / 14);
}

TEST(ConfigDefaults, KvHeadsDefaultToQoHeadsForMultiHeadAttention) {
  auto j = read_json(kDir / "qwen2_5_0_5b.json");
  j.erase("num_key_value_heads");
  EXPECT_EQ(ModelConfig::from_json_text(j.dump()).num_kv_heads, 14);  // == num_attention_heads, i.e. plain MHA
}
