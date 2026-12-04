// design.md §9 Phase 5 acceptance criterion: chat template rendering + token-id-exact encoding diffed against
// transformers.apply_chat_template for Qwen2.5/Qwen3/Llama-3/Mistral. The golden file (tools/gen_chat_template_
// golden.py's output) stores the EXPECTED prompt string and token ids; this test re-renders/re-encodes with the
// production TokenizeManager (minja + tokenizers-cpp) and diffs. Needs each model's tokenizer.json/
// tokenizer_config.json on disk -- resolved from the standard HF hub cache layout
// (<hf_cache>/models--<org>--<name>/snapshots/<hash>/), same cache `transformers` itself populated when
// tools/gen_chat_template_golden.py ran. GTEST_SKIPs cleanly (not a failure) for any model not present locally,
// so this test is runnable without network access once the models have been downloaded once.
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>

#include "minisgl/tokenizer/tokenize.h"

using namespace minisgl;
using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {
// Mirrors huggingface_hub's default cache layout: a model id "org/name" caches under
// "models--org--name/snapshots/<commit-hash>/" (exactly one snapshot dir per id in normal use).
std::optional<fs::path> resolve_hf_snapshot_dir(const fs::path& hf_cache, const std::string& model_id) {
  const size_t slash = model_id.find('/');
  const std::string dirname = "models--" + model_id.substr(0, slash) + "--" + model_id.substr(slash + 1);
  const fs::path snapshots_dir = hf_cache / dirname / "snapshots";
  if (!fs::is_directory(snapshots_dir)) return std::nullopt;
  for (const auto& entry : fs::directory_iterator(snapshots_dir)) {
    if (entry.is_directory()) return entry.path();
  }
  return std::nullopt;
}

fs::path default_hf_cache() {
  const char* override_dir = std::getenv("MINISGL_HF_CACHE");
  if (override_dir) return fs::path(override_dir);
  const char* home = std::getenv("HOME");
  return fs::path(home ? home : ".") / ".cache" / "huggingface" / "hub";
}
}  // namespace

TEST(ChatTemplate, MatchesTransformersForAllTargetModels) {
  std::ifstream f(std::string(MINISGL_GOLDEN_DIR) + "/chat_template.json");
  ASSERT_TRUE(f.good());
  json golden = json::parse(f);

  const fs::path hf_cache = default_hf_cache();
  int n_models_tested = 0;
  for (const auto& model : golden["models"]) {
    const std::string model_id = model["model_id"].get<std::string>();
    auto snapshot_dir = resolve_hf_snapshot_dir(hf_cache, model_id);
    if (!snapshot_dir) {
      GTEST_SKIP() << model_id << " not found under " << hf_cache << " (run tools/gen_chat_template_golden.py "
                   << "or `huggingface-cli download " << model_id << "` first)";
    }
    SCOPED_TRACE(model_id);
    TokenizeManager mgr(snapshot_dir->string());

    for (const auto& c : model["cases"]) {
      std::vector<ChatMessage> messages;
      for (const auto& m : c["messages"]) {
        ChatMessage msg;
        for (auto it = m.begin(); it != m.end(); ++it) msg.emplace_back(it.key(), it.value().get<std::string>());
        messages.push_back(std::move(msg));
      }
      auto results = mgr.tokenize({TokenizeMsg{/*uid=*/0, {messages}, SamplingParams{}}});
      ASSERT_EQ(results.size(), 1u);

      const auto expected_ids = c["expected_ids"].get<std::vector<TokenId>>();
      EXPECT_EQ(results[0], expected_ids) << "token ids differ for " << model_id;
    }
    ++n_models_tested;
  }
  if (n_models_tested == 0) GTEST_SKIP() << "none of the golden file's models were found locally";
}
