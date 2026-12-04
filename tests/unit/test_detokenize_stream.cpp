// design.md §9 Phase 5's second acceptance criterion: "Detokenizer 中英混合、emoji 的流式输出拼接后 ==
// 一次性 decode 的结果". Replays a real BPE token sequence (tools/gen_detokenize_stream_golden.py's output, a
// mixed CJK/English/emoji multi-line string) one token at a time through the production DetokenizeManager and
// checks the concatenation of every incremental chunk against the tokenizer's one-shot decode() of the whole
// sequence. GTEST_SKIPs cleanly if the model's tokenizer.json isn't cached locally (same resolution logic as
// test_chat_template.cpp).
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <tokenizers_cpp.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>

#include "minisgl/tokenizer/detokenize.h"

using namespace minisgl;
using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {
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

std::string read_file(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
}  // namespace

TEST(DetokenizeStream, StreamedConcatenationMatchesOneShotDecode) {
  std::ifstream f(std::string(MINISGL_GOLDEN_DIR) + "/detokenize_stream.json");
  ASSERT_TRUE(f.good());
  json golden = json::parse(f);

  const std::string model_id = golden["model_id"].get<std::string>();
  auto snapshot_dir = resolve_hf_snapshot_dir(default_hf_cache(), model_id);
  if (!snapshot_dir) {
    GTEST_SKIP() << model_id << " not found locally (run tools/gen_detokenize_stream_golden.py first)";
  }

  auto tok = tokenizers::Tokenizer::FromBlobJSON(read_file(*snapshot_dir / "tokenizer.json"));
  const TokenId eos_token_id = golden["eos_token"].get<std::string>().empty()
                                   ? -1
                                   : tok->TokenToId(golden["eos_token"].get<std::string>());
  DetokenizeManager mgr(*tok, eos_token_id);

  const auto ids = golden["token_ids"].get<std::vector<TokenId>>();
  const std::string expected = golden["expected_full_text"].get<std::string>();

  std::string streamed;
  for (size_t i = 0; i < ids.size(); ++i) {
    const bool finished = i + 1 == ids.size();
    auto r = mgr.detokenize({DetokenizeMsg{/*uid=*/0, /*next_token=*/ids[i], finished}});
    ASSERT_EQ(r.size(), 1u);
    streamed += r[0];
  }

  EXPECT_EQ(streamed, expected);
}
