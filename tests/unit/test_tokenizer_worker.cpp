// design.md §6.5's TokenizerWorker (combined tokenizer+detokenizer process body). Exercises the real
// end-to-end path: a chat-message TokenizeMsg produces a UserMsg with real token ids, then feeding those ids
// back through as DetokenizeMsg steps reproduces readable text -- same resolution-by-local-HF-cache pattern as
// test_chat_template.cpp (GTEST_SKIPs cleanly if the model isn't cached locally).
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <optional>

#include "minisgl/tokenizer/worker.h"

using namespace minisgl;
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
}  // namespace

class TokenizerWorkerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto dir = resolve_hf_snapshot_dir(default_hf_cache(), "Qwen/Qwen2.5-0.5B-Instruct");
    if (!dir) GTEST_SKIP() << "Qwen/Qwen2.5-0.5B-Instruct not cached locally";
    worker = std::make_unique<TokenizerWorker>(dir->string());
  }
  std::unique_ptr<TokenizerWorker> worker;
};

TEST_F(TokenizerWorkerTest, TokenizeMsgProducesUserMsgWithNonEmptyIds) {
  ChatMessage user_turn{{"role", "user"}, {"content", "Hello!"}};
  TokenizeMsg msg{/*uid=*/42, std::vector<ChatMessage>{user_turn}, SamplingParams{}};
  auto out = worker->process_batch({msg});
  ASSERT_EQ(out.to_backend.size(), 1u);
  EXPECT_EQ(out.to_backend[0].uid, 42);
  EXPECT_FALSE(out.to_backend[0].input_ids.empty());
  EXPECT_TRUE(out.to_frontend.empty());
  EXPECT_TRUE(out.to_abort.empty());
}

TEST_F(TokenizerWorkerTest, DetokenizeMsgsStreamToReadableText) {
  // "Hello" re-encoded then streamed back through detokenize one token at a time.
  TokenizeMsg tmsg{/*uid=*/1, std::string("Hello there"), SamplingParams{}};
  auto tok_out = worker->process_batch({tmsg});
  ASSERT_EQ(tok_out.to_backend.size(), 1u);
  const auto& ids = tok_out.to_backend[0].input_ids;
  ASSERT_FALSE(ids.empty());

  std::string streamed;
  for (size_t i = 0; i < ids.size(); ++i) {
    DetokenizeMsg dmsg{/*uid=*/1, ids[i], i + 1 == ids.size()};
    auto out = worker->process_batch({dmsg});
    ASSERT_EQ(out.to_frontend.size(), 1u);
    streamed += out.to_frontend[0].incremental_output;
    if (i + 1 == ids.size()) EXPECT_TRUE(out.to_frontend[0].finished);
  }
  EXPECT_EQ(streamed, "Hello there");
}

TEST_F(TokenizerWorkerTest, AbortMsgProducesAbortBackendMsg) {
  auto out = worker->process_batch({AbortMsg{/*uid=*/7}});
  ASSERT_EQ(out.to_abort.size(), 1u);
  EXPECT_EQ(out.to_abort[0].uid, 7);
}

TEST_F(TokenizerWorkerTest, BatchTokenizerMsgIsUnwrapped) {
  BatchTokenizerMsg batch{{AbortMsg{1}, AbortMsg{2}}};
  auto out = worker->process_batch({batch});
  ASSERT_EQ(out.to_abort.size(), 2u);
  EXPECT_EQ(out.to_abort[0].uid, 1);
  EXPECT_EQ(out.to_abort[1].uid, 2);
}
