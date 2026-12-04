#include <gtest/gtest.h>
#include <tokenizers_cpp.h>

#include <unordered_map>

#include "minisgl/tokenizer/detokenize.h"

using namespace minisgl;

namespace {
// A fake tokenizer whose vocabulary is "one token == one UTF-8 codepoint", so tests can construct exact
// mid-codepoint-split scenarios (the thing real BPE tokenizers do unpredictably) deterministically. Token id
// `i` decodes to the i-th entry of `codepoints_` (duplicates allowed, e.g. multiple ids mapping to "你"), and
// Decode() concatenates -- exactly mirroring what DetokenizeManager expects from a real tokenizer's decode().
class FakeTokenizer final : public tokenizers::Tokenizer {
 public:
  explicit FakeTokenizer(std::vector<std::string> codepoints) : codepoints_(std::move(codepoints)) {}

  std::vector<int32_t> Encode(const std::string&) override { return {}; }
  std::string Decode(const std::vector<int32_t>& ids) override {
    std::string out;
    for (int32_t id : ids) out += codepoints_.at(static_cast<size_t>(id));
    return out;
  }
  size_t GetVocabSize() override { return codepoints_.size(); }
  std::string IdToToken(int32_t id) override { return codepoints_.at(static_cast<size_t>(id)); }
  int32_t TokenToId(const std::string& token) override {
    for (size_t i = 0; i < codepoints_.size(); ++i) {
      if (codepoints_[i] == token) return static_cast<int32_t>(i);
    }
    return -1;
  }

 private:
  std::vector<std::string> codepoints_;
};
}  // namespace

TEST(Detokenize, PlainAsciiStreamsOneCodepointPerStep) {
  // ids: 0='h',1='e',2='l',3='l',4='o'
  FakeTokenizer tok({"h", "e", "l", "l", "o"});
  DetokenizeManager mgr(tok, /*eos_token_id=*/999);

  std::string out;
  for (int64_t t = 0; t < 5; ++t) {
    auto r = mgr.detokenize({DetokenizeMsg{/*uid=*/1, /*next_token=*/t, /*finished=*/t == 4}});
    out += r[0];
  }
  EXPECT_EQ(out, "hello");
}

TEST(Detokenize, EosTokenAtFinishIsNotAppendedToDecodedText) {
  FakeTokenizer tok({"h", "i", "<eos>"});
  DetokenizeManager mgr(tok, /*eos_token_id=*/2);

  auto r1 = mgr.detokenize({DetokenizeMsg{1, 0, false}});  // "h"
  auto r2 = mgr.detokenize({DetokenizeMsg{1, 1, false}});  // "i"
  auto r3 = mgr.detokenize({DetokenizeMsg{1, 2, true}});   // eos, finished -- should add no text
  EXPECT_EQ(r1[0] + r2[0] + r3[0], "hi");
}

TEST(Detokenize, MidCjkSplitHeldUntilCompleteCluster) {
  // Simulate a CJK char ("好", U+597D, 3 UTF-8 bytes) split across two decode steps: id 0 decodes alone to a
  // byte sequence that is NOT valid UTF-8 (ends with U+FFFD from the fake's perspective -- here we fake this by
  // constructing a "token" whose string IS literally U+FFFD, standing in for what a real tokenizer's decode()
  // would produce for a split multi-byte sequence), then id 1 completes it.
  FakeTokenizer tok({"a", "\xef\xbf\xbd", "好"});  // id1 == U+FFFD standalone (simulates a split codepoint)
  DetokenizeManager mgr(tok, /*eos_token_id=*/999);

  auto r0 = mgr.detokenize({DetokenizeMsg{1, 0, false}});  // "a" -- clean, commits
  EXPECT_EQ(r0[0], "a");
  auto r1 = mgr.detokenize({DetokenizeMsg{1, 1, false}});  // U+FFFD -- held back, nothing new sent
  EXPECT_EQ(r1[0], "");
  auto r2 = mgr.detokenize({DetokenizeMsg{1, 2, true}});  // "好" -- read window now decodes to "�好";
  // new_text = "�好"[len(surr="")  :] = "�好", which itself ends in CJK (好) -> find_printable_text
  // returns it whole per the "ends in CJK -> flush everything" rule, so both chars are sent together here.
  EXPECT_EQ(r2[0], "\xef\xbf\xbd\xe5\xa5\xbd");
}

TEST(Detokenize, FindPrintableTextFlushesOnNewline) {
  EXPECT_EQ(find_printable_text("abc\n"), "abc\n");
}

TEST(Detokenize, FindPrintableTextKeepsTrailingCjk) {
  EXPECT_EQ(find_printable_text("abc你"), "abc你");
}

TEST(Detokenize, FindPrintableTextDropsLastCharAfterCjk) {
  // Second-to-last is CJK ("好"), last is "!" (not CJK, not newline) -> drop just the last char.
  EXPECT_EQ(find_printable_text("好!"), "好");
}

TEST(Detokenize, FindPrintableTextTruncatesToLastSpace) {
  EXPECT_EQ(find_printable_text("hello wor"), "hello ");
  EXPECT_EQ(find_printable_text("noSpacesHere"), "");
}

TEST(Detokenize, MultipleUidsAreTrackedIndependently) {
  FakeTokenizer tok({"a", "b", "c", "d"});
  DetokenizeManager mgr(tok, /*eos_token_id=*/999);

  auto r = mgr.detokenize({DetokenizeMsg{1, 0, false}, DetokenizeMsg{2, 2, false}});
  EXPECT_EQ(r[0], "a");
  EXPECT_EQ(r[1], "c");
  auto r2 = mgr.detokenize({DetokenizeMsg{1, 1, true}, DetokenizeMsg{2, 3, true}});
  EXPECT_EQ(r2[0], "b");
  EXPECT_EQ(r2[1], "d");
}
