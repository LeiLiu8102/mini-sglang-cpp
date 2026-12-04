#include "minisgl/tokenizer/detokenize.h"

#include <tokenizers_cpp.h>

#include "minisgl/tokenizer/utf8.h"

namespace minisgl {

namespace {
// https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block) and friends. Mirrors detokenize.py's
// _is_chinese_char exactly (same ranges, same name -- it's deliberately broader than "Chinese", see Python
// docstring: covers CJK Unified Ideographs, not Hiragana/Katakana/Hangul, which use word-separated scripts).
bool is_chinese_char(char32_t cp) {
  return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x20000 && cp <= 0x2A6DF) ||
         (cp >= 0x2A700 && cp <= 0x2B73F) || (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
         (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}
}  // namespace

std::string find_printable_text(const std::string& text) {
  if (text.empty()) return text;
  if (text.ends_with('\n')) return text;
  if (is_chinese_char(utf8::last_codepoint(text))) return text;
  const int64_t n = utf8::codepoint_len(text);
  if (n > 1 && is_chinese_char(utf8::second_to_last_codepoint(text))) return std::string(utf8::slice_prefix(text, n - 1));
  const size_t last_space = text.rfind(' ');
  return last_space == std::string::npos ? "" : text.substr(0, last_space + 1);
}

DetokenizeManager::DetokenizeManager(tokenizers::Tokenizer& tok, TokenId eos_token_id)
    : tok_(tok), eos_token_id_(eos_token_id) {}

std::vector<std::string> DetokenizeManager::detokenize(const std::vector<DetokenizeMsg>& msgs) {
  std::vector<std::string> incremental_strs;
  incremental_strs.reserve(msgs.size());

  for (const auto& msg : msgs) {
    DecodeStatus& s = decode_map_[msg.uid];

    // EOS is never appended to decoded_ids (matches Python: avoids feeding EOS through the tokenizer's
    // decode(), which for some tokenizers renders it as a visible special-token string).
    if (!(msg.finished && msg.next_token == eos_token_id_)) {
      s.decoded_ids.push_back(static_cast<TokenId>(msg.next_token));
    }

    const std::vector<TokenId> read_ids(s.decoded_ids.begin() + s.surr_offset, s.decoded_ids.end());
    const std::vector<TokenId> surr_ids(s.decoded_ids.begin() + s.surr_offset, s.decoded_ids.begin() + s.read_offset);

    // tokenizers-cpp has no batch_decode (design.md §6.5): this loop over a 1-message "batch" each call is the
    // direct consequence, not a missed optimization -- Python's `tokenizer.batch_decode` degrades to the same
    // per-string HF-tokenizers-library call internally for most backends anyway.
    const std::string read_str = tok_.Decode(std::vector<int32_t>(read_ids.begin(), read_ids.end()));
    const std::string surr_str = tok_.Decode(std::vector<int32_t>(surr_ids.begin(), surr_ids.end()));

    // new_text = read_str[len(surr_str):] in Python -- CODEPOINT-indexed, per this file's header comment.
    std::string new_text(utf8::slice_from(read_str, utf8::codepoint_len(surr_str)));

    // Python: `not new_text.endswith("�")` -- the tokenizer's decode() emits U+FFFD (REPLACEMENT
    // CHARACTER) for a byte sequence split mid-multi-byte-token; treat that as "not a complete char yet".
    std::string output_str;
    if (!new_text.empty() && utf8::last_codepoint(new_text) != 0xFFFD) {
      output_str = s.decoded_str + new_text;
      s.decoded_str = output_str;
      s.surr_offset = s.read_offset;
      s.read_offset = static_cast<int64_t>(s.decoded_ids.size());
    } else {
      new_text = find_printable_text(new_text);
      output_str = s.decoded_str + new_text;
    }

    const std::string incremental_output(utf8::slice_from(output_str, s.sent_offset));
    s.sent_offset = utf8::codepoint_len(output_str);
    incremental_strs.push_back(incremental_output);

    if (msg.finished) decode_map_.erase(msg.uid);
  }

  return incremental_strs;
}

}  // namespace minisgl
