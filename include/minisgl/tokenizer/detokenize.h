#pragma once
// python/minisgl/tokenizer/detokenize.py::DetokenizeManager, ported verbatim (design.md §6.5). All offset
// arithmetic is in UTF-8 codepoints (minisgl::utf8), matching Python str semantics exactly -- NOT bytes.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "minisgl/message/types.h"
#include "minisgl/radix/prefix_cache.h"  // TokenId

namespace tokenizers {
class Tokenizer;
}

namespace minisgl {

// Longest printable PREFIX (by codepoint count) of `text` that does not end mid-word/mid-CJK-cluster. Mirrors
// huggingface's TextStreamer heuristic (see detokenize.py's comment): flush everything on a trailing newline;
// keep everything if the text ends on a CJK character (CJK has no inter-word spaces to wait for); drop just the
// last codepoint if the SECOND-to-last is CJK (that last char might still be mid-multi-codepoint-grapheme);
// otherwise truncate to the last space (avoid printing a word that a later token might still extend).
std::string find_printable_text(const std::string& text);

struct DecodeStatus {
  std::vector<TokenId> decoded_ids;
  std::string decoded_str;
  int64_t read_offset = 0;  // index into decoded_ids: start of the "read" window (TOKEN count, not codepoints)
  int64_t surr_offset = 0;  // index into decoded_ids: start of the "surrogate" window (TOKEN count)
  int64_t sent_offset = 0;  // CODEPOINT offset into decoded_str already sent to the client
};

// One instance per tokenizer process (a tokenizer process may run detokenization and/or tokenization depending
// on which address it's bound to -- see python/minisgl/tokenizer/server.py; the two Manager classes are shared
// by both roles indifferently).
class DetokenizeManager {
 public:
  explicit DetokenizeManager(tokenizers::Tokenizer& tok, TokenId eos_token_id);

  // in/out are parallel arrays (one entry per DetokenizeMsg), matching Python's batch_decode-based batching.
  std::vector<std::string> detokenize(const std::vector<DetokenizeMsg>& msgs);

 private:
  tokenizers::Tokenizer& tok_;
  TokenId eos_token_id_;
  std::unordered_map<int64_t, DecodeStatus> decode_map_;
};

}  // namespace minisgl
