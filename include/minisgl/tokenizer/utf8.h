#pragma once
// Codepoint-aware UTF-8 helpers. python/minisgl/tokenizer/detokenize.py operates on Python `str`, whose
// len()/[:n]/[-1]/endswith() are all CODEPOINT operations -- find_printable_text's offset math (design.md §6.5,
// flagged as a high-probability bug point) silently corrupts multi-byte text (CJK, emoji) if ported using
// std::string's byte-indexed size()/substr()/back() instead.
#include <cstdint>
#include <string>
#include <string_view>

namespace minisgl::utf8 {

// Number of bytes in the UTF-8 sequence starting at `s[i]`, inferred from the lead byte. Returns 1 for a
// continuation byte or invalid lead byte (treats each such byte as its own "codepoint" -- matches how
// mojibake/invalid input degrades in practice; this codebase never needs to validate UTF-8, only to agree with
// Python's view of well-formed decoder output).
inline int64_t seq_len(unsigned char lead) {
  if ((lead & 0x80) == 0x00) return 1;      // 0xxxxxxx
  if ((lead & 0xE0) == 0xC0) return 2;      // 110xxxxx
  if ((lead & 0xF0) == 0xE0) return 3;      // 1110xxxx
  if ((lead & 0xF8) == 0xF0) return 4;      // 11110xxx
  return 1;                                 // continuation byte or invalid lead: 1-byte fallback
}

// Number of codepoints in `s` (Python's len(str)).
inline int64_t codepoint_len(std::string_view s) {
  int64_t n = 0;
  for (size_t i = 0; i < s.size();) {
    i += static_cast<size_t>(seq_len(static_cast<unsigned char>(s[i])));
    ++n;
  }
  return n;
}

// Byte offset of the start of the `n`-th codepoint (0-indexed); `n == codepoint_len(s)` is valid and returns
// `s.size()`. Used to implement codepoint-indexed slicing without materializing a codepoint array.
inline size_t byte_offset_of_codepoint(std::string_view s, int64_t n) {
  size_t i = 0;
  for (int64_t k = 0; k < n && i < s.size(); ++k) i += static_cast<size_t>(seq_len(static_cast<unsigned char>(s[i])));
  return i;
}

// Python's s[:n] (first n codepoints; n may exceed codepoint_len(s), same as Python's clamping slice).
inline std::string_view slice_prefix(std::string_view s, int64_t n) { return s.substr(0, byte_offset_of_codepoint(s, n)); }

// Python's s[n:] (drop the first n codepoints).
inline std::string_view slice_from(std::string_view s, int64_t n) { return s.substr(byte_offset_of_codepoint(s, n)); }

// Python's s[-1] as a codepoint, decoded as a 32-bit scalar value (for _is_chinese_char's ord() comparison).
// Precondition: !s.empty().
inline char32_t last_codepoint(std::string_view s) {
  size_t start = s.size() - 1;
  while (start > 0 && (static_cast<unsigned char>(s[start]) & 0xC0) == 0x80) --start;  // back up over continuation bytes
  const auto lead = static_cast<unsigned char>(s[start]);
  const int64_t len = seq_len(lead);
  char32_t cp;
  switch (len) {
    case 1: cp = lead; break;
    case 2: cp = lead & 0x1F; break;
    case 3: cp = lead & 0x0F; break;
    default: cp = lead & 0x07; break;
  }
  for (int64_t k = 1; k < len && start + static_cast<size_t>(k) < s.size(); ++k) {
    cp = (cp << 6) | (static_cast<unsigned char>(s[start + static_cast<size_t>(k)]) & 0x3F);
  }
  return cp;
}

// The codepoint before the last one (Python's s[-2]), i.e. last_codepoint(slice_prefix(s, codepoint_len(s)-1)).
// Precondition: codepoint_len(s) >= 2.
inline char32_t second_to_last_codepoint(std::string_view s) {
  const int64_t n = codepoint_len(s);
  return last_codepoint(slice_prefix(s, n - 1));
}

}  // namespace minisgl::utf8
