#include <gtest/gtest.h>

#include "minisgl/tokenizer/utf8.h"

using namespace minisgl;

TEST(Utf8, CodepointLenCountsMultiByteSequencesAsOne) {
  EXPECT_EQ(utf8::codepoint_len("hello"), 5);
  EXPECT_EQ(utf8::codepoint_len("你好"), 2);                // 2 x 3-byte
  EXPECT_EQ(utf8::codepoint_len("h\xc3\xa9llo"), 5);         // "héllo", é is 2 bytes
  EXPECT_EQ(utf8::codepoint_len("\xf0\x9f\x98\x80"), 1);     // 😀 U+1F600, 4 bytes
  EXPECT_EQ(utf8::codepoint_len(""), 0);
}

TEST(Utf8, SlicePrefixAndFromMatchPythonSlicing) {
  const std::string s = "你好world";  // 2 CJK codepoints (6 bytes) + "world" (5 bytes)
  EXPECT_EQ(utf8::slice_prefix(s, 2), "你好");
  EXPECT_EQ(utf8::slice_prefix(s, 0), "");
  EXPECT_EQ(utf8::slice_prefix(s, 100), s);  // Python's s[:n] clamps n past the end
  EXPECT_EQ(utf8::slice_from(s, 2), "world");
  EXPECT_EQ(utf8::slice_from(s, 7), "");
  EXPECT_EQ(utf8::slice_from(s, 100), "");
}

TEST(Utf8, LastCodepointHandlesAsciiCjkAndEmoji) {
  EXPECT_EQ(utf8::last_codepoint("hello"), U'o');
  EXPECT_EQ(utf8::last_codepoint("你好"), static_cast<char32_t>(0x597D));  // 好
  EXPECT_EQ(utf8::last_codepoint("hi\xf0\x9f\x98\x80"), static_cast<char32_t>(0x1F600));  // hi😀
}

TEST(Utf8, SecondToLastCodepoint) {
  EXPECT_EQ(utf8::second_to_last_codepoint("hello"), U'l');
  EXPECT_EQ(utf8::second_to_last_codepoint("你好"), static_cast<char32_t>(0x4F60));  // 你
}

TEST(Utf8, ReplacementCharacterIsDetectableAsLastCodepoint) {
  // U+FFFD in UTF-8: EF BF BD -- what a split multi-byte token's partial decode produces.
  const std::string s = "abc\xef\xbf\xbd";
  EXPECT_EQ(utf8::last_codepoint(s), static_cast<char32_t>(0xFFFD));
}
