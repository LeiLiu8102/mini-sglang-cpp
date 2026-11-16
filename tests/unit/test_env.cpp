#include <gtest/gtest.h>

#include <cstdlib>

#include "minisgl/common/env.h"

using namespace minisgl::env;

TEST(Env, ParseBoolMatchesPython) {  // x.lower() in ("1","true","yes")
  for (auto s : {"1", "true", "TRUE", "Yes", "yes"}) EXPECT_TRUE(*parse_bool(s)) << s;
  for (auto s : {"0", "false", "no", "", "2", " 1", "on"}) EXPECT_FALSE(*parse_bool(s)) << s;
}
TEST(Env, ParseMem) {
  EXPECT_EQ(*parse_mem_bytes("1024"), 1024);
  EXPECT_EQ(*parse_mem_bytes("64K"), 64 * 1024);
  EXPECT_EQ(*parse_mem_bytes("512m"), 512LL << 20);
  EXPECT_EQ(*parse_mem_bytes("2G"), 2LL << 30);
  EXPECT_EQ(*parse_mem_bytes("1.5GB"), 3LL << 29);
  EXPECT_EQ(*parse_mem_bytes(" 1G "), 1LL << 30);
  for (auto s : {"", "G", "abc", "1X", "1.2.3G"}) EXPECT_FALSE(parse_mem_bytes(s)) << s;
}
TEST(Env, GettersUsePrefixAndFallBack) {
  ::setenv("MINISGL_T_INT", "42", 1);
  ::setenv("MINISGL_T_BAD", "forty", 1);
  ::setenv("MINISGL_T_BOOL", "yes", 1);
  ::setenv("MINISGL_T_MEM", "2G", 1);
  EXPECT_EQ(get_int("T_INT", 0), 42);
  EXPECT_EQ(get_int("T_BAD", 7), 7);       // unparseable -> default, silently (like the original)
  EXPECT_EQ(get_int("T_UNSET", 9), 9);
  EXPECT_TRUE(get_bool("T_BOOL", false));
  EXPECT_FALSE(get_option_bool("T_UNSET").has_value());
  EXPECT_EQ(get_option_bool("T_BOOL"), std::optional<bool>(true));
  EXPECT_EQ(get_mem_bytes("T_MEM", 0), 2LL << 30);
  EXPECT_DOUBLE_EQ(get_float("T_UNSET", 0.5), 0.5);
}
