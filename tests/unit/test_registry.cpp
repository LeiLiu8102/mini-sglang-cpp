#include <gtest/gtest.h>

#include <functional>

#include "minisgl/common/registry.h"

using namespace minisgl;
using Fn = std::function<int()>;
struct TagA {};
using RegA = Registry<Fn, TagA>;

MINISGL_REGISTER(RegA, "one", [] { return 1; });
MINISGL_REGISTER(RegA, "two", [] { return 2; });

TEST(Registry, StaticRegistrationRuns) {
  EXPECT_EQ(RegA::instance().at("one")(), 1);
  EXPECT_EQ(RegA::instance().at("two")(), 2);
}
TEST(Registry, NamesSortedAndDeterministic) {
  EXPECT_EQ(RegA::instance().names(), (std::vector<std::string>{"one", "two"}));
}
TEST(Registry, UnknownListsSupported) {
  try {
    RegA::instance().at("nope");
    FAIL() << "expected throw";
  } catch (const Error& e) {
    std::string m = e.what();
    EXPECT_NE(m.find("nope"), std::string::npos);
    EXPECT_NE(m.find("one"), std::string::npos);
    EXPECT_NE(m.find("two"), std::string::npos);
  }
}
TEST(Registry, DuplicateAddReturnsFalse) { EXPECT_FALSE(RegA::instance().add("one", [] { return 9; })); }
TEST(Registry, DuplicateViaMacroAborts) {
  struct TagB {};
  using RegB = Registry<Fn, TagB>;
  RegB::instance().add("x", [] { return 0; });
  EXPECT_DEATH({ MINISGL_REGISTER(RegB, "x", [] { return 1; }); }, "duplicate registration");
}
TEST(Registry, DistinctTagsDoNotShare) {
  struct TagC {};
  EXPECT_FALSE((Registry<Fn, TagC>::instance().contains("one")));
}

#include "minisgl/common/check.h"
TEST(Check, MessageStreamsAllArguments) {
  // Regression: a comma-operator bug once kept only the LAST argument of the message.
  EXPECT_DEATH(MINISGL_CHECK(1 == 2, "alpha=", 11, " beta=", 22, " gamma"), "alpha=11 beta=22 gamma");
  EXPECT_DEATH(MINISGL_CHECK(false), "CHECK failed");
  MINISGL_CHECK(true, "never evaluated ", 1);
}
