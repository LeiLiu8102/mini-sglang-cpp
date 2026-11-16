#pragma once
// Fail-fast checks. In a TP deployment "one rank continues while another died" is worse than
// "everything dies", so MINISGL_CHECK terminates the process (design.md §8 rule 10).
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace minisgl::detail {
[[noreturn]] inline void check_fail(const char* file, int line, const char* expr, const std::string& msg) {
  std::fprintf(stderr, "[minisgl] CHECK failed at %s:%d: %s%s%s\n", file, line, expr, msg.empty() ? "" : " : ",
               msg.c_str());
  std::fflush(stderr);
  std::abort();
}

// Streams every argument in order: MINISGL_CHECK(c, "a=", 1, " b=", 2) -> "a=1 b=2".
template <class... A>
std::string check_msg(const A&... a) {
  std::ostringstream os;
  static_cast<void>((os << ... << a));  // `(os)` alone when there are no arguments
  return os.str();
}
}  // namespace minisgl::detail

#define MINISGL_CHECK(cond, ...)                                                                          \
  do {                                                                                                    \
    if (!(cond)) [[unlikely]]                                                                             \
      ::minisgl::detail::check_fail(__FILE__, __LINE__, #cond, ::minisgl::detail::check_msg(__VA_ARGS__)); \
  } while (0)
