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
}  // namespace minisgl::detail

#define MINISGL_CHECK(cond, ...)                                                                     \
  do {                                                                                               \
    if (!(cond)) [[unlikely]] {                                                                      \
      ::std::ostringstream _minisgl_os;                                                              \
      (_minisgl_os << "" __VA_OPT__(<<) __VA_ARGS__);                                                \
      ::minisgl::detail::check_fail(__FILE__, __LINE__, #cond, _minisgl_os.str());                   \
    }                                                                                                \
  } while (0)
