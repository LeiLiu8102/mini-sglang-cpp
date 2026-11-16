#pragma once
// Minimal process-wide logger. One write(2)-sized line per call so lines from different
// processes/threads do not interleave mid-line. Env: LOG_LEVEL=DEBUG|INFO|WARNING|ERROR|CRITICAL,
// LOG_PID=1 to include the pid (same knobs as the Python logger).
#include <sstream>
#include <string>
#include <string_view>

namespace minisgl::log {

enum class Level { Debug = 0, Info, Warning, Error, Critical };

Level current_level();
void set_level(Level);
void set_rank(int rank);  // TP rank shown in the prefix; also used by *_RANK0 macros
int rank();               // -1 if unset (non-scheduler processes)
void set_tag(std::string tag);  // e.g. "core", "tokenizer"
void write(Level, const char* file, int line, std::string_view msg);

template <class... A>
std::string cat(A&&... a) {
  std::ostringstream os;
  (os << ... << std::forward<A>(a));
  return os.str();
}

}  // namespace minisgl::log

#define MINISGL_LOG(lvl, ...)                                                                 \
  do {                                                                                        \
    if ((lvl) >= ::minisgl::log::current_level())                                             \
      ::minisgl::log::write((lvl), __FILE__, __LINE__, ::minisgl::log::cat(__VA_ARGS__));     \
  } while (0)

#define MINISGL_DEBUG(...) MINISGL_LOG(::minisgl::log::Level::Debug, __VA_ARGS__)
#define MINISGL_INFO(...) MINISGL_LOG(::minisgl::log::Level::Info, __VA_ARGS__)
#define MINISGL_WARN(...) MINISGL_LOG(::minisgl::log::Level::Warning, __VA_ARGS__)
#define MINISGL_ERROR(...) MINISGL_LOG(::minisgl::log::Level::Error, __VA_ARGS__)

// Only rank 0 (or processes with no rank set) logs.
#define MINISGL_INFO_RANK0(...) \
  do { if (::minisgl::log::rank() <= 0) MINISGL_INFO(__VA_ARGS__); } while (0)
#define MINISGL_WARN_RANK0(...) \
  do { if (::minisgl::log::rank() <= 0) MINISGL_WARN(__VA_ARGS__); } while (0)
