#include "minisgl/common/log.h"

#include <unistd.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <mutex>

#include "minisgl/common/env.h"

namespace minisgl::log {

namespace {
Level parse_level_from_env() {
  const char* v = std::getenv("LOG_LEVEL");
  if (!v) return Level::Info;
  std::string s(v);
  for (auto& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (s == "DEBUG") return Level::Debug;
  if (s == "WARNING") return Level::Warning;
  if (s == "ERROR") return Level::Error;
  if (s == "CRITICAL") return Level::Critical;
  return Level::Info;
}
std::atomic<int>& level_slot() {
  static std::atomic<int> v{static_cast<int>(parse_level_from_env())};
  return v;
}
std::atomic<int> g_rank{-1};
std::mutex g_tag_mu;
std::string g_tag;

const char* name_of(Level l) {
  switch (l) {
    case Level::Debug: return "DEBUG";
    case Level::Info: return "INFO";
    case Level::Warning: return "WARNING";
    case Level::Error: return "ERROR";
    case Level::Critical: return "CRITICAL";
  }
  return "?";
}
const char* color_of(Level l) {
  switch (l) {
    case Level::Debug: return "\033[36m";
    case Level::Info: return "\033[32m";
    case Level::Warning: return "\033[33m";
    case Level::Error: return "\033[31m";
    case Level::Critical: return "\033[35m";
  }
  return "";
}
const char* basename_of(const char* path) {
  const char* s = std::strrchr(path, '/');
  return s ? s + 1 : path;
}
}  // namespace

Level current_level() { return static_cast<Level>(level_slot().load(std::memory_order_relaxed)); }
void set_level(Level l) { level_slot().store(static_cast<int>(l), std::memory_order_relaxed); }
void set_rank(int r) { g_rank.store(r, std::memory_order_relaxed); }
int rank() { return g_rank.load(std::memory_order_relaxed); }
void set_tag(std::string t) {
  std::lock_guard<std::mutex> lk(g_tag_mu);
  g_tag = std::move(t);
}

void write(Level lvl, const char* file, int line, std::string_view msg) {
  std::time_t now = std::time(nullptr);
  std::tm tm{};
  localtime_r(&now, &tm);
  char ts[32];
  std::strftime(ts, sizeof ts, "%Y-%m-%d|%H:%M:%S", &tm);

  std::string suffix;
  if (env::parse_bool(std::getenv("LOG_PID") ? std::getenv("LOG_PID") : "0").value_or(false))
    suffix += "|pid=" + std::to_string(::getpid());
  {
    std::lock_guard<std::mutex> lk(g_tag_mu);
    if (!g_tag.empty()) suffix += "|" + g_tag;
  }
  if (int r = rank(); r >= 0) suffix += "|rank=" + std::to_string(r);

  std::string out;
  out.reserve(msg.size() + 96);
  out += "[";
  out += ts;
  out += suffix;
  out += "] ";
  out += color_of(lvl);
  out += name_of(lvl);
  out += "\033[0m ";
  out += msg;
  if (lvl >= Level::Warning) {
    out += "  (";
    out += basename_of(file);
    out += ":" + std::to_string(line) + ")";
  }
  out += "\n";
  // Single fwrite: stdio locks the FILE for the duration, so lines never interleave inside a process.
  std::fwrite(out.data(), 1, out.size(), stderr);
}

}  // namespace minisgl::log
