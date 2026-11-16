#include "minisgl/common/env.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace minisgl::env {

namespace {
std::string trim_upper(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  std::string out(s.substr(b, e - b));
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return out;
}
}  // namespace

std::optional<std::string> raw(std::string_view name) {
  std::string key = std::string(kPrefix) + std::string(name);
  const char* v = std::getenv(key.c_str());
  if (!v) return std::nullopt;
  return std::string(v);
}

std::optional<bool> parse_bool(std::string_view s) {
  // Original: `x.lower() in ("1","true","yes")` -> anything else is False (never an error).
  std::string t(s);  // no trimming: the original is `x.lower() in ("1","true","yes")`
  std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return t == "1" || t == "true" || t == "yes";
}

std::optional<long long> parse_mem_bytes(std::string_view s) {
  std::string t = trim_upper(s);
  if (t.empty()) return std::nullopt;
  try {
    if (!std::isalpha(static_cast<unsigned char>(t.back()))) {
      size_t pos = 0;
      long long v = std::stoll(t, &pos);
      if (pos != t.size()) return std::nullopt;
      return v;
    }
    if (t.back() == 'B') t.pop_back();
    if (t.empty()) return std::nullopt;
    long long unit = 0;
    switch (t.back()) {
      case 'K': unit = 1LL << 10; break;
      case 'M': unit = 1LL << 20; break;
      case 'G': unit = 1LL << 30; break;
      default: return std::nullopt;
    }
    t.pop_back();
    size_t pos = 0;
    double v = std::stod(t, &pos);
    if (pos != t.size()) return std::nullopt;
    return static_cast<long long>(v * static_cast<double>(unit));
  } catch (...) {
    return std::nullopt;
  }
}

bool get_bool(std::string_view name, bool d) {
  auto r = raw(name);
  return r ? parse_bool(*r).value_or(d) : d;
}
std::optional<bool> get_option_bool(std::string_view name) {
  auto r = raw(name);
  return r ? parse_bool(*r) : std::nullopt;
}
long long get_int(std::string_view name, long long d) {
  auto r = raw(name);
  if (!r) return d;
  try {
    size_t pos = 0;
    long long v = std::stoll(*r, &pos);
    return pos == r->size() ? v : d;
  } catch (...) {
    return d;
  }
}
double get_float(std::string_view name, double d) {
  auto r = raw(name);
  if (!r) return d;
  try {
    size_t pos = 0;
    double v = std::stod(*r, &pos);
    return pos == r->size() ? v : d;
  } catch (...) {
    return d;
  }
}
long long get_mem_bytes(std::string_view name, long long d) {
  auto r = raw(name);
  return r ? parse_mem_bytes(*r).value_or(d) : d;
}

}  // namespace minisgl::env
