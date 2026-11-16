#pragma once
// Typed environment variables with the MINISGL_ prefix (mirrors python/minisgl/env.py).
// Unparseable values fall back to the default silently, matching the original.
#include <optional>
#include <string>
#include <string_view>

namespace minisgl::env {

constexpr std::string_view kPrefix = "MINISGL_";

// Raw lookup of MINISGL_<name>; nullopt if unset.
std::optional<std::string> raw(std::string_view name);

bool get_bool(std::string_view name, bool default_value);
std::optional<bool> get_option_bool(std::string_view name);
long long get_int(std::string_view name, long long default_value);
double get_float(std::string_view name, double default_value);
// Accepts "1024", "512M", "2G", "1.5GB", "64K" (K/M/G are powers of 1024).
long long get_mem_bytes(std::string_view name, long long default_value);

// Pure parsers, exposed for tests.
std::optional<bool> parse_bool(std::string_view s);
std::optional<long long> parse_mem_bytes(std::string_view s);

}  // namespace minisgl::env
