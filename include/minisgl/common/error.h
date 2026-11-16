#pragma once
#include <stdexcept>
#include <string>

namespace minisgl {

// Thrown for conditions the caller can reasonably handle (bad user input, unknown registry key).
// Programming errors / invariant violations use MINISGL_CHECK (abort) instead.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Wire-format problems: unknown __type__, missing field, wrong field type.
// In TP deployments the caller must treat this as fatal for the whole process group (design.md §7.2).
class DecodeError : public Error {
 public:
  using Error::Error;
};

}  // namespace minisgl
