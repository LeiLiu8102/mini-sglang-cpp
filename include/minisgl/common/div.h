#pragma once
// python/minisgl/utils/misc.py::div_even/div_ceil. Used by every TP-sharded layer (design.md Phase 8) to turn
// a full head/feature count into this rank's local count.
#include "minisgl/common/check.h"

namespace minisgl {

// Divides a by b. If allow_replicate and b > a, requires b % a == 0 and returns 1 (every rank gets a full,
// replicated copy -- e.g. num_kv_heads < tp_size). Otherwise requires a % b == 0.
inline int64_t div_even(int64_t a, int64_t b, bool allow_replicate = false) {
  if (allow_replicate && b > a) {
    MINISGL_CHECK(b % a == 0, "div_even: b=", b, " must be divisible by a=", a, " for replication");
    return 1;
  }
  MINISGL_CHECK(a % b == 0, "div_even: a=", a, " must be divisible by b=", b);
  return a / b;
}

inline int64_t div_ceil(int64_t a, int64_t b) { return (a + b - 1) / b; }

}  // namespace minisgl
