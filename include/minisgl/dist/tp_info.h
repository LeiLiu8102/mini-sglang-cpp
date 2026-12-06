#pragma once
// python/minisgl/distributed/info.py::DistributedInfo, minus the module-level global (design.md §4.5: TP
// rank/size is passed explicitly via Context::tp, not fetched through a global get_tp_info()).
#include <cstdint>

#include "minisgl/common/check.h"

namespace minisgl {

struct TpInfo {
  int64_t rank = 0;
  int64_t size = 1;

  TpInfo() = default;
  TpInfo(int64_t rank_, int64_t size_) : rank(rank_), size(size_) {
    MINISGL_CHECK(0 <= rank && rank < size, "TpInfo: rank=", rank, " must be in [0, size=", size, ")");
  }
  bool is_primary() const { return rank == 0; }
};

}  // namespace minisgl
