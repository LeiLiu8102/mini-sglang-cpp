#pragma once
// python/minisgl/engine/engine.py::Engine._sync_get_memory. Needed so every TP rank computes the SAME
// num_pages (design.md §9 Phase 8's "4 个 rank 的...状态在每步一致" acceptance bullet starts here: if ranks
// disagreed on KV pool size, their page tables/allocators would diverge from step 0).
#include <cstdint>
#include <utility>

#include "minisgl/dist/cpu_comm.h"

namespace minisgl {

// cudaMemGetInfo's free bytes on the CURRENT device (caller must have already called
// c10::cuda::set_device/cudaSetDevice for the rank's device).
int64_t free_memory_bytes();

// (min_free, max_free) across all ranks (python's "MIN of x and MIN of -x" trick, done here as two explicit
// min-reduces over CpuComm -- clearer than the bit-trick and CpuComm has no native MAX primitive anyway).
// Aborts (MINISGL_CHECK) if the spread exceeds 2GB, matching python's hard RuntimeError -- an imbalance that
// large means the ranks would compute different num_pages and silently desync their KV pools.
std::pair<int64_t, int64_t> sync_min_max_free_memory(CpuComm& comm);

}  // namespace minisgl
