#include "minisgl/dist/memory.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cuda_runtime.h>

#include "minisgl/common/check.h"

namespace minisgl {

int64_t free_memory_bytes() {
  size_t free_bytes = 0, total_bytes = 0;
  cudaMemGetInfo(&free_bytes, &total_bytes);
  return static_cast<int64_t>(free_bytes);
}

std::pair<int64_t, int64_t> sync_min_max_free_memory(CpuComm& comm) {
  c10::cuda::device_synchronize();
  c10::cuda::CUDACachingAllocator::emptyCache();
  const int64_t local_free = free_memory_bytes();
  const int64_t min_free = comm.all_reduce_min_i64(local_free);
  const int64_t max_free = -comm.all_reduce_min_i64(-local_free);
  constexpr int64_t kImbalanceLimit = 2LL * 1024 * 1024 * 1024;
  MINISGL_CHECK(max_free - min_free <= kImbalanceLimit, "Memory across TP ranks is imbalanced: min=", min_free,
                " max=", max_free, " (diff > 2GB)");
  return {min_free, max_free};
}

}  // namespace minisgl
