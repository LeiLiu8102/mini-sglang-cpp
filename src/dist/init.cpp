#include "minisgl/dist/init.h"

#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>

#include "minisgl/common/log.h"

namespace minisgl {

DistributedHandles init_distributed(int64_t rank, int64_t size, const std::string& host, uint16_t port) {
  DistributedHandles h;

  c10d::TCPStoreOptions opts;
  opts.port = port;
  opts.isServer = (rank == 0);
  opts.numWorkers = static_cast<std::size_t>(size);
  opts.waitWorkers = true;
  auto store = c10::make_intrusive<c10d::TCPStore>(host, opts);

  h.cpu_comm = std::make_unique<CpuComm>(store, rank, size);

  if (size > 1) {
    // Separate PrefixStore namespace from CpuComm's own keys (same TCPStore, same reasoning as python's
    // `PrefixStore("nccl", store)` -- ProcessGroupNCCL's internal rendezvous keys must not collide with
    // CpuComm's barrier()/broadcast_* keys on the same underlying store).
    auto prefixed = c10::make_intrusive<c10d::PrefixStore>("nccl", store);
    auto pg_opts = c10::make_intrusive<c10d::ProcessGroupNCCL::Options>();
    auto pg = c10::make_intrusive<c10d::ProcessGroupNCCL>(prefixed, rank, size, pg_opts);
    h.nccl = std::make_unique<C10dImpl>(pg, size);
    MINISGL_INFO_RANK0("TP: ProcessGroupNCCL initialized, rank=", rank, " size=", size);
  }
  return h;
}

}  // namespace minisgl
