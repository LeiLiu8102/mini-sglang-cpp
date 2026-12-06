#pragma once
// python/minisgl/engine/engine.py::Engine._init_communication, minus the use_pynccl branch (design.md §6.4:
// only C10dImpl/ProcessGroupNCCL is implemented, so there is exactly one init path, not two). Creates ONE
// TCPStore (rank 0 is the server) that backs BOTH the NCCL process group (for all_reduce/all_gather on GPU
// tensors) and CpuComm (for the scheduler's message-count broadcast, design.md §6.3). docs/spikes.md S4
// validated this exact TCPStore+ProcessGroupNCCL combination; its NCCL-header-version trap (pip nvidia-nccl
// headers must come before /usr/include/nccl.h) is handled once, centrally, by cmake/Torch.cmake's
// minisgl_torch target -- nothing in this file re-does that.
#include <cstdint>
#include <memory>

#include "minisgl/dist/cpu_comm.h"
#include "minisgl/dist/distributed.h"

namespace minisgl {

struct DistributedHandles {
  std::unique_ptr<CpuComm> cpu_comm;       // always set, even when tp_size == 1 (barrier()/broadcast_* are no-ops there)
  std::unique_ptr<DistributedImpl> nccl;   // null iff tp_size == 1 (no collective is ever needed)
};

// `rank`/`size` identify this process in the TP group; `host`/`port` is the TCPStore rendezvous address every
// rank must agree on (design.md §6.2's launcher passes the same one to every spawned rank, mirroring python's
// single `distributed_addr` property). Blocks until all `size` ranks have connected to the store (python's
// `init_process_group`'s implicit rendezvous barrier) -- callers should expect this to hang, not fail fast, if
// a peer never starts (design.md §11 R3: diagnosing that is the launcher's/L5 harness's job, not this call's).
DistributedHandles init_distributed(int64_t rank, int64_t size, const std::string& host, uint16_t port);

}  // namespace minisgl
