#pragma once
// python/minisgl/scheduler/io.py's `tp_cpu_group.barrier()/.broadcast()` calls + engine.py's
// `torch.distributed.all_reduce(..., op=MIN)` memory sync, abstracted behind one small interface (design.md
// §6.3: "把它抽象成 CpuComm 接口"). Backed by c10d::TCPStore (design.md §3.6/docs/spikes.md S4: libtorch's
// ProcessGroupGloo needs <gloo/*.h>, which the pip wheel does not ship -- TCPStore's small set/get/add/wait
// primitives are enough to build barrier/broadcast/min-reduce without it).
#include <c10/util/intrusive_ptr.h>

#include <cstdint>
#include <string>
#include <vector>

namespace c10d {
class TCPStore;
}

namespace minisgl {

class CpuComm {
 public:
  CpuComm(c10::intrusive_ptr<c10d::TCPStore> store, int64_t rank, int64_t size);
  // Out-of-line (defined in cpu_comm.cpp, where c10d::TCPStore is a complete type): intrusive_ptr<TCPStore>'s
  // destructor needs the complete type, which this header deliberately does not include (TCPStore.hpp pulls
  // in a lot for something only cpu_comm.cpp needs) -- any TU that only sees this forward declaration and
  // lets a CpuComm/unique_ptr<CpuComm> destruct would otherwise fail to compile.
  ~CpuComm();

  // Blocks until every rank has called barrier() with the same (implicit, monotonically increasing) sequence
  // number -- python's `tp_cpu_group.barrier().wait()`.
  void barrier();
  // Rank `root` provides `value`; every rank (including root) returns it. Used for the scheduler's "how many
  // raw messages did rank0 just forward" broadcast (design.md §6.3) and NCCL unique-id distribution's int64
  // framing is not needed here -- see broadcast_bytes for the id itself.
  int64_t broadcast_i64(int64_t root, int64_t value);
  // Same, for an arbitrary byte string (used to distribute the 128-byte NCCL unique id, design.md §6.4).
  std::vector<uint8_t> broadcast_bytes(int64_t root, const std::vector<uint8_t>& value);
  // MIN-reduce across all ranks (python's `all_reduce(..., op=ReduceOp.MIN)`, used twice via the "negate for
  // max" trick by callers that want both min and max -- see dist/memory.h).
  int64_t all_reduce_min_i64(int64_t value);

  int64_t rank() const { return rank_; }
  int64_t size() const { return size_; }

 private:
  std::string next_key(const char* prefix);

  c10::intrusive_ptr<c10d::TCPStore> store_;
  int64_t rank_, size_;
  int64_t seq_ = 0;  // monotonically increasing suffix so repeated calls don't reuse a key (design.md §6.3)
};

}  // namespace minisgl
