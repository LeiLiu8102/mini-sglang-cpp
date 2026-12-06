#pragma once
// python/minisgl/distributed/impl.py::DistributedImpl, minus the "plugins stack" (design.md §3.6: a global,
// mutable plugin list has no benefit in C++ -- Context just holds one owned-elsewhere pointer, picked once at
// Engine construction time). Only C10dImpl (ProcessGroupNCCL) is implemented: NcclDirectImpl's symmetric-memory
// optimization is explicitly optional in design.md (§6.4, "可选优化") and its CUDA-graph-capture interaction was
// never validated (docs/spikes.md S6 only exercised C10dImpl) -- C10dImpl is also what Phase 7's CUDA Graph
// capture path already verified end-to-end, so it stays the only (and default) implementation here too.
#include <ATen/ATen.h>
#include <c10/util/intrusive_ptr.h>

namespace c10d {
class ProcessGroupNCCL;
}

namespace minisgl {

class DistributedImpl {
 public:
  virtual ~DistributedImpl() = default;
  // In-place sum-reduce across all TP ranks; returns the same tensor (python: returns `x` after the in-place
  // dist.all_reduce). A no-op when there is effectively one participant (callers only construct this when
  // tp_size > 1 -- see dist/init.h).
  virtual at::Tensor all_reduce(at::Tensor x) = 0;
  // Concatenates `x` from every rank along dim 0 (python: `all_gather_into_tensor`).
  virtual at::Tensor all_gather(const at::Tensor& x) = 0;
};

// c10d::ProcessGroupNCCL-backed implementation (docs/spikes.md S4/S6 validated this path, including CUDA Graph
// capture of the all-reduce). Constructed from an already-initialized process group (dist/init.h owns the
// TCPStore/PrefixStore/ProcessGroupNCCL lifetime; this class just wraps collective calls on it).
class C10dImpl final : public DistributedImpl {
 public:
  explicit C10dImpl(c10::intrusive_ptr<c10d::ProcessGroupNCCL> pg, int64_t tp_size);
  // Out-of-line, same reasoning as CpuComm's (cpu_comm.h): intrusive_ptr<ProcessGroupNCCL>'s destructor needs
  // the complete type, which this header does not pull in.
  ~C10dImpl() override;
  at::Tensor all_reduce(at::Tensor x) override;
  at::Tensor all_gather(const at::Tensor& x) override;

 private:
  c10::intrusive_ptr<c10d::ProcessGroupNCCL> pg_;
  int64_t tp_size_;
};

}  // namespace minisgl
