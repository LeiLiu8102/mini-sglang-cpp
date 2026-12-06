#include "minisgl/dist/distributed.h"

#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>

namespace minisgl {

C10dImpl::C10dImpl(c10::intrusive_ptr<c10d::ProcessGroupNCCL> pg, int64_t tp_size) : pg_(std::move(pg)), tp_size_(tp_size) {}

C10dImpl::~C10dImpl() = default;

at::Tensor C10dImpl::all_reduce(at::Tensor x) {
  if (tp_size_ == 1) return x;
  std::vector<at::Tensor> v{x};
  pg_->allreduce(v)->wait();
  return x;
}

at::Tensor C10dImpl::all_gather(const at::Tensor& x) {
  if (tp_size_ == 1) return x;
  auto shape = x.sizes().vec();
  shape[0] *= tp_size_;
  at::Tensor out = at::empty(shape, x.options());
  pg_->all_gather_single(out, const_cast<at::Tensor&>(x))->wait();
  return out;
}

}  // namespace minisgl
