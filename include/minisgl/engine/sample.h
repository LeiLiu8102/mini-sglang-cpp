#pragma once
// python/minisgl/engine/sample.py::Sampler, GREEDY ONLY. Non-greedy (temperature/top_k/top_p via
// flashinfer.sampling's tvm-ffi module) is out of scope for Phase 5 (design.md §9): nothing in Phase 5's
// acceptance criteria exercises it, and it would need its own ABI-verification pass like kernels/fi_ops.h's
// plan/paged_run did. Every request routed here MUST have SamplingParams::is_greedy() -- callers check before
// calling sample(), matching the fact that this is the entire sampler, not a fast path with a fallback.
#include <ATen/ATen.h>

namespace minisgl {

class Sampler {
 public:
  // logits: [bs, vocab_size]. Returns [bs] int32 token ids, on the same device as logits.
  at::Tensor sample(const at::Tensor& logits) const { return logits.argmax(-1).to(at::kInt); }
};

}  // namespace minisgl
