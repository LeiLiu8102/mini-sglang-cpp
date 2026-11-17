#pragma once
// python/minisgl/core.py Batch + Context, minus the global singleton (design.md §4.5: Context is passed
// explicitly, not fetched via a global). ForwardBatch is the GPU-side counterpart of the host-side Batch
// (minisgl::Batch, sched_core/req.h): same requests, plus the device tensors a forward pass needs.
#include <ATen/ATen.h>

#include <memory>
#include <vector>

#include "minisgl/attention/base.h"
#include "minisgl/sched_core/req.h"

namespace minisgl {

class KVCachePool;

// One forward pass' worth of GPU-side state. Built by the engine from a (host) Batch right before calling the
// model; owns its AttnMetadata for exactly this pass (unique_ptr: no sharing, no outliving the pass).
struct ForwardBatch {
  std::vector<ReqPtr> reqs;        // == Batch::reqs (not padded)
  std::vector<ReqPtr> padded_reqs;  // == reqs unless CUDA-graph padded (Phase 7); defaults to reqs
  Batch::Phase phase;

  at::Tensor input_ids;    // [T] int32, device
  at::Tensor positions;    // [T] int32, device
  at::Tensor out_loc;      // [T] int64, device: KV pool slot each token writes to
  std::unique_ptr<AttnMetadata> attn_metadata;

  bool is_prefill() const { return phase == Batch::Phase::Prefill; }
  bool is_decode() const { return phase == Batch::Phase::Decode; }
  size_t size() const { return reqs.size(); }
  size_t padded_size() const { return padded_reqs.size(); }
};

// Dependencies a model/layer needs during forward(), passed explicitly (no global). `attn_backend`/`kv_cache` are
// not owned here; Engine owns them and outlives every Context it hands out.
struct Context {
  int64_t page_size = 1;
  AttnBackend* attn_backend = nullptr;
  KVCachePool* kv_cache = nullptr;
  ForwardBatch* batch = nullptr;  // the batch currently being forwarded; null outside forward()
};

}  // namespace minisgl
