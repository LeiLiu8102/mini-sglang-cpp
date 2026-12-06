#pragma once
// python/minisgl/core.py Batch + Context, minus the global singleton (design.md §4.5: Context is passed
// explicitly, not fetched via a global). ForwardBatch is the GPU-side counterpart of the host-side Batch
// (minisgl::Batch, sched_core/req.h): same requests, plus the device tensors a forward pass needs.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>

#include <memory>
#include <vector>

#include "minisgl/attention/base.h"
#include "minisgl/dist/distributed.h"
#include "minisgl/dist/tp_info.h"
#include "minisgl/sched_core/req.h"

namespace minisgl {

class KVCachePool;
class MoeBackend;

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

  // Overlap scheduling only (design.md §6.3's input_tuple): when set (decode phase only), input_ids is left
  // UNDEFINED here -- Engine::forward_async gathers it from Engine::token_pool_gpu() using these (table_idx,
  // position) index tensors, on the compute stream, instead of the caller pre-filling input_ids on the meta
  // stream. This keeps the actual token VALUE read strictly ordered against the previous round's token WRITE
  // (both on the compute stream, python's _forward does the same, see scheduler.cpp's overlap_step), so the
  // only tensors that ever cross from the meta stream to the compute stream are these index tensors --
  // exactly what needs record_stream(), never the token values themselves.
  at::Tensor gather_rows, gather_cols;  // [bs] int64, device; undefined => input_ids is already populated

  bool is_prefill() const { return phase == Batch::Phase::Prefill; }
  bool is_decode() const { return phase == Batch::Phase::Decode; }
  size_t size() const { return reqs.size(); }
  size_t padded_size() const { return padded_reqs.size(); }

  // Overlap scheduling only (design.md §4.4): marks every tensor THIS CALL ALREADY HOLDS as read on
  // compute_stream, so the caching allocator does not reclaim it back to the scheduler's "meta" stream (where
  // it was allocated) the instant that stream is free, while a kernel on compute_stream may still be reading
  // it. Call this AFTER building positions/out_loc/gather_rows/gather_cols (on meta_stream_) and BEFORE
  // handing the batch to Engine::forward_async -- attn_metadata is deliberately excluded from that ordering:
  // Engine::forward_async builds it itself, already under a compute_stream guard (see engine.cpp's
  // run_forward/prepare_metadata), so it is never allocated on meta_stream_ in the first place and never
  // needs recordStream -- this call is a no-op for it today, kept only so a future metadata-prep path that
  // DOES move it earlier doesn't silently lose this protection.
  void record_stream(at::cuda::CUDAStream compute_stream) {
    if (gather_rows.defined()) {
      gather_rows.record_stream(compute_stream);
      gather_cols.record_stream(compute_stream);
    } else {
      input_ids.record_stream(compute_stream);
    }
    positions.record_stream(compute_stream);
    out_loc.record_stream(compute_stream);
    if (attn_metadata) attn_metadata->record_stream(compute_stream);
  }
};

// Dependencies a model/layer needs during forward(), passed explicitly (no global). `attn_backend`/`kv_cache` are
// not owned here; Engine owns them and outlives every Context it hands out.
struct Context {
  int64_t page_size = 1;
  AttnBackend* attn_backend = nullptr;
  KVCachePool* kv_cache = nullptr;
  ForwardBatch* batch = nullptr;  // the batch currently being forwarded; null outside forward()
  // design.md §4.5/Phase 8: TP rank/size and the collective-comm handle, passed explicitly (no global
  // get_tp_info()/DistributedCommunicator -- see dist/tp_info.h's header comment). `tp_comm` is null iff
  // tp.size == 1 (TP-aware layers skip all_reduce/all_gather entirely in that case, not just no-op through it).
  TpInfo tp;
  DistributedImpl* tp_comm = nullptr;
  // design.md §5.5/§9 Phase 9: null unless the model is MoE (Engine only constructs one when
  // model_cfg.is_moe(), mirroring python's Engine.__init__ -- `if config.model_config.is_moe: ...`).
  MoeBackend* moe_backend = nullptr;
};

}  // namespace minisgl
