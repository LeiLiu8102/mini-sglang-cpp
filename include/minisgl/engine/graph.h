#pragma once
// python/minisgl/engine/graph.py::GraphRunner, minus the free-memory-based auto bs selection
// (_determine_cuda_graph_bs): the bs list is an explicit EngineConfig field here (design.md Phase 7 doesn't
// require auto-tuning, and guessing a memory threshold needs real hardware numbers this port cannot derive
// without a tuning pass -- an explicit list keeps the behavior predictable and testable).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "minisgl/sched_core/req.h"

namespace minisgl {

class AttnBackend;
class LLMModel;
class KVCachePool;
struct Context;
struct ForwardBatch;

// Fixed-size staging buffers a captured graph reads from. The graph bakes in these tensors' ADDRESSES at
// capture time, so every replay must write new data into this SAME memory rather than hand the graph a new
// tensor (python's GraphCaptureBuffer).
struct GraphCaptureBuffer {
  at::Tensor input_ids, out_loc, positions;  // [max_bs] int32/int64, device
  at::Tensor logits;                         // [max_bs, vocab_size] float32, device

  static GraphCaptureBuffer init(int64_t max_bs, int64_t vocab_size, at::Device device);
  // CAPTURE time only (python's set_batch): points batch.{input_ids,out_loc,positions} at VIEWS into this
  // buffer's [0, padded_size) prefix -- no copy, since during capture there is nothing meaningful to copy
  // FROM yet (the dummy batch's content doesn't matter, only that the graph's traced kernels read from
  // these addresses).
  void set_batch(ForwardBatch& batch, int64_t padded_size) const;
  // REPLAY time only (python's copy_from): copies the real (already-computed) batch's
  // input_ids/out_loc/positions INTO this buffer's [0, padded_size) prefix. Does NOT touch batch's own
  // tensors -- the graph already reads from the buffer by address, so there is nothing left to rebind.
  void copy_from(const ForwardBatch& batch, int64_t padded_size) const;
};

// One CUDA graph per decode batch size in `bs_list`. Decode-only (python's can_use_cuda_graph requires
// batch.is_decode): prefill shapes vary too much per-request to make a fixed-size graph worthwhile.
class GraphRunner {
 public:
  // `bs_list` empty => graphs disabled (every call becomes a no-op / can_use_cuda_graph always false).
  // `dummy_req`: a zero-output Req reserved at table row `dummy_table_idx`, used to pad a real batch up to
  // one of `bs_list`'s sizes (python's self.dummy_req, table_idx = max_running_req). `capture_ctx` must
  // already have attn_backend/kv_cache/page_size set (everything but `batch`, which GraphRunner owns for
  // the duration of capture/replay) -- reused directly rather than rebuilt, so it stays byte-identical to
  // what the Engine's real forward passes use.
  GraphRunner(at::cuda::CUDAStream stream, at::Device device, LLMModel& model, Context& capture_ctx,
             std::vector<int64_t> bs_list, int64_t max_seq_len, int64_t vocab_size, ReqPtr dummy_req);

  bool can_use_cuda_graph(const ForwardBatch& batch) const;
  // Pads `batch.padded_reqs` with copies of dummy_req up to the smallest capturable size >= batch.size()
  // (python's pad_batch); a no-op if can_use_cuda_graph(batch) is false.
  void pad_batch(ForwardBatch& batch);
  // Replays the graph for batch.padded_size(); caller must have already called pad_batch() and
  // can_use_cuda_graph() must be true. Returns the (unpadded) batch.size() rows of logits.
  at::Tensor replay(ForwardBatch& batch);

  // Must be called before the owning Engine tears down any NCCL communicator (design.md §4.4's "destroy
  // graphs before NCCL" ordering rule) -- idempotent.
  void destroy();

 private:
  void capture_graphs(int64_t max_seq_len, int64_t vocab_size, LLMModel& model);

  Context* ctx_;  // not owned; Engine's own Context, reused for capture and replay
  int64_t max_graph_bs_ = 0;
  std::vector<int64_t> graph_bs_list_;
  ReqPtr dummy_req_;
  at::cuda::CUDAStream stream_;
  at::Device device_;
  std::unique_ptr<GraphCaptureBuffer> buffer_;
  std::map<int64_t, std::unique_ptr<at::cuda::CUDAGraph>> graph_map_;
};

}  // namespace minisgl
