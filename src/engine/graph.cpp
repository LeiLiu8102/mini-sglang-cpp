#include "minisgl/engine/graph.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>

#include "minisgl/attention/base.h"
#include "minisgl/common/check.h"
#include "minisgl/common/log.h"
#include "minisgl/core/context.h"
#include "minisgl/models/base.h"

namespace minisgl {

GraphCaptureBuffer GraphCaptureBuffer::init(int64_t max_bs, int64_t vocab_size, at::Device device) {
  GraphCaptureBuffer b;
  b.input_ids = at::zeros({max_bs}, at::TensorOptions().dtype(at::kInt).device(device));
  b.out_loc = at::zeros({max_bs}, at::TensorOptions().dtype(at::kLong).device(device));
  b.positions = at::zeros({max_bs}, at::TensorOptions().dtype(at::kInt).device(device));
  b.logits = at::empty({max_bs, vocab_size}, at::TensorOptions().dtype(at::kFloat).device(device));
  return b;
}

void GraphCaptureBuffer::set_batch(ForwardBatch& batch, int64_t padded_size) const {
  batch.input_ids = input_ids.slice(0, 0, padded_size);
  batch.out_loc = out_loc.slice(0, 0, padded_size);
  batch.positions = positions.slice(0, 0, padded_size);
}

void GraphCaptureBuffer::copy_from(const ForwardBatch& batch, int64_t padded_size) const {
  input_ids.slice(0, 0, padded_size).copy_(batch.input_ids);
  out_loc.slice(0, 0, padded_size).copy_(batch.out_loc.to(at::kLong));
  positions.slice(0, 0, padded_size).copy_(batch.positions);
}

GraphRunner::GraphRunner(at::cuda::CUDAStream stream, at::Device device, LLMModel& model, Context& capture_ctx,
                         std::vector<int64_t> bs_list, int64_t max_seq_len, int64_t vocab_size, ReqPtr dummy_req)
    : ctx_(&capture_ctx), dummy_req_(std::move(dummy_req)), stream_(stream), device_(device) {
  std::sort(bs_list.begin(), bs_list.end());
  graph_bs_list_ = bs_list;
  max_graph_bs_ = bs_list.empty() ? 0 : bs_list.back();
  if (max_graph_bs_ == 0) {
    MINISGL_INFO_RANK0("CUDA graph is disabled.");
    return;
  }

  ctx_->attn_backend->init_capture_graph(max_seq_len, graph_bs_list_);
  buffer_ = std::make_unique<GraphCaptureBuffer>(GraphCaptureBuffer::init(max_graph_bs_, vocab_size, device_));

  capture_graphs(max_seq_len, vocab_size, model);
}

void GraphRunner::capture_graphs(int64_t /*max_seq_len*/, int64_t /*vocab_size*/, LLMModel& model) {
  MINISGL_INFO_RANK0("Start capturing CUDA graphs with sizes: ", [&] {
    std::string s;
    for (auto bs : graph_bs_list_) s += std::to_string(bs) + " ";
    return s;
  }());

  at::cuda::CUDAStreamGuard stream_guard(stream_);
  c10::cuda::device_synchronize();

  // Largest batch size first (python's `sorted(..., reverse=True)`): the first capture establishes the
  // shared memory pool every subsequent (smaller) capture reuses, which only works if the first capture's
  // pool is large enough to cover all of them.
  std::optional<c10::MempoolId_t> pool;
  for (auto it = graph_bs_list_.rbegin(); it != graph_bs_list_.rend(); ++it) {
    const int64_t bs = *it;
    MINISGL_INFO_RANK0("Capturing CUDA graph for bs=", bs);

    ForwardBatch batch;
    batch.phase = Batch::Phase::Decode;
    batch.reqs = batch.padded_reqs = std::vector<ReqPtr>(static_cast<size_t>(bs), dummy_req_);
    ctx_->attn_backend->prepare_for_capture(batch);
    buffer_->set_batch(batch, bs);
    ctx_->batch = &batch;

    // Warmup (uncaptured) pass: lets any lazy one-time allocation (e.g. a kernel's internal workspace) happen
    // OUTSIDE the graph -- CUDA graphs cannot capture cudaMalloc calls that later get freed mid-replay.
    buffer_->logits.slice(0, 0, bs).copy_(model.forward(*ctx_));

    auto graph = std::make_unique<at::cuda::CUDAGraph>();
    {
      c10::MempoolId_t mempool = pool ? *pool : at::cuda::graph_pool_handle();
      graph->capture_begin(mempool);
      buffer_->logits.slice(0, 0, bs).copy_(model.forward(*ctx_));
      graph->capture_end();
    }
    if (!pool) pool = graph->pool();
    graph_map_[bs] = std::move(graph);
  }
}

bool GraphRunner::can_use_cuda_graph(const ForwardBatch& batch) const {
  return batch.is_decode() && max_graph_bs_ > 0 && static_cast<int64_t>(batch.size()) <= max_graph_bs_;
}

void GraphRunner::pad_batch(ForwardBatch& batch) {
  if (!can_use_cuda_graph(batch)) {
    batch.padded_reqs = batch.reqs;
    return;
  }
  const int64_t size = static_cast<int64_t>(batch.size());
  const int64_t padded = *std::find_if(graph_bs_list_.begin(), graph_bs_list_.end(), [&](int64_t bs) { return bs >= size; });
  batch.padded_reqs = batch.reqs;
  batch.padded_reqs.resize(static_cast<size_t>(padded), dummy_req_);
}

at::Tensor GraphRunner::replay(ForwardBatch& batch) {
  MINISGL_CHECK(can_use_cuda_graph(batch), "GraphRunner::replay called on a non-decode or oversized batch");
  const int64_t padded_size = static_cast<int64_t>(batch.padded_size());
  auto it = graph_map_.find(padded_size);
  MINISGL_CHECK(it != graph_map_.end(), "GraphRunner::replay: no captured graph for padded bs=", padded_size);
  // Caller must have already run attn_backend->prepare_metadata(batch) on this (already-padded) batch --
  // prepare_for_replay below reads that metadata and copies its values into the graph's fixed buffers
  // (python's GraphRunner.replay: `self.attn_backend.prepare_for_replay(batch)`, called AFTER
  // Scheduler._prepare_batch's unconditional prepare_metadata(), never skipped even when a graph will run).
  buffer_->copy_from(batch, padded_size);
  ctx_->attn_backend->prepare_for_replay(batch);
  ctx_->batch = &batch;
  it->second->replay();
  return buffer_->logits.slice(0, 0, static_cast<int64_t>(batch.size()));
}

void GraphRunner::destroy() { graph_map_.clear(); }

}  // namespace minisgl
