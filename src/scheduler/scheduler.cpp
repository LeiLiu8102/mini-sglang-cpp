#include "minisgl/scheduler/scheduler.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "minisgl/common/env.h"

namespace minisgl {

namespace {
at::Tensor to_device_i32(const std::vector<int32_t>& v, at::Device device) {
  auto host = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
  std::copy(v.begin(), v.end(), host.data_ptr<int32_t>());
  return host.to(device, /*non_blocking=*/true);
}
at::Tensor to_device_i64(const std::vector<int64_t>& v, at::Device device) {
  auto host = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kLong).pinned_memory(true));
  std::copy(v.begin(), v.end(), host.data_ptr<int64_t>());
  return host.to(device, /*non_blocking=*/true);
}
// SchedConfig::max_seq_len must agree with what Engine actually allocated (Engine::max_seq_len(), itself
// min(model's rope max_position, pool capacity) -- see engine.cpp) or SchedulerCore's own admission check
// (core.cpp's "max_seq_len exceeds the KV pool capacity" MINISGL_CHECK) fires spuriously. 0 means "use
// Engine's value" (the common case, mirrors Python EngineConfig.max_seq_len_override=None).
SchedConfig resolve_max_seq_len(SchedConfig cfg, const Engine& engine) {
  if (cfg.max_seq_len == 0) cfg.max_seq_len = engine.max_seq_len();
  return cfg;
}
}  // namespace

Scheduler::Scheduler(EngineConfig engine_cfg, SchedConfig sched_cfg, bool overlap)
    : engine_cfg_(engine_cfg), engine_(engine_cfg_), core_(resolve_max_seq_len(sched_cfg, engine_)), overlap_(overlap) {
  if (overlap_) {
    meta_stream_ = c10::cuda::getStreamFromPool(/*isHighPriority=*/false, engine_.device().index());
    // python's Scheduler.__init__: `torch.cuda.set_stream(self.stream)` -- makes this the ambient stream for
    // every tensor this thread builds for the rest of its life (design.md §4.4's meta_stream_), so
    // overlap_step()'s batch-building code below needs no explicit guard of its own.
    c10::cuda::setCurrentCUDAStream(*meta_stream_);
  }
}

// python _prepare_batch's GPU-side half: SchedulerCore::schedule_next_batch already updated the CPU PageTable
// (CacheManager::allocate_paged -- new rows for any request that grew past its last allocated page); this
// copies exactly those rows' [0, device_len) prefix to the Engine's GPU page_table_tokens_ mirror. Python does
// the equivalent with `self.engine.page_table[input_mapping] = ...` scatter writes built from host tensors;
// here it's a per-request host->device slice copy, simpler because SchedulerCore's PageTable is already a flat
// CPU array to index into directly (no mapping tensor construction needed).
void Scheduler::sync_page_table_rows_to_device(const Batch& batch) {
  const PageTable& pt = core_.page_table();
  at::Tensor& device_pt = engine_.page_table_tokens();
  for (const auto& req : batch.reqs) {
    const int64_t n = req->device_len;
    if (n == 0) continue;
    std::vector<int32_t> row(pt.row(req->table_idx), pt.row(req->table_idx) + n);
    device_pt.index_put_({req->table_idx, at::indexing::Slice(0, n)}, to_device_i32(row, engine_.device()));
  }
}

std::vector<Detokenize> Scheduler::step() {
  std::optional<Batch> batch = core_.schedule_next_batch();
  if (!batch) return {};

  sync_page_table_rows_to_device(*batch);

  ForwardBatch fb;
  fb.reqs = batch->reqs;
  fb.phase = batch->phase;
  // python's Scheduler._prepare_batch: pad_batch() runs BEFORE positions/input_ids/out_loc are built, and
  // those are built from padded_reqs (not reqs) -- the padding rows need real entries too, or the extra
  // rows a captured graph expects would read uninitialized/stale buffer contents.
  engine_.pad_batch(fb);

  const PageTable& pt = core_.page_table();
  std::vector<int32_t> pos_vec, ext_ids;
  std::vector<int64_t> out_loc_vec;
  for (const auto& req : fb.padded_reqs) {
    if (req->uid == Engine::kDummyReqUid) {
      // The dummy row's CPU-side PageTable row is never written (sched_core reserves it but no real
      // request ever occupies it), so its KV write must go to the Engine's reserved dummy page instead of
      // reading that always-zero row -- see engine.h's dummy_out_loc() comment.
      pos_vec.push_back(0);
      ext_ids.push_back(0);
      out_loc_vec.push_back(engine_.dummy_out_loc());
      continue;
    }
    for (int64_t p = req->cached_len; p < req->device_len; ++p) {
      pos_vec.push_back(static_cast<int32_t>(p));
      ext_ids.push_back(req->input_ids[static_cast<size_t>(p)]);
      out_loc_vec.push_back(pt.at(req->table_idx, p));
    }
  }
  fb.positions = to_device_i32(pos_vec, engine_.device());
  fb.input_ids = to_device_i32(ext_ids, engine_.device());
  fb.out_loc = at::tensor(out_loc_vec, at::TensorOptions().dtype(at::kLong)).to(engine_.device());

  at::Tensor next_tokens_cpu = engine_.forward_and_sample(fb);
  core_.complete_batch(*batch);

  std::vector<Sampled> sampled;
  sampled.reserve(batch->reqs.size());
  const int32_t* tok = next_tokens_cpu.data_ptr<int32_t>();
  for (size_t i = 0; i < batch->reqs.size(); ++i) sampled.push_back({batch->reqs[i]->uid, static_cast<TokenId>(tok[i])});

  std::vector<Detokenize> reply = core_.process_results(*batch, sampled);
  maybe_check_tp_state_consistency();
  return reply;
}

// design.md §9 Phase 8: opt-in (env var, default off -- an all_reduce every step has a real cost, see §6.3's
// TCPStore-barrier latency note) cross-rank check that every TP rank's scheduling state is IDENTICAL. Mismatch
// means some step along the way broke the "every rank makes the same decision from the same inputs" invariant
// (design.md §1.2/§8.3) -- there is no way to recover a desynced TP group, so this aborts the WHOLE process
// (MINISGL_CHECK) rather than logging and continuing: a silent divergence here would otherwise surface much
// later as a hang or wrong output, far from its actual cause.
void Scheduler::maybe_check_tp_state_consistency() {
  if (engine_.tp().size == 1) return;
  const int64_t every_n = env::get_int("TP_CHECK_EVERY_N", 0);
  if (every_n <= 0) return;
  if (++step_count_ % every_n != 0) return;

  const int64_t local_hash = core_.state_hash();
  // all_reduce_min_i64 is the only cross-rank primitive CpuComm exposes (design.md §6.3's CpuComm interface);
  // reused here as an equality check rather than adding a dedicated "gather and compare" primitive: every
  // rank already has `local_hash`, so MIN(local_hash) == local_hash on every rank iff all ranks agree. (A
  // CpuComm "equal" primitive would be clearer but is not part of the agreed interface from §6.3 -- see
  // docs/design.md's Phase 8 completion note.)
  const int64_t min_hash = engine_.cpu_comm().all_reduce_min_i64(local_hash);
  MINISGL_CHECK(min_hash == local_hash, "TP state hash mismatch at step ", step_count_, ": rank ", engine_.tp().rank,
                " has ", local_hash, ", group min is ", min_hash,
                " -- scheduling has desynced across TP ranks (design.md §11 risk R3)");
}

namespace {
// python's Tuple[token_mapping, positions] built from a decode batch's padded_reqs (design.md §6.3's
// input_tuple/_make_input_tuple): one (table_idx, cached_len) pair per row. Since a decode request's
// extend_len is always exactly 1 (schedule_next_batch only admits requests with remain_len > 0, advanced one
// token per step) there is no inner per-row loop here unlike step()'s prefill construction -- every row
// contributes exactly one position, which simplifies to cached_len itself (the single token position being
// extended into). The dummy row (table_idx == max_running_req, cached_len == 0 by construction) happens to
// fall out of the SAME formula: gather_col 0 of its row is never written by any real request (token_pool_gpu_
// starts zeroed and the dummy row is never a real request's table_idx), reproducing step()'s `ext_ids.push_
// back(0)` without a special case.
struct DecodeIndices {
  std::vector<int32_t> pos_vec;
  std::vector<int64_t> out_loc_vec, gather_rows_vec, gather_cols_vec;
};
DecodeIndices build_decode_indices(const std::vector<ReqPtr>& padded_reqs, const PageTable& pt, int64_t dummy_out_loc) {
  DecodeIndices idx;
  const size_t n = padded_reqs.size();
  idx.pos_vec.reserve(n);
  idx.out_loc_vec.reserve(n);
  idx.gather_rows_vec.reserve(n);
  idx.gather_cols_vec.reserve(n);
  for (const auto& req : padded_reqs) {
    idx.pos_vec.push_back(static_cast<int32_t>(req->cached_len));
    idx.gather_rows_vec.push_back(req->table_idx);
    idx.gather_cols_vec.push_back(req->cached_len);
    idx.out_loc_vec.push_back(req->uid == Engine::kDummyReqUid ? dummy_out_loc : pt.at(req->table_idx, req->cached_len));
  }
  return idx;
}
}  // namespace

std::vector<Detokenize> Scheduler::overlap_step() {
  MINISGL_CHECK(overlap_, "Scheduler::overlap_step called on a Scheduler constructed with overlap=false");

  std::optional<Batch> batch = core_.schedule_next_batch();
  std::optional<PendingOverlapData> launched;

  if (batch) {
    sync_page_table_rows_to_device(*batch);

    ForwardBatch fb;
    fb.reqs = batch->reqs;
    fb.phase = batch->phase;
    engine_.pad_batch(fb);

    const PageTable& pt = core_.page_table();
    if (fb.is_decode()) {
      // Decode's input token for this step is the one THIS SAME engine sampled last round, which at this
      // point exists only in Engine::token_pool_gpu() -- the whole point of overlap scheduling is to read
      // it there (on the compute stream, ordered after last round's write by program order on that one
      // stream) instead of waiting for last round's copy_done and going through the host (design.md §6.3).
      DecodeIndices idx = build_decode_indices(fb.padded_reqs, pt, engine_.dummy_out_loc());
      fb.positions = to_device_i32(idx.pos_vec, engine_.device());
      fb.out_loc = to_device_i64(idx.out_loc_vec, engine_.device());
      fb.gather_rows = to_device_i64(idx.gather_rows_vec, engine_.device());
      fb.gather_cols = to_device_i64(idx.gather_cols_vec, engine_.device());
    } else {
      // Prefill tokens are already fully known on the host the moment a UserMsg arrives -- nothing here
      // depends on a value a previous GPU step produced, so there is no sync point to remove and no reason
      // to route this through token_pool_gpu_. Built exactly like step()'s (already-verified) path.
      std::vector<int32_t> pos_vec, ext_ids;
      std::vector<int64_t> out_loc_vec;
      for (const auto& req : fb.padded_reqs) {
        if (req->uid == Engine::kDummyReqUid) {
          pos_vec.push_back(0);
          ext_ids.push_back(0);
          out_loc_vec.push_back(engine_.dummy_out_loc());
          continue;
        }
        for (int64_t p = req->cached_len; p < req->device_len; ++p) {
          pos_vec.push_back(static_cast<int32_t>(p));
          ext_ids.push_back(req->input_ids[static_cast<size_t>(p)]);
          out_loc_vec.push_back(pt.at(req->table_idx, p));
        }
      }
      fb.positions = to_device_i32(pos_vec, engine_.device());
      fb.input_ids = to_device_i32(ext_ids, engine_.device());
      fb.out_loc = to_device_i64(out_loc_vec, engine_.device());
    }

    // engine_stream.wait_stream(meta_stream_) (design.md §4.4): everything fb holds was just built on
    // meta_stream_ above (the ambient stream this constructor set); the compute stream must not start
    // reading it before those writes are enqueued-complete from its own perspective.
    at::cuda::CUDAEvent meta_ready;
    meta_ready.record(*meta_stream_);
    meta_ready.block(engine_.compute_stream());
    // The allocator tracks "last used on" per allocation by the stream active when record_stream() is
    // called, not by the stream that allocated it -- call this on the compute stream, now that the kernels
    // about to read fb's tensors are the next thing enqueued there, so it cannot be reclaimed back on
    // meta_stream_ the moment this function returns and meta_stream_ moves on to building the NEXT batch.
    fb.record_stream(engine_.compute_stream());

    Engine::AsyncForwardResult result = engine_.forward_async(fb);
    core_.complete_batch(*batch);
    launched = PendingOverlapData{std::move(*batch), std::move(fb), std::move(result)};
  }

  std::vector<Detokenize> reply;
  if (pending_overlap_) {
    PendingOverlapData& last = *pending_overlap_;
    // python's `copy_done.synchronize()`: block until last round's D2H copy (queued at the end of its
    // forward_async call) is actually complete -- next_tokens_cpu is undefined to read before this.
    last.result.copy_done.synchronize();
    std::vector<Sampled> sampled;
    sampled.reserve(last.batch.reqs.size());
    const int32_t* tok = last.result.next_tokens_cpu.data_ptr<int32_t>();
    for (size_t i = 0; i < last.batch.reqs.size(); ++i) sampled.push_back({last.batch.reqs[i]->uid, static_cast<TokenId>(tok[i])});
    reply = core_.process_results(last.batch, sampled);
  }

  // last's tensors (and its record_stream() calls' effect) are only safe to let go of now: everything the
  // compute stream needed to read from them was enqueued before this point, and this function's caller
  // cannot invoke overlap_step() again (enqueuing more compute-stream work) until this call returns.
  pending_overlap_ = std::move(launched);
  maybe_check_tp_state_consistency();
  return reply;
}

}  // namespace minisgl
