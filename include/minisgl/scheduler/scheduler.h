#pragma once
// python/minisgl/scheduler/scheduler.py::Scheduler. Has BOTH normal_loop (step()) and overlap_loop
// (overlap_step(), design.md §6.3/§4.4, Phase 7) -- glues the already-ported SchedulerCore (sched_core/core.h,
// pure host logic) to the Engine (one GPU forward+sample per step). IPC-agnostic on purpose: both step
// functions take already-decoded BackendMsg-equivalents and return Detokenize replies, so they are testable
// without ZMQ; the scheduler executable (apps/) is a thin loop around this that does the actual socket recv/send.
#include <cstdint>
#include <optional>
#include <vector>

#include "minisgl/engine/engine.h"
#include "minisgl/sched_core/core.h"

namespace minisgl {

class Scheduler {
 public:
  // overlap=true switches the WHOLE scheduler onto the overlap_step() path (python's run_forever branching
  // on ENV.DISABLE_OVERLAP_SCHEDULING): it dedicates a "meta" stream (see meta_stream_) as this thread's
  // ambient CUDA stream for the rest of its lifetime, so every tensor step()'s normal_loop sibling builds
  // inline now lands on meta_stream_ instead of the default stream -- harmless when overlap=false, which
  // leaves the ambient stream untouched and only ever calls step().
  Scheduler(EngineConfig engine_cfg, SchedConfig sched_cfg, bool overlap = false);

  // python Scheduler._process_one_msg's UserMsg/AbortBackendMsg cases (ExitMsg/BatchBackendMsg are the IPC
  // loop's job, not this class's -- they don't touch scheduling state).
  bool on_user_msg(int64_t uid, std::vector<TokenId> input_ids, SamplingParams sp) {
    return core_.on_user_msg(uid, std::move(input_ids), sp);
  }
  void on_abort(int64_t uid) { core_.on_abort(uid); }

  // design.md Phase 8 §6.3: the scheduler executable (apps/minisgl_scheduler.cpp) needs these to implement
  // the TP-aware message-receive protocol (rank0 PULL+PUB / rank>0 SUB, CpuComm message-count broadcast) --
  // Scheduler itself stays IPC-agnostic (this file's header comment), it just forwards the Engine's already-
  // initialized TP handles instead of making the app re-derive or re-init them.
  CpuComm& cpu_comm() { return engine_.cpu_comm(); }
  const TpInfo& tp() const { return engine_.tp(); }

  bool runnable() const { return core_.runnable(); }
  // overlap_step() has one more reason not to block on new messages than step() does: a previous iteration's
  // GPU work may still be in flight with nothing left to schedule this round (python's overlap_loop:
  // `blocking = not (last_data is not None or prefill.runnable or decode.runnable)`).
  bool overlap_runnable() const { return core_.runnable() || pending_overlap_.has_value(); }

  // One normal_loop iteration's compute step: schedule_next_batch -> sync page table to GPU -> build
  // ForwardBatch -> Engine::forward_and_sample -> SchedulerCore::complete_batch/process_results. Returns empty
  // if there was nothing runnable (caller should block on new messages in that case, exactly like Python's
  // `blocking = not (prefill.runnable or decode.runnable)`).
  std::vector<Detokenize> step();

  // One overlap_loop iteration (design.md §6.3): schedules/builds/launches THIS round's batch
  // asynchronously on engine_.compute_stream() (nothing here blocks on it), then -- while that's in
  // flight -- synchronizes and processes the PREVIOUS round's already-computed result. Must not be mixed
  // with step() calls on the same Scheduler (the ambient stream and pending_overlap_ state assume every
  // call is overlap_step()).
  std::vector<Detokenize> overlap_step();

 private:
  void sync_page_table_rows_to_device(const Batch& batch);
  // design.md §9 Phase 8's debug-mode cross-rank consistency check: every `MINISGL_TP_CHECK_EVERY_N` steps
  // (env var, default 0 = disabled; see common/env.h), all_reduce-compares every rank's SchedulerCore::
  // state_hash() and MINISGL_CHECK-aborts the WHOLE process (not just logs) on any divergence. A no-op when
  // tp().size == 1 (nothing to compare against) regardless of the env var.
  void maybe_check_tp_state_consistency();

  EngineConfig engine_cfg_;
  Engine engine_;
  SchedulerCore core_;
  bool overlap_;
  int64_t step_count_ = 0;
  // Only set when overlap_ is true: the scheduler's own stream for preparing a batch's metadata, kept
  // separate from engine_.compute_stream() so building round t+1's batch can be enqueued while round t's
  // forward+sample is still running (design.md §4.4's dual-stream plan).
  std::optional<at::cuda::CUDAStream> meta_stream_;

  // The one batch overlap_step() is allowed to run "behind" (design.md's ForwardData): its GPU work was
  // launched on a previous call and is processed (copy_done synchronized, results turned into replies) at
  // the START of the NEXT call, one full iteration later. fb is kept alive alongside it purely so nothing
  // it holds is destroyed before engine_.compute_stream() is done reading it -- record_stream() (called
  // when fb was built) only stops the ALLOCATOR from reusing its tensors early, it does not extend any
  // C++ object's lifetime.
  struct PendingOverlapData {
    Batch batch;
    ForwardBatch fb;
    Engine::AsyncForwardResult result;
  };
  std::optional<PendingOverlapData> pending_overlap_;
};

}  // namespace minisgl
