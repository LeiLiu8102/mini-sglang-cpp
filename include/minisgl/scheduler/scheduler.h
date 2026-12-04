#pragma once
// python/minisgl/scheduler/scheduler.py::Scheduler, normal_loop ONLY (design.md §9 Phase 5: "先 normal_loop，
// 不 overlap" -- overlap_loop is Phase 7). Glues the already-ported SchedulerCore (sched_core/core.h, pure host
// logic) to the Engine (one GPU forward+sample per step). IPC-agnostic on purpose: step() takes already-decoded
// BackendMsg-equivalents and returns Detokenize replies, so it is testable without ZMQ; the scheduler
// executable (apps/, not yet written) is a thin loop around this that does the actual socket recv/send.
#include <cstdint>
#include <vector>

#include "minisgl/engine/engine.h"
#include "minisgl/sched_core/core.h"

namespace minisgl {

class Scheduler {
 public:
  Scheduler(EngineConfig engine_cfg, SchedConfig sched_cfg);

  // python Scheduler._process_one_msg's UserMsg/AbortBackendMsg cases (ExitMsg/BatchBackendMsg are the IPC
  // loop's job, not this class's -- they don't touch scheduling state).
  bool on_user_msg(int64_t uid, std::vector<TokenId> input_ids, SamplingParams sp) {
    return core_.on_user_msg(uid, std::move(input_ids), sp);
  }
  void on_abort(int64_t uid) { core_.on_abort(uid); }

  bool runnable() const { return core_.runnable(); }

  // One normal_loop iteration's compute step: schedule_next_batch -> sync page table to GPU -> build
  // ForwardBatch -> Engine::forward_and_sample -> SchedulerCore::complete_batch/process_results. Returns empty
  // if there was nothing runnable (caller should block on new messages in that case, exactly like Python's
  // `blocking = not (prefill.runnable or decode.runnable)`).
  std::vector<Detokenize> step();

 private:
  void sync_page_table_rows_to_device(const Batch& batch);

  EngineConfig engine_cfg_;
  Engine engine_;
  SchedulerCore core_;
};

}  // namespace minisgl
