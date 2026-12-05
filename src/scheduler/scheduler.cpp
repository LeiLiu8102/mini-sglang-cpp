#include "minisgl/scheduler/scheduler.h"

namespace minisgl {

namespace {
at::Tensor to_device_i32(const std::vector<int32_t>& v, at::Device device) {
  auto host = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
  std::copy(v.begin(), v.end(), host.data_ptr<int32_t>());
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

Scheduler::Scheduler(EngineConfig engine_cfg, SchedConfig sched_cfg)
    : engine_cfg_(engine_cfg), engine_(engine_cfg_), core_(resolve_max_seq_len(sched_cfg, engine_)) {}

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
    device_pt.index_put_({req->table_idx, at::indexing::Slice(0, n)}, to_device_i32(row, engine_cfg_.device));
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
  fb.positions = to_device_i32(pos_vec, engine_cfg_.device);
  fb.input_ids = to_device_i32(ext_ids, engine_cfg_.device);
  fb.out_loc = at::tensor(out_loc_vec, at::TensorOptions().dtype(at::kLong)).to(engine_cfg_.device);

  at::Tensor next_tokens_cpu = engine_.forward_and_sample(fb);
  core_.complete_batch(*batch);

  std::vector<Sampled> sampled;
  sampled.reserve(batch->reqs.size());
  const int32_t* tok = next_tokens_cpu.data_ptr<int32_t>();
  for (size_t i = 0; i < batch->reqs.size(); ++i) sampled.push_back({batch->reqs[i]->uid, static_cast<TokenId>(tok[i])});

  return core_.process_results(*batch, sampled);
}

}  // namespace minisgl
