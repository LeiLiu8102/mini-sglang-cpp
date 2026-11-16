#include "minisgl/sched_core/core.h"

#include <algorithm>

#include "minisgl/common/check.h"
#include "minisgl/common/log.h"

namespace minisgl {

namespace {
int64_t table_cols(const SchedConfig& c) {
  const int64_t min_cols = (c.max_seq_len + c.page_size - 1) / c.page_size * c.page_size;
  return c.page_table_cols > 0 ? c.page_table_cols : min_cols;
}
}  // namespace

SchedulerCore::SchedulerCore(const SchedConfig& cfg)
    : cfg_(cfg),
      page_table_(cfg.max_running_req + 1, table_cols(cfg)),  // +1 row for the dummy request used by CUDA graphs
      cache_(cfg.num_pages, cfg.page_size, page_table_, cfg.cache_type),
      table_(cfg.max_running_req, page_table_),
      decode_(cfg.page_size),
      prefill_(cache_, table_, decode_) {
  // A request that needs more tokens than the whole KV pool can never be admitted, and because PrefillManager stops
  // at the first request it cannot place (head-of-line), it would starve every request behind it forever. The
  // original rules this out by clamping max_seq_len to the pool size (Engine: min(max_seq_len, num_tokens)); we make
  // the precondition explicit so a bad configuration fails at startup instead of live-locking at runtime.
  MINISGL_CHECK(cfg.max_seq_len <= cfg.num_pages * cfg.page_size,
                "max_seq_len (", cfg.max_seq_len, ") exceeds the KV pool capacity (", cfg.num_pages * cfg.page_size,
                " tokens): a maximal request could never be admitted and would starve the queue");
  MINISGL_CHECK(page_table_.cols() >= (cfg.max_seq_len + cfg.page_size - 1) / cfg.page_size * cfg.page_size,
                "page table width ", page_table_.cols(), " cannot hold a full last page of a max_seq_len=", cfg.max_seq_len,
                " request (page_size=", cfg.page_size, ")");
}

bool SchedulerCore::on_user_msg(int64_t uid, std::vector<TokenId> input_ids, SamplingParams sp) {
  const int64_t input_len = static_cast<int64_t>(input_ids.size());
  const int64_t max_output_len = cfg_.max_seq_len - input_len;
  if (max_output_len <= 0) {
    MINISGL_WARN_RANK0("Input sequence length ", input_len, " exceeds ", cfg_.max_seq_len, ", request ", uid, " is dropped.");
    return false;
  }
  if (sp.max_tokens > max_output_len) {
    sp.max_tokens = max_output_len;
    MINISGL_WARN_RANK0("Adjust max_tokens to ", max_output_len, " for request ", uid, ".");
  }
  prefill_.add_one_req(uid, std::move(input_ids), sp);
  return true;
}

void SchedulerCore::on_abort(int64_t uid) {
  ReqPtr r = prefill_.abort_req(uid);
  if (!r) r = decode_.abort_req(uid);
  if (r) free_req_resources(*r);
}

bool SchedulerCore::free_req_resources(Req& req) {
  if (req.state == ReqState::Freed) return false;  // already released (e.g. abort raced with a finishing result)
  req.state = ReqState::Freed;
  table_.free(req.table_idx);
  cache_.cache_req(req, /*finished=*/true);
  return true;
}

std::optional<Batch> SchedulerCore::schedule_next_batch() {
  auto batch = prefill_.schedule_next_batch(cfg_.prefill_budget);
  if (!batch) batch = decode_.schedule_next_batch();  // TODO(original): other policies, e.g. decode first
  if (batch) cache_.allocate_paged(batch->reqs);
  return batch;
}

void SchedulerCore::complete_batch(const Batch& batch) {
  for (const auto& r : batch.reqs) r->complete_one();
  decode_.filter_reqs(batch.reqs);
}

std::vector<Detokenize> SchedulerCore::process_results(const Batch& batch, const std::vector<Sampled>& tokens) {
  std::map<int64_t, TokenId> tok;
  for (const auto& s : tokens) tok[s.uid] = s.token;
  std::vector<Detokenize> reply;
  CacheManager::LazyFree lazy(cache_);  // frees become visible only after the whole batch is processed
  for (const auto& r : batch.reqs) {
    if (r->is_chunked) continue;  // a partial prefill chunk produces no token
    const TokenId next = tok.at(r->uid);
    r->append_host(next);
    bool finished = !r->can_decode();
    if (!r->sampling.ignore_eos) finished |= (next == cfg_.eos_token_id);
    reply.push_back({r->uid, next, finished});
    if (finished) {
      decode_.remove_req(r);
      free_req_resources(*r);  // no-op if abort already released it
    } else if (batch.is_prefill()) {
      // A request that was aborted while this result was in flight is already Freed: caching it again would
      // insert slots that were returned to the free list (the cache would then own pages that someone else may
      // reuse). The original has no such guard.
      if (r->state != ReqState::Freed) cache_.cache_req(*r, /*finished=*/false);
    }
  }
  return reply;
}

}  // namespace minisgl
