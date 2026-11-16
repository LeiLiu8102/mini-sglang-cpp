#pragma once
// The host-side scheduling logic of python/minisgl/scheduler/scheduler.py, with every GPU/engine/IPC concern
// removed: message handling, batch selection, result processing, resource release. Phase 3's Scheduler wraps
// this and adds the engine, streams and ZMQ; this part is deterministic pure logic.
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "minisgl/sched_core/managers.h"

namespace minisgl {

struct SchedConfig {
  int64_t num_pages = 0;
  int page_size = 1;
  int64_t max_running_req = 1;
  // Admission limit for input_len + max_tokens. Must already be clamped to the KV pool size (the original does this in
  // Engine: min(config.max_seq_len, num_tokens)); SchedulerCore checks it.
  int64_t max_seq_len = 0;
  // Physical width of the page table (original: max_seq_len aligned up to 32). Must hold a request's last page IN
  // FULL, i.e. max_seq_len rounded up to a multiple of page_size. 0 = derive the minimal legal width.
  int64_t page_table_cols = 0;
  int64_t prefill_budget = 8192;     // max_extend_tokens
  std::string cache_type = "radix";
  int eos_token_id = -1;
};

// What the engine produced for one request in a batch.
struct Sampled {
  int64_t uid;
  TokenId token;
};
// Per-request output to forward to the detokenizer (python DetokenizeMsg).
struct Detokenize {
  int64_t uid;
  TokenId next_token;
  bool finished;
  bool operator==(const Detokenize&) const = default;
};

class SchedulerCore {
 public:
  explicit SchedulerCore(const SchedConfig& cfg);

  // --- message handling (python _process_one_msg) ---
  // Returns false if the request was dropped (prompt does not fit); clips max_tokens like the original.
  bool on_user_msg(int64_t uid, std::vector<TokenId> input_ids, SamplingParams sp);
  void on_abort(int64_t uid);

  // --- one scheduling step ---
  // Picks prefill first, else decode; allocates pages. The caller runs the model, then calls complete_batch().
  std::optional<Batch> schedule_next_batch();
  // python engine.forward_batch (complete_one) + scheduler._forward (filter_reqs); `tokens` are the sampled ids.
  void complete_batch(const Batch& batch);
  // python _process_last_data: appends tokens, detects finish, frees resources. Returns replies in batch order.
  std::vector<Detokenize> process_results(const Batch& batch, const std::vector<Sampled>& tokens);

  // The single place that releases a request's resources. Idempotent per request: a second call is a no-op that
  // returns false (the original instead relies on a `finished_reqs` set that abort does not feed -> double free).
  bool free_req_resources(Req& req);

  bool runnable() const { return prefill_.runnable() || decode_.runnable(); }
  bool idle() const { return !runnable(); }  // plus "no result in flight", which the caller tracks
  void check_integrity() const { cache_.check_integrity(); }

  CacheManager& cache() { return cache_; }
  const CacheManager& cache() const { return cache_; }
  TableManager& table() { return table_; }
  const TableManager& table() const { return table_; }
  PageTable& page_table() { return page_table_; }
  const PageTable& page_table() const { return page_table_; }
  DecodeManager& decode() { return decode_; }
  const DecodeManager& decode() const { return decode_; }
  PrefillManager& prefill() { return prefill_; }
  const PrefillManager& prefill() const { return prefill_; }

 private:
  SchedConfig cfg_;
  PageTable page_table_;
  CacheManager cache_;
  TableManager table_;
  DecodeManager decode_;
  PrefillManager prefill_;
};

}  // namespace minisgl
