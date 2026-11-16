// Replays traces produced by tools/gen_sched_trace.py (which drives the ORIGINAL Python managers) through the C++
// managers and compares the complete observable state after every step: page_table, token_pool, free-slot
// order, table free list, pending queue (incl. chunked state), decode set, cache size accounting.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>

#include "minisgl/common/check.h"
#include "minisgl/sched_core/core.h"

using namespace minisgl;
using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

template <class T>
std::vector<T> as_vec(const json& j) { return j.get<std::vector<T>>(); }

json matrix(const PageTable& t) {
  json m = json::array();
  for (int64_t r = 0; r < t.rows(); ++r) m.push_back(std::vector<SlotIdx>(t.row(r), t.row(r) + t.cols()));
  return m;
}

// Thin adapter that feeds the trace's decisions (arrivals, aborts, sampled tokens) into the PRODUCT code
// (SchedulerCore). No scheduling logic lives here, so a pass means the product matches the Python original.
class Replayer {
 public:
  explicit Replayer(const json& cfg) : core_(make_cfg(cfg)) {}

  static SchedConfig make_cfg(const json& cfg) {
    SchedConfig c;
    c.num_pages = cfg["num_pages"];
    c.page_size = cfg["page_size"];
    c.max_running_req = cfg["max_reqs"];
    // The generator only admits requests up to admit_limit = min(MAX_SEQ, pool size), exactly like Engine.
    c.max_seq_len = cfg["admit_limit"];
    c.page_table_cols = cfg["max_seq"];
    c.prefill_budget = cfg["prefill_budget"];
    c.cache_type = cfg["cache_type"];
    c.eos_token_id = cfg["eos"];
    return c;
  }

  void step(const json& events) {
    for (const json& e : events) {
      if (e["kind"] == "arrive") {
        SamplingParams sp;
        sp.max_tokens = e["max_tokens"];
        ASSERT_TRUE(core_.on_user_msg(e["uid"], as_vec<TokenId>(e["ids"]), sp));
      } else if (e["kind"] == "abort") {
        core_.on_abort(e["uid"]);
      }
    }
    auto batch = core_.schedule_next_batch();
    const json* batch_event = nullptr;
    for (const json& e : events)
      if (e["kind"] == "batch") batch_event = &e;
    batch_reqs_ = json::array();
    std::optional<std::pair<Batch, std::vector<Sampled>>> ongoing;
    if (batch) {
      ASSERT_TRUE(batch_event != nullptr) << "C++ scheduled a batch the original did not";
      const auto toks = as_vec<TokenId>((*batch_event)["tokens"]);
      std::vector<Sampled> sampled;
      for (size_t i = 0; i < batch->reqs.size(); ++i) sampled.push_back({batch->reqs[i]->uid, toks.at(i)});
      core_.complete_batch(*batch);
      batch_reqs_ = summary(*batch);
      ongoing = std::make_pair(*batch, std::move(sampled));
    } else {
      ASSERT_TRUE(batch_event == nullptr) << "original scheduled a batch that C++ did not";
    }
    if (last_) core_.process_results(last_->first, last_->second);
    last_ = std::move(ongoing);
  }

  static json summary(const Batch& b) {
    json reqs = json::array();
    for (auto& r : b.reqs)
      reqs.push_back({{"uid", r->uid}, {"table_idx", r->table_idx}, {"cached_len", r->cached_len},
                      {"device_len", r->device_len}, {"max_device_len", r->max_device_len()}, {"chunked", r->is_chunked},
                      {"handle_len", r->cache_handle->cached_len()}, {"input_ids", r->input_ids}});
    return reqs;
  }

  bool idle() const { return !core_.prefill().runnable() && !core_.decode().runnable() && !last_; }
  void check_integrity() const { core_.check_integrity(); }
  const json& batch_reqs() const { return batch_reqs_; }

  json snapshot() const {
    json pending = json::array();
    for (const auto& p : core_.prefill().pending())
      pending.push_back({{"uid", p.uid},
                         {"chunked", p.chunked_req ? json({{"table_idx", p.chunked_req->table_idx},
                                                           {"cached_len", p.chunked_req->cached_len},
                                                           {"device_len", p.chunked_req->device_len}})
                                                   : json(nullptr)}});
    std::vector<int64_t> running;
    for (const auto& r : core_.decode().running()) running.push_back(r->uid);
    const auto si = core_.cache().prefix_cache_size_info();
    const auto& fs = core_.cache().free_slots();
    return {{"free_slots", std::vector<SlotIdx>(fs.begin(), fs.end())},
            {"page_table", matrix(core_.page_table())},
            {"token_pool", matrix(core_.table().token_pool())},
            {"table_free_order", core_.table().free_list()},
            {"pending", pending},
            {"running", running},
            {"size_info", {si.evictable_size, si.protected_size}},
            {"idle", idle()},
            {"available", core_.cache().available_size()},
            {"inflight", core_.decode().inflight_tokens()}};
  }

 private:
  SchedulerCore core_;
  std::optional<std::pair<Batch, std::vector<Sampled>>> last_;
  json batch_reqs_ = json::array();
};

void replay(const fs::path& file) {
  json trace = json::parse(std::ifstream(file));
  Replayer s(trace);
  for (const json& st : trace["steps"]) {
    SCOPED_TRACE(file.filename().string() + " step " + std::to_string(st["step"].get<int>()));
    s.step(st["events"]);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    if (s.idle()) s.check_integrity();
    const json got = s.snapshot();
    const json& want = st["state"];
    for (const char* key : {"free_slots", "table_free_order", "pending", "running", "size_info", "idle", "available", "inflight"})
      ASSERT_EQ(got[key], want[key]) << "state field '" << key << "' diverged from the Python original";
    ASSERT_EQ(got["page_table"], want["page_table"]) << "page_table diverged";
    ASSERT_EQ(got["token_pool"], want["token_pool"]) << "token_pool diverged";
    // The batch itself: same requests, same order, same per-request bookkeeping (captured right after
    // complete_one() in both implementations).
    for (const json& e : st["events"])
      if (e["kind"] == "batch") ASSERT_EQ(s.batch_reqs(), e["reqs"]) << "batch request state diverged";
  }
}

}  // namespace

TEST(SchedTrace, ReplayAllTraces) {
  // MINISGL_TRACE_DIR lets a developer point at a larger, uncommitted set of traces generated with tools/gen_*_trace.py.
  const char* override_dir = std::getenv("MINISGL_TRACE_DIR");
  const fs::path dir = override_dir ? fs::path(override_dir) : fs::path(MINISGL_GOLDEN_DIR) / "sched";
  int n = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.path().extension() != ".json") continue;
    replay(e.path());
    ++n;
  }
  EXPECT_GE(n, 1) << "no traces in " << dir;
}
