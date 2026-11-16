// Direct tests of scheduler-core behaviour. Ported from the original tests/core/test_cache_allocate.py plus the
// cases the randomized trace comparison cannot reliably reach (found by mutation testing).
#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <set>

#include "minisgl/common/check.h"
#include "minisgl/sched_core/core.h"

using namespace minisgl;

namespace {

std::vector<TokenId> iota_ids(int n, int start = 0) {
  std::vector<TokenId> v(static_cast<size_t>(n));
  std::iota(v.begin(), v.end(), start);
  return v;
}
std::vector<SlotIdx> as_slots(const std::deque<SlotIdx>& d) { return {d.begin(), d.end()}; }

struct Fixture {
  PageTable pt;
  CacheManager cm;
  Fixture(int64_t num_pages, int page_size, const std::string& type = "radix")
      : pt(1, 1), cm(num_pages, page_size, pt, type) {}
  void insert_evictable(const std::vector<TokenId>& ids, const std::vector<SlotIdx>& slots) {
    cm.prefix_cache().insert_prefix(ids, slots);
  }
};

void expect_page_aligned(const std::vector<SlotIdx>& v, int page_size, const char* label) {
  for (auto x : v) EXPECT_EQ(x % page_size, 0) << label << " contains non page-aligned " << x;
}
void expect_no_overlap(const std::vector<SlotIdx>& pages, int page_size) {
  std::set<SlotIdx> seen;
  for (auto p : pages)
    for (int o = 0; o < page_size; ++o) EXPECT_TRUE(seen.insert(p + o).second) << "overlapping token " << p + o;
}

}  // namespace

// ---- ported from tests/core/test_cache_allocate.py ----------------------------------------------------------
TEST(CacheAllocate, AfterEvictReturnsPageAligned) {
  Fixture f(4, 4);
  f.cm.allocate_pages(4);
  ASSERT_TRUE(f.cm.free_slots().empty());
  f.insert_evictable(iota_ids(8), std::vector<SlotIdx>(iota_ids(8)));
  auto allocated = f.cm.allocate_pages(1);
  expect_page_aligned(allocated, 4, "allocated");
  expect_page_aligned(as_slots(f.cm.free_slots()), 4, "free_slots after evict");
}

TEST(CacheAllocate, ConsecutiveAllocationsAfterEvictDoNotOverlap) {
  Fixture f(4, 4);
  f.cm.allocate_pages(4);
  f.insert_evictable(iota_ids(8), iota_ids(8));
  auto a = f.cm.allocate_pages(1);
  auto b = f.cm.allocate_pages(1);
  std::vector<SlotIdx> all = a;
  all.insert(all.end(), b.begin(), b.end());
  expect_page_aligned(all, 4, "all_pages");
  expect_no_overlap(all, 4);
}

TEST(CacheAllocate, FreeSlotsStayPageAlignedAfterEvict) {
  Fixture f(8, 8);
  f.cm.allocate_pages(8);
  f.insert_evictable(iota_ids(32), iota_ids(32));
  f.cm.allocate_pages(1);
  expect_page_aligned(as_slots(f.cm.free_slots()), 8, "free_slots");
}

TEST(CacheAllocate, ExactPagesNeededFromEvict) {
  Fixture f(4, 4);
  f.cm.allocate_pages(4);
  f.insert_evictable(iota_ids(12), iota_ids(12));
  auto allocated = f.cm.allocate_pages(2);
  ASSERT_EQ(allocated.size(), 2u);
  expect_page_aligned(allocated, 4, "allocated");
  expect_no_overlap(allocated, 4);
}

TEST(CacheAllocate, PageToTokenExpansionAfterEvict) {
  Fixture f(4, 4);
  f.cm.allocate_pages(4);
  f.insert_evictable(iota_ids(8), iota_ids(8));
  auto pages = f.cm.allocate_pages(2);
  auto tokens = f.cm.page_to_token(pages);
  ASSERT_EQ(tokens.size(), 8u);
  for (size_t i = 0; i < pages.size(); ++i)
    for (int o = 0; o < 4; ++o) EXPECT_EQ(tokens[i * 4 + static_cast<size_t>(o)], pages[i] + o);
}

TEST(CacheAllocate, IntegrityPassesAfterEvictCycle) {
  Fixture f(8, 4);
  auto pages_for_cache = f.cm.allocate_pages(2);
  auto token_indices = f.cm.page_to_token(pages_for_cache);
  f.insert_evictable(iota_ids(static_cast<int>(token_indices.size())), token_indices);
  EXPECT_NO_THROW(f.cm.check_integrity());  // free=6 + cache=2 == 8
  f.cm.allocate_pages(6);
  ASSERT_TRUE(f.cm.free_slots().empty());
  auto allocated = f.cm.allocate_pages(1);  // must evict
  expect_page_aligned(allocated, 4, "allocated after evict");
  expect_page_aligned(as_slots(f.cm.free_slots()), 4, "free_slots after evict");
}

TEST(CacheAllocate, IntegrityDetectsALeakedPage) {
  Fixture f(8, 4);
  f.cm.allocate_pages(1);  // a page is held by nobody: free(7) + cache(0) != 8
  EXPECT_THROW(f.cm.check_integrity(), Error);
}

// ---- gaps found by mutation testing -------------------------------------------------------------------------
// Behaviour pinned: pages freed inside a LazyFree region are invisible until the region ends (original:
// lazy_free_region()). Uses the NAIVE cache so a finished request's pages go straight back to the free list.
TEST(LazyFree, FreesAreDeferredUntilRegionEnds) {
  PageTable pt(2, 16);
  CacheManager cm(8, 1, pt, "naive");
  auto held = cm.allocate_pages(3);  // the request owns 3 pages
  Req req(1, 0, SamplingParams{}, std::vector<TokenId>{4, 5, 6}, 0, 2, cm.prefix_cache().match_prefix(std::vector<TokenId>{}).handle);
  for (int i = 0; i < 3; ++i) pt.at(0, i) = held[static_cast<size_t>(i)];
  req.complete_one();  // cached_len = 3
  const size_t before = cm.free_slots().size();
  {
    CacheManager::LazyFree lazy(cm);
    cm.cache_req(req, /*finished=*/true);
    EXPECT_EQ(cm.free_slots().size(), before) << "pages freed inside the region must not be visible yet";
  }
  EXPECT_EQ(cm.free_slots().size(), before + 3) << "deferred frees must be applied when the region ends";
}

// A PrefixCache decorator that records what the CacheManager does around insert_prefix.
class SpyCache final : public PrefixCache {
 public:
  explicit SpyCache(std::unique_ptr<PrefixCache> inner) : inner_(std::move(inner)) {}
  void lock_handle(const CacheHandle& h, bool unlock) override {
    if (unlock) ++unlocks_;
    inner_->lock_handle(h, unlock);
  }
  MatchResult match_prefix(std::span<const TokenId> ids) override { return inner_->match_prefix(ids); }
  InsertResult insert_prefix(std::span<const TokenId> ids, std::span<const SlotIdx> idx) override {
    unlocks_before_insert_ = unlocks_;
    return inner_->insert_prefix(ids, idx);
  }
  std::vector<SlotIdx> evict(int64_t n) override { return inner_->evict(n); }
  SizeInfo size_info() const override { return inner_->size_info(); }
  void check_integrity() const override { inner_->check_integrity(); }
  int unlocks_ = 0, unlocks_before_insert_ = -1;

 private:
  std::unique_ptr<PrefixCache> inner_;
};

// The original unlocks the old handle only AFTER insert_prefix ("unlock until all operations on handle is done").
// With today's insert (which never evicts) the order is unobservable, so this guards the contract for the future.
TEST(CacheReq, OldHandleStaysLockedDuringInsert) {
  auto spy_owner = std::make_unique<SpyCache>(create_prefix_cache("radix", 1));
  SpyCache* spy = spy_owner.get();
  PageTable pt(2, 16);
  CacheManager cm(16, 1, pt, "radix");
  cm.set_prefix_cache_for_test(std::move(spy_owner));
  auto handle = spy->match_prefix(std::vector<TokenId>{}).handle;
  Req req(1, 0, SamplingParams{}, std::vector<TokenId>{1, 2, 3}, 0, 2, handle);
  req.complete_one();
  for (int i = 0; i < 3; ++i) pt.at(0, i) = static_cast<SlotIdx>(i);
  cm.cache_req(req, /*finished=*/true);
  EXPECT_EQ(spy->unlocks_before_insert_, 0) << "old handle was unlocked before insert_prefix finished";
  EXPECT_EQ(spy->unlocks_, 1);
}

// ---- lock re-check in PrefillAdder ----------------------------------------------------------------------------
// available_size() counts EVICTABLE tokens. Locking the matched prefix makes them protected, so a request that
// fit before locking may not fit after. The adder must re-check and back out without leaking a table row or lock.
TEST(PrefillAdder, RechecksCapacityAfterLockingMatchedPrefix) {
  const int page_size = 1;
  PageTable pt(3, 64);
  CacheManager cm(10, page_size, pt, "radix");
  TableManager tm(2, pt);
  DecodeManager dm(page_size);
  PrefillManager pm(cm, tm, dm);

  // Make 8 tokens cached AND evictable, leaving 2 free pages: available = 8 + 2 = 10.
  auto pages = cm.allocate_pages(8);
  cm.prefix_cache().insert_prefix(iota_ids(8), pages);
  ASSERT_EQ(cm.available_size(), 10);

  // Request: 9 prompt tokens whose first 8 hit the cache, plus 3 output tokens.
  //   extend = 9 - 8 = 1 hmm: match_req matches input[:8] -> cached_len 8, extend 1, estimated = 1 + 3 = 4.
  // Before locking: 4 <= 10 OK. After locking the 8 cached tokens become protected: available = 0 + 2 = 2 < 4.
  pm.add_one_req(1, iota_ids(9), SamplingParams{0.0, -1, 1.0, false, 3});
  const auto before = cm.prefix_cache().size_info();
  auto batch = pm.schedule_next_batch(1000);
  EXPECT_FALSE(batch.has_value()) << "request must be rejected after the post-lock re-check";
  EXPECT_EQ(cm.prefix_cache().size_info(), before) << "the speculative lock must have been rolled back";
  EXPECT_EQ(tm.available_size(), 2) << "no table row may be consumed by a rejected request";
  EXPECT_EQ(pm.pending_size(), 1u);
}

// ---- the original's two abort-related defects (docs/spikes.md, Phase 2) ----------------------------------------
// Both are reproduced against the Python original in tools/ (see the commentary there). The C++ port must NOT
// replicate them; these tests pin the correct behaviour independently of any oracle.
namespace {
SchedConfig small_cfg(int page_size = 1) {
  SchedConfig c;
  c.num_pages = 16;
  c.page_size = page_size;
  c.max_running_req = 2;
  c.max_seq_len = 16;  // == pool size (16 pages * page_size 1): the largest legal value
  c.prefill_budget = 1000;
  c.eos_token_id = 2;
  return c;
}
SamplingParams sp_tokens(int64_t n) {
  SamplingParams sp;
  sp.max_tokens = n;
  return sp;
}
// Free pages + pages owned by the radix tree must always account for every page once the system is idle.
void expect_accounting(const SchedulerCore& core) {
  EXPECT_NO_THROW(core.check_integrity());
  const auto& fs = core.cache().free_slots();
  std::set<SlotIdx> uniq(fs.begin(), fs.end());
  EXPECT_EQ(uniq.size(), fs.size()) << "a page appears in the free list more than once";
  std::vector<SlotIdx> table = core.table().free_list();
  std::set<int32_t> t(table.begin(), table.end());
  EXPECT_EQ(t.size(), table.size()) << "a table row appears in the free list more than once";
}
}  // namespace

// Defect 1: abort frees a still-decoding request, then the (in flight) result for that same request finishes it and
// the original frees it a second time -> its table row is in the free list twice -> two later requests share a row.
TEST(AbortRaces, AbortThenFinishDoesNotFreeTwice) {
  SchedulerCore core(small_cfg());
  ASSERT_TRUE(core.on_user_msg(7, iota_ids(5), sp_tokens(2)));
  auto b1 = core.schedule_next_batch();
  ASSERT_TRUE(b1.has_value());
  core.complete_batch(*b1);                   // step N ran; its result has not been processed yet
  core.on_abort(7);                           // client disconnects now; the request is decoding, so abort frees it
  core.process_results(*b1, {{7, 2}});        // result arrives: token == EOS => "finished" => would free again
  EXPECT_EQ(core.table().available_size(), 2);
  expect_accounting(core);
  // The two table rows are distinct and both reusable exactly once.
  auto a = core.table().free_list();
  EXPECT_EQ(a.size(), 2u);
  EXPECT_NE(a[0], a[1]);
}

// Defect 2: abort frees a request whose PREFILL result is still in flight; the result then arrives and the original
// calls cache_req(finished=False) on the already-freed request, inserting pages that were returned to the free list.
// free(16) + cache(5) = 21 > 16: the same page is both free and cached -> later requests read each other's KV.
TEST(AbortRaces, AbortBeforePrefillResultDoesNotRecacheFreedPages) {
  SchedulerCore core(small_cfg());
  ASSERT_TRUE(core.on_user_msg(1, iota_ids(5), sp_tokens(6)));
  auto b = core.schedule_next_batch();
  ASSERT_TRUE(b.has_value());
  ASSERT_TRUE(b->is_prefill());
  core.complete_batch(*b);
  core.on_abort(1);                           // abort while the prefill result is in flight
  const auto size_after_abort = core.cache().prefix_cache_size_info();
  core.process_results(*b, {{1, 1}});         // not finished (can still decode) -> original would cache_req again
  EXPECT_EQ(core.cache().prefix_cache_size_info(), size_after_abort) << "a freed request must not be inserted again";
  expect_accounting(core);
  EXPECT_EQ(static_cast<int64_t>(core.cache().free_slots().size()) + core.cache().prefix_cache_size_info().total_size(), 16);
}

TEST(AbortRaces, FreeReqResourcesIsIdempotent) {
  SchedulerCore core(small_cfg());
  ASSERT_TRUE(core.on_user_msg(1, iota_ids(4), sp_tokens(3)));
  auto b = core.schedule_next_batch();
  core.complete_batch(*b);
  Req& r = *b->reqs[0];
  EXPECT_TRUE(core.free_req_resources(r));
  EXPECT_FALSE(core.free_req_resources(r)) << "second release must be a no-op";
  EXPECT_EQ(r.state, ReqState::Freed);
}

// Normal completion still releases everything exactly once and leaves the books balanced.
TEST(SchedulerCoreFlow, RunsRequestsToCompletionAndBalancesBooks) {
  SchedulerCore core(small_cfg(4));
  ASSERT_TRUE(core.on_user_msg(1, iota_ids(6), sp_tokens(3)));
  ASSERT_TRUE(core.on_user_msg(2, iota_ids(9, 100), sp_tokens(2)));
  std::vector<std::pair<Batch, std::vector<Sampled>>> inflight;
  std::set<int64_t> finished_uids;
  int finished = 0;
  for (int guard = 0; guard < 100 && (core.runnable() || !inflight.empty()); ++guard) {
    auto b = core.schedule_next_batch();
    std::optional<std::pair<Batch, std::vector<Sampled>>> now;
    if (b) {
      std::vector<Sampled> sampled;
      for (auto& r : b->reqs) sampled.push_back({r->uid, 5});  // never EOS: lengths end the requests
      core.complete_batch(*b);
      now = std::make_pair(*b, sampled);
    }
    if (!inflight.empty()) {
      auto replies = core.process_results(inflight.front().first, inflight.front().second);
      for (auto& d : replies) {
        finished += d.finished;
        if (d.finished) finished_uids.insert(d.uid);
      }
      inflight.clear();
    }
    if (now) inflight.push_back(std::move(*now));
  }
  // overlap scheduling lags results by one step, so a request can be reported finished more than once (the Python
  // original does exactly the same -- verified by running the identical scenario). What must hold: every request
  // is reported finished at least once, and its resources are released exactly once.
  EXPECT_EQ(finished_uids, (std::set<int64_t>{1, 2}));
  EXPECT_GE(finished, 2);
  EXPECT_TRUE(core.idle());
  expect_accounting(core);
  EXPECT_EQ(core.table().available_size(), 2);
}

TEST(PageTableBounds, OutOfRangeAccessAbortsInsteadOfCorruptingNeighbours) {
  PageTable pt(2, 8);
  pt.at(1, 7) = 5;
  EXPECT_EQ(pt.at(1, 7), 5);
  EXPECT_DEATH(pt.at(0, 8) = 1, "outside");  // would silently land in row 1 if unchecked
  EXPECT_DEATH(pt.at(2, 0) = 1, "outside");
  EXPECT_DEATH(pt.at(-1, 0), "outside");
}

// ---------------------------------------------------------------------------------------------------------
// Long randomized run of the whole host-side scheduler, INCLUDING the abort windows that corrupt the Python
// original. Independent of any oracle: it only checks conservation laws that must hold whatever the schedule is.
//   * every page is exactly one of: free / owned by the radix tree / owned by a live request
//   * no table row and no free page is ever listed twice
//   * once everything drained, all pages are back and check_integrity() passes
// ---------------------------------------------------------------------------------------------------------
#include <random>

class SchedulerSoak : public ::testing::TestWithParam<std::tuple<int, std::string>> {};

TEST_P(SchedulerSoak, ConservesPagesAndTableRowsUnderRandomLoadAndAborts) {
  const auto [page_size, cache_type] = GetParam();
  std::mt19937 rng(0xC0FFEE + page_size);
  SchedConfig cfg;
  cfg.num_pages = 20;
  cfg.page_size = page_size;
  cfg.max_running_req = 4;
  // Longest legal request must fit the pool: 3*page_size+8 prompt tokens + 13 output tokens, and be admitted.
  cfg.max_seq_len = std::min<int64_t>(cfg.num_pages * page_size, 6 * page_size + 24);
  cfg.prefill_budget = 6;  // smaller than most prompts, so chunked prefill is exercised for every page size
  cfg.cache_type = cache_type;
  cfg.eos_token_id = 2;
  SchedulerCore core(cfg);

  std::optional<std::pair<Batch, std::vector<Sampled>>> inflight;
  int64_t next_uid = 0;
  std::set<int64_t> live;  // uids submitted and not yet reported finished
  int64_t finished_reports = 0, prefill_batches = 0, decode_batches = 0, chunked_reqs = 0, prefix_hits = 0;

  auto check_books = [&](bool drained) {
    const auto& fs = core.cache().free_slots();
    std::set<SlotIdx> uniq(fs.begin(), fs.end());
    ASSERT_EQ(uniq.size(), fs.size()) << "duplicate page in free list";
    auto tf = core.table().free_list();
    std::set<int32_t> tuniq(tf.begin(), tf.end());
    ASSERT_EQ(tuniq.size(), tf.size()) << "duplicate table row in free list";
    if (drained) {
      ASSERT_NO_THROW(core.check_integrity());
      ASSERT_EQ(core.table().available_size(), cfg.max_running_req);
    }
  };

  for (int step = 0; step < 20000; ++step) {
    if (rng() % 5 == 0 && live.size() < 12) {
      std::vector<TokenId> ids;
      if (rng() % 2) ids.assign(static_cast<size_t>(2 * page_size), 1);  // shared "system prompt": lets page_size>1 hit the cache
      ids.resize(ids.size() + 2 + rng() % (2 * static_cast<unsigned>(page_size) + 6));
      for (size_t i = static_cast<size_t>(ids.size() >= 2 * static_cast<size_t>(page_size) && ids[0] == 1 ? 2 * page_size : 0); i < ids.size(); ++i)
        ids[i] = static_cast<TokenId>(rng() % 3);
      SamplingParams sp;
      sp.max_tokens = 2 + static_cast<int64_t>(rng() % 12);
      const int64_t uid = next_uid++;
      if (core.on_user_msg(uid, ids, sp)) live.insert(uid);
    }
    if (next_uid > 0 && rng() % 25 == 0) {  // abort ANY request at ANY time (including ones already finished / unknown)
      const auto victim = static_cast<int64_t>(rng() % static_cast<unsigned>(next_uid));
      core.on_abort(victim);
      live.erase(victim);  // an aborted request never reports `finished`, so stop counting it as live
    }

    auto batch = core.schedule_next_batch();
    std::optional<std::pair<Batch, std::vector<Sampled>>> now;
    if (batch) {
      (batch->is_prefill() ? prefill_batches : decode_batches)++;
      for (auto& r : batch->reqs) {
        chunked_reqs += r->is_chunked;
        prefix_hits += batch->is_prefill() && r->cache_handle->cached_len() > 0;
      }
      std::vector<Sampled> sampled;
      for (auto& r : batch->reqs) sampled.push_back({r->uid, r->is_chunked ? 0 : static_cast<TokenId>(rng() % 6 == 0 ? 2 : rng() % 2)});
      core.complete_batch(*batch);
      now = std::make_pair(*batch, std::move(sampled));
    }
    if (inflight) {
      for (auto& d : core.process_results(inflight->first, inflight->second))
        if (d.finished) {
          live.erase(d.uid);
          ++finished_reports;
        }
    }
    inflight = std::move(now);
    if (step % 50 == 0) ASSERT_NO_FATAL_FAILURE(check_books(false)) << "step " << step;
  }

  // The run is only meaningful if it really exercised the paths we claim to test.
  EXPECT_GT(finished_reports, 200) << "too few completions: the soak is mostly idle";
  EXPECT_GT(prefill_batches, 200);
  EXPECT_GT(decode_batches, 200);
  EXPECT_GT(chunked_reqs, 20) << "chunked prefill never exercised";
  if (cache_type == "radix") EXPECT_GT(prefix_hits, 20) << "prefix cache never hit";

  // drain: no new work, keep stepping until nothing is runnable and nothing is in flight
  for (int guard = 0; guard < 1000 && (core.runnable() || inflight); ++guard) {
    auto batch = core.schedule_next_batch();
    std::optional<std::pair<Batch, std::vector<Sampled>>> now;
    if (batch) {
      std::vector<Sampled> sampled;
      for (auto& r : batch->reqs) sampled.push_back({r->uid, r->is_chunked ? 0 : 1});
      core.complete_batch(*batch);
      now = std::make_pair(*batch, std::move(sampled));
    }
    if (inflight) core.process_results(inflight->first, inflight->second);
    inflight = std::move(now);
  }
  ASSERT_FALSE(core.runnable());
  ASSERT_FALSE(inflight.has_value());
  ASSERT_NO_FATAL_FAILURE(check_books(true));
}

INSTANTIATE_TEST_SUITE_P(Configs, SchedulerSoak,
                         ::testing::Combine(::testing::Values(1, 4, 16), ::testing::Values("radix", "naive")));

TEST(SchedulerCoreConfig, RejectsAMaxSeqLenLargerThanThePoolBecauseItWouldStarveTheQueue) {
  SchedConfig c = small_cfg();  // 16 pages * page_size 1 = 16 tokens
  c.max_seq_len = 17;
  EXPECT_DEATH(SchedulerCore{c}, "exceeds the KV pool capacity");
}
TEST(SchedulerCoreConfig, RejectsAPageTableTooNarrowForAFullLastPage) {
  SchedConfig c = small_cfg(4);  // 16 pages * 4 = 64 tokens
  c.max_seq_len = 62;            // last page would reach column 64
  c.page_table_cols = 62;
  EXPECT_DEATH(SchedulerCore{c}, "cannot hold a full last page");
}
TEST(SchedulerCoreConfig, DerivesALegalDefaultPageTableWidth) {
  SchedConfig c = small_cfg(4);
  c.max_seq_len = 62;
  SchedulerCore core(c);
  EXPECT_EQ(core.page_table().cols(), 64);
}
