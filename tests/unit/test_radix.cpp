#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <set>

#include "minisgl/radix/radix_cache.h"

using namespace minisgl;

namespace {
std::vector<TokenId> iota(int n, int start = 0) {
  std::vector<TokenId> v(static_cast<size_t>(n));
  std::iota(v.begin(), v.end(), start);
  return v;
}
std::vector<SlotIdx> slots(int n, int start = 0) { return iota(n, start); }
std::vector<SlotIdx> indices_of(const CacheHandle& h) {
  std::vector<SlotIdx> out;
  h.matched_indices(out);
  return out;
}
}  // namespace

TEST(Radix, EmptyCacheMatchesNothing) {
  RadixPrefixCache c(1);
  auto m = c.match_prefix(iota(5));
  EXPECT_EQ(m.handle->cached_len(), 0);
  EXPECT_TRUE(indices_of(*m.handle).empty());
  EXPECT_EQ(c.size_info(), (SizeInfo{0, 0}));
  c.check_integrity();
}

TEST(Radix, InsertThenMatchFullAndPartial) {
  RadixPrefixCache c(1);
  auto r = c.insert_prefix(iota(8), slots(8, 100));
  EXPECT_EQ(r.cached_len, 0);
  EXPECT_EQ(r.handle->cached_len(), 8);
  EXPECT_EQ(c.size_info(), (SizeInfo{8, 0}));

  EXPECT_EQ(c.match_prefix(iota(8)).handle->cached_len(), 8);
  std::vector<TokenId> diverge = {0, 1, 2, 3, 99, 5};
  auto m = c.match_prefix(diverge);
  EXPECT_EQ(m.handle->cached_len(), 4);
  EXPECT_EQ(indices_of(*m.handle), (std::vector<SlotIdx>{100, 101, 102, 103}));
  c.check_integrity();
}

TEST(Radix, SplitKeepsAllSlotsAndAccounting) {
  RadixPrefixCache c(1);
  c.insert_prefix(iota(8), slots(8, 100));
  auto r = c.insert_prefix(std::vector<TokenId>{0, 1, 2, 3, 50, 51}, slots(6, 200));
  EXPECT_EQ(r.cached_len, 4);                    // [0..3] was already cached
  EXPECT_EQ(c.size_info().total_size(), 8 + 2);  // 8 old + 2 new tail tokens
  EXPECT_EQ(c.num_nodes(), 3);                   // shared [0..3], tails [4..7] and [50,51]
  c.check_integrity();
}

TEST(Radix, LockProtectsWholePathAndEvictSkipsIt) {
  RadixPrefixCache c(1);
  auto a = c.insert_prefix(iota(4), slots(4, 0));
  c.insert_prefix(std::vector<TokenId>{10, 11, 12}, slots(3, 50));
  c.lock_handle(*a.handle, false);
  EXPECT_EQ(c.size_info(), (SizeInfo{3, 4}));
  EXPECT_THROW(c.evict(4), Error);  // only 3 evictable
  auto freed = c.evict(3);
  EXPECT_EQ(freed.size(), 3u);
  EXPECT_EQ(c.size_info(), (SizeInfo{0, 4}));
  c.lock_handle(*a.handle, true);
  EXPECT_EQ(c.size_info(), (SizeInfo{4, 0}));
  c.check_integrity();
}

TEST(Radix, EvictOrderIsLruThenCreation) {
  RadixPrefixCache c(1);
  c.insert_prefix(std::vector<TokenId>{1, 1}, slots(2, 10));   // oldest
  c.insert_prefix(std::vector<TokenId>{2, 2}, slots(2, 20));
  c.insert_prefix(std::vector<TokenId>{3, 3}, slots(2, 30));
  c.match_prefix(std::vector<TokenId>{1, 1});                  // touch the oldest -> now the freshest
  auto freed = c.evict(2);
  EXPECT_EQ(freed, (std::vector<SlotIdx>{20, 21}));            // {2,2} is now the LRU
  freed = c.evict(2);
  EXPECT_EQ(freed, (std::vector<SlotIdx>{30, 31}));
  c.check_integrity();
}

TEST(Radix, EvictCascadesToParentOnlyWhenBecomesLeaf) {
  RadixPrefixCache c(1);
  c.insert_prefix(iota(4), slots(4, 0));
  c.insert_prefix(std::vector<TokenId>{0, 1, 7, 8}, slots(4, 40));  // splits at 2
  EXPECT_EQ(c.num_nodes(), 3);
  auto freed = c.evict(6);  // both tails (2+2) then the shared parent (2)
  EXPECT_EQ(freed.size(), 6u);
  EXPECT_EQ(c.num_nodes(), 0);
  EXPECT_EQ(c.size_info(), (SizeInfo{0, 0}));
}

TEST(Radix, PageSizeAlignsInsertAndMatch) {
  RadixPrefixCache c(4);
  auto r = c.insert_prefix(iota(10), slots(10, 100));  // 10 -> aligned down to 8
  EXPECT_EQ(r.handle->cached_len(), 8);
  EXPECT_EQ(c.size_info().total_size(), 8);
  // diverge inside the second page: only the first page (4) can match
  std::vector<TokenId> q = {0, 1, 2, 3, 4, 5, 99, 7};
  EXPECT_EQ(c.match_prefix(q).handle->cached_len(), 4);
  // fewer than one page can never match
  EXPECT_EQ(c.match_prefix(std::vector<TokenId>{0, 1, 2}).handle->cached_len(), 0);
  c.check_integrity();
}

TEST(Radix, SplitInheritsRefCountSoOldHandleStaysValid) {
  RadixPrefixCache c(1);
  auto a = c.insert_prefix(iota(6), slots(6, 0));
  c.lock_handle(*a.handle, false);
  c.match_prefix(std::vector<TokenId>{0, 1, 2, 77});  // splits the locked node at 3
  EXPECT_EQ(indices_of(*a.handle), slots(6, 0));      // old handle still resolves to the same 6 slots
  EXPECT_EQ(c.size_info(), (SizeInfo{0, 6}));
  c.lock_handle(*a.handle, true);                     // unlock walks the (now longer) path symmetrically
  EXPECT_EQ(c.size_info(), (SizeInfo{6, 0}));
  c.check_integrity();
}

TEST(Radix, UnlockWithoutLockAborts) {
  RadixPrefixCache c(1);
  auto a = c.insert_prefix(iota(3), slots(3));
  EXPECT_DEATH(c.lock_handle(*a.handle, true), "unlock without lock");
}

TEST(Radix, EvictZeroIsAlwaysSafe) {
  RadixPrefixCache c(1);
  EXPECT_TRUE(c.evict(0).empty());
}

TEST(Registry, PrefixCacheFactoriesRegisteredAtStartup) {
  // Guards against the linker silently dropping the registration object file.
  auto names = PrefixCacheRegistry::instance().names();
  EXPECT_EQ(names, (std::vector<std::string>{"naive", "radix"}));
  EXPECT_NE(dynamic_cast<RadixPrefixCache*>(create_prefix_cache("radix", 4).get()), nullptr);
  EXPECT_THROW(create_prefix_cache("lru2", 1), Error);
}

TEST(Naive, NeverCachesAndCannotEvict) {
  auto c = create_prefix_cache("naive", 1);
  EXPECT_EQ(c->match_prefix(iota(4)).handle->cached_len(), 0);
  EXPECT_EQ(c->insert_prefix(iota(4), slots(4)).cached_len, 0);
  EXPECT_EQ(c->size_info(), (SizeInfo{0, 0}));
  EXPECT_TRUE(c->evict(0).empty());
  EXPECT_THROW(c->evict(1), Error);
}

// ---------------------------------------------------------------------------------------------------------
// Property test against a naive reference model (independent of the Python original, so a mistake that both
// implementations share would still be caught). The model keeps every inserted (sequence -> slots) pair and
// answers "longest cached prefix" by brute force.
// ---------------------------------------------------------------------------------------------------------
#include <map>
#include <random>

namespace {
struct NaiveModel {
  int page_size;
  std::vector<std::pair<std::vector<TokenId>, std::vector<SlotIdx>>> seqs;  // aligned, still-resident sequences

  static int64_t common(const std::vector<TokenId>& a, std::span<const TokenId> b) {
    int64_t i = 0;
    while (i < static_cast<int64_t>(a.size()) && i < static_cast<int64_t>(b.size()) && a[i] == b[i]) ++i;
    return i;
  }
  int64_t longest_prefix(std::span<const TokenId> q) const {
    int64_t best = 0;
    for (auto& [ids, _] : seqs) best = std::max(best, common(ids, q));
    return best / page_size * page_size;
  }
  // slot that the cache must report for position `pos` of the best-matching sequence (all sequences that share
  // the first `pos+1` tokens necessarily share the slot, because the radix tree stores one slot per position).
  std::vector<SlotIdx> slots_for(std::span<const TokenId> q, int64_t len) const {
    for (auto& [ids, sl] : seqs)
      if (common(ids, q) >= len) return {sl.begin(), sl.begin() + len};
    return {};
  }
};
}  // namespace

class RadixProperty : public ::testing::TestWithParam<int> {};

TEST_P(RadixProperty, AgreesWithNaiveModelAndKeepsInvariants) {
  const int page_size = GetParam();
  std::mt19937 rng(12345 + page_size);
  RadixPrefixCache cache(page_size);
  NaiveModel model{page_size, {}};
  int32_t next_slot = 1000;
  std::vector<CacheHandlePtr> locked;
  auto rand_ids = [&](int max_len) {
    std::vector<TokenId> v(1 + rng() % static_cast<unsigned>(max_len));
    for (auto& x : v) x = static_cast<TokenId>(rng() % 3);  // tiny alphabet: heavy sharing, many splits
    return v;
  };

  for (int step = 0; step < 100000; ++step) {
    switch (rng() % 5) {
      case 0: {  // insert
        auto ids = rand_ids(10 * page_size);
        std::vector<SlotIdx> sl(ids.size());
        for (auto& s : sl) s = next_slot++;
        // The cache keeps the EXISTING slots for the shared prefix and stores the new ones only for the tail.
        const int64_t shared = model.longest_prefix(ids);
        auto r = cache.insert_prefix(ids, sl);
        ASSERT_EQ(r.cached_len, shared) << "step " << step;
        const int64_t aligned = static_cast<int64_t>(ids.size()) / page_size * page_size;
        std::vector<TokenId> new_ids(ids.begin(), ids.begin() + aligned);
        std::vector<SlotIdx> merged = model.slots_for(new_ids, shared);
        merged.insert(merged.end(), sl.begin() + shared, sl.begin() + aligned);
        if (aligned > shared) model.seqs.push_back({new_ids, merged});
        break;
      }
      case 1: {  // match + verify length and slots against the model
        auto ids = rand_ids(12 * page_size);
        auto m = cache.match_prefix(ids);
        const int64_t want = model.longest_prefix(ids);
        ASSERT_EQ(m.handle->cached_len(), want) << "step " << step;
        ASSERT_EQ(indices_of(*m.handle), model.slots_for(ids, want)) << "step " << step;
        break;
      }
      case 2: {  // lock a fresh match
        auto ids = rand_ids(12 * page_size);
        auto m = cache.match_prefix(ids);
        cache.lock_handle(*m.handle, false);
        locked.push_back(m.handle);
        break;
      }
      case 3: {  // unlock one
        if (locked.empty()) break;
        size_t i = rng() % locked.size();
        cache.lock_handle(*locked[i], true);
        locked.erase(locked.begin() + static_cast<long>(i));
        break;
      }
      case 4: {  // evict; the model must forget exactly what the cache gave back
        auto si = cache.size_info();
        if (si.evictable_size == 0) break;
        const int64_t want = 1 + static_cast<int64_t>(rng() % static_cast<unsigned>(si.evictable_size));
        auto freed = cache.evict(want);
        ASSERT_GE(static_cast<int64_t>(freed.size()), want);
        std::set<SlotIdx> gone(freed.begin(), freed.end());
        // Drop every model sequence at its first evicted position (the tree evicts suffix-first, so what remains of
        // a sequence is always a prefix of it).
        for (auto& [ids, sl] : model.seqs) {
          size_t keep = 0;
          while (keep < sl.size() && !gone.count(sl[keep])) ++keep;
          ids.resize(keep);
          sl.resize(keep);
        }
        std::erase_if(model.seqs, [](auto& p) { return p.first.empty(); });
        // Evicted slots must be unique and no longer reachable.
        ASSERT_EQ(gone.size(), freed.size()) << "duplicate slot returned by evict";
        break;
      }
    }
    if (step % 97 == 0) {
      ASSERT_NO_FATAL_FAILURE(cache.check_integrity());
      // total accounted size equals the number of distinct slots held by the model
      std::set<SlotIdx> held;
      for (auto& [_, sl] : model.seqs) held.insert(sl.begin(), sl.end());
      ASSERT_EQ(cache.size_info().total_size(), static_cast<int64_t>(held.size())) << "step " << step;
    }
  }
  for (auto& h : locked) cache.lock_handle(*h, true);
  cache.check_integrity();
  EXPECT_EQ(cache.size_info().protected_size, 0);
}

INSTANTIATE_TEST_SUITE_P(PageSizes, RadixProperty, ::testing::Values(1, 2, 4, 16));
