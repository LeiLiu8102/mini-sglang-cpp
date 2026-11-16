#pragma once
#include "minisgl/radix/prefix_cache.h"

namespace minisgl {

// python/minisgl/kvcache/naive_cache.py: never matches anything, never caches, cannot evict.
class NaiveCacheHandle final : public CacheHandle {
 public:
  NaiveCacheHandle() : CacheHandle(0) {}
  void matched_indices(std::vector<SlotIdx>&) const override {}
};

class NaivePrefixCache final : public PrefixCache {
 public:
  void lock_handle(const CacheHandle&, bool) override {}
  MatchResult match_prefix(std::span<const TokenId>) override { return {std::make_shared<NaiveCacheHandle>()}; }
  InsertResult insert_prefix(std::span<const TokenId>, std::span<const SlotIdx>) override {
    return {0, std::make_shared<NaiveCacheHandle>()};
  }
  std::vector<SlotIdx> evict(int64_t size) override;
  SizeInfo size_info() const override { return {0, 0}; }
  void check_integrity() const override {}
};

}  // namespace minisgl
