#pragma once
// L0 prefix cache interfaces (python/minisgl/kvcache/base.py). No tensors: a prefix cache stores
// *indices* (token slots in the KV pool), so it is pure logic and testable without a GPU.
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "minisgl/common/registry.h"

namespace minisgl {

using TokenId = int32_t;
using SlotIdx = int32_t;  // token slot in the KV pool (page_size == 1 view)

struct SizeInfo {
  int64_t evictable_size = 0;
  int64_t protected_size = 0;
  int64_t total_size() const { return evictable_size + protected_size; }
  bool operator==(const SizeInfo&) const = default;
};

// Opaque, immutable token for "a matched prefix". Valid to dereference only while locked
// (see PrefixCache::lock_handle). Subclasses carry cache-specific data.
class CacheHandle {
 public:
  explicit CacheHandle(int64_t cached_len) : cached_len_(cached_len) {}
  virtual ~CacheHandle() = default;
  int64_t cached_len() const { return cached_len_; }
  // Appends the slot indices of the matched prefix (length == cached_len) to `out`.
  virtual void matched_indices(std::vector<SlotIdx>& out) const = 0;

 private:
  int64_t cached_len_;
};
// Shared: a Req, a PendingReq's chunked state and a cache-manager call may all hold one. The handle
// owns no tree memory (RadixHandle points at nodes kept alive by the lock refcount), so sharing it is cheap.
using CacheHandlePtr = std::shared_ptr<const CacheHandle>;

struct MatchResult {
  CacheHandlePtr handle;
};
struct InsertResult {
  int64_t cached_len = 0;  // length that was ALREADY in the cache before this insert (caller must free it)
  CacheHandlePtr handle;
};

class PrefixCache {
 public:
  virtual ~PrefixCache() = default;
  // Lock/unlock only changes accounting (evictable <-> protected); a locked handle's nodes cannot be evicted.
  virtual void lock_handle(const CacheHandle& handle, bool unlock) = 0;
  virtual MatchResult match_prefix(std::span<const TokenId> ids) = 0;
  virtual InsertResult insert_prefix(std::span<const TokenId> ids, std::span<const SlotIdx> indices) = 0;
  // Frees at least `size` slots; may free more. Throws Error if size > evictable.
  virtual std::vector<SlotIdx> evict(int64_t size) = 0;
  virtual SizeInfo size_info() const = 0;
  virtual void check_integrity() const = 0;
};

// page_size is explicit (the Python original reads a global ctx; we pass dependencies explicitly).
using PrefixCacheFactory = std::function<std::unique_ptr<PrefixCache>(int page_size)>;
struct PrefixCacheTag {};
using PrefixCacheRegistry = Registry<PrefixCacheFactory, PrefixCacheTag>;

std::unique_ptr<PrefixCache> create_prefix_cache(const std::string& type, int page_size);

}  // namespace minisgl
