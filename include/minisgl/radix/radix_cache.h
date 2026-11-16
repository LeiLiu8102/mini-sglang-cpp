#pragma once
#include <map>
#include <memory>
#include <vector>

#include "minisgl/radix/prefix_cache.h"

namespace minisgl {

// python/minisgl/kvcache/radix_cache.py. Ownership: parent owns children (unique_ptr); children keep a
// raw non-owning parent pointer. No cycles, no refcounted pointers inside the tree.
struct RadixNode {
  using Key = std::vector<TokenId>;  // first `page_size` tokens of the edge label

  std::vector<TokenId> key;     // edge label
  std::vector<SlotIdx> value;   // KV slots for the label; value.size() == key.size()
  RadixNode* parent = nullptr;  // null only for the root
  std::map<Key, std::unique_ptr<RadixNode>> children;  // ordered => deterministic traversal on every rank
  int64_t ref_count = 0;
  // Logical LRU clock (NOT wall-clock; deliberate deviation, see design.md §3.3): all nodes touched by
  // one tree walk share one tick, mirroring the original's single `tic` per walk.
  uint64_t timestamp = 0;
  uint64_t uid = 0;  // creation order; breaks timestamp ties so eviction order is a total order

  int64_t length() const { return static_cast<int64_t>(key.size()); }
  bool is_root() const { return parent == nullptr; }
  bool is_leaf() const { return children.empty(); }
};

class RadixHandle final : public CacheHandle {
 public:
  RadixHandle(int64_t cached_len, RadixNode* node) : CacheHandle(cached_len), node_(node) {}
  void matched_indices(std::vector<SlotIdx>& out) const override;
  RadixNode* node() const { return node_; }

 private:
  RadixNode* node_;  // non-owning; valid while the handle is locked
};

class RadixPrefixCache final : public PrefixCache {
 public:
  explicit RadixPrefixCache(int page_size);

  void lock_handle(const CacheHandle& handle, bool unlock) override;
  MatchResult match_prefix(std::span<const TokenId> ids) override;
  InsertResult insert_prefix(std::span<const TokenId> ids, std::span<const SlotIdx> indices) override;
  std::vector<SlotIdx> evict(int64_t size) override;
  SizeInfo size_info() const override { return {evictable_size_, protected_size_}; }
  void check_integrity() const override;

  // For tests/diagnostics.
  int64_t num_nodes() const;
  // Read-only view of the root, to let tests compare the whole tree structure without mutating state.
  const RadixNode& root() const { return *root_; }

 private:
  RadixNode::Key key_of(std::span<const TokenId> ids) const;
  std::pair<RadixNode*, int64_t> tree_walk(std::span<const TokenId> ids);
  RadixNode* split_at(RadixNode* node, int64_t pos);
  std::unique_ptr<RadixNode> make_node();

  int page_size_;
  int64_t evictable_size_ = 0;
  int64_t protected_size_ = 0;
  uint64_t clock_ = 0;
  uint64_t next_uid_ = 0;
  std::unique_ptr<RadixNode> root_;
};

}  // namespace minisgl
