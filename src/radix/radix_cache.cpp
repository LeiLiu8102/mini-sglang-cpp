#include "minisgl/radix/radix_cache.h"

#include <algorithm>
#include <queue>

#include "minisgl/common/check.h"
#include "minisgl/common/error.h"

namespace minisgl {

void RadixHandle::matched_indices(std::vector<SlotIdx>& out) const {
  // Walk to the root collecting segments, then append them root-first.
  std::vector<const RadixNode*> path;
  for (const RadixNode* n = node_; !n->is_root(); n = n->parent) path.push_back(n);
  for (auto it = path.rbegin(); it != path.rend(); ++it) out.insert(out.end(), (*it)->value.begin(), (*it)->value.end());
}

RadixPrefixCache::RadixPrefixCache(int page_size) : page_size_(page_size) {
  MINISGL_CHECK(page_size >= 1);
  root_ = make_node();
  root_->ref_count = 1;  // root is always protected
}

std::unique_ptr<RadixNode> RadixPrefixCache::make_node() {
  auto n = std::make_unique<RadixNode>();
  n->uid = next_uid_++;
  n->timestamp = clock_;
  return n;
}

RadixNode::Key RadixPrefixCache::key_of(std::span<const TokenId> ids) const {
  MINISGL_CHECK(static_cast<int64_t>(ids.size()) >= page_size_);
  return RadixNode::Key(ids.begin(), ids.begin() + page_size_);
}

void RadixPrefixCache::lock_handle(const CacheHandle& handle, bool unlock) {
  auto* h = dynamic_cast<const RadixHandle*>(&handle);
  MINISGL_CHECK(h != nullptr, "RadixPrefixCache got a foreign handle");
  RadixNode* node = h->node();
  if (unlock) {
    for (; !node->is_root(); node = node->parent) {
      node->ref_count -= 1;
      MINISGL_CHECK(node->ref_count >= 0, "unlock without lock");
      if (node->ref_count == 0) {
        evictable_size_ += node->length();
        protected_size_ -= node->length();
      }
    }
  } else {
    for (; !node->is_root(); node = node->parent) {
      if (node->ref_count == 0) {
        evictable_size_ -= node->length();
        protected_size_ += node->length();
      }
      node->ref_count += 1;
    }
  }
}

// Splits `node` at `pos`: a new node takes the first `pos` tokens and becomes `node`'s parent;
// `node` keeps the rest. The new node inherits ref_count (everyone who locked `node` also locked its prefix).
RadixNode* RadixPrefixCache::split_at(RadixNode* node, int64_t pos) {
  MINISGL_CHECK(0 < pos && pos < node->length());
  RadixNode* parent = node->parent;

  auto fresh = make_node();
  fresh->timestamp = node->timestamp;  // original: RadixTreeNode(key_fn, self.timestamp)
  fresh->key.assign(node->key.begin(), node->key.begin() + pos);
  fresh->value.assign(node->value.begin(), node->value.begin() + pos);
  fresh->ref_count = node->ref_count;
  fresh->parent = parent;

  node->key.erase(node->key.begin(), node->key.begin() + pos);
  node->value.erase(node->value.begin(), node->value.begin() + pos);

  // Detach `node` from parent (keyed by its OLD first page), re-key under `fresh`.
  auto old_key = RadixNode::Key(fresh->key.begin(), fresh->key.begin() + page_size_);
  auto owned = std::move(parent->children.at(old_key));
  RadixNode* fresh_raw = fresh.get();
  parent->children[old_key] = std::move(fresh);

  owned->parent = fresh_raw;
  auto new_key = RadixNode::Key(owned->key.begin(), owned->key.begin() + page_size_);
  fresh_raw->children[new_key] = std::move(owned);
  return fresh_raw;
}

std::pair<RadixNode*, int64_t> RadixPrefixCache::tree_walk(std::span<const TokenId> ids) {
  int64_t prefix_len = 0;
  const int64_t n = static_cast<int64_t>(ids.size());
  RadixNode* node = root_.get();
  const uint64_t tic = ++clock_;  // one tick per walk, shared by every node touched

  while (prefix_len < n) {
    auto rest = ids.subspan(static_cast<size_t>(prefix_len));
    if (static_cast<int64_t>(rest.size()) < page_size_) return {node, prefix_len};
    auto it = node->children.find(key_of(rest));
    if (it == node->children.end()) return {node, prefix_len};
    node = it->second.get();

    // first differing position between the edge label and the remaining input
    int64_t common = std::min<int64_t>(node->length(), static_cast<int64_t>(rest.size()));
    int64_t match_len = std::mismatch(node->key.begin(), node->key.begin() + common, rest.begin()).first - node->key.begin();
    match_len = match_len / page_size_ * page_size_;  // align_down
    prefix_len += match_len;

    if (match_len != node->length()) {
      node = split_at(node, match_len);
      node->timestamp = tic;
      return {node, prefix_len};
    }
    node->timestamp = tic;
  }
  return {node, prefix_len};
}

MatchResult RadixPrefixCache::match_prefix(std::span<const TokenId> ids) {
  auto [node, prefix_len] = tree_walk(ids);
  return {std::make_shared<RadixHandle>(prefix_len, node)};
}

InsertResult RadixPrefixCache::insert_prefix(std::span<const TokenId> ids, std::span<const SlotIdx> indices) {
  MINISGL_CHECK(ids.size() == indices.size());
  const int64_t insert_len = static_cast<int64_t>(ids.size()) / page_size_ * page_size_;
  ids = ids.first(static_cast<size_t>(insert_len));
  indices = indices.first(static_cast<size_t>(insert_len));
  auto [node, prefix_len] = tree_walk(ids);
  if (prefix_len != insert_len) {  // prefix_len < insert_len
    auto fresh = make_node();
    fresh->key.assign(ids.begin() + prefix_len, ids.end());
    fresh->value.assign(indices.begin() + prefix_len, indices.end());  // copy: caller's span may be reused
    fresh->parent = node;
    RadixNode* raw = fresh.get();
    node->children[RadixNode::Key(raw->key.begin(), raw->key.begin() + page_size_)] = std::move(fresh);
    evictable_size_ += raw->length();
    node = raw;
  }
  return {prefix_len, std::make_shared<RadixHandle>(insert_len, node)};
}

std::vector<SlotIdx> RadixPrefixCache::evict(int64_t size) {
  if (size == 0) return {};
  if (size > evictable_size_)
    throw Error("Cannot evict " + std::to_string(size) + ", only " + std::to_string(evictable_size_) + " is evictable");

  // Min-heap on (timestamp, uid): oldest first.
  // Today two evictable leaves can never share a timestamp: a walk stamps one root-to-node path (at most one
  // leaf), and every make_node()/walk advances the clock (measured: 0 ties over a few hundred random
  // evictions). `uid` is kept as a cheap guard anyway -- std::priority_queue gives no stable order for equal
  // keys, and a rank-dependent eviction order would desynchronise the TP ranks' free lists. The
  // MINISGL_DCHECK below turns a future violation of the "no ties" premise into a loud failure.
  auto older = [](const RadixNode* a, const RadixNode* b) {
    return a->timestamp != b->timestamp ? a->timestamp > b->timestamp : a->uid > b->uid;
  };
  std::priority_queue<RadixNode*, std::vector<RadixNode*>, decltype(older)> heap(older);
  std::vector<RadixNode*> stack{root_.get()};
  while (!stack.empty()) {  // collect evictable leaves
    RadixNode* n = stack.back();
    stack.pop_back();
    if (n->is_leaf()) {
      if (n->ref_count == 0 && !n->is_root()) heap.push(n);
    } else {
      for (auto& [_, c] : n->children) stack.push_back(c.get());
    }
  }

  {
    std::vector<uint64_t> stamps;
    auto copy = heap;
    while (!copy.empty()) { stamps.push_back(copy.top()->timestamp); copy.pop(); }
    for (size_t i = 1; i < stamps.size(); ++i)
      MINISGL_CHECK(stamps[i] != stamps[i - 1], "timestamp tie among evictable leaves: premise of deterministic LRU broken");
  }
  std::vector<SlotIdx> evicted;
  int64_t evicted_size = 0;
  while (evicted_size < size) {
    MINISGL_CHECK(!heap.empty(), "cannot evict enough cache");
    RadixNode* node = heap.top();
    heap.pop();
    MINISGL_CHECK(node->ref_count == 0 && node->is_leaf() && !node->is_root());
    evicted_size += node->length();
    evicted.insert(evicted.end(), node->value.begin(), node->value.end());
    evictable_size_ -= node->length();
    RadixNode* parent = node->parent;
    parent->children.erase(RadixNode::Key(node->key.begin(), node->key.begin() + page_size_));  // frees `node`
    if (parent->is_leaf() && parent->ref_count == 0 && !parent->is_root()) heap.push(parent);
  }
  return evicted;
}

int64_t RadixPrefixCache::num_nodes() const {
  int64_t n = 0;
  std::vector<const RadixNode*> st{root_.get()};
  while (!st.empty()) {
    const RadixNode* x = st.back();
    st.pop_back();
    ++n;
    for (const auto& [_, c] : x->children) st.push_back(c.get());
  }
  return n - 1;  // exclude root
}

// Structural invariants (the original's check_integrity is a no-op; ours actually checks).
void RadixPrefixCache::check_integrity() const {
  int64_t evictable = 0, protected_ = 0;
  std::vector<const RadixNode*> st{root_.get()};
  while (!st.empty()) {
    const RadixNode* n = st.back();
    st.pop_back();
    if (!n->is_root()) {
      MINISGL_CHECK(n->key.size() == n->value.size(), "key/value length mismatch");
      MINISGL_CHECK(n->length() > 0 && n->length() % page_size_ == 0, "node length not page aligned");
      MINISGL_CHECK(n->ref_count >= 0);
      (n->ref_count == 0 ? evictable : protected_) += n->length();
    }
    for (const auto& [k, c] : n->children) {
      MINISGL_CHECK(c->parent == n, "broken parent link");
      MINISGL_CHECK(k == RadixNode::Key(c->key.begin(), c->key.begin() + page_size_), "child keyed by wrong page");
      // a locked child implies a locked parent (locks cover the whole path to the root)
      if (!n->is_root()) MINISGL_CHECK(c->ref_count <= n->ref_count, "child more locked than its parent");
      st.push_back(c.get());
    }
  }
  MINISGL_CHECK(evictable == evictable_size_, "evictable_size drifted");
  MINISGL_CHECK(protected_ == protected_size_, "protected_size drifted");
}

}  // namespace minisgl
