#pragma once
// Host-side scheduler managers (python/minisgl/scheduler/{table,cache,decode,prefill}.py).
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "minisgl/common/check.h"
#include "minisgl/radix/prefix_cache.h"
#include "minisgl/sched_core/req.h"

namespace minisgl {

// Row-major [rows, cols] matrix of KV slots. In Phase 3 this gets a GPU mirror; the scheduling logic only
// ever touches the host copy.
class PageTable {
 public:
  PageTable(int64_t rows, int64_t cols) : rows_(rows), cols_(cols), data_(static_cast<size_t>(rows * cols), 0) {}
  int64_t rows() const { return rows_; }
  int64_t cols() const { return cols_; }
  // Bounds are checked in every build: an out-of-range write here silently corrupts another request's row.
  SlotIdx& at(int64_t r, int64_t c) {
    MINISGL_CHECK(0 <= r && r < rows_ && 0 <= c && c < cols_, "PageTable index (", r, ",", c, ") outside [", rows_, ",", cols_, ")");
    return data_[static_cast<size_t>(r * cols_ + c)];
  }
  SlotIdx at(int64_t r, int64_t c) const {
    MINISGL_CHECK(0 <= r && r < rows_ && 0 <= c && c < cols_, "PageTable index (", r, ",", c, ") outside [", rows_, ",", cols_, ")");
    return data_[static_cast<size_t>(r * cols_ + c)];
  }
  SlotIdx* row(int64_t r) { return data_.data() + r * cols_; }
  const SlotIdx* row(int64_t r) const { return data_.data() + r * cols_; }
  const std::vector<SlotIdx>& raw() const { return data_; }

 private:
  int64_t rows_, cols_;
  std::vector<SlotIdx> data_;
};

// Rows of the page table / token pool handed out to requests. LIFO like the original (`list.pop()`).
// Like the original it owns the token pool (same shape as the page table, initialised to token 0 because the
// dummy request reads its input id from it).
class TableManager {
 public:
  TableManager(int64_t max_running_reqs, PageTable& page_table);
  int64_t available_size() const { return static_cast<int64_t>(free_.size()); }
  int32_t allocate();
  void free(int32_t slot);
  const std::vector<int32_t>& free_list() const { return free_; }  // read-only, for tests/diagnostics

  PageTable& page_table() { return page_table_; }
  PageTable& token_pool() { return token_pool_; }
  const PageTable& token_pool() const { return token_pool_; }

 private:
  std::vector<int32_t> free_;
  PageTable& page_table_;
  PageTable token_pool_;
};

struct PendingReq {
  int64_t uid = 0;
  std::vector<TokenId> input_ids;
  SamplingParams sampling;
  // Set while this request is being prefilled chunk by chunk. SHARED, not weak: between two scheduling steps
  // this is the only thing keeping the partially-prefilled Req (table row, locked cache handle, cached_len)
  // alive, because the batch that carried it has already been released. (design.md §4.2 said weak_ptr; wrong.)
  ReqPtr chunked_req;

  int64_t input_len() const { return static_cast<int64_t>(input_ids.size()); }
  int64_t output_len() const { return sampling.max_tokens; }
};

// python/minisgl/scheduler/cache.py. free_slots lives on the CPU (design.md §3.3 option B).
class CacheManager {
 public:
  CacheManager(int64_t num_pages, int page_size, PageTable& page_table, const std::string& cache_type);

  MatchResult match_req(const PendingReq& req);
  int64_t available_size() const;
  void lock(const CacheHandle& h) { prefix_cache_->lock_handle(h, false); }
  void unlock(const CacheHandle& h) { prefix_cache_->lock_handle(h, true); }
  void allocate_paged(const std::vector<ReqPtr>& reqs);
  void cache_req(Req& req, bool finished);
  void check_integrity() const;

  // Frees made while a LazyFree is alive are applied when it is destroyed (original: lazy_free_region()).
  class LazyFree {
   public:
    explicit LazyFree(CacheManager& m) : m_(m) { m_.lazy_ = &pending_; }
    ~LazyFree() {
      m_.lazy_ = nullptr;
      for (auto s : pending_) m_.free_slots_.push_back(s);
    }
    LazyFree(const LazyFree&) = delete;
    LazyFree& operator=(const LazyFree&) = delete;

   private:
    CacheManager& m_;
    std::vector<SlotIdx> pending_;
  };

  // test/diagnostic access
  std::vector<SlotIdx> allocate_pages(int64_t needed_pages) { return allocate(needed_pages); }
  std::vector<SlotIdx> page_to_token(const std::vector<SlotIdx>& pages) const;
  const std::deque<SlotIdx>& free_slots() const { return free_slots_; }
  PrefixCache& prefix_cache() { return *prefix_cache_; }
  SizeInfo prefix_cache_size_info() const { return prefix_cache_->size_info(); }
  // Tests only: swap in a decorated cache (e.g. a spy that records call order).
  void set_prefix_cache_for_test(std::unique_ptr<PrefixCache> c) { prefix_cache_ = std::move(c); }
  int page_size() const { return page_size_; }

 private:
  std::vector<SlotIdx> allocate(int64_t needed_pages);
  void free_tokens(const SlotIdx* indices, int64_t n);  // frees the page starting at every page_size-th index

  std::deque<SlotIdx> free_slots_;  // page-aligned slot ids, FIFO like the original tensor
  std::vector<SlotIdx>* lazy_ = nullptr;
  std::unique_ptr<PrefixCache> prefix_cache_;
  int64_t num_pages_;
  PageTable& page_table_;
  int page_size_;
};

class DecodeManager {
 public:
  explicit DecodeManager(int page_size) : page_size_(page_size) {}
  void filter_reqs(const std::vector<ReqPtr>& reqs);
  void remove_req(const ReqPtr& req) { running_.erase(req); }
  ReqPtr abort_req(int64_t uid);
  int64_t inflight_tokens() const;
  std::optional<Batch> schedule_next_batch() const;
  bool runnable() const { return !running_.empty(); }
  size_t size() const { return running_.size(); }
  std::vector<ReqPtr> running() const { return {running_.begin(), running_.end()}; }  // uid order

 private:
  // Ordered by uid (not by pointer!): iteration order must be identical on every TP rank (design.md §8.3).
  struct ByUid {
    bool operator()(const ReqPtr& a, const ReqPtr& b) const { return a->uid < b->uid; }  // uids are unique
  };
  std::set<ReqPtr, ByUid> running_;
  int page_size_;
};

class PrefillManager {
 public:
  PrefillManager(CacheManager& cache, TableManager& table, DecodeManager& decode)
      : cache_(cache), table_(table), decode_(decode) {}
  void add_one_req(int64_t uid, std::vector<TokenId> input_ids, SamplingParams sp);
  std::optional<Batch> schedule_next_batch(int64_t prefill_budget);
  // Returns the chunked Req if the aborted request was mid-prefill (caller must free its resources).
  ReqPtr abort_req(int64_t uid);
  bool runnable() const { return !pending_.empty(); }
  size_t pending_size() const { return pending_.size(); }
  const std::vector<PendingReq>& pending() const { return pending_; }

 private:
  struct Adder;
  CacheManager& cache_;
  TableManager& table_;
  DecodeManager& decode_;
  std::vector<PendingReq> pending_;
};

}  // namespace minisgl
