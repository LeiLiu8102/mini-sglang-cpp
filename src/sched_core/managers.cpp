#include "minisgl/sched_core/managers.h"

#include <algorithm>
#include <numeric>

#include "minisgl/common/check.h"
#include "minisgl/common/error.h"

namespace minisgl {

namespace {
int64_t div_ceil(int64_t a, int64_t b) { return (a + b - 1) / b; }
}  // namespace

// ----------------------------------------------------------------------------------------------- TableManager
TableManager::TableManager(int64_t max_running_reqs, PageTable& page_table)
    : page_table_(page_table), token_pool_(page_table.rows(), page_table.cols()) {
  free_.resize(static_cast<size_t>(max_running_reqs));
  std::iota(free_.begin(), free_.end(), 0);  // pop_back() hands out the highest index first, like list.pop()
}

int32_t TableManager::allocate() {
  MINISGL_CHECK(!free_.empty(), "no free table slot");
  int32_t s = free_.back();
  free_.pop_back();
  return s;
}

void TableManager::free(int32_t slot) { free_.push_back(slot); }

// ---------------------------------------------------------------------------------------------- CacheManager
CacheManager::CacheManager(int64_t num_pages, int page_size, PageTable& page_table, const std::string& cache_type)
    : prefix_cache_(create_prefix_cache(cache_type, page_size)),
      num_pages_(num_pages),
      page_table_(page_table),
      page_size_(page_size) {
  for (int64_t i = 0; i < num_pages; ++i) free_slots_.push_back(static_cast<SlotIdx>(i * page_size));
}

MatchResult CacheManager::match_req(const PendingReq& req) {
  const int64_t input_len = req.input_len();
  MINISGL_CHECK(input_len > 0, "Input length must be greater than 0.");
  // The last token is never matched: it must be computed to produce the first output.
  return prefix_cache_->match_prefix(std::span<const TokenId>(req.input_ids.data(), static_cast<size_t>(input_len - 1)));
}

int64_t CacheManager::available_size() const {
  return prefix_cache_->size_info().evictable_size + static_cast<int64_t>(free_slots_.size()) * page_size_;
}

std::vector<SlotIdx> CacheManager::page_to_token(const std::vector<SlotIdx>& pages) const {
  if (page_size_ == 1) return pages;
  std::vector<SlotIdx> out;
  out.reserve(pages.size() * static_cast<size_t>(page_size_));
  for (SlotIdx p : pages)
    for (int o = 0; o < page_size_; ++o) out.push_back(p + o);
  return out;
}

std::vector<SlotIdx> CacheManager::allocate(int64_t needed_pages) {
  const int64_t free_pages = static_cast<int64_t>(free_slots_.size());
  if (needed_pages > free_pages) {
    auto evicted = prefix_cache_->evict((needed_pages - free_pages) * page_size_);
    for (size_t i = 0; i < evicted.size(); i += static_cast<size_t>(page_size_)) free_slots_.push_back(evicted[i]);
    MINISGL_CHECK(static_cast<int64_t>(free_slots_.size()) >= needed_pages, "Eviction did not free enough space.");
  }
  std::vector<SlotIdx> out(free_slots_.begin(), free_slots_.begin() + needed_pages);
  free_slots_.erase(free_slots_.begin(), free_slots_.begin() + needed_pages);
  return out;
}

void CacheManager::free_tokens(const SlotIdx* indices, int64_t n) {
  for (int64_t i = 0; i < n; i += page_size_) {
    if (lazy_) lazy_->push_back(indices[i]);
    else free_slots_.push_back(indices[i]);
  }
}

void CacheManager::allocate_paged(const std::vector<ReqPtr>& reqs) {
  struct Info { int32_t table_idx; int64_t first_page, last_page; };
  int64_t needed_pages = 0;
  std::vector<Info> info;
  for (const auto& req : reqs) {
    const int64_t first = div_ceil(req->cached_len, page_size_);
    const int64_t last = div_ceil(req->device_len, page_size_);
    if (last > first) {
      needed_pages += last - first;
      info.push_back({req->table_idx, first, last});
    }
  }
  if (needed_pages == 0) return;
  const auto allocated = page_to_token(allocate(needed_pages));
  // write the freshly allocated token slots into each request's row, in order
  size_t off = 0;
  for (const auto& i : info) {
    for (int64_t pos = i.first_page * page_size_; pos < i.last_page * page_size_; ++pos)
      page_table_.at(i.table_idx, pos) = allocated[off++];
  }
  MINISGL_CHECK(off == allocated.size(), "Mismatch in allocated tokens and filled tokens.");
}

void CacheManager::cache_req(Req& req, bool finished) {
  // Regions of a request's page_table row (see the long comment in the original cache_req):
  //   [0, old_handle.cached_len)                       already in the prefix cache before prefill
  //   [old_handle.cached_len, req.cached_len)          allocated for this request
  //   [old_handle.cached_len, cached_len)              someone else cached it meanwhile -> must free (leak otherwise)
  //   [cached_len, new_handle.cached_len)              newly inserted into the prefix cache
  //   [new_handle.cached_len, req.cached_len)          tail that cannot be inserted (partial page) -> free if finished
  const std::span<const TokenId> insert_ids(req.input_ids.data(), static_cast<size_t>(req.cached_len));
  const SlotIdx* row = page_table_.row(req.table_idx);
  const std::span<const SlotIdx> page_indices(row, static_cast<size_t>(req.cached_len));
  auto old_handle = req.cache_handle;
  auto result = prefix_cache_->insert_prefix(insert_ids, page_indices);
  unlock(*old_handle);  // only now: all operations that needed the old handle are done
  free_tokens(row + old_handle->cached_len(), result.cached_len - old_handle->cached_len());
  if (finished) {
    free_tokens(row + result.handle->cached_len(), req.cached_len - result.handle->cached_len());
  } else {
    req.cache_handle = result.handle;
    lock(*req.cache_handle);
  }
}

void CacheManager::check_integrity() const {
  prefix_cache_->check_integrity();
  const int64_t cache_pages = prefix_cache_->size_info().total_size() / page_size_;
  if (static_cast<int64_t>(free_slots_.size()) + cache_pages != num_pages_)
    throw Error("CacheManager integrity check failed: free_pages(" + std::to_string(free_slots_.size()) +
                ") + cache_pages(" + std::to_string(cache_pages) + ") != num_pages(" + std::to_string(num_pages_) + ")");
  if (page_size_ > 1)
    for (SlotIdx s : free_slots_) MINISGL_CHECK(s % page_size_ == 0, "free slot not page aligned");
}

// ---------------------------------------------------------------------------------------------- DecodeManager
void DecodeManager::filter_reqs(const std::vector<ReqPtr>& reqs) {
  // running = {r in running ∪ reqs : r.can_decode}
  for (const auto& r : reqs) running_.insert(r);
  for (auto it = running_.begin(); it != running_.end();) it = (*it)->can_decode() ? std::next(it) : running_.erase(it);
}

ReqPtr DecodeManager::abort_req(int64_t uid) {
  for (auto it = running_.begin(); it != running_.end(); ++it)
    if ((*it)->uid == uid) {
      ReqPtr r = *it;
      running_.erase(it);
      return r;
    }
  return nullptr;
}

int64_t DecodeManager::inflight_tokens() const {
  int64_t reserved = static_cast<int64_t>(page_size_ - 1) * static_cast<int64_t>(running_.size());  // 1 page reserved
  for (const auto& r : running_) reserved += r->remain_len();
  return reserved;
}

std::optional<Batch> DecodeManager::schedule_next_batch() const {
  if (!runnable()) return std::nullopt;
  return Batch{std::vector<ReqPtr>(running_.begin(), running_.end()), Batch::Phase::Decode};  // already uid-sorted
}

// ---------------------------------------------------------------------------------------------- PrefillManager
void PrefillManager::add_one_req(int64_t uid, std::vector<TokenId> input_ids, SamplingParams sp) {
  pending_.push_back(PendingReq{uid, std::move(input_ids), sp, nullptr});
}

ReqPtr PrefillManager::abort_req(int64_t uid) {
  for (size_t i = 0; i < pending_.size(); ++i)
    if (pending_[i].uid == uid) {
      ReqPtr r = pending_[i].chunked_req;
      pending_.erase(pending_.begin() + static_cast<long>(i));
      return r;
    }
  return nullptr;
}

// python/minisgl/scheduler/prefill.py PrefillAdder
struct PrefillManager::Adder {
  int64_t token_budget;
  int64_t reserved_size;
  CacheManager& cache;
  TableManager& table;

  struct Resource { CacheHandlePtr handle; int32_t table_idx; };

  std::optional<Resource> try_allocate_one(const PendingReq& req) {
    if (table.available_size() == 0) return std::nullopt;
    auto handle = cache.match_req(req).handle;  // TODO(original): host cache match
    const int64_t cached_len = handle->cached_len();
    const int64_t extend_len = req.input_len() - cached_len;
    const int64_t estimated_len = extend_len + req.output_len();

    if (estimated_len + reserved_size > cache.available_size()) return std::nullopt;
    cache.lock(*handle);
    // Locking turns evictable tokens into protected ones, which shrinks available_size: re-check.
    if (estimated_len + reserved_size > cache.available_size()) {
      cache.unlock(*handle);
      return std::nullopt;
    }
    const int32_t table_idx = table.allocate();
    if (cached_len > 0) {  // seed the cached part of this request's row
      for (int64_t i = 0; i < cached_len; ++i) table.token_pool().at(table_idx, i) = req.input_ids[static_cast<size_t>(i)];
      std::vector<SlotIdx> matched;
      handle->matched_indices(matched);
      for (int64_t i = 0; i < cached_len; ++i) table.page_table().at(table_idx, i) = matched[static_cast<size_t>(i)];
    }
    return Resource{handle, table_idx};
  }

  ReqPtr add_one_req(const PendingReq& pending, CacheHandlePtr handle, int32_t table_idx, int64_t cached_len) {
    const int64_t remain_len = pending.input_len() - cached_len;
    const int64_t chunk_size = std::min(token_budget, remain_len);
    const bool is_chunked = chunk_size < remain_len;
    token_budget -= chunk_size;
    reserved_size += remain_len + pending.output_len();
    // only the token ids are written now; pages are allocated later by the scheduler
    for (int64_t i = cached_len; i < cached_len + chunk_size; ++i)
      table.token_pool().at(table_idx, i) = pending.input_ids[static_cast<size_t>(i)];
    std::vector<TokenId> ids(pending.input_ids.begin(), pending.input_ids.begin() + cached_len + chunk_size);
    return std::make_shared<Req>(pending.uid, table_idx, pending.sampling, std::move(ids), cached_len, pending.output_len(),
                                 std::move(handle), is_chunked);
  }

  ReqPtr try_add_one(const PendingReq& pending) {
    if (token_budget <= 0) return nullptr;
    if (pending.chunked_req) {  // continue a partially prefilled request
      const Req& c = *pending.chunked_req;
      return add_one_req(pending, c.cache_handle, c.table_idx, c.cached_len);
    }
    if (auto res = try_allocate_one(pending))
      return add_one_req(pending, res->handle, res->table_idx, res->handle->cached_len());
    return nullptr;
  }
};

std::optional<Batch> PrefillManager::schedule_next_batch(int64_t prefill_budget) {
  if (pending_.empty()) return std::nullopt;
  Adder adder{prefill_budget, decode_.inflight_tokens(), cache_, table_};  // reserve for in-flight decodes
  std::vector<ReqPtr> reqs;
  std::vector<PendingReq> chunked_list;
  for (auto& pending : pending_) {
    ReqPtr req = adder.try_add_one(pending);
    if (!req) break;  // cannot add more requests
    pending.chunked_req = nullptr;
    if (req->is_chunked) {
      pending.chunked_req = req;
      chunked_list.push_back(pending);
    }
    reqs.push_back(std::move(req));
  }
  if (reqs.empty()) return std::nullopt;
  // pending = chunked ones first (they must continue next step), then the untouched tail
  std::vector<PendingReq> next = std::move(chunked_list);
  for (size_t i = reqs.size(); i < pending_.size(); ++i) next.push_back(std::move(pending_[i]));
  pending_ = std::move(next);
  return Batch{std::move(reqs), Batch::Phase::Prefill};
}

}  // namespace minisgl
