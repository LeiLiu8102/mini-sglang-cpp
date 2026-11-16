#pragma once
// Host-side request state (python/minisgl/core.py Req/Batch). No tensors: the scheduler core only needs
// integers; Phase 3 adds GPU buffers around it.
#include <cstdint>
#include <memory>
#include <vector>

#include "minisgl/message/types.h"
#include "minisgl/radix/prefix_cache.h"

namespace minisgl {

// Explicit lifecycle so "freed twice" is an observable, testable state error instead of something the
// original avoids with a `finished_reqs` set (design.md §4.2).
enum class ReqState { Prefilling, Decoding, Finished, Freed };

struct Req {
  // fixed at construction
  int64_t uid = 0;
  int32_t table_idx = 0;
  SamplingParams sampling;
  int64_t output_len = 0;  // = max_tokens (already clipped by the scheduler)
  bool is_chunked = false;  // original: ChunkedReq subclass. Same data, different behaviour => flag, not inheritance.

  // evolves with scheduling
  std::vector<TokenId> input_ids;  // host token history
  int64_t cached_len = 0;
  int64_t device_len = 0;
  CacheHandlePtr cache_handle;  // currently held (locked) handle
  ReqState state = ReqState::Prefilling;

  Req(int64_t uid_, int32_t table_idx_, SamplingParams sp, std::vector<TokenId> ids, int64_t cached, int64_t out_len,
      CacheHandlePtr handle, bool chunked = false);

  int64_t max_device_len() const { return static_cast<int64_t>(initial_len_) + output_len; }
  int64_t remain_len() const { return max_device_len() - device_len; }
  int64_t extend_len() const { return device_len - cached_len; }
  // original: ChunkedReq.can_decode is always False so it never enters the decode manager
  bool can_decode() const { return !is_chunked && remain_len() > 0; }
  void complete_one() {
    cached_len = device_len;
    device_len += 1;
  }
  // original: ChunkedReq.append_host raises
  void append_host(TokenId t);
  void check_invariants() const;  // 0 <= cached_len < device_len <= max_device_len

 private:
  size_t initial_len_;
};
using ReqPtr = std::shared_ptr<Req>;

struct Batch {
  std::vector<ReqPtr> reqs;
  enum class Phase { Prefill, Decode } phase;
  bool is_prefill() const { return phase == Phase::Prefill; }
  bool is_decode() const { return phase == Phase::Decode; }
  size_t size() const { return reqs.size(); }
};

}  // namespace minisgl
