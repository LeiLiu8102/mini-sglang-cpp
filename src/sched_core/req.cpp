#include "minisgl/sched_core/req.h"

#include "minisgl/common/check.h"

namespace minisgl {

Req::Req(int64_t uid_, int32_t table_idx_, SamplingParams sp, std::vector<TokenId> ids, int64_t cached, int64_t out_len,
         CacheHandlePtr handle, bool chunked)
    : uid(uid_),
      table_idx(table_idx_),
      sampling(sp),
      output_len(out_len),
      is_chunked(chunked),
      input_ids(std::move(ids)),
      cached_len(cached),
      device_len(static_cast<int64_t>(input_ids.size())),
      cache_handle(std::move(handle)),
      initial_len_(input_ids.size()) {
  check_invariants();
}

void Req::append_host(TokenId t) {
  MINISGL_CHECK(!is_chunked, "ChunkedReq must not be sampled");
  input_ids.push_back(t);
}

void Req::check_invariants() const {
  MINISGL_CHECK(0 <= cached_len && cached_len < device_len && device_len <= max_device_len(),
                "Req invariant broken: cached_len=", cached_len, " device_len=", device_len,
                " max_device_len=", max_device_len());
}

}  // namespace minisgl
