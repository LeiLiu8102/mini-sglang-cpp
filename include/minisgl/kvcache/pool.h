#pragma once
// python/minisgl/kvcache/mha_pool.py (MHAKVCache). Pure GPU storage: [2, L, pages, page_size, kv_heads, hd].
// `num_kv_heads` here must already be LOCAL (this rank's share, design.md Phase 8's div_even(...,
// allow_replicate=True) -- callers (Engine) divide it before constructing this, same convention as the TP-aware
// layers in layers/linear.h.
#include <ATen/ATen.h>

#include <cstdint>

namespace minisgl {

class KVCachePool {
 public:
  KVCachePool(int64_t num_kv_heads, int64_t num_layers, int64_t head_dim, int64_t num_pages, int64_t page_size,
              at::ScalarType dtype, at::Device device);

  at::Tensor k_cache(int64_t layer) const { return k_buf_[layer]; }
  at::Tensor v_cache(int64_t layer) const { return v_buf_[layer]; }

  // Writes k/v (each [T, kv_heads, hd] or [T, kv_heads*hd]) into the pool at `out_loc` (token-granular slot
  // indices, [T] int32/int64), for layer `layer`.
  //
  // DEVIATION from the original: python/minisgl/kernel/store.cu is a hand-written warp-per-token CUDA kernel.
  // We use at::Tensor::index_copy_ instead (an exact scatter write, numerically identical, just not as fast) --
  // see docs/spikes.md Phase 3b. Revisit if/when a perf pass needs it.
  void store_kv(const at::Tensor& k, const at::Tensor& v, const at::Tensor& out_loc, int64_t layer);

  at::Device device() const { return device_; }
  at::ScalarType dtype() const { return kv_buf_.scalar_type(); }
  int64_t num_layers() const { return num_layers_; }

 private:
  at::Tensor kv_buf_;  // [2, L, pages, page_size, kv_heads, hd]
  at::Tensor k_buf_, v_buf_;  // views into kv_buf_[0], kv_buf_[1]
  int64_t num_layers_;
  int64_t storage_tokens_;  // pages * page_size
  at::Device device_;
};

}  // namespace minisgl
