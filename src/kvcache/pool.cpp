#include "minisgl/kvcache/pool.h"

namespace minisgl {

KVCachePool::KVCachePool(int64_t num_kv_heads, int64_t num_layers, int64_t head_dim, int64_t num_pages,
                         int64_t page_size, at::ScalarType dtype, at::Device device)
    : num_layers_(num_layers), storage_tokens_(num_pages * page_size), device_(device) {
  kv_buf_ = at::empty({2, num_layers, num_pages, page_size, num_kv_heads, head_dim},
                      at::TensorOptions().dtype(dtype).device(device));
  k_buf_ = kv_buf_[0];
  v_buf_ = kv_buf_[1];
}

void KVCachePool::store_kv(const at::Tensor& k, const at::Tensor& v, const at::Tensor& out_loc, int64_t layer) {
  auto kc = k_buf_[layer].view({storage_tokens_, -1});
  auto vc = v_buf_[layer].view({storage_tokens_, -1});
  auto idx = out_loc.to(at::kLong);
  kc.index_copy_(0, idx, k.reshape({k.size(0), -1}));
  vc.index_copy_(0, idx, v.reshape({v.size(0), -1}));
}

}  // namespace minisgl
