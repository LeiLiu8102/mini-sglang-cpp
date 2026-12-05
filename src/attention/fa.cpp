#include "minisgl/attention/fa.h"

#include <algorithm>

#include "minisgl/common/check.h"
#include "minisgl/core/context.h"
#include "minisgl/kernels/sgl_ops.h"

namespace minisgl {

namespace {
// int32 vector -> pinned CPU tensor -> async H2D copy, matching the original's CPU_KWARGS pattern
// (torch.tensor(..., pin_memory=True).to(device, non_blocking=True)).
at::Tensor to_device_i32(const std::vector<int32_t>& v, at::Device device) {
  auto host = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
  std::copy(v.begin(), v.end(), host.data_ptr<int32_t>());
  return host.to(device, /*non_blocking=*/true);
}
std::vector<int32_t> cumsum0(const std::vector<int32_t>& v) {
  std::vector<int32_t> c(v.size() + 1, 0);
  for (size_t i = 0; i < v.size(); ++i) c[i + 1] = c[i] + v[i];
  return c;
}
}  // namespace

FACaptureData FACaptureData::create(int64_t max_bs, int64_t max_pages, at::Device device) {
  FACaptureData c;
  c.cache_seqlens = at::ones({max_bs}, at::TensorOptions().dtype(at::kInt).device(device));
  c.cu_seqlens_k = at::arange(0, max_bs + 1, at::TensorOptions().dtype(at::kInt).device(device));
  c.cu_seqlens_q = at::arange(0, max_bs + 1, at::TensorOptions().dtype(at::kInt).device(device));
  c.page_table = at::zeros({max_bs, max_pages}, at::TensorOptions().dtype(at::kInt).device(device));
  return c;
}

FlashAttentionBackend::FlashAttentionBackend(KVCachePool& kv, int64_t page_size, double softmax_scale,
                                             at::Tensor* page_table_tokens)
    : kv_(kv), page_size_(page_size), scale_(softmax_scale), page_table_tokens_(page_table_tokens) {}

at::Tensor FlashAttentionBackend::forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                          int64_t layer_id, ForwardBatch& batch) {
  const int64_t T = q.size(0);
  const int64_t hd = kv_.k_cache(0).size(-1);
  const int64_t nqo = q.size(-1) / hd, nkv = k.size(-1) / hd;
  kv_.store_kv(k.view({T, nkv, hd}), v.view({T, nkv, hd}), batch.out_loc, layer_id);

  auto* md = static_cast<FAMetadata*>(batch.attn_metadata.get());
  MINISGL_CHECK(md != nullptr, "FlashAttentionBackend::forward called without FAMetadata");

  kernels::FlashAttnArgs args;
  args.q = q.view({T, nqo, hd});
  args.k_cache = kv_.k_cache(layer_id);  // [pages, page_size, nkv, hd]
  args.v_cache = kv_.v_cache(layer_id);
  args.page_table = md->page_table;
  args.cache_seqlens = md->cache_seqlens;
  args.cu_seqlens_q = md->cu_seqlens_q;
  args.cu_seqlens_k_new = md->cu_seqlens_k;  // matches the original: cu_seqlens_k_new=cu_seqlens_k
  args.max_seqlen_q = md->max_seqlen_q;
  args.softmax_scale = scale_;
  args.causal = true;

  return kernels::flash_attn_with_kvcache(args).reshape({T, nqo * hd});
}

void FlashAttentionBackend::prepare_metadata(ForwardBatch& batch) {
  const auto& reqs = batch.padded_reqs;
  const int64_t bs = static_cast<int64_t>(reqs.size());
  std::vector<int32_t> seqlens_q(static_cast<size_t>(bs)), seqlens_k(static_cast<size_t>(bs)),
      cached_lens(static_cast<size_t>(bs));
  for (int64_t i = 0; i < bs; ++i) {
    const auto& r = reqs[static_cast<size_t>(i)];
    seqlens_q[static_cast<size_t>(i)] = static_cast<int32_t>(r->extend_len());
    seqlens_k[static_cast<size_t>(i)] = static_cast<int32_t>(r->device_len);
    cached_lens[static_cast<size_t>(i)] = static_cast<int32_t>(r->cached_len);
  }
  const int32_t max_seqlen_k = *std::max_element(seqlens_k.begin(), seqlens_k.end());
  const int32_t max_seqlen_q = *std::max_element(seqlens_q.begin(), seqlens_q.end());
  auto device = kv_.device();

  at::Tensor cu_seqlens_k = to_device_i32(cumsum0(seqlens_k), device);
  at::Tensor cu_seqlens_q;
  if (max_seqlen_q == 1) {
    cu_seqlens_q = at::arange(0, bs + 1, at::TensorOptions().dtype(at::kInt).device(device));
  } else if (std::all_of(cached_lens.begin(), cached_lens.end(), [](int32_t c) { return c == 0; })) {
    cu_seqlens_q = cu_seqlens_k;
  } else {
    cu_seqlens_q = to_device_i32(cumsum0(seqlens_q), device);
  }
  at::Tensor cache_seqlens = to_device_i32(seqlens_k, device);

  // page_table: slice the engine's token-granular global page table at stride page_size (the original's
  // "treat page_size = 1" comment -- the global table is addressed by raw token offset), then convert the
  // resulting token offsets to page indices.
  std::vector<at::Tensor> rows;
  rows.reserve(static_cast<size_t>(bs));
  for (int64_t i = 0; i < bs; ++i) {
    const auto& r = reqs[static_cast<size_t>(i)];
    rows.push_back(page_table_tokens_->index({r->table_idx, at::indexing::Slice(0, max_seqlen_k, page_size_)}));
  }
  at::Tensor page_table = at::stack(rows);
  if (page_size_ > 1) page_table = page_table.div(page_size_, "floor");

  auto md = std::make_unique<FAMetadata>();
  md->cu_seqlens_q = cu_seqlens_q;
  md->cu_seqlens_k = cu_seqlens_k;
  md->cache_seqlens = cache_seqlens;
  md->page_table = page_table;
  md->max_seqlen_q = max_seqlen_q;
  batch.attn_metadata = std::move(md);
}

void FlashAttentionBackend::init_capture_graph(int64_t max_seq_len, const std::vector<int64_t>& bs_list) {
  MINISGL_CHECK(!capture_.has_value(), "FlashAttentionBackend::init_capture_graph called twice");
  MINISGL_CHECK(!bs_list.empty(), "FlashAttentionBackend::init_capture_graph: bs_list must not be empty");
  const int64_t max_bs = *std::max_element(bs_list.begin(), bs_list.end());
  const int64_t max_pages = max_seq_len / page_size_;
  capture_ = FACaptureData::create(max_bs, max_pages, kv_.device());
  capture_bs_ = bs_list;
  std::sort(capture_bs_.begin(), capture_bs_.end());
}

// python's prepare_for_capture: builds FAMetadata directly from slices of the fixed capture buffers (NOT
// through prepare_metadata -- the dummy batch has no real page table row to read from). The graph bakes in
// these exact tensor addresses, which is why they must come from `capture_`, never freshly allocated.
void FlashAttentionBackend::prepare_for_capture(ForwardBatch& batch) {
  MINISGL_CHECK(capture_.has_value(), "FlashAttentionBackend::prepare_for_capture called before init_capture_graph");
  const int64_t bs = static_cast<int64_t>(batch.size());
  MINISGL_CHECK(std::find(capture_bs_.begin(), capture_bs_.end(), bs) != capture_bs_.end(),
                "FlashAttentionBackend::prepare_for_capture: bs=", bs, " was not in the captured bs list");
  auto md = std::make_unique<FAMetadata>();
  md->cu_seqlens_k = capture_->cu_seqlens_k.slice(0, 0, bs + 1);
  md->cu_seqlens_q = capture_->cu_seqlens_q.slice(0, 0, bs + 1);
  md->cache_seqlens = capture_->cache_seqlens.slice(0, 0, bs);
  md->page_table = capture_->page_table.slice(0, 0, bs);
  md->max_seqlen_q = 1;  // decode only
  batch.attn_metadata = std::move(md);
}

// python's prepare_for_replay: copies the metadata the normal prepare_metadata() already built for the real
// (padded) batch INTO the fixed capture buffers the graph reads from -- does NOT touch batch.attn_metadata
// itself, since the graph's replay doesn't re-read it (every address it needs was baked in at capture time).
void FlashAttentionBackend::prepare_for_replay(ForwardBatch& batch) {
  auto* md = static_cast<FAMetadata*>(batch.attn_metadata.get());
  MINISGL_CHECK(md != nullptr, "FlashAttentionBackend::prepare_for_replay called without FAMetadata");
  const int64_t bs = static_cast<int64_t>(batch.padded_size());
  MINISGL_CHECK(capture_.has_value() && std::find(capture_bs_.begin(), capture_bs_.end(), bs) != capture_bs_.end(),
                "FlashAttentionBackend::prepare_for_replay: bs=", bs, " was not in the captured bs list");
  const int64_t table_len = md->page_table.size(1);
  capture_->cu_seqlens_k.slice(0, 0, bs + 1).copy_(md->cu_seqlens_k);
  capture_->cache_seqlens.slice(0, 0, bs).copy_(md->cache_seqlens);
  capture_->page_table.slice(0, 0, bs).slice(1, 0, table_len).copy_(md->page_table);
}

}  // namespace minisgl
