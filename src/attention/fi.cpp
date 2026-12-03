#include "minisgl/attention/fi.h"

#include <algorithm>

#include "minisgl/common/check.h"
#include "minisgl/core/context.h"

namespace minisgl {

namespace {
// Pinned CPU tensor, filled from a host vector, with an async H2D copy -- matching fa.cpp's to_device_i32,
// except the pinned host tensor itself is also kept (FIMetadata needs it for kernels::fi::plan()'s host-side
// args; fa.cpp's equivalent only needs the device copy).
at::Tensor pinned_i32(const std::vector<int32_t>& v) {
  auto host = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
  std::copy(v.begin(), v.end(), host.data_ptr<int32_t>());
  return host;
}
std::vector<int32_t> cumsum0(const std::vector<int32_t>& v) {
  std::vector<int32_t> c(v.size() + 1, 0);
  for (size_t i = 0; i < v.size(); ++i) c[i + 1] = c[i] + v[i];
  return c;
}
// Flattens a [pages, page_size, heads, hd] KV cache into [pages*page_size, 1, heads, hd]: this adapter treats
// page_size == 1 throughout (python/minisgl/attention/fi.py's FlashInferBackend._flatten_cache comment: "treat
// page = 1"), so the KV pool's own page_size (which may be > 1 for the fa backend) is folded away here.
at::Tensor flatten_cache(const at::Tensor& cache) {
  return cache.reshape({-1, 1, cache.size(-2), cache.size(-1)});
}
}  // namespace

FlashInferBackend::FlashInferBackend(KVCachePool& kv, double softmax_scale, at::Tensor* page_table_tokens)
    : kv_(kv), scale_(softmax_scale), page_table_tokens_(page_table_tokens) {}

void FlashInferBackend::ensure_workspace(at::Device device) {
  if (workspace_ready_) return;
  // Sizes mirror python/minisgl/attention/fi.py's FlashInferBackend.__init__.
  float_workspace_ = at::empty({128 * 1024 * 1024}, at::TensorOptions().dtype(at::kByte).device(device));
  int_workspace_ = at::empty({8 * 1024 * 1024}, at::TensorOptions().dtype(at::kByte).device(device));
  pinned_int_workspace_ = at::empty({8 * 1024 * 1024}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
  workspace_ready_ = true;
}

at::Tensor FlashInferBackend::forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                      int64_t layer_id, ForwardBatch& batch) {
  const int64_t T = q.size(0);
  const int64_t hd = kv_.k_cache(0).size(-1);
  const int64_t nqo = q.size(-1) / hd, nkv = k.size(-1) / hd;
  kv_.store_kv(k.view({T, nkv, hd}), v.view({T, nkv, hd}), batch.out_loc, layer_id);

  auto* md = static_cast<FIMetadata*>(batch.attn_metadata.get());
  MINISGL_CHECK(md != nullptr, "FlashInferBackend::forward called without FIMetadata");

  // Plan once per batch, not once per layer (python/minisgl/attention/fi.py's _initialize_metadata_once):
  // planning writes into pinned_int_workspace_ and launches an async H2D copy, so re-running it on every
  // layer would both waste work and risk racing a still-in-flight copy from the previous layer's plan.
  if (!md->plan_info) {
    kernels::fi::PlanArgs pa;
    pa.float_workspace = float_workspace_;
    pa.int_workspace = int_workspace_;
    pa.pinned_int_workspace = pinned_int_workspace_;
    pa.qo_indptr_host = md->qo_indptr_host;
    pa.kv_indptr_host = md->kv_indptr_host;
    pa.kv_lens_host = md->kv_lens_host;
    pa.total_num_rows = md->total_num_rows;
    pa.batch_size = md->batch_size;
    pa.num_qo_heads = nqo;
    pa.num_kv_heads = nkv;
    pa.head_dim = hd;
    pa.causal = true;
    md->plan_info = kernels::fi::plan(pa);
  }

  kernels::fi::RunArgs ra;
  ra.float_workspace = float_workspace_;
  ra.int_workspace = int_workspace_;
  ra.q = q.view({T, nqo, hd});
  ra.k_cache = flatten_cache(kv_.k_cache(layer_id));
  ra.v_cache = flatten_cache(kv_.v_cache(layer_id));
  ra.qo_indptr = md->qo_indptr;
  ra.kv_indptr = md->kv_indptr;
  ra.kv_indices = md->kv_indices;
  ra.kv_last_page_len = md->last_page_len;
  ra.out = at::empty({T, nqo, hd}, q.options());
  ra.causal = true;
  ra.sm_scale = scale_;
  kernels::fi::paged_run(*md->plan_info, ra);

  return ra.out.reshape({T, nqo * hd});
}

void FlashInferBackend::prepare_metadata(ForwardBatch& batch) {
  ensure_workspace(kv_.device());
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
  const int32_t max_seqlen_q = *std::max_element(seqlens_q.begin(), seqlens_q.end());
  auto device = kv_.device();

  const std::vector<int32_t> kv_indptr_v = cumsum0(seqlens_k);
  at::Tensor kv_indptr_host = pinned_i32(kv_indptr_v);
  at::Tensor kv_indptr = kv_indptr_host.to(device, /*non_blocking=*/true);

  std::vector<int32_t> qo_indptr_v;
  at::Tensor qo_indptr_host, qo_indptr;
  int64_t total_num_rows;
  if (max_seqlen_q == 1) {
    qo_indptr_v = cumsum0(std::vector<int32_t>(static_cast<size_t>(bs), 1));  // [0,1,2,...,bs]
    qo_indptr_host = pinned_i32(qo_indptr_v);
    qo_indptr = at::arange(0, bs + 1, at::TensorOptions().dtype(at::kInt).device(device));
    total_num_rows = bs;
  } else if (std::all_of(cached_lens.begin(), cached_lens.end(), [](int32_t c) { return c == 0; })) {
    qo_indptr_v = kv_indptr_v;
    qo_indptr_host = kv_indptr_host;
    qo_indptr = kv_indptr;
    total_num_rows = kv_indptr_v.back();
  } else {
    qo_indptr_v = cumsum0(seqlens_q);
    qo_indptr_host = pinned_i32(qo_indptr_v);
    qo_indptr = qo_indptr_host.to(device, /*non_blocking=*/true);
    total_num_rows = qo_indptr_v.back();
  }

  // kv_indices: page_size=1, so "page index" == raw token slot, concatenated per request (matches the
  // original's `torch.cat([page_table[req.table_idx, :req.device_len] for req in reqs])`).
  std::vector<at::Tensor> rows;
  rows.reserve(static_cast<size_t>(bs));
  for (int64_t i = 0; i < bs; ++i) {
    const auto& r = reqs[static_cast<size_t>(i)];
    rows.push_back(page_table_tokens_->index({r->table_idx, at::indexing::Slice(0, r->device_len)}));
  }
  at::Tensor kv_indices = at::cat(rows);
  at::Tensor last_page_len = at::ones({bs}, at::TensorOptions().dtype(at::kInt).device(device));

  // kv_lens_host[i] = device_len (== seqlens_k[i]): plan() wants it as a separate host array rather than
  // derived from kv_indptr_host, mirroring the Python wrapper's own kv_lens_arr_host argument.
  at::Tensor kv_lens_host = pinned_i32(seqlens_k);

  auto md = std::make_unique<FIMetadata>();
  md->qo_indptr = qo_indptr;
  md->kv_indptr = kv_indptr;
  md->kv_indices = kv_indices;
  md->last_page_len = last_page_len;
  md->qo_indptr_host = qo_indptr_host;
  md->kv_indptr_host = kv_indptr_host;
  md->kv_lens_host = kv_lens_host;
  md->total_num_rows = total_num_rows;
  md->batch_size = bs;
  batch.attn_metadata = std::move(md);
}

}  // namespace minisgl
