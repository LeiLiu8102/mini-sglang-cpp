#pragma once
// Typed C++ facade over the prebuilt external kernel libraries. Everything that depends on someone else's ABI
// (operator schemas, positional argument order) lives behind this header; the layers above see plain functions.
//
//   sgl_kernel  : TORCH_LIBRARY ops, called through the c10 dispatcher   (norm, activation, flash attention)
//   flashinfer  : tvm-ffi modules, called through tvm::ffi::Module        (rotary embedding)
//
// Why rope comes from FlashInfer: sgl_kernel's rotary_embedding requires the cos/sin cache in the activation dtype
// (bf16), FlashInfer's keeps it fp32 -- measured 28% of outputs differ and the error vs an fp32 reference is 2.4x
// larger (docs/spikes.md, Phase 3). The Python original uses FlashInfer, so we do too.
#include <ATen/ATen.h>

#include <string>

namespace minisgl::kernels {

struct ExternalLibs {
  std::string sgl_kernel_dir;    // .../site-packages/sgl_kernel
  std::string flashinfer_cache;  // .../site-packages/flashinfer_jit_cache/providers/<arch>/jit_cache
};

// Loads the shared objects and verifies every operator schema this program calls. Idempotent. Throws minisgl::Error
// (with the expected and the actual schema) on any mismatch: a version drift must fail in the first second, not as
// a random crash in layer 17.
void init(const ExternalLibs& libs);
bool initialised();

// ---- sgl_kernel -------------------------------------------------------------------------------------------------
// out = rmsnorm(in) * w          (shapes [T,H], [H])
void rmsnorm(at::Tensor& out, const at::Tensor& in, const at::Tensor& weight, double eps);
// residual += in; in = rmsnorm(residual) * w      (both updated in place)
void fused_add_rmsnorm(at::Tensor& in, at::Tensor& residual, const at::Tensor& weight, double eps);
// out[:, i] = silu(in[:, i]) * in[:, H + i]       in: [T, 2H], out: [T, H]
void silu_and_mul(at::Tensor& out, const at::Tensor& in);
// MoE routing: topk_weights/topk_ids (both [T, topk], out params) <- top-k of softmax(gating_output, dim=-1).
// gating_output must be float32. Mirrors python's moe/fused.py::fused_topk's call (moe_softcapping=0,
// correction_bias=None -- neither is used by any model this port targets).
void topk_softmax(at::Tensor& topk_weights, at::Tensor& topk_ids, const at::Tensor& gating_output, bool renormalize);

// ---- flashinfer (tvm-ffi) ---------------------------------------------------------------------------------------
// NeoX-style rotary embedding applied in place. cos_sin_cache must be float32 [max_pos, rotary_dim].
// q: [T, nq*hd], k: [T, nk*hd] (row stride may exceed the logical width: they are views into the fused qkv tensor).
void rope_inplace(const at::Tensor& positions, at::Tensor& q, at::Tensor& k, int64_t head_size,
                  const at::Tensor& cos_sin_cache);

// ---- flash attention (sgl_kernel `fwd`) ----------------------------------------------------------------------------
struct FlashAttnArgs {
  at::Tensor q;                  // [total_q, nqo, hd]
  at::Tensor k_cache, v_cache;   // [num_pages, page_size, nkv, hd]
  at::Tensor page_table;         // [bs, max_pages] int32
  at::Tensor cache_seqlens;      // [bs] int32  (K length per request)
  at::Tensor cu_seqlens_q;       // [bs+1] int32
  at::Tensor cu_seqlens_k_new;   // [bs+1] int32 (passed through like the Python wrapper does)
  int64_t max_seqlen_q = 0;
  double softmax_scale = 0;
  bool causal = true;
};
at::Tensor flash_attn_with_kvcache(const FlashAttnArgs& a);

}  // namespace minisgl::kernels
