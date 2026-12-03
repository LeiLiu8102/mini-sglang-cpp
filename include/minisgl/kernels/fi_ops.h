#pragma once
// FlashInfer's batch-prefill tvm-ffi module (plan + paged_run). design.md §5.3(b)/§9 Phase 4.
//
// python/minisgl/attention/fi.py's FlashInferBackend actually drives TWO different FlashInfer wrapper
// classes depending on `use_tensor_cores = (num_qo_heads // num_kv_heads) >= 4`: a plain
// BatchDecodeWithPagedKVCacheWrapper when false, or (when true -- every GQA config in this repo's golden
// configs, e.g. Qwen2.5-0.5B is 14/2=7, Llama-3.1-8B is 32/8=4) BatchPrefillWithPagedKVCacheWrapper for BOTH
// prefill and decode. We only need the latter, so one adapter module covers both phases.
//
// Two different confidence levels below (design.md warns this ABI is "the Python wrapper's internal
// convention, not a stable API", so the distinction matters):
//
//  - plan()'s 20-arg layout is VERIFIED TWO WAYS: (1) empirically, by monkeypatching flashinfer==0.7.1's
//    `get_batch_prefill_module` with a fake that records every positional arg `wrapper.plan()` passes to
//    `self._cached_module.plan(...)` (no GPU/compilation needed -- the real kernel module is never built,
//    only the Python-side argument assembly runs; see tools/fi_plan_args_golden.json), and (2) by reading
//    flashinfer's `BatchPrefillWithKVCachePlan` TVM_FFI_DLL_EXPORT_TYPED_FUNC signature in
//    batch_prefill_jit_binding.cu, which `self._cached_module.plan` forwards to UNWRAPPED. Both give the
//    same 20 args in the same order.
//
//  - paged_run()'s 29-arg layout is SOURCE-DERIVED ONLY, not probe-verified: unlike plan, `paged_run` is a
//    `@register_custom_op`-wrapped Python function (49 declared parameters -- the monkeypatch probe
//    recorded a call at THIS layer, confirming the 49-arg Python-level construction in prefill.py but
//    saying nothing about what happens after, since the fake module bypassed the real wrapper's body).
//    Reading that wrapper's `fa2` branch shows it forwards a specific 29-arg positional subset to the raw
//    module-level `paged_run` (the actual TVM_FFI_DLL_EXPORT_TYPED_FUNC(paged_run, ...) this adapter calls
//    directly, bypassing the Python layer entirely). The 29-arg list below matches both that call site and
//    the raw .cu signature + its fa2 ADDITIONAL_FUNC_PARAMS expansion, but has not been executed against a
//    real loaded module. MUST be confirmed on the A10G pod (design.md §9 Phase 4) before trusting results.
#include <ATen/ATen.h>

#include <cstdint>
#include <string>
#include <vector>

namespace minisgl::kernels::fi {

struct FiLibs {
  std::string flashinfer_cache;  // .../site-packages/flashinfer_jit_cache/providers/<arch>/jit_cache
  int64_t head_dim = 0;          // selects the prebuilt module (part of its URI); one module per head_dim
};

// Pure string logic, exposed so a unit test can check it against flashinfer's own get_batch_prefill_uri()
// output (captured in tests/golden/fi/plan_args.json's sibling fixture) once the GPU build is available.
// See fi_ops.cpp's init() for the "_kv_stride_equal" suffix ambiguity this must additionally resolve against
// the on-disk jit cache -- NOT yet confirmed on the pod.
std::string batch_prefill_uri(int64_t head_dim_qk, int64_t head_dim_vo);

// Loads the one prebuilt module this adapter needs: fa2 backend, bf16 q/k/v/o, int32 indices, pos_encoding
// NONE (rope is applied separately -- see kernels/sgl_ops.h), no sliding window / logits-soft-cap (unused by
// every model this repo supports). Idempotent. Throws minisgl::Error if the module or its plan/paged_run
// functions are missing.
void init(const FiLibs& libs);
bool initialised();

// Opaque result of plan(), round-tripped into paged_run(). Not meant to be inspected by callers.
struct PlanInfo {
  std::vector<int64_t> values;
};

struct PlanArgs {
  // Workspace buffers: owned by the caller (FlashInferBackend) for its whole lifetime, not allocated per
  // call -- paged_run() must receive the SAME float/int device buffers used here (they hold kernel scratch
  // state written by plan(), not just staging). Sizes mirror python/minisgl/attention/fi.py's
  // FlashInferBackend.__init__ (128MiB float / 8MiB int), already validated against SDPA in
  // docs/spikes.md S3.
  at::Tensor float_workspace;       // [128 MiB] uint8, device
  at::Tensor int_workspace;         // [8 MiB] uint8, device
  at::Tensor pinned_int_workspace;  // [8 MiB] uint8, pinned CPU (async H2D staging during plan())

  at::Tensor qo_indptr_host;  // [bs+1] int32, pinned CPU
  at::Tensor kv_indptr_host;  // [bs+1] int32, pinned CPU
  at::Tensor kv_lens_host;    // [bs]   int32, pinned CPU
  int64_t total_num_rows = 0;  // == qo_indptr_host[-1] (sum of per-request query lengths)
  int64_t batch_size = 0;
  int64_t num_qo_heads = 0;
  int64_t num_kv_heads = 0;
  int64_t head_dim = 0;
  bool causal = true;
};
PlanInfo plan(const PlanArgs& a);

struct RunArgs {
  at::Tensor float_workspace, int_workspace;  // the exact tensors passed to the preceding plan() call

  at::Tensor q;                 // [total_q, nqo, hd]
  at::Tensor k_cache, v_cache;   // [num_pages, 1, nkv, hd] (page_size folded to 1: see fi.cpp's _flatten_cache)
  at::Tensor qo_indptr;          // [bs+1] int32, device
  at::Tensor kv_indptr;          // [bs+1] int32, device
  at::Tensor kv_indices;         // [sum(device_len)] int32, device: raw token-granular slot per logical "page"
  at::Tensor kv_last_page_len;   // [bs] int32, device (always 1: every "page" here is one token)
  at::Tensor out;                // [total_q, nqo, hd], pre-allocated, same dtype as q

  bool causal = true;
  double sm_scale = 0;
};
void paged_run(const PlanInfo& plan_info, const RunArgs& a);

}  // namespace minisgl::kernels::fi
