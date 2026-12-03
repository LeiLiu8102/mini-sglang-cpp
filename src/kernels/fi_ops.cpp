#include "minisgl/kernels/fi_ops.h"

#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/tvm_ffi.h>

#include <c10/cuda/CUDAStream.h>

#include <mutex>
#include <optional>

#include "minisgl/common/check.h"
#include "minisgl/common/error.h"
#include "minisgl/common/log.h"

namespace minisgl::kernels::fi {

namespace {

struct State {
  bool ready = false;
  std::optional<tvm::ffi::Module> mod;
  std::optional<tvm::ffi::Function> plan_fn, paged_run_fn;
};
State& state() {
  static State s;
  return s;
}
std::mutex g_mu;

// Mirrors sgl_ops.cpp's DL helper: owns the shape/stride storage a DLTensor points to.
struct DL {
  DLTensor t{};
  std::vector<int64_t> shape, strides;
  explicit DL(const at::Tensor& x) {
    shape.assign(x.sizes().begin(), x.sizes().end());
    strides.assign(x.strides().begin(), x.strides().end());
    t.data = x.numel() ? x.data_ptr() : nullptr;
    const bool pinned = x.is_pinned();
    t.device = {x.is_cuda() ? kDLCUDA : (pinned ? kDLCUDAHost : kDLCPU), x.is_cuda() ? static_cast<int32_t>(x.get_device()) : 0};
    t.ndim = static_cast<int32_t>(shape.size());
    t.shape = shape.data();
    t.strides = strides.data();
    t.byte_offset = 0;
    switch (x.scalar_type()) {
      case at::kBFloat16: t.dtype = {kDLBfloat, 16, 1}; break;
      case at::kInt: t.dtype = {kDLInt, 32, 1}; break;
      case at::kByte: t.dtype = {kDLUInt, 8, 1}; break;
      default: throw Error("fi_ops: unsupported dtype for tvm-ffi call");
    }
  }
  tvm::ffi::TensorView view() const { return tvm::ffi::TensorView(&t); }
};

}  // namespace

// Only the "fa2" backend, bf16 q/k/v/o, int32 indices, head_dim_qk == head_dim_vo, pos_encoding_mode=NONE,
// no sliding window / logits-soft-cap: the one module configuration every model in this repo's golden
// configs needs (design.md §5.3(b) deliberately does not implement JIT compilation of other combinations).
//
// UNVERIFIED pending the A10G pod (design.md §9 Phase 4): the directory-name suffix for this module variant.
// flashinfer's internal uri for the "fa2" batch-prefill module used here is built with
// paged_kv_stride_mode="equal" (see _gen_batch_prefill_primary_module in flashinfer/jit/attention/modules.py),
// which appends "_kv_stride_equal" to the base get_batch_prefill_uri() string before it becomes a JitSpec /
// build-output directory name -- but the FACTORY FUNCTION's @functools.cache key (and thus, possibly, the
// precompiled flashinfer-jit-cache's on-disk directory name) uses the base uri WITHOUT that suffix. Which one
// matches the shipped jit_cache tree can only be confirmed by `ls` on the pod; both are tried here, in that
// order, and whichever exists is used.
std::string batch_prefill_uri(int64_t head_dim_qk, int64_t head_dim_vo) {
  return "batch_prefill_with_kv_cache_dtype_q_bf16_dtype_kv_bf16_dtype_o_bf16_dtype_idx_i32_head_dim_qk_" +
         std::to_string(head_dim_qk) + "_head_dim_vo_" + std::to_string(head_dim_vo) +
         "_posenc_0_use_swa_False_use_logits_cap_False_f16qk_False";
}

void init(const FiLibs& libs) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto& s = state();
  if (s.ready) return;

  const std::string base = batch_prefill_uri(libs.head_dim, libs.head_dim);
  const std::vector<std::string> candidates = {
      libs.flashinfer_cache + "/" + base + "_kv_stride_equal/" + base + "_kv_stride_equal.so",
      libs.flashinfer_cache + "/" + base + "/" + base + ".so",
  };
  std::string last_error;
  for (const auto& path : candidates) {
    try {
      s.mod = tvm::ffi::Module::LoadFromFile(path);
      break;
    } catch (const std::exception& e) {
      last_error = e.what();
    }
  }
  if (!s.mod) throw Error("fi_ops: could not load batch_prefill module (tried " + std::to_string(candidates.size()) +
                          " candidate paths under " + libs.flashinfer_cache + "); last error: " + last_error);

  auto plan_fn = (*s.mod)->GetFunction("plan");
  auto run_fn = (*s.mod)->GetFunction("paged_run");
  if (!plan_fn) throw Error("fi_ops: batch_prefill module has no 'plan' function");
  if (!run_fn) throw Error("fi_ops: batch_prefill module has no 'paged_run' function");
  s.plan_fn = *plan_fn;
  s.paged_run_fn = *run_fn;
  s.ready = true;
  MINISGL_INFO_RANK0("flashinfer batch_prefill module ready (head_dim=", libs.head_dim, ")");
}

bool initialised() { return state().ready; }

namespace {
// Sets tvm-ffi's per-device stream to libtorch's current CUDA stream for the duration of the call (sgl_ops.cpp's
// rope_inplace does the same, see docs/spikes.md S3: the module must not run on CUDA's default stream or it
// loses ordering with libtorch's work).
struct StreamGuard {
  int dev;
  void* prev = nullptr;
  explicit StreamGuard(int device) : dev(device) {
    MINISGL_CHECK(TVMFFIEnvSetStream(kDLCUDA, dev, c10::cuda::getCurrentCUDAStream().stream(), &prev) == 0,
                  "TVMFFIEnvSetStream failed");
  }
  ~StreamGuard() { TVMFFIEnvSetStream(kDLCUDA, dev, prev, nullptr); }
};
}  // namespace

// Argument order captured empirically from flashinfer==0.7.1's BatchPrefillWithPagedKVCacheWrapper.plan() (fa2
// backend) by monkeypatching get_batch_prefill_module with a recorder and driving plan() on CPU tensors -- see
// the header comment and tools/fi_plan_args_golden.json. Also matches, argument-for-argument, the
// `BatchPrefillWithKVCachePlan` TVM_FFI_DLL_EXPORT_TYPED_FUNC signature in flashinfer's
// batch_prefill_jit_binding.cu (20 args: this is the raw module function, one layer below the Python
// wrapper's public API).
PlanInfo plan(const PlanArgs& a) {
  MINISGL_CHECK(state().ready, "kernels::fi::init() not called");
  StreamGuard guard(a.float_workspace.get_device());
  DL dfws(a.float_workspace), diws(a.int_workspace), dpiws(a.pinned_int_workspace);
  DL dqo(a.qo_indptr_host), dkv(a.kv_indptr_host), dlens(a.kv_lens_host);
  tvm::ffi::Any result = (*state().plan_fn)(
      dfws.view(), diws.view(), dpiws.view(),       // float_workspace, int_workspace, pinned_int_workspace
      dqo.view(), dkv.view(), dlens.view(),          // qo_indptr, kv_indptr, kv_len_arr (all host)
      a.total_num_rows, a.batch_size,                // total_num_rows, batch_size
      a.num_qo_heads, a.num_kv_heads,                // num_qo_heads, num_kv_heads
      int64_t{1},                                    // page_size (always 1: see fi.h)
      false,                                         // enable_cuda_graph (Phase 7)
      a.head_dim, a.head_dim,                        // head_dim_qk, head_dim_vo
      a.causal,                                       // causal
      int64_t{-1},                                    // window_left (disabled)
      int64_t{-1},                                     // fixed_split_size (disabled: matches Python's "or -1")
      false,                                           // disable_split_kv
      int64_t{0}, int64_t{0});                         // num_colocated_ctas, uniform_q_len (mini-sglang never
                                                        // sets q_len_per_req > 1)
  PlanInfo out;
  auto arr = result.cast<tvm::ffi::Array<int64_t>>();
  out.values.assign(arr.begin(), arr.end());
  return out;
}

// Argument order is SOURCE-DERIVED, not probe-verified (see fi_ops.h's header comment for why plan() and
// paged_run() have different confidence levels here): read off the fa2 branch of prefill.py's
// `routed_paged_run_func(...)` call site (29 positional args: 16 fixed + the fa2 backend's
// additional_tensor_names (8) + additional_scalar_names (5) from
// jit/attention/modules.py::_gen_batch_prefill_module) and cross-checked against the raw .cu binding's
// declared signature. MUST be confirmed on the A10G pod before trusting results (design.md §9 Phase 4).
void paged_run(const PlanInfo& plan_info, const RunArgs& a) {
  MINISGL_CHECK(state().ready, "kernels::fi::init() not called");
  StreamGuard guard(a.q.get_device());
  tvm::ffi::Array<int64_t> plan_arr(plan_info.values.begin(), plan_info.values.end());
  DL dfws(a.float_workspace), diws(a.int_workspace);
  DL dq(a.q), dk(a.k_cache), dv(a.v_cache);
  DL dqo(a.qo_indptr), dkv(a.kv_indptr), didx(a.kv_indices), dlast(a.kv_last_page_len), dout(a.out);
  constexpr int64_t kMaskModeCausal = 1, kMaskModeNonCausal = 0;
  constexpr int64_t kLayoutNHD = 0;
  (*state().paged_run_fn)(
      dfws.view(), diws.view(), plan_arr,                 // float_workspace, int_workspace, plan_info_vec
      dq.view(), dk.view(), dv.view(),                      // q, paged_k_cache, paged_v_cache
      dqo.view(), dkv.view(), didx.view(), dlast.view(),     // qo_indptr, paged_kv_indptr, paged_kv_indices,
                                                              // paged_kv_last_page_len
      dout.view(),                                            // o
      tvm::ffi::Any(nullptr),                                  // maybe_lse
      a.causal ? kMaskModeCausal : kMaskModeNonCausal,          // mask_mode
      kLayoutNHD,                                                // layout
      int64_t{-1},                                                // window_left (disabled)
      false,                                                      // enable_pdl
      tvm::ffi::Any(nullptr), tvm::ffi::Any(nullptr),              // maybe_custom_mask, maybe_mask_indptr
      tvm::ffi::Any(nullptr),                                       // maybe_alibi_slopes (pos_encoding=NONE)
      tvm::ffi::Any(nullptr), tvm::ffi::Any(nullptr),                // maybe_prefix_len_ptr,
                                                                       // maybe_token_pos_in_items_ptr
      tvm::ffi::Any(nullptr),                                          // maybe_max_item_len_ptr
      tvm::ffi::Any(nullptr), tvm::ffi::Any(nullptr),                   // maybe_k_cache_sf, maybe_v_cache_sf
      0.0,                                                                // logits_soft_cap (disabled)
      a.sm_scale,                                                         // sm_scale
      1.0,                                                                 // rope_rcp_scale (rope applied
                                                                             // separately; see kernels/sgl_ops.h)
      1e-4,                                                                // rope_rcp_theta (1.0/1e4, unused
                                                                             // since pos_encoding_mode=NONE)
      int64_t{0});                                                         // token_pos_in_items_len
}

}  // namespace minisgl::kernels::fi
