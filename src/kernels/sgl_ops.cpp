#include "minisgl/kernels/sgl_ops.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <dlfcn.h>
#include <torch/torch.h>

#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/tvm_ffi.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#include <map>
#include <mutex>
#include <optional>

#include "minisgl/common/check.h"
#include "minisgl/common/error.h"
#include "minisgl/common/log.h"

// Exported so that dlopen(RTLD_NOW) of sgl_kernel's extension modules would also succeed: they reference one Python
// C-API symbol (PyModule_Create2) that is only reachable from their Python init function, which we never call.
// docs/spikes.md S1: RTLD_LAZY alone is enough; this stub is cheap insurance against a future build binding eagerly.
extern "C" __attribute__((visibility("default"), used)) void* PyModule_Create2(void*, int) { return nullptr; }

namespace minisgl::kernels {

namespace {

struct State {
  bool ready = false;
  void* common_ops = nullptr;
  void* flash_ops = nullptr;
  // Module is a non-nullable reference type (no default constructor), hence optional.
  std::optional<tvm::ffi::Module> rope_mod;
  std::optional<tvm::ffi::Function> rope_fn;
};
State& state() {
  static State s;
  return s;
}
std::mutex g_mu;

// Exact schemas we were written against (sgl_kernel 0.4.9, flashinfer 0.7.1). If the installed library disagrees we
// refuse to start and print both strings.
struct ExpectedOp {
  const char* name;
  const char* schema;
};
constexpr ExpectedOp kExpected[] = {
    {"sgl_kernel::rmsnorm", "sgl_kernel::rmsnorm(Tensor($0! -> ) output, Tensor input, Tensor weight, float eps, bool enable_pdl) -> ()"},
    {"sgl_kernel::fused_add_rmsnorm",
     "sgl_kernel::fused_add_rmsnorm(Tensor($0! -> ) input, Tensor($1! -> ) residual, Tensor weight, float eps, bool enable_pdl) -> ()"},
    {"sgl_kernel::silu_and_mul", "sgl_kernel::silu_and_mul(Tensor($0! -> ) out, Tensor input) -> ()"},
    {"sgl_kernel::topk_softmax",
     "sgl_kernel::topk_softmax(Tensor($0! -> ) topk_weights, Tensor($1! -> ) topk_indices, Tensor gating_output, "
     "bool renormalize, float moe_softcapping, Tensor? correction_bias) -> ()"},
    {"sgl_kernel::fwd",
     "sgl_kernel::fwd(Tensor q, Tensor k, Tensor v, Tensor? k_new, Tensor? v_new, Tensor? q_v, Tensor(a!)? out, "
     "Tensor? cu_seqlens_q, Tensor? cu_seqlens_k, Tensor? cu_seqlens_k_new, Tensor? seqused_q, Tensor? seqused_k, "
     "int? max_seqlen_q, int? max_seqlen_k, Tensor? page_table, Tensor? kv_batch_idx, Tensor? leftpad_k, "
     "Tensor? rotary_cos, Tensor? rotary_sin, Tensor? seqlens_rotary, Tensor? q_descale, Tensor? k_descale, "
     "Tensor? v_descale, float? softmax_scale, bool is_causal, int window_size_left, int window_size_right, "
     "int attention_chunk, float softcap, bool is_rotary_interleaved, Tensor? scheduler_metadata, int num_splits, "
     "bool? pack_gqa, int sm_margin, Tensor? sinks, Tensor? sparse_mask_fine, bool only_qv) -> "
     "(Tensor(a!), Tensor, Tensor, Tensor)"},
};

void* open_lib(const std::string& path) {
  // RTLD_LAZY: S1 showed RTLD_NOW needs PyModule_Create2; we export a stub anyway, but stay lazy.
  void* h = ::dlopen(path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
  if (!h) throw Error("dlopen(" + path + ") failed: " + ::dlerror());
  return h;
}

// Operator handles are looked up once (the dispatcher lookup hashes strings) and cached for the process lifetime.
// init() resolves them all, so the hot path never touches the dispatcher's symbol table.
struct Handles {
  std::optional<c10::OperatorHandle> rmsnorm, fused_add_rmsnorm, silu_and_mul, topk_softmax, fwd;
};
Handles& handles() {
  static Handles h;
  return h;
}
c10::OperatorHandle resolve(const char* name) {
  auto h = c10::Dispatcher::singleton().findSchema({name, ""});
  if (!h) throw Error(std::string("operator not registered: ") + name);
  return *h;
}

// ---- tvm-ffi helpers (S3) ----
struct DL {
  DLTensor t{};
  std::vector<int64_t> shape, strides;
  explicit DL(const at::Tensor& x) {
    shape.assign(x.sizes().begin(), x.sizes().end());
    strides.assign(x.strides().begin(), x.strides().end());
    t.data = x.data_ptr();
    t.device = {kDLCUDA, static_cast<int32_t>(x.get_device())};
    t.ndim = static_cast<int32_t>(shape.size());
    t.shape = shape.data();
    t.strides = strides.data();
    t.byte_offset = 0;
    switch (x.scalar_type()) {
      case at::kBFloat16: t.dtype = {kDLBfloat, 16, 1}; break;
      case at::kHalf: t.dtype = {kDLFloat, 16, 1}; break;
      case at::kFloat: t.dtype = {kDLFloat, 32, 1}; break;
      case at::kInt: t.dtype = {kDLInt, 32, 1}; break;
      case at::kLong: t.dtype = {kDLInt, 64, 1}; break;
      default: throw Error("unsupported dtype for tvm-ffi call");
    }
  }
  tvm::ffi::TensorView view() const { return tvm::ffi::TensorView(&t); }
};

}  // namespace

void init(const ExternalLibs& libs) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto& s = state();
  if (s.ready) return;

  // sgl_kernel picks the sm90/ or sm100/ build of common_ops by arch (python: sgl_kernel/load_utils.py). A10G (sm_86)
  // has no dedicated build and uses sm100/, whose fatbin carries sm_80 code that runs on sm_86 (verified in S1/S2).
  const int major = at::cuda::getCurrentDeviceProperties()->major;
  const char* sub = (major == 9) ? "sm90" : "sm100";
  s.common_ops = open_lib(libs.sgl_kernel_dir + "/" + sub + "/common_ops.abi3.so");
  s.flash_ops = open_lib(libs.sgl_kernel_dir + "/flash_ops.abi3.so");

  // Startup self-check: expected vs installed schema, for every operator we call.
  for (const auto& e : kExpected) {
    auto h = c10::Dispatcher::singleton().findSchema({e.name, ""});
    if (!h) throw Error(std::string("sgl_kernel operator missing: ") + e.name);
    const std::string actual = toString(h->schema());
    if (actual != e.schema)
      throw Error(std::string("sgl_kernel schema drift for ") + e.name + "\n  expected: " + e.schema + "\n  installed: " + actual +
                  "\nPin sgl-kernel to the version this build was written against (0.4.9).");
  }

  handles().rmsnorm = resolve("sgl_kernel::rmsnorm");
  handles().fused_add_rmsnorm = resolve("sgl_kernel::fused_add_rmsnorm");
  handles().silu_and_mul = resolve("sgl_kernel::silu_and_mul");
  handles().topk_softmax = resolve("sgl_kernel::topk_softmax");
  handles().fwd = resolve("sgl_kernel::fwd");

  s.rope_mod = tvm::ffi::Module::LoadFromFile(libs.flashinfer_cache + "/rope/rope.so");
  auto fn = (*s.rope_mod)->GetFunction("apply_rope_pos_ids_cos_sin_cache");
  if (!fn) throw Error("flashinfer rope module has no apply_rope_pos_ids_cos_sin_cache");
  s.rope_fn = *fn;
  s.ready = true;
  MINISGL_INFO_RANK0("external kernels ready (sgl_kernel ", sub, ", flashinfer rope)");
}

bool initialised() { return state().ready; }

void rmsnorm(at::Tensor& out, const at::Tensor& in, const at::Tensor& weight, double eps) {
  MINISGL_CHECK(state().ready, "kernels::init() not called");
  torch::jit::Stack st{out, in, weight, eps, false};  // enable_pdl=false: the original passes the sm90-only default
  handles().rmsnorm->callBoxed(&st);
}

void fused_add_rmsnorm(at::Tensor& in, at::Tensor& residual, const at::Tensor& weight, double eps) {
  MINISGL_CHECK(state().ready, "kernels::init() not called");
  torch::jit::Stack st{in, residual, weight, eps, false};
  handles().fused_add_rmsnorm->callBoxed(&st);
}

void silu_and_mul(at::Tensor& out, const at::Tensor& in) {
  MINISGL_CHECK(state().ready, "kernels::init() not called");
  torch::jit::Stack st{out, in};
  handles().silu_and_mul->callBoxed(&st);
}

void topk_softmax(at::Tensor& topk_weights, at::Tensor& topk_ids, const at::Tensor& gating_output, bool renormalize) {
  MINISGL_CHECK(state().ready, "kernels::init() not called");
  const c10::IValue no_bias;
  torch::jit::Stack st{topk_weights, topk_ids, gating_output, renormalize, 0.0, no_bias};
  handles().topk_softmax->callBoxed(&st);
}

void rope_inplace(const at::Tensor& positions, at::Tensor& q, at::Tensor& k, int64_t head_size, const at::Tensor& cos_sin_cache) {
  MINISGL_CHECK(state().ready, "kernels::init() not called");
  MINISGL_CHECK(cos_sin_cache.scalar_type() == at::kFloat, "FlashInfer rope requires a float32 cos/sin cache");
  // The module runs on the stream registered with tvm-ffi's env; make it libtorch's current stream (S3).
  void* prev = nullptr;
  const int dev = q.get_device();
  MINISGL_CHECK(TVMFFIEnvSetStream(kDLCUDA, dev, c10::cuda::getCurrentCUDAStream().stream(), &prev) == 0, "TVMFFIEnvSetStream failed");
  struct Restore {  // leave tvm-ffi's per-device stream exactly as we found it, even if the call throws
    int dev;
    void* prev;
    ~Restore() { TVMFFIEnvSetStream(kDLCUDA, dev, prev, nullptr); }
  } restore{dev, prev};
  // q/k are [T, heads*hd] views; the kernel wants [T, heads, hd]. view() keeps the (possibly larger) row stride.
  at::Tensor q3 = q.view({q.size(0), -1, head_size});
  at::Tensor k3 = k.view({k.size(0), -1, head_size});
  DL dq(q3), dk(k3), dc(cos_sin_cache), dp(positions);
  // (q, k, q_rope, k_rope, cos_sin_cache, pos_ids, interleave): in-place => outputs alias the inputs
  (*state().rope_fn)(dq.view(), dk.view(), dq.view(), dk.view(), dc.view(), dp.view(), false);
}

at::Tensor flash_attn_with_kvcache(const FlashAttnArgs& a) {
  MINISGL_CHECK(state().ready, "kernels::init() not called");
  const c10::IValue none;
  // Argument order == the 37-entry schema above; values mirror sgl_kernel/flash_attn.py::flash_attn_with_kvcache.
  torch::jit::Stack st{
      a.q, a.k_cache, a.v_cache,
      none, none, none,                       // k_new, v_new, q_v
      none,                                   // out
      a.cu_seqlens_q,                         // cu_seqlens_q
      none,                                   // cu_seqlens_k
      a.cu_seqlens_k_new,                     // cu_seqlens_k_new
      none,                                   // seqused_q
      a.cache_seqlens,                        // seqused_k  (python name: cache_seqlens)
      c10::IValue(a.max_seqlen_q),            // max_seqlen_q
      none,                                   // max_seqlen_k
      a.page_table,
      none, none,                             // kv_batch_idx, leftpad_k
      none, none, none,                       // rotary_cos, rotary_sin, seqlens_rotary
      none, none, none,                       // q/k/v descale
      c10::IValue(a.softmax_scale),
      a.causal,
      int64_t{-1}, int64_t{-1},               // window_size
      int64_t{0},                             // attention_chunk
      0.0,                                    // softcap
      true,                                   // is_rotary_interleaved (unused: no rotary passed)
      none,                                   // scheduler_metadata
      int64_t{0},                             // num_splits
      none,                                   // pack_gqa
      int64_t{0},                             // sm_margin
      none, none,                             // sinks, sparse_mask_fine
      false};                                 // only_qv
  MINISGL_CHECK(st.size() == 37, "flash_attn argument count drifted: ", st.size());
  handles().fwd->callBoxed(&st);
  return st[0].toTensor();
}

}  // namespace minisgl::kernels
