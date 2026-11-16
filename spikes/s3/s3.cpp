// S3: FlashInfer batch_decode tvm-ffi module: plan() + run() from C++, check vs SDPA.
#include <tvm/ffi/tvm_ffi.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <torch/torch.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdio>

namespace ffi = tvm::ffi;
using torch::indexing::Slice;

// Owns the shape/stride storage a DLTensor points to.
struct DL {
  DLTensor t{}; std::vector<int64_t> shape, strides;
  DL(const at::Tensor& x, bool pinned_host = false) {
    shape.assign(x.sizes().begin(), x.sizes().end());
    strides.assign(x.strides().begin(), x.strides().end());
    t.data = x.numel() ? x.data_ptr() : nullptr;
    t.device = {x.is_cuda() ? kDLCUDA : (pinned_host ? kDLCUDAHost : kDLCPU), x.is_cuda() ? (int)x.get_device() : 0};
    t.ndim = (int)shape.size(); t.shape = shape.data(); t.strides = strides.data(); t.byte_offset = 0;
    switch (x.scalar_type()) {
      case at::kBFloat16: t.dtype = {kDLBfloat, 16, 1}; break;
      case at::kHalf: t.dtype = {kDLFloat, 16, 1}; break;
      case at::kInt: t.dtype = {kDLInt, 32, 1}; break;
      case at::kByte: t.dtype = {kDLUInt, 8, 1}; break;
      default: throw std::runtime_error("dtype");
    }
  }
  ffi::TensorView view() const { return ffi::TensorView(&t); }
};

int main(int argc, char** argv) {
  ffi::Module mod = ffi::Module::LoadFromFile(argv[1]);
  auto plan = mod->GetFunction("plan"), run = mod->GetFunction("run");
  if (!plan || !run) { std::fprintf(stderr, "plan/run missing\n"); return 3; }
  std::printf("module loaded; plan+run found\n");

  const int B = 3, H = 8, HKV = 2, D = 128, PS = 16, NPAGES = 64;
  auto bf = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto u8 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  torch::manual_seed(2);
  auto q = torch::randn({B, H, D}, bf);
  auto kpool = torch::randn({NPAGES, PS, HKV, D}, bf), vpool = torch::randn({NPAGES, PS, HKV, D}, bf);
  std::vector<int> lens = {37, 100, 250};
  std::vector<int> indptr_v = {0}, indices_v, last_v;
  auto perm = torch::randperm(NPAGES, torch::kInt64);
  int cur = 0;
  for (int L : lens) {
    int np = (L + PS - 1) / PS;
    for (int i = 0; i < np; ++i) indices_v.push_back(perm[cur++].item<int>());
    indptr_v.push_back(indptr_v.back() + np); last_v.push_back(L - (np - 1) * PS);
  }
  auto i32c = torch::TensorOptions().dtype(torch::kInt32);
  auto indptr_h = torch::tensor(indptr_v, i32c);
  auto indptr = indptr_h.cuda(), indices = torch::tensor(indices_v, i32c).cuda(), last = torch::tensor(last_v, i32c).cuda();
  auto fws = torch::empty({128 << 20}, u8), iws = torch::empty({8 << 20}, u8);
  auto pws = torch::empty({8 << 20}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
  auto out = torch::empty_like(q);

  auto stream = c10::cuda::getCurrentCUDAStream();
  void* prev = nullptr;
  TVMFFIEnvSetStream(kDLCUDA, 0, stream.stream(), &prev);

  DL dfws(fws), diws(iws), dpws(pws, true), dindptr_h(indptr_h), dq0(torch::empty({0}, bf)), dkv0(torch::empty({0}, bf));
  // plan(float_ws, int_ws, pinned_int_ws, indptr_host, batch, nqo, nkv, page_size, cuda_graph, window_left,
  //      logits_soft_cap, head_dim_qk, head_dim_vo, q_dtype_probe, kv_dtype_probe)
  ffi::Any plan_info = (*plan)(dfws.view(), diws.view(), dpws.view(), dindptr_h.view(), (int64_t)B, (int64_t)H,
                               (int64_t)HKV, (int64_t)PS, false, (int64_t)-1, 0.0, (int64_t)D, (int64_t)D,
                               dq0.view(), dkv0.view());
  auto plan_vec = plan_info.cast<ffi::Array<int64_t>>();
  std::printf("plan_info size = %zu\n", (size_t)plan_vec.size());

  DL dq(q), dk(kpool), dv(vpool), dind(indptr), didx(indices), dlast(last), dout(out);
  const double sm_scale = 1.0 / std::sqrt((double)D);
  // run(float_ws, int_ws, plan_info, q, paged_k, paged_v, indptr, indices, last_len, o, maybe_lse,
  //     kv_layout(0=NHD), window_left, enable_pdl, alibi, logits_soft_cap, sm_scale, rope_rcp_scale, rope_rcp_theta)
  (*run)(dfws.view(), diws.view(), plan_vec, dq.view(), dk.view(), dv.view(), dind.view(), didx.view(),
         dlast.view(), dout.view(), ffi::Any(nullptr), (int64_t)0, (int64_t)-1, false, ffi::Any(nullptr), 0.0,
         sm_scale, 1.0, 1e-4);
  torch::cuda::synchronize();

  double worst = 0;
  for (int b = 0; b < B; ++b) {
    int L = lens[b]; std::vector<at::Tensor> ks, vs;
    for (int i = indptr_v[b]; i < indptr_v[b + 1]; ++i) {
      int n = (i == indptr_v[b + 1] - 1) ? last_v[b] : PS;
      ks.push_back(kpool[indices_v[i]].index({Slice(0, n)})); vs.push_back(vpool[indices_v[i]].index({Slice(0, n)}));
    }
    auto k = torch::cat(ks, 0).repeat_interleave(H / HKV, 1).permute({1, 0, 2}).to(torch::kFloat32);
    auto v = torch::cat(vs, 0).repeat_interleave(H / HKV, 1).permute({1, 0, 2}).to(torch::kFloat32);
    auto ref = torch::scaled_dot_product_attention(q[b].unsqueeze(1).to(torch::kFloat32), k, v).squeeze(1);
    worst = std::max(worst, (out[b].to(torch::kFloat32) - ref).abs().max().item<double>());
    (void)L;
  }
  std::printf("max abs err = %g\n%s\n", worst, worst < 2e-2 ? "S3 PASS" : "S3 FAIL");
  return worst < 2e-2 ? 0 : 1;
}
