// S2: FA `fwd` from flash_ops.abi3.so via boxed dispatcher call, paged KV decode, on sm_86.
#include <dlfcn.h>
#include <torch/torch.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <cstdio>

using torch::indexing::Slice;
int main(int argc, char** argv) {
  if (!dlopen(argv[1], RTLD_LAZY | RTLD_GLOBAL)) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
  auto op = c10::Dispatcher::singleton().findSchema({"sgl_kernel::fwd", ""});
  if (!op) { std::fprintf(stderr, "fwd not found\n"); return 3; }
  const auto n_args = op->schema().arguments().size();
  std::printf("fwd registered, %zu args\n", n_args);  // expect 38

  const int B = 3, H = 8, HKV = 2, D = 128, PS = 16, MAXP = 16, NPAGES = 64;
  auto bf = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
  auto i32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
  torch::manual_seed(1);
  auto q = torch::randn({B, 1, H, D}, bf);
  auto kpool = torch::randn({NPAGES, PS, HKV, D}, bf);
  auto vpool = torch::randn({NPAGES, PS, HKV, D}, bf);
  // shuffled, non-contiguous page assignment
  auto perm = torch::randperm(NPAGES, torch::kInt64).to(torch::kInt32).to(torch::kCUDA);
  auto page_table = perm.index({Slice(0, B * MAXP)}).view({B, MAXP}).contiguous();
  auto seqlens = torch::tensor({37, 100, 256}, i32);

  torch::jit::Stack st;
  auto none = c10::IValue();
  st = {q, kpool, vpool, none, none, none, none /*out*/, none, none, none, none /*seqused_q*/,
        seqlens /*seqused_k*/, c10::IValue((int64_t)1) /*max_seqlen_q*/, c10::IValue((int64_t)256) /*max_seqlen_k*/,
        page_table, none, none, none, none, none, none, none, none,
        c10::IValue(1.0 / std::sqrt((double)D)) /*softmax_scale*/, true /*causal*/,
        (int64_t)-1, (int64_t)-1, (int64_t)0 /*attention_chunk*/, 0.0 /*softcap*/, true /*rotary_interleaved*/,
        none /*scheduler_metadata*/, (int64_t)0 /*num_splits*/, none /*pack_gqa*/, (int64_t)0 /*sm_margin*/,
        none /*sinks*/, none /*sparse_mask_fine*/, false /*only_qv*/};
  if (st.size() != n_args) { std::fprintf(stderr, "arg count mismatch %zu vs %zu\n", st.size(), n_args); return 4; }
  op->callBoxed(&st);
  torch::cuda::synchronize();
  auto out = st[0].toTensor();  // returns (out, lse, ...)

  double worst = 0;
  for (int b = 0; b < B; ++b) {
    int L = seqlens[b].item<int>();
    std::vector<at::Tensor> ks, vs;
    for (int p = 0; p * PS < L; ++p) {
      int pg = page_table[b][p].item<int>();
      int n = std::min(PS, L - p * PS);
      ks.push_back(kpool[pg].index({Slice(0, n)})); vs.push_back(vpool[pg].index({Slice(0, n)}));
    }
    auto k = torch::cat(ks, 0).repeat_interleave(H / HKV, 1).permute({1, 0, 2}).to(torch::kFloat32);
    auto v = torch::cat(vs, 0).repeat_interleave(H / HKV, 1).permute({1, 0, 2}).to(torch::kFloat32);
    auto qb = q[b].permute({1, 0, 2}).to(torch::kFloat32);  // H,1,D
    auto ref = torch::scaled_dot_product_attention(qb, k, v).permute({1, 0, 2});  // 1,H,D
    worst = std::max(worst, (out[b].to(torch::kFloat32) - ref).abs().max().item<double>());
  }
  std::printf("max abs err = %g\n", worst);
  std::printf(worst < 2e-2 ? "S2 PASS\n" : "S2 FAIL\n");
  return worst < 2e-2 ? 0 : 1;
}
