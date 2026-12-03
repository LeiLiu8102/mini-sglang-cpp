// Oracle for kernels::kernels::fi::plan/paged_run against torch's SDPA, mirroring S3's spike methodology
// (docs/spikes.md §S3) but through the production adapter (include/minisgl/kernels/fi_ops.h) instead of a
// one-off driver. Needs the A10G pod: MINISGL_SITE_PACKAGES must hold a flashinfer_jit_cache with the
// "fa2"/bf16/head_dim=64 batch-prefill module this adapter loads (see fi_ops.cpp's init()). This file has
// never been run (design.md §9 Phase 4 is not GPU-available in this session) -- it is the natural next
// executable artifact once a pod is available, not a result.
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>

#include "minisgl/kernels/fi_ops.h"

using namespace minisgl;
namespace fi = minisgl::kernels::fi;

namespace {
at::TensorOptions bf16_cuda() { return at::TensorOptions().device(at::kCUDA).dtype(at::kBFloat16); }
at::Tensor pinned_i32(const std::vector<int32_t>& v) {
  auto t = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
  std::copy(v.begin(), v.end(), t.data_ptr<int32_t>());
  return t;
}
}  // namespace

class FiOps : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* site = std::getenv("MINISGL_SITE_PACKAGES");
    ASSERT_NE(site, nullptr) << "MINISGL_SITE_PACKAGES must be set (see gpu_main.cpp)";
    fi::init({std::string(site) + "/flashinfer_jit_cache/providers/sm80/jit_cache", /*head_dim=*/64});
  }
};

// Single request, no cache hit, page_size=1: the simplest possible plan/paged_run round trip. Checked against
// torch's scaled_dot_product_attention the same way test_sgl_ops.cpp's RopeMatchesFp32Reference checks rope.
TEST_F(FiOps, PagedRunMatchesSdpaForASingleUncachedPrefill) {
  const int64_t nqo = 14, nkv = 2, hd = 64, L = 37;
  auto device = at::kCUDA;

  auto q = at::randn({L, nqo, hd}, bf16_cuda());
  // One "page" per token (page_size=1): kv_cache holds L pages, each page_size=1.
  auto k_cache = at::randn({L, 1, nkv, hd}, bf16_cuda());
  auto v_cache = at::randn({L, 1, nkv, hd}, bf16_cuda());

  auto qo_indptr_host = pinned_i32({0, static_cast<int32_t>(L)});
  auto kv_indptr_host = pinned_i32({0, static_cast<int32_t>(L)});
  auto kv_lens_host = pinned_i32({static_cast<int32_t>(L)});

  fi::PlanArgs pa;
  pa.float_workspace = at::empty({128 * 1024 * 1024}, at::TensorOptions().dtype(at::kByte).device(device));
  pa.int_workspace = at::empty({8 * 1024 * 1024}, at::TensorOptions().dtype(at::kByte).device(device));
  pa.pinned_int_workspace = at::empty({8 * 1024 * 1024}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
  pa.qo_indptr_host = qo_indptr_host;
  pa.kv_indptr_host = kv_indptr_host;
  pa.kv_lens_host = kv_lens_host;
  pa.total_num_rows = L;
  pa.batch_size = 1;
  pa.num_qo_heads = nqo;
  pa.num_kv_heads = nkv;
  pa.head_dim = hd;
  pa.causal = true;
  auto plan_info = fi::plan(pa);
  ASSERT_FALSE(plan_info.values.empty());

  fi::RunArgs ra;
  ra.float_workspace = pa.float_workspace;
  ra.int_workspace = pa.int_workspace;
  ra.q = q;
  ra.k_cache = k_cache;
  ra.v_cache = v_cache;
  ra.qo_indptr = qo_indptr_host.to(device, /*non_blocking=*/true);
  ra.kv_indptr = kv_indptr_host.to(device, /*non_blocking=*/true);
  ra.kv_indices = at::arange(L, at::TensorOptions().dtype(at::kInt).device(device));  // page i == token i
  ra.kv_last_page_len = at::ones({1}, at::TensorOptions().dtype(at::kInt).device(device));
  ra.out = at::empty({L, nqo, hd}, q.options());
  ra.causal = true;
  ra.sm_scale = std::pow(static_cast<double>(hd), -0.5);
  fi::paged_run(plan_info, ra);
  at::cuda::device_synchronize();

  // Reference: plain causal SDPA with GQA expansion, float32.
  auto qf = q.to(at::kFloat).permute({1, 0, 2});                                   // [nqo, L, hd]
  auto kf = k_cache.view({L, nkv, hd}).to(at::kFloat).repeat_interleave(nqo / nkv, 1).permute({1, 0, 2});
  auto vf = v_cache.view({L, nkv, hd}).to(at::kFloat).repeat_interleave(nqo / nkv, 1).permute({1, 0, 2});
  auto ref = at::scaled_dot_product_attention(qf, kf, vf, {}, 0.0, /*is_causal=*/true).permute({1, 0, 2});

  const double max_abs = (ra.out.to(at::kFloat) - ref).abs().max().item<double>();
  EXPECT_LT(max_abs, 0.2) << "paged_run output should match causal SDPA within bf16 tolerance";
}
