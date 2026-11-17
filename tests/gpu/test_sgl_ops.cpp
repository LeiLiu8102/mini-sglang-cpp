#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>

#include "minisgl/kernels/sgl_ops.h"

using namespace minisgl;
namespace K = minisgl::kernels;

namespace {
at::TensorOptions bf16() { return at::TensorOptions().device(at::kCUDA).dtype(at::kBFloat16); }
double max_abs(const at::Tensor& a, const at::Tensor& b) { return (a.to(at::kFloat) - b.to(at::kFloat)).abs().max().item<double>(); }

at::Tensor ref_rmsnorm(const at::Tensor& x, const at::Tensor& w, double eps) {
  auto xf = x.to(at::kFloat);
  return (xf * at::rsqrt(xf.pow(2).mean(-1, true) + eps) * w.to(at::kFloat)).to(x.scalar_type());
}
}  // namespace

TEST(SglOps, RmsnormMatchesReference) {
  for (int64_t H : {896, 4096}) {
    auto x = at::randn({37, H}, bf16()) * 3, w = at::randn({H}, bf16());
    auto out = at::empty_like(x);
    K::rmsnorm(out, x, w, 1e-6);
    EXPECT_LT(max_abs(out, ref_rmsnorm(x, w, 1e-6)), 0.1) << "H=" << H;  // bf16 rounding of values up to ~10
  }
}

TEST(SglOps, FusedAddRmsnormUpdatesBothTensorsInPlace) {
  const int64_t H = 896;
  auto x = at::randn({19, H}, bf16()), r = at::randn({19, H}, bf16()), w = at::randn({H}, bf16());
  auto expect_res = (x.to(at::kFloat) + r.to(at::kFloat)).to(at::kBFloat16);
  auto expect_out = ref_rmsnorm(expect_res, w, 1e-6);
  K::fused_add_rmsnorm(x, r, w, 1e-6);
  EXPECT_LT(max_abs(r, expect_res), 1e-2) << "residual must hold x + residual";
  EXPECT_LT(max_abs(x, expect_out), 0.1) << "x must hold the normalised sum";
}

TEST(SglOps, SiluAndMulMatchesReference) {
  const int64_t I = 4864;
  auto in = at::randn({23, 2 * I}, bf16());
  auto out = at::empty({23, I}, bf16());
  K::silu_and_mul(out, in);
  auto g = in.slice(1, 0, I).to(at::kFloat), u = in.slice(1, I, 2 * I).to(at::kFloat);
  EXPECT_LT(max_abs(out, at::silu(g) * u), 0.05);
}

// ---- rope ------------------------------------------------------------------------------------------------------
namespace {
at::Tensor make_cos_sin_cache(int64_t max_pos, int64_t hd, double base) {
  auto inv = 1.0 / at::pow(base, at::arange(0, hd, 2, at::TensorOptions().dtype(at::kDouble)) / hd);
  auto t = at::arange(max_pos, at::TensorOptions().dtype(at::kDouble));
  auto freqs = at::outer(t, inv);
  // computed in double and rounded once to fp32, so the fp32 cache is as close to the truth as fp32 allows
  return at::cat({freqs.cos(), freqs.sin()}, -1).to(at::kFloat).to(at::kCUDA);
}
at::Tensor ref_rope_neox(const at::Tensor& x2d, int64_t heads, int64_t hd, const at::Tensor& pos, const at::Tensor& cache) {
  auto x = x2d.to(at::kFloat).view({x2d.size(0), heads, hd});
  auto c = cache.index_select(0, pos.to(at::kLong));
  auto cos = c.slice(1, 0, hd / 2).unsqueeze(1), sin = c.slice(1, hd / 2, hd).unsqueeze(1);
  auto x1 = x.slice(2, 0, hd / 2), x2 = x.slice(2, hd / 2, hd);
  return at::cat({x1 * cos - x2 * sin, x2 * cos + x1 * sin}, -1).view({x2d.size(0), -1});
}
}  // namespace

TEST(SglOps, RopeMatchesFp32ReferenceAndWorksOnQkvSplitViews) {
  const int64_t hd = 64, nq = 14, nk = 2, T = 37;
  auto cache = make_cos_sin_cache(4096, hd, 1e6);
  auto pos = at::randint(0, 2000, {T}, at::TensorOptions().device(at::kCUDA).dtype(at::kInt));
  // q/k are slices of one fused [T, (nq+2nk)*hd] tensor exactly like the model produces: non-contiguous rows.
  auto qkv = at::randn({T, (nq + 2 * nk) * hd}, bf16());
  auto parts = qkv.split({nq * hd, nk * hd, nk * hd}, -1);
  auto q = parts[0], k = parts[1];
  ASSERT_FALSE(q.is_contiguous());
  auto qref = ref_rope_neox(q, nq, hd, pos, cache), kref = ref_rope_neox(k, nk, hd, pos, cache);
  auto v_before = parts[2].clone();
  K::rope_inplace(pos, q, k, hd, cache);
  EXPECT_LT(max_abs(q, qref), 0.02);
  EXPECT_LT(max_abs(k, kref), 0.02);
  EXPECT_TRUE(at::equal(parts[2], v_before)) << "rope must not touch the v slice that shares the buffer";
}

// The reason rope comes from FlashInfer: with an fp32 cache it is strictly closer to the truth than a bf16 cache.
// This pins the choice with a measurement instead of a comment.
TEST(SglOps, Fp32CosSinCacheIsMoreAccurateThanBf16) {
  const int64_t hd = 64, nq = 14, T = 256;
  auto cache = make_cos_sin_cache(4096, hd, 1e6);
  auto pos = at::randint(0, 4000, {T}, at::TensorOptions().device(at::kCUDA).dtype(at::kInt));
  auto q0 = at::randn({T, nq * hd}, bf16());
  auto ref = ref_rope_neox(q0, nq, hd, pos, cache);
  auto q = q0.clone(), k = at::randn({T, 2 * hd}, bf16());
  K::rope_inplace(pos, q, k, hd, cache);
  const double fp32_err = max_abs(q, ref);
  // what the same rotation looks like if cos/sin are first squeezed to bf16 (sgl_kernel's constraint)
  auto cache_bf16 = cache.to(at::kBFloat16).to(at::kFloat);
  const double bf16_err = max_abs(ref_rope_neox(q0, nq, hd, pos, cache_bf16).to(at::kBFloat16), ref);
  EXPECT_LT(fp32_err, bf16_err) << "fp32 cache path error " << fp32_err << " should beat bf16 cache error " << bf16_err;
}

TEST(SglOps, RopeRejectsANonFp32Cache) {
  auto cache = make_cos_sin_cache(64, 64, 1e4).to(at::kBFloat16);
  auto pos = at::zeros({1}, at::TensorOptions().device(at::kCUDA).dtype(at::kInt));
  auto q = at::randn({1, 64}, bf16()), k = at::randn({1, 64}, bf16());
  EXPECT_DEATH(K::rope_inplace(pos, q, k, 64, cache), "float32");
}

// eps only matters when the mean square is comparable to it. With O(1) activations a wrong eps hides below bf16
// rounding (mutation testing showed eps=1e-2 passing the test above). Use inputs whose mean square ~ eps.
TEST(SglOps, RmsnormEpsIsHonouredWhenActivationsAreTiny) {
  const int64_t H = 896;
  auto x = at::randn({11, H}, bf16()) * 1e-3, w = at::ones({H}, bf16());
  for (double eps : {1e-6, 1e-4}) {
    auto out = at::empty_like(x);
    K::rmsnorm(out, x, w, eps);
    auto ref = ref_rmsnorm(x, w, eps);
    EXPECT_LT(max_abs(out, ref), 0.02) << "eps=" << eps;
  }
  // and the two eps values must give visibly different answers here, or this test could not tell them apart
  auto a = at::empty_like(x), b = at::empty_like(x);
  K::rmsnorm(a, x, w, 1e-6);
  K::rmsnorm(b, x, w, 1e-4);
  EXPECT_GT(max_abs(a, b), 0.05);
}

TEST(SglOps, FusedAddRmsnormHonoursEpsWhenActivationsAreTiny) {
  const int64_t H = 896;
  auto base = at::randn({11, H}, bf16()) * 1e-3, r0 = at::randn({11, H}, bf16()) * 1e-3, w = at::ones({H}, bf16());
  auto expect_sum = (base.to(at::kFloat) + r0.to(at::kFloat)).to(at::kBFloat16);
  at::Tensor outs[2];
  int i = 0;
  for (double eps : {1e-6, 1e-4}) {
    auto x = base.clone(), r = r0.clone();
    K::fused_add_rmsnorm(x, r, w, eps);
    EXPECT_LT(max_abs(x, ref_rmsnorm(expect_sum, w, eps)), 0.02) << "eps=" << eps;
    outs[i++] = x;
  }
  EXPECT_GT(max_abs(outs[0], outs[1]), 0.05) << "the two eps values must be distinguishable by this test";
}
