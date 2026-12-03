// Attention-backend name parsing/routing: validate_attn_backend / create_attention_backend / HybridBackend
// wiring (design.md §9 Phase 4's "--attn parsing" + hybrid routing). Lives in tests/gpu/ (not tests/unit/)
// because AttnBackend depends on ATen, which only links into MINISGL_BUILD_GPU=ON builds -- but the test
// itself never calls forward()/prepare_metadata(), so it exercises pure control flow and does not need
// sgl_kernel/flashinfer to actually be loaded via kernels::init() beyond what gpu_main.cpp always does.
#include <gtest/gtest.h>
#include <torch/torch.h>

#include "minisgl/attention/base.h"
#include "minisgl/attention/fa.h"
#include "minisgl/attention/fi.h"
#include "minisgl/attention/hybrid.h"
#include "minisgl/common/error.h"
#include "minisgl/kvcache/pool.h"

using namespace minisgl;

namespace {
// A fresh KVCachePool just to satisfy the factory's required KVCachePool& parameter; backends constructed
// through the registry here are never forward()'d (that needs a real CUDA device + loaded kernels), only
// type-checked and routed.
KVCachePool& dummy_pool() {
  static KVCachePool pool(/*num_kv_heads=*/2, /*num_layers=*/1, /*head_dim=*/64, /*num_pages=*/4, /*page_size=*/1,
                          at::kBFloat16, at::Device(at::kCUDA, 0));
  return pool;
}
}  // namespace

TEST(AttnRegistry, FaAndFiAreBothRegistered) {
  EXPECT_TRUE(AttnBackendRegistry::instance().contains("fa"));
  EXPECT_TRUE(AttnBackendRegistry::instance().contains("fi"));
}

TEST(AttnRegistry, ValidateRejectsUnknownNameAndListsSupported) {
  try {
    validate_attn_backend("not-a-backend");
    FAIL() << "expected throw";
  } catch (const Error& e) {
    std::string msg = e.what();
    EXPECT_NE(msg.find("not-a-backend"), std::string::npos);
    EXPECT_NE(msg.find("fa"), std::string::npos);
    EXPECT_NE(msg.find("fi"), std::string::npos);
  }
}

TEST(AttnRegistry, ValidateAcceptsAHybridPairWhereBothNamesAreKnown) {
  EXPECT_NO_THROW(validate_attn_backend("fa,fi"));
}

TEST(AttnRegistry, ValidateRejectsMoreThanOneComma) {
  EXPECT_THROW(validate_attn_backend("fa,fi,fa"), Error);
}

TEST(AttnRegistry, PlainNameBuildsThatBackendDirectly) {
  at::Tensor pt = at::zeros({1, 8}, at::TensorOptions().dtype(at::kInt).device(at::kCUDA));
  auto backend = create_attention_backend("fa", dummy_pool(), /*page_size=*/1, /*softmax_scale=*/0.125, &pt);
  EXPECT_NE(dynamic_cast<FlashAttentionBackend*>(backend.get()), nullptr);
}

TEST(AttnRegistry, DifferentPrefillAndDecodeNamesBuildAHybridBackend) {
  at::Tensor pt = at::zeros({1, 8}, at::TensorOptions().dtype(at::kInt).device(at::kCUDA));
  auto backend = create_attention_backend("fa,fi", dummy_pool(), /*page_size=*/1, /*softmax_scale=*/0.125, &pt);
  EXPECT_NE(dynamic_cast<HybridBackend*>(backend.get()), nullptr);
}

TEST(AttnRegistry, SamePrefillAndDecodeNameCollapsesToASingleBackend) {
  at::Tensor pt = at::zeros({1, 8}, at::TensorOptions().dtype(at::kInt).device(at::kCUDA));
  auto backend = create_attention_backend("fa,fa", dummy_pool(), /*page_size=*/1, /*softmax_scale=*/0.125, &pt);
  EXPECT_NE(dynamic_cast<FlashAttentionBackend*>(backend.get()), nullptr);
  EXPECT_EQ(dynamic_cast<HybridBackend*>(backend.get()), nullptr) << "should not wrap in HybridBackend when both sides match";
}

// fi.cpp's page_size=1 requirement (python/minisgl/attention/fi.py::FIMetadata.__post_init__) is enforced at
// backend CONSTRUCTION time (src/attention/registry.cpp), not deep inside forward() -- see that file's
// comment on why.
TEST(AttnRegistry, FiBackendRejectsPageSizeOtherThanOneAtConstruction) {
  at::Tensor pt = at::zeros({1, 8}, at::TensorOptions().dtype(at::kInt).device(at::kCUDA));
  EXPECT_DEATH(create_attention_backend("fi", dummy_pool(), /*page_size=*/4, /*softmax_scale=*/0.125, &pt),
               "page_size == 1");
}
