// Shared gtest main for GPU tests: initialises the external kernels once and fails LOUDLY (never skips) when the
// environment is not set up, so a green run always means the GPU path was exercised.
#include <gtest/gtest.h>

#include <cstdlib>

#include "minisgl/kernels/fi_ops.h"
#include "minisgl/kernels/sgl_ops.h"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  // CUDA/NCCL have already started threads when a death test forks; re-exec the binary instead of forking.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  const char* site = std::getenv("MINISGL_SITE_PACKAGES");
  if (!site) {
    std::fprintf(stderr, "MINISGL_SITE_PACKAGES must point at the python site-packages holding sgl_kernel and flashinfer\n");
    return 2;
  }
  try {
    minisgl::kernels::init({std::string(site) + "/sgl_kernel", std::string(site) + "/flashinfer_jit_cache/providers/sm80/jit_cache"});
    // head_dim=64 covers every golden config's "fi" needs (Qwen2.5-0.5B, Llama-3.1-8B): see fi_ops.h.
    minisgl::kernels::fi::init({std::string(site) + "/flashinfer_jit_cache/providers/sm80/jit_cache", /*head_dim=*/64});
  } catch (const std::exception& e) {
    std::fprintf(stderr, "kernel init failed: %s\n", e.what());
    return 3;
  }
  return RUN_ALL_TESTS();
}
