# GPU tests: built only with -DMINISGL_BUILD_GPU=ON; run on the pod. They share a main() that initialises the
# external kernels and aborts (never skips) when MINISGL_SITE_PACKAGES is missing.
#
# test_qwen2_oracle needs a real HF model snapshot on disk (no sensible repo-relative default: it's a few hundred
# MB and pod-specific) -- it GTEST_SKIPs cleanly without one. The golden file it compares against IS checked in
# (tests/golden/qwen25_05b_bfloat16.json, ~4KB: see tools/py_golden_gen.py for why it is small); override only to
# compare against a locally regenerated file.
set(MINISGL_MODEL_SNAPSHOT "" CACHE PATH "HF model snapshot dir for GPU oracle tests (e.g. a Qwen2.5-0.5B-Instruct checkout)")
set(MINISGL_GOLDEN_FILE "${PROJECT_SOURCE_DIR}/tests/golden/qwen25_05b_bfloat16.json" CACHE FILEPATH
    "golden JSON produced by tools/py_golden_gen.py")

function(minisgl_add_gpu_test name)
  add_executable(${name} ${name}.cpp gpu_main.cpp)
  target_link_libraries(${name} PRIVATE GTest::gtest ${ARGN})
  target_compile_definitions(${name} PRIVATE MINISGL_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
  minisgl_target_defaults(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 600
    ENVIRONMENT "MINISGL_SITE_PACKAGES=${MINISGL_SITE_PACKAGES};MINISGL_MODEL_SNAPSHOT=${MINISGL_MODEL_SNAPSHOT};MINISGL_GOLDEN_FILE=${MINISGL_GOLDEN_FILE}")
endfunction()

minisgl_add_gpu_test(test_sgl_ops minisgl_kernels)
minisgl_add_gpu_test(test_fi_ops minisgl_kernels)
minisgl_add_gpu_test(test_attn_registry minisgl_attn minisgl_attn_regs minisgl_kvcache)
minisgl_add_gpu_test(test_qwen2_oracle minisgl_models minisgl_model_regs minisgl_weight_loader minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_json)
minisgl_add_gpu_test(test_scheduler minisgl_scheduler minisgl_engine minisgl_models minisgl_model_regs minisgl_weight_loader minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_sched_core minisgl_json)
minisgl_add_gpu_test(test_cuda_graph minisgl_scheduler minisgl_engine minisgl_models minisgl_model_regs minisgl_weight_loader minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_sched_core minisgl_json)
minisgl_add_gpu_test(test_overlap minisgl_scheduler minisgl_engine minisgl_models minisgl_model_regs minisgl_weight_loader minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_sched_core minisgl_json)
