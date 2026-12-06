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
# test_tp's tp=4 case (design.md Phase 8): Qwen2.5-0.5B's 14 attn heads do not divide evenly by 4, so tp=4
# needs a different model/golden pair -- see test_tp.cpp's header comment. Both empty by default -> GTEST_SKIP.
set(MINISGL_TP4_MODEL_SNAPSHOT "" CACHE PATH "HF model snapshot dir whose head counts divide by 4 (e.g. Qwen2.5-3B-Instruct)")
set(MINISGL_TP4_GOLDEN_FILE "${PROJECT_SOURCE_DIR}/tests/golden/qwen25_3b_bfloat16_tp4.json" CACHE FILEPATH
    "golden JSON for the tp=4 model, produced by tools/py_golden_gen.py")

# test_model_oracle (design.md Phase 9): one (snapshot, golden) pair per non-Qwen2 dense architecture. All
# default to empty -> GTEST_SKIP, same pattern as MINISGL_MODEL_SNAPSHOT above.
set(MINISGL_QWEN3_MODEL_SNAPSHOT "" CACHE PATH "HF snapshot dir for a Qwen3 model (e.g. Qwen/Qwen3-0.6B)")
set(MINISGL_QWEN3_GOLDEN_FILE "${PROJECT_SOURCE_DIR}/tests/golden/qwen3_06b_bfloat16.json" CACHE FILEPATH "")
set(MINISGL_LLAMA32_MODEL_SNAPSHOT "" CACHE PATH "HF snapshot dir for a Llama-3.2 model (llama3-scaled rope)")
set(MINISGL_LLAMA32_GOLDEN_FILE "${PROJECT_SOURCE_DIR}/tests/golden/llama32_1b_bfloat16.json" CACHE FILEPATH "")
set(MINISGL_TINYLLAMA_MODEL_SNAPSHOT "" CACHE PATH "HF snapshot dir for a plain (unscaled-rope) Llama model")
set(MINISGL_TINYLLAMA_GOLDEN_FILE "${PROJECT_SOURCE_DIR}/tests/golden/tinyllama_11b_bfloat16.json" CACHE FILEPATH "")
set(MINISGL_MISTRAL_MODEL_SNAPSHOT "" CACHE PATH "HF snapshot dir for a Mistral model")
set(MINISGL_MISTRAL_GOLDEN_FILE "${PROJECT_SOURCE_DIR}/tests/golden/mistral7b_bfloat16.json" CACHE FILEPATH "")
set(MINISGL_QWEN3_MOE_MODEL_SNAPSHOT "" CACHE PATH "HF snapshot dir for a Qwen3-MoE model (design.md §5.5)")
set(MINISGL_QWEN3_MOE_GOLDEN_FILE "${PROJECT_SOURCE_DIR}/tests/golden/qwen3_moe_tiny_bfloat16.json" CACHE FILEPATH "")

function(minisgl_add_gpu_test name)
  add_executable(${name} ${name}.cpp gpu_main.cpp)
  target_link_libraries(${name} PRIVATE GTest::gtest ${ARGN})
  target_compile_definitions(${name} PRIVATE MINISGL_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
  minisgl_target_defaults(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 600
    ENVIRONMENT "MINISGL_SITE_PACKAGES=${MINISGL_SITE_PACKAGES};MINISGL_MODEL_SNAPSHOT=${MINISGL_MODEL_SNAPSHOT};MINISGL_GOLDEN_FILE=${MINISGL_GOLDEN_FILE};MINISGL_QWEN3_MODEL_SNAPSHOT=${MINISGL_QWEN3_MODEL_SNAPSHOT};MINISGL_QWEN3_GOLDEN_FILE=${MINISGL_QWEN3_GOLDEN_FILE};MINISGL_LLAMA32_MODEL_SNAPSHOT=${MINISGL_LLAMA32_MODEL_SNAPSHOT};MINISGL_LLAMA32_GOLDEN_FILE=${MINISGL_LLAMA32_GOLDEN_FILE};MINISGL_TINYLLAMA_MODEL_SNAPSHOT=${MINISGL_TINYLLAMA_MODEL_SNAPSHOT};MINISGL_TINYLLAMA_GOLDEN_FILE=${MINISGL_TINYLLAMA_GOLDEN_FILE};MINISGL_MISTRAL_MODEL_SNAPSHOT=${MINISGL_MISTRAL_MODEL_SNAPSHOT};MINISGL_MISTRAL_GOLDEN_FILE=${MINISGL_MISTRAL_GOLDEN_FILE};MINISGL_QWEN3_MOE_MODEL_SNAPSHOT=${MINISGL_QWEN3_MOE_MODEL_SNAPSHOT};MINISGL_QWEN3_MOE_GOLDEN_FILE=${MINISGL_QWEN3_MOE_GOLDEN_FILE}")
endfunction()

minisgl_add_gpu_test(test_sgl_ops minisgl_kernels)
minisgl_add_gpu_test(test_fi_ops minisgl_kernels)
minisgl_add_gpu_test(test_attn_registry minisgl_attn minisgl_attn_regs minisgl_kvcache)
minisgl_add_gpu_test(test_qwen2_oracle minisgl_models minisgl_model_regs minisgl_weight_loader minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_json)
minisgl_add_gpu_test(test_model_oracle minisgl_models minisgl_model_regs minisgl_weight_loader minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_json minisgl_moe minisgl_moe_regs)
minisgl_add_gpu_test(test_scheduler minisgl_scheduler minisgl_engine minisgl_models minisgl_model_regs minisgl_weight_loader minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_sched_core minisgl_json)
minisgl_add_gpu_test(test_cuda_graph minisgl_scheduler minisgl_engine minisgl_models minisgl_model_regs minisgl_weight_loader minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_sched_core minisgl_json)
minisgl_add_gpu_test(test_overlap minisgl_scheduler minisgl_engine minisgl_models minisgl_model_regs minisgl_weight_loader minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_sched_core minisgl_json)

# test_tp has its OWN main() (it re-execs itself as per-rank TP workers, design.md Phase 8) instead of sharing
# gpu_main.cpp, so it is NOT built via minisgl_add_gpu_test.
add_executable(test_tp test_tp.cpp)
target_link_libraries(test_tp PRIVATE GTest::gtest minisgl_models minisgl_model_regs minisgl_weight_loader
                      minisgl_layers minisgl_attn minisgl_attn_regs minisgl_kvcache minisgl_dist minisgl_kernels minisgl_json)
target_compile_definitions(test_tp PRIVATE MINISGL_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
minisgl_target_defaults(test_tp)
add_test(NAME test_tp COMMAND test_tp)
set_tests_properties(test_tp PROPERTIES TIMEOUT 600
  ENVIRONMENT "MINISGL_SITE_PACKAGES=${MINISGL_SITE_PACKAGES};MINISGL_MODEL_SNAPSHOT=${MINISGL_MODEL_SNAPSHOT};MINISGL_GOLDEN_FILE=${MINISGL_GOLDEN_FILE};MINISGL_TP4_MODEL_SNAPSHOT=${MINISGL_TP4_MODEL_SNAPSHOT};MINISGL_TP4_GOLDEN_FILE=${MINISGL_TP4_GOLDEN_FILE}")
