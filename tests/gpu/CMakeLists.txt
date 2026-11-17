# GPU tests: built only with -DMINISGL_BUILD_GPU=ON; run on the pod. They share a main() that initialises the
# external kernels and aborts (never skips) when MINISGL_SITE_PACKAGES is missing.
function(minisgl_add_gpu_test name)
  add_executable(${name} ${name}.cpp gpu_main.cpp)
  target_link_libraries(${name} PRIVATE GTest::gtest ${ARGN})
  target_compile_definitions(${name} PRIVATE MINISGL_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
  minisgl_target_defaults(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 600 ENVIRONMENT "MINISGL_SITE_PACKAGES=${MINISGL_SITE_PACKAGES}")
endfunction()

minisgl_add_gpu_test(test_sgl_ops minisgl_kernels)
