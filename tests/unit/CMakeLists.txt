include(GoogleTest)
function(minisgl_add_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${ARGN})
  target_compile_definitions(${name} PRIVATE MINISGL_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/tests/golden")
  minisgl_target_defaults(${name})
  # PRE_TEST: discover at ctest time, not at build time. Needed for TSan on Linux, where the freshly
  # linked binary may not even start under some kernel ASLR settings (run it via `setarch -R`).
  if(MINISGL_SANITIZE MATCHES "thread")
    set(_env "TSAN_OPTIONS=suppressions=${PROJECT_SOURCE_DIR}/tests/tsan.supp:halt_on_error=1:second_deadlock_stack=1")
  endif()
  gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 30 PROPERTIES TIMEOUT 60 ENVIRONMENT "${_env}")
endfunction()

minisgl_add_test(test_registry minisgl_common)
minisgl_add_test(test_env minisgl_common)
minisgl_add_test(test_codec minisgl_message)
minisgl_add_test(test_ipc minisgl_ipc)
