# L0: pure C++ (no CUDA, no libtorch). Builds on macOS.
add_subdirectory(common)
add_subdirectory(message)
add_subdirectory(ipc)
add_subdirectory(radix)
add_subdirectory(sched_core)
add_subdirectory(models)
add_subdirectory(weights)
add_subdirectory(tokenizer)

if(MINISGL_BUILD_GPU)
  add_subdirectory(kernels)
  add_subdirectory(kvcache)
  add_subdirectory(attention)
  add_subdirectory(layers)
  add_subdirectory(engine)
endif()

# Test helper used by tests/interop (not part of the product).
if(MINISGL_BUILD_TESTS)
  add_executable(ipc_echo ${PROJECT_SOURCE_DIR}/tools/ipc_echo.cpp)
  target_link_libraries(ipc_echo PRIVATE minisgl_ipc)
  minisgl_target_defaults(ipc_echo)
endif()
