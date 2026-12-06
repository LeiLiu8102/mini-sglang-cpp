add_library(minisgl_model_config STATIC config.cpp)
target_include_directories(minisgl_model_config PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_model_config PUBLIC minisgl_common PRIVATE minisgl_json)
minisgl_target_defaults(minisgl_model_config)

if(MINISGL_BUILD_GPU)
  add_library(minisgl_models STATIC factory.cpp)
  target_include_directories(minisgl_models PUBLIC ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(minisgl_models PUBLIC minisgl_model_config minisgl_layers minisgl_sched_core minisgl_torch)
  minisgl_target_defaults(minisgl_models)

  # Concrete architectures self-register (MINISGL_REGISTER) and must not be dropped by the linker: see
  # cmake/Registration.cmake. New models: add the .cpp here.
  minisgl_add_registration_library(minisgl_model_regs LIBS minisgl_models SOURCES qwen2.cpp qwen3.cpp llama.cpp mistral.cpp qwen3_moe.cpp)
endif()
