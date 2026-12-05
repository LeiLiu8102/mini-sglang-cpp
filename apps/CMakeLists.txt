# app_* names avoid colliding with the identically-named minisgl_tokenizer/minisgl_scheduler LIBRARY targets
# (src/tokenizer, src/scheduler); OUTPUT_NAME restores the intended executable filename.
#
# app_tokenizer is L0 (no CUDA/libtorch): builds and runs on the Mac. app_scheduler needs the GPU
# engine/model/attention stack, so it's gated the same way tests/gpu/ is.
add_executable(app_tokenizer minisgl_tokenizer.cpp)
target_link_libraries(app_tokenizer PRIVATE minisgl_tokenizer minisgl_ipc)
set_target_properties(app_tokenizer PROPERTIES OUTPUT_NAME minisgl_tokenizer)
minisgl_target_defaults(app_tokenizer)

if(MINISGL_BUILD_GPU)
  add_executable(app_scheduler minisgl_scheduler.cpp)
  target_link_libraries(app_scheduler PRIVATE minisgl_scheduler minisgl_engine minisgl_ipc
                         minisgl_model_regs minisgl_attn_regs)
  set_target_properties(app_scheduler PROPERTIES OUTPUT_NAME minisgl_scheduler)
  minisgl_target_defaults(app_scheduler)
endif()
