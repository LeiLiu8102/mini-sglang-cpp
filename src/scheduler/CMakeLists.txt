# The final executable must ALSO link minisgl_model_regs + minisgl_attn_regs (same reason as src/engine).
add_library(minisgl_scheduler STATIC scheduler.cpp)
target_include_directories(minisgl_scheduler PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_scheduler PUBLIC minisgl_engine minisgl_sched_core minisgl_torch)
minisgl_target_defaults(minisgl_scheduler)
