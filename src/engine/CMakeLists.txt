# The final executable must ALSO link minisgl_model_regs + minisgl_attn_regs (force-linked registration
# libraries, cmake/Registration.cmake): create_model/create_attention_backend only find what those force-link,
# and minisgl_engine itself has no model/backend names baked in to accidentally keep one alive.
add_library(minisgl_engine STATIC engine.cpp graph.cpp)
target_include_directories(minisgl_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_engine PUBLIC minisgl_models minisgl_weight_loader minisgl_kvcache minisgl_attn minisgl_sched_core minisgl_torch minisgl_dist minisgl_moe)
minisgl_target_defaults(minisgl_engine)
