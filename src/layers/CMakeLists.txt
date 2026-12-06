add_library(minisgl_layers STATIC linear.cpp norm.cpp embedding.cpp rotary.cpp attention.cpp mlp.cpp moe.cpp)
target_include_directories(minisgl_layers PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_layers PUBLIC minisgl_common minisgl_torch minisgl_kernels minisgl_attn minisgl_model_config minisgl_dist minisgl_moe)
minisgl_target_defaults(minisgl_layers)
