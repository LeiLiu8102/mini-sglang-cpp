add_library(minisgl_kvcache STATIC pool.cpp)
target_include_directories(minisgl_kvcache PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_kvcache PUBLIC minisgl_torch)
minisgl_target_defaults(minisgl_kvcache)
