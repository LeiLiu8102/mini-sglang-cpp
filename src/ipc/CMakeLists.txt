add_library(minisgl_ipc STATIC queue.cpp)
target_include_directories(minisgl_ipc PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_ipc PUBLIC minisgl_message minisgl_cppzmq minisgl_common)
minisgl_target_defaults(minisgl_ipc)
