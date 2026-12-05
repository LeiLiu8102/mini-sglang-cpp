# Pure C++ (no CUDA/libtorch): HTTP<->ZMQ bridge only, no model/engine dependency.
add_library(minisgl_http STATIC server.cpp zmq_io.cpp)
target_include_directories(minisgl_http PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_http PUBLIC minisgl_common minisgl_message minisgl_ipc drogon)
minisgl_target_defaults(minisgl_http)
