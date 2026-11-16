add_library(minisgl_common STATIC env.cpp log.cpp)
target_include_directories(minisgl_common PUBLIC ${PROJECT_SOURCE_DIR}/include)
minisgl_target_defaults(minisgl_common)
