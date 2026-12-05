# Pure C++ (no CUDA/libtorch); needs cargo to build tokenizers-cpp's Rust crate (cmake/Dependencies.cmake).
add_library(minisgl_tokenizer STATIC tokenize.cpp detokenize.cpp worker.cpp eos.cpp)
target_include_directories(minisgl_tokenizer PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_tokenizer PUBLIC minisgl_common minisgl_message minisgl_radix PRIVATE minisgl_tokenizers minisgl_minja minisgl_json)
minisgl_target_defaults(minisgl_tokenizer)
