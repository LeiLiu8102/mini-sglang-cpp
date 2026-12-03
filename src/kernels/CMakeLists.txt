add_library(minisgl_kernels STATIC sgl_ops.cpp fi_ops.cpp)
target_include_directories(minisgl_kernels PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_kernels PUBLIC minisgl_common minisgl_torch minisgl_tvm_ffi)
target_link_libraries(minisgl_kernels PRIVATE ${CMAKE_DL_LIBS})
# Exports PyModule_Create2 for the dlopen'd sgl_kernel modules: it must stay in the final binary's dynamic symbol table.
target_link_options(minisgl_kernels INTERFACE -rdynamic)
minisgl_target_defaults(minisgl_kernels)
