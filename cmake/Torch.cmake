# L1 (GPU) dependencies. Only included when MINISGL_BUILD_GPU=ON.
#
# We use the pip-installed torch (NOT a separate libtorch zip) so the C++ ABI matches the prebuilt sgl_kernel /
# flashinfer binaries we dlopen at runtime (design.md §5.2).
#
# Inputs (cache variables):
#   MINISGL_PYTHON      python interpreter whose site-packages holds torch / nvidia-nccl / tvm_ffi
# Outputs: targets  minisgl_torch (libtorch + ABI-safe NCCL headers)  and  minisgl_tvm_ffi.
set(MINISGL_PYTHON "python3" CACHE STRING "python with torch installed")

execute_process(COMMAND ${MINISGL_PYTHON} -c "import torch.utils,sys;sys.stdout.write(torch.utils.cmake_prefix_path)"
                OUTPUT_VARIABLE _torch_prefix RESULT_VARIABLE _rc)
if(NOT _rc EQUAL 0 OR _torch_prefix STREQUAL "")
  message(FATAL_ERROR "cannot import torch with '${MINISGL_PYTHON}'; set -DMINISGL_PYTHON=/path/to/python")
endif()
list(APPEND CMAKE_PREFIX_PATH "${_torch_prefix}")
execute_process(COMMAND ${MINISGL_PYTHON} -c "import site,sys;sys.stdout.write(site.getsitepackages()[0])"
                OUTPUT_VARIABLE MINISGL_SITE_PACKAGES)
find_package(Torch REQUIRED)

# --- NCCL header trap (docs/spikes.md S4) --------------------------------------------------------------------------
# <nccl.h> from /usr/include (2.28) vs the NCCL libtorch was built against (pip nvidia-nccl, 2.30): the structs
# embedded in ProcessGroupNCCL::Options differ in layout -> silent heap corruption. Put the pip headers FIRST.
set(_nccl_inc "${MINISGL_SITE_PACKAGES}/nvidia/nccl/include")
if(NOT EXISTS "${_nccl_inc}/nccl.h")
  message(FATAL_ERROR "pip nvidia-nccl headers not found at ${_nccl_inc}; they must match libtorch's NCCL")
endif()

add_library(minisgl_torch INTERFACE)
target_include_directories(minisgl_torch BEFORE INTERFACE "${_nccl_inc}")
target_compile_definitions(minisgl_torch INTERFACE USE_C10D_NCCL USE_C10D)
target_link_libraries(minisgl_torch INTERFACE ${TORCH_LIBRARIES})
# Absolute RPATH so binaries do not depend on LD_LIBRARY_PATH.
set(MINISGL_TORCH_LIB_DIR "${_torch_prefix}/../../lib")
get_filename_component(MINISGL_TORCH_LIB_DIR "${MINISGL_TORCH_LIB_DIR}" ABSOLUTE)
target_link_options(minisgl_torch INTERFACE "-Wl,-rpath,${MINISGL_TORCH_LIB_DIR}")

# --- tvm-ffi (to call FlashInfer's prebuilt modules) ---------------------------------------------------------------
set(_tvm_root "${MINISGL_SITE_PACKAGES}/tvm_ffi")
add_library(minisgl_tvm_ffi INTERFACE)
target_include_directories(minisgl_tvm_ffi SYSTEM INTERFACE "${_tvm_root}/include")
target_link_directories(minisgl_tvm_ffi INTERFACE "${_tvm_root}/lib")
target_link_libraries(minisgl_tvm_ffi INTERFACE tvm_ffi)
target_link_options(minisgl_tvm_ffi INTERFACE "-Wl,-rpath,${_tvm_root}/lib")

message(STATUS "torch prefix: ${_torch_prefix}")
message(STATUS "site-packages: ${MINISGL_SITE_PACKAGES}")
