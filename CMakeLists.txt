cmake_minimum_required(VERSION 3.27)
project(minisgl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(MINISGL_BUILD_GPU "Build L1 (libtorch/CUDA) targets" OFF)
option(MINISGL_BUILD_TESTS "Build tests" ON)
set(MINISGL_SANITIZE "" CACHE STRING "Comma-separated sanitizers, e.g. address,undefined or thread")

include(cmake/Dependencies.cmake)
include(cmake/Warnings.cmake)
include(cmake/Registration.cmake)

add_subdirectory(src)
if(MINISGL_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
