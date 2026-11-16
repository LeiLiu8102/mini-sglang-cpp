include(FetchContent)
set(FETCHCONTENT_QUIET ON)
# CMake >= 4 rejects third-party projects declaring cmake_minimum_required < 3.5 (libzmq 4.3.5 does).
# This only relaxes the check for dependencies; our own CMakeLists require 3.27.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

# --- libzmq: prefer a system install, else build the C library from source ---
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(ZMQ QUIET IMPORTED_TARGET libzmq)
endif()
if(NOT ZMQ_FOUND)
  message(STATUS "libzmq not found on system; building from source")
  FetchContent_Declare(libzmq GIT_REPOSITORY https://github.com/zeromq/libzmq.git GIT_TAG v4.3.5 GIT_SHALLOW ON)
  set(ZMQ_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(WITH_PERF_TOOL OFF CACHE BOOL "" FORCE)
  set(ENABLE_CPACK OFF CACHE BOOL "" FORCE)
  set(BUILD_SHARED OFF CACHE BOOL "" FORCE)
  set(BUILD_STATIC ON CACHE BOOL "" FORCE)
  set(WITH_DOCS OFF CACHE BOOL "" FORCE)
  set(WITH_LIBSODIUM OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(libzmq)
  add_library(minisgl_zmq_c INTERFACE)
  target_link_libraries(minisgl_zmq_c INTERFACE libzmq-static)
  target_include_directories(minisgl_zmq_c INTERFACE ${libzmq_SOURCE_DIR}/include)
else()
  add_library(minisgl_zmq_c INTERFACE)
  target_link_libraries(minisgl_zmq_c INTERFACE PkgConfig::ZMQ)
endif()

# --- cppzmq (header-only) ---
# SOURCE_SUBDIR points at a non-existent dir => download only, do not run its CMakeLists.
FetchContent_Declare(cppzmq GIT_REPOSITORY https://github.com/zeromq/cppzmq.git GIT_TAG v4.10.0 GIT_SHALLOW ON
                     SOURCE_SUBDIR _no_cmake_)
FetchContent_MakeAvailable(cppzmq)
add_library(minisgl_cppzmq INTERFACE)
target_include_directories(minisgl_cppzmq SYSTEM INTERFACE ${cppzmq_SOURCE_DIR})
target_link_libraries(minisgl_cppzmq INTERFACE minisgl_zmq_c)

# --- msgpack-c (C++ header-only). Pinned by us (see docs/spikes.md S5). ---
FetchContent_Declare(msgpack GIT_REPOSITORY https://github.com/msgpack/msgpack-c.git GIT_TAG cpp-6.1.1 GIT_SHALLOW ON
                     SOURCE_SUBDIR _no_cmake_)
FetchContent_MakeAvailable(msgpack)
add_library(minisgl_msgpack INTERFACE)
target_include_directories(minisgl_msgpack SYSTEM INTERFACE ${msgpack_SOURCE_DIR}/include)
target_compile_definitions(minisgl_msgpack INTERFACE MSGPACK_NO_BOOST MSGPACK_USE_DEFINE_MAP)

# --- nlohmann/json: tests/tools only (L0 product code does not use JSON) ---
FetchContent_Declare(nlohmann_json GIT_REPOSITORY https://github.com/nlohmann/json.git GIT_TAG v3.11.3 GIT_SHALLOW ON
                     SOURCE_SUBDIR _no_cmake_)
FetchContent_MakeAvailable(nlohmann_json)
add_library(minisgl_json INTERFACE)
target_include_directories(minisgl_json SYSTEM INTERFACE ${nlohmann_json_SOURCE_DIR}/include)

# --- GoogleTest ---
if(MINISGL_BUILD_TESTS)
  FetchContent_Declare(googletest GIT_REPOSITORY https://github.com/google/googletest.git GIT_TAG v1.15.2 GIT_SHALLOW ON)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()
