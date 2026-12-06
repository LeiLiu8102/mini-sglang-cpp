# Tensor parallelism infra (design.md Phase 8): TCPStore/ProcessGroupNCCL bootstrap, the CpuComm abstraction
# (§6.3), DistributedImpl/C10dImpl (§3.6), and the cross-rank memory sync (§4.4's _sync_get_memory port).
add_library(minisgl_dist STATIC cpu_comm.cpp distributed.cpp init.cpp memory.cpp)
target_include_directories(minisgl_dist PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_dist PUBLIC minisgl_common minisgl_torch)
minisgl_target_defaults(minisgl_dist)
