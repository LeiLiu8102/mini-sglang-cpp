# design.md §3.5/§5.5: MoE backend abstraction (BaseMoeBackend) + the libtorch reference implementation
# ("option B": per-expert loop, no Triton). factory.cpp is pure lookup; registry.cpp self-registers "fused"
# and must not be dropped by the linker (see cmake/Registration.cmake).
add_library(minisgl_moe STATIC fused.cpp factory.cpp)
target_include_directories(minisgl_moe PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_moe PUBLIC minisgl_common minisgl_torch minisgl_kernels)
minisgl_target_defaults(minisgl_moe)

minisgl_add_registration_library(minisgl_moe_regs LIBS minisgl_moe SOURCES registry.cpp)
