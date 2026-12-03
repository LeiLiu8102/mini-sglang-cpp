add_library(minisgl_attn STATIC fa.cpp fi.cpp hybrid.cpp factory.cpp)
target_include_directories(minisgl_attn PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_attn PUBLIC minisgl_common minisgl_torch minisgl_kvcache minisgl_kernels minisgl_sched_core)
minisgl_target_defaults(minisgl_attn)

# The registrations ("fa", "fi") must not live in the static library: nothing references that file, so the
# linker would drop it. Consumers link this registration library instead and receive the object directly.
minisgl_add_registration_library(minisgl_attn_regs LIBS minisgl_attn SOURCES registry.cpp)
