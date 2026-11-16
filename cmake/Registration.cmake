# Self-registering translation units (MINISGL_REGISTER) are silently DROPPED by the linker when they sit in a
# static library and nothing references a symbol from them (reproduced in tests/regtrap). Two defences:
#
#  1. minisgl_add_registration_library(<name> <sources...>)   -- build them as an OBJECT library whose objects are
#     handed to every consumer directly ($<TARGET_OBJECTS>), so they are linked unconditionally.
#  2. MINISGL_REQUIRE_REGISTERED(...) at startup (include/minisgl/common/registry.h) -- turns any remaining loss
#     into an immediate, readable failure instead of a missing feature discovered much later.
#
# Usage:
#   minisgl_add_registration_library(minisgl_cache_regs cache_registry.cpp)
#   target_link_libraries(my_exe PRIVATE minisgl_cache_regs)      # objects are linked into my_exe
function(minisgl_add_registration_library name)
  add_library(${name}_objs OBJECT ${ARGN})
  target_include_directories(${name}_objs PUBLIC ${PROJECT_SOURCE_DIR}/include)
  minisgl_target_defaults(${name}_objs)
  # An INTERFACE library carrying the objects: every target that links it receives them directly.
  add_library(${name} INTERFACE)
  target_sources(${name} INTERFACE $<TARGET_OBJECTS:${name}_objs>)
  target_link_libraries(${name} INTERFACE ${name}_objs)
endfunction()
