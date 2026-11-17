# Self-registering translation units (MINISGL_REGISTER) are silently DROPPED by the linker when they sit in a
# static library and nothing references a symbol from them (reproduced in tests/regtrap). Two defences:
#
#  1. minisgl_add_registration_library(<name> LIBS <dep...> SOURCES <src...>)  -- build them as an OBJECT library
#     whose objects are handed to every consumer directly ($<TARGET_OBJECTS>), so they are linked unconditionally.
#     `LIBS` are the dependencies needed to COMPILE the sources (include dirs etc.); they are not propagated to
#     consumers of ${name} on purpose -- a consumer that needs them links them itself, same as any other library.
#  2. require_registered<Registry>(...) at startup (include/minisgl/common/registry.h) -- turns any remaining loss
#     into an immediate, readable failure instead of a missing feature discovered much later.
#
# Usage:
#   minisgl_add_registration_library(minisgl_model_regs LIBS minisgl_models SOURCES qwen2.cpp)
#   target_link_libraries(my_exe PRIVATE minisgl_model_regs)      # objects are linked into my_exe
function(minisgl_add_registration_library name)
  cmake_parse_arguments(ARG "" "" "LIBS;SOURCES" ${ARGN})
  add_library(${name}_objs OBJECT ${ARG_SOURCES})
  target_include_directories(${name}_objs PUBLIC ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(${name}_objs PRIVATE ${ARG_LIBS})
  minisgl_target_defaults(${name}_objs)
  # An INTERFACE library carrying the objects: every target that links it receives them directly.
  add_library(${name} INTERFACE)
  target_sources(${name} INTERFACE $<TARGET_OBJECTS:${name}_objs>)
endfunction()
