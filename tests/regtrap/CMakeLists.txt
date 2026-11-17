# Proves the registration problem is real and that minisgl_add_registration_library() solves it.
#
#   trap_plain : "lonely" lives in a PLAIN static library          -> linker drops it  -> must be MISSING
#   trap_fixed : "lonely" lives in a registration library          -> kept             -> must be PRESENT
#   trap_guard : like trap_plain but calls require_registered()    -> must ABORT loudly
#
# If a future toolchain stops dropping the object, trap_plain flips to PRESENT and its test fails: that tells us
# the whole mechanism (and this test) can be retired, instead of silently rotting into a no-op.
add_library(trap_plain_lib STATIC lonely.cpp)
target_include_directories(trap_plain_lib PUBLIC ${PROJECT_SOURCE_DIR}/include)

minisgl_add_registration_library(trap_fixed_lib LIBS minisgl_common SOURCES lonely.cpp)

add_executable(trap_plain probe.cpp)
target_link_libraries(trap_plain PRIVATE trap_plain_lib)
add_executable(trap_fixed probe.cpp)
target_link_libraries(trap_fixed PRIVATE trap_fixed_lib)
add_executable(trap_guard probe_required.cpp)
target_link_libraries(trap_guard PRIVATE trap_plain_lib)
foreach(t trap_plain trap_fixed trap_guard)
  target_include_directories(${t} PRIVATE ${PROJECT_SOURCE_DIR}/include)
  minisgl_target_defaults(${t})
endforeach()

add_test(NAME regtrap.plain_static_library_loses_the_registration COMMAND trap_plain)
set_tests_properties(regtrap.plain_static_library_loses_the_registration PROPERTIES WILL_FAIL TRUE)
add_test(NAME regtrap.registration_library_keeps_it COMMAND trap_fixed)
add_test(NAME regtrap.startup_assertion_aborts_with_a_clear_message
         COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:trap_guard>
                 "-DPATTERN=startup check failed: trap functions not registered: \\[lonely\\]"
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_abort.cmake)
