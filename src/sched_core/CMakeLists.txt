add_library(minisgl_sched_core STATIC req.cpp managers.cpp core.cpp)
target_include_directories(minisgl_sched_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
# SchedulerCore creates its prefix cache by name, so every consumer needs the registrations: link them here (PUBLIC)
# so nobody has to remember to.
target_link_libraries(minisgl_sched_core PUBLIC minisgl_radix minisgl_cache_regs minisgl_message minisgl_common)
minisgl_target_defaults(minisgl_sched_core)
