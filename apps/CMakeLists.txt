# app_* names avoid colliding with the identically-named minisgl_tokenizer/minisgl_scheduler LIBRARY targets
# (src/tokenizer, src/scheduler); OUTPUT_NAME restores the intended executable filename.
#
# app_tokenizer is L0 (no CUDA/libtorch): builds and runs on the Mac. app_scheduler needs the GPU
# engine/model/attention stack, so it's gated the same way tests/gpu/ is.
add_executable(app_tokenizer minisgl_tokenizer.cpp)
target_link_libraries(app_tokenizer PRIVATE minisgl_tokenizer minisgl_ipc)
set_target_properties(app_tokenizer PROPERTIES OUTPUT_NAME minisgl_tokenizer)
minisgl_target_defaults(app_tokenizer)

# app_api_server is also L0: the HTTP<->ZMQ bridge (src/http/) has no model/engine dependency.
add_executable(app_api_server minisgl_api_server.cpp)
target_link_libraries(app_api_server PRIVATE minisgl_http)
set_target_properties(app_api_server PROPERTIES OUTPUT_NAME minisgl_api_server)
minisgl_target_defaults(app_api_server)

if(MINISGL_BUILD_GPU)
  add_executable(app_scheduler minisgl_scheduler.cpp)
  target_link_libraries(app_scheduler PRIVATE minisgl_scheduler minisgl_engine minisgl_ipc minisgl_tokenizer
                         minisgl_model_regs minisgl_attn_regs minisgl_moe_regs)
  set_target_properties(app_scheduler PROPERTIES OUTPUT_NAME minisgl_scheduler)
  minisgl_target_defaults(app_scheduler)
endif()

# minisgl_launcher itself needs no CUDA/libtorch (it fork/execs the scheduler as a separate process; the
# api_server it runs in-process is L0), but uses prctl(PR_SET_PDEATHSIG) (<sys/prctl.h>), which is Linux-only
# -- matches where the multi-process deployment this launches actually runs (design.md §6.2); not part of the
# Mac-buildable L0 subset (§5.4).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(app_launcher minisgl_launcher.cpp)
  target_link_libraries(app_launcher PRIVATE minisgl_ipc minisgl_http)
  set_target_properties(app_launcher PROPERTIES OUTPUT_NAME minisgl_launcher)
  minisgl_target_defaults(app_launcher)

  # minisgl_shell (design.md §6.6): same fork/execv/prctl backend orchestration as app_launcher, but drives
  # the REPL loop directly over minisgl_ipc (no Drogon/HTTP -- see minisgl_shell.cpp's header comment).
  add_executable(app_shell minisgl_shell.cpp)
  target_link_libraries(app_shell PRIVATE minisgl_ipc)
  set_target_properties(app_shell PROPERTIES OUTPUT_NAME minisgl_shell)
  minisgl_target_defaults(app_shell)
endif()
