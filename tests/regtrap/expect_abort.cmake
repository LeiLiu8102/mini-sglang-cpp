# usage: cmake -DCMD=<exe> -DPATTERN=<regex> -P expect_abort.cmake
# Passes only if CMD terminates abnormally (non-zero / signal) AND its stderr matches PATTERN.
execute_process(COMMAND ${CMD} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(rc EQUAL 0)
  message(FATAL_ERROR "expected ${CMD} to abort, but it exited successfully")
endif()
if(NOT err MATCHES "${PATTERN}")
  message(FATAL_ERROR "${CMD} aborted (rc=${rc}) but its message did not match '${PATTERN}':\n${err}")
endif()
message(STATUS "aborted as expected (rc=${rc}) with the expected message")
