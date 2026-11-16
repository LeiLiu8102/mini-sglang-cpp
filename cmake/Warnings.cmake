# Applies to our targets only (call minisgl_target_defaults(<tgt>)); never to third-party code.
function(minisgl_target_defaults tgt)
  target_compile_options(${tgt} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
  if(MINISGL_SANITIZE)
    target_compile_options(${tgt} PUBLIC -fsanitize=${MINISGL_SANITIZE} -fno-omit-frame-pointer)
    target_link_options(${tgt} PUBLIC -fsanitize=${MINISGL_SANITIZE})
  endif()
endfunction()
