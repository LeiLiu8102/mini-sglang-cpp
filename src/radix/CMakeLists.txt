add_library(minisgl_radix STATIC radix_cache.cpp cache_factory.cpp)
target_include_directories(minisgl_radix PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(minisgl_radix PUBLIC minisgl_common)
minisgl_target_defaults(minisgl_radix)

# The registrations ("radix", "naive") must not live in the static library: nothing references that file, so the
# linker would drop it. Consumers link this registration library instead and receive the object directly.
minisgl_add_registration_library(minisgl_cache_regs cache_registry.cpp)
target_link_libraries(minisgl_cache_regs INTERFACE minisgl_radix)
