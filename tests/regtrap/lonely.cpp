// A self-registering TU that no other symbol refers to -- the exact shape of cache_registry.cpp.
#include "trap.h"
MINISGL_REGISTER(TrapRegistry, "lonely", [] { return 42; });
