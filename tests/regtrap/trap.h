#pragma once
#include <functional>
#include "minisgl/common/registry.h"
using TrapFn = std::function<int()>;
struct TrapTag {};
using TrapRegistry = minisgl::Registry<TrapFn, TrapTag>;
