// Prints whether "lonely" got registered. Exit code 0 = present, 1 = missing. Used by CTest in two flavours.
#include <cstdio>
#include "trap.h"
int main() {
  const bool present = TrapRegistry::instance().contains("lonely");
  std::printf("lonely %s\n", present ? "PRESENT" : "MISSING");
  return present ? 0 : 1;
}
