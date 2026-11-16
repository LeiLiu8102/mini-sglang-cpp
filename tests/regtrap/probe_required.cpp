// Same, but protected by the startup assertion: a lost registration must abort with a readable message.
#include "trap.h"
int main() {
  minisgl::require_registered<TrapRegistry>("trap functions", {"lonely"});
  return 0;
}
