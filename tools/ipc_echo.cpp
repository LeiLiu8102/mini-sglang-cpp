// Test helper (not product code): bind PULL at <in>, decode BackendMsg, re-encode, PUSH to <out>.
// Used by tests/interop/test_python_cpp_ipc.py to prove Python <-> C++ over a real ZMQ ipc socket.
#include <cstdio>
#include <cstdlib>
#include "minisgl/ipc/queue.h"
using namespace minisgl;
int main(int argc, char** argv) {
  if (argc != 4) { std::fprintf(stderr, "usage: ipc_echo <in-addr> <out-addr> <count>\n"); return 2; }
  ipc::PullQueue<BackendMsg> in(argv[1], ipc::Bind::Create);
  ipc::PushQueue<BackendMsg> out(argv[2], ipc::Bind::Connect);
  std::printf("READY\n"); std::fflush(stdout);
  for (int i = 0, n = std::atoi(argv[3]); i < n; ++i) out.put(in.get());
  return 0;
}
