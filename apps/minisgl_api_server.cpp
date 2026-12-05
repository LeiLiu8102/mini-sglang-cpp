// python/minisgl/server/api_server.py's run_api_server (design.md §6.1/§9 Phase 5: "先非流式
// /v1/chat/completions"). Drogon-based, IO thread count 2-4 per design.md §6.1; the actual ZMQ<->HTTP bridge
// lives in ApiServer/ZmqIoThread (src/http/).
//
// usage: minisgl_api_server --model-id ID --frontend-addr ADDR --tokenizer-addr ADDR
//                             [--host HOST] [--port N] [--io-threads N]
#include <drogon/drogon.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "minisgl/http/server.h"

using namespace minisgl;

namespace {
struct Args {
  std::string model_id, frontend_addr, tokenizer_addr, host = "127.0.0.1";
  uint16_t port = 1919;
  size_t io_threads = 4;
};

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string flag = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", flag.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (flag == "--model-id") a.model_id = next();
    else if (flag == "--frontend-addr") a.frontend_addr = next();
    else if (flag == "--tokenizer-addr") a.tokenizer_addr = next();
    else if (flag == "--host") a.host = next();
    else if (flag == "--port") a.port = static_cast<uint16_t>(std::stoi(next()));
    else if (flag == "--io-threads") a.io_threads = static_cast<size_t>(std::stoul(next()));
    else { std::fprintf(stderr, "unknown flag %s\n", flag.c_str()); std::exit(2); }
  }
  if (a.model_id.empty() || a.frontend_addr.empty() || a.tokenizer_addr.empty()) {
    std::fprintf(stderr, "usage: minisgl_api_server --model-id ID --frontend-addr ADDR --tokenizer-addr ADDR "
                          "[--host HOST] [--port N] [--io-threads N]\n");
    std::exit(2);
  }
  return a;
}
}  // namespace

int main(int argc, char** argv) {
  Args a = parse_args(argc, argv);

  http::ApiServer api({a.model_id, a.frontend_addr, a.tokenizer_addr});
  api.register_routes();

  drogon::app().setThreadNum(a.io_threads).addListener(a.host, a.port);
  std::fprintf(stderr, "api_server listening on %s:%u (%zu IO threads)\n", a.host.c_str(), a.port, a.io_threads);
  drogon::app().run();
  return 0;
}
