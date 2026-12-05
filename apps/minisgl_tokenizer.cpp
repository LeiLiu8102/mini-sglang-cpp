// python/minisgl/tokenizer/server.py::tokenize_worker's IPC loop (design.md §6.5/§9 Phase 5). Thin wrapper
// around TokenizerWorker::process_batch: receive-and-drain-up-to-local_bs, dispatch, send results. The same
// binary serves as tokenizer, detokenizer, or both (one shared address) depending purely on the --listen
// argument, matching Python's single tokenize_worker function filling all three roles.
//
// usage: minisgl_tokenizer --snapshot <dir> --listen <addr> --create <0|1> --backend-addr <addr>
//                           --frontend-addr <addr> [--local-bs N] [--ready-addr <addr>] [--role <tag>]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "minisgl/common/log.h"
#include "minisgl/ipc/queue.h"
#include "minisgl/tokenizer/worker.h"

using namespace minisgl;

namespace {
struct Args {
  std::string snapshot, listen_addr, backend_addr, frontend_addr, ready_addr, role = "tokenizer";
  bool create = true;
  int64_t local_bs = 1;
};

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string flag = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", flag.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (flag == "--snapshot") a.snapshot = next();
    else if (flag == "--listen") a.listen_addr = next();
    else if (flag == "--create") a.create = next() != "0";
    else if (flag == "--backend-addr") a.backend_addr = next();
    else if (flag == "--frontend-addr") a.frontend_addr = next();
    else if (flag == "--local-bs") a.local_bs = std::stoll(next());
    else if (flag == "--ready-addr") a.ready_addr = next();
    else if (flag == "--role") a.role = next();
    else { std::fprintf(stderr, "unknown flag %s\n", flag.c_str()); std::exit(2); }
  }
  if (a.snapshot.empty() || a.listen_addr.empty() || a.backend_addr.empty() || a.frontend_addr.empty()) {
    std::fprintf(stderr, "usage: minisgl_tokenizer --snapshot DIR --listen ADDR --backend-addr ADDR "
                          "--frontend-addr ADDR [--create 0|1] [--local-bs N] [--ready-addr ADDR] [--role TAG]\n");
    std::exit(2);
  }
  return a;
}
}  // namespace

int main(int argc, char** argv) {
  log::set_tag("tokenizer");
  Args a = parse_args(argc, argv);

  TokenizerWorker worker(a.snapshot);
  ipc::PullQueue<TokenizerMsg> recv(a.listen_addr, a.create ? ipc::Bind::Create : ipc::Bind::Connect);
  ipc::PushQueue<BackendMsg> send_backend(a.backend_addr, ipc::Bind::Connect);
  ipc::PushQueue<FrontendMsg> send_frontend(a.frontend_addr, ipc::Bind::Connect);

  if (!a.ready_addr.empty()) {
    ipc::Socket ready(zmq::socket_type::push, a.ready_addr, ipc::Bind::Connect);
    ready.send_raw(a.role + " ready");
  }
  MINISGL_INFO("tokenizer worker (", a.role, ") ready, listening on ", a.listen_addr);

  while (true) {
    std::vector<TokenizerMsg> pending;
    pending.push_back(recv.get());  // blocking: always wait for at least one message
    while (static_cast<int64_t>(pending.size()) < a.local_bs && !recv.empty()) pending.push_back(recv.get());

    TokenizerWorker::Output out = worker.process_batch(pending);

    if (!out.to_backend.empty() || !out.to_abort.empty()) {
      std::vector<BackendMsg> items;
      for (auto& m : out.to_backend) items.push_back(std::move(m));
      for (auto& m : out.to_abort) items.push_back(std::move(m));
      if (items.size() == 1) send_backend.put(items[0]);
      else send_backend.put(BatchBackendMsg{std::move(items)});
    }
    if (!out.to_frontend.empty()) {
      if (out.to_frontend.size() == 1) {
        send_frontend.put(FrontendMsg{out.to_frontend[0]});
      } else {
        std::vector<FrontendMsg> items;
        for (auto& m : out.to_frontend) items.push_back(std::move(m));
        send_frontend.put(BatchFrontendMsg{std::move(items)});
      }
    }
  }
}
