// python/minisgl/server/launch.py::launch_server (design.md §6.2). fork()+execv() (NOT bare fork -- CUDA/ZMQ
// contexts and libtorch's internal threads are fork-unsafe, so every child must exec a clean process image)
// the scheduler and tokenizer/detokenizer executables, wait for a ready handshake from each (WITH a timeout --
// Python's bare `ack_queue.get()` has none and hangs forever if a child fails to start, design.md explicitly
// calls this out as a bug not to inherit), monitor them for the process lifetime (any child's abnormal exit
// triggers SIGTERM-then-SIGKILL of all the others), and run the API server IN THIS PROCESS once the backend is
// ready -- matching Python's launch_server, where the SAME process that spawns the worker subprocesses also
// runs uvicorn (design.md §6.2's diagram: "launcher ─自己→ api_server"). drogon::app().run() blocks the main
// thread, so child monitoring runs on its own std::thread; a child's abnormal exit calls drogon::app().quit()
// to unwind run() cleanly instead of the monitor thread calling _Exit itself.
//
// Linux-only (prctl(PR_SET_PDEATHSIG) has no portable equivalent) -- matches where this actually runs; the
// project's Mac-buildable L0 subset (design.md §5.4) never includes apps/.
//
// usage: minisgl_launcher --model-dir DIR [--attn-backend NAME] [--num-tokenizer N] [--num-pages N]
//                           [--max-running-req N] [--page-size N] [--cache-type radix|naive]
//                           [--max-prefill-length N] [--cuda-graph-bs N,N,...] [--overlap]
//                           [--ready-timeout-ms N] [--host HOST] [--port N] [--io-threads N]
//                           [--tp N] [--dist-port N]
//
// --tp N (design.md Phase 8): spawns N minisgl_scheduler processes, rank 0..N-1, all sharing one TCPStore
// rendezvous (127.0.0.1:--dist-port) and one PUB/SUB broadcast socket (rank0 PUBs, every other rank SUBs,
// design.md §6.3). Only rank0 talks to the tokenizer/detokenizer and only rank0 sends a ready ack -- the
// launcher's N+2 expected-acks count (§6.2) therefore stays num_tokenizer+2 regardless of --tp, same as TP=1.
#include <drogon/drogon.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "minisgl/http/server.h"
#include "minisgl/ipc/queue.h"

using namespace minisgl;

namespace {
std::string cuda_graph_bs_raw;  // kept as the raw CLI string, forwarded to the scheduler verbatim

struct Args {
  std::string model_dir, attn_backend = "fa", moe_backend = "fused", host = "127.0.0.1", cache_type = "radix";
  int64_t num_tokenizer = 0;  // 0 => share_tokenizer: the single worker acts as both tokenizer and detokenizer
  int64_t num_pages = 4096, max_running_req = 256, page_size = 1, max_prefill_length = 8192;
  int64_t ready_timeout_ms = 30000;
  uint16_t port = 1919;
  size_t io_threads = 4;
  bool overlap = false;
  int64_t tp = 1;               // design.md Phase 8
  uint16_t dist_port = 29500;
};

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string flag = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", flag.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (flag == "--model-dir") a.model_dir = next();
    else if (flag == "--attn-backend") a.attn_backend = next();
    else if (flag == "--moe-backend") a.moe_backend = next();
    else if (flag == "--num-tokenizer") a.num_tokenizer = std::stoll(next());
    else if (flag == "--num-pages") a.num_pages = std::stoll(next());
    else if (flag == "--max-running-req") a.max_running_req = std::stoll(next());
    else if (flag == "--page-size") a.page_size = std::stoll(next());
    else if (flag == "--cache-type") a.cache_type = next();
    else if (flag == "--max-prefill-length") a.max_prefill_length = std::stoll(next());
    else if (flag == "--cuda-graph-bs") cuda_graph_bs_raw = next();
    else if (flag == "--overlap") a.overlap = true;
    else if (flag == "--ready-timeout-ms") a.ready_timeout_ms = std::stoll(next());
    else if (flag == "--host") a.host = next();
    else if (flag == "--port") a.port = static_cast<uint16_t>(std::stoi(next()));
    else if (flag == "--io-threads") a.io_threads = static_cast<size_t>(std::stoul(next()));
    else if (flag == "--tp") a.tp = std::stoll(next());
    else if (flag == "--dist-port") a.dist_port = static_cast<uint16_t>(std::stoi(next()));
    else { std::fprintf(stderr, "unknown flag %s\n", flag.c_str()); std::exit(2); }
  }
  if (a.model_dir.empty()) {
    std::fprintf(stderr, "usage: minisgl_launcher --model-dir DIR [--attn-backend NAME] [--num-tokenizer N] "
                          "[--num-pages N] [--max-running-req N] [--page-size N] [--cache-type radix|naive] "
                          "[--max-prefill-length N] [--cuda-graph-bs N,N,...] [--overlap] [--ready-timeout-ms N] "
                          "[--host HOST] [--port N] [--io-threads N] [--tp N] [--dist-port N]\n");
    std::exit(2);
  }
  if (a.tp < 1) { std::fprintf(stderr, "--tp must be >= 1\n"); std::exit(2); }
  return a;
}

// Async-signal-safe ONLY: set an atomic flag, nothing else (design.md §6.2's explicit rule).
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

struct Child {
  pid_t pid;
  std::string role;  // for log messages / "which role never came up" timeout reporting
};

// fork()+execv(): NOT a bare fork (see file header). `args` must NOT include argv[0] -- it is prepended here.
pid_t spawn(const std::string& exe, const std::vector<std::string>& args) {
  const pid_t pid = fork();
  if (pid < 0) { std::perror("fork"); std::exit(1); }
  if (pid == 0) {
    prctl(PR_SET_PDEATHSIG, SIGTERM);  // orphaned (launcher killed with -9) children self-terminate
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(exe.c_str()));
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    execv(exe.c_str(), argv.data());
    std::perror(("execv " + exe).c_str());  // only reached on exec failure
    std::_Exit(127);
  }
  return pid;
}

void kill_all(const std::vector<Child>& children, int sig) {
  for (const auto& c : children) kill(c.pid, sig);
}

// unlink() every ipc:// socket file under `dir`, then rmdir() the now-empty directory. design.md §6.2: the
// launcher (unlike Python, which relies on process death alone) must do this explicitly -- a `kill -9` of the
// launcher ITSELF will still leave these behind (no handler runs), which design.md §10 accepts as a known gap
// mitigated by "clean stale same-prefix files at next startup", not attempted here.
void cleanup_sockets(const std::string& dir) {
  for (const char* name : {"ready", "backend", "detok", "tok", "frontend", "broadcast"}) unlink((dir + "/" + name).c_str());
  rmdir(dir.c_str());
}

// Resolves a sibling executable relative to the launcher's OWN binary location (not relative to the current
// working directory, which the launcher's caller should not have to control) via /proc/self/exe (Linux-only,
// matches this file's prctl dependency).
std::string sibling_exe(const std::string& name) {
  char buf[4096];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) { std::perror("readlink /proc/self/exe"); std::exit(1); }
  buf[n] = '\0';
  std::string self(buf);
  const size_t slash = self.rfind('/');
  return (slash == std::string::npos ? std::string() : self.substr(0, slash + 1)) + name;
}

// SIGTERM everyone, give them a moment, SIGKILL anyone still alive. Used both on abnormal-child-exit and on
// our own graceful shutdown.
void terminate_all(const std::vector<Child>& children) {
  kill_all(children, SIGTERM);
  for (int waited_ms = 0; waited_ms < 3000; waited_ms += 50) {
    bool any_alive = false;
    for (const auto& c : children) {
      if (waitpid(c.pid, nullptr, WNOHANG) == 0) any_alive = true;
    }
    if (!any_alive) return;
    usleep(50000);
  }
  kill_all(children, SIGKILL);
  for (const auto& c : children) waitpid(c.pid, nullptr, 0);
}
}  // namespace

int main(int argc, char** argv) {
  Args a = parse_args(argc, argv);

  struct sigaction sa{};
  sa.sa_handler = on_signal;
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);

  char tmp_template[] = "/tmp/minisgl_launcher.XXXXXX";
  const char* dir = mkdtemp(tmp_template);
  if (!dir) { std::perror("mkdtemp"); return 1; }
  const std::string ready_addr = std::string("ipc://") + dir + "/ready";
  const std::string backend_addr = std::string("ipc://") + dir + "/backend";
  const std::string detok_addr = std::string("ipc://") + dir + "/detok";
  const std::string tok_addr = a.num_tokenizer > 0 ? std::string("ipc://") + dir + "/tok" : detok_addr;

  ipc::Socket ready_channel(zmq::socket_type::pull, ready_addr, ipc::Bind::Create);
  const std::string scheduler_exe = sibling_exe("minisgl_scheduler");
  const std::string tokenizer_exe = sibling_exe("minisgl_tokenizer");
  const std::string frontend_addr = std::string("ipc://") + dir + "/frontend";
  const std::string broadcast_addr = std::string("ipc://") + dir + "/broadcast";  // design.md Phase 8 §6.3

  std::vector<Child> children;
  // One minisgl_scheduler process per TP rank (python's launch.py: `for i in range(world_size)`, mp.Process
  // per rank). Every rank gets the SAME --listen/--detok-addr/--broadcast-addr/--dist-port -- only rank0
  // actually binds/connects the tokenizer-facing sockets and sends a ready ack (see minisgl_scheduler.cpp's
  // `is_primary()` gating); non-primary ranks ignore those flags entirely but still need the TCPStore
  // rendezvous address to be identical across the whole group.
  for (int64_t rank = 0; rank < a.tp; ++rank) {
    std::vector<std::string> scheduler_args = {
        "--model-dir", a.model_dir, "--attn-backend", a.attn_backend, "--moe-backend", a.moe_backend, "--listen", backend_addr,
        "--detok-addr", detok_addr, "--num-pages", std::to_string(a.num_pages),
        "--max-running-req", std::to_string(a.max_running_req), "--page-size",
        std::to_string(a.page_size), "--cache-type", a.cache_type, "--max-prefill-length",
        std::to_string(a.max_prefill_length), "--tp-rank", std::to_string(rank), "--tp-size",
        std::to_string(a.tp), "--dist-port", std::to_string(a.dist_port)};
    if (rank == 0) { scheduler_args.push_back("--ready-addr"); scheduler_args.push_back(ready_addr); }
    if (a.tp > 1) { scheduler_args.push_back("--broadcast-addr"); scheduler_args.push_back(broadcast_addr); }
    if (!cuda_graph_bs_raw.empty()) { scheduler_args.push_back("--cuda-graph-bs"); scheduler_args.push_back(cuda_graph_bs_raw); }
    if (a.overlap) scheduler_args.push_back("--overlap");
    children.push_back({spawn(scheduler_exe, scheduler_args), "scheduler-" + std::to_string(rank)});
  }
  children.push_back({spawn(tokenizer_exe,
                             {"--snapshot", a.model_dir, "--listen", detok_addr, "--create", "1", "--backend-addr",
                              backend_addr, "--frontend-addr", frontend_addr,
                              "--ready-addr", ready_addr, "--role", "detokenizer"}),
                       "detokenizer"});
  for (int64_t i = 0; i < a.num_tokenizer; ++i) {
    children.push_back({spawn(tokenizer_exe,
                               {"--snapshot", a.model_dir, "--listen", tok_addr, "--create", "0", "--backend-addr",
                                backend_addr, "--frontend-addr", frontend_addr,
                                "--ready-addr", ready_addr, "--role", "tokenizer-" + std::to_string(i)}),
                         "tokenizer-" + std::to_string(i)});
  }

  // 1 scheduler ACK (only rank0 sends one, regardless of --tp -- design.md Phase 8/python's launch.py: "only
  // the primary rank sends ack") + 1 detokenizer + num_tokenizer tokenizers (§6.2: "N+2" where N=num_tokenizer).
  const size_t expected_acks = children.size() - static_cast<size_t>(a.tp - 1);
  size_t acked = 0;
  const auto deadline_ms = a.ready_timeout_ms;
  int64_t waited_ms = 0;
  while (acked < expected_acks) {
    auto msg = ready_channel.recv_raw(std::chrono::milliseconds(100));
    if (msg) { std::fprintf(stderr, "launcher: %s\n", msg->c_str()); ++acked; continue; }
    waited_ms += 100;
    if (waited_ms >= deadline_ms) {
      std::fprintf(stderr, "launcher: timed out after %lldms waiting for ready acks (%zu/%zu); roles still "
                            "pending: ", static_cast<long long>(deadline_ms), acked, expected_acks);
      // Best-effort "which role never came up": we don't track which acks arrived by role (ready messages are
      // free-form strings), so report all roles that were spawned -- good enough to point at the right log.
      for (const auto& c : children) std::fprintf(stderr, "%s ", c.role.c_str());
      std::fprintf(stderr, "\n");
      terminate_all(children);
      cleanup_sockets(dir);
      return 1;
    }
  }
  std::printf("BACKEND_READY\n");
  std::fflush(stdout);

  // api_server runs IN THIS PROCESS (design.md §6.2: "launcher ─自己→ api_server"), registered before
  // app().run() per drogon's own convention. Backend process monitoring moves to its own thread since
  // app().run() blocks the calling thread until app().quit() (or a fatal drogon-internal error) returns it.
  http::ApiServer api({a.model_dir, frontend_addr, detok_addr});
  api.register_routes();
  // Drogon force-closes any connection idle (no read/write) for `setIdleConnectionTimeout` seconds,
  // default 60. A streaming chat request can legitimately sit with zero bytes written for well over a
  // minute while queued behind other requests' prefill (no equivalent cap on the scheduler side, and no
  // equivalent timeout in Python's uvicorn) -- under load this silently truncates the stream mid-flight
  // (client sees "incomplete chunked read"), not a hang, so it doesn't show up in the soak test's hang
  // detection. Disable it (0 = never) to match uvicorn's behavior.
  drogon::app().setIdleConnectionTimeout(0).setThreadNum(a.io_threads).addListener(a.host, a.port);

  std::atomic<bool> monitor_should_run{true};
  std::thread monitor([&] {
    // waitpid(-1)-style loop over our specific children (unlike Python's catch-all forever scheduler
    // process, here we poll because we also need to notice our OWN g_stop flag / monitor_should_run).
    while (monitor_should_run.load() && !g_stop.load()) {
      int status = 0;
      const pid_t dead = waitpid(-1, &status, WNOHANG);
      if (dead > 0) {
        for (auto it = children.begin(); it != children.end(); ++it) {
          if (it->pid == dead) {
            std::fprintf(stderr, "launcher: child '%s' (pid %d) exited unexpectedly (status %d); "
                                  "shutting everything down\n", it->role.c_str(), dead, status);
            children.erase(it);
            break;
          }
        }
        drogon::app().quit();  // unwind app().run() on the main thread; cleanup happens after it returns
        return;
      }
      usleep(50000);
    }
    if (g_stop.load()) drogon::app().quit();  // SIGINT/SIGTERM: unwind run() for a graceful shutdown path too
  });

  std::fprintf(stderr, "api_server listening on %s:%u (%zu IO threads)\n", a.host.c_str(), a.port, a.io_threads);
  drogon::app().run();  // blocks until app().quit(), from either the monitor thread or drogon itself

  monitor_should_run.store(false);
  if (monitor.joinable()) monitor.join();

  std::fprintf(stderr, "launcher: shutting down\n");
  terminate_all(children);
  cleanup_sockets(dir);
  return 0;
}
