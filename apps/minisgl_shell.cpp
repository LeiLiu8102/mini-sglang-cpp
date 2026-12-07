// python/minisgl/shell.py + server/api_server.py::shell() (design.md §6.6). Backend orchestration
// (fork+execv the scheduler/tokenizer/detokenizer, wait for ready acks, SIGTERM-then-SIGKILL teardown) is
// copy-adapted from minisgl_launcher.cpp -- same reasoning, same Linux-only prctl dependency -- but this
// binary never starts Drogon/HTTP: the REPL loop talks directly to the tokenizer process over a plain
// ipc::PushQueue<TokenizerMsg>/PullQueue<FrontendMsg> pair, the same primitives minisgl_tokenizer.cpp and
// minisgl_scheduler.cpp already use for point-to-point ZMQ. http::ApiServer's RequestTable/ZmqIoThread exist
// solely to let Drogon's many IO threads share one ZMQ socket safely (design.md §6.1) -- irrelevant here:
// the shell is single-threaded and, like python's own shell (which runs everything on one asyncio task,
// never through uvicorn's request pool), only ever has one uid in flight at a time (max_running_req=1).
//
// usage: minisgl_shell --model-dir DIR [--attn-backend NAME] [--num-pages N] [--page-size N]
//                        [--cache-type radix|naive] [--max-prefill-length N] [--ready-timeout-ms N]
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "minisgl/common/log.h"
#include "minisgl/ipc/queue.h"

using namespace minisgl;

namespace {

struct Args {
  std::string model_dir, attn_backend = "fa", moe_backend = "fused", cache_type = "radix";
  int64_t num_pages = 4096, page_size = 1, max_prefill_length = 8192;
  int64_t ready_timeout_ms = 30000;
  // python's shell-mode arg override (server/args.py): max_running_req/cuda_graph_max_bs are forced to 1,
  // not configurable here either -- a shell is a single interactive conversation, never a batch of requests.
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
    else if (flag == "--num-pages") a.num_pages = std::stoll(next());
    else if (flag == "--page-size") a.page_size = std::stoll(next());
    else if (flag == "--cache-type") a.cache_type = next();
    else if (flag == "--max-prefill-length") a.max_prefill_length = std::stoll(next());
    else if (flag == "--ready-timeout-ms") a.ready_timeout_ms = std::stoll(next());
    else { std::fprintf(stderr, "unknown flag %s\n", flag.c_str()); std::exit(2); }
  }
  if (a.model_dir.empty()) {
    std::fprintf(stderr, "usage: minisgl_shell --model-dir DIR [--attn-backend NAME] [--moe-backend NAME] "
                          "[--num-pages N] [--page-size N] [--cache-type radix|naive] [--max-prefill-length N] "
                          "[--ready-timeout-ms N]\n");
    std::exit(2);
  }
  return a;
}

// --- backend orchestration, copy-adapted from minisgl_launcher.cpp (see that file for the full rationale of
// every choice below: fork+execv not bare fork, PR_SET_PDEATHSIG, a bounded ready-ack wait instead of
// python's unbounded one, explicit socket-file cleanup). Shell mode is always TP=1/num_tokenizer=0
// (share_tokenizer), so this is the single-process-group special case of the launcher's general N-rank logic.

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

struct Child {
  pid_t pid;
  std::string role;
};

pid_t spawn(const std::string& exe, const std::vector<std::string>& args) {
  const pid_t pid = fork();
  if (pid < 0) { std::perror("fork"); std::exit(1); }
  if (pid == 0) {
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(exe.c_str()));
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    execv(exe.c_str(), argv.data());
    std::perror(("execv " + exe).c_str());
    std::_Exit(127);
  }
  return pid;
}

void kill_all(const std::vector<Child>& children, int sig) {
  for (const auto& c : children) kill(c.pid, sig);
}

void cleanup_sockets(const std::string& dir) {
  for (const char* name : {"ready", "backend", "detok", "frontend"}) unlink((dir + "/" + name).c_str());
  rmdir(dir.c_str());
}

std::string sibling_exe(const std::string& name) {
  char buf[4096];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) { std::perror("readlink /proc/self/exe"); std::exit(1); }
  buf[n] = '\0';
  std::string self(buf);
  const size_t slash = self.rfind('/');
  return (slash == std::string::npos ? std::string() : self.substr(0, slash + 1)) + name;
}

void terminate_all(const std::vector<Child>& children) {
  kill_all(children, SIGTERM);
  for (int waited_ms = 0; waited_ms < 3000; waited_ms += 50) {
    bool any_alive = false;
    for (const auto& c : children)
      if (waitpid(c.pid, nullptr, WNOHANG) == 0) any_alive = true;
    if (!any_alive) return;
    usleep(50000);
  }
  kill_all(children, SIGKILL);
  for (const auto& c : children) waitpid(c.pid, nullptr, 0);
}

// python's shell() (server/api_server.py): ENV.SHELL_MAX_TOKENS/TOP_K/TOP_P/TEMPERATURE defaults. These
// values are otherwise inert here -- Engine's Sampler is greedy-only (sample.h); temperature/top_k/top_p are
// accepted (matching the wire format/python parity) but have no behavioral effect until a real sampler lands.
constexpr int64_t kShellMaxTokens = 2048;

}  // namespace

int main(int argc, char** argv) {
  log::set_tag("shell");
  Args a = parse_args(argc, argv);

  struct sigaction sa{};
  sa.sa_handler = on_signal;
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);

  char tmp_template[] = "/tmp/minisgl_shell.XXXXXX";
  const char* dir = mkdtemp(tmp_template);
  if (!dir) { std::perror("mkdtemp"); return 1; }
  const std::string ready_addr = std::string("ipc://") + dir + "/ready";
  const std::string backend_addr = std::string("ipc://") + dir + "/backend";
  const std::string detok_addr = std::string("ipc://") + dir + "/detok";  // num_tokenizer=0: tokenizer==detokenizer
  const std::string frontend_addr = std::string("ipc://") + dir + "/frontend";

  ipc::Socket ready_channel(zmq::socket_type::pull, ready_addr, ipc::Bind::Create);
  const std::string scheduler_exe = sibling_exe("minisgl_scheduler");
  const std::string tokenizer_exe = sibling_exe("minisgl_tokenizer");

  std::vector<Child> children;
  // shell mode's forced overrides (python's server/args.py: run_shell -> cuda_graph_max_bs=1,
  // max_running_req=1) -- a shell is one interactive conversation, never a batch.
  children.push_back({spawn(scheduler_exe,
                             {"--model-dir", a.model_dir, "--attn-backend", a.attn_backend, "--moe-backend",
                              a.moe_backend, "--listen", backend_addr, "--detok-addr", detok_addr, "--num-pages",
                              std::to_string(a.num_pages), "--max-running-req", "1", "--page-size",
                              std::to_string(a.page_size), "--cache-type", a.cache_type, "--max-prefill-length",
                              std::to_string(a.max_prefill_length), "--cuda-graph-bs", "1", "--ready-addr", ready_addr}),
                       "scheduler"});
  children.push_back({spawn(tokenizer_exe,
                             {"--snapshot", a.model_dir, "--listen", detok_addr, "--create", "1", "--backend-addr",
                              backend_addr, "--frontend-addr", frontend_addr, "--ready-addr", ready_addr, "--role",
                              "detokenizer"}),
                       "detokenizer"});

  size_t acked = 0;
  const size_t expected_acks = children.size();
  int64_t waited_ms = 0;
  while (acked < expected_acks) {
    auto msg = ready_channel.recv_raw(std::chrono::milliseconds(100));
    if (msg) { ++acked; continue; }
    waited_ms += 100;
    if (waited_ms >= a.ready_timeout_ms) {
      std::fprintf(stderr, "shell: timed out after %lldms waiting for ready acks (%zu/%zu)\n",
                   static_cast<long long>(a.ready_timeout_ms), acked, expected_acks);
      terminate_all(children);
      cleanup_sockets(dir);
      return 1;
    }
  }

  ipc::PushQueue<TokenizerMsg> send_tokenizer(detok_addr, ipc::Bind::Connect);
  ipc::PullQueue<FrontendMsg> recv_frontend(frontend_addr, ipc::Bind::Create);

  // python's shell(): chat history as (user, assistant) pairs, flattened into alternating Message{role,
  // content} on every turn plus the new user turn -- the tokenizer process applies the chat template
  // (TokenizeManager, minja) on its own side; the shell only ever sends raw ChatMessage pairs.
  std::vector<std::pair<std::string, std::string>> history;
  int64_t uid_counter = 0;

  std::fprintf(stderr, "shell ready. commands: /reset /exit\n");
  std::string line;
  while (!g_stop.load()) {
    std::cout << "$ " << std::flush;
    if (!std::getline(std::cin, line)) break;  // Ctrl-D / EOF
    // trim surrounding whitespace, matching python's `.strip()`
    size_t begin = line.find_first_not_of(" \t\r\n");
    size_t end = line.find_last_not_of(" \t\r\n");
    std::string cmd = (begin == std::string::npos) ? "" : line.substr(begin, end - begin + 1);
    if (cmd.empty()) continue;
    if (!cmd.empty() && cmd[0] == '/') {
      if (cmd == "/exit") break;
      if (cmd == "/reset") { history.clear(); continue; }
      std::fprintf(stderr, "unknown command: %s\n", cmd.c_str());
      continue;
    }

    std::vector<ChatMessage> messages;
    for (auto& [user_msg, assistant_msg] : history) {
      messages.push_back({{"role", "user"}, {"content", user_msg}});
      messages.push_back({{"role", "assistant"}, {"content", assistant_msg}});
    }
    messages.push_back({{"role", "user"}, {"content", cmd}});

    SamplingParams sp;
    sp.max_tokens = kShellMaxTokens;
    const int64_t uid = uid_counter++;
    send_tokenizer.put(TokenizeMsg{uid, std::vector<ChatMessage>{messages}, sp});

    std::string accumulated;
    bool finished = false;
    while (!finished) {
      FrontendMsg msg = recv_frontend.get();  // blocking: shell has nothing else to do meanwhile
      std::vector<UserReply> replies;
      if (auto* b = std::get_if<BatchFrontendMsg>(&msg)) {
        for (auto& m : b->data)
          if (auto* r = std::get_if<UserReply>(&m)) replies.push_back(*r);
      } else {
        replies.push_back(std::get<UserReply>(msg));
      }
      for (auto& r : replies) {
        if (r.uid != uid) continue;  // max_running_req=1, so this should never fire; defensive only
        accumulated += r.incremental_output;
        std::cout << r.incremental_output << std::flush;  // typewriter effect, matches python's print(..., flush=True)
        if (r.finished) finished = true;
      }
    }
    std::cout << std::endl;
    history.emplace_back(cmd, std::move(accumulated));
  }

  std::fprintf(stderr, "Exiting shell...\n");
  terminate_all(children);
  cleanup_sockets(dir);
  return 0;
}
