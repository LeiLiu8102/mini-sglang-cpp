// python/minisgl/scheduler/scheduler.py::Scheduler.{normal_loop,overlap_loop} + run_forever's IPC half
// (design.md §9 Phase 5/7/8). Thin wrapper around Scheduler::step()/overlap_step(): receive-and-drain
// BackendMsg, dispatch, step, send Detokenize replies as DetokenizeMsg. Phase 8 adds the TP-aware message
// fan-out (design.md §6.3): rank0 PULLs from the tokenizer and PUBs the same raw bytes to every other rank;
// rank>0 only ever SUBs. Replies are sent only by rank0 (python's `_reply_tokenizer_rank1` no-op).
//
// usage: minisgl_scheduler --model-dir DIR --attn-backend NAME --listen ADDR --detok-addr ADDR
//                            [--num-pages N] [--max-running-req N] [--page-size N] [--max-seq-len N]
//                            [--cache-type radix|naive] [--max-prefill-length N] [--cuda-graph-bs N,N,...]
//                            [--overlap] [--ready-addr ADDR]
//                            [--tp-rank N] [--tp-size N] [--broadcast-addr ADDR] [--dist-host HOST] [--dist-port N]
#include <cstdio>
#include <cstdlib>
#include <string>

#include "minisgl/common/log.h"
#include "minisgl/ipc/queue.h"
#include "minisgl/kernels/fi_ops.h"
#include "minisgl/kernels/sgl_ops.h"
#include "minisgl/scheduler/scheduler.h"
#include "minisgl/tokenizer/eos.h"

using namespace minisgl;

namespace {
std::vector<int64_t> parse_int_list(const std::string& s) {
  std::vector<int64_t> out;
  size_t start = 0;
  while (start <= s.size()) {
    size_t comma = s.find(',', start);
    if (comma == std::string::npos) comma = s.size();
    if (comma > start) out.push_back(std::stoll(s.substr(start, comma - start)));
    start = comma + 1;
  }
  return out;
}

struct Args {
  std::string model_dir, attn_backend = "fa", moe_backend = "fused", listen_addr, detok_addr, ready_addr, cache_type = "radix";
  int64_t num_pages = 4096, max_running_req = 256, page_size = 1, max_seq_len = 0, max_prefill_length = 8192;
  std::vector<int64_t> cuda_graph_bs;  // empty = disabled (design.md Phase 7)
  bool overlap = false;  // design.md Phase 7's overlap_loop; off by default, same as python's non-default env
  // --- TP (design.md Phase 8) ---
  int64_t tp_rank = 0, tp_size = 1;
  std::string broadcast_addr;      // rank0's PUB / every other rank's SUB address; required when tp_size > 1
  std::string dist_host = "127.0.0.1";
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
    else if (flag == "--listen") a.listen_addr = next();
    else if (flag == "--detok-addr") a.detok_addr = next();
    else if (flag == "--ready-addr") a.ready_addr = next();
    else if (flag == "--num-pages") a.num_pages = std::stoll(next());
    else if (flag == "--max-running-req") a.max_running_req = std::stoll(next());
    else if (flag == "--page-size") a.page_size = std::stoll(next());
    else if (flag == "--max-seq-len") a.max_seq_len = std::stoll(next());
    else if (flag == "--cache-type") a.cache_type = next();
    else if (flag == "--max-prefill-length") a.max_prefill_length = std::stoll(next());
    else if (flag == "--cuda-graph-bs") a.cuda_graph_bs = parse_int_list(next());
    else if (flag == "--overlap") a.overlap = true;
    else if (flag == "--tp-rank") a.tp_rank = std::stoll(next());
    else if (flag == "--tp-size") a.tp_size = std::stoll(next());
    else if (flag == "--broadcast-addr") a.broadcast_addr = next();
    else if (flag == "--dist-host") a.dist_host = next();
    else if (flag == "--dist-port") a.dist_port = static_cast<uint16_t>(std::stoi(next()));
    else { std::fprintf(stderr, "unknown flag %s\n", flag.c_str()); std::exit(2); }
  }
  if (a.model_dir.empty() || a.listen_addr.empty() || a.detok_addr.empty()) {
    std::fprintf(stderr, "usage: minisgl_scheduler --model-dir DIR --listen ADDR --detok-addr ADDR "
                          "[--attn-backend NAME] [--num-pages N] [--max-running-req N] [--page-size N] "
                          "[--max-seq-len N] [--cache-type radix|naive] [--max-prefill-length N] "
                          "[--cuda-graph-bs N,N,...] [--overlap] [--ready-addr ADDR] [--tp-rank N] "
                          "[--tp-size N] [--broadcast-addr ADDR] [--dist-host HOST] [--dist-port N]\n");
    std::exit(2);
  }
  if (a.cache_type != "radix" && a.cache_type != "naive") {
    std::fprintf(stderr, "--cache-type must be 'radix' or 'naive', got '%s'\n", a.cache_type.c_str());
    std::exit(2);
  }
  if (a.tp_size > 1 && a.broadcast_addr.empty()) {
    std::fprintf(stderr, "--broadcast-addr is required when --tp-size > 1\n");
    std::exit(2);
  }
  return a;
}

// python Scheduler._process_one_msg: UserMsg/AbortBackendMsg touch scheduling state; ExitMsg/BatchBackendMsg
// are purely this loop's concern (break / recurse), not Scheduler's.
bool process_one_msg(Scheduler& sched, const BackendMsg& msg) {
  if (const auto* batch = std::get_if<BatchBackendMsg>(&msg)) {
    for (const auto& m : batch->data) {
      if (!process_one_msg(sched, m)) return false;
    }
    return true;
  }
  if (std::get_if<ExitMsg>(&msg)) return false;
  if (const auto* u = std::get_if<UserMsg>(&msg)) {
    sched.on_user_msg(u->uid, std::vector<TokenId>(u->input_ids.begin(), u->input_ids.end()), u->sampling_params);
    return true;
  }
  const auto& a = std::get<AbortBackendMsg>(msg);
  sched.on_abort(a.uid);
  return true;
}

// design.md §6.3's TP message-receive protocol. `blocking` mirrors python's `receive_msg(blocking=...)`:
// when true, the function blocks until at least one message is available (rank0 on its PULL socket, other
// ranks on SUB); the drain-then-broadcast-count part below ALWAYS runs afterward (not just when blocking),
// so a message that arrived on rank0 between iterations still reaches every rank in the same scheduling step.
std::vector<BackendMsg> receive_msgs(bool blocking, Scheduler& sched, ipc::PullQueue<BackendMsg>* pull,
                                     ipc::PubQueue<BackendMsg>* pub, ipc::SubQueue<BackendMsg>* sub) {
  std::vector<BackendMsg> pending;
  if (sched.tp().size == 1) {
    if (blocking) pending.push_back(pull->get());
    while (!pull->empty()) pending.push_back(pull->get());
    return pending;
  }
  if (sched.tp().is_primary()) {
    if (blocking) {
      std::string raw = pull->get_raw();
      pub->put_raw(raw);
      pending.push_back(pull->decode(raw));
    }
    std::vector<std::string> raws;
    while (!pull->empty()) raws.push_back(pull->get_raw());
    sched.cpu_comm().broadcast_i64(0, static_cast<int64_t>(raws.size()));
    for (const auto& raw : raws) {
      pub->put_raw(raw);
      pending.push_back(pull->decode(raw));
    }
  } else {
    if (blocking) pending.push_back(sub->get());
    const int64_t n = sched.cpu_comm().broadcast_i64(0, -1);
    for (int64_t i = 0; i < n; ++i) pending.push_back(sub->get());
  }
  return pending;
}
}  // namespace

int main(int argc, char** argv) {
  log::set_tag("scheduler");
  Args a = parse_args(argc, argv);
  log::set_rank(static_cast<int>(a.tp_rank));

  const char* site = std::getenv("MINISGL_SITE_PACKAGES");
  if (!site) {
    std::fprintf(stderr, "MINISGL_SITE_PACKAGES must point at the python site-packages holding sgl_kernel and flashinfer\n");
    return 2;
  }
  kernels::init({std::string(site) + "/sgl_kernel", std::string(site) + "/flashinfer_jit_cache/providers/sm80/jit_cache"});
  // head_dim=64 covers every golden config's "fi" needs; see fi_ops.h. Harmless to initialize even when
  // --attn-backend is "fa": fi::init() is idempotent and unused kernels are simply never called.
  kernels::fi::init({std::string(site) + "/flashinfer_jit_cache/providers/sm80/jit_cache", /*head_dim=*/64});

  EngineConfig ecfg;
  ecfg.model_dir = a.model_dir;
  ecfg.attn_backend_name = a.attn_backend;
  ecfg.moe_backend_name = a.moe_backend;
  ecfg.max_running_req = a.max_running_req;
  ecfg.page_size = a.page_size;
  ecfg.num_pages = a.num_pages;
  ecfg.cuda_graph_bs = a.cuda_graph_bs;
  ecfg.tp = TpInfo(a.tp_rank, a.tp_size);
  ecfg.dist_host = a.dist_host;
  ecfg.dist_port = a.dist_port;

  // Scheduler's constructor (via Engine's) blocks on the TCPStore rendezvous until every TP rank has started
  // -- design.md §6.3's "慢加入者" note: nothing below (ready-addr ack, the PUB socket) must be touched before
  // ALL ranks are past this point, or an early PUB send could be dropped by a SUB that hasn't connected yet.
  Scheduler sched(ecfg, [&] {
    SchedConfig scfg;
    scfg.num_pages = a.num_pages;
    scfg.page_size = static_cast<int>(a.page_size);
    scfg.max_running_req = a.max_running_req;
    scfg.max_seq_len = a.max_seq_len;  // 0 lets Engine's own clamp decide; SchedConfig just needs <= that
    scfg.cache_type = a.cache_type;
    scfg.prefill_budget = a.max_prefill_length;
    // python Scheduler.__init__ loads its own tokenizer purely to read eos_token_id (never to
    // tokenize/detokenize text -- that's the separate tokenizer process's job). Without this, greedy
    // generation never stops early on EOS and always runs to max_tokens.
    scfg.eos_token_id = static_cast<int>(resolve_eos_token_id(a.model_dir));
    return scfg;
  }(),
                   a.overlap);

  // Only rank0 talks to the tokenizer/detokenizer processes (python's `tp_info.is_primary()` gating in
  // scheduler/io.py) -- other ranks only need the broadcast PUB/SUB pair.
  std::unique_ptr<ipc::PullQueue<BackendMsg>> pull;
  std::unique_ptr<ipc::PushQueue<TokenizerMsg>> send_detok;
  std::unique_ptr<ipc::PubQueue<BackendMsg>> pub;
  std::unique_ptr<ipc::SubQueue<BackendMsg>> sub;
  if (sched.tp().is_primary()) {
    pull = std::make_unique<ipc::PullQueue<BackendMsg>>(a.listen_addr, ipc::Bind::Create);
    send_detok = std::make_unique<ipc::PushQueue<TokenizerMsg>>(a.detok_addr, ipc::Bind::Connect);
    if (sched.tp().size > 1) pub = std::make_unique<ipc::PubQueue<BackendMsg>>(a.broadcast_addr, ipc::Bind::Create);
  } else {
    sub = std::make_unique<ipc::SubQueue<BackendMsg>>(a.broadcast_addr, ipc::Bind::Connect);
  }

  // design.md §6.2: only rank0 acks readiness (python's launch.py: "only the primary rank sends ack" --
  // every OTHER rank was already spawned and is already past the TCPStore rendezvous above, but the launcher
  // only expects one ack per scheduler GROUP, not one per rank).
  if (!a.ready_addr.empty() && sched.tp().is_primary()) {
    ipc::Socket ready(zmq::socket_type::push, a.ready_addr, ipc::Bind::Connect);
    ready.send_raw("scheduler ready");
  }
  MINISGL_INFO_RANK0("scheduler ready, listening on ", a.listen_addr);

  bool running = true;
  while (running) {
    const bool blocking = a.overlap ? !sched.overlap_runnable() : !sched.runnable();
    std::vector<BackendMsg> pending = receive_msgs(blocking, sched, pull.get(), pub.get(), sub.get());
    for (const auto& m : pending) {
      if (!process_one_msg(sched, m)) { running = false; break; }
    }
    if (!running) break;

    std::vector<Detokenize> replies = a.overlap ? sched.overlap_step() : sched.step();
    if (replies.empty() || !sched.tp().is_primary()) continue;  // python's _reply_tokenizer_rank1: no-op

    std::vector<TokenizerMsg> items;
    for (const auto& r : replies) items.push_back(DetokenizeMsg{r.uid, r.next_token, r.finished});
    if (items.size() == 1) send_detok->put(items[0]);
    else send_detok->put(BatchTokenizerMsg{std::move(items)});
  }
  MINISGL_INFO_RANK0("scheduler exiting gracefully");
  return 0;
}
