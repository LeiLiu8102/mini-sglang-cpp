#include "minisgl/http/zmq_io.h"

#include <zmq.hpp>

#include <atomic>
#include <cstdio>

#include "minisgl/common/log.h"

namespace minisgl::http {

namespace {
std::atomic<uint64_t> g_wakeup_counter{0};
}  // namespace

ZmqIoThread::ZmqIoThread(std::string frontend_addr, std::string tokenizer_addr, RequestTable& table)
    : frontend_addr_(std::move(frontend_addr)),
      tokenizer_addr_(std::move(tokenizer_addr)),
      table_(table),
      wakeup_addr_("inproc://minisgl_http_wakeup_" + std::to_string(g_wakeup_counter.fetch_add(1))) {
  thread_ = std::thread(&ZmqIoThread::run, this);
}

ZmqIoThread::~ZmqIoThread() { stop(); }

void ZmqIoThread::wait_until_ready() {
  std::unique_lock lk(ready_mu_);
  ready_cv_.wait(lk, [&] { return ready_; });
}

void ZmqIoThread::stop() {
  if (stop_.exchange(true)) return;  // already stopping/stopped
  wait_until_ready();
  // Wake the poll loop so it notices stop_ promptly instead of waiting out its next poll timeout.
  ipc::Socket wake(zmq::socket_type::push, wakeup_addr_, ipc::Bind::Connect);
  wake.send_raw("stop");
  if (thread_.joinable()) thread_.join();
}

void ZmqIoThread::send(const TokenizerMsg& msg) {
  std::string bytes = codec::encode(msg);
  {
    std::lock_guard lk(send_mu_);
    send_queue_.push_back(std::move(bytes));
  }
  wait_until_ready();
  // Nudge the ZMQ thread. A short-lived PUSH connect per send is simpler than keeping one open per caller
  // thread (which socket-per-thread discipline would otherwise require); ipc/inproc connect is cheap, and
  // this is not a hot path Phase 5 needs to optimize (non-streaming requests only).
  //
  // MUST be PUSH, not PAIR (this was a real bug, found via a soak test + gdb, design.md §10.5): PAIR allows
  // exactly one connected peer. Drogon's N IO threads all call send() concurrently, each independently
  // connecting a fresh socket to this same inproc:// address -- only one of those PAIR connections can ever
  // actually pair up with run()'s bound socket; every other thread's send_raw("data") queues against a
  // connection libzmq will never complete, and once that queue hits its default send-HWM (1000), send()
  // blocks forever. Under sustained concurrent HTTP load this froze every Drogon IO thread inside zmq_send
  // simultaneously (confirmed via `thread apply all bt` across all 4 threads, each at the identical frame),
  // which looks identical to a hung server from the outside -- no new connections get accepted because the
  // very threads that would accept them are blocked here. PUSH/PULL is a correct many-senders-to-one-
  // receiver pattern (unlike PAIR) and has no such exclusivity constraint.
  try {
    ipc::Socket wake(zmq::socket_type::push, wakeup_addr_, ipc::Bind::Connect);
    wake.send_raw("data");
  } catch (...) {
    // Thread may already be stopping; the enqueued bytes are simply never sent in that case, which is fine
    // at shutdown. (wait_until_ready() above already ruled out the only OTHER cause -- the bind not having
    // happened yet.)
  }
}

void ZmqIoThread::run() {
  // This thread, and ONLY this thread, touches these three sockets from now on (design.md §6.1's rule).
  // PULL (not PAIR, see send()'s comment): accepts fan-in from every caller thread's short-lived PUSH socket.
  ipc::Socket wakeup(zmq::socket_type::pull, wakeup_addr_, ipc::Bind::Create);
  {
    std::lock_guard lk(ready_mu_);
    ready_ = true;
  }
  ready_cv_.notify_all();
  ipc::Socket push_tokenizer(zmq::socket_type::push, tokenizer_addr_, ipc::Bind::Connect);
  ipc::Socket pull_frontend(zmq::socket_type::pull, frontend_addr_, ipc::Bind::Create);

  zmq::pollitem_t items[] = {
      {wakeup.handle(), 0, ZMQ_POLLIN, 0},
      {pull_frontend.handle(), 0, ZMQ_POLLIN, 0},
  };

  while (!stop_.load()) {
    zmq::poll(items, 2, std::chrono::milliseconds(200));

    if (items[0].revents & ZMQ_POLLIN) {
      wakeup.recv_raw();  // drain the nudge; content is irrelevant
    }

    // Drain the MPSC queue and actually send, on this thread, regardless of which pollitem fired (a send()
    // call may race with the wakeup being consumed by an unrelated poll iteration).
    std::deque<std::string> to_send;
    {
      std::lock_guard lk(send_mu_);
      std::swap(to_send, send_queue_);
    }
    for (const auto& bytes : to_send) push_tokenizer.send_raw(bytes);

    if (items[1].revents & ZMQ_POLLIN) {
      FrontendMsg msg = codec::decode<FrontendMsg>(*pull_frontend.recv_raw());
      std::vector<UserReply> replies;
      if (const auto* batch = std::get_if<BatchFrontendMsg>(&msg)) {
        for (const auto& m : batch->data) {
          if (const auto* r = std::get_if<UserReply>(&m)) replies.push_back(*r);
        }
      } else {
        replies.push_back(std::get<UserReply>(msg));
      }

      for (auto& reply : replies) {
        auto channel = table_.get(reply.uid);
        if (!channel) continue;  // request already erased (aborted/timed out) -- drop silently
        std::function<void()> wake_cb;
        {
          std::lock_guard lk(channel->m);
          channel->q.push_back(std::move(reply));
          wake_cb = channel->wake;  // copy while holding the channel's own lock, call OUTSIDE it
        }
        if (wake_cb) wake_cb();  // never called while holding RequestTable's lock (design.md §4.6)
      }
    }
  }
}

}  // namespace minisgl::http
