#pragma once
// design.md §6.1's "single ZMQ thread" rule: a ZMQ socket is used by exactly one thread. Drogon's N IO threads
// all want to push TokenizerMsg to the tokenizer process, so they hand serialized bytes to this class's MPSC
// queue instead of touching a socket directly; one dedicated std::thread drains the queue and owns BOTH the
// outgoing PUSH socket and the incoming frontend PULL socket, using zmq_poll + an inproc:// PUSH/PULL pair
// purely as a cross-thread wakeup (mutex+deque chosen over moodycamel::ConcurrentQueue -- design.md offers
// either; this avoids a 4th new third-party dependency for Phase 5).
//
// The wakeup pair MUST be PUSH/PULL, not PAIR (design.md §10.5, found via a soak test + gdb): PAIR allows
// exactly one connected peer, but every one of Drogon's N IO threads calls send() concurrently and each
// independently connects its own short-lived socket to the same inproc:// wakeup address -- see send()'s
// comment in the .cpp for the full failure mode (every IO thread ends up permanently blocked inside
// zmq_send, which looks from the outside like the whole server hanging under load).
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include "minisgl/http/request_table.h"
#include "minisgl/ipc/queue.h"
#include "minisgl/message/types.h"

namespace minisgl::http {

class ZmqIoThread {
 public:
  // `listen_addr`: this process's own address (PUSH connects to it... no: see .cpp) that the tokenizer sends
  // UserReply/BatchFrontendMsg to; `tokenizer_addr`: the tokenizer's listen address this PUSHes
  // TokenizeMsg/DetokenizeMsg/AbortMsg to. Matches python ServerArgs.zmq_frontend_addr/zmq_tokenizer_addr.
  ZmqIoThread(std::string frontend_addr, std::string tokenizer_addr, RequestTable& table);
  ~ZmqIoThread();
  ZmqIoThread(const ZmqIoThread&) = delete;

  // Called from any Drogon IO thread. Enqueues `msg` for the ZMQ thread to actually send; returns immediately.
  void send(const TokenizerMsg& msg);

  void stop();

 private:
  void run();
  void wait_until_ready();

  std::string frontend_addr_, tokenizer_addr_;
  RequestTable& table_;
  std::mutex send_mu_;
  std::deque<std::string> send_queue_;  // pre-encoded bytes (encoding happens on the CALLER's thread)
  std::string wakeup_addr_;             // inproc://..., unique per instance
  std::atomic<bool> stop_{false};
  std::mutex ready_mu_;
  std::condition_variable ready_cv_;
  bool ready_ = false;  // true once run() has bound the inproc wakeup socket -- guards against send()/stop()
                         // racing ahead of the thread and connecting to a not-yet-bound inproc:// address.
  std::thread thread_;
};

}  // namespace minisgl::http
