#pragma once
// python/minisgl/server/api_server.py's non-streaming half (design.md §6.1/§9 Phase 5: "先非流式
// /v1/chat/completions"). Streaming (SSE) is deferred -- it needs ReplyChannel::wake to actually marshal back
// onto the owning connection's trantor::EventLoop via queueInLoop, which ZmqIoThread's design already supports
// (see request_table.h), but no handler below uses it yet since every response here is collect-then-return.
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

#include "minisgl/http/request_table.h"
#include "minisgl/http/zmq_io.h"
#include "minisgl/message/types.h"

namespace minisgl::http {

struct ServerConfig {
  std::string model_id;        // echoed back in OpenAICompletionRequest-style responses' "model" field
  std::string frontend_addr;   // this process's own PULL address (tokenizer PUSHes UserReply/BatchFrontendMsg)
  std::string tokenizer_addr;  // the tokenizer process's listen address (we PUSH TokenizeMsg/AbortMsg to it)
};

// Owns the uid counter, RequestTable, and ZmqIoThread; registers Drogon handlers for /v1/chat/completions
// (non-stream only), /v1/models, /v1 (health), /generate. Construct AFTER drogon::app() exists but BEFORE
// app().run() (handlers close over `this`).
class ApiServer {
 public:
  explicit ApiServer(ServerConfig cfg);

  void register_routes();

 private:
  int64_t new_uid() { return uid_counter_.fetch_add(1); }
  // Sends `request_msg`, then asynchronously collects every UserReply for `uid` until `finished`, and invokes
  // `on_done(concatenated_incremental_output)` -- on the SAME IO thread collect_response was called from
  // (ReplyChannel::wake uses trantor::EventLoop::queueInLoop to marshal back onto it), never from the ZMQ
  // thread directly. Non-streaming scope only: collects every chunk instead of handing them to the caller
  // one at a time: that per-chunk delivery is exactly what SSE streaming will need `on_done`-shaped
  // callbacks-within-callbacks for, which is why `wake`'s queueInLoop plumbing already exists even though
  // nothing here uses it for anything fancier than "rerun this same lambda once more."
  void collect_response(int64_t uid, TokenizerMsg request_msg, std::function<void(std::string)> on_done);

  ServerConfig cfg_;
  std::atomic<int64_t> uid_counter_{0};
  RequestTable table_;
  ZmqIoThread zmq_;
};

}  // namespace minisgl::http
