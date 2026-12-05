#pragma once
// python/minisgl/server/api_server.py's api surface, including the streaming half (design.md Phase 6: "SSE
// 流式输出"). Non-streaming requests still use collect_response (collect-then-return); `stream=true` requests
// use stream_chat_completions, which pushes one SSE chunk per UserReply via drogon::ResponseStream, reusing the
// same ReplyChannel::wake -> queueInLoop marshalling collect_response already relies on (request_table.h).
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "minisgl/http/request_table.h"
#include "minisgl/http/zmq_io.h"
#include "minisgl/message/types.h"

namespace drogon {
class HttpRequest;
class HttpResponse;
using HttpRequestPtr = std::shared_ptr<HttpRequest>;
using HttpResponsePtr = std::shared_ptr<HttpResponse>;
using HttpResponseCallback = std::function<void(const HttpResponsePtr&)>;
}  // namespace drogon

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

  // Streaming counterpart of collect_response: replies to `req` (via `cb`) immediately with an async SSE
  // stream, then sends `request_msg` and, per UserReply as it arrives, writes one "data: <frame>\n\n" per
  // string `format_chunk` returns (given the raw incremental_output and whether this is the terminal reply --
  // python's stream_chat_completions emits two separate SSE frames for the terminal reply: a content delta
  // then a finish_reason delta, so format_chunk returns a list rather than a single frame), finally writing
  // "data: [DONE]\n\n" and closing on `finished`. Uses the same wake->queueInLoop marshalling as
  // collect_response so every ResponseStream::send() call happens on the HTTP connection's own IO thread,
  // never the ZMQ thread.
  void stream_response(int64_t uid, TokenizerMsg request_msg, const drogon::HttpRequestPtr& req,
                       drogon::HttpResponseCallback cb,
                       std::function<std::vector<std::string>(const std::string&, bool)> format_chunk);
  // Registered once via drogon::app().setConnectionCallback: maps a disconnected connection back to the uid it
  // was streaming (if any) and sends AbortMsg, matching python's stream_with_cancellation (design.md Phase 6's
  // "客户端中途断连 -> scheduler 收到 AbortBackendMsg 且资源回收" acceptance criterion).
  void on_connection_closed(const void* conn_key);

  ServerConfig cfg_;
  std::atomic<int64_t> uid_counter_{0};
  RequestTable table_;
  ZmqIoThread zmq_;
  std::mutex conn_uid_mu_;
  std::unordered_map<const void*, int64_t> conn_uid_;  // live SSE connection -> uid, for disconnect -> abort
};

}  // namespace minisgl::http
