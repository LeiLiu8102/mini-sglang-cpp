#include "minisgl/http/server.h"

#include <drogon/HttpAppFramework.h>
#include <drogon/drogon.h>
#include <trantor/net/EventLoop.h>
#include <trantor/net/TcpConnection.h>

#include <ctime>

#include "minisgl/common/error.h"

namespace minisgl::http {

namespace {
// jsoncpp at the HTTP boundary only; converted to internal structs immediately (design.md §6.1's convention
// -- the rest of the codebase, including everything this file calls into, uses nlohmann/plain structs).
ChatMessage json_to_chat_message(const Json::Value& m) {
  ChatMessage out;
  out.emplace_back("role", m["role"].asString());
  out.emplace_back("content", m["content"].asString());
  return out;
}

// Mirrors OpenAICompletionRequest (python/minisgl/server/api_server.py): only the fields this port actually
// reads are parsed; n/stop/presence_penalty/frequency_penalty are accepted-but-ignored, same as the original
// (design.md §6.1 explicitly keeps this "accept and ignore" behavior rather than adding new semantics).
struct ChatCompletionRequest {
  std::string model;
  std::vector<ChatMessage> messages;
  bool has_prompt = false;
  std::string prompt;
  int64_t max_tokens = 16;
  double temperature = 1.0;
  int64_t top_k = -1;
  double top_p = 1.0;
  bool stream = false;
  bool ignore_eos = false;
};

ChatCompletionRequest parse_chat_request(const Json::Value& j) {
  ChatCompletionRequest r;
  r.model = j.get("model", "").asString();
  if (j.isMember("messages") && j["messages"].isArray()) {
    for (const auto& m : j["messages"]) r.messages.push_back(json_to_chat_message(m));
  } else if (j.isMember("prompt")) {
    r.has_prompt = true;
    r.prompt = j["prompt"].asString();
  }
  if (j.isMember("max_tokens")) r.max_tokens = j["max_tokens"].asInt64();
  if (j.isMember("temperature")) r.temperature = j["temperature"].asDouble();
  if (j.isMember("top_k")) r.top_k = j["top_k"].asInt64();
  if (j.isMember("top_p")) r.top_p = j["top_p"].asDouble();
  if (j.isMember("stream")) r.stream = j["stream"].asBool();
  if (j.isMember("ignore_eos")) r.ignore_eos = j["ignore_eos"].asBool();
  return r;
}

drogon::HttpResponsePtr json_response(Json::Value body) { return drogon::HttpResponse::newHttpJsonResponse(std::move(body)); }

// Compact (no newlines inside) so it fits on one "data: ...\n\n" SSE line (python: json.dumps default, also
// compact since it has no indent= argument).
std::string compact_json(const Json::Value& j) {
  Json::StreamWriterBuilder b;
  b["indentation"] = "";
  return Json::writeString(b, j);
}

Json::Value chat_chunk(int64_t uid, const Json::Value& delta, const char* finish_reason) {
  Json::Value chunk;
  chunk["id"] = "cmpl-" + std::to_string(uid);
  chunk["object"] = "text_completion.chunk";
  Json::Value choice;
  choice["delta"] = delta;
  choice["index"] = 0;
  choice["finish_reason"] = finish_reason ? Json::Value(finish_reason) : Json::Value(Json::nullValue);
  chunk["choices"].append(choice);
  return chunk;
}

drogon::HttpResponsePtr error_response(drogon::HttpStatusCode code, const std::string& msg) {
  Json::Value j;
  j["error"] = msg;
  auto resp = drogon::HttpResponse::newHttpJsonResponse(j);
  resp->setStatusCode(code);
  return resp;
}
}  // namespace

ApiServer::ApiServer(ServerConfig cfg)
    : cfg_(std::move(cfg)), zmq_(cfg_.frontend_addr, cfg_.tokenizer_addr, table_) {}

void ApiServer::collect_response(int64_t uid, TokenizerMsg request_msg, std::function<void(std::string)> on_done) {
  auto channel = table_.create(uid);
  auto* loop = trantor::EventLoop::getEventLoopOfCurrentThread();

  auto accumulated = std::make_shared<std::string>();
  // `drain` re-runs itself (via wake -> queueInLoop) every time new replies arrive, always on `loop` (this
  // handler's own IO thread), never on the ZMQ thread -- exactly the design.md §4.6 rule.
  auto drain = std::make_shared<std::function<void()>>();
  *drain = [this, uid, channel, accumulated, drain, on_done]() {
    std::deque<UserReply> pending;
    bool finished = false;
    {
      std::lock_guard lk(channel->m);
      std::swap(pending, channel->q);
    }
    for (auto& r : pending) {
      *accumulated += r.incremental_output;
      if (r.finished) finished = true;
    }
    if (finished) {
      table_.erase(uid);
      // Copy out everything the rest of this scope needs BEFORE clearing *drain: that assignment destroys
      // the std::function's current target, which is THIS lambda's own closure (holding on_done/accumulated
      // by capture) -- we are still executing inside it, so touching those captures afterward would be a
      // use-after-free (this crashed with a real SIGSEGV before the fix).
      auto on_done_copy = on_done;
      std::string result = std::move(*accumulated);
      (*drain) = nullptr;  // break the self-reference cycle this shared_ptr<function> captured
      on_done_copy(std::move(result));
    }
  };
  {
    std::lock_guard lk(channel->m);
    channel->wake = [loop, drain]() { loop->queueInLoop([drain]() { if (*drain) (*drain)(); }); };
  }

  zmq_.send(request_msg);
  // In case replies already queued up on `channel` between create() and installing `wake` above (the ZMQ
  // thread does not hold any lock across create()+wake-install, by construction of RequestTable::create --
  // it only locks per-channel, and this channel didn't exist until create() returned): run drain() once more
  // right away rather than relying on a future wake that will never come if the response was already
  // complete (e.g. a zero-token / immediately-finished reply).
  (*drain)();
}

void ApiServer::on_connection_closed(const void* conn_key) {
  int64_t uid;
  {
    std::lock_guard lk(conn_uid_mu_);
    auto it = conn_uid_.find(conn_key);
    if (it == conn_uid_.end()) return;  // not an SSE connection we're tracking, or already finished
    uid = it->second;
    conn_uid_.erase(it);
  }
  // python's stream_with_cancellation: a client that disconnects mid-stream still has a live request in the
  // scheduler, which must be told to stop (design.md Phase 6 acceptance: "客户端中途断连 -> scheduler 收到
  // AbortBackendMsg 且资源回收"). table_.erase so any reply that was already in flight is dropped rather than
  // trying to write to a connection that no longer exists.
  table_.erase(uid);
  zmq_.send(AbortMsg{uid});
}

void ApiServer::stream_response(int64_t uid, TokenizerMsg request_msg, const drogon::HttpRequestPtr& req,
                                drogon::HttpResponseCallback cb,
                                std::function<std::vector<std::string>(const std::string&, bool)> format_chunk) {
  auto channel = table_.create(uid);
  auto* loop = trantor::EventLoop::getEventLoopOfCurrentThread();

  // Track this connection -> uid so a disconnect (detected via the connection callback registered once in
  // register_routes) can abort the backend request. Keyed by the raw TcpConnection* (not the shared_ptr) so
  // this map never keeps a dead connection alive.
  const void* conn_key = nullptr;
  if (auto conn = req->getConnectionPtr().lock()) {
    conn_key = conn.get();
    std::lock_guard lk(conn_uid_mu_);
    conn_uid_[conn_key] = uid;
  }

  auto stream_resp = drogon::HttpResponse::newAsyncStreamResponse(
      [this, uid, channel, conn_key, loop, format_chunk](drogon::ResponseStreamPtr raw_stream) {
        std::shared_ptr<drogon::ResponseStream> stream(std::move(raw_stream));
        auto drain = std::make_shared<std::function<void()>>();
        *drain = [this, uid, channel, conn_key, stream, drain, format_chunk]() {
          std::deque<UserReply> pending;
          {
            std::lock_guard lk(channel->m);
            std::swap(pending, channel->q);
          }
          bool finished = false;
          for (auto& r : pending) {
            bool send_ok = true;
            for (const auto& frame : format_chunk(r.incremental_output, r.finished))
              send_ok = send_ok && stream->send("data: " + frame + "\n\n");
            if (!send_ok) {
              finished = true;  // client gone; on_connection_closed (via the TCP callback) handles the abort
              break;
            }
            if (r.finished) finished = true;
          }
          if (finished) {
            table_.erase(uid);
            {
              std::lock_guard lk(conn_uid_mu_);
              conn_uid_.erase(conn_key);
            }
            stream->send("data: [DONE]\n\n");
            stream->close();
            (*drain) = nullptr;  // break the self-reference cycle, same reasoning as collect_response
          }
        };
        {
          std::lock_guard lk(channel->m);
          channel->wake = [loop, drain]() { loop->queueInLoop([drain]() { if (*drain) (*drain)(); }); };
        }
        (*drain)();  // handle replies that arrived between create() and wake-install, same as collect_response
      });
  stream_resp->setContentTypeCodeAndCustomString(drogon::CT_CUSTOM, "text/event-stream; charset=utf-8");
  cb(stream_resp);
  zmq_.send(request_msg);
}

void ApiServer::register_routes() {
  // python's stream_with_cancellation detects a client disconnect via FastAPI's request.is_disconnected()
  // polled inside the generator; drogon instead reports it as a connection event. Either way the effect is
  // the same: abort the in-flight backend request so its KV pages get freed (design.md Phase 6 acceptance).
  // NOTE: drogon's ListenerManager only wires this callback through to the per-listener HttpServer on Linux
  // (ListenerManager.cc's `#ifdef __linux__` branch); on other platforms (e.g. macOS) it is silently never
  // invoked. Harmless here -- this project only ships apps/ on Linux (design.md §5.4's L0/L1 split; see
  // apps/CMakeLists.txt's `if(CMAKE_SYSTEM_NAME STREQUAL "Linux")` gate on minisgl_launcher) -- but it does
  // mean this disconnect -> abort path is untestable on a Mac dev loop; verify on the pod.
  drogon::app().setConnectionCallback([this](const trantor::TcpConnectionPtr& conn) {
    if (conn->disconnected()) on_connection_closed(conn.get());
  });

  drogon::app().registerHandler(
      "/v1",
      [](const drogon::HttpRequestPtr&, std::function<void(const drogon::HttpResponsePtr&)>&& cb) {
        Json::Value j;
        j["status"] = "ok";
        cb(json_response(j));
      },
      {drogon::Get, drogon::Post});

  drogon::app().registerHandler(
      "/v1/models",
      [this](const drogon::HttpRequestPtr&, std::function<void(const drogon::HttpResponsePtr&)>&& cb) {
        Json::Value model;
        model["id"] = cfg_.model_id;
        model["object"] = "model";
        model["created"] = static_cast<Json::Int64>(std::time(nullptr));
        model["owned_by"] = "mini-sglang-cpp";
        model["root"] = cfg_.model_id;
        Json::Value j;
        j["object"] = "list";
        j["data"].append(model);
        cb(json_response(j));
      },
      {drogon::Get});

  drogon::app().registerHandler(
      "/v1/chat/completions",
      [this](const drogon::HttpRequestPtr& req, std::function<void(const drogon::HttpResponsePtr&)>&& cb) {
        auto json = req->getJsonObject();
        if (!json) { cb(error_response(drogon::k400BadRequest, "invalid JSON body")); return; }
        ChatCompletionRequest parsed = parse_chat_request(*json);
        if (parsed.messages.empty() && !parsed.has_prompt) {
          cb(error_response(drogon::k400BadRequest, "either 'messages' or 'prompt' must be provided"));
          return;
        }
        const int64_t uid = new_uid();
        SamplingParams sp;
        sp.ignore_eos = parsed.ignore_eos;
        sp.max_tokens = parsed.max_tokens;
        sp.temperature = parsed.temperature;
        sp.top_k = parsed.top_k;
        sp.top_p = parsed.top_p;
        decltype(TokenizeMsg::text) text;
        if (parsed.has_prompt) text = parsed.prompt;
        else text = parsed.messages;
        TokenizeMsg tmsg{uid, std::move(text), sp};

        if (parsed.stream) {
          // python's stream_chat_completions: first chunk carries delta.role, every chunk (incl. the first)
          // may also carry delta.content, final chunk has finish_reason="stop" and an empty delta.
          auto first_chunk = std::make_shared<bool>(true);
          stream_response(uid, std::move(tmsg), req, std::move(cb),
                          [uid, first_chunk](const std::string& content, bool finished) -> std::vector<std::string> {
                            Json::Value delta(Json::objectValue);  // must serialize as {} even when empty, not null
                            if (*first_chunk) { delta["role"] = "assistant"; *first_chunk = false; }
                            if (!content.empty()) delta["content"] = content;
                            std::vector<std::string> frames{compact_json(chat_chunk(uid, delta, nullptr))};
                            if (finished)
                              frames.push_back(compact_json(chat_chunk(uid, Json::Value(Json::objectValue), "stop")));
                            return frames;
                          });
          return;
        }

        const std::string model = parsed.model;
        collect_response(uid, std::move(tmsg), [cb = std::move(cb), uid, model](std::string content) {
          Json::Value choice;
          choice["index"] = 0;
          choice["message"]["role"] = "assistant";
          choice["message"]["content"] = content;
          choice["finish_reason"] = "stop";
          Json::Value usage;
          usage["prompt_tokens"] = 0;
          usage["completion_tokens"] = 0;
          usage["total_tokens"] = 0;
          Json::Value j;
          j["id"] = "chatcmpl-" + std::to_string(uid);
          j["object"] = "chat.completion";
          j["created"] = static_cast<Json::Int64>(std::time(nullptr));
          j["model"] = model;
          j["choices"].append(choice);
          j["usage"] = usage;
          cb(json_response(j));
        });
      },
      {drogon::Post});

  drogon::app().registerHandler(
      "/generate",
      [this](const drogon::HttpRequestPtr& req, std::function<void(const drogon::HttpResponsePtr&)>&& cb) {
        auto json = req->getJsonObject();
        if (!json || !json->isMember("prompt") || !json->isMember("max_tokens")) {
          cb(error_response(drogon::k400BadRequest, "'prompt' and 'max_tokens' are required"));
          return;
        }
        const int64_t uid = new_uid();
        SamplingParams sp;
        sp.ignore_eos = json->get("ignore_eos", false).asBool();
        sp.max_tokens = (*json)["max_tokens"].asInt64();
        TokenizeMsg tmsg{uid, decltype(TokenizeMsg::text)((*json)["prompt"].asString()), sp};

        collect_response(uid, std::move(tmsg), [cb = std::move(cb)](std::string content) {
          Json::Value j;
          j["text"] = content;
          cb(json_response(j));
        });
      },
      {drogon::Post});
}

}  // namespace minisgl::http
