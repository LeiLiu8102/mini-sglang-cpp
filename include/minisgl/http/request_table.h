#pragma once
// design.md §4.6: per-in-flight-request reply channel, thread-safe because Drogon is multi-IO-thread (unlike
// Python's single-asyncio-thread FrontendManager, whose ack_map/event_map need no locking at all).
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#include "minisgl/message/types.h"

namespace minisgl::http {

// One per in-flight request (uid). The ZMQ thread pushes replies and calls `wake`; the HTTP-side owner reads
// them. `wake` must re-enter the connection's OWN IO thread (trantor::EventLoop::queueInLoop) -- the ZMQ thread
// must never touch Drogon response objects directly. Never call `wake` while holding RequestTable's lock (see
// RequestTable::erase/get): the callback could re-enter the table and create a lock-order cycle.
struct ReplyChannel {
  std::mutex m;
  std::deque<UserReply> q;
  std::function<void()> wake;  // no-op std::function{} until the HTTP side installs one
  bool closed = false;
};

// uid -> shared_ptr<ReplyChannel>. shared_ptr (not a bare pointer/reference) so that erasing a uid from the
// table does not invalidate a reference the ZMQ thread is mid-use with (design.md §4.6: "摘除后 ZMQ 线程手里还有
// 的引用安全，后续 reply 被丢弃" -- erase just makes FUTURE replies for that uid silently dropped, dropped at
// the ZMQ thread's lookup, not at this channel).
class RequestTable {
 public:
  std::shared_ptr<ReplyChannel> create(int64_t uid) {
    auto ch = std::make_shared<ReplyChannel>();
    std::unique_lock lk(mu_);
    map_[uid] = ch;
    return ch;
  }
  // nullptr if uid is unknown (already erased, or a reply arrived for a request this process never issued --
  // the latter should not happen but must not be a crash).
  std::shared_ptr<ReplyChannel> get(int64_t uid) {
    std::shared_lock lk(mu_);
    auto it = map_.find(uid);
    return it == map_.end() ? nullptr : it->second;
  }
  void erase(int64_t uid) {
    std::unique_lock lk(mu_);
    map_.erase(uid);
  }

 private:
  std::shared_mutex mu_;  // read-heavy: ZMQ thread reads per reply; HTTP threads write on create/erase.
  std::unordered_map<int64_t, std::shared_ptr<ReplyChannel>> map_;
};

}  // namespace minisgl::http
