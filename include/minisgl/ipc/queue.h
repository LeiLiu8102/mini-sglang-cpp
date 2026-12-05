#pragma once
// RAII wrappers over ZMQ sockets mirroring python/minisgl/utils/mp.py:
//   PushQueue / PullQueue (PUSH/PULL)   PubQueue / SubQueue (PUB/SUB, subscribe-all)
// Rules (design.md §8): a queue object is owned by exactly ONE thread (not thread-safe by design);
// the process-wide zmq::context_t outlives every socket; close() is bounded by a finite ZMQ_LINGER.
//
// DELIVERY CONTRACT (measured on libzmq 4.3.5 / Linux / ipc://, same behaviour with pyzmq; see
// docs/spikes.md "Phase 1"). put() returning does NOT mean the peer has the message. Two distinct losses:
//  1. Data still queued in the sending process when it closes/exits: protected by the bounded linger.
//  2. Receiver-side backlog: if the sender closes while the receiver has not yet read a backlog larger
//     than the HWM-sized buffers (~1.2k small messages), the excess is silently dropped, for ANY linger
//     value including -1. Anything that must arrive before shutdown needs an application-level
//     drain/ack before the sender is destroyed. Sockets that live as long as the process (the normal
//     case here) are unaffected.
#include <zmq.hpp>

#include <chrono>
#include <optional>
#include <string>
#include <string_view>

#include "minisgl/message/codec.h"

namespace minisgl::ipc {

// Process-wide context (one I/O thread is plenty for local ipc://).
zmq::context_t& context();

enum class Bind { Create, Connect };  // Python: create=True -> bind, False -> connect

class Socket {
 public:
  Socket(zmq::socket_type type, std::string_view addr, Bind how);
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;
  Socket(Socket&&) noexcept = default;
  Socket& operator=(Socket&&) noexcept = default;
  ~Socket();

  void send_raw(std::string_view bytes);
  // Blocking receive; returns nullopt only if `timeout` is given and expires.
  std::optional<std::string> recv_raw(std::optional<std::chrono::milliseconds> timeout = std::nullopt);
  // True if a message is ready right now (poll with 0 timeout), like Python's `empty()` negated.
  bool ready();
  const std::string& addr() const { return addr_; }
  // Raw libzmq handle, for multi-socket zmq_poll (e.g. api_server's ZMQ thread polling both the frontend PULL
  // socket and an inproc:// wakeup PAIR together -- design.md §6.1). Do not call send/recv on this directly;
  // go through send_raw/recv_raw so linger/error-wrapping stays consistent.
  void* handle() { return sock_.handle(); }

 private:
  zmq::socket_t sock_;
  std::string addr_;
  bool bound_ = false;
};

template <class Msg>
class PushQueue {
 public:
  PushQueue(std::string_view addr, Bind how) : s_(zmq::socket_type::push, addr, how) {}
  void put(const Msg& m) { s_.send_raw(codec::encode(m)); }
 private:
  Socket s_;
};

template <class Msg>
class PullQueue {
 public:
  PullQueue(std::string_view addr, Bind how) : s_(zmq::socket_type::pull, addr, how) {}
  Msg get() { return decode(get_raw()); }
  std::optional<Msg> get(std::chrono::milliseconds timeout) {
    auto r = s_.recv_raw(timeout);
    return r ? std::optional<Msg>(decode(*r)) : std::nullopt;
  }
  std::string get_raw() { return *s_.recv_raw(); }          // rank0 forwards these bytes verbatim
  Msg decode(std::string_view raw) const { return codec::decode<Msg>(raw); }
  bool empty() { return !s_.ready(); }
 private:
  Socket s_;
};

template <class Msg>
class PubQueue {
 public:
  PubQueue(std::string_view addr, Bind how) : s_(zmq::socket_type::pub, addr, how) {}
  void put(const Msg& m) { s_.send_raw(codec::encode(m)); }
  void put_raw(std::string_view raw) { s_.send_raw(raw); }
 private:
  Socket s_;
};

template <class Msg>
class SubQueue {
 public:
  // SUB sockets always subscribe to everything (Socket's ctor does it for socket_type::sub).
  SubQueue(std::string_view addr, Bind how) : s_(zmq::socket_type::sub, addr, how) {}
  Msg get() { return codec::decode<Msg>(*s_.recv_raw()); }
  std::optional<Msg> get(std::chrono::milliseconds timeout) {
    auto r = s_.recv_raw(timeout);
    return r ? std::optional<Msg>(codec::decode<Msg>(*r)) : std::nullopt;
  }
  bool empty() { return !s_.ready(); }
 private:
  Socket s_;
};

}  // namespace minisgl::ipc
