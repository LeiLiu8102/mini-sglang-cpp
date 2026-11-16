#include "minisgl/ipc/queue.h"

#include <unistd.h>

#include "minisgl/common/check.h"
#include "minisgl/common/error.h"
#include "minisgl/common/log.h"

namespace minisgl::ipc {

zmq::context_t& context() {
  // Function-local static: destroyed after main() returns. Every Socket must already be closed by
  // then, which holds as long as queues are owned by objects with automatic/shorter lifetime.
  static zmq::context_t ctx(1);
  return ctx;
}

namespace {
constexpr std::string_view kIpcPrefix = "ipc://";
// Bounded linger: close() waits at most this long for data still queued *in this process* to be handed
// to the transport. Measured (docs/spikes.md, Phase 1): linger=0 drops a message sent right before
// close/exit 100% of the time for 200KB..32MB payloads, while >=50ms delivers 100%. -1 (infinite) is
// avoided so a vanished peer cannot hang process exit. 1000ms = 20x the smallest value that worked.
// linger does NOT protect against the receiver's own unread backlog being discarded when the sender
// closes (that is a separate, linger-independent libzmq/ipc behaviour; see the contract in queue.h).
constexpr int kCloseLingerMs = 1000;
}

Socket::Socket(zmq::socket_type type, std::string_view addr, Bind how)
    : sock_(context(), type), addr_(addr) {
  try {
    sock_.set(zmq::sockopt::linger, kCloseLingerMs);
    if (type == zmq::socket_type::sub) sock_.set(zmq::sockopt::subscribe, "");
    if (how == Bind::Create) {
      sock_.bind(addr_);
      bound_ = true;
    } else {
      sock_.connect(addr_);
    }
  } catch (const zmq::error_t& e) {
    throw Error("zmq " + std::string(how == Bind::Create ? "bind " : "connect ") + addr_ + ": " + e.what());
  }
}

Socket::~Socket() {
  // The binder owns the ipc socket file: remove it so a later bind on the same path is clean.
  // (libzmq unlinks on a clean close; this covers the case where the file was left by a crashed run.)
  try {
    sock_.close();
  } catch (...) {
  }
  if (bound_ && addr_.compare(0, kIpcPrefix.size(), kIpcPrefix) == 0) {
    ::unlink(addr_.c_str() + kIpcPrefix.size());
  }
}

void Socket::send_raw(std::string_view bytes) {
  try {
    auto r = sock_.send(zmq::buffer(bytes.data(), bytes.size()), zmq::send_flags::none);
    MINISGL_CHECK(r.has_value(), "zmq send returned EAGAIN on a blocking socket");
  } catch (const zmq::error_t& e) {
    throw Error(std::string("zmq send: ") + e.what());
  }
}

std::optional<std::string> Socket::recv_raw(std::optional<std::chrono::milliseconds> timeout) {
  try {
    if (timeout) {
      zmq::pollitem_t item{sock_.handle(), 0, ZMQ_POLLIN, 0};
      int n = zmq::poll(&item, 1, *timeout);
      if (n == 0) return std::nullopt;
    }
    zmq::message_t m;
    auto r = sock_.recv(m, zmq::recv_flags::none);
    MINISGL_CHECK(r.has_value(), "zmq recv returned EAGAIN on a blocking socket");
    return std::string(static_cast<const char*>(m.data()), m.size());
  } catch (const zmq::error_t& e) {
    throw Error(std::string("zmq recv: ") + e.what());
  }
}

bool Socket::ready() {
  zmq::pollitem_t item{sock_.handle(), 0, ZMQ_POLLIN, 0};
  return zmq::poll(&item, 1, std::chrono::milliseconds(0)) > 0;
}

}  // namespace minisgl::ipc
