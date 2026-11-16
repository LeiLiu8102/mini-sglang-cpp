#include <gtest/gtest.h>

#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <thread>

#include "minisgl/ipc/queue.h"

using namespace minisgl;
using namespace std::chrono_literals;
using ipc::Bind;

namespace {
std::string tmp_addr(const char* tag) {
  static std::atomic<int> n{0};
  return "ipc:///tmp/minisgl_test_" + std::to_string(::getpid()) + "_" + tag + "_" + std::to_string(n++);
}
std::string path_of(const std::string& addr) { return addr.substr(6); }
}  // namespace

TEST(Ipc, PushPullRoundtrip) {
  auto a = tmp_addr("pp");
  ipc::PullQueue<BackendMsg> pull(a, Bind::Create);
  ipc::PushQueue<BackendMsg> push(a, Bind::Connect);
  EXPECT_TRUE(pull.empty());
  push.put(UserMsg{1, {1, 2, 3}, {}});
  push.put(ExitMsg{});
  auto m1 = pull.get(2000ms);
  ASSERT_TRUE(m1.has_value());
  EXPECT_EQ(std::get<UserMsg>(*m1).input_ids.size(), 3u);
  EXPECT_TRUE(std::holds_alternative<ExitMsg>(pull.get()));
  EXPECT_TRUE(pull.empty());
}

TEST(Ipc, TimeoutReturnsNullopt) {
  auto a = tmp_addr("to");
  ipc::PullQueue<BackendMsg> pull(a, Bind::Create);
  auto t0 = std::chrono::steady_clock::now();
  EXPECT_FALSE(pull.get(50ms).has_value());
  EXPECT_GE(std::chrono::steady_clock::now() - t0, 40ms);
}

TEST(Ipc, ConnectorMayStartBeforeBinder) {  // ZMQ reconnects lazily; messages queue until the peer appears
  auto a = tmp_addr("order");
  ipc::PushQueue<BackendMsg> push(a, Bind::Connect);
  push.put(AbortBackendMsg{77});
  ipc::PullQueue<BackendMsg> pull(a, Bind::Create);
  auto m = pull.get(3000ms);
  ASSERT_TRUE(m.has_value());
  EXPECT_EQ(std::get<AbortBackendMsg>(*m).uid, 77);
}

TEST(Ipc, BinderCleansUpSocketFile) {
  auto a = tmp_addr("clean");
  {
    ipc::PullQueue<BackendMsg> pull(a, Bind::Create);
    EXPECT_TRUE(std::filesystem::exists(path_of(a)));
  }
  EXPECT_FALSE(std::filesystem::exists(path_of(a)));
}

TEST(Ipc, BindFailureThrows) {
  EXPECT_THROW((ipc::PullQueue<BackendMsg>("ipc:///nonexistent_dir_xyz/s", Bind::Create)), Error);
}

TEST(Ipc, DecodeErrorSurfacesToCaller) {
  auto a = tmp_addr("bad");
  ipc::PullQueue<BackendMsg> pull(a, Bind::Create);
  ipc::PushQueue<TokenizerMsg> wrong(a, Bind::Connect);  // different family -> unknown __type__ for BackendMsg
  wrong.put(AbortMsg{1});
  EXPECT_THROW(pull.get(), DecodeError);
}

// The rank0 -> other ranks path: rank0 receives raw bytes, forwards the *same bytes* on PUB, and decodes locally.
TEST(Ipc, RawForwardingPubSub) {
  auto in = tmp_addr("in"), bc = tmp_addr("bc");
  ipc::PullQueue<BackendMsg> from_tok(in, Bind::Create);
  ipc::PubQueue<BackendMsg> pub(bc, Bind::Create);
  ipc::SubQueue<BackendMsg> sub1(bc, Bind::Connect), sub2(bc, Bind::Connect);
  ipc::PushQueue<BackendMsg> tok(in, Bind::Connect);

  // PUB/SUB drops messages sent before the SUB handshake completes ("slow joiner"). Production code avoids
  // this by ordering (all ranks ready before the first request); tests wait via a probe-until-received loop.
  bool joined = false;
  for (int i = 0; i < 200 && !joined; ++i) {
    pub.put(ExitMsg{});
    joined = sub1.get(10ms).has_value() && sub2.get(100ms).has_value();
  }
  ASSERT_TRUE(joined) << "SUB never connected";
  while (sub1.get(20ms) || sub2.get(20ms)) {}  // drain leftover probes

  tok.put(UserMsg{5, {9, 8, 7}, {}});
  std::string raw = from_tok.get_raw();
  pub.put_raw(raw);
  auto local = from_tok.decode(raw);
  auto r1 = sub1.get(2000ms), r2 = sub2.get(2000ms);
  ASSERT_TRUE(r1 && r2);
  EXPECT_EQ(*r1, local);
  EXPECT_EQ(*r2, local);
}

// Stress: N producer threads (each owns its own PUSH socket), one consumer thread owns the PULL socket.
// Run under TSan/ASan too (see MINISGL_SANITIZE). Every message must arrive exactly once.
TEST(Ipc, MultiProducerStress) {
  constexpr int kProducers = 4, kPer = 2000;
  auto a = tmp_addr("stress");
  std::atomic<int> received{0};
  std::atomic<bool> done{false};
  std::vector<std::atomic<int>> seen(kProducers * kPer);
  for (auto& s : seen) s = 0;

  std::thread consumer([&] {
    ipc::PullQueue<BackendMsg> pull(a, Bind::Create);  // created & used on this thread only
    while (received < kProducers * kPer) {
      auto m = pull.get(5000ms);
      if (!m.has_value()) { ADD_FAILURE() << "stalled at " << received.load(); done = true; return; }
      ++seen[static_cast<size_t>(std::get<AbortBackendMsg>(*m).uid)];
      ++received;
    }
    done = true;
  });
  std::this_thread::sleep_for(50ms);
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p] {
      ipc::PushQueue<BackendMsg> push(a, Bind::Connect);
      for (int i = 0; i < kPer; ++i) push.put(AbortBackendMsg{p * kPer + i});
      // Contract: do not close with unread backlog. Wait until the consumer has received everything.
      while (received < kProducers * kPer && !done.load()) std::this_thread::sleep_for(1ms);
    });
  }
  for (auto& t : producers) t.join();
  consumer.join();
  for (size_t i = 0; i < seen.size(); ++i) ASSERT_EQ(seen[i], 1) << "uid " << i;
}

TEST(Ipc, LargeMessage) {
  auto a = tmp_addr("big");
  ipc::PullQueue<BackendMsg> pull(a, Bind::Create);
  ipc::PushQueue<BackendMsg> push(a, Bind::Connect);
  UserMsg u{1, std::vector<int32_t>(2'000'000, 7), {}};  // 8 MB payload
  push.put(u);
  auto m = pull.get(5000ms);
  ASSERT_TRUE(m.has_value());
  EXPECT_EQ(std::get<UserMsg>(*m).input_ids.size(), 2'000'000u);
}

// Contract test: draining before close delivers everything, even far beyond the HWM-sized buffers.
// (Closing with unread backlog is documented to lose data -- see queue.h -- and is deliberately NOT
// asserted here because the exact loss is timing dependent.)
TEST(Ipc, DrainBeforeCloseDeliversEverythingBeyondHwm) {
  constexpr int kN = 20000;  // >> 1000 (default HWM) on each side
  auto a = tmp_addr("drain");
  std::atomic<int> got{0};
  std::thread consumer([&] {
    ipc::PullQueue<BackendMsg> pull(a, Bind::Create);
    while (got < kN) {
      auto m = pull.get(5000ms);
      if (!m) { ADD_FAILURE() << "stalled at " << got.load(); return; }
      EXPECT_EQ(std::get<AbortBackendMsg>(*m).uid, got.load());  // PUSH->PULL preserves order per sender
      ++got;
    }
  });
  {
    ipc::PushQueue<BackendMsg> push(a, Bind::Connect);
    for (int i = 0; i < kN; ++i) push.put(AbortBackendMsg{i});
    while (got < kN) std::this_thread::sleep_for(1ms);  // drain before the sender is destroyed
  }
  consumer.join();
  EXPECT_EQ(got, kN);
}

// Contract #1: a message queued right before the sender is destroyed must still go out (bounded linger).
// Regression for linger=0, which dropped it 100% of the time (found by the Python<->C++ interop test).
// The receiver is actively reading here, so this does not touch contract #2 (receiver backlog).
TEST(Ipc, MessageQueuedRightBeforeDestructionIsDelivered) {
  auto a = tmp_addr("last");
  ipc::PullQueue<BackendMsg> pull(a, Bind::Create);
  std::thread sender([&] {
    ipc::PushQueue<BackendMsg> push(a, Bind::Connect);
    push.put(UserMsg{1, std::vector<int32_t>(500'000, 3), {}});  // 2 MB, then ~PushQueue immediately
  });
  auto m = pull.get(5000ms);
  sender.join();
  ASSERT_TRUE(m.has_value());
  EXPECT_EQ(std::get<UserMsg>(*m).input_ids.size(), 500'000u);
}
