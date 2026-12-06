#include "minisgl/dist/cpu_comm.h"

#include <torch/csrc/distributed/c10d/TCPStore.hpp>

#include <algorithm>
#include <cstring>

namespace minisgl {

CpuComm::CpuComm(c10::intrusive_ptr<c10d::TCPStore> store, int64_t rank, int64_t size)
    : store_(std::move(store)), rank_(rank), size_(size) {}

CpuComm::~CpuComm() = default;

std::string CpuComm::next_key(const char* prefix) { return std::string(prefix) + std::to_string(seq_++); }

void CpuComm::barrier() {
  if (size_ == 1) return;
  const std::string key = next_key("barrier");
  store_->add(key, 1);
  // docs/spikes.md S4: ~142us/call for 4 ranks on this pod -- a tight spin is fine, this is not a hot loop
  // relative to a decode step (ms-scale), and TCPStore has no condvar-style wait-for-value primitive for add().
  while (store_->add(key, 0) < size_) {}
}

int64_t CpuComm::broadcast_i64(int64_t root, int64_t value) {
  if (size_ == 1) return value;
  const std::string key = next_key("bcast_i64");
  if (rank_ == root) {
    std::vector<uint8_t> bytes(sizeof(int64_t));
    std::memcpy(bytes.data(), &value, sizeof(int64_t));
    store_->set(key, bytes);
  }
  auto bytes = store_->get(key);  // TCPStore::get blocks until the key exists (python's broadcast+wait equivalent)
  int64_t out = 0;
  std::memcpy(&out, bytes.data(), sizeof(int64_t));
  return out;
}

std::vector<uint8_t> CpuComm::broadcast_bytes(int64_t root, const std::vector<uint8_t>& value) {
  if (size_ == 1) return value;
  const std::string key = next_key("bcast_bytes");
  if (rank_ == root) store_->set(key, value);
  return store_->get(key);
}

int64_t CpuComm::all_reduce_min_i64(int64_t value) {
  if (size_ == 1) return value;
  const std::string key = next_key("min_i64");
  // TCPStore has no native MIN-reduce; every rank publishes its own value under a per-rank sub-key, then
  // every rank reads every other rank's value and takes the min locally -- the barrier before/after ensures
  // all `size_` keys exist before any rank starts reading, and that no rank reuses `key` before every rank
  // has read it.
  store_->set(key + ".r" + std::to_string(rank_), {reinterpret_cast<const uint8_t*>(&value), reinterpret_cast<const uint8_t*>(&value) + sizeof(int64_t)});
  barrier();
  int64_t min_val = value;
  for (int64_t r = 0; r < size_; ++r) {
    auto bytes = store_->get(key + ".r" + std::to_string(r));
    int64_t v = 0;
    std::memcpy(&v, bytes.data(), sizeof(int64_t));
    min_val = std::min(min_val, v);
  }
  barrier();
  return min_val;
}

}  // namespace minisgl
