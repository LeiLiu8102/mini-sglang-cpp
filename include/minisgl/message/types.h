#pragma once
// Plain message structs. Field order == Python dataclass declaration order (so byte-for-byte
// encoding matches python/minisgl/message/*.py). Closed set => std::variant (design.md §7.2).
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace minisgl {

struct SamplingParams {            // python/minisgl/core.py
  double temperature = 0.0;        // double on purpose: Python float is double, keep bits identical
  int64_t top_k = -1;
  double top_p = 1.0;
  bool ignore_eos = false;
  int64_t max_tokens = 1024;
  bool operator==(const SamplingParams&) const = default;
  bool is_greedy() const { return (temperature <= 0.0 || top_k == 1) && top_p == 1.0; }
};

// ---------------- backend (tokenizer -> scheduler) ----------------
struct ExitMsg {
  bool operator==(const ExitMsg&) const = default;
};
struct UserMsg {
  int64_t uid = 0;
  std::vector<int32_t> input_ids;  // Python: CPU 1D int32 tensor
  SamplingParams sampling_params;
  bool operator==(const UserMsg&) const = default;
};
struct AbortBackendMsg {
  int64_t uid = 0;
  bool operator==(const AbortBackendMsg&) const = default;
};
struct BatchBackendMsg;
using BackendMsg = std::variant<ExitMsg, UserMsg, AbortBackendMsg, BatchBackendMsg>;
struct BatchBackendMsg {
  // std::vector permits an incomplete element type (C++17), which is what makes the recursion legal.
  std::vector<BackendMsg> data;
  bool operator==(const BatchBackendMsg&) const;
};

// ---------------- tokenizer-side (frontend/scheduler -> tokenizer) ----------------
struct DetokenizeMsg {
  int64_t uid = 0;
  int64_t next_token = 0;
  bool finished = false;
  bool operator==(const DetokenizeMsg&) const = default;
};
// Python: `text: str | List[Dict[str, str]]`
using ChatMessage = std::vector<std::pair<std::string, std::string>>;  // ordered map<string,string>
struct TokenizeMsg {
  int64_t uid = 0;
  std::variant<std::string, std::vector<ChatMessage>> text;
  SamplingParams sampling_params;
  bool operator==(const TokenizeMsg&) const = default;
};
struct AbortMsg {
  int64_t uid = 0;
  bool operator==(const AbortMsg&) const = default;
};
struct BatchTokenizerMsg;
using TokenizerMsg = std::variant<DetokenizeMsg, TokenizeMsg, AbortMsg, BatchTokenizerMsg>;
struct BatchTokenizerMsg {
  std::vector<TokenizerMsg> data;
  bool operator==(const BatchTokenizerMsg&) const;
};

// ---------------- frontend (tokenizer -> api server) ----------------
struct UserReply {
  int64_t uid = 0;
  std::string incremental_output;
  bool finished = false;
  bool operator==(const UserReply&) const = default;
};
struct BatchFrontendMsg;
using FrontendMsg = std::variant<UserReply, BatchFrontendMsg>;
struct BatchFrontendMsg {
  std::vector<FrontendMsg> data;
  bool operator==(const BatchFrontendMsg&) const;
};

inline bool BatchBackendMsg::operator==(const BatchBackendMsg& o) const { return data == o.data; }
inline bool BatchTokenizerMsg::operator==(const BatchTokenizerMsg& o) const { return data == o.data; }
inline bool BatchFrontendMsg::operator==(const BatchFrontendMsg& o) const { return data == o.data; }

}  // namespace minisgl
