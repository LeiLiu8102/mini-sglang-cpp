#include "minisgl/tokenizer/worker.h"

namespace minisgl {

namespace {
void collect(const TokenizerMsg& msg, std::vector<DetokenizeMsg>& detok, std::vector<TokenizeMsg>& tok,
             std::vector<AbortMsg>& abort) {
  if (const auto* batch = std::get_if<BatchTokenizerMsg>(&msg)) {
    for (const auto& m : batch->data) collect(m, detok, tok, abort);
  } else if (const auto* d = std::get_if<DetokenizeMsg>(&msg)) {
    detok.push_back(*d);
  } else if (const auto* t = std::get_if<TokenizeMsg>(&msg)) {
    tok.push_back(*t);
  } else {
    abort.push_back(std::get<AbortMsg>(msg));
  }
}
}  // namespace

TokenizerWorker::Output TokenizerWorker::process_batch(const std::vector<TokenizerMsg>& msgs) {
  std::vector<DetokenizeMsg> detok_msgs;
  std::vector<TokenizeMsg> tok_msgs;
  std::vector<AbortMsg> abort_msgs;
  for (const auto& m : msgs) collect(m, detok_msgs, tok_msgs, abort_msgs);

  Output out;

  if (!detok_msgs.empty()) {
    auto replies = detokenize_.detokenize(detok_msgs);
    out.to_frontend.reserve(replies.size());
    for (size_t i = 0; i < detok_msgs.size(); ++i) {
      out.to_frontend.push_back({detok_msgs[i].uid, std::move(replies[i]), detok_msgs[i].finished});
    }
  }

  if (!tok_msgs.empty()) {
    auto ids = tokenize_.tokenize(tok_msgs);
    out.to_backend.reserve(ids.size());
    for (size_t i = 0; i < tok_msgs.size(); ++i) {
      out.to_backend.push_back({tok_msgs[i].uid, std::move(ids[i]), tok_msgs[i].sampling_params});
    }
  }

  for (const auto& a : abort_msgs) out.to_abort.push_back({a.uid});

  return out;
}

}  // namespace minisgl
