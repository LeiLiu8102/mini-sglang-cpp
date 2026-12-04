#pragma once
// python/minisgl/tokenizer/server.py::tokenize_worker's per-batch dispatch logic (design.md §6.5), split from
// its IPC loop the same way Scheduler (scheduler/scheduler.h) is split from the scheduler process: process_batch()
// takes an already-decoded, already-unwrapped list of TokenizerMsg variants and returns the two outgoing
// message batches, so it is testable without ZMQ. The same worker binary runs as EITHER a tokenizer or a
// detokenizer (or both) depending only on which socket address it is told to bind -- Python's tokenize_worker
// is one function serving all three roles; here that's TokenizerWorker always owning both managers, with the
// IPC loop simply choosing to never send TokenizeMsg (pure detokenizer) or never send DetokenizeMsg (pure
// tokenizer) to it, same effective behavior.
#include <variant>
#include <vector>

#include "minisgl/message/types.h"
#include "minisgl/tokenizer/detokenize.h"
#include "minisgl/tokenizer/tokenize.h"

namespace minisgl {

class TokenizerWorker {
 public:
  explicit TokenizerWorker(const std::string& snapshot_dir)
      : tokenize_(snapshot_dir), detokenize_(tokenize_.tokenizer(), tokenize_.eos_token_id()) {}

  struct Output {
    std::vector<UserMsg> to_backend;        // from TokenizeMsg
    std::vector<AbortBackendMsg> to_abort;  // from AbortMsg
    std::vector<UserReply> to_frontend;      // from DetokenizeMsg
  };

  // Unwraps any BatchTokenizerMsg (python's module-level _unwrap_msg) and dispatches each resulting
  // DetokenizeMsg/TokenizeMsg/AbortMsg by type, batched per type like tokenize_worker's `while` body.
  Output process_batch(const std::vector<TokenizerMsg>& msgs);

 private:
  TokenizeManager tokenize_;
  DetokenizeManager detokenize_;
};

}  // namespace minisgl
