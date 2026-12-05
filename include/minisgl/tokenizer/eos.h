#pragma once
// Standalone from TokenizeManager on purpose: python/minisgl/scheduler/scheduler.py's Scheduler ALSO loads its
// own tokenizer (`self.tokenizer = load_tokenizer(config.model_path)`), purely to read eos_token_id for
// greedy-stop detection (SchedConfig::eos_token_id) -- it never tokenizes/detokenizes text, that is the
// separate tokenizer process's job. TokenizeManager is the wrong tool for the scheduler to reach for here: its
// constructor requires a chat_template to exist (and throws if not), which has nothing to do with resolving an
// EOS token id and would make the scheduler's startup depend on a file it has no other reason to need.
#include <string>

#include "minisgl/radix/prefix_cache.h"  // TokenId

namespace minisgl {

// Loads tokenizer.json + tokenizer_config.json from `snapshot_dir` just long enough to resolve eos_token's id;
// -1 if tokenizer_config.json has no eos_token field. Throws minisgl::Error if the files themselves are
// missing/unparseable (same failure mode as TokenizeManager's constructor for the same inputs).
TokenId resolve_eos_token_id(const std::string& snapshot_dir);

}  // namespace minisgl
