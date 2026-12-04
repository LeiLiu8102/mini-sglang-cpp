// Drives the FULL Scheduler (SchedulerCore + Engine, design.md §9 Phase 5's scheduler process body) through
// one request at a time, one on_user_msg()+step() call per decode step, and compares against the ORIGINAL
// Python Engine's recorded output (tests/golden/qwen25_05b_bfloat16.json) -- the same golden file
// test_qwen2_oracle.cpp uses, but driven through the REAL scheduling path (CacheManager::allocate_paged,
// TableManager row allocation, PrefillManager/DecodeManager) instead of a hand-rolled single table row. This
// is the integration test test_qwen2_oracle.cpp's header comment flagged as "covered separately once
// SchedulerCore gets a GPU-backed KV pool".
//
// Comparison policy: identical to test_qwen2_oracle.cpp (design.md §10.3) -- see that file for the rationale.
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>

#include "minisgl/common/log.h"
#include "minisgl/scheduler/scheduler.h"

using namespace minisgl;
using json = nlohmann::json;

namespace {
constexpr double kNoiseMargin = 0.25;  // see test_qwen2_oracle.cpp
}  // namespace

TEST(SchedulerOracle, GreedyGenerationMatchesPythonExactly) {
  const char* model_env = std::getenv("MINISGL_MODEL_SNAPSHOT");
  const char* golden_env = std::getenv("MINISGL_GOLDEN_FILE");
  if (!model_env || !*model_env || !golden_env || !*golden_env) {
    GTEST_SKIP() << "set MINISGL_MODEL_SNAPSHOT and MINISGL_GOLDEN_FILE to run the oracle comparison";
  }

  std::ifstream f(golden_env);
  ASSERT_TRUE(f.good()) << golden_env;
  json golden = json::parse(f);
  const int64_t gen_len = golden["gen_len"].get<int64_t>();

  EngineConfig ecfg;
  ecfg.model_dir = model_env;
  ecfg.attn_backend_name = "fa";
  ecfg.max_running_req = 4;
  ecfg.page_size = 1;
  ecfg.num_pages = 4096;
  ecfg.dtype = at::kBFloat16;
  ecfg.device = at::Device(at::kCUDA, 0);

  SchedConfig scfg;
  scfg.num_pages = ecfg.num_pages;
  scfg.page_size = 1;
  scfg.max_running_req = ecfg.max_running_req;
  scfg.max_seq_len = 512;
  scfg.prefill_budget = 8192;
  scfg.eos_token_id = -1;  // golden cases use ignore_eos=false but no case's continuation is expected to hit EOS

  Scheduler sched(ecfg, scfg);

  int n_cases = 0, n_noise_flips = 0, n_real_mismatches = 0;
  int64_t uid = 0;
  for (const auto& c : golden["cases"]) {
    SCOPED_TRACE("case " + std::to_string(n_cases));
    auto prompt = c["prompt"].get<std::vector<int64_t>>();

    ASSERT_TRUE(sched.on_user_msg(uid, std::vector<TokenId>(prompt.begin(), prompt.end()),
                                   SamplingParams{0.0, -1, 1.0, /*ignore_eos=*/true, gen_len}));

    std::vector<int64_t> tokens;
    for (int64_t step = 0; step < gen_len; ++step) {
      ASSERT_TRUE(sched.runnable());
      auto replies = sched.step();
      ASSERT_EQ(replies.size(), 1u);
      ASSERT_EQ(replies[0].uid, uid);
      tokens.push_back(replies[0].next_token);
    }

    // Scheduler::step() does not expose per-step logit margins (SchedulerCore::process_results only returns
    // (uid, token, finished) -- the raw logits never leave Engine::forward_and_sample). Unlike
    // test_qwen2_oracle.cpp, this test can only apply the noise-tolerance rule using the PYTHON side's margin
    // (want_margins): a token mismatch is tolerated if Python's own top1-vs-top2 gap at that step was small,
    // which is still a meaningful (if one-sided) check -- it catches real divergences while not false-failing
    // on a genuine near-tie the Python oracle itself flagged as unstable.
    auto want_tokens = c["tokens"].get<std::vector<int64_t>>();
    auto want_margins = c["margins"].get<std::vector<double>>();
    ASSERT_EQ(tokens.size(), want_tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (tokens[i] == want_tokens[i]) continue;
      const bool near_tie = want_margins[i] < kNoiseMargin;
      EXPECT_TRUE(near_tie) << "step " << i << ": token differs (" << tokens[i] << " vs " << want_tokens[i]
                            << ") and Python's margin is not small (py=" << want_margins[i] << ")";
      near_tie ? ++n_noise_flips : ++n_real_mismatches;
      break;
    }
    ++n_cases;
    ++uid;
  }
  MINISGL_INFO_RANK0("scheduler oracle comparison: ", n_cases, " cases, ", n_noise_flips, " tolerated near-tie flips, ",
                     n_real_mismatches, " real mismatches");
}
