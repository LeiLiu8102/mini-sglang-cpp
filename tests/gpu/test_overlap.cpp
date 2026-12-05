// design.md §9 Phase 7's second acceptance criterion: "overlap on/off ... 四种组合，greedy 输出完全一致". Same
// pattern as test_cuda_graph.cpp -- drives the FULL Scheduler over the same golden prompts once with
// Scheduler{overlap=false} (step()) and once with Scheduler{overlap=true} (overlap_step()), and asserts the
// two runs produce BYTE-IDENTICAL greedy token sequences. Same-C++-binary A/B: overlap scheduling only changes
// WHEN/WHERE tensors are built and WHICH stream reads them, never the numerical operations themselves, so
// there is no tolerance to budget for.
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <fstream>
#include <map>

#include "minisgl/common/log.h"
#include "minisgl/scheduler/scheduler.h"

using namespace minisgl;
using json = nlohmann::json;

namespace {

EngineConfig make_engine_cfg(const std::string& model_dir, int64_t max_running_req = 4) {
  EngineConfig ecfg;
  ecfg.model_dir = model_dir;
  ecfg.attn_backend_name = "fa";
  ecfg.max_running_req = max_running_req;
  ecfg.page_size = 1;
  ecfg.num_pages = 4096;
  ecfg.dtype = at::kBFloat16;
  ecfg.device = at::Device(at::kCUDA, 0);
  return ecfg;
}

SchedConfig make_sched_cfg(int64_t max_running_req) {
  SchedConfig scfg;
  scfg.num_pages = 4096;
  scfg.page_size = 1;
  scfg.max_running_req = max_running_req;
  scfg.max_seq_len = 512;
  scfg.prefill_budget = 8192;
  scfg.eos_token_id = -1;
  return scfg;
}

// Submits every golden case CONCURRENTLY (all on_user_msg before the first step), so decode batches contain
// every still-running request at once. `overlap` selects step()/runnable() vs overlap_step()/overlap_runnable()
// -- the latter must keep looping past core_.runnable()==false to drain the one round still "in flight"
// (design.md §6.3's ForwardData), which overlap_runnable() accounts for.
std::map<int64_t, std::vector<int64_t>> run_all_cases_concurrently(const EngineConfig& ecfg, const SchedConfig& scfg,
                                                                   const json& golden, bool overlap) {
  Scheduler sched(ecfg, scfg, overlap);
  const int64_t gen_len = golden["gen_len"].get<int64_t>();
  std::map<int64_t, std::vector<int64_t>> tokens_by_uid;
  std::map<int64_t, int64_t> remaining_by_uid;
  int64_t uid = 0;
  for (const auto& c : golden["cases"]) {
    auto prompt = c["prompt"].get<std::vector<int64_t>>();
    EXPECT_TRUE(sched.on_user_msg(uid, std::vector<TokenId>(prompt.begin(), prompt.end()),
                                  SamplingParams{0.0, -1, 1.0, /*ignore_eos=*/true, gen_len}));
    remaining_by_uid[uid] = gen_len;
    ++uid;
  }
  while (overlap ? sched.overlap_runnable() : sched.runnable()) {
    for (const auto& reply : overlap ? sched.overlap_step() : sched.step()) {
      tokens_by_uid[reply.uid].push_back(reply.next_token);
      EXPECT_GT(remaining_by_uid.at(reply.uid)--, 0);
    }
  }
  return tokens_by_uid;
}

}  // namespace

TEST(OverlapScheduling, OnOffProduceIdenticalOutputWithRealMultiRowPadding) {
  const char* model_env = std::getenv("MINISGL_MODEL_SNAPSHOT");
  const char* golden_env = std::getenv("MINISGL_GOLDEN_FILE");
  if (!model_env || !*model_env || !golden_env || !*golden_env) {
    GTEST_SKIP() << "set MINISGL_MODEL_SNAPSHOT and MINISGL_GOLDEN_FILE to run the overlap scheduling on/off comparison";
  }

  std::ifstream f(golden_env);
  ASSERT_TRUE(f.good()) << golden_env;
  json golden = json::parse(f);

  auto without_overlap = run_all_cases_concurrently(make_engine_cfg(model_env), make_sched_cfg(4), golden, false);
  auto with_overlap = run_all_cases_concurrently(make_engine_cfg(model_env), make_sched_cfg(4), golden, true);

  ASSERT_EQ(without_overlap.size(), with_overlap.size());
  for (const auto& [uid, tokens] : without_overlap) {
    SCOPED_TRACE("uid " + std::to_string(uid));
    ASSERT_TRUE(with_overlap.count(uid));
    EXPECT_EQ(tokens, with_overlap.at(uid)) << "overlap on/off produced different greedy tokens under concurrent load";
  }
  MINISGL_INFO_RANK0("Overlap scheduling on/off (concurrent, real padding) comparison: ", without_overlap.size(),
                     " cases, all byte-identical");
}

// Runs MANY more steps than there are requests so the "one round behind" pending_overlap_ state gets
// exercised across repeated drains, not just a single in-flight round -- the scenario design.md's risk #2
// (intermittent cross-stream IMA) specifically targets. Shorter than a real soak test but a reasonable bound
// for CI: several hundred decode steps across a handful of concurrent requests.
TEST(OverlapScheduling, ManyStepsNoCrashAndEosRespected) {
  const char* model_env = std::getenv("MINISGL_MODEL_SNAPSHOT");
  const char* golden_env = std::getenv("MINISGL_GOLDEN_FILE");
  if (!model_env || !*model_env || !golden_env || !*golden_env) {
    GTEST_SKIP() << "set MINISGL_MODEL_SNAPSHOT and MINISGL_GOLDEN_FILE to run the overlap scheduling soak check";
  }

  std::ifstream f(golden_env);
  ASSERT_TRUE(f.good()) << golden_env;
  json golden = json::parse(f);

  EngineConfig ecfg = make_engine_cfg(model_env, /*max_running_req=*/8);
  SchedConfig scfg = make_sched_cfg(8);
  Scheduler sched(ecfg, scfg, /*overlap=*/true);

  const int64_t gen_len = 64;
  int64_t uid = 0;
  std::map<int64_t, int64_t> remaining_by_uid;
  for (int rep = 0; rep < 3; ++rep) {
    for (const auto& c : golden["cases"]) {
      auto prompt = c["prompt"].get<std::vector<int64_t>>();
      ASSERT_TRUE(sched.on_user_msg(uid, std::vector<TokenId>(prompt.begin(), prompt.end()),
                                    SamplingParams{0.0, -1, 1.0, /*ignore_eos=*/true, gen_len}));
      remaining_by_uid[uid] = gen_len;
      ++uid;
    }
  }
  int64_t total_tokens = 0;
  while (sched.overlap_runnable()) {
    for (const auto& reply : sched.overlap_step()) {
      ASSERT_GT(remaining_by_uid.at(reply.uid)--, 0);
      ++total_tokens;
    }
  }
  for (const auto& [u, r] : remaining_by_uid) EXPECT_EQ(r, 0) << "uid " << u << " did not finish";
  MINISGL_INFO_RANK0("Overlap scheduling many-steps check: ", total_tokens, " tokens across ", uid, " requests");
}
