// design.md §9 Phase 7's first acceptance criterion: "graph on/off ... 四种组合，greedy 输出完全一致". Drives
// the FULL Scheduler (same path as test_scheduler.cpp) twice over the same golden prompts -- once with
// EngineConfig::cuda_graph_bs empty (graph disabled), once with it covering every batch size this test's
// single-request-at-a-time driving produces (every decode step has exactly one request in flight, so a
// single-element bs_list of {1} is enough to exercise capture+replay) -- and asserts the two runs produce
// BYTE-IDENTICAL greedy token sequences. Unlike test_qwen2_oracle.cpp/test_scheduler.cpp, this is a
// same-C++-binary A/B comparison, not a cross-language one, so there is no bf16-noise tolerance needed: the
// eager and graph-replayed forward passes read the exact same weights/kernels and must agree exactly (a captured
// graph is just a recording of the same operations, not a different numerical path).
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

EngineConfig make_engine_cfg(const std::string& model_dir, std::vector<int64_t> cuda_graph_bs) {
  EngineConfig ecfg;
  ecfg.model_dir = model_dir;
  ecfg.attn_backend_name = "fa";
  ecfg.max_running_req = 4;
  ecfg.page_size = 1;
  ecfg.num_pages = 4096;
  ecfg.dtype = at::kBFloat16;
  ecfg.device = at::Device(at::kCUDA, 0);
  ecfg.cuda_graph_bs = std::move(cuda_graph_bs);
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

// Runs every golden case ONE REQUEST AT A TIME (decode batch size is always exactly 1), returning each case's
// full greedy token sequence. Driving one request at a time (rather than batching several concurrently) keeps
// this test's graph bs_list trivial ({1}) while still exercising the real capture->pad_batch->replay path for
// every decode step of every case.
std::vector<std::vector<int64_t>> run_all_cases(const EngineConfig& ecfg, const SchedConfig& scfg, const json& golden) {
  Scheduler sched(ecfg, scfg);
  const int64_t gen_len = golden["gen_len"].get<int64_t>();
  std::vector<std::vector<int64_t>> all_tokens;
  int64_t uid = 0;
  for (const auto& c : golden["cases"]) {
    auto prompt = c["prompt"].get<std::vector<int64_t>>();
    EXPECT_TRUE(sched.on_user_msg(uid, std::vector<TokenId>(prompt.begin(), prompt.end()),
                                  SamplingParams{0.0, -1, 1.0, /*ignore_eos=*/true, gen_len}));
    std::vector<int64_t> tokens;
    for (int64_t step = 0; step < gen_len; ++step) {
      EXPECT_TRUE(sched.runnable());
      auto replies = sched.step();
      EXPECT_EQ(replies.size(), 1u);
      EXPECT_EQ(replies[0].uid, uid);
      tokens.push_back(replies[0].next_token);
    }
    all_tokens.push_back(std::move(tokens));
    ++uid;
  }
  return all_tokens;
}

// Submits every golden case CONCURRENTLY (all on_user_msg calls before any step()), so decode batches contain
// every still-running request at once -- with 3 golden cases this produces a real decode batch size of up to
// 3, which bs_list={1,2,4} pads up to 4, exercising actual multi-row padding (unlike run_all_cases' bs=1-only
// path). Returns each uid's token sequence, keyed by uid so caller can compare case-by-case regardless of
// completion order (shorter cases finish and leave the batch before longer ones do).
std::map<int64_t, std::vector<int64_t>> run_all_cases_concurrently(const EngineConfig& ecfg, const SchedConfig& scfg,
                                                                   const json& golden) {
  Scheduler sched(ecfg, scfg);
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
  while (sched.runnable()) {
    for (const auto& reply : sched.step()) {
      tokens_by_uid[reply.uid].push_back(reply.next_token);
      EXPECT_GT(remaining_by_uid.at(reply.uid)--, 0);
    }
  }
  return tokens_by_uid;
}

}  // namespace

TEST(CudaGraph, OnOffProduceIdenticalGreedyOutput) {
  const char* model_env = std::getenv("MINISGL_MODEL_SNAPSHOT");
  const char* golden_env = std::getenv("MINISGL_GOLDEN_FILE");
  if (!model_env || !*model_env || !golden_env || !*golden_env) {
    GTEST_SKIP() << "set MINISGL_MODEL_SNAPSHOT and MINISGL_GOLDEN_FILE to run the CUDA graph on/off comparison";
  }

  std::ifstream f(golden_env);
  ASSERT_TRUE(f.good()) << golden_env;
  json golden = json::parse(f);

  auto without_graph = run_all_cases(make_engine_cfg(model_env, {}), make_sched_cfg(4), golden);
  auto with_graph = run_all_cases(make_engine_cfg(model_env, {1, 2, 4}), make_sched_cfg(4), golden);

  ASSERT_EQ(without_graph.size(), with_graph.size());
  for (size_t i = 0; i < without_graph.size(); ++i) {
    SCOPED_TRACE("case " + std::to_string(i));
    EXPECT_EQ(without_graph[i], with_graph[i]) << "graph on/off produced different greedy tokens";
  }
  MINISGL_INFO_RANK0("CUDA graph on/off comparison: ", without_graph.size(), " cases, all byte-identical");
}

TEST(CudaGraph, OnOffProduceIdenticalOutputWithRealMultiRowPadding) {
  const char* model_env = std::getenv("MINISGL_MODEL_SNAPSHOT");
  const char* golden_env = std::getenv("MINISGL_GOLDEN_FILE");
  if (!model_env || !*model_env || !golden_env || !*golden_env) {
    GTEST_SKIP() << "set MINISGL_MODEL_SNAPSHOT and MINISGL_GOLDEN_FILE to run the CUDA graph on/off comparison";
  }

  std::ifstream f(golden_env);
  ASSERT_TRUE(f.good()) << golden_env;
  json golden = json::parse(f);

  auto without_graph = run_all_cases_concurrently(make_engine_cfg(model_env, {}), make_sched_cfg(4), golden);
  auto with_graph = run_all_cases_concurrently(make_engine_cfg(model_env, {1, 2, 4}), make_sched_cfg(4), golden);

  ASSERT_EQ(without_graph.size(), with_graph.size());
  for (const auto& [uid, tokens] : without_graph) {
    SCOPED_TRACE("uid " + std::to_string(uid));
    ASSERT_TRUE(with_graph.count(uid));
    EXPECT_EQ(tokens, with_graph.at(uid)) << "graph on/off produced different greedy tokens under concurrent load";
  }
  MINISGL_INFO_RANK0("CUDA graph on/off (concurrent, real padding) comparison: ", without_graph.size(),
                     " cases, all byte-identical");
}
