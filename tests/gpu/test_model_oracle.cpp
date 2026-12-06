// design.md §9 Phase 9 acceptance criterion: Qwen3/Llama-3/Mistral dense models must each reproduce the real
// Python Engine's greedy generation, exactly like Qwen2 already does (test_qwen2_oracle.cpp, Phase 3). This is
// the SAME harness/comparison policy as that file (see its header comment for the full rationale) applied to
// create_model()'s other registered architectures -- TinyEngine here is architecture-agnostic by construction
// (it only calls create_model/load_weights_into, never names a model class), so no per-architecture code exists
// anywhere in this file; only the model/golden-file PAIR passed in by env vars differs. Only the "fa" backend is
// exercised (Phase 4 already covers "does every attn backend reproduce this engine" for Qwen2; repeating that
// 4x here per architecture would not test anything new about Phase 9's own scope: can each decoder-layer
// composition and its RotaryEmbedding config -- including Llama-3's llama3-scaled rope -- forward correctly).
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>

#include "minisgl/attention/base.h"
#include "minisgl/common/log.h"
#include "minisgl/kvcache/pool.h"
#include "minisgl/models/base.h"
#include "minisgl/moe/base.h"
#include "minisgl/weights/loader.h"

using namespace minisgl;
using json = nlohmann::json;

namespace {

// Same tolerances as test_qwen2_oracle.cpp -- see that file for the measurements behind these numbers. Model
// architecture does not change bf16's ULP-level noise characteristics, so there is no reason to re-derive them.
constexpr double kNoiseMargin = 0.25;
constexpr double kLogitValueTolerance = 0.2;

at::Tensor to_device_i32(const std::vector<int64_t>& v, at::Device device) {
  auto host = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
  auto* p = host.data_ptr<int32_t>();
  for (size_t i = 0; i < v.size(); ++i) p[i] = static_cast<int32_t>(v[i]);
  return host.to(device, /*non_blocking=*/true);
}

// Architecture-agnostic single-request engine, structurally identical to test_qwen2_oracle.cpp's TinyEngine
// (see that file for the detailed per-line rationale) minus the attn_backend_name parameter: always "fa".
struct TinyEngine {
  ModelConfig cfg;
  at::Device device{at::kCUDA, 0};
  at::TensorOptions opts;
  std::unique_ptr<KVCachePool> kv;
  std::unique_ptr<AttnBackend> attn;
  std::unique_ptr<MoeBackend> moe;  // null unless cfg.is_moe() (design.md §5.5)
  at::Tensor page_table_tokens;
  std::unique_ptr<LLMModel> model;

  explicit TinyEngine(const std::string& snapshot_dir) {
    cfg = ModelConfig::from_file(snapshot_dir + "/config.json");
    opts = at::TensorOptions().dtype(at::kBFloat16).device(device);
    constexpr int64_t kMaxSeqLen = 512, kNumPages = 4096;
    page_table_tokens = at::zeros({1, kMaxSeqLen}, at::TensorOptions().dtype(at::kInt).device(device));
    kv = std::make_unique<KVCachePool>(cfg.num_kv_heads, cfg.num_layers, cfg.head_dim, kNumPages, /*page_size=*/1,
                                       at::kBFloat16, device);
    attn = create_attention_backend("fa", *kv, /*page_size=*/1, std::pow(static_cast<double>(cfg.head_dim), -0.5),
                                     &page_table_tokens);
    if (cfg.is_moe()) moe = create_moe_backend("fused");
    model = create_model(cfg, opts);
    load_weights_into(*model, cfg, snapshot_dir, opts);
  }

  struct Result {
    std::pair<float, int64_t> first_top1;
    std::vector<int64_t> tokens;
    std::vector<double> margins;
  };

  Result run_one(const std::vector<int64_t>& prompt, int64_t n_gen) {
    const int64_t L = static_cast<int64_t>(prompt.size()), total = L + n_gen;
    std::vector<int64_t> slot_ids(static_cast<size_t>(total));
    for (int64_t i = 0; i < total; ++i) slot_ids[static_cast<size_t>(i)] = i + 1;
    page_table_tokens.index_put_({0, at::indexing::Slice(0, total)}, to_device_i32(slot_ids, device));

    auto req = std::make_shared<Req>(/*uid=*/0, /*table_idx=*/0, SamplingParams{0.0, -1, 1.0, false, n_gen},
                                     std::vector<TokenId>(prompt.begin(), prompt.end()), /*cached_len=*/0, n_gen,
                                     /*handle=*/nullptr);

    Result result;
    for (int64_t step = 0; step < n_gen; ++step) {
      Batch host_batch{{req}, step == 0 ? Batch::Phase::Prefill : Batch::Phase::Decode};
      ForwardBatch fb;
      fb.reqs = fb.padded_reqs = host_batch.reqs;
      fb.phase = host_batch.phase;

      std::vector<int64_t> pos_vec, ext_ids;
      for (int64_t p = req->cached_len; p < req->device_len; ++p) {
        pos_vec.push_back(p);
        ext_ids.push_back(req->input_ids[static_cast<size_t>(p)]);
      }
      fb.positions = to_device_i32(pos_vec, device);
      fb.input_ids = to_device_i32(ext_ids, device);
      fb.out_loc = page_table_tokens.index({0, at::indexing::Slice(req->cached_len, req->device_len)}).to(at::kLong);

      attn->prepare_metadata(fb);

      Context ctx;
      ctx.page_size = 1;
      ctx.attn_backend = attn.get();
      ctx.kv_cache = kv.get();
      ctx.moe_backend = moe.get();
      ctx.batch = &fb;
      at::Tensor logits = model->forward(ctx)[0].to(at::kFloat);

      auto top2 = logits.topk(2);
      auto vals = std::get<0>(top2).cpu();
      auto idxs = std::get<1>(top2).cpu();
      if (step == 0) result.first_top1 = {vals[0].item<float>(), idxs[0].item<int64_t>()};
      result.margins.push_back(vals[0].item<double>() - vals[1].item<double>());

      req->complete_one();
      const int64_t next = logits.argmax(-1).item<int64_t>();
      result.tokens.push_back(next);
      req->append_host(static_cast<TokenId>(next));
    }
    return result;
  }
};

}  // namespace

struct ModelOracleCase {
  const char* name;
  const char* model_env;
  const char* golden_env;
};

class ModelOracle : public ::testing::TestWithParam<ModelOracleCase> {};

TEST_P(ModelOracle, GreedyGenerationMatchesPythonExactly) {
  const char* model_env = std::getenv(GetParam().model_env);
  const char* golden_env = std::getenv(GetParam().golden_env);
  if (!model_env || !*model_env || !golden_env || !*golden_env) {
    GTEST_SKIP() << "set " << GetParam().model_env << " and " << GetParam().golden_env << " to run this comparison";
  }

  std::ifstream f(golden_env);
  ASSERT_TRUE(f.good()) << golden_env;
  json golden = json::parse(f);

  TinyEngine eng(model_env);
  int n_cases = 0, n_noise_flips = 0, n_real_mismatches = 0;
  for (const auto& c : golden["cases"]) {
    SCOPED_TRACE("case " + std::to_string(n_cases));
    auto prompt = c["prompt"].get<std::vector<int64_t>>();
    auto result = eng.run_one(prompt, golden["gen_len"].get<int64_t>());

    auto want_tokens = c["tokens"].get<std::vector<int64_t>>();
    auto want_margins = c["margins"].get<std::vector<double>>();
    ASSERT_EQ(result.tokens.size(), want_tokens.size());
    ASSERT_EQ(result.margins.size(), want_margins.size());

    // The prefill step's top-1 (index, value) is itself step 0's argmax/margin -- apply the SAME near-tie
    // tolerance as the token-sequence loop below (rule 2/3, test_qwen2_oracle.cpp's header comment), rather
    // than a bare EXPECT_EQ: a margin-0.0 prefill step is a genuine coin-flip tie between implementations,
    // not a bug (observed directly here, not merely hypothetical -- see docs/spikes.md Phase 9).
    auto want_top1 = c["first_logit_top1"].get<std::pair<float, int64_t>>();
    const bool top1_near_tie = result.margins[0] < kNoiseMargin || want_margins[0] < kNoiseMargin;
    if (!top1_near_tie) {
      EXPECT_EQ(result.first_top1.second, want_top1.second) << "top-1 index differs";
      EXPECT_LT(std::abs(result.first_top1.first - want_top1.first), kLogitValueTolerance) << "top-1 value differs";
    }

    for (size_t i = 0; i < result.tokens.size(); ++i) {
      if (result.tokens[i] == want_tokens[i]) continue;
      const bool near_tie = result.margins[i] < kNoiseMargin || want_margins[i] < kNoiseMargin;
      EXPECT_TRUE(near_tie) << "step " << i << ": token differs (" << result.tokens[i] << " vs " << want_tokens[i]
                            << ") and neither margin is small (cpp=" << result.margins[i] << ", py=" << want_margins[i] << ")";
      near_tie ? ++n_noise_flips : ++n_real_mismatches;
      break;
    }
    ++n_cases;
  }
  MINISGL_INFO_RANK0("oracle comparison: ", n_cases, " cases, ", n_noise_flips, " tolerated near-tie flips, ", n_real_mismatches,
                     " real mismatches");
}

// design.md §9 Phase 9: Qwen3 (per-head q/k RMSNorm), Llama-3.2 (llama3-scaled rope), TinyLlama (plain Llama,
// no scaling), Mistral-7B (sliding_window ignored -- see config.cpp, not modeled by any backend here, matching
// the original's own non-support for it), Qwen3-MoE (tiny random checkpoint: exercises MoeMLP/MoELayer/the
// "fused" (libtorch reference) MoeBackend and the loader's expert-weight stacking -- design.md §5.5).
INSTANTIATE_TEST_SUITE_P(Architectures, ModelOracle,
                         ::testing::Values(ModelOracleCase{"Qwen3", "MINISGL_QWEN3_MODEL_SNAPSHOT", "MINISGL_QWEN3_GOLDEN_FILE"},
                                           ModelOracleCase{"Llama32", "MINISGL_LLAMA32_MODEL_SNAPSHOT", "MINISGL_LLAMA32_GOLDEN_FILE"},
                                           ModelOracleCase{"TinyLlama", "MINISGL_TINYLLAMA_MODEL_SNAPSHOT",
                                                           "MINISGL_TINYLLAMA_GOLDEN_FILE"},
                                           ModelOracleCase{"Mistral", "MINISGL_MISTRAL_MODEL_SNAPSHOT", "MINISGL_MISTRAL_GOLDEN_FILE"},
                                           ModelOracleCase{"Qwen3Moe", "MINISGL_QWEN3_MOE_MODEL_SNAPSHOT",
                                                           "MINISGL_QWEN3_MOE_GOLDEN_FILE"}),
                         [](const ::testing::TestParamInfo<ModelOracleCase>& p) { return p.param.name; });
