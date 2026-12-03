// Drives the C++ Qwen2 model with a single hand-rolled table row, mirroring tools/py_golden_gen.py::run_one
// EXACTLY (same page table addressing, same Req state machine, same greedy loop), and compares against the
// ORIGINAL Python Engine's recorded output (tests/golden/qwen25_05b_bfloat16.json). No scheduler/cache involved --
// that integration is covered separately once SchedulerCore gets a GPU-backed KV pool (see docs/spikes.md).
//
// Comparison policy (design.md §10.3): bf16 matmuls are not required to be bit-identical between two independent
// C++/Python call paths through the same kernels, so three things are compared, in order of strictness:
//   1. The full 151936-wide logit vector may differ by a few bf16 ULPs anywhere; it is NOT compared elementwise
//      (that is over-strict -- verified on real runs: up to ~0.13 absolute diff on isolated low-probability
//      logits while the argmax matches). Rank-by-rank beyond rank 1 is unstable under this noise (two logits
//      that are themselves near a tie can swap which one is "rank 2" vs "rank 3" -- also observed), so only the
//      TOP-1 (value, index) is compared, with `kLogitValueTolerance`.
//   2. The greedy token sequence is compared, but a mismatch at step i is tolerated IF EITHER side's own
//      top1-vs-top2 margin at step i is below `kNoiseMargin` -- i.e. the two implementations genuinely disagreed
//      on a near-tie, not a real bug. Once that happens, steps after i are skipped: a flipped token legitimately
//      changes the rest of the autoregressive continuation (this is not something a checked run can get "back in
//      sync" on, nor should it try to).
//   3. Any mismatch NOT covered by rule 2 is a real failure.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>

#include "minisgl/attention/base.h"
#include "minisgl/common/log.h"
#include "minisgl/kvcache/pool.h"
#include "minisgl/models/base.h"
#include "minisgl/weights/loader.h"

using namespace minisgl;
using json = nlohmann::json;

namespace {

// Margins below this are "this step was a near-tie" territory for a vocab of ~150k logits in bf16 at this model's
// activation scale (see docs/spikes.md Phase 3b: observed a genuine Python-vs-C++ tie-break flip at margin 0.0625
// while every other step had a margin >= 0.4). Set well above that single observed case, well below "a real step
// where one implementation is just wrong" (which showed up as multi-point divergences in earlier debugging).
constexpr double kNoiseMargin = 0.25;

// Max observed |top1/top2 value diff| across 20 golden cases x 64 steps was 0.125 (bf16 at logit magnitude ~9-16
// is ~0.0625 per ULP there, so two independent 24-layer matmul chains landing one ULP apart is expected, not a
// bug). 0.2 is comfortably above every observed value and still well under the ~unit-scale gap a real bug would
// produce (see docs/spikes.md Phase 3b).
constexpr double kLogitValueTolerance = 0.2;

at::Tensor to_device_i32(const std::vector<int64_t>& v, at::Device device) {
  auto host = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
  auto* p = host.data_ptr<int32_t>();
  for (size_t i = 0; i < v.size(); ++i) p[i] = static_cast<int32_t>(v[i]);
  return host.to(device, /*non_blocking=*/true);
}

// Minimal single-request engine: one table row, page_size=1 (so pages == tokens), no scheduler/cache manager.
// Built once per test binary (loading the model's weights takes a few seconds) via the function-local static in
// engine() below.
struct TinyEngine {
  ModelConfig cfg;
  at::Device device{at::kCUDA, 0};
  at::TensorOptions opts;
  std::unique_ptr<KVCachePool> kv;
  std::unique_ptr<AttnBackend> attn;
  at::Tensor page_table_tokens;  // [1, max_seq_len] int32 (device): row 0 is our one request's token->slot map
  std::unique_ptr<LLMModel> model;

  // attn_backend_name: "fa", "fi", "fa,fi" or "fi,fa" -- passed straight to create_attention_backend, so this
  // TinyEngine doubles as the harness for Phase 4's four-config acceptance criterion (design.md §9 Phase 4).
  TinyEngine(const std::string& snapshot_dir, const std::string& attn_backend_name) {
    cfg = ModelConfig::from_file(snapshot_dir + "/config.json");
    opts = at::TensorOptions().dtype(at::kBFloat16).device(device);
    constexpr int64_t kMaxSeqLen = 512, kNumPages = 4096;  // page_size=1: pages == tokens
    page_table_tokens = at::zeros({1, kMaxSeqLen}, at::TensorOptions().dtype(at::kInt).device(device));
    kv = std::make_unique<KVCachePool>(cfg.num_kv_heads, cfg.num_layers, cfg.head_dim, kNumPages, /*page_size=*/1,
                                       at::kBFloat16, device);
    attn = create_attention_backend(attn_backend_name, *kv, /*page_size=*/1,
                                     std::pow(static_cast<double>(cfg.head_dim), -0.5), &page_table_tokens);
    model = create_model(cfg, opts);
    load_weights_into(*model, cfg, snapshot_dir, opts);
  }

  struct Result {
    // Top-1 (value, index) of the first (prefill) step's logits -- the only rank compared numerically (see the
    // file header: beyond it, "rank i" is itself unstable under bf16 noise).
    std::pair<float, int64_t> first_top1;
    std::vector<int64_t> tokens;
    std::vector<double> margins;  // this call's own top1-vs-top2 logit gap at every decode step
  };

  // Exact mirror of py_golden_gen.py::run_one: prefill the whole prompt, then (n_gen - 1) greedy decode steps.
  // ONE Req object lives across the whole call -- its state machine (cached_len/device_len/input_ids) IS the
  // thing being tested; reconstructing it per step would reset max_device_len() and defeat the comparison.
  Result run_one(const std::vector<int64_t>& prompt, int64_t n_gen) {
    const int64_t L = static_cast<int64_t>(prompt.size()), total = L + n_gen;
    std::vector<int64_t> slot_ids(static_cast<size_t>(total));
    for (int64_t i = 0; i < total; ++i) slot_ids[static_cast<size_t>(i)] = i + 1;  // slot 0 reserved/unused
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

// One TinyEngine per attn backend name, built lazily and cached for the process lifetime (weight loading takes
// a few seconds; INSTANTIATE_TEST_SUITE_P below runs all 4 Phase 4 configs in one binary, so this keeps the
// total runtime at ~4 loads instead of reloading per test if gtest ever re-enters a param more than once).
TinyEngine& engine(const std::string& attn_backend_name) {
  static std::map<std::string, std::unique_ptr<TinyEngine>> engines;
  auto it = engines.find(attn_backend_name);
  if (it == engines.end()) {
    const char* snapshot = std::getenv("MINISGL_MODEL_SNAPSHOT");
    it = engines.emplace(attn_backend_name, std::make_unique<TinyEngine>(snapshot ? snapshot : "", attn_backend_name)).first;
  }
  return *it->second;
}

}  // namespace

class Qwen2Oracle : public ::testing::TestWithParam<std::string> {};

TEST_P(Qwen2Oracle, GreedyGenerationMatchesPythonExactly) {
  const char* model_env = std::getenv("MINISGL_MODEL_SNAPSHOT");
  const char* golden_env = std::getenv("MINISGL_GOLDEN_FILE");
  if (!model_env || !*model_env || !golden_env || !*golden_env) {
    GTEST_SKIP() << "set MINISGL_MODEL_SNAPSHOT and MINISGL_GOLDEN_FILE to run the oracle comparison";
  }

  std::ifstream f(golden_env);
  ASSERT_TRUE(f.good()) << golden_env;
  json golden = json::parse(f);

  auto& eng = engine(GetParam());
  int n_cases = 0, n_noise_flips = 0, n_real_mismatches = 0;
  for (const auto& c : golden["cases"]) {
    SCOPED_TRACE("case " + std::to_string(n_cases));
    auto prompt = c["prompt"].get<std::vector<int64_t>>();
    auto result = eng.run_one(prompt, golden["gen_len"].get<int64_t>());

    // 1. Top-1 (argmax) logit at the prefill step: same index, close value. NOT the full 151936-wide vector, and
    // NOT top-2 either: beyond the single argmax that actually drives greedy decoding, "which index is rank i"
    // is itself unstable under bf16 noise when two logits are within about one ULP of each other at this
    // activation scale -- observed directly (case 11's rank-2/rank-3 differ by the model's own 0.0625 ULP, so
    // which one C++ calls "top-2" is a coin flip, not a bug). Rule 2/3 below already covers the case where THIS
    // kind of near-tie affects the argmax itself. (The golden file stores only this top-1 pair, not the full
    // vector, which would be ~600KB/case for no benefit -- see tools/py_golden_gen.py.)
    auto want_top1 = c["first_logit_top1"].get<std::pair<float, int64_t>>();
    EXPECT_EQ(result.first_top1.second, want_top1.second) << "top-1 index differs";
    EXPECT_LT(std::abs(result.first_top1.first - want_top1.first), kLogitValueTolerance) << "top-1 value differs";

    // 2/3. Token sequence, tolerating a tie-break flip at a near-tied step (and everything caused by it).
    auto want_tokens = c["tokens"].get<std::vector<int64_t>>();
    auto want_margins = c["margins"].get<std::vector<double>>();
    ASSERT_EQ(result.tokens.size(), want_tokens.size());
    ASSERT_EQ(result.margins.size(), want_margins.size());
    for (size_t i = 0; i < result.tokens.size(); ++i) {
      if (result.tokens[i] == want_tokens[i]) continue;
      const bool near_tie = result.margins[i] < kNoiseMargin || want_margins[i] < kNoiseMargin;
      EXPECT_TRUE(near_tie) << "step " << i << ": token differs (" << result.tokens[i] << " vs " << want_tokens[i]
                            << ") and neither margin is small (cpp=" << result.margins[i] << ", py=" << want_margins[i] << ")";
      near_tie ? ++n_noise_flips : ++n_real_mismatches;
      break;  // rule 2: do not keep comparing a continuation that has legitimately diverged
    }
    ++n_cases;
  }
  MINISGL_INFO_RANK0("oracle comparison: ", n_cases, " cases, ", n_noise_flips, " tolerated near-tie flips, ", n_real_mismatches,
                     " real mismatches");
}

// design.md §9 Phase 4 acceptance criterion: fa, fi, fa,fi (prefill=fa/decode=fi) and fi,fa (prefill=fi/decode=fa)
// must all reproduce the Python oracle's greedy output.
INSTANTIATE_TEST_SUITE_P(AttnBackends, Qwen2Oracle, ::testing::Values("fa", "fi", "fa,fi", "fi,fa"),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                           std::string name = info.param;
                           std::replace(name.begin(), name.end(), ',', '_');
                           return name;
                         });
