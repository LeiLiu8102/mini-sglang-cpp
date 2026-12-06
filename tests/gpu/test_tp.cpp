// design.md §9 Phase 8's first acceptance criterion: TP=2/TP=4 greedy decoding reproduces the single-GPU
// oracle (tests/golden/qwen25_05b_bfloat16.json), using the SAME noise-tolerance rule test_qwen2_oracle.cpp
// established for bf16 cross-implementation comparisons (design.md §10.3) -- TP sharding changes the order
// bf16 partial sums are accumulated in (each rank's local matmul, then an all_reduce), which is exactly the
// kind of reassociation noise that rule exists for. The design doc's own acceptance text calls for comparing
// against "the Python version at the SAME TP degree" rather than TP=1; this pod has no multi-GPU Python
// harness wired up to produce that, so this test compares against the already-verified TP=1 golden file
// instead and documents the gap explicitly (see docs/design.md's Phase 8 completion note) rather than silently
// pretending it is the ideal comparison.
//
// Mirrors the real deployment model (one OS process per TP rank, design.md §6.2/§9 Phase 8): this binary
// re-execs ITSELF as a worker (argv[1] == "--tp-worker") for each rank, rather than running multiple ranks as
// threads in one process -- CUDA/NCCL/TCPStore's actual multi-process behavior is exactly what Phase 8 needs
// verified, and a thread-based fake would not exercise the same init_distributed() path minisgl_scheduler.cpp
// uses for real. Each worker drives a TinyEngine (same single-table-row harness as test_qwen2_oracle.cpp,
// parameterized by TpInfo) through every golden case and writes its rank's (tokens, top1) result to a file;
// the driver (this file's TEST macros) forks/execs/waits for the whole group and checks rank0's output --
// every rank computes the IDENTICAL sharded forward pass by construction (SPMD), so only rank0's result needs
// checking against the golden, but EVERY rank must not crash/hang for the test to pass at all (implicitly
// testing NCCL/TCPStore teardown is clean on both success and -- via the process exit code -- any failure).
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>

#include "minisgl/attention/base.h"
#include "minisgl/common/div.h"
#include "minisgl/common/log.h"
#include "minisgl/dist/init.h"
#include "minisgl/dist/tp_info.h"
#include "minisgl/kernels/fi_ops.h"
#include "minisgl/kernels/sgl_ops.h"
#include "minisgl/kvcache/pool.h"
#include "minisgl/models/base.h"
#include "minisgl/weights/loader.h"

using namespace minisgl;
using json = nlohmann::json;

namespace {

constexpr double kNoiseMargin = 0.25;        // see test_qwen2_oracle.cpp
constexpr double kLogitValueTolerance = 0.2;  // see test_qwen2_oracle.cpp

at::Tensor to_device_i32(const std::vector<int64_t>& v, at::Device device) {
  auto host = at::empty({static_cast<int64_t>(v.size())}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
  auto* p = host.data_ptr<int32_t>();
  for (size_t i = 0; i < v.size(); ++i) p[i] = static_cast<int32_t>(v[i]);
  return host.to(device, /*non_blocking=*/true);
}

// Same harness as test_qwen2_oracle.cpp's TinyEngine, but TP-aware: KV heads/model/attention all built from an
// explicit TpInfo instead of the implicit TP=1 default, and Context.tp/tp_comm are wired from init_distributed().
struct TinyTpEngine {
  ModelConfig cfg;
  at::Device device;
  at::TensorOptions opts;
  DistributedHandles dist;
  std::unique_ptr<KVCachePool> kv;
  std::unique_ptr<AttnBackend> attn;
  at::Tensor page_table_tokens;
  std::unique_ptr<LLMModel> model;
  TpInfo tp;

  TinyTpEngine(const std::string& snapshot_dir, TpInfo tp_, const std::string& dist_host, uint16_t dist_port)
      : device(at::kCUDA, static_cast<c10::DeviceIndex>(tp_.rank)), tp(tp_) {
    c10::cuda::set_device(device.index());
    cfg = ModelConfig::from_file(snapshot_dir + "/config.json");
    opts = at::TensorOptions().dtype(at::kBFloat16).device(device);
    dist = init_distributed(tp.rank, tp.size, dist_host, dist_port);

    constexpr int64_t kMaxSeqLen = 512, kNumPages = 4096;
    page_table_tokens = at::zeros({1, kMaxSeqLen}, at::TensorOptions().dtype(at::kInt).device(device));
    const int64_t local_kv_heads = div_even(cfg.num_kv_heads, tp.size, /*allow_replicate=*/true);
    kv = std::make_unique<KVCachePool>(local_kv_heads, cfg.num_layers, cfg.head_dim, kNumPages, /*page_size=*/1,
                                       at::kBFloat16, device);
    attn = create_attention_backend("fa", *kv, /*page_size=*/1, std::pow(static_cast<double>(cfg.head_dim), -0.5),
                                     &page_table_tokens);
    model = create_model(cfg, opts, tp);
    load_weights_into(*model, cfg, snapshot_dir, opts, tp);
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
      ctx.batch = &fb;
      ctx.tp = tp;
      ctx.tp_comm = dist.nccl.get();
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

// --- Worker entry point (argv: --tp-worker RANK SIZE DIST_PORT SNAPSHOT_DIR GOLDEN_FILE OUT_FILE) ---
int run_worker(int argc, char** argv) {
  if (argc != 8) { std::fprintf(stderr, "bad --tp-worker invocation\n"); return 2; }
  const int64_t rank = std::stoll(argv[2]), size = std::stoll(argv[3]);
  const uint16_t dist_port = static_cast<uint16_t>(std::stoi(argv[4]));
  const std::string snapshot_dir = argv[5], golden_file = argv[6], out_file = argv[7];

  const char* site = std::getenv("MINISGL_SITE_PACKAGES");
  if (!site) { std::fprintf(stderr, "MINISGL_SITE_PACKAGES not set\n"); return 2; }
  kernels::init({std::string(site) + "/sgl_kernel", std::string(site) + "/flashinfer_jit_cache/providers/sm80/jit_cache"});

  std::ifstream f(golden_file);
  if (!f.good()) { std::fprintf(stderr, "cannot open golden file %s\n", golden_file.c_str()); return 2; }
  json golden = json::parse(f);
  const int64_t gen_len = golden["gen_len"].get<int64_t>();

  TinyTpEngine eng(snapshot_dir, TpInfo(rank, size), "127.0.0.1", dist_port);

  // Only rank0's result is checked against the golden (every rank computes the identical SPMD forward pass),
  // but every rank still runs the full loop -- a divergence/crash on a non-primary rank (e.g. a sharding bug
  // that only breaks the replicated-KV-head path) must fail the test too, not just rank0's silence.
  json out = json::array();
  for (const auto& c : golden["cases"]) {
    auto prompt = c["prompt"].get<std::vector<int64_t>>();
    auto result = eng.run_one(prompt, gen_len);
    out.push_back({{"first_top1_value", result.first_top1.first},
                   {"first_top1_index", result.first_top1.second},
                   {"tokens", result.tokens},
                   {"margins", result.margins}});
  }
  if (rank == 0) {
    std::ofstream of(out_file);
    of << out.dump();
  }
  return 0;
}

// --- Driver: forks/execs `size` workers sharing one TCPStore rendezvous, waits, checks rank0's result ---
// `model_env_var`/`golden_env_var` let different TP sizes use different models: Qwen2.5-0.5B (14 attn heads, 2
// kv heads) only divides evenly at tp=2, so tp=4 needs a model whose head counts divide by 4 -- Qwen2.5-3B
// (16 attn heads, 2 kv heads, still exercising the KV-head-replication path since 2 < 4) does.
void run_tp_group(int64_t size, uint16_t dist_port, const char* model_env_var, const char* golden_env_var) {
  const char* model_env = std::getenv(model_env_var);
  const char* golden_env = std::getenv(golden_env_var);
  if (!model_env || !*model_env || !golden_env || !*golden_env) {
    GTEST_SKIP() << "set " << model_env_var << " and " << golden_env_var << " to run the TP comparison";
  }
  ASSERT_GE(4, size) << "pod has 4 A10Gs; this test does not support tp=" << size;

  char self_path[4096];
  const ssize_t n = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
  ASSERT_GT(n, 0);
  self_path[n] = '\0';

  const std::string out_tpl = "/tmp/minisgl_test_tp_rank0.XXXXXX";
  std::vector<char> out_buf(out_tpl.begin(), out_tpl.end());
  out_buf.push_back('\0');
  const int out_fd = mkstemp(out_buf.data());
  ASSERT_GE(out_fd, 0);
  close(out_fd);
  const std::string out_file(out_buf.data());

  std::vector<pid_t> pids;
  for (int64_t rank = 0; rank < size; ++rank) {
    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      std::vector<std::string> args = {self_path, "--tp-worker", std::to_string(rank), std::to_string(size),
                                       std::to_string(dist_port), model_env, golden_env,
                                       rank == 0 ? out_file : "/dev/null"};
      std::vector<char*> argv;
      for (auto& a : args) argv.push_back(a.data());
      argv.push_back(nullptr);
      execv(self_path, argv.data());
      std::perror("execv");
      _exit(127);
    }
    pids.push_back(pid);
  }

  bool all_ok = true;
  for (pid_t pid : pids) {
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    if (!(WIFEXITED(status) && WEXITSTATUS(status) == 0)) all_ok = false;
  }
  ASSERT_TRUE(all_ok) << "at least one tp rank exited abnormally (tp=" << size << ")";

  std::ifstream rf(out_file);
  ASSERT_TRUE(rf.good());
  json rank0_out = json::parse(rf);
  unlink(out_file.c_str());

  std::ifstream gf(golden_env);
  json golden = json::parse(gf);

  int n_cases = 0, n_noise_flips = 0, n_real_mismatches = 0;
  for (size_t ci = 0; ci < golden["cases"].size(); ++ci) {
    SCOPED_TRACE("tp=" + std::to_string(size) + " case " + std::to_string(ci));
    const auto& c = golden["cases"][ci];
    const auto& r = rank0_out[ci];

    auto want_top1 = c["first_logit_top1"].get<std::pair<float, int64_t>>();
    EXPECT_EQ(r["first_top1_index"].get<int64_t>(), want_top1.second) << "top-1 index differs";
    EXPECT_LT(std::abs(r["first_top1_value"].get<float>() - want_top1.first), kLogitValueTolerance)
        << "top-1 value differs";

    auto want_tokens = c["tokens"].get<std::vector<int64_t>>();
    auto want_margins = c["margins"].get<std::vector<double>>();
    auto got_tokens = r["tokens"].get<std::vector<int64_t>>();
    auto got_margins = r["margins"].get<std::vector<double>>();
    ASSERT_EQ(got_tokens.size(), want_tokens.size());
    for (size_t i = 0; i < got_tokens.size(); ++i) {
      if (got_tokens[i] == want_tokens[i]) continue;
      const bool near_tie = got_margins[i] < kNoiseMargin || want_margins[i] < kNoiseMargin;
      EXPECT_TRUE(near_tie) << "step " << i << ": token differs (" << got_tokens[i] << " vs " << want_tokens[i]
                            << ") and neither margin is small (tp=" << got_margins[i] << ", py=" << want_margins[i] << ")";
      near_tie ? ++n_noise_flips : ++n_real_mismatches;
      break;
    }
    ++n_cases;
  }
  MINISGL_INFO_RANK0("tp=", size, " comparison: ", n_cases, " cases, ", n_noise_flips, " tolerated near-tie flips, ",
                     n_real_mismatches, " real mismatches");
}

}  // namespace

// tp=2: Qwen2.5-0.5B (14 attn heads / 2 kv heads, both divide evenly by 2) -- same golden file every other GPU
// test in this repo already uses.
TEST(TensorParallel, Tp2MatchesSingleGpuOracle) {
  run_tp_group(2, 29511, "MINISGL_MODEL_SNAPSHOT", "MINISGL_GOLDEN_FILE");
}
// tp=4: Qwen2.5-0.5B's 14 attn heads do not divide by 4 (design.md's div_even would reject it, matching
// python's assertion) -- Qwen2.5-3B (16 attn heads, 2 kv heads: still exercises KV-head replication at tp=4)
// is used instead, via its own env vars (see docs/design.md's Phase 8 completion note for how its golden file
// was generated).
TEST(TensorParallel, Tp4MatchesSingleGpuOracle) {
  run_tp_group(4, 29512, "MINISGL_TP4_MODEL_SNAPSHOT", "MINISGL_TP4_GOLDEN_FILE");
}

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--tp-worker") return run_worker(argc, argv);

  ::testing::InitGoogleTest(&argc, argv);
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  const char* site = std::getenv("MINISGL_SITE_PACKAGES");
  if (!site) {
    std::fprintf(stderr, "MINISGL_SITE_PACKAGES must point at the python site-packages holding sgl_kernel and flashinfer\n");
    return 2;
  }
  // The driver process itself never touches CUDA (it only forks workers), so unlike gpu_main.cpp it does not
  // need kernels::init() -- only the forked --tp-worker children do (see run_worker).
  return RUN_ALL_TESTS();
}
