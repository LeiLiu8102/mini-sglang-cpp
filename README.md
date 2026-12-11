# mini-sglang-cpp

A from-scratch C++20 reimplementation of [mini-sglang](https://github.com/sgl-project/mini-sglang), the
compact reference implementation of the SGLang serving architecture. It is an OpenAI-compatible LLM inference
server with radix-tree prefix caching, chunked prefill, paged KV cache, CUDA Graph decode, overlap scheduling,
and tensor parallelism. There is **no Python interpreter in any serving process**. Production CUDA kernels
(sgl_kernel, FlashInfer) are loaded from their prebuilt binaries and called directly from C++.

The process topology and wire protocol match the Python original exactly. A C++ process can replace its Python
counterpart in a mixed deployment, and this has been tested in both directions. Correctness is checked by
differential testing against the original Python engine at every layer, from single radix-cache operations up
to full multi-GPU greedy generation.

| | |
|---|---|
| Scope | ~9k lines of C++ (`src/`, `include/`, `apps/`), ~5.5k lines of tests and oracle tooling |
| Models | Qwen2/2.5, Qwen3, Llama-3.x (llama3 RoPE scaling), Mistral, Qwen3-MoE |
| Hardware validated | 4× NVIDIA A10G (sm_86, 24 GB, PCIe), CUDA 13.0, libtorch 2.14 |
| Test suite | 145 CTest targets (146 gtest cases) + 8 multi-process interop suites + soak test |
| Throughput vs. Python | Parity on Qwen2.5-7B (221 vs. 220 tok/s); see [Performance](#performance) |

---

## Architecture

The system has the same process layout as SGLang: one process per role, connected by ZeroMQ over Unix sockets,
and one scheduler process per GPU.

```
 HTTP clients ──► launcher / api_server (Drogon, N IO threads + 1 ZMQ-owning thread)
  (OpenAI SDK)         │ TokenizeMsg                                    ▲ UserReply (SSE chunks)
                       ▼                                                │
                  tokenizer  (tokenizers-cpp + minja chat templates)    │
                       │ UserMsg (token ids)                            │
                       ▼                                                │
                  scheduler rank 0 ──PUB raw bytes──► scheduler rank 1..N-1
                       │   └─ TCPStore broadcast: per-step message count (keeps ranks in lockstep)
                       │      NCCL all-reduce / all-gather inside every layer (ProcessGroupNCCL)
                       │ DetokenizeMsg (next token)                     │
                       ▼                                                │
                  detokenizer (incremental, UTF-8 boundary safe) ───────┘
```

**Request path:** the HTTP thread registers a `ReplyChannel` and hands the request to the ZMQ thread. The
tokenizer applies the chat template and encodes the text. Rank 0 forwards the raw message bytes to the other
ranks *before* decoding them. Every rank then runs the same deterministic scheduling step and forward pass,
and rank 0 sends sampled tokens to the detokenizer. The incremental text comes back to the ZMQ thread, which
wakes the owning HTTP connection on its own event loop to write the SSE chunk.

### Module layout

| Layer | Modules | Notes |
|---|---|---|
| L0: pure C++, builds without CUDA | `common/`, `message/`, `ipc/`, `radix/`, `sched_core/`, `tokenizer/` | Fully unit-tested on CPU (ASan/UBSan/TSan clean) |
| L1: GPU | `kernels/`, `attention/`, `kvcache/`, `layers/`, `models/`, `moe/`, `engine/`, `dist/`, `scheduler/` | Links libtorch; kernels loaded at runtime |
| Serving | `http/`, `apps/` (`minisgl_launcher`, `minisgl_scheduler`, `minisgl_tokenizer`, `minisgl_shell`) | Linux only |

Scheduling logic that does not touch the GPU (admission, chunking, decode set, resource accounting) lives in a
separate `SchedulerCore` class. Because it has no GPU dependency, it can be replayed step by step against the
Python scheduler, and the GPU `Scheduler` is a thin wrapper around it.

---

## Key engineering decisions

**Calling production kernels without Python.**
- **sgl_kernel** registers its operators through `TORCH_LIBRARY`. The `.so` is loaded with `dlopen` and its
  operators are called through `c10::Dispatcher`. The library has one unresolved symbol,
  `PyModule_Create2`, which is satisfied by an exported stub.
- **FlashInfer** has no C++ API. Its AOT-compiled modules are loaded through **tvm-ffi** and `plan()`/`run()`
  are called directly. The 20-argument `plan()` layout is pinned by a golden test: the arguments are recorded
  from the real Python wrapper and cross-checked against the binding signature.
- **Fail-fast schema checks.** Kernel schemas are checked at startup, so an upstream version bump fails loudly
  instead of corrupting memory partway through serving.

**Deterministic scheduling for tensor parallelism.**
- Ranks do not negotiate scheduling decisions. Each rank computes the same batch from the same inputs, so
  scheduling code never iterates an unordered container.
- **Cross-rank state hash (not present in the original).** Every N steps, all ranks compare a digest of
  free-slot order, the running set, and cache accounting with an `all_reduce_min`. Any divergence aborts the
  process before it can become silent corruption.

**Ownership and lifetime.**
- **`Req` lifetime.** `Req` is a `shared_ptr` because its lifetimes do not nest under overlap scheduling.
  Whether its resources have been freed is tracked by an explicit state machine
  (`Prefilling → Decoding → Finished → Freed`), not by the reference count. A double free is therefore a
  testable illegal state transition.
- **No global state.** There is no global context. `forward(Context&)` is passed explicitly, so multiple
  engines can coexist in one test process.
- **Teardown order.** CUDA Graphs must be destroyed before the NCCL communicator. Member declaration order
  enforces this.

**Overlap scheduling.**
- **Two streams.** Metadata for step N+1 is built on a separate stream while step N runs.
- **GPU-resident token pool.** Sampled tokens are scattered into a token pool on the GPU, and the next decode
  step gathers its input ids on the compute stream. Program order alone guarantees the write happens before the
  read. Only the index tensors cross streams, and those are protected with `recordStream`.

**HTTP layer concurrency.**
- **One owner per ZMQ socket.** Drogon runs N IO threads, but only one dedicated thread owns ZMQ sockets. The
  IO threads hand it work through an MPSC queue and an `inproc` wakeup.
- **Thread-correct replies.** Replies are posted back to each connection's own event loop with `queueInLoop`.
- **Client disconnect.** A disconnect sends an `AbortMsg`, which frees the request's KV pages and table row.

**Process supervision.**
- **Spawning.** The launcher uses `fork()+execv()`, not a bare fork, because CUDA, ZMQ and libtorch threads are
  fork-unsafe.
- **Ready handshake.** Startup waits for a ready message from each child, with a timeout. The original blocks
  forever if a child fails to start.
- **Cleanup.** Children set `PR_SET_PDEATHSIG`. If any child exits, the launcher escalates SIGTERM to SIGKILL
  across all children and unlinks the IPC socket files.

Full rationale, alternatives considered, and per-phase records are in [docs/design.md](docs/design.md). That
file is the working engineering log and is written in Chinese.

---

## Verification methodology

The Python original at a pinned commit (`9a91cfa`) acts as the oracle. Most tests do not hand-write expected
values; they compare against what the reference engine actually does.

| Level | What is compared against the Python original |
|---|---|
| Wire format | Golden msgpack bytes for every message type, plus Python↔C++ ZMQ round trips |
| Radix cache | Op-by-op replay of randomized traces with `page_size` ∈ {1, 2, 4, 16, 64}. The whole tree (keys, values, ref counts, structure) is compared after every step |
| Scheduler core | Step-by-step replay against the real Python `CacheManager`/`PrefillManager`/`DecodeManager`. About 36k steps cover 4k+ chunked prefills, 1.1k+ prefix hits and 2k+ aborts. Page tables, token pools and free-list order are compared |
| Kernel adapters | Each sgl_kernel/FlashInfer call vs. a libtorch reference (SDPA, `rms_norm`, …) |
| Models | Greedy generation vs. golden data produced by the Python engine: Qwen2.5-0.5B, Qwen2.5-3B (TP=4, KV-head replication), Qwen3-0.6B, Llama-3.2-1B, TinyLlama, Mistral-7B, tiny Qwen3-MoE |
| Chat templates | Token ids byte-identical to `transformers.apply_chat_template` for Qwen2.5, Qwen3, Llama-3 and Mistral |
| System | Real multi-process launcher tested through the official `openai` SDK, both streaming and non-streaming |

**bf16 tolerance.** The comparison policy is explicit. Only top-1 token identity is compared. A divergence is
excused only when the logit margin between the top two tokens, recorded at golden-generation time, falls below
a threshold, and comparison of that case stops at the first excused step. Across all models and TP degrees, the
result is **0 unexcused mismatches**.

**Checking that the tests can fail:**
- **Mutation testing** of the radix cache, scheduler core and kernel adapters. All 17/17 scheduler mutants and
  all non-equivalent radix mutants are killed. Each surviving radix mutant was analyzed and found to be
  equivalent or unreachable. One kernel test was strengthened after a mutant (a hard-coded RMSNorm `eps`)
  survived the original version.
- **Coverage guards** on soak tests. A run fails if it did not reach thresholds for completions, chunked
  prefills and prefix hits. An early soak test was found to be passing while running almost no requests.
- **Sanitizers.** CPU code runs under ASan, UBSan and TSan. TSan suppressions are narrow, and a deliberate data
  race was shown to still be caught with them in place. GPU paths run under `compute-sanitizer memcheck`.

**Integration and stress testing:**
- **Pairwise configuration matrix.** 10 configurations cover all two-factor interactions of attention backend
  × cache type × page size × overlap × CUDA Graph × TP.
- **Mixed deployments.** A C++ scheduler runs with a Python tokenizer, and a Python scheduler runs with a C++
  tokenizer.
- **Soak test.** TP=4 with every optimization enabled, 8–12 concurrent clients, mixed streaming and
  non-streaming requests, and about 30% of requests forcibly disconnected mid-stream. The test checks that GPU
  memory does not grow.

---

## Performance

All runs are TP=1 on a single A10G. Both engines use the same configuration: FlashAttention backend, radix
cache, `page_size=1`, overlap scheduling, CUDA Graph batch sizes 1…160, and the same KV budget. They also share
the same underlying CUDA kernels, so any difference comes from the scheduler, IPC and HTTP layers.

**`bench_simple.py`** (the upstream benchmark, unmodified): 64 concurrent requests, input lengths 1–8192
tokens, outputs of 16–1024 tokens, fixed seed.

| Model | Metric | C++ | Python | Δ |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | Throughput | 221.1 tok/s | 220.0 tok/s | +0.5% |
| | TTFT (avg) | 48.8 s | 51.3 s | −4.9% |
| | TPOT (avg) | 74.5 ms | 73.9 ms | +0.8% |
| | E2E (avg) | 84.9 s | 87.1 s | −2.6% |
| Qwen2.5-0.5B-Instruct | Throughput | 1155 tok/s | 1187 tok/s | −2.7% |
| | TPOT (avg) | 5.28 ms | 5.09 ms | +3.7% |

The measured result is parity. This is expected for this design. The upstream engine already keeps Python off
the GPU critical path: CUDA Graphs remove per-kernel launch overhead, and overlap scheduling hides host-side
scheduling behind the running forward pass. On a 7B model the time goes into the shared GEMM and attention
kernels. A C++ rewrite would show a real advantage in host-bound regimes, such as very high request rates,
large decode batches of small models, or many tokenizer and detokenizer workers. Profiling those regimes with
Nsight Systems is the natural next step and has not been done yet.

**Production trace replay (C++).** Requests were replayed from a real Alibaba Qwen-Bailian usage trace, with
its arrival timestamps, input lengths and output lengths. The run used 300 requests at 6 arrival-rate scales
on Qwen2.5-7B. A smaller scale means denser arrivals.

| Scale | TTFT avg / p99 | TPOT avg / p99 | E2E avg | Throughput |
|---|---|---|---|---|
| 0.4 | 1878 / 10702 ms | 82.1 / 174.7 ms | 31.7 s | 717 tok/s |
| 0.5 | 122 / 223 ms | 70.8 / 164.7 ms | 25.8 s | 707 tok/s |
| 0.6 | 123 / 398 ms | 64.6 / 136.2 ms | 23.6 s | 679 tok/s |
| 0.8 | 115 / 250 ms | 56.2 / 122.0 ms | 20.5 s | 617 tok/s |
| 1.6 | 101 / 136 ms | 43.2 / 79.1 ms | 15.8 s | 439 tok/s |

All 300/300 requests succeeded at every scale. The run marks the saturation point: TTFT stays near 100–120 ms
down to scale 0.5, and queueing appears at 0.4. The Python side of this comparison has not been run yet.
The exact parameters and procedure are recorded in design.md §10.4.

---

## Selected bugs found and fixed

These are the issues that ordinary unit tests could not have caught. Each one was found by a differential test,
a soak test, or a larger-model benchmark. Each was root-caused, not worked around.

| Symptom | Root cause | How it was found |
|---|---|---|
| Server stops accepting connections under concurrent load, then hangs permanently. Even SIGTERM does nothing. | The cross-thread wakeup used `ZMQ_PAIR`, which allows exactly one peer. N Drogon IO threads each connected their own sender, so the extra senders filled up to the send high-water mark (HWM) and blocked forever inside `zmq_send`. Since those are the accept threads, the whole server froze. Fixed by switching to PUSH/PULL. | Soak test. The pod was rebuilt with `CAP_SYS_PTRACE`, and `gdb thread apply all bt` showed all 4 IO threads stuck in the same `zmq_send` frame. After the fix: 10,136 requests, 0 errors. |
| Streaming responses truncated at exactly 60 s, only with the 7B model | Drogon's default idle-connection timeout (60 s) closed streams that were legitimately queued behind long prefills with zero bytes written. uvicorn has no equivalent timeout. | 7B benchmark. The server was confirmed healthy before the cause was traced to the vendored Drogon/trantor source. |
| Models with untied `lm_head` produced wrong top-1 tokens. Tied models were fine. | `LMHead` always used the embedding weight because the "tied" pointer was always passed in. | Golden tests on Mistral-7B and TinyLlama. Isolated by diffing hidden states layer by layer against Python. |
| `index_select` cross-device crash, only at TP>1 | The scheduler cached a pre-resolution `EngineConfig` device (`cuda:0`) instead of the per-rank device. | First real multi-process TP run. It was invisible at TP=1 and in CPU tests. |
| SIGSEGV in the response path | Use-after-free: the closure cleared the `std::function` that owned it and then read its own captures. | Captured with `gdb` on a real request. |
| Scheduler livelock when the head-of-line request cannot fit in the KV pool | A misconfiguration the original avoids only implicitly. Now a startup `CHECK`. | CPU soak test of `SchedulerCore` |
| RoPE outputs differ from the original in 28.5% of elements | sgl_kernel's RoPE requires a bf16 cos/sin cache. The original uses FlashInfer's fp32-cache path, and the bf16 path has 2.4× the error. RoPE is now routed through FlashInfer. | Kernel-level differential test |
| Silent heap corruption risk in `ProcessGroupNCCL` | Two NCCL versions were on the system, and the system `nccl.h` (2.28) has a different struct layout from the NCCL libtorch links against (2.30). The build now puts libtorch's NCCL headers first. | Phase 0 feasibility spike |

**Two upstream bugs found by the differential tests.** Both are resource-release races in the original Python
scheduler, triggered when a client disconnects while a result is still in flight under overlap scheduling:
1. An abort that lands in the same step as a request finishing frees the table row twice. Two later requests
   then share one page-table row.
2. An abort that arrives before the prefill result re-inserts already-freed KV pages into the radix tree. A page
   can then be both free and cached.

Both were reproduced with minimal scripts on the original. The C++ version is not affected because freeing is
idempotent and runs through a single state-machine entry point. Regression tests are in
`tests/unit/test_sched_core.cpp` (`AbortRaces.*`).

---

## Building and running

**Requirements:** Linux and an NVIDIA GPU (sm_80+), CUDA toolkit, and a Python environment that provides
`torch`, `sgl_kernel` and `flashinfer`. The Python environment is used only as a source of shared libraries
and headers; no Python code runs. CMake ≥ 3.27 and GCC ≥ 13. The remaining third-party dependencies (ZeroMQ,
cppzmq, msgpack-c, Drogon, tokenizers-cpp, minja, nlohmann/json, GoogleTest) are fetched with `FetchContent`.

```bash
# CPU-only L0 subset (also builds on macOS): radix cache, scheduler core, IPC, tokenizer
cmake -B build && cmake --build build -j && ctest --test-dir build

# Full GPU build
cmake -B build -DMINISGL_BUILD_GPU=ON -DMINISGL_PYTHON=$(which python3)
cmake --build build -j
```

```bash
export MINISGL_SITE_PACKAGES=$(python3 -c 'import site; print(site.getsitepackages()[0])')

# OpenAI-compatible server on :1919 (TP=4, all optimizations on)
./build/apps/minisgl_launcher --model-dir /models/Qwen2.5-7B-Instruct \
    --tp 4 --attn-backend fa --cache-type radix --page-size 1 \
    --max-prefill-length 8192 --overlap --cuda-graph-bs 1,2,4,8,16,32,64

# Interactive REPL (no HTTP)
./build/apps/minisgl_shell --model-dir /models/Qwen3-0.6B
```

Any OpenAI client works, for example `client.chat.completions.create(model=..., messages=..., stream=True)`
against `http://127.0.0.1:1919/v1`.

---

## Known limitations

- **FlashInfer GQA coverage.** The FlashInfer (`fi`) backend implements only FlashInfer's tensor-core prefill
  path, which requires a GQA ratio of at least 4. Models with GQA < 4 must use `fa`; on `fi` they produce
  incorrect output.
- **CUDA Graph decode** requires the `fa` backend. MoE uses a libtorch per-expert reference implementation
  (no Triton grouped GEMM), which cannot be graph-captured.
- **Sampling** is greedy only. The sampling parameters are carried on the wire but not yet applied.
- **TP performance.** Scaling has not been characterized. The A10G node has PCIe and no NVLink, so only TP
  correctness was validated.
- **Optional upstream features** not ported: NCCL symmetric-memory all-reduce, the TensorRT-LLM attention
  backend (requires sm_100).

## Documentation

- [docs/design.md](docs/design.md): design document, phase plan with acceptance criteria, completion records
  and benchmark logs.
- [docs/spikes.md](docs/spikes.md): Phase 0 feasibility spikes and per-phase verification results, including
  the mutation-testing tables.
