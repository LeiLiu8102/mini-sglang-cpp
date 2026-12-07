# mini-sglang-cpp

A C++ reimplementation of [mini-sglang](../mini-sglang) (a teaching-oriented LLM inference engine), built to
learn systems design and C++ concurrency/resource management.

**Status: Phases 0-9 complete — verified on A10G** — weight loading and Qwen2 dense end-to-end parity
(Phase 3), a second attention backend `fi`/`HybridBackend` (Phase 4), the multi-process skeleton
tokenizer/detokenizer/scheduler/launcher + non-streaming HTTP API (verified against the real `openai` Python
SDK, Phase 5), radix cache integration + chunked prefill + page_size>1 + SSE streaming output (verified
against the real `openai` SDK's `stream=True`, Phase 6), CUDA Graph capture/replay and overlap scheduling
(dual CUDA streams, `recordStream`, GPU-resident token pool; Phase 7), tensor parallelism (TP=2/4 on 4xA10G,
TP-aware sharded layers, `TCPStore`+`ProcessGroupNCCL`, cross-rank state-hash consistency checking; Phase 8),
Qwen3/Llama-3/Mistral dense models with llama3/yarn rope scaling, Qwen3-MoE + a libtorch reference
`MoeBackend`, and an interactive `minisgl_shell` REPL (Phase 9). The optional `NcclSymmetricBuffer`/
Triton-AOT MoE/`trtllm` items remain unimplemented. See [docs/design.md](docs/design.md) §9 for progress and
[docs/spikes.md](docs/spikes.md) for per-phase results.

- Design doc: [docs/design.md](docs/design.md)
- Per-phase verification results: [docs/spikes.md](docs/spikes.md)
- Original reference: `../mini-sglang` (commit `9a91cfa`)
