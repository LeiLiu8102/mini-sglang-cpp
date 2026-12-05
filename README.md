# mini-sglang-cpp

用 C++ 重新实现 [mini-sglang](../mini-sglang)（教学用 LLM 推理引擎），目的是学习系统设计与 C++ 并发/资源管理。

**状态：Phase 0-6 已完成并在 A10G 上验证通过**——权重加载与 Qwen2 dense 端到端对拍（Phase 3）、第二个
attention backend `fi`/`HybridBackend`（Phase 4）、多进程骨架 tokenizer/detokenizer/scheduler/launcher +
非流式 HTTP API（真实 `openai` Python SDK 调通，Phase 5）、radix cache 接入 + chunked prefill + page_size>1 +
SSE 流式输出（真实 `openai` SDK 的 `stream=True` 调通，Phase 6）。进度详见 [docs/design.md](docs/design.md)
§9、各阶段结果见 [docs/spikes.md](docs/spikes.md)。

- 设计文档：[docs/design.md](docs/design.md)
- 阶段性验证结果：[docs/spikes.md](docs/spikes.md)
- 原版参考：`../mini-sglang`（commit `9a91cfa`）
