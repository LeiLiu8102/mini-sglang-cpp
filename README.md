# mini-sglang-cpp

用 C++ 重新实现 [mini-sglang](../mini-sglang)（教学用 LLM 推理引擎），目的是学习系统设计与 C++ 并发/资源管理。

**状态：Phase 0-3 已完成并在 A10G 上 oracle 验证通过（Qwen2 dense 模型端到端）；Phase 4（第二个 attention
backend + hybrid）的非 GPU 部分已写完，尚未在 pod 上验证。** 进度详见 [docs/design.md](docs/design.md) §9、
各阶段结果见 [docs/spikes.md](docs/spikes.md)。

- 设计文档：[docs/design.md](docs/design.md)
- 阶段性验证结果：[docs/spikes.md](docs/spikes.md)
- 原版参考：`../mini-sglang`（commit `9a91cfa`）
