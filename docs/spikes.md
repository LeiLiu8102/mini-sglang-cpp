# Phase 0 Spike 结果

> 日期：2026-11-15。环境：pod `gpu-test`（内部 k8s 集群，4×A10G，sm_86），CUDA 13.0，
> torch 2.14.1+cu130（pip，cxx11abi=True），g++ 13.3，cmake 3.31。
> 所有 spike 源码在 `spikes/sN/`，都是一次性验证程序，**不是产品代码**，不会被后续阶段 include。
> 构建方式：`cmake -S . -B build -DCMAKE_PREFIX_PATH=<torch>/share/cmake`（S3/S4/S6 另需 `-DTVM_FFI_ROOT=` / `-DNCCL_INC=`）。

## 总表

| Spike | 结果 | 一句话结论 |
|---|---|---|
| S1 无 Python 进程 dlopen sgl_kernel + 调 rmsnorm | **PASS** | `RTLD_LAZY` 直接可用，不需要 stub；`RTLD_NOW` 才需要 |
| S2 FA3 `fwd` 在 sm_86 + paged KV decode | **PASS** | 数值正确（误差 2.2e-3）。`fa` 可作为 A10G 上的主线 backend |
| S3 FlashInfer tvm-ffi `plan`/`run` | **PASS** | 预编译的 sm80 模块在 sm_86 上可运行，误差 1.9e-3 |
| S4 c10d：TCPStore + ProcessGroupNCCL 4 进程 all-reduce | **PASS（有重大坑）** | 必须保证编译用的 `nccl.h` 与 libtorch 同版本，否则堆损坏；gloo 在 C++ 里不可用 |
| S5 FetchContent 构建全部第三方库 | **PASS** | 冷构建约 60s（48 核）；tokenizers-cpp 与 msgpack 有目标名冲突，需特殊处理 |
| S6 CUDA Graph 捕获含 NCCL all-reduce 的函数 | **PASS** | 4 卡 replay ×5 全部正确 |

结论：**设计里"决策 #1：不写 kernel、用现成库"在 A10G 环境下成立，不需要回来找你改决策。**

---

## S1：sgl_kernel 无 Python 加载

- 做法：纯 C++ 可执行文件，`dlopen(sgl_kernel/sm100/common_ops.abi3.so)`，用 `c10::Dispatcher::singleton().findSchema({"sgl_kernel::rmsnorm",""})` 取算子，`callBoxed` 调用，与 float32 参考实现对拍。
- 结果：
  - `RTLD_LAZY | RTLD_GLOBAL`：成功，max abs err = 1.9e-3（fp16 输出，通过）。
  - `RTLD_NOW`：**失败**，`undefined symbol: PyModule_Create2`。
  - `RTLD_NOW` + 在可执行文件里导出一个空桩 `extern "C" void* PyModule_Create2(void*,int)`（`-rdynamic`）：成功。
  - `sm90/common_ops.abi3.so` 同样可加载并通过（在 sm_86 上也能跑 rmsnorm；原因未深究，不要据此推断 sm90 目录下的其他算子也能在 sm_86 上跑）。
- 对设计的影响：
  - §5.3 的加载器统一用 `RTLD_LAZY`，**同时**在可执行文件里导出桩符号作为保险（两者都做，成本几乎为零，防止未来某个版本在 import 阶段就解析 Python 符号）。
  - 没有触发"嵌入 Python"的最坏预案。
- 未覆盖：只验证了 `rmsnorm`；其他算子（rope、topk_softmax、sampling）要等对应阶段逐个对拍。`RTLD_LAZY` 的风险是：若某个算子内部真的调用了 Python C-API，会在**调用时**才崩溃，而不是加载时。目前已验证的两个算子（rmsnorm、FA `fwd`）没有。

## S2：FA3 `fwd` @ sm_86

- 先用 Python 路径确认：`flash_attn_with_kvcache(..., ver=3)` 和 `ver=4` 在 A10G 上都得到与 SDPA 一致的结果（误差 1.95e-3）。所以**不是** kernel 不支持的问题。
- C++ 路径：加载 `flash_ops.abi3.so`，`findSchema("sgl_kernel::fwd")`，构造 boxed 参数栈，paged KV（shuffled page table，page_size=16，GQA 8/2，head_dim=128，batch=3，seqlen 37/100/256）。误差 2.2e-3，通过。
- **更正设计文档**：`fwd` 的 schema 实际是 **37 个参数**（不是之前写的 40）。已在文档中修正，并说明**运行时用 `schema().arguments().size()` 做断言**，这样版本变动会在启动时报错而不是静默传错参数。
- 对设计的影响：Phase 3 可以放心用 `fa`；不需要把 Phase 3/4 对调。

## S3：FlashInfer tvm-ffi

- 用 `tvm::ffi::Module::LoadFromFile` 加载 `flashinfer_jit_cache/providers/sm80/jit_cache/batch_decode_..._bf16_..._head_dim_qk_128_...so`。
- 参数顺序以 `flashinfer/decode.py` 的实际调用为准：
  - `plan` 共 **15 个**位置参数：`float_ws, int_ws, pinned_int_ws, indptr_host, batch, nqo, nkv, page_size, cuda_graph, window_left, logits_soft_cap, head_dim_qk, head_dim_vo, q_dtype_probe, kv_dtype_probe`，返回 `Array<int64_t>`（本例长度 10）。
  - `run` 共 **19 个**位置参数（见 `get_batch_decode_module`），注意最后两个是 `1/rope_scale`、`1/rope_theta`（wrapper 在内部取倒数）。
  - 这些顺序是 Python wrapper 的内部约定，**不是稳定 API** → 必须 pin `flashinfer-python==0.7.1` 并在适配层写对拍测试。
- 手工构造 `DLTensor` 即可，不需要 tvm-ffi 的 torch 集成；必须自己调用 `TVMFFIEnvSetStream` 让模块用 libtorch 当前 stream（否则默认 stream 会和 PyTorch stream 失去顺序）。
- 误差 1.9e-3，通过。
- 未覆盖：prefill（ragged/paged_run）、CUDA graph 模式下的 plan（`cuda_graph=true`）、`logits_soft_cap`/`window_left`。留到 Phase 4。

## S4：c10d 从 C++ 使用

- **PASS**：4 进程，`TCPStore`（rank 0 server）+ `ProcessGroupNCCL`，`allreduce` 结果正确。
- **重大坑（会静默堆损坏）**：第一次运行 rank 0 报 `malloc(): invalid size (unsorted)`，其余 rank 报 `Connection reset`。根因：
  1. 编译时 `#include <nccl.h>` 取到 `/usr/include/nccl.h`（2.28.3），而 libtorch 是按 pip 的 `nvidia/nccl`（2.30.7）构建的；`ProcessGroupNCCL::Options` 内含 `ncclConfig_t`，两个版本布局不同。
  2. 另需定义 `USE_C10D_NCCL`（和 `USE_C10D`），否则 `ProcessGroupNCCL.hpp` 整个被 `#ifdef` 掉。
  - 修复：`target_include_directories(... BEFORE PRIVATE <site-packages>/nvidia/nccl/include)` + 两个宏。修复后一次通过。
  - **写入设计**：§5.2 的 CMake 必须强制该 include 顺序，并在启动时断言 `NCCL_VERSION_CODE`（编译期）== `ncclGetVersion()`（运行期）。
- gloo：`torch.distributed.is_gloo_available()` 为 True（运行时库里有），但 C++ 的 `ProcessGroupGloo.hpp` 会 include `<gloo/algorithm.h>`，**pip wheel 不带 gloo 头文件**，直接编译失败。除非自己再拉一份 gloo 源码并保证与 libtorch 版本一致（风险比收益大）。
  - **决定**：§6.3 的 CpuComm 采用方案 (b)，基于 `c10d::TCPStore`，不用 `ProcessGroupGloo`。
- TCPStore 的 add 式 barrier：4 rank 平均 **142 µs/次**。scheduler 每个循环 iteration 需要一次 broadcast，这个量级相对 decode step（数 ms）可接受，但不是可忽略；Phase 8 要实测对 TPOT 的影响，必要时改成"仅在有消息时同步"的优化。
- 未覆盖：`TCPStore` 做 `broadcast_bytes` / `all_reduce_min` 的封装（原语已确认可用，封装留到 Phase 8）。

## S5：第三方依赖一次构建

- 在 pod 上 `FetchContent`：cppzmq v4.10.0、nlohmann/json v3.11.3、Drogon v1.9.14、tokenizers-cpp（main，需 cargo）、minja（main）。系统 apt 已有 libzmq3-dev、libssl-dev、uuid-dev、zlib1g-dev、libjsoncpp-dev，**无需额外安装**。
- 冷构建总耗时 **1 分钟**（48 核；user 9 分钟），374 个编译单元，最后可执行文件运行：zmq ipc push/pull 往返、msgpack 打包 `{"__type__":"UserMsg","uid":7}`、minja 渲染 chat 模板、Drogon `newAsyncStreamResponse` 可用、`tokenizers::Tokenizer::FromBlobJSON` 可链接。
- 遇到两个问题，都已解决：
  1. **minja 的 CMakeLists 在配置阶段执行 Python 测试脚本**（缺 `aiofiles` 导致配置失败）。minja 是纯头文件库 → 只 `FetchContent_Populate` 源码并加 include 目录，不 `add_subdirectory`。
  2. **tokenizers-cpp 内置了一份 `msgpack/` 子目录并 `add_subdirectory`，目标名 `msgpack-cxx` 与我们自己的冲突**。本 spike 的做法：我们不再单独 FetchContent msgpack，而是复用它内置的 header-only 副本。**这等于把 msgpack 版本交给了 tokenizers-cpp**。
     - 待决（Phase 1）：更稳妥的方案是不 `add_subdirectory(tokenizers_cpp)`，而是单独构建它的 Rust crate（`tokenizers-c`）并只编译 `huggingface_tokenizer.cc` 一个文件；这样 msgpack 版本由我们控制，也去掉用不到的 sentencepiece/RWKV。
- 未覆盖：Mac 上构建（Rust 没装）；L0 层本来就不依赖 tokenizers-cpp，所以不阻塞。

## S6：CUDA Graph 捕获 NCCL

- 4 进程，每个 rank 在一个 side stream 上：warmup 3 次（让 NCCL communicator 在同一 stream 上初始化）→ `at::cuda::CUDAGraph::capture_begin/end` 捕获 `{y = x*2; allreduce(y); y += 1}` → 往静态输入 buffer 写新数据后 `replay()` ×5，结果全部正确。
- 要点（写入设计 §6.4/§8）：
  - **warmup 必须在与捕获相同的 stream 上做**，使 NCCL communicator 在捕获之前就已建立；捕获期间不能触发 communicator 初始化。
  - 捕获期间照常调用 `work->wait()` 没有卡住（实测；机理我没有查源码确认）。
  - 销毁顺序：`graph.reset()` 先于 process group（与 §4.4 的规则一致）。
- 未覆盖：多个 batch size 的 graph 共享 memory pool（`capture_begin(pool)`）、与模型实际 TP 层的集成。留到 Phase 7/8。

---

## 对设计文档的修订清单

1. §0 表第 2 行、§5.3：fwd 参数数量 40 → 37，并要求运行时校验。
2. §5.3：加载器用 `RTLD_LAZY`，并导出 `PyModule_Create2` 桩作为保险。
3. §5.2：强制 pip NCCL 头目录在 include 路径最前，定义 `USE_C10D_NCCL`/`USE_C10D`，启动期校验 NCCL 版本一致。
4. §6.3：CpuComm 选方案 (b)（TCPStore），理由是 gloo 头文件缺失。
5. §5.4：tokenizers-cpp 与 msgpack 的冲突及推荐处理；minja 只 Populate。
6. §9 Phase 0：标记为已完成并指向本文档；§12 第 1 条已不再需要回答。
7. 附录 B：把"尚未实测"清单更新为本文档的"未覆盖"项。
