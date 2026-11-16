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

---

# Phase 1 结果：L0 基础设施 + 消息 + IPC

> 日期：2026-11-15。Mac（Apple clang 15，CMake 4.1）上开发，Linux（pod，g++ 13.3）上做 ASan/UBSan/TSan。
> 代码：`include/minisgl/{common,message,ipc}/`、`src/{common,message,ipc}/`、`tests/`、`tools/`。

## 验收结果

| 验收项 | 结果 |
|---|---|
| 序列化往返：全部消息类型 × （空 / 大 / 中文 / emoji / 嵌套 Batch） | ✅ 37 个单测全过 |
| **与 Python 原版逐字节一致**（18 个 golden 用例，由原版 `serialize_type`+`msgpack` 生成） | ✅ C++ 解码 Python 字节后重新编码，**字节完全相同** |
| **Python ↔ C++ 真实 ZMQ ipc 回环**（原版 Python 进程 → C++ → Python，6 种消息含 200KB tensor、嵌套 Batch） | ✅ 6/6 |
| PUSH/PULL、PUB/SUB 封装多线程压测 | ✅ Mac；Linux 普通构建 ×10、ASan+UBSan ×5、TSan ×8 全过 |
| TSan 对**项目自有状态**零报告 | ✅（见下文：11 个报告全部是未插桩的 libzmq 内部，已窄抑制，并做了变异检验） |

测试命令：`cmake -S . -B build && cmake --build build && ctest --test-dir build`；
互通：`<原版repo>/.venv/bin/python tests/interop/test_python_cpp_ipc.py <原版repo> build/src/ipc_echo`；
golden 重新生成：`tools/gen_golden.py`（只 import 原版，不修改它）。

## 发现 1：msgpack-c 的 `pack_double` 会把 `1.0` 编成整数 `0x01`

- 现象：往返测试全过，但与 Python golden **逐字节对拍失败**：`temperature=0.0`、`top_p=1.0` 被编成 `0x00`/`0x01`，Python 编的是 `0xcb`+8 字节。
- 原因：msgpack-c 的 `packer::pack_double` 对"整数值的 double"做了刻意的空间优化（读源码确认）；Python 的 `msgpack` 不这么做。
- 影响：字节不一致，且对严格区分 int/float 的对端会读出错误类型。
- 修复：`codec::pack_float64` 手写 `0xcb` + 大端 8 字节；`Packer` 做了一层薄包装以便写原始字节。
- 教训：**只做往返测试是看不出这个问题的**（编码和解码用的是同一个"错误"），必须有对原版的字节级 golden。

## 发现 2：类型名必须是裸类名

- 现象：golden 解码全部报 `unknown __type__ 'ExitMsg'`。
- 原因：字段表宏用 `#T` 取名，得到的是 `minisgl::ExitMsg`，线上必须是 Python 的 `cls.__name__`。
- 修复：`MINISGL_FIELDS(T, "Name", ...)` 显式传线名。往返测试同样发现不了（两端用同一个错名）。

## 发现 3：`ipc://` 发送端关闭时，对端未读积压会被丢弃 —— **原版 Python 同样如此**

这是本阶段最重要的发现，过程曲折，记录如下（包括我中途下错的两个结论）。

**现象**：Mac 上 4 个 producer 各发 2000 条再关闭，Linux 上稳定只收到 4687/8000，而且每个 producer 丢的恰好是各自的**尾部**。

**排查**（每一步都用实验，不是推理）：
1. 单 producer 也丢（N=2000 收 1180，N≤1000 不丢）→ 与多线程无关，与 ~1000 的 HWM 有关。
2. 发送端 `close()` 前 sleep 1s 就不丢 → 丢失发生在关闭时。
3. 纯 libzmq 最小复现（不含项目代码）同样丢；`tcp://`、`inproc://` 不丢，**只有 `ipc://` 丢**。
4. ❌ **错误结论 A**：「linger 不够」。把 linger 调到 20 秒，数字纹丝不动（4687）。推翻。
5. ❌ **错误结论 B**：「`zmq_poll` 漏报，把消费者改成 `RCVTIMEO+recv` 就不丢了」。实验里改完确实不丢，但我随后发现 poll 返回 0 后立即做非阻塞 `recv` 也拿不到消息，说明不是 poll 漏报；改成 `RCVTIMEO` 只是让消费者更快、侥幸赢了与关闭的竞争。推翻。
6. 给 `RCVTIMEO` 版消费者每条加 20µs 延迟 → 同样丢。丢失量只取决于"消费者追不追得上"。
7. **pyzmq 对照**：之前我拿 pyzmq 发 10 万条"零丢失"做对比，但 Python 发送本身慢（GIL），消费者始终追得上，从未触及 HWM，所以那个对比无效。让消费者稍慢后，**pyzmq 同样丢**（N=5000 收 4133；`close()+ctx.term()`，默认 linger=-1）。

**结论（第一版，后被修正，见下）**：libzmq 4.3.5 的 ipc 传输上，发送方关闭时，对端 pipe 里超出 HWM 缓冲的未读数据会被丢弃，**与 linger 取值无关**。不是项目 bug，原版 Python 也有。

**修正（提交前做全新目录验证时发现）**：上面的“与 linger 无关”**说过头了**。我把 `kCloseLingerMs` 改成 0 之后，之前通过的 Python↔C++ 互通测试稳定失败（`ipc_echo` 发完最后一条 200KB 消息立刻退出）。实验（接收方活跃读取，排除积压）：

| linger | 200KB | 4MB | 32MB |
|---|---|---|---|
| 0 | 3/3 丢 | 3/3 丢 | 3/3 丢 |
| 50ms / 100ms / 500ms | 全送达 | 全送达 | 全送达 |

所以实际有**两种互相独立的丢失机制**：
1. **本进程里还没交给传输层的数据**（发送后立即 close/退出）：linger=0 必丢，≥50ms 即可。
2. **接收方未读积压**（发送方关闭时对端有超 HWM 的积压）：与 linger 无关（20 秒、`-1` 都不行）。
我最初只观察到第 2 种就概括成了“与 linger 无关”，并因此把 linger 设成 0、删掉了原本方向正确的回归测试。现已纠正：linger 取 **1000ms**（有界；比实测有效的最小值 50ms 大 20 倍；不用 `-1` 以免对端消失时进程退出被挂死），并恢复回归测试 `MessageQueuedRightBeforeDestructionIsDelivered`。
- 这个错误是靠“提交前在全新目录重跑全部验证”发现的；单测套件当时并没有覆盖它（单测 37/37 一直是绿的）。

**对项目的影响与处理**：
- 长生命周期 socket（进程存活期间一直开着）不受影响，这是本项目的常规用法。
- 受影响的是**退出路径**：scheduler 退出前最后几条消息不保证送达。已写进设计 §8 规则 1 和 `queue.h` 的契约注释：需要必达的消息必须应用层 drain/ack 后才销毁发送方。
- `kCloseLingerMs` 取 1000ms（有界），详见上面的修正。
- 测试：stress 测试改为 producer 等消费者收完再关（正确用法）；新增 `DrainBeforeCloseDeliversEverythingBeyondHwm`（20000 条 ≫ HWM，验证 drain 契约）。**故意不写"未 drain 就关闭会丢"的断言**，因为丢多少依赖时序。
- 回归测试 `MessageQueuedRightBeforeDestructionIsDelivered` 覆盖机制 1（见上面的修正）；机制 2 故意不写“会丢”的断言，因为丢多少依赖时序，只测 drain 契约。

## 发现 4：平台相关的工具链问题（非项目代码）

- **macOS 上 ASan 不可用**：本机 Apple clang 15，连 `puts("hi")` 编译出的 ASan 程序都启动即崩（`asan_init_is_running` 断言）。UBSan 正常。→ Mac 只跑 UBSan，ASan/TSan 放 pod。
- **Linux 上 TSan 启动失败**（`unexpected memory mapping`）：内核 ASLR 位数与 gcc 的 TSan 运行时不兼容。用 `setarch -R` 只对该进程关闭 ASLR，**不修改共享 pod 的 sysctl**。同时 `gtest_discover_tests` 改为 `PRE_TEST` 模式，避免构建期运行二进制。
- **CMake 4.x** 拒绝 libzmq 4.3.5 的旧 `cmake_minimum_required`：对依赖设置 `CMAKE_POLICY_VERSION_MINIMUM=3.5`（只影响依赖，我们自己要求 3.27）。`FetchContent_Populate` 已弃用，改为 `SOURCE_SUBDIR` 指向不存在目录的"只下载"手法。

## TSan 结果的解读

系统 libzmq 没有 TSan 插桩，TSan 看不到它内部（lock-free ypipe + 原子操作）建立的 happens-before，所以报 11 个 race。逐个检查：**每一个的两个访问点都在 libzmq 内部或是对 libzmq 缓冲的读写（`recv_raw` 的 `std::string` 拷贝 vs. IO 线程的写入），没有一个涉及项目自有的共享状态**（`seen/received/done` 等都是 atomic，没出现在任何报告里）。

处理：`tests/tsan.supp` 只压制 `race:libzmq.so`。**变异检验**：故意写一个两线程自增普通 int 的程序，带着这份抑制仍被 TSan 抓到（`racy.cpp:8`）。所以"抑制后零报告"是有效结论，而不是把 TSan 关掉了。

## 本阶段**没有**覆盖的

- **Mac 上的 ASan**（工具链问题，见上）。Linux 上的 ASan+UBSan 已覆盖。
- **PUB/SUB 慢加入者**：测试里用"探测直到收到"规避；生产里靠"所有 rank ready 后才对外 ack"的顺序保证（设计 §6.2/6.3），Phase 5/8 才能真正验证。
- **`Registry` 在静态库中被链接器丢弃**的陷阱：目前只有测试里的注册，未覆盖"带注册的 .cpp 在 `.a` 里"的场景，留到有第一个真实注册项（Phase 3/4）时用启动断言验证。
- **性能**：没有测编码/解码吞吐。200KB tensor 往返正常，但没有基准。
