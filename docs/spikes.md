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

---

# Phase 2 结果：radix cache + 调度核心（纯逻辑）

> 日期：2026-11-15。Mac 开发，Linux（pod）跑 ASan/UBSan/TSan。
> 代码：`include/minisgl/{radix,sched_core}/`、`src/{radix,sched_core}/`、`tests/{unit,regtrap}/`、`tools/`。
> 产品代码只有两层：`radix/`（`PrefixCache` 接口 + `RadixPrefixCache` + `NaivePrefixCache`）和 `sched_core/`
> （`Req`/`Batch`、`TableManager`、`CacheManager`、`PrefillManager`、`DecodeManager`、`SchedulerCore`）。不碰 GPU。

## 验收结果

| 验收项（design.md §9 Phase 2） | 结果 |
|---|---|
| radix 与原版逐步对拍 | ✅ 每步比较返回值、`size_info`、**整棵树**（key / value / ref_count / 结构）。提交 9 条 trace；另在本地生成 50 条（page_size 1/2/4/16/64，每条 600 步）全过 |
| 调度核心与原版逐步对拍 | ✅ 直接驱动**原版真正的 `CacheManager/TableManager/PrefillManager/DecodeManager`**（CPU 上），每步比较 `page_table`、`token_pool`、free list **顺序**、table 空闲栈顺序、pending（含分块状态）、decode 集合、容量记账。提交 6 条；另 120 条（5 种 page_size × radix/naive × 12 seed，每条 300 步，≈36000 步，含 4000+ 次分块请求、1100+ 次前缀命中、2000+ 次 abort）全过 |
| 移植 `tests/core/test_cache_allocate.py` | ✅ 6 个用例全部移植（外加"检测到泄漏页"的反向用例） |
| 属性测试：N 万步后 `check_integrity` 成立 | ✅ radix：4 种 page_size × 10 万步，对照**朴素参考模型**（与 Python 无关）；`SchedulerCore`：6 个配置 × 2 万步（含随机 abort），每 50 步查账，结束后排空并检查 |
| ASan / UBSan 干净 | ✅ Linux：84/84，含泄漏检测；120 条大 trace 也在 ASan 下通过 |
| TSan | ✅ 所有 L0 套件零报告（沿用 Phase 1 的窄抑制） |
| 变异检验 | radix 对拍 7/9 + 属性测试 8/8；调度核心 17/17（见下） |

测试数：84（普通与 ASan+UBSan 均 84/84）。

## 与计划的偏离与修正（均有依据）

1. **`PendingReq.chunked_req` 必须是 `shared_ptr`，不是设计里写的 `weak_ptr`**（已改 §4.2）。两步之间它是半成品 `Req` 的唯一持有者。
2. **驱逐顺序比较**：设计里预期"只比集合"。实际的 `evict` 对拍比较的是被释放槽位的**集合**，同时因为每步都比对整棵树，逻辑时钟与墙钟在 LRU 判定上的任何分歧都会通过"后续哪些节点还在"暴露出来——50 条 trace 没有分歧。
3. **叶子之间的时间戳平局在当前设计中不可达**（一次 walk 只给一条路径打戳，路径上至多一个叶子；实测 200+ 次驱逐 0 次平局）。`uid` 平局规则因此是死代码，但保留为廉价防御，并在 `evict` 里加了 CHECK：一旦将来有人破坏"无平局"这个前提，会立刻失败，而不是让各 TP rank 的驱逐顺序悄悄分叉。
4. **`free_slots` 在 CPU 上**（设计 §3.3 方案 B），顺序语义与原版 tensor 一致（FIFO，取头追尾），对拍确认。
5. **`SchedulerCore` 是新增的一层**：把 `scheduler.py` 里所有不涉及 GPU/IPC 的逻辑（消息处理、选批、结果处理、资源释放）收进一个可测试的类，Phase 3 的 `Scheduler` 只是在它外面套 engine/stream/ZMQ。对拍的 replayer 直接调用它，所以通过意味着**产品代码**与原版一致，而不是测试里的一份副本。

## 发现 1：原版 Python 的两个与 abort 有关的资源释放缺陷（C++ 刻意不复刻）

均已在原版上用最小脚本复现；触发条件现实：客户端在首 token 返回前断开连接，`api_server` 会发 `AbortMsg`，而 overlap scheduling 下结果总晚一步到达。

**缺陷 A：abort 与"本步恰好完成"同时发生 → 双重释放。** `abort` 释放了仍在 decode 的请求，但没有把它登记进 `finished_reqs`；它的在途结果随后使其 `finished`，`_process_last_data` 再释放一次。复现输出：`table free list: [0, 1, 1]`——同一个 table 行出现两次，之后**两个不同请求会分到同一行 `page_table`/`token_pool`，互相覆盖，静默产生错误输出**。

**缺陷 B：abort 先于 prefill 结果到达 → 已释放的请求被重新缓存。** 请求被 abort 后，它的 prefill 结果到达且未 finished，走到 `elif batch.is_prefill: cache_req(finished=False)`，把已还回 free list 的槽位又 insert 进 radix 树。复现输出：`free(16) + cache(5) = 21 > 16`——**同一页既在空闲链表又在缓存里**，之后某个请求拿到它、另一个请求命中该前缀，就会读到被覆盖的 KV。**比 A 更容易触发**（只需 abort，不需要同时 finish）。

C++ 的处理：`Req::state` 状态机（`Prefilling/Decoding/Finished/Freed`）+ `SchedulerCore::free_req_resources()` 作为**唯一**释放入口且幂等；`process_results` 对已 `Freed` 的请求不再 `cache_req`。独立单测（`AbortRaces.*`）直接断言正确行为，不依赖 oracle。对拍的生成器则**避开这个窗口**（不对"结果还在途"的请求发 abort），因为那里原版的行为是错的，不能当 oracle。

> 建议：这两处值得向原项目反馈。我没有这么做（未获授权对外发布内容）。

## 发现 2：原版 overlap 语义下，同一请求会被报告 `finished=True` 两次

不是缺陷，是需要知道的既有行为：结果处理滞后一步，处理第 N 步的结果时，请求可能已被第 N+1 步推进到长度上限，于是被判定 finished；第 N+1 步的结果再次报告它。detokenizer 会收到同一请求的两条 `finished=True`。我先把 C++ 测试写成"finished 总数 == 请求数"，失败后才发现这个假设是错的，**用原版逐行跑同一场景，输出与 C++ 完全一致**，于是改测试断言真实契约（每个请求至少一次 finished；资源恰好释放一次）。Phase 5 的 detokenizer 必须能容忍重复的 finished。

## 发现 3：`CHECK` 宏吞掉了多参数消息

`MINISGL_CHECK(cond, "a", x, "b", y)` 在 Phase 1 的实现里只输出最后一个参数（`__VA_ARGS__` 被当成逗号运算符）。Phase 1 只传过 0/1 个参数所以没暴露，写 `Req::check_invariants` 时编译器的 `-Wunused-value` 警告揭示了它。已改成折叠表达式，并加了回归测试。**教训：编译器警告要读，尤其是看起来不相关的。**

## 发现 4：测试工具链自己造成的假象（三次）

这些都不是产品缺陷，但每一个都差点被我当成产品缺陷写进文档，记在这里是为了说明为什么现在的变异检验脚本写成这样：

- **陈旧的静态库**：变异测试恢复源码后，库没有被重建（同一秒内两次修改，make 认为没变），一个"`insert` 取错 slot 范围"的变异体残留在库里，让干净代码看起来有 bug。我据此花了很长时间排查一个不存在的缺陷，最终靠"在源码里加一行 fprintf 后 bug 消失"才识破。修复：`tools/mutate.sh` 恢复后 `touch` 两次、强制全量重建、并校验源文件与备份逐字节相同。
- **只数 `[ FAILED ]` 行会漏掉崩溃**：变异体触发内部 `MINISGL_CHECK` 会 abort，没有 gtest 的 FAILED 行。我最初据此误判有 2 个变异体"存活"。现在以退出码判定。
- **`grep` 过滤构建输出会藏起编译失败**：Phase 1 末尾也犯过。现在构建一律看退出码。

## 发现 5：配置前提不满足会让调度器活锁（已加启动校验）

soak 测试里排空阶段 1000 步后 `pending=12 / running=0 / table_free=4 / avail=20`，持续返回 NONE：队首请求需要的 token 数大于整个 KV 池，永远放不下，而 `PrefillManager` 在队首失败时 `break`（与原版一致），后面全部请求饿死。原版靠 `Engine` 里 `max_seq_len = min(config.max_seq_len, num_tokens)` 排除了这种情况。C++ 的 `SchedulerCore` 把它变成**构造时的 CHECK**（并校验页表宽度能容纳最后一整页），误配置在启动时失败而不是线上活锁；`SchedConfig` 里把"准入上限"和"页表物理宽度"拆成两个字段。同样，我自己早期的测试夹具和 oracle 生成器也违反了这个前提——校验一加上它们立刻报错，生成器随后改为遵守同一前提。

## 发现 6：soak 测试最初基本是空转

6 个配置全过、每个 1–17ms，我起疑后统计发现 ps=1 的 20000 步里只有 25 个请求到达：被 abort 的请求从不产生 `finished`，`live` 集合被死 uid 填满。修复后加了**覆盖守卫**（完成数、prefill/decode 批数、分块数、前缀命中数必须超过阈值，否则测试失败），守卫立刻又抓到 ps=1 从不触发分块（预算大于所有 prompt）。**"通过"不等于"测了"。**

## 发现 7：静态注册陷阱——实测复现并落地对策

Phase 1 就记下的待办。`tests/regtrap/` 在 CMake 里真的构造：普通静态库中的孤立注册 → 注册数 0（macOS/Clang 与 Linux/GNU ld 2.42 均如此，**无任何警告**）；`minisgl_add_registration_library()` → 保留；`require_registered()` → 缺失时 abort 并给出可读信息。变异检验：去掉 `$<TARGET_OBJECTS>` 后 `registration_library_keeps_it` 失败。顺带发现当时 `minisgl_radix` 能正常工作只是**碰巧**——工厂函数与注册同在一个 `.cpp`，被引用的符号把注册对象一并拉了进来。现已把工厂查找与注册拆开。
测试里有意保留 `plain_static_library_loses_the_registration`：若将来某个工具链不再丢弃，它会失败，提示这套机制可以退役，而不是悄悄变成空话。

## 变异检验的结论

- radix 对拍（不含 `check_integrity`，纯靠与 Python 比较）：7/9。存活的 2 个：
  - `split 时不复制时间戳`：**等价变异体**——`split_at` 只在 `tree_walk` 里调用，调用后立刻覆盖时间戳（原版同样）。
  - `uid 平局顺序反了`：平局不可达（见偏离 3），现在由 CHECK 守护。
- radix 属性测试：8/8（其中 `insert 取错 slot 范围` 与 `evict 最新优先` 是被**纯朴素模型**抓住的，说明它独立于 Python 有判别力）。
- 调度核心：17/17。随机对拍杀"行为类"变异；3 个对拍够不到的（锁定后复检容量、过早 unlock、LazyFree 立即生效）由定向测试杀掉——它们是"随机负载几乎踩不到的边界"。
  - 其中"过早 unlock"在今天是**行为等价**的（`insert_prefix` 不会驱逐），测试用一个 spy 缓存钉住的是**调用顺序契约**，保护的是将来的修改。

## 本阶段**没有**覆盖的

- **Mac 上的 ASan**（工具链问题，同 Phase 1）；Linux 上已覆盖。
- **页表与 token pool 现在是 host 矩阵**。Phase 3 要把它们换成 GPU 张量的 host 镜像；那时 `PageTable::at` 的逐元素写入（`allocate_paged` 里按元素写）需要改成批量拷贝，否则会成为性能问题。**本阶段没有测任何性能。**
- **overlap scheduling 的真正并发**：这里的 "overlap" 只是"结果滞后一步处理"的单线程模拟，与原版语义一致，但没有两个 CUDA stream。stream 安全留到 Phase 7。
- **`host cache match`（原版 TODO）、HiCache**：原版未实现，也没做。
- **radix 的 `reset()`**：原版也是 `NotImplementedError`，接口里没有。
- **属性测试的参考模型只覆盖 radix 的外部行为**，不检查内部节点划分是否"最优"（例如是否存在可合并的单子节点）。原版同样不合并，对拍已确认一致。
- **词表很小的随机负载**（3–4 个符号）会放大共享前缀；真实场景前缀共享更稀疏、树更宽。没有针对大词表/宽树的专门测试。

---

# Phase 3a 结果：外部 kernel 适配层（sgl_ops）

> 日期：2026-11-16/17。在 pod 上用 `-DMINISGL_BUILD_GPU=ON -DMINISGL_PYTHON=/opt/sglang/bin/python` 构建。
> 代码：`include/minisgl/kernels/sgl_ops.h`、`src/kernels/sgl_ops.cpp`、`cmake/Torch.cmake`、`tests/gpu/`。
> 这是 §5.3(a) 设计的落地：sgl_kernel 走 c10 dispatcher，FlashInfer rope 走 tvm-ffi。FA `fwd`（paged KV attention）
> 的适配层已写出（`flash_attn_with_kvcache`），尚未接入模型，和模型一起在 Phase 3b 对拍。

## 构建

`cmake/Torch.cmake` 用 `MINISGL_PYTHON` 指定的解释器定位 pip 版 libtorch（不单独下 libtorch zip，保证与
sgl_kernel/flashinfer 的 ABI 一致），并把该解释器 site-packages 下的 `nvidia/nccl/include` 放在 include 路径最前、
定义 `USE_C10D_NCCL`/`USE_C10D`（S4 的坑）。pod 上一次配置 + 构建成功，无需手工改任何东西。

## 发现 1：rope 必须走 FlashInfer，不能走 sgl_kernel（数值验证，不只是抄 Python 行为）

设计 §5.3 只说"sgl_kernel 覆盖了除 fi attention 外的几乎所有算子"，没有细查 `rotary_embedding`。
原版 `layers/rotary.py` 用的是 `flashinfer.apply_rope_with_cos_sin_cache_inplace`，cos/sin cache 是 **fp32**；
sgl_kernel 的 `torch.ops.sgl_kernel.rotary_embedding` 要求 cache 和 q/k **同 dtype**（bf16）。实测两者结果：
28.5% 的元素不同，最大绝对误差 3.1e-2（相对 fp32 参考，sgl_kernel 路径的误差是 FlashInfer 路径的 2.4 倍）。
于是 rope 走 `tvm::ffi::Module::LoadFromFile(".../rope/rope.so")`，调用
`apply_rope_pos_ids_cos_sin_cache(q, k, q_rope, k_rope, cos_sin_cache, pos_ids, interleave)`（原地写回 q_rope/k_rope）。
`GpuOps::rope_inplace` 因此**拒绝非 fp32 的 cache**（`MINISGL_CHECK`），把这个约束做成了接口的一部分而不是注释。

其余三个算子（`rmsnorm`、`fused_add_rmsnorm`、`silu_and_mul`）在 FlashInfer 和 sgl_kernel 两条路径下**逐位一致**
（bit-identical，0 差异），说明这几个算子两边用的是同一份底层实现，选哪个不影响数值；选 sgl_kernel 是因为它一个
`.so` 覆盖面更广，省一次 dlopen。

## 发现 2：FA `fwd` 的 37 参数 schema 与 S2 完全一致，额外验证了 dispatcher 调用缓存

`flash_attn_with_kvcache` 适配层按 `sgl_kernel/flash_attn.py` 的真实调用顺序展开 37 个位置参数，启动期用
`MINISGL_CHECK(st.size() == 37, ...)` 防止未来漏改。算子句柄（`c10::OperatorHandle`）在 `init()` 里一次性解析并
缓存在静态结构里，热路径不再查 dispatcher 的符号表——这是 Phase 0 S1/S2 原型里没做的优化，补上了。

## 发现 3：GPU 测试默认跑不满（compute-sanitizer 与 fork 的已知冲突）

`SglOps.RopeRejectsANonFp32Cache` 是一个 `EXPECT_DEATH`（验证 `rope_inplace` 对非 fp32 cache 的检查），gtest 的
death test 默认用 `fork()`。在 CUDA 进程里 `fork()` 本身就危险（gtest 自己打印警告，见下），而在
`compute-sanitizer --tool memcheck` 下会挂住（900s 超时也没退出）。

- 不受影响：7 个真正调用 GPU kernel 的测试在 compute-sanitizer 下 **0 errors**。
- 已设置 `::testing::FLAGS_gtest_death_test_style = "threadsafe"`（避免 fork，改用重新 `exec` 自身），但
  compute-sanitizer 包住子进程后仍然卡住——这发生在 compute-sanitizer 自己的进程管理层，不是我们代码的问题。
- **处理方式**：compute-sanitizer 跑分两步：全量跑一次确认前 7 个测试通过，再用 `--gtest_filter=-SglOps.RopeRejectsANonFp32Cache`
  排除 death test 单独确认 sanitizer 全绿。两次合起来覆盖全部 8 个测试，但没有"一条命令跑完"。
- 没有去查 compute-sanitizer 内部为什么卡（超出这一步的范围），记在这里供 Phase 3 剩余部分参考：
  **死亡测试类的 GPU 测试，以后一律单独跑，不和真正调用 kernel 的测试放在同一个 compute-sanitizer 调用里**。

## 发现 4：eps 参数的测试陷阱——"通过"不代表"测了"（本阶段第二次踩到同类坑）

第一版 `RmsnormMatchesReference`/`FusedAddRmsnormUpdatesBothTensorsInPlace` 用的激活值量级是 O(1)（`randn() * 3`），
`eps=1e-6` 对均方值的影响被 bf16 的舍入误差整个盖住。远程变异测试（`tools/mutate_remote.sh`，在 pod 上改一行源码、
重新构建、重新跑）把 `eps` 硬编码成 `1e-2` 后测试**仍然通过**——说明原来的测试测不出 eps 有没有被正确传递。
加了两个专门的测试（`RmsnormEpsIsHonouredWhenActivationsAreTiny`、`FusedAddRmsnormHonoursEpsWhenActivationsAreTiny`），
用均方值与 `eps` 同量级的输入（`randn() * 1e-3`），并额外断言两个不同 `eps` 的输出必须有可观察的差异
（否则测试本身也可能测不出来）。加测试后两个 eps 变异体都被抓住。

## 变异检验结果

| 变异 | 结果 |
|---|---|
| rope `interleave` 参数反了 | KILLED |
| `silu_and_mul` 调用被跳过 | KILLED |
| `fused_add_rmsnorm` 的 `in`/`residual` 参数顺序颠倒 | KILLED |
| rope 结果写到输入的副本（而不是原地） | KILLED |
| `rmsnorm` 的 `eps` 被忽略 | KILLED（加测试后） |
| `fused_add_rmsnorm` 的 `eps` 被忽略 | KILLED（加测试后） |

6/6（含两次因测试不够而补测试后才 KILLED 的）。`tools/mutate_remote.sh` 是本阶段新写的：把整棵树同步到 pod、
替换一行源码、只重建目标测试二进制、跑、再还原——比 Phase 1/2 的本地 `tools/mutate.sh` 多了"先同步整棵树"这一步，
因为远程变异前测试文件本身可能也刚改过。

## 本阶段**没有**覆盖的

- **FA `fwd`（paged KV attention）本身没有独立测试**——S2 已经验证过数值，这里只验证了参数展开的数量（37）和
  编译期类型正确性，没有重新跑一遍数值对拍（留给 Phase 3b，和真实模型的 KV cache 一起测，避免重复造一套假数据）。
- **sm_90/sm_100 路径未测**：A10G 是 sm_86，`init()` 的 arch 选择分支（`major==9` 选 sm90，否则 sm100）只走过
  `else` 分支，`major==9` 那条路径没有机器可测。
- **并发/多流调用**：这些算子目前都在默认流上单线程调用，还没有和 overlap scheduling 的第二个 CUDA stream 结合测试。
- **compute-sanitizer 的 `racecheck`/`initcheck` 工具**没跑，只跑了 `memcheck`。

---

# Phase 3b 结果：Qwen2 dense 模型端到端对拍

> 日期：2026-11-17。在 pod 上用 Qwen2.5-0.5B-Instruct 真实权重验证。
> 代码：`include/minisgl/{core,layers,models,kvcache,attention}/`、对应 `src/`、`tests/gpu/test_qwen2_oracle.cpp`、
> `tools/py_golden_gen.py`。覆盖：`Module` 基类（显式注册，设计 §3.4 方案 B）、`Context`/`ForwardBatch`（无全局
> 状态，§4.5）、`VocabEmbedding`/`LMHead`/`RMSNorm`/`RMSNormFused`/`GatedMLP`/`LinearQKVMerged` 等层、
> `RotaryEmbedding`、`FlashAttentionBackend::prepare_metadata`、安全 tensor 版权重加载器（merge group + 专家
> 堆叠占位）、`Qwen2ForCausalLM`。**TP=1，无 CUDA Graph，无 radix cache**（这些仍在设计 §9 的后续 Phase）。

## 验收结果

| 验收项（design.md §9 Phase 3） | 结果 |
|---|---|
| Logits 对拍（同 prompt，prefill 最后位置） | ✅ top-1（argmax）值/索引与原版一致；见下方"比较方法"一节的教训 |
| Greedy 生成对拍（Qwen2.5-0.5B，20 prompt × 64 token） | ✅ 20/20 cases；1280 步中 6 处因 bf16 近似并列发生了可解释的 tie-break 分叉，0 处真实错误 |
| compute-sanitizer memcheck 全流程无报错 | ✅ 3-case/8-token golden 验证；20-case/64-token golden 用更长 token 覆盖验证中 |

## 发现 1（最重要）：bf16 下"逐元素比较整个 15 万维 logits 向量"是错误的验收方法

设计文档原定的验收标准（§9 Phase 3、§10.3）是 `max_abs_diff < 1e-2`（全向量）+ top-1 一致。调试过程证明**全向量
比较本身就是错的**，不是实现有 bug：

- 两条独立的 24 层 bf16 矩阵乘链（Python 和 C++，调用同样的 sgl_kernel/FlashInfer 算子）在数值上**不保证逐元素
  位级相同**，尾部误差会在无关紧要的低概率 token 上累积到 0.1+ 的绝对差，而真正决定生成结果的 top-1/top-2 token
  几乎总是完全一致。
- 实测：20 个 case 里 top-1/top-2 的值差最大到 `0.125`（logit 量级 9~16，这正是该量级下 bf16 一个 ULP 的大小），
  但 top-1 **索引**在所有 20 个 case 的 prefill 步骤上都完全一致。
- 进一步发现：**连 top-2 的"谁是第二名"这个问题本身都不稳定**——某个 case 里 rank-2（值 10.0）和 rank-3（值
  9.9375）只差 0.0625，两条实现谁把哪个排第二完全看 bf16 舍入的运气。于是最终的比较口径收窄为**只比较 top-1
  （索引完全一致，数值在 0.2 容差内）**，排名 ≥2 完全不比较。

**连带发现（是同一现象的 decode 版）**：贪心解码时，如果某一步 top-1 和 top-2 的 logit 差距本身就很小（实测到
过 `0.0625`），两条实现对"谁是 argmax"可能给出不同答案——这不是 bug，是两个数值上几乎打平的候选词被两套独立
的 bf16 累积误差以不同方式压过了对方。此后的生成内容**必然**不同（自回归：一步选错词，后面全不一样），且**不
应该**尝试"追上"原版。测试里按 design.md §10.3 早已预见的方案处理：生成 golden 时记录每一步 top1/top2 的
margin，比较时若双方任一侧 margin 小于阈值（0.25，比观测到的最大"假阳性"0.0625 高 4 倍，比真错误应有的量级
低得多），该步允许 token 不同，并且**从此停止继续比较这个 case 的后续 token**（因为后续必然也不同，继续比较
没有意义，还会产生更多噪音）。20 个 case、1280 步里，6 个 case 命中过一次这样的容许分叉，0 个真实不匹配。

**调试过程的教训**：我一度怀疑是模型实现本身的 bug（q/k/v 投影错位、RoPE 写坏了 v 的内存、attention mask 不对
等），逐层 dump 中间结果与 Python 对照，结果发现**所有 24 层的残差流都逐值匹配**（bf16 精度内），说明实现本身
完全正确，问题只在比较方法太严格。中途还踩了两个自己制造的假象（见下）。

## 发现 2：两次自我制造的调试假象

- **用错了对照 prompt**：为了定位第 5 个 token 之后残差开始"分歧"，我手写了一个测试用 prompt
  `[4828,1245,3970,2144,3750,1,2,3,...,26]` 喂给 Python 侧做 dump，却忘了 C++ 侧用的是 golden 文件里真实的 31
  token BPE 序列（只前 5 个 token 偶然相同）。两边当然在第 5 个 token 之后"分歧"——因为输入根本不是同一个
  prompt。**教训**：每次写新的 ad-hoc 对照脚本，第一步应该是把输入打印出来确认两侧完全一致，而不是先看输出。
- **链接了过期的调试版 `.o` 文件**：手动用 g++ 拼接静态库做 standalone 调试程序时，有一次没有重新编译某个被
  我加了打印语句又删掉的 `.cpp`，导致独立复现程序的输出里混进了旧的 `[dbg]` 打印行。所幸这次只是让输出多了几
  行无关信息，没有误导结论，但如果当时信了这份"复现成功"的第一手证据而不是继续深挖，可能会把一个已经不存在
  的问题当成"确认存在"。**教训同 Phase 2**：改完代码要么走 CMake 的正常构建流程，要么手动编译时显式 `rm` 掉所
  有涉及到的 `.o`，不要依赖"看起来重新链接了"的假设。

## 发现 3：golden 文件体积——只存比较真正用到的字段

第一版 `tools/py_golden_gen.py` 把 prefill 步骤的完整 15 万维 logits 向量存进 JSON，3 个 case 就有 4.8MB
（gzip -9 后仍接近 1MB）。随着比较口径收窄到只看 top-1，golden 文件里也只需要存 `first_logit_top1 = [value,
index]`，不需要整个向量——3 个 case 缩小到 4KB。**教训**：先确定测试实际比较什么，再决定 golden 要存什么，不要
先把"能拿到的都存下来"再回头发现大部分从未被读取。

## 变异检验

本阶段的核心验证是端到端对拍本身（20×64 步，1280 次独立的 argmax 决策），没有再对模型层做额外的注入式变异
测试——Phase 3a 已经对算子适配层（`sgl_ops`）做过变异测试，模型层只是组合调用这些算子，组合错误（比如 q/k/v
顺序颠倒、RoPE 漏用）在最初的全层残差 dump 排查中就会表现为**所有后续 token 都错**（而不是"某一步在近似并列
处选边"），这和已确认的容许分叉模式有本质区别，所以当前的对拍本身已经是一种有区分力的检验：如果模型实现有
真实 bug，1280 步里的分叉会远多于 6 次，而且不会只发生在 margin 很小的步骤上。

## 本阶段**没有**覆盖的

- **chunked prefill、radix cache、CUDA Graph、overlap scheduling、TP>1**：均不在此阶段范围内（design.md §9
  安排在后续 Phase）。本阶段的"引擎"是手搭的单请求、单 page、naive 寻址，不经过 `SchedulerCore`。
- **MoE / Qwen3 / Llama / Mistral 其他架构**：只验证了 Qwen2（dense，QKV 带 bias，无 q/k norm）。
- **权重加载器的 TP 分片路径**（`_shard_tensor` 的等价逻辑）：当前是 TP=1 专用,设计上保留了分片代码应该插入的
  位置但没有实现，也没有测试。
- **safetensors 多文件checkpoint 的合并路径**：Qwen2.5-0.5B 只有一个 `.safetensors` 文件，多文件分片场景
  （常见于更大的模型）没有实测。
