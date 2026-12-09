# Lumenfold

*把单张 32 GB RTX 5090 打造成云端 SOTA 驱动的 1M 级高并发本地算力工作池。*

[English](README.md) | 简体中文

**Lumenfold** 是专为 **NVIDIA Blackwell（RTX 5090，`sm_120a`，CUDA 13.0+）** 与 **Qwen4（`qwen4exp`）混合注意力 MoE 模型**（`Qwen4-35B-A3B-NVFP4` 搭配 `RadixArk/Qwen4-35B-A3B-Dflash2`）打造的 C++/CUDA 专用推理引擎。

不同于通过关闭 `<think>`、锁死 `temperature=0`、静态 `-np` 切槽，或跨 PCIe 流式搬运权重去刷“单路极速榜”的路线，**Lumenfold 从第一天起围绕“个人桌面分布式生产力”构建**：在云端 SOTA 编排中枢调度下，把单张 32 GB RTX 5090 变成支持 **1–16 路动态并发** 的本地 Worker 节点——完整保留 **862K–932K tokens 纯显存 NVFP4 KV 池**（实测打通 **`512K` 单路无缓存长上下文**）、**36 GiB 锁页 DDR5 共享前缀/溢出层**，同时开启 **`--vision --offload-vision` 多模态、`<think>` 长思考、Tool Calling 与无损随机采样（`T > 0`）**。

- **架构深度剖析：** [为什么做 Lumenfold：脱离单路跑分的架构取舍（中文）](docs/architecture.zh-CN.md) · [Why Lumenfold Exists: Beyond Single-Stream Benchmarks (EN)](docs/architecture.md)

![脱离单路跑分陷阱：云端 SOTA 编排 + 本地 5090 分布式 Worker 池](docs/assets/distributed-worker-pool.zh-CN.svg)

> **项目渊源与适用范围**
> - **独立 Apache-2.0 衍生作品：** 基于 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，源起 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)）深度演进，并融合 [`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`gpillon/ignis`](https://github.com/gpillon/ignis) 的 MIT 算子与调度原语。与 Invergent SA 无隶属或背书关系，完整声明见 [`NOTICE`](NOTICE)。
> - **硬件与工具链限定：** 专门针对 **RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux / WSL2 + `qwen4exp`** 优化；明确不支持老架构（`sm_80`/`sm_89`）、CUDA 12.x（`ptxas` 12.8 缺少大于 48 KB 共享内存与 `sm_120a` 新特性支持）及原生 Windows 构建。

---

## 核心技术特性与 SM120 硬件优化

### 1. 纯显存高容量 NVFP4 KV 池与 DDR5 状态虚拟化
- **SM120 NVFP4 FlashAttention-2（`GPack=8` 紧过滤稀疏 Gather）+ FP8 QSA 索引器：** 全注意力 KV 页压至 `491,520 B`（每页 64 tokens）；在稀疏 Prefill 阶段保持 `GPack=8` 8:1 GQA head 共享并在 CTA 共享内存内流式过滤为 8-token 紧并集，搭配 85-split Blackwell 解码注意力与 `>32K` 两级 FP8 QSA 上界剪枝（`kPruneMinBlocks = 8192` + 剪枝感知基数截断）。
- **SM120 `W4Fp4` 默认预填充与精确派生平面核算：** 在 `sm_120a` 默认走 `W4Fp4` 预填充派生平面并精确核算显存占用，在常驻 `20.23 GiB` 权重外自动解析出 **`862,464` KV tokens**（`--max-num-batched-tokens 4096`）或 **`932,416` KV tokens**（`--max-num-batched-tokens 2048`），启动后仍余 **`~6.0–6.4 GiB` 显存缓冲**（全程 **0 抢占、0 扩容拒绝**）。
- **O(1) L1 驻留位图页池 + 温热 VMM 颗粒：** 用 24 KiB L1 驻留位图与增量弹性颗粒追踪取代 `194K+` 长度的空闲页线性扫描/排序，并保留 64 颗温热 VMM 颗粒与仅空闲态 `malloc_trim`，彻底消灭批内分配器与 WSL2 VMM 解除映射抖动。
- **36 GiB 锁页 DDR5 共享前缀与 `ActiveSpill`：** 同仓库/同系统规范在并发 Worker 间物理零拷贝复用（配合 `meet_held` 字节级 BPE 边界锚定），实测 **16K 共享前缀 TTFT 从 `869.33 ms` 骤降至 `47.06 ms`（提速 `18.5×`，完整命中 `16,320` tokens）**。

### 2. 榨干 RTX 5090 SM120 带宽与计算的内核栈
- **DFlash 特征抽头分档 `PrefillGraphFamily` + `W4Fp4` 预填充：** 覆盖稠密 `128..2048`、宽块 `4096` 以及 `32K/128K/256K` QSA 分档的全图化预填充，结合主干 `W4Fp4` 与共享专家 `AllowA8`，无缓存冷预填充实测高达 **`30,316 tok/s`（4K 峰值）**、**`26,147 tok/s`（8K）**、**`25,732–26,627 tok/s`（16K）**、**`24,070 tok/s`（32K）**、**`18,449–19,056 tok/s`（64K–71K）**、**`15,685 tok/s`（140K）**，4x 并发聚合预填充达 **`28,964 tok/s`**。
- **零重建 DFlash Graph 拓扑与全链路 SM120 PDL 融合核：** 将 `split_swa`、`chunked_target`、`qsa_sparse`、`qsa_pruned`、`bidir_wide_block`、`qsa_tile_iters` 编码进拓扑键（`1K..262K` 全程 **0 次 `cudaGraphExecUpdateFailure` 重建**）；组合 `w8_up_finish_small_t_kernel` MMA、`w8_vocab_pipelined_kernel`（`T=2..32` 原地 PDL 词表核）、单 CTA 融合 MoE Router、`kSparseMoeTrtllmMinTokens = 9` 拐点、64 分片 Split Top-K 与全链路 Blackwell PDL 发射重叠。
- **默认无损 `SuffixBatchTracker` + 自适应 DFlash2：** 设备端有界后缀自动机与 DFlash2 协同提议重复代码/结构化续写，由主模型 100% 无损验证（可设 `LUMENFOLD_SUFFIX_SPEC=0` 关闭；另支持 `LUMENFOLD_DFLASH_Q4=1` 可选 4-bit 草稿权重）。
- **无损随机采样（`T > 0` 不靠 `T=0` 刷分）：** 精确 Top-K 残差拒绝采样在 3 领域基准下，`T=0` 均值 **`358.75 tok/s`**，`T=0.6` 保持 **`348.77 tok/s`（保留 `97.2%` 贪心速度）**，`T=1.0` 仍稳在 **`338.21 tok/s`**。

### 3. 端到端全功能门禁验证
所有以下测试均在同时启用 **`--vision --offload-vision`**、**`--thinking-retention all`**、**`--enable-auto-tool-choice`**、**`--full-head-draft`** 与 **`--prefix-cache-host-gb 36`** 的生产完整形态下实跑测得。功能门禁验证了双语思考无重复崩坏（`repetition_ratio = 0.0`）、自动工具调用（`get_kv_budget` JSON 实参解析）、贪婪递推数学一致性（`math_exact_368 = True`）及视觉颜色方位识别。

---

## RTX 5090 实机无缓存基准测试（`cache=0`）

![RTX 5090 无缓存并发解码与长上下文预填充实测](docs/assets/concurrency-scaling.zh-CN.svg)

**实测环境：** 单张 **NVIDIA RTX 5090 32 GB**（`sm_120a`，`1,792 GB/s` GDDR7，驱动 `621.40`，**CUDA `13.0.88`**），WSL2 Ubuntu 24.04，78 GiB 系统内存；模型为 `Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2`（显存权重 `20.23 GiB`，锁页主机专家库 `20.50 GiB`）。除专门验证前缀命中外，全部测试均使用随机唯一无缓存请求（`cache=0`）。

### 满血生产配置端到端实测（`cache=0`，`1K` 到 `140K` 及 `2x–8x` 连续批处理）

以下全部数据采自线上满配进程（`--kv-capacity auto --elastic-kv --kv-admission ondemand --max-num-batched-tokens 4096 --vision --offload-vision --thinking-retention all --enable-auto-tool-choice --full-head-draft --spec-adaptive --prefix-cache-host-gb 36`，自动解析 **`862,464` 纯显存 KV tokens**，`0` 次 Graph 重建，`0` 次抢占）：

| 测试场景 | 输入 / 输出 Tokens | TTFT | 冷预填充吞吐 | 解码吞吐 | 延迟与备注 |
|---|---:|---:|---:|---:|---|
| **单路峰值（数学/结构化）** | `76` / `128–192` | `40.3 ms` | — | **`656.3 – 797.2 tok/s`** | `10.0–10.3 ms/rnd`（`6.7–8.0 tok/rnd`） |
| **单路 `PP 1K`（Python 代码）** | `1,097` / `128` | **`44.5 ms`** | **`24,661 tok/s`** | **`305.5 tok/s`** | `TPOT 3.27 ms`，`E2E 0.464 s` |
| **单路 `PP 4K`（Python 代码）** | `4,376` / `128` | **`170.7 ms`** | **`25,628 tok/s`** *（峰值 `30,316`）* | **`364.5 tok/s`** | `TPOT 2.74 ms`，`E2E 0.522 s` |
| **单路 `PP 8K`（Python 代码）** | `8,701` / `128` | **`332.8 ms`** | **`26,147 tok/s`** | **`354.1 tok/s`** | `TPOT 2.82 ms`，`E2E 0.694 s` |
| **单路 `PP 16K`（Python 代码）** | `17,628` / `128` | **`685.1 ms`** | **`25,732 tok/s`** *（最高 `26,627`）* | **`361.1 tok/s`** | `TPOT 2.77 ms`，`E2E 1.039 s` |
| **单路 `PP 32K`（Python 代码）** | `35,404` / `128` | **`1,470.9 ms`** | **`24,070 tok/s`** | **`372.2 tok/s`** | `TPOT 2.69 ms`，`E2E 1.815 s` |
| **单路 `PP 64K`（71K 代码）** | `70,956` / `128` | **`3,846.1 ms`** | **`18,449 tok/s`** *（最高 `19,056`）* | **`315.8 tok/s`** | `TPOT 3.17 ms`，`E2E 4.251 s` |
| **单路 `PP 128K`（140K 代码）** | `139,683` / `128` | **`8,905.5 ms`** | **`15,685 tok/s`** | **`255.6 tok/s`** | `TPOT 3.91 ms`，`E2E 9.406 s` |
| **连续批处理 `2x`** | `~1K × 2` / `128` | **`69.8 ms`** | **`25,686 – 27,756 tok/s`** | **`558.5 – 565.7 tok/s`** | `12.0 ms/rnd`，`E2E 0.529 s` |
| **连续批处理 `4x`** | `~1K × 4` / `128` | **`123.5 ms`** | **`28,964 tok/s`** | **`781.8 – 843.3 tok/s`** *（路和 `885.4`）* | `12.1–12.9 ms/rnd`，`E2E 0.779 s` |
| **连续批处理 `8x`** | `~1K × 8` / `128` | **`263.8 ms`** | **`27,114 tok/s`** | **`1,176.4 – 1,446.8 tok/s`** *（路和 `1,376.3`）* | `15.1–16.4 ms/rnd`，`E2E 1.136 s`，`0` 抢占 |
| **`host_tier` 共享前缀复用** | `16,363`（命中 `16,320`） | **热 `47.06 ms`** | 冷 `869.3 ms` → **热 `47.1 ms`** | — | **TTFT 提速 `18.5×`** |

### 工程定位取舍对照

| 引擎 / 路线 | 核心优势 | 32 GB 显存上的并发与上下文策略 | 适用场景 |
|---|---|---|---|
| **Lumenfold** | **1–16 路并发 @ 862K–932K NVFP4 纯显存池**、`30.3K` 预填充、日常 `305–372 tok/s`（峰值 `797 tok/s`）、8 路并发 **`1,176–1,447 tok/s`** | `ondemand` 动态 VMM 弹性池 + `36 GiB` DDR5 共享前缀（16K `47.1 ms` 命中） | Linux / WSL2 无头 API，服务云端 SOTA 编排的多 Agent 本地工作池 |
| **单路极限 / 内存卸载引擎** *（如 `Wallawalla47/Infernix`）* | 单路 Windows 极低步进延迟与内存/SSD 流式加载百 B 级模型 | 单对话优先或依赖内存/NVMe 卸载承载大于 32 GB 权重 | Windows 单人深度对话或单卡尝鲜超显存模型 |
| **静态多槽位引擎** *（如 `llama.cpp`, `Strata`）* | 模型生态极广，跨平台 CPU/GPU 通用性强 | `-np` 静态切分导致单路可用上下文随并发数线性缩水 | 无 RTX 5090 / Qwen4 深度定制需求的通用本地推理 |

---

## 构建、转换与启动

### 1. 环境依赖
- **NVIDIA Blackwell GPU（RTX 5090，`sm_120a`）** + **CUDA 13.0+** 驱动与工具链（`ptxas` 13.0+ 为 SM120 CUTLASS 4.6 块缩放内核与 >48 KB 静态共享内存所必需）。
- CMake 3.25+、Ninja 或 Make、C++20（`g++` 12+）、Rust/Cargo（构建 `llguidance`）、Python 3.11+。

### 2. 编译 `lumenfold-engine`
```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# 提示：CUTLASS SM120 模板并发编译每路 nvcc 约占 1.5–2 GB 内存；32–64 GB 主机建议使用 -j4..-j8。
```

### 3. 转换模型（`Qwen4-35B-A3B-NVFP4` + `DFlash2`）
```bash
PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.sinfer \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 4. 启动 OpenAI 兼容生产服务端
```bash
export LUMENFOLD_QWEN4_DFLASH_TAP=next
export LUMENFOLD_DFLASH_SAMPLED_DRAFTS=1
export LD_LIBRARY_PATH="$(pwd)/build:${LD_LIBRARY_PATH}"

./build/lumenfold-engine /path/to/qwen4-35b-dflash2.sinfer \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 5094 \
  --kv-cache-dtype nvfp4 \
  --kv-capacity auto \
  --elastic-kv \
  --kv-admission ondemand \
  --max-model-len auto \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --spec-max-lanes 8 \
  --spec dflash \
  --draft-tokens 7 \
  --spec-adaptive \
  --full-head-draft \
  --vision --offload-vision \
  --enable-prefix-caching \
  --prefix-cache-host-gb 36 \
  --enable-auto-tool-choice \
  --thinking-retention all
```
*（64 GB 内存主机建议设为 `--prefix-cache-host-gb 24` 或 `0`；若希望启用词表精简草稿头，可将 `--full-head-draft` 换为 `--lm-head-draft`；若希望牺牲 FP8 预填充加速换取近 1M 极限上下文，可额外设置 `LUMENFOLD_QWEN4_PREFILL_A16=1`。）*

### 5. 复现基准与单元测试
```bash
# 运行无缓存端到端延迟与并发脚本
python3 bench/benchmark.py http://127.0.0.1:5094/v1/chat/completions Qwen4-35B-A3B-NVFP4

# 编译并运行 CUDA 13 算子单元测试（RTX 5090 实机）
cmake -S csrc -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLUMENFOLD_CUDA_ARCHS=120a -DLUMENFOLD_SERVE_TESTS=ON
cmake --build build --target sinfer_gqa_attention_test sinfer_sparse_moe_test sinfer_causal_conv1d_silu_test sinfer_dflash2_test -j8
ctest --test-dir build --output-on-failure -R "sinfer_(gqa|causal_conv1d|gated_delta_net|dflash2|sparse_moe|linear_.*w8|linear_.*nvfp4)"
```

---

## 致谢与开源协议

本项目基于 **Apache License, Version 2.0** 开源 — 详情见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。

- **核心服务引擎与权重转换器源起：** [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0）
- **原始运行时上游归属：** [`Neroued/ninfer`](https://github.com/Neroued/ninfer)（Apache-2.0）与 SGLang 基数前缀缓存（Apache-2.0）
- **借鉴并适配的 MIT 内核与调度原语：** [`gpillon/ignis`](https://github.com/gpillon/ignis)（两阶段 Split Top-K）与 [`jesdga95/basalt`](https://github.com/jesdga95/basalt)（`meet_held` BPE 边界前缀锚定、突发准入守卫、PDL SASS 栅栏验证）
- **草稿模型架构与权重：** `RadixArk/Qwen4-35B-A3B-Dflash2`
