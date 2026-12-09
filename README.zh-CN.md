# Lumenfold

*把单张 32 GB RTX 5090 打造成云端 SOTA 驱动的 1M 级高并发本地算力工作池。*

[English](README.md) | 简体中文

**Lumenfold** 是专为 **NVIDIA Blackwell（RTX 5090，`sm_120a`，CUDA 13.0+）** 与 **Qwen4（`qwen4exp`）混合注意力 MoE 模型**（[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 搭配 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)）打造的 C++/CUDA 专用推理引擎。

不同于通过关闭 `<think>`、锁死 `temperature=0`、静态 `-np` 切槽，或跨 PCIe 流式搬运权重去刷“单路极速榜”的路线，**Lumenfold 从第一天起围绕“个人桌面分布式生产力”构建**：在云端 SOTA 编排中枢调度下，把单张 32 GB RTX 5090 变成支持 **1–16 路动态并发** 的本地 Worker 节点——完整保留 **862K–932K tokens 纯显存 NVFP4 KV 池**（实测打通 **`512K`（`523,342` tok）单路无缓存长上下文，跑完仍余 `2,570 MiB` 显存**）、**36 GiB 锁页 DDR5 共享前缀/溢出层**，同时开启 **`--vision --offload-vision` 多模态、`<think>` 长思考、Tool Calling 与无损随机采样（`T > 0`）**。

- **架构深度剖析：** [为什么做 Lumenfold：脱离单路跑分的架构取舍（中文）](docs/architecture.zh-CN.md) · [Why Lumenfold Exists: Beyond Single-Stream Benchmarks (EN)](docs/architecture.md)

![脱离单路跑分陷阱：云端 SOTA 编排 + 本地 5090 分布式 Worker 池](docs/assets/distributed-worker-pool.zh-CN.svg)

> **项目渊源与适用范围**
> - **独立 Apache-2.0 衍生作品：** 基于 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，源起 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)）深度演进，并融合 [`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`gpillon/ignis`](https://github.com/gpillon/ignis) 的 MIT 算子与调度原语。与 Invergent SA 无隶属或背书关系，完整声明见 [`NOTICE`](NOTICE)。
> - **硬件与工具链限定：** 专门针对 **RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux / WSL2 + `qwen4exp`** 优化；明确不支持老架构（`sm_80`/`sm_89`）、CUDA 12.x（`ptxas` 12.8 缺少大于 48 KB 共享内存与 `sm_120a` 新特性支持）及原生 Windows 构建。

---

## 核心技术特性与 SM120 硬件优化

### 1. 纯显存高容量 NVFP4 KV 池与 DDR5 状态虚拟化
- **SM120 NVFP4 FlashAttention-2（`GPack=8` 紧过滤稀疏 Gather）+ FP8 QSA 索引器：** 全注意力 KV 页压至 `491,520 B`（每页 64 tokens）；在稀疏 Prefill 阶段保持 `GPack=8` 8:1 GQA head 共享并在 CTA 共享内存内流式过滤为 8-token 紧并集，搭配 85-split Blackwell 解码注意力与 `>32K` 两级 FP8 QSA 上界剪枝（`kPruneMinBlocks = 8192` + 剪枝感知基数截断）。
- **SM120 `W4Fp4` 默认预填充与精确派生平面核算：** 在 `sm_120a` 默认走 `W4Fp4` 预填充派生平面并精确核算显存占用，在常驻 `20.23 GiB` 权重外自动解析出 **`862,464` KV tokens**（`--max-num-batched-tokens 4096`）或 **`932,416` KV tokens**（`--max-num-batched-tokens 2048`），启动后仍余 **`~6.01 GiB` 显存缓冲**（全程 **0 抢占、0 扩容拒绝**）。
- **O(1) L1 驻留位图页池 + 温热 VMM 颗粒：** 用 24 KiB L1 驻留位图与增量弹性颗粒追踪取代 `194K+` 长度的空闲页线性扫描/排序，并保留 64 颗温热 VMM 颗粒与仅空闲态 `malloc_trim`，彻底消灭批内分配器与 WSL2 VMM 解除映射抖动。
- **混合 GDN 2-Hit 自动共享前缀 + 36 GiB 锁页 DDR5：** 针对混合线性注意力（GDN）状态不可任意事后回退的物理约束，采用两步命中自动晋升（`shared_prefix_seen`）：首次请求记录 64-tok 页哈希，第二次同前缀请求在最长公共页边界自动捕获 GDN+KV 快照，第三次及后续并发请求全部零拷贝命中（配合 `meet_held` 字节级 BPE 边界锚定与 36 GiB 锁页 DDR5 `ActiveSpill`）。实测 **16K 共享前缀冷启动 `598.13 ms` → 穿插干扰后热命中 `47.85 ms`（TTFT 提速 `12.5×`，复用 `16,064` tokens）**。

### 2. 榨干 RTX 5090 SM120 带宽与计算的内核栈
- **DFlash 特征抽头分档 `PrefillGraphFamily` + `W4Fp4` 预填充：** 覆盖稠密 `128..2048`、宽块 `4096` 以及 `32K/128K/256K` QSA 分档的全图化预填充，结合主干 `W4Fp4` 与共享专家 `AllowA8`，无缓存冷预填充实测高达 **`29,922–30,316 tok/s`（4K）**、**`26,147–27,944 tok/s`（8K）**、**`24,758–26,627 tok/s`（16K）**、**`24,070–24,623 tok/s`（32K）**、**`18,449–19,056 tok/s`（64K）**、**`15,685–16,433 tok/s`（128K）**、**`7,453 tok/s`（512K）**，4x 并发聚合预填充达 **`26,804–28,964 tok/s`**。
- **零重建 DFlash Graph 拓扑与全链路 SM120 PDL 融合核：** 将 `split_swa`、`chunked_target`、`qsa_sparse`、`qsa_pruned`、`bidir_wide_block`、`qsa_tile_iters` 编码进拓扑键（`1K..262K` 全程 **0 次 `cudaGraphExecUpdateFailure` 重建**）；组合 `w8_up_finish_small_t_kernel` MMA、`w8_vocab_pipelined_kernel`（`T=2..32` 原地 PDL 词表核）、单 CTA 融合 MoE Router、`kSparseMoeTrtllmMinTokens = 9` 拐点、64 分片 Split Top-K 与全链路 Blackwell PDL 发射重叠。
- **默认无损 `SuffixBatchTracker` + 三段并发自适应 DFlash2：** 1–2 路锁死 `k=7`、3–8 路自适应 `{3,7}`、9+ 路自动切纯解码；设备端有界后缀自动机与 DFlash2 协同提议重复代码/结构化续写，由主模型 100% 无损验证（可设 `LUMENFOLD_SUFFIX_SPEC=0` 关闭；另支持 `LUMENFOLD_DFLASH_Q4=1` 可选 4-bit 草稿权重）。
- **无损随机采样（`T > 0` 不靠 `T=0` 刷分）：** 精确 Top-K 残差拒绝采样在 3 领域无缓存基准下，`T=0.0` 均值 **`389.4–420.0 tok/s`**，`T=0.6` 实测 **`327.5–378.3 tok/s`**（最高保留 **`97.1%`** 贪心速度），`T=1.0` 仍稳在 **`335.7–369.1 tok/s`**（`86–88%` 贪心速度）。

### 3. 端到端全功能门禁验证
所有以下测试均在同时启用 **`--vision --offload-vision`**、**`--thinking-retention all`**、**`--enable-auto-tool-choice`**、**`--full-head-draft`** 与 **`--prefix-cache-host-gb 36`** 的生产完整形态下实跑测得。功能门禁验证了双语思考无重复崩坏（`repetition_ratio = 0.0`）、自动工具调用（JSON 实参解析）、贪婪递推数学一致性及视觉颜色方位识别。

---

## RTX 5090 实机无缓存基准测试（`cache=0`）

![RTX 5090 无缓存并发解码与长上下文预填充实测](docs/assets/concurrency-scaling.zh-CN.svg)

**实测环境：** 单张 **NVIDIA RTX 5090 32 GB**（`sm_120a`，`1,792 GB/s` GDDR7，驱动 `621.40`，**CUDA `13.0.88`**），WSL2 Ubuntu 24.04，78 GiB 系统内存；模型为 `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`（显存权重 `20.23 GiB`，锁页主机专家库 `20.50 GiB`）。全部测试均由仓库自带 [`bench/benchmark.py`](bench/benchmark.py) 在同一版线上满配进程实跑采得（除专门测试 16K 前缀复用外，全部注入随机唯一 nonce 确保 `cache=0`）。

### 满血生产配置端到端实测（`1K` 到 `512K`、`2x–8x` 并发、采样与共享前缀）

启动参数：`--kv-capacity auto --elastic-kv --kv-admission ondemand --max-num-batched-tokens 4096 --vision --offload-vision --thinking-retention all --enable-auto-tool-choice --full-head-draft --spec-adaptive --prefix-cache-host-gb 36`（自动解析 **`862,464` 纯显存 KV tokens**，`6.01 GiB` 启动余量，`0` 次 Graph 重建，`0` 次抢占）：

| 测试场景 | 实际输入 / 输出 Tokens | TTFT | 冷预填充吞吐 | 解码吞吐 | 延迟与备注 |
|---|---:|---:|---:|---:|---|
| **单路峰值（数学/结构化）** | `76` / `192` | `40.3–56.5 ms` | — | **`589.9 – 797.2 tok/s`** | `TPOT 1.25–1.70 ms`，`E2E 0.380 s` |
| **单路 `PP 1K`（Python 代码）** | `1,068` / `128` | **`47.1 ms`** | **`22,695 tok/s`** *（最高 `24,661`）* | **`310.8 tok/s`** | `TPOT 3.22 ms`，`E2E 0.456 s` |
| **单路 `PP 4K`（Python 代码）** | `4,031` / `128` | **`134.7 ms`** | **`29,922 tok/s`** *（峰值 `30,316`）* | **`321.2 – 364.5 tok/s`** | `TPOT 2.74–3.11 ms`，`E2E 0.530 s` |
| **单路 `PP 8K`（Python 代码）** | `8,130` / `128` | **`290.9 ms`** | **`27,944 tok/s`** | **`297.4 – 354.1 tok/s`** | `TPOT 2.82–3.36 ms`，`E2E 0.718 s` |
| **单路 `PP 16K`（Python 代码）** | `16,450` / `128` | **`664.4 ms`** | **`24,758 – 26,627 tok/s`** | **`373.2 tok/s`** | `TPOT 2.68 ms`，`E2E 1.005 s` |
| **单路 `PP 32K`（Python 代码）** | `32,925` / `128` | **`1,337.2 ms`** | **`24,623 tok/s`** | **`326.2 – 372.2 tok/s`** | `TPOT 2.69–3.07 ms`，`E2E 1.727 s` |
| **单路 `PP 64K`（Python 代码）** | `66,010` / `128` | **`3,466.6 ms`** | **`19,042 tok/s`** | **`356.8 tok/s`** | `TPOT 2.80 ms`，`E2E 3.823 s` |
| **单路 `PP 128K`（Python 代码）** | `133,107` / `128` | **`8,100.0 ms`** | **`16,433 tok/s`** | **`216.2 – 255.6 tok/s`** | `TPOT 3.91–4.62 ms`，`E2E 8.687 s` |
| **单路 `PP 512K`（极限压测）** | `523,342` / `64` | **`70.22 s`** | **`7,453 tok/s`** | **`207.4 tok/s`** | `E2E 70.52 s`，跑完仍余 **`2,570 MiB`** 显存 |
| **连续批处理 `2x`** | `~1K × 2` / `128` | **`108.8 ms`** | **`12,570 – 27,756 tok/s`** | **`558.5 – 624.6 tok/s`** | `E2E 0.580 s` |
| **连续批处理 `4x`** | `~1K–2K × 4` / `128` | **`123.5–327.1 ms`** | **`26,804 – 28,964 tok/s`** | **`850.3 – 1,057.7 tok/s`** | 路和 `900.7–1,093.5 tok/s`，`E2E 0.812–0.945 s` |
| **连续批处理 `8x`** | `~1K–2K × 8` / `128` | **`263.8–657.8 ms`** | **`26,682 – 27,114 tok/s`** | **`1,292.5 – 1,446.8 tok/s`** | 路和 `1,401.2–1,462.6 tok/s`，`0` 抢占 |
| **无损随机采样（3 领域均值）** | `cache=0` | — | — | `T=0`: **`389–420`** · `T=0.6`: **`328–378`** · `T=1.0`: **`336–369`** | `T=0.6` 最高保住 **`97.1%`** 贪心速度 |
| **`16K` 共享前缀复用（2-Hit）** | `16,144`（命中 `16,064`） | **冷 `598.1 ms` → 热 `47.85 ms`** | 冷 `26,994 tok/s` → 热零拷贝 | — | **TTFT 提速 `12.5×`**（穿插干扰后依然完整命中） |

### 工程定位取舍对照

| 引擎 / 路线 | 核心优势 | 32 GB 显存上的并发与上下文策略 | 适用场景 |
|---|---|---|---|
| **Lumenfold** | **1–16 路并发 @ 862K–932K NVFP4 纯显存池**、`30.3K` 预填充、日常 `297–373 tok/s`（峰值 `797 tok/s`）、`512K` 稳跑 `207 tok/s`、8 路并发 **`1,292–1,447 tok/s`** | `ondemand` 动态 VMM 弹性池 + 2-Hit 共享前缀（16K `47.9 ms` 命中）+ `36 GiB` DDR5 溢出层 | Linux / WSL2 无头 API，服务云端 SOTA 编排的多 Agent 本地工作池 |
| **单路极限 / 内存卸载引擎** *（如 `Wallawalla47/Infernix`）* | 单路 Windows 极低步进延迟与内存/SSD 流式加载百 B 级模型 | 单对话优先或依赖内存/NVMe 卸载承载大于 32 GB 权重 | Windows 单人深度对话或单卡尝鲜超显存模型 |
| **静态多槽位引擎** *（如 `llama.cpp`, `Strata`）* | 模型生态极广，跨平台 CPU/GPU 通用性强 | `-np` 静态切分导致单路可用上下文随并发数线性缩水 | 无 RTX 5090 / Qwen4 深度定制需求的通用本地推理 |

---

## 构建、转换与启动

### 1. 环境依赖
- **NVIDIA Blackwell GPU（RTX 5090，`sm_120a`）** + **CUDA 13.0+** 驱动与工具链（`ptxas` 13.0+ 为 SM120 CUTLASS 4.6 块缩放内核与 >48 KB 静态共享内存所必需）。
- **基础编译工具与系统开发包（Ubuntu 24.04 / WSL2）：**
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    build-essential cmake ninja-build git pkg-config \
    libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev
  ```
  *（另需 CMake `>= 3.25`、`g++ >= 12`、Rust/Cargo（用于构建锁定的 `llguidance`）、Python `>= 3.11`；若不需要视觉与媒体解码，可在 CMake 中传 `-DSINFER_ENABLE_FFMPEG=OFF`。）*
- **模型权重下载（HuggingFace）：**
  - 主模型：[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
  - 投机草稿头：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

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
pip install -r requirements-convert.txt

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

### 5. 一键复现全套基准与单元测试
```bash
# 零外部依赖复现 1K..128K 扫频 + 2x/4x/8x 并发 + 随机采样 + 16K 共享前缀（加 --include-512k 附跑 512K 压测）
python3 bench/benchmark.py http://127.0.0.1:5094/v1/chat/completions Qwen4-35B-A3B-NVFP4 --include-512k

# 可选：编译并运行 CUDA 13 算子单元测试（RTX 5090 实机）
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
- **模型与草稿权重：** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 与 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
