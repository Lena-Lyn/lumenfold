# Lumenfold

*把单张 32 GB RTX 5090 打造成云端 SOTA 驱动的 1M 级高并发本地算力工作池。*

[English](README.md) | 简体中文

**Lumenfold** 是专为 **NVIDIA Blackwell（RTX 5090，`sm_120a`，CUDA 13.0+）** 与 **Qwen4（`qwen4exp`）混合注意力 MoE 模型**（`Qwen4-35B-A3B-NVFP4` 搭配 `RadixArk/Qwen4-35B-A3B-Dflash2`）打造的 C++/CUDA 专用推理引擎。

不同于通过关闭 `<think>`、锁死 `temperature=0`、静态 `-np` 切槽，或跨 PCIe 流式搬运权重去刷“单路极速榜”的路线，**Lumenfold 从第一天起围绕“个人桌面分布式生产力”构建**：在云端 SOTA 编排中枢调度下，把单张 32 GB RTX 5090 变成支持 **1–16 路动态并发** 的本地 Worker 节点——完整保留 **805,952 tokens 纯显存 NVFP4 KV 池**（实测打通 **`512K` 单路无缓存长上下文**）、**36 GiB 锁页 DDR5 共享前缀/溢出层**，同时开启 **`--vision --offload-vision` 多模态、`<think>` 长思考、Tool Calling 与无损随机采样（`T > 0`）**。

- **架构深度剖析：** [为什么做 Lumenfold：脱离单路跑分的架构取舍（中文）](docs/architecture.zh-CN.md) · [Why Lumenfold Exists: Beyond Single-Stream Benchmarks (EN)](docs/architecture.md)

![脱离单路跑分陷阱：云端 SOTA 编排 + 本地 5090 分布式 Worker 池](docs/assets/distributed-worker-pool.zh-CN.svg)

> **项目渊源与适用范围**
> - **独立 Apache-2.0 衍生作品：** 基于 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，源起 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)）深度演进，并融合 [`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`gpillon/ignis`](https://github.com/gpillon/ignis) 的 MIT 算子与调度原语。与 Invergent SA 无隶属或背书关系，完整声明见 [`NOTICE`](NOTICE)。
> - **硬件与工具链限定：** 专门针对 **RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux / WSL2 + `qwen4exp`** 优化；明确不支持老架构（`sm_80`/`sm_89`）、CUDA 12.x（`ptxas` 12.8 缺少大于 48 KB 共享内存与 `sm_120a` 新特性支持）及原生 Windows 构建。

---

## 核心技术特性与 SM120 硬件优化

### 1. 纯显存高容量 NVFP4 KV 池与 DDR5 状态虚拟化
- **SM120 NVFP4 FlashAttention-2 + FP8 QSA 索引器：** 通过 8:1 GQA 共享、硬件 `e2m1x2` 内联反量化以及两级 Group-32 FP8 QSA 稀疏块筛选，将全注意力 KV 页大小从 `614,400 B` 压至 `491,520 B`（每页 64 tokens）。
- **精确派生平面显存核算（告别 3.4 GiB 虚高扣减）：** 纠正通用层对 `W8G32_F16S` 按 `1.5×` 盲目预估 `4,605 MiB` 的缺陷，实现 `qwen4exp` 主干预填充平面与 DFlash Context 精确计量（实测派生 W8FP8 仅占 `1,222 MiB`，`marlin = 0 MiB`）。在常驻 `20.23 GiB` 权重外，自动解析出 **`805,952` KV tokens**（`12,593` 页，`max_model_len = 780,281`），启动后仍余 **`6.17 GiB` 显存安全缓冲**（全程 `512K` 与 `8×` 压测 **0 抢占、0 扩容拒绝**）。*（如需以预填充速度换取极限近 1M 纯 KV 容量，可设 `LUMENFOLD_QWEN4_PREFILL_A16=1` 关闭 FP8 预填充派生。）*
- **60 MiB CUDA VMM 弹性平面 + 零静态割槽：** 将 GDN 线性注意力递推态与 DFlash2 局部缓冲隔离进 `60 MiB` CUDA VMM 按需颗粒；在 `--kv-admission ondemand` 下，`1–16` 路动态共享整个显存池。
- **36 GiB 锁页 DDR5 共享前缀与 `ActiveSpill`：** 同仓库/同系统规范在并发 Worker 间物理零拷贝复用（配合 `meet_held` 字节级 BPE 边界锚定），实测 **16K 共享前缀 TTFT 从 `869.33 ms` 骤降至 `47.06 ms`（提速 `18.5×`，完整命中 `16,320` tokens）**。

### 2. 榨干 RTX 5090 SM120 带宽与计算的内核栈
- **`AllowA8` 直写 W8FP8 / W4FP4 预填充（`w8a8_gemm_store` + Capture 安全）：** 对主干 `W8` 投影在 `T >= 32` 时直接走列主序直写 W8A8/FP8/FP4 内核，省去 BF16 中间落盘，无缓存冷预填充实测最高 **`22,318 tok/s`（4K）**、**`19,388 tok/s`（16K）**、**`15,620–15,674 tok/s`（31K–32K）**、**`12,730 tok/s`（64K）**。
- **MoE 宽度拐点、GDN PDL 与 CausalConv1d 修复：** 路由 NVFP4 MoE 在 `T <= 8`（单路 DFlash2）走 `W4A16` 避开 TRT-LLM 启动开销，在 `T >= 9` 自动切换 `TRT-LLM W4A4 PDL`；在 `causal_conv1d.cu` 改用 32 位无符号块索引数学消除 `sm_120a` 编译隐患，并在 GDN 递推/分块内核注入 CUDA 13 `PDL`（Programmatic Dependent Launch）实现 Graph 内流水重叠。
- **Q4 DFlash2 草稿核 + 零拷贝别名 + GPU `SuffixBatchTracker`：** 5 层 DFlash2 权重量化为 `q4_tile`（`context_key`/`context_value` 对 `query_key_value` 零拷贝别名复用），结合 32 分片 Split Top-K 与设备端 `SuffixBatchTracker` 周期性续写覆写（`--spec-adaptive --full-head-draft`）。
- **无损随机采样（`T > 0` 不靠 `T=0` 刷分）：** 精确 Top-K 残差拒绝采样在 3 领域基准下，`T=0` 均值 **`358.75 tok/s`**，`T=0.6` 保持 **`348.77 tok/s`（保留 `97.2%` 贪心速度）**，`T=1.0` 仍稳在 **`338.21 tok/s`**。

### 3. 端到端全功能门禁验证
所有以下测试均在同时启用 **`--vision --offload-vision`**、**`--thinking-retention all`**、**`--enable-auto-tool-choice`**、**`--full-head-draft`** 与 **`--prefix-cache-host-gb 36`** 的生产完整形态下实跑测得。功能门禁验证了双语思考无重复崩坏（`repetition_ratio = 0.0`）、自动工具调用（`get_kv_budget` JSON 实参解析）、贪婪递推数学一致性（`math_exact_368 = True`）及视觉颜色方位识别。

---

## RTX 5090 实机无缓存基准测试（`cache=0`）

![RTX 5090 无缓存并发解码与长上下文预填充实测](docs/assets/concurrency-scaling.zh-CN.svg)

**实测环境：** 单张 **NVIDIA RTX 5090 32 GB**（`sm_120a`，`1,792 GB/s` GDDR7，驱动 `621.40`，**CUDA `13.0.88`**），WSL2 Ubuntu 24.04，78 GiB 系统内存；模型为 `Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2`（显存权重 `20.23 GiB`，锁页主机专家库 `20.50 GiB`）。除专门验证前缀命中外，全部测试均使用随机唯一无缓存请求（`cache=0`）。

### 标准 `bench/benchmark.py` 实测汇总（全功能满配，`cache=0`）

| 测试项 | 输入 / 输出 Tokens | TTFT（冷预填充） | 解码吞吐 / 总耗时 | 备注 |
|---|---:|---:|---:|---|
| `1x_ZH_Chat_T0.6` | `90` / `600` | `56.7 ms` | **`240.8 tok/s`** | 中文全思考 + `T=0.6` |
| `1x_Python_Code_T0.6` | `79` / `1400` | `42.8 ms` | **`348.3 tok/s`** | Python 编码 + `T=0.6` |
| `1x_Math_Step_T0.6` | `123` / `600` | `41.0 ms` | **`457.5 tok/s`** | 分步数学推理 + `T=0.6` |
| `1x_Math_Step_T0` | `93` / `600` | `40.9 ms` | **`489.8 tok/s`** | 贪心 `T=0` |
| `1x_31K_Cold_Prefill` | `31,094` / `200` | `1,990.7 ms`（`15,619.7 tok/s`） | **`481.4 tok/s`** | 31K 无缓存冷启动 |
| `4x_Python_Code_T0.6` | `232` / `4400` | — | **`679.7 dec`**（e2e `671.7`，`6.55 s`） | 各路：`182.5 / 170.0 / 198.9 / 200.1` |
| `4x_MathStruct_T0` | `300` / `2800` | — | **`839.1 dec`**（e2e `821.4`，`3.41 s`） | 各路：`232.2 / 228.3 / 229.9 / 209.9` |

### 多并发扩展、长短混跑与 512K 长上下文阶梯（`cache=0`）

| 压测维度 | 负载规格 | 冷预填充吞吐 | 解码吞吐 | DFlash2 接受率与延迟详情 |
|---|---|---:|---:|---|
| **`4x2k_dec1024`**（`T=0.6`） | `~2K × 4`（共生 `4,096`） | — | **`746.0 tok/s`**（`6.18 s`） | `10.08 tok/round`，`avg_batch=3.79` |
| **`4x8k_dec512`**（`T=0.6`） | `~8K × 4`（共生 `2,048`） | — | **`670.2 tok/s`**（`4.77 s`） | `9.51 tok/round`，`avg_batch=3.84` |
| **`4x16k_dec512`**（`T=0.6`） | `~16K × 4`（共生 `2,048`） | — | **`641.5 tok/s`**（`7.08 s`） | `9.25 tok/round`，`avg_batch=3.80` |
| **`4x64k_dec256`**（`261K` 并发 KV） | `~64K × 4`（共生 `1,024`） | — | **`545.6 tok/s`**（`25.05 s`） | `8.95 tok/round`，**`0` 抢占** |
| **`8x2k_dec512`** | `~2K × 8`（共生 `4,096`） | — | **`1,152.3 tok/s`**（`4.78 s`） | `19.47 tok/round`，`avg_batch=6.87` |
| **`dflash_sampling`**（3 领域采样） | Math / Code / ZH | — | `T=0`: **`358.75`** · `T=0.6`: **`348.77`** · `T=1.0`: **`338.21`** | `T=0.6` 保持 **`97.2%`**；Math `T=1.0` 达 `471.86` |
| **`mixed` 长短混跑隔离** | `1×16K` 预填充 + `2×2K` 解码 | `10,774.4 tok/s` | 两路解码 `209.59 / 184.34 tok/s` | 解码 ITL：**p50 `13.4 ms` / p95 `47.72–49.27 ms`** |
| **`host_tier` 前缀复用** | `16,363` tokens（命中 `16,320`） | 冷 `869.33 ms` → **热 `47.06 ms`** | — | **TTFT 提速 `18.5×`**（跨干扰请求稳定复用） |
| **单路 `4K` / `16K` / `64K`** | `4,110` / `16,374` / `65,334` | **`22,318` / `19,388` / `12,730 tok/s`** | `254.9` / `266.9` / `218.7 tok/s` | TTFT：`184.2 ms` / `844.6 ms` / `5.13 s` |
| **单路 `128K` / `256K` / `512K`** | `130,836` / `261,939` / `522,053` | `9,504` / `7,260` / `5,131 tok/s` | `200.8` / `112.7` / **引擎 `180.8`**（客户端 `83.1`） | 512K 满跑时 KV 仅占 `66.8%`，余 **`2,311 MiB` 空闲** |

### 工程定位取舍对照

| 引擎 / 路线 | 核心优势 | 32 GB 显存上的并发与上下文策略 | 适用场景 |
|---|---|---|---|
| **Lumenfold** | **1–16 路并发 @ 806K NVFP4 纯显存池**、`T>0` 无损 DFlash2 + 视觉 + `<think>`、8 路并发 **`1,152 tok/s`** | `ondemand` 动态 VMM 弹性池 + `36 GiB` DDR5 共享前缀（16K `47.1 ms` 命中） | Linux / WSL2 无头 API，服务云端 SOTA 编排的多 Agent 本地工作池 |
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
