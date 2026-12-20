# Lumenfold

**零 Python 依赖的 C++20 / CUDA 20 通用弹性本地推理引擎 —— 将消费级与工作站 GPU（`sm_120a` Blackwell、`sm_90a` Hopper、`sm_89` Ada）打造成面向云端 SOTA 编排器的极限性能本地算力节点。**

[English](README.md) | **简体中文** · **实测基准提交：** `4c5f48f` *（三级缓存全量修复复核至 `171d83a`）*

- **深度文档：** [Architecture (EN)](docs/architecture.md) · [架构设计 (ZH)](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

![云端 SOTA 编排器与本地弹性 GPU 算力节点（苦涩的教训架构）](docs/assets/distributed-worker-pool.zh-CN.svg)

---

## 1. 为什么构建 Lumenfold

传统本地推理栈迫使开发者二选一：要么只优化单路对话让 DDR5 与 NVMe 闲置，要么静态切分显存槽位把上下文上限腰斩，一旦负载从单路深思考切换为多 Agent 突发并发就必须重启进程。

Lumenfold 将 GPU 显存、锁页 DDR5 与 `O_DIRECT` NVMe 统一为**一套零保底弹性算力池**，并通过物理隔离的 HTTP 控制面将 100% 调度策略权交还给上层云端 SOTA 编排器或人类客户端：

1. **零保底弹性 CUDA VMM（`--max-num-seqs auto`，`floor_slots = 0`）**：基于 CUDA 驱动层 VMM（`cuMemMap`/`cuMemUnmap`）暴露 **`128` 个虚拟槽位**，空闲时不预扣任何单槽显存。同一进程无缝从单路 `1M` 深思考伸缩至 `C=32` 异构突发 —— **零重启、零抢占**。
2. **原生 `1M` 纯显存上下文（`--max-model-len auto`，`YaRN = OFF`）**：逻辑上下文严格锁定原生 **`1,048,576` tokens**（`yarn_enabled = false`、`rope_scaling_factor = 1.0`），底层由 64-token 分页 `NVFP4`/`FP8`/`INT8`/`BF16` KV 池承载，零静态切分、零静默 RoPE 拉伸。
3. **单路屋顶线 + 多路 Tensor Core 吞吐兼得**：融合 Blackwell `sm_120a` TMA Split-K `W4A16` 小批窗口 GEMM（`T ∈ [2, 16]`）与原生 `W4A4` FP4×FP4 派发（`T >= 17`）、`UniformPages` 64-key 均衡切分、树状 `DFlash-2` 与 Blackwell PDL —— 同进程兼得单路 **`330–872 tok/s`** 与 `C=32` 解码窗口 **`2,870 tok/s`**。
4. **三级前缀缓存与显式会话体系（`VRAM / DDR5 / NVMe`）**：活跃算子仅直读 L1 显存（64-token Radix 树、2-hit 晋升、SHA-256 链式键）。具名 `session_id` 会话驻留显存后**绝不隐式驱逐**；编排器可显式 `park`/`thaw` 至锁页 DDR5（`HostKvPool`）或 `4 KiB` 对齐 `O_DIRECT` NVMe（`FileKvStore`、`SGK2`、双 `xxHash64`），也可 `DELETE` 短会话、靠 **`15K–27K tok/s`** 冷预填充瞬间重算。
5. **物理隔离“苦涩的教训”控制面（`--control-port`）**：在独立端口与 16 线程池暴露 **11 个 `/v1/control/*` 原语与 `/health`**（混跑峰值轮询 **`p95 = 0.68 ms`**）。引擎只提供 27 项精确物理遥测与确定性原语，100% 调度策略归外部编排器。
6. **通用多家族、多协议二进制**：单一零 Python 引擎（`lumenfold-engine` + `liblumenfold.so`，附 `lumenfold-cli`、`lumenfold-embed`）原生编译 **15 个生成家族** + **2 个嵌入模型**，支持 **OpenAI**（`/v1/chat/completions`、`/v1/responses`、`/v1/completions`、`/tokenize`）、**Anthropic**（`/v1/messages`、`/v1/messages/count_tokens`）、**Embeddings**（`/v1/embeddings`）与 **多模态视觉**（`--offload-vision`、`--vision-fp8`、`VisionOutputCache`、singleflight），内置 7 种工具解析器、思考保留与可选单趟融合 FP32 方向消融。

![Lumenfold 通用引擎架构](docs/assets/architecture.svg)

---

## 2. 通用模型矩阵（15 个生成家族 + 2 个嵌入模型）

全部 **15** 个 `serve_t_*` 家族均编译进单一 `lumenfold-engine`（`csrc/src/serve/targets/registry.cpp`），同时支持单卡与多卡流水线并行。

![全部 15 个编译模型家族矩阵](docs/assets/model-matrix.svg)

| # | Target Key | 代表模型 | 架构 | 视觉 | 投机解码 | 权重格式 |
|---:|---|---|---|---|---|---|
| 1 | `muse_glimmer` | `Muse-Glimmer-1.5-30B` *(旗舰)* | 52L 稠密（39 SWA `2K` + 13 全局），原生 `1M`，FP32 消融 | 支持（`--offload-vision`） | DFlash-2（`5L`, `k<=15`） | `nvfp4-mixed`, `groupwise-int` |
| 2 | `qwen4exp` | `Qwen4-35B-A3B` *(旗舰)* | 40L MoE（30 GDN + 10 QSA），256E top-8 + shared，4 流 HC，PLE | 支持（`--vision-fp8`） | DFlash-2（`5L`，`k<=7`）/ MTP（`1L`） | `routed-nvfp4-hc-v1`, `w8-hc-v1` |
| 3 | `qwen3` | `Qwen3`、`Qwen3-VL` | 稠密全注意力 GQA（默认 28L，40K） | 支持（`qwen3_vl`） | — | `groupwise-int` |
| 4 | `qwen3_moe` | `Qwen3-30B-A3B`、`235B-A22B` | MoE 全注意力 GQA（默认 48L，128E top-8） | 支持（`qwen3_vl_moe`） | — | `groupwise-int` |
| 5 | `qwen3_5` | `Qwen3.5`（0.8–4B）、`3.6/3.8-27B` | 稠密 3:1 GDN + 全注意力（262K） | 支持（24L ViT） | DFlash / MTP | `bf16`, `fp8-*`, `nvfp4-*`, `groupwise-int` |
| 6 | `qwen3_5_moe` | `Qwen3.5-35B-A3B`、`122B-A10B` | MoE 3:1 GDN + 全注意力（40L，256E top-8） | 支持 | DFlash / MTP | `routed-nvfp4`, `fp8-block`, `modelopt`, `groupwise-int` |
| 7 | `gemma3` | `Gemma 3`（`270M`–`27B`）、`gemma_vl` | 稠密 SWA `512` + 全局，4 归一化，FP32 消融 | 支持 | — | `groupwise-int` |
| 8 | `gemma4` | `Gemma 4`（`12B` / `31B-it`） | 稠密 5:1 SWA `1K` + 全局，双头维（262K） | 支持 | — | `groupwise-int` |
| 9 | `gemma4_e` | `Gemma 4`（`E2B` / `E4B-it`） | 稠密 SWA `512` + 全局 + PLE + KV 共享（262K） | 支持 | — | `groupwise-int` |
| 10 | `gemma4_moe` | `Gemma 4`（`26B-A4B`） | MoE 30L SWA `1K` + 全局，128E GELU top-8 + 稠密 FFN | 支持（`280\|560\|1120`） | DFlash（`k<=15`） | `routed-nvfp4`, `groupwise-int` |
| 11 | `llama` | Llama 系列（`TinyLlama`、Llama 3/4） | 稠密全注意力 GQA | — | — | `groupwise-int` |
| 12 | `lfm2` | `LFM2`、`LFM2-MoE`、`LFM2-VL` | 10 短卷积（`k=3`）+ 6 全注意力，32/64E top-4（128K） | 支持（`lfm2_vl`） | — | `groupwise-int` |
| 13 | `glm5_next` | `GLM-5.3-Flash` | 45L MoE（34 KDA + 11 吸收 MLA NoPE），288E，原生 `1M` | — | MTP（`k<=5`） | `w8-mhc-v1` |
| 14 | `spark2_5` | `Spark-X2.5` | 稠密 SWA + 全局纯注意力，FP32 残差流 | — | — | `groupwise-int` |
| 15 | `inkling2` | `Inkling-2-Mini` | 循环 MoE（24→48 次遍历，128E top-8），AttnRes，原生 `1M`（`sm_120`） | 支持（Pillow 精确） | DSpark（`k<=7`） | `release+attn-bf16*`（BF16/FP8） |

- **独立嵌入服务（`lumenfold-embed`）**：在 `/v1/embeddings` 上运行 `gemma_embedding` 与 `harrier`（GPU 或 CPU `OpenMP`/`AVX-512`/`ZenDNN`/`oneDNN`）。
- **量化与前端生态**：`NVFP4`、`NVFP4_A16`、`MXFP4`、`MXFP8`、`FP8`（逐行/逐通道/128×128 块）、`W8G32`、`Q4/Q5/Q6` 及 GGUF K/I-quant 直载（`Q2_K`..`Q8_0`、`IQ1_S`..`IQ4_NL`）；7 种工具解析器（`muse_glimmer`、`qwen3_coder`/`qwen3_xml`、`hermes`、`spark25`、`llama3_json`/`llama4_json`、`gemma4`）、思考解析器（`qwen3`、`deepseek_r1`、`glm4_moe`、`think`）、`llguidance`/`xgrammar` 约束解码、服务端 SHA-256 思考保留（`512 MiB` LRU / 6h TTL）、LoRA 热插拔与 `/sleep`/`/wake_up`。

---

## 3. Blackwell `sm_120a` 核心算子栈

强制要求 **CUDA `>= 13.0`**（185 个 W8/NVFP4 内核声明 49–97 KiB 静态共享内存）。提交 `86e4f60 → bcd7a3c → 4c5f48f → 1450772 → 171d83a` 落地以下关键优化：

- **TMA Split-K `nvfp4_window_gemm`（`T ∈ [2, 16]`）**：融合 gate+up+SwiGLU 的 `W4A16` 零动态工作区内核，消除小 `T` 解码中的 `cutlass3x`、激活量化与独立 `silu_and_mul`。
- **原生 `W4A4` 派发（`T >= 17`）与 `B=2` 首冷修复**：批宽 `T >= 17` 自动切换 FP4×FP4 Tensor Core（`lm_head >= 64`），并将 `AdaptiveDFlash` `B=2` 初始草稿长度修正为 `min(7, max)`，消除约 3 s 首冷停顿（进程首次 `B=2` 客户端 TTFT p50 **`227.1 ms`**）。
- **打包 Tree GQA + 融合 Sigmoid 门控 + `UniformPages`**：将 `B == 1` 树验证（`M=16`、`uint32_t` 掩码、边温度 `0.60`、无损 `SEQUOIA=0`）打包为单次多路启动，将 Sigmoid 门控融合进 GQA 归约，并将批处理波次钳制扩展至 `FP8_E4M3FN` + `NVFP4`（`C=16/32` 单路解码提升 **`+23%` 至 `+31%`**）。
- **5 层 `DFlash-2` 跨流重叠提交 & `>= 48K M=8` 动态缩放**：侧流重叠 KV 提交配合显式 1D `dflash_rope_positions`（视觉 M-RoPE 安全）与退出前 `commit_done` 事件栅栏（中途取消零竞态）；`>= 48K` 自动缩树 `M=16 → M=8`（`48K` 单轮 **`15.38 ms/r`**，快于 `32K` 的 `15.72 ms/r`）。
- **Blackwell PDL 与微内核融合**：核心解码算子全链路接入 `pdl::wait_for_dependencies()` / `trigger_dependents()`，配套单趟融合 `ablate+rmsnorm`（104 条 FP32 向量）、4-warp `bf16_sliced_k`、并行 `dflash_walk (split=1)` 与常驻 `nvfp4_head_topk`。

![单轮解码解剖与 48K M=8 动态缩放](docs/assets/round-anatomy.svg)

---

## 4. 评测方法论与反造假公开声明

第 5 节全部数据在单卡 **RTX 5090（32,607 MiB）** 上针对提交 **`4c5f48f`** 独立审计（并附 **`1450772 → 171d83a`** 三级缓存全量修复复核）；测试前后 GPU 进程为 `0`，全程 `0` CUDA/OOM 错误，`preempted = recomputed = growth_refusals = 0`：

1. **双源互验**：全部结果同时记录独立客户端 SSE 端到端耗时与 `lumenfold-engine` 服务端原始日志（`decode`、`prefill`、`ttft`、`tpr`、`ms/round`、`cache`、`reuse`）。
2. **零缓存作弊**：每次冷测前显式调用 `POST /v1/control/prefix-cache/clear {"tier": "all"}`；并发批次每条请求携带独立 `~1K` Python 片段与独立系统提示词，100% 冷测均核验 **`cache=0` / `reuse=full_reset`**。
3. **真实非重复长文本**：`1K–172K` 曲线与 `>113K` 捞针全部拼接真实 Python 3.12 标准库 `.py` 文件（1–41 个独立模块），零重复填充。
4. **严格题型分账与分布**：明确区分 `conv`、`prose` 与 `struct`（**200 对象结构化 JSON 数组**，绝不冒充对话/编程），`n=3`/`n=5` 均完整披露 **均值 / 中位（`最小–最大`）**，绝无 `k=0` 标题注水。
5. **硬件与确定性边界透明披露**：
   - **`Qwen4-35B-A3B` 32 GiB `1M` 物理边界**：权重 `21.19 GiB`（启动后余 `6.94 GiB`，空闲 `auto` 报 `1,179,648` KV tokens，单页 `390 KiB`），端到端跑满 `1M` 预填充 + 工作区 + `512 MiB` 余量会超 32 GiB；请配合 DDR5/NVMe 换入换出或限制 `--max-model-len`（`Muse-Glimmer-1.5` 权重 `16.15 GiB`，持有 `2,883,584` KV tokens、余 `10.82 GiB`）。
   - **`FileKvStore` 重启非持久化**：L3 NVMe（`O_DIRECT`、`SGK2`、双 `xxHash64`）在冷重启后**不会**自动回填内存 Radix 树。
   - **三级前缀缓存逐比特一致性（`4c5f48f → 1450772 → 171d83a`）**：
     - **`Muse-Glimmer-1.5-30B`**：**PASS** —— `4c5f48f`（DFlash-2 ON）冷/显存/DDR5/NVMe **4/4 SHA-256 逐比特一致（`9d501ac1cdc0e3ff`）**，`1450772` **6/6 逐比特一致（`b3a76d7cac9a6bff`）**。
     - **`Qwen4-35B-A3B`（`qwen4exp`）**：**PASS（全部状态 Bug 已于 `1450772 → 171d83a` 彻底修复）** —— `4c5f48f` 审计主动曝出 `T=0` 4/4 SHA-256 不一致并顺藤摸瓜定位 3 处 C++ 状态 Bug（单路 `advance_prefill` 漏拷 QSA `indexer_tail` 与保留槽泄漏 `deferred_fold_columns` 已于 **`1450772`** 修复；填充预填充图块向 `qsa_indexer_append` 传入有效列数已于 **`171d83a`** 修复）。在 `171d83a` **默认 `LUMENFOLD_PREFILL_GRAPH=1`** + 解码 CUDA Graph ON（`pt=3,253, T=0, TG=256`）下：`--spec off` 达成 `cold_1 == cold_2 == sess_cold == sess_vram == sess_host == sess_disk` **6/6 逐比特一致（`56330b02f5375ae3`）**；`--spec dflash --full-head-draft` 配合 `LUMENFOLD_DFLASH_SOLO_ADAPTIVE=0`（Tree Verify ON）同样达成 **6/6 逐比特一致（`334ea7a5a985eac4`）**；默认优化 shortlist 下（`LUMENFOLD_DFLASH_SOLO_ADAPTIVE=0`），`cold_1` 预热进程全局 shortlist 后其余 **5/5**（`cold_2..sess_disk`）全数一致为 **`25c637ef749ddb20`**。默认 `LUMENFOLD_DFLASH_SOLO_ADAPTIVE=1` 下 `SoloDraftPolicy` 会按实时 GPU 计时动态调节单路验证宽度 `k`，在非 `--batch-invariant` BF16 浮点近并列处引入轮间切换，但跨重启完全可复现 —— 证实**两款旗舰模型已无任何残留 KV / GDN / QSA / Prefill-Graph 状态 Bug**。如需严格跨批贪婪确定性，请启用 `--batch-invariant`（会关闭 `--spec` 与前缀缓存）。

---

## 5. RTX 5090 实测基准（Commit `4c5f48f`）

统一启动参数：`--vision --offload-vision --max-num-seqs auto --max-model-len auto --kv-capacity auto --elastic-kv --kv-admission ondemand --kv-cache-dtype nvfp4 --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 --spec dflash --spec-adaptive --control-port 5095`（`Glimmer`：`--draft-tokens 15`、104 消融 ON；`Qwen4`：`--vision-fp8 --draft-tokens 7`）。

![RTX 5090 双旗舰模型实测对比](docs/assets/dual-model-5090.svg)

### 5.1 单路 Basalt 同题基准（每次运行前确认 `cache=0`）

| 模型 | 题型与采样 | `n` | 输入/生成 | 服务端 均值 / 中位（`最小–最大`）tok/s | 客户端中位 | `tpr` | `ms/r` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Glimmer-1.5** | `conv`（`T=0.0`, `low`） | 3 | `175` / `512` | **301.80** / **302.8**（`297.8–304.8`） | 293.4 | 4.33 | 14.35 |
| **Glimmer-1.5** | `conv`（`T=0.0`, `xhigh`） | 3 | `175` / `512` | **330.10** / **330.4**（`327.8–332.1`） | 318.7 | 4.65 | 14.09 |
| **Glimmer-1.5** | `conv`（`T=0.6, p=0.95, k=20`, `low`） | 5 | `175` / `512` | **292.48** / **283.8**（`261.2–333.2`） | 273.8 | 4.17 | 14.25 |
| **Glimmer-1.5** | `conv`（`T=1.0, p=0.95, k=64`, `xhigh`） | 5 | `175` / `512` | **258.60** / **259.3**（`226.2–283.1`） | 250.6 | 3.67 | 14.18 |
| **Glimmer-1.5** | `prose`（`T=0.0`, `low`） | 3 | `159` / `512` | **212.87** / **212.9**（`212.0–213.7`） | 205.8 | 3.02 | 14.19 |
| **Glimmer-1.5** | `prose`（`T=0.0`, `xhigh`） | 3 | `159` / `512` | **231.83** / **231.7**（`231.2–232.6`） | 223.4 | 3.31 | 14.28 |
| **Glimmer-1.5** | `prose`（`T=0.6, p=0.95, k=20`, `low`） | 5 | `159` / `512` | **211.12** / **206.4**（`193.2–228.1`） | 199.5 | 3.00 | 14.21 |
| **Glimmer-1.5** | `prose`（`T=1.0, p=0.95, k=64`, `xhigh`） | 5 | `159` / `512` | **203.70** / **197.5**（`195.0–222.9`） | 190.9 | 2.89 | 14.17 |
| **Glimmer-1.5** | **`struct`（200 对象 JSON）**（`T=0.0`, `low`） | 3 | `234` / `1024` | **872.30** / **874.1**（`866.8–876.0`） | 851.2 | 12.48 | 14.31 |
| **Qwen4-35B** | `conv`（`T=0.0`） | 3 | `48` / `512` | **324.73** / **327.0**（`313.5–333.7`） | 304.3 | 3.64 | 11.20 |
| **Qwen4-35B** | `conv`（`T=0.6, p=0.95, k=20`） | 3 | `48` / `512` | **297.80** / **296.1**（`274.3–323.0`） | 274.7 | 3.30 | 11.08 |
| **Qwen4-35B** | `prose`（`T=0.6, p=0.95, k=20`） | 3 | `29` / `512` | **266.77** / **269.6**（`258.9–271.8`） | 250.3 | 2.88 | 10.80 |
| **Qwen4-35B** | **`struct`（200 对象 JSON）**（`T=0.0`） | 3 | `108` / `1024` | **658.93** / **659.4**（`657.9–659.5`） | 613.6 | 7.41 | 11.25 |
| **Qwen4-35B** | 视觉 `256×256` PNG（`T=0.0`, `--vision-fp8`） | 2 | `116` / `256` | **362.35** / **362.35**（`344.6–380.1`） | 336.0 | 3.84 | 10.59 |

*Qwen4 独立视觉测试客户端 TTFT 中位：**`68.4 ms`**（空闲 ViT 显存 `0`）。*

### 5.2 真实 Python 3.12 长上下文（`1K–172K`）与 `>113K` 捞针（`T=0.0`, `cache=0`, `YaRN=OFF`）

![长上下文冷预填充与解码曲线](docs/assets/prefill-curve.svg)

| 长度点 | 输入 Tok | `.py` 数 | 客户端 / 服务端 TTFT | 客户端 / 服务端 PP | 客户端 / 服务端 TG | `tpr` | `ms/r` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Glimmer `1K` | `1,057` | 1 | `187.4` / `171 ms` | `5,641.5` / `8,546.6` | `306.8` / **310.1** | 4.88 | 15.74 |
| Glimmer `4K` | `3,971` | 3 | `376.6` / `352 ms` | `10,543.9` / `13,166.1` | `255.4` / **257.0** | 4.20 | 16.34 |
| Glimmer `8K` | `7,502` | 2 | `572.6` / `551 ms` | `13,101.0` / `15,034.4` | `235.3` / **238.3** | 3.74 | 15.70 |
| Glimmer `16K` | `17,641` | 1 | `1,187.6` / `1,165 ms` | `14,854.6` / **15,941.5** | `226.9` / **229.1** | 3.74 | 16.33 |
| Glimmer `32K` | `40,901` | 6 | `2,978.7` / `2,956 ms` | `13,731.1` / `14,260.4` | `221.1` / **224.6** | 3.53 | 15.72 |
| Glimmer `48K` *(`M=8`)* | `55,272` | 7 | `4,355.6` / `4,331 ms` | `12,689.9` / `13,059.0` | `240.4` / **243.2** | 3.74 | **15.38** |
| Glimmer `64K` | `58,612` | 7 | `4,723.7` / `4,699 ms` | `12,408.2` / `12,757.8` | `199.0` / **202.3** | 3.23 | 15.97 |
| Glimmer `128K` | `115,368` | 24 | `11,954.7` / `11,924 ms` | `9,650.4` / `9,799.9` | `172.5` / **175.6** | 3.02 | 17.20 |
| Glimmer `172K` | `160,780` | 41 | `19,434.1` / `19,401 ms` | `8,273.1` / `8,377.0` | `182.5` / **185.8** | 3.41 | 18.35 |
| **Glimmer `131K` 捞针** | **`138,659`** | 深度 `0.50` | `15,582.8` / `15,552 ms` | `8,898.2` / **9,018.3** | `336.9` / **334.8** | 5.79 | 17.29 |
| **Qwen4 `113K` 捞针** | **`113,515`** | 深度 `0.50` | `4,297.4` / `4,290 ms` | `26,414.8` / **27,023.3** | `321.9` / **337.7** | 2.85 | 8.44 |

*两项口令（`GLIMMER-4C5F48F-NEEDLE-847291`、`QWEN4-4C5F48F-NEEDLE-639154`）均在 `content` 中逐字召回（`cache=0`）。*

### 5.3 零重启弹性并发（`--max-num-seqs auto`, `T=1.0`, `gen=256`, `cache=0`）

每条请求使用互异 `~1K` Python 片段与独立系统提示词（`100% cache=0`、`preempted=0`）。同时披露 **Agg E2E TG**（`total_gen / wall`，含 `~16K/32K` 冷预填充）与 **Decode-Win Agg TG**（`total_gen / (wall - ttft_med)`）。

![零重启弹性并发吞吐曲线](docs/assets/concurrent-throughput.svg)

| 模型 | `C` | 总耗时 (s) | 总生成 | Agg E2E TG | Decode-Win Agg TG | 服务端单路中位 | 客户端 TTFT p50 / p95 (ms) | TPOT (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Glimmer-1.5** (`xhigh`) | 1 | 1.022 | 256 | 250.51 | 301.84 | 307.80 | 173.9 / 173.9 | 3.32 |
| **Glimmer-1.5** (`xhigh`) | **2** *(首冷)* | 1.782 | 512 | 287.27 | 329.28 | 243.35 | **227.1 / 237.1** | 4.60 |
| **Glimmer-1.5** (`xhigh`) | 4 | 1.716 | 1,024 | 596.79 | 770.97 | 384.10 | 387.8 / 423.1 | 3.02 |
| **Glimmer-1.5** (`xhigh`) | 8 | 2.207 | 2,048 | 927.79 | 1,377.99 | 205.10 | 720.8 / 742.6 | 5.00 |
| **Glimmer-1.5** (`xhigh`) | 16 | 4.180 | 4,096 | 980.00 | 2,007.05 | **166.95** | 2,139.2 / 2,141.8 | 6.65 |
| **Glimmer-1.5** (`xhigh`) | 32 | 6.390 | 8,192 | 1,281.96 | **2,869.96** | **160.90** | 3,535.6 / 3,586.6 | 7.74 |
| **Qwen4-35B** | 1 | 0.995 | 256 | 257.39 | 280.39 | 299.80 | 81.6 / 81.6 | 3.57 |
| **Qwen4-35B** | 4 | 1.394 | 1,024 | 734.78 | 863.94 | 256.80 | 208.3 / 246.3 | 4.01 |
| **Qwen4-35B** | 8 | 2.182 | 2,048 | 938.60 | 1,133.05 | 162.10 | 374.5 / 400.0 | 6.37 |
| **Qwen4-35B** | 16 | 3.206 | 4,096 | **1,277.59** | **1,776.80** | 137.40 | 900.8 / 953.4 | 7.76 |

*`Glimmer-1.5` 贪婪异构 Python 批测（`T=0.0, low, gen=256, cache=0`, `B=1/2/4/8`）：Agg E2E `252.78 / 385.44 / 522.93 / 764.24`（Decode-Win `289.56 / 483.76 / 638.75 / 1,084.17`），零抢占。*

### 5.4 大杂烩混跑、动态急转弯与三级前缀缓存审计

![生产韧性实测审计：大杂烩混跑、三级缓存与动态急转弯](docs/assets/multi-tenant-dogfood.zh-CN.svg)

- **大杂烩混跑（`Glimmer-1.5`，总耗时 `23.576 s`，`/v1/control/qos` 激活）**：**`10/10`** 非取消全 `HTTP 200`（`1× 145,250t` 捞针 **`PASS`** [`7,992.8` PP / `219.5` TG] + `6×` `T=1.0` 对话 + `2×` `256×256` PNG 视觉 + `1×` VIP `priority=100`）；**`3/3`** 飞行中精准取消（`DELETE /v1/control/requests/{id}?park=none` → `finish=cancelled`，`0.44–0.66 s`）；VIP TTFT 客户端 **`136.74 ms`**（服务端 **`121 ms`**），解码 **`271.4 tok/s`**；独立 `:5095` 轮询 **`p95 = 0.68 ms`**。
- **动态急转弯（零重启）**：`struct` `875.5` → `prose T=1.0 xhigh` `207.7` → `C=16` 突发 `1,071.68` E2E（单路中位 `177.9`，`0` 抢占）→ `struct` **`882.1 tok/s`（`100.75%` 满血恢复）**。
- **三级前缀缓存（`T=0.0`, `TG=128`）**：

| 模型与层级 | Tok / `cache` | `park` / `thaw` | 客户端 / 服务端 TTFT | 服务端解码 | 逐比特一致性状态 |
|---|---:|---:|---:|---:|---|
| **Glimmer-1.5** (`4c5f48f`) 冷 → L1 显存 | `4,425` / `0→4,425` | — | `395.3/374` → **`30.0/9 ms`** | `277.6` / `277.6` | **4/4 逐比特一致 PASS**（`9d501ac1cdc0e3ff`） |
| **Glimmer-1.5** (`4c5f48f`) L2 DDR5 / L3 NVMe | `4,425` / `4,425` | L2 `8.7`/`5.9` · L3 `2.2`/`136.5 ms` | **`28.4/7`** · **`27.8/7 ms`** | `283.6` / `281.9` | **4/4 逐比特一致 PASS**（`host/disk_restores += 1`） |
| **Qwen4-35B** (`4c5f48f`, DFlash ON) 冷→L1/L2/L3 | `3,498` / `3,498` | L2 `3.9`/`6.4` · L3 `31.3`/`85.5 ms` | `184.8` → **`6.3/6 ms`** | `315–355` | `4c5f48f` 4/4 SHA-256 `FAIL`（`BUG-1/2/3` 已于 `1450772→171d83a` 修复） |
| **Qwen4-35B** (`1450772`, `PREFILL_GRAPH=0`, `--spec off`) | `3,498` / `3,498` | L2 `2.21`/`5.91` · L3 `2.18`/`55.02 ms` | `170` → **`6.4 ms`** | `264–265` | **6/6 逐比特一致 PASS**（`28579c788f105763`） |
| **Qwen4-35B** (`171d83a`, 默认 `PREFILL_GRAPH=1`, `TG=256`) | `3,253` / `3,253` | 冷 / 显存 / 内存 / 磁盘 | 默认图全开 | — | **6/6 PASS** `--spec off`（`56330b02f5375ae3`）与 DFlash `--full-head-draft` `SOLO_ADAPTIVE=0`（`334ea7a5a985eac4`）；默认 shortlist 预热后 **5/5 PASS**（`25c637ef749ddb20`） |

*`1450772` `Glimmer-1.5` 非回归复核：`conv T=0 low` `298.6/306.1`、`xhigh` `328.7/327.6`、`struct` `861.9/871.0`，三级缓存（`3,629t`）**6/6 逐比特一致（`b3a76d7cac9a6bff`）**。*

---

## 6. “苦涩的教训”控制面（`/v1/control/*`）

经由 `--control-port N` 在独立 16 线程端口提供服务（完整协议见 [docs/control-plane.zh-CN.md](docs/control-plane.zh-CN.md)）：

| 接口 | 作用 |
|---|---|
| `GET /health` | 存活探测（`200` / `503`） |
| `GET /v1/control/telemetry` | 27 项物理遥测（`kv_capacity/used/free_tokens`、`kv_page_size`、`yarn_enabled`、`max_num_seqs_auto`、`virtual_slot_capacity`、`mapped_slot_vram_bytes` 与 VRAM/DDR5/NVMe 统计） |
| `GET /v1/control/sessions` | 列出具名会话（`running \| retained_vram \| parked_host \| parked_disk`）及各层占用 |
| `POST /v1/control/sessions/{id}/park` | `{"target": "host"\|"disk", "preempt": false\|true}` —— 迁出显存（运行中无 `preempt:true` 返回 `409`） |
| `POST /v1/control/sessions/{id}/thaw` | `{"target": "host"\|"vram"}` —— 预热冷会话（紧张返回 `409`，绝不隐式驱逐具名会话） |
| `DELETE /v1/control/sessions/{id}` | `?tier=vram\|host\|disk\|all&force=false\|true` —— 销毁会话并释放各层占用 |
| `GET /v1/control/requests` | 列出活跃与排队请求（`priority`、`session_id`、token 统计） |
| `POST /v1/control/requests/{id}/priority` | `{"priority": int32}` —— 动态插队提权（`priority DESC, arrival_seq ASC`） |
| `DELETE /v1/control/requests/{id}` | `?park=host\|disk\|none` —— 秒停排队或运行中请求（`499` / `finish_reason="cancelled"`） |
| `POST /v1/control/prefix-cache/clear` | `{"tier": "vram"\|"host"\|"disk"\|"all"}` —— 清理未借用匿名共享前缀，保留具名会话 |
| `GET / POST /v1/control/qos` | 批内 VIP QoS 隔离（`vip_priority_threshold`、`isolate_vip_batch`、`background_decode_stride`、`background_prefill_chunk_cap`、`defer_background_prefill`）与实时计数 |

---

## 7. 快速上手

### 7.1 编译与权重转换

要求 NVIDIA `sm_120a`/`sm_90a`/`sm_89`、**CUDA Toolkit `>= 13.0`**、Linux/WSL2（`cmake ninja-build libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`）及 Python `>= 3.11`（仅用于离线转换）。

```bash
# 编译（多架构传 "89;90a;120a"；按需追加 sinfer / lumenfold-embed）
cmake -S csrc -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLUMENFOLD_CUDA_ARCHS=120a
cmake --build build --target sinfer-serve sinfer_shared -j8

# 离线转换
pip install -r requirements-convert.txt
PYTHONPATH=. python3 -m lumenfold.serve.convert.muse_glimmer.convert \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --ablation /path/to/abliteration_edit.safetensors --verify \
  --out /path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 --dflash-model /path/to/Qwen4-35B-A3B-Dflash2 \
  --out /path/to/Qwen4-35B-A3B-UNCENSORED-NVFP4.lumenfold
```

### 7.2 启动弹性服务与控制面调用

```bash
# 启动服务（运行 Qwen4-35B-A3B 时追加 --vision-fp8 并将 --draft-tokens 设为 7）
./build/lumenfold-engine /path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold \
  --served-model-name Muse-Glimmer-1.5-30B-Uncensored-NVFP4 \
  --host 127.0.0.1 --port 5094 --control-port 5095 \
  --vision --offload-vision --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv \
  --kv-admission ondemand --max-model-len auto --max-num-seqs auto \
  --spec dflash --draft-tokens 15 --spec-adaptive \
  --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /var/cache/lumenfold/kv_disk \
  --max-pending-requests 128 --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer --thinking-retention all

# OpenAI / Anthropic 推理 (:5094) 与独立控制面 (:5095)
curl -sS http://127.0.0.1:5094/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5-30B-Uncensored-NVFP4","priority":100,"session_id":"planner-42","max_tokens":512,"messages":[{"role":"user","content":"对比 B-Tree 与 LSM-Tree 的工程取舍。"}]}'

curl -sS http://127.0.0.1:5095/v1/control/telemetry
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/park -H "Content-Type: application/json" -d '{"target":"host"}'
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/thaw -H "Content-Type: application/json" -d '{"target":"vram"}'
curl -sS -X POST http://127.0.0.1:5095/v1/control/qos -H "Content-Type: application/json" \
  -d '{"vip_priority_threshold":50,"isolate_vip_batch":true,"background_decode_stride":4,"background_prefill_chunk_cap":256,"defer_background_prefill":true}'
```

---

## 8. 常用参数、环境变量与验证脚本

| 参数 / 环境变量 | 默认值 | 说明 |
|---|---|---|
| `--control-port N` | `0`（关） | 物理隔离 `/v1/control/*` + `/health` 端口（16 线程） |
| `--max-num-seqs auto`, `--max-model-len auto`, `--kv-capacity auto` | 弹性 | `128` 虚槽 VMM（`floor_slots=0`）、原生 `1M`（`YaRN=OFF`）、自动 KV（`ondemand`） |
| `--kv-cache-dtype`, `--spec`, `--draft-tokens`, `--spec-adaptive` | `auto` / 关 | `nvfp4`/`fp8`/`int8`/`bf16` KV；`dflash`/`mtp` 与自适应控制器 |
| `--ablation-file`, `--ablation-scale`, `--no-ablation` | 内置 `1.0` | FP32 方向消融（单趟融合，按前缀缓存命名空间隔离） |
| `--vision`, `--offload-vision`, `--vision-fp8` | 关 | C++ 视觉塔、零空闲 ViT 显存卸载、`MXFP8` 视觉投影 |
| `--enable-prefix-caching`, `--prefix-cache-{host,disk}-gb` | 关 | L1 显存 Radix + L2 锁页 DDR5 + L3 `O_DIRECT` `xxHash64` NVMe |
| `LUMENFOLD_NVFP4_WINDOW_GEMM` / `LUMENFOLD_NVFP4_A16_W4A4_MIN_T` | `1` / `17` | TMA Split-K（`T <= 16`）与原生 `W4A4` FP4×FP4 切换阈值 |
| `LUMENFOLD_NVFP4_UNIFORM_SPLITS` / `LUMENFOLD_NVFP4_FUSE_GATE` | `1` / `1` | 64-key `UniformPages`（含 FP8 SWA 钳制）与融合 Sigmoid 门控 |
| `LUMENFOLD_TREE_PACKED_ATTN` / `LUMENFOLD_DFLASH_OVERLAP_NVFP4` | `1` / `1` | 打包多路 Tree GQA 与跨流重叠 5L `DFlash-2` KV 提交 |
| `LUMENFOLD_DFLASH_TREE_LONG_CTX_THRESHOLD` / `*_MAX_NODES` | `49152` / `8` | 超长上下文 `>= 48K` 自动缩树（`M=16 → M=8`） |
| `LUMENFOLD_DFLASH_TREE_SCALE` / `LUMENFOLD_DFLASH_TREE_SEQUOIA` | `0.60` / `0` | Best-First 树边温度与无损目标直采开关 |

- **运维提示**：`Muse-Glimmer-1.5` 转换要求 ModelOpt `MIXED_PRECISION` safetensors（`NVFP4` MLP + `W4A16_NVFP4` 注意力/词头）；WSL2 下过大的主机/媒体缓存配额可能触及锁页上限；`qwen4exp` 每会话固定占 ~50+ MiB BF16 GDN 状态（`< 2K` 短闲置会话建议 `DELETE` + 冷重算）。
- **验证脚本**：[`bench/glimmer15_verify.py`](bench/glimmer15_verify.py) · [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) · [`bench/dogfood_suite.py`](bench/dogfood_suite.py) · [`bench/soak_suite.py`](bench/soak_suite.py)。

---

## 9. 许可证与上游致谢

基于 **Apache-2.0** 开源（[`LICENSE`](LICENSE)）。本项目是 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，衍生自 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)）的独立社区衍生版本，吸收了改编自 [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all) 的 Apache-2.0 扩展、[`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`gpillon/ignis`](https://github.com/gpillon/ignis) 的 MIT 算子/调度组件及 SGLang 的 Apache-2.0 前缀缓存逻辑；与任何上游组织无隶属或背书关系，详见 [`NOTICE`](NOTICE)。
