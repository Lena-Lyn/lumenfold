# Lumenfold

**零 Python 依赖的 C++20 / CUDA 20 通用弹性本地推理引擎 —— 将消费级与工作站 GPU（`sm_120a` Blackwell、`sm_90a` Hopper、`sm_89` Ada）打造成面向云端 SOTA 编排器的极限性能本地算力节点。**

[English](README.md) | **简体中文** · **实测基准提交：** `65873c5` *（双模型反造假审计 `PASS`，构建 `1bf5c39d`）*

- **深度文档：** [Architecture (EN)](docs/architecture.md) · [架构设计 (ZH)](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

![云端 SOTA 编排器与本地弹性 GPU 算力节点（苦涩的教训架构）](docs/assets/distributed-worker-pool.zh-CN.svg)

---

## 1. 为什么构建 Lumenfold

传统本地推理栈迫使开发者二选一：要么只优化单路对话让 DDR5 与 NVMe 闲置，要么静态切分显存槽位把上下文上限腰斩，一旦负载从单路深思考切换为多 Agent 突发并发就必须重启进程。

Lumenfold 将 GPU 显存、锁页 DDR5 与 `O_DIRECT` NVMe 统一为**一套零保底弹性算力池**，并通过物理隔离的 HTTP 控制面将 100% 调度策略权交还给上层云端 SOTA 编排器或人类客户端：

1. **零保底弹性 CUDA VMM（`--max-num-seqs auto`，`floor_slots = 0`）**：基于 CUDA 驱动层 VMM（`cuMemMap`/`cuMemUnmap`）暴露 **`128` 个虚拟槽位**，空闲时不预扣任何单槽显存（双模型空闲实测 `mapped_slot_vram_bytes = 0`）。同一进程无缝从单路 `1M` 深思考伸缩至 `C=16/32` 异构突发 —— **零重启、零抢占**。
2. **原生 `1M` 纯显存上下文（`--max-model-len auto`，`YaRN = OFF`）**：逻辑上下文严格锁定原生 **`1,048,576` tokens**（`yarn_enabled = false`、`rope_scaling_factor = 1.0`），底层由 64-token 分页 `NVFP4`/`FP8`/`INT8`/`BF16` KV 池承载，零静态切分、零静默 RoPE 拉伸。
3. **单路屋顶线 + 多路 Tensor Core 吞吐兼得**：融合 Blackwell `sm_120a` TMA Split-K `W4A16` 窗口 GEMM（`T ∈ [2, 16]`）与原生 `W4A4` FP4×FP4 派发（`T >= 17`）、`UniformPages` 64-key 切分、深脊树状 `DFlash-2` + 保守 `SuffixAutomaton` 跳草稿与 `b=2` 预捕获 —— 同进程兼得日常对话 **`293–312 tok/s`**、结构化 JSON **`1,018.3 tok/s`**（原样长复制 **`1,058.2 tok/s`**）、首冷 `B=2` **`482.3 tok/s`** 与热批 `B=8` **`1,232.3 tok/s`**。
4. **三级前缀缓存与显式会话体系（`VRAM / DDR5 / NVMe`）**：活跃算子仅直读 L1 显存（64-token Radix 树、2-hit 晋升、SHA-256 链式键）。具名 `session_id` 会话驻留显存后**绝不隐式驱逐**；编排器可显式 `park`/`thaw` 至锁页 DDR5（`HostKvPool`）或 `4 KiB` 对齐 `O_DIRECT` NVMe（`FileKvStore`、`SGK2`、双 `xxHash64`），也可 `DELETE` 短会话、靠 **`15K–27K tok/s`** 冷预填充瞬间重算。
5. **物理隔离“苦涩的教训”控制面（`--control-port`）**：在独立端口与 16 线程池暴露 **11 个 `/v1/control/*` 原语与 `/health`**（混跑峰值轮询 **`p95 = 0.52 ms`**）。引擎只提供 27 项精确物理遥测与确定性原语，100% 调度策略归外部编排器。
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

强制要求 **CUDA `>= 13.0`**（185 个 W8/NVFP4 内核声明 49–97 KiB 静态共享内存）。提交 `86e4f60 → bcd7a3c → 4c5f48f → 1450772 → 171d83a → 65873c5` 落地以下关键优化：

- **默认 `b=2` 预捕获与 `tuned_algos` 优先派发（`65873c5`）**：启动期预捕获默认 `b=2` 短上下文 CUDA Graph（空闲 `mapped_slot_vram_bytes = 0`、运行期 `0` 懒捕获），在 cuBLASLt 启发式前优先命中 `tuned_algos` 并预热 `DFlash` `FusedProjEntry` 与 `bt=32` 形状 —— 首冷 `B=2` 从 `104.2` 跃升至 **`482.3 tok/s`**（`0.827 s`、`14.43 ms/r`、**`+363%`**，冷态即超越 `9096657` `405.6`），热批 `B=8` 达 **`1,232.3 tok/s`**（较 `171d83a` **`+16.4%`**）。
- **深脊 `high_conf_chain` 树验证 + 保守 `SuffixAutomaton` 跳草稿（`65873c5`）**：在 `DFlash-2` 树验证中引入深脊高置信链（`expected_spine >= 6.5 || mean_p >= 0.86`，`edge_scale = 0.60`），将结构化 JSON（`struct`）推至 **`1,018.3 tok/s`**（`14.83 tpr / 92.4%`，在 `NVFP4` 上超越 `Basalt int8` `999`）；配套保守原样 `SuffixAutomaton` 跳过草稿器（`match >= 20`、按槽重置），将原样长复制（`verbatim_copy`）推升至 **`1,058.2 tok/s`**（`+10.7%`、`13.05 ms/r`、**4/4 SHA-256 逐比特一致**）。
- **稠密全局 KV `>= 48K` 5 臂 `SoloCond` 与单波批 GQA 钳制（`65873c5`）**：稠密全局 KV 模型超过 `48K` 后单路切入 5 臂 `SoloCond`（QSA/GDN 模型继续保持无上限 `M=8` 树），并将 `B > 1` 批解码 GQA 钳制在单波次内（`LUMENFOLD_ATTN_BATCH_WAVES=1`）—— 将 `101K` 提至 **`192.5`**（`+15.4%`）、`138K` 提至 **`178.4`**（`+8.8%`）、真实 `172K`（`172,328t`）提至 **`181.9 tok/s`**（较 `171d83a` `138.1` **`+31.7%`**），`<48K ↔ >=48K` 切回逐比特无损。
- **`directional_ablate` 占用率优化（`REG: 85→48`）、融合 `out_mult + logit_softcap`、BF16 局部环与显存码本（`65873c5`）**：`__launch_bounds__(512, 2)` 将方向消融寄存器从 **`85 → 48`**（`0` 溢出、`2 CTAs/SM`）；在 `nvfp4_sliced_k` 内直接融合 `out_mult + logit_softcap`；`DFlash-2` 局部循环 KV 保持 `BF16`；`DFlash-2` 选择码本按清单余量常驻 GPU 显存。
- **底层 `sm_120a` 核心管线**：TMA Split-K `nvfp4_window_gemm`（`T ∈ [2, 16]`）、原生 `W4A4` FP4×FP4 切换（`T >= 17`，`lm_head >= 64`）、`UniformPages` 64-key 切分 + 融合 Sigmoid 门控、5 层 `DFlash-2` 跨流重叠 KV 提交（视觉 M-RoPE 与 `commit_done` 取消安全）、Blackwell PDL、4-warp `bf16_sliced_k` 与常驻 `nvfp4_head_topk`。

![单轮解码解剖与 48K 动态缩放](docs/assets/round-anatomy.svg)

---

## 4. 评测方法论与反造假公开声明

第 5 节全部数据逐字取自单卡 **RTX 5090（32,607 MiB）** 同场双模型对照审计：提交 **`65873c5`**（`liblumenfold.so` `1bf5c39d`）同场对比未改动的 **`OLD 171d83a`**、**`9096657`** 与 **`Basalt int8`**；全部 7 次启动均经 `/proc/$PID/maps` 强校验目标动态库，测试前 `0` 计算进程，全程 `0` CUDA/OOM/段错误、`0` 懒捕获、`preempted = recomputed = growth_refusals = 0`，双模型空闲 `mapped_slot_vram_bytes = 0`：

1. **双源互验**：全部结果同时采信独立客户端 SSE 端到端计时与 `lumenfold-engine` 服务端原始日志（`decode`、`prefill`、`ttft`、`tpr`、`ms/round`、`cache`、`reuse`）。
2. **零缓存作弊**：每次冷测前显式调用 `POST /v1/control/prefix-cache/clear {"tier": "all"}`；并发批次每条请求携带独立 Python 片段与独立系统提示词，100% 冷测均核验 **`cache=0` / `reuse=full_reset`**。
3. **真实非重复语料**：`1K–172K` 上下文阶梯与 `>114K` 捞针全部拼接真实 Python 3.12 标准库 `.py` 文件，零重复填充。
4. **严格题型分账与分布**：日常对话（`conv` `293.3`、`conv T=0.6` `275.9`、`prose T=0.6` `202.1`）、**结构化 JSON（200 对象数组）**（`struct` `1,018.3`）与 **原样长复制**（`verbatim_copy` `1,058.2`）严格分列 —— 绝不混为一谈 —— 并完整披露重复运行的 **均值 / 中位（`最小–最大`）**，绝无 `k=0` 标题注水。
5. **诚实边界与非阻塞注意事项透明披露**：
   - **`Qwen4-35B-A3B` 32 GiB `1M` 物理边界**：权重 `21.19 GiB`（余 `6.94 GiB`，空闲 `auto` 报 `1,179,648` KV tokens，单页 `390 KiB`），端到端跑满 `1M` 预填充 + 工作区 + `512 MiB` 余量会超 32 GiB；请配合 DDR5/NVMe 换入换出或限制 `--max-model-len`（`Muse-Glimmer-1.5` 权重 `16.15 GiB`，持有 `2,883,584` KV tokens、余 `10.82 GiB`）。
   - **`FileKvStore` 重启非持久化**：L3 NVMe（`O_DIRECT`、`SGK2`、双 `xxHash64`）在冷重启后**不会**自动回填内存 Radix 树。
   - **Glimmer 启动耗时权衡**：为在启动期预捕获 `b=2` CUDA Graph（空闲 `mapped_slot_vram_bytes = 0`、运行期 `0` 懒捕获），Glimmer 一次性加载为 `27.45 s`（首轮）/ `21.97 s`（次轮），较 `OLD 171d83a`（`15.94 s`）增加约 `+6–11 s`；Qwen4 默认 DFlash 启动反从 `33.40 s` 提速至 `27.10 s`（`-18.9%`）。
   - **三级前缀缓存逐比特一致性（`65873c5`，默认 `PREFILL_GRAPH=1`）**：
     - **`Muse-Glimmer-1.5-30B`**：在 `DFlash-2` + `SuffixAutomaton` 全开下达成冷/显存/DDR5/NVMe **6/6 逐比特一致 PASS（`b037af019755fecd`）**，且 `LUMENFOLD_SUFFIX_SPEC=1 vs 0` **4/4 SHA-256 逐比特一致**（`struct`、`conv`、`py1k`、`verbatim_copy`）。
     - **`Qwen4-35B-A3B`（`qwen4exp`）**：核心 `--spec off`（默认 `PREFILL_GRAPH=1`）达成 **6/6 逐比特一致 PASS（`3419cfeff40a7580`）**，且 **VRAM == DDR5 == NVMe** 跨层序列化在全部 4 种模式（`B1`、`B3-default`、`B3-fullhead`、`B4`）均 **3/3 逐比特一致**，无任何状态损坏。明确披露既有非 `--batch-invariant` DFlash 边界：未开 `--batch-invariant` 时，Qwen4 DFlash 在冷预填充与 `restore_turn_checkpoint` 间仍存在分叉（`B3-fullhead`：冷 3/3 `23334f7a` [`3.34 tpr`] vs 恢复 3/3 `51702623` [`3.26 tpr`]；`ShortlistCtxRing`/`--spec-adaptive` 在 `T=0` 下亦存在跨次 shortlist 漂移，与 `OLD 171d83a` 一致）。需严格跨批贪婪确定性请启用 `--batch-invariant`（将关闭 `--spec` 与前缀缓存）。

---

## 5. RTX 5090 实测基准（Commit `65873c5`）

统一启动参数：`--vision --offload-vision --max-num-seqs auto --max-model-len auto --kv-capacity auto --elastic-kv --kv-admission ondemand --kv-cache-dtype nvfp4 --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 --spec dflash --spec-adaptive --control-port 5095`（`Glimmer`：`--draft-tokens 15`、104 消融 ON；`Qwen4`：`--vision-fp8 --draft-tokens 7`、`LUMENFOLD_QWEN4_DFLASH_TAP=next`）。

![RTX 5090 双旗舰模型实测对比](docs/assets/dual-model-5090.svg)

### 5.1 单路 Basalt 同题基准与原样长复制（每次运行前确认 `cache=0`）

| 模型 | 题型与采样 *（严格标注）* | `n` | 输入/生成 | `65873c5` 均值 / 中位（`最小–最大`）tok/s | 客户端中位 | `tpr` | `ms/r` | 对比同场 `OLD 171d83a` / `Basalt` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Glimmer-1.5** | `conv`（`T=0.0`, `low`） | 3 | `175` / `512` | **293.27** / **293.1**（`293.0–293.7`） | 283.4 | 4.22 | **14.39** | 较 `OLD` `279.85` **`+4.8%`**（`-0.69 ms/r`） |
| **Glimmer-1.5** | `conv`（`T=0.0`, `xhigh`） | 3 | `175` / `512` | **256.40** / **256.4**（`256.3–256.5`） | 248.1 | 3.72 | 14.51 | — |
| **Glimmer-1.5** | `conv`（`T=0.6, p=0.95, k=20`, `low`） | 5 | `175` / `512` | **275.92** / **274.0**（`260.8–292.2`） | 265.1 | 4.00 | **14.50** | 较 `OLD` `264.93` **`+4.1%`**（`Basalt 292`） |
| **Glimmer-1.5** | `conv`（`T=1.0, p=0.95, k=64`, `xhigh`） | 5 | `175` / `512` | **252.36** / **253.1**（`232.8–264.5`） | 245.8 | 3.68 | 14.57 | — |
| **Glimmer-1.5** | `prose`（`T=0.0`, `low`） | 3 | `159` / `512` | **269.03** / **268.8**（`268.7–269.6`） | 260.2 | 3.84 | **14.27** | — |
| **Glimmer-1.5** | `prose`（`T=0.0`, `xhigh`） | 3 | `159` / `512` | **226.00** / **226.0**（`225.9–226.1`） | 218.3 | 3.29 | 14.56 | — |
| **Glimmer-1.5** | `prose`（`T=0.6, p=0.95, k=20`, `low`） | 5 | `159` / `512` | **202.08** / **204.7**（`192.4–208.5`） | 197.6 | 2.93 | 14.50 | 超越 `Basalt int8`（`199`） |
| **Glimmer-1.5** | `prose`（`T=1.0, p=0.95, k=64`, `xhigh`） | 5 | `159` / `512` | **203.78** / **203.1**（`198.1–210.6`） | 196.1 | 2.95 | 14.50 | — |
| **Glimmer-1.5** | **`struct`（结构化 JSON，200 对象数组）**（`T=0.0`, `low`） | 3 | `234` / `1024` | **1,018.30** / **1,019.7**（`1,012.9–1,022.3`） | 992.3 | **14.83** | **14.56** | 较 `OLD` `948.15` **`+7.4%`**；超越 `Basalt 999` |
| **Glimmer-1.5** | **`verbatim_copy`（原样长复制）**（`T=0.0`） | 2 | `713` / `512` | **1,058.20** / **1,058.2**（`1,049.2–1,067.2`） | 1,042.2 | 13.81 | **13.05** | 较 `SUFFIX=0`（`956.0`）**`+10.7%`**（逐比特一致） |
| **Qwen4-35B** | `conv`（`T=0.0`） | 3 | `48` / `512` | **311.67** / **321.3**（`281.5–332.2`） | 299.3 | 3.52 | **11.33** | 较 `OLD 270.65` 均 **`+15.2%`** / 中位 **`+18.7%`** |
| **Qwen4-35B** | `conv`（`T=0.6, p=0.95, k=20`） | 3 | `48` / `512` | **309.17** / **308.8**（`307.0–311.7`） | 287.5 | 3.44 | **11.14** | — |
| **Qwen4-35B** | `prose`（`T=0.0`） | 3 | `29` / `512` | **262.47** / **262.6**（`247.6–277.2`） | 244.4 | 2.85 | **10.87** | — |
| **Qwen4-35B** | **`struct`（结构化 JSON，200 对象数组）**（`T=0.0`） | 3 | `108` / `1024` | **607.77** / **601.9**（`599.9–621.5`） | 561.3 | 7.06 | 11.61 | `SUFFIX=0`：`636.7`（`7.31 tpr`, `11.48 ms/r`） |

*Glimmer `struct` 投机接受率达 `92.4%`（`14.83 tpr`）；`LUMENFOLD_SUFFIX_SPEC=0` 实测 `1,039.25 tok/s`（`14.27 ms/r`，SHA-256 `a1b1718e5f70` 逐比特一致）。*

### 5.2 真实 Python 3.12 上下文阶梯（`1K–172K`）、`<48K` 切回与 `>114K` 捞针（`T=0.0`, `cache=0`, `YaRN=OFF`）

![长上下文冷预填充与解码曲线](docs/assets/prefill-curve.svg)

| 长度点与路由模式 | 实际输入 Tok | 客户端 / 服务端 TTFT | 服务端 PP (tok/s) | 客户端 / 服务端 TG | `tpr` (`acc%`) | `ms/r` | 对比 `OLD 171d83a` / 参考 |
|---|---:|---:|---:|---:|---:|---:|---|
| Glimmer `1K`（`PackedTree <48K`） | `1,057` | `183.6` / `162 ms` | `9,222.1` | `309.1` / **309.2** | 4.85 (27.2%) | 15.69 | — |
| Glimmer `4K`（`PackedTree <48K`） | `3,412` | `333.1` / `309 ms` | `13,008.6` | `311.3` / **310.9** | 4.88 (26.9%) | 15.70 | 较 `171d83a` 历史 `213.1` `+45.9%` |
| Glimmer `8K`（`PackedTree <48K`） | `7,826` | `581.1` / `555 ms` | **15,470.0** | `239.9` / **241.0** | 3.97 (21.0%) | 16.47 | — |
| Glimmer `16K`（`PackedTree <48K`） | `17,082` | `1,199.4` / `1,167 ms` | `15,407.4` | `261.9` / **258.2** | 4.38 (24.6%) | 16.96 | 较 `171d83a` 历史 `202.2` `+27.7%` |
| Glimmer `32K`（`PackedTree <48K`） | `31,608` | `2,289.7` / `2,257 ms` | `14,483.4` | `225.7` / **224.1** | 4.06 (21.7%) | 18.12 | 较 `171d83a` 历史 `188.7` `+18.8%` |
| Glimmer `48K`（`PackedTree <48K`） | `37,624` | `2,863.2` / `2,786 ms` | `13,939.5` | `166.0` / **158.9** | 2.47 (29.0%) | 15.54 | — |
| Glimmer `64K`（`~48K 边界`） | `48,889` | `3,824.9` / `3,797 ms` | `13,191.1` | `194.8` / **197.6** | 2.95 (38.0%) | **14.93** | — |
| Glimmer `128K`（`SoloCond >=48K`） | `100,957` | `10,078.5` / `10,001 ms` | `10,244.4` | `204.3` / **192.5** | 3.26 (49.2%) | **16.94** | 较同题 `OLD 166.8` **`+15.4%`** |
| Glimmer `172K`（`SoloCond >=48K`） | `137,585` | `15,853.8` / `15,775 ms` | `8,818.6` | `188.2` / **178.4** | 3.17 (46.3%) | **17.77** | 较同题 `OLD 163.9` **`+8.8%`** |
| Glimmer `216K`（**真实 `172K`**，`SoloCond`） | **`172,328`** | `22,394.7` / `22,348 ms` | `7,784.7` | `181.8` / **181.9** | 3.10 (47.5%) | **17.04** | 较 `171d83a` 历史 `138.1` **`+31.7%`** |
| **Glimmer `4K` 切回**（`<48K`） | `3,412` | `309 ms`（服务端） | `13,141.4` | `311.1` / **312.1** | 4.88 (26.9%) | **15.64** | 与初始 `4K` **100% SHA-256 逐比特一致** |
| **Glimmer `135K` 捞针（`PASS`）** | **`134,947`** | `15,364.3` / `15,322 ms` | `8,906.1` | `316.0` / **305.9** | 6.35 (55.7%) | 20.76 | `GLIMMER-V2-1BF5C39D` 召回（`128t` 上限内） |
| **Qwen4 `114K` 捞针 R1 / R2（`PASS`）** | **`114,443`** | `4,298.8` / `4,283.6 ms` | **27,213–27,300** | `241.9`–`280.4` / **248.7–290.6** | `2.22`–`2.50` | **8.93 / 8.60** | 较 `OLD 225.3` **`+10.4%` R1 / `+29.0%` R2**（PP `+7.1%`） |

### 5.3 零重启弹性并发（`--max-num-seqs auto`, `cache=0`, `preempted = 0`）

每条请求携带互异 Python 片段与独立系统提示词（`100% cache=0`、`0` 懒捕获、空闲 `mapped_slot_vram_bytes = 0`）。Glimmer `B=1/2/4/8`（`~1.2K` 互异 Python，`T=0, TG=128`）披露 `sum_srv_dec`、Decode-Window Agg 与 Agg E2E；Qwen4 `C=16`（`~1K` 互异 Python，`T=1.0, TG=256`）。

![零重启弹性并发吞吐曲线](docs/assets/concurrent-throughput.svg)

| 模型与批宽 | `OLD 171d83a`（`sum` / `ms/r`） | `65873c5` 冷态（`sum` / `decWin` / `E2E`） | `65873c5` 热态（`sum` / `decWin` / `E2E`） | `65873c5` `ms/r` | 对比同场 `OLD` / `9096657` |
|---|---:|---:|---:|---:|---|
| **Glimmer `B=1`**（`128t, T=0`） | `207.8` / `17.32` | **`238.9`** / `238.6` / `162.8` | `229.6` / `228.8` / `168.2` | `15.99` / `15.68` | 冷态 **`+15.0%`**（`-1.33 ms/r`） |
| **Glimmer `B=2`** *（进程首冷）* | `104.2` / `62.84`（`2.868s`） | **`482.3`** / **`476.1`** / `309.4`（`0.827s`） | **`428.3`** / `370.0` / `269.9` | **`14.43`** / `14.74` | 冷态 **`+363%`！冷态超越 `9096657`（`405.6`, `+18.9%`）！** |
| **Glimmer `B=4`**（`128t, T=0`） | `699.7` / `15.80` | `600.4` / `560.0` / `363.4` | `666.8` / `637.2` / `377.5` | `20.89` / `20.98` | 热态 `decWin` `+2.7%`（均输入 `1637` vs `1273`） |
| **Glimmer `B=8`**（`128t, T=0`） | `1,058.4` / `21.73` | **`1,174.5`** / `984.0` / `559.4` | **`1,232.3`** / `922.5` / `521.1` | `21.26` / `20.93` | 冷 **`+11.0%`** / 热 **`+16.4%`（超越 `9096657` `1,141.7`！）** |
| **Qwen4 `C=16`**（`256t, T=1.0`） | `E2E 1,099.0`（`3.727s`） | **`1,844.4`** / `1,408.2` / **`1,115.7`**（`3.671s`） | — | **`20.52`** | **`+1.5%` E2E（`-0.14 ms/r`），`preempted=0`** |

*同一套零保底 `--max-num-seqs auto` 显存池同样支持 `Glimmer-1.5` 无缝扩展至 `C=32`（`4c5f48f` 实测 `2,869.96 tok/s` 解码窗口总吞吐 / `1,281.96` E2E，`preempted=0`）。*

### 5.4 无损门禁、大杂烩混跑、多模态/工具与三级前缀缓存审计（`65873c5`）

![生产韧性实测审计：大杂烩混跑、三级缓存与功能门禁](docs/assets/multi-tenant-dogfood.zh-CN.svg)

- **无损后缀与核心功能门禁（`Glimmer-1.5`）**：`LUMENFOLD_SUFFIX_SPEC=1 vs 0` **4/4 SHA-256 逐比特一致 PASS**（`struct` `a1b1718e5f70`、`conv` `8444d22e3054`、`py1k`、`verbatim_copy` `58f6eb04b680`）；视觉 M-RoPE 两轮 **PASS**（首轮 `275.7` → 次轮 `TTFT 55.5 ms`、**`484.5 tok/s`**，准确识别几何图形与颜色）；工具调用 **PASS**（`HTTP 200`、`228.7 ms`，正确输出 `get_weather`）；`logprobs=true`（`top_logprobs=5`）**PASS**（`39` 个有限非正对数概率，`228.5 ms`）。
- **大杂烩混跑 + `/v1/control/qos` + 飞行中取消（`Glimmer-1.5`，总耗时 `21.65 s`）**：**`10/10`** 非取消全 `HTTP 200`（`1× 140,667t` 捞针 **`PASS`** [`8,100.4` PP / `229.3` TG] + `6×` 对话 + `2×` 视觉 + `1×` VIP `priority=100`）；**`3/3`** 飞行中精准取消（`DELETE 200` → `finish=cancelled`，`0.36–0.47 s`）；**VIP TTFT 客户端 `90.8 ms`**（服务端 `76 ms`）；独立 `:5095` 轮询 **`p95 = 0.52 ms`**；`0` 异常、`0` 抢占。
- **三级前缀缓存（`T=0.0`, `TG=128`，默认 `PREFILL_GRAPH=1`）**：

| 模型与模式 | 输入 / `cache` | `park` / `thaw`（L2 · L3） | 客户端 TTFT（冷 → L1 / L2 / L3） | 服务端解码 | 逐比特一致性状态 |
|---|---:|---:|---:|---:|---|
| **Glimmer-1.5**（`DFlash + Suffix` ON） | `4,284` / `4,284` | `1.99`/`6.41` · `1.89`/`155.85 ms` | `389.0` → **`31.9` / `27.9` / `27.7 ms`** | `267–272` | **6/6 逐比特一致 PASS**（`b037af019755fecd`，`host/disk_restores += 1`） |
| **Qwen4-35B**（`B4 --spec off`, `PREFILL_GRAPH=1`） | `3,498` / `3,498` | `2.14`/`5.35` · `1.91`/`78.01 ms` | `175.8` → **`9.0` / `6.0` / `6.5 ms`** | `267–269` | **6/6 逐比特一致 PASS**（`3419cfeff40a7580`） |
| **Qwen4-35B**（`B1`/`B3-default`/`B3-fullhead` DFlash） | `3,498` / `3,498` | `3.96`/`6.95` · `35.72`/`72.58 ms` | `187.2` → **`9.0` / `7.1` / `7.2 ms`** | `310–311` | 全模式 **VRAM == DDR5 == NVMe 3/3 逐比特一致**；冷/热 DFlash 说明见第 4 节 |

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
| `--ablation-file`, `--ablation-scale`, `--no-ablation` | 内置 `1.0` | FP32 方向消融（单趟融合、`48` 寄存器 / `2 CTAs/SM`，按前缀缓存命名空间隔离） |
| `--vision`, `--offload-vision`, `--vision-fp8` | 关 | C++ 视觉塔、零空闲 ViT 显存卸载、`MXFP8` 视觉投影 |
| `--enable-prefix-caching`, `--prefix-cache-{host,disk}-gb` | 关 | L1 显存 Radix + L2 锁页 DDR5 + L3 `O_DIRECT` `xxHash64` NVMe |
| `LUMENFOLD_NVFP4_WINDOW_GEMM` / `LUMENFOLD_NVFP4_A16_W4A4_MIN_T` | `1` / `17` | TMA Split-K（`T <= 16`）与原生 `W4A4` FP4×FP4 切换阈值 |
| `LUMENFOLD_NVFP4_FUSED_SOFTCAP` / `LUMENFOLD_ATTN_BATCH_WAVES` | `1` / `1` | `nvfp4_sliced_k` 内融合 `out_mult + logit_softcap` 与 `B > 1` 单波次 GQA 钳制 |
| `LUMENFOLD_NVFP4_UNIFORM_SPLITS` / `LUMENFOLD_NVFP4_FUSE_GATE` | `1` / `1` | 64-key `UniformPages`（含 FP8 SWA 钳制）与融合 Sigmoid 门控 |
| `LUMENFOLD_SUFFIX_SPEC` / `LUMENFOLD_DFLASH_TREE_MAX_CTX` | `1` / `49152` *(稠密)* | 保守原样 `SuffixAutomaton` 跳草稿与稠密 `>= 48K` 5 臂 `SoloCond` 路由（QSA/GDN 为 `0`） |
| `LUMENFOLD_DFLASH_LOCAL_KV_FP8` / `LUMENFOLD_DFLASH_HOST_CODEBOOKS` | `0` / `0` | `0` 保持 `BF16` DFlash 局部环与 GPU 显存码本（`1` 切回 FP8 / 主机内存回退） |

- **运维提示**：`Muse-Glimmer-1.5` 转换要求 ModelOpt `MIXED_PRECISION` safetensors（`NVFP4` MLP + `W4A16_NVFP4` 注意力/词头）；WSL2 下过大的主机/媒体缓存配额可能触及锁页上限；`qwen4exp` 每会话固定占 ~50+ MiB BF16 GDN 状态（`< 2K` 短闲置会话建议 `DELETE` + 冷重算）。
- **验证脚本**：[`bench/glimmer15_verify.py`](bench/glimmer15_verify.py) · [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) · [`bench/dogfood_suite.py`](bench/dogfood_suite.py) · [`bench/soak_suite.py`](bench/soak_suite.py)。

---

## 9. 许可证与上游致谢

基于 **Apache-2.0** 开源（[`LICENSE`](LICENSE)）。本项目是 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，衍生自 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)）的独立社区衍生版本，吸收了改编自 [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all) 的 Apache-2.0 扩展、[`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`gpillon/ignis`](https://github.com/gpillon/ignis) 的 MIT 算子/调度组件及 SGLang 的 Apache-2.0 前缀缓存逻辑；与任何上游组织无隶属或背书关系，详见 [`NOTICE`](NOTICE)。
