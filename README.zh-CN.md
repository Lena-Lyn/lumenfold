# Lumenfold

**零 Python 依赖的 C++20 / CUDA 20 通用弹性本地推理引擎 —— 将消费级与工作站 GPU（`sm_120a` Blackwell、`sm_90a` Hopper、`sm_89` Ada）打造成面向云端 SOTA 编排器的极限性能本地算力节点。**

[English](README.md) | **简体中文** · **实测发布构建：** `v5` RC（`liblumenfold.so` `43f08f09`，**`OVERALL: PASS`** —— `0` 失败、`0` 异常、双模型 100% 默认参数）

- **深度文档：** [Architecture (EN)](docs/architecture.md) · [架构设计 (ZH)](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

![云端 SOTA 编排器与本地弹性 GPU 算力节点（苦涩的教训架构）](docs/assets/distributed-worker-pool.zh-CN.svg)

---

## 1. 为什么构建 Lumenfold

传统本地推理栈长期迫使开发者二选一：要么只优化单路对话让 DDR5 与 NVMe 闲置，要么静态切分显存槽位把上下文上限腰斩，一旦负载从单路深思考切换为多 Agent 突发并发就必须重启进程。

Lumenfold 将 GPU 显存、锁页 DDR5 与 `O_DIRECT` NVMe 统一为**一套零保底弹性算力池**，并通过物理隔离的 HTTP 控制面将 100% 调度策略权交还给上层云端 SOTA 编排器或人类客户端：

1. **零保底弹性 CUDA VMM（`--max-num-seqs auto`，`floor_slots = 0`）**：基于 CUDA 驱动层 VMM（`cuMemMap`/`cuMemUnmap`）暴露 **`128` 个虚拟槽位**，空闲时不预扣任何单槽显存（双旗舰启动空闲与压测后空闲均实测 `mapped_slot_vram_bytes = 0`）。同一进程无缝从单路 `1M` 深思考伸缩至 **`C=64`** 异构突发 —— **零重启、零抢占**。
2. **原生 `1M` 纯显存上下文（`--max-model-len auto`，`YaRN = OFF`）**：逻辑上下文严格锁定原生 **`1,048,576` tokens**（`yarn_enabled = false`、`rope_scaling_factor = 1.0`），底层由 64-token 分页 `NVFP4`/`FP8`/`INT8`/`BF16` KV 池承载，零静态切分、零静默 RoPE 拉伸。
3. **单路带宽屋顶线 + `C=64` Tensor Core 吞吐兼得**：融合 Blackwell `sm_120a` `W16` 单遍 KV 扫描、寄存器减半的 `nvfp4_window_gemm`、SM120 Cluster DSMEM 融合 `reduce_ks + directional_ablate`、`SoloCond` 与 `C=64` 平滑缩放 —— 单张 32 GiB GPU 同进程兼得高达 **`316.8 / 522.2 tok/s`** 单路对话、**`1,023.3 tok/s`** 结构化 JSON（原样长复制 **`1,119.9 tok/s`**）、Glimmer 热批 `B=8` **`1,352.6 tok/s`**，以及 `C=64` **`2,159.7 E2E / 3,447.5 decWin`（`conv`）** 至 **`3,964.9 E2E / 5,954.4 decWin`（`struct`）**。
4. **支持跨午夜存活的三级前缀缓存（`VRAM / 16 GiB DDR5 / 16 GiB O_DIRECT NVMe`）**：活跃算子仅直读 L1 显存（64-token Radix 树、2-hit 晋升、SHA-256 链式键）。具名 `session_id` 会话驻留显存后**绝不隐式驱逐**；编排器可显式 `park`/`thaw` 至锁页 DDR5（`HostKvPool`）或 `4 KiB` 对齐 `O_DIRECT` NVMe（`FileKvStore`、`SGK2`、双 `xxHash64`），也可 `DELETE` 短会话、靠 **`15K–27.7K tok/s`** 冷预填充瞬间重算。默认关闭隐式 `strftime_now()` 日期注入（**Option A**），确保跨 `00:00` 午夜绝不引发整池前缀缓存雪崩失效。
5. **物理隔离“苦涩的教训”控制面（`--control-port 5095`）**：在独立端口与 16 线程池暴露 **11 个 `/v1/control/*` 原语与 `/health`**（混跑峰值轮询 **`p95 = 0.55 ms`**）。引擎只提供 27 项精确物理遥测与确定性原语（`/priority`、`/requests` 秒停、`/park`、`/thaw`、`/qos` VIP 隔离），100% 调度策略归外部编排器。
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

## 3. Blackwell `sm_120a` 核心工程升级（`v5` RC `43f08f09`）

强制要求 **CUDA `>= 13.0`**（185 个 W8/NVFP4 内核声明 49–97 KiB 静态共享内存）。本发布版本落地六大 Blackwell `sm_120a` 与运行时升级：

- **`W16` 1× 单遍 KV 扫描与全局 NVFP4 解耦**：长上下文下将分页 NVFP4 全局 KV 访存压至单遍扫描并与 SWA 环解耦 —— 将 Glimmer `8K/16K/32K/64K` 提至 **`271.0 / 272.0 / 228.8 / 199.6 tok/s`**，真实 `172K`（`172,317t`）刷新历史纪录达 **`196.3 tok/s`**（客户端 `206.1`）。
- **`nvfp4_window_gemm` 寄存器减半（`207 → 96–124 regs`，`0` 溢出）与 `o_proj KS=4`**：显著压低小 `T` TMA Split-K 投影寄存器压力且零栈溢出，配合 `o_proj KS=4` 切分 —— Glimmer `conv_T0` 达 **`316.8 tok/s`**（`14.02 ms/r`），`prose_T0.6` 达 **`218.3 tok/s`**（领先 `Basalt int8` `199` **`+9.7%`**）。
- **SM120 Cluster DSMEM 融合 `reduce_ks + directional_ablate` 与 `argmax` PDL 计算引擎清零（`-50 µs` 停顿）**：利用 Blackwell Cluster DSMEM 将 Split-K 归约与 104 向量 FP32 方向消融合二为一，并以 PDL Compute-Engine 清零彻底省去 `argmax` 同步停顿。
- **`B >= 2` `dflash_head_topk TileTokens=32`（`cols <= 64`）+ `fused_split / swiglu T=32` 与保守 `SuffixAutomaton`**：大幅加速批处理草稿与 MLP 尾声 —— **`Warm B=8 = 1,352.6 tok/s`**（历史新纪录，领先 `9096657` `+211`）、**`Cold B=2 = 430.6 tok/s`**（`0` 卡顿、`11.7–16.3 s` 启动、`graphs 66/256 MiB`），原样长复制 **`verbatim_copy_T0 = 1,119.9 tok/s`**（`12.67 ms/r`、`14.19 tpr`、SHA 逐比特一致）。
- **`Qwen4` `SoloCond` + `C=64` 零悬崖并发栈**：统筹 `SoloCond`（`conv_T0` **`464.9 均 / 500.0 中位 / 522.2 峰值`**，`5.72 ms/r`；`struct_T0` **`1,023.3`**，`6.89 ms/r`）、`C=64` 平滑缩放、`LUMENFOLD_CHECKPOINT_MAX_CONCURRENCY=16`（`C=64` 显存直降 `862–924 MiB`，剩余 `1.24 GiB`）、稀疏 MoE `LUMENFOLD_SPARSE_MOE_TRTLLM_MIN_T=64`、QSA `FP8 MMA` 与 `cluster_topk <= 512`、Decode `W8A8` 及 `B > 1` 融合 GDN 卷积 —— 根治此前 `C=64` `-67%` 吞吐断崖与 `7.90 s` TTFT 停顿（`Q4_struct C=64`：**`3,964.9 E2E / 5,954.4 decWin`**，**TTFT `1,381–1,384 ms` —— 全 64 路仅 `3 ms` 极平抖动！**）。
- **Option A 跨午夜前缀缓存存活（`--template-date` / `chat_template_kwargs.current_date`）**：默认关闭聊天模板隐式 `strftime_now()` 日期注入（默认 `"Say OK."` **`144t`**，显式传入 `current_date` 为 **`155t (+11t)`**，OpenAI 与 Anthropic 双协议均支持），确保跨 `00:00` 午夜绝不冲刷三级前缀缓存。

![单轮解码解剖与 48K 动态缩放](docs/assets/round-anatomy.svg)

---

## 4. 评测方法论与反造假公开声明

第 5 节全部数据逐字取自单卡 **RTX 5090（32,607 MiB）** 上的 `v5` RC 双模型硅片验证（`liblumenfold.so` `43f08f09`、`lumenfold-engine` `5b5110af`，**`OVERALL: PASS`** —— `0` 脚本失败、`0` CUDA/OOM/段错误，双模型 **100% 默认参数**）：

1. **二进制与动态库强溯源**：全部 **3/3 次启动**（`glimmer_main`、`qwen4_main`、`qwen4_b4_specoff`）均通过 `/proc/$PID/maps`（`liblumenfold.so`）与 `/proc/$PID/exe`（`lumenfold-engine`）SHA-256 强断言校验；测试前后 GPU 计算进程均为 `0`。
2. **双源互验与零缓存作弊**：所有数据同时采信独立客户端 SSE 计时与 `lumenfold-engine` 服务端原始日志；每次冷测前显式调用 `POST /v1/control/prefix-cache/clear {"tier": "all"}` 并断言 100% 冷测日志均为 **`cache=0` / `reuse=full_reset`**。
3. **真实非重复语料与严格题型分账**：`1K–172K` 上下文阶梯与 `>114K` 捞针全部拼接真实 Python 3.12 标准库 `.py` 文件（零重复填充）；日常对话（`conv`、`prose`、`zh`）与 Python 代码严格区别于 **结构化 JSON（200 对象数组）**（`struct`）及 **原样长复制**（`verbatim_copy`），完整披露均值、中位与 `最小–最大`，零 `k=0` 标题注水。
4. **诚实权衡与架构边界透明披露**：
   - **Glimmer `struct_T0_low` 轨迹说明**：`893.6 tok/s`（`12.48 tpr`、`13.97 ms/r`、`r1==r2` 一致）单轮耗时快于 `v3`（`13.97` vs `14.56 ms/r`），但因贪婪轨迹接受率差异（`12.48` vs `14.83 tpr`）总速低于 `v3` `1,018.3` / Basalt `999`。
   - **`Qwen4` `C=64` 瞬时接入队列**：64 路同时涌入 HTTP 时在分块预填充接入瞬间可见短暂 `queued = 15`（`conv`）/ `24`（`struct`），随后全部 64 路同步锁步运行于 `active = 64`（`64/64 dflash`、`0` 抢占、余 `1.24 GiB` 显存）且尾延迟极平（`p95 == max`）。
   - **`Qwen4` 32 GiB `1M` 边界与 `FileKvStore` 重启非持久化**：`Qwen4`（权重 `21.19 GiB`、空闲 `auto` 报 `1,179,648` KV tokens、余 `7.05 GiB`）在 32 GiB 卡上无法单次装下完整 `1M` 预填充 + 工作区 + `512 MiB` 余量（请配合 DDR5/NVMe 换入换出或限制 `--max-model-len`；Glimmer 持有 `2,834,432` KV tokens、余 `10.72 GiB`）。L3 NVMe（`FileKvStore`）服务进程内显式 `park`/`thaw` 与 LRU 溢出，冷重启后**不会**自动回填内存 Radix 树。
   - **三级缓存确定性**：`Muse-Glimmer-1.5` 在默认 `DFlash-2` + `SuffixAutomaton` 全开下达成 **6/6 逐比特一致（`89c10ef8d0aeef68`）**；`Qwen4` 在 `B4 --spec off`（默认 `PREFILL_GRAPH=1`）下达成 **6/6 逐比特一致（`f63889409b4ab44d`）**，跨层序列化零损；投机解码场景如需严格跨批贪婪确定性请使用 `--batch-invariant`（会关闭 `--spec` 与前缀缓存）。

---

## 5. RTX 5090 实测基准（`v5` RC `43f08f09`，100% 默认参数）

统一启动参数：`--vision --offload-vision --max-num-seqs auto --max-model-len auto --kv-capacity auto --elastic-kv --kv-admission ondemand --kv-cache-dtype nvfp4 --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 --spec dflash --spec-adaptive --control-port 5095`（`Glimmer`：`--draft-tokens 15`、104 消融 ON；`Qwen4`：`--vision-fp8 --draft-tokens 7`）。

![RTX 5090 双旗舰模型实测对比](docs/assets/dual-model-5090.svg)

### 5.1 单路实测基准（`B=1`，每次运行前确认 `cache=0`）

| 模型 | 题型与采样 *（严格标注）* | `n` | 输入/生成 | `v5` 服务端 均值 / 中位（`最小–最大`）tok/s | 客户端中位 | `tpr` | `ms/r` | 说明 / 对照 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Glimmer-1.5** | `conv`（`T=0.0`, `low`） | 2 | `164` / `512` | **316.80** / **316.8**（`313.7–319.9`） | 306.3 | 4.44 | **14.02** | 较 `v3`（`293.3`）**`+23.5`**，`r1==r2` 一致 |
| **Glimmer-1.5** | `conv`（`T=0.6, p=0.95, k=20`, `low`） | 3 | `164` / `512` | **276.43** / **264.8**（`256.1–308.4`） | 255.7 | 3.87 | **14.02** | 峰值 **`308.4`**；超越 `v3`（`275.9`） |
| **Glimmer-1.5** | `prose`（`T=0.6, p=0.95, k=20`, `low`） | 2 | `148` / `512` | **218.30** / **218.3**（`207.8–228.8`） | 210.4 | 3.04 | **13.95** | **领先 Basalt `199` 达 `+9.7%`！** |
| **Glimmer-1.5** | `zh`（`T=0.0`, `low`, 中文） | 2 | `168` / `512` | **218.40** / **218.4**（`216.2–220.6`） | 210.3 | 3.04 | **13.92** | `r1==r2` 一致 |
| **Glimmer-1.5** | **`struct`（结构化 JSON，200 对象数组）**（`T=0.0`, `low`） | 2 | `223` / `1024` | **893.60** / **893.6**（`892.8–894.4`） | 868.9 | 12.48 | **13.97** | `r1==r2` 一致 *（详见第 4 节说明）* |
| **Glimmer-1.5** | **`verbatim_copy`（原样长复制）**（`T=0.0`） | 2 | `702` / `512` | **1,119.85** / **1,119.9**（`1,111.3–1,128.4`） | 1,102.9 | **14.19** | **12.67** | **新纪录（较 `v3` `+61.7`），SHA 一致** |
| **Qwen4-35B** | `conv`（`T=0.0`, `SoloCond`） | 3 | `48` / `512` | **464.93** / **500.0**（`372.6–522.2`） | 485.4 | 2.64 | **5.72** | 峰值 **`522.2 tok/s`** |
| **Qwen4-35B** | `conv`（`T=0.6, p=0.95, k=20`, `SoloCond`） | 3 | `48` / `512` | **469.00** / **494.6**（`404.3–508.1`） | 481.4 | 2.70 | **5.78** | 峰值 **`508.1 tok/s`** |
| **Qwen4-35B** | `prose`（`T=0.0`, `SoloCond`） | 2 | `29` / `512` | **390.15** / **390.2**（`384.2–396.1`） | 377.4 | 1.98 | **5.09** | 单轮低于 `5.1 ms` |
| **Qwen4-35B** | **`struct`（结构化 JSON，200 对象数组）**（`T=0.0`） | 2 | `108` / `1024` | **1,023.25** / **1,023.3**（`1,016.2–1,030.3`） | 998.4 | 7.05 | **6.89** | 结构化 JSON 破 **`1,000+ tok/s`** |

### 5.2 真实 Python 3.12 长上下文阶梯（`1K–172K`, `W16` 单遍扫描）与 `>114K` 捞针（`T=0`, `cache=0`, `YaRN=OFF`）

![长上下文冷预填充与解码曲线](docs/assets/prefill-curve.svg)

| 长度点与路由模式 | 实际输入 Tok | 客户端 / 服务端 TTFT | 服务端 PP (tok/s) | 客户端 / 服务端 TG | `tpr` (`acc%`) | `ms/r` | 亮点 |
|---|---:|---:|---:|---:|---:|---:|---|
| Glimmer `1K`（`PackedTree`） | `1,046` | `186.1` / `166 ms` | `8,548.2` | `301.8` / **303.7** | 4.38 (24.7%) | **14.42** | 较 `v3` `-1.27 ms/r` |
| Glimmer `4K`（`PackedTree`） | `3,401` | `346.8` / `319 ms` | `12,324.3` | `254.7` / **254.6** | 4.06 (21.7%) | 15.95 | `4K` 切回 **`269.3`**（SHA 一致） |
| Glimmer `8K`（`PackedTree`） | `7,815` | `574.2` / `549 ms` | **15,619.2** | `269.8` / **271.0** | 4.10 (21.3%) | **15.13** | 较 `v3` `+30.0 tok/s` |
| Glimmer `16K`（`PackedTree`） | `17,071` | `1,194.5` / `1,167 ms` | `15,376.7` | `272.7` / **272.0** | 4.23 (23.0%) | **15.55** | 较 `v3` `+13.8 tok/s` |
| Glimmer `32K`（`PackedTree`） | `31,597` | `2,284.9` / `2,256 ms` | `14,501.0` | `227.1` / **228.8** | 3.71 (19.9%) | **16.22** | 较 `v3` `-1.90 ms/r` |
| Glimmer `64K`（`~48K 边界`） | `48,878` | `3,829.3` / `3,767 ms` | `13,293.5` | `208.0` / **199.6** | 3.07 (28.2%) | **15.38** | 超越 `v3`（`197.6`） |
| Glimmer `127K`（`SoloCond >=48K`） | `126,593` | `13,573.7` / `13,538 ms` | `9,458.0` | `165.6` / **167.5** | 2.80 (27.6%) | **16.72** | `W16` 1× KV 扫描 |
| Glimmer **`172K`**（`SoloCond >=48K`） | **`172,317`** | `21,816.3` / `21,742 ms` | `7,999.9` | **206.1** / **196.3** | 3.41 (35.2%) | **17.37** | **历史新纪录**（超越 `v3 181.9`、`9096657 192.2`） |
| **Glimmer `135K` 捞针（`PASS`）** | **`134,934`** | `15,081.7` / `15,049 ms` | `9,066.1` | `346.2` / **339.8** | 5.89 (41.1%) | **17.33** | `in_content=True`（较 `v3` `+33.9 tok/s`） |
| **Qwen4 `114K` 捞针 R1 / R2（`2/2 PASS`）** | **`114,447`** | `4,216.9` / `4,226.7 ms` | **27,756 / 27,679** | `225.7` / **331.2** → **236.8 / 352.7** | `2.05` / `2.47` | **8.66 / 7.00** | `in_content=True`（热频 **`352.7 tok/s`**） |

### 5.3 零重启弹性并发（`Glimmer B=1..8` 与 `Qwen4 C=16 / 32 / 64` 零悬崖）

全部请求在同一个 `--max-num-seqs auto` 进程中冷启动运行（`cache=0`、`0` 重启、`0` 抢占、空闲槽显存 `0`）。`Qwen4` `C=16/32/64`（`TG=256`、**`64/64 dflash`**、`0 n/a`）彻底抹平了此前 `C=64` `-67%` 吞吐断崖与 `7.90 s` TTFT 停顿（满 64 路仍余 **`1.24 GiB`** 显存！）：

![零重启弹性并发吞吐曲线](docs/assets/concurrent-throughput.svg)

| 模型与并发度 | `E2E tok/s` | `decWin tok/s` | `sum_srv` | `wall` | `TTFT p50 / p95 / max` | `slot / freeMin` | `tpr / ms/r` | 亮点 |
|---|---:|---:|---:|---:|---|---|---:|---|
| **Glimmer 首冷 `B=2`**（`~1.2K, 128t`） | `264.4` | `399.8` | **430.6** | `0.968 s` | `327.8 / 327.9 / 327.9 ms` | — | `3.04 / 14.16` | **零卡顿**（启动 `11.7–16.3 s`，图仅 `66/256 MiB`） |
| **Glimmer 热批 `B=1 / 2 / 4`**（`128t`） | `163 / 282 / 355` | `221 / 435 / 578` | **`223.5 / 439.8 / 704.7`** | `0.79 / 0.91 / 1.44 s` | `207 / 318 / 555 ms` (p50) | — | `15.26 / 13.57 / 17.56 ms/r` | 线性平滑扩展 |
| **Glimmer 热批 `B=8`**（`128t`） | `580.9` | **1,103.4** | **1,352.6** | `1.763 s` | `834.6 / 835.4 / 835.4 ms` | — | `3.21 / 18.99` | **历史新纪录**（较 `v3` `+120`，较 `9096657` `+211`） |
| **Qwen4 `conv C=16`**（`T=1.0, 256t`） | **1,351.6** | **1,577.3** | `2,006.6` | `3.030 s` | `434 / 438 / 438 ms` | `2,344 / 4,299 MiB` | `2.46 / 19.57` | `16/16 dflash`，`pre=0` |
| **Qwen4 `conv C=32`**（`T=1.0, 256t`） | **1,923.5** | **2,541.5** | `3,402.7` | `4.259 s` | `1,036 / 1,051 / 1,051 ms` | `3,322 / 3,273 MiB` | `2.37 / 22.29` | `32/32 dflash`，`pre=0` |
| **Qwen4 `conv C=64`**（`T=1.0, 256t`） | **2,159.7** | **3,447.5** | **4,812.0** | **7.586 s** | **`2,834 / 2,972 / 2,986 ms`** | **`5,346 / 1,243 MiB`** | `2.27 / 30.30` | **`64/64 dflash`**、**省 `924 MiB` 显存**、**`3.3×` 余量** *（消除 `7.90s` 停顿）* |
| **Qwen4 `struct C=16`**（`T=0, 256t`） | **2,521.7** | **2,900.5** | `4,042.6` | `1.624 s` | `212 / 213 / 213 ms` | `2,346 / 4,281 MiB` | `5.13 / 20.28` | `16/16 dflash`，`pre=0` |
| **Qwen4 `struct C=32`**（`T=0, 256t`） | **3,140.8** | **3,974.7** | `4,728.9` | `2.608 s` | `547 / 549 / 550 ms` | `3,388 / 3,239 MiB` | `3.05 / 20.65` | `32/32 dflash`，`pre=0` |
| **Qwen4 `struct C=64`**（`T=0, 256t`） | **3,964.9** | **5,954.4** | **8,150.9** | **4.132 s** | **`1,381 / 1,384 / 1,384 ms`** | **`5,350 / 1,237 MiB`** | `3.57 / 28.00` | **全 64 路仅 `3 ms` 极平 TTFT！较 `v4` `decWin +58.3%`！** |

### 5.4 功能门禁、大杂烩混跑、三级前缀缓存与实机终端截图（`v5` RC `43f08f09`）

![生产韧性实测审计：大杂烩混跑、三级缓存与功能门禁](docs/assets/multi-tenant-dogfood.zh-CN.svg)

- **Option A 与核心功能门禁（`Glimmer-1.5`）**：启动 **`16.30 s`**（`res 9.79 s`、`graphs 66/256 MiB`、余 `10.72 GiB`），启动与压测后空闲 `mapped_slot_vram_bytes` 均为 `0`（`11.17 GiB` / `10.92 GiB`）；Option A 实测通过（`"Say OK."` 默认 **`144t`**，显式 `current_date` 为 **`155t (+11t)`**）；视觉两轮 **PASS**（首轮 `331.9` → 次轮 **`TTFT 37.5 ms / TG 499.5 tok/s`**）；工具调用 **PASS**（`get_weather`，`226 ms`）；`logprobs=true` **PASS**（`40` 有限值，`387.9 tok/s`）。
- **大杂烩混跑 + `/v1/control/qos` + 飞行中取消（总耗时 `21.08 s`）**：**`10/10`** 非取消全 `HTTP 200`（`1× 140,656t` 捞针 **`PASS`** [`8,345.8` PP / `266.7` TG] + `6×` 对话 + `2×` 视觉 + `1×` VIP `priority=100`）；**`3/3`** 飞行中精准取消（`DELETE 200` → `finish=cancelled`，`0.35–0.46 s`）；**VIP TTFT `170.2 ms`**（服务端 `156 ms`）；独立 `:5095` 轮询 **`p95 = 0.55 ms`**；`0` 异常、`0` 抢占。
- **三级前缀缓存（`T=0.0`, `TG=128`，默认 `PREFILL_GRAPH=1`）**：

| 模型与模式 | 输入 / `cache` | `park` / `thaw`（L2 · L3） | 客户端 TTFT（冷 → L1 / L2 / L3） | 服务端解码 | 逐比特一致性状态 |
|---|---:|---:|---:|---:|---|
| **Glimmer-1.5**（100% 默认参数） | `4,273` / `4,273` | `1.95`/`6.60` · `2.25`/`106.0 ms` | `385.6` → **`29.9` / `25.6` / `26.4 ms`** | `295–313` | **6/6 逐比特一致 PASS**（`89c10ef8d0aeef68`，`host/disk_restores += 1`） |
| **Qwen4-35B**（`B4 --spec off`, `PREFILL_GRAPH=1`） | `3,498` / `3,498` | `2.17`/`5.20` · `2.05`/`74.24 ms` | `179.0` → **`8.4` / `7.0` / `6.3 ms`** | `268–270` | **6/6 逐比特一致 PASS**（`f63889409b4ab44d`，空闲槽显存 `0`） |

#### 实机终端验证截图（`v5` RC `43f08f09`）

![Muse-Glimmer-1.5 v5 实机终端基准验证截图](docs/assets/terminal_bench_glimmer_v5.png)

![Qwen4-35B-A3B v5 实机终端基准验证截图](docs/assets/terminal_bench_qwen4_v5.png)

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

# OpenAI / Anthropic 推理 (:5094) — 按需经 chat_template_kwargs.current_date 注入日期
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
| `--template-date` / `--no-template-date` / `LUMENFOLD_TEMPLATE_DATE` | `0`（关） | Option A 跨午夜前缀缓存存活（关闭隐式 `strftime_now()`；按需经 `chat_template_kwargs.current_date` 注入） |
| `--kv-cache-dtype`, `--spec`, `--draft-tokens`, `--spec-adaptive` | `auto` / 关 | `nvfp4`/`fp8`/`int8`/`bf16` KV；`dflash`/`mtp` 与自适应控制器 |
| `--ablation-file`, `--ablation-scale`, `--no-ablation` | 内置 `1.0` | FP32 方向消融（SM120 Cluster DSMEM 融合 `reduce_ks + ablate`，按前缀键隔离） |
| `--vision`, `--offload-vision`, `--vision-fp8` | 关 | C++ 视觉塔、零空闲 ViT 显存卸载、`MXFP8` 视觉投影 |
| `--enable-prefix-caching`, `--prefix-cache-{host,disk}-gb` | 关 | L1 显存 Radix + L2 锁页 DDR5 + L3 `O_DIRECT` `xxHash64` NVMe |
| `LUMENFOLD_CHECKPOINT_MAX_CONCURRENCY` | `16` | 高并发下限制热检查点显存预占（`C=64` 实测省 `862–924 MiB` 显存） |
| `LUMENFOLD_SPARSE_MOE_TRTLLM_MIN_T` | `64` | 大批稀疏 MoE 解码切换 SM120 TRT-LLM 分组 CUTLASS 算子阈值 |
| `LUMENFOLD_NVFP4_WINDOW_GEMM` / `LUMENFOLD_NVFP4_FUSED_SOFTCAP` | `1` / `1` | 寄存器减半 TMA Split-K（`96–124 regs`, `0` 溢出）与融合 `out_mult + logit_softcap` |
| `LUMENFOLD_NVFP4_UNIFORM_SPLITS` / `LUMENFOLD_ATTN_BATCH_WAVES` | `1` / `1` | 64-key `UniformPages`（含 `W16` 单遍 KV 扫描）与 `B > 1` 单波次 GQA 钳制 |
| `LUMENFOLD_SUFFIX_SPEC` / `LUMENFOLD_DFLASH_TREE_MAX_CTX` | `1` / `49152` *(稠密)* | 保守原样 `SuffixAutomaton` 跳草稿与稠密 `>= 48K` `SoloCond` 路由（QSA/GDN 为 `0`） |
| `LUMENFOLD_DFLASH_LOCAL_KV_FP8` / `LUMENFOLD_DFLASH_HOST_CODEBOOKS` | `0` / `0` | `0` 保持 `BF16` DFlash 局部环与 GPU 显存码本（`1` 切回 FP8 / 主机内存回退） |

- **运维提示**：`Muse-Glimmer-1.5` 转换要求 ModelOpt `MIXED_PRECISION` safetensors（`NVFP4` MLP + `W4A16_NVFP4` 注意力/词头）；WSL2 下过大的主机/媒体缓存配额可能触及锁页上限；`qwen4exp` 每会话固定占 ~50+ MiB BF16 GDN 状态（`< 2K` 短闲置会话建议 `DELETE` + 冷重算）。
- **验证脚本**：[`bench/glimmer15_verify.py`](bench/glimmer15_verify.py) · [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) · [`bench/dogfood_suite.py`](bench/dogfood_suite.py) · [`bench/soak_suite.py`](bench/soak_suite.py)。

---

## 9. 许可证与上游致谢

基于 **Apache-2.0** 开源（[`LICENSE`](LICENSE)）。本项目是 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，衍生自 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)）的独立社区衍生版本，吸收了改编自 [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all) 的 Apache-2.0 扩展、[`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`gpillon/ignis`](https://github.com/gpillon/ignis) 的 MIT 算子/调度组件及 SGLang 的 Apache-2.0 前缀缓存逻辑；与任何上游组织无隶属或背书关系，详见 [`NOTICE`](NOTICE)。
