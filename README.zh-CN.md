# Lumenfold

**零 Python 依赖的 C++20 / CUDA 20 通用弹性本地推理引擎 —— 将消费级与工作站 GPU（`sm_120a` Blackwell、`sm_90a` Hopper、`sm_89` Ada）打造成面向云端 SOTA 编排器的极限性能本地算力节点。**

[English](README.md) | **简体中文** · **实测构建：** `perf/dignity-v8`（`2026-12-27`，承接 `0b16c18`/`3e38b82` 的全 15 目标 ODR 安全重编；保留 `v7` `dd490e39` / `22c2a3e` 与 `v5` `43f08f09` 历史标注基线）

- **深度文档：** [Architecture (EN)](docs/architecture.md) · [架构设计 (ZH)](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

![云端 SOTA 编排器与本地弹性 GPU 算力节点（苦涩的教训架构）](docs/assets/distributed-worker-pool.zh-CN.svg)

---

## 1. 为什么构建 Lumenfold

传统本地推理栈长期迫使开发者二选一：要么只优化单路对话让 DDR5 与 NVMe 闲置，要么静态切分显存槽位把上下文上限腰斩，一旦负载从单路深思考切换为多 Agent 突发并发就必须重启进程。

Lumenfold 将 GPU 显存、按 `MemAvailable` 自适应钳制的锁页 DDR5 与跨重启持久化的 `O_DIRECT` NVMe 统一为**一套零保底弹性算力池**，并通过物理隔离的 HTTP 控制面将 100% 调度策略权交还给上层云端 SOTA 编排器或人类客户端：

1. **零保底弹性 CUDA VMM（`--max-num-seqs auto`，`floor_slots = 0`）**：基于 CUDA 驱动层 VMM（`cuMemMap`/`cuMemUnmap`）暴露 **`128` 个虚拟槽位**，空闲时不预扣任何单槽显存（启动与压测后空闲 `mapped_slot_vram_bytes = 0`）。配合 `0b16c18`/`3e38b82` 引入的惰性零保底 `GpuPrefixStorage` 与基于真实空闲显存动态增长/驱逐的 `PrefillGraphFamily`，同一进程无缝从单路 `1M` 深思考伸缩至 **`C=64`** 异构突发 —— **零重启、零抢占**。
2. **原生 `1M` 纯显存上下文（`--max-model-len auto`，`YaRN = OFF`）**：逻辑上下文严格锁定原生 **`1,048,576` tokens**（`yarn_enabled = false`、`rope_scaling_factor = 1.0`），底层由 64-token 分页 `NVFP4`/`FP8`/`INT8`/`BF16` KV 池承载，零静态切分、零静默 RoPE 拉伸、深度思考恒定全开（`--thinking-retention all`）、零输出截断。
3. **单路带宽屋顶线 + 常驻 MXFP8 视觉 + `C=64` 吞吐兼得**：在 `perf/dignity-v8`（`2026-12-27`，Wave 4）上，**Muse-Glimmer-1.5** 综合均值 `_MEAN` **`343.9 tok/s`**（较 Wave 3 `323.9` **`+6.2%`**），全思考 `T=1.0, top_p=0.95, top_k=64` `chat_en` **`266.8 tok/s`** / `chat_zh` **`236.9 tok/s`**、`struct_t0` **`555.9 tok/s`**（`struct_t0_512` **`563.7`**）、`cu_img` **`315.9 tok/s`**、共享前缀 `B=8` **`1,244.2 tok/s`**（`sum_dec=1,814.6`）、`53K–101K` 短追问 TTFT 提速 **`2.22–2.54×`**（`capy-flash` Split-KV）；常驻 MXFP8 ViT（`2,064,384` KV tokens，余 **`6.48 GB`**）将 `1280×720` 冷视觉 TTFT 压至 **`11,128 → 305 ms`（`36.5×`）**（新图 `212.7 ms`，热 `110 ms`）。**Qwen4-35B-A3B** 实测 `conv_t0` **`432.5 tok/s`**、`prose_t1` **`425.3 tok/s`**、`zh_t1` **`414.6 tok/s`**、`struct_t0` **`688.0 tok/s`**、共享前缀 `B=8` **`1,123.5 tok/s`**（`sum_dec=1,503.0`）、`1280×720` 新图 TTFT **`121.0 ms`（`-43.5%`）**。
4. **支持跨午夜与跨重启恢复的三级前缀缓存（`VRAM / DDR5 / O_DIRECT NVMe`）**：活跃算子仅直读 L1 显存（64-token Radix 树、2-hit 晋升、SHA-256 链式键）。具名 `session_id` 会话驻留显存后**绝不隐式驱逐**；DDR5 主机池自动按实时 `MemAvailable` 钳制（35 GiB WSL2 下自动钳至 **`8.60 GiB`**）；L3 `O_DIRECT` NVMe（`FileKvStore`、`SGK2`、双 `xxHash64`）新增 **`prefix_index.v1.bin`** 持久化索引，冷重启后自动恢复（Glimmer **`29` 条 / `4.14 GiB`**、Qwen4 **`14` 条 / `1.37 GiB`**，`0 skipped`）。隐式 `strftime_now()` 墙钟日期注入**默认关闭（Option A）**，跨 `00:00` 不击穿前缀缓存。
5. **物理隔离的“苦涩的教训”控制面（`--control-port 5095`）**：独立 HTTP Socket + 16 线程池提供 **11 条 `/v1/control/*` 路由 + `/health`**（`v5` `43f08f09` 混沌压测下 **`p95 = 0.55 ms`**）。引擎只负责精确物理遥测（27 字段）与确定性执行原语，上层编排器掌握 100% 调度策略。
6. **单二进制多协议多架构**：零 Python 的 `lumenfold-engine` + `liblumenfold.so`（附 `lumenfold-cli` 与 `lumenfold-embed`）同时编译 **15 个生成模型家族** + **2 个嵌入模型**，原生支持 **OpenAI**、**Anthropic**、**Embeddings**、**常驻 MXFP8 视觉**（双旗舰默认 `--vision-fp8`，按需可传 `--offload-vision`）、`VisionOutputCache`、singleflight、7 种工具解析器、思考链留存与内置 FP32 方向消融。模型专属启动参数由伴随的 Station 部署仓内 `resolve-model.py --probe` + `launch-engine` 读取 `.lumenfold` 文件头自动选择 —— 引擎零硬编码模型名。

![Lumenfold 通用引擎架构](docs/assets/architecture.svg)

---

## 2. 通用模型矩阵（15 个生成家族 + 2 个嵌入模型）

全部 **15** 个 `serve_t_*` 家族编译进同一个 `lumenfold-engine` 二进制（`csrc/src/serve/targets/registry.cpp`），同时支持单卡与多卡流水线并行。

![全部 15 个编译模型家族矩阵](docs/assets/model-matrix.svg)

| # | Target Key | 代表模型 | 架构特征 | 视觉 | 投机解码 | 量化格式 |
|---:|---|---|---|---|---|---|
| 1 | `muse_glimmer` | `Muse-Glimmer-1.5-30B` *（旗舰）* | 52L 稠密（39 SWA `2K` + 13 全局），原生 `1M`，104 FP32 消融向量 | 支持（`--vision-fp8`，MXFP8 ViT 常驻） | DFlash-2（`5L`, `k<=15`） | `nvfp4-mixed`, `groupwise-int` |
| 2 | `qwen4exp` | `Qwen4-35B-A3B` *（旗舰）* | 40L MoE（30 GDN + 10 QSA），256E top-8 + 共享，4 流 HC，PLE | 支持（`--vision-fp8`，MXFP8 ViT 常驻） | DFlash-2（`5L`, `k<=7`）/ MTP（`1L`） | `routed-nvfp4-hc-v1`, `w8-hc-v1` |
| 3 | `qwen3` | `Qwen3`, `Qwen3-VL` | 稠密全注意力 GQA（默认 28L, 40K） | 支持（`qwen3_vl`） | — | `groupwise-int` |
| 4 | `qwen3_moe` | `Qwen3-30B-A3B`, `235B-A22B` | MoE 全注意力 GQA（默认 48L, 128E top-8） | 支持（`qwen3_vl_moe`） | — | `groupwise-int` |
| 5 | `qwen3_5` | `Qwen3.5` (0.8–4B), `3.6/3.8-27B` | 稠密 3:1 GDN + 全注意力（262K） | 支持（24L ViT） | DFlash / MTP | `bf16`, `fp8-*`, `nvfp4-*`, `groupwise-int` |
| 6 | `qwen3_5_moe` | `Qwen3.5-35B-A3B`, `122B-A10B` | MoE 3:1 GDN + 全注意力（40L, 256E top-8） | 支持 | DFlash / MTP | `routed-nvfp4`, `fp8-block`, `modelopt`, `groupwise-int` |
| 7 | `gemma3` | `Gemma 3` (`270M`–`27B`), `gemma_vl` | 稠密 SWA `512` + 全局，4 Norm，FP32 消融 | 支持 | — | `groupwise-int` |
| 8 | `gemma4` | `Gemma 4` (`12B` / `31B-it`) | 稠密 5:1 SWA `1K` + 全局，双头维度（262K） | 支持 | — | `groupwise-int` |
| 9 | `gemma4_e` | `Gemma 4` (`E2B` / `E4B-it`) | 稠密 SWA `512` + 全局 + PLE + KV 共享（262K） | 支持 | — | `groupwise-int` |
| 10 | `gemma4_moe` | `Gemma 4` (`26B-A4B`) | MoE 30L SWA `1K` + 全局，128E GELU top-8 + 稠密 FFN | 支持（`280\|560\|1120`） | DFlash（`k<=15`） | `routed-nvfp4`, `groupwise-int` |
| 11 | `llama` | Llama 家族（`TinyLlama`, Llama 3/4） | 稠密全注意力 GQA | — | — | `groupwise-int` |
| 12 | `lfm2` | `LFM2`, `LFM2-MoE`, `LFM2-VL` | 10 短卷积（`k=3`）+ 6 全注意力，32/64E top-4（128K） | 支持（`lfm2_vl`） | — | `groupwise-int` |
| 13 | `glm5_next` | `GLM-5.3-Flash` | 45L MoE（34 KDA + 11 吸收态 MLA NoPE），288E，`1M` | — | MTP（`k<=5`） | `w8-mhc-v1` |
| 14 | `spark2_5` | `Spark-X2.5` | 稠密 SWA + 全局纯注意力，FP32 残差 | — | — | `groupwise-int` |
| 15 | `inkling2` | `Inkling-2-Mini` | 循环 MoE（24→48 次访问，128E top-8），AttnRes，`1M`（`sm_120`） | 支持（Pillow 精确对齐） | DSpark（`k<=7`） | `release+attn-bf16*`（BF16/FP8） |

- **独立嵌入模型（`lumenfold-embed`）**：在 `/v1/embeddings` 提供 `gemma_embedding` 与 `harrier`（GPU 或 CPU `OpenMP`/`AVX-512`/`ZenDNN`/`oneDNN`）。
- **边界说明**：Lumenfold **暂未支持** `mistral5`（如 `NemoChonk-Nano-95B-A7B`；目前无 DeltaProduct / SDSA / Tekken 目标实现，仅含通用 `GgmlType::MXFP4` 块解码）。
- **量化与前端**：`NVFP4`、`NVFP4_A16`、`MXFP4`、`MXFP8`、`FP8`（逐行/逐通道/128×128 分块）、`W8G32`、`Q4/Q5/Q6`、直读 GGUF K/I-quant（`Q2_K`..`Q8_0`、`IQ1_S`..`IQ4_NL`）；7 种工具解析器、思考解析器、`llguidance`/`xgrammar` 语法约束、服务端 SHA-256 思考链留存（`512 MiB` LRU / 6h TTL）、LoRA 热切换与 `/sleep`/`/wake_up`。

---

## 3. Blackwell `sm_120a` 核心工程升级（`perf/dignity-v8` · `2026-12-27`）

依赖 **CUDA `>= 13.0`**（185 个 W8/NVFP4 算子声明 49–97 KiB 静态共享内存）。在 `v5`/`v7` 基座（`W16` 单遍 KV 扫描、`nvfp4_window_gemm` `96–124 regs` 零溢出、Cluster DSMEM 融合 `reduce_ks + directional_ablate`、`argmax` PDL 零清、`UniformPages`、`SuffixAutomaton`、`CHECKPOINT_MAX_CONCURRENCY=16`）之上，`perf/dignity-v8` 通过**全 15 目标 ODR 安全重编**落地十项核心升级（Wave 1–4）：

- **Muse-Glimmer 常驻 MXFP8 视觉塔 + `MuseGridCache` + SM120 FP8 `D=96` 注意力**（`muse_vision_fp8.h`、`vision_fp8.cpp`、`muse_vision.cpp`、`vision_attention_fp8.{cuh,cu}`）：ViT 常驻显存（`1,208.9 MiB`），50 层 `q/k/v/o/fc2` + 3 个投影线性层走 MXFP8（`fc1` 保持原生 `NVFP4_A16`）；`MuseGridCache` 持久化网格元数据；`>= 6144` patches 自动切换 SM120 FP8 `D=96` ViT 注意力（`LUMENFOLD_MUSE_VISION_FP8_ATTN_MIN_PATCHES=6144`）。`1280×720` 冷 TTFT **`11,128 → 305 ms`（`36.5×`）**、稳态新图 **`6,796 → 213 ms`**（纯 ViT `103 ms` ≈ `~65×`，热命中 `110 ms`），`T=0.0` bbox 坐标逐字节一致。
- **Qwen4 `VisionTowerGridCache`**（`vision_tower.cpp`）：消除每张图片 28 次冗余的 `position_ids` / `cu_seqlens` H2D 拷贝（29→1），使 Qwen4 `1280×720` 新图 TTFT **`214.3 → 121.0 ms`（`-43.5%`）**、冷启动 **`445 → 163 ms`**、稳态 **`99–101 ms`**、热命中 **`12 ms`**。
- **融合 DFlash-2 Conv-RMSNorm 与消融对齐**（`dflash2.{cuh,cu,h}`、`dflash_impl.h`）：模板化 `dflash_conv_rmsnorm_kernel<DoAblate>` 融合 RMSNorm + 因果卷积 + 可选 FP32 消融对齐（Muse-Glimmer 启用 `LUMENFOLD_DFLASH_ABLATION_ALIGN=1`；无消融向量的 Qwen4 走零开销 `<false>` 特化）。
- **`SoloRoutePolicy` 7 臂 `M=16` 默认锚点与非树计时开销移除**（`adaptive_dflash.h`）：默认锚定 `M=16` 并在 **`4.2 / 4.8` tpr** 阈值滞回晋升至 `M=24 / M=32`（根治 Glimmer `M=24/32` 抖动）；移除非树（`SoloCond`）路径每轮无条件的 `cudaEvent` 计时开销。
- **持久 `While` 门铃稳定性加固（`+1` 前瞻 KV 页 + 预热捕获）**（`program_impl.h`、`generation_service.cpp`）：活跃 DFlash 解码期间多保留 1 个前瞻 64-token KV 页，消除边界 `disarm(trim_kv)`（**`818` 轮实测 `0` 次**），并在 `warmup()` 中预捕获采样态投机 `While` 门铃。
- **移植 Basalt `714ed48fb6` SM120 路由 W4A16 `L2::evict_first`**（`tma_w4a16_moe.{cuh,_body.inc}`）：为 Qwen4 路由专家权重流式加载接入 `createpolicy.fractional.L2::evict_first.b64` + `cp.async.cg.shared.global.L2::cache_hint`，避免流式专家权重冲刷 96 MiB L2 中的热 KV 与激活。
- **`capy-flash v0.21.0` 长上下文短消息 Split-KV 路由**（`ops/wrapper/gqa_attention.cpp`，`LUMENFOLD_GQA_NVFP4_LONG_SPLIT_MAX_WIDTH=320`）：将 `>=32K` 缓存上下文下 `width=33..320` 的 Muse-Glimmer `NVFP4` 全局层路由至 Split-KV tile，替代仅占 32–128/170 SM 的 Flash-NVFP4 —— 热态 `T=0.0` `match=True`，`53K` 提速 **`2.43–2.53×`**、`101K` 提速 **`1.42–2.54×`**。
- **Basalt `dab75a331d` CUDA 流优先级**（`core/device.cu`、`dflash_impl.h`、`sparse_moe.cpp`、`qwen4exp/variant.cpp`、`host_tier_impl.h`）：计算/DFlash/MoE 侧流设为高优先级，`load_stream` 与 `copy_stream` 设为低优先级，消除后台 KV/加载传输引发的 ITL 尖峰。
- **Wave 6 SM80+/SM120 `redux.sync` Top-K MoE 路由与 CUDA 13.5 升级**（`91e1f43`, `sparse_moe_route.cuh`, `tma_w4a16_moe.{cuh,_body.inc}`, `LUMENFOLD_MOE_FAST_TOPK=0` 可关闭）：移植 Basalt `4e57c772e` 硬件 `__reduce_max_sync`/`__reduce_min_sync` 存活位图 top-k 路由至 Qwen4 W4A16 MoE（默认开启），并将 WSL 运行时与编译器升级至 **CUDA 13.5**（`nvcc`/`ptxas V13.5.79`、`libcublasLt.so.13.11.0.59`、`libcudart.so.13.5.76`），重编热路径 `sinfer_ops` CUDA 对象。Qwen4 单路 `ms/r` 较 `Q_base` 全降 **`-5.6% ~ -8.8%`**（`prose 5.21→4.92`、`zh 5.14→4.69`、`conv 5.17→4.79`、`struct 5.82→5.45`），`B=8` 升至 **`1,095.5`（`+14.8%`）**；Glimmer `B=4/B=8` `sum_dec` 升至 **`1,293.3`（`+20.5%`）/ `2,167.3 tok/s`（`+19.6%`）**、`agent_t1` `211.4→198.4 ms`、`4K` 预填充 `415→391 ms`（`16,046 tok/s`），`T=0.0` SHA-256 全一致且零额外显存（`kv_cap=2,064,384` / `1,179,648`）。*（Wave 6 实测并淘汰：`MOE_ROUTER_PLAN_FUSED` 触发 `cudaErrorIllegalAddress` 崩溃；`PROMPT_ATTENTION_FP8_D128_W12` 导致 Glimmer 5/6 档预填充回退，`65K +163.5 ms`；`VISION_ATTN_PIPELINED` 1080p 回退且 `seed=11` bbox 漂移；`SAMPLING_SORT64` 两次压低 Glimmer `B=8` `sum_dec` [`1858.5→1776.3`, `1875.5→1799.6`]；`GDN_MID_CHAIN_PIPELINED` 在 Qwen4 单路持平/略慢。外部对照 Windows `D:\Basalt` `NemoChonk-Nano-95B` 已同步升级 `4e57c772e` + CUDA 13.5 `k=3` [`4f61b662f`]。）*
- **Wave 5 单遍合并访存 SM120 NVFP4 激活量化器**（`4ff2c97`, `ops/linear/nvfp4/nvfp4_w4a4{,_mma.cuh}`, `LUMENFOLD_GLIMMER_FUSED_FP4_PREFILL=0` 可关闭）：以零共享内存、零同步的 warp-shuffle 单遍核（`27–29 regs`、`0 spills`、16 B `uint4` 合并读、每 16 元素 1 次 `__fdiv_rn`、4 字节打包 scale 写）替换 `T>16` 旧版逐组量化，**`6/6`** 预填充档位全线提速（**`-2.3% ~ -9.3%`**：`512: 70.0→66.5 ms`、`4K: 399.5→397.0 ms`、`16K: 1,859→1,814 ms`、`32K: 4,033.5→3,923 ms`、`64K: 9,420→9,142.5 ms` / `-277.5 ms`），`12/12` 捞针命中、`T=0.0` 逐字节一致且零额外显存。*（Wave 5 实测并淘汰：融合 prefill `ablate+norm+quantize` 在 `T>1K` 仍出现死循环；2-bit LM/draft head 对已是 NVFP4 的 `0.56 B/w` 头仅 `1.80×` 压缩，实测慢 `+5.25–6.77 ms/r` 且掉 `114K` KV；Qwen4 图内 `gdn_replay_stash`/`ple` + `SoloCond While` 实测比基线 `660be42` 慢 `+0.24–0.43 ms/r`。）*
- **Basalt `fb960fa5ed` 分歧保留树（`keep_tree`）**（`dflash_impl.h`，`LUMENFOLD_DFLASH_KEEP_TREE_ON_DIVERGE=1`）：提示词后缀拷贝出现分歧（`empirical_accept_rate < 0.96`）时保留全接受胜出 DFlash-2 树。*（注：`LUMENFOLD_QWEN4_L2_PRELOAD` 默认 `0`，单卡 5090 实测 `__ldcg` 与 MoE 显存读取争抢带宽。）*
- **惰性零保底显存与跨重启 NVMe `prefix_index.v1.bin`**（`0b16c18`、`3e38b82`、`host_tier_impl.h`）：惰性零保底 `GpuPrefixStorage` 与基于真实空闲显存动态增长/驱逐的 `PrefillGraphFamily`；DDR5 主机缓存按实时 `MemAvailable` 自动钳制（35 GiB WSL2 为 **`8.60 GiB`**）；L3 NVMe 持久化 **`prefix_index.v1.bin`** 清单并校验模型签名，冷重启自动恢复 Glimmer **`29` 条（`4.14 GiB`）**与 Qwen4 **`14` 条（`1.37 GiB`）**前缀（`0 skipped`）。

*(保留 `v5`/`v7` 基石：`v7` `22c2a3e` `B=2/4/8` DFlash 晋升、`LUMENFOLD_DFLASH_HEAD_TOPK_MAX_COLS=16` W4A4 路由、`{32,64,128}` 预热、实时 `frontier_u` `48K` 树切换；`v5` `eb53930` `W16` 单遍 KV、`nvfp4_window_gemm`、Cluster DSMEM `reduce_ks + ablate`、`C=64` 平滑缩放。)*

---

## 4. 评测方法论与反造假公开声明

以下数据全部来自单张 **RTX 5090 (32,607 MiB)** 实机采集，严格区分 **`perf/dignity-v8`（`2026-12-27`，3-seed `:5094` + Mac `:8780`）** 与带日期标注的 **`v7`（`dd490e39` / `22c2a3e`）** / **`v5`（`43f08f09` / `eb53930`）** 历史基线：

1. **二进制溯源与全 15 目标 ODR 安全重编**：`adaptive_dflash.h`（`kArms` 6→7）与 `host_tier_impl.h`（`DiskManifestMeta`）改动后，**全部 15 个** `targets/*/impl/variant.cpp.o` 均已重新编译链接进 `liblumenfold.so`（零陈旧 TU 混编）。历史 `v7`/`v5` 运行均通过 `/proc/$PID/maps` + `/proc/$PID/exe` SHA-256 校验（`5/5 v7`、`3/3 v5`、`OVERALL: PASS`、`0` CUDA/OOM/段错误）。
2. **双端对账与零缓存作弊**：冷测前强制清空前缀缓存并在服务端日志断言 `cache=0`；共享前缀测试显式标注 `cache=3,493`。`perf/dignity-v8` 全部日常对话/Agent 测试均开启**全思考（`--thinking-retention all`）**且**零人工截断**。
3. **真实非重复语料与负载严格分表**：`1K–172K` 长阶梯与 `>114K` 捞针采用真实 Python 3.12 标准库 `.py` 文件（零重复填充）；日常对话（`chat_zh`、`chat_en`、`prose`、`zh_long_*`）与结构化 JSON（`struct`）、原样复制（`verbatim_copy`）严格分列。
4. **坦诚披露权衡与硬件边界**：
   - **`LUMENFOLD_DFLASH_FUSEDBLOCK` 与 `LUMENFOLD_QWEN4_L2_PRELOAD` 均保持默认 `0`（关闭）**：Qwen4 开启 `FUSEDBLOCK=1` 因 `32× disarm(resolve)` 回退 `-15%`；开启 `L2_PRELOAD=1`（`__ldcg`）在单卡 5090 与 MoE 显存读取争抢带宽（`0` 全面优于 `1`：`zh_t1 414.6 vs 378.0`、`conv_t0 432.5 vs 410.9`、`struct_t0 688.0 vs 608.8`、`B=8 1,123.5 vs 1,060.6 tok/s`）。
   - **常驻 MXFP8 ViT 的显存权衡**：Muse-Glimmer ViT 常驻显存占 `1,208.9 MiB`，使空闲 `kv_capacity_tokens` 由 `v5` `--offload-vision` 时的 `2,834,432`（余 `10.72 GiB`）调整为 **`2,064,384`**（`2×` 原生 `1M`，余 **`6.48 GB`**），换取 `36.5×` 冷图提速；若极度看重额外 KV 容量可显式传 `--offload-vision`。
   - **`Qwen4` 32 GiB `1M` 包络与消融**：`Qwen4-35B-A3B-UNCENSORED-NVFP4`（`21.19 GiB` 权重，`1,179,648` 空闲自动 KV，`v8` 余 `5.87 GB`）已将去审查烘焙进权重（`0` 内嵌消融向量，`has_ablation=false`）。32 GiB 纯显存无法同时容纳满血 `1M` 预填充 + 工作区 + `512 MiB` 余量（请搭配 DDR5/NVMe 分层或限制 `--max-model-len`）。
   - **L3 NVMe 持久化边界**：`v8` 已通过 `prefix_index.v1.bin` 支持冷重启自动恢复（Glimmer `29` 条 / Qwen4 `14` 条，`0 skipped`）；此前 `v5`/`v7` 文档关于“不自动恢复”的说明仅适用于旧版构建。
   - **采样模式 A/B（`v7` `dd490e39`）**：默认 Mode A（`LUMENFOLD_DFLASH_TREE_SEQUOIA=0`, `ALLOW_UNCOUPLED_T=1`）综合均值领先（`246.1` vs Sequoia `232.1` / SoloCond `212.5`），领先 `Agent_28K_T1.0`（`266.0` vs `219.2`/`213.6`）、`conv_T0.6`（`271.6`）与 `prose_T0.6`（`216.6`）。

---

## 5. RTX 5090 实测基准（`perf/dignity-v8` `2026-12-27` + 历史 `v5`/`v7` 基线）

通过 `launch-engine`（`resolve-model.py --probe`）默认启动：`--vision --vision-fp8 --max-num-seqs auto --max-model-len auto --kv-capacity auto --elastic-kv --kv-admission ondemand --kv-cache-dtype nvfp4 --enable-prefix-caching --spec dflash --spec-adaptive --thinking-retention all --control-port 5095`（`Glimmer`：`--draft-tokens 15 --tool-call-parser muse_glimmer`、104 消融 ON；`Qwen4`：`--draft-tokens 7 --lm-head-draft`、`LUMENFOLD_DFLASH_Q4=1`、`LUMENFOLD_QWEN4_DFLASH_TAP=next`、`LUMENFOLD_DFLASH_FUSEDBLOCK=0`）。

### 5.1 最新实测结果（`perf/dignity-v8` · `2026-12-27`，3-Seed `:5094` + Mac `:8780`）

#### Muse-Glimmer-1.5-30B-Uncensored-NVFP4（`kv_cap=2,064,384`，`vram_free=6.48 GB`，MXFP8 ViT 常驻 `1,208.9 MiB`）

| 负载 / 门禁 | 实测指标 | 明细与较 Dec 23 对比 |
|---|---|---|
| `_MEAN`（Wave 4 综合均值） | **`343.9 tok/s`** | `4.81 tpr`，`14.04 ms/r`（较 Wave 3 `323.9 / 14.36 ms/r`，**`+6.2%`**） |
| `chat_en`（`T=1.0, p=0.95, k=64`，全思考） | **`266.8 tok/s`** | `3.75 tpr`，`14.04 ms/r`（Wave 3: `245.3`） |
| `chat_zh` / `zh_short_512`（`T=1.0`，全思考） | **`236.9` / `239.1 tok/s`** | `3.30 tpr, 13.95 ms/r` / `13.82 ms/r`（Wave 3 `chat_zh`: `239.1`） |
| `zh_long_2560` / `zh_long_5120`（`T=1.0`，全思考） | **`235.0` / `213.6 tok/s`** | `14.29` / `14.42 ms/r`（较 Dec 23 `zh_long_2560 215.4`，**`+9.1%`**） |
| `cu_img`（`1280×720`，`T=1.0, p=0.95, k=64`） | **`315.9 tok/s`** | `4.56 tpr`，`14.44 ms/r`（Wave 3: `307.2`） |
| `agent_t1`（`T=1.0` 工具调用） | **`264.2 ms`** | 全思考开启（Wave 3: `255.0 ms`） |
| `struct_t0` / `struct_t0_512`（`T=0.0` JSON） | **`555.9` / `563.7 tok/s`** | `7.63 tpr, 13.73 ms/r` / `13.54 ms/r`（较 Dec 23 `450.9`，**`+23.3%`**） |
| 长上下文短追问 Split-KV（`53K` / `101K`, `T=0.0`） | **`2.43–2.53×` / `1.42–2.54×`** | `53K`: `new_128 186.3→73.7 ms`, `new_256 175.7→72.3 ms`；`101K`: `new_64 149.0→103–107`, `new_128 251.7→105–122`, `new_256 254.3→97–103 ms`（`match=True`；首次冷捕获 `~570–626 ms`） |
| 视觉 `1280×720` TTFT（MXFP8 ViT + `MuseGridCache`） | **`305 ms` 冷 / `212.7 ms` 新图** | 冷 `11,128→305 ms`（`36.5×`）；新图 `6,796→212.7 ms`（热 `110 ms`，纯 ViT `102.7 ms`） |
| 视觉 `1920×1080` TTFT（FP8 `D=96` @ `>=6144` patches） | **`450 ms` 新图 / `209 ms` 热** | 新图 `482.7→450 ms`；纯 ViT `241 ms`（Wave 3: `449/239 ms`） |
| 视觉 `T=0.0` bbox 精度（逐字节一致） | **PASS** | `1080p`: `{"x":108,"y":128,"width":74,"height":43}`；`720p` `(210,140,140,44)` 红按钮：`{"x":210,"y":139,"width":145,"height":46}` |
| 共享前缀多分支（`3,493t`，`cache=3,493`，`T=1.0`） | **`B=1 338.9` / `B=2 491.0` / `B=4 903.4` / `B=8 1,244.2 tok/s`** | `B=4 sum_dec=1,157.4`；`B=8 sum_dec=1,814.6`（Wave 3 `B=8`: `1,176.1`） |
| 跨重启 NVMe `prefix_index.v1.bin` | **`29` 条（`4.14 GiB`, `0 skipped`）** | 冷 `11,312t`：**`848 ms → 175 ms`（`4.85×`）** |
| 去审查 / 消融校验（104 FP32 向量 ON） | **PASS** | Wave 4: `refused=False, completion_tokens=2048`（Wave 3: `1767`） |
| 门铃边界（`+1` 前瞻 KV 页） | **`0` 次 `disarm(trim_kv)`** | `818` 轮活跃解码全过程 |
| 冷预填充（`4ff2c97`, 单遍 FP4 量化 `T>16`） | **`6/6` 全提速（`-2.3% ~ -9.3%`）** | `512: 70.0→66.5 ms`、`2K: 242.0→239.5 ms`、`4K: 399.5→397.0 ms`、`16K: 1,859.0→1,814.0 ms`、`32K: 4,033.5→3,923.0 ms`、`64K: 9,420.0→9,142.5 ms`（`-277.5 ms`，`12/12` 捞针命中，`T=0.0` 一致） |
| **Wave 6 CUDA 13.5 重编（`91e1f43`, 全默认 env）** | **`B=8` `1,370.3 agg` / `2,167.3 sum_dec`** | vs `cu130_rt`：`B=4` `861.1→939.0`（`sum 1,072.9→1,293.3`, `+20.5%`）、`B=8` `1,241.4→1,370.3`（`sum 1,811.4→2,167.3`, `+19.6%`）、`agent_t1` `211.4→198.4 ms`、`chat_zh` `14.37→14.01 ms/r`、`cu_img` `14.78→14.11 ms/r`、`struct_t0` `14.17→13.65 ms/r`（`413.1 tok/s`）、`_MEAN` `14.37→13.98 ms/r`；预填充 `512: 67→64`、`4K: 415→391`、`16K: 1,594→1,546`、`32K: 4,028→3,985 ms`、`65K: 9,325→9,342 ms`；`720p` 热 `104 ms`、`1080p` 热 `203 ms`；`kv_cap=2,064,384`、`5/5` parity + `lp=(167,20,True)` + `5/5` 捞针命中 |

#### Qwen4-35B-A3B-UNCENSORED-NVFP4（`kv_cap=1,179,648`，`vram_free=5.87 GB`，`host_cache=8.60 GiB` 自动钳制）

| 负载 / 门禁 | Dec 23 基线 | Wave 3 / Wave 4（默认 `L2_PRELOAD=0`） | 增益与明细 |
|---|---:|---:|---|
| `prose_t1`（`T=1.0`） | `395.8 tok/s` | `425.8` / **`425.3 tok/s`** | **`+7.5%`**（Wave 4: `5.32 ms/r`） |
| `zh_t1`（`T=1.0`） | `370.0 tok/s` | `427.4` / **`414.6 tok/s`** | **`+12.1–15.5%`**（Wave 4: `5.14 ms/r`） |
| `conv_t0`（`T=0.0`） | `394.8 tok/s` | `426.1` / **`432.5 tok/s`** | **`+9.5%`**（Wave 4: `5.10 ms/r`） |
| `struct_t0`（`T=0.0`） | `627.2 tok/s` | `676.5` / **`688.0 tok/s`** | **`+9.7%`**（Wave 4: `5.92 ms/r`） |
| 视觉 `1280×720`（`VisionTowerGridCache`, `-28 H2D`） | `214.3 ms` 新图 | **`121.0 ms` 新图** | **`-43.5%`**（冷 `445 → 163 ms`，稳态 `99–101 ms`，热 `12 ms`） |
| 共享前缀 `B=8` | `1,062.7 tok/s` | `1,175.5` / **`1,123.5 tok/s`** | **`+5.7–10.6%`**（Wave 4: `sum_dec=1,503.0`） |
| 跨重启 NVMe `prefix_index.v1.bin` | — | **`14` 条（`1.37 GiB`, `0 skipped`）** | 冷重启自动恢复；`yarn_enabled=false` |
| **Wave 6 `MOE_FAST_TOPK` + CUDA 13.5（`91e1f43`）** | `Q_base` (`cu130`): `5.21/5.14/5.17/5.82 ms/r` | **`4.92/4.69/4.79/5.45 ms/r`** | **`-5.6% / -8.8% / -7.4% / -6.4%`**（`zh 421.7`, `conv 460.8`, `struct 653.4 tok/s`）；`720p` 均值 **`128.3 ms`**（`[187,99,99]`）；`B=4` `639.0→670.1`（`sum 814.8`）、**`B=8` `954.0→1,095.5`（`+14.8%`, `sum 1,321.4`）**；`kv_cap=1,179,648`、`5/5` parity |

### 5.2 历史标注基线（`v5` `43f08f09` / `v7` `dd490e39` · `22c2a3e`，当时 Glimmer 使用 `--offload-vision`）

> [!NOTE]
> 以下图表与表格原样保留自 **`v5 RC`（`43f08f09`）** 与 **`v7`（`dd490e39` / `22c2a3e`）** 全矩阵历史验收（每次冷测前确认 `cache=0`，当时 Glimmer 使用 `--offload-vision`），用于记录 Dec 27 常驻 MXFP8 ViT / Wave 2–3 之前的 `1K–200K` 阶梯、`>114K` 捞针与 `C=1..64` 扩展曲线。

![RTX 5090 双旗舰实测基准对比（v5 RC 基线）](docs/assets/dual-model-5090.svg)

#### 单路历史基准（`v5` `43f08f09` 与 `v7` `dd490e39`，`B=1`，`cache=0`）

| 模型 | 测试项与口径 *（严格分类）* | `n` | 输入 / 生成 | `v5` 服务端均值 / 中位（`最小–最大`）tok/s | 客户端中位 | `tpr` | `ms/r` | 备注与对比 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Glimmer-1.5** | `conv`（`T=0.0`, `low`） | 2 | `164` / `512` | **316.80** / **316.8**（`313.7–319.9`） | 306.3 | 4.44 | **14.02** | 较 `v3`（`293.3`）`+23.5`，`r1==r2` 精确 |
| **Glimmer-1.5** | `conv`（`T=0.6, p=0.95, k=20`, `low`） | 3 | `164` / `512` | **276.43** / **264.8**（`256.1–308.4`） | 255.7 | 3.87 | **14.02** | `v7` 护栏：`271.6`（`253–300`）；领先 Sequoia 与 SoloCond |
| **Glimmer-1.5** | **`Agent_28K_T1.0`**（`24.3K`, `T=1.0, k=64`, `v7`） | 3 | `24.3K` / `512` | **266.00** / **259.5**（`249–290`） | — | **4.03** | **15.14** | Mode A 默认（vs Sequoia `219.2` `+21.3%`、SoloCond `213.6` `+24.5%`） |
| **Glimmer-1.5** | `prose`（`T=0.6, p=0.95, k=20`, `low`） | 2 | `148` / `512` | **218.30** / **218.3**（`207.8–228.8`） | 210.4 | 3.04 | **13.95** | `v7` 护栏：`216.6`；领先 Basalt `199`（`+8.8–9.7%`） |
| **Glimmer-1.5** | `zh`（`T=0.0`, `low`, 中文） | 2 | `168` / `512` | **218.40** / **218.4**（`216.2–220.6`） | 210.3 | 3.04 | **13.92** | `v7` 护栏：`218.2`（`r1==r2` 精确） |
| **Glimmer-1.5** | `struct`（结构化 JSON 200 对象, `T=0.0`, `low`） | 2 | `223` / `1024` | **893.60** / **893.6**（`892.8–894.4`） | 868.9 | 12.48 | **13.97** | `v7` 护栏：`880.2`（`r1==r2` 精确，对比 `v3` `1,018.3`） |
| **Glimmer-1.5** | `verbatim_copy`（原样长复制, `v7`, `T=0.0`） | 2 | `702` / `512` | **1,124.90** / **1,124.9** | — | **14.19** | **12.62** | `v5`：`1,119.9`，`r1==r2` 精确 |
| **Qwen4-35B** | `conv`（`T=0.0`, `SoloCond`） | 3 | `48` / `512` | **464.93** / **500.0**（`372.6–522.2`） | 485.4 | 2.64 | **5.72** | 峰值 `522.2 tok/s` |
| **Qwen4-35B** | `conv`（`T=0.6, p=0.95, k=20`, `SoloCond`） | 3 | `48` / `512` | **469.00** / **494.6**（`404.3–508.1`） | 481.4 | 2.70 | **5.78** | 峰值 `508.1 tok/s` |
| **Qwen4-35B** | `prose`（`T=0.0`, `SoloCond`） | 2 | `29` / `512` | **390.15** / **390.2**（`384.2–396.1`） | 377.4 | 1.98 | **5.09** | 低于 5.1 ms/轮 |
| **Qwen4-35B** | `struct`（结构化 JSON 200 对象, `T=0.0`） | 2 | `108` / `1024` | **1,023.25** / **1,023.3**（`1,016.2–1,030.3`） | 998.4 | 7.05 | **6.89** | `1,000+ tok/s` 结构化 JSON |

#### 真实 Python 3.12 长上下文阶梯（`1K–172K`, `W16` 单遍扫描）与 `>114K` 捞针（`v5`/`v7`, `T=0`, `cache=0`, `YaRN=OFF`）

![长上下文冷预填充与解码曲线（v5 RC 基线）](docs/assets/prefill-curve.svg)

| 阶梯点与路由 | 实际 Tokens | 客户端 / 服务端 TTFT | 服务端 PP (tok/s) | 客户端 / 服务端 TG | `tpr` (`acc%`) | `ms/r` | 亮点 |
|---|---:|---:|---:|---:|---:|---:|---|
| Glimmer `1K`（`PackedTree`） | `1,046` | `186.1` / `166 ms` | `8,548.2` | `301.8` / **303.7** | 4.38 (24.7%) | **14.42** | 较 `v3` `-1.27 ms/r` |
| Glimmer `4K`（`PackedTree`） | `3,401` | `346.8` / `319 ms` | `12,324.3` | `254.7` / **254.6** | 4.06 (21.7%) | 15.95 | `4K_switchback`: `269.3`（SHA 精确） |
| Glimmer `8K`（`PackedTree`） | `7,815` | `574.2` / `549 ms` | **15,619.2** | `269.8` / **271.0** | 4.10 (21.3%) | **15.13** | 较 `v3` `+30.0 tok/s` |
| Glimmer `16K`（`PackedTree`） | `17,071` | `1,194.5` / `1,167 ms` | `15,376.7` | `272.7` / **272.0** | 4.23 (23.0%) | **15.55** | 较 `v3` `+13.8 tok/s` |
| Glimmer `32K`（`PackedTree`） | `31,597` | `2,284.9` / `2,256 ms` | `14,501.0` | `227.1` / **228.8** | 3.71 (19.9%) | **16.22** | 较 `v3` `-1.90 ms/r` |
| Glimmer `64K`（`Boundary`） | `48,878` | `3,829.3` / `3,767 ms` | `13,293.5` | `208.0` / **199.6** | 3.07 (28.2%) | **15.38** | 超过 `v3`（`197.6`） |
| Glimmer `127K`（`SoloCond >=48K`） | `126,593` | `13,573.7` / `13,538 ms` | `9,458.0` | `165.6` / **167.5** | 2.80 (27.6%) | **16.72** | `W16` 单遍扫描 |
| Glimmer `172K`（`SoloCond >=48K`, `v7`） | `172,317` | `21,816.3` / `21,742 ms` | `7,970–8,000` | **206.1** / **209.8** | 3.41 (35.2%) | **16.25** | `v5`: `196.3`；`v3`: `181.9` |
| Glimmer `135K` 捞针（`PASS`） | `134,934` | `15,081.7` / `15,049 ms` | `9,066.1` | `346.2` / **339.8** | 5.89 (41.1%) | **17.33** | `in_content=True` |
| Qwen4 `114K` 捞针 R1 / R2（`2/2 PASS`） | `114,447` | `4,216.9` / `4,226.7 ms` | **27,756 / 27,679** | `225.7` / **331.2** → `236.8` / **352.7** | `2.05` / `2.47` | **8.66 / 7.00** | `in_content=True` |

![单轮解码剖析（v5 RC 基线）](docs/assets/round-anatomy.svg)

**`v7` 英文散文长上下文阶梯（`Muse-Glimmer-1.5`, `1K–200K`, `TG=128`, `cache=0`, `dd490e39`）：**

| 上下文（实际 Tokens） | `T=0.6` `srv_dec`（`tpr / ~k / ms/r`） | `T=0.0` `srv_dec`（`tpr / ~k / ms/r`） | `T=0.0` PP (tok/s) | 路由 |
|---|---:|---:|---:|---|
| `1K`（`1,199t`） / `4K`（`4,390t`） | `300.8`（`4.38 / 14.56`）· `275.8`（`4.20 / 15.23`） | `391.2`（`5.52 / 14.11`）· `263.4`（`3.97 / 15.07`） | `8,628` · `13,539` | `PackedTree M=16` |
| `8K`（`9,540t`） / `16K`（`19,037t`） | `252.9`（`3.94 / 15.58`）· `235.3`（`3.74 / 15.89`） | `251.7`（`3.85 / 15.30`）· `222.7`（`3.60 / 16.16`） | `14,937` · `15,009` | `PackedTree M=16` |
| `32K`（`37,741t`） / `64K`（`80,395t`） | `225.9`（`3.71 / ~13.8 / 16.42`）· `190.1`（`3.07 / 16.15`） | `199.7`（`3.23 / ~13.9 / 16.17`）· `200.4`（`3.32 / 16.57`） | `14,053` · `11,333` | `32K`: `PackedTree` · `64K`: `SoloCond` |
| `131K`（`165,360t`） / `200K`（`253,804t`） | `155.9`（`2.57 / 16.48`）· `153.9`（`2.68 / 17.41`） | `145.8`（`2.38 / 16.32`）· `155.0`（`2.68 / 17.29`） | `8,135` · `6,271` | `SoloCond >= 48K` |

### 5.3 零重启弹性并发（`v5`/`v7` 基线，`Glimmer B=1..8` 与 `Qwen4 C=16 / 32 / 64`）

![零重启弹性并发吞吐曲线（v5 RC 基线）](docs/assets/concurrent-throughput.svg)

| 模型与并发 | `E2E tok/s` | `decWin tok/s` | `sum_srv` | `wall` | `TTFT p50 / p95 / max` | `slot / freeMin` | `tpr / ms/r` | 亮点 |
|---|---:|---:|---:|---:|---|---|---:|---|
| Glimmer `HiAcc_Verb B=1 / 2`（`v7`, `~1.4K, 128t`） | `360.3 / 550.6` | `969.0 / 1,609.5` | `912.1 / 1,578.5` | `0.355 / 0.465 s` | `223 / 306 ms` | — | `12.70 / 13.40`（`13.9 / 17.0 ms/r`） | `B=2` `w=15` 晋升（较 `v6` `+50.3%`） |
| Glimmer `HiAcc_Verb B=4 / 8`（`v7`, `~1.4K, 128t`） | `727.0 / 904.2` | `2,413.5 / 4,325.9` | `2,406.8 / 4,808.8` | `0.704 / 1.132 s` | `492 / 897 ms` (max) | — | `11.55 / 13.40`（`19.2 / 22.3 ms/r`） | `5.27×` 扩展，`0` TTFT 卡顿 |
| Glimmer Python 首冷 `B=2`（`v5`, `~1.2K, 128t`） | `264–276` | `400–411` | `421.4–430.6` | `0.927–0.968 s` | `305–328 ms` (极平) | — | `3.04–3.67` | `0` 卡顿（图 `66/256 MiB`） |
| Glimmer Python 热批 `B=1 / 2 / 4`（`v7`, `128t`） | — | `253 / 338 / 701` | `254.0 / 351.3 / 777.9` | — | `218 / 300 / 564 ms` (p50) | — | `15.0 / 16.0 / 14.6 ms/r` | 平滑低于 `16 ms/r`（`v5`: `224 / 440 / 705`） |
| Glimmer Python 热批 `B=8`（`v7`, `128t`） | `580.9` | `1,099–1,103` | `1,381.2` | `1.763 s` | `832–835 ms` | — | `3.18 / 18.4 ms/r` | `v5`: `1,352.6` |
| Qwen4 `conv C=16 / 32`（`v5`, `T=1.0, 256t`） | `1,351.6 / 1,923.5` | `1,577.3 / 2,541.5` | `2,006.6 / 3,402.7` | `3.030 / 4.259 s` | `438 / 1,051 ms` (max) | `2,344/4,299 · 3,322/3,273 MiB` | `2.46/19.57 · 2.37/22.29` | 全 `dflash`，`pre=0` |
| Qwen4 `conv C=64`（`v5`, `T=1.0, 256t`） | `2,159.7` | `3,447.5` | `4,812.0` | `7.586 s` | `2,834 / 2,972 / 2,986 ms` | `5,346 / 1,243–1,437 MiB` | `2.27 / 30.30` | `v7` 护栏：`2,004.2 E2E / 3,484.4 decWin`（`64/64 dflash`） |
| Qwen4 `struct C=16 / 32`（`v5`, `T=0, 256t`） | `2,521.7 / 3,140.8` | `2,900.5 / 3,974.7` | `4,042.6 / 4,728.9` | `1.624 / 2.608 s` | `213 / 550 ms` (max) | `2,346/4,281 · 3,388/3,239 MiB` | `5.13/20.28 · 3.05/20.65` | 全 `dflash`，`pre=0` |
| Qwen4 `struct C=64`（`v7`, `T=0, 256t`） | `4,082.8` | `5,861.8` | `7,936.9` | `4.013 s` | `1,218 / 1,220 / 1,223 ms` | `5,346 / 1,363 MiB` | `64/64 dflash` | `5 ms` 极平 TTFT（`v5`: `3,964.9 E2E / 5,954.4 dW`） |

### 5.4 功能门禁、大杂烩混跑、三级前缀缓存与历史终端截图（`v5` RC `43f08f09` 基线）

![生产韧性与无损一致性实测审计（v5 RC 基线）](docs/assets/multi-tenant-dogfood.zh-CN.svg)

- **Option A 与核心功能门禁（`v5` `43f08f09`, Glimmer）**：启动 `16.30 s`，空闲 `mapped_slot_vram_bytes=0`；Option A（`"Say OK."` 默认 `144t` vs 显式 `current_date` `155t (+11t)`）；工具调用 `PASS`（`get_weather`, `226 ms`）；`logprobs=true` `PASS`（`40` 有限值，`387.9 tok/s`）。
- **大杂烩混跑 + `/v1/control/qos` + 飞行中取消（`21.08 s`）**：`10/10` 非取消全 `HTTP 200`（`140,656t` 捞针 `PASS` + `6×` 对话 + `2×` 视觉 + `1×` VIP `priority=100`）；`3/3` 飞行中精准取消（`finish=cancelled`, `0.35–0.46 s`）；VIP TTFT `170.2 ms`；`:5095` 轮询 `p95=0.55 ms`；`0` 抢占。
- **进程内三级前缀缓存（`v5` `43f08f09`, `T=0.0`, `TG=128`）**：
  - **Glimmer-1.5**（`4,273t`）：`park`/`thaw` L2 `1.95`/`6.60 ms`、L3 `2.25`/`106.0 ms`；客户端 TTFT `385.6 → 29.9 / 25.6 / 26.4 ms`；**6/6 逐比特一致 PASS**（`89c10ef8d0aeef68`）。
  - **Qwen4-35B**（`B4 --spec off`, `3,498t`）：`park`/`thaw` L2 `2.17`/`5.20 ms`、L3 `2.05`/`74.24 ms`；客户端 TTFT `179.0 → 8.4 / 7.0 / 6.3 ms`；**6/6 逐比特一致 PASS**（`f63889409b4ab44d`）。

#### 历史实机终端验证截图（`v5` RC `43f08f09`）

![Muse-Glimmer-1.5 v5 实机终端基准验证截图](docs/assets/terminal_bench_glimmer_v5.png)

![Qwen4-35B-A3B v5 实机终端基准验证截图](docs/assets/terminal_bench_qwen4_v5.png)

---

## 6. “苦涩的教训”控制面（`/v1/control/*`）

挂载于 `--control-port N`（独立 16 线程 HTTP Socket；完整 Schema 见 [docs/control-plane.zh-CN.md](docs/control-plane.zh-CN.md)）：

| 接口 | 功能 |
|---|---|
| `GET /health` | 存活探针（`200` / `503`） |
| `GET /v1/control/telemetry` | 27 项精确遥测（`kv_capacity/used/free_tokens`、`kv_page_size`、`yarn_enabled`、`max_num_seqs_auto`、`virtual_slot_capacity`、`mapped_slot_vram_bytes`、VRAM/DDR5/NVMe 占用与恢复计数） |
| `GET /v1/control/sessions` | 列出所有具名会话状态（`running \| retained_vram \| parked_host \| parked_disk`）及各层字节数 |
| `POST /v1/control/sessions/{id}/park` | `{"target": "host"\|"disk", "preempt": false\|true}` —— 显式迁出显存（运行中且无 `preempt:true` 返回 `409`） |
| `POST /v1/control/sessions/{id}/thaw` | `{"target": "host"\|"vram"}` —— 预热冷会话（紧张返回 `409`，绝不隐式驱逐其他具名会话） |
| `DELETE /v1/control/sessions/{id}` | `?tier=vram\|host\|disk\|all&force=false\|true` —— 销毁并释放 VRAM/DDR5/NVMe 占用 |
| `GET /v1/control/requests` | 活跃与排队请求列表（`priority`、`session_id`、Token 计数） |
| `POST /v1/control/requests/{id}/priority` | `{"priority": int32}` —— 实时调整队列优先级（`priority DESC, arrival_seq ASC`） |
| `DELETE /v1/control/requests/{id}` | `?park=host\|disk\|none` —— 取消排队/运行中请求（`499` / `finish_reason="cancelled"`） |
| `POST /v1/control/prefix-cache/clear` | `{"tier": "vram"\|"host"\|"disk"\|"all"}` —— 清理未借出的匿名共享前缀，保留具名会话 |
| `GET / POST /v1/control/qos` | 批内 VIP QoS 隔离（`vip_priority_threshold`、`isolate_vip_batch`、`background_decode_stride`、`background_prefill_chunk_cap`、`defer_background_prefill`）与实时计数 |

---

## 7. 快速上手

### 7.1 编译与权重转换

依赖 NVIDIA `sm_120a`/`sm_90a`/`sm_89`、**CUDA Toolkit `>= 13.0`**、Linux/WSL2（`cmake ninja-build libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`）及 Python `>= 3.11`（仅离线转换）。

```bash
# 全 15 目标干净编译（多架构传 "89;90a;120a"；按需追加 sinfer / lumenfold-embed）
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

> [!TIP]
> 多模型部署推荐使用伴随 **Station** 仓库中的 `resolve-model.py --probe` + `launch-engine`（`station/deploy/wsl/lumenfold/`），按 `.lumenfold` 文件头自动选配 `--vision-fp8`、`--draft-tokens`、`--tool-call-parser`、`--lm-head-draft`、`LUMENFOLD_DFLASH_Q4` 与 `LUMENFOLD_QWEN4_DFLASH_TAP`，实现零硬编码模型名。

```bash
# 直接启动（示例为 Muse-Glimmer-1.5；运行 Qwen4-35B-A3B 时设 --draft-tokens 7、追加 --lm-head-draft 并导出 LUMENFOLD_DFLASH_Q4=1 LUMENFOLD_QWEN4_DFLASH_TAP=next）
./build/lumenfold-engine /path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold \
  --served-model-name Muse-Glimmer-1.5-30B-Uncensored-NVFP4 \
  --host 127.0.0.1 --port 5094 --control-port 5095 \
  --vision --vision-fp8 --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv \
  --kv-admission ondemand --max-model-len auto --max-num-seqs auto \
  --spec dflash --draft-tokens 15 --spec-adaptive \
  --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /var/cache/lumenfold/kv_disk \
  --max-pending-requests 128 --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer --thinking-retention all

# OpenAI / Anthropic 推理 (:5094) — 全思考开启、零截断，按需经 chat_template_kwargs.current_date 注入日期
curl -sS http://127.0.0.1:5094/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5-30B-Uncensored-NVFP4","priority":100,"session_id":"planner-42","messages":[{"role":"user","content":"对比 B-Tree 与 LSM-Tree 的工程取舍。"}]}'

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
| `--kv-cache-dtype`, `--spec`, `--draft-tokens`, `--spec-adaptive` | `auto` / 关 | `nvfp4`/`fp8`/`int8`/`bf16` KV；`dflash`/`mtp` + 7 臂 `SoloRoutePolicy`（默认 `M=16`，`4.2/4.8` tpr → `M=24/32`） |
| `--lm-head-draft` | 关 | 草稿词表词头加速（Station `launch-engine` 对 `qwen4exp` 自动开启） |
| `--ablation-file`, `--ablation-scale`, `--no-ablation` | 内置 `1.0` | FP32 方向消融（SM120 Cluster DSMEM 融合 `reduce_ks + ablate`，按前缀键隔离） |
| `--vision`, `--vision-fp8`, `--offload-vision` | 关 | C++ 视觉塔；`launch-engine` 对双旗舰默认常驻 **`--vision-fp8`**（MXFP8），`--offload-vision` 可显式选用 |
| `LUMENFOLD_MUSE_VISION_FP8_ATTN_MIN_PATCHES` | `6144` | Muse-Glimmer ViT 切换 SM120 FP8 `D=96` 注意力的最小 patch 数阈值 |
| `LUMENFOLD_VISION_OUTPUT_CACHE_MIB` | `1024` *（Station）* | 视觉编码器输出内存缓存容量（MiB） |
| `LUMENFOLD_DFLASH_ABLATION_ALIGN` | `1` *（有向量时）* | 经 `dflash_conv_rmsnorm_kernel<true>` 对齐 DFlash-2 草稿消融（无向量模型自动无开销跳过） |
| `LUMENFOLD_DFLASH_SAMPLED_DRAFTS` | `1` *（Station）* | 允许 `T > 0` 随机采样下的投机草稿采样 |
| `LUMENFOLD_DFLASH_Q4` | `1` *（Qwen4 启动器）* | 在 `qwen4exp` 上启用 4-bit 量化 DFlash-2 路径 |
| `LUMENFOLD_QWEN4_DFLASH_TAP` | `next` *（Qwen4 启动器）* | 在 Qwen4 DFlash-2 特征层复用 `next` tap（第 1 层 PLE 不受影响） |
| `LUMENFOLD_DFLASH_FUSEDBLOCK` | `0`（关） | Qwen4 务必保持 `0`（开启会因 `32× disarm(resolve)` 回退 `-15%`） |
| `LUMENFOLD_MOE_FAST_TOPK` | `1` *（未设即开）* | 启用 SM80+/SM120 `redux.sync` 存活位图 top-k MoE 路由（`91e1f43`，Qwen4 `-5.6% ~ -8.8%` `ms/r`；设 `0` 退回） |
| `LUMENFOLD_GLIMMER_FUSED_FP4_PREFILL` | `1` *（未设即开）* | 启用 `T>16` SM120 单遍合并访存 W4A4 激活量化器（`4ff2c97`；设 `0` 退回旧版逐组核） |
| `LUMENFOLD_GQA_NVFP4_LONG_SPLIT_MAX_WIDTH` | `320` | 将 `>=32K` 上下文下 `width=33..320` Glimmer `NVFP4` 全局层路由至 Split-KV（`capy-flash v0.21.0`, `1.42–2.54×` TTFT） |
| `LUMENFOLD_DFLASH_KEEP_TREE_ON_DIVERGE` | `1`（开） | 后缀拷贝分歧（`accept < 0.96`）时保留全接受胜出 DFlash-2 树（Basalt `fb960fa5ed`） |
| `LUMENFOLD_QWEN4_L2_PRELOAD` | `0`（关） | 可选 Qwen4 MoE `__ldcg` 预取；默认 `0`（单卡 5090 开启与 MoE 显存读取争抢带宽） |
| `--enable-prefix-caching`, `--prefix-cache-{host,disk}-gb` | 关 | L1 惰性零保底 Radix + L2 按 `MemAvailable` 钳制的 DDR5 + L3 `O_DIRECT` `xxHash64` NVMe（含持久化 `prefix_index.v1.bin`） |
| `LUMENFOLD_CHECKPOINT_MAX_CONCURRENCY` | `16` | 高并发下限制热检查点显存预占（`C=64` 实测省 `862–924 MiB` 显存） |
| `LUMENFOLD_SPARSE_MOE_TRTLLM_MIN_T` | `64` | 大批稀疏 MoE 解码切换 SM120 TRT-LLM 分组 CUTLASS 算子阈值 |
| `LUMENFOLD_NVFP4_WINDOW_GEMM` / `LUMENFOLD_NVFP4_FUSED_SOFTCAP` | `1` / `1` | 寄存器减半 TMA Split-K（`96–124 regs`, `0` 溢出）与融合 `out_mult + logit_softcap` |
| `LUMENFOLD_NVFP4_UNIFORM_SPLITS` / `LUMENFOLD_ATTN_BATCH_WAVES` | `1` / `1` | 64-key `UniformPages`（含 `W16` 单遍 KV 扫描）与 `B > 1` 单波次 GQA 钳制 |
| `LUMENFOLD_SUFFIX_SPEC` / `LUMENFOLD_DFLASH_TREE_MAX_CTX` | `1` / `49152` *（稠密）* | 保守原样 `SuffixAutomaton` 跳草稿与基于实时 `frontier_u` 的稠密 `>= 48K` `SoloCond` 路由（QSA/GDN 为 `0`） |
| `LUMENFOLD_DFLASH_HEAD_TOPK_MAX_COLS` | `16` *（全词表）* / `64` *（短表）* | 全量 202K NVFP4 融合 A16 top-k 限制为 `<=16` 列，使 `B>=2`（`cols>=17`）直走单遍 W4A4 `cuBLASLt` |
| `LUMENFOLD_DFLASH_TREE_SEQUOIA` / `LUMENFOLD_DFLASH_TREE_ALLOW_UNCOUPLED_T` | `0` / `1` | Mode A 默认（`Agent_28K_T1.0` `266.0`）；置 `SEQUOIA=1` 可在短文本 `T=1.0` 对话启用 Sequoia 采样 |
| `LUMENFOLD_DFLASH_LOCAL_KV_FP8` / `LUMENFOLD_DFLASH_HOST_CODEBOOKS` | `0` / `0` | `0` 保持 `BF16` DFlash 局部环与 GPU 显存码本（`1` 切回 FP8 / 主机内存回退） |

- **运维提示**：`Muse-Glimmer-1.5` 转换要求 ModelOpt `MIXED_PRECISION` safetensors（`NVFP4` MLP + `W4A16_NVFP4` 注意力/词头）；WSL2 下 DDR5 主机缓存自动按 `MemAvailable` 钳制（35 GiB VM 为 `8.60 GiB`）；`qwen4exp` 每会话固定占 ~50+ MiB BF16 GDN 状态（`< 2K` 短闲置会话建议 `DELETE` + 冷重算）；任何改动 `SoloRoutePolicy` 或 `host_tier_impl.h` 头文件的构建必须重新编译**全部 15 个** `targets/*/impl/variant.cpp.o`。
- **验证脚本**：[`bench/glimmer15_verify.py`](bench/glimmer15_verify.py) · [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) · [`bench/dogfood_suite.py`](bench/dogfood_suite.py) · [`bench/soak_suite.py`](bench/soak_suite.py)。

---

## 9. 许可证与上游致谢

基于 **Apache-2.0** 开源（[`LICENSE`](LICENSE)）。本项目是 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，衍生自 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)）的独立社区衍生版本，吸收了改编自 [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all) 的 Apache-2.0 扩展、[`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`gpillon/ignis`](https://github.com/gpillon/ignis) 的 MIT 算子/调度组件及 SGLang 的 Apache-2.0 前缀缓存逻辑；与任何上游组织无隶属或背书关系，详见 [`NOTICE`](NOTICE)。
