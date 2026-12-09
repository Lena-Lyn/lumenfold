# 为什么做 Lumenfold：脱离“单路跑分”，把单张 5090 变成云端 AI 的并发 Worker 池

*Language: [English](architecture.md) | **中文版***

![脱离单路跑分陷阱：云端 SOTA 编排 + 本地 5090 分布式 Worker 池](assets/distributed-worker-pool.zh-CN.svg)

聊到在 32 GB RTX 5090 上跑本地大模型，大多数讨论仍停留在**“单路交互式跑分”**：关掉 `<think>` 思考、锁死 `temperature=0`、发一条短 prompt 测极限 `tok/s`，或把百 B 模型放进内存慢慢跑。

**Lumenfold 从第一天起解决的就是另一件事：** 把单张 32 GB RTX 5090 变成**受云端 SOTA 编排驱动、具备 `862K–932K` 纯显存上下文、支持 1–16 路高带宽动态并发的本地分布式算力节点**。

---

## 一、核心思想：云端旗舰做大脑，本地多路并发做 MapReduce 算力池

把本地引擎接入真实研发与 Agent 工作流，很快会面对两个物理事实：

1. **显存带宽账决定了“并发才能摊薄搬运成本”**
   - RTX 5090 拥有 **1,792 GB/s** GDDR7 带宽。单路解码（`B = 1`）每前进一步都要搬运 **`20.23 GiB`** 显存常驻权重（实测日常代码 `1K–64K` 为 **`297–373 tok/s`**，数学/结构化峰值 **`590–797 tok/s`**）。
   - 当云端同时派发 **4 到 8 路并行子任务** 时，**读一次权重顺手推进多路解码**：全功能满配下，4 路并发达 **`850–1,058 tok/s`**，8 路并发达 **`1,292–1,447 tok/s`**（全程 `0` 抢占、`0` 次 Graph 重建）。

2. **个人桌面级 MapReduce：保护云端 SOTA 的上下文与配额**
   - **云端 SOTA（控制面 / Reduce）**：擅长顶层规划与疑难拍板，但经不起数十万 token 原始日志直接污染上下文。
   - **本地 5090 并发池（执行面 / Map）**：以纯本地成本并发消化长文档解析、仓库审计与多模态校验，几秒内只把结构化摘要与精确 Diff 交回云端汇总。

---

## 二、设计取舍对照（明确目标，不混口径）

| 设计维度 | 单人桌面极限 / 内存卸载大模型路线 | **Lumenfold（云端编排驱动的并发 Worker 池）** |
|---|---|---|
| **第一优先级** | 极限 `T=0` 单路延迟或跨内存/SSD 跑大于 32 GB 模型 | **全功能在线下的多路有效汇总吞吐**（视觉 + `<think>` + `T>0` 采样全开） |
| **并发与上下文机制** | `-np` 静态切槽（并发翻倍即单路上下文折半） | **纯显存 `862,464` NVFP4 KV 动态池**按页准入，实测单卡无缓存跑通 **`512K`（`207.4 tok/s`，仍余 `2,570 MiB`）** |
| **预填充算力 vs 极限容量** | 全程 A16 预填充以保留近 1M 极限 KV 容量 | 默认启用 **SM120 `W4Fp4` + `GPack=8` 紧过滤稀疏 FA2**（`4K` 峰值 **`30.3K tok/s`**，`16K` 稳 **`24.8–26.6K`**）；也可用 `LUMENFOLD_QWEN4_PREFILL_A16=1` 回退 A16 |
| **并发投机解码** | 固定草稿步长或高并发快速退化 | **三段并发自适应 DFlash2 + 默认无损 GPU `SuffixBatchTracker`**：`T=0.6` 实测 `328–378 tok/s`（最高保留 `97.1%` 贪心速度） |
| **混合注意力前缀复用** | 线性注意力状态无法事后任意回退导致跨请求失效 | **2-Hit 自动晋升共享前缀 + `36 GiB` 锁页 DDR5**：16K 冷启动 **`598.1 ms` → 干扰后热命中 `47.85 ms`（`12.5×` 提速）** |

> **客观致敬：** `Wallawalla47/Infernix` 等社区项目在 Windows 驱动、`Dense8`/2-bit 筛选以及百 B 专家内存/NVMe 流式卸载上做出了卓越探索；而 **Lumenfold 专注另一块核心拼图：Linux/WSL2 无头 API 编排、SM120 `W4Fp4` 预填充 + `GPack=8` NVFP4 KV、4–8+ 路并发不塌缩与 36 GiB DDR5 前缀虚拟化。**

---

## 三、平衡型上下文分层设计（`32 GB 显存 + 36 GiB 锁页 DDR5`）

1. **`862,464` 纯显存 NVFP4 KV + `60 MiB` CUDA VMM（启动余 `6.01 GiB`）**
   - 自研 **SM120 NVFP4 FlashAttention-2**（硬件 `e2m1x2` 内联反量化 + `GPack=8` 8-token 紧过滤稀疏 Gather）+ **FP8 QSA 索引器**将全注意力 KV 页压缩至 `491,520 B`。
   - 精确目标级派生显存预算（`Package::projected_derived_residency_bytes`）替代通用 `1.5×` 全表预估（`4,605 MiB`），挽回超过 `2.6 GiB` 显存，在 `chunk=4096` 下自动解析出 **`862,464` KV tokens**（`13,476` 页，`chunk=2048` 可达 `932,416` tokens），并在 **`512K`（`523,342` tok）** 单路无缓存满跑时以 **`207.4 tok/s`** 解码、跑完仍余 **`2,570 MiB`** 显存。
   - 用 `24 KiB` L1 驻留位图 O(1) 页池和 64 颗温热 VMM 颗粒取代 `194K+` 长度线性扫描，彻底消除 WSL2 VMM 解除映射抖动。

2. **混合 GDN 2-Hit 自动共享前缀复用（16K 命中 `47.85 ms`）**
   - 混合线性注意力（GDN）状态不能事后回退到任意中间页，因此采用两步命中晋升（`shared_prefix_seen`）：首次请求仅记录 64-tok 页哈希，第二次同前缀请求自动在最长公共页边界捕获 GDN+KV 快照，后续并发 Agent 配合 `meet_held` BPE 边界锚定直接零拷贝借用整页 KV。实测 `16,144` token 共享前缀冷启动 **`598.13 ms`**，穿插无关干扰请求后热命中 **`47.85 ms`（TTFT 提速 `12.5×`，复用 `16,064` tokens）**。

3. **`ondemand` 动态准入 + `36 GiB` 锁页 DDR5 `ActiveSpill`**
   - 辅助状态采用 `60 MiB` CUDA VMM 颗粒按需提交，并在超限时通过 PCIe 5.0 异步溢出至 `36 GiB` 锁页 DDR5，全程多并发与 `512K` 压测保持 **0 抢占、0 扩容拒绝**。

---

## 四、SM120 内核优化亮点

![RTX 5090 无缓存并发解码与长上下文预填充实测](assets/concurrency-scaling.zh-CN.svg)

- **SM120 `W4Fp4` 预填充 + `GPack=8` 紧过滤稀疏 Gather + `>32K` 两级 FP8 QSA 剪枝**：`4K / 8K / 16K / 32K / 64K / 128K / 512K` 无缓存冷预填充分别实测达 **`29.9K（峰 30.3K）/ 27.9K / 24.8K–26.6K / 24.6K / 19.0K / 16.4K / 7.5K tok/s`**。
- **零重建 DFlash Graph 拓扑 + 全链路 SM120 PDL 融合核**：完整编码 `split_swa` / `qsa_sparse` / `qsa_pruned` / `bidir_wide_block` 状态位，实现 `1K..262K` 全程 **0 次 Graph 重建**；组合 `w8_up_finish_small_t_kernel`、`w8_vocab_pipelined_kernel`、单 CTA 融合 MoE Router、`kSparseMoeTrtllmMinTokens = 9` 拐点、85-split 解码与 64 分片 Split Top-K。
- **三段并发自适应 DFlash2 + 默认无损 `SuffixBatchTracker`**：1–2 路锁死 `k=7`、3–8 路动态 `{3,7}`、9+ 路自动纯解码；精确 Top-K 残差拒绝采样在 `T=0.6` 下实测 `327.5–378.3 tok/s`（最高保留 `97.1%` 贪心速度），`T=1.0` 仍达 `335.7–369.1 tok/s`。

---

*完整汇总表、系统依赖、编译运行命令与一键复现脚本见 [`README.zh-CN.md`](../README.zh-CN.md)（[English](../README.md)）及 [`bench/benchmark.py`](../bench/benchmark.py)。*
