# 为什么做 Lumenfold：脱离“单路跑分”，把单张 5090 变成云端 AI 的并发 Worker 池

*Language: [English](architecture.md) | **中文版***

![脱离单路跑分陷阱：云端 SOTA 编排 + 本地 5090 分布式 Worker 池](assets/distributed-worker-pool.zh-CN.svg)

聊到在 32 GB RTX 5090 上跑本地大模型，大多数讨论仍停留在**“单路交互式跑分”**：关掉 `<think>` 思考、锁死 `temperature=0`、发一条短 prompt 测极限 `tok/s`，或把百 B 模型放进内存慢慢跑。

**Lumenfold 从第一天起解决的就是另一件事：** 把单张 32 GB RTX 5090 变成**受云端 SOTA 编排驱动、具备 806K 级纯显存上下文、支持 1–16 路高带宽动态并发的本地分布式算力节点**。

---

## 一、核心思想：云端旗舰做大脑，本地多路并发做 MapReduce 算力池

把本地引擎接入真实研发与 Agent 工作流，很快会面对两个物理事实：

1. **显存带宽账决定了“并发才能摊薄搬运成本”**
   - RTX 5090 拥有 **1,792 GB/s** GDDR7 带宽。单路解码（`B = 1`）每前进一步都要搬运 **`20.23 GiB`** 显存常驻权重（实测不同领域单路在 **`348.3–489.8 tok/s`**）。
   - 当云端同时派发 **4 到 8 路并行子任务** 时，**读一次权重顺手推进多路解码**：全功能满配下，4 路并发达 **`679.7–839.1 tok/s`**（哪怕 **4×64K = `261K` 并发 KV** 也稳跑 **`545.6 tok/s`**），8 路并发达 **`1,152.3 tok/s`**。

2. **个人桌面级 MapReduce：保护云端 SOTA 的上下文与配额**
   - **云端 SOTA（控制面 / Reduce）**：擅长顶层规划与疑难拍板，但经不起数十万 token 原始日志直接污染上下文。
   - **本地 5090 并发池（执行面 / Map）**：以纯本地成本并发消化长文档解析、仓库审计与多模态校验，几秒内只把结构化摘要与精确 Diff 交回云端汇总。

---

## 二、设计取舍对照（明确目标，不混口径）

| 设计维度 | 单人桌面极限 / 内存卸载大模型路线 | **Lumenfold（云端编排驱动的并发 Worker 池）** |
|---|---|---|
| **第一优先级** | 极限 `T=0` 单路延迟或跨内存/SSD 跑大于 32 GB 模型 | **全功能在线下的多路有效汇总吞吐**（视觉 + `<think>` + `T>0` 采样全开） |
| **并发与上下文机制** | `-np` 静态切槽（并发翻倍即单路上下文折半） | **纯显存 805,952 NVFP4 KV 动态池**按页准入，支持单卡跑通 **`512K`** 长上下文 |
| **预填充算力 vs 极限容量** | 全程 A16 预填充以保留近 1M 极限 KV 容量 | 默认启用 **`AllowA8` FP8 预填充**（仅占 `1,222 MiB`，4K 预填充 **`22.3K tok/s`**）；也可用 `LUMENFOLD_QWEN4_PREFILL_A16=1` 回退 A16 |
| **并发投机解码** | 固定草稿步长或高并发快速退化 | **并发感知 DFlash2 + Q4 草稿核 + GPU Suffix 自动机**：`T=0.6` 保留贪心 **`97.2%`** 速率 |
| **长短混跑隔离** | 后台 16K 大 prefill 导致前景流式输出长期卡顿 | **微切片预填充 + 隔离调度**：16K `10.8K tok/s` 注入下并发解码 `p50 13.4 ms / p95 47.7 ms`，**0 抢占** |

> **客观致敬：** `Wallawalla47/Infernix` 等社区项目在 Windows 驱动、`Dense8`/2-bit 筛选以及百 B 专家内存/NVMe 流式卸载上做出了卓越探索；而 **Lumenfold 专注另一块核心拼图：Linux/WSL2 无头 API 编排、SM120 FP8 预填充 + NVFP4 KV、4–8+ 路并发不塌缩与 36 GiB DDR5 前缀虚拟化。**

---

## 三、平衡型上下文分层设计（`32 GB 显存 + 36 GiB 锁页 DDR5`）

1. **`805,952` 纯显存 NVFP4 KV + `60 MiB` CUDA VMM（启动余 `6.17 GiB`）**
   - 自研 **SM120 NVFP4 FlashAttention-2**（硬件 `e2m1x2` 内联反量化）+ **Group-32 FP8 QSA 索引器**将全注意力 KV 页压缩至 `491,520 B`。
   - 精确目标级派生显存预算（`Package::projected_derived_residency_bytes`）仅计入主干实际派生的 **`1,222 MiB`** FP8 预填充平面，替代通用 `1.5×` 全表预估（`4,605 MiB`），挽回约 `2.66 GiB` 显存使可用上下文从 `454K` 翻倍至 **`805,952` KV tokens**（`max_model_len = 780,281`），并在 **`512K`（`522,053` tok）** 单路满跑时仍剩 **`2,311 MiB` 空闲**。

2. **跨请求共享前缀复用（16K 命中 `47.06 ms`）**
   - 多个并发 Agent 共用同套系统规范与代码库时，配合 `meet_held` 字节级 BPE 边界锚定避免拼接击穿；实测 `16,363` token 前缀在多轮干扰后仍以 **`47.06 ms` TTFT** 秒级热命中（较冷启动 **`869.33 ms` 提速 `18.5×`**，复用 `16,320` tokens）。

3. **`ondemand` 动态准入 + 36 GiB 锁页 DDR5 `ActiveSpill`**
   - 辅助状态采用 `60 MiB` CUDA VMM 颗粒按需提交，并在超限时通过 PCIe 5.0 异步溢出至 `36 GiB` 锁页 DDR5，全程多并发与 `512K` 压测保持 **0 抢占、0 扩容失败**。

---

## 四、SM120 内核优化亮点

![RTX 5090 无缓存并发解码与长上下文预填充实测](assets/concurrency-scaling.zh-CN.svg)

- **`AllowA8` 列主序直写预填充（`w8a8_gemm_store`）+ Capture 安全 `W4Fp4`**：消除 BF16 中间落盘开销，4K–128K 预填充分别达 `22.3K / 19.4K / 15.7K / 12.7K / 9.5K tok/s`。
- **Q4 DFlash2 草稿核 + GPU `SuffixBatchTracker`**：DFlash2 量化为 `q4_tile` 并实现 `context_key`/`context_value` 对 `query_key_value` 零拷贝别名复用，配合 32 分片 Split Top-K 与设备端 Suffix 自动续写覆写（`suffix_proposer.h`）。
- **CUDA 13 PDL + 32 位 `CausalConv1d` 修复**：GDN 递推/分块内核与 TRT-LLM MoE（`T >= 9`）在 CUDA Graph 内接入 `PDL`；`causal_conv1d.cu` 改用 32 位无符号块索引消除 64 位整数除法与 `sm_120a` 编译错误。
- **无损随机采样（`T > 0`）**：精确 Top-K 残差拒绝采样在 3 领域基准中，`T=0` 均值 **`358.75 tok/s`**，`T=0.6` 保持 **`348.77 tok/s`（`97.2%` 贪心速率）**，`T=1.0` 仍达 **`338.21 tok/s`**。

---

*完整汇总表、编译运行命令与复现脚本见 [`README.zh-CN.md`](../README.zh-CN.md)（[English](../README.md)）及 [`bench/benchmark.py`](../bench/benchmark.py)。*
