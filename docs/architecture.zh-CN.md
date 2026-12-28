# Lumenfold 架构与设计哲学：把单张 RTX 5090 变成受控的弹性推理操作系统

*Language: [English](architecture.md) | **简体中文***

![Lumenfold 架构理念：把单张 5090 变成受控的弹性推理操作系统](assets/distributed-worker-pool.zh-CN.svg)

一台搭载 RTX 5090 32 GB、96 GB DDR5 与 4 TB NVMe 的消费级工作站，在传统本地部署方式下，大部分硬件长期处于闲置状态：要么只服务单一聊天窗口，DDR5 与 NVMe 几乎零利用；要么为了支持并发把 32 GB 显存静态切成固定槽位、或为并发槽位预先锁死空闲显存，一开多路并发，每路可用上下文就被硬生生截断。

**Lumenfold 从操作系统资源管理的角度重新设计单卡推理引擎**——把整台机器的显存、内存、NVMe 与 SM120 算力抽象成一个**零保底弹性池 + 确定性控制面**，供人类运维或云端 SOTA 编排器按需调度。

---

## 一、两条铁律：零保底弹性资源池与《苦涩的教训》

### 1. 零保底弹性资源池（`--max-num-seqs auto` + 视觉常开 + 原生 1M 纯显存）
- 引擎**绝不**静态切分每路上下文、**绝不**为空闲并发槽位预锁物理显存，也**绝不**拆出关闭视觉的 `text` 模式或迫使你在“单路 1M”与“高并发”之间重启切换。
- **全量逐槽位/逐批行 `floor_slots = 0` CUDA VMM 虚拟内存映射**：
  - `ElasticKvRegion` 与 `ElasticSlotPool` 支持显式 `zero_floor` 语义（`floor_slots = 0, overcommit = true`），即使 `S = 1` 也一律走弹性 VMM 路径。
  - 在 `DecoderState`（`decoder_state.cpp`）中，`state_slots_` 将 `LinearAttentionStatePool`（GDN 循环态与卷积态）与按 slot-major 排布的 `NgramPleStatePool` 同槽打包进共享的 `floor = 0` `ElasticSlotPool`，共用 `2 MiB` 颗粒尾余、零空闲保底；`qsa_tail_pool_` 与 `DecoderCheckpointStore` 同样采用 `floor = 0` VMM。
  - 逐轮 / 逐批动态缓冲——`gdn_replay_pool_`、`round_prefix_pool_`（`RoundState` logits/hidden/bitmask）、`workspace_prefix_pool_`（`workspace_storage`）与 `DFlashCommitDevice`（`ensure_draft_dist_buffers`、`ensure_dflash_shortlist`、`ensure_dflash_commit_device`，并共享 `.engine_scope = kv_region->engine_scope()` 以避免 `--vision` 下重复计入 `text_kv` 未映射池）均按活跃批宽 `B` 动态映射 `2 MiB` 前缀颗粒。回收采用**两级空闲回收策略**：活跃流量期间，无状态请求完成时立即清零 KV（`kv_used_tokens == 0`，零漂移）并异步回收辅助槽位（`1..127`），同时保持热槽位 `0`、执行 scratch、热 KV 物理颗粒与已捕获 CUDA Graph 驻留，避免逐请求触发 WDDM2 VMM 重映射抖动；而在启动预热收尾、显存压力或持续空闲冷却（`LUMENFOLD_IDLE_RECLAIM_SECONDS`，默认 `15 s`）后，`reclaim_idle_transient_vram()` 执行 `release_transient_elastic_pools_if_idle(/*release_empty_lanes=*/true)` 与 `trim_default_cuda_mem_pool()` 将 `mapped_slot_vram_bytes` 归零至 `0 B`，而 KV 物理颗粒归还（`reclaim_kv_reserves_for(*decoder)`）与多批 CUDA Graph 淘汰仅在真实显存压力下触发。
  - 准入判定通过 `required_admission_headroom_bytes()` 提前把未映射工作区/回放/轮次缓冲与 `192 MiB` 裕量计入门槛，借助基于 `elastic_release_epoch_` 节流的一次性回收与 `O(1)` 空白槽位选择（`find_admission_lane`、`slot_headroom_exhausted` 早退）消除 128 路突发排队抖动，并在极端压力下抛出可恢复的 `DeviceOutOfMemory` 退让而非进程崩溃。
  - 在 `--elastic-kv` 下，`prepare_graphs()` 将预捕获上限设为 `eager_decode_graph_batch_limit_ = 1`，移除按最大并发数静态预扣的多批图显存；`batch_size >= 2` 在运行中首次遇到时预热（`lazy_warmed_batches_`）并由 `prepare_decode_graph_for_round()` 懒捕获实例化，在 `192 MiB` 显存保护线（`kLazyDecodeGraphHardFloorBytes`）之上按 LRU 动态淘汰冷图。
  - **当前构建（`perf/dignity-v8`, `2026-12-27`）**：新增惰性零保底 `GpuPrefixStorage` 与基于真实空闲显存动态增长/驱逐的 `PrefillGraphFamily`（`0b16c18`/`3e38b82`）、双旗舰默认常驻 MXFP8 ViT（`--vision-fp8`、`MuseGridCache`、SM120 FP8 `D=96` ViT 注意力 `>=6144` patches；Qwen4 `VisionTowerGridCache` 消除每图 28 次 H2D 拷贝）、按 `MemAvailable` 自动钳制的 DDR5 主机缓存（35 GiB WSL2 为 `8.60 GiB`）、跨重启持久化 NVMe **`prefix_index.v1.bin`**（Glimmer `29` 条 / Qwen4 `14` 条恢复，`0 skipped`）、`SoloRoutePolicy` 7 臂 `M=16` 默认锚点（`4.2/4.8` tpr 晋升 `M=24/32`）与非树计时开销移除、`+1` 前瞻 KV 页（`818` 轮 `0` 次 `disarm(trim_kv)`）、`warmup()` 预捕获 `While` 门铃、融合 `dflash_conv_rmsnorm_kernel<DoAblate>` + `LUMENFOLD_DFLASH_ABLATION_ALIGN=1`，Basalt `714ed48fb6` SM120 路由 W4A16 `L2::evict_first`，以及 **Wave 4**：`capy-flash v0.21.0` 长上下文短消息 Split-KV 路由（`LUMENFOLD_GQA_NVFP4_LONG_SPLIT_MAX_WIDTH=320`，`>=32K` 下 `width=33..320` TTFT 提速 `1.42–2.54×`）、Basalt `dab75a331d` CUDA 流优先级（计算/DFlash/MoE 高优先，`load_stream`/`copy_stream` 低优先）、Basalt `fb960fa5ed` 分歧保留树（`LUMENFOLD_DFLASH_KEEP_TREE_ON_DIVERGE=1`）默认关闭的 `LUMENFOLD_QWEN4_L2_PRELOAD=0`，以及 **Wave 5（`4ff2c97`）**：单遍合并访存 SM120 W4A4 激活量化器（`T>16`、`27–29 regs`、`0 spills`、`0 smem`，`6/6` 预填充档位 `-2.3% ~ -9.3%`，`64K -277.5 ms`）；**Wave 6（`91e1f43`）**：移植 Basalt `4e57c772e` SM80+/SM120 `redux.sync` 存活位图 top-k MoE 路由（`LUMENFOLD_MOE_FAST_TOPK` 默认开启）并升级 WSL **CUDA 13.5** 工具链与运行时（`nvcc`/`ptxas V13.5.79`、`libcublasLt.so.13.11.0.59`、`libcudart.so.13.5.76`），Qwen4 单路 `ms/r` 降 `-5.6% ~ -8.8%`（`B=8 +14.8%`）、Glimmer `B=8` `sum_dec` 升至 `2,167.3 tok/s`（`+19.6%`），`T=0.0` 全一致且零额外显存。
  - **历史 VMM 尺寸基线（commit `b652922`）**：`--max-num-seqs auto` 提供 **`128` 个虚拟槽位**（`kMaximumBatchColumns = 128`），在 `--max-num-seqs 1`（剩余 `8,501 MiB`）、`32`（剩余 `8,499 MiB`）与 `auto`（剩余 `8,493 MiB`）之间空闲剩余显存（free VRAM）最大差值仅 **`8.0 MiB`**，空闲时 `mapped_slot_vram_bytes = 0.0 MiB`。
- **原生 1M 零 YaRN 与前后端一致 Headroom**：
  - 在 `--max-model-len auto` 下，`targets/registry.cpp` 严格将单路 `max_context` 钳位至模型原生上限 **`1,048,576`（1M，`yarn_enabled = false`，`rope_scaling_factor = 1.0`）**，绝不在弹性 KV 池（`1,343,488` tokens）大于 1M 时自动开启虚假静态 YaRN 拉伸——富余 KV 池留给并发共享。
  - 规划期与运行时 `PagedKVPool` 保护阈值统一至同一标准（`512 MiB`）；在统一 `--max-num-seqs auto + 视觉常开` 进程上实跑真实 **`1,048,576`-token 纯显存请求**，冷预填充 **`15,730 tok/s`**、解码 **`279.9 tok/s`**，跑完仍余 **`1,274 MiB` 物理显存**（严格高于运行时保护阈值）。

### 2. 机制与策略严格分离（The Bitter Lesson）
Lumenfold 严格克制“在 C++ 引擎内部写智能调度/隐式驱逐启发式”的诱惑：
- **具名会话零隐式驱逐**：凡携带显式 `session_id` 的持久会话进入 `retained_vram` 后，引擎**绝对禁止**通过内置 LRU 或 `(priority, last_active)` 启发式暗中驱逐；显存或槽位不足时，新请求按 `(priority DESC, arrival_seq ASC)` 排队，`POST /v1/control/sessions/{id}/thaw` 直接返回 `409 Conflict`，交由外部编排器显式 `park` 或 `DELETE`。无 `session_id` 的一次性无状态请求结束后立即释放独占槽位回 VMM，共享前缀则支持通过 `POST /v1/control/prefix-cache/clear` 显式清零。
- **引擎内部只提供确定性机制与物理真相**：
  - 精确上报 `kv_capacity_tokens / kv_used_tokens / kv_free_tokens`、`kv_page_size = 64`（每页字节 `page_bytes = 399360` 由主端口 `GET /kv_stats` 返回）、`yarn_enabled`、`rope_scaling_factor`、`max_num_seqs_auto`、`virtual_slot_capacity`、`mapped_slot_vram_bytes`、VRAM / DDR5 / NVMe 字节数、会话状态及请求队列。
  - 控制面原语支持通过 `--control-port 5095`（`127.0.0.1:5095` 独立 16 线程池）与推理端口物理隔离，主端口同时保留 `+32` 预留线程；在反向代理或本地编排网关层应将 `/v1/control/*` 严格限制为仅本机回环访问（`127.0.0.1` / `::1`），对非回环局域网调用直接返回 `403 Forbidden`。
- **全生命周期批内 VIP QoS 隔离（`GET/POST /v1/control/qos`）**：默认关闭（零开销）。开启后（`isolate_vip_batch: true` 默认开启）：
  1. 只要存在任何处于 **decoding、prefilling、KV 等待或排队** 状态的 VIP 请求（`vip_prefill_lanes`、`queued_vip_requests`），`vip_active` 即为 `true`；
  2. 后台预填充延迟或切片至最低 `64`-token 块（`background_prefill_chunk_cap >= 64`），并在每块边界立即重新检查 VIP 到达；
  3. 开启 `isolate_vip_batch: true` 时，`stride - 1` 轮运行**纯 VIP batch**（`vip_only_rounds`），第 `stride` 轮运行**纯后台 batch**（`background_only_rounds`），彻底消除后台批宽对 VIP CUDA 执行步长的拖拽，同时保证后台永不饿死；
  4. 多 VIP 严格按 `(priority DESC, arrival_seq ASC)` 排序调度。

---

## 二、三级存储物理账本：精确页字节推导与 `park` / `DELETE` 决策

`Qwen4-35B-A3B` 为 **40 层**混合注意力架构：**30 层 Gated DeltaNet（GDN）线性循环层 + 10 层带 QSA（top-2048）稀疏索引的全注意力层**（`full_attention_interval = 4`，`kv_heads = 2`，`head_dim = 256`，`page_size = 64` tokens，`quant_group = 16`，`kQsaIndexerStorageHeadDim = 48`）。

### 64-Token NVFP4 KV 页大小精确推导（源码逐字节核对）
依据 `decoder_state.cpp`、`nvfp4_kv.h`、`qsa_indexer.h` 与 `dtype.cpp`，每个 64-token 物理页在每层全注意力层上由 5 个平面组成：
- **`K` 打包 E2M1 码字（`DType::NVFP4`，1 字节存 2 个 4-bit 码）**：`(256 / 2) × 2 × 64 = 16,384 B` / 层
- **`V` 打包 E2M1 码字（`DType::NVFP4`，1 字节存 2 个 4-bit 码）**：`(256 / 2) × 2 × 64 = 16,384 B` / 层
- **`K` 分组缩放因子（`DType::FP8_E4M3FN`，每 16 维 1 字节）**：`(256 / 16) × 2 × 64 = 2,048 B` / 层
- **`V` 分组缩放因子（`DType::FP8_E4M3FN`，每 16 维 1 字节）**：`(256 / 16) × 2 × 64 = 2,048 B` / 层
- **`QSA` 稀疏索引平面（`DType::FP8_E4M3FN`，每 token `48 B`）**：`48 × 1 × 64 = 3,072 B` / 层
- **单层全注意力每页合计**：`16,384 + 16,384 + 2,048 + 2,048 + 3,072 = 39,936 B`（`39 KiB`）
- **10 层全注意力每页总大小**：**`10 × 39,936 B = 399,360 B`**（**`390 KiB/page`** = `6,240 B/token`）

以 `1,048,576` tokens（`16,384` 页）计，全注意力 NVFP4 + QSA 净负载为 `16,384 × 399,360 B = 6,543,114,240 B`（约 `6.094 GiB`）。

### GDN 状态物理下限与分层存储健壮性
- **推理内核不直读 SSD/DDR5**：活跃推理计算全部在 GPU 显存内进行；DDR5（`HostKvPool`）与 NVMe（`FileKvStore`）仅用于会话级冷 `park` 与 `thaw`。
- **GDN 循环态保持 BF16（`~50 MB`+ 物理下限）**：30 层 GDN 循环状态（`30 MiB`）+ 卷积状态 + QSA tail 环 + 序列化对齐/块打包决定了每个暂停会话无论长短都带有一份固定的 **`~50 MB`+ BF16 GDN 状态体积**（NVMe 实测：`1,191` tokens 占 **`91.5 MiB`**，`8,352` tokens 占 **`133.1 MiB`**）。
- **混合前缀 2-Hit 自动晋升与共享**：首次记录 64-token 页哈希，第二次在最长公共页边界捕获 GDN + KV 快照，第三次起零拷贝借页复用（共享前缀热命中 **`25.7 ms` vs `577.1 ms` 冷读（`22.49×`）**、107K 第 2 轮复用 `107,058` tokens，8 路 4K 代码前缀 **`86.6%`**）。
- **并发与零孤儿落盘加固**：`file_store.cpp` 遇到旧 `SGK1` 对象时仅对该次读取退回 buffered `pread` 而不再进程级永久关闭 `O_DIRECT`；`host_tier_impl.h` 在 DDR5 被活跃租约占满时在超时边界内退避等待再重试；并通过 `FileKvStore::list_keys()`、`in_flight_disk_reads` 读保护跟踪以及覆盖 Checkpoint/Chunk 全对象的 `pending_disk_erases` 与 `control_clear_prefix_cache` 清盘扫描彻底根除 NVMe 孤儿文件。

结合 RTX 5090 **`~28.3K tok/s`** 冷预填充峰值算力，外部编排器拥有清晰的物理决策边界：

| 会话长度 / 状态 | 推荐控制面操作 | 历史物理耗时实测依据（`b652922`） |
|---|---|---|
| **短会话闲置（`< 2K` tokens）** | **`DELETE` 直接销毁 + 需要时冷重算** | 冷预填充 `2K` 纯计算约 `~72 ms`，比序列化 GDN 状态更快且零 SSD 磨损 |
| **中等会话等工具回调（`2K–8K`）** | **`POST /park` (`target="host"`)** | 驻留锁页 DDR5，场景 2 实测 `DDR5 → VRAM` 恢复 **`8.33 ms`**（净快 `8.31×`） |
| **长会话暂停（`8K–100K+`）** | **`POST /park` (`target="disk"`)** | 场景 2 实测 `8,352` tokens（`133.1 MiB`）从 NVMe 唤醒：`56.57 ms`（含 xxHash64）+ `8.33 ms`（RAM→VRAM）+ `31.25 ms` TTFT = **`96.15 ms`**，对比冷重算 `329.04 ms`（**TTFT 快 `10.53×`，全链路净快 `3.42×`**）（独立 3 轮 `park_thaw` 清缓存中位数，8,420 tokens：NVMe→VRAM 热 TTFT `20.1 ms` vs 冷重算 `315.6 ms` = **`15.55×` TTFT**，计入冷搬运 `93.8 ms` = **`3.38×` 全链路**；DDR5 层 **`14.85×` TTFT / `9.36×` 全链路**） |
| **正在运行且急需腾槽位** | **`POST /park` (`preempt=true`)** | 实测对运行中 worker 停流落盘 NVMe（`91.5 MiB`）耗时 **`63.6 ms`**，客户端平滑收到 `finish_reason="cancelled"` |

---

## 三、SM120（RTX 5090）核心内核与执行栈

![零重启弹性并发吞吐曲线](assets/concurrent-throughput.svg)

Lumenfold 围绕 Blackwell（`sm_120a`）+ CUDA 13.0 对四条核心热点链路做底层优化：

1. **纯 GPU 无约束 DFlash2 CUDA Graph（剥离 `cudaLaunchHostFunc`）**：在 `dflash_impl.h` `variant_key` 第 16 位编码 `has_constraints`，无约束预捕获图统一以 `constraints = nullptr` 构建，彻底省去每轮验证图中的宿主机往返；在同一 `--max-num-seqs auto` 进程下，连续批处理（`struct`，`cache=0`）在 **`C = 32` 达到稳态峰值 `9,884.4 tok/s`（端到端 `9,407.1 tok/s`）**，并免重启继续扩展至 `C = 64`（`3,285.9 tok/s`）。
2. **数值精确的 SM120 Small-T 算子融合（`hc-fused` + `tma_w4a16 SmallT` + 稠密 `W4FP4`）**：`w8_hc_fused_kernel<T>` 改用高精度 Phase-0 归一化与 `__threadfence()`，根治 40 层误差漂移，严格 `T=0.0` 无界 JSON Schema 达到 **`3/3`（`299.0 tok/s`，`rep=0.000`）**，`raw-k0` 基线达 **`314.2 tok/s`**（`DENSE_W4=1`）。
3. **`SoloDraftPolicy` 动态验证窗 + 第 35 层早提交 + SM120 PDL**：单路自动收放验证窗并锁定零同步融合图（`prose 385.3`、`conv 439.8`、`struct 961.3 tok/s`），第 35 层通过侧流与 PDL 隐藏草稿准备气泡。
4. **原生纯显存 1M 长上下文通路（`YaRN=OFF`，零 CPU 卸载）**：SM120 `W4Fp4` 预填充 + `nvfp4_compact_prefill_warp`（`GPack=8`）+ FP8 E4M3FN QSA 索引器 + 8-CTA 簇 DSMEM Top-K，在同一 `--max-num-seqs auto + 视觉常开` 进程上实跑 `1,048,576` tokens 达 **`15,730 tok/s`** 预填充 / **`279.9 tok/s`** 解码，跑完仍余 **`1,274 MiB` 显存**。

---

## 四、端到端验证与坦诚列明的架构边界

![真实生产压测实录：24 租户混跑 + 显式控制面全周期](assets/multi-tenant-dogfood.zh-CN.svg)

以下回归数据采集自历史提交 `b652922`（最新 `perf/dignity-v8` `2026-12-27` 实测吞吐、常驻 MXFP8 视觉与跨重启 `prefix_index.v1.bin` 数据见 [`README.zh-CN.md`](../README.zh-CN.md)）：
- **CTest 回归实况**：**`223` 通过 / `36` 跳过 / `9` 失败**（总计 `268` 项；跳过原因：36 项缺少可选硬件或外部模型权重的跳过项（多卡、SM90、LoRA、Inkling/Qwen3.5/Gemma 等）；非引擎源码失败（`engine_code_failures=0`）：8 项依赖未随仓附带外部解析/前端语料夹的测试、1 项 WSL2 WDDM 下 `cudaMallocAsync` 填满 0 KiB 后无粘滞 CUDA 报错的特性差异（`sinfer_sampled_logprob_oom_test`））。 核心实测通过项含 `sinfer_control_plane_test`, `sinfer_file_kv_store_test`, `sinfer_host_kv_tier_test`, `sinfer_bounded_expert_cache_test`, `sinfer_gdn_input_proj_conv_record_test`, `sinfer_derived_plane_lifetime_test`, `sinfer_gqa_attention_test`, `sinfer_sigmoid_mul_test` 等 9 项核心测试。
- **生产混跑自测 [`bench/dogfood_suite.py`](../bench/dogfood_suite.py)**（`86.2 s`，5/5 场景通过，24 租户全 17/17 项检查全过，峰值 `75.4 °C`）：验证 1A 一次性生成 585 行 Python LSM-Tree 存储引擎（`10.29 s`，`681.13 tok/s`，本地 `python3` 实跑通过（`exit=0`，`1.06 s`））、1B 5 个 C++ 源码文件 107K 精读（`3/3` 全中，第 2/3 轮 TTFT 降至 `56.1 / 65.3 ms`）、1C `5/5` 严格 JSON Schema（`491.1–673.0 tok/s`）与 24 租户全周期控制面。
- **全链路 VIP QoS 隔离 + 200 轮混沌浸泡 [`bench/soak_suite.py`](../bench/soak_suite.py)**：验证满载 VIP 解码 **`60.8 → 360.6 tok/s`**（`isolate+defer+cap` **`5.93×`**；单 `isolate` `124.9`、`stride+cap` `158.5`，`zero_starvation=True`）、VIP Prefill 保护（`120.5 → 79.8 ms`）、`--control-port 5095` P99 **`8.7 ms`**、严格 **`kv_delta_tokens == 0`**、**`0` 具名驱逐**与 `0` 残留/孤儿/`.tmp` 文件。

### 坦诚列明的架构边界
1. **平台与构建范围**：在 Linux/WSL2 + **CUDA 13.0+** 上原生编译 15 个模型家族，面向 `sm_120a` Blackwell（主力目标）、`sm_90a` Hopper 与 `sm_89` Ada；不支持老架构显卡、CUDA 12.x 或原生 Windows 编译。
2. **桌面合成器显存占用边界**：纯显存 `1M`（`1,048,576`）需要完整的独占显存余量；若桌面合成器或后台图形进程占用 1–2+ GiB 显存，在紧凑的 32 GiB 卡上会挤占可用 KV 容量。
3. **DDR5/NVMe 冷 `park`/`thaw` 与 `~50 MB` GDN 下限**：推理内核不直读 SSD/DDR5；`<2K` 短会话应直接 `DELETE` 冷重算，`≥8K` 长会话才适合 `park`/`thaw`。
4. **加速混沌浸泡 ≠ 72 小时真实挂机**：`bench/soak_suite.py` 证明高密度 200 轮迁移与清理无泄漏，但不替代多日自然时间的真实业务稳定性检验。
5. **WSL2 虚拟化开销**：所有实测均在 WSL2 WDDM 环境下采集，原生裸金属 Linux 仍有进一步压低小图同步尾延迟的空间。

---

*完整实测数据、部署命令与开源溯源见 [`README.zh-CN.md`](../README.zh-CN.md)（[English](../README.md)），控制面接口定义见 [`control-plane.zh-CN.md`](control-plane.zh-CN.md)。*
