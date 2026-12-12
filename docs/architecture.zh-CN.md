# Lumenfold 架构与设计哲学：把单张 RTX 5090 变成受控的弹性推理操作系统

*Language: [English](architecture.md) | **简体中文***

![Lumenfold 架构理念：把单张 5090 变成受控的弹性推理操作系统](assets/distributed-worker-pool.zh-CN.svg)

一台搭载 RTX 5090 32 GB、96 GB DDR5 与 4 TB NVMe 的消费级工作站，在传统本地部署方式下，大部分硬件长期处于闲置状态：要么只服务单一聊天窗口，DDR5 与 NVMe 几乎零利用；要么为了支持并发把 32 GB 显存静态切成固定槽位，一开多路并发，每路可用上下文就被硬生生截断。

**Lumenfold 从操作系统资源管理的角度重新设计单卡推理引擎**——把整台机器的显存、内存、NVMe 与 SM120 算力抽象成一个**单一弹性池 + 确定性控制面**，供人类运维或云端 SOTA 编排器按需调度。

---

## 一、两条铁律：单一弹性资源池与《苦涩的教训》

### 1. 拆东墙补西墙的单一弹性池（32 路 + 视觉常开 + 真 1M 纯显存，零静态切分）
- 引擎**绝不**把显存静态切分给固定并发槽位，也**不需要**把服务硬拆成“单路长文模式”和“多路短文模式”。
- 通过 **VMM 槽位级按需映射（`ElasticSlotPool`，`floor=2`）** 托管 `LinearAttentionStatePool`（BF16 GDN 循环态）、`gdn_replay` 缓冲与 `{token_counts, logit_bias}`，配合超额按需分配的 `DecoderCheckpointStore`（`floor=1`）、分块投机排序（`kSpeculativeSortWindowRows=8`，`dflash_round` 工作区从 `1,032 MiB` 压至 `356.9 MiB`）、NVFP4 预填充切片（`kSparseMoeTrtllmPrefillSliceMax=1024`，`text_prefill` 从 `704.7 MiB` 压至 `401.7 MiB`）与 `FP8 E4M3FN` 草稿 KV 缓存，空闲并发槽位**零物理显存占位**，在 `seqs=32` 下共净收回 **`+1,543 MiB`** 显存（启动后空闲显存由 `5,558 MiB` 提升至 **`7,101 MiB`**）。
- 最终在**唯一统一配置**（`--vision --offload-vision --max-num-seqs 32 --kv-cache-dtype nvfp4 --elastic-kv --kv-admission ondemand`）下：
  - 逻辑与物理上下文均直达原生 **`1,048,576`（1M，零 YaRN）**，32 路弹性 KV 池总容量达 **`1,196,032` tokens**（`seqs=1` 为 `1,048,576`，`seqs=16` 为 `1,245,184`）；
  - 在该 32 路 + 视觉常开进程上实跑真实 **`1,048,064`-token 纯显存请求**：`cuda_graph=True`、零溢出、`15,250 tok/s` 冷预填充、`219.0 tok/s` 解码，跑完仍剩余 **`910 MiB` 物理显存**。
- 当显存池需要给突然插队的重任务（例如两个 48K 源码分析）腾空间时，外部编排器可立即将闲置或低优先级会话 `park` 到 DDR5 或 NVMe，或直接 `DELETE` 销毁归还 64-token 物理页。

### 2. 机制与策略严格分离（The Bitter Lesson）
Lumenfold 严格克制“在 C++ 引擎内部写智能调度/自动驱逐启发式”的诱惑：
- **引擎内部只提供确定性机制与物理真相**：
  - 实时上报精确的 `kv_capacity_tokens / kv_used_tokens / kv_free_tokens`、VRAM / DDR5 / NVMe 字节数与计数器、所有会话状态（`running | retained_vram | parked_host | parked_disk`）以及运行/排队请求队列；
  - 等待队列严格遵循 `(priority DESC, arrival_seq ASC)` 准入顺序，不做暗箱抢占；
  - 提供独立于推理并发闸门的 `/v1/control/*` 亚毫秒控制原语：在线改优先级、在线取消（返回精确 `499` / `finish_reason="cancelled"`）、显式跨层 `park`（运行中未带 `preempt:true` 严格返回 `409`）、显式 `thaw`（显存不足直接返回 `409`，绝不偷偷驱逐其他会话）、显式 `DELETE`；
  - **确定性批内 VIP QoS 隔离（`GET/POST /v1/control/qos`）**：默认完全关闭（`vip_priority_threshold: null`，零开销）。当外部编排器按需下发阈值（`vip_priority_threshold`）、后台解码步幅（`background_decode_stride`）、后台预填充块上限（`background_prefill_chunk_cap`）或延迟后台预填充开关（`defer_background_prefill`）时，引擎在连续批处理内部确定性地将高优交互流与满载后台批任务隔离，同时保底推进低优请求、永不饿死。
- **编排策略 100% 归外部拥有**：由人类工程师或云端 SOTA 编排器结合任务语义、工具等待状态、预算和 SLA，决定谁该插队、何时开启 QoS 保护、谁该落盘、谁该直接销毁冷重算。完整接口与状态机见 [控制面 API 手册](control-plane.zh-CN.md)。

---

## 二、三级存储物理账本：什么时候该 `park`，什么时候该直接 `DELETE`

`Qwen4-35B-A3B` 是混合注意力架构（30 层 GDN 线性循环层 + 10 层带 QSA 稀疏索引的全注意力层）。理解它的物理存储结构，才能把分级缓存用对：

- **全注意力 KV 页压缩至 4-bit NVFP4**：每个 64-token 页仅占 `491,520 B`，在 SM120 FlashAttention-2 内核中通过硬件 `e2m1x2` 内联反量化直接参与计算。
- **GDN 循环状态保留 BF16（`~50 MB` 物理下限）**：线性循环状态不能像 KV 页那样任意截断或有损压缩，因此每个会话被快照到 DDR5 或 NVMe 时，都会携带一份约 **`~50 MB` 的固定 BF16 GDN 状态**（实测 `1,017` tokens 会话落盘为 **`55.5 MB`**，`8,358` tokens 为 **`102.4 MB`**）。
- **混合前缀 2-Hit 自动晋升与共享**：首次遇到某前缀仅记录 64-token 页哈希；第二次命中时在最长公共页边界自动捕获 GDN + KV 快照；第三次起配合 `meet_held` BPE 边界锚定实现零拷贝整页借用。实测 32 路并发多轮同前缀命中率 **`93.52%`**（第 2–4 轮 `95.60%`），8 个共享 4K 仓库前缀的编程 Agent 实测命中 **`99.1%`**；显存溢出到 DDR5 + NVMe 后跨轮恢复命中 **`98.07%`**（`0` 会话丢失）。
- **并发与持久化加固**：彻底修复了 `file_store.cpp` 的 4 处并发删读/孤儿 `.tmp`/容量记账漂移竞态、`host_pool.{h,cpp}` 的 `next_ticket_` 原子竞态以及 `host_tier_impl.h` 的多保留槽清理与状态泄漏问题；所有 NVMe 块落盘采用原子重命名 + `xxHash64` 校验。

结合 RTX 5090 **`~30K tok/s`** 的冷预填充算力，外部编排器有一条非常清晰的物理决策边界：

| 会话长度 / 状态 | 推荐控制面操作 | 物理耗时实测依据 |
|---|---|---|
| **短会话闲置（`< 2K` tokens）** | **`DELETE` 直接销毁 + 需要时冷重算** | 冷预填充 `2K` 仅约 `~65 ms`，比序列化/反序列化 `~55 MB` GDN 状态更快且零磁盘磨损 |
| **中等会话等工具回调（`2K–8K`）** | **`POST /park` (`target="host"`)** | 驻留锁页 DDR5，`DDR5 → VRAM` 恢复仅 **`~5.5 ms`** |
| **长会话暂停（`8K–100K+`）** | **`POST /park` (`target="disk"`)** | 实测 `8,358` tokens（`102.4 MB`）从 NVMe 唤醒：`57.25 ms`（含 xxHash64 校验）+ `5.54 ms`（RAM→VRAM）+ `22.09 ms` TTFT = **`84.88 ms`**，对比冷预填充 `280.33 ms`（**TTFT 快 `12.69×`，净耗时快 `3.3×`**）；上下文越长收益越高 |
| **正在运行且急需腾槽位** | **`POST /park` (`preempt=true`)** | 实测对运行中的 `batch-9` 停流并落盘 NVMe（`55.5 MB`）耗时 **`141.2 ms`**，客户端平滑收到 `finish_reason="cancelled"` |

---

## 三、SM120（RTX 5090）核心内核与执行栈

![Lumenfold RTX 5090 单卡实测性能全景](assets/concurrency-scaling.zh-CN.svg)

Lumenfold 围绕 Blackwell（`sm_120a`）+ CUDA 13.0 工具链对单路解码、高并发扩展与原生 1M 长上下文四条热点链路做了系统级重写：

### 1. 纯 GPU 无约束 DFlash2 CUDA Graph（彻底剥离 `cudaLaunchHostFunc`）
此前在默认无语法约束路径中，DFlash2 CUDA Graph 仍无条件绑定了约束校验回调，导致每轮验证图中间都被迫穿插一次 `D2H + cudaLaunchHostFunc(&fill) + 248KB×B H2D` 宿主机往返。
- 我们在 `dflash_impl.h` 的 `variant_key` 第 16 位显式编码 `has_constraints`，启动预捕获的无约束图统一以 `constraints = nullptr` 构建，仅在请求真正携带 JSON Schema / Grammar 约束时切换至约束分支；同时按原始剩余显存做懒捕获/LRU 图预算管理，避免弹性池未映射配额误杀小批量 CUDA Graph。
- 这项改造让单路每轮直接省下 `0.8–1.3 ms`，并释放了并发图执行瓶颈：在**统一 32 路 + 视觉常开**配置下，`struct` 负载稳态重叠解码达 **`C=4: 2,713.8` / `C=8: 4,900.8` / `C=16: 6,761.6` / `C=32: 9,728.0 tok/s`（3 轮峰值 `10,059.7 tok/s`，端到端 `9,466.9 tok/s`）**。

### 2. SM120 Small-T 精确算子融合（`hc-fused` + `tma_w4a16 SmallT` + 稠密 `W4FP4`）
- **数值精确的 `w8_hc_fused_kernel<T>`（`T ∈ [2..8]`）**：融合 Hyper-Connection 侧分支搬运与投影；修复了早先先将 `x * gamma` 量化至 BF16 再乘 RMS 逆方差导致的 40 层误差累积（`1.20` RMSE / `17.3` max diff）及 `hc_cta_signal_u32` 缺少 `__threadfence()` 的缺陷，改用 Phase-0 `hc_run_norm_item` 先做高精度归一化再量化。这既根治了严格 `T=0.0` 贪心无界 JSON 数组的重复循环（`conv.ids` 从 `0/3` 升至 **`3/3` 全过、`rep=0.000`**，且 shortlist 与 full-head 逐 token 一致），还让每轮验证更快 `0.43–1.83 ms`。`T=1` 保留更轻量的独立核，`raw-k0` 达 **`325.8 tok/s`（`3.07 ms/tok`，`DENSE_W4=1`）**，全 W8 基线为 `266.7 tok/s`。
- **`tma_w4a16` Small-T MoE 内核**：引入 `TT=4` 微瓦片、3 级 `Down` 流水线与单波 64-thread 归约融合，并修正了 `trtllm_moe.cu` 中反转的 `fused_finalize()` 默认开关（`sinfer_host_kv_tier_test` 在零环境变量下恢复 `48/48` bit-identical 全过）。
- **默认启用主干稠密层 W4FP4（`LUMENFOLD_QWEN4_DENSE_W4=1`）**：将 32 GB 显存带宽消耗压至物理下限。

### 3. `SoloDraftPolicy` 动态验证窗 + 第 35 层早提交 + SM120 PDL
- **`SoloDraftPolicy`（`T ∈ [2..8]`）**：单路推理按最近接受率动态收放验证窗口，连续全接收时自动锁死零同步融合 Graph（统一 32 路 / `seqs=1` 实测）：
  - 散文 `prose`：**`356.5–412.3 tok/s`**；
  - 多轮对话 `conv`：**`451.2–464.4 tok/s`**（热机单轮可达 `543 tok/s`）；
  - 结构化/代码 `struct`：**`941.8–1,097.5 tok/s`**；
  - 严格 `T=0.0` 无界 JSON Schema `grammar`：**`281.4 tok/s`（`3/3` 全过）**。
- **Layer-35 早提交 + SM120 PDL**：主干第 35 层完成即通过侧流提前准备 DFlash2 隐状态与草稿输入，并在 `dflash2` 核链中接入 SM120 Programmatic Dependent Launch（`pdl::wait_for_dependencies()` / `trigger_secondary_kernel()`），隐藏核间发射气泡。

### 4. 原生纯显存 1M 长上下文通路（零 YaRN、零 CPU 卸载）
- **SM120 `W4Fp4` 预填充 + `nvfp4_compact_prefill_warp`（`GPack=8` 紧过滤稀疏 Gather）** + **FP8 E4M3FN 原生 QSA 索引器 + 8-CTA 簇 DSMEM Top-K**：
  - `16K` 冷预填充 **`30,879 tok/s`**（深上下文解码 `412.5 tok/s`）；
  - `131K` 冷预填充 **`29,453 tok/s`**（深解码 `369.5 tok/s`）；
  - `500K` 冷预填充 **`23,755 tok/s`**（深解码 `248.5 tok/s`）；
  - `1,048,576 (1M)` 冷预填充 **`17,144 tok/s`**（深解码 `270.9 tok/s`，`seqs=1`；统一 `seqs=32 + 视觉常开` 实测 **`15,250 tok/s` 预填充 / `219.0 tok/s` 解码，仍余 `910 MiB` 显存**）。

---

## 四、端到端验证与坦诚列明的架构边界

![真实生产压测实录：24 租户混跑 + 显式控制面全周期](assets/multi-tenant-dogfood.zh-CN.svg)

除了全套 **`16/16` CTest（零跳过，含真实 GPU/HTTP 控制面集成、`sinfer_host_kv_tier_test`、`test_hyper_connection`、`test_file_kv_store`、`test_host_kv_pool`、`test_elastic_kv_region`）**，我们提供两套可直接复现的实机验证套件：
1. **生产混跑自测 [`bench/dogfood_suite.py`](../bench/dogfood_suite.py)**（`36.1 s`，17/17 断言全过，峰值 `45.8 °C`）：
   - **真实产出质量**：`7.20 s`（`687.14 tok/s`）一次性生成 **543 行 Python LSM-Tree 存储引擎**（WAL 崩溃恢复 + 500 轮差分模糊测试经本地 `python3` 在 `0.73 s` 内全过）；整包喂入 Lumenfold 自己 **218 个 C++ 源码文件（`105,001` tokens）**，冷预填充 `3.689 s`（`28,460 tok/s`），第 2/3 轮热复用 TTFT 降至 **`72.6 ms / 47.9 ms`**，跨文件代码溯源 `3/3` 全中；5 组业务 JSON Schema **`5/5` 通过（`598.6–712.2 tok/s`）**。
   - **24 租户混跑与控制面闭环**：4 VIP + 8 共享前缀编程 Agent + 10 后台批处理 + 2 路 48K 重分析同台竞争，验证满载优先级队列、亚毫秒提权（`0.37 ms`）、精确取消（`499`）、冲突拒绝（`409`）、DDR5/NVMe 显式迁移、96,384 KV tokens 瞬时回收与 NVMe 校验唤醒。
2. **批内 QoS 隔离 + 200 轮加速混沌浸泡 [`bench/soak_suite.py`](../bench/soak_suite.py)**：
   - **批内 VIP QoS 实测**：在统一 32 路+视觉+1M 服务低优批任务并发压满时，未开 QoS 时 VIP 解码被拉低至 **`69.5 tok/s`**（高压区间 `42–70`）；开启 `stride+cap` 后恢复至 **`200.9 tok/s`**（`2.89×`），开启 `defer_background_prefill` 后拉回 **`321.0 tok/s`（`4.62×`）**，同时低优任务保持推进（`zero_starvation=True`）。
   - **200 轮加速混沌浸泡（`10.67 s`）**：高频交替混合 `park(host/disk)`、`preempt=true`、`thaw`、`DELETE` 与并发请求，全程验证显存/DDR5/NVMe 记账零漂移，结束后无残留会话、NVMe 目录孤儿文件与 `.tmp` 半成品文件均为 **`0`**。

### 坦诚列明的架构边界
1. **硬件与模型专精**：专为 `RTX 5090 (sm_120a) + CUDA 13.0+ + Linux/WSL2 + Qwen4 (qwen4exp)` 打造，不支持老显卡、CUDA 12.x 或原生 Windows 编译。
2. **加速混沌浸泡 ≠ 72 小时真实挂机**：`bench/soak_suite.py` 在高密度下证明了 200 轮并发迁移的状态机与磁盘零泄漏，但依然不等同于连续多日、真实不规律业务流量下的 72 小时挂机验证——多日真实浸泡仍需按实际自然时间积累。
3. **短对话 `~50 MB` GDN 状态物理下限**：`< 2K` 闲置会话请直接 `DELETE` 冷重算，`≥ 8K` 以上长会话使用 `park`/`thaw` 才有明显净收益。
4. **WSL2 虚拟化开销**：所有实测均在 WSL2 WDDM 环境下采集，原生裸金属 Linux 下单路小图同步延迟仍有进一步下降空间。

---

*完整实测数据、部署命令与开源溯源见 [`README.zh-CN.md`](../README.zh-CN.md)（[English](../README.md)），控制面接口定义见 [`control-plane.zh-CN.md`](control-plane.zh-CN.md)。*
