# Lumenfold 架构与设计哲学：把单张 RTX 5090 变成受控的弹性推理操作系统

*Language: [English](architecture.md) | **简体中文***

![Lumenfold 架构理念：把单张 5090 变成受控的弹性推理操作系统](assets/distributed-worker-pool.zh-CN.svg)

一台搭载 RTX 5090 32 GB、96 GB DDR5 与 4 TB NVMe 的消费级工作站，在传统本地部署方式下，大部分硬件长期处于闲置状态：要么只服务单一聊天窗口，DDR5 与 NVMe 几乎零利用；要么为了支持并发把 32 GB 显存静态切成固定槽位，一开 16 路，每路可用上下文就被硬生生截断。

**Lumenfold 从操作系统资源管理的角度重新设计单卡推理引擎**——把整台机器的显存、内存、NVMe 与 SM120 算力抽象成一个**弹性池 + 确定性控制面**，供人类运维或云端 SOTA 编排器按需调度。

---

## 一、两条铁律：弹性资源池与《苦涩的教训》

### 1. 拆东墙补西墙的弹性资源池（零静态每路上下文上限）
- 引擎**绝不**把显存静态切分给固定并发槽位。所有会话逻辑上共享同一份完整原生上下文上限（默认 `1,048,576` tokens，无需 YaRN 缩放），按 64-token 物理页从统一的 `PagedKvCache` 弹性池动态按需借用。
- 并发路数上限与总 KV 池容量之间只存在真实的物理状态预留权衡（每条并发 Lane 需预留 BF16 GDN 循环态与 DFlash 草稿缓冲）：
  - `--max-num-seqs 1`：**`1,048,576` KV tokens**（单路纯显存完整吃满 1M）；
  - `--max-num-seqs 16`：**`1,014,272` KV tokens**；
  - `--max-num-seqs 32`：**`762,368` KV tokens**。
- 当显存池需要给突然插队的重任务（例如两个 48K 源码分析）腾空间时，外部编排器可立即将闲置或低优先级的后台会话 `park` 到 DDR5 或 NVMe，或直接 `DELETE` 销毁腾出物理页。

### 2. 机制与策略严格分离（The Bitter Lesson）
Lumenfold 严格克制“在 C++ 引擎内部写智能调度/自动驱逐启发式”的诱惑：
- **引擎内部只提供确定性机制与物理真相**：
  - 实时上报精确的 `kv_capacity_tokens / kv_used_tokens / kv_free_tokens`、VRAM / DDR5 / NVMe 字节数与计数器、所有会话状态（`running | retained_vram | parked_host | parked_disk`）以及运行/排队请求队列；
  - 等待队列严格遵循 `(priority DESC, arrival_seq ASC)` 准入顺序，不做暗箱抢占；
  - 提供独立于推理并发闸门的 `/v1/control/*` 亚毫秒控制原语：在线改优先级、在线取消（返回精确 `499` / `finish_reason="cancelled"`）、显式跨层 `park`（运行中未带 `preempt:true` 严格返回 `409`）、显式 `thaw`（显存不足直接返回 `409`，绝不偷偷驱逐其他会话）与显式 `DELETE`。
- **编排策略 100% 归外部拥有**：由人类工程师或云端 SOTA 编排器结合任务语义、工具等待状态、预算和 SLA，决定谁该插队、谁该落盘、谁该直接销毁冷重算。完整接口与状态机见 [控制面 API 手册](control-plane.zh-CN.md)。

---

## 二、三级存储物理账本：什么时候该 `park`，什么时候该直接 `DELETE`

`Qwen4-35B-A3B` 是混合注意力架构（30 层 GDN 线性循环层 + 10 层带 QSA 稀疏索引的全注意力层）。理解它的物理存储结构，才能把分级缓存用对：

- **全注意力 KV 页压缩至 4-bit NVFP4**：每个 64-token 页仅占 `491,520 B`，在 SM120 FlashAttention-2 内核中通过硬件 `e2m1x2` 内联反量化直接参与计算。
- **GDN 循环状态保留 BF16（`~50 MB` 物理下限）**：线性循环状态不能像 KV 页那样任意截断或有损压缩，因此每个会话被快照到 DDR5 或 NVMe 时，都会携带一份约 **`~50 MB` 的固定 BF16 GDN 状态**（实测 `1,017` tokens 会话落盘为 **`55.5 MB`**，`8,358` tokens 为 **`102.4 MB`**）。
- **混合前缀 2-Hit 自动晋升与共享**：首次遇到某前缀仅记录 64-token 页哈希；第二次命中时在最长公共页边界自动捕获 GDN + KV 快照；第三次起配合 `meet_held` BPE 边界锚定实现零拷贝整页借用。实测 32 路并发多轮同前缀命中率 **`93.52%`**（第 2–4 轮 `95.60%`），8 个共享 4K 仓库前缀的编程 Agent 实测命中 **`99.1%`**；显存溢出到 DDR5 + NVMe 后跨轮恢复命中 **`98.07%`**（`0` 会话丢失）。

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
- 我们在 `dflash_impl.h` 的 `variant_key` 第 16 位显式编码 `has_constraints`，启动预捕获的无约束图统一以 `constraints = nullptr` 构建，仅在请求真正携带 JSON Schema / Grammar 约束时切换至约束分支。
- 这项改造让单路全负载每轮直接省下 `0.8–1.3 ms`，并释放了并发图执行瓶颈，使 `struct` 负载在 `C=4 / 8 / 16 / 32` 下稳态重叠解码推升至 **`2,919.7 / 5,325.7 / 6,351.7 / 8,962.5 tok/s`**（端到端 **`2,896.9 / 5,256.3 / 6,018.7 / 8,335.6 tok/s`**）。

### 2. SM120 Small-T 算子融合（`hc-fused` + `tma_w4a16 SmallT` + 稠密 `W4FP4`）
- **队列式 `w8_hc_fused_kernel<T>`（严格限定 `T ∈ [2..8]`）**：融合 Hyper-Connection 侧分支搬运与投影，在投机验证的小批量窗口（`T=2..8`）每轮节省 `0.23–0.54 ms`；同时刻意将 `T=1` 保留在更轻量的独立核上，避免拖累无投机纯解码（实测 `raw-k0` 在 `DENSE_W4=1` 下稳定 **`313.1–316.7 tok/s`**，`DENSE_W4=0` 基线为 **`266.7 tok/s`**）。
- **`tma_w4a16` Small-T MoE 内核**：引入 `TT=4` 微瓦片、3 级 `Down` 流水线与单波 64-thread 归约融合，在保证与标准参考实现完全数值一致的前提下压降小批量专家路由延迟。
- **默认启用主干稠密层 W4FP4（`LUMENFOLD_QWEN4_DENSE_W4=1`）**：将 32 GB 显存带宽消耗压至物理下限。

### 3. `SoloDraftPolicy` 动态验证窗 + 第 35 层早提交 + SM120 PDL
- **`SoloDraftPolicy`（`T ∈ [2..8]`）**：单路推理不再用固定大草稿步长空转，而是根据最近接受率动态收窄或放大验证窗口，同时在连续全接收时自动锁死零同步融合 Graph：
  - 散文 `prose`：**`402.0 tok/s`**（`2.07 tok/rnd`，`5.1 ms`）；
  - 多轮对话 `conv`：**`464.4 tok/s`**（`2.65 tok/rnd`，`5.5 ms`，热机单轮可达 `476–543 tok/s`）；
  - 结构化/代码 `struct`：**`1,002.3 tok/s`**（`7.23 tok/rnd`，`7.2 ms`）。
- **Layer-35 早提交 + SM120 PDL**：主干第 35 层完成即通过侧流提前准备 DFlash2 隐状态与草稿输入，并在 `dflash2` 核链中接入 SM120 Programmatic Dependent Launch（`pdl::wait_for_dependencies()` / `trigger_secondary_kernel()`），隐藏核间发射气泡。

### 4. 原生纯显存 1M 长上下文通路（零 YaRN、零 CPU 卸载）
- **SM120 `W4Fp4` 预填充 + `nvfp4_compact_prefill_warp`（`GPack=8` 紧过滤稀疏 Gather）** + **FP8 E4M3FN 原生 QSA 索引器 + 8-CTA 簇 DSMEM Top-K**：
  - `16K` 冷预填充 **`30,879 tok/s`**（深上下文解码 `412.5 tok/s`）；
  - `131K` 冷预填充 **`29,453 tok/s`**（深解码 `369.5 tok/s`）；
  - `500K` 冷预填充 **`23,755 tok/s`**（深解码 `248.5 tok/s`）；
  - `1,048,576 (1M)` 冷预填充 **`17,144 tok/s`**（深解码 `270.9 tok/s`，满载峰值 74.5 °C，零降频）。

---

## 四、真实生产多租户架构验证与已知边界

![真实生产压测实录：24 租户混跑 + 显式控制面全周期](assets/multi-tenant-dogfood.zh-CN.svg)

除了合成微基准，我们通过 [`bench/dogfood_suite.py`](../bench/dogfood_suite.py) 对整套架构进行了端到端实战自测（36.1 秒全链路完成，17/17 控制面断言通过，峰值温度 `45.8 °C`）：
- **真实产出质量**：`7.20 s`（`687.14 tok/s`）一次性生成的 **543 行 Python LSM-Tree 存储引擎**经本地 `python3` 直接运行，WAL 崩溃恢复与 500 轮差分模糊测试在 `0.73 s` 内全过；整包喂入 Lumenfold 自己 **218 个 C++ 源码文件（`105,001` tokens）**，冷预填充 `3.689 s`（`28,460 tok/s`），第 2/3 轮热复用 TTFT 降至 **`72.6 ms / 47.9 ms`**，跨文件代码溯源 `3/3` 全中；5 组带结构上限的业务 JSON Schema **`5/5` 通过（`598.6–712.2 tok/s`）**。
- **24 租户混跑与控制面闭环**：4 VIP + 8 共享前缀编程 Agent + 10 后台批处理 + 2 路 48K 重分析同台竞争，完整验证了满载优先级隔离、亚毫秒提权（`0.37 ms`）、精确取消（`499`）、冲突拒绝（`409`）、DDR5/NVMe 显式迁移、96,384 KV tokens 瞬时回收以及 NVMe 校验唤醒。

### 坦诚列明的架构边界
1. **硬件与模型专精**：专为 `RTX 5090 (sm_120a) + CUDA 13.0+ + Linux/WSL2 + Qwen4 (qwen4exp)` 打造，不支持老显卡、CUDA 12.x 或原生 Windows 编译。
2. **结构化无界数组在严格 `T=0.0` 贪心下的复读边界**：有界 Schema（`1C` `5/5`）与 `T=0.6` 采样下表现稳定；但在 `T=0.0` 贪心且数组未设 `maxItems` 时，模型可能陷入合法 JSON 行重复生成直至触达 `max_tokens` 截断。建议业务 Schema 显式设置 `maxItems` 或使用 `T > 0`。
3. **WSL2 虚拟化开销**：所有实测均在 WSL2 WDDM 环境下采集，原生裸金属 Linux 下单路小图同步延迟仍有进一步下降空间。

---

*完整实测数据、部署命令与开源溯源见 [`README.zh-CN.md`](../README.zh-CN.md)（[English](../README.md)），控制面接口定义见 [`control-plane.zh-CN.md`](control-plane.zh-CN.md)。*
