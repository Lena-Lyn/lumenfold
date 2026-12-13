# Lumenfold

*把一台消费级 RTX 5090 PC 变成受控的弹性推理操作系统：零保底 CUDA VMM 无上限并发（`--max-num-seqs auto`）+ 视觉常开 + 原生 1M 纯显存池（`YaRN=OFF`）、单路极速、高并发高扩展，显存/内存/NVMe 与批内 QoS 全部听命于外部编排器。*

[English](README.md) | 简体中文

---

## 为什么做 Lumenfold？

本地跑大模型最常见的浪费，不是卡不够强，而是**资源根本没用起来**：

- 很多本地推理用法要么把 32 GB 显存静态切成固定并发槽位（开多路并发，每路上下文就被拦腰斩断），要么为并发槽位提前锁死几百 MiB 到数 GiB 的空闲显存，或者被迫在“单路长文模式”和“多路短文模式”之间反复重启切换，96 GB DDR5 内存和 4 TB NVMe 全年吃灰。
- 实际干活（尤其是多 Agent 后台协作或团队共享一台本地工作站）时，负载从来不是均匀的：人类突然发来一条紧急问答且绝不能被后台大 Batch 拖成龟速、8 个写代码的 Agent 共享同一份代码库前缀、10 个后台批处理任务慢慢跑、偶尔插进来两个要读 50K–100K 源码甚至 1M 上下文的重型分析任务——有的任务在等工具回调，有的干完就该立刻销毁腾显存，有的长对话该先压到内存或 NVMe 等会儿再唤醒。

**Lumenfold 的核心理念只有两条：**

1. **单一零保底弹性资源池（不写死并发、不切模式、闲置不锁显存）**：绝不静态切分每路上下文，也无需在“单路 1M”和“多路并发”之间重启切换。借助 `floor_slots = 0` 的槽位级与行级 CUDA VMM（覆盖 `LinearAttentionStatePool` 线性循环/卷积态与同槽打包的 `NgramPleStatePool`、`qsa_tail_pool_`、`gdn_replay_pool_`、`round_prefix_pool_`、`workspace_prefix_pool_`、草稿提交缓冲池及检查点存储）配合 `batch >= 2` 懒加载运行时 CUDA Graph，**唯一统一配置 `--vision --offload-vision --max-num-seqs auto` 即可同时保留原生 `1,048,576`（1M）纯显存 NVFP4 KV 上限（总池 `1,368,064` tokens，`YaRN=OFF`）**，免重启从 1 路 1M 平滑伸缩至 `64+` 路并发（`C=32` 达到总吞吐峰值 **`9,272.6 tok/s`**）；`--max-num-seqs 1`、`32` 与 `auto`（`128` 虚槽）之间空闲剩余显存差值仅 **`8.0 MiB`**，空闲时 `mapped_slot_vram_bytes = 0.0 MiB`。
2. **严格遵守《苦涩的教训》——引擎只做物理机制，不做自以为是的黑盒编排**：Lumenfold **不在内部写任何自作聪明的“自动调度/隐式驱逐启发式”**。带 `session_id` 的具名会话驻留 VRAM 后，引擎**绝不暗中驱逐**；显存或槽位紧张时严格按 `(priority DESC, arrival_seq ASC)` 排队、`thaw` 直接返回 `409 Conflict`。所有控制面原语（`park`/`thaw`/`DELETE`、`POST /v1/control/prefix-cache/clear`、确定性批内 VIP QoS 隔离 `/v1/control/qos`）均通过独立物理隔离端口（`--control-port 5095`）暴露，**策略权 100% 交给人类运维或云端 SOTA 编排器**。

![Lumenfold 架构理念：把单张 5090 变成受控的弹性推理操作系统](docs/assets/distributed-worker-pool.zh-CN.svg)

- **深入阅读：** [架构与设计哲学（中文）](docs/architecture.zh-CN.md) · [Architecture & Design Philosophy (EN)](docs/architecture.md) · [控制面 API 完整手册（中文）](docs/control-plane.zh-CN.md) · [Control Plane API Reference (EN)](docs/control-plane.md)

---

## 它到底有多快？RTX 5090 单卡实测全景（Commit `f2ef0c1`）

以下全部为同一提交（`f2ef0c1`）下**唯一统一进程（`--max-num-seqs auto --vision --offload-vision`）**在**单张 NVIDIA GeForce RTX 5090**（WSL2 Ubuntu 24.04，CUDA `13.0+`，Ryzen 9 9950X，96 GB DDR5，Samsung 9100 PRO 4 TB NVMe）上运行 **`RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`** 的实机原始数据（每项均为 3 轮独立运行中位数，默认开启 `LUMENFOLD_QWEN4_DENSE_W4=1`，无缓存项均注入唯一 nonce 确保 `cached_tokens = 0`）：

![Lumenfold RTX 5090 单卡实测性能全景](docs/assets/concurrency-scaling.zh-CN.svg)

### 1. 单路解码与视觉端到端验证（统一 `--max-num-seqs auto + 视觉常开`，`YaRN=OFF`）

| 测试场景 | 实测速度 | 关键指标 | 说明 |
|---|---:|---:|---|
| **纯无投机基线 `raw-k0`（默认 `DENSE_W4=1`）** | **`317.8 tok/s`** | `3.15 ms/tok` | 默认配置，仅主干稠密层 W4FP4 |
| **散文生成 `prose`（DFlash2 动态窗口）** | **`397.0 tok/s`** | `TTFT 128.2 ms`（`rep=0.001`） | `SoloDraftPolicy` 自动收窄验证窗 |
| **多轮对话 `conv`（DFlash2 动态窗口）** | **`482.4 tok/s`** | `TTFT 121.6 ms`（`rep=0.000`） | 多轮对话动态投机验证 |
| **代码与结构化 `struct`（DFlash2）** | **`963.6 tok/s`** | `TTFT 1121.3 ms`（`rep=0.000`） | 连续全接收自动锁死零同步融合 Graph |
| **严格 `T=0.0` 无界 JSON Schema `grammar`** | **`311.0 tok/s`** | **`schema=3/3`（`rep=0.000`）** | 精确 `hc-fused` 归一化，shortlist 与 full-head 逐 token 一致 |
| **多模态视觉端到端 `vision`** | **实测 `PASS`（`3/3`）** | **`TTFT 1474.0 ms`**，图像描述 `381.9 tok/s` | 视觉塔常开（`--vision --offload-vision`）真实端到端推理通过 |

### 2. 免重启弹性高并发扩展（同一 `--max-num-seqs auto` 进程，`struct` 负载，`cache=0`）

空闲剩余显存实测对比（free VRAM）：`--max-num-seqs 1`（剩余 `8,489 MiB`）vs `32`（剩余 `8,487 MiB`）vs `auto`（剩余 `8,481 MiB`），最大差值仅 **`8.0 MiB`**（空闲时槽位物理显存映射 `mapped_slot_vram_bytes = 0.0 MiB`）。

| 并发路数 | 稳态重叠解码（Steady） | 端到端输出（E2E，含预填充） | 实测特点 |
|---|---:|---:|---|
| **`C = 1`** | **`1,003.6 tok/s`** | **`789.8 tok/s`** | 纯 GPU 无约束 DFlash2 CUDA Graph + 弹性 VMM（仍余 `8,437 MiB` 显存，单路 `1003.5 tok/s`） |
| **`C = 4`** | **`2,322.7 tok/s`** | **`1,987.6 tok/s`** | 纯 GPU 无约束 DFlash2 CUDA Graph + 弹性 VMM（仍余 `8,061 MiB` 显存，单路 `576.1 tok/s`） |
| **`C = 8`** | **`4,245.9 tok/s`** | **`3,626.1 tok/s`** | 纯 GPU 无约束 DFlash2 CUDA Graph + 弹性 VMM（仍余 `7,735 MiB` 显存，单路 `525.0 tok/s`） |
| **`C = 16`** | **`6,709.7 tok/s`** | **`5,866.7 tok/s`** | 纯 GPU 无约束 DFlash2 CUDA Graph + 弹性 VMM（仍余 `7,055 MiB` 显存，单路 `415.5 tok/s`） |
| **`C = 32`** | **`9,272.6 tok/s`** | **`8,191.1 tok/s`** | 同一进程实测总吞吐峰值（仍余 `5,621 MiB` 显存，单路 `286.9 tok/s`） |
| **`C = 64`** | **`3,296.1 tok/s`** | **`3,196.7 tok/s`** | 同一进程免重启平滑扩批（仍余 `3,293 MiB` 显存，单路 `51.4 tok/s`） |

### 3. 原生纯显存长上下文（同一统一进程，`cache=0`，`YaRN=OFF`，零 CPU 卸载）

| 上下文深度 | 冷预填充速度 | 深上下文解码（DeepTG） | 实测说明与剩余显存 |
|---|---:|---:|---|
| **`16K`** | **`9,754 tok/s`** | **`362.4 tok/s`** | `YaRN=OFF`，纯显存驻留（余 `7,000 MiB`） |
| **`131K`** | **`20,020 tok/s`** | **`322.5 tok/s`** | `YaRN=OFF`，纯显存驻留（余 `6,434 MiB`） |
| **`500K`** | **`19,118 tok/s`** | **`291.2 tok/s`** | `YaRN=OFF`，纯显存驻留（余 `4,424 MiB`） |
| **`1M (1,048,576)`** | **`14,858 tok/s`** | **`262.4 tok/s`** | 同一 `--max-num-seqs auto + 视觉常开` 进程（`YaRN=OFF`），跑完余 **`1,194 MiB`**（高于 `512 MiB` 保护阈值） |

### 4. 共享前缀缓存与跨层恢复（`host=16 GiB, disk=16 GiB`）
- **2-Hit 热前缀复用（`bench/benchmark.py --suite prefix`）**：冷 TTFT **`745.8 ms`** → 热复用 TTFT **`108.1 ms`**（**`6.91×` TTFT 加速**）。
- **生产压测共享前缀实况（`bench/dogfood_suite.py`）**：8 路编码 Agent 共享 4K 代码库前缀平均 **`86.6%` 命中**（第 1–7 路直接复用 `4,096 / 4,137` tokens）；107K C++ 精读第 2/3 轮直接复用 **`106,989` / `107,569` tokens**（TTFT 降至 `137.2 / 145.6 ms`）。

---

## 别只看跑分：真实生产自用 + 全链路 VIP QoS 隔离 + 200 轮混沌浸泡

在同一提交（`f2ef0c1`）与同一台 5090 进程上，两套开源压测套件完整验证了高并发多租户生产行为：

![真实生产压测实录：24 租户混跑 + 显式控制面全周期](docs/assets/multi-tenant-dogfood.zh-CN.svg)

### 实战 A：单用户真实干活 + 24 租户混跑（[`bench/dogfood_suite.py`](bench/dogfood_suite.py)，114.7 秒，5/5 场景通过，24 租户全 17/17 项检查全过，峰值 75.4°C）
1. **11.46 秒生成 LSM-Tree 存储引擎产物（1A）**：让本地 `Qwen4-35B-A3B-NVFP4` 一次性写出完整的 Python LSM-Tree 存储引擎（含 MemTable、WAL 崩溃恢复、SSTable 合并压缩、范围查询和 500+ 轮差分模糊测试）。实测 **TTFT `1276.7 ms`**，解码 **`694.09 tok/s`**，产出 **664 行（22.7 KB / 6,021 tokens）** 代码；本地 `python3` 直接真机执行通过（**`exit=0`，`syntax_ok=True`，耗时 `1.45 秒`**）。
2. **生吞 107K 真实 C++ 代码库做精准问答（1B）**：把 Lumenfold 自己真实的 **5 个核心 C++ 源码文件（`106,829` tokens）** 整包塞进单个会话提问：
   - 第 1 轮冷读 107K 源码：**TTFT `5.715 秒`（`18,694 tok/s`）**，解码 **`604.9 tok/s`**；
   - 第 2 轮（复用 `106,989` cached tokens）：**TTFT 降至 `137.2 ms`**，解码 **`486.8 tok/s`**；第 3 轮（复用 `107,569` tokens）**TTFT `145.6 ms`**，**3/3 跨文件技术问答全部精确命中**。
3. **5 组真实业务 JSON Schema 结构化抽取（1C）**：事故复盘报告、SQL 查询 AST、GPU 压测矩阵、发票台账核算与 K8s 灰度发布计划，**`7.51 秒` 全部跑完，`5/5` 通过（`489.0–623.9 tok/s`）**，账目算术零误差。
4. **24 个异构租户同台竞争 + 显式控制面闭环**：4 VIP 人类工程师（`priority=100`）+ 8 共享 4K 前缀编程 Agent（`priority=10`，**`86.6%` 缓存命中**）+ 10 后台批处理（`priority=-10`）+ 2 路 48K 重分析（`priority=50`）：
   - 在线 `POST /priority` 改优仅 **`4.71 ms`**；在线取消精确返回 **`499`**；运行中无 `preempt:true` 严格拒绝返回 **`409`**；`16/16` 路 `park→DDR5` 全 200，`preempt:true` 停流落盘 NVMe（`90.5 MiB`）耗时 **`167.8 ms`**；2 路 48K 重分析借池合并预填充 **`15.3K tok/s`**，跑完 `DELETE` 瞬时归还 **`96,384` KV tokens**；`8,352`-token 会话（`133.1 MiB`）从 NVMe 唤醒全链路 **`138.26 ms`**（`NVMe→DDR5 57.64 ms` + `DDR5→VRAM 14.71 ms` + `TTFT 65.91 ms`），对比冷重算 `424.37 ms`（**TTFT 快 `6.44×`，从 NVMe 净快 `3.07×`，从 DDR5 净快 `5.26×`**）（独立 3 轮 `park_thaw` 清缓存中位数，8,420 tokens：NVMe→VRAM 热 TTFT `70.5 ms` vs 冷重算 `1412.3 ms` = **`20.03×` TTFT**，计入冷搬运 `1159.9 ms` = **`1.22×` 全链路**；DDR5 层 **`19.38×` TTFT / `1.30×` 全链路**）。

### 实战 B：全链路批内 VIP QoS 隔离 + 200 轮严格混沌浸泡（[`bench/soak_suite.py`](bench/soak_suite.py)）
- **全生命周期批内 VIP QoS 隔离（`POST /v1/control/qos`，`isolate_vip_batch: true`）**：覆盖 **decoding、prefilling、KV 等待与排队** 全周期，自动拆分纯 VIP 轮次与纯后台轮次，强制 `>= 64` token 后台预填充切片与到达重检（配合 `defer_background_prefill` 彻底避免后台预填充拖累 VIP 步长），多 VIP 按 `(priority DESC, arrival_seq ASC)` 排序；控制面独占 `--control-port 5095`（200 并发压满推理端口下 **P99 `6.6 ms`**、`100.0%` 200 OK）。
  - 在后台满载压测下，VIP 解码从 **`57.3 tok/s`**（关闭）提升至 **`113.6 tok/s`**（单开 `isolate_vip_batch`，`1.98×`）、**`150.2 tok/s`**（`stride+cap`，`2.62×`）、**`306.4 tok/s`**（`isolate+defer+cap` 全保护，**`5.35×`**）且后台零饿死（`zero_starvation=True`）；在后台 Prefill 洪流中 VIP Prefill TTFT 从 **`105.0 ms`** 受保护降至 **`82.3 ms`**。
- **200 轮零放水混沌浸泡（`10.59 秒`）**：基线采样前与清理后显式调用 `POST /v1/control/prefix-cache/clear`，高频交替混跑 `park(host/disk)`、`preempt=true`、`thaw`、`DELETE`、在线取消/提权及具名会话压力测试；严格验证 **`kv_delta_tokens == 0`**（零正泄漏、零负漂移）、**`0` 次具名会话隐式驱逐**、**`0` 记账违约**、**`0` 残留会话、`0` NVMe 孤儿文件与 `0` `.tmp` 半成品文件**。
- **CTest 实测真实报告（`f2ef0c1`）**：**`223` 通过 / `36` 跳过 / `9` 失败**（总计 `268` 项；跳过原因：36 项缺少可选硬件或外部模型权重的跳过项（多卡、SM90、LoRA、Inkling/Qwen3.5/Gemma 等）；非引擎源码失败（`engine_code_failures=0`）：8 项依赖未随仓附带外部解析/前端语料夹的测试、1 项 WSL2 WDDM 下 `cudaMallocAsync` 填满 0 KiB 后无粘滞 CUDA 报错的特性差异（`sinfer_sampled_logprob_oom_test`））。 核心实测通过项含 `sinfer_file_kv_store_test`, `sinfer_host_kv_tier_test`, `sinfer_bounded_expert_cache_test`, `sinfer_gqa_attention_test`, `sinfer_sigmoid_mul_test`, `sinfer_vision_attention_test`, `sinfer_control_plane_test`。

---

## 实事求是：已知短板、物理限制与不适合的场景

我们**不夸大、不美化、不隐瞒任何边界**：

1. **硬件与模型高度绑定**：仅面向 **RTX 5090（`sm_120a`）+ CUDA 13.0+ + Linux / WSL2 + Qwen4（`qwen4exp`）**。老架构 GPU（`sm_80`/`sm_89`）、CUDA 12.x（`ptxas` 12.8 在 `sm_120a` 上静态共享内存上限为 48 KB）和原生 Windows 构建均不支持。
2. **Windows `gaming` 模式占用桌面显存会导致无法跑满纯显存 1M**：在 Windows 11 + WSL2 共用工作站上，专用 `ai` 模式下跑完原生 1M 纯显存也仅余 `1,194 MiB` 显存余量；若将 GPU 切回 Windows `gaming` 模式，桌面与 DWM 会吃掉 1–2+ GiB 显存，**可用 KV 上限随剩余显存等比例下降，无法跑满纯显存 1M（需要纯显存 1M 必须处于 `ai` 模式）**。
3. **SSD / DDR5 是会话级冷 `park`/`thaw`，且带有 `~50 MB`+ GDN 状态物理下限（非推理内核直读 SSD）**：计算内核只能直接读取 GPU 显存中的 KV 与状态；DDR5 与 NVMe 用于暂停会话的冷迁移（`park`）与预热回填（`thaw`）。Qwen4-35B-A3B 含 30 层 GDN 线性循环层，每个会话无论长短都带有一份 **`~50 MB` BF16 GDN 状态 + 序列化对齐与块打包固定体积下限**（NVMe 实测：`1,191` tokens 占 **`90.5 MiB`**，`8,352` tokens 占 **`133.1 MiB`**）。由于 5090 冷预填充峰值达 **`~20.0K tok/s`**（`2K` 纯计算约 `~102 ms`），**`<2K` 短会话请直接 `DELETE` 冷重算，`≥8K–100K+` 长会话做 `park`/`thaw` 才有明显净收益**。
4. **加速混沌浸泡 ≠ 72 小时真实挂机**：`bench/soak_suite.py` 在高密度 200 轮压测下证明了状态机、VMM 弹性池与 NVMe 目录零泄漏、零孤儿文件，但它仍不能替代连续多日（如 72 小时）不规律多 Agent 混跑的自然时间稳定性检验。
5. **WSL2 延迟税与宿主机内存规划**：当前全部数据均测自 WSL2（WDDM 虚拟化给同步与小图提交带来少量额外开销）。96 GB 内存的共享桌面 PC 建议将 `--prefix-cache-host-gb` 设为 **`8–16 GB`**，为 Windows 宿主机留足余量。

---

## 控制面 API 速览

所有 `/v1/control/*` 接口**绕过生成并发闸门**，并支持通过 `--control-port 5095`（`127.0.0.1:5095` 独立 16 线程池）与推理端口物理隔离；在 Station 代理层强制开启 **`loopbackOnly`**（局域网非本机访问 `/v1/control/*` 直接返回 `403 Forbidden`）。完整 Schema 见 [docs/control-plane.zh-CN.md](docs/control-plane.zh-CN.md)。

| 接口 | 用途 |
|---|---|
| `GET /v1/control/telemetry` | 实时物理真相：弹性 KV 总/已用/剩余 token、`kv_page_size`（`64`；每页物理字节 `page_bytes = 399360` 由主端口 `GET /kv_stats` 返回）、`yarn_enabled`、`rope_scaling_factor`、`max_num_seqs_auto`、`virtual_slot_capacity`、`mapped_slot_vram_bytes`、VRAM/DDR5/NVMe 字节与活跃/排队路数 |
| `GET /v1/control/sessions` | 列出所有会话状态（`running \| retained_vram \| parked_host \| parked_disk`）及各层精确字节占用 |
| `POST /v1/control/sessions/{id}/park` | 显式将指定会话迁移到 `host`（DDR5）或 `disk`（NVMe）；运行中未传 `"preempt": true` 返回 `409` |
| `POST /v1/control/sessions/{id}/thaw` | 显式将冷会话预热回 `host` 或 `vram`（显存/槽位不足直接返回 `409`，绝不暗中驱逐具名会话） |
| `DELETE /v1/control/sessions/{id}` | 彻底销毁会话并瞬时释放显存/内存/无共享 NVMe 块 |
| `POST /v1/control/prefix-cache/clear` | 显式清理未借用的匿名共享前缀页/对象（支持 `?tier=vram\|host\|disk\|all`），绝不驱逐具名会话 |
| `GET /v1/control/requests` | 查看全部运行中与排队中请求（含 `priority`、`session_id`、已生成 token 数） |
| `POST /v1/control/requests/{id}/priority` | 在线修改排队请求优先级（严格按 `(priority DESC, arrival_seq ASC)` 准入） |
| `DELETE /v1/control/requests/{id}` | 在线取消排队或运行中请求（可选 `?park=host\|disk\|none`，精确返回 `499` / `finish_reason="cancelled"`） |
| `GET/POST /v1/control/qos` | **确定性批内 VIP QoS 隔离**（默认关闭）：按需设置 `vip_priority_threshold`、`isolate_vip_batch`、`background_decode_stride`、`background_prefill_chunk_cap`（`>= 64`）、`defer_background_prefill` |

---

## 构建、转换与启动

### 1. 环境依赖
- **NVIDIA RTX 5090（`sm_120a`）** + **CUDA 13.0+** 驱动与工具链（Ubuntu 24.04 / WSL2）
- 系统包：`build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`，以及 Rust/Cargo（用于构建锁定的 `llguidance`）与 Python `>= 3.11`。
- 模型权重：[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。

### 2. 编译 `lumenfold-engine`（独立 `liblumenfold.so` + `$ORIGIN` RPATH）
```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# 产出 build/lumenfold-engine 与 build/liblumenfold.so（带 $ORIGIN RPATH）。
# 提示：SM120 CUTLASS 模板并发编译较吃内存与散热，建议控制在 -j8..-j12。
```

### 3. 转换权重（`.lumenfold`，同时向后兼容 `.sinfer`）
```bash
pip install -r requirements-convert.txt

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.lumenfold \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 4. 启动统一生产服务（无固定并发上限 + 视觉常开 + 原生 1M + 隔离控制口）
```bash
./build/lumenfold-engine /path/to/qwen4-35b-dflash2.lumenfold \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 5094 \
  --control-port 5095 \
  --vision --offload-vision \
  --kv-cache-dtype nvfp4 \
  --kv-capacity auto \
  --elastic-kv \
  --kv-admission ondemand \
  --max-model-len auto \
  --max-num-seqs auto \
  --spec dflash --draft-tokens 7 --spec-adaptive \
  --enable-prefix-caching \
  --prefix-cache-host-gb 16 \
  --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /tmp/lumenfold_kv_disk \
  --max-pending-requests 128 \
  --enable-auto-tool-choice \
  --thinking-retention all
```

---

## 开源协议与上游致谢

Lumenfold 以 **Apache License 2.0** 开源发布（见 [`LICENSE`](LICENSE)）。本项目是独立演化的社区衍生作品，源自 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，源起 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)），并适配了来自 [`jesdga95/basalt`](https://github.com/jesdga95/basalt)（MIT）、[`gpillon/ignis`](https://github.com/gpillon/ignis)（MIT）与 SGLang（Apache-2.0）的部分算子与调度组件。本项目与上述上游作者无隶属或背书关系，完整的逐文件溯源与许可证全文见 [`NOTICE`](NOTICE)。
