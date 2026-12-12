# Lumenfold

*把一台消费级 RTX 5090 PC 变成受控的弹性推理操作系统：单一 32 路 + 视觉常开 + 真 1M 纯显存池、单路够快、多路逼近万 tok/s、显存/内存/NVMe 与批内 QoS 全部听命于外部编排器。*

[English](README.md) | 简体中文

---

## 为什么做 Lumenfold？

本地跑大模型最常见的浪费，不是卡不够强，而是**资源根本没用起来**：

- 很多本地推理用法要么把 32 GB 显存静态切成固定并发槽位（开多路并发，每路上下文就被拦腰斩断），要么被迫在“单路长文模式”和“多路短文模式”之间反复重启切换，96 GB DDR5 内存和 4 TB NVMe 全年吃灰。
- 实际干活（尤其是多 Agent 后台协作或团队共享一台本地工作站）时，负载从来不是均匀的：人类突然发来一条紧急问答、8 个写代码的 Agent 共享同一份代码库前缀、10 个后台批处理任务慢慢跑、偶尔插进来两个要读 50K–100K 源码甚至 1M 上下文的重型分析任务——有的任务在等工具回调，有的干完就该立刻销毁腾显存，有的长对话该先压到内存或 NVMe 等会儿再唤醒。

**Lumenfold 的核心理念只有两条：**

1. **单一弹性资源池（零静态每路上限、零模式割裂）**：绝不静态切分每路上下文，也无需在“并发”和“1M 长上下文”之间二选一。借助槽位级按需 VMM 映射（`ElasticSlotPool`），**同一套 `--vision --offload-vision --max-num-seqs 32` 统一配置即可同时保留原生 `1,048,576`（1M）纯显存 NVFP4 KV 上限（总池 `1,196,032` tokens，无 YaRN 缩放）**；所有并发请求从同一个池子按 64-token 页动态借用，闲置或被抢占的会话按需在 **VRAM ↔ 锁页 DDR5 ↔ xxHash64 校验 NVMe ↔ 瞬时销毁冷重算** 之间显式迁移。
2. **严格遵守《苦涩的教训》——引擎只做物理机制，不做自以为是的黑盒编排**：Lumenfold **不在内部写任何自作聪明的“AI 自动调度/自动驱逐启发式”**。它只负责把 RTX 5090 的 SM120 算力和分级存储压榨到极致，并把精确的物理遥测和确定性原语（严格优先级排队、在线插队改优、精确取消、显式 `park`/`thaw`/`evict`、以及确定性批内 VIP QoS 隔离 `/v1/control/qos`）通过 HTTP 控制面暴露出来——**策略权 100% 交给人类运维或云端 SOTA 编排器**。

![Lumenfold 架构理念：把单张 5090 变成受控的弹性推理操作系统](docs/assets/distributed-worker-pool.zh-CN.svg)

- **深入阅读：** [架构与设计哲学（中文）](docs/architecture.zh-CN.md) · [Architecture & Design Philosophy (EN)](docs/architecture.md) · [控制面 API 完整手册（中文）](docs/control-plane.zh-CN.md) · [Control Plane API Reference (EN)](docs/control-plane.md)

---

## 它到底有多快？RTX 5090 单卡实测全景

以下全部为**单张 RTX 5090 32 GB**（WSL2 Ubuntu 24.04，CUDA `13.0.88`，Ryzen 9 9950X，96 GB DDR5，Samsung 9100 PRO 4 TB NVMe）上运行 **`RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`** 的实机原始数据（每项均为 3 轮独立运行中位数，默认开启 `LUMENFOLD_QWEN4_DENSE_W4=1`，无缓存项均注入唯一 nonce 确保 `cached_tokens = 0`）：

![Lumenfold RTX 5090 单卡实测性能全景](docs/assets/concurrency-scaling.zh-CN.svg)

### 1. 单路解码（统一 32 路+视觉常开 / `seqs=1` 实测，原生 `1,048,576` KV 池）

| 测试场景 | 实测速度（统一 32 路+视觉 / `seqs=1`） | 关键指标 | 说明 |
|---|---:|---:|---|
| **纯无投机基线 `raw-k0`（`DENSE_W4=0`）** | **`266.7 tok/s`** | `3.75 ms/tok` | 全 W8 稠密线性层基线 |
| **纯无投机基线 `raw-k0`（`DENSE_W4=1`）** | **`325.8 tok/s`** | `3.07 ms/tok` | 默认配置，仅主干稠密层 W4FP4 |
| **散文生成 `prose`（DFlash2 动态窗口）** | **`356.5 / 412.3 tok/s`** | `2.1–2.2 tok/rnd` | `SoloDraftPolicy` 自动收窄验证窗 |
| **多轮对话 `conv`（DFlash2 动态窗口）** | **`451.2 / 464.4 tok/s`** | `2.7 tok/rnd` | 热机单轮稳态峰值可达 `543 tok/s` |
| **代码与结构化 `struct`（DFlash2）** | **`941.8 / 1,097.5 tok/s`** | `7.3 tok/rnd` | 连续全接收自动锁死零同步融合 Graph |
| **严格 `T=0.0` 无界 JSON Schema `grammar`** | **`281.4 tok/s`** | **`schema=3/3` (`rep=0.000`)** | 精确 `hc-fused` 归一化，shortlist 与 full-head 逐 token 一致 |

### 2. 高并发扩展（统一 `--max-num-seqs 32 --vision --offload-vision`，`struct` 负载，`cache=0`）

| 并发路数 | 稳态重叠解码（Steady） | 端到端输出（E2E，含预填充） | 实测特点 |
|---|---:|---:|---|
| **`C = 4`** | **`2,713.8 tok/s`** | **`2,643.8 tok/s`** | 去除无约束 `cudaLaunchHostFunc` 回调与 248KB×B H2D 拷贝 |
| **`C = 8`** | **`4,900.8 tok/s`** | **`4,790.5 tok/s`** | 并发自适应草稿窗口 + 纯 GPU CUDA Graph |
| **`C = 16`** | **`6,761.6 tok/s`** | **`6,661.5 tok/s`** | 自动动态借用同一 1,196K 弹性 KV 池 |
| **`C = 32`** | **`9,728.0 tok/s`** `[9,604.7–10,059.7]` | **`9,466.9 tok/s`** | 单张消费级 5090 峰值突破 **10,000 tok/s**（仍余 `4,986 MiB` 显存） |

### 3. 原生纯显存长上下文（`cache=0`，无 YaRN，零 CPU 卸载）

| 上下文深度 | 冷预填充速度 | 深上下文解码（DeepTG） | 实测说明 |
|---|---:|---:|---|
| **`16K`** | **`30,879 tok/s`** | **`412.5 tok/s`** | SM120 `W4Fp4` 预填充 + `nvfp4_compact_prefill_warp` |
| **`131K`** | **`29,453 tok/s`** | **`369.5 tok/s`** | FP8 E4M3FN QSA 索引器 + 8-CTA 簇 DSMEM Top-K |
| **`500K`** | **`23,755 tok/s`** | **`248.5 tok/s`** | 纯显存驻留，零 CPU 卸载 |
| **`1M (1,048,576)`** | **`17,144 tok/s`** (`seqs=1`) / **`15,250 tok/s`** (`32路+视觉`) | **`270.9 / 219.0 tok/s`** | **统一 32 路+视觉常开**下实跑 `1,048,064` token 零溢出，跑完仍余 **`910 MiB`** 显存 |

### 4. 多租户前缀复用（`host=1 GiB, disk=4 GiB`，32 路并发）
- **同前缀多轮对话**：首轮命中率 **`86.71%`**，第 2–4 轮 **`95.60%`**，综合 **`93.52%`**（`32/32` 思考与回答全过）。
- **显存溢出到 DDR5 + NVMe 恢复**：跨轮恢复命中率 **`98.07%`**（`246,527 / 251,368` tokens，**`0` 会话丢失**）。

---

## 别只看跑分：真实生产自用 + 批内 VIP QoS + 200 轮混沌浸泡

为了避免“跑分好看、真用就崩”，我们在同一台 5090 上用两套开源脚本把 Lumenfold 当成真实生产引擎从头压到底：

![真实生产压测实录：24 租户混跑 + 显式控制面全周期](docs/assets/multi-tenant-dogfood.zh-CN.svg)

### 实战 A：单用户真实干活 + 24 租户混跑（[`bench/dogfood_suite.py`](bench/dogfood_suite.py)，36.1 秒，17/17 检查全过，峰值 45.8°C）
1. **7.2 秒手写可运行存储引擎（1A）**：让本地 `Qwen4-35B-A3B-NVFP4` 一次性写出完整的 Python LSM-Tree 存储引擎（含 MemTable、WAL 崩溃恢复、SSTable 合并压缩、范围查询和 500+ 轮差分模糊测试）。实测 **TTFT `40.5 ms`**，解码 **`687.14 tok/s`**，产出 **543 行（19.3 KB / 4,918 tokens）** 干净代码；直接拿 `python3` 本地真跑，**5 组自测在 `0.73 秒` 内全部一次通过**。
2. **生吞 105K 真实 C++ 代码库做精准问答（1B）**：把 Lumenfold 自己真实的 **218 个 C++ 源码文件（`105,001` tokens）** 整包塞进单个会话提问：
   - 第 1 轮冷读 105K 源码：**TTFT `3.689 秒`（`28,460 tok/s`）**，解码 **`524.9 tok/s`**，准确报出 `file_store.cpp` 中的 `{'S','G','K','2'}` 魔数、`4096` 页头、`0x4C465F4B5632ULL` 哈希种子与 `HostKvPool::lease_host_snapshot`；
   - 第 2 轮（复用 `105,143` cached tokens）：**TTFT 骤降至 `72.6 ms`**，解码 **`525.8 tok/s`**；第 3 轮（复用 `105,635` tokens）**TTFT `47.9 ms`**，**3/3 跨文件技术问答全部精确命中**。
3. **5 组真实业务 JSON Schema 结构化抽取（1C）**：事故复盘报告、SQL 查询 AST、GPU 压测矩阵、发票台账核算与 K8s 灰度发布计划，**`2.26 秒` 全部跑完，`5/5` 通过（`598.6–712.2 tok/s`）**，发票金额算术零误差（`$3,568.00 + $285.44 + $45.00 = $3,898.44`）。
4. **24 个异构租户同台竞争 + 显式控制面闭环**：4 VIP 人类工程师（`priority=100`）+ 8 共享 4K 前缀编程 Agent（`priority=10`，**`99.1%` 缓存命中**）+ 10 后台批处理（`priority=-10`）+ 2 路 48K 重分析（`priority=50`）：
   - 满载 32 路 + 34 排队时 VIP 优先准入；在线 `POST /priority` 改优仅 **`0.37 ms`**；在线取消精确返回 **`499`**；运行中无 `preempt:true` 严格拒绝返回 **`409`**；16 路 `park→DDR5` 全 200，`preempt:true` 停流落盘 NVMe（`55.5 MB`）耗时 **`141.2 ms`**；2 路 48K 重分析借池合并预填充 **`30.0K tok/s`**，跑完 `DELETE` 瞬时归还 **`96,384` KV tokens**；`8,358`-token 会话（`102.4 MB`）从 NVMe 唤醒全链路 **`84.88 ms`**（`NVMe→DDR5 57.25 ms` + `DDR5→VRAM 5.54 ms` + `TTFT 22.09 ms`），对比冷重算 `280.33 ms`（**TTFT 快 `12.69×`，净耗时快 `3.3×`**）。

### 实战 B：确定性批内 VIP QoS 隔离 + 200 轮加速混沌浸泡（[`bench/soak_suite.py`](bench/soak_suite.py)）
- **解决“满载混跑时 VIP 被大 Batch 拖到 ~50–70 tok/s”的痛点**：通过 `POST /v1/control/qos` 开启确定性批内隔离后，在统一 32 路+视觉+1M 常驻服务满载压测下，VIP 解码速率从关闭 QoS 时的 **`69.5 tok/s`**（高压区间 `42–70 tok/s`）跃升至 **`200.9 tok/s`**（`stride+cap`，`2.89×`），并在启用 `defer_background_prefill` 后恢复到 **`321.0 tok/s`（`4.62×`，峰值区间 `279–321 tok/s`）**，且后台低优任务全程零饿死（`zero_starvation=True`）。
- **200 轮高频混沌浸泡**：`10.67 秒` 内完成 200 轮交替混跑（含 `park(host/disk)`、`preempt=true`、`thaw`、`DELETE`、在线取消与提权），验证 VRAM / DDR5 / NVMe 记账零漂移（`drift_violation_count=0`），清理后 **`0` 残留会话、`0` NVMe 孤儿文件、`0` `.tmp` 半成品文件**。
- **全量单元测试**：全部 **`16/16` CTest 零跳过全绿**（含此前历史遗留的 `sinfer_host_kv_tier_test` 在零环境变量下 `48/48` bit-identical 全过、`test_hyper_connection` 3000× 多尺度数值测试、`test_file_kv_store`、`test_host_kv_pool`、`test_elastic_kv_region` 与 `sinfer_control_plane_test`）。

---

## 实事求是：已知短板、物理限制与不适合的场景

我们**不夸大、不美化、不为尊者讳**。如果你考虑在生产中使用 Lumenfold，以下是当前必须提前知道的真实边界：

1. **硬件与模型高度绑定**：仅面向 **RTX 5090（`sm_120a`）+ CUDA 13.0+ + Linux / WSL2 + Qwen4（`qwen4exp`）**。老架构 GPU（`sm_80`/`sm_89`）、CUDA 12.x（`ptxas` 12.8 在 `sm_120a` 上静态共享内存上限为 48 KB）和原生 Windows 构建均不支持。
2. **加速混沌浸泡 ≠ 72 小时真实挂机**：`bench/soak_suite.py` 在高密度 200 轮压测下证明了状态机、VMM 弹性池与 NVMe 文件存储零泄漏、零孤儿文件，但它依然不能替代真实多日（例如连续 72 小时）不规律多 Agent 混跑的自然时间稳定性检验。
3. **短对话落盘不划算（GDN 状态物理下限）**：Qwen4-35B-A3B 有 30 层 GDN 线性循环层，每个会话无论长短都带有一份约 **`~50 MB` 的固定 BF16 GDN 状态快照**（实测 `1,017` tokens 落盘 `55.5 MB`，`8,358` tokens 落盘 `102.4 MB`）。因为 5090 冷预填充高达 `30K tok/s`（重算 `2K` 只要 `~65 ms`），**`<2K` 的短对话请直接 `DELETE` 冷重算，只有 `≥8K` 到 `100K+` 的长会话做 DDR5/NVMe `park/thaw` 才划算**。
4. **WSL2 延迟税与宿主机内存规划**：当前所有数据均测自 WSL2（WDDM 虚拟化会给 `cudaStreamSynchronize` 和小图提交带来微秒级抖动，原生裸金属 Linux 上单路延迟仍有进一步压降空间）。96 GB 内存的共享桌面 PC 建议将 `--prefix-cache-host-gb` 设为 **`8–16 GB`**，避免锁页内存挤占宿主机可用余量。

---

## 控制面 API 速览

所有 `/v1/control/*` 接口**绕过生成并发闸门**（即使 32 路全部打满也能亚毫秒响应），同时完整继承 `--api-key` 鉴权。详细字段与状态机见 [docs/control-plane.zh-CN.md](docs/control-plane.zh-CN.md)。

| 接口 | 用途 |
|---|---|
| `GET /v1/control/telemetry` | 实时物理真相：弹性 KV 总/已用/剩余 token、VRAM、DDR5、NVMe 字节与计数、活跃/排队路数 |
| `GET /v1/control/sessions` | 列出所有会话状态（`running \| retained_vram \| parked_host \| parked_disk`）及各层精确字节占用 |
| `POST /v1/control/sessions/{id}/park` | 显式将指定会话迁移到 `host`（DDR5）或 `disk`（NVMe）；运行中需显式传 `"preempt": true`，否则返回 `409` |
| `POST /v1/control/sessions/{id}/thaw` | 显式将冷会话预热回 `host` 或 `vram`（显存不足直接返回 `409`，绝不偷偷踢别人） |
| `DELETE /v1/control/sessions/{id}` | 彻底销毁会话并瞬时释放显存/内存/无共享 NVMe 块 |
| `GET /v1/control/requests` | 查看全部运行中与排队中请求（含 `priority`、`session_id`、已生成 token 数） |
| `POST /v1/control/requests/{id}/priority` | 在线修改排队请求优先级（严格按 `(priority DESC, arrival_seq ASC)` 准入） |
| `DELETE /v1/control/requests/{id}` | 在线取消排队或运行中请求（可选 `?park=host\|disk\|none`，精确返回 `499` / `finish_reason="cancelled"`） |
| `GET/POST /v1/control/qos` | **确定性批内 VIP QoS 隔离**（默认关闭）：按需设置 `vip_priority_threshold`、`background_decode_stride`、`background_prefill_chunk_cap`、`defer_background_prefill` |

---

## 构建、转换与启动

### 1. 环境依赖
- **NVIDIA RTX 5090（`sm_120a`）** + **CUDA 13.0+** 驱动与工具链（Ubuntu 24.04 / WSL2）
- 系统包：`build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`，以及 Rust/Cargo（用于构建锁定的 `llguidance`）与 Python `>= 3.11`。
- 模型权重：[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。

### 2. 编译 `lumenfold-engine`
```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# 提示：SM120 CUTLASS 模板并发编译较吃内存与散热，建议控制在 -j8..-j12。
```

### 3. 转换权重（`.sinfer`）
```bash
pip install -r requirements-convert.txt

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.sinfer \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 4. 启动统一生产服务（32 路 + 视觉常开 + 原生 1M 弹性池 + 3 级缓存 + 控制面）
```bash
export LD_LIBRARY_PATH="$(pwd)/build:${LD_LIBRARY_PATH}"

./build/lumenfold-engine /path/to/qwen4-35b-dflash2.sinfer \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 5094 \
  --vision --offload-vision \
  --kv-cache-dtype nvfp4 \
  --kv-capacity auto \
  --elastic-kv \
  --kv-admission ondemand \
  --max-model-len auto \
  --max-num-seqs 32 \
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
