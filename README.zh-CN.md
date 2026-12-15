# Lumenfold

**面向 NVIDIA Blackwell（`sm_120a`）、Hopper（`sm_90a`）与 Ada（`sm_89`）GPU 的原生 C++20 / CUDA 推理引擎——以零 Python 运行时的单一原生二进制文件，统一提供 `NVFP4` 原生算子、零保底弹性 CUDA VMM `1M` 纯显存上下文、无损耦合 DFlash2 树形投机解码、常驻视觉支持与物理隔离的 HTTP 控制面。**

[English](README.md) | 简体中文

---

## 1. 产品定位与核心架构优势

传统本地推理引擎往往迫使部署者在两种割裂形态之间二选一：要么让整张 32 GB 显卡只服务单个长上下文会话，DDR5 与 NVMe 长期闲置；要么在启动时把显存切成静态并发槽位，并发一多就导致每路上下文上限骤降。

Lumenfold 以“单卡弹性推理操作系统”为设计准则，将算力、显存、内存与高速存储统一调度：

- **Blackwell 原生 `NVFP4` 计算与纯显存 `1M` 上下文**：原生支持 `NVFP4` 权重与稠密/稀疏 MoE 算子，全注意力 KV 采用在线正交 `FWHT-256` 离群值打散与 group-16 `E2M1`/`E4M3` 量化，并搭配 `FP8 E4M3FN` QSA 稀疏索引器。单张 32 GB RTX 5090 即可在视觉常开（`--vision --offload-vision`）的同时，原生驻留完整 `1,048,576` token（`1M`，`YaRN=OFF`）纯显存上下文。
- **单一零保底弹性 CUDA VMM 资源池**：通过 `--elastic-kv --max-num-seqs auto`，KV 页、GDN 循环状态、回放缓冲与工作区全部基于 `2 MiB` CUDA VMM 颗粒按需映射（`floor_slots = 0`）。单一进程即可在“单路 `1M` 深度推理”与“`32–128` 路高并发”之间平滑伸缩，并在 `0` 路空闲后自动回收瞬态显存。
- **无损耦合 DFlash2 树形投机解码**：将 1 层局部 DFlash2 草稿头与耦合树形验证结合，在随机草稿采样下严格保证 `T = 0` 与 `T > 0` 的目标模型分布无损等价；配合第 35 层旁路流早期特征接入、置信度驱动的 `SoloDraftPolicy` 与并发自适应草稿宽度，兼顾单路高吞吐与多路扩展性。
- **满血思考保真与多协议接入**：全面兼容 OpenAI Chat Completions、OpenAI Responses 与 Anthropic Messages 接口，原生保留思考模式（Thinking ON）与标准默认采样，支持 `reasoning_effort`（`low` / `medium` / `xhigh`）、服务端推理历史恢复（`--thinking-retention`）以及可选的死循环/答复预算保护（`--thinking-loop-guard` / `--thinking-answer-reserve`）。
- **机制内聚，策略外置（`/v1/control/*`）**：引擎内部绝不隐式驱逐具名 `session_id` 会话。严格执行 `(priority DESC, arrival_seq ASC)` 准入排序，并在物理隔离的 `--control-port` 上提供精确物理遥测、显式 `VRAM <-> DDR5 <-> NVMe` 会话 `park`/`thaw`/`DELETE` 迁移以及零饿死批内 VIP QoS 隔离（`/v1/control/qos`）。

- **深度文档索引**：[架构与设计哲学（中文）](docs/architecture.zh-CN.md) · [Architecture Deep Dive (EN)](docs/architecture.md) · [控制面 API 手册（中文）](docs/control-plane.zh-CN.md) · [Control Plane Reference (EN)](docs/control-plane.md)

---

## 2. 架构深度解析

```mermaid
flowchart LR
    subgraph Ingress["HTTP 接入与控制面隔离"]
        API["推理端口 (5094): Chat / Responses / Messages"]
        CTRL["独立控制面 (5095): /v1/control/* 与 /health"]
    end

    subgraph Frontend["前端渲染、前缀锚定与调度闸门"]
        TOK["C++20 分词器与模板引擎 (推理/工具解析)"]
        RADIX["2-Hit Radix 前缀缓存与 BPE 边界锚定"]
        QOS["(priority DESC, arrival_seq ASC) 与 VIP QoS 隔离"]
    end

    subgraph Compute["SM120 高性能执行栈 (lumenfold-engine)"]
        HYB["48 层主干: 36 层 Gated DeltaNet + 12 层 QSA 全注意力"]
        MOE["持久化 TMA NVFP4 稀疏 MoE (512 专家, Top-10 + 共享专家)"]
        SPEC["DFlash2 耦合树形草稿与目标无损验证"]
        VIS["按需卸载视觉塔与 MediaPreprocessCache"]
    end

    subgraph Memory["零保底三级弹性存储矩阵"]
        VRAM["GPU 显存: CUDA VMM 2 MiB 颗粒 (NVFP4 KV + QSA FP8 + GDN BF16)"]
        HOST["锁页 DDR5 主机内存层 (HostKvPool)"]
        DISK["NVMe 磁盘层 (O_DIRECT 4 KiB 对齐 + xxHash64 FileKvStore)"]
    end

    API --> TOK --> RADIX --> QOS --> HYB
    VIS --> HYB
    HYB <--> MOE
    HYB <--> SPEC
    CTRL -.->|"无锁快照 / QoS 调控 / Park 与 Thaw"| QOS
    QOS <-->|"计算直读直写 (仅限 VRAM)"| VRAM
    VRAM <-->|"显式 park / thaw 与分级换出"| HOST
    HOST <-->|"显式 park / thaw 与 LRU 落盘"| DISK
```

### 2.1 混合 GDN / GQA 主干与 QSA 稀疏索引器
以 `Qwen4-35B-A3B`（`qwen4exp`）为例，引擎完整执行 48 层交替混合拓扑（每 4 层出现 1 层全注意力，共 **36 层 Gated DeltaNet (GDN) 线性循环层 + 12 层 QSA 全注意力层**，`hidden = 2560`，4 路 Hyper-Connections 残差混合及 n-gram PLE 记忆嵌入）：

- **恒定体积 GDN 循环态**：36 层 GDN 仅维护固定大小的 BF16 循环矩阵与卷积状态，状态开销不随上下文长度 `T` 增长。
- **FWHT-256 NVFP4 KV 与 FP8 QSA 索引**：12 层全注意力（`kv_heads = 2`，`head_dim = 256`，`page_size = 64`）在寄存器内完成 256 点正交 Walsh-Hadamard 变换（`H_256`），再执行 group-16 `E2M1` + `E4M3` 量化，并伴随 `FP8 E4M3FN` QSA Top-2048 块稀疏索引（`48 B/token`）：
  - K/V `E2M1` 压缩编码：`32,768 B/层`
  - K/V group-16 `E4M3` 缩放因子：`4,096 B/层`
  - QSA `FP8 E4M3FN` 索引平面：`3,072 B/层`
  - **单页物理体积**：`39,936 B/层` × 12 层 = **`479,232 B`（`468 KiB`）/ 64-token 物理页**（`7,488 B/token`），完整 `1,048,576` token（`1M`）纯显存 KV 仅占约 `7.31 GiB`。

### 2.2 持久化 TMA NVFP4 稀疏 MoE
针对 512 选 10 路由专家（`intermediate = 640`）与 sigmoid 门控共享专家，提供 `sm_120a` 原生持久化 `2D-TMA` 分组 MoE 算子（`nvfp4_tma_prefill_moe` 与 `tma_w4a16` 小批量解码内核）：

- **预填充与解码双路径特化**：Prefill 路径融合 `2D-TMA` `gather4` 权重加载、`cp.async` + `mbarrier` 流水线、`m16n8k16` SwiGLU 张量核计算与无锁确定性归约；低并发解码则切换至波阵面对齐的 `SmallT` 内核与合并访存寄存器解包。
- **按位确定性路由归约**：消除了跨 CTA 全局原子归约带来的浮点顺序漂移，确保冷启动与暖前缀命中输出严格一致。

### 2.3 DFlash2 无损耦合树形投机解码
- **局部草稿头与耦合验证**：1 层局部 DFlash2 草稿头从主干隐藏层（第 35 层旁路流早期特征接入）提取表征，通过随机 Top-K 采样构建候选树并交由目标模型一次前向耦合验证。
- **严格分布无损等价**：耦合验证机制保证无论是 `T = 0` 贪心还是 `T > 0` 随机采样，最终接受与修正后的 token 分布与关闭投机时严格一致。
- **在线置信度窗口与纯 GPU 图**：`SoloDraftPolicy` 根据草稿置信度分布与实测窗口耗时 EMA 动态决定最优验证宽度；无约束路径完全在纯 GPU CUDA Graph 中执行，无主机回调开销，并在高并发下按 `--spec-adaptive` / `--spec-max-lanes` 自动收敛至最优验证宽度。

### 2.4 三级前缀缓存与会话冷热分层（`VRAM <-> DDR5 <-> NVMe`）
- **二次命中晋升与 BPE 边界锚定**：以 64-token 页为单位在第二次命中时触发跨会话共享晋升，并通过 `meet_held` BPE 边界重拼锚定实现多轮对话及多 Agent 共用前缀零拷贝借页。
- **显式分级 `park`/`thaw` 与物理代价边界**：算子始终直读 VRAM；锁页 DDR5（`HostKvPool`）与 `4 KiB` 对齐 `O_DIRECT` + `xxHash64` 校验的 NVMe 存储（`FileKvStore`）承担显式会话休眠与换出。由于 36 层 GDN 存在约 `~50+ MB` 固定 BF16 序列化下限，`<2K` 短空闲会话直接 `DELETE` 冷重算成本最低，而 `8K–100K+` 长会话通过 `park`/`thaw` 可大幅削减恢复延迟。

### 2.5 弹性 VMM 与零空闲显存回收
- **零保底状态池与按需图捕获**：`ElasticKvRegion` 与 `ElasticSlotPool` 以 `2 MiB` VMM 颗粒承载 KV 页、GDN/PLE 状态、回放缓冲与临时工作区（`floor_slots = 0`）；`batch >= 2` 的 CUDA Graph 仅在首次触达对应批宽时受可用显存硬底线保护懒捕获。
- **双阶空闲回收**：在 `0` 路空闲冷却（`LUMENFOLD_IDLE_RECLAIM_SECONDS`）或显存压力下，系统自动解除非活跃槽位映射、释放回放/轮次临时池与瞬态 Marlin 平面/草稿缓冲，并裁剪 CUDA 内存池，使 `mapped_slot_vram_bytes` 回归 `0 B`。

### 2.6 控制面隔离与批内 VIP QoS
- **物理端口隔离**：`--control-port 5095` 启动独立 16 线程 HTTP 服务，完全绕过推理队列；只读查询基于无锁/叶锁快照瞬时返回，同步状态变更在释放执行锁前刷新快照以保证严格读写一致性。
- **零饿死 VIP 隔离调度**：通过 `/v1/control/qos` 动态开启后（`vip_priority_threshold`、`isolate_vip_batch`、`background_decode_stride`、`background_prefill_chunk_cap`、`defer_background_prefill`），VIP 请求独占解码轮次不受后台批宽拖累，后台 Prefill 被切片至 64-token 对齐微块且每步按固定步幅推进，彻底避免后台饿死。

---

## 3. RTX 5090 单卡实测基准

以下指标采集自单张 **NVIDIA GeForce RTX 5090**（32 GB GDDR7，`sm_120a`，CUDA 13.0+），统一单进程同时启用 `--vision --offload-vision --kv-cache-dtype nvfp4 --elastic-kv --max-model-len auto --max-num-seqs auto --spec dflash --draft-tokens 7 --spec-adaptive`，运行 `Qwen4-35B-A3B-NVFP4`（`Qwen4-35B-A3B-UNCENSORED-NVFP4`）+ `DFlash2`。

使用 [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) 一键复现全部评测集：

```bash
python3 bench/qa_full_matrix.py --mode all --also-readme-ref
```

### 3.1 单路交互与参考基线

| 测试负载 | 推理策略 | 实测结果（TTFT / 解码速度 TG） |
|---|---|---:|
| 中文对话（`top_k=20`） | Thinking ON + 默认采样 | TTFT **45.6 ms** / 解码 **351.9 tok/s**（端到端 346.8 tok/s） |
| 中文对话（`top_k=0` OpenAI 默认） | Thinking ON + 默认采样 | TTFT **47.0 ms** / 解码 **343.8 tok/s**（端到端 338.8 tok/s） |
| 英文对话 | Thinking ON + 默认采样 | TTFT **46.5 ms** / 解码 **361.0 tok/s**（端到端 355.5 tok/s） |
| 复杂 Python / C++20 编程 | Thinking ON + 默认采样 | TTFT **53.0 ms** / 解码 **427.9 tok/s**（端到端 424.0 tok/s） |
| 结构化 Markdown / JSON（`--also-readme-ref`） | Thinking OFF（`T=0.0`） | TTFT **53.5 ms** / 解码 **1087.7 tok/s**（峰值 1108.5 tok/s，端到端 1030.2 tok/s） |

### 3.2 原生纯显存长上下文（`cached_tokens = 0`，`YaRN = OFF`）

| 上下文深度 | 冷预填充 Prefill 与深上下文解码（DeepTG） |
|---|---:|
| `16K` | 冷启动 Prefill **27,154 tok/s**（TTFT 603.7 ms）/ 深上下文解码 **679.9 tok/s** |
| `64K` | 冷启动 Prefill **27,101 tok/s**（TTFT 2,422.7 ms）/ 深上下文解码 **629.2 tok/s** |
| `131K` | 冷启动 Prefill **21,533 tok/s**（TTFT 6,090.8 ms）/ 深上下文解码 **512.7 tok/s** |
| `500K` | 冷启动 Prefill **20,240 tok/s**（TTFT 24.71 s）/ 深上下文解码 **384.4 tok/s**（最小剩余显存 3,203 MiB） |

### 3.3 弹性高并发、VIP QoS 与零空闲显存

| 测试场景 | 实测吞吐 / 加速比 / 显存差值 |
|---|---:|
| `C = 1`（单路实时交互基线） | 稳态并发 **367.2 tok/s**（端到端 354.4 tok/s，平均 TTFT 50.5 ms，1/1 通过） |
| `C = 8`（多 Agent 并发协作） | 稳态并发 **1,114.7 tok/s**（端到端 995.5 tok/s，平均 TTFT 126.8 ms，8/8 通过） |
| `C = 32`（`auto` 弹性资源池） | 稳态并发 **2,837.6 tok/s**（端到端 2,208.9 tok/s，平均 TTFT 411.5 ms，32/32 通过） |
| VIP QoS 隔离（`/v1/control/qos`） | VIP 解码 36.3 → **412.1 tok/s**（**11.36×** 加速），TTFT 106.2 → **31.6 ms**（3.36×），零饿死 |
| `0` 路空闲显存净差值（`mapped_slot_vram_bytes = 0 B`） | `mapped_slot_vram_bytes = 0 B`（`active_lanes = 0`）；净空闲显存差 `-1,092.0 MiB`（`8,427.0 → 7,335.0 MiB`，保留一次性 CUDA Graph 与 Marlin W8 平面） |

### 3.4 数值保真与智力评测门禁

| 验证门禁 | 实测结果 |
|---|---:|
| 黄金参考 KLD 数值一致性（`qa_full_matrix.py --mode kld`） | 均值 KL = **0.0565** / 均值 JSD = **0.0108**（241 个对齐采样位对比黄金参考）；热轮次 1–4 100% 比特一致（冷清空后 2/5 哈希） |
| Top-1 Token 一致率（对比黄金参考） | **95.0%** Top-1 一致率 / **81.6%** Top-5 覆盖率 |
| 前提迁移、脱敏、长文双针检索与语言规范（`--mode iq`） | **17/20** 总通过（基于前提 A→B 推理 **5/6**、脱敏 **2/4**、客观逻辑/长文双针/语言洁癖 **10/10**） |

---

## 4. 快速开始

### 4.1 环境要求与源码编译

- **GPU 与工具链**：NVIDIA Blackwell（`sm_120a`）、Hopper（`sm_90a`）或 Ada（`sm_89`）；必须使用 **CUDA Toolkit `>= 13.0`**（满足 `sm_120a` 大容量静态共享内存内核编译要求）。
- **系统依赖（Ubuntu 24.04 / WSL2）**：`build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`，Python `>= 3.11`。

```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# 编译产出 build/lumenfold-engine 与 build/liblumenfold.so（内置 $ORIGIN RPATH）。
```

> 如需同时覆盖 Ada、Hopper 与 Blackwell 多代显卡，可将架构参数设为 `-DLUMENFOLD_CUDA_ARCHS="89;90a;120a"`。

### 4.2 模型权重转换

将 `Qwen4-35B-A3B` NVFP4 权重与 `RadixArk/Qwen4-35B-A3B-Dflash2` 打包为统一的 `.lumenfold` 推理制品：

```bash
pip install -r requirements-convert.txt

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.lumenfold \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 4.3 启动统一生产服务

```bash
./build/lumenfold-engine /path/to/qwen4-35b-dflash2.lumenfold \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 5094 --control-port 5095 \
  --vision --offload-vision \
  --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv --kv-admission ondemand \
  --max-model-len auto --max-num-seqs auto \
  --spec dflash --draft-tokens 7 --spec-adaptive \
  --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /tmp/lumenfold_kv_disk \
  --max-pending-requests 128 --enable-auto-tool-choice --thinking-retention all
```

### 4.4 推理与控制面 API 调用示例

#### OpenAI Chat Completions（指定 `reasoning_effort`、`priority` 与 `session_id`）

```bash
curl -sS http://127.0.0.1:5094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "reasoning_effort": "xhigh",
    "priority": 100,
    "session_id": "planner-42",
    "max_tokens": 4096,
    "messages": [{"role": "user", "content": "请对比无锁环形队列与互斥锁队列在高并发多核竞争下的工程权衡。"}]
  }'
```

同一推理端口同步提供 OpenAI Responses（`/v1/responses`）与 Anthropic Messages（`/v1/messages`、`/v1/messages/count_tokens`），原生映射思考通道与工具调用。

#### 控制面：实时遥测、会话冷热迁移与 VIP QoS（`--control-port 5095`）

```bash
# 1. 查询显存 / KV / DDR5 / NVMe 实时物理遥测
curl -sS http://127.0.0.1:5095/v1/control/telemetry

# 2. 将空闲会话挂起至 DDR5 或 NVMe，随后再按需恢复至 VRAM
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/park \
  -H "Content-Type: application/json" -d '{"target": "host"}'
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/thaw \
  -H "Content-Type: application/json" -d '{"target": "vram"}'

# 3. 开启零饿死 VIP QoS 批内隔离
curl -sS -X POST http://127.0.0.1:5095/v1/control/qos \
  -H "Content-Type: application/json" \
  -d '{"vip_priority_threshold": 50, "isolate_vip_batch": true, "background_decode_stride": 4, "background_prefill_chunk_cap": 256, "defer_background_prefill": true}'
```

完整控制面端点与 JSON Schema 请参见 [docs/control-plane.zh-CN.md](docs/control-plane.zh-CN.md)。

---

## 5. 主流引擎架构对比

| 核心能力 | Lumenfold | vLLM | SGLang | TensorRT-LLM | llama.cpp |
|---|---|---|---|---|---|
| **运行时形态** | **零 Python 原生 C++20 / CUDA 单文件引擎** | Python 调度 + CUDA/C++ 算子 | Python 调度 + CUDA/C++ 运行时 | C++ / Python 运行时 + 离线构图 | 原生 C/C++ 单二进制 |
| **单卡 32 GB 视觉常开 + 原生 1M 上下文** | **支持**（`FWHT-256` `NVFP4` KV + `FP8` QSA，`YaRN=OFF`） | 需多卡、FP8 卸载或启用 YaRN | 需多卡、FP8 卸载或启用 YaRN | 需多卡或离线裁剪引擎上限 | 支持 KV 量化（无 SM120 QSA + NVFP4 MoE 全栈） |
| **零保底弹性 VMM 并发** | **`floor_slots = 0` VMM**（单进程兼顾 `1M` 单路与 `32–128` 并发） | 启动期静态块预分配 | 启动期静态 KV 池预留 | 固定最大批宽/序列长度编译配置 | 静态多槽位切分上下文（`-np`） |
| **无损耦合树形投机解码** | **DFlash2 耦合树形验证**（`T=0`/`T>0` 分布严格无损 + `SoloDraftPolicy`） | MTP / 草稿 / Eagle（以链式/批式为主） | Eagle / 树形投机（Python 侧调度） | Draft / Eagle / Medusa | Draft / 链式投机（无耦合 DFlash2） |
| **隔离控制面与批内 VIP QoS** | **独立 `--control-port`**、显式 `park`/`thaw`、**零饿死 VIP 隔离轮次** | 指标导出与基础启停 | 缓存清理与指标导出 | 飞行中统计指标 | 槽位状态查询 |
| **兼容协议** | OpenAI Chat + Responses + Anthropic Messages + 原生 Token-In | OpenAI Chat + Responses | OpenAI Chat + 原生 `/generate` | OpenAI（经 Triton / 封装层） | OpenAI Chat + Anthropic 子集 |

---

## 6. 关键参数与环境变量参考

### 6.1 核心命令行参数（`lumenfold-engine`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8000` | 推理服务监听地址与端口 |
| `--control-port N` | `0`（关闭） | 为 `/v1/control/*` 与 `/health` 分配物理隔离的控制端口 |
| `--kv-cache-dtype` | `auto` | KV 存储精度：`auto`、`bf16`、`fp8`、`fp8_e4m3`、`int8`、`nvfp4`（适用于 `qwen4exp` 全注意力） |
| `--elastic-kv` / `--no-elastic-kv` | 硬件支持时开启 | 启用按需映射 `2 MiB` CUDA VMM 并在空闲时零保底回收 |
| `--kv-capacity N\|auto` | `auto` | KV Token 容量上限（`auto` 自动预留运行时安全余量） |
| `--kv-admission reserve\|ondemand` | `ondemand` | `ondemand` 按提示词加余量准入并逐轮增长；`reserve` 在准入时预扣 `prompt + max_tokens` |
| `--max-model-len N\|auto` | `auto` | 最大上下文长度（`auto` 将单路上限锚定于原生 `1,048,576`，`YaRN=OFF`） |
| `--max-num-seqs N\|auto` | `auto` | 并发虚拟槽位数（`auto` 开放 `128` 路虚拟槽位且无静态显存切片） |
| `--spec mtp\|dflash` | 关闭 | 投机解码后端（配合 `--draft-tokens N`、`--spec-adaptive`、`--spec-max-lanes N\|all`） |
| `--vision` / `--offload-vision` | 关闭 | 开启多模态视觉输入；闲置或显存吃紧时自动卸载视觉权重 |
| `--enable-prefix-caching` | 开启 | Radix 共享前缀缓存（配合 `--prefix-cache-host-gb`、`--prefix-cache-disk-gb`、`--prefix-cache-disk-dir`） |
| `--thinking` / `--no-thinking` | 随模型模板 | 服务端默认思考开关；`--preserve-thinking` 在后续提示词中保留已关闭轮次的思考过程 |
| `--thinking-retention off\|loop\|all` | `off` | 在服务端内存中缓存并自动回填多轮历史推理（`--thinking-retention-mb`、`--thinking-retention-ttl`） |
| `--thinking-loop-guard` / `--thinking-answer-reserve N` | 关闭 / `0` | 自动熔断重复思考循环，或强制预留 `min(N, budget/4)` token 以确保输出最终正文 |
| `--enable-auto-tool-choice` | 关闭 | 允许请求使用 `tool_choice: "auto"`（配合 `--tool-call-parser` 与 `--reasoning-parser`） |

### 6.2 关键运行时环境变量

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `LUMENFOLD_DFLASH_SAMPLED_DRAFTS` | `1`（开启） | 启用 DFlash2 随机 Top-K 树形采样与耦合验证（设为 `0` 退回贪心草稿步进） |
| `LUMENFOLD_DFLASH_SOLO_ADAPTIVE` | `1`（开启） | 为单路 `B = 1` 开启 `SoloDraftPolicy` 动态窗口校准（设为 `0` 固定 `k + 1` 验证宽度） |
| `LUMENFOLD_QWEN4_DFLASH_TAP` | `next` | DFlash2 隐藏层特征接入方式（`next`、`mean`、`norm_mean`、`output_hc`、`stream0`） |
| `LUMENFOLD_SM120_TMA_PREFILL_MOE` | SM120 默认开启 | 控制 SM120 持久化 `2D-TMA` `W4A4` Prefill MoE 内核（`0` 强制切回回退路径） |
| `LUMENFOLD_IDLE_RECLAIM_SECONDS` | `15` | 连续 `0` 路空闲持续多少秒后触发瞬态 VMM 池与 CUDA 内存池回收 |
| `LUMENFOLD_PREFILL_TIMING` | 未设置 | 设为 `1` 时向标准错误输出逐阶段 CUDA 流预填充耗时明细 |
| `LUMENFOLD_MEM_TRACE` | 未设置 | 设为 `1` 时在启动阶段打印权重、派生平面与 VMM 池内存分布 |

### 6.3 自动化验证套件

- **全维质量与性能矩阵**（[`bench/qa_full_matrix.py`](bench/qa_full_matrix.py)）：覆盖 KLD 数值保真、5 轮冷/暖前缀确定性、Thinking ON 性能与长文吞吐、并发扩展与 `0` 路空闲显存审计、VIP QoS 隔离及智力/脱敏/长文双针评测。
- **多租户生产验证**（[`bench/dogfood_suite.py`](bench/dogfood_suite.py)）：覆盖独立工程代码生成、100K+ 代码库检索、严格 JSON Schema 以及 24 租户并发与 `park`/`thaw` 调度。
- **混沌压测与 QoS 稳定性**（[`bench/soak_suite.py`](bench/soak_suite.py)）：高密度多轮并发、VIP 隔离、请求取消与零残留资源审计。

---

## 开源协议与上游致谢

Lumenfold 采用 **Apache License, Version 2.0** 开源（详见 [`LICENSE`](LICENSE)）。本项目是独立演化的社区衍生引擎，源自 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，源起 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)），并适配了来自 [`jesdga95/basalt`](https://github.com/jesdga95/basalt)（MIT）、[`gpillon/ignis`](https://github.com/gpillon/ignis)（MIT）与 SGLang（Apache-2.0）的部分内核算子与前缀调度组件。本项目与上述上游组织无隶属或背书关系，完整的逐文件溯源与许可证全文见 [`NOTICE`](NOTICE)。
