# Lumenfold

*专为 NVIDIA RTX 5090（`sm_120a`）打造的弹性 CUDA 推理引擎：单一进程同时支持视觉常开、原生 `1M` 纯显存上下文（`YaRN=OFF`）、零保底动态并发（`--max-num-seqs auto`）、无损采样 DFlash2 投机解码，以及物理隔离的 HTTP 控制面。*

[English](README.md) | 简体中文

---

## 核心设计理念

1. **Blackwell 原生算子与满血推理保真**：针对 `sm_120a`（CUDA 13.0+）原生实现 `NVFP4` 权重、`NVFP4` KV 缓存（在线 FWHT-256 正交离群值打散）及 FP8 QSA 稀疏索引。严格保留思考模式（Thinking ON）与标准默认采样，支持 OpenAI / Anthropic / Responses 接口的 `reasoning_effort`（含 `xhigh`），并与随机草稿 DFlash2 投机验证无缝协同。
2. **单一零保底弹性资源池（不切模式、不写死并发）**：通过按需映射的 CUDA VMM（`--elastic-kv --max-num-seqs auto`），告别静态槽位切片和“单路长文 / 多路短文”来回重启的割裂架构。单卡单进程即可保持视觉常开（`--vision --offload-vision`）与原生 `1,048,576`（1M）纯显存 KV 容量，并在 1 路深推理至 `32+` 路并发之间平滑伸缩。
3. **机制内聚，策略外置（Mechanisms Inside, Policy Outside）**：引擎内部不做任何隐式驱逐或黑盒自动决策；具名会话驻留显存绝不被暗中清理，严格按 `(priority DESC, arrival_seq ASC)` 排队准入。所有物理遥测、`VRAM <-> DDR5 <-> NVMe` 分级 `park`/`thaw`/`DELETE` 与批内 VIP QoS 隔离（`/v1/control/qos`）均通过独立控制端口（`--control-port 5095`）交给外部编排器或运维。

![Lumenfold 架构总览](docs/assets/distributed-worker-pool.zh-CN.svg)

- **深入文档：** [架构与设计哲学（中文）](docs/architecture.zh-CN.md) · [Architecture Overview (EN)](docs/architecture.md) · [控制面 API 手册（中文）](docs/control-plane.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md)

---

## RTX 5090 单卡性能概览（统一单进程）

以下数据均采集自单张 **NVIDIA GeForce RTX 5090**（`sm_120a`，WSL2 Ubuntu 24.04，CUDA 13.0+），同一进程开启 `--vision --offload-vision --max-num-seqs auto --max-model-len auto --kv-cache-dtype nvfp4 --spec dflash --draft-tokens 7 --spec-adaptive`，运行 `Qwen4-35B-A3B-UNCENSORED-NVFP4` + `DFlash2`。

### 1. 单路解码（Thinking ON + 标准默认采样 vs. 非思考参考）

| 工作负载 | 推理策略 | 首字延迟 TTFT | 解码速度 TG |
|---|---|---:|---:|
| 中文日常对话（`top_k=20`） | Thinking ON + 默认采样 | 25.5 ms | **341.6 tok/s** |
| 中文日常对话（`top_k=0` OpenAI 默认） | Thinking ON + 默认采样 | 30.4 ms | **336.0 tok/s** |
| 英文对话（默认） | Thinking ON + 默认采样 | 27.1 ms | **383.4 tok/s** |
| 复杂 Py/C++ 编程（默认） | Thinking ON + 默认采样 | 35.4 ms | **413.2 tok/s** |
| 对话参考基线（`--also-readme-ref`） | Thinking OFF（`T=0.6`） | 26.6 ms | **415.7 tok/s** |
| 结构化 JSON/代码参考（`--also-readme-ref`） | Thinking OFF（`T=0.0`） | 28.6 ms | **1,047.9 tok/s** |

### 2. 原生纯显存长上下文（`cached_tokens = 0`，`YaRN=OFF`，VMM 预热后）

| 上下文深度 | 冷预填充 Prefill 吞吐 | 深上下文解码（DeepTG） |
|---|---:|---:|
| `16K` | **23.7K–24.5K tok/s** | **385–568 tok/s** |
| `64K` | **23.9K tok/s** | **418–555 tok/s** |
| `131K` | **23.4K tok/s** | **464–534 tok/s** |
| `500K` | **18.8K–19.0K tok/s** | **363–389 tok/s** |

> **VMM 物理说明：** 在启用 `--elastic-kv` 刚启动后的**首次**冷预填充会触发一次 CUDA VMM 物理页懒分配，后续请求即达到上述稳定的预热页表预填充吞吐。

### 3. 弹性高并发与批内 VIP QoS（Thinking ON + 默认采样）

| 场景 | 实测吞吐 / 加速比 | 说明 |
|---|---|---|
| `C = 1` | **346.1** E2E / **352.5** Steady tok/s | 单路实时交互 |
| `C = 8` | **982.2** E2E / **1,166.6** Steady tok/s | 多 Agent 并发协作 |
| `C = 32` | **2,311.2** E2E / **3,147.8** Steady tok/s | `auto` 弹性池 `32/32` 路并发 |
| VIP QoS（`/v1/control/qos`） | VIP 解码 **3.1×** 加速（`63.5 → 197.1 tok/s`） | TTFT 快 **2.48×**（`138.8 → 56.0 ms`），后台零饿死 |

一键复现 KLD 数值保真、Thinking ON 全维速度（含 `--also-readme-ref`）与智力评测矩阵：

```bash
python3 bench/qa_full_matrix.py --mode all --also-readme-ref
```

---

## 控制面 API 速览

所有 `/v1/control/*` 接口在独立 `--control-port 5095` 上运行并绕过推理排队闸门（代理部署时默认仅限本机回环访问）。完整 Schema 请见 [docs/control-plane.zh-CN.md](docs/control-plane.zh-CN.md)。

| 接口 | 用途 |
|---|---|
| `GET /v1/control/telemetry` | 查询 KV 池总/已用/可用容量、`max_num_seqs_auto`、VMM 映射字节、DDR5/NVMe 占用与活跃/排队路数 |
| `GET /v1/control/sessions` | 查看所有会话在 `running` / `retained_vram` / `parked_host` / `parked_disk` 各层状态与字节数 |
| `POST /v1/control/sessions/{id}/park` | 将指定会话迁移到 DDR5（`host`）或 NVMe（`disk`）；运行中未传 `"preempt": true` 返回 `409` |
| `POST /v1/control/sessions/{id}/thaw` | 将休眠会话恢复回 `host` 或 `vram`（容量不足直接返回 `409`，绝不隐式挤掉其他具名会话） |
| `DELETE /v1/control/sessions/{id}` | 彻底销毁会话并瞬时回收 VRAM、DDR5 及非共享 NVMe 块 |
| `POST /v1/control/prefix-cache/clear` | 清理未借用的匿名共享前缀缓存（`tier`: `vram` / `host` / `disk` / `all`） |
| `GET /v1/control/requests` | 列出运行中与排队中请求（含 `priority`、`session_id`、已生成 token 数） |
| `POST /v1/control/requests/{id}/priority` | 动态调整排队请求优先级（严格按 `priority DESC, arrival_seq ASC` 调度） |
| `DELETE /v1/control/requests/{id}` | 精确取消运行中或排队请求（返回 `499` / `finish_reason="cancelled"`） |
| `GET/POST /v1/control/qos` | 配置批内 VIP 隔离策略（`vip_priority_threshold`、`isolate_vip_batch`、`background_decode_stride`、`background_prefill_chunk_cap`、`defer_background_prefill`） |

---

## 快速开始

### 1. 环境依赖与编译
- **硬件与系统**：NVIDIA RTX 5090（`sm_120a`），CUDA `13.0+` 驱动与工具链，Ubuntu 24.04 / WSL2。
- **构建工具**：`build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`，Rust/Cargo，Python `>= 3.11`。

```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# 产出 build/lumenfold-engine 与 build/liblumenfold.so（带 $ORIGIN RPATH）。
```

### 2. 转换模型权重
支持 `RadixArk/Qwen4-35B-A3B-NVFP4` 以及无审查微调 NVFP4 权重（如 `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`），配合 `RadixArk/Qwen4-35B-A3B-Dflash2`：

```bash
pip install -r requirements-convert.txt

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-UNCENSORED-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.lumenfold \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 3. 启动统一生产服务并验证 `xhigh`

```bash
LUMENFOLD_QWEN4_DFLASH_TAP=next LUMENFOLD_DFLASH_SAMPLED_DRAFTS=1 \
./build/lumenfold-engine /path/to/qwen4-35b-dflash2.lumenfold \
  --served-model-name Qwen4-35B-A3B-UNCENSORED-NVFP4 \
  --host 127.0.0.1 --port 5094 --control-port 5095 \
  --vision --offload-vision \
  --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv --kv-admission ondemand \
  --max-model-len auto --max-num-seqs auto \
  --spec dflash --draft-tokens 7 --spec-adaptive \
  --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /tmp/lumenfold_kv_disk \
  --max-pending-requests 128 --enable-auto-tool-choice --thinking-retention all
```

```bash
curl -sS http://127.0.0.1:5094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-UNCENSORED-NVFP4",
    "reasoning_effort": "xhigh",
    "max_tokens": 4096,
    "messages": [{"role": "user", "content": "基于本地 5090 稳定 350+ tok/s 且支持原生 1M 上下文的前提，给出工作站调度与缓存建议。"}]
  }'
```

---

## 物理边界与架构取舍

- **硬件与平台范围**：专攻 RTX 5090（`sm_120a`）+ CUDA 13.0+ + Linux / WSL2，不支持老架构 GPU（`sm_80`/`sm_89`）、CUDA 12.x 及原生 Windows 构建。
- **桌面显存占用与 1M 容量**：原生 `1,048,576` token 纯显存驻留要求专用计算显存余量；若在 Windows 共享桌面（如 `gaming` 模式）下运行，桌面合成器会占用 1–2+ GiB 显存，可用 KV 上限随之等比例收缩。
- **分级落盘 vs. 短会话重算**：DDR5 与 NVMe 用于会话级冷 `park`/`thaw`（计算核心始终直读 VRAM）。Qwen4-35B-A3B 含 30 层 GDN 线性状态，单个会话存在 `~50 MB+` 固定序列化下限，因此 `<2K` 短会话建议直接 `DELETE` 冷重算，`8K–100K+` 长会话再使用 `park`/`thaw`。
- **NVFP4 原生 1M + 视觉常开 vs. FP8 极速 Prefill**：本引擎以适度取舍峰值 FP8 prefill 算力为代价，换取在单卡 32 GB 上同时保住视觉常开、原生 1M 纯显存池与全动态多路弹性。

---

## 开源协议与上游致谢

Lumenfold 以 **Apache License 2.0** 开源发布（见 [`LICENSE`](LICENSE)）。本项目是独立演化的社区衍生作品，源自 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，源起 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)），并适配了来自 [`jesdga95/basalt`](https://github.com/jesdga95/basalt)（MIT）、[`gpillon/ignis`](https://github.com/gpillon/ignis)（MIT）与 SGLang（Apache-2.0）的部分算子与调度组件。本项目与上述上游作者无隶属或背书关系，完整的逐文件溯源与许可证全文见 [`NOTICE`](NOTICE)。
