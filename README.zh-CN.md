# Lumenfold

**面向 NVIDIA Blackwell（`sm_120a`）、Hopper（`sm_90a`）与 Ada（`sm_89`）GPU 的原生 C++20 / CUDA 推理引擎——零 Python 热路径单二进制文件，内置 `15` 个编译模型家族（2 个 RTX 5090 实测主力模型 + 13 个注册架构目标），统一集成原生 `NVFP4` 算子、零保底 `2 MiB` CUDA VMM 弹性显存池、`DFlash-2` / `MTP` / `DSpark` 投机解码、按需卸载视觉塔、FP32 定向消融与物理隔离 HTTP 控制面。**

[English](README.md) | 简体中文 · **Commit:** `86e4f60`

- **深度文档索引：** [架构设计（中文）](docs/architecture.zh-CN.md) · [Architecture (EN)](docs/architecture.md) · [控制面 API 手册（中文）](docs/control-plane.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md)

---

## 1. 定位与边界

Lumenfold 将单张 32 GiB 工作站显卡与主机 DDR5、NVMe 视为单一弹性推理节点，在热路径上消除 Python 调度开销与启动期静态槽位上下文切分。

- **已编译注册 `15` 个模型家族（`csrc/src/serve/targets/registry.cpp`），Commit `86e4f60` 双主力模型完成 RTX 5090 实测（32 GiB，WSL2）：**
  - **`Muse-Glimmer-1.5-30B-Uncensored-NVFP4`**：52 层稠密混合架构（`39` 层 `2,048` 滑动窗口 + `13` 层全局全注意力，`hidden=6,656`，`intermediate=19,968`，词表 `202,048` 零填充对齐至 `202,112`），5 层 `DFlash-2` 草稿模型，可卸载 Vision 1.5 视觉塔（`MXFP8 → BF16`），内置 `104` 个 FP32 定向消融向量（权重总计 `16.15 GiB`；`auto` 模式下全局 KV 容量达 **`2,883,584` token**，每 64-token 页 `234 KiB`，原生 `1M` 余量充裕）。
  - **`Qwen4-35B-A3B-UNCENSORED-NVFP4`**（`qwen4exp` 目标）：48 层稀疏 MoE 混合架构（`36` 层 Gated DeltaNet + `12` 层 QSA 全注意力，`512` 选 `10` 路由专家 + 共享专家），1 层局部 `DFlash-2` 草稿头，可卸载 `MXFP8` 视觉塔（权重总计 `21.19 GiB`；空闲 `auto` 报告 `kv_cap = 1,179,648` token，每 64-token 页 `390 KiB`——**但并不保证 `86e4f60`/`3e9b41c` 下端到端 `1M` 预填充可通过**：`998,976` token + `text_prefill_b1` 工作区 + `512 MiB` 保护余量已超过 `32 GiB`；而早期 `b652922` `NVFP4`（`kv_cap = 1,343,488`）曾以 `1,274 MiB` 剩余显存完整通过 `1,048,576`-token 预填充）。
  - **其余 13 个同二进制注册 LLM/VLM 家族**：`qwen3`、`qwen3_moe`、`qwen3_5`、`qwen3_5_moe`、`gemma3`、`gemma4`、`gemma4_e`、`gemma4_moe`、`llama`、`lfm2`、`glm5_next`、`spark2_5`、`inkling2`（完整矩阵见 2.1 节）。
- **零保底弹性 CUDA VMM（`--elastic-kv --max-num-seqs auto`）：** 按需映射 `2 MiB` 物理颗粒（`floor_slots = 0`），同一进程无需重启即可在超长单路上下文（`Muse-Glimmer-1.5` 原生 `1,048,576` token / `YaRN = OFF`；`Qwen4-35B-A3B` 在 `86e4f60` 下实测 `131K` 通过、空闲池 `1.18M`）与多路并发间动态伸缩。
- **物理端口隔离（`:5094` / `:5095`）：** 推理端口（`/v1/chat/completions`、`/v1/responses`、`/v1/messages`）与控制面端口（`/v1/control/*` 遥测、显式 `park`/`thaw`/`DELETE`、零饿死 VIP QoS）彻底隔离线程池与调度队列。
- **诚实基准原则：** 下文每一行数据均明确标注 `model`、`temp`、`top_p`、`top_k`、`reasoning_effort`、`max_tokens`、`kv_dtype`、`cache=0`（`reuse=full_reset`）及样本量（`mean / median / p10 / p90 / min / max`）。不使用任何 `k=0` 作为头条指标，如实披露随机投机波动以及与上游 `Basalt` 对比时的功率/精度/长度差异。

---

## 2. 架构总览

![Lumenfold Architecture](docs/assets/architecture.svg)

### 核心组件（`86e4f60`）

| 层次 | 实现细节 |
|---|---|
| **HTTP 接入与端口隔离** | `:5094` 提供 OpenAI Chat Completions、OpenAI Responses 与 Anthropic Messages（完整保留 Thinking ON、`reasoning_effort`、多调用 ATEM/JSON 工具解析、PNG/视频多模态、`priority` 与 `session_id`）。`:5095`（`--control-port 5095`）独立运行 16 线程池，以无锁/叶锁快照响应 `/v1/control/{telemetry,sessions,requests,qos,prefix-cache/clear}` 与 `/health`。 |
| **前缀缓存与准入控制** | 64-token 页级 2-Hit Radix 共享前缀与 `meet_held` BPE 边界锚定；严格 `(priority DESC, arrival_seq ASC)` 准入排序；支持零饿死批内 VIP QoS 隔离（`isolate_vip_batch`、`background_decode_stride`、`background_prefill_chunk_cap`、`defer_background_prefill`）。 |
| **SM120 算子栈** | `nvfp4_window_gemm_tma_kernel`（针对 `T ∈ [2, 16]` 的 TMA Split-K W4A16，融合 gate+up+SwiGLU epilogue，零动态工作区）、`bf16_sliced_k_mma_kernel`（4-warp `cp.async` `m16n8k16` 替代单 warp `cutlass::Kernel2`）、`nvfp4_head_topk_kernel`（510-CTA 持久化融合 LM Head + Top-K，启用 `L2::evict_first`）、目标 `lm_head [202112, 6656]` 走 `nvfp4_sliced_k_mma_kernel`，以及 Warp-Specialized `D=128` `NVFP4` FlashAttention-2 预填充内核。 |
| **DFlash-2 与自适应控制** | 5 层（`Muse-Glimmer-1.5`）或 1 层（`Qwen4-35B-A3B`）`DFlash-2` 草稿模型，配合反事实上下文感知 `AdaptiveDFlash`、并行游走（`grid=15`，`split=1`）、槽位隔离的 NVFP4 提交/Head 旁路流重叠（`LUMENFOLD_DFLASH_OVERLAP_NVFP4`）及 `B == 1` 置信度门控树形验证（`LUMENFOLD_DFLASH_TREE_VERIFY=1`，`M=16`，`p0 >= 0.88`，`p1 >= 0.82`）。 |
| **OpenUncensored FP32 消融** | 支持内置或外挂 FP32 单位方向向量（`Muse-Glimmer-1.5-30B-Uncensored-NVFP4` 内置 `104` 个向量，可通过 `--ablation-file`、`--ablation-scale`、`--no-ablation` 控制），直接融合入单遍 `directional_ablate_rmsnorm_add_and_norm_1pass_vec8_kernel`（`4.31 µs/call`）。 |
| **三级弹性内存矩阵** | **L1 GPU VRAM：** `2 MiB` CUDA VMM 弹性页（`Muse-Glimmer-1.5`：全局页 `239,616 B` + `39` 层 SWA 环 `468.0 MiB` 弹性保底；`Qwen4-35B-A3B`：页 `399,360 B`）。**L2 DDR5：** `16 GiB` 锁页 `HostKvPool`。**L3 NVMe：** `16 GiB` `4 KiB` 对齐 `O_DIRECT` `FileKvStore`（`xxHash64` 校验与 LRU）。计算内核仅直读 L1 VRAM；**需注意 `FileKvStore` 不会在进程冷重启后自动重建/回灌 Radix 索引。** |
| **按需卸载视觉塔** | `--vision --offload-vision` 仅在编码瞬间按需流式加载视觉权重，并将图像特征缓存在 `VisionOutputCache` 中，避免请求间隔期永久占用显存。`Muse-Glimmer-1.5` 在转换期将视觉 `MXFP8` 无损扩宽至 `BF16`；`Qwen4-35B-A3B` 支持 `--vision-fp8`（`MXFP8`）。 |

### 2.1 支持架构矩阵——全部 15 个编译注册目标（`registry.cpp`）

![Lumenfold 15-Target Model Matrix](docs/assets/model-matrix.svg)

下表全部 15 个目标均编入同一个 `lumenfold-engine` 单二进制文件，同时接入单卡调度（`construct_target`，`registry.cpp:796-811`）与多卡流水线调度（`construct_pipeline_target`，`registry.cpp:1297-1313`）。每一格能力均直接核对于 `csrc/src/serve/targets/` 与 `csrc/src/serve/api/targets/` 源码。

| # | `target_key` | 接受架构 / `model_ids` | 家族 | 结构（Dense vs MoE / 混合注意力） | 视觉 | 投机解码 | 源码核实备注 |
|---:|---|---|---|---|---|---|---|
| 1 | **`muse_glimmer`** ★ | `muse_glimmer`（`muse-glimmer`） | Muse | **Dense** 混合：`52L`（`39` SWA `2,048` + `13` 全局），门控注意力输出 | 支持（`bind_muse_vision`，可卸载） | **DFlash-2**（`5L`，`k≤15`） | **RTX 5090 主力 #1**；`NVFP4` KV（原生 `1M`）、FP32 消融（`×104`）、`M3-C` 弹性 SWA |
| 2 | **`qwen4exp`** ★ | `qwen4exp`（`qwen3.8-flash-next`，含 `Qwen4-35B-A3B`） | Qwen | **MoE** 混合：`48L`（`36` GDN + `12` QSA 全注意力），`512E` 选 `10` + 共享 | 支持（`has_vision`，`--vision-fp8` MXFP8） | **DFlash-2**（`1L`，`k≤15`）+ **MTP**（`1L`，`k≤5`） | **RTX 5090 主力 #2**；4 流超连接残差、n-gram PLE（`320M` 行）、`YaRN` `--rope-scaling` |
| 3 | `qwen3` | `qwen3`、`qwen3_vl`（`qwen3-0.6b`） | Qwen | **Dense** 全注意力 GQA（默认 `28L`，`40K`） | 支持（`qwen3_vl`，`bind_qwen3_vl_vision`） | 无 | 纯文本 + `Qwen3-VL` 多模态权重 |
| 4 | `qwen3_moe` | `qwen3_moe`、`qwen3_vl_moe`（`qwen3-moe`） | Qwen | **MoE** 全注意力 GQA（默认 `48L`），`128E` 选 `8`，无共享专家 | 支持（`qwen3_vl_moe`，`bind_qwen3_vl_vision`） | 无 | 已注册 `30B-A3B` 与 `235B-A22B` 几何 |
| 5 | `qwen3_5` | `qwen3_5`（`0.8b/2b/4b`、`3.6-27b`、`3.8-27b`） | Qwen | **Dense** 混合：`3:1` GDN + 全注意力（默认 `24L`，`262K`） | 支持（`has_vision` 可选） | **DFlash**（`k≤15`）+ **MTP**（`1L`，`k≤5`） | 支持 `NVFP4`、`FP8` 块、`BF16`、`GroupwiseInt` |
| 6 | `qwen3_5_moe` | `qwen3_5_moe`（`qwen3.6-35b-a3b`） | Qwen | **MoE** 混合：`3:1` GDN + 全注意力（`40L`：`30` GDN + `10` 全局），`256E` 选 `8` + 共享 | 支持（`has_vision` 可选） | **DFlash**（`k≤15`）+ **MTP**（`1L`，`k≤5`） | 已注册 `35B-A3B` 与 `122B-A10B`；支持 `YaRN` |
| 7 | `gemma3` | `gemma3`（`gemma3-270m`） | Gemma | **Dense** 混合：SWA `512` + 全局（默认 `18L`，`32K`），GELU 门控 | 支持（`bind_gemma_vision`，`gemma_vl` GGUF） | 无（拒绝 `--spec`） | 4 处 sandwich norm；`muse_glimmer` 复用其包基类 |
| 8 | `gemma4` | `gemma4`（`gemma-4-12B / 31B-it`） | Gemma | **Dense** 混合：`5:1` SWA `1,024` + 全局（`48L`/`60L`），双头维（`256`/`512`） | 支持（`bind_gemma_vision`） | 无（拒绝 `--spec`） | 原生 `262K`；`A16Only`，QK-norm `scale=1.0` |
| 9 | `gemma4_e` | `gemma4_e`（`gemma-4-E2B / E4B-it`） | Gemma | **Dense** 混合：SWA `512` + 全局 + 逐层输入与 KV 共享（`35L`/`42L`） | 支持（`bind_gemma_vision`） | 无（拒绝 `--spec`） | 原生 `262K`；`A16Only`；E2B 共享 `20/35`、E4B 共享 `18/42` 层 KV |
| 10 | `gemma4_moe` | `gemma4_moe`（`gemma-4-26B-A4B`） | Gemma | **MoE** 混合：SWA `1,024` + 全局（`30L`），`128E` GELU 选 `8` + 并行稠密 FFN | 支持（`bind_gemma_vision`，`--gemma-image-tokens`） | **DFlash**（`k≤15`） | 原生 `262K`；`A16Only`；逐专家路由缩放、`±30` softcap |
| 11 | `llama` | `llama`（`tinyllama-1.1b`） | 其他 | **Dense** 全注意力 GQA（默认 `22L`，无 QK-norm、无门控） | 不支持（纯文本） | 无 | 编译默认 `2K`；通用权重几何 |
| 12 | `lfm2` | `lfm2`、`lfm2_moe`、`lfm2_vl` | 其他 | **Dense / MoE** 混合：短卷积（`k=3`）+ 全注意力（`16L`：`10` 卷积 + `6` 注意力）；`32/64E` 选 `4` | 支持（`lfm2_vl`，含 `vision/patch_embedding`） | 无 | 原生 `128K`；MoE 采用 sigmoid-bias 路由 |
| 13 | `glm5_next` | `glm5_next`（`glm5-next`，GLM-5.3-Flash） | 其他 | **MoE** 混合：`45L`（`34` Kimi Delta Attn + `11` 吸收型 MLA NoPE），`288E` 选 `8` + 共享 | 不支持（纯文本） | **MTP**（`k≤5`，无 DFlash） | 原生 `1M`；4 流超连接残差、池化稀疏注意力、`A16Only` |
| 14 | `spark2_5` | `spark2_5`（`Spark-X2.5`） | 其他 | **Dense** 混合：SWA + 全局纯注意力（权重声明几何，FP32 残差） | 不支持（纯文本） | 无 | 按注意力类型配置旋转元数据 |
| 15 | `inkling2` | `inkling2`（`inkling-2-mini`） | 其他 | **MoE** 循环：SWA `1,024` + 全局（`24` 物理层 → `48` 次访问），`128E` 选 `8`，AttnRes | 支持（`bind_inkling_vision`） | **DSpark**（复用 `dflash` 运行时，`k≤7`） | 原生 `1M`；需 `sm_120`；3 遍循环核 + 决策头 |

> *说明：第 3 节仅对 `muse_glimmer` 与 `qwen4exp` 给出 RTX 5090 实测基准，其余 13 个目标均仅依据目标头文件与绑定代码核实。此外，`lumenfold/serve/convert/` 另提供 2 个独立嵌入模型转换器（`gemma_embedding`、`harrier`），不计入上述 15 个 LLM/VLM 服务目标。*

---

## 3. RTX 5090 单卡实测基准——双主力模型（`Muse-Glimmer-1.5-30B` 与 `Qwen4-35B-A3B`，Commit `86e4f60`）

![RTX 5090 Dual-Flagship Comparison](docs/assets/dual-model-5090.svg)

所有 `86e4f60` 数据均采集自同一张 **NVIDIA GeForce RTX 5090（32 GiB GDDR7，`sm_120a`，CUDA 13.0+）**（WSL2 环境）。全部条目均为冷提示词（`cache=0`，`reuse=full_reset`），并标注完整采样参数。请注意 `Muse-Glimmer-1.5` 与 `Qwen4-35B-A3B` 的并发/单路基准采用了**不同采样设定**（`T=1.0 xhigh 512t` 对比 `T=0.0 struct greedy 256t`）——对比前请务必核对每行采样标签，避免跨设定误读。

### 3.1 `Muse-Glimmer-1.5-30B-Uncensored-NVFP4` 单路解码与 `n=15` `TREE_VERIFY` 审计

二进制：`/home/lena/lumenfold/build/lumenfold-engine`（`86e4f60`，`--kv-cache-dtype nvfp4 --elastic-kv --kv-admission ondemand --max-model-len auto --max-num-seqs auto --spec dflash --spec-adaptive --vision --offload-vision --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16`，内置 `104` 个 FP32 定向消融向量启用；源码默认 `LUMENFOLD_DFLASH_TREE_VERIFY=1, M=16, P1=0.82`）。

**成对 `n=15` `TREE_VERIFY=1 (M=16)` 对比 `TREE_VERIFY=0` 审计**（`conv`，`prompt=175`，`gen=1200`，`T=1.0, top_p=0.95, top_k=64, reasoning_effort=xhigh, max_tokens=1200, kv_dtype=nvfp4, cache=0`，3 组交替区组 × 每组 5 次重复，每区组干净重启进程）：

| 指标 | 模式 | mean | median | std | p10 | p90 | min | max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `decode_tps` | `TREE=1`（`M=16`） | **271.81** | **266.60** | 36.73 | 227.56 | 305.38 | 223.0 | 346.6 |
| `decode_tps` | `TREE=0` | 254.41 | 242.90 | 26.23 | 226.50 | 290.76 | 219.4 | 309.1 |
| `tpr`（tok/round） | `TREE=1`（`M=16`） | **3.887** | **3.900** | 0.521 | 3.184 | 4.386 | 3.14 | 4.83 |
| `tpr`（tok/round） | `TREE=0` | 3.677 | 3.510 | 0.407 | 3.230 | 4.242 | 3.10 | 4.49 |
| `acc%` | `TREE=1`（`M=16`） | **33.78** | **35.10** | 5.52 | 27.40 | 40.22 | 26.9 | 43.3 |
| `acc%` | `TREE=0` | 31.11 | 29.50 | 4.06 | 28.14 | 37.76 | 26.2 | 40.0 |
| `ms/rnd` | `TREE=1`（`M=16`） | **14.300** | **14.276** | 0.263 | 13.993 | 14.601 | 13.906 | 14.809 |
| `ms/rnd` | `TREE=0` | 14.444 | 14.430 | 0.302 | 14.144 | 14.887 | 14.079 | 15.064 |

- **全部 15 次 `decode_tps` 原始结果：**
  - `TREE=1`：b0 `[223.0, 292.2, 245.1, 230.2, 346.6]`（均值 `267.42`），b1 `[266.6, 303.0, 306.3, 240.5, 288.5]`（`280.98`），b2 `[262.0, 304.0, 245.7, 225.8, 297.7]`（`267.04`）。
  - `TREE=0`：b0 `[258.9, 242.9, 220.9, 309.1, 219.4]`（均值 `250.24`），b1 `[301.2, 240.8, 241.6, 269.0, 262.2]`（`262.96`），b2 `[234.9, 237.7, 261.7, 275.1, 240.7]`（`250.02`）。
- **坦诚统计结论（`TREE=1 − TREE=0`）：** 点估计 **`+17.41 tok/s (+6.84%)`**（Welch `t=1.494, df=25.33`，Cohen's `d=0.545`，双侧置换检验 `p=0.146`，Mann-Whitney `p=0.206`），轮耗时 `-0.144 ms (-0.99%, p_perm=0.176)`。此前 `n=3` 抽样得到的 `317.4 tok/s` **属于小样本向上波动**——真实 `n=15` 均值为 `271.8`（中位数 `266.6`）。`TREE=1` 在 3/3 交替区组均小幅领先（`+17.18 / +18.02 / +17.02 tok/s`）且无轮次耗时惩罚，**但在 `n=15` 样本下受 `T=1.0` 随机方差（`223–347 tok/s`）影响尚未达到 `α=0.05` 统计显著**。

**其他默认 `86e4f60`（`TREE_VERIFY=1, M=16`）单路复核（`kv_dtype=nvfp4, cache=0, ablation ON`）：**

| 负载与完整采样参数 | `n` | `dec` mean | med | p10 | p90 | min | max | `tpr` mean (med) | `acc%` mean (med) | `ms/r` mean (med) | `gen` 区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `struct`（`T=0.0, low, max_tokens=8192`） | 3 | **865.1** | 866.7 | 862.7 | 866.8 | 861.7 | 866.8 | 15.20 (15.20) | 96.5 (96.5) | 17.57 (17.54) | 6200–6200 |
| `conv`（`T=0.6, top_p=0.95, top_k=20, low, max_tokens=1200`） | 5 | **243.2** | 246.0 | 235.1 | 250.5 | 234.9 | 252.3 | 3.42 (3.48) | 30.5 (29.2) | 14.04 (14.03) | 917–1200 |
| `prose`（`T=0.6, top_p=0.95, top_k=20, low, max_tokens=1200`） | 5 | **167.0** | 167.6 | 163.4 | 170.5 | 162.1 | 172.1 | 2.29 (2.29) | 26.0 (25.7) | 13.70 (13.68) | 1052–1200 |
| `prose`（`T=1.0, top_p=0.95, top_k=64, xhigh, max_tokens=1200`） | 5 | **188.3** | 184.8 | 182.3 | 195.9 | 182.0 | 195.9 | 2.61 (2.55) | 25.8 (25.6) | 13.84 (13.80) | 1200–1200 |

**长上下文解码真实表现与 `UniformPages` 修复（`LUMENFOLD_NVFP4_UNIFORM_SPLITS=1`，默认开启）：** 修复前 `gqa_key_partition` 在 `sm_120a` 上从 `128` keys/分区（`<4K`）跳到 `512`（`4K–16K`）和 `2,048`（`>=16K`），导致 39 层 `FP8_E4M3FN` SWA（`window=2,048`）过 `16K` 后只剩 `1–2` 个分区活跃（`11.4 → 119.9 µs/次`，凭空多耗 `+16.1 ms/轮`）。改为 64-key 页均匀分片（SWA 上限 `32` splits 保住 `1.6 µs` 单 warp reducer，全局稠密层上限 `sm_cap=85`）后该台阶彻底消失（CUPTI-13 `jp_25k`：SWA `17.82 → 1.72 ms/轮`，**`10.5×`**，整轮 `220.8 → 471.2 tok/s`）：

| 负载（`T=0.0, gen=128, cache=0`） | `P` | 修复前 (`=0`) `tok/s` (`ms/r`) | 修复后 (`=1`) `tok/s` (`ms/r`) | 提升 / Δ `ms/r` |
|---|---:|---:|---:|---:|
| `py_6K`（重复模式代码） | 5,925 | 288.0 (`19.03`) | **429.5** (`16.44`) | `+49.1%` (`-2.59 ms`) |
| `py_18.7K`（重复模式代码） | 17,867 | 216.7 (`26.44`) | **390.2** (`18.09`) | **`+80.1%`** (`-8.35 ms`) |
| `py_25K`（重复模式代码） | 23,815 | 226.3 (`25.32`) | **408.7** (`16.22`) | **`+80.6%`** (`-9.10 ms`) |
| `py_50K`（重复模式代码） | 50,165 | 187.9 (`29.16`) | **273.3** (`18.59`) | `+45.4%` (`-10.57 ms`) |
| `jp_25K`（重复日语） | 25,451 | 269.5 (`33.40`) | **553.2** (`18.98`) | **`+105.3%`** (`-14.42 ms`) |
| `jp_40K`（重复日语） | 39,671 | 270.6 (`31.04`) | **577.8** (`16.91`) | **`+113.5%`** (`-14.13 ms`) |
| `jp_hard_30K`（变数字日语） | 20,588 | 201.3 (`26.28`) | **300.4** (`16.15`) | `+49.2%` (`-10.13 ms`) |
| `needle_131K`（双侧均 `PASS`） | 92,567 | 185.5 (`30.89`) | **311.0** (`19.29`) | `+67.7%` (`-11.60 ms`) |

*请勿把短对话 `conv`（`271.8 tok/s`）或重复文本 `T=0`（`300–675 tok/s`）泛化到所有场景：真实非重复日语长小说续写接受率约 `1.62–2.23 tok/round`（按 `15–16 ms/r` 算约 **`110–150 tok/s`**），真实非重复长 Python 代码约 `2.27–2.93 tok/round`（约 **`150–195 tok/s`**）。*

### 3.2 `Muse-Glimmer-1.5-30B` 单一 Commit `86e4f60` 并发吞吐（`C=1..32`）对比 `Basalt` 官方 5090

![Concurrent Throughput Comparison](docs/assets/concurrent-throughput.svg)

`102` 条唯一异构提示词——零重复；**`T=1.0, top_p=0.95, top_k=64, reasoning_effort=xhigh, max_tokens=512, kv_dtype=nvfp4, cache=0 (full_reset), ablation ON`**，每行均实测 `gen=512`，全部周期 `preempted = recomputed = growth_refusals = 0`：

| 波次 | `C` | `n` | `tot_tok` | `wall_s` | **E2E (tok/s)** | `reqDec_med`（min–max） | CLI TTFT `p50 / p95` | SRV TTFT `p50 / p95` | `TPOT_med` cli (srv) | `pkDec_1s` | `tpr_med` | `ms/r_med` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1` | 1 | 10 | 5,120 | 26.976 | **189.8** | 206.0（167.2–312.3） | 93.0 / 100.8 ms | 77.0 / 83.7 ms | 4.92 ms (4.88) | 319.0 | 2.87 | 13.95 |
| `C4`* | 4 | 4 | 2,048 | 4.229 | **484.3** | 134.7（127.2–152.0） | 582.1 / 582.8 ms* | 124.5 / 125.8 ms | 6.67 ms (7.43) | 648.9 | 2.46 | 18.23 |
| `C8` | 8 | 8 | 4,096 | 4.618 | **887.0** | 135.7（119.2–193.6） | 220.2 / 221.5 ms | 188.0 / 189.0 ms | 7.51 ms (7.37) | 1,226.8 | 2.57 | 18.89 |
| `C16` | 16 | 16 | 8,192 | 5.007 | **1,636.0** | 135.7（114.3–184.5） | 313.4 / 317.4 ms | 277.0 / 278.2 ms | 7.62 ms (7.37) | 2,332.6 | 2.61 | 19.15 |
| `C32w1` | 32 | 32 | 16,384 | 5.939 | **2,758.6** | 122.0（104.4–170.0） | 580.8 / 588.6 ms | 537.0 / 540.0 ms | 8.72 ms (8.19) | **4,647.3** | 2.40 | 19.66 |
| `C32w2` | 32 | 32 | 16,384 | 5.829 | **2,810.6** | 124.0（109.0–158.9） | 634.1 / 642.7 ms | 587.0 / 591.5 ms | 8.57 ms (8.06) | **3,839.2** | 2.42 | 19.51 |

*\*`C4` 坦诚备注：进程首次触发批处理解码波次时，预填充完成（`SRV TTFT 124.5 ms`）至首个 SSE 分块输出（`CLI TTFT 582.1 ms`）之间出现一次约 `~458 ms` 的一次性停顿；后续 `C8–C32` 差值仅为 `+32..+47 ms`。*

> **公平对比说明（`Basalt` 官方 5090 @ 400 W）：** 上游 `jesdga95/basalt` [`docs/models/museglimmer.md`](https://github.com/jesdga95/basalt) 公布的 `tools/batch_identity.py` 并发数据为 **`236 / 388 / 476 / 635 / 921 / 1,276 / 1,545 tok/s`**（`C=1 / 2 / 4 / 8 / 16 / 32 / 64`，`--spec 16 --kv int8`，每槽位 `256` token；关闭投机 `--spec 0` 为 `90 / 176 / 336 / 620 / 985 / 1,277 / 1,433`）。本项目 `86e4f60` 矩阵存在三点客观差异：**（1）** 使用 `--kv-cache-dtype nvfp4`（全局 NVFP4 + SWA 环 `FP8_E4M3FN`）而非 `--kv int8`；**（2）** 每请求生成 `512` token，显式启用 `T=1.0, top_p=0.95, top_k=64, reasoning_effort=xhigh` 及 `104` 个 FP32 消融向量；**（3）** WSL2 驱动/功耗包络不同于 Basalt 官方 400 W 裸机（社区 500–600 W Basalt 单路跑分在 16K prefill 可达 `12.3–13.9K tok/s`）。

### 3.3 `Muse-Glimmer-1.5-30B` 冷提示词 Prefill 曲线（`2K–128K`，`cache=0`）

![Muse-Glimmer-1.5 Cold Prompt Prefill Curve](docs/assets/prefill-curve.svg)

原始数据源自 `logs/opt11_truth/prefill_adapt.json`（每深度 `n=2` 均值，`gen=16`，`cache=0`，`reuse=full_reset`，`--kv-cache-dtype nvfp4`，`104` 个 FP32 消融向量开启），对比 `Basalt` 官方 5090（`basalt-bench -p --kv int8 --seed 1 @ 400 W`，2 次冷启动均值）：

| 提示词深度 | Lumenfold `srv_pp` (tok/s) | Lumenfold `cli_pp`（含 HTTP/SSE） | 平均 TTFT (ms) | `Basalt` 官方 400 W `int8` (tok/s) | 倍数（`srv_pp / Basalt`） |
|---|---:|---:|---:|---:|---:|
| `2K` (`2,048`) | **11,334**（`11,512 / 11,156`） | 9,095 | 224.5 | 9,637 | **1.18×** |
| `4K` (`4,096`) | **14,562**（`14,703 / 14,422`） | 12,485 | 327.0 | 11,715 | **1.24×** |
| `8K` (`8,192`) | **15,843**（`15,855 / 15,830`） | 14,549 | 562.0 | 10,964 | **1.45×** |
| `16K` (`16,384`) | **15,850**（`15,843 / 15,857`） | 15,077 | 1,085.0 | 10,268 | **1.54×** |
| `32K` (`32,768`) | **14,451**（`14,292 / 14,610`） | 14,045 | 2,330.0 | 9,154 | **1.58×** |
| `64K` (`65,536`) | **12,206**（`12,220 / 12,193`） | 12,019 | 5,448.0 | 7,409 | **1.65×** |
| `128K` (`131,072`) | **9,238**（`9,240 / 9,235`） | 9,162 | 14,298.0 | 5,295 | **1.74×** |

### 3.4 `Muse-Glimmer-1.5-30B` 解码轮次解剖（`CUPTI-13`：`0aa30fe → 86e4f60`）

![CUPTI-13 Decode Round Anatomy](docs/assets/round-anatomy.svg)

`Muse-Glimmer-1.5-30B-Uncensored-NVFP4` CUPTI-13 实测（`ptok=175`，`gen=512`，`cache=0`，`reuse=full_reset`，稳态轮次 `0aa30fe` `n=141` 对比 `86e4f60` `n=125`）：

| 指标 / 内核 | `0aa30fe`（优化前） | `86e4f60`（`opt11 v2`） | 变化 / 有效带宽 |
|---|---:|---:|---:|
| Anchor→anchor 轮周期（均值 / p50） | `16.337 / 15.858 ms` | **`15.186 / 14.862 ms`** | **`-1.151 ms/r (-7.0%)`** |
| 合并 GPU 忙碌 / 内核时长总和 | `14.707 / 14.708 ms` | **`13.763 / 14.102 ms`** | **真实重叠：`0.001 → 0.339 ms/r`** |
| `nvfp4_window_gemm` 融合 SwiGLU（`#1`，`94.27 µs`） | `sliced_k` + `silu_and_mul` | `3.412 + 2.040 ms/r`（`57 c/r`） | **`1,586 GB/s`**（`149.52 MB / 94.27 µs`，峰值 `88.5%`） |
| `nvfp4_window_gemm` `down` + `df_fc`（`#3`，`47.99 µs`） | `sliced_k` / `cutlass3x` | `1.770 + 1.056 ms/r`（`58 c/r`） | **`1,558 GB/s`**（`74.76 MB / 47.99 µs`，峰值 `86.9%`） |
| `nvfp4_sliced_k` 目标 `lm_head [202112, 6656]`（`#11+#14`） | `nvfp4_sliced_k` | `0.313 + 0.143 ms/r`（`1.00 c/r`） | **`1,659 GB/s` 十进制**（`756.71 MB / 456.1 µs`；`1,545 GiB/s`） |
| `nvfp4_head_topk` 融合草稿头（`#7`，`487.34 µs`） | `0.487 ms/r` | `0.487 ms/r`（`1.00 c/r`） | **`1,553 GB/s`**（`756.71 MB / 487.34 µs`，峰值 `86.6%`） |
| `bf16_sliced_k_mma`（`#13`，`10 c/r`，`16.16 µs`） | `cutlass::Kernel2` `0.376 ms/r`（`11 c/r`） | **`0.162 ms/r`** | **总量 `2.32×`**（单次 `2.12×`） |
| `dflash_walk_parallel`（`#17`，`grid=15`） | `0.154 ms/r`（`grid=60`，`154.35 µs`） | **`0.082 ms/r`**（`82.37 µs`） | **`1.87×`** |
| `directional_ablate_rmsnorm` 单遍融合（`#8`，`103 c/r`） | `0.318 + 0.269 = 0.587 ms/r` | **`0.444 ms/r`**（`4.31 µs`） | **`1.32×`** |

`86e4f60` 已从 GPU Top-25 内核中彻底清除：`cutlass3x`、`w4a4_quantize`、`nvfp4_split_rows_bf16`、`silu_and_mul` 与 `rmsnorm_cta_bf16x2_pdl`（目标 `lm_head` 因 `N=202,112 > kWgMaxOutRows=16,384` 有意保留在 `nvfp4_sliced_k`）。

### 3.5 `Qwen4-35B-A3B-UNCENSORED-NVFP4` 实测验证（`86e4f60`，`TREE_VERIFY=1, M=16`）

源自 `logs/opt11_v2/qab_v2_tree1.json` 与 `qab_v2_tree1.log`（`--kv-cache-dtype nvfp4 --vision --vision-fp8 --offload-vision --elastic-kv --kv-admission ondemand --max-model-len auto --max-num-seqs auto --spec dflash --spec-adaptive`）：

| 验证项 | 明确采样与输入配置 | 实测结果 |
|---|---|---:|
| 单路 `speed` | **`T=0.0 struct`（`sampler=[greedy]`），`gen=256`，`cache=0`，`thinking=on`** | **`500.62 tok/s`** · `TTFT=92.66 ms` · `accept_len=3.908`（`58.88%`） |
| 原生 `131K` 长文 | `130,006` 提示词 token，`T=0.0`，`gen=29`，`cache=0`，`YaRN=OFF`，针 `6EC2556428E6` | **`PP=26,630.4 tok/s`** · `TTFT=4,881.9 ms` · **`TG=330.94 tok/s`** · 检索 **PASS**（结束后剩余 `4,259 MiB`） |
| 并发 `C=8` | **`T=0.0 struct`（`sampler=[greedy]`），`8×256 = 2,048` token，`max_cached_tokens=0`，`thinking=on`** | **`E2E_TG=1,600.00 tok/s`** · **`Steady_TG=2,122.43 tok/s`** · `TTFT p50=161.5 / p95=162.3 ms` |
| 视觉（`3/3`） | PNG 图片输入，`T=0.0`，`thinking=on`，`VisionOutputCache` | 冷 `TTFT=51.0 ms`（`682.3 tok/s`）· 重复 `30.1 ms`（`546.8 tok/s`）/ `28.4 ms`（`690.7 tok/s`） |
| 控制面（`:5095`） | `12,652`-token `park`/`thaw` + VIP QoS（`priority>=50`，`stride=4`，`chunk_cap=256`） | 冷 `486.4 ms` → 内存恢复 **`20.9 ms`** / 磁盘恢复 **`22.4 ms`** · VIP **`49.5 ms / 474.0 tok/s`**（`bg avg 296.3 tok/s`） |

> **`Qwen4-35B-A3B` 的 `32 GiB` 物理 `1M` 诚实边界（`86e4f60`/`3e9b41c` 对比 `b652922`）：** `Qwen4` 常驻权重为 `21.19 GiB`（加载后剩余 `7.96 GiB`，启动后剩余 `6.56 GiB`），空闲 `auto` 自动解析出 `kv_cap = 1,179,648 tokens`（`18,432` 页 × `399,360 B` = `390 KiB/页`，`runtime=7.42 GiB`，`slack=557.18 MiB`，`headroom=512.00 MiB`）。**但空闲 `auto` `kv_cap` 并不等于 `86e4f60`/`3e9b41c` 下保证可跑完端到端 `1M` 预填充**：`998,976` token + `text_prefill_b1` 工作区 + `512 MiB` 保护余量已超过 `32 GiB`。相比之下，早期提交 `b652922`（`NVFP4`，未在 `86e4f60` 上重跑）的 `kv_cap = 1,343,488`，完整通过了 `1,048,576`-token 端到端预填充（`15,730 tok/s` PP / `279.9 tok/s` TG，剩余 `1,274 MiB`，见 [`docs/architecture.zh-CN.md`](docs/architecture.zh-CN.md)）。

### 3.6 `Muse-Glimmer-1.5-30B` 混合混沌压测、动态负载切换与缓存字节一致性审计（`86e4f60`）

原始记录位于 `logs/readme_86e4f60/chaos_audit.{txt,json}`，同一 `86e4f60` 二进制（`Muse-Glimmer-1.5-30B-Uncensored-NVFP4`，`--kv-cache-dtype nvfp4 --elastic-kv --kv-admission ondemand --vision --offload-vision --spec dflash --spec-adaptive --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16`，QoS 默认关闭）：

1. **混合混沌风暴**（单进程并发：`1× 131K` 十六进制针 + `8× T=1.0 xhigh 512t` + `2×` 真实 PNG 图片 + `4×` 0.3s 中途取消 + `1× VIP priority=100`）：
   - **`storm_wall_s=37.319 s`**，`engine_alive=True`，**`12/12` 非取消请求 `HTTP 200`**，`0` 崩溃/死锁/OOM；`4/4` 取消请求干净退出（`aborted=True, comp=0, ~0.68 s`）。
   - `131K` 长文针：**PASS**（`'A7F3C91E4B20D856'`，`ptok=128,183`，与 15 个并发任务共享 GPU 时 `CLI TTFT=37.07 s`）。
   - `VIP (priority=100)`：`HTTP 200`，`CLI TTFT=625.1 ms`（`SRV TTFT=217 ms`，`wall=20.43 s`，`comp=192`）；PNG 请求 `2/2` `HTTP 200`（满载风暴下 TTFT `5.68 s` / `17.01 s`）。
   - **坦诚空闲遥测备注：** 风暴结束 `+2 s` 并删除具名 VIP 会话后（未调用 `prefix-cache/clear`），`active_lanes=0, queued_requests=0`，**但 `kv_used_tokens=128,256`、`mapped_slot_vram_bytes=1,369,440,256`（`1.28 GiB`）**仍保留为 `131K` 提示词的匿名 VRAM 前缀缓存（执行 `clear_cache("all")` 并运行 525-tok 跟进请求后 `kv_used_tokens=640`）。
2. **在线动态负载切换**（同一进程顺序执行，`cache=0`）：
   - `P1` `C=1 JSON T=0 low`（`3×6200t`）：均值 **`867.9`**，中位 `867.0 tok/s`，`tpr=15.10`，`ms/r=17.40`，`ttft_med=83.0 ms`
   - `P2` `C=1 CN prose T=1.0 xhigh`（`3×1024t`）：均值 **`157.9`**，中位 `156.0 tok/s`，`tpr=2.22`，`ms/r=14.08`，`ttft_med=80.0 ms`
   - `P3` `C=16 mixed T=1.0 xhigh`（`512t`）：**`E2E=1,655.3`**，`dec_med=133.9`，`tpr=2.77`，`ms/r=19.09`，`ttft p50/p95=268.0/271.0 ms`
   - `P4` `C=1 JSON T=0 low` 恢复（`3×6200t`）：均值 **`869.1`**，中位 `869.2 tok/s`，`tpr=15.20`，`ms/r=17.49`，`ttft_med=79.0 ms`（**完整恢复**）
3. **缓存冷/热字节级一致性（`4,182t, T=0.0, low, max_tokens=128`）与 `C=4` 冷 ViT 单飞合并：**
   - **4/4 字节完全一致（`SHA-256 前缀 cf75bb410e2f3369`，`content_exact=True, full_exact=True`）：** 冷启动（`api_cached=0, ttft=359.0 ms`）、VRAM 前缀命中（`api_cached=4,160, reuse=shared_prefix, ttft=86.0 ms`）、L2 DDR5 `park`/`thaw`（`200/200, thaw=506.54 ms, host_restores_delta=1, api_cached=4,182`）及 L3 NVMe `park`/`thaw`（`200/200, thaw=644.68 ms, disk_restores_delta=1, api_cached=4,182`）。*边界说明：`host_tier_impl.h` **不会**在进程冷重启后自动从 `FileKvStore` 回灌内存 Radix 索引。*
   - **`C=4` 同图冷突发**（全新未见 `512×512` PNG，4 个不同问题，日志字段 `media_cache=hits/misses/singleflight_waits`）：`req 47` `0/1/0`（`2,441 ms`，`'Green'`）、`req 48` **`0/0/1`**（`2,296 ms`，`'Red'`，单飞等待合并到在飞编码）、`req 49` **`1/0/0`**（`2,523 ms`，`'Blue'`）、`req 50` **`1/0/0`**（`2,602 ms`，`'Yellow'`）；热跟进 `req 51`：**`media_cache=1/0/0`，`ttft=55.0 ms`**（`gen=64` 全部用于推理，故 `content=''`）。

### 3.7 原始终端输出摘录（`Muse-Glimmer-1.5-30B`，`86e4f60`）

逐字节复制自 `logs/readme_86e4f60/terminal_capture.txt`：

```text
=== 1. nvidia-smi (idle before & after) ===
name, memory.used [MiB], memory.total [MiB], utilization.gpu [%], temperature.gpu, power.draw [W], driver_version
NVIDIA GeForce RTX 5090, 533 MiB, 32607 MiB, 0 %, 34.00, 66.35 W, 621.47
--- after ---
name, memory.used [MiB], memory.total [MiB], utilization.gpu [%], temperature.gpu, power.draw [W], driver_version
NVIDIA GeForce RTX 5090, 533 MiB, 32607 MiB, 0 %, 50.80, 76.60 W, 621.47

=== 2. Startup: model loaded + KV capacity auto (srv_default_tree1_b0.log) ===
ablation: enabled 104 bundled FP32 directional vectors (scale=1)
kv-window: elastic (M3-C): granule 128 pages, floor 384 pages (468.0 MiB), lane charge 67 window pages = 358 main pages of 239616 bytes
host prefix cache: 16.0 GiB page-locked for GPU 0 in 1.7 s (3.7 MiB blocks, process pool 16.0 GiB)
disk prefix cache: 16.0 GiB at /home/lena/lumenfold/spill/kv_disk (O_DIRECT=on, xxHash64, LRU)
[2026-12-20 16:40:37.014] [info] lumenfold-engine: model loaded in 13.5928 s
[2026-12-20 16:40:37.014] [info] lumenfold-engine: KV capacity auto resolved=2883584 tokens pages=45056/2142976 runtime=11.53 GiB free-after-weights=12.10 GiB free-after-startup=10.82 GiB headroom=512.00 MiB slack=583.32 MiB graphs=74.00 MiB/256.00 MiB turn-checkpoints=128x0.00 MiB media-workers=16 media-cache=2.00 GiB media-live=8.00 GiB
[2026-12-20 16:40:37.693] [info] lumenfold-engine: listening on http://127.0.0.1:5094 (control: http://127.0.0.1:5095) (model id: Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold, auth: disabled, thinking retention: all 512 MiB, TTL 21600 s)

=== 3. Live :5095/v1/control/telemetry JSON ===
{"active_lanes":0,"disk_capacity_bytes":17179869184,"disk_enabled":true,"disk_entries":8,"disk_restores":0,"disk_spills":0,"disk_used_bytes":365150208,"host_capacity_bytes":17179508736,"host_enabled":true,"host_entries":0,"host_offloads":0,"host_restores":0,"host_used_bytes":0,"kv_capacity_tokens":2883584,"kv_free_tokens":2883584,"kv_page_size":64,"kv_used_tokens":0,"mapped_slot_vram_bytes":0,"max_model_len":1048576,"max_num_seqs":128,"max_num_seqs_auto":true,"queued_requests":0,"rope_scaling_factor":1.0,"virtual_slot_capacity":128,"vram_free_bytes":12095324160,"vram_total_bytes":34162343936,"yarn_enabled":false}

=== 4. Five individual C=1 done finish= lines (512-tok matrix, cache=0) ===
[2026-12-20 16:42:41.303] [info] lumenfold-engine: [req 20] done finish=output_limit prompt=191 gen=512 cache=0 reuse=full_reset ttft=80ms prefill=5345.6tok/s decode=167.2tok/s wall=3.19s speculative=dflash 2.30tok/round (21.3%)
[2026-12-20 16:42:44.378] [info] lumenfold-engine: [req 21] done finish=output_limit prompt=207 gen=512 cache=0 reuse=full_reset ttft=77ms prefill=5926.8tok/s decode=180.9tok/s wall=2.94s speculative=dflash 2.50tok/round (24.1%)
[2026-12-20 16:42:47.478] [info] lumenfold-engine: [req 22] done finish=output_limit prompt=192 gen=512 cache=0 reuse=full_reset ttft=75ms prefill=4621.9tok/s decode=179.4tok/s wall=2.96s speculative=dflash 2.46tok/round (24.2%)
[2026-12-20 16:42:49.882] [info] lumenfold-engine: [req 23] done finish=output_limit prompt=192 gen=512 cache=0 reuse=full_reset ttft=75ms prefill=5399.1tok/s decode=235.3tok/s wall=2.27s speculative=dflash 3.29tok/round (28.8%)
[2026-12-20 16:42:52.812] [info] lumenfold-engine: [req 24] done finish=output_limit prompt=197 gen=512 cache=0 reuse=full_reset ttft=82ms prefill=5502.7tok/s decode=190.5tok/s wall=2.81s speculative=dflash 2.64tok/round (23.4%)

=== 5. Four C=32 throughput interval=1.000s lines (preempted=0 recomputed=0 growth_refusals=0) ===
[2026-12-20 16:43:26.755] [info] lumenfold-engine: throughput interval=1.000s prefill=0.0tok/s decode=4647.3tok/s running=32 prefilling=0 decode_ready=32 waiting=0 avg_decode_batch=32.00 kv_entitled=26.0% kv_in_use=0.4% preempted=0 recomputed=0 preempted_waiting=0 growth_refusals=0
[2026-12-20 16:43:27.755] [info] lumenfold-engine: throughput interval=1.000s prefill=0.0tok/s decode=3620.4tok/s running=32 prefilling=0 decode_ready=32 waiting=0 avg_decode_batch=32.00 kv_entitled=26.0% kv_in_use=0.5% preempted=0 recomputed=0 preempted_waiting=0 growth_refusals=0
[2026-12-20 16:43:34.757] [info] lumenfold-engine: throughput interval=1.000s prefill=0.0tok/s decode=3839.2tok/s running=32 prefilling=0 decode_ready=32 waiting=0 avg_decode_batch=32.00 kv_entitled=26.0% kv_in_use=0.5% preempted=0 recomputed=0 preempted_waiting=0 growth_refusals=0
[2026-12-20 16:43:36.757] [info] lumenfold-engine: throughput interval=1.000s prefill=0.0tok/s decode=3599.4tok/s running=31 prefilling=0 decode_ready=31 waiting=0 avg_decode_batch=32.00 kv_entitled=26.1% kv_in_use=0.7% preempted=0 recomputed=0 preempted_waiting=0 growth_refusals=0
```

---

## 4. 已知局限与客观边界

- **`Qwen4-35B-A3B` 单卡 `32 GiB` `1M` 预填充限制（`86e4f60`/`3e9b41c`）：** 尽管空闲 `auto` 报告 `kv_cap = 1,179,648` token（`21.19 GiB` 权重），但 `998,976` token + `text_prefill_b1` 工作区 + `512 MiB` 保护余量已超过 `32 GiB`——因此在 `86e4f60`/`3e9b41c` 下**不保证端到端 `1M` 预填充**（早期 `b652922` `NVFP4` 的 `kv_cap = 1,343,488`，曾余 `1,274 MiB` 通过完整 `1M`）。多路深上下文 `Qwen4` 会话需搭配主机/磁盘换出或适当调小 `--max-model-len`；相比之下 `Muse-Glimmer-1.5`（`16.15 GiB`）拥有 `2,883,584` 全局 KV token。
- **`FileKvStore` 不跨冷重启自动回灌索引：** L3 NVMe（`--prefix-cache-disk-gb`）仅承担进程内显式 `park`/`thaw` 与溢出缓存，**进程冷重启后不会自动重建 Radix 前缀索引**。
- **GDN 混合架构 `park`/`thaw` 固定底噪：** `Qwen4` 的 36 层 GDN 每会话带约 ~50+ MiB BF16 固定循环态开销；`<2K` 短空闲会话直接 `DELETE` 后冷重算成本更低。
- **`Muse-Glimmer-1.5` 转换前提：** `lumenfold.serve.convert.muse_glimmer.convert --model ...` 严格要求标准 ModelOpt `MIXED_PRECISION` safetensors（包含静态校准 `input_scale` 的 `NVFP4` MLP 与 `W4A16_NVFP4` 注意力/嵌入/词头），不提供 BF16→NVFP4 量化回退。
- **`DFlash-2` 随机采样方差：** `T=1.0 xhigh` 下单请求 `decode_tps` 与 `tpr` 随提示词与采样轨迹存在显著波动（具体 `n=15` `p10/p90/min/max` 分布见 3.1 节）。
- **WSL2 锁页内存与 CUDA 版本门槛：** Blackwell `sm_120a` 内核（`nvfp4_window_gemm`、`TMA`、`mxf4nvf4`）必须使用 **CUDA Toolkit `>= 13.0`**；WSL2 环境下若 `--prefix-cache-host-gb` 或 `--media-live-mib` 配置过大可能触及锁页主机内存上限。

---

## 5. 快速开始

### 5.1 编译依赖与构建

- **环境要求：** NVIDIA Blackwell（`sm_120a`）、Hopper（`sm_90a`）或 Ada（`sm_89`）；**CUDA Toolkit `>= 13.0`**；Ubuntu 24.04 / WSL2 系统包：`build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`；Python `>= 3.11`。

```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# 产出 build/lumenfold-engine 与 build/liblumenfold.so（内置 $ORIGIN RPATH）。
```

> 多代显卡通用构建请使用 `-DLUMENFOLD_CUDA_ARCHS="89;90a;120a"`。

### 5.2 模型转换

```bash
pip install -r requirements-convert.txt

# Muse-Glimmer-1.5-30B（含 DFlash-2 草稿模型 + 可选 OpenUncensored 消融 + 5 阶段字节级校验）
PYTHONPATH=. python3 -m lumenfold.serve.convert.muse_glimmer.convert \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --ablation /path/to/abliteration_edit.safetensors \
  --verify \
  --out /path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold

# Qwen4-35B-A3B（含 DFlash-2 草稿模型）
PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2 \
  --out /path/to/Qwen4-35B-A3B-UNCENSORED-NVFP4.lumenfold
```

### 5.3 启动统一服务

```bash
# Muse-Glimmer-1.5-30B-Uncensored-NVFP4
./build/lumenfold-engine /path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold \
  --served-model-name Muse-Glimmer-1.5-30B-Uncensored-NVFP4 \
  --host 127.0.0.1 --port 5094 --control-port 5095 \
  --vision --offload-vision \
  --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv --kv-admission ondemand \
  --max-model-len auto --max-num-seqs auto \
  --spec dflash --draft-tokens auto --spec-adaptive \
  --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /tmp/lumenfold_kv_disk \
  --max-pending-requests 128 --enable-auto-tool-choice --thinking-retention all

# Qwen4-35B-A3B-UNCENSORED-NVFP4（启用 --vision-fp8 与 --draft-tokens 7）
./build/lumenfold-engine /path/to/Qwen4-35B-A3B-UNCENSORED-NVFP4.lumenfold \
  --served-model-name Qwen4-35B-A3B-UNCENSORED-NVFP4 \
  --host 127.0.0.1 --port 5094 --control-port 5095 \
  --vision --vision-fp8 --offload-vision \
  --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv --kv-admission ondemand \
  --max-model-len auto --max-num-seqs auto \
  --spec dflash --draft-tokens 7 --spec-adaptive \
  --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /tmp/lumenfold_kv_disk \
  --max-pending-requests 128 --enable-auto-tool-choice --thinking-retention all
```

### 5.4 推理与控制面调用

```bash
# 推理端口 (:5094) — 同时兼容 /v1/responses 与 /v1/messages
curl -sS http://127.0.0.1:5094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-Uncensored-NVFP4",
    "reasoning_effort": "xhigh",
    "priority": 100,
    "session_id": "planner-42",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "请对比无锁环形队列与互斥锁队列在多核竞争下的工程权衡。"}]
  }'

# 独立控制面 (:5095)
curl -sS http://127.0.0.1:5095/v1/control/telemetry
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/park \
  -H "Content-Type: application/json" -d '{"target": "host"}'
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/thaw \
  -H "Content-Type: application/json" -d '{"target": "vram"}'
curl -sS -X POST http://127.0.0.1:5095/v1/control/qos \
  -H "Content-Type: application/json" \
  -d '{"vip_priority_threshold": 50, "isolate_vip_batch": true, "background_decode_stride": 4, "background_prefill_chunk_cap": 256, "defer_background_prefill": true}'
```

---

## 6. 参数与环境变量参考（核对于 `86e4f60` 源码）

### 6.1 核心命令行参数（`lumenfold-engine`）

| 参数 | 用途 |
|---|---|
| `--host`、`--port`、`--control-port N` | 监听地址、推理端口以及物理隔离的 `/v1/control/*` + `/health` 控制端口（`0` 关闭） |
| `--kv-cache-dtype bf16\|fp8\|fp8_e4m3\|int8\|nvfp4\|auto` | KV 存储精度（32 GiB 单卡原生 `1M` 纯显存需使用 `nvfp4`） |
| `--elastic-kv` / `--no-elastic-kv` | `2 MiB` CUDA VMM 弹性池（硬件支持时默认开启） |
| `--kv-capacity N\|auto`、`--kv-admission reserve\|ondemand` | KV Token 总容量与准入策略（支持 `--kv-admission-headroom N`） |
| `--max-model-len N\|auto`、`--max-num-seqs N\|auto` | 最大上下文（`auto` 钳位至原生 `1,048,576`，`YaRN=OFF`，实际可用长度受运行时预填充工作区约束）与虚拟并发槽位数 |
| `--spec mtp\|dflash`、`--draft-tokens N\|auto`、`--spec-adaptive`、`--spec-max-lanes N\|all` | 投机解码后端、草稿宽度、反事实自适应控制器与最大并发草稿路数 |
| `--ablation-file PATH`、`--ablation-scale F`、`--no-ablation` | 加载外置 FP32 定向消融向量、调整强度系数 `s` 或禁用内置向量 |
| `--vision`、`--vision-fp8`、`--offload-vision`、`--media-cache-mib N`、`--media-live-mib N` | 视觉塔开关、`MXFP8` 视觉权重（`Qwen4`）、动态卸载与媒体预算 |
| `--enable-prefix-caching`、`--prefix-cache-host-gb N`、`--prefix-cache-disk-gb N`、`--prefix-cache-disk-dir DIR` | Radix VRAM 共享及 L2 锁页 DDR5 / L3 `O_DIRECT` NVMe 分层预算 |
| `--enable-auto-tool-choice`、`--thinking-retention off\|loop\|all`、`--thinking-loop-guard`、`--thinking-answer-reserve N` | 自动工具调用路由及思考历史保留/熔断保护 |
| `--request-log-jsonl FILE`、`--log-stats-interval-ms N` | 结构化请求与吞吐周期 JSONL 日志 |

### 6.2 关键运行时环境变量

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `LUMENFOLD_NVFP4_WINDOW_GEMM` | `1`（开） | `T ∈ [2, 16]` Blackwell TMA Split-K `nvfp4_window_gemm`（`0` 关闭） |
| `LUMENFOLD_BF16_SLICED_K` | `1`（开） | 小 `T` BF16 4-warp `bf16_sliced_k_mma_kernel`（`0` 关闭） |
| `LUMENFOLD_DFLASH_OVERLAP_NVFP4` | `1`（开） | DFlash-2 提交与无状态 NVFP4 Head 的槽位隔离旁路流重叠（`0` 关闭） |
| `LUMENFOLD_DFLASH_TREE_VERIFY` | `1`（开） | `B == 1` 置信度门控树形验证（`0` 强制回退路径验证） |
| `LUMENFOLD_DFLASH_TREE_M` | `16` | 树形验证最大节点数（`4..kSpeculativeTreeMaxNodes`） |
| `LUMENFOLD_DFLASH_TREE_CONF` / `LUMENFOLD_DFLASH_TREE_P1` | `0.88` / `0.82` | `B == 1` 树形验证根置信度与次位 token 门控阈值 |
| `LUMENFOLD_DFLASH_SAMPLED_DRAFTS` | `1`（开） | 随机 Top-K 草稿采样（`0` 切换为贪心草稿） |
| `LUMENFOLD_DFLASH_SOLO_ADAPTIVE` | `1`（开） | 单路动态验证宽度策略（`0` 固定 `k + 1`） |

### 6.3 自动化验证脚本

- [`bench/glimmer15_verify.py`](bench/glimmer15_verify.py)——端到端验证套件（`uncensored`、`speed`、`ctx` + 十六进制针、`concurrency`、`vision`、`channels`、`control`）。
- [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py)——`Qwen4` 全矩阵回归脚本。
- [`bench/dogfood_suite.py`](bench/dogfood_suite.py) 与 [`bench/soak_suite.py`](bench/soak_suite.py)——多租户 `park`/`thaw`、混沌、取消与 VIP QoS 长稳压测。

---

## 开源协议与上游致谢

Lumenfold 基于 **Apache License, Version 2.0** 开源（详见 [`LICENSE`](LICENSE)）。本项目是独立演化的社区衍生引擎，源自 [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate)（Apache-2.0，源起 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)），并适配了来自 [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)（Apache-2.0）、[`jesdga95/basalt`](https://github.com/jesdga95/basalt)（MIT）、[`gpillon/ignis`](https://github.com/gpillon/ignis)（MIT）与 SGLang（Apache-2.0）的部分内核与调度组件。本项目与上述上游组织无隶属或背书关系，完整逐文件溯源与许可证全文见 [`NOTICE`](NOTICE)。
