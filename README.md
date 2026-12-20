# Lumenfold

**Native C++20 / CUDA inference engine for NVIDIA Blackwell (`sm_120a`), Hopper (`sm_90a`), and Ada (`sm_89`) GPUs — a single zero-Python binary compiling `15` model families (2 RTX 5090 benchmarked flagships + 13 additional targets), combining native `NVFP4` compute, zero-floor `2 MiB` CUDA VMM elastic residency, `DFlash-2` / `MTP` / `DSpark` speculative decoding, offloaded Vision, FP32 directional ablation, and a physically isolated HTTP control plane.**

English | [简体中文](README.zh-CN.md) · **Commit:** `86e4f60`

- **Deep-dive docs:** [Architecture (EN)](docs/architecture.md) · [架构设计 (ZH)](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

---

## 1. What Lumenfold Is (and Is Not)

Lumenfold treats a single 32 GiB workstation GPU plus host DDR5 and NVMe as one elastic serving node — avoiding both static per-slot context slicing and Python scheduling overhead on the hot path.

- **15 compiled model families (`csrc/src/serve/targets/registry.cpp`), with two flagship models benchmarked on `86e4f60` (single RTX 5090, 32 GiB, WSL2):**
  - **`Muse-Glimmer-1.5-30B-Uncensored-NVFP4`**: 52-layer dense hybrid (`39` sliding-window `2,048` + `13` global full-attention layers, `hidden=6,656`, `intermediate=19,968`, `vocab=202,048` zero-padded to `202,112`), 5-layer `DFlash-2` drafter, offloaded Vision 1.5 tower (`MXFP8 → BF16`), and `104` bundled FP32 directional ablation vectors (`16.15 GiB` weights total; **`2,883,584` global KV tokens** auto-capacity at `234 KiB` per 64-token page — `1M` native context fits comfortably).
  - **`Qwen4-35B-A3B-UNCENSORED-NVFP4`** (`qwen4exp` target): 48-layer hybrid sparse MoE (`36` Gated DeltaNet + `12` QSA full-attention layers, `512` routed experts top-10 + shared), 1-layer local `DFlash-2` drafter, offloaded `MXFP8` Vision tower (`21.19 GiB` weights total; idle `auto` reports `kv_cap = 1,179,648` tokens at `390 KiB` per 64-token page — **NOT guaranteed `1M` end-to-end prefill on `86e4f60`/`3e9b41c`:** `998,976` tokens + `text_prefill_b1` workspace + `512 MiB` headroom exceeds `32 GiB`, whereas earlier commit `b652922` `NVFP4` with `kv_cap = 1,343,488` passed full `1,048,576`-token prefill with `1,274 MiB` free).
  - **+13 additional registered LLM/VLM families** in the same binary (`qwen3`, `qwen3_moe`, `qwen3_5`, `qwen3_5_moe`, `gemma3`, `gemma4`, `gemma4_e`, `gemma4_moe`, `llama`, `lfm2`, `glm5_next`, `spark2_5`, `inkling2` — see Section 2.1).
- **Zero-floor elastic CUDA VMM (`--elastic-kv --max-num-seqs auto`):** Maps `2 MiB` physical granules on demand (`floor_slots = 0`) so one process serves deep single-stream contexts (full `1,048,576`-token `1M`, `YaRN = OFF` on `Muse-Glimmer-1.5`; `131K` verified and idle `1.18M` pool on `Qwen4-35B-A3B` at `86e4f60`) and high-concurrency bursts without restarts or static slot partitioning.
- **Physical port isolation (`:5094` / `:5095`):** Inference endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) never share threads or queues with `/v1/control/*` telemetry, explicit `park`/`thaw`/`DELETE` tiering, or zero-starvation VIP QoS isolation (`/v1/control/qos`).
- **Editorial honesty contract:** Every benchmark row below states exact `model`, `temp`, `top_p`, `top_k`, `reasoning_effort`, `max_tokens`, `kv_dtype`, `cache=0` (`reuse=full_reset`), and sample count (`mean / median / p10 / p90 / min / max`). No synthetic `k=0` headline numbers are used; stochastic speculative-decoding variance and hardware/power differences against upstream `Basalt` runs are documented plainly.

---

## 2. Architecture

![Lumenfold Architecture](docs/assets/architecture.svg)

### Core Building Blocks (`86e4f60`)

| Layer | Implementation Details |
|---|---|
| **HTTP Ingress & Control Isolation** | `:5094` serves OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages (with Thinking ON, `reasoning_effort`, multi-call ATEM/JSON tool parsing, PNG/video vision, `priority`, and `session_id`). `:5095` (`--control-port 5095`) runs a dedicated 16-thread pool for `/v1/control/{telemetry,sessions,requests,qos,prefix-cache/clear}` and `/health` using lock-free/leaf-mutex snapshots. |
| **Prefix Cache & Admission** | 2-hit Radix prefix sharing on 64-token pages with `meet_held` BPE boundary anchoring; strict `(priority DESC, arrival_seq ASC)` admission; optional in-batch VIP QoS isolation (`isolate_vip_batch`, `background_decode_stride`, `background_prefill_chunk_cap`, `defer_background_prefill`). |
| **SM120 Kernel Suite** | `nvfp4_window_gemm_tma_kernel` (TMA Split-K W4A16 for `T ∈ [2, 16]` with fused gate+up+SwiGLU epilogue, zero dynamic workspace), `bf16_sliced_k_mma_kernel` (4-warp `cp.async` `m16n8k16` replacing 1-warp `cutlass::Kernel2`), `nvfp4_head_topk_kernel` (510-CTA persistent fused LM head + top-K with `L2::evict_first`), `nvfp4_sliced_k_mma_kernel` for target `lm_head [202112, 6656]`, and warp-specialized `D=128` `NVFP4` FlashAttention-2 prompt prefill. |
| **DFlash-2 + Adaptive Control** | 5-layer (`Muse-Glimmer-1.5`) or 1-layer (`Qwen4-35B-A3B`) `DFlash-2` drafter paired with counterfactual context-aware `AdaptiveDFlash`, parallel walk (`grid=15`, `split=1`), slot-isolated NVFP4 commit/head side-stream overlap (`LUMENFOLD_DFLASH_OVERLAP_NVFP4`), and `B == 1` confidence-gated tree verification (`LUMENFOLD_DFLASH_TREE_VERIFY=1`, `M=16`, `p0 >= 0.88`, `p1 >= 0.82`). |
| **OpenUncensored FP32 Ablation** | Optional bundled FP32 unit-norm directional vectors (`104` vectors on `Muse-Glimmer-1.5-30B-Uncensored-NVFP4`, toggleable via `--ablation-file`, `--ablation-scale`, `--no-ablation`) fused directly into 1-pass `directional_ablate_rmsnorm_add_and_norm_1pass_vec8_kernel` (`4.31 µs/call`). |
| **3-Tier Memory Fabric** | **L1 GPU VRAM:** `2 MiB` CUDA VMM elastic pages (`Muse-Glimmer-1.5`: `239,616 B` / 64-tok global page + `39` SWA rings `468.0 MiB` elastic floor; `Qwen4-35B-A3B`: `399,360 B` / 64-tok page). **L2 DDR5:** `16 GiB` pinned `HostKvPool`. **L3 NVMe:** `16 GiB` `4 KiB`-aligned `O_DIRECT` `FileKvStore` (`xxHash64` checksum, LRU). Active kernels read L1 VRAM only; **note that `FileKvStore` does not auto-hydrate the Radix index across cold process restarts.** |
| **Offloaded Vision Tower** | `--vision --offload-vision` streams vision weights on demand and caches encoded embeddings in `VisionOutputCache`, avoiding permanent idle VRAM cost between multimodal requests. `Muse-Glimmer-1.5` widens `MXFP8` vision projections to `BF16` at conversion; `Qwen4-35B-A3B` supports `--vision-fp8` (`MXFP8`). |

### 2.1 Supported Architectures — All 15 Compiled Targets (`registry.cpp`)

![Lumenfold 15-Target Model Matrix](docs/assets/model-matrix.svg)

Every target below is compiled into the single `lumenfold-engine` binary and wired into both single-GPU (`construct_target`, `registry.cpp:796-811`) and multi-GPU pipeline-parallel dispatch (`construct_pipeline_target`, `registry.cpp:1297-1313`). Capability cells reflect code directly audited under `csrc/src/serve/targets/` and `csrc/src/serve/api/targets/`.

| # | `target_key` | Accepted Arch / `model_ids` | Group | Structure (Dense vs MoE / Hybrid) | Vision | Speculative Decoding | Verified Code Notes |
|---:|---|---|---|---|---|---|---|
| 1 | **`muse_glimmer`** ★ | `muse_glimmer` (`muse-glimmer`) | Muse | **Dense** hybrid: `52L` (`39` SWA `2,048` + `13` global), gated attn out | Yes (`bind_muse_vision`, offloaded) | **DFlash-2** (`5L`, `k≤15`) | **RTX 5090 flagship #1**; `NVFP4` KV (`1M` native), FP32 ablation (`×104`), `M3-C` elastic SWA |
| 2 | **`qwen4exp`** ★ | `qwen4exp` (`qwen3.8-flash-next`, incl. `Qwen4-35B-A3B`) | Qwen | **MoE** hybrid: `48L` (`36` GDN + `12` QSA full-attn), `512E` top-`10` + shared | Yes (`has_vision`, `--vision-fp8` MXFP8) | **DFlash-2** (`1L`, `k≤15`) + **MTP** (`1L`, `k≤5`) | **RTX 5090 flagship #2**; 4-stream HC residual, n-gram PLE (`320M` rows), `YaRN` `--rope-scaling` |
| 3 | `qwen3` | `qwen3`, `qwen3_vl` (`qwen3-0.6b`) | Qwen | **Dense** full-attn GQA (`28L` default, `40K` ctx) | Yes (`qwen3_vl` via `bind_qwen3_vl_vision`) | None | Text + `Qwen3-VL` multimodal checkpoints |
| 4 | `qwen3_moe` | `qwen3_moe`, `qwen3_vl_moe` (`qwen3-moe`) | Qwen | **MoE** full-attn GQA (`48L` default), `128E` top-`8`, no shared | Yes (`qwen3_vl_moe` via `bind_qwen3_vl_vision`) | None | `30B-A3B` & `235B-A22B` geometries registered |
| 5 | `qwen3_5` | `qwen3_5` (`0.8b/2b/4b`, `3.6-27b`, `3.8-27b`) | Qwen | **Dense** hybrid: `3:1` GDN + full-attn (`24L` default, `262K` ctx) | Yes (`has_vision` optional) | **DFlash** (`k≤15`) + **MTP** (`1L`, `k≤5`) | `NVFP4`, `FP8` block, `BF16`, `GroupwiseInt` profiles |
| 6 | `qwen3_5_moe` | `qwen3_5_moe` (`qwen3.6-35b-a3b`) | Qwen | **MoE** hybrid: `3:1` GDN + full-attn (`40L`: `30` GDN + `10` full), `256E` top-`8` + shared | Yes (`has_vision` optional) | **DFlash** (`k≤15`) + **MTP** (`1L`, `k≤5`) | `35B-A3B` & `122B-A10B` registered; `YaRN` `--rope-scaling` |
| 7 | `gemma3` | `gemma3` (`gemma3-270m`) | Gemma | **Dense** hybrid: SWA `512` + global (`18L` default, `32K` ctx), GELU-gated | Yes (`bind_gemma_vision`, `gemma_vl` GGUF) | None (`--spec` refused) | 4 sandwich norms; shared package base for `muse_glimmer` |
| 8 | `gemma4` | `gemma4` (`gemma-4-12B / 31B-it`) | Gemma | **Dense** hybrid: `5:1` SWA `1,024` + global (`48L`/`60L`), dual head dim (`256`/`512`) | Yes (`bind_gemma_vision`) | None (`--spec` refused) | `262K` native ctx; `A16Only`, QK-norm `scale=1.0` |
| 9 | `gemma4_e` | `gemma4_e` (`gemma-4-E2B / E4B-it`) | Gemma | **Dense** hybrid: SWA `512` + global + per-layer inputs & KV sharing (`35L`/`42L`) | Yes (`bind_gemma_vision`) | None (`--spec` refused) | `262K` native ctx; `A16Only`; `20/35` (E2B) or `18/42` (E4B) KV-shared layers |
| 10 | `gemma4_moe` | `gemma4_moe` (`gemma-4-26B-A4B`) | Gemma | **MoE** hybrid: SWA `1,024` + global (`30L`), `128E` GELU top-`8` + parallel dense FFN | Yes (`bind_gemma_vision`, `--gemma-image-tokens`) | **DFlash** (`k≤15`) | `262K` native ctx; `A16Only`; per-expert router scale, `±30` softcap |
| 11 | `llama` | `llama` (`tinyllama-1.1b`) | Other | **Dense** full-attn GQA (`22L` default, no QK-norm, no attn gate) | No (text-only) | None | `2K` compiled default; generic artifact geometry |
| 12 | `lfm2` | `lfm2`, `lfm2_moe`, `lfm2_vl` | Other | **Dense / MoE** hybrid: short-conv (`k=3`) + full-attn (`16L`: `10` conv + `6` attn); `32/64E` top-`4` | Yes (`lfm2_vl` w/ `vision/patch_embedding`) | None | `128K` native ctx; sigmoid-bias MoE router |
| 13 | `glm5_next` | `glm5_next` (`glm5-next`, GLM-5.3-Flash) | Other | **MoE** hybrid: `45L` (`34` Kimi Delta Attn + `11` absorbed MLA NoPE), `288E` top-`8` + shared | No (text-only) | **MTP** (`k≤5`, no DFlash) | `1M` native ctx; 4-stream HC residual, pooled sparse attn, `A16Only` |
| 14 | `spark2_5` | `spark2_5` (`Spark-X2.5`) | Other | **Dense** hybrid: SWA + global attn-only (artifact-driven, FP32 residual) | No (text-only) | None | Per-type rotary metadata; attention-only layers |
| 15 | `inkling2` | `inkling2` (`inkling-2-mini`) | Other | **MoE** looped: SWA `1,024` + global (`24` physical → `48` visits), `128E` top-`8`, AttnRes | Yes (`bind_inkling_vision`) | **DSpark** (`dflash` runtime, `k≤7`) | `1M` native ctx; requires `sm_120`; `3`-pass core + decision heads |

> *Notes: Only `muse_glimmer` and `qwen4exp` are benchmarked on RTX 5090 in Section 3 below; the remaining 13 targets are verified from compiled target headers and bindings only. Separately, `lumenfold/serve/convert/` ships two dedicated embedding converters (`gemma_embedding`, `harrier`) outside these 15 LLM/VLM serving targets.*

---

## 3. Verified RTX 5090 Benchmarks — Dual Flagships (`Muse-Glimmer-1.5-30B` & `Qwen4-35B-A3B`, Commit `86e4f60`)

![RTX 5090 Dual-Flagship Comparison](docs/assets/dual-model-5090.svg)

All `86e4f60` measurements below run on one **NVIDIA GeForce RTX 5090 (32 GiB GDDR7, `sm_120a`, CUDA 13.0+)** under WSL2. Every row reports cold-prompt execution (`cache=0`, `reuse=full_reset`) with exact sampling parameters. Notice that `Muse-Glimmer-1.5` and `Qwen4-35B-A3B` concurrent/single-stream benchmarks use **different** sampling settings (`T=1.0 xhigh 512t` vs `T=0.0 struct greedy 256t`) — always read the exact sampling label next to each row rather than comparing raw numbers apples-to-oranges.

### 3.1 `Muse-Glimmer-1.5-30B-Uncensored-NVFP4` — Single-Request Decode & `n=15` `TREE_VERIFY` Audit

Binary: `/home/lena/lumenfold/build/lumenfold-engine` (`86e4f60`, `--kv-cache-dtype nvfp4 --elastic-kv --kv-admission ondemand --max-model-len auto --max-num-seqs auto --spec dflash --spec-adaptive --vision --offload-vision --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16`, `104` bundled FP32 directional vectors enabled, compiled default `LUMENFOLD_DFLASH_TREE_VERIFY=1, M=16, P1=0.82`).

**Paired `n=15` `TREE_VERIFY=1 (M=16)` vs `TREE_VERIFY=0` audit** (`conv`, `prompt=175`, `gen=1200`, `T=1.0, top_p=0.95, top_k=64, reasoning_effort=xhigh, max_tokens=1200, kv_dtype=nvfp4, cache=0`, 3 alternating blocks × 5 reps/block with clean engine restart per block):

| Metric | Mode | mean | median | std | p10 | p90 | min | max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `decode_tps` | `TREE=1` (`M=16`) | **271.81** | **266.60** | 36.73 | 227.56 | 305.38 | 223.0 | 346.6 |
| `decode_tps` | `TREE=0` | 254.41 | 242.90 | 26.23 | 226.50 | 290.76 | 219.4 | 309.1 |
| `tpr` (tok/round) | `TREE=1` (`M=16`) | **3.887** | **3.900** | 0.521 | 3.184 | 4.386 | 3.14 | 4.83 |
| `tpr` (tok/round) | `TREE=0` | 3.677 | 3.510 | 0.407 | 3.230 | 4.242 | 3.10 | 4.49 |
| `acc%` | `TREE=1` (`M=16`) | **33.78** | **35.10** | 5.52 | 27.40 | 40.22 | 26.9 | 43.3 |
| `acc%` | `TREE=0` | 31.11 | 29.50 | 4.06 | 28.14 | 37.76 | 26.2 | 40.0 |
| `ms/rnd` | `TREE=1` (`M=16`) | **14.300** | **14.276** | 0.263 | 13.993 | 14.601 | 13.906 | 14.809 |
| `ms/rnd` | `TREE=0` | 14.444 | 14.430 | 0.302 | 14.144 | 14.887 | 14.079 | 15.064 |

- **All 15 `decode_tps` runs verbatim:**
  - `TREE=1`: b0 `[223.0, 292.2, 245.1, 230.2, 346.6]` (mean `267.42`), b1 `[266.6, 303.0, 306.3, 240.5, 288.5]` (`280.98`), b2 `[262.0, 304.0, 245.7, 225.8, 297.7]` (`267.04`).
  - `TREE=0`: b0 `[258.9, 242.9, 220.9, 309.1, 219.4]` (mean `250.24`), b1 `[301.2, 240.8, 241.6, 269.0, 262.2]` (`262.96`), b2 `[234.9, 237.7, 261.7, 275.1, 240.7]` (`250.02`).
- **Plain statistical verdict (`TREE=1 − TREE=0`):** `+17.41 tok/s (+6.84%)` point estimate (Welch `t=1.494, df=25.33`, Cohen's `d=0.545`, two-sided permutation `p=0.146`, Mann-Whitney `p=0.206`), `ms/rnd -0.144 ms (-0.99%, p_perm=0.176)`. An earlier `n=3` spot-check (`317.4 tok/s`) **was upward small-sample luck** — the `n=15` mean is `271.8` (median `266.6`). `TREE=1` beat `TREE=0` in all 3 alternating blocks (`+17.18 / +18.02 / +17.02 tok/s`) with zero round-time penalty, **but does not reach `α=0.05` significance at `n=15`** because of wide `T=1.0` sampling variance (`223–347 tok/s`).

**Additional default `86e4f60` (`TREE_VERIFY=1, M=16`) single-request checks (`kv_dtype=nvfp4, cache=0, ablation ON`):**

| Workload & Exact Sampling Settings | `n` | `dec` mean | med | p10 | p90 | min | max | `tpr` mean (med) | `acc%` mean (med) | `ms/r` mean (med) | `gen` range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `struct` (`T=0.0, low, max_tokens=8192`) | 3 | **865.1** | 866.7 | 862.7 | 866.8 | 861.7 | 866.8 | 15.20 (15.20) | 96.5 (96.5) | 17.57 (17.54) | 6200–6200 |
| `conv` (`T=0.6, top_p=0.95, top_k=20, low, max_tokens=1200`) | 5 | **243.2** | 246.0 | 235.1 | 250.5 | 234.9 | 252.3 | 3.42 (3.48) | 30.5 (29.2) | 14.04 (14.03) | 917–1200 |
| `prose` (`T=0.6, top_p=0.95, top_k=20, low, max_tokens=1200`) | 5 | **167.0** | 167.6 | 163.4 | 170.5 | 162.1 | 172.1 | 2.29 (2.29) | 26.0 (25.7) | 13.70 (13.68) | 1052–1200 |
| `prose` (`T=1.0, top_p=0.95, top_k=64, xhigh, max_tokens=1200`) | 5 | **188.3** | 184.8 | 182.3 | 195.9 | 182.0 | 195.9 | 2.61 (2.55) | 25.8 (25.6) | 13.84 (13.80) | 1200–1200 |

**Honest long-context decode note (`UniformPages` fix, `LUMENFOLD_NVFP4_UNIFORM_SPLITS=1`, default ON):** Prior to this fix, `gqa_key_partition` on `sm_120a` jumped from `128` keys/partition (`<4K`) to `512` (`4K–16K`) and `2,048` (`>=16K`), collapsing the 39 `FP8_E4M3FN` SWA (`window=2,048`) layers to `1–2` active partitions past `16K` (`11.4 → 119.9 µs/call`, `+16.1 ms/round` wasted). Replacing that with balanced 64-key page splits (capped at `32` splits for SWA to keep the `1.6 µs` single-warp reducer, `sm_cap=85` for dense global layers) eliminated the cliff completely (CUPTI-13 `jp_25k`: SWA `17.82 → 1.72 ms/round`, **`10.5×`**, total `220.8 → 471.2 tok/s`):

| Workload (`T=0.0, gen=128, cache=0`) | `P` | Before (`=0`) `tok/s` (`ms/r`) | After (`=1`) `tok/s` (`ms/r`) | Speedup / Δ `ms/r` |
|---|---:|---:|---:|---:|
| `py_6K` (repetitive code) | 5,925 | 288.0 (`19.03`) | **429.5** (`16.44`) | `+49.1%` (`-2.59 ms`) |
| `py_18.7K` (repetitive code) | 17,867 | 216.7 (`26.44`) | **390.2** (`18.09`) | **`+80.1%`** (`-8.35 ms`) |
| `py_25K` (repetitive code) | 23,815 | 226.3 (`25.32`) | **408.7** (`16.22`) | **`+80.6%`** (`-9.10 ms`) |
| `py_50K` (repetitive code) | 50,165 | 187.9 (`29.16`) | **273.3** (`18.59`) | `+45.4%` (`-10.57 ms`) |
| `jp_25K` (repetitive JP) | 25,451 | 269.5 (`33.40`) | **553.2** (`18.98`) | **`+105.3%`** (`-14.42 ms`) |
| `jp_40K` (repetitive JP) | 39,671 | 270.6 (`31.04`) | **577.8** (`16.91`) | **`+113.5%`** (`-14.13 ms`) |
| `jp_hard_30K` (varied JP) | 20,588 | 201.3 (`26.28`) | **300.4** (`16.15`) | `+49.2%` (`-10.13 ms`) |
| `needle_131K` (`PASS` on both) | 92,567 | 185.5 (`30.89`) | **311.0** (`19.29`) | `+67.7%` (`-11.60 ms`) |

*Do NOT generalize short `conv` (`271.8 tok/s`) or repetitive-pattern `T=0` (`300–675 tok/s`) to all tasks: real non-repetitive prose/Japanese novel generation accepts only `~1.62–2.23 tok/round` (~`110–150 tok/s` at `15–16 ms/r`), and real non-repetitive long Python accepts `~2.27–2.93 tok/round` (~`150–195 tok/s` at `15–16 ms/r`).*

### 3.2 `Muse-Glimmer-1.5-30B` Concurrent Throughput (`C=1..32`, Single Commit `86e4f60`) vs `Basalt` Official 5090

![Concurrent Throughput Comparison](docs/assets/concurrent-throughput.svg)

`102` unique prompts — zero repeats; **`T=1.0, top_p=0.95, top_k=64, reasoning_effort=xhigh, max_tokens=512, kv_dtype=nvfp4, cache=0 (full_reset), ablation ON`**, `gen=512` on every row; `preempted = recomputed = growth_refusals = 0` on all intervals:

| Wave | `C` | `n` | `tot_tok` | `wall_s` | **E2E (tok/s)** | `reqDec_med` (min–max) | CLI TTFT `p50 / p95` | SRV TTFT `p50 / p95` | `TPOT_med` cli (srv) | `pkDec_1s` | `tpr_med` | `ms/r_med` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1` | 1 | 10 | 5,120 | 26.976 | **189.8** | 206.0 (167.2–312.3) | 93.0 / 100.8 ms | 77.0 / 83.7 ms | 4.92 ms (4.88) | 319.0 | 2.87 | 13.95 |
| `C4`* | 4 | 4 | 2,048 | 4.229 | **484.3** | 134.7 (127.2–152.0) | 582.1 / 582.8 ms* | 124.5 / 125.8 ms | 6.67 ms (7.43) | 648.9 | 2.46 | 18.23 |
| `C8` | 8 | 8 | 4,096 | 4.618 | **887.0** | 135.7 (119.2–193.6) | 220.2 / 221.5 ms | 188.0 / 189.0 ms | 7.51 ms (7.37) | 1,226.8 | 2.57 | 18.89 |
| `C16` | 16 | 16 | 8,192 | 5.007 | **1,636.0** | 135.7 (114.3–184.5) | 313.4 / 317.4 ms | 277.0 / 278.2 ms | 7.62 ms (7.37) | 2,332.6 | 2.61 | 19.15 |
| `C32w1` | 32 | 32 | 16,384 | 5.939 | **2,758.6** | 122.0 (104.4–170.0) | 580.8 / 588.6 ms | 537.0 / 540.0 ms | 8.72 ms (8.19) | **4,647.3** | 2.40 | 19.66 |
| `C32w2` | 32 | 32 | 16,384 | 5.829 | **2,810.6** | 124.0 (109.0–158.9) | 634.1 / 642.7 ms | 587.0 / 591.5 ms | 8.57 ms (8.06) | **3,839.2** | 2.42 | 19.51 |

*\*Honest `C4` note: the first-ever batched decode wave triggered a ~458 ms one-time pause between prefill finish (`SRV TTFT 124.5 ms`) and the first SSE chunk (`CLI TTFT 582.1 ms`); subsequent `C8–C32` deltas were `+32..+47 ms`.*

> **Fair comparison footnote (`Basalt` official 5090 @ 400 W):** Upstream `jesdga95/basalt` [`docs/models/museglimmer.md`](https://github.com/jesdga95/basalt) reports `tools/batch_identity.py` at **`236 / 388 / 476 / 635 / 921 / 1,276 / 1,545 tok/s`** (`C=1 / 2 / 4 / 8 / 16 / 32 / 64`, `--spec 16 --kv int8`, `256` tokens/slot; undrafted `--spec 0`: `90 / 176 / 336 / 620 / 985 / 1,277 / 1,433`). Our `86e4f60` matrix differs in three material ways disclosed plainly: **(1)** `--kv-cache-dtype nvfp4` (hybrid global NVFP4 + `FP8_E4M3FN` SWA rings) instead of `--kv int8`; **(2)** `512` completion tokens/request at explicit `T=1.0, top_p=0.95, top_k=64, reasoning_effort=xhigh` with `104` FP32 ablation vectors enabled; **(3)** WSL2 driver/power envelope vs. Basalt's 400 W official box (community 500–600 W Basalt single-stream runs hit `12.3–13.9K tok/s` at 16K prefill).

### 3.3 `Muse-Glimmer-1.5-30B` Cold Prompt Prefill Curve (`2K–128K`, `cache=0`)

![Muse-Glimmer-1.5 Cold Prompt Prefill Curve](docs/assets/prefill-curve.svg)

Exact values from `logs/opt11_truth/prefill_adapt.json` (`n=2` mean per depth, `gen=16`, `cache=0`, `reuse=full_reset`, `--kv-cache-dtype nvfp4`, `104` FP32 ablation vectors ON) vs. `Basalt` official 5090 (`basalt-bench -p --kv int8 --seed 1 @ 400 W`, mean of 2 cold runs):

| Prompt Depth | Lumenfold `srv_pp` (tok/s) | Lumenfold `cli_pp` incl. HTTP/SSE (tok/s) | Mean TTFT (ms) | `Basalt` Official 400 W `int8` (tok/s) | Ratio (`srv_pp / Basalt`) |
|---|---:|---:|---:|---:|---:|
| `2K` (`2,048`) | **11,334** (`11,512 / 11,156`) | 9,095 | 224.5 | 9,637 | **1.18×** |
| `4K` (`4,096`) | **14,562** (`14,703 / 14,422`) | 12,485 | 327.0 | 11,715 | **1.24×** |
| `8K` (`8,192`) | **15,843** (`15,855 / 15,830`) | 14,549 | 562.0 | 10,964 | **1.45×** |
| `16K` (`16,384`) | **15,850** (`15,843 / 15,857`) | 15,077 | 1,085.0 | 10,268 | **1.54×** |
| `32K` (`32,768`) | **14,451** (`14,292 / 14,610`) | 14,045 | 2,330.0 | 9,154 | **1.58×** |
| `64K` (`65,536`) | **12,206** (`12,220 / 12,193`) | 12,019 | 5,448.0 | 7,409 | **1.65×** |
| `128K` (`131,072`) | **9,238** (`9,240 / 9,235`) | 9,162 | 14,298.0 | 5,295 | **1.74×** |

### 3.4 `Muse-Glimmer-1.5-30B` Decode Round Anatomy (`CUPTI-13`: `0aa30fe → 86e4f60`)

![CUPTI-13 Decode Round Anatomy](docs/assets/round-anatomy.svg)

Measured via CUPTI-13 on `Muse-Glimmer-1.5-30B-Uncensored-NVFP4` (`ptok=175`, `gen=512`, `cache=0`, `reuse=full_reset`, steady-state rounds `n=141` on `0aa30fe` vs. `n=125` on `86e4f60`):

| Metric / Kernel | `0aa30fe` (pre-v2) | `86e4f60` (`opt11 v2`) | Delta / Effective BW |
|---|---:|---:|---:|
| Anchor→anchor round period (mean / p50) | `16.337 / 15.858 ms` | **`15.186 / 14.862 ms`** | **`-1.151 ms/r (-7.0%)`** |
| Merged GPU busy / sum of kernel times | `14.707 / 14.708 ms` | **`13.763 / 14.102 ms`** | **True overlap: `0.001 → 0.339 ms/r`** |
| `nvfp4_window_gemm` fused SwiGLU (`#1`, `94.27 µs`) | `sliced_k` + `silu_and_mul` | `3.412 + 2.040 ms/r` (`57 c/r`) | **`1,586 GB/s`** (`149.52 MB / 94.27 µs`, `88.5%` peak) |
| `nvfp4_window_gemm` `down` + `df_fc` (`#3`, `47.99 µs`) | `sliced_k` / `cutlass3x` | `1.770 + 1.056 ms/r` (`58 c/r`) | **`1,558 GB/s`** (`74.76 MB / 47.99 µs`, `86.9%` peak) |
| `nvfp4_sliced_k` target `lm_head [202112, 6656]` (`#11+#14`) | `nvfp4_sliced_k` | `0.313 + 0.143 ms/r` (`1.00 c/r`) | **`1,659 GB/s` decimal** (`756.71 MB / 456.1 µs`; `1,545 GiB/s`) |
| `nvfp4_head_topk` fused draft head (`#7`, `487.34 µs`) | `0.487 ms/r` | `0.487 ms/r` (`1.00 c/r`) | **`1,553 GB/s`** (`756.71 MB / 487.34 µs`, `86.6%` peak) |
| `bf16_sliced_k_mma` (`#13`, `10 c/r`, `16.16 µs`) | `cutlass::Kernel2` `0.376 ms/r` (`11 c/r`) | **`0.162 ms/r`** | **`2.32×` total** (`2.12×` per-call) |
| `dflash_walk_parallel` (`#17`, `grid=15`) | `0.154 ms/r` (`grid=60`, `154.35 µs`) | **`0.082 ms/r`** (`82.37 µs`) | **`1.87×`** |
| `directional_ablate_rmsnorm` 1-pass (`#8`, `103 c/r`) | `0.318 + 0.269 = 0.587 ms/r` | **`0.444 ms/r`** (`4.31 µs`) | **`1.32×`** |

Eliminated completely from the top-25 GPU kernel profile in `86e4f60`: `cutlass3x`, `w4a4_quantize`, `nvfp4_split_rows_bf16`, `silu_and_mul`, and `rmsnorm_cta_bf16x2_pdl`. (Target `lm_head` stays on `nvfp4_sliced_k` intentionally because `N=202,112 > kWgMaxOutRows=16,384`.)

### 3.5 `Qwen4-35B-A3B-UNCENSORED-NVFP4` Verification (`86e4f60`, `TREE_VERIFY=1, M=16`)

From `logs/opt11_v2/qab_v2_tree1.json` & `qab_v2_tree1.log` (`--kv-cache-dtype nvfp4 --vision --vision-fp8 --offload-vision --elastic-kv --kv-admission ondemand --max-model-len auto --max-num-seqs auto --spec dflash --spec-adaptive`):

| Suite | Exact Sampling & Input | Measured Result |
|---|---|---:|
| Single-stream `speed` | **`T=0.0 struct` (`sampler=[greedy]`), `gen=256`, `cache=0`, `thinking=on`** | **`500.62 tok/s`** · `TTFT=92.66 ms` · `accept_len=3.908` (`58.88%`) |
| Native `131K` context | `130,006` prompt tok, `T=0.0`, `gen=29`, `cache=0`, `YaRN=OFF`, needle `6EC2556428E6` | **`PP=26,630.4 tok/s`** · `TTFT=4,881.9 ms` · **`TG=330.94 tok/s`** · needle **PASS** (`4,259 MiB` free after) |
| Concurrent `C=8` | **`T=0.0 struct` (`sampler=[greedy]`), `8×256 = 2,048` tok, `max_cached_tokens=0`, `thinking=on`** | **`E2E_TG=1,600.00 tok/s`** · **`Steady_TG=2,122.43 tok/s`** · `TTFT p50=161.5 / p95=162.3 ms` |
| Vision (`3/3`) | PNG prompt, `T=0.0`, `thinking=on`, `VisionOutputCache` | Cold `TTFT=51.0 ms` (`682.3 tok/s`) · repeat `30.1 ms` (`546.8 tok/s`) / `28.4 ms` (`690.7 tok/s`) |
| Control plane (`:5095`) | `12,652`-tok `park`/`thaw` + VIP QoS (`priority>=50`, `stride=4`, `chunk_cap=256`) | Cold `486.4 ms` → host thaw **`20.9 ms`** / disk thaw **`22.4 ms`** · VIP **`49.5 ms / 474.0 tok/s`** (`bg avg 296.3 tok/s`) |

> **Honest `32 GiB` `1M` limit on `Qwen4-35B-A3B` (`86e4f60`/`3e9b41c` vs `b652922`):** With `21.19 GiB` weights resident (`free-after-weights=7.96 GiB`, `free-after-startup=6.56 GiB`), idle `auto` resolves `kv_cap = 1,179,648 tokens` (`18,432` pages × `399,360 B` = `390 KiB/page`, `runtime=7.42 GiB`, `slack=557.18 MiB`, `headroom=512.00 MiB`). **Idle `auto` `kv_cap` does NOT guarantee end-to-end `1M` prefill on `86e4f60`/`3e9b41c`:** `998,976` tokens + `text_prefill_b1` workspace + `512 MiB` headroom exceeds `32 GiB`. By contrast, earlier commit `b652922` (`NVFP4`, not re-run on `86e4f60`) had `kv_cap = 1,343,488` and passed full `1,048,576`-token end-to-end prefill (`15,730 tok/s` PP / `279.9 tok/s` TG) with `1,274 MiB` free (see [`docs/architecture.md`](docs/architecture.md)).

### 3.6 `Muse-Glimmer-1.5-30B` Mixed Chaos Storm, Dynamic Regime Shift & Cache-Exactness Audit (`86e4f60`)

Saved at `logs/readme_86e4f60/chaos_audit.{txt,json}` on the same `86e4f60` binary (`Muse-Glimmer-1.5-30B-Uncensored-NVFP4`, `--kv-cache-dtype nvfp4 --elastic-kv --kv-admission ondemand --vision --offload-vision --spec dflash --spec-adaptive --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16`, QoS default OFF):

1. **Mixed Chaos Storm** (`1× 131K` hex-needle + `8× T=1.0 xhigh 512t` + `2×` real PNG images + `4×` mid-flight client cancels @ 0.3s + `1× VIP priority=100`, single live process):
   - **`storm_wall_s=37.319 s`**, `engine_alive=True`, **`12/12` non-cancelled `HTTP 200`**, `0` crash / deadlock / OOM; `4/4` cancels exited cleanly (`aborted=True, comp=0, ~0.68 s`).
   - `131K` needle: **PASS** (`'A7F3C91E4B20D856'`, `ptok=128,183`, `CLI TTFT=37.07 s` sharing GPU with 15 concurrent jobs).
   - `VIP (priority=100)`: `HTTP 200`, `CLI TTFT=625.1 ms` (`SRV TTFT=217 ms`, `wall=20.43 s`, `comp=192`); PNG prompts `2/2` `HTTP 200` (`5.68 s` & `17.01 s` TTFT under full storm).
   - **Honest post-storm telemetry note:** After `+2 s` idle + deleting the named VIP session (without calling `prefix-cache/clear`), `active_lanes=0, queued_requests=0`, **while `kv_used_tokens=128,256` and `mapped_slot_vram_bytes=1,369,440,256` (`1.28 GiB`)** remained resident as anonymous VRAM prefix cache from the `131K` prompt (after `clear_cache("all")` + 525-tok follow-up, `kv_used_tokens=640`).
2. **Live Dynamic Regime Shift** (sequential on same process, `cache=0`):
   - `P1` `C=1 JSON T=0 low` (`3×6200t`): mean **`867.9`**, med `867.0 tok/s`, `tpr=15.10`, `ms/r=17.40`, `ttft_med=83.0 ms`
   - `P2` `C=1 CN prose T=1.0 xhigh` (`3×1024t`): mean **`157.9`**, med `156.0 tok/s`, `tpr=2.22`, `ms/r=14.08`, `ttft_med=80.0 ms`
   - `P3` `C=16 mixed T=1.0 xhigh` (`512t`): **`E2E=1,655.3`**, `dec_med=133.9`, `tpr=2.77`, `ms/r=19.09`, `ttft p50/p95=268.0/271.0 ms`
   - `P4` `C=1 JSON T=0 low recovery` (`3×6200t`): mean **`869.1`**, med `869.2 tok/s`, `tpr=15.20`, `ms/r=17.49`, `ttft_med=79.0 ms` (**full recovery**)
3. **Cache Cold-vs-Hit Byte-Exactness (`4,182t, T=0.0, low, max_tokens=128`) & `C=4` Cold ViT Singleflight Coalescing:**
   - **4/4 byte-exact match (`SHA-256 prefix cf75bb410e2f3369`, `content_exact=True, full_exact=True`):** cold (`api_cached=0, ttft=359.0 ms`), VRAM hit (`api_cached=4,160, reuse=shared_prefix, ttft=86.0 ms`), L2 DDR5 `park`/`thaw` (`200/200, thaw=506.54 ms, host_restores_delta=1, api_cached=4,182`), and L3 NVMe `park`/`thaw` (`200/200, thaw=644.68 ms, disk_restores_delta=1, api_cached=4,182`). *Caveat: `host_tier_impl.h` does **not** auto-hydrate the in-memory Radix index from `FileKvStore` across cold process restarts.*
   - **`C=4` same-image cold burst** (fresh unseen `512×512` PNG, 4 distinct questions, log field `media_cache=hits/misses/singleflight_waits`): `req 47` `0/1/0` (`2,441 ms`, `'Green'`), `req 48` **`0/0/1`** (`2,296 ms`, `'Red'`, singleflight wait coalesced onto in-flight encode), `req 49` **`1/0/0`** (`2,523 ms`, `'Blue'`), `req 50` **`1/0/0`** (`2,602 ms`, `'Yellow'`); warm follow-up `req 51`: **`media_cache=1/0/0`, `ttft=55.0 ms`** (all `gen=64` spent in reasoning, `content=''`).

### 3.7 Verbatim Terminal Capture (`Muse-Glimmer-1.5-30B`, `86e4f60`)

Copied verbatim from `logs/readme_86e4f60/terminal_capture.txt`:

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

## 4. Known Limitations & Honest Caveats

- **`Qwen4-35B-A3B` `1M` prefill limit on `32 GiB` (`86e4f60`/`3e9b41c`):** Although idle `auto` reports `kv_cap = 1,179,648` tokens (`21.19 GiB` weights), `998,976` tokens + `text_prefill_b1` workspace + `512 MiB` headroom exceeds `32 GiB` — so **`1M` end-to-end prefill is NOT guaranteed on `86e4f60`/`3e9b41c`** (earlier `b652922` `NVFP4`, `kv_cap = 1,343,488`, passed full `1M` with `1,274 MiB` free). For deep-context or multi-tenant `Qwen4` sessions on 32 GiB, use host/disk tiering or cap `--max-model-len`. By comparison, `Muse-Glimmer-1.5` (`16.15 GiB`) holds `2,883,584` global KV tokens.
- **`FileKvStore` does not persist the Radix index:** L3 NVMe (`--prefix-cache-disk-gb`) serves explicit session `park`/`thaw` and within-process spill/LRU. It **does not auto-hydrate** prefix-cache indices across cold engine restarts.
- **GDN state floor on `park`/`thaw`:** `Qwen4` carries a fixed ~50+ MiB BF16 recurrent/conv state per session across 36 GDN layers; for short `<2K`-token idle sessions, `DELETE` + cold recompute is cheaper than `park`/`thaw`.
- **`Muse-Glimmer-1.5` conversion contract:** `lumenfold.serve.convert.muse_glimmer.convert --model ...` expects clean ModelOpt `MIXED_PRECISION` safetensors (`NVFP4` MLPs with calibrated static `input_scale` + `W4A16_NVFP4` attention/embeddings/head) — there is no BF16→NVFP4 quantization fallback.
- **Sampling variance under `DFlash-2`:** Single-request `decode_tps` and `tpr` at `T=1.0 xhigh` vary substantially across prompts and random draws (see exact `n=15` `p10/p90/min/max` spread in Section 3.1).
- **WSL2 host page-locking & CUDA requirements:** Blackwell `sm_120a` kernels (`nvfp4_window_gemm`, `TMA`, `mxf4nvf4`) require **CUDA Toolkit `>= 13.0`**. Under WSL2, oversized `--prefix-cache-host-gb` or `--media-live-mib` budgets can hit Windows/WSL2 page-locked host-memory ceilings.

---

## 5. Quick Start

### 5.1 Build

- **Requirements:** NVIDIA Blackwell (`sm_120a`), Hopper (`sm_90a`), or Ada (`sm_89`); **CUDA Toolkit `>= 13.0`**; Ubuntu 24.04 / WSL2 packages: `build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`; Python `>= 3.11`.

```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# Produces build/lumenfold-engine and build/liblumenfold.so ($ORIGIN RPATH).
```

> Use `-DLUMENFOLD_CUDA_ARCHS="89;90a;120a"` for multi-architecture builds.

### 5.2 Convert Checkpoints

```bash
pip install -r requirements-convert.txt

# Muse-Glimmer-1.5-30B (+ DFlash-2 drafter + optional OpenUncensored ablation + 5-stage byte verifier)
PYTHONPATH=. python3 -m lumenfold.serve.convert.muse_glimmer.convert \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --ablation /path/to/abliteration_edit.safetensors \
  --verify \
  --out /path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold

# Qwen4-35B-A3B (+ DFlash-2 drafter)
PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2 \
  --out /path/to/Qwen4-35B-A3B-UNCENSORED-NVFP4.lumenfold
```

### 5.3 Launch Unified Server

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

# Qwen4-35B-A3B-UNCENSORED-NVFP4 (add --vision-fp8 for MXFP8 vision tower, --draft-tokens 7)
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

### 5.4 Inference & Control-Plane Requests

```bash
# Inference (:5094) — also serves /v1/responses and /v1/messages
curl -sS http://127.0.0.1:5094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-Uncensored-NVFP4",
    "reasoning_effort": "xhigh",
    "priority": 100,
    "session_id": "planner-42",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Compare lock-free ring buffers and mutex queues."}]
  }'

# Isolated control plane (:5095)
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

## 6. CLI Flags & Environment Variables (Verified in `csrc/` at `86e4f60`)

### 6.1 Key `lumenfold-engine` CLI Flags

| Flag | Purpose |
|---|---|
| `--host`, `--port`, `--control-port N` | Bind address, inference port, and physically isolated `/v1/control/*` + `/health` port (`0` disables) |
| `--kv-cache-dtype bf16\|fp8\|fp8_e4m3\|int8\|nvfp4\|auto` | KV cache format (`nvfp4` required for `1M` native pure VRAM on 32 GiB) |
| `--elastic-kv` / `--no-elastic-kv` | `2 MiB` CUDA VMM elastic pool (`--elastic-kv` is on by default when supported) |
| `--kv-capacity N\|auto`, `--kv-admission reserve\|ondemand` | Total KV token pool and admission policy (`--kv-admission-headroom N`) |
| `--max-model-len N\|auto`, `--max-num-seqs N\|auto` | Context ceiling (`auto` clamps to native `1,048,576`, `YaRN=OFF`; subject to runtime prefill workspace) and virtual concurrency lanes |
| `--spec mtp\|dflash`, `--draft-tokens N\|auto`, `--spec-adaptive`, `--spec-max-lanes N\|all` | Speculative decoding backend, draft width, counterfactual adaptive controller, and max active draft lanes |
| `--ablation-file PATH`, `--ablation-scale F`, `--no-ablation` | Load external FP32 directional ablation vectors, scale strength `s`, or disable bundled vectors |
| `--vision`, `--vision-fp8`, `--offload-vision`, `--media-cache-mib N`, `--media-live-mib N` | Vision tower enablement, `MXFP8` vision projections (`Qwen4`), dynamic offload, and media budgets |
| `--enable-prefix-caching`, `--prefix-cache-host-gb N`, `--prefix-cache-disk-gb N`, `--prefix-cache-disk-dir DIR` | Radix VRAM sharing + L2 pinned DDR5 + L3 `O_DIRECT` NVMe tiers |
| `--enable-auto-tool-choice`, `--thinking-retention off\|loop\|all`, `--thinking-loop-guard`, `--thinking-answer-reserve N` | Auto tool-call routing and reasoning-turn retention/guards |
| `--request-log-jsonl FILE`, `--log-stats-interval-ms N` | Structured request/throughput JSONL logging |

### 6.2 Key Runtime Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `LUMENFOLD_NVFP4_WINDOW_GEMM` | `1` (ON) | Blackwell TMA Split-K `nvfp4_window_gemm` for `T ∈ [2, 16]` (`0` disables) |
| `LUMENFOLD_BF16_SLICED_K` | `1` (ON) | 4-warp `bf16_sliced_k_mma_kernel` for small-`T` BF16 projections (`0` disables) |
| `LUMENFOLD_DFLASH_OVERLAP_NVFP4` | `1` (ON) | Slot-isolated side-stream overlap between DFlash-2 commit and stateless NVFP4 head (`0` disables) |
| `LUMENFOLD_DFLASH_TREE_VERIFY` | `1` (ON) | Confidence-gated `B == 1` tree verification (`0` forces path-only verify) |
| `LUMENFOLD_DFLASH_TREE_M` | `16` | Max tree verify nodes (`4..kSpeculativeTreeMaxNodes`) |
| `LUMENFOLD_DFLASH_TREE_CONF` / `LUMENFOLD_DFLASH_TREE_P1` | `0.88` / `0.82` | Root confidence and second-token gating thresholds for `B == 1` tree activation |
| `LUMENFOLD_DFLASH_SAMPLED_DRAFTS` | `1` (ON) | Stochastic top-K draft sampling (`0` switches to greedy draft selection) |
| `LUMENFOLD_DFLASH_SOLO_ADAPTIVE` | `1` (ON) | Dynamic solo verify-width policy (`0` pins `k + 1`) |

### 6.3 Verification Scripts

- [`bench/glimmer15_verify.py`](bench/glimmer15_verify.py) — end-to-end verification (`uncensored`, `speed`, `ctx` + hex needle, `concurrency`, `vision`, `channels`, `control`).
- [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) — full `Qwen4` regression matrix.
- [`bench/dogfood_suite.py`](bench/dogfood_suite.py) & [`bench/soak_suite.py`](bench/soak_suite.py) — multi-tenant `park`/`thaw`, chaos, cancellation, and VIP QoS soak tests.

---

## License & Upstream Attribution

Lumenfold is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)). It is an independent community derivative of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, originally derived from [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), incorporating Apache-2.0 extensions adapted from [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all), MIT-licensed kernels and scheduling utilities from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis), and Apache-2.0 prefix-cache logic from SGLang. Lumenfold is not affiliated with or endorsed by any upstream organization; see [`NOTICE`](NOTICE) for full file-level provenance and license texts.
