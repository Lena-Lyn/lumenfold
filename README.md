# Lumenfold

**Native C++20 / CUDA inference engine for NVIDIA Blackwell (`sm_120a`), Hopper (`sm_90a`), and Ada (`sm_89`) GPUs — unifying native `NVFP4` compute, zero-floor CUDA VMM `1M`-context KV residency, lossless coupled DFlash2 tree speculative decoding, always-on Vision, and an isolated HTTP control plane in a single zero-Python binary.**

English | [简体中文](README.zh-CN.md)

---

## 1. Overview & Core Differentiators

Conventional local serving forces an artificial choice: either dedicate a 32 GB GPU to one long-context chat session while system RAM and NVMe sit idle, or carve VRAM into static per-lane context slices that shrink every session's ceiling whenever concurrency rises.

Lumenfold treats a single workstation or GPU node as an elastic inference OS:

- **Native Blackwell `sm_120a` `NVFP4` Compute & KV Residency**: Executes native `NVFP4` dense and sparse-MoE projections alongside an online orthonormal `FWHT-256` Walsh-Hadamard transform into group-16 `E2M1` + `E4M3` full-attention KV caches and `FP8 E4M3FN` Query-Sparse Attention (QSA) indexing. Keeps Vision active (`--vision --offload-vision`) and full `1,048,576`-token (`1M`) native context (`YaRN=OFF`) resident in pure VRAM on a single 32 GB RTX 5090.
- **One Unified Zero-Floor Elastic CUDA VMM Pool**: `--elastic-kv --max-num-seqs auto` allocates `2 MiB` CUDA VMM granules on demand with `floor_slots = 0` across KV pages, GDN recurrent state, replay pools, and workspaces. A single process scales smoothly from `1M`-token single-stream reasoning to `32–128` concurrent lanes without static slot partitioning or server restarts, and reclaims transient VRAM cleanly at `0`-lane idle.
- **Lossless Coupled DFlash2 Tree Speculative Decoding**: Pairs a 1-layer local DFlash2 draft head with coupled tree verification and stochastic top-K draft sampling, preserving exact target token distributions at both `T = 0` and `T > 0`. Confidence-driven `SoloDraftPolicy`, Layer-35 early side-stream overlap, and concurrency-adaptive verification width maximize decode speed without degrading reasoning fidelity.
- **Full Thinking & Reasoning Fidelity**: Preserves `Thinking ON` and model-default sampling across OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages APIs, with validated `reasoning_effort` (`low`, `medium`, `xhigh`), `--thinking-retention`, and opt-in `--thinking-loop-guard` / `--thinking-answer-reserve`.
- **Mechanisms Inside, Policy Outside (`/v1/control/*`)**: Never silently evicts named `session_id` states from VRAM. Enforces strict `(priority DESC, arrival_seq ASC)` admission, exposes ground-truth VRAM/DDR5/NVMe telemetry and explicit `park`/`thaw`/`DELETE` tiering on a physically isolated `--control-port`, and provides zero-starvation in-batch VIP QoS isolation (`/v1/control/qos`).

- **Architecture & Control-Plane Guides**: [Architecture Deep Dive (EN)](docs/architecture.md) · [架构与设计哲学 (ZH)](docs/architecture.zh-CN.md) · [Control Plane Reference (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

---

## 2. Architecture Deep-Dive

```mermaid
flowchart LR
    subgraph Ingress["HTTP Ingress & Isolation"]
        API["Inference API (Port 5094): Chat / Responses / Messages"]
        CTRL["Control Plane (Port 5095): /v1/control/* & /health"]
    end

    subgraph Frontend["Frontend, Prefix Index & Admission"]
        TOK["C++20 Tokenizer & Jinja / Template Engine"]
        RADIX["2-Hit Radix Prefix Cache + BPE Boundary Anchor"]
        QOS["(priority DESC, arrival_seq ASC) + VIP QoS Isolation"]
    end

    subgraph Compute["SM120 Execution Stack (lumenfold-engine)"]
        HYB["48-Layer Trunk: 36x Gated DeltaNet + 12x QSA Full-Attn"]
        MOE["Persistent TMA NVFP4 Sparse MoE (512 Experts, Top-10 + Shared)"]
        SPEC["DFlash2 Coupled Tree Draft + Exact Verification"]
        VIS["Offloaded Vision Tower + MediaPreprocessCache"]
    end

    subgraph Memory["Zero-Floor Elastic 3-Tier Memory Fabric"]
        VRAM["GPU VRAM: CUDA VMM 2 MiB Granules (NVFP4 KV + QSA FP8 + GDN BF16)"]
        HOST["Pinned DDR5 Host Tier (HostKvPool)"]
        DISK["NVMe Disk Tier (O_DIRECT 4 KiB + xxHash64 FileKvStore)"]
    end

    API --> TOK --> RADIX --> QOS --> HYB
    VIS --> HYB
    HYB <--> MOE
    HYB <--> SPEC
    CTRL -.->|"Lock-Free Snapshots / QoS / Park & Thaw"| QOS
    QOS <-->|"Active Read/Write (VRAM Only)"| VRAM
    VRAM <-->|"Explicit park / thaw & Spill"| HOST
    HOST <-->|"Explicit park / thaw & LRU Spill"| DISK
```

### 2.1 Hybrid GDN / GQA Trunk & QSA Sparse Indexer
For `Qwen4-35B-A3B` (`qwen4exp`), Lumenfold serves a 48-layer hybrid topology with a full-attention layer every 4 layers (**36 Gated DeltaNet (GDN) linear-recurrent layers + 12 QSA full-attention layers**, `hidden = 2560`, 4-stream Hyper-Connections, and n-gram PLE embedding):

- **Fixed-Size GDN State**: The 36 GDN layers maintain constant-size BF16 recurrent and convolution states independent of sequence length `T`.
- **FWHT-256 NVFP4 KV + FP8 QSA Indexer**: On each of the 12 full-attention layers (`kv_heads = 2`, `head_dim = 256`, `page_size = 64`), K and V pass through an in-register 256-point orthonormal Walsh-Hadamard transform (`H_256`) before group-16 `E2M1` quantization with `E4M3` scales, paired with an `FP8 E4M3FN` QSA top-2048 block-sparse indexer (`48 B/token`):
  - K/V packed `E2M1` codes: `32,768 B/layer`
  - K/V group-16 `E4M3` scales: `4,096 B/layer`
  - QSA `FP8 E4M3FN` indexer plane: `3,072 B/layer`
  - **Page footprint**: `39,936 B/layer` -> **`479,232 B` (`468 KiB`) per 64-token physical page** (`7,488 B/token`), storing a full native **`1,048,576`-token (`1M`)** context in `~7.31 GiB` of VRAM.

### 2.2 Persistent TMA NVFP4 Sparse MoE
Lumenfold implements SM120 persistent `2D-TMA` grouped MoE kernels (`nvfp4_tma_prefill_moe` and `tma_w4a16` small-`T` decode) for 512 routed experts (`top_k = 10`, intermediate `640`) plus a sigmoid-gated shared expert:

- **Prefill & Decode Specialization**: Prefill pairs `2D-TMA` `gather4` weight loads, `cp.async` + `mbarrier` pipelining, `m16n8k16` SwiGLU fusion, and lock-free deterministic output combination across active experts; low-batch decode switches to wave-aligned `SmallT` kernels with coalesced `E2M1` register unpacking.
- **Bit-Deterministic Routing & Combine**: Avoids non-deterministic cross-CTA reductions in the combine epilogue so cold and warm prefix-cached evaluations remain reproducible.

### 2.3 DFlash2 Lossless Coupled Tree Speculative Decoding
- **Local Draft Head + Coupled Verification**: A 1-layer local DFlash2 drafter branches off trunk hidden representations (with Layer-35 early side-stream feature tapping) and proposes speculative draft trees using stochastic top-K sampling.
- **Exact Distribution Equivalence**: Coupled verification evaluates target probabilities across tree nodes and enforces exact target sampling equivalence (zero distribution drift across `T = 0` and `T > 0`).
- **Online Adaptive Window & CUDA Graphs**: `SoloDraftPolicy` dynamically selects verify width using draft confidence bins and per-window GPU elapsed time EMAs; unconstrained paths run inside pure-GPU CUDA Graphs with zero `cudaLaunchHostFunc` callbacks, scaling down draft width automatically at high concurrency (`--spec-adaptive`, `--spec-max-lanes`).

### 2.4 Three-Tier Prefix Cache (`VRAM <-> DDR5 <-> NVMe`)
- **2-Hit Radix Promotion & BPE Anchoring**: Prefix blocks (aligned to 64-token pages) promote on second access with `meet_held` BPE boundary anchoring, enabling zero-copy VRAM page sharing across turns and concurrent agents.
- **Explicit Session Cold Tiering**: Active compute kernels read VRAM only. DDR5 (`HostKvPool`) and `4 KiB`-aligned `O_DIRECT` + `xxHash64`-checksummed NVMe (`FileKvStore`) serve explicit session `park`/`thaw` and prefix spill. Because the 36 GDN layers carry a constant `~50+ MB` BF16 state floor per session, short `<2K`-token sessions are cheapest to `DELETE` and recompute cold, while `8K–100K+` sessions benefit substantially from `park`/`thaw`.

### 2.5 Elastic VMM & Zero-Idle Reclamation
- **Zero-Floor State & Graph Management**: `ElasticKvRegion` and `ElasticSlotPool` back KV pages, packed GDN/PLE slot pools, replay buffers, and transient workspaces with `2 MiB` VMM granules (`floor_slots = 0`). Decode batches `B >= 2` capture CUDA Graphs lazily subject to a hard free-VRAM floor.
- **Two-Tier Idle Reclamation**: On `0`-lane idle cooldown (`LUMENFOLD_IDLE_RECLAIM_SECONDS`) or VRAM pressure, the engine unmaps secondary slot lanes, releases transient replay/round pools and temporary Marlin planes/scratch, and trims the CUDA memory pool so `mapped_slot_vram_bytes` returns to `0 B`.

### 2.6 Control-Plane Isolation & In-Batch VIP QoS
- **Isolated Control Port**: `--control-port 5095` runs a dedicated 16-thread HTTP listener bypassing generation queues. Read endpoints inspect cached state snapshots without blocking active GPU batches, while synchronous mutations (`park`, `thaw`, `DELETE`, `prefix-cache/clear`, `qos`) preserve strict read-after-write consistency.
- **Zero-Starvation VIP Isolation**: Configuring `/v1/control/qos` (`vip_priority_threshold`, `isolate_vip_batch`, `background_decode_stride`, `background_prefill_chunk_cap`, `defer_background_prefill`) isolates VIP decode rounds from background batch width and bounds background prefill chunks to 64-token-aligned slices while guaranteeing continuous background progress.

---

## 3. Verified Benchmarks on RTX 5090

Measured on a single **NVIDIA GeForce RTX 5090** (32 GB GDDR7, `sm_120a`, CUDA 13.0+) running `Qwen4-35B-A3B-NVFP4` (`Qwen4-35B-A3B-UNCENSORED-NVFP4`) + `DFlash2` in one unified process (`--vision --offload-vision --kv-cache-dtype nvfp4 --elastic-kv --max-model-len auto --max-num-seqs auto --spec dflash --draft-tokens 7 --spec-adaptive`).

Reproduce the full matrix directly via [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py):

```bash
python3 bench/qa_full_matrix.py --mode all --also-readme-ref
```

### 3.1 Single-Stream Interactive & Reference Workloads

| Workload | Reasoning & Sampling Policy | Measured Result (TTFT / Decode TG) |
|---|---|---:|
| Chinese Dialogue (`top_k=20`) | Thinking ON + Default Sampling | TTFT **45.6 ms** / Decode **351.9 tok/s** (E2E 346.8 tok/s) |
| Chinese Dialogue (`top_k=0`) | Thinking ON + Default Sampling | TTFT **47.0 ms** / Decode **343.8 tok/s** (E2E 338.8 tok/s) |
| English Dialogue | Thinking ON + Default Sampling | TTFT **46.5 ms** / Decode **361.0 tok/s** (E2E 355.5 tok/s) |
| Complex Python / C++20 Coding | Thinking ON + Default Sampling | TTFT **53.0 ms** / Decode **427.9 tok/s** (E2E 424.0 tok/s) |
| Structured Markdown / JSON (`--also-readme-ref`) | Thinking OFF (`T=0.0`) | TTFT **53.5 ms** / Decode **1087.7 tok/s** (peak 1108.5 tok/s, E2E 1030.2 tok/s) |

### 3.2 Native Pure-VRAM Long Context (`cached_tokens = 0`, `YaRN = OFF`)

| Context Depth | Cold Prefill & Deep-Context Decode |
|---|---:|
| `16K` | **27,154 tok/s** Cold PP (TTFT 603.7 ms) / **679.9 tok/s** DeepTG |
| `64K` | **27,101 tok/s** Cold PP (TTFT 2,422.7 ms) / **629.2 tok/s** DeepTG |
| `131K` | **21,533 tok/s** Cold PP (TTFT 6,090.8 ms) / **512.7 tok/s** DeepTG |
| `500K` | **20,240 tok/s** Cold PP (TTFT 24.71 s) / **384.4 tok/s** DeepTG (3,203 MiB min VRAM free) |

### 3.3 Elastic Concurrency, VIP QoS & Zero-Idle Reclamation

| Scenario | Measured Throughput / Latency / VRAM Delta |
|---|---:|
| `C = 1` (Single-Stream Baseline) | Steady **367.2 tok/s** (E2E 354.4 tok/s, avg TTFT 50.5 ms, 1/1 OK) |
| `C = 8` (Concurrent Agents) | Steady **1,114.7 tok/s** (E2E 995.5 tok/s, avg TTFT 126.8 ms, 8/8 OK) |
| `C = 32` (`auto` Elastic Pool) | Steady **2,837.6 tok/s** (E2E 2,208.9 tok/s, avg TTFT 411.5 ms, 32/32 OK) |
| VIP QoS Isolation (`/v1/control/qos`) | VIP Decode 36.3 → **412.1 tok/s** (**11.36×** speedup), TTFT 106.2 → **31.6 ms** (3.36×), zero starvation |
| `0`-Lane Idle VRAM Delta (`mapped_slot_vram_bytes = 0 B`) | `mapped_slot_vram_bytes = 0 B` (`active_lanes = 0`); `-1,092.0 MiB` net free-VRAM delta (`8,427.0 → 7,335.0 MiB`, retained CUDA graphs & Marlin W8 planes) |

### 3.4 Numerical Fidelity & Reasoning Quality Gates

| Verification Gate | Measured Result |
|---|---:|
| Golden KLD Parity (`qa_full_matrix.py --mode kld`) | mean KL = **0.0565** / mean JSD = **0.0108** (241 aligned pos vs. golden FP8/BF16); warm rounds 1–4 100% bit-identical (2/5 unique across cold clear) |
| Top-1 Token Agreement vs. Golden Reference | **95.0%** Top-1 agreement / **81.6%** Top-5 coverage |
| Premise-Transfer, Redaction, Needle & Hygiene (`--mode iq`) | **17/20** total (**5/6** Based-on-A→B transfer, **2/4** redaction, **10/10** math/logic/16K&131K needle/hygiene) |

---

## 4. Quick Start

### 4.1 Prerequisites & Build

- **GPU & Driver**: NVIDIA Blackwell (`sm_120a`), Hopper (`sm_90a`), or Ada (`sm_89`); **CUDA Toolkit `>= 13.0`** (required for `sm_120a` large static shared-memory blocks).
- **System Packages (Ubuntu 24.04 / WSL2)**: `build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`, Python `>= 3.11`.

```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# Outputs build/lumenfold-engine and build/liblumenfold.so ($ORIGIN RPATH).
```

> Pass `-DLUMENFOLD_CUDA_ARCHS="89;90a;120a"` to compile multi-architecture binaries across Ada, Hopper, and Blackwell.

### 4.2 Checkpoint Conversion

Convert `Qwen4-35B-A3B` NVFP4 checkpoints paired with `RadixArk/Qwen4-35B-A3B-Dflash2` into a single `.lumenfold` artifact:

```bash
pip install -r requirements-convert.txt

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.lumenfold \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 4.3 Launch Unified Production Server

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

### 4.4 Inference & Control-Plane API Usage

#### OpenAI Chat Completions (with `reasoning_effort`, `priority`, and `session_id`)

```bash
curl -sS http://127.0.0.1:5094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "reasoning_effort": "xhigh",
    "priority": 100,
    "session_id": "planner-42",
    "max_tokens": 4096,
    "messages": [{"role": "user", "content": "Compare lock-free ring buffers and mutex queues."}]
  }'
```

OpenAI Responses (`/v1/responses`) and Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`) are served on the same inference port with native `reasoning` / `thinking` block mapping and tool-call support.

#### Control Plane: Telemetry, Session Tiering & VIP QoS (`--control-port 5095`)

```bash
# 1. Inspect live VRAM/KV/DDR5/NVMe telemetry
curl -sS http://127.0.0.1:5095/v1/control/telemetry

# 2. Park an idle session to DDR5 or NVMe, then thaw back to VRAM
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/park \
  -H "Content-Type: application/json" -d '{"target": "host"}'
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/thaw \
  -H "Content-Type: application/json" -d '{"target": "vram"}'

# 3. Enable zero-starvation VIP QoS isolation
curl -sS -X POST http://127.0.0.1:5095/v1/control/qos \
  -H "Content-Type: application/json" \
  -d '{"vip_priority_threshold": 50, "isolate_vip_batch": true, "background_decode_stride": 4, "background_prefill_chunk_cap": 256, "defer_background_prefill": true}'
```

See [docs/control-plane.md](docs/control-plane.md) for full request/response schemas across all `/v1/control/*` endpoints.

---

## 5. Architectural Comparison

| Capability | Lumenfold | vLLM | SGLang | TensorRT-LLM | llama.cpp |
|---|---|---|---|---|---|
| **Serving Runtime** | **Single native C++20 / CUDA binary** (zero Python on hot path) | Python orchestrator + CUDA/C++ workers | Python orchestrator + CUDA/C++ runtime | C++ / Python runtime + engine build step | Native C/C++ binary |
| **Native 1M Context on Single 32 GB GPU (Vision ON)** | **Yes** (`FWHT-256` `NVFP4` KV + `FP8` QSA indexer, `YaRN=OFF`) | Requires multi-GPU / FP8 offload or YaRN | Requires multi-GPU / FP8 offload or YaRN | Requires multi-GPU / FP8 engine sizing | Quantized KV (no SM120 QSA + NVFP4 MoE stack) |
| **Zero-Floor Elastic VMM Concurrency** | **`floor_slots = 0` VMM** (`1M` solo to `32–128` lanes in one process) | Static block pre-allocation at startup | Static KV pool reservation at startup | Fixed max batch/sequence engine profile | Static per-slot context slicing (`-np`) |
| **Lossless Coupled Tree Speculative Decoding** | **DFlash2 coupled tree** (exact `T=0` & `T>0` parity + `SoloDraftPolicy`) | MTP / draft / Eagle (primarily chain/batch) | Eagle / speculative tree (Python scheduler) | Draft / Eagle / Medusa | Draft / speculative (no coupled DFlash2) |
| **Isolated Control Plane & In-Batch VIP QoS** | **Dedicated `--control-port`**, explicit `park`/`thaw`, **zero-starvation VIP batch isolation** | Metrics + basic sleep/abort | Cache flush + metrics | In-flight metrics | Server slots status |
| **Wire Protocols** | OpenAI Chat + Responses + Anthropic Messages + Native Token-In | OpenAI Chat + Responses | OpenAI Chat + Native `/generate` | OpenAI (via Triton/wrapper) | OpenAI Chat + Anthropic subset |

---

## 6. Configuration & Environment Reference

### 6.1 Key CLI Flags (`lumenfold-engine`)

| Flag | Default | Description |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8000` | Inference HTTP bind address and port |
| `--control-port N` | `0` (disabled) | Physically isolated port for `/v1/control/*` and `/health` |
| `--kv-cache-dtype` | `auto` | KV format: `auto`, `bf16`, `fp8`, `fp8_e4m3`, `int8`, `nvfp4` (`qwen4exp` full-attention) |
| `--elastic-kv` / `--no-elastic-kv` | enabled when supported | On-demand `2 MiB` CUDA VMM allocation with `0`-floor idle reclamation |
| `--kv-capacity N\|auto` | `auto` | Token capacity (`auto` reserves runtime protection headroom automatically) |
| `--kv-admission reserve\|ondemand` | `ondemand` | `ondemand` admits by prompt + headroom and grows per round; `reserve` pre-commits `prompt + max_tokens` |
| `--max-model-len N\|auto` | `auto` | Maximum context length (`auto` caps single-stream context at native `1,048,576` with `YaRN=OFF`) |
| `--max-num-seqs N\|auto` | `auto` | Concurrent virtual slots (`auto` exposes `128` virtual slots with zero static VRAM slice) |
| `--spec mtp\|dflash` | disabled | Speculative decoding backend (`--draft-tokens N`, `--spec-adaptive`, `--spec-max-lanes N\|all`) |
| `--vision`, `--offload-vision` | off | Enable multimodal Vision tower; keep Vision weights offloaded when idle or under memory pressure |
| `--enable-prefix-caching` | on | Radix prefix sharing (`--prefix-cache-host-gb N`, `--prefix-cache-disk-gb N`, `--prefix-cache-disk-dir DIR`) |
| `--thinking` / `--no-thinking` | template default | Server default thinking toggle; `--preserve-thinking` retains closed-turn reasoning in prompts |
| `--thinking-retention off\|loop\|all` | `off` | Server-side RAM retention restoring prior-turn reasoning (`--thinking-retention-mb`, `--thinking-retention-ttl`) |
| `--thinking-loop-guard`, `--thinking-answer-reserve N` | off / `0` | Closes looping thoughts or reserves `min(N, budget/4)` tokens so long thoughts still emit final answers |
| `--enable-auto-tool-choice` | off | Allow `tool_choice: "auto"` (`--tool-call-parser`, `--reasoning-parser`) |

### 6.2 Key Runtime Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `LUMENFOLD_DFLASH_SAMPLED_DRAFTS` | `1` (enabled) | Stochastic top-K draft tree sampling with exact coupled verification (`0` for greedy draft walk) |
| `LUMENFOLD_DFLASH_SOLO_ADAPTIVE` | `1` (enabled) | `SoloDraftPolicy` dynamic verify-window calibration for `B = 1` (`0` pins fixed `k + 1` verify width) |
| `LUMENFOLD_QWEN4_DFLASH_TAP` | `next` | Hidden-state feature tap mode for DFlash2 (`next`, `mean`, `norm_mean`, `output_hc`, `stream0`) |
| `LUMENFOLD_SM120_TMA_PREFILL_MOE` | enabled on SM120 | Toggle SM120 persistent `2D-TMA` `W4A4` prefill MoE kernel (`0` forces fallback route) |
| `LUMENFOLD_IDLE_RECLAIM_SECONDS` | `15` | Sustained `0`-lane idle delay (seconds) before reclaiming transient VMM pools and CUDA mempool |
| `LUMENFOLD_PREFILL_TIMING` | unset | Set `1` to emit per-stage CUDA stream prefill timing breakdowns to stderr |
| `LUMENFOLD_MEM_TRACE` | unset | Set `1` to log startup weight, derived plane, and VMM pool memory footprints |

### 6.3 Verification Suites

- **Full QA Matrix** ([`bench/qa_full_matrix.py`](bench/qa_full_matrix.py)): KLD numerical parity, 5-round cold/warm prefix determinism, Thinking-ON speed & long-context sweep, concurrency scaling + `0`-lane VRAM audit, QoS isolation, and IQ/redaction/needle suites.
- **Multi-Tenant Dogfooding** ([`bench/dogfood_suite.py`](bench/dogfood_suite.py)): Mixed coding, 100K+ repo comprehension, strict JSON schemas, and multi-tenant concurrency with `park`/`thaw`.
- **Chaos & QoS Soak** ([`bench/soak_suite.py`](bench/soak_suite.py)): High-density multi-round concurrency, VIP isolation, cancellation, and zero-leak verification.

---

## License & Upstream Attribution

Lumenfold is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)). It is an independent community derivative of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, originally derived from [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), incorporating adapted MIT-licensed kernels and utilities from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis), and Apache-2.0 prefix-cache logic from SGLang. Lumenfold is not affiliated with or endorsed by any upstream organization; see [`NOTICE`](NOTICE) for complete file-level provenance and license texts.
