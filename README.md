# Lumenfold

*Turn a single 32 GB RTX 5090 into a Cloud-orchestrated, 1M-context concurrent worker pool.*

**Lumenfold** is a specialized C++/CUDA serving engine built for **NVIDIA Blackwell (RTX 5090, SM120)** and **Qwen4 (`qwen4exp`) hybrid-attention MoE models** (`Qwen4-35B-A3B-NVFP4` paired with `RadixArk/Qwen4-35B-A3B-Dflash2`).

Instead of stripping `<think>` reasoning, locking `temperature=0`, slicing slots statically with `-np`, or streaming layers over PCIe to chase single-stream micro-benchmarks, **Lumenfold targets real distributed desktop productivity**: serving **1 to 16 dynamic concurrent agent lanes** behind a Cloud SOTA orchestrator, with **1M pure-VRAM context** and full multimodal / reasoning / stochastic sampling intact.

- **Essays & Design Philosophy:** [Why Lumenfold Exists: Beyond Single-Stream Benchmarks (EN)](docs/architecture.md) · [为什么做 Lumenfold：架构思想与设计取舍（中文）](docs/architecture.zh-CN.md)

![Beyond Single-Stream Benchmarks: Cloud SOTA + Local 5090 Worker Pool](docs/assets/distributed-worker-pool.svg)

> **Scope & Provenance**
> - **Independent Apache-2.0 derivative:** Derived from [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, originally built on [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), adapting MIT components from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis). Not affiliated with or endorsed by Invergent SA; see [`NOTICE`](NOTICE).
> - **Hardware & OS target:** Tuned specifically for **RTX 5090 (SM120) + CUDA 13.0+ + Linux / WSL2 + `qwen4exp`**. Older GPU architectures (SM80/SM89), CUDA 12.x, and native Windows builds are unsupported.

---

## Core Capabilities

### 1. Equivalent 1M Pure-VRAM Context Across 1–16 Dynamic Lanes
- **SM120 NVFP4 FlashAttention-2 + FP8 QSA:** Compresses full-attention KV pages from `614 KB` to `491 KB` via 8:1 GQA sharing, sparse QSA tile-union gather, hardware `e2m1x2` intrinsic decoding, and Group-32 FP8 indexing. Auto-resolves up to **1,046,452 context tokens (`1,072,000` KV pool tokens)** in pure 32 GB VRAM while leaving **`7.75 GiB` free after startup**.
- **CUDA VMM Elastic Planes & Zero Static Slicing:** Isolates hybrid GDN linear-attention recurrent state and DFlash2 draft state into **60 MiB CUDA VMM granules**. Under `--kv-admission ondemand`, `1–16` requests share the entire 1M pool dynamically without static per-slot context splitting.
- **24–36 GiB Page-Locked DDR5 Tier & Prefix Continuity:** Deduplicates shared repository/system prompts across concurrent workers (**16K shared prefix reuse in `44.7 ms` TTFT**, `23.7×` faster than cold prefill), restores across BPE boundary merges via byte-level prefix anchoring, and spills burst capacity asynchronously over PCIe 5.0 via `ActiveSpill`.

### 2. Zero-Compromise Production Stack
- Keeps **`--vision --offload-vision`**, **`--thinking-retention all`**, **tool calling**, and **exact Top-16 DFlash2 residual rejection sampling (`T > 0`)** active together.
- Stochastic sampling preserves **96.4%** of greedy throughput (`367.2 → 354.1 dec tok/s` across 4 domains at `T=0.6`, and `339.9 dec tok/s` with `0.0` repetition at `T=1.0`).

### 3. SM120 Kernels & Agentic Concurrency Scheduler
- **Q4 DFlash2 Drafter + Split Top-K:** Quantizes the 5-layer DFlash2 drafter's `W8` projections into `q4_tile` blocks (verified against the full-precision target model for lossless acceptance) paired with a 32-chunk split Top-K reduction and vectorized `uint4` context walk.
- **Width-Aware MoE & W8 Routing:** Routes MoE columns across `T <= 8` (`W4A16`, avoiding TRT-LLM small-batch overhead for `B=1` DFlash2) and `T >= 9` (`TRT-LLM W4A4`), while splitting `W8` `T=9..16` projections between `launch_w8_small_t` (wide fused QKV/GDN) and `launch_w8_consistent` (deep-K output projections).
- **Concurrency-Aware Speculation & Mixed-Workload Isolation:** Locks `k=7` at `B <= 2`, adapts online across `{3, 7}` at `B = 3..8`, switches cleanly to `k=0` at `B = 9..16`, and isolates foreground streams under heavy prefill (`68.6 ms` p95 ITL during an active 16K prefill; `191 ms` short-turn prefill overtake).

---

## Live Uncached Benchmarks (RTX 5090, `cache=0`)

![RTX 5090 Uncached Decode Scaling](docs/assets/concurrency-scaling.svg)

**Test hardware:** Single **NVIDIA RTX 5090 32 GB** (`sm_120a`, `1,792 GB/s` GDDR7, driver `621.40`, CUDA `13.0.88`, WSL2 Ubuntu 24.04 on Ryzen 9 9950X + DDR5). Every run uses unique uncached prompts (`cache=0`) unless explicitly testing shared-prefix hit latency.

### Throughput & Latency Matrix (`Qwen4-35B-A3B-NVFP4`)

| Configuration (`cache=0`) | `B=1` Single | `B=2` Concurrent | `B=4` Concurrent | `B=8` Concurrent | `B=16` Concurrent |
|---|---:|---:|---:|---:|---:|
| **Full Production (`1M` NVFP4 + `--full-head-draft` + `--vision` + `<think>` + `24 GB` Host Tier)** | **`349.1` dec** (`315.6` wall, Python `T=0.6`, `<think>`) | **`564.8` dec** (`500.2` wall, Tech `T=0`) | **`949.2` dec** (`769.1` wall, Python `T=0.6`) | **`1,165.1` dec** (`870.6` wall, `T=0`) | **`1,468.8` dec** (`1,198.1` wall, `T=0`, `k=0`) |
| **DFlash2 Shortlist (`fp8` KV, `--lm-head-draft`)** | Tech **`391.4`** (`8.76 ms/step`)<br>Python **`420.4`** · Math **`476.9 dec`**<br>Tech `T=0.6`: **`344.2 dec`** | **`480.3` dec** (`435.8` wall) | **`865.7` dec** (`713.5` wall) | **`1,172.9` dec** (`982.3` wall) | **`1,991.4` dec** (`1,530.6` wall) |
| **DFlash2 Shortlist (`1M` NVFP4 KV, `--lm-head-draft`)** | Python **`421.0`** · Math **`417.1`** (`T=0`)<br>Tech `T=0.6`: **`338.3 dec`** (`9.05 ms/step`) | — | **`732.2` dec** (`562.3` wall) | **`1,080.7` dec** (`724.7` wall) | **`1,393.6` dec** (`1,135.0` wall) |
| **Plain Non-Speculative (`fp8` / `1M nvfp4`)** | `186.6` / `180.7` dec | — | `609.6` / `603.2` dec | `1,051.2` dec | **`1,593.6`** / **`1,520.0` dec** |

### Production Behavior Metrics (Full Production 1M Configuration)

| Workload | Measured Result |
|---|---|
| **4-Domain Stochastic Sampling (`--mode dflash_sampling`)** | Greedy `T=0`: **`367.18` dec** (`Math`: **`550.58` dec**, `itl_p50 = 9.88 ms`) · `T=0.6`: **`354.05` dec** (96.4% retained) · `T=1.0`: **`339.88` dec** (`0.0` repetition) |
| **Mixed 16K Background Prefill (`--mode mixed`)** | Active decode lanes under `9,311 tok/s` 16K prefill: **`68.63 ms` p95 / `68.95 ms` max ITL**, `0` preemptions |
| **Short-Turn Prefill Overtake (`overtake_share`)** | Short turn queued behind an active 16K prefill (`1.393 s` total) completes end-to-end in **`191 ms`** |
| **16K Shared Prefix Reuse (`--mode host_tier`)** | Cold TTFT **`1,059.89 ms`** → Warm shared prefix (`16,320` cached tokens): **`44.67 ms` TTFT** (`23.7×` speedup) |

### Architectural Comparison

| Engine / Approach | Primary Strength | Context & Concurrency Model on 32 GB VRAM | Target Use Case |
|---|---|---|---|
| **Lumenfold** | **1–16 concurrent lanes @ equivalent 1M ctx**, `T>0` lossless DFlash2 + Vision + `<think>`, up to `1,991 dec tok/s` | Elastic `NVFP4` 1M VRAM pool (`ondemand`) + 24–36 GiB DDR5 shared prefix / `ActiveSpill` | Headless Linux/WSL2 API & Cloud-orchestrated multi-agent worker pool |
| **Single-Stream / RAM-Offload Runners** *(e.g. `Wallawalla47/Infernix`)* | Peak Windows single-stream greedy latency (`~3.7–4.7 ms/step` via `Dense8`/2-bit screening) & streaming 100B+ experts from RAM/SSD | Single-user focus (`~262K` ctx typical for offloaded 125B models) | Local Windows desktop single-chat or running >32 GB checkpoints |
| **Static-Slot Engines** *(e.g. `llama.cpp`, `Strata`)* | Broad model coverage & portable CPU/GPU GGUF ecosystem | Static `-np` slot slicing divides total context by concurrency | General-purpose local inference without SM120/Qwen4 specialization |

---

## Build, Convert & Run

### 1. Prerequisites
- NVIDIA Blackwell GPU (`sm_120a`, RTX 5090) with CUDA 13.0+ driver & toolkit (`ptxas` 13.0+ required for >48 KB static shared memory kernels)
- CMake 3.25+, Ninja or GNU Make, C++20 (`g++` 12+), Rust/Cargo (for `llguidance`), Python 3.11+

### 2. Build `lumenfold-engine`
```bash
cmake -S csrc -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# Tip: CUTLASS SM120 templates use ~1.5-2 GB RAM per nvcc worker; lower -j4..-j8 on 32-64 GB hosts.
```

### 3. Convert Checkpoint (`Qwen4-35B-A3B-NVFP4` + `DFlash2`)
```bash
PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.sinfer \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 4. Launch the OpenAI-Compatible Server (Full 1M Production Mode)
`--kv-cache-dtype nvfp4` automatically resolves up to native `1,048,576` tokens without requiring `--max-model-len`:
```bash
export LUMENFOLD_QWEN4_DFLASH_TAP=next
export LUMENFOLD_DFLASH_SAMPLED_DRAFTS=1
export LD_LIBRARY_PATH="$(pwd)/build:${LD_LIBRARY_PATH}"

./build/lumenfold-engine /path/to/qwen4-35b-dflash2.sinfer \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 8000 \
  --kv-cache-dtype nvfp4 \
  --kv-capacity auto \
  --elastic-kv \
  --kv-admission ondemand \
  --max-num-seqs 16 \
  --spec-max-lanes 8 \
  --spec dflash \
  --draft-tokens 7 \
  --spec-adaptive \
  --full-head-draft \
  --vision --offload-vision \
  --enable-prefix-caching \
  --prefix-cache-host-gb 24 \
  --enable-auto-tool-choice \
  --thinking-retention all
```
*(Set `--prefix-cache-host-gb 36` on 96–128 GB RAM hosts, or `0` to disable host caching; switch `--full-head-draft` to `--lm-head-draft` to prioritize peak tokens/s with the shortlist proposal head.)*

### 5. Reproduce Benchmarks
```bash
python3 bench/benchmark.py http://127.0.0.1:8000/v1/chat/completions Qwen4-35B-A3B-NVFP4
```

---

## Credits & License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

- **Base serving engine & converter:** [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0)
- **Original serve runtime provenance:** [`Neroued/ninfer`](https://github.com/Neroued/ninfer) (Apache-2.0) and SGLang radix prefix cache (Apache-2.0)
- **Adapted MIT kernels & scheduling primitives:** [`gpillon/ignis`](https://github.com/gpillon/ignis) (2-pass split Top-K) and [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`meet_held` BPE boundary prefix anchor, burst admission guard, PDL SASS verification)
- **Draft model architecture & weights:** `RadixArk/Qwen4-35B-A3B-Dflash2`
