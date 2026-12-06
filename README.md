# Lumenfold

*Folding 1M-context hybrid MoE serving into a single 32 GB RTX 5090.*

**Lumenfold** turns a single consumer **32 GB NVIDIA RTX 5090 (SM120)** into an **elastic, 1M-context concurrent worker pool** built to run beneath a **Cloud SOTA orchestrator** — targeting **Qwen4 (`qwen4exp`) hybrid-attention MoE** models (`Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`).

> **Why Lumenfold exists (Beyond Single-Stream Benchmark Toys):**
> Instead of stripping `<think>`, locking `temperature=0`, slicing context slots with static `-np`, or streaming layers slowly over PCIe just to win a 1-lane micro-benchmark, **Lumenfold** solves real desktop distributed agentic inference:
> - **Equivalent 1M Pure-VRAM Context Across 1–16 Dynamic Lanes:** Native SM120 Tensor-Core **NVFP4 FA2 + FP8 QSA (`1,046K–1,072K` pure VRAM)** + **60 MiB CUDA VMM elastic state** + **page-locked 24–36 GB DDR5 `ActiveSpill` & Shared Prefix Cache (`44.7 ms` TTFT on repeated 16K context, `23.7×` speedup)** — zero static `-np` slot slicing.
> - **Full Production Capabilities Intact:** Keep **`--vision`**, **`<think>`**, **tool calling**, and **lossless stochastic sampling (`T=0.6` / `T=1.0`)** enabled simultaneously (`T=0.6` retains **96.4%** of greedy speed across math/code/chat).
> - **No-Compromise Kernel & Scheduler Speed:** Q4-tile 5-layer DFlash2 drafter (`W8_Q4`), 32-chunk split Top-K, SM120 PTX NVFP4 KV dequantization, shape-split W8 routing (`T<=8` / `T=9..16`), MoE `T>=9` `W4A16 ↔ TRT-LLM W4A4` crossover, `meet_held` BPE boundary prefix anchor, and `overtake_share` (`68.6 ms` p95 ITL / `191 ms` short-turn overtake behind 16K prefills).

- **Architecture & Design Philosophy:** [Why Lumenfold Exists: Beyond Single-Stream Benchmarks (EN)](docs/architecture.md) · [架构思想与设计取舍（中文）](docs/architecture.zh-CN.md)

> **Scope & Disclaimer (Please Read First)**
> - **Independent Apache-2.0 derivative:** Lumenfold is derived from the Apache-2.0 serving engine and artifact converter of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (base commit `699d9dc`, itself built upon Apache-2.0 [`Neroued/ninfer`](https://github.com/Neroued/ninfer)). It is **not** affiliated with or endorsed by Invergent SA. Full attribution is in [`NOTICE`](NOTICE).
> - **Narrow hardware & model target:** Heavily tuned for **RTX 5090 (SM120) + CUDA 13.0+ + Linux/WSL2 + Qwen4 (`qwen4exp`)**. RTX 4090/3090, CUDA 12.x, and native Windows builds are **not** tested or supported.
> - **Provided as-is:** Shared under Apache-2.0 for fellow 5090 / CUDA tinkerers. PRs are welcome; no support SLA or compatibility promises.

---

## Key Highlights

1. **Exact 1M Pure-VRAM Context on 32 GB (with 8+ GiB Free at Idle)**
   - **SM120 Tensor-Core NVFP4 FlashAttention-2** (`8:1` GQA sharing, sparse QSA tile-union gather, packed NVFP4 prefill, vision support) + **Group-32 FP8 E4M3FN QSA Indexer** (`614 KB → 491 KB` per KV page).
   - Resolves **1,071,936 KV tokens** (`1,048,576` exact 1M usable) purely inside 32 GB GDDR7 while leaving **~8.15 GiB VRAM free** at idle.

2. **Elastic Hybrid-State VMM + On-Demand Admission + DDR5 ActiveSpill**
   - Qwen4 combines GDN linear-attention recurrent state, sparse full-attention KV, and local DFlash2 draft state. Isolating recurrent/aux state into **60 MiB CUDA VMM elastic granules** drops idle aux memory from `3,000 MiB → 120 MiB`.
   - `--kv-admission ondemand` dynamically shares the 1M VRAM pool across **1..16 concurrent lanes** without static `-np` slot/context slicing (`1× 900K` long doc or `4–16×` mixed requests on the same live server), spilling overflow to a page-locked DDR5 Host KV tier with cross-request shared prefix caching (`~55 ms` TTFT on repeated 23K prefixes).

3. **Zero-Touch Concurrency-Aware DFlash2 + Lossless Stochastic Sampling**
   - Integrates `RadixArk/Qwen4-35B-A3B-Dflash2` directly into the `.sinfer` artifact with symmetric block-causal drafting (`dflash_causal_local = false`) and **exact Top-16 residual rejection sampling (`T > 0`)** so stochastic sampling stays lossless.
   - Built-in online scheduler adapts automatically with zero client/orchestrator hints:
     - **1–2 lanes:** locked directly to `k = 7` (`--full-head-draft`), zero exploration probe loss.
     - **3–8 lanes:** online bandit strictly across `{k = 3, k = 7}` per `(batch, context_band)` — stays on `k = 3` for lower-acceptance coding/chat and auto-promotes to `k = 7` on high-acceptance math/structured output.
     - **9–16 lanes:** automatically shifts to `k = 0` target-only decode.

4. **SM120 Decode, Drafter & Agentic Scheduler Optimizations**
   - **Q4 DFlash2 Drafter + Split Top-K:** Quantizes the 5-layer DFlash2 drafter's `W8` projections into 4-bit `q4_tile` blocks (`LUMENFOLD_DFLASH_Q4`, verified by the full-precision target so acceptance stays lossless) paired with a 32-chunk split Top-K reduction and `uint4` context walk.
   - **Hardware NVFP4 KV Dequant & MoE Crossover (`T = 9`):** Replaces scalar E2M1 lookups in attention decode with SM120 `cvt.rn.f16x2.e2m1x2` intrinsics, routes `T <= 8` (`B=1` DFlash2) through `W4A16` to avoid TRT-LLM small-M launch overhead while keeping `T >= 9` (`B >= 2..16`) on TRT-LLM `W4A4`, and trims speculative resolve to a single stream sync.
   - **Agentic Multi-Turn Scheduler (`meet_held` + `overtake_share`):** Respelled BPE boundary matching reuses resident KV + GDN + DFlash2 prefixes across token-merge turn seams, while bounded prefill overtake (`LUMENFOLD_OVERTAKE_SHARE=0.25`) delivers ~`191 ms` short-turn TTFT behind long 16K+ background prefills.
   - **Auto-Resolved `1M` NVFP4 Context + QSA Fix:** Clamps YaRN auto-stretch to native `1,048,576` tokens (booting directly into `1M` NVFP4 without explicit `--max-model-len`) and fixes `unit_offset` on QSA `query_norm`.

---

## Live Uncached Benchmarks (Full Disclosure)

**Test machine:**
- **GPU:** Single RTX 5090 32 GB (SM120, driver `621.40`); Windows desktop apps offloaded to a secondary AMD RX 7600M XT eGPU (~31.5 GB free VRAM before engine start)
- **CPU / RAM:** AMD Ryzen 9 9950X (16C/32T), 96 GB DDR5 (78 GiB exposed to WSL2 Ubuntu 24.04)
- **Model & flags:** `Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2`, vision ON (`--vision --offload-vision`), `<think>` ON (`--thinking-retention all`), tool calling ON, `--kv-cache-dtype nvfp4`, `--kv-admission ondemand`, `--elastic-kv`, `--spec dflash --draft-tokens 7 --spec-adaptive --full-head-draft`, `--max-model-len 1048576`, `--prefix-cache-host-gb 36`.
- **Methodology:** Every request carries a unique timestamp nonce (`cache=0`, zero prefix reuse). Both slow high-entropy free-form thinking and fast structured/math cases are shown below, measured over LAN from a separate host alongside raw `lumenfold-engine` C++ logs:

| Workload (`cache=0`, `<think>` ON) | Prompt / Gen | Client e2e | Engine C++ Decode | Avg Accepted / Round |
|---|---:|---:|---:|---:|
| **1x Chinese free-form chat (`T=0.6`)** | 90 / 600 | 193.9 tok/s | **206.4 tok/s** | 2.47 (`k=7`) |
| **1x Python coding (`T=0.6`, 1400 tok)** | 79 / 1,400 | 287.1 tok/s | **300.2 tok/s** | 3.47 (`k=7`) |
| **1x Step-by-step math (`T=0.6`)** | 123 / 600 | 451.5 tok/s | **467.2 tok/s** | 5.40 (`k=7`) |
| **1x 31K Cold Prefill (`T=0.6`)** | **31,094** / 200 | **11,954 tok/s** (TTFT `2.60 s`) | **12,178 tok/s** prefill / 275 dec | 6.42 (`kv_in_use=2.9%`) |
| **4x Concurrent Python (`T=0.6`, 4 unique tasks)** | 232 / 4,400 | **627.2 tok/s** (pure `642`) | **759.0 tok/s** sum (`227+185+182+165`) | 2.43–3.25 (`k=3`) |
| **4x Concurrent Math/Tables (`T=0`, 4 unique tasks)** | 300 / 2,800 | **1,020.3 tok/s** (pure `1,051`) | **1,193.8 tok/s** sum (`325+310+288+270`) | 3.88–4.69 (auto `3→7`) |

- **GPU footprint during run:** `24,036 MiB used / 8,152 MiB free / 32,607 MiB total` (`42.8°C`, `~202 W`).
- **Context & throughput notes:** Speculative speed scales with output acceptance length — free-form Chinese reasoning averages ~`200–240 tok/s` single / ~`550–650 tok/s` 4x; clean code & math reach `300–470+ tok/s` single / `750–1,200+ tok/s` 4x. On long-context concurrent runs (`4× 91K`, 365K active tokens in pure VRAM), aggregate decode holds `~550–670 tok/s` with 0 preemptions.

### Kernel & Scheduler Benchmark Snapshot (2026-12-06 Final Build, `cache=0`)

Measured directly on the final `sm_120a` release binary on RTX 5090 (`Qwen4-35B-A3B-NVFP4`, `--kv-admission ondemand --elastic-kv`):

| Mode (`cache=0`) | `B=1` Single | `B=2` Concurrent | `B=4` Concurrent | `B=8` Concurrent | `B=16` Concurrent |
|---|---:|---:|---:|---:|---:|
| **Full Station (`1M` NVFP4 + `--full-head-draft` + `--vision` + `<think>` + `24 GB` Host Tier)** | **`349.1` Py (`T=0.6`, `<think>`) / `550.6` Math (`T=0`)** | **`564.8 dec`** (`500.2 wall`) | **`949.2 dec`** (`769.1 wall`, `T=0.6`) | **`1,165.1 dec`** (`870.6 wall`) | **`1,468.8 dec`** (`1,198.1 wall`) |
| **DFlash2 `--lm-head-draft` (FP8 KV)** | **`391.4` tech / `420.4` Py / `476.9` Math dec** (`T=0`) · `344.2` (`T=0.6`) | **`480.3 dec`** (`435.8 wall`) | **`865.7 dec`** (`713.5 wall`) | **`1,172.9 dec`** (`982.3 wall`) | **`1,991.4 dec`** (`1,530.6 wall`) |
| **DFlash2 `--lm-head-draft` (1M NVFP4 KV)** | `285.1` tech / `421.0` Py (`T=0`) · **`338.3` (`T=0.6`)** | — | **`732.2 dec`** (`562.3 wall`) | **`1,080.7 dec`** (`724.7 wall`) | `1,393.6 dec` (`1,135.0 wall`) |
| **Plain Non-Speculative (FP8 / 1M NVFP4 KV)** | `186.6` / `180.7` dec | — | `609.6` / `603.2` dec | `1,051.2` dec | **`1,593.6`** / **`1,520.0`** dec |

- **Lossless Stochastic Sampling (`--mode dflash_sampling`, 4-domain average):** `T=0` greedy **`367.18 dec tok/s`** (`3.82` tok/round) · `T=0.6` **`354.05 dec tok/s`** (`3.773` tok/round, **96.4% of greedy**) · `T=1.0` **`339.88 dec tok/s`** (`3.604` tok/round, `0.0` repetition ratio).
- **Mixed Prefill Isolation (`--mode mixed` & `overtake_share`):** Under an active **16K background prefill (`9,311 tok/s`)**, concurrent active decode lanes hold **`68.63 ms` p95 / `68.95 ms` max ITL** (`0` preemptions); short turns submitted behind a 16K prefill complete end-to-end in **`191 ms`**.
- **Shared Prefix + Host Tier (`--mode host_tier`):** Reuses **`16,320` cached tokens** across requests, dropping 16K TTFT from **`1,059.89 ms → 44.67 ms` (`23.7×` speedup)**.

---

## Building from Source (Linux / WSL2 + CUDA 13.0+ + SM120)

### Prerequisites
- NVIDIA Blackwell GPU (`sm_120a`, e.g., RTX 5090) with CUDA 13.0+ driver & toolkit (`ptxas` 13.0+ is required for >48 KB static shared memory W8/NVFP4 kernels)
- CMake 3.25+, Ninja or Make, C++20 compiler (`g++` 12+), Rust/Cargo (for `llguidance`), Python 3.11+ (for `.sinfer` conversion)

### Build `lumenfold-engine`
```bash
cmake -S csrc -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# Tip: CUTLASS SM120 templates use ~1.5-2 GB RAM per nvcc worker; lower -j4..-j8 on 32-64 GB RAM hosts.
# Produces: build/lumenfold-engine and build/libsinfer.so
```

### Convert Qwen4-35B-A3B-NVFP4 + DFlash2 to `.sinfer`
```bash
# Requires: torch, safetensors, numpy (HF NVFP4 checkpoint + DFlash2 drafter)
PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.sinfer \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### Run the OpenAI-Compatible Server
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
  --max-model-len 1048576 \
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
*(Tip: `--prefix-cache-host-gb 24` avoids host swap on 80 GB WSL2 setups; raise to `36` if you have 96–128 GB free host RAM, or set `0` to disable host caching.)*

### Reproduce the Live Uncached Benchmark
```bash
python3 bench/benchmark.py http://127.0.0.1:8000/v1/chat/completions Qwen4-35B-A3B-NVFP4
```

---

## Credits & License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

- Base serving engine & artifact tooling: [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0)
- Original serve core provenance: [`Neroued/ninfer`](https://github.com/Neroued/ninfer) (Apache-2.0) and SGLang radix prefix cache (Apache-2.0)
- Adapted MIT kernels & scheduler primitives: [`gpillon/ignis`](https://github.com/gpillon/ignis) (2-pass split Top-K) and [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`meet_held` BPE boundary prefix anchor, burst admission guard, PDL SASS audit tooling)
- Draft model architecture & weights: `RadixArk/Qwen4-35B-A3B-Dflash2`
