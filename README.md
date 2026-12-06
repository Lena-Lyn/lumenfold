# Lumenfold

*Folding 1M-context hybrid MoE serving into a single 32 GB RTX 5090.*

**Lumenfold** is a high-throughput C++/CUDA serving engine focused on **NVIDIA Blackwell (RTX 5090, SM120)** and **Qwen4 (`qwen4exp`) hybrid-attention MoE** models (`Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`, with host-offload groundwork for `Qwen4-120B`).

Built for fun on a single consumer 32 GB RTX 5090 — keeping **vision**, **`<think>` reasoning**, **tool calling**, and **full stochastic sampling (`temperature / top_p / top_k`)** all enabled, with **no static per-lane context slicing**.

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

4. **SM120 Decode & Mixed-Workload Optimizations**
   - Fused Qwen4 projections, 0-spill `HyperConnection` (`T <= 64`), 2D `W8SmallT`, non-cooperative 4-warp `bf16_gdn_gating_proj`, TRT-LLM MoE PDL + cached layouts, 16-thread direct `HostBank` loader, and mixed prefill micro-slicing (`~71 ms` max ITL on active decode lanes during a 23K background prefill).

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
- Draft model architecture & weights: `RadixArk/Qwen4-35B-A3B-Dflash2`
