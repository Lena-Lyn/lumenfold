# Lumenfold

*Turn a single 32 GB RTX 5090 into a Cloud-orchestrated, long-context concurrent worker pool.*

English | [简体中文](README.zh-CN.md)

**Lumenfold** is a specialized C++/CUDA serving engine engineered specifically for **NVIDIA Blackwell (RTX 5090, `sm_120a`, CUDA 13.0+)** and **Qwen4 (`qwen4exp`) hybrid-attention MoE models** ([`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) paired with [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)).

Instead of stripping `<think>` reasoning, locking `temperature=0`, slicing static `-np` slots, or streaming layers over PCIe to chase single-stream synthetic benchmarks, **Lumenfold is built for distributed desktop productivity**: serving **1 to 16 dynamic concurrent agent lanes** behind a Cloud SOTA orchestrator, with **862K–932K pure-VRAM NVFP4 KV tokens** (single-stream **`512K` (`523,342` tok) uncached verified at `207.4 tok/s` with `2,570 MiB` VRAM still free**), **36 GiB page-locked DDR5 prefix/spill tier**, and full **multimodal vision / `<think>` / tool-calling / lossless stochastic sampling (`T > 0`)** kept active at once.

- **Architecture Deep Dive:** [Why Lumenfold Exists: Beyond Single-Stream Benchmarks (EN)](docs/architecture.md) · [为什么做 Lumenfold：脱离单路跑分的架构取舍（中文）](docs/architecture.zh-CN.md)

![Beyond Single-Stream Benchmarks: Cloud SOTA + Local 5090 Worker Pool](docs/assets/distributed-worker-pool.svg)

> **Provenance & Target Scope**
> - **Independent Apache-2.0 derivative:** Derived from [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, originally built on [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), adapting MIT components from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis). Not affiliated with or endorsed by Invergent SA; see [`NOTICE`](NOTICE).
> - **Hardware & toolchain target:** Built strictly for **RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux / WSL2 + `qwen4exp`**. Older GPU architectures (`sm_80`/`sm_89`), CUDA 12.x toolchains (`ptxas` 12.8 lacks `sm_120a` SMEM >48 KB & macro support), and native Windows builds are unsupported.

---

## Core Architecture & SM120 Optimizations

### 1. Memory Virtualization & High-Capacity Pure-VRAM Pool
- **SM120 NVFP4 FlashAttention-2 (`GPack=8` Tight Sparse Gather) + FP8 QSA Indexer:** Compresses full-attention KV pages from `614,400 B` to `491,520 B` (`64 tokens/page`) with 8:1 GQA head-sharing across **both** dense and sparse prefill via CTA-local 8-token streaming block filtering, 85-split Blackwell decode attention, and `>32K` two-stage FP8 QSA upper-bound pruning (`kPruneMinBlocks = 8192`) with pruning-aware radix cut.
- **Exact Derived-Residency Budgeting (`SM120 W4Fp4` Default Prefill without KV Starvation):** Replaces generic `1.5×` W8 over-projection (`4,605 MiB`) with exact target-level `W4Fp4` derived residency accounting on `sm_120a`, auto-resolving **`862,464` pure-VRAM KV tokens** (`--max-num-batched-tokens 4096`) or **`932,416` tokens** (`--max-num-batched-tokens 2048`) alongside `20.23 GiB` GPU weights while keeping **`~6.01 GiB` free headroom after startup** (`0` preemptions, `0` growth refusals).
- **O(1) L1-Resident Bitset Paged KV Pool + Warm VMM Granules:** Replaces linear free-page vector scans/sorts (`194K+` entries per step) with a 24 KiB L1-resident bitset, incremental elastic granule trackers, 64 warm retained VMM granules, and idle-only allocator trimming — eliminating mid-batch allocator and WSL2 VMM unmap stalls completely.
- **Hybrid GDN 2-Hit Shared Prefix Promotion + 36 GiB Page-Locked DDR5:** Because hybrid linear-attention (GDN) state cannot rewind retroactively to arbitrary mid-prompt pages, Lumenfold applies a 2-hit admission filter (`shared_prefix_seen`): request #1 records 64-token page hashes, request #2 with the same prefix captures the hybrid GDN+KV snapshot at the deepest shared page boundary, and requests #3+ zero-copy borrow all full pages (paired with `meet_held` BPE boundary anchoring and `36 GiB` page-locked DDR5 `ActiveSpill`). Measured on `16K` shared prefixes: **`598.13 ms` cold → `47.85 ms` warm across distractors (`12.5×` TTFT speedup, `16,064` tokens reused)**.

### 2. Saturation-First SM120 Compute & Speculation Kernels
- **DFlash-Tapped Context-Banded `PrefillGraphFamily` + `W4Fp4` Tensor Core Prefill:** Captures DFlash-tapped prefill CUDA Graphs across dense `128..2048` + wide `4096` and `32K/128K/256K` QSA bands alongside `W4Fp4` trunk + `AllowA8` shared-expert prefill, reaching **`29,922–30,316 tok/s` @ 4K**, **`26,147–27,944 tok/s` @ 8K**, **`24,758–26,627 tok/s` @ 16K**, **`24,070–24,623 tok/s` @ 32K**, **`18,449–19,056 tok/s` @ 64K**, **`15,685–16,433 tok/s` @ 128K**, and **`7,453 tok/s` @ 512K** (with **`26,804–28,964 tok/s`** aggregate 4x batch prefill).
- **Zero-Rebuild DFlash Graph Topology + Fused SM120 Decode Stack:** Encodes `split_swa`, `chunked_target`, `qsa_sparse`, `qsa_pruned`, `bidir_wide_block`, and `qsa_tile_iters` into DFlash topology keys (`0` `cudaGraphExecUpdateFailure` rebuilds across `1K..262K`); pairs `w8_up_finish_small_t_kernel` MMA, `w8_vocab_pipelined_kernel` (`T=2..32` in-place PDL), fused single-CTA MoE router, `kSparseMoeTrtllmMinTokens = 9` (`small_t` at `B=1 T=8`, TRT-LLM W4A4 at `T >= 9`), 64-chunk split Top-K, and full Blackwell PDL launch chaining.
- **Lossless Default `SuffixBatchTracker` + 3-Regime Adaptive DFlash2:** Locks `k=7` at 1–2 lanes, adapts `{3,7}` at 3–8 lanes, and drops to `k=0` pure decode at 9–16 lanes; device-side bounded suffix automaton overrides repetitive code/structured drafts on top of DFlash2 (`LUMENFOLD_SUFFIX_SPEC=0` to disable; optional `LUMENFOLD_DFLASH_Q4=1` for 4-bit draft weights).
- **Lossless Stochastic Sampling (`T > 0`):** Exact Top-K residual rejection sampling on our 3-domain uncached suite delivers **`389.4–420.0 tok/s` @ `T=0.0`**, **`327.5–378.3 tok/s` @ `T=0.6`** (up to **`97.1%`** of greedy), and **`335.7–369.1 tok/s` @ `T=1.0`** (`86–88%` of greedy).

### 3. Production Capabilities Verified End-to-End
All benchmarks below were measured with **`--vision --offload-vision`**, **`--thinking-retention all`**, **`--enable-auto-tool-choice`**, **`--full-head-draft`**, and **`--prefix-cache-host-gb 36`** enabled simultaneously.

---

## Live Uncached Benchmarks (RTX 5090, `cache=0`)

![RTX 5090 Uncached Decode & Prefill Scaling](docs/assets/concurrency-scaling.svg)

**Test Environment:** Single **NVIDIA RTX 5090 32 GB** (`sm_120a`, `1,792 GB/s` GDDR7, driver `621.40`, **CUDA `13.0.88`**), WSL2 Ubuntu 24.04, 78 GiB system RAM, `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (`20.23 GiB` GPU weights + `20.50 GiB` pinned host expert bank). Every benchmark row below is reproducible directly via [`bench/benchmark.py`](bench/benchmark.py) against the same production binary (`cache=0` unique nonces except the explicit shared-prefix test).

### Full Production Stack End-to-End Sweep (`1K` to `512K`, `2x–8x` Batching, Sampling & Prefix)

Server flags: `--kv-capacity auto --elastic-kv --kv-admission ondemand --max-num-batched-tokens 4096 --vision --offload-vision --thinking-retention all --enable-auto-tool-choice --full-head-draft --spec-adaptive --prefix-cache-host-gb 36` (**`862,464` pure-VRAM KV tokens**, `6.01 GiB` free after startup, `0` graph rebuilds, `0` preemptions):

| Scenario | Prompt / Gen Tokens | TTFT | Cold Prefill Rate | Decode Throughput | Latency / Notes |
|---|---:|---:|---:|---:|---|
| **Single Peak (Math / Structured)** | `76` / `192` | `40.3–56.5 ms` | — | **`589.9 – 797.2 tok/s`** | `TPOT 1.25–1.70 ms`, `E2E 0.380 s` |
| **Single `PP 1K` (Python Code)** | `1,068` / `128` | **`47.1 ms`** | **`22,695 tok/s`** *(up to `24,661`)* | **`310.8 tok/s`** | `TPOT 3.22 ms`, `E2E 0.456 s` |
| **Single `PP 4K` (Python Code)** | `4,031` / `128` | **`134.7 ms`** | **`29,922 tok/s`** *(peak `30,316`)* | **`321.2 – 364.5 tok/s`** | `TPOT 2.74–3.11 ms`, `E2E 0.530 s` |
| **Single `PP 8K` (Python Code)** | `8,130` / `128` | **`290.9 ms`** | **`27,944 tok/s`** | **`297.4 – 354.1 tok/s`** | `TPOT 2.82–3.36 ms`, `E2E 0.718 s` |
| **Single `PP 16K` (Python Code)** | `16,450` / `128` | **`664.4 ms`** | **`24,758 – 26,627 tok/s`** | **`373.2 tok/s`** | `TPOT 2.68 ms`, `E2E 1.005 s` |
| **Single `PP 32K` (Python Code)** | `32,925` / `128` | **`1,337.2 ms`** | **`24,623 tok/s`** | **`326.2 – 372.2 tok/s`** | `TPOT 2.69–3.07 ms`, `E2E 1.727 s` |
| **Single `PP 64K` (Python Code)** | `66,010` / `128` | **`3,466.6 ms`** | **`19,042 tok/s`** | **`356.8 tok/s`** | `TPOT 2.80 ms`, `E2E 3.823 s` |
| **Single `PP 128K` (Python Code)** | `133,107` / `128` | **`8,100.0 ms`** | **`16,433 tok/s`** | **`216.2 – 255.6 tok/s`** | `TPOT 3.91–4.62 ms`, `E2E 8.687 s` |
| **Single `PP 512K` (Stress Test)** | `523,342` / `64` | **`70.22 s`** | **`7,453 tok/s`** | **`207.4 tok/s`** | `E2E 70.52 s`, **`2,570 MiB`** VRAM still free |
| **Continuous Batch `2x`** | `~1K × 2` / `128` | **`108.8 ms`** | **`12,570 – 27,756 tok/s`** | **`558.5 – 624.6 tok/s`** | `E2E 0.580 s` |
| **Continuous Batch `4x`** | `~1K–2K × 4` / `128` | **`123.5–327.1 ms`** | **`26,804 – 28,964 tok/s`** | **`850.3 – 1,057.7 tok/s`** | Lane sum `900.7–1,093.5 tok/s`, `E2E 0.812–0.945 s` |
| **Continuous Batch `8x`** | `~1K–2K × 8` / `128` | **`263.8–657.8 ms`** | **`26,682 – 27,114 tok/s`** | **`1,292.5 – 1,446.8 tok/s`** | Lane sum `1,401.2–1,462.6 tok/s`, `0` preemptions |
| **Lossless Sampling (3-Domain Avg)** | `cache=0` | — | — | `T=0`: **`389–420`** · `T=0.6`: **`328–378`** · `T=1.0`: **`336–369`** | Up to **`97.1%`** of greedy at `T=0.6` |
| **`16K` Shared Prefix (2-Hit)** | `16,144` (`16,064` hit) | **`598.1 ms` cold → `47.85 ms` warm** | `26,994 tok/s` cold → zero-copy warm | — | **`12.5×` TTFT speedup** across distractors |

### Design Trade-Offs (Different Workloads, Different Tools)

| Engine / Approach | Primary Strength | Context & Concurrency on 32 GB VRAM | Best Fit |
|---|---|---|---|
| **Lumenfold** | **1–16 concurrent lanes @ 862K–932K NVFP4 VRAM pool**, `30.3K` prefill, `297–373 tok/s` daily (`797 tok/s` peak), `512K` @ `207 tok/s`, **`1,292–1,447 tok/s`** @ 8x | Dynamic `ondemand` CUDA VMM pool + 2-Hit shared prefix (`47.9 ms` 16K hit) + `36 GiB` DDR5 spill | Headless Linux/WSL2 API behind Cloud SOTA orchestrators |
| **Single-Stream / RAM-Offload Runners** *(e.g. `Wallawalla47/Infernix`)* | Peak Windows single-stream greedy latency & streaming 100B+ experts over DDR5/NVMe | Single-user focus or RAM/SSD-streamed >32 GB models | Interactive single-user Windows desktop chat or >32 GB checkpoints |
| **Static-Slot Engines** *(e.g. `llama.cpp`, `Strata`)* | Broad model coverage & portable CPU/GPU GGUF ecosystem | Static `-np` slicing divides total context by concurrency | General-purpose local serving without `sm_120a` / `qwen4exp` specialization |

---

## Build, Convert & Run

### 1. Prerequisites
- NVIDIA Blackwell GPU (**RTX 5090, `sm_120a`**) with **CUDA 13.0+** driver & toolkit (`ptxas` 13.0+ required for SM120 CUTLASS 4.6 block-scaled kernels and >48 KB static SMEM).
- **Build tools & system libraries (Ubuntu 24.04 / WSL2):**
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    build-essential cmake ninja-build git pkg-config \
    libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev
  ```
  *(Requires CMake `>= 3.25`, `g++ >= 12`, Rust/Cargo for pinned `llguidance`, and Python `>= 3.11`; pass `-DSINFER_ENABLE_FFMPEG=OFF` if you do not need vision/media decoding.)*
- **Model Checkpoints (HuggingFace):**
  - Target NVFP4 checkpoint: [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
  - DFlash2 draft checkpoint: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

### 2. Build `lumenfold-engine`
```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# Tip: CUTLASS SM120 templates use ~1.5-2 GB RAM per nvcc worker; lower -j4..-j8 on 32-64 GB hosts.
```

### 3. Convert Checkpoint (`Qwen4-35B-A3B-NVFP4` + `DFlash2`)
```bash
pip install -r requirements-convert.txt

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.sinfer \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 4. Launch the OpenAI-Compatible Server (Production Mode)
```bash
export LUMENFOLD_QWEN4_DFLASH_TAP=next
export LUMENFOLD_DFLASH_SAMPLED_DRAFTS=1
export LD_LIBRARY_PATH="$(pwd)/build:${LD_LIBRARY_PATH}"

./build/lumenfold-engine /path/to/qwen4-35b-dflash2.sinfer \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 5094 \
  --kv-cache-dtype nvfp4 \
  --kv-capacity auto \
  --elastic-kv \
  --kv-admission ondemand \
  --max-model-len auto \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --spec-max-lanes 8 \
  --spec dflash \
  --draft-tokens 7 \
  --spec-adaptive \
  --full-head-draft \
  --vision --offload-vision \
  --enable-prefix-caching \
  --prefix-cache-host-gb 36 \
  --enable-auto-tool-choice \
  --thinking-retention all
```
*(Set `--prefix-cache-host-gb 24` on 64 GB RAM hosts or `0` to disable host caching; switch `--full-head-draft` to `--lm-head-draft` to draft via the shortlist vocabulary head, or export `LUMENFOLD_QWEN4_PREFILL_A16=1` to trade FP8 prefill acceleration for maximum near-1M KV capacity.)*

### 5. Reproduce Full Benchmarks & Verification
```bash
# Zero-dependency suite covering 1K..128K sweep + 2x/4x/8x batching + sampling + 16K prefix (add --include-512k for 512K stress test)
python3 bench/benchmark.py http://127.0.0.1:5094/v1/chat/completions Qwen4-35B-A3B-NVFP4 --include-512k

# Optional CUDA 13 unit & kernel test targets (on RTX 5090 host)
cmake -S csrc -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLUMENFOLD_CUDA_ARCHS=120a -DLUMENFOLD_SERVE_TESTS=ON
cmake --build build --target sinfer_gqa_attention_test sinfer_sparse_moe_test sinfer_causal_conv1d_silu_test sinfer_dflash2_test -j8
ctest --test-dir build --output-on-failure -R "sinfer_(gqa|causal_conv1d|gated_delta_net|dflash2|sparse_moe|linear_.*w8|linear_.*nvfp4)"
```

---

## Credits & License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

- **Base serving engine & converter:** [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0)
- **Original serve runtime provenance:** [`Neroued/ninfer`](https://github.com/Neroued/ninfer) (Apache-2.0) and SGLang radix prefix cache (Apache-2.0)
- **Adapted MIT kernels & scheduling primitives:** [`gpillon/ignis`](https://github.com/gpillon/ignis) (2-pass split Top-K) and [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`meet_held` BPE boundary prefix anchor, burst admission guard, PDL SASS barrier verification)
- **Model & draft checkpoints:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
