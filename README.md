# Lumenfold

*Turn a single 32 GB RTX 5090 into a Cloud-orchestrated, long-context concurrent worker pool.*

English | [简体中文](README.zh-CN.md)

**Lumenfold** is a specialized C++/CUDA serving engine engineered specifically for **NVIDIA Blackwell (RTX 5090, `sm_120a`, CUDA 13.0+)** and **Qwen4 (`qwen4exp`) hybrid-attention MoE models** (`Qwen4-35B-A3B-NVFP4` paired with `RadixArk/Qwen4-35B-A3B-Dflash2`).

Instead of stripping `<think>` reasoning, locking `temperature=0`, slicing static `-np` slots, or streaming layers over PCIe to chase single-stream synthetic benchmarks, **Lumenfold is built for distributed desktop productivity**: serving **1 to 16 dynamic concurrent agent lanes** behind a Cloud SOTA orchestrator, with **862K–932K pure-VRAM NVFP4 KV tokens** (up to `512K+` uncached single-stream verified), **36 GiB page-locked DDR5 prefix virtualization**, and full **multimodal vision / `<think>` / tool-calling / lossless stochastic sampling (`T > 0`)** kept active at once.

- **Architecture Deep Dive:** [Why Lumenfold Exists: Beyond Single-Stream Benchmarks (EN)](docs/architecture.md) · [为什么做 Lumenfold：脱离单路跑分的架构取舍（中文）](docs/architecture.zh-CN.md)

![Beyond Single-Stream Benchmarks: Cloud SOTA + Local 5090 Worker Pool](docs/assets/distributed-worker-pool.svg)

> **Provenance & Target Scope**
> - **Independent Apache-2.0 derivative:** Derived from [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, originally built on [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), adapting MIT components from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis). Not affiliated with or endorsed by Invergent SA; see [`NOTICE`](NOTICE).
> - **Hardware & toolchain target:** Built strictly for **RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux / WSL2 + `qwen4exp`**. Older GPU architectures (`sm_80`/`sm_89`), CUDA 12.x toolchains (`ptxas` 12.8 lacks `sm_120a` SMEM >48 KB & macro support), and native Windows builds are unsupported.

---

## Core Architecture & SM120 Optimizations

### 1. Memory Virtualization & High-Capacity Pure-VRAM Pool
- **SM120 NVFP4 FlashAttention-2 (`GPack=8` Tight Sparse Gather) + FP8 QSA Indexer:** Compresses full-attention KV pages from `614,400 B` to `491,520 B` (`64 tokens/page`) with 8:1 GQA head-sharing across **both** dense and sparse prefill via CTA-local 8-token streaming block filtering, 85-split Blackwell decode attention, and `>32K` two-stage FP8 QSA upper-bound pruning (`kPruneMinBlocks = 8192`) with pruning-aware radix cut.
- **Exact Derived-Residency Budgeting (`SM120 W4Fp4` Default Prefill without KV Starvation):** Replaces generic `1.5×` W8 over-projection (`4,605 MiB`) and FP8 planes with exact `W4Fp4` derived residency accounting on `sm_120a`, auto-resolving **`862,464` pure-VRAM KV tokens** (`--max-num-batched-tokens 4096`) or **`932,416` tokens** (`--max-num-batched-tokens 2048`) alongside `20.23 GiB` GPU weights while keeping **`~6.0–6.4 GiB` free headroom after startup** (`0` preemptions, `0` growth refusals).
- **O(1) L1-Resident Bitset Paged KV Pool + Warm VMM Granules:** Replaces linear free-page vector scans/sorts (`194K+` entries per step) with a 24 KiB L1-resident bitset, incremental elastic granule trackers, 64 warm retained VMM granules, and idle-only allocator trimming — eliminating mid-batch allocator and WSL2 VMM unmap stalls completely.
- **36 GiB Page-Locked DDR5 Shared Prefix + ActiveSpill:** Shares identical repository/system KV + GDN prefixes across agent lanes with byte-level BPE boundary anchoring (`meet_held`), cutting `16K` shared-prefix TTFT from **`869.33 ms` cold to `47.06 ms` warm (`18.5×` speedup, `16,320` tokens reused)**.

### 2. Saturation-First SM120 Compute & Speculation Kernels
- **DFlash-Tapped Context-Banded `PrefillGraphFamily` + `W4Fp4` Tensor Core Prefill:** Captures DFlash-tapped prefill CUDA Graphs across dense `128..2048` + wide `4096` and `32K/128K/256K` QSA bands alongside `W4Fp4` trunk + `AllowA8` shared-expert prefill, pushing uncached cold prefill to **`30,316 tok/s` peak @ 4K**, **`26,147 tok/s` @ 8K**, **`25,732–26,627 tok/s` @ 16K**, **`24,070 tok/s` @ 32K**, **`18,449–19,056 tok/s` @ 64K–71K**, and **`15,685 tok/s` @ 140K** (with **`28,964 tok/s`** aggregate 4x batch prefill).
- **Zero-Rebuild DFlash Graph Topology + Fused SM120 Decode Stack:** Encodes `split_swa`, `chunked_target`, `qsa_sparse`, `qsa_pruned`, `bidir_wide_block`, and `qsa_tile_iters` into DFlash topology keys (`0` `cudaGraphExecUpdateFailure` rebuilds across `1K..262K`); pairs `w8_up_finish_small_t_kernel` MMA, `w8_vocab_pipelined_kernel` (`T=2..32` in-place PDL), fused single-CTA MoE router, `kSparseMoeTrtllmMinTokens = 9` (`small_t` at `B=1 T=8`, TRT-LLM W4A4 at `T >= 9`), 64-chunk split Top-K, and full Blackwell PDL launch chaining.
- **Lossless Default `SuffixBatchTracker` + Adaptive DFlash2:** Device-side bounded suffix automaton overrides repetitive code/structured/long-context drafts on top of DFlash2 (`--spec-adaptive --full-head-draft`), verified 100% losslessly by the target model (`LUMENFOLD_SUFFIX_SPEC=0` to disable; optional `LUMENFOLD_DFLASH_Q4=1` for 4-bit draft weights).
- **Lossless Stochastic Sampling (`T > 0`):** Exact Top-K residual rejection sampling preserves **`97.2%`** of greedy throughput (`358.75 → 348.77 tok/s` across Math/Code/ZH-Thinking at `T=0.6`, and `338.21 tok/s` at `T=1.0`).

### 3. Production Capabilities Verified End-to-End
All benchmarks below were measured with **`--vision --offload-vision`**, **`--thinking-retention all`**, **`--enable-auto-tool-choice`**, **`--full-head-draft`**, and **`--prefix-cache-host-gb 36`** enabled simultaneously. Functional quality checks verify bilingual reasoning (`0.0` repetition), structured JSON tool calls (`get_kv_budget`), greedy KV parity (`math_exact_368=True`), and visual color/region grounding.

---

## Live Uncached Benchmarks (RTX 5090, `cache=0`)

![RTX 5090 Uncached Decode & Prefill Scaling](docs/assets/concurrency-scaling.svg)

**Test Environment:** Single **NVIDIA RTX 5090 32 GB** (`sm_120a`, `1,792 GB/s` GDDR7, driver `621.40`, **CUDA `13.0.88`**), WSL2 Ubuntu 24.04, 78 GiB system RAM, `Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2` (`20.23 GiB` GPU weights + `20.50 GiB` pinned host expert bank). Every benchmark runs unique uncached prompts (`cache=0`) unless explicitly testing shared-prefix hit latency.

### Full Production Stack End-to-End Sweep (`cache=0`, `1K` to `140K` & `2x–8x` Continuous Batching)

Measured on the live production server (`--kv-capacity auto --elastic-kv --kv-admission ondemand --max-num-batched-tokens 4096 --vision --offload-vision --thinking-retention all --enable-auto-tool-choice --full-head-draft --spec-adaptive --prefix-cache-host-gb 36`, resolved **`862,464` pure-VRAM KV tokens**, `0` graph rebuilds, `0` preemptions):

| Scenario | Prompt / Gen Tokens | TTFT | Cold Prefill Rate | Decode Throughput | Latency / Notes |
|---|---:|---:|---:|---:|---|
| **Single Peak (Math / Structured)** | `76` / `128–192` | `40.3 ms` | — | **`656.3 – 797.2 tok/s`** | `10.0–10.3 ms/rnd` (`6.7–8.0 tok/rnd`) |
| **Single `PP 1K` (Python Code)** | `1,097` / `128` | **`44.5 ms`** | **`24,661 tok/s`** | **`305.5 tok/s`** | `TPOT 3.27 ms`, `E2E 0.464 s` |
| **Single `PP 4K` (Python Code)** | `4,376` / `128` | **`170.7 ms`** | **`25,628 tok/s`** *(peak `30,316`)* | **`364.5 tok/s`** | `TPOT 2.74 ms`, `E2E 0.522 s` |
| **Single `PP 8K` (Python Code)** | `8,701` / `128` | **`332.8 ms`** | **`26,147 tok/s`** | **`354.1 tok/s`** | `TPOT 2.82 ms`, `E2E 0.694 s` |
| **Single `PP 16K` (Python Code)** | `17,628` / `128` | **`685.1 ms`** | **`25,732 tok/s`** *(up to `26,627`)* | **`361.1 tok/s`** | `TPOT 2.77 ms`, `E2E 1.039 s` |
| **Single `PP 32K` (Python Code)** | `35,404` / `128` | **`1,470.9 ms`** | **`24,070 tok/s`** | **`372.2 tok/s`** | `TPOT 2.69 ms`, `E2E 1.815 s` |
| **Single `PP 64K` (71K Code)** | `70,956` / `128` | **`3,846.1 ms`** | **`18,449 tok/s`** *(up to `19,056`)* | **`315.8 tok/s`** | `TPOT 3.17 ms`, `E2E 4.251 s` |
| **Single `PP 128K` (140K Code)** | `139,683` / `128` | **`8,905.5 ms`** | **`15,685 tok/s`** | **`255.6 tok/s`** | `TPOT 3.91 ms`, `E2E 9.406 s` |
| **Continuous Batch `2x`** | `~1K × 2` / `128` | **`69.8 ms`** | **`25,686 – 27,756 tok/s`** | **`558.5 – 565.7 tok/s`** | `12.0 ms/rnd`, `E2E 0.529 s` |
| **Continuous Batch `4x`** | `~1K × 4` / `128` | **`123.5 ms`** | **`28,964 tok/s`** | **`781.8 – 843.3 tok/s`** *(lane sum `885.4`)* | `12.1–12.9 ms/rnd`, `E2E 0.779 s` |
| **Continuous Batch `8x`** | `~1K × 8` / `128` | **`263.8 ms`** | **`27,114 tok/s`** | **`1,176.4 – 1,446.8 tok/s`** *(lane sum `1,376.3`)* | `15.1–16.4 ms/rnd`, `E2E 1.136 s`, `0` preemptions |
| **`host_tier` shared prefix** | `16,363` (`16,320` hit) | **`47.06 ms`** warm | `869.3 ms` cold → **`47.1 ms`** warm | — | **`18.5×` TTFT speedup** |

### Design Trade-Offs (Different Workloads, Different Tools)

| Engine / Approach | Primary Strength | Context & Concurrency on 32 GB VRAM | Best Fit |
|---|---|---|---|
| **Lumenfold** | **1–16 concurrent lanes @ 862K–932K NVFP4 VRAM pool**, `30.3K` prefill, `305–372 tok/s` daily (`797 tok/s` peak), **`1,176–1,447 tok/s`** @ 8x | Dynamic `ondemand` CUDA VMM pool + `36 GiB` DDR5 shared prefix (`47.1 ms` 16K hit) | Headless Linux/WSL2 API behind Cloud SOTA orchestrators |
| **Single-Stream / RAM-Offload Runners** *(e.g. `Wallawalla47/Infernix`)* | Peak Windows single-stream greedy latency & streaming 100B+ experts over DDR5/NVMe | Single-user focus or RAM/SSD-streamed >32 GB models | Interactive single-user Windows desktop chat or >32 GB checkpoints |
| **Static-Slot Engines** *(e.g. `llama.cpp`, `Strata`)* | Broad model coverage & portable CPU/GPU GGUF ecosystem | Static `-np` slicing divides total context by concurrency | General-purpose local serving without `sm_120a` / `qwen4exp` specialization |

---

## Build, Convert & Run

### 1. Prerequisites
- NVIDIA Blackwell GPU (**RTX 5090, `sm_120a`**) with **CUDA 13.0+** driver & toolkit (`ptxas` 13.0+ required for SM120 CUTLASS 4.6 block-scaled kernels and >48 KB static SMEM).
- CMake 3.25+, Ninja or GNU Make, C++20 (`g++` 12+), Rust/Cargo (for `llguidance`), Python 3.11+.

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

### 5. Reproduce Benchmarks & Verification
```bash
# Uncached end-to-end latency & concurrency suite
python3 bench/benchmark.py http://127.0.0.1:5094/v1/chat/completions Qwen4-35B-A3B-NVFP4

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
- **Draft model architecture & weights:** `RadixArk/Qwen4-35B-A3B-Dflash2`
