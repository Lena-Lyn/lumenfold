# Lumenfold

*Turn a single 32 GB RTX 5090 into a Cloud-orchestrated, long-context concurrent worker pool.*

English | [简体中文](README.zh-CN.md)

**Lumenfold** is a specialized C++/CUDA serving engine engineered specifically for **NVIDIA Blackwell (RTX 5090, `sm_120a`, CUDA 13.0+)** and **Qwen4 (`qwen4exp`) hybrid-attention MoE models** (`Qwen4-35B-A3B-NVFP4` paired with `RadixArk/Qwen4-35B-A3B-Dflash2`).

Instead of stripping `<think>` reasoning, locking `temperature=0`, slicing static `-np` slots, or streaming layers over PCIe to chase single-stream synthetic benchmarks, **Lumenfold is built for distributed desktop productivity**: serving **1 to 16 dynamic concurrent agent lanes** behind a Cloud SOTA orchestrator, with **805,952 pure-VRAM NVFP4 KV tokens** (up to `512K+` uncached single-stream verified), **36 GiB page-locked DDR5 prefix virtualization**, and full **multimodal vision / `<think>` / tool-calling / lossless stochastic sampling (`T > 0`)** kept active at once.

- **Architecture Deep Dive:** [Why Lumenfold Exists: Beyond Single-Stream Benchmarks (EN)](docs/architecture.md) · [为什么做 Lumenfold：脱离单路跑分的架构取舍（中文）](docs/architecture.zh-CN.md)

![Beyond Single-Stream Benchmarks: Cloud SOTA + Local 5090 Worker Pool](docs/assets/distributed-worker-pool.svg)

> **Provenance & Target Scope**
> - **Independent Apache-2.0 derivative:** Derived from [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, originally built on [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), adapting MIT components from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis). Not affiliated with or endorsed by Invergent SA; see [`NOTICE`](NOTICE).
> - **Hardware & toolchain target:** Built strictly for **RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux / WSL2 + `qwen4exp`**. Older GPU architectures (`sm_80`/`sm_89`), CUDA 12.x toolchains (`ptxas` 12.8 lacks `sm_120a` SMEM >48 KB & macro support), and native Windows builds are unsupported.

---

## Core Architecture & SM120 Optimizations

### 1. Memory Virtualization & High-Capacity Pure-VRAM Pool
- **SM120 NVFP4 FlashAttention-2 + FP8 QSA Indexer:** Compresses full-attention KV pages from `614,400 B` to `491,520 B` (`64 tokens/page`) via 8:1 GQA sharing, hardware `e2m1x2` inline decode, and two-stage Group-32 FP8 QSA sparse pruning.
- **Exact Derived-Residency Budgeting (`AllowA8` FP8 Prefill without KV Starvation):** Replaces generic `1.5×` W8 over-projection (`4,605 MiB`) with exact trunk-layer accounting (`1,222 MiB` actual derived FP8 planes on `qwen4exp`), auto-resolving **`805,952` pure-VRAM KV tokens** (`12,593` pages, `max_model_len = 780,281`) alongside `20.23 GiB` GPU weights while leaving **`6.17 GiB` free headroom after startup** (`0` preemptions and `0` growth refusals across the entire `512K` & `8×` concurrency suite). *(Need maximum native context instead of FP8 prefill? Set `LUMENFOLD_QWEN4_PREFILL_A16=1` to trade FP8 prefill planes for even more KV pages.)*
- **60 MiB CUDA VMM Elastic Planes & Zero Static Slicing:** Isolates GDN linear-attention recurrent state and DFlash2 local state into dynamic `60 MiB` CUDA VMM granules under `--kv-admission ondemand`.
- **36 GiB Page-Locked DDR5 Shared Prefix + ActiveSpill:** Shares identical repository/system KV + GDN prefixes across agent lanes with byte-level BPE boundary anchoring (`meet_held`), cutting `16K` shared-prefix TTFT from **`869.33 ms` cold to `47.06 ms` warm (`18.5×` speedup, `16,320` tokens reused)**.

### 2. Saturation-First SM120 Compute & Speculation Kernels
- **Direct Column-Major `AllowA8` Prefill (`w8a8_gemm_store` + Capture-Safe `W4Fp4`):** Routes `qwen4exp` trunk projections (`T >= 32`) directly into column-major FP8/FP4 W8A8/W4A4 GEMMs without intermediate BF16 buffers, pushing uncached cold prefill to **`22,318 tok/s` @ 4K**, **`19,388 tok/s` @ 16K**, **`15,620–15,674 tok/s` @ 31K–32K**, and **`12,730 tok/s` @ 64K**.
- **Hardware-Matched MoE, GDN PDL & Conv1d Fixes:** Switches routed NVFP4 MoE dynamically between `W4A16` (`T <= 8`, avoiding TRT-LLM launch overhead during single-lane DFlash2 verify) and `TRT-LLM W4A4 PDL` (`T >= 9`), eliminates 64-bit integer division (`ptxas sm_120a` miscompile) in `causal_conv1d_silu`, and overlaps GDN recurrent/chunked launches via CUDA 13 Programmatic Dependent Launch (`PDL`) inside CUDA Graphs.
- **Zero-Copy Q4 DFlash2 Drafter + GPU `SuffixBatchTracker`:** Compresses DFlash2 `W8` layers to `q4_tile` blocks with zero-copy `context_key`/`context_value` aliasing onto `query_key_value`, paired with 32-chunk split Top-K reduction and device-side `SuffixBatchTracker` periodic continuation overrides (`--spec-adaptive` + `--full-head-draft`).
- **Lossless Stochastic Sampling (`T > 0`):** Exact Top-K residual rejection sampling preserves **`97.2%`** of greedy throughput (`358.75 → 348.77 tok/s` across Math/Code/ZH-Thinking at `T=0.6`, and `338.21 tok/s` at `T=1.0`).

### 3. Production Capabilities Verified End-to-End
All benchmarks below were measured with **`--vision --offload-vision`**, **`--thinking-retention all`**, **`--enable-auto-tool-choice`**, **`--full-head-draft`**, and **`--prefix-cache-host-gb 36`** enabled simultaneously. Functional quality checks verify bilingual reasoning (`0.0` repetition), structured JSON tool calls (`get_kv_budget`), greedy KV parity (`math_exact_368=True`), and visual color/region grounding.

---

## Live Uncached Benchmarks (RTX 5090, `cache=0`)

![RTX 5090 Uncached Decode & Prefill Scaling](docs/assets/concurrency-scaling.svg)

**Test Environment:** Single **NVIDIA RTX 5090 32 GB** (`sm_120a`, `1,792 GB/s` GDDR7, driver `621.40`, **CUDA `13.0.88`**), WSL2 Ubuntu 24.04, 78 GiB system RAM, `Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2` (`20.23 GiB` GPU weights + `20.50 GiB` pinned host expert bank). Every benchmark runs unique uncached prompts (`cache=0`) unless explicitly testing shared-prefix hit latency.

### Standard `bench/benchmark.py` Matrix (`cache=0`, Full Production Stack)

| Workload | Prompt / Gen Tokens | TTFT (Prefill) | Decode Throughput | Notes |
|---|---:|---:|---:|---|
| `1x_ZH_Chat_T0.6` | `90` / `600` | `56.7 ms` | **`240.8 tok/s`** | Thinking ON, `T=0.6` |
| `1x_Python_Code_T0.6` | `79` / `1400` | `42.8 ms` | **`348.3 tok/s`** | Thinking ON, `T=0.6` |
| `1x_Math_Step_T0.6` | `123` / `600` | `41.0 ms` | **`457.5 tok/s`** | Thinking + Answer, `T=0.6` |
| `1x_Math_Step_T0` | `93` / `600` | `40.9 ms` | **`489.8 tok/s`** | Greedy `T=0` |
| `1x_31K_Cold_Prefill` | `31,094` / `200` | `1,990.7 ms` (`15,619.7 tok/s`) | **`481.4 tok/s`** | 31K uncached prompt |
| `4x_Python_Code_T0.6` | `232` / `4400` | — | **`679.7 dec`** (`671.7 e2e`, `6.55 s`) | Lanes: `182.5 / 170.0 / 198.9 / 200.1` |
| `4x_MathStruct_T0` | `300` / `2800` | — | **`839.1 dec`** (`821.4 e2e`, `3.41 s`) | Lanes: `232.2 / 228.3 / 229.9 / 209.9` |

### Concurrency, Mixed Prefill Isolation & Long Context Scaling (`512` to `512K`)

| Suite / Scenario | Prompt × Concurrency | Cold Prefill Rate | Aggregate / Lane Decode | Speculative & Latency Telemetry |
|---|---|---:|---:|---|
| **`4x2k_dec1024`** (`T=0.6`) | `~2K × 4` (`4,096` gen) | — | **`746.0 tok/s`** (`wall 6.18 s`) | `10.08 tok/round`, `avg_batch=3.79` |
| **`4x8k_dec512`** (`T=0.6`) | `~8K × 4` (`2,048` gen) | — | **`670.2 tok/s`** (`wall 4.77 s`) | `9.51 tok/round`, `avg_batch=3.84` |
| **`4x16k_dec512`** (`T=0.6`) | `~16K × 4` (`2,048` gen) | — | **`641.5 tok/s`** (`wall 7.08 s`) | `9.25 tok/round`, `avg_batch=3.80` |
| **`4x64k_dec256`** (`261K` live KV) | `~64K × 4` (`1,024` gen) | — | **`545.6 tok/s`** (`wall 25.05 s`) | `8.95 tok/round`, `0` preemptions |
| **`8x2k_dec512`** (`T=0.6`) | `~2K × 8` (`4,096` gen) | — | **`1,152.3 tok/s`** (`wall 4.78 s`) | `19.47 tok/round`, `avg_batch=6.87` |
| **`dflash_sampling`** (Math/Code/ZH) | 3-domain average | — | `T=0`: **`358.75`** · `T=0.6`: **`348.77`** · `T=1.0`: **`338.21`** | **`97.2%`** greedy speed at `T=0.6`; Math `T=1.0`: `471.86 tok/s` |
| **`mixed` isolation** | `1×16K` prefill + `2×2K` dec | `10,774.4 tok/s` | `209.59 / 184.34 tok/s` | Decode ITL: **`13.4 ms` p50 / `47.72–49.27 ms` p95** |
| **`host_tier` shared prefix** | `16,363` prompt (`16,320` hit) | `869.33 ms` cold → **`47.06 ms`** warm | — | **`18.5×` TTFT speedup** across filler requests |
| **Single `4K` / `16K` / `64K`** | `4,110` / `16,374` / `65,334` | **`22,318` / `19,388` / `12,730 tok/s`** | `254.9 / 266.9 / 218.7 tok/s` | TTFT: `184.2 ms` / `844.6 ms` / `5.13 s` |
| **Single `128K` / `256K` / `512K`** | `130,836` / `261,939` / `522,053` | `9,504` / `7,260` / `5,131 tok/s` | `200.8` / `112.7` / **`180.8 eng`** (`83.1 e2e`) | At `522K` live KV: `66.8%` pool used, `2,311 MiB` VRAM still free |

### Design Trade-Offs (Different Workloads, Different Tools)

| Engine / Approach | Primary Strength | Context & Concurrency on 32 GB VRAM | Best Fit |
|---|---|---|---|
| **Lumenfold** | **1–16 concurrent lanes @ 806K NVFP4 VRAM pool**, `T>0` lossless DFlash2 + Vision + `<think>`, **`1,152 tok/s`** @ 8x | Dynamic `ondemand` CUDA VMM pool + `36 GiB` DDR5 shared prefix (`47.1 ms` 16K hit) | Headless Linux/WSL2 API behind Cloud SOTA orchestrators |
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
