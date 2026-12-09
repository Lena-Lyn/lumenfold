# Why Lumenfold Exists: Beyond Single-Stream Benchmarks

*Language: **English** | [中文版 (Chinese)](architecture.zh-CN.md)*

![Beyond Single-Stream Benchmarks: Cloud SOTA + Local 5090 Worker Pool](assets/distributed-worker-pool.svg)

Most discussions around running LLMs on a 32 GB RTX 5090 focus on **single-stream interactive benchmarks**: disable `<think>`, pin `temperature=0`, send one short prompt, and measure peak `tok/s`—or stream a 100B+ checkpoint over PCIe/DDR5 so one conversation feels slightly smarter.

**Lumenfold targets a different workload:** turning one 32 GB GPU into an **elastic, high-context concurrent worker pool** orchestrated by a Cloud SOTA planner.

---

## 1. The Core Thesis: Cloud Frontier Control Plane + Local 5090 Worker Pool

Once local inference is wired into real software engineering and research pipelines, single-stream trophy numbers quickly stop dominating system value:

1. **The Memory-Bandwidth Wall (Why Concurrency Multiplies Useful Work)**
   - An RTX 5090 provides **1,792 GB/s** of GDDR7 bandwidth. During single-request decode (`B = 1`), streaming **`20.23 GiB`** of GPU-resident weights yields a single decode lane (`348.3–489.8 tok/s` uncached depending on domain & temperature).
   - When an orchestrator fans out **4 to 8 concurrent workorders**, the GPU amortizes that weight read across active lanes: aggregate decode scales to **`679.7–839.1 tok/s`** at `4×` (including **`545.6 tok/s`** with **4×64K (`261K`)** live KV!) and **`1,152.3 tok/s`** at `8×2K`—all with `vision`, `<think>`, and `T=0.6` sampling enabled.

2. **Desktop MapReduce: Protecting Cloud SOTA Context**
   - **Cloud SOTA (Control Plane / Reduce):** Frontier models excel at planning and synthesis, but degrade when flooded with hundreds of kilobytes of raw logs or source files.
   - **Local 5090 Pool (Execution Plane / Map):** For electricity cost alone, the orchestrator dispatches parallel verification, extraction, and code-audit lanes and reduces compact diffs back to the frontier brain.

---

## 2. Explicit Design Trade-Offs (Apples vs. Oranges)

| Design Axis | Single-Stream / RAM-Offload Runners | **Lumenfold (Cloud-Orchestrated Concurrent Pool)** |
|---|---|---|
| **Primary Metric** | Peak `T=0` single-request latency or streaming >32 GB checkpoints over RAM/SSD | **Full-stack multi-lane aggregate goodput** (`vision + <think> + T>0 sampling`) |
| **Context & Slot Allocation** | Static `-np` / `--batch` slicing divides total context by concurrency | **Elastic NVFP4 VRAM pool (`805,952` KV tokens)** shared dynamically across `1–16` lanes (`ondemand`) |
| **Prefill Acceleration vs. Capacity** | Static A16 prefill prioritizes max KV ceiling (`~1M`) over prefill compute | Default **`AllowA8` FP8 prefill** (`1,222 MiB` derived planes, up to **`22.3K tok/s`** prefill, `6.17 GiB` headroom) + `LUMENFOLD_QWEN4_PREFILL_A16=1` opt-back |
| **Multi-Lane Speculation** | Fixed draft length `k` or sharp collapse under concurrent load | **Concurrency-aware DFlash2 + Q4 tiles + Suffix Automaton**: lossless `T>0` rejection (`97.2%` of greedy @ `T=0.6`) |
| **Mixed Workload Isolation** | Large background prefills stall active streams for hundreds of ms | **Micro-sliced prefill + `overtake_share`**: active decode ITL stays **`13.4 ms` p50 / `47.7–49.3 ms` p95** under `10.8K tok/s` 16K prefill |

> *Credit where due:* Projects such as `Wallawalla47/Infernix` push Windows native drivers, `Dense8`/2-bit drafting, and DDR5/NVMe expert streaming for 100B+ checkpoints remarkably far. Lumenfold optimizes the complementary architecture: **Linux/WSL2 headless API orchestration, SM120 FP8 prefill + NVFP4 KV, non-degrading `4–8+` lane throughput, and 36 GiB DDR5 prefix caching.**

---

## 3. Balanced Context Hierarchy (`32 GB VRAM + 36 GiB Page-Locked DDR5`)

1. **805,952 Pure-VRAM NVFP4 Tokens + `60 MiB` CUDA VMM (`6.17 GiB` Free After Startup)**
   - **SM120 Tensor-Core NVFP4 FlashAttention-2** (hardware `cvt.rn.f16x2.e2m1x2`) + **Group-32 FP8 QSA Indexer** cuts full-attention KV pages from `614 KB` to `491 KB`.
   - Exact target-level derived-plane accounting (`Package::projected_derived_residency_bytes`) reserves only the **`1,222 MiB`** actually materialized by dense trunk FP8 prefill projections rather than `1.5×` over all W8 objects (`4,605 MiB`), unlocking **`805,952` KV tokens** (`12,593` pages, **`780,281` `max_model_len`**) with **`512K` (`522,053` tok)** end-to-end uncached verified (`66.8%` pool utilization, `2,311 MiB` VRAM still free).

2. **Cross-Request Shared Prefix Cache (`47.06 ms` TTFT on 16K)**
   - Shared repository/system prefixes are stored once across agents with byte-level BPE boundary anchoring (`meet_held`). Measured across filler interference on a `16,363`-token prompt, TTFT drops from **`869.33 ms` cold to `47.06 ms` warm (`18.5×` speedup, `16,320` tokens reused)**.

3. **On-Demand Admission + 36 GiB DDR5 `ActiveSpill`**
   - Under `--kv-admission ondemand`, `60 MiB` CUDA VMM auxiliary granules allocate on demand per sequence and overflow over PCIe 5.0 into `36 GiB` page-locked DDR5 (`0` preemptions and `0` growth refusals across the entire `multi` and `512K` suite).

---

## 4. SM120 Kernel & Scheduling Highlights

![RTX 5090 Uncached Decode & Prefill Scaling](assets/concurrency-scaling.svg)

- **Direct Column-Major `AllowA8` Prefill (`w8a8_gemm_store`) + Capture-Safe `W4Fp4`:** Eliminates intermediate BF16 staging across dense trunk layers (`22,318 tok/s` @ `4K`, `19,388 tok/s` @ `16K`, `12,730 tok/s` @ `64K`, `9,504 tok/s` @ `128K`).
- **Q4 DFlash2 Drafting + GPU `SuffixBatchTracker`:** `w8_q4` compresses DFlash2 layers into `q4_tile` blocks with zero-copy `context_key`/`context_value` aliasing onto `query_key_value`, paired with 32-chunk split Top-K and GPU suffix continuation overrides (`suffix_proposer.h`).
- **CUDA 13 PDL + 32-bit `causal_conv1d` Dispatch:** Hardware `PDL` overlaps GDN recurrent/chunked launches and TRT-LLM MoE steps (`T >= 9`) inside CUDA Graphs, while unsigned 32-bit block math in `causal_conv1d.cu` eliminates 64-bit `sdiv` instructions and `sm_120a` miscompiles.
- **Lossless Stochastic Sampling (`T > 0`):** Top-K residual rejection sampling keeps **`97.2%`** of greedy throughput (`358.75 → 348.77 tok/s` @ `T=0.6`; `338.21 tok/s` @ `T=1.0`).

---

*See the root [`README.md`](../README.md) ([中文版](../README.zh-CN.md)) for full verified benchmark tables, build commands, and [`bench/benchmark.py`](../bench/benchmark.py).*
