# Why Lumenfold Exists: Beyond Single-Stream Benchmarks

*Language: **English** | [中文版 (Chinese)](architecture.zh-CN.md)*

![Beyond Single-Stream Benchmarks: Cloud SOTA + Local 5090 Worker Pool](assets/distributed-worker-pool.svg)

Most discussions around running LLMs on a consumer GPU (such as a 32 GB RTX 5090) focus on **single-stream interactive chat benchmarks**: disable `<think>`, pin `temperature=0`, fire one short prompt, and measure peak `tok/s`—or offload a 100B+ checkpoint across system RAM so a single conversation feels slightly smarter.

**Lumenfold was built for a different problem:** turning one 32 GB consumer GPU into an **elastic, 1M-context concurrent worker pool** driven by a Cloud SOTA orchestrator.

---

## 1. The Core Thesis: Cloud Frontier Brain + Local Concurrent Worker Pool

When you integrate local inference into real software engineering, research, and agentic pipelines, single-stream trophy numbers stop mattering quickly:

1. **The Memory-Bandwidth Wall (Why Single-Stream Leaves Silicon Idle)**
   - An RTX 5090 has **1,792 GB/s** of GDDR7 bandwidth. During single-request decode (`B = 1`), the GPU must stream **~20.7 GiB** of resident MoE weights from VRAM just to advance one lane by one verification step.
   - When an orchestrator fans out **4 to 16 concurrent subtasks**, the hardware **amortizes that exact weight read across active lanes**. On uncached `Qwen4-35B-A3B-NVFP4` with full `<think>`, vision, and `T=0.6` sampling enabled, single-stream Python coding runs at **`349.1 dec tok/s`**, while 4 concurrent tasks reach **`949.2 dec tok/s`** (`769.1` end-to-end wall), 8 concurrent lanes reach **`1,165.1 dec tok/s`**, and 16 lanes reach **`1,468.8 dec tok/s`** (or up to **`1,991.4 dec tok/s`** with `--lm-head-draft`).

2. **Desktop MapReduce: Protecting Cloud SOTA Context**
   - **Cloud SOTA (Control Plane / Reduce):** Frontier models excel at planning, debugging, and final synthesis, but they are expensive, rate-limited, and degrade when flooded with 200 KB of raw build logs or source trees.
   - **Local 5090 Worker Pool (Execution Plane / Map):** For essentially the cost of electricity, the orchestrator dispatches 4–16 independent workorders in parallel—repo audits, paper extraction, screenshot checks, or unit-test generation—and pulls back compact, verified diffs and summaries in seconds.

---

## 2. Explicit Design Trade-Offs (Apples vs. Oranges)

No engine maximizes every axis simultaneously. Performance comes from choosing what to optimize for:

| Design Axis | Single-User / Greedy Peak / Offloaded Large-Model Runners | **Lumenfold (Cloud-Orchestrated 1M Worker Pool)** |
|---|---|---|
| **Primary Goal** | Lowest single-request latency (`T=0` greedy, e.g. `Dense8` or 125B streamed from RAM/NVMe) | **Multi-lane aggregate goodput** with `vision + <think> + T>0 sampling` preserved |
| **Context & Slot Policy** | Static `-np` / `--batch` slicing (`llama.cpp`, `Strata`), or `262K`–`800K` INT8 KV ceilings | **Dynamic 1M pure-VRAM elastic pool (`1,072,000` KV tokens)** shared across `1..16` lanes with zero pre-slicing |
| **Multi-Lane Speculation** | Fixed draft `k`, or small verify caps that drop early under multi-lane load | **Concurrency-aware DFlash2**: `k=7` at `B<=2`, online `{3,7}` bandit at `B=3..8`, `k=0` at `B>8`; Q4 drafter + split Top-K |
| **Mixed Workload Isolation** | Background long prefills stall active decode lanes for hundreds of milliseconds | **Micro-sliced prefill + `overtake_share`**: `68.6 ms` p95 decode ITL under a 16K prefill; `191 ms` short-turn overtake |
| **Memory Placement on 32 GB** | Streams 100B+ routed experts from DDR5/SSD (`~170–204 tok/s` single, `262K` ctx) | Keeps `Qwen4-35B-A3B-NVFP4` **100% VRAM-resident**, leaving `7.75 GiB` idle headroom beside 1M KV |

> *Credit where due:* Community engines such as `Wallawalla47/Infernix` push single-stream Windows latency (`~3.7–4.7 ms/step`) and RAM/NVMe expert offloading for 100B+ checkpoints remarkably far. For single-user Windows desktop chat or running models larger than VRAM, that is the right tool. Lumenfold exists for the complementary workload: **Linux/WSL2 headless API orchestration, 1M pure-VRAM NVFP4 KV, non-degrading 4–16 lane throughput, and DDR5 state virtualization.**

---

## 3. Giving Every Lane Equivalent 1M Context

Physically, 32 GB of GDDR7 cannot hold four independent 1M KV caches simultaneously (~40 GB required). Lumenfold makes orchestrated agents *behave* as if each lane has massive context through a three-tier memory hierarchy:

1. **Compact 1M Pure-VRAM Pool + 60 MiB CUDA VMM (`7.75 GiB` Idle Headroom)**
   - **SM120 Tensor-Core NVFP4 FlashAttention-2** (using hardware `cvt.rn.f16x2.e2m1x2` KV decode) paired with a **Group-32 FP8 QSA Indexer** shrinks full-attention KV pages by 20% (`614 KB → 491 KB`), fitting **1,046,452–1,048,576 tokens** inside 32 GB VRAM.
   - Isolating GDN linear-attention recurrent state and DFlash2 draft state into **60 MiB CUDA VMM granules** keeps idle auxiliary state around `120 MiB` instead of pre-allocating gigabytes across 16 empty slots.

2. **Cross-Request Shared Prefix Cache (`44.7 ms` TTFT on 16K)**
   - When 4–16 orchestrated agents analyze the same repository, schema, or codebase, shared KV + GDN prefix chunks are stored once and reused across requests. Measured on a 16,363-token shared prompt, TTFT drops from **`1,059.9 ms` cold to `44.7 ms` warm (`23.7×` speedup)**.
   - Byte-level BPE boundary anchoring (`meet_held`) recovers retained prefixes even when appended tokens merge across a prior turn's token boundary.

3. **On-Demand Admission + Page-Locked DDR5 `ActiveSpill`**
   - Under `--kv-admission ondemand`, total active capacity grows page-by-page across whichever lanes need it, and overflows asynchronously over PCIe 5.0 into **24–36 GiB of page-locked DDR5** for zero-recomputation restoration.

---

## 4. SM120 Kernel & Concurrency Design

![RTX 5090 Uncached Decode Scaling](assets/concurrency-scaling.svg)

Lumenfold keeps adaptation inside the engine rather than asking the orchestrator to guess flags per call:

- **Zero-Loss Q4 DFlash2 Drafting + Split Top-K:** The 5-layer DFlash2 drafter executes `W8` projections from quantized `q4_tile` blocks while the full-precision target verifies every draft token, paired with a 32-chunk split Top-K kernel and `uint4` context walk.
- **Width-Matched Kernel Selection:** Routed NVFP4 MoE switches from `W4A16` (`T <= 8`, keeping `B=1` DFlash2 free of TRT-LLM small-M overhead at `8.7–9.0 ms/step`) to `TRT-LLM W4A4` at `T >= 9` (`B=4..16`), while `W8` projections split across `T <= 8` (`simt_r8_c4`) and `T = 9..16` (`w8_small_t` for wide fused QKV/GDN inputs, `w8_consistent` Split-K for deep-K outputs).
- **Lossless `T > 0` Stochastic Sampling:** Exact Top-16 residual rejection sampling retains **96.4%** of greedy speed (`367.2 → 354.1 dec tok/s` across 4 domains at `T=0.6`, and `339.9 dec tok/s` with `0.0` repetition at `T=1.0`).
- **Short-Turn Overtake (`overtake_share`):** Bounded prefill overtake lets short tool calls and conversational turns finish in **`191 ms`** behind an active 16K background prefill, while keeping concurrent decode ITL bounded to **`68.6 ms` p95**.

---

*See the root [`README.md`](../README.md) for full benchmark tables, build instructions, and [`bench/benchmark.py`](../bench/benchmark.py).*
