# Why Lumenfold Exists: Beyond Single-Stream Benchmarks

*Language: **English** | [中文版 (Chinese)](architecture.zh-CN.md)*

![Cloud SOTA Orchestrator + Local 5090 Worker Pool](assets/distributed-worker-pool.svg)

Most discussions around running LLMs on a consumer GPU (such as a 32 GB RTX 5090) revolve around **single-stream interactive chat benchmarks**: type one short prompt, turn off `<think>`, set `temperature=0`, measure peak `tok/s`, or offload a 100B+ checkpoint into system RAM so a single conversation feels slightly smarter.

**Lumenfold was built for a different problem entirely:** turning a single 32 GB consumer GPU into an **elastic, multi-lane distributed worker node** driven by a Cloud SOTA orchestrator.

---

## 1. The Core Thesis: Cloud Frontier Brain + Local Concurrent Worker Pool

When you actually use LLMs for real engineering, research, and agentic pipelines on home hardware, single-stream trophy numbers stop mattering very quickly:

1. **The Memory-Bandwidth Wall (Why Single-Stream Leaves Silicon Starving)**
   - An RTX 5090 has **1,792 GB/s** of GDDR7 bandwidth. During single-request decode (`batch = 1`), the GPU must stream **~20.7 GiB** of resident MoE weights from VRAM just to advance one lane by one verification round.
   - When an orchestrator dispatches **4 to 8 concurrent subtasks**, the hardware **amortizes that exact same weight read across every active lane**. On uncached `Qwen4-35B-A3B-NVFP4` with full `<think>` and `T=0.6` sampling enabled, single-stream Python coding runs at `~300 tok/s`, whereas 4 concurrent unique coding tasks deliver **`627–759 tok/s` aggregate** (`1,020–1,194 tok/s` on structured math/tables) while every single lane still sustains `~160–325 tok/s`.

2. **Desktop MapReduce: Keeping the Cloud SOTA Context Clean**
   - **Cloud SOTA (Control Plane / Reduce):** Frontier models are unmatched at planning, hard debugging, and final judgment—but they are expensive, rate-limited, and degrade when flooded with 200 KB of raw logs or source files.
   - **Local 5090 Worker Pool (Execution Plane / Map):** For essentially the cost of electricity, the orchestrator fans out 2–8 independent workorders in parallel—multi-paper extraction, codebase call-graph audits, screenshot inspection, or unit-test drafting—and pulls back compact, structured outputs in a few seconds.

---

## 2. Two Different Design Philosophies (Apples vs. Oranges)

Instead of competing on generic "fastest single-shot greedy demo", different 5090 engines optimize for fundamentally different workloads:

| Design Axis | Single-User / Greedy Peak / Offloaded Large-Model Setups | **Lumenfold (Cloud-Orchestrated Concurrent Worker Pool)** |
|---|---|---|
| **Primary Metric** | Lowest single-request latency (`T=0` greedy, e.g. `Dense8` or 125B streamed from RAM/NVMe) | **Multi-lane aggregate goodput** with `vision + <think> + T>0 sampling` preserved |
| **Context & Slot Policy** | Static `--batch` / per-slot slicing (`llama.cpp`, `Strata`), or `262K`–`800K` INT8 KV ceiling | **Dynamic 1M pure-VRAM elastic pool (`1,071,936` KV tokens)** shared across `1..16` lanes with **zero static per-lane slicing** |
| **Multi-Lane Speculation** | Fixed draft `k`, or resident verify width caps that drop to plain decoding at `5+` lanes | **Zero-touch concurrency-aware DFlash2**: locks `k=7` at `B<=2`, adapts `{3,7}` online at `B=3..8`, drops to `k=0` at `B>8` |
| **Mixed Workload Isolation** | Background long prefills stall active decode lanes for hundreds of milliseconds | **Micro-sliced prefill** bounds active-lane max ITL to **`71 ms`** even while ingesting a 23K prompt (`12.2K tok/s`) |
| **Model Choice on 32 GB** | Streams 100B+ routed experts from DDR5/SSD (`~170–204 tok/s` single, `~169` 2-way, `262K` ctx) | Keeps `Qwen4-35B-A3B-NVFP4` **100% resident in VRAM** so all lanes share GPU bandwidth at full speed, leaving `8.15 GiB` idle headroom |

> *Honest credit:* Community engines such as `Wallawalla47/Infernix` achieve impressive single-stream step times (`~3.7–4.7 ms/step`) via Windows bare-metal CUDA, `Dense8` dense quantization, 2-bit head screening, and RAM/NVMe expert streaming. If your goal is single-user Windows desktop chat or running 125B `Qwen3.8-Flash-Next` offloaded to RAM, Infernix is an excellent tool. Lumenfold exists specifically for the opposite corner: **Linux/WSL2 headless API orchestration, 1M pure-VRAM NVFP4 KV, non-degrading 4–8 lane speculation, and DDR5 virtual-memory state spillover.**

---

## 3. Making Every Lane Act Like It Has 1M Context (Without Pre-Slicing VRAM)

Physically, 32 GB of GDDR7 cannot hold four independent 1M KV caches simultaneously (~40 GB needed). What makes orchestrated workers *behave* as if each lane has massive effective context without fighting over VRAM is a **three-tier virtual-memory hierarchy**:

1. **Compact 1M Pure-VRAM Pool + Elastic VMM (`8.15 GiB` Idle Headroom)**
   - **SM120 Tensor-Core NVFP4 FlashAttention-2** paired with a **Group-32 FP8 QSA Indexer** shrinks full-attention KV pages by 20% (`614 KB → 491 KB`), fitting **1,071,936 tokens (exact 1M usable)** inside 32 GB VRAM.
   - Isolating hybrid linear-attention (GDN) and draft auxiliary buffers into **60 MiB CUDA VMM granules** reduces idle auxiliary allocation from `3,000 MiB` down to `120 MiB`.

2. **Shared-Prefix Deduplication (`~55 ms` TTFT)**
   - In multi-agent workflows, 4 to 8 workers very frequently analyze the **same** repository, specification, or long context. Cross-request prefix caching stores that shared prefix **once** in KV/GDN state and reuses it across concurrent workers in **~55 ms**—effectively giving every worker access to the entire shared codebase without multiplying VRAM usage by `N`.

3. **Page-Locked DDR5 `ActiveSpill` (OS Swap, Without Thrashing)**
   - Combined with `--kv-admission ondemand` (no pre-cut slots), bursts that exceed 1M total active tokens asynchronously spill inactive hybrid state (GDN recurrent transitions + sparse KV + local DFlash2 state) into **24–36 GiB of page-locked DDR5** over PCIe 5.0 and restore on demand with zero recomputation.

---

## 4. Zero-Touch Concurrency-Aware Speculation & Tail-Latency Isolation

An orchestrator should **never** have to guess engine flags per request (`--draft-tokens 3` vs `7`, etc.). Lumenfold handles regime changes inside the runtime:

- **`B <= 2` (Urgent single or dual stream):** Locked directly to `k = 7` (`--full-head-draft`) with zero calibration probe overhead.
- **`B = 3..8` (Concurrent worker pool):** Online bandit per `(batch, context_band)` choosing strictly over `{3, 7}`—preventing `k=0/1` probes from dragging throughput down while automatically promoting from `k=3` (`~627–759 tok/s` coding) to `k=7` (`~1,020–1,194 tok/s` structured math).
- **`B = 9..16` (High fan-out burst):** Drops cleanly to `k = 0` target-only decode.
- **Exact `T > 0` Stochastic Sampling + Mixed Prefill Slicing:** Exact Top-16 residual rejection sampling preserves temperature/top-p/top-k distributions losslessly, while prefill micro-slicing keeps streaming latency smooth (`71 ms` max ITL vs `1,382 ms` un-sliced) when heavy contexts arrive mid-generation.

---

*See the root [`README.md`](../README.md) for full uncached benchmarks (`cache=0`), hardware disclosures, build steps, and [`bench/benchmark.py`](../bench/benchmark.py).*
