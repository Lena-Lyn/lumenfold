# Why Lumenfold Exists: Beyond Single-Stream Benchmarks

*Language: **English** | [中文版 (Chinese)](architecture.zh-CN.md)*

![Beyond Single-Stream Benchmarks: Cloud SOTA + Local 5090 Worker Pool](assets/distributed-worker-pool.svg)

Most discussions around running LLMs on a 32 GB RTX 5090 focus on **single-stream interactive benchmarks**: disable `<think>`, pin `temperature=0`, send one short prompt, and measure peak `tok/s`—or stream a 100B+ checkpoint over PCIe/DDR5 so one conversation feels slightly smarter.

**Lumenfold targets a different workload:** turning one 32 GB GPU into an **elastic, `862K–932K` pure-VRAM concurrent worker pool** orchestrated by a Cloud SOTA planner.

---

## 1. The Core Thesis: Cloud Frontier Control Plane + Local 5090 Worker Pool

Once local inference is wired into real software engineering and research pipelines, single-stream trophy numbers quickly stop dominating system value:

1. **The Memory-Bandwidth Wall (Why Concurrency Multiplies Useful Work)**
   - An RTX 5090 provides **1,792 GB/s** of GDDR7 bandwidth. During single-request decode (`B = 1`), streaming **`20.23 GiB`** of GPU-resident weights yields a single decode lane (`297–373 tok/s` across `1K–64K` Python code; `590–797 tok/s` structured/math peak).
   - When an orchestrator fans out **4 to 8 concurrent workorders**, the GPU amortizes that weight read across active lanes: aggregate decode scales to **`850–1,058 tok/s`** at `4×` and **`1,292–1,447 tok/s`** at `8×`—with `vision`, `<think>`, tool calling, and lossless sampling active and **`0` preemptions / `0` graph rebuilds**.

2. **Desktop MapReduce: Protecting Cloud SOTA Context**
   - **Cloud SOTA (Control Plane / Reduce):** Frontier models excel at planning and synthesis, but degrade when flooded with hundreds of kilobytes of raw logs or source files.
   - **Local 5090 Pool (Execution Plane / Map):** For electricity cost alone, the orchestrator dispatches parallel verification, extraction, and code-audit lanes and reduces compact diffs back to the frontier brain.

---

## 2. Explicit Design Trade-Offs (Apples vs. Oranges)

| Design Axis | Single-Stream / RAM-Offload Runners | **Lumenfold (Cloud-Orchestrated Concurrent Pool)** |
|---|---|---|
| **Primary Metric** | Peak `T=0` single-request latency or streaming >32 GB checkpoints over RAM/SSD | **Full-stack multi-lane aggregate goodput** (`vision + <think> + T>0 sampling`) |
| **Context & Slot Allocation** | Static `-np` / `--batch` slicing divides total context by concurrency | **Elastic NVFP4 VRAM pool (`862,464` KV tokens)** shared dynamically across `1–16` lanes (`512K` uncached verified @ `207.4 tok/s`, `2,570 MiB` VRAM free) |
| **Prefill Acceleration vs. Capacity** | Static A16 prefill prioritizes max KV ceiling (`~1M`) over prefill compute | Default **SM120 `W4Fp4` + `GPack=8` tight sparse FA2** (`4K` peak **`30.3K tok/s`**, `16K` **`24.8–26.6K`**) + `LUMENFOLD_QWEN4_PREFILL_A16=1` opt-back |
| **Multi-Lane Speculation** | Fixed draft length `k` or sharp collapse under concurrent load | **3-regime adaptive DFlash2 + lossless GPU `SuffixBatchTracker`**: `T=0.6` reaches `328–378 tok/s` (up to `97.1%` of greedy) |
| **Hybrid-Attention Prefix Sharing** | Linear-attention state cannot retroactively rewind to arbitrary pages | **2-Hit automatic shared-prefix promotion + `36 GiB` DDR5**: 16K cold **`598.1 ms` → warm `47.85 ms` (`12.5×` speedup)** |

> *Credit where due:* Projects such as `Wallawalla47/Infernix` push Windows native drivers, `Dense8`/2-bit drafting, and DDR5/NVMe expert streaming for 100B+ checkpoints remarkably far. Lumenfold optimizes the complementary architecture: **Linux/WSL2 headless API orchestration, SM120 `W4Fp4` prefill + `GPack=8` NVFP4 KV, non-degrading `4–8+` lane throughput, and 36 GiB DDR5 prefix virtualization.**

---

## 3. Balanced Context Hierarchy (`32 GB VRAM + 36 GiB Page-Locked DDR5`)

1. **`862,464` Pure-VRAM NVFP4 Tokens + `60 MiB` CUDA VMM (`6.01 GiB` Free After Startup)**
   - **SM120 Tensor-Core NVFP4 FlashAttention-2** (hardware `cvt.rn.f16x2.e2m1x2` + `GPack=8` 8-token streaming sparse gather) + **FP8 QSA Indexer** cuts full-attention KV pages from `614 KB` to `491 KB`.
   - Exact target-level derived-plane accounting (`Package::projected_derived_residency_bytes`) replaces generic `1.5×` W8 over-projection (`4,605 MiB`), unlocking **`862,464` KV tokens** (`13,476` pages at `chunk=4096`, or `932,416` at `chunk=2048`) with **`512K` (`523,342` tok)** end-to-end uncached verified at **`207.4 tok/s` decode** and **`2,570 MiB` VRAM still free**.
   - A `24 KiB` L1-resident bitset O(1) free-page allocator + `64` warm VMM granules eliminates linear scans (`194K+` pages) and WSL2 `cuMemUnmap` jitter.

2. **Hybrid GDN 2-Hit Shared Prefix Cache (`47.85 ms` TTFT on 16K)**
   - Because hybrid GDN recurrent states cannot rewind arbitrarily, Lumenfold uses a 2-hit promotion filter (`shared_prefix_seen`): request #1 records 64-token page hashes, request #2 sharing the prefix captures the hybrid GDN+KV snapshot at the deepest shared page boundary, and requests #3+ borrow all full pages zero-copy (anchored by `meet_held` BPE boundary matching). Measured across distractors on a `16,144`-token prompt: **`598.13 ms` cold → `47.85 ms` warm (`12.5×` TTFT speedup, `16,064` tokens reused)**.

3. **On-Demand Admission + `36 GiB` DDR5 `ActiveSpill`**
   - Under `--kv-admission ondemand`, `60 MiB` CUDA VMM auxiliary granules allocate on demand per sequence and overflow over PCIe 5.0 into `36 GiB` page-locked DDR5 (`0` preemptions and `0` growth refusals across the entire concurrency and `512K` stress suite).

---

## 4. SM120 Kernel & Scheduling Highlights

![RTX 5090 Uncached Decode & Prefill Scaling](assets/concurrency-scaling.svg)

- **SM120 `W4Fp4` Prefill + `GPack=8` Tight Sparse Gather + `>32K` Two-Stage FP8 QSA Pruning:** Delivers **`29.9K (peak 30.3K) / 27.9K / 24.8K–26.6K / 24.6K / 19.0K / 16.4K / 7.5K tok/s`** uncached cold prefill across `4K / 8K / 16K / 32K / 64K / 128K / 512K`.
- **Zero-Rebuild DFlash Graph Topology + Fused SM120 PDL Stack:** Full topology keying (`split_swa`, `qsa_sparse`, `qsa_pruned`, `bidir_wide_block`, `qsa_tile_iters`) achieves **`0` graph rebuilds across `1K..262K`**; combined with `w8_up_finish_small_t_kernel`, `w8_vocab_pipelined_kernel`, single-CTA fused MoE router, `kSparseMoeTrtllmMinTokens = 9`, 85-split decode, and 64-chunk split Top-K.
- **3-Regime Adaptive DFlash2 + Lossless `SuffixBatchTracker`:** Locks `k=7` (1–2 lanes), adapts `{3,7}` (3–8 lanes), and drops to `k=0` (9–16 lanes); exact Top-K residual rejection sampling delivers `327.5–378.3 tok/s` at `T=0.6` (up to `97.1%` of greedy) and `335.7–369.1 tok/s` at `T=1.0`.

---

*See the root [`README.md`](../README.md) ([中文版](../README.zh-CN.md)) for full verified benchmark tables, build prerequisites, and [`bench/benchmark.py`](../bench/benchmark.py).*
