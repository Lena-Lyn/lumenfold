# Lumenfold Architecture & Design Philosophy: Turning One RTX 5090 into a Controlled Elastic Inference OS

*Language: **English** | [简体中文](architecture.zh-CN.md)*

![Lumenfold Architecture: Turning One RTX 5090 into a Controlled Elastic Inference OS](assets/distributed-worker-pool.svg)

A consumer workstation equipped with an RTX 5090 32 GB, 96 GB DDR5, and a 4 TB NVMe drive usually wastes most of its silicon under conventional local serving: either it handles a single chat window while DDR5 and NVMe sit idle, or it slices 32 GB of VRAM into static per-lane context slots so opening high concurrency cuts every session's context ceiling to a fraction of its native length.

**Lumenfold approaches single-GPU inference like an operating system** — unifying VRAM, pinned DDR5, xxHash64-verified NVMe, and SM120 compute into **one unified elastic resource pool controlled by an explicit, deterministic HTTP Control Plane** driven by humans or external Cloud SOTA orchestrators.

---

## 1. Two Core Principles: Unified Elastic Pool & The Bitter Lesson

### 1.1 One Unified Elastic Pool (32 Lanes + Vision Always ON + True Native 1M Pure VRAM)
- Lumenfold **never** slices VRAM into static per-lane context partitions, and **never** forces you to choose between a "single-stream 1M mode" and a "32-lane short-context mode".
- By backing `LinearAttentionStatePool` (BF16 GDN recurrent state), `gdn_replay` scratch, and `{token_counts, logit_bias}` with slot-major on-demand CUDA VMM (`ElasticSlotPool`, `floor=2`), overcommitting `DecoderCheckpointStore` (`floor=1`), chunking speculative sort (`kSpeculativeSortWindowRows=8`, shrinking `dflash_round` `1,032 -> 356.9 MiB`), slicing NVFP4 MoE prefill (`kSparseMoeTrtllmPrefillSliceMax=1024`, shrinking `text_prefill` `704.7 -> 401.7 MiB`), and storing draft KV in `FP8 E4M3FN`, idle concurrency slots consume **zero physical VRAM**, reclaiming **`+1,543 MiB`** at `seqs=32` (`startup_done free`: `5,558 -> 7,101 MiB`).
- Under a **single unified server configuration** (`--vision --offload-vision --max-num-seqs 32 --kv-cache-dtype nvfp4 --elastic-kv --kv-admission ondemand`):
  - Both logical `max_model_len` and physical KV reach native **`1,048,576` (1M, zero YaRN)**, with a **`1,196,032`-token** shared elastic KV pool (`seqs=1`: `1,048,576`, `seqs=16`: `1,245,184`);
  - Executing a live **`1,048,064`-token pure-VRAM request** on that unified 32-lane + vision server runs with `cuda_graph=True`, zero spill, **`15,250 tok/s`** cold prefill, **`219.0 tok/s`** decode, and still leaves **`910 MiB` free VRAM**.
- When sudden heavy workloads arrive (such as two concurrent 48K-token codebase analyses), an external orchestrator can immediately `park` idle or low-priority sessions to DDR5 or NVMe, or `DELETE` short sessions to reclaim 64-token physical pages instantaneously.

### 1.2 Strict Mechanism / Policy Separation (The Bitter Lesson)
Lumenfold deliberately refuses to bury "smart auto-scheduling" or "auto-eviction" heuristics inside the C++ inference engine:
- **Mechanisms & ground truth live inside the engine**:
  - Exact physical telemetry (`kv_capacity_tokens`, `kv_used_tokens`, `kv_free_tokens`, VRAM / DDR5 / NVMe byte footprints and counters, live session states `running | retained_vram | parked_host | parked_disk`, and active/queued request lists);
  - Strictly deterministic admission order `(priority DESC, arrival_seq ASC)` with zero silent preemption;
  - Sub-millisecond `/v1/control/*` primitives that bypass the generation admission semaphore: live priority mutation, live cancellation (exact HTTP `499` / `finish_reason="cancelled"`), explicit `park` (returns exact `409 Conflict` on running sessions unless `preempt:true`), explicit `thaw` (returns `409` if insufficient room — never silently evicts peers), and explicit `DELETE`;
  - **Deterministic in-batch VIP QoS isolation (`GET/POST /v1/control/qos`)**: default **OFF** (`vip_priority_threshold: null`, zero overhead). When explicitly configured by the orchestrator (`vip_priority_threshold`, `background_decode_stride`, `background_prefill_chunk_cap`, `defer_background_prefill`), the scheduler deterministically shields high-priority streams from saturated batch decode drag and heavy background prefill bubbles while guaranteeing zero starvation for background tasks.
- **100% of orchestration policy lives outside**: humans or Cloud SOTA orchestrators combine application semantics, tool-call wait states, and SLA budgets to decide who jumps the queue, when to engage QoS isolation, who moves to DDR5/NVMe, and who gets evicted for cold recompute. See [Control Plane API Reference](control-plane.md) for full schemas and state transitions.

---

## 2. Three-Tier Memory Physics: When to `park` vs. When to `DELETE`

`Qwen4-35B-A3B` is a hybrid architecture combining 30 Gated DeltaNet (GDN) linear-recurrent layers with 10 full-attention layers equipped with a Query-Sparse Attention (QSA) top-2048 indexer. That architecture dictates the real storage cost curve:

- **Full-attention KV compresses to 4-bit NVFP4**: each 64-token page occupies just `491,520 B` and is dequantized inline via hardware `e2m1x2` instructions inside SM120 FlashAttention-2.
- **GDN recurrent state stays in BF16 (`~50 MB` physical floor)**: recurrent state cannot be lossily truncated per page, so every parked session carries a fixed **`~50 MB` BF16 GDN snapshot** regardless of prompt length (measured on disk: `1,017` tokens = **`55.5 MB`**, `8,358` tokens = **`102.4 MB`**).
- **2-Hit Shared Prefix Promotion**: first sight records 64-token page hashes; second hit automatically snapshots GDN + KV at the longest common page boundary; subsequent requests borrow whole VRAM pages zero-copy via `meet_held` BPE boundary anchoring. Measured multi-turn hit rate across 32 lanes is **`93.52%`** (Turns 2–4 **`95.60%`**), reaching **`99.1%`** across 8 coding agents sharing a 4K repo prefix, and **`98.07%`** across VRAM → DDR5 → NVMe spill/restore (`0` dropped sessions).
- **Tier Concurrency Hardening**: resolved 4 NVMe concurrency/orphan-`.tmp`/accounting races in `file_store.cpp`, the `next_ticket_` atomic race in `host_pool.{h,cpp}`, and multi-lane evict/park cleanup bugs in `host_tier_impl.h`. All NVMe blocks use atomic temp-rename plus `xxHash64` checksums.

Combined with RTX 5090's **`~30K tok/s`** cold prefill throughput, external orchestrators get an exact physics-based rule of thumb:

| Session Profile | Recommended Control Action | Empirical Basis on RTX 5090 |
|---|---|---|
| **Short idle session (`< 2K` tokens)** | **`DELETE` & cold-recompute later** | Cold prefilling `2K` takes only `~65 ms` — faster than serializing/deserializing `~55 MB` of GDN state with zero SSD wear |
| **Medium session waiting on tool I/O (`2K–8K`)** | **`POST /park` (`target="host"`)** | Stays in pinned DDR5; `DDR5 → VRAM` thaw takes only **`~5.5 ms`** |
| **Long paused session (`8K–100K+`)** | **`POST /park` (`target="disk"`)** | Measured on `8,358`-token `batch-8` (`102.4 MB`): `57.25 ms` NVMe→DDR5 (incl. xxHash64 verify) + `5.54 ms` DDR5→VRAM + `22.09 ms` TTFT = **`84.88 ms`** vs `280.33 ms` cold prefill (**`12.69×` TTFT / `3.3×` net**), scaling even better at `50K–100K+` |
| **Active low-priority job blocking urgent work** | **`POST /park` (`preempt=true`)** | Preempting live `batch-9` and writing `55.5 MB` to NVMe completed in **`141.2 ms`**, closing client SSE cleanly with `finish_reason="cancelled"` |

---

## 3. SM120 (RTX 5090) Kernel & Execution Stack

![Lumenfold RTX 5090 Measured Performance Profile](assets/concurrency-scaling.svg)

Lumenfold rebuilds the four critical hot paths for Blackwell (`sm_120a`) + CUDA 13.0:

### 3.1 Pure-GPU Unconstrained DFlash2 CUDA Graphs (Zero `cudaLaunchHostFunc`)
Previously, unconstrained DFlash2 CUDA Graphs still bound a non-null constraint structure, baking `D2H + cudaLaunchHostFunc(&fill) + 248KB×B H2D` mid-graph on every single speculative round.
- Encoding `has_constraints` in `dflash_impl.h` `variant_key` bit 16, initializing startup graphs with `constraints = nullptr`, and budgeting lazy/LRU CUDA Graph caches against raw free VRAM eliminated host round-trips on unconstrained requests while preserving exact grammar/schema dispatch whenever constraints are active.
- On the **unified 32-lane + vision** server, continuous batching (`struct`, `cache=0`) scales to **`2,713.8 / 4,900.8 / 6,761.6 / 9,728.0 tok/s`** steady overlap (**peak `10,059.7 tok/s`**, **`9,466.9 tok/s` E2E**) at `C = 4 / 8 / 16 / 32`.

### 3.2 Precision-Exact SM120 Small-T Fusion (`hc-fused` + `tma_w4a16 SmallT` + Dense `W4FP4`)
- **Precision-exact `w8_hc_fused_kernel<T>` (`T ∈ [2..8]`)**: fuses Hyper-Connection side-branch movement and projections. Fixed an earlier precision bug where quantizing `x * gamma` to BF16 before multiplying by inverse RMS compounded to `1.20` RMSE / `17.3` max diff by Layer 39 (along with a missing `__threadfence()` in `hc_cta_signal_u32`). Switching to Phase-0 `hc_run_norm_item` eliminated greedy `T=0.0` unbounded JSON-array repetition loops (`conv.ids` went from `0/3` to **`3/3 PASS`, `rep=0.000`**, bit-identical between shortlist and full-head) while speeding up verify rounds by `0.43–1.83 ms`. `T=1` stays on the leaner unspeculated path (`raw-k0`: **`325.8 tok/s` (`3.07 ms/tok`)** with default `DENSE_W4=1`, **`266.7 tok/s`** with `DENSE_W4=0`).
- **`tma_w4a16` Small-T MoE**: adds `TT=4` micro-tiles, a 3-stage `Down` pipeline, and single-wave 64-thread combine, plus fixes the inverted `fused_finalize()` default in `trtllm_moe.cu` (`sinfer_host_kv_tier_test` now passes `48/48` bit-identical with zero env flags).
- **Default dense trunk W4FP4 (`LUMENFOLD_QWEN4_DENSE_W4=1`)**: drives memory bandwidth per decode step down to the hardware floor.

### 3.3 `SoloDraftPolicy` + Layer-35 Early Commit + SM120 PDL
- **`SoloDraftPolicy` (`T ∈ [2..8]`)**: dynamically adjusts single-stream verification window size based on recent acceptance behavior and locks onto zero-sync fused graphs during consecutive full-accept streaks (unified 32-lane / `seqs=1`):
  - `prose`: **`356.5–412.3 tok/s`**;
  - `conv`: **`451.2–464.4 tok/s`** (warm steady rounds up to `543 tok/s`);
  - `struct`: **`941.8–1,097.5 tok/s`**;
  - `grammar` (strict `T=0.0` unbounded JSON array): **`281.4 tok/s` (`3/3 PASS`)**.
- **Layer-35 early side-stream commit + SM120 PDL**: overlaps draft hidden-state preparation with tail trunk layers and chains `dflash2` kernels via SM120 Programmatic Dependent Launch (`pdl::wait_for_dependencies()` / `trigger_secondary_kernel()`).

### 3.4 Native Pure-VRAM 1M Long-Context Pipeline (Zero YaRN, Zero CPU Offload)
- **SM120 `W4Fp4` prefill + `nvfp4_compact_prefill_warp` (`GPack=8` compact sparse gather)** + **FP8 E4M3FN QSA indexer + 8-CTA cluster DSMEM Top-K**:
  - **`16K`**: `30,879 tok/s` cold prefill (`412.5 tok/s` deep decode);
  - **`131K`**: `29,453 tok/s` cold prefill (`369.5 tok/s` deep decode);
  - **`500K`**: `23,755 tok/s` cold prefill (`248.5 tok/s` deep decode);
  - **`1,048,576 (1M)`**: `17,144 tok/s` cold prefill (`270.9 tok/s` deep decode at `seqs=1`; **`15,250 tok/s` prefill / `219.0 tok/s` decode** on unified `seqs=32 + vision` with **`910 MiB` free VRAM**).

---

## 4. End-to-End Verification & Honest Boundaries

![Live Production Dogfooding: 24-Tenant Mixed Workload + Explicit Control Plane on One 5090](assets/multi-tenant-dogfood.svg)

Alongside **`16/16` CTests passing with zero skips** (including live GPU/HTTP control-plane integration, `sinfer_host_kv_tier_test`, `test_hyper_connection`, `test_file_kv_store`, `test_host_kv_pool`, and `test_elastic_kv_region`), two reproducible live harnesses validate real-world operation:
1. **Production dogfooding [`bench/dogfood_suite.py`](../bench/dogfood_suite.py)** (`36.1 s` total, `17/17` control-plane assertions passed, peak `45.8 °C`):
   - **Real output verification**: generated a **543-line standalone Python LSM-Tree storage engine** in `7.20 s` (`687.14 tok/s`) whose WAL crash recovery and 500+ differential fuzz tests passed live under `python3` in `0.73 s`; ingested **218 real Lumenfold C++ source files (`105,001` tokens)** in `3.689 s` (`28,460 tok/s`) with Turn 2/3 cached TTFT dropping to **`72.6 ms / 47.9 ms`** (`3/3` cross-file technical Q&A exact); passed **`5/5` production JSON schemas** (`598.6–712.2 tok/s`).
   - **24-tenant live orchestration**: 4 VIPs + 8 shared-prefix coding agents + 10 background batch jobs + 2 heavy 48K analysts verified strict saturation priority, sub-millisecond priority boost (`0.37 ms`), exact cancellation (`499`), conflict enforcement (`409`), explicit DDR5/NVMe parking, instant `96,384`-token KV reclaim, and verified NVMe thaw.
2. **In-batch QoS + 200-cycle chaos soak [`bench/soak_suite.py`](../bench/soak_suite.py)**:
   - **Live VIP QoS isolation**: under saturated background concurrency on the unified 32-lane + vision + 1M server, VIP decode dropped to **`69.5 tok/s`** (range `42–70`) when QoS was OFF, recovered to **`200.9 tok/s`** (`2.89×`) with `stride+cap`, and climbed to **`321.0 tok/s` (`4.62×`)** with `defer_background_prefill`, all with `zero_starvation=True`.
   - **200-cycle chaos soak (`10.67 s`)**: continuously interleaves `park(host/disk)`, `preempt=true`, `thaw`, `DELETE`, and concurrent traffic; verifies zero VRAM/DDR5/NVMe accounting drift and **`0` leftover sessions, `0` orphan files, and `0` `.tmp` partials** on disk after cleanup.

### Known Architectural Boundaries
1. **Strict target scope**: engineered exclusively for `RTX 5090 (sm_120a) + CUDA 13.0+ + Linux/WSL2 + Qwen4 (qwen4exp)`. Older GPUs, CUDA 12.x, and native Windows builds are unsupported.
2. **Accelerated chaos soak ≠ 72-hour wall-clock soak**: `bench/soak_suite.py` proves 200 cycles of high-density state-machine and NVMe hygiene, but does not substitute for multi-day real-time wall-clock production uptime under irregular agent traffic.
3. **~50 MB fixed GDN state floor**: short `< 2K` idle sessions should be evicted (`DELETE`) and cold-recomputed; `park`/`thaw` delivers clear net wins starting from `≥ 8K`.
4. **WSL2 virtualization tax**: all numbers above were measured under WSL2 WDDM; bare-metal Linux can trim small-graph sync latency further.

---

*For full benchmark tables, build/run instructions, and upstream attributions, see [`README.md`](../README.md) ([简体中文](../README.zh-CN.md)) and [`control-plane.md`](control-plane.md).*
