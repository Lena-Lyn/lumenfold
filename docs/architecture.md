# Lumenfold Architecture & Design Philosophy: Turning One RTX 5090 into a Controlled Elastic Inference OS

*Language: **English** | [简体中文](architecture.zh-CN.md)*

![Lumenfold Architecture: Turning One RTX 5090 into a Controlled Elastic Inference OS](assets/distributed-worker-pool.svg)

A consumer workstation equipped with an RTX 5090 32 GB, 96 GB DDR5, and a 4 TB NVMe drive usually wastes most of its silicon under conventional local serving: either it handles a single chat window while DDR5 and NVMe sit idle, or it slices 32 GB of VRAM into static per-lane context slots or pre-locks idle concurrency scratch so opening high concurrency cuts every session's context ceiling to a fraction of its native length.

**Lumenfold approaches single-GPU inference like an operating system** — unifying VRAM, pinned DDR5, xxHash64-verified NVMe, and SM120 compute into **one zero-floor elastic resource pool controlled by an explicit, deterministic HTTP Control Plane** driven by humans or external Cloud SOTA orchestrators.

---

## 1. Two Core Principles: Zero-Floor Elastic Pool & The Bitter Lesson

### 1.1 One Zero-Floor Elastic Pool (`--max-num-seqs auto` + Vision Always ON + True Native 1M Pure VRAM)
- Lumenfold **never** slices VRAM into static per-lane context partitions, **never** locks physical VRAM for idle concurrency slots, and **never** forces a restart or `text` mode split between "single-stream 1M" and "high-concurrency batching".
- **Zero-Floor CUDA VMM Across All Per-Lane & Per-Row State (`floor_slots = 0`)**:
  - `ElasticKvRegion` and `ElasticSlotPool` support explicit `zero_floor` semantics (`floor_slots = 0, overcommit = true`), ensuring `--elastic-kv` takes the VMM path even at `S = 1`.
  - In `DecoderState` (`decoder_state.cpp`), `state_slots_` packs `LinearAttentionStatePool` (GDN recurrent + `conv` state) and slot-major `NgramPleStatePool` into one shared `ElasticSlotPool` slot (`floor = 0`), absorbing 2 MiB granule slack across both pools without extra idle reservation; `qsa_tail_pool_` and `DecoderCheckpointStore` likewise use `floor = 0` VMM.
  - Per-round / per-batch dynamic buffers — `gdn_replay_pool_`, `round_prefix_pool_` (`RoundState` logits/hidden/bitmasks), `workspace_prefix_pool_` (`workspace_storage`), and `DFlashCommitDevice` (`ensure_draft_dist_buffers`, `ensure_dflash_shortlist`, `ensure_dflash_commit_device`, sharing `.engine_scope = kv_region->engine_scope()` so `outstanding_on()` never double-counts `text_kv` under `--vision`) — dynamically map 2 MiB prefix granules up to the active width `B`. Lumenfold uses **two-tier idle reclaim**: during active traffic, completing an anonymous request resets KV immediately (`kv_used_tokens == 0`, zero drift) and asynchronously releases secondary lanes (`1..127`) while keeping hot lane `0`, execution scratch, warm KV granules, and captured CUDA Graphs resident to avoid per-request WDDM2 VMM remap stalls; at startup warmup completion, under VRAM pressure, or after sustained idle cooldown (`LUMENFOLD_IDLE_RECLAIM_SECONDS`, default `15 s`), `reclaim_idle_transient_vram()` runs `release_transient_elastic_pools_if_idle(/*release_empty_lanes=*/true)` plus `trim_default_cuda_mem_pool()` so `mapped_slot_vram_bytes` returns cleanly to `0 B`, while KV granule reserve release (`reclaim_kv_reserves_for(*decoder)`) and wide-graph LRU eviction fire exclusively under real VRAM pressure.
  - Admission accounts for unmapped transient VMM pools + a `192 MiB` cushion (`required_admission_headroom_bytes()`), gates admission reclaim on `elastic_release_epoch_` (`budgeted_mem_get_info`), uses `O(1)` canonical blank-lane selection (`find_admission_lane`, `slot_headroom_exhausted` early bail) under 128-lane burst saturation, and raises recoverable `DeviceOutOfMemory` rather than terminating the worker loop if memory tightens mid-batch.
  - Under `--elastic-kv`, `prepare_graphs()` sets `eager_decode_graph_batch_limit_ = 1`, removing the static per-concurrency graph pre-reservation; higher widths (`batch_size >= 2`) warm up once on first encounter (`lazy_warmed_batches_`) and capture CUDA Graphs lazily via `prepare_decode_graph_for_round()` with a `192 MiB` free-VRAM floor (`kLazyDecodeGraphHardFloorBytes`) and pressure-triggered LRU eviction.
  - **Current Build (`perf/dignity-v8`, `2026-12-27`)**: Adds lazy zero-floor `GpuPrefixStorage` and dynamic `PrefillGraphFamily` growth gated on real free VRAM with pressure eviction (`0b16c18`/`3e38b82`), resident MXFP8 ViT default (`--vision-fp8`, `MuseGridCache`, SM120 FP8 `D=96` ViT attn at `>=6144` patches; `VisionTowerGridCache` eliminating 28 H2D copies/image on Qwen4), `MemAvailable`-clamped host DDR5 cache (`8.60 GiB` on 35 GiB WSL2), persistent cross-restart NVMe **`prefix_index.v1.bin`** (`29` Glimmer / `14` Qwen4 prefixes restored, `0 skipped`), `SoloRoutePolicy` 7-arm `M=16` default (`4.2/4.8` tpr promotion to `M=24/32`) with non-tree timing overhead removed, `+1` lookahead KV page (`0` `disarm(trim_kv)` across `818` rounds), `warmup()` pre-captured `While` doorbell, fused `dflash_conv_rmsnorm_kernel<DoAblate>` + `LUMENFOLD_DFLASH_ABLATION_ALIGN=1`, Basalt `714ed48fb6` SM120 routed W4A16 `L2::evict_first`, **Wave 4**: `capy-flash v0.21.0` Split-KV routing for `>=32K` `width=33..320` Muse-Glimmer `NVFP4` global layers (`LUMENFOLD_GQA_NVFP4_LONG_SPLIT_MAX_WIDTH=320`, `1.42–2.54×` faster TTFT), Basalt `dab75a331d` CUDA stream priorities (high compute/DFlash/MoE vs low `load_stream`/`copy_stream`), Basalt `fb960fa5ed` `keep_tree` on divergence (`LUMENFOLD_DFLASH_KEEP_TREE_ON_DIVERGE=1`), opt-in `LUMENFOLD_QWEN4_L2_PRELOAD=0` default, and **Wave 5 (`4ff2c97`)**: single-pass coalesced SM120 W4A4 activation quantizer (`T>16`, `27–29 regs`, `0 spills`, `0 smem`, `6/6` prefill sizes `-2.3%` to `-9.3%`, `64K -277.5 ms`); **Wave 6 (`91e1f43`)**: Basalt `4e57c772e` SM80+/SM120 `redux.sync` alive-bitmask top-k MoE routing (`LUMENFOLD_MOE_FAST_TOPK`, default ON) + WSL **CUDA 13.5** toolchain/runtime upgrade (`nvcc`/`ptxas V13.5.79`, `libcublasLt.so.13.11.0.59`, `libcudart.so.13.5.76`), lowering Qwen4 solo `ms/r` by `-5.6%` to `-8.8%` (`B=8 +14.8%`) and lifting Glimmer `B=8` `sum_dec` to `2,167.3 tok/s` (`+19.6%`) with exact `T=0.0` SHA-256 parity and zero extra VRAM.
  - **Historical VMM Sizing Baseline (commit `b652922`)**: `--max-num-seqs auto` exposes **`128` virtual slots** (`kMaximumBatchColumns = 128`) with idle free VRAM differing by only **`8.0 MiB`** across `--max-num-seqs 1` (`8,501 MiB` free), `32` (`8,499 MiB` free), and `auto` (`8,493 MiB` free), and `mapped_slot_vram_bytes = 0.0 MiB` at idle.
- **Native 1M Zero YaRN & Unified Headroom**:
  - Under `--max-model-len auto`, `targets/registry.cpp` strictly clamps single-stream `max_context` to native **`1,048,576` (1M, `yarn_enabled = false`, `rope_scaling_factor = 1.0`)**, never enabling a bogus `1.1406×` YaRN stretch when the elastic KV pool (`1,343,488` tokens) exceeds 1M — surplus KV capacity remains available for multi-lane concurrency.
  - Planner headroom and runtime `PagedKVPool` protection headroom are unified to the same threshold (`512 MiB`), so a live **`1,048,576`-token pure-VRAM request** on the unified `--max-num-seqs auto + vision` process runs at **`15,730 tok/s`** cold prefill and **`279.9 tok/s`** decode while leaving **`1,274 MiB` free VRAM** (strictly above the runtime protection floor).

### 1.2 Strict Mechanism / Policy Separation (The Bitter Lesson)
Lumenfold deliberately refuses to bury "smart auto-scheduling" or "auto-eviction" heuristics inside the C++ inference engine:
- **Zero implicit eviction of named sessions**: Once a request carrying an explicit `session_id` enters `retained_vram`, the engine **never** evicts it via internal LRU or `(priority, last_active)` heuristics. When VRAM or virtual slots are exhausted, new requests wait in strict `(priority DESC, arrival_seq ASC)` order and `POST /v1/control/sessions/{id}/thaw` returns `409 Conflict` until an external orchestrator calls `park` or `DELETE`. Anonymous transient requests (no `session_id`) release their exclusive slot resources back to VMM immediately on completion, while `POST /v1/control/prefix-cache/clear` lets orchestrators explicitly flush unborrowed anonymous shared prefixes.
- **Mechanisms & ground truth live inside the engine**:
  - Exact physical telemetry (`kv_capacity_tokens`, `kv_used_tokens`, `kv_free_tokens`, `kv_page_size = 64` — with `page_bytes = 399360` on main-port `GET /kv_stats` — `yarn_enabled`, `rope_scaling_factor`, `max_num_seqs_auto`, `virtual_slot_capacity`, `mapped_slot_vram_bytes`, VRAM/DDR5/NVMe byte footprints, session states `running | retained_vram | parked_host | parked_disk`, and active/queued request lists);
  - Low-latency `/v1/control/*` primitives served on a physically isolated `--control-port 5095` (`127.0.0.1:5095`, dedicated 16-thread HTTP server, plus +32 reserved threads on the inference port); reverse-proxy and local-orchestrator deployments should restrict `/v1/control/*` strictly to loopback (`127.0.0.1` / `::1`), rejecting non-loopback LAN callers with `403 Forbidden`.
- **Full-lifecycle In-Batch VIP QoS Isolation (`GET/POST /v1/control/qos`)**: default **OFF** (`vip_priority_threshold: null`, zero overhead). When enabled (`isolate_vip_batch: true` default when QoS is on):
  1. `vip_active` engages whenever any VIP request is **decoding, prefilling, KV-stalled, or queued** (`vip_prefill_lanes`, `queued_vip_requests`);
  2. Background prefills defer or slice down to `>= 64`-token chunks (`background_prefill_chunk_cap`), re-checking VIP arrivals at every chunk boundary;
  3. With `isolate_vip_batch: true`, `stride - 1` ticks run **pure-VIP batches** (`vip_only_rounds`) and every `stride`-th tick runs a **pure-background batch** (`background_only_rounds`) — eliminating batch-width drag on VIP CUDA execution while guaranteeing zero starvation;
  4. Multiple VIP requests order strictly by `(priority DESC, arrival_seq ASC)`.

---

## 2. Three-Tier Memory Physics: Exact Page Formula & When to `park` vs. `DELETE`

`Qwen4-35B-A3B` is a hybrid architecture with **40 layers total**: **30 Gated DeltaNet (GDN) linear-recurrent layers** and **10 full-attention layers** (`full_attention_interval = 4`) equipped with a Query-Sparse Attention (QSA) top-2048 indexer (`kv_heads = 2`, `head_dim = 256`, `page_size = 64` tokens, `quant_group = 16`, `kQsaIndexerStorageHeadDim = 48`).

### Exact 64-Token NVFP4 KV Page Derivation (Verified Against C++ Source)
From `decoder_state.cpp`, `nvfp4_kv.h`, `qsa_indexer.h`, and `dtype.cpp`, each 64-token physical page allocates 5 planes across each of the 10 full-attention layers:
- **K packed E2M1 codes (`DType::NVFP4`, 2 nibbles/B)**: `(256 / 2) × 2 × 64 = 16,384 B` / layer
- **V packed E2M1 codes (`DType::NVFP4`, 2 nibbles/B)**: `(256 / 2) × 2 × 64 = 16,384 B` / layer
- **K group-16 scales (`DType::FP8_E4M3FN`, 1 B)**: `(256 / 16) × 2 × 64 = 2,048 B` / layer
- **V group-16 scales (`DType::FP8_E4M3FN`, 1 B)**: `(256 / 16) × 2 × 64 = 2,048 B` / layer
- **QSA sparse indexer (`DType::FP8_E4M3FN`, `48 B/tok`)**: `48 × 1 × 64 = 3,072 B` / layer
- **Per full-attention layer total**: `16,384 + 16,384 + 2,048 + 2,048 + 3,072 = 39,936 B` (`39 KiB`)
- **Total per 64-token page (10 layers)**: **`10 × 39,936 B = 399,360 B`** (**`390 KiB/page`** = `6,240 B/token`)

At `1,048,576` tokens (`16,384` pages), the full-attention NVFP4 + QSA payload is `16,384 × 399,360 B = 6,543,114,240 B` (`~6.094 GiB`).

### GDN State Floor & Tier Robustness
- **Active kernels never read SSD/DDR5 directly**: inference reads GPU VRAM only; DDR5 (`HostKvPool`) and NVMe (`FileKvStore`) serve session-level cold `park` and `thaw`.
- **GDN recurrent state stays in BF16 (`~50+ MB` physical floor)**: recurrent state across 30 GDN layers (`30 MiB` recurrent matrix + conv state + QSA tail rings + serialization/block alignment) must be preserved intact, so every parked session carries a fixed **`~50 MB`+ BF16 GDN floor** regardless of prompt length (measured on NVMe: `1,191` tokens = **`91.5 MiB`**, `8,352` tokens = **`133.1 MiB`**).
- **2-Hit Shared Prefix Promotion**: first sight hashes 64-token pages; second hit snapshots GDN + KV at the longest common page boundary; subsequent requests borrow whole VRAM pages zero-copy via `meet_held` BPE boundary anchoring (hot prefix **`25.7 ms` vs `577.1 ms` cold (`22.49×`)**, 107K Turn-2 `107,058` cached tokens, 8-coder 4K repo prefix **`86.6%`**).
- **Tier Robustness & Zero Disk Orphans**: `file_store.cpp` handles legacy `SGK1` objects via per-read buffered fallback without disabling `O_DIRECT` process-wide; `host_tier_impl.h` waits with bounded backoff when DDR5 slots hold active leases; `FileKvStore::list_keys()`, `in_flight_disk_reads` tracking, and complete Checkpoint/Chunk erasure (`snapshot_sequence_to_host`, `evict_archived_prefixes`, `flush_pending_disk_erases`, `control_clear_prefix_cache`) eliminate un-clearable NVMe orphan files.

Combined with RTX 5090's **`~28.3K tok/s`** peak cold prefill throughput, external orchestrators get an exact physics-based decision boundary:

| Session Profile | Recommended Control Action | Historical Empirical Basis on RTX 5090 (`b652922`) |
|---|---|---|
| **Short idle session (`< 2K` tokens)** | **`DELETE` & cold-recompute later** | Cold prefilling `2K` computes in `~72 ms` — faster than serializing GDN state with zero SSD wear |
| **Medium session waiting on tool I/O (`2K–8K`)** | **`POST /park` (`target="host"`)** | Stays in pinned DDR5; Scenario 2 `DDR5 → VRAM` thaw took **`8.33 ms`** (`8.31×` net vs cold) |
| **Long paused session (`8K–100K+`)** | **`POST /park` (`target="disk"`)** | Measured in Scenario 2 (`8,352` tokens, `133.1 MiB`): `56.57 ms` NVMe→DDR5 (incl. xxHash64) + `8.33 ms` DDR5→VRAM + `31.25 ms` TTFT = **`96.15 ms`** vs `329.04 ms` cold (**`10.53×` TTFT / `3.42×` net**) (isolated 3-round `park_thaw` median on 8,420 tokens: `20.1 ms` warm vs `315.6 ms` cold = **`15.55×` TTFT** / `93.8 ms` net = **`3.38×`**, host tier **`14.85×` TTFT / `9.36×` net**) |
| **Active low-priority job blocking urgent work** | **`POST /park` (`preempt=true`)** | Preempting live worker and writing `91.5 MiB` to NVMe completed in **`63.6 ms`**, closing SSE cleanly with `finish_reason="cancelled"` |

---

## 3. SM120 (RTX 5090) Kernel & Execution Stack

![Zero-Restart Elastic Concurrency Scaling](assets/concurrent-throughput.svg)

Lumenfold optimizes the four critical hot paths for Blackwell (`sm_120a`) + CUDA 13.0:

1. **Pure-GPU Unconstrained DFlash2 CUDA Graphs (Zero `cudaLaunchHostFunc`)**: Encoding `has_constraints` in `dflash_impl.h` (`variant_key` bit 16), initializing unconstrained startup graphs with `constraints = nullptr`, and budgeting lazy/LRU CUDA Graph caches against raw free VRAM eliminated host round-trips on unconstrained paths while keeping strict grammar/schema dispatch intact. On the same `--max-num-seqs auto` server, continuous batching (`struct`, `cache=0`) peaks at **`C = 32` (`9,884.4 tok/s` steady / `9,407.1 tok/s` E2E)** and scales without restart up to `C = 64` (`3,285.9 tok/s`).
2. **Precision-Exact SM120 Small-T Fusion (`hc-fused` + `tma_w4a16 SmallT` + Dense `W4FP4`)**: Phase-0 `hc_run_norm_item` + `__threadfence()` eliminated 40-layer normalization drift on `w8_hc_fused_kernel<T>`, making strict `T=0.0` unbounded JSON grammar pass **`3/3` (`299.0 tok/s`, `rep=0.000`)** while keeping `raw-k0` at **`314.2 tok/s`** (`DENSE_W4=1`).
3. **`SoloDraftPolicy` + Layer-35 Early Commit + SM120 PDL**: Dynamically adapts single-stream verify width (`T ∈ [2..8]`) and locks onto zero-sync fused graphs (`prose 385.3`, `conv 439.8`, `struct 961.3 tok/s`), overlapping draft hidden preparation from Layer 35 via SM120 PDL.
4. **Native Pure-VRAM 1M Pipeline (Zero YaRN, Zero CPU Offload)**: SM120 `W4Fp4` prefill + `nvfp4_compact_prefill_warp` (`GPack=8`) + FP8 E4M3FN QSA indexer + 8-CTA cluster DSMEM Top-K deliver full `1,048,576` tokens (`YaRN=OFF`) on the exact same unified `--max-num-seqs auto + vision` process (`15,730 tok/s` prefill / `279.9 tok/s` decode, **`1,274 MiB` free VRAM**).

---

## 4. End-to-End Verification & Honest Boundaries

![Live Production Dogfooding: 24-Tenant Mixed Workload + Explicit Control Plane on One 5090](assets/multi-tenant-dogfood.svg)

Historical regression snapshot from commit `b652922` (for latest `perf/dignity-v8` `2026-12-27` verified throughput, resident MXFP8 vision, and cross-restart `prefix_index.v1.bin` numbers, see [`README.md`](../README.md)):
- **CTest Suite**: **`223` passed / `36` skipped / `9` failed** (total `268`; skipped breakdown: 36 hardware/optional-model fixture guards (multi-GPU, SM90, LoRA, Inkling/Qwen3.5/Gemma artifacts); non-engine failures (`engine_code_failures=0`): 8 tests requiring unshipped external parser/frontend fixtures; 1 WSL2 WDDM `cudaMallocAsync` 0-KiB OOM sticky-error quirk (`sinfer_sampled_logprob_oom_test`)). Verified core suites passing on this build include `sinfer_control_plane_test`, `sinfer_file_kv_store_test`, `sinfer_host_kv_tier_test`, `sinfer_bounded_expert_cache_test`, `sinfer_gdn_input_proj_conv_record_test`, `sinfer_derived_plane_lifetime_test`, `sinfer_gqa_attention_test`, `sinfer_sigmoid_mul_test` (+1 more).
- **Production dogfooding [`bench/dogfood_suite.py`](../bench/dogfood_suite.py)** (`86.2 s`, 5/5 scenarios OK, 17/17 Scenario-2 checks passed, peak `75.4 °C`): verified 1A standalone Python LSM-Tree (585 lines in `10.29 s`, `681.13 tok/s`, live `python3` exec passed (`exit=0`, `1.06 s`)), 1B 107K real C++ repo comprehension (`5` files, `3/3` exact, Turn 2/3 TTFT `56.1 / 65.3 ms`), 1C `5/5` strict JSON schemas (`491.1–673.0 tok/s`), and 24-tenant live orchestration.
- **Strict QoS + 200-cycle chaos soak [`bench/soak_suite.py`](../bench/soak_suite.py)**: verified VIP decode protection under load (`60.8 → 360.6 tok/s`, **`5.93×`** with `isolate+defer+cap`; `isolate` alone `124.9`, `stride+cap` `158.5`, `zero_starvation=True`), VIP prefill protection (`120.5 → 79.8 ms`), isolated `--control-port 5095` P99 `8.7 ms`, strict `kv_delta_tokens == 0`, `0` implicit named evictions, and `0` leftover sessions / orphan files / `.tmp` partials.

### Known Architectural Boundaries
1. **Target platform scope**: compiles 15 model families for `sm_120a` Blackwell (primary target), `sm_90a` Hopper, and `sm_89` Ada on Linux/WSL2 with **CUDA 13.0+**. Older GPU architectures, CUDA 12.x, and native Windows builds are unsupported.
2. **Desktop compositor VRAM overhead**: pure-VRAM `1M` (`1,048,576`) requires full dedicated GPU headroom; desktop compositors or background GPU processes consuming 1–2+ GiB of VRAM can reduce maximum available KV capacity below `1M` on tight 32 GiB footprints.
3. **Cold `park`/`thaw` with `~50 MB` GDN floor**: DDR5/NVMe do not serve active inference kernels directly; `<2K` idle sessions should be evicted (`DELETE`) and recomputed cold, while `park`/`thaw` pays off cleanly from `≥8K`.
4. **Accelerated chaos soak ≠ 72-hour wall-clock soak**: `bench/soak_suite.py` proves 200 high-density cycles without leaks, not multi-day wall-clock production aging.
5. **WSL2 virtualization tax**: all numbers were measured under WSL2 WDDM; bare-metal Linux can trim small-graph sync latency further.

---

*For full benchmark tables, build/run instructions, and upstream attributions, see [`README.md`](../README.md) ([简体中文](../README.zh-CN.md)) and [`control-plane.md`](control-plane.md).*
