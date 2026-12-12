# Lumenfold

*Turn a single consumer RTX 5090 PC into a controlled, elastic inference OS: fast single-stream, 32-lane concurrency, and explicit VRAM / DDR5 / NVMe tiering driven by external orchestrators.*

English | [简体中文](README.zh-CN.md)

---

## Why Lumenfold Exists

The biggest bottleneck in local LLM serving is rarely raw GPU FLOPS — it is **stranded hardware**:

- Fixed-slot deployments slice 32 GB of VRAM into static per-lane context windows (open 16 lanes and every lane's context collapses), while single-chat setups leave 96 GB of DDR5 and a 4 TB NVMe drive completely idle.
- Real workloads — especially multi-agent automation or a team sharing one local workstation — are bursty and asymmetric: an interactive human engineer needs instant turnaround, 8 coding agents share the same repository prefix, 10 background batch jobs soak up spare compute, and occasionally two 48K–100K codebase analysis jobs burst in. Some workers sit idle waiting on external tools; short jobs are cheaper to evict and cold-recompute than to serialize; deep sessions deserve DDR5/NVMe preservation.

**Lumenfold is built on two simple engineering principles:**

1. **One Elastic Pool, Zero Static Per-Lane Context Caps**: Every session keeps the native logical ceiling (up to **`1,048,576` tokens** pure-VRAM NVFP4 KV without YaRN), borrowing pages dynamically from a single pool and migrating explicitly across **VRAM ↔ pinned DDR5 ↔ xxHash64-verified NVMe ↔ instant eviction + cold recompute**.
2. **The Bitter Lesson — Mechanisms & Truth Inside, Strategy Outside**: Lumenfold contains **zero hidden self-orchestration heuristics**. The engine squeezes maximum SM120 throughput out of RTX 5090 and exposes exact physical telemetry plus deterministic control primitives (strict priority queue, live priority mutation, cancellation, explicit `park`/`thaw`/`evict`) over HTTP — leaving **100% of orchestration policy to humans or Cloud SOTA orchestrators**.

![Lumenfold Architecture: Turning One RTX 5090 into a Controlled Elastic Inference OS](docs/assets/distributed-worker-pool.svg)

- **Deep Dives:** [Architecture & Design Philosophy (EN)](docs/architecture.md) · [架构与设计哲学（中文）](docs/architecture.zh-CN.md) · [Control Plane API Reference (EN)](docs/control-plane.md) · [控制面 API 完整手册（中文）](docs/control-plane.zh-CN.md)

---

## Measured RTX 5090 Performance Profile

All figures below were measured live on a **single NVIDIA RTX 5090 32 GB** (`sm_120a`, WSL2 Ubuntu 24.04, CUDA `13.0.88`, Ryzen 9 9950X, 96 GB DDR5, Samsung 9100 PRO 4 TB NVMe) running **`RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`** (3-run medians, default `LUMENFOLD_QWEN4_DENSE_W4=1`, unique prompt nonces ensuring `cached_tokens = 0` on all uncached benchmarks):

![Lumenfold RTX 5090 Measured Performance Profile](docs/assets/concurrency-scaling.svg)

### 1. Single-Stream Decode (`--max-num-seqs 1`, Native `1,048,576` KV Pool)

| Workload | Median `[3-Run Range]` | Tokens / Round &amp; Latency | Notes |
|---|---:|---:|---|
| **Unspeculated `raw-k0` (`DENSE_W4=0`)** | **`266.7 tok/s`** `[251.1–273.5]` | `3.75 ms/tok` | Full W8 dense linear layers |
| **Unspeculated `raw-k0` (`DENSE_W4=1`)** | **`313.1–316.7 tok/s`** `[310.3–318.9]` | `3.19 ms/tok` | Default dense trunk W4FP4 |
| **Prose (`prose`, DFlash2 dynamic window)** | **`402.0 tok/s`** `[399.7–405.9]` | `2.07 tok/rnd` · `5.1 ms` | `SoloDraftPolicy` narrows verify window automatically |
| **Dialogue (`conv`, DFlash2 dynamic window)** | **`464.4 tok/s`** `[439.8–476.2]` | `2.65 tok/rnd` · `5.5 ms` | Warm steady rounds reach `476–543 tok/s` |
| **Structured / Code (`struct`, DFlash2)** | **`1,002.3 tok/s`** `[978.7–1,010.1]` | `7.23 tok/rnd` · `7.2 ms` | Zero-sync fused CUDA Graph lock-on |

### 2. Continuous Batching Scaling (`--max-num-seqs 32`, `struct` workload, `cache=0`, 3-run medians)

| Concurrency | Steady Overlap Decode | E2E Output (incl. prefill) | Execution Profile |
|---|---:|---:|---|
| **`C = 4`** | **`2,919.7 tok/s`** | **`2,896.9 tok/s`** | Zero `cudaLaunchHostFunc` callbacks on unconstrained graphs |
| **`C = 8`** | **`5,325.7 tok/s`** | **`5,256.3 tok/s`** | Concurrency-adaptive DFlash2 + pure-GPU graphs |
| **`C = 16`** | **`6,351.7 tok/s`** | **`6,018.7 tok/s`** | Shared elastic VRAM KV pool |
| **`C = 32`** | **`8,962.5 tok/s`** | **`8,335.6 tok/s`** | Nearly 9,000 aggregate tok/s on a single consumer 5090 |

### 3. Native Pure-VRAM Long Context (`cache=0`, No YaRN, 3-run medians)

| Context Depth | Cold Prefill Speed | Deep-Context Decode (`DeepTG`) | Notes |
|---|---:|---:|---|
| **`16K`** | **`30,879 tok/s`** | **`412.5 tok/s`** | SM120 `W4Fp4` prefill + compact NVFP4 FlashAttention-2 |
| **`131K`** | **`29,453 tok/s`** | **`369.5 tok/s`** | FP8 E4M3FN QSA indexer + 8-CTA cluster DSMEM Top-K |
| **`500K`** | **`23,755 tok/s`** | **`248.5 tok/s`** | 100% pure-VRAM resident |
| **`1M (1,048,576)`** | **`17,144 tok/s`** | **`270.9 tok/s`** | Full 1M native context in 32 GB VRAM (peak 74.5°C, 0 throttle) |

### 4. Multi-Tenant Shared Prefix & Tier Restore (`host=1 GiB, disk=4 GiB`, 32 lanes)
- **Multi-turn shared prefix**: Turn 1 hit rate **`86.71%`**, Turns 2–4 **`95.60%`**, overall **`93.52%`** (`32/32` think/answer verified).
- **VRAM → DDR5 → NVMe spill & restore**: Turn 2 restore hit rate **`98.07%`** (`246,527 / 251,368` tokens, **`0` dropped sessions**).

---

## Real-World Dogfooding: Single-User + 24-Tenant Live Control Plane

Synthetic benchmarks hide real operational pain. We ran an end-to-end dogfooding suite ([`bench/dogfood_suite.py`](bench/dogfood_suite.py)) using Lumenfold as an actual multi-tenant production server on one 5090 (`36.1 s` total wall time, **all scenarios & 17/17 control-plane checks passed**, GPU peak `45.8 °C`):

![Live Production Dogfooding: 24-Tenant Mixed Workload + Explicit Control Plane on One 5090](docs/assets/multi-tenant-dogfood.svg)

### Part A — Single-User Real Output Verification
1. **Runnable Storage Engine Written in 7.2 Seconds (1A)**: Prompted `Qwen4-35B-A3B-NVFP4` to write a complete, self-contained Python LSM-Tree storage engine (MemTable, WAL crash recovery, SSTable compaction, range scan, and 500+ differential fuzz tests). Measured **TTFT `40.5 ms`**, decode **`687.14 tok/s`**, generating **543 lines (`19.3 KB` / `4,918` tokens)**. We executed the generated script directly with `python3` — **all 5 test suites passed in `0.73 s`**.
2. **105K Real C++ Codebase Comprehension (1B)**: Fed **218 actual Lumenfold C++ source files (`105,001` tokens)** into one session and asked 3 multi-file technical questions:
   - Turn 1 (cold `105,002`-token prefill): **TTFT `3.689 s` (`28,460 tok/s`)**, decode **`524.9 tok/s`**, accurately retrieving `kMagicV2 = {'S','G','K','2'}`, `4096` header/sector alignment, `0x4C465F4B5632ULL`, and `HostKvPool::lease_host_snapshot`.
   - Turn 2 (`105,143` cached tokens): **TTFT dropped to `72.6 ms`** at **`525.8 tok/s`**; Turn 3 (`105,635` cached) **TTFT `47.9 ms`** — **3/3 exact cross-file Q&A passed**.
3. **5 Production JSON Schemas (1C)**: incident postmortem, SQL query AST, GPU benchmark matrix, invoice ledger, and Kubernetes canary rollout plan — **`5/5` passed in `2.26 s`** at **`598.6–712.2 tok/s`** with exact ledger arithmetic (`$3,568.00 + $285.44 + $45.00 = $3,898.44`).

### Part B — 24 Heterogeneous Tenants Sharing One 5090 via Live Control Plane
Simulated 4 VIP interactive engineers (`priority=100`), 8 coding agents sharing a 4K repo prefix (`priority=10`), 10 background batch workers (`priority=-10`), and 2 heavy 48K-context analysts (`priority=50`) simultaneously:
- **Deterministic priority under saturation**: With all 32 lanes saturated and 34 overflow requests queued, VIP median TTFT was **`3.14 s`** (`~50 tok/s` per engineer) vs **`6.73 s`** for queued background workers; the 8 coding agents achieved **`99.1%` shared-prefix cache hits** (`59–68 tok/s` each).
- **Sub-millisecond live control**: `POST /v1/control/requests/103/priority` promoted a queued job to `250` in **`0.37 ms`**; `DELETE` cancelled active/queued jobs cleanly (`200` / exact **`499`** on non-streaming client).
- **Explicit tier migration & instant reclaim**: Calling `/park` on a running session without `preempt:true` returned exact **`409 Conflict`**; `16/16` idle sessions parked cleanly to DDR5; preempt-parking a live stream (`batch-9`, `55.5 MB`) to NVMe took **`141.2 ms`**. Two simultaneous **48K-context analysts** immediately borrowed the freed VRAM (**`30.0K tok/s` aggregate prefill, `412 tok/s` aggregate decode, `601 MB` VRAM**), and `DELETE` reclaimed **`96,384` KV tokens** instantaneously.
- **NVMe thaw vs cold recompute math**: Thawing `8,358`-token `batch-8` (`102.4 MB`) from NVMe took **`57.25 ms`** (disk → RAM incl. xxHash64 verification) + **`5.54 ms`** (RAM → VRAM) + **`22.09 ms`** Turn 2 TTFT (**`84.88 ms` total vs `280.33 ms` cold prefill — `12.69×` TTFT speedup / `3.3×` net**).

---

## Honest Limitations & Known Rough Edges

No hype, no hiding flaws. Here are the real constraints and open limitations today:

1. **Strict hardware & model scope**: Built specifically for **NVIDIA RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux / WSL2 + Qwen4 (`qwen4exp`)**. Older GPUs (`sm_80`/`sm_89`), CUDA 12.x (`ptxas` 12.8 caps `sm_120a` static SMEM at 48 KB), and native Windows builds are unsupported.
2. **Elastic KV pool scales with `max_num_seqs`**: While no lane has a static context cap, every configured lane reserves BF16 GDN recurrent state + DFlash scratch — giving **`1,048,576`** KV tokens at `1` lane, **`1,014,272`** at `16` lanes, and **`762,368`** at `32` lanes.
3. **~50 MB fixed GDN state floor per parked session**: Qwen4-35B-A3B has 30 GDN recurrent layers, so even a short `1,017`-token session serializes to `55.5 MB` on disk (`8,358` tokens is `102.4 MB`). Because cold prefill runs at `~30K tok/s` (`~65 ms` for `2K` tokens), **short `<2K` idle sessions are better evicted (`DELETE`) and recomputed cold; `park`/`thaw` pays off cleanly from `≥8K` to `100K+`**.
4. **Greedy `T=0.0` unbounded JSON-array repetition**: While all 5 bounded production JSON schemas (`1C`) pass **`5/5`** (`599–712 tok/s`) and `conv.ids` passes cleanly at `T=0.6` (`404.2 tok/s`, `schema=True`), at strict **`T=0.0` greedy with unbounded JSON array schemas** (e.g. `conv.ids` in `bench_fair.py`), warm-shortlist trajectories can enter a valid-JSON row-repetition loop past token 375 until `max_tokens=2048` truncates the JSON (`finish_reason="length"`, `0/3`). Practical guidance: specify `maxItems` on JSON arrays or use `T > 0`.
5. **WSL2 virtualization tax & host RAM sizing**: All numbers above were captured on WSL2 (WDDM adds small sync/submit overhead relative to bare-metal Linux). On 96 GB shared desktops, pinning `--prefix-cache-host-gb 36` leaves tight Windows host headroom; `4–16 GB` is recommended for interactive desktop workstations.
6. **External test caveats**: All **`21/21` core `qwen4exp` CTests pass** (including live GPU/HTTP Control Plane integration). Legacy `sinfer_host_kv_tier_test` on `qwen3_5_moe` has a pre-existing bit-exact greedy repeat failure, and `sinfer_model_wake_http_test`'s hardcoded `300 ms` wake deadline only fits tiny synthetic checkpoints rather than a `20.36 GiB` model.

---

## Control Plane API Overview

All `/v1/control/*` endpoints **bypass the generation admission semaphore** (staying sub-millisecond even at 32-lane saturation) while preserving `--api-key` authentication. See [docs/control-plane.md](docs/control-plane.md) for full schemas.

| Endpoint | Purpose |
|---|---|
| `GET /v1/control/telemetry` | Live physical ground truth: elastic KV total/used/free tokens, VRAM, DDR5, NVMe bytes &amp; counters, active/queued counts |
| `GET /v1/control/sessions` | Inspect all sessions (`running \| retained_vram \| parked_host \| parked_disk`) with exact per-tier byte footprints |
| `POST /v1/control/sessions/{id}/park` | Explicitly migrate a session to `host` (DDR5) or `disk` (NVMe); returns `409` if running unless `"preempt": true` |
| `POST /v1/control/sessions/{id}/thaw` | Explicitly promote a parked session back to `host` or `vram` (`409` if no room — never silently evicts peers) |
| `DELETE /v1/control/sessions/{id}` | Evict a session and reclaim VRAM, DDR5, and unshared NVMe chunks immediately |
| `GET /v1/control/requests` | List active and queued requests (`priority`, `session_id`, `generated_tokens`) |
| `POST /v1/control/requests/{id}/priority` | Mutate queued request priority live (strict `(priority DESC, arrival_seq ASC)` admission) |
| `DELETE /v1/control/requests/{id}` | Cancel queued or running request (optional `?park=host\|disk\|none`; exact `499` / `finish_reason="cancelled"`) |

---

## Build, Convert & Run

### 1. Prerequisites
- **NVIDIA RTX 5090 (`sm_120a`)** + **CUDA 13.0+** driver & toolkit (Ubuntu 24.04 / WSL2)
- System packages: `build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`, Rust/Cargo (for pinned `llguidance`), Python `>= 3.11`.
- Checkpoints: [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

### 2. Build `lumenfold-engine`
```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# Tip: SM120 CUTLASS templates use ~1.5-2 GB RAM per nvcc job; keep -j8..-j12.
```

### 3. Convert Checkpoint (`.sinfer`)
```bash
pip install -r requirements-convert.txt

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.sinfer \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 4. Launch Production Server (Elastic Pool + 3-Tier Cache + Control Plane)
```bash
export LD_LIBRARY_PATH="$(pwd)/build:${LD_LIBRARY_PATH}"

./build/lumenfold-engine /path/to/qwen4-35b-dflash2.sinfer \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 5094 \
  --kv-cache-dtype nvfp4 \
  --kv-capacity auto \
  --elastic-kv \
  --kv-admission ondemand \
  --max-model-len 1048576 \
  --max-num-seqs 32 \
  --spec dflash --draft-tokens 7 --spec-adaptive \
  --enable-prefix-caching \
  --prefix-cache-host-gb 8 \
  --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /tmp/lumenfold_kv_disk \
  --max-pending-requests 128 \
  --enable-auto-tool-choice \
  --thinking-retention all
```

---

## License & Upstream Attribution

Lumenfold is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)). It is an independent community derivative of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, originally derived from [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), incorporating adapted MIT-licensed kernels and utilities from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis), and Apache-2.0 prefix-cache logic from SGLang. Lumenfold is not affiliated with or endorsed by any upstream organization; see [`NOTICE`](NOTICE) for complete file-level provenance and license texts.
