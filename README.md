# Lumenfold

*Turn a single consumer RTX 5090 PC into a controlled, elastic inference OS: one unified 32-lane + vision + native 1M pure-VRAM pool, fast single-stream, ~10K tok/s peak batching, and explicit VRAM / DDR5 / NVMe / QoS control driven by external orchestrators.*

English | [简体中文](README.zh-CN.md)

---

## Why Lumenfold Exists

The biggest bottleneck in local LLM serving is rarely raw GPU FLOPS — it is **stranded hardware**:

- Fixed-slot deployments slice 32 GB of VRAM into static per-lane context windows (open high concurrency and every lane's context collapses), or force you to restart between a "single-stream long-context mode" and a "multi-lane short-context mode" while 96 GB of DDR5 and a 4 TB NVMe drive sit idle.
- Real workloads — especially multi-agent automation or a team sharing one local workstation — are bursty and asymmetric: an interactive human engineer needs instant turnaround, 8 coding agents share the same repository prefix, 10 background batch jobs soak up spare compute, and occasionally two 48K–100K (or even 1M) codebase analysis jobs burst in. Some workers sit idle waiting on external tools; short jobs are cheaper to evict and cold-recompute than to serialize; deep sessions deserve DDR5/NVMe preservation.

**Lumenfold is built on two simple engineering principles:**

1. **One Unified Elastic Pool (Zero Static Per-Lane Caps, Zero Mode Split)**: Never slice VRAM statically per lane, and never choose between concurrency and 1M context. Using slot-major on-demand CUDA VMM (`ElasticSlotPool`), **a single unified `--vision --offload-vision --max-num-seqs 32` server retains full native `1,048,576` (1M) pure-VRAM NVFP4 context (`1,196,032`-token shared KV pool, zero YaRN)**; sessions borrow 64-token pages dynamically and migrate explicitly across **VRAM ↔ pinned DDR5 ↔ xxHash64-verified NVMe ↔ instant eviction + cold recompute**.
2. **The Bitter Lesson — Mechanisms & Truth Inside, Strategy Outside**: Lumenfold contains **zero hidden self-orchestration heuristics**. The engine squeezes maximum SM120 throughput out of RTX 5090 and exposes exact physical telemetry plus deterministic control primitives (strict priority queue, live priority mutation, cancellation, explicit `park`/`thaw`/`evict`, and deterministic in-batch VIP QoS isolation `/v1/control/qos`) over HTTP — leaving **100% of orchestration policy to humans or Cloud SOTA orchestrators**.

![Lumenfold Architecture: Turning One RTX 5090 into a Controlled Elastic Inference OS](docs/assets/distributed-worker-pool.svg)

- **Deep Dives:** [Architecture & Design Philosophy (EN)](docs/architecture.md) · [架构与设计哲学（中文）](docs/architecture.zh-CN.md) · [Control Plane API Reference (EN)](docs/control-plane.md) · [控制面 API 完整手册（中文）](docs/control-plane.zh-CN.md)

---

## Measured RTX 5090 Performance Profile

All figures below were measured live on a **single NVIDIA RTX 5090 32 GB** (`sm_120a`, WSL2 Ubuntu 24.04, CUDA `13.0.88`, Ryzen 9 9950X, 96 GB DDR5, Samsung 9100 PRO 4 TB NVMe) running **`RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`** (3-run medians, default `LUMENFOLD_QWEN4_DENSE_W4=1`, unique prompt nonces ensuring `cached_tokens = 0` on all uncached benchmarks):

![Lumenfold RTX 5090 Measured Performance Profile](docs/assets/concurrency-scaling.svg)

### 1. Single-Stream Decode (Unified 32-Lane + Vision / `seqs=1`, Native `1,048,576` KV Pool)

| Workload | Measured (Unified 32-Lane+Vision / `seqs=1`) | Key Metric | Notes |
|---|---:|---:|---|
| **Unspeculated `raw-k0` (`DENSE_W4=0`)** | **`266.7 tok/s`** | `3.75 ms/tok` | Full W8 dense linear layers |
| **Unspeculated `raw-k0` (`DENSE_W4=1`)** | **`325.8 tok/s`** | `3.07 ms/tok` | Default dense trunk W4FP4 |
| **Prose (`prose`, DFlash2 dynamic window)** | **`356.5 / 412.3 tok/s`** | `2.1–2.2 tok/rnd` | `SoloDraftPolicy` narrows verify window automatically |
| **Dialogue (`conv`, DFlash2 dynamic window)** | **`451.2 / 464.4 tok/s`** | `2.7 tok/rnd` | Warm steady rounds reach `543 tok/s` |
| **Structured / Code (`struct`, DFlash2)** | **`941.8 / 1,097.5 tok/s`** | `7.3 tok/rnd` | Zero-sync fused CUDA Graph lock-on |
| **Strict `T=0.0` Unbounded JSON Schema (`grammar`)** | **`281.4 tok/s`** | **`schema=3/3` (`rep=0.000`)** | Precision-exact `hc-fused` norm; shortlist bit-identical to full-head |

### 2. Continuous Batching Scaling (Unified `--max-num-seqs 32 --vision --offload-vision`, `struct`, `cache=0`)

| Concurrency | Steady Overlap Decode | E2E Output (incl. prefill) | Execution Profile |
|---|---:|---:|---|
| **`C = 4`** | **`2,713.8 tok/s`** | **`2,643.8 tok/s`** | Zero `cudaLaunchHostFunc` callbacks on unconstrained graphs |
| **`C = 8`** | **`4,900.8 tok/s`** | **`4,790.5 tok/s`** | Concurrency-adaptive DFlash2 + pure-GPU graphs |
| **`C = 16`** | **`6,761.6 tok/s`** | **`6,661.5 tok/s`** | Shared `1,196K` elastic VRAM KV pool |
| **`C = 32`** | **`9,728.0 tok/s`** `[9,604.7–10,059.7]` | **`9,466.9 tok/s`** | Breaks **10,000 tok/s peak** on one consumer 5090 (`4,986 MiB` VRAM free) |

### 3. Native Pure-VRAM Long Context (`cache=0`, No YaRN, Zero CPU Offload)

| Context Depth | Cold Prefill Speed | Deep-Context Decode (`DeepTG`) | Notes |
|---|---:|---:|---|
| **`16K`** | **`30,879 tok/s`** | **`412.5 tok/s`** | SM120 `W4Fp4` prefill + compact NVFP4 FlashAttention-2 |
| **`131K`** | **`29,453 tok/s`** | **`369.5 tok/s`** | FP8 E4M3FN QSA indexer + 8-CTA cluster DSMEM Top-K |
| **`500K`** | **`23,755 tok/s`** | **`248.5 tok/s`** | 100% pure-VRAM resident |
| **`1M (1,048,576)`** | **`17,144 tok/s`** (`seqs=1`) / **`15,250 tok/s`** (`32-lane+vision`) | **`270.9 / 219.0 tok/s`** | Live **`1,048,064`-token** pure-VRAM run on unified 32-lane+vision leaves **`910 MiB` free** |

### 4. Multi-Tenant Shared Prefix & Tier Restore (`host=1 GiB, disk=4 GiB`, 32 lanes)
- **Multi-turn shared prefix**: Turn 1 hit rate **`86.71%`**, Turns 2–4 **`95.60%`**, overall **`93.52%`** (`32/32` think/answer verified).
- **VRAM → DDR5 → NVMe spill & restore**: Turn 2 restore hit rate **`98.07%`** (`246,527 / 251,368` tokens, **`0` dropped sessions**).

---

## Real-World Dogfooding, In-Batch VIP QoS & 200-Cycle Chaos Soak

Synthetic benchmarks hide real operational pain. Two reproducible harnesses exercise Lumenfold as a live multi-tenant production server on one 5090:

![Live Production Dogfooding: 24-Tenant Mixed Workload + Explicit Control Plane on One 5090](docs/assets/multi-tenant-dogfood.svg)

### Part A — Single-User + 24-Tenant Live Control Plane ([`bench/dogfood_suite.py`](bench/dogfood_suite.py), `36.1 s`, 17/17 checks passed, peak `45.8 °C`)
1. **Runnable Storage Engine Written in 7.2 Seconds (1A)**: Prompted `Qwen4-35B-A3B-NVFP4` to write a complete Python LSM-Tree storage engine (MemTable, WAL crash recovery, SSTable compaction, range scan, and 500+ differential fuzz tests). Measured **TTFT `40.5 ms`**, decode **`687.14 tok/s`**, generating **543 lines (`19.3 KB` / `4,918` tokens)** — executed live with `python3`, **all 5 test suites passed in `0.73 s`**.
2. **105K Real C++ Codebase Comprehension (1B)**: Fed **218 actual Lumenfold C++ source files (`105,001` tokens)** into one session: Turn 1 cold prefill **TTFT `3.689 s` (`28,460 tok/s`)**, decode **`524.9 tok/s`**, accurately retrieving `{'S','G','K','2'}`, `4096` header alignment, `0x4C465F4B5632ULL`, and `HostKvPool::lease_host_snapshot`; Turn 2 (`105,143` cached) **TTFT `72.6 ms`** at **`525.8 tok/s`**; Turn 3 (`105,635` cached) **TTFT `47.9 ms`** — **3/3 exact cross-file Q&A passed**.
3. **5 Production JSON Schemas (1C)**: incident postmortem, SQL query AST, GPU benchmark matrix, invoice ledger, and Kubernetes canary rollout plan — **`5/5` passed in `2.26 s`** at **`598.6–712.2 tok/s`** with exact ledger arithmetic (`$3,568.00 + $285.44 + $45.00 = $3,898.44`).
4. **24 Heterogeneous Tenants + Live Control Plane**: 4 VIP engineers (`priority=100`), 8 coding agents sharing a 4K repo prefix (`priority=10`, **`99.1%` hit rate**), 10 background batch workers (`priority=-10`), and 2 heavy 48K-context analysts (`priority=50`): sub-millisecond live priority boost (**`0.37 ms`**), exact **`499`** cancel, exact **`409`** conflict on un-preempted running park, `16/16` DDR5 park, **`141.2 ms`** preempt-park (`55.5 MB`) to NVMe, **`30.0K tok/s`** dual-48K prefill followed by instant **`96,384`-token** `DELETE` reclaim, and verified **`84.88 ms`** NVMe thaw of `8,358` tokens (`102.4 MB`: `57.25 ms` disk→RAM incl. xxHash64 + `5.54 ms` RAM→VRAM + `22.09 ms` TTFT vs `280.33 ms` cold — **`12.69×` TTFT / `3.3×` net speedup**).

### Part B — Deterministic In-Batch VIP QoS + 200-Cycle Chaos Soak ([`bench/soak_suite.py`](bench/soak_suite.py))
- **Eliminating batch-drag on VIP interactive traffic**: On the live unified 32-lane + vision + 1M server under saturated background load, enabling `POST /v1/control/qos` lifts VIP decode from **`69.5 tok/s`** (OFF; range `42–70 tok/s`) to **`200.9 tok/s`** (`stride+cap`, `2.89×`) and **`321.0 tok/s`** (`defer_background_prefill`, **`4.62×`**; range `279–321 tok/s`) while maintaining **`zero_starvation=True`** for background tasks.
- **200-cycle chaos soak (`10.67 s`)**: Continuously interleaves `park(host/disk)`, `preempt=true`, `thaw`, `DELETE`, live cancel/priority boosts, and concurrent traffic; verifies zero VRAM/DDR5/NVMe accounting drift (`drift_violation_count=0`) and **`0` leftover sessions, `0` orphan NVMe files, and `0` `.tmp` partials**.
- **Full CTest Suite**: **`16/16` CTests passing with zero skips** (including `sinfer_host_kv_tier_test` passing `48/48` bit-identical with zero env flags, `test_hyper_connection` 3000× multiscale precision test, `test_file_kv_store`, `test_host_kv_pool`, `test_elastic_kv_region`, and `sinfer_control_plane_test`).

---

## Honest Limitations & Known Rough Edges

No hype, no hiding flaws. Here are the real constraints today:

1. **Strict hardware & model scope**: Built specifically for **NVIDIA RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux / WSL2 + Qwen4 (`qwen4exp`)**. Older GPUs (`sm_80`/`sm_89`), CUDA 12.x (`ptxas` 12.8 caps `sm_120a` static SMEM at 48 KB), and native Windows builds are unsupported.
2. **Accelerated chaos soak ≠ 72-hour wall-clock production uptime**: `bench/soak_suite.py` proves 200 cycles of high-density state-machine and NVMe hygiene, but does not replace multi-day real-time wall-clock uptime under irregular agent workloads.
3. **~50 MB fixed GDN state floor per parked session**: Qwen4-35B-A3B has 30 GDN recurrent layers, so even a short `1,017`-token session serializes to `55.5 MB` on disk (`8,358` tokens is `102.4 MB`). Because cold prefill runs at `~30K tok/s` (`~65 ms` for `2K` tokens), **short `<2K` idle sessions are better evicted (`DELETE`) and recomputed cold; `park`/`thaw` pays off cleanly from `≥8K` to `100K+`**.
4. **WSL2 virtualization tax & host RAM sizing**: All numbers above were captured on WSL2 (WDDM adds small sync/submit overhead relative to bare-metal Linux). On 96 GB shared desktops, `--prefix-cache-host-gb` of **`8–16 GB`** keeps generous Windows host headroom.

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
| `GET/POST /v1/control/qos` | **Deterministic in-batch VIP QoS isolation** (default OFF): `vip_priority_threshold`, `background_decode_stride`, `background_prefill_chunk_cap`, `defer_background_prefill` |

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

### 4. Launch Unified Production Server (32 Lanes + Vision + Native 1M Elastic Pool + 3-Tier Cache + Control Plane)
```bash
export LD_LIBRARY_PATH="$(pwd)/build:${LD_LIBRARY_PATH}"

./build/lumenfold-engine /path/to/qwen4-35b-dflash2.sinfer \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 5094 \
  --vision --offload-vision \
  --kv-cache-dtype nvfp4 \
  --kv-capacity auto \
  --elastic-kv \
  --kv-admission ondemand \
  --max-model-len auto \
  --max-num-seqs 32 \
  --spec dflash --draft-tokens 7 --spec-adaptive \
  --enable-prefix-caching \
  --prefix-cache-host-gb 16 \
  --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /tmp/lumenfold_kv_disk \
  --max-pending-requests 128 \
  --enable-auto-tool-choice \
  --thinking-retention all
```

---

## License & Upstream Attribution

Lumenfold is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)). It is an independent community derivative of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, originally derived from [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), incorporating adapted MIT-licensed kernels and utilities from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis), and Apache-2.0 prefix-cache logic from SGLang. Lumenfold is not affiliated with or endorsed by any upstream organization; see [`NOTICE`](NOTICE) for complete file-level provenance and license texts.
