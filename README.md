# Lumenfold

*Turn a single consumer RTX 5090 PC into a controlled, elastic inference OS: zero-floor CUDA VMM concurrency (`--max-num-seqs auto`) + Vision always ON + native 1M pure-VRAM pool (`YaRN=OFF`), fast single-stream, high-concurrency scaling, and explicit VRAM / DDR5 / NVMe / QoS control driven by external orchestrators.*

English | [简体中文](README.zh-CN.md)

---

## Why Lumenfold Exists

The biggest bottleneck in local LLM serving is rarely raw GPU FLOPS — it is **stranded hardware**:

- Fixed-slot deployments slice 32 GB of VRAM into static per-lane context windows (open high concurrency and every lane's context collapses), pre-lock gigabytes of idle scratch per concurrency slot, or force you to restart between a "single-stream long-context mode" and a "multi-lane short-context mode" while 96 GB of DDR5 and a 4 TB NVMe drive sit idle.
- Real workloads — especially multi-agent automation or a team sharing one local workstation — are bursty and asymmetric: an interactive human engineer needs instant turnaround without getting dragged down by background batches, 8 coding agents share the same repository prefix, background batch jobs soak up spare compute, and heavy 48K–100K (or even 1M) codebase analysis jobs burst in. Some workers wait on external tools; short jobs are cheaper to evict and cold-recompute than to serialize; deep sessions deserve DDR5/NVMe preservation.

**Lumenfold is built on two simple engineering principles:**

1. **One Unified Zero-Floor Elastic Pool (No Hard-Coded Concurrency Cap, No Mode Split)**: Never slice VRAM statically per lane, never lock VRAM for idle concurrency slots, and never choose between concurrency and 1M context. Using slot-major and row-major CUDA VMM (`ElasticSlotPool`, `floor_slots=0`) across `LinearAttentionStatePool` + packed `NgramPleStatePool`, `qsa_tail_pool_`, `gdn_replay_pool_`, `round_prefix_pool_`, `workspace_prefix_pool_`, draft commit pools, and checkpoint stores — paired with lazy runtime `batch >= 2` CUDA Graph capture — **a single unified `--vision --offload-vision --max-num-seqs auto` server retains full native `1,048,576` (1M) pure-VRAM NVFP4 context (`1,368,064`-token shared KV pool, `YaRN=OFF`)** while scaling seamlessly without restart from 1-lane 1M up to `64+` concurrent lanes (peak aggregate throughput **`9,272.6 tok/s` at `C=32`**). Idle free VRAM differs by only **`8.0 MiB`** across `--max-num-seqs 1`, `32`, and `auto` (`128` virtual slots, `mapped_slot_vram_bytes = 0.0 MiB`).
2. **The Bitter Lesson — Mechanisms & Truth Inside, Strategy Outside**: Lumenfold contains **zero hidden self-orchestration heuristics** and **zero implicit eviction of named sessions**. Named `session_id` states in `retained_vram` are never silently evicted by LRU heuristics; when VRAM or slots are full, incoming requests wait in strict `(priority DESC, arrival_seq ASC)` order and `thaw` returns `409 Conflict`. The engine squeezes maximum SM120 throughput out of RTX 5090 and exposes exact physical telemetry plus deterministic control primitives (`park`/`thaw`/`DELETE`, `POST /v1/control/prefix-cache/clear`, and deterministic in-batch VIP QoS isolation `/v1/control/qos`) over HTTP on a physically isolated control port (`--control-port 5095`) — leaving **100% of orchestration policy to humans or Cloud SOTA orchestrators**.

![Lumenfold Architecture: Turning One RTX 5090 into a Controlled Elastic Inference OS](docs/assets/distributed-worker-pool.svg)

- **Deep Dives:** [Architecture & Design Philosophy (EN)](docs/architecture.md) · [架构与设计哲学（中文）](docs/architecture.zh-CN.md) · [Control Plane API Reference (EN)](docs/control-plane.md) · [控制面 API 完整手册（中文）](docs/control-plane.zh-CN.md)

---

## Measured RTX 5090 Performance Profile (Single Commit `f2ef0c1`)

All figures below were measured live from **a single unified `--max-num-seqs auto --vision --offload-vision` process** on a **single NVIDIA GeForce RTX 5090** (`sm_120a`, WSL2 Ubuntu 24.04, CUDA `13.0+`, Ryzen 9 9950X, 96 GB DDR5, Samsung 9100 PRO 4 TB NVMe) running **`RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`** (3-run medians, default `LUMENFOLD_QWEN4_DENSE_W4=1`, unique prompt nonces ensuring `cached_tokens = 0` on all uncached benchmarks):

![Lumenfold RTX 5090 Measured Performance Profile](docs/assets/concurrency-scaling.svg)

### 1. Single-Stream Decode & Vision Verification (Unified `--max-num-seqs auto + Vision`, `YaRN=OFF`)

| Workload | Measured Speed | Key Metric | Notes |
|---|---:|---:|---|
| **Unspeculated `raw-k0` (`DENSE_W4=1` default)** | **`317.8 tok/s`** | `3.15 ms/tok` | Default dense trunk W4FP4 baseline |
| **Prose (`prose`, DFlash2 dynamic window)** | **`397.0 tok/s`** | `TTFT 128.2 ms` (`rep=0.001`) | `SoloDraftPolicy` narrows verify window automatically |
| **Dialogue (`conv`, DFlash2 dynamic window)** | **`482.4 tok/s`** | `TTFT 121.6 ms` (`rep=0.000`) | Dynamic multi-turn speculative decode |
| **Structured / Code (`struct`, DFlash2)** | **`963.6 tok/s`** | `TTFT 1121.3 ms` (`rep=0.000`) | Zero-sync fused CUDA Graph lock-on |
| **Strict `T=0.0` Unbounded JSON Schema (`grammar`)** | **`311.0 tok/s`** | **`schema=3/3` (`rep=0.000`)** | Precision-exact `hc-fused` norm; shortlist bit-identical to full-head |
| **Vision End-to-End (`vision`)** | **Verified `PASS` (`3/3`)** | **`TTFT 1474.0 ms`**, `381.9 tok/s` describe | Always-on vision tower (`--vision --offload-vision`) |

### 2. No-Restart Elastic Concurrency Scaling (Same `--max-num-seqs auto` Process, `struct`, `cache=0`)

Idle free VRAM comparison across `--max-num-seqs 1` (`8,489 MiB` free), `32` (`8,487 MiB` free), and `auto` (`8,481 MiB` free): max delta **`8.0 MiB`** (`mapped_slot_vram_bytes = 0.0 MiB` at idle).

| Concurrency | Steady Overlap Decode | E2E Output (incl. prefill) | Execution Profile |
|---|---:|---:|---|
| **`C = 1`** | **`1,003.6 tok/s`** | **`789.8 tok/s`** | Pure-GPU unconstrained DFlash2 CUDA Graph + Elastic VMM (`8,437 MiB` free, `1003.5 tok/s`/lane) |
| **`C = 4`** | **`2,322.7 tok/s`** | **`1,987.6 tok/s`** | Pure-GPU unconstrained DFlash2 CUDA Graph + Elastic VMM (`8,061 MiB` free, `576.1 tok/s`/lane) |
| **`C = 8`** | **`4,245.9 tok/s`** | **`3,626.1 tok/s`** | Pure-GPU unconstrained DFlash2 CUDA Graph + Elastic VMM (`7,735 MiB` free, `525.0 tok/s`/lane) |
| **`C = 16`** | **`6,709.7 tok/s`** | **`5,866.7 tok/s`** | Pure-GPU unconstrained DFlash2 CUDA Graph + Elastic VMM (`7,055 MiB` free, `415.5 tok/s`/lane) |
| **`C = 32`** | **`9,272.6 tok/s`** | **`8,191.1 tok/s`** | Peak aggregate throughput on same `auto` process (`5,621 MiB` free, `286.9 tok/s`/lane) |
| **`C = 64`** | **`3,296.1 tok/s`** | **`3,196.7 tok/s`** | Same `--max-num-seqs auto` process, zero restart (`3,293 MiB` free, `51.4 tok/s`/lane) |

### 3. Native Pure-VRAM Long Context (Same Unified Process, `cache=0`, `YaRN=OFF`, Zero CPU Offload)

| Context Depth | Cold Prefill Speed | Deep-Context Decode (`DeepTG`) | Free VRAM & Notes |
|---|---:|---:|---|
| **`16K`** | **`9,754 tok/s`** | **`362.4 tok/s`** | `YaRN=OFF`, pure VRAM resident (`7,000 MiB` free) |
| **`131K`** | **`20,020 tok/s`** | **`322.5 tok/s`** | `YaRN=OFF`, pure VRAM resident (`6,434 MiB` free) |
| **`500K`** | **`19,118 tok/s`** | **`291.2 tok/s`** | `YaRN=OFF`, pure VRAM resident (`4,424 MiB` free) |
| **`1M (1,048,576)`** | **`14,858 tok/s`** | **`262.4 tok/s`** | Same unified `auto` + vision process (`YaRN=OFF`); **`1,194 MiB` free** (> `512 MiB` floor) |

### 4. Shared Prefix Cache & Tier Restore (`host=16 GiB, disk=16 GiB`)
- **2-Hit Hot Prefix Reuse (`bench/benchmark.py --suite prefix`)**: cold TTFT **`745.8 ms`** → hot TTFT **`108.1 ms`** (**`6.91×` TTFT speedup**).
- **Production 8-coder & 107K repo prefix reuse (`bench/dogfood_suite.py`)**: 8 concurrent coders sharing a 4K repo prefix achieved **`86.6%` cache hit** (Coders 1–7 reused `4,096 / 4,137` tokens; Coder 0 cold); 107K Turn 2/3 cached **`106,989` / `107,569` tokens** (TTFT `137.2 / 145.6 ms`).

---

## Real-World Dogfooding, In-Batch VIP QoS & 200-Cycle Chaos Soak

Two reproducible harnesses exercise Lumenfold from the same commit (`f2ef0c1`) as a live multi-tenant production server on one RTX 5090:

![Live Production Dogfooding: 24-Tenant Mixed Workload + Explicit Control Plane on One 5090](docs/assets/multi-tenant-dogfood.svg)

### Part A — Single-User + 24-Tenant Live Control Plane ([`bench/dogfood_suite.py`](bench/dogfood_suite.py), `114.7 s`, 5/5 scenarios OK, 17/17 Scenario-2 checks passed, peak `75.4 °C`)
1. **LSM-Tree Storage Engine Artifact (`11.46 s`, 1A)**: Prompted `Qwen4-35B-A3B-NVFP4` to write a complete Python LSM-Tree storage engine (MemTable, WAL crash recovery, SSTable compaction, range scan, and 500+ differential fuzz tests). Measured **TTFT `1276.7 ms`**, decode **`694.09 tok/s`**, generating **664 lines (`22.7 KB` / `6,021` tokens)** — executed cleanly live with `python3` (**`exit=0`, `syntax_ok=True`, `1.45 s`**).
2. **107K Real C++ Codebase Comprehension (1B)**: Fed **5 core Lumenfold C++ source files (`106,829` tokens)** into one session: Turn 1 cold prefill **TTFT `5.715 s` (`18,694 tok/s`)**, decode **`604.9 tok/s`**; Turn 2 (`106,989` cached) **TTFT `137.2 ms`** at **`486.8 tok/s`**; Turn 3 (`107,569` cached) **TTFT `145.6 ms`** — **3/3 exact cross-file Q&A passed**.
3. **5 Production JSON Schemas (1C)**: incident postmortem, SQL query AST, GPU benchmark matrix, invoice ledger, and Kubernetes canary rollout plan — **`5/5` passed in `7.51 s`** at **`489.0–623.9 tok/s`** with exact ledger arithmetic.
4. **24 Heterogeneous Tenants + Live Control Plane**: 4 VIP engineers (`priority=100`), 8 coding agents sharing a 4K repo prefix (`priority=10`, **`86.6%` hit rate**), 10 background batch workers (`priority=-10`), and 2 heavy 48K-context analysts (`priority=50`): low-latency live priority boost (**`4.71 ms`**), exact **`499`** cancel, exact **`409`** conflict on un-preempted running park, `16/16` DDR5 park, **`167.8 ms`** preempt-park (`90.5 MiB`) to NVMe, **`15.3K tok/s`** dual-48K prefill followed by instant **`96,384`-token** `DELETE` reclaim, and verified **`138.26 ms`** NVMe thaw of `8,352` tokens (`133.1 MiB`: `57.64 ms` disk→RAM incl. xxHash64 + `14.71 ms` RAM→VRAM + `65.91 ms` TTFT vs `424.37 ms` cold — **`6.44×` TTFT / `3.07×` net speedup from disk, `5.26×` from host**) (isolated 3-round `park_thaw` median on 8,420 tokens: `70.5 ms` warm vs `1412.3 ms` cold = **`20.03×` TTFT** / `1159.9 ms` net = **`1.22×`**, host tier **`19.38×` TTFT / `1.30×` net**).

### Part B — Deterministic In-Batch VIP QoS + 200-Cycle Chaos Soak ([`bench/soak_suite.py`](bench/soak_suite.py))
- **Full-lifecycle VIP SLA isolation (`POST /v1/control/qos`, `isolate_vip_batch: true`)**: Protects VIP requests across **decoding, prefilling, KV-stalled, and queued** states, splits pure-VIP rounds from pure-background rounds, enforces `>= 64`-token background prefill chunk caps (plus `defer_background_prefill` so background prefill chunks don't stall VIP ticks), orders multiple VIPs by `(priority DESC, arrival_seq ASC)`, and serves `/v1/control/*` on isolated `--control-port 5095` (**P99 `6.6 ms`**, `100.0%` 200 OK under 200 saturating inference connections).
  - Under saturated background concurrency, VIP decode lifts from **`57.3 tok/s`** (OFF) to **`113.6 tok/s`** (`isolate_vip_batch` alone, `1.98×`), **`150.2 tok/s`** (`stride+cap`, `2.62×`), and **`306.4 tok/s`** (`isolate+defer+cap`, **`5.35×`**) with **`zero_starvation=True`**, and VIP prefill TTFT under heavy background prefill drops from **`105.0 ms`** to **`82.3 ms`**.
- **Strict 200-cycle chaos soak (`10.59 s`)**: Calls `POST /v1/control/prefix-cache/clear` before baseline and after cleanup, continuously interleaves `park(host/disk)`, `preempt=true`, `thaw`, `DELETE`, live cancel/priority boosts, and named-session pressure checks; verifies strict **`kv_delta_tokens == 0`** (zero positive leak and zero negative drift), **`0` implicit named-session evictions**, **`0` drift violations**, and **`0` leftover sessions, `0` orphan NVMe files, and `0` `.tmp` partials**.
- **CTest Verification (`f2ef0c1`)**: **`223` passed / `36` skipped / `9` failed** (total `268`; skipped breakdown: 36 hardware/optional-model fixture guards (multi-GPU, SM90, LoRA, Inkling/Qwen3.5/Gemma artifacts); non-engine failures (`engine_code_failures=0`): 8 tests requiring unshipped external parser/frontend fixtures; 1 WSL2 WDDM `cudaMallocAsync` 0-KiB OOM sticky-error quirk (`sinfer_sampled_logprob_oom_test`)). Verified core suites passing on this build include `sinfer_file_kv_store_test`, `sinfer_host_kv_tier_test`, `sinfer_bounded_expert_cache_test`, `sinfer_gqa_attention_test`, `sinfer_sigmoid_mul_test`, `sinfer_vision_attention_test`, `sinfer_control_plane_test`.

---

## Honest Limitations & Known Rough Edges

No hype, no hiding flaws. Here are the real physical constraints today:

1. **Strict hardware & model scope**: Built specifically for **NVIDIA RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux / WSL2 + Qwen4 (`qwen4exp`)**. Older GPUs (`sm_80`/`sm_89`), CUDA 12.x (`ptxas` 12.8 caps `sm_120a` static SMEM at 48 KB), and native Windows builds are unsupported.
2. **Windows `gaming` mode vs. pure-VRAM 1M capacity**: On shared Windows 11 + WSL2 desktops, switching the GPU to `gaming` mode lets Windows DWM and desktop apps claim 1–2+ GiB of VRAM. Because pure-VRAM `1,048,576` tokens leaves `1,194 MiB` free under dedicated `ai` mode, **pure-VRAM 1M requires `ai` mode**; in `gaming` mode, effective max KV capacity shrinks with remaining free VRAM and full 1M pure-VRAM will no longer fit.
3. **DDR5 / NVMe are session-level cold `park`/`thaw` with a `~50+ MB` GDN state floor (not direct SSD attention)**: Active GPU kernels always compute directly over VRAM. DDR5 and NVMe persist paused sessions (`park`) and restore them back to VRAM (`thaw`) before resuming. Because Qwen4-35B-A3B has 30 GDN linear-recurrent layers, each serialized session carries a **`~50 MB` BF16 GDN + serialization alignment floor** (measured on NVMe: **`90.5 MiB`** at `1,191` tokens, **`133.1 MiB`** at `8,352` tokens). Since cold prefill reaches **`~20.0K tok/s`** (`~102 ms` compute for `2K` tokens), **short `<2K` idle sessions are better evicted (`DELETE`) and cold-recomputed; `park`/`thaw` delivers clear net wins from `≥8K` to `100K+`**.
4. **Accelerated chaos soak ≠ 72-hour wall-clock production uptime**: `bench/soak_suite.py` proves 200 cycles of high-density state-machine and NVMe hygiene, but does not replace multi-day real-time wall-clock uptime under irregular agent workloads.
5. **WSL2 virtualization tax & host RAM sizing**: All numbers above were captured on WSL2 (WDDM adds small sync/submit overhead relative to bare-metal Linux). On 96 GB shared desktops, `--prefix-cache-host-gb` of **`8–16 GB`** keeps generous Windows host headroom.

---

## Control Plane API Overview

All `/v1/control/*` endpoints **bypass the generation admission semaphore** and can be served on a physically isolated `--control-port 5095` (`127.0.0.1:5095`, dedicated 16-thread server; main port also reserves +32 threads). When deployed behind Station, `/v1/control/*` enforces **`loopbackOnly`** (`403 Forbidden` to non-loopback LAN clients). See [docs/control-plane.md](docs/control-plane.md) for full schemas.

| Endpoint | Purpose |
|---|---|
| `GET /v1/control/telemetry` | Live physical ground truth: elastic KV total/used/free tokens, `kv_page_size` (`64`; physical `page_bytes = 399360` on main-port `GET /kv_stats`), `yarn_enabled`, `rope_scaling_factor`, `max_num_seqs_auto`, `virtual_slot_capacity`, `mapped_slot_vram_bytes`, VRAM/DDR5/NVMe bytes, active/queued counts |
| `GET /v1/control/sessions` | Inspect all sessions (`running \| retained_vram \| parked_host \| parked_disk`) with exact per-tier byte footprints |
| `POST /v1/control/sessions/{id}/park` | Explicitly migrate a session to `host` (DDR5) or `disk` (NVMe); returns `409` if running unless `"preempt": true` |
| `POST /v1/control/sessions/{id}/thaw` | Explicitly promote a parked session back to `host` or `vram` (`409` if no room — never silently evicts named peers) |
| `DELETE /v1/control/sessions/{id}` | Evict a session and reclaim VRAM, DDR5, and unshared NVMe chunks immediately |
| `POST /v1/control/prefix-cache/clear` | Explicitly release unborrowed anonymous shared-prefix pages/objects (`?tier=vram\|host\|disk\|all`) without touching named sessions |
| `GET /v1/control/requests` | List active and queued requests (`priority`, `session_id`, `generated_tokens`) |
| `POST /v1/control/requests/{id}/priority` | Mutate queued request priority live (strict `(priority DESC, arrival_seq ASC)` admission) |
| `DELETE /v1/control/requests/{id}` | Cancel queued or running request (optional `?park=host\|disk\|none`; exact `499` / `finish_reason="cancelled"`) |
| `GET/POST /v1/control/qos` | **Deterministic in-batch VIP QoS isolation** (default OFF): `vip_priority_threshold`, `isolate_vip_batch`, `background_decode_stride`, `background_prefill_chunk_cap` (`>= 64`), `defer_background_prefill` |

---

## Build, Convert & Run

### 1. Prerequisites
- **NVIDIA RTX 5090 (`sm_120a`)** + **CUDA 13.0+** driver & toolkit (Ubuntu 24.04 / WSL2)
- System packages: `build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`, Rust/Cargo (for pinned `llguidance`), Python `>= 3.11`.
- Checkpoints: [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

### 2. Build `lumenfold-engine` (`liblumenfold.so` with `$ORIGIN` RPATH)
```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# Produces build/lumenfold-engine and build/liblumenfold.so with $ORIGIN RPATH.
# Tip: SM120 CUTLASS templates use ~1.5-2 GB RAM per nvcc job; keep -j8..-j12.
```

### 3. Convert Checkpoint (`.lumenfold`, legacy `.sinfer` also supported)
```bash
pip install -r requirements-convert.txt

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.lumenfold \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 4. Launch Unified Production Server (Zero-Floor Auto Concurrency + Vision Always ON + Native 1M + Isolated Control Port)
```bash
./build/lumenfold-engine /path/to/qwen4-35b-dflash2.lumenfold \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 5094 \
  --control-port 5095 \
  --vision --offload-vision \
  --kv-cache-dtype nvfp4 \
  --kv-capacity auto \
  --elastic-kv \
  --kv-admission ondemand \
  --max-model-len auto \
  --max-num-seqs auto \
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
