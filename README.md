# Lumenfold

*An elastic CUDA inference engine for NVIDIA RTX 5090 (`sm_120a`), built to serve Qwen4 (`qwen4exp`) NVFP4 checkpoints with always-on Vision, native `1M` pure-VRAM context (`YaRN=OFF`), zero-floor elastic concurrency (`--max-num-seqs auto`), lossless DFlash2 speculative decoding, and an isolated HTTP control plane.*

English | [简体中文](README.zh-CN.md)

---

## Design Principles

1. **Native Blackwell Kernels & Reasoning-First Fidelity**: Built specifically for `sm_120a` (CUDA 13.0+) with native `NVFP4` weights, `NVFP4` KV cache using online FWHT-256 outlier spreading, and FP8 QSA sparse indexing. Preserves Thinking ON and standard default sampling without quality-degrading sampler shortcuts, and supports `reasoning_effort` (including `xhigh`) across OpenAI, Anthropic, and Responses schemas alongside lossless DFlash2 speculative verification.
2. **One Unified Zero-Floor Elastic Pool**: Replaces static per-lane VRAM slicing and dual "long-context vs. high-concurrency" server restarts with demand-allocated CUDA VMM (`--elastic-kv --max-num-seqs auto`). A single process keeps Vision active (`--vision --offload-vision`) and native `1,048,576` (`1M`) pure-VRAM capacity while scaling dynamically from single-stream reasoning to `32+` concurrent requests.
3. **Mechanisms Inside, Policy Outside**: Never silently evicts named sessions in VRAM, enforces deterministic `(priority DESC, arrival_seq ASC)` admission, and exposes physical telemetry, `VRAM <-> DDR5 <-> NVMe` session `park`/`thaw`/`DELETE`, and in-batch VIP QoS isolation on a dedicated control port (`--control-port 5095`) so humans or external orchestrators retain full scheduling control.

![Lumenfold Architecture](docs/assets/distributed-worker-pool.svg)

- **Deep Dives:** [Architecture Overview (EN)](docs/architecture.md) · [架构与设计哲学（中文）](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册（中文）](docs/control-plane.zh-CN.md)

---

## Performance Overview (Single RTX 5090, Unified Process)

Measured on a single **NVIDIA GeForce RTX 5090** (`sm_120a`, WSL2 Ubuntu 24.04, CUDA 13.0+) with `--vision --offload-vision --max-num-seqs auto --max-model-len auto --kv-cache-dtype nvfp4 --spec dflash --draft-tokens 7 --spec-adaptive` running `Qwen4-35B-A3B-UNCENSORED-NVFP4` + `DFlash2`.

### 1. Single-Stream Decode (Thinking ON + Standard Default Sampling vs. Non-Thinking Ref)

| Workload | Policy | TTFT (ms) | Decode TG (tok/s) |
|---|---|---:|---:|
| Chinese dialogue (`top_k=20`) | Thinking ON + default sampling | 25.5 | **341.6** |
| Chinese dialogue (`top_k=0` OpenAI default) | Thinking ON + default sampling | 30.4 | **336.0** |
| English dialogue (default) | Thinking ON + default sampling | 27.1 | **383.4** |
| Complex Py/C++ coding (default) | Thinking ON + default sampling | 35.4 | **413.2** |
| Dialogue reference (`--also-readme-ref`) | Thinking OFF (`T=0.6`) | 26.6 | **415.7** |
| Structured JSON/code reference (`--also-readme-ref`) | Thinking OFF (`T=0.0`) | 28.6 | **1,047.9** |

### 2. Native Pure-VRAM Long Context (`cached_tokens = 0`, `YaRN=OFF`, Warmed VMM)

| Context Depth | Cold Prefill (tok/s) | Deep-Context Decode (tok/s) |
|---|---:|---:|
| `16K` | **23.7K–24.5K** | **385–568** |
| `64K` | **23.9K** | **418–555** |
| `131K` | **23.4K** | **464–534** |
| `500K` | **18.8K–19.0K** | **363–389** |

> **VMM Note:** Immediately after booting with `--elastic-kv`, the very first cold prefill faults unmapped CUDA VMM pages once before reaching warmed-VMM throughput on subsequent requests.

### 3. Elastic Concurrency & In-Batch VIP QoS (Thinking ON + Standard Sampling)

| Scenario | Throughput / Speedup | Notes |
|---|---|---|
| `C = 1` | **346.1** E2E / **352.5** Steady tok/s | Single-stream interactive lane |
| `C = 8` | **982.2** E2E / **1,166.6** Steady tok/s | Concurrent coding/dialogue batching |
| `C = 32` | **2,311.2** E2E / **3,147.8** Steady tok/s | `32/32` lanes active on `auto` process |
| VIP QoS (`/v1/control/qos`) | **3.1×** VIP decode (`63.5 → 197.1 tok/s`) | **2.48×** TTFT speedup (`138.8 → 56.0 ms`), zero starvation |

Reproduce all suites (KLD parity, Thinking-ON speed, optional `--also-readme-ref`, and IQ/reasoning checks):

```bash
python3 bench/qa_full_matrix.py --mode all --also-readme-ref
```

---

## Control Plane API

Control endpoints bypass generation queues on isolated `--control-port 5095` (restricted to loopback when proxied). See [docs/control-plane.md](docs/control-plane.md) for request/response schemas.

| Endpoint | Purpose |
|---|---|
| `GET /v1/control/telemetry` | Live KV token pool capacity/usage, `max_num_seqs_auto`, mapped VMM bytes, DDR5/NVMe footprints, active/queued counts |
| `GET /v1/control/sessions` | Inspect sessions across `running`, `retained_vram`, `parked_host`, and `parked_disk` tiers |
| `POST /v1/control/sessions/{id}/park` | Move a session to DDR5 (`host`) or NVMe (`disk`); returns `409` if running without `"preempt": true` |
| `POST /v1/control/sessions/{id}/thaw` | Restore a parked session back to `host` or `vram` (`409` if capacity is unavailable) |
| `DELETE /v1/control/sessions/{id}` | Destroy a session and reclaim VRAM, DDR5, and unshared NVMe pages immediately |
| `POST /v1/control/prefix-cache/clear` | Release unreferenced anonymous shared-prefix cache (`tier`: `vram`, `host`, `disk`, `all`) |
| `GET /v1/control/requests` | Inspect live and queued requests (`priority`, `session_id`, generated tokens) |
| `POST /v1/control/requests/{id}/priority` | Update queued request priority dynamically (`priority DESC, arrival_seq ASC`) |
| `DELETE /v1/control/requests/{id}` | Cancel an active or queued request cleanly (`499` / `finish_reason="cancelled"`) |
| `GET/POST /v1/control/qos` | Configure in-batch VIP isolation (`vip_priority_threshold`, `isolate_vip_batch`, `background_decode_stride`, `background_prefill_chunk_cap`, `defer_background_prefill`) |

---

## Quick Start

### 1. Prerequisites & Build
- **GPU & OS**: NVIDIA RTX 5090 (`sm_120a`), CUDA `13.0+` driver & toolkit, Ubuntu 24.04 / WSL2.
- **Packages**: `build-essential cmake ninja-build git pkg-config libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`, Rust/Cargo, Python `>= 3.11`.

```bash
cmake -S csrc -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLUMENFOLD_CUDA_ARCHS=120a

cmake --build build --target sinfer-serve sinfer_shared -j8
# Produces build/lumenfold-engine and build/liblumenfold.so ($ORIGIN RPATH).
```

### 2. Checkpoint Conversion
Supports `RadixArk/Qwen4-35B-A3B-NVFP4` and uncensored NVFP4 checkpoints (such as `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`) paired with `RadixArk/Qwen4-35B-A3B-Dflash2`:

```bash
pip install -r requirements-convert.txt

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-UNCENSORED-NVFP4 \
  --out /path/to/qwen4-35b-dflash2.lumenfold \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2
```

### 3. Launch Unified Production Server & Verify `xhigh`

```bash
LUMENFOLD_QWEN4_DFLASH_TAP=next LUMENFOLD_DFLASH_SAMPLED_DRAFTS=1 \
./build/lumenfold-engine /path/to/qwen4-35b-dflash2.lumenfold \
  --served-model-name Qwen4-35B-A3B-UNCENSORED-NVFP4 \
  --host 127.0.0.1 --port 5094 --control-port 5095 \
  --vision --offload-vision \
  --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv --kv-admission ondemand \
  --max-model-len auto --max-num-seqs auto \
  --spec dflash --draft-tokens 7 --spec-adaptive \
  --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /tmp/lumenfold_kv_disk \
  --max-pending-requests 128 --enable-auto-tool-choice --thinking-retention all
```

```bash
curl -sS http://127.0.0.1:5094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-UNCENSORED-NVFP4",
    "reasoning_effort": "xhigh",
    "max_tokens": 4096,
    "messages": [{"role": "user", "content": "Derive the scheduling tradeoffs assuming 350+ tok/s decode and 1M context."}]
  }'
```

---

## Scope & Tradeoffs

- **Hardware & OS Scope**: Targets RTX 5090 (`sm_120a`) + CUDA 13.0+ + Linux/WSL2 only. Pre-Blackwell GPUs (`sm_80`/`sm_89`), CUDA 12.x, and native Windows builds are unsupported.
- **Desktop VRAM Headroom (`1M` Pure VRAM)**: Full native `1,048,576`-token residency requires dedicated compute/AI VRAM headroom; shared desktop GUI compositors (such as Windows `gaming` mode) claim 1–2+ GiB and reduce maximum resident KV capacity proportionally.
- **Cold Tiering vs. Recompute**: DDR5 and NVMe are session-level `park`/`thaw` tiers rather than direct SSD attention. Because Qwen4-35B-A3B carries 30 GDN recurrent layers with a `~50 MB+` serialized state floor per session, short `<2K`-token sessions are cheaper to `DELETE` and recompute cold, whereas `park`/`thaw` pays off cleanly at `8K–100K+` contexts.
- **NVFP4 1M + Vision vs. FP8 Offload**: Lumenfold trades peak raw FP8 prefill FLOPS for pure-VRAM native `1M` NVFP4 residency with Vision kept live and full multi-lane elasticity on a single 32 GB GPU.

---

## License & Upstream Attribution

Lumenfold is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)). It is an independent community derivative of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, originally derived from [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), incorporating adapted MIT-licensed kernels and utilities from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis), and Apache-2.0 prefix-cache logic from SGLang. Lumenfold is not affiliated with or endorsed by any upstream organization; see [`NOTICE`](NOTICE) for complete file-level provenance and license texts.
