# Lumenfold Orchestration Control Plane

Lumenfold exposes an OS-style orchestration control plane over HTTP (`/v1/control/*`, verified on commit `b652922`) paired with request-level `session_id` and `priority` controls on inference endpoints.

## Design Principle: Strict Separation of Mechanisms & Policy

The serving engine provides **deterministic low-level mechanisms and exact ground-truth physical telemetry**, never hidden scheduling heuristics:

- **Engine responsibility (Mechanisms & Telemetry)**: Exact VRAM/KV/DDR5/NVMe accounting (`kv_page_size = 64` in `/v1/control/telemetry`, `page_bytes = 399360` on main-port `GET /kv_stats`, `yarn_enabled`, `mapped_slot_vram_bytes`), deterministic `(priority DESC, arrival_seq ASC)` admission, request cancellation, explicit synchronous tier migration (`VRAM <-> DDR5 <-> NVMe <-> Evicted`), and zero implicit eviction of named `session_id` states.
- **Orchestrator responsibility (Policy)**: Humans or external SOTA orchestrator agents decide which sessions run first, when QoS isolation engages, when idle/low-priority sessions should be parked to DDR5/NVMe or dropped for fast cold recompute, and when cold sessions should be pre-warmed back into RAM or VRAM.
- **Zero-floor elastic concurrency (`--max-num-seqs auto`) & no per-lane context slicing**: Every session retains the model's full native logical `max_model_len` (`1,048,576`, `YaRN=OFF`) while drawing physical 64-token KV pages and `floor_slots = 0` CUDA VMM state slots elastically from the shared pool (`virtual_slot_capacity = 128`).

## Session Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> running : "Submit request (session_id, priority)"
    running --> retained_vram : "Request finishes (never implicitly evicted if named)"
    running --> parked_host : "POST /park (target=host, preempt=true)"
    running --> parked_disk : "POST /park (target=disk, preempt=true)"
    running --> evicted : "DELETE /requests/{id} or DELETE /sessions/{id}?force=true"
    retained_vram --> running : "Next turn submitted for session_id"
    retained_vram --> parked_host : "POST /park (target=host)"
    retained_vram --> parked_disk : "POST /park (target=disk)"
    retained_vram --> evicted : "DELETE /sessions/{id}"
    parked_host --> running : "Next turn submitted for session_id"
    parked_host --> parked_disk : "POST /park (target=disk)"
    parked_host --> retained_vram : "POST /thaw (target=vram)"
    parked_host --> evicted : "DELETE /sessions/{id}"
    parked_disk --> parked_host : "POST /thaw (target=host)"
    parked_disk --> retained_vram : "POST /thaw (target=vram)"
    parked_disk --> running : "Next turn submitted for session_id"
    parked_disk --> evicted : "DELETE /sessions/{id}"
```

## Authentication, Port Isolation & Security

- **Dedicated Control Port (`--control-port 5095`)**: When configured (default `0` disabled), the engine spawns a physically isolated `httplib::Server` on `127.0.0.1:5095` with a dedicated 16-thread pool serving only `/v1/control/*` and `/health`. Read endpoints (`control_telemetry()`, `control_sessions()`, `control_requests()`, `control_qos()`) read lock-free/leaf-mutex cached snapshots (`queue_mutex_` + `control_snapshot_mutex_`) without pausing GPU execution (`execution_mutex_`), while synchronous control mutations (`park`, `thaw`, `DELETE`, `prefix-cache/clear`, `qos`) call `refresh_control_snapshots_locked()` before releasing `execution_mutex_` — ensuring strict read-after-write consistency and sub-10ms P99 latency (`P99 8.7 ms`) even under 200 concurrent saturating inference connections. The primary port also reserves `+32` dedicated threads for `/v1/control/*` and bypasses the generation admission semaphore.
- **Station `loopbackOnly` Enforcement**: When deployed behind Station, `/v1/control` and `/v1/control/{path...}` strictly enforce **`loopbackOnly`** — any non-loopback LAN request receives **`403 Forbidden`** and is never forwarded with elevated upstream tokens. When `control_port` is configured in the engine YAML, Station routes `/v1/control/*` directly to `control_port`.
- **API Key & Multi-Replica Routing**: When `--api-key` is configured, all `/v1/control/*` endpoints require `Authorization: Bearer <key>` or `x-api-key: <key>`. Multi-replica deployments accept `?model=<id>`.

---

## Inference Request Extensions

`/v1/chat/completions`, `/v1/chat/completions/tokens`, and `/v1/completions` accept:

- `priority` (`int32`, optional, default `0`): Higher values admit earlier. Queued requests admit strictly by `(priority DESC, arrival_seq ASC)` without silent preemption of active requests.
- `session_id` (`string`, optional, 1-128 visible ASCII characters excluding `/`): JSON body field or `X-Session-Id` HTTP header (`session_id` in JSON body takes precedence if both are provided). Named `session_id` sessions are **never implicitly evicted** once in `retained_vram`.

```bash
curl -sS http://127.0.0.1:5094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: agent-planner-42' \
  -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "session_id": "agent-planner-42",
    "priority": 10,
    "messages": [{"role": "user", "content": "Summarize the build log."}],
    "max_tokens": 256
  }'
```

---

## Telemetry & Inventory Endpoints

### `GET /v1/control/telemetry`

Returns exact ground-truth physical resource occupancy across GPU VRAM, KV pool, VMM slot mappings, RoPE/YaRN status, DDR5 host memory, NVMe disk store, and active/queued execution state.

```bash
curl -sS http://127.0.0.1:5095/v1/control/telemetry | jq .
```

**Response Schema (`200 OK`)**:

```json
{
  "kv_capacity_tokens": 1343488,
  "kv_used_tokens": 0,
  "kv_free_tokens": 1343488,
  "kv_page_size": 64,
  "vram_free_bytes": 8905555968,
  "vram_total_bytes": 34162343936,
  "host_enabled": true,
  "host_capacity_bytes": 17175674880,
  "host_used_bytes": 0,
  "host_entries": 0,
  "host_offloads": 0,
  "host_restores": 0,
  "disk_enabled": true,
  "disk_capacity_bytes": 17179869184,
  "disk_used_bytes": 0,
  "disk_entries": 0,
  "disk_spills": 0,
  "disk_restores": 0,
  "max_num_seqs": 128,
  "max_num_seqs_auto": true,
  "virtual_slot_capacity": 128,
  "mapped_slot_vram_bytes": 0,
  "active_lanes": 0,
  "queued_requests": 0,
  "max_model_len": 1048576,
  "yarn_enabled": false,
  "rope_scaling_factor": 1.0
}
```

> **Note:** `GET /v1/control/telemetry` returns the 27 control-plane fields shown above (including `"kv_page_size": 64`). Per-page byte size (`"page_bytes": 399360`, i.e., `390 KiB` per 64-token page across 10 full-attention layers) is exposed by `GET /kv_stats` on the main inference port.

### `GET /v1/control/sessions`

Lists tracked sessions across VRAM, host DDR5, and NVMe disk tiers.

```bash
curl -sS http://127.0.0.1:5095/v1/control/sessions | jq .
```

**Response Schema (`200 OK`)**:

```json
{
  "sessions": [
    {
      "session_id": "agent-planner-42",
      "state": "retained_vram",
      "token_count": 4096,
      "vram_bytes": 25559040,
      "host_bytes": 0,
      "disk_bytes": 0,
      "last_active_ms": 1797034120551,
      "priority": 10,
      "active_request_id": null
    }
  ]
}
```

`state` values: `running` | `retained_vram` | `parked_host` | `parked_disk`.

---

## Request Queue & Preemption Control

### `GET /v1/control/requests`

Lists all active (`running`) and waiting (`queued`) requests ordered by `(priority DESC, request_id ASC)`.

### `POST /v1/control/requests/{request_id}/priority`

Dynamically updates the `int32` priority of a queued or running request without blocking decode execution (`~2.66 ms`).

```bash
curl -sS -X POST http://127.0.0.1:5095/v1/control/requests/14/priority \
  -H 'Content-Type: application/json' \
  -d '{"priority": 100}'
```

Returns `200 OK` with updated request JSON, or `404` if not found or already completed.

### `DELETE /v1/control/requests/{request_id}[?park=host|disk|none]`

Cancels a queued or active request and immediately releases its lane and VRAM KV pages (`park`: `none` | `host` | `disk`). Non-streaming callers receive HTTP `499` (`code: "cancelled"`) and streaming callers receive a final SSE chunk with `finish_reason: "cancelled"` followed by `[DONE]`.

---

## Explicit Session Lifecycle, Tier Migration & Prefix Cache Clear

### `POST /v1/control/sessions/{session_id}/park`

Explicitly migrates a session off GPU VRAM into DDR5 (`"host"`) or NVMe (`"disk"`), immediately freeing its VRAM KV pages and VMM slots. If `session_id` is currently `running` and `preempt` is `false`, returns **`409 Conflict`**. If `preempt: true`, cleanly stops generation at the current token/round boundary, snapshots KV + ~50 MB BF16 GDN + synced draft state, and releases the lane.

### `POST /v1/control/sessions/{session_id}/thaw`

Explicitly stages a cold session upward (`target: "host"` | `"vram"`). When `target: "vram"`, **never implicitly evicts any named peer session** — returns **`409 Conflict`** if insufficient free KV pages or virtual slots exist.

### `DELETE /v1/control/sessions/{session_id}[?tier=vram|host|disk|all&force=false]`

Destroys session state immediately and reclaims VRAM, DDR5, and unshared NVMe chunks (preserving shared 1,024-token prefix chunks referenced by other live sessions). Returns `409 Conflict` if `running` and `force=false`.

### `POST /v1/control/prefix-cache/clear`

Explicitly frees **unborrowed anonymous shared-prefix pages and host/disk prefix entries** without evicting any active or named `session_id` session (`?tier=vram|host|disk|all` or JSON `{"tier": "all"}`, defaulting to `"all"`).

```bash
curl -sS -X POST http://127.0.0.1:5095/v1/control/prefix-cache/clear \
  -H 'Content-Type: application/json' \
  -d '{"tier": "all"}' | jq .
```

**Response (`200 OK`)**:

```json
{
  "ok": true,
  "tier": "all",
  "cleared_vram_pages": 64,
  "cleared_vram_tokens": 4096,
  "cleared_host_entries": 2,
  "cleared_disk_entries": 2
}
```

---

## Deterministic In-Batch VIP QoS Isolation (`/v1/control/qos`)

Default is **OFF** (`vip_priority_threshold: null`) with zero overhead. When configured, `vip_active` engages whenever **at least one VIP request (`priority >= vip_priority_threshold`) is decoding, prefilling, KV-stalled, or queued**, and multiple VIPs schedule strictly by `(priority DESC, arrival_seq ASC)`.

### `GET /v1/control/qos`

Returns active QoS configuration and live counters: `vip_priority_threshold`, `isolate_vip_batch`, `background_decode_stride`, `background_prefill_chunk_cap`, `defer_background_prefill`, `active_vip_lanes`, `vip_prefill_lanes`, `queued_vip_requests`, `active_background_lanes`, `vip_decode_rounds`, `vip_only_rounds`, `background_only_rounds`, `background_strided_rounds`, `background_prefill_deferred_rounds`.

### `POST /v1/control/qos`

Updates QoS settings atomically (supports partial updates):

```json
{
  "vip_priority_threshold": 50,
  "isolate_vip_batch": true,
  "background_decode_stride": 4,
  "background_prefill_chunk_cap": 256,
  "defer_background_prefill": true
}
```

- `vip_priority_threshold` (`int32 | null`, default `null`): requests with `priority >= vip_priority_threshold` enter the VIP tier. Setting `null` or `"enabled": false` turns QoS isolation OFF.
- `isolate_vip_batch` (`bool`, default `true` when QoS is enabled): runs pure-VIP isolated rounds on `stride - 1` ticks (`vip_only_rounds`) and pure-background rounds on every `stride`-th tick (`background_only_rounds`) so background batch width never slows VIP CUDA steps while background lanes still advance deterministically.
- `background_decode_stride` (`uint32 >= 1`, default `1`): cadence for background decode/mixed turns while `vip_active` is true.
- `background_prefill_chunk_cap` (`uint32 >= 64 | null`, default `null`): aligned to 64-token pages (`< 64` returns `400 Bad Request`). Caps non-VIP prefill chunks while `vip_active` is true and re-checks VIP arrivals at every chunk boundary.
- `defer_background_prefill` (`bool`, default `false`): when `true`, defers non-VIP prefills whenever `vip_active` is true.

```bash
# Enable full-lifecycle VIP isolation + reset cleanly back to default OFF
curl -sS -X POST http://127.0.0.1:5095/v1/control/qos \
  -H 'Content-Type: application/json' \
  -d '{"vip_priority_threshold": 50, "isolate_vip_batch": true, "background_decode_stride": 4, "background_prefill_chunk_cap": 256, "defer_background_prefill": true}' | jq .

curl -sS -X POST http://127.0.0.1:5095/v1/control/qos \
  -H 'Content-Type: application/json' \
  -d '{"enabled": false, "background_decode_stride": null, "background_prefill_chunk_cap": null}' | jq .
```
