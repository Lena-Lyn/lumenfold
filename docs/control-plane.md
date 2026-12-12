# Lumenfold Orchestration Control Plane

Lumenfold exposes an OS-style orchestration control plane over HTTP (`/v1/control/*`) paired with request-level `session_id` and `priority` controls on inference endpoints.

## Design Principle: Strict Separation of Mechanisms & Policy

The serving engine provides **deterministic low-level mechanisms and exact ground-truth physical telemetry**, never hidden scheduling heuristics:

- **Engine responsibility (Mechanisms & Telemetry)**: Exact VRAM/KV/DDR5/NVMe accounting, deterministic `(priority DESC, arrival_seq ASC)` admission, request cancellation, and explicit synchronous tier migration (`VRAM <-> DDR5 <-> NVMe <-> Evicted`).
- **Orchestrator responsibility (Policy)**: Humans or external SOTA orchestrator agents decide which sessions run first, when idle/low-priority sessions should be parked to DDR5/NVMe or dropped for fast cold recompute, and when cold sessions should be pre-warmed back into RAM or VRAM.
- **No static per-lane context slicing**: Every session retains the model's full logical `max_model_len` ceiling (e.g., `1,048,576` tokens) while drawing physical KV pages elastically from the shared `PagedKvCache` pool.

## Session Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> running : "Submit request (session_id, priority)"
    running --> retained_vram : "Request finishes (idle in VRAM)"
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

## Authentication & Concurrency Notes

- When `--api-key` is configured, all `/v1/control/*` endpoints require `Authorization: Bearer <key>` or `x-api-key: <key>`.
- Control `POST` endpoints (`/v1/control/*`) bypass HTTP inference concurrency admission (`admission_`) so orchestrators can reprioritize, park, or cancel requests even when inference capacity is fully saturated.
- Multi-replica / multi-model deployments accept `?model=<id>` on telemetry, session, and request control endpoints.

---

## Inference Request Extensions

`/v1/chat/completions`, `/v1/chat/completions/tokens`, and `/v1/completions` accept:

- `priority` (`int32`, optional, default `0`): Higher values admit earlier. Queued requests admit strictly by `(priority DESC, arrival_seq ASC)` without silent preemption of active requests.
- `session_id` (`string`, optional, 1-128 visible ASCII characters excluding `/`): JSON body field or `X-Session-Id` HTTP header (`session_id` in JSON body takes precedence if both are provided).

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: agent-planner-42' \
  -d '{
    "model": "qwen4",
    "session_id": "agent-planner-42",
    "priority": 10,
    "messages": [{"role": "user", "content": "Summarize the build log."}],
    "max_tokens": 256
  }'
```

---

## Telemetry & Inventory Endpoints

### `GET /v1/control/telemetry`

Returns exact ground-truth physical resource occupancy across GPU VRAM, KV pool, DDR5 host memory, NVMe disk store, and active/queued execution state.

```bash
curl -sS http://127.0.0.1:8000/v1/control/telemetry | jq .
```

**Response Schema (`200 OK`)**:

```json
{
  "kv_capacity_tokens": 262144,
  "kv_used_tokens": 32768,
  "kv_free_tokens": 229376,
  "kv_page_size": 64,
  "vram_free_bytes": 18432000000,
  "vram_total_bytes": 34190000000,
  "host_enabled": true,
  "host_capacity_bytes": 34359738368,
  "host_used_bytes": 4294967296,
  "host_entries": 4,
  "host_offloads": 12,
  "host_restores": 7,
  "disk_enabled": true,
  "disk_capacity_bytes": 274877906944,
  "disk_used_bytes": 8589934592,
  "disk_entries": 10,
  "disk_spills": 5,
  "disk_restores": 2,
  "max_num_seqs": 8,
  "active_lanes": 2,
  "queued_requests": 1,
  "max_model_len": 1048576
}
```

### `GET /v1/control/sessions`

Lists tracked sessions across VRAM, host DDR5, and NVMe disk tiers.

```bash
curl -sS http://127.0.0.1:8000/v1/control/sessions | jq .
```

**Response Schema (`200 OK`)**:

```json
{
  "sessions": [
    {
      "session_id": "agent-planner-42",
      "state": "retained_vram",
      "token_count": 4096,
      "vram_bytes": 268435456,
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

```bash
curl -sS http://127.0.0.1:8000/v1/control/requests | jq .
```

**Response (`200 OK`)**:

```json
{
  "requests": [
    {
      "request_id": 14,
      "session_id": "agent-planner-42",
      "priority": 25,
      "state": "queued",
      "prompt_tokens": 1024,
      "generated_tokens": 0
    },
    {
      "request_id": 12,
      "session_id": "batch-worker-3",
      "priority": 0,
      "state": "running",
      "prompt_tokens": 2048,
      "generated_tokens": 412
    }
  ]
}
```

### `POST /v1/control/requests/{request_id}/priority`

Dynamically updates the `int32` priority of a queued or running request without blocking decode execution.

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/control/requests/14/priority \
  -H 'Content-Type: application/json' \
  -d '{"priority": 100}'
```

Returns `200 OK` with updated request JSON, or `404` if not found or already completed.

### `DELETE /v1/control/requests/{request_id}[?park=host|disk|none]`

Cancels a queued or active request and immediately releases its lane and VRAM KV pages.

- `park` (query param, default `none`):
  - `none`: Abort and discard active execution immediately.
  - `host`: Snapshot computed prefix KV + recurrent state synchronously to DDR5 before releasing the lane.
  - `disk`: Spill computed prefix state synchronously to NVMe (dropping DDR5 copy) before releasing the lane.

When an HTTP client is awaiting the request, non-streaming callers receive HTTP `499` (`code: "cancelled"`) and streaming callers receive a final SSE chunk with `finish_reason: "cancelled"` followed by `[DONE]`.

```bash
curl -sS -X DELETE "http://127.0.0.1:8000/v1/control/requests/12?park=host" | jq .
```

---

## Explicit Session Lifecycle & Tier Migration

### `POST /v1/control/sessions/{session_id}/park`

Explicitly migrates a session off GPU VRAM into DDR5 host RAM or NVMe disk, immediately freeing its VRAM KV pages.

**Body**:

```json
{
  "target": "host",
  "preempt": false
}
```

- `target`: `"host"` (DDR5, skips disk spill) or `"disk"` (writes to NVMe `FileKvStore` and drops DDR5 RAM entry).
- `preempt` (`bool`, default `false`):
  - If `session_id` is currently `running` and `preempt` is `false`, returns **`409 Conflict`** with `{"state": "running", "active_request_id": ...}`.
  - If `preempt` is `true`, cleanly stops generation at the current token/round boundary, snapshots KV + linear/GDN state + synced speculative state, and frees the lane immediately.
- If the session is already `parked_host` and `target` is `"disk"`, writes to NVMe and drops the DDR5 entry so `host_bytes` becomes `0`.

```bash
# Park idle VRAM session to DDR5
curl -sS -X POST http://127.0.0.1:8000/v1/control/sessions/agent-planner-42/park \
  -H 'Content-Type: application/json' \
  -d '{"target": "host"}'

# Preempt active session and spill to NVMe
curl -sS -X POST http://127.0.0.1:8000/v1/control/sessions/batch-worker-3/park \
  -H 'Content-Type: application/json' \
  -d '{"target": "disk", "preempt": true}'
```

### `POST /v1/control/sessions/{session_id}/thaw`

Explicitly stages a cold session upward before submitting its next turn, eliminating cold-restore stalls on the critical path:

- `target: "host"`: Loads a `parked_disk` session from NVMe into DDR5 (`HostKvPool`).
- `target: "vram"`: Stages a `parked_host` or `parked_disk` session onto a free idle VRAM lane in `retained_vram` state. Never evicts another active or retained session automatically — returns **`409 Conflict`** if no free lane or sufficient KV pages exist.

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/control/sessions/agent-planner-42/thaw \
  -H 'Content-Type: application/json' \
  -d '{"target": "vram"}'
```

### `DELETE /v1/control/sessions/{session_id}[?tier=vram|host|disk|all&force=false]`

Destroys session state immediately and reclaims physical capacity:

- `tier` (default `all`): `vram`, `host`, `disk`, or `all`.
- `force` (`bool`, default `false`): If `false` and the session is `running`, returns `409 Conflict`. If `true`, cancels active generation and reclaims VRAM/tier state.
- **Shared-prefix safety**: Removing `disk` objects only deletes unshared boundary/chunk objects; shared 1,024-token prefix chunks referenced by other live sessions are preserved.

```bash
curl -sS -X DELETE "http://127.0.0.1:8000/v1/control/sessions/agent-planner-42?tier=all" | jq .
```

---

## Deterministic In-Batch VIP QoS Isolation (`/v1/control/qos`)

Default is **OFF** (`vip_priority_threshold: null`) with zero overhead and unchanged batch behavior. When configured by an external orchestrator, deterministic in-batch isolation protects high-priority streams (`priority >= vip_priority_threshold`) from batch-width decode slowdown and heavy background prefill bubbles without starvation or silent heuristics.

### `GET /v1/control/qos`

Returns active QoS configuration and live counters (`active_vip_lanes`, `active_background_lanes`, `vip_decode_rounds`, `background_strided_rounds`, `background_prefill_deferred_rounds`).

### `POST /v1/control/qos`

Updates QoS settings atomically (supports partial updates):

```json
{
  "vip_priority_threshold": 50,
  "background_decode_stride": 4,
  "background_prefill_chunk_cap": 512,
  "defer_background_prefill": false
}
```

- `vip_priority_threshold` (`int32 | null`, default `null`): requests with `priority >= vip_priority_threshold` run in the VIP tier. Setting `null` or `"enabled": false` turns QoS isolation OFF.
- `background_decode_stride` (`uint32 >= 1`, default `1`): while >=1 VIP lane is actively decoding, lower-priority decode lanes step once every `N` decode/mixed rounds (`N - 1` VIP-only isolated fast rounds, then 1 shared round so background lanes make guaranteed progress with zero starvation).
- `background_prefill_chunk_cap` (`uint32 >= 1 | null`, default `null`): while >=1 VIP lane is actively decoding, caps non-VIP prefill chunks to at most this many tokens. Ignored for VIP prompts.
- `defer_background_prefill` (`bool`, default `false`): when `true`, defers non-VIP prefills whenever at least one VIP lane is actively decoding.

```bash
# Enable VIP isolation + reset cleanly back to default OFF
curl -sS -X POST http://127.0.0.1:8000/v1/control/qos \
  -H 'Content-Type: application/json' \
  -d '{"vip_priority_threshold": 50, "background_decode_stride": 4, "background_prefill_chunk_cap": 512, "defer_background_prefill": false}' | jq .

curl -sS -X POST http://127.0.0.1:8000/v1/control/qos \
  -H 'Content-Type: application/json' \
  -d '{"enabled": false, "background_decode_stride": null, "background_prefill_chunk_cap": null}' | jq .
```
