# Lumenfold 编排控制面（Control Plane）API 参考

Lumenfold 在 `/v1/control/*` 提供类似操作系统原语的低层控制面接口，并在推理接口上支持由调用方控制的 `session_id` 与 `priority` 参数。

## 设计哲学：机制与策略严格分离（The Bitter Lesson）

推理引擎内部**绝不内置任何自作聪明的调度或驱逐启发式规则**，仅提供确定性机制与精确物理遥测：

- **引擎职责（机制与物理事实）**：精确报告 VRAM / Paged KV / DDR5 主机内存 / NVMe 磁盘容量与占用，按 `(priority DESC, arrival_seq ASC)` 严格排队，执行显式取消与跨层迁移（`VRAM <-> DDR5 <-> NVMe <-> 释放`）。
- **编排器职责（策略）**：由人类或外部 SOTA 云端编排器决定优先级顺序、何时将闲置会话挂起到 DDR5/NVMe、何时预热（`thaw`）回显存，以及何时直接销毁状态改用冷重算（`DELETE`）。
- **禁止静态切分每路上下文上限**：每个会话始终保有完整逻辑上下文上限（如 `max_model_len = 1,048,576`），按需从共享弹性 `PagedKvCache` 页池动态申请物理页面。

## 会话生命周期状态机

```mermaid
stateDiagram-v2
    [*] --> running : "提交请求 (session_id, priority)"
    running --> retained_vram : "生成完成（驻留 VRAM）"
    running --> parked_host : "POST /park (target=host, preempt=true)"
    running --> parked_disk : "POST /park (target=disk, preempt=true)"
    running --> evicted : "DELETE /requests/{id} 或 DELETE /sessions/{id}?force=true"
    retained_vram --> running : "同 session_id 提交下一轮对话"
    retained_vram --> parked_host : "POST /park (target=host)"
    retained_vram --> parked_disk : "POST /park (target=disk)"
    retained_vram --> evicted : "DELETE /sessions/{id}"
    parked_host --> running : "同 session_id 提交下一轮对话"
    parked_host --> parked_disk : "POST /park (target=disk)"
    parked_host --> retained_vram : "POST /thaw (target=vram)"
    parked_host --> evicted : "DELETE /sessions/{id}"
    parked_disk --> parked_host : "POST /thaw (target=host)"
    parked_disk --> retained_vram : "POST /thaw (target=vram)"
    parked_disk --> running : "同 session_id 提交下一轮对话"
    parked_disk --> evicted : "DELETE /sessions/{id}"
```

## 鉴权与过载控制说明

- 若服务端启用 `--api-key`，所有 `/v1/control/*` 接口均需携带 `Authorization: Bearer <key>` 或 `x-api-key: <key>`。
- 所有控制面 `POST /v1/control/*` 请求均绕过推理并发入口闸门（`admission_`），确保即使推理队列完全饱和时仍可执行调优、挂起与取消操作。
- 支持通过 `?model=<id>` 查询参数指定具体副本或加载的模型。

---

## 推理请求扩展字段

`/v1/chat/completions`、`/v1/chat/completions/tokens` 与 `/v1/completions` 支持以下可选字段：

- `priority`（`int32`，默认 `0`）：数值越大越早准入；等待队列严格按 `(priority DESC, arrival_seq ASC)` 排序（不会暗中抢占正在运行的请求）。
- `session_id`（`string`，1-128 位不含 `/` 的可见 ASCII 字符）：可通过 JSON Body 字段传入，或通过 HTTP 请求头 `X-Session-Id` 传入（同时提供时以 Body 为准）。

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: agent-planner-42' \
  -d '{
    "model": "qwen4",
    "session_id": "agent-planner-42",
    "priority": 10,
    "messages": [{"role": "user", "content": "请总结本次构建日志。"}],
    "max_tokens": 256
  }'
```

---

## 物理资源与会话遥测接口

### `GET /v1/control/telemetry`

返回精确的显存 KV 池、主机 DDR5、NVMe 磁盘与执行队列实时物理状态（无隐藏阈值或估计值）。

```bash
curl -sS http://127.0.0.1:8000/v1/control/telemetry | jq .
```

**响应示例（`200 OK`）**：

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

列出当前存在于 VRAM、DDR5 主机内存或 NVMe 磁盘上的所有会话清单。

```bash
curl -sS http://127.0.0.1:8000/v1/control/sessions | jq .
```

`state` 可能取值为：`running` | `retained_vram` | `parked_host` | `parked_disk`。

---

## 请求队列与优先级控制

### `GET /v1/control/requests`

按 `(priority DESC, request_id ASC)` 列出当前正在运行（`running`）与排队等待（`queued`）的请求。

```bash
curl -sS http://127.0.0.1:8000/v1/control/requests | jq .
```

### `POST /v1/control/requests/{request_id}/priority`

动态调整排队中或运行中请求的 `int32` 优先级。

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/control/requests/14/priority \
  -H 'Content-Type: application/json' \
  -d '{"priority": 100}'
```

### `DELETE /v1/control/requests/{request_id}[?park=host|disk|none]`

取消排队中或正在生成的请求，立即归还其 Lane 与显存 KV 页：

- `park=none`（默认）：直接中止并释放资源。
- `park=host`：将已完成前缀同步快照至 DDR5 后再释放显存。
- `park=disk`：将已完成前缀同步落盘至 NVMe 并清理 DDR5 副本后再释放显存。

等待中的 HTTP 客户端将优雅收到 HTTP `499`（流式 SSE 收到 `finish_reason: "cancelled"` 与 `[DONE]`）。

```bash
curl -sS -X DELETE "http://127.0.0.1:8000/v1/control/requests/12?park=host" | jq .
```

---

## 显式会话挂起、预热与销毁原语

### `POST /v1/control/sessions/{session_id}/park`

显式将会话 KV 与线性/GDN 状态迁出显存并**立即归还 VRAM KV 页**：

- `target`: `"host"`（仅停留在 DDR5，不触发落盘）或 `"disk"`（写入 NVMe 并移除 DDR5 副本以释放内存）。
- `preempt`（默认 `false`）：
  - 会话正在运行且 `preempt=false` 时返回 **`409 Conflict`**（含 `active_request_id`）。
  - `preempt=true` 时在当前 token/round 边界平稳中止生成、同步状态快照并立即归还显存。

```bash
# 挂起闲置显存会话到 DDR5
curl -sS -X POST http://127.0.0.1:8000/v1/control/sessions/agent-planner-42/park \
  -H 'Content-Type: application/json' \
  -d '{"target": "host"}'

# 抢占运行中会话并落盘到 NVMe
curl -sS -X POST http://127.0.0.1:8000/v1/control/sessions/batch-worker-3/park \
  -H 'Content-Type: application/json' \
  -d '{"target": "disk", "preempt": true}'
```

### `POST /v1/control/sessions/{session_id}/thaw`

在下一轮请求到达前，主动将冷会话预热回更热的存储层：

- `target: "host"`：将 `parked_disk` 会话从 NVMe 预加载回 DDR5。
- `target: "vram"`：将 `parked_host` 或 `parked_disk` 会话装载到空闲 VRAM Lane（`retained_vram`）。若无空闲 Lane 或空闲 KV 页不足，直接返回 **`409 Conflict`**，绝不擅自驱逐其他会话。

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/control/sessions/agent-planner-42/thaw \
  -H 'Content-Type: application/json' \
  -d '{"target": "vram"}'
```

### `DELETE /v1/control/sessions/{session_id}[?tier=vram|host|disk|all&force=false]`

立即释放会话在指定层级占用的全部资源（默认 `tier=all`）。删除磁盘对象时仅擦除未被其他会话共享的独占 chunk 与边界文件。

```bash
curl -sS -X DELETE "http://127.0.0.1:8000/v1/control/sessions/agent-planner-42?tier=all" | jq .
```

---

## 确定性批内 VIP QoS 隔离（`/v1/control/qos`）

默认完全关闭（`vip_priority_threshold: null`），对未配置 QoS 的推理流 **零额外开销**。开启后，按调度器显式下发的阈值将高优先级请求（`priority >= vip_priority_threshold`）与普通后台请求在连续批内隔离，避免被满载大 batch 或后台长 Prefill 拖慢，同时保证低优先级永不饿死：

### `GET /v1/control/qos`

查询当前 QoS 策略及实时统计（`active_vip_lanes`、`active_background_lanes`、`vip_decode_rounds`、`background_strided_rounds`、`background_prefill_deferred_rounds`）。

### `POST /v1/control/qos`

支持增量部分更新或全量下发：

```json
{
  "vip_priority_threshold": 50,
  "background_decode_stride": 4,
  "background_prefill_chunk_cap": 512,
  "defer_background_prefill": false
}
```

- `vip_priority_threshold`（`int32 | null`，默认 `null`）：`priority >= threshold` 进入 VIP 快车道；设为 `null` 或 `enabled: false` 关闭隔离。
- `background_decode_stride`（`uint32 >= 1`，默认 `1`）：当存在活跃 decode 的 VIP Lane 时，后台低优 Lane 每 `N` 轮 decode/mixed 步进 1 次（前 `N - 1` 轮为 VIP 独占小 batch 极速 decode，第 `N` 轮合批推进，零饿死）。
- `background_prefill_chunk_cap`（`uint32 >= 1 | null`，默认 `null`）：存在活跃 decode 的 VIP Lane 时，限制后台低优请求的 prefill chunk 上限，避免长 Prefill 插入毛刺；VIP 请求自身不受此上限限制。
- `defer_background_prefill`（`bool`，默认 `false`）：为 `true` 且存在活跃 decode 的 VIP Lane 时，暂停后台低优请求的 prefill 接入与步进。

```bash
# 启用 VIP 隔离并验证后一键恢复默认关闭
curl -sS -X POST http://127.0.0.1:8000/v1/control/qos \
  -H 'Content-Type: application/json' \
  -d '{"vip_priority_threshold": 50, "background_decode_stride": 4, "background_prefill_chunk_cap": 512}' | jq .

curl -sS -X POST http://127.0.0.1:8000/v1/control/qos \
  -H 'Content-Type: application/json' \
  -d '{"enabled": false, "background_decode_stride": null, "background_prefill_chunk_cap": null}' | jq .
```
