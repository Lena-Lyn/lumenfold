# Lumenfold 编排控制面（Control Plane）API 参考

Lumenfold 在 `/v1/control/*`（基于 commit `f2ef0c1` 实测）提供类似操作系统原语的低层控制面接口，并在推理接口上支持由调用方控制的 `session_id` 与 `priority` 参数。

## 设计哲学：机制与策略严格分离（The Bitter Lesson）

推理引擎内部**绝不内置任何自作聪明的调度或隐式驱逐启发式规则**，仅提供确定性机制与精确物理遥测：

- **引擎职责（机制与物理事实）**：精确报告 VRAM / Paged KV（`/v1/control/telemetry` 返回 `kv_page_size = 64`，主端口 `GET /kv_stats` 返回 `page_bytes = 399360`）/ VMM 槽位映射 / RoPE-YaRN 状态 / DDR5 主机内存 / NVMe 磁盘容量与占用，按 `(priority DESC, arrival_seq ASC)` 严格排队，执行显式取消与跨层迁移（`VRAM <-> DDR5 <-> NVMe <-> 释放`），并对具名 `session_id` 会话保证**零隐式驱逐**。
- **编排器职责（策略）**：由人类或外部 SOTA 云端编排器决定优先级顺序、何时启用批内 QoS 隔离、何时将闲置会话挂起到 DDR5/NVMe、何时预热（`thaw`）回显存，以及何时直接销毁状态改用冷重算（`DELETE`）。
- **零保底弹性并发（`--max-num-seqs auto`）与零每路上限切分**：每个会话始终保有完整原生逻辑上下文上限（`1,048,576`，`YaRN=OFF`），按需从共享弹性 `PagedKvCache` 与 `floor_slots = 0` CUDA VMM 池申请物理资源（`virtual_slot_capacity = 128`）。

## 会话生命周期状态机

```mermaid
stateDiagram-v2
    [*] --> running : "提交请求 (session_id, priority)"
    running --> retained_vram : "生成完成（具名会话绝不隐式驱逐）"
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

## 鉴权、端口隔离与安全边界

- **独立控制端口物理隔离（`--control-port 5095`）**：开启后引擎在 `127.0.0.1:5095` 启动独立轻量 `httplib::Server` + 独立 16 线程池，仅挂载 `/v1/control/*` 与 `/health`。所有只读控制面（`control_telemetry()`、`control_sessions()`、`control_requests()`、`control_qos()`）仅持有轻量 `queue_mutex_` + 叶子锁 `control_snapshot_mutex_` 读取快照，彻底不阻塞于 GPU 推理锁 `execution_mutex_`；同时 `park`、`thaw`、`DELETE`、`prefix-cache/clear`、`qos` 等同步写操作在释放 `execution_mutex_` 前均通过 `refresh_control_snapshots_locked()` 同步刷新快照，保证强一致“读后写可见”并在 200 并发压满推理端口时保持 **P99 `6.6 ms`**；主推理端口也额外保留 `+32` 控制面专用线程并绕过并发准入闸门。
- **Station 侧强制 `loopbackOnly`**：经由 Station 代理暴露时，`/v1/control` 与 `/v1/control/{path...}` 严格套用 `loopbackOnly`——任何局域网非本机回环请求直接返回 **`403 Forbidden`**，绝不代注高权限 token 越权转发；YAML 配有 `control_port` 时直接转发到独立控制口。
- **API Key 与多副本参数**：启用 `--api-key` 时所有 `/v1/control/*` 接口需携带 `Authorization: Bearer <key>` 或 `x-api-key: <key>`；支持 `?model=<id>` 指定模型副本。

---

## 推理请求扩展字段

`/v1/chat/completions`、`/v1/chat/completions/tokens` 与 `/v1/completions` 支持：

- `priority`（`int32`，默认 `0`）：数值越大越早准入；等待队列严格按 `(priority DESC, arrival_seq ASC)` 排序（不暗中抢占运行中请求）。
- `session_id`（`string`，1-128 位不含 `/` 的可见 ASCII 字符）：可通过 JSON Body 或 HTTP 头 `X-Session-Id` 传入（以 Body 为准）。具名会话进入 `retained_vram` 后**绝不被内置启发式暗中驱逐**。

```bash
curl -sS http://127.0.0.1:5094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: agent-planner-42' \
  -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "session_id": "agent-planner-42",
    "priority": 10,
    "messages": [{"role": "user", "content": "请总结本次构建日志。"}],
    "max_tokens": 256
  }'
```

---

## 物理资源与会话遥测接口

### `GET /v1/control/telemetry`

返回精确的显存 KV 池、VMM 槽位物理映射、RoPE/YaRN 状态、主机 DDR5、NVMe 磁盘与执行队列实时物理事实。

```bash
curl -sS http://127.0.0.1:5095/v1/control/telemetry | jq .
```

**响应示例（`200 OK`）**：

```json
{
  "kv_capacity_tokens": 1368064,
  "kv_used_tokens": 0,
  "kv_free_tokens": 1368064,
  "kv_page_size": 64,
  "vram_free_bytes": 8892973056,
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

> **说明**：`GET /v1/control/telemetry` 返回上述 27 个字段（含 `"kv_page_size": 64`）；单页物理字节数（`"page_bytes": 399360`，即 10 层全注意力每 64-token 页 `390 KiB`）由主推理端口 `GET /kv_stats` 返回。

### `GET /v1/control/sessions`

列出当前存在于 VRAM、DDR5 或 NVMe 上的全部会话状态（`running` | `retained_vram` | `parked_host` | `parked_disk`）。

---

## 请求队列与优先级控制

- `GET /v1/control/requests`：按 `(priority DESC, request_id ASC)` 列出所有 `running` 与 `queued` 请求。
- `POST /v1/control/requests/{request_id}/priority`：在线修改 `int32` 优先级（实测 `~4.71 ms`）。
- `DELETE /v1/control/requests/{request_id}[?park=host|disk|none]`：取消排队或运行中请求并立即归还显存页；非流式客户端收到精确 `499`，流式客户端收到 `finish_reason: "cancelled"` 与 `[DONE]`。

---

## 显式会话挂起、预热、销毁与匿名共享前缀清理

- `POST /v1/control/sessions/{session_id}/park`：`{"target": "host"|"disk", "preempt": false|true}`。运行中且 `preempt=false` 严格返回 **`409 Conflict`**；`preempt=true` 在当前边界平稳停流、快照 KV 与 `~50 MB` BF16 GDN 状态并立即归还显存。
- `POST /v1/control/sessions/{session_id}/thaw`：`{"target": "host"|"vram"}`。`target="vram"` 时若显存或槽位不足直接返回 **`409 Conflict`**，绝不暗中驱逐任何具名会话。
- `DELETE /v1/control/sessions/{session_id}[?tier=vram|host|disk|all&force=false]`：立即销毁会话并归还各层占用（仅删除未共享 NVMe 块，保留他人的 1,024-token 共享前缀块）。

### `POST /v1/control/prefix-cache/clear`

显式释放**未被任何活跃请求借用的匿名共享前缀页与缓存对象**，且**绝对不会驱逐任何活跃或具名 `session_id` 会话**。支持 `?tier=vram|host|disk|all` 或 JSON Body `{"tier": "all"}`（空体默认 `"all"`）。

```bash
curl -sS -X POST http://127.0.0.1:5095/v1/control/prefix-cache/clear \
  -H 'Content-Type: application/json' \
  -d '{"tier": "all"}' | jq .
```

**响应示例（`200 OK`）**：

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

## 确定性批内 VIP QoS 隔离（`/v1/control/qos`）

默认完全关闭（`vip_priority_threshold: null`），零额外开销。开启后，只要存在处于 **decoding、prefilling、KV 等待或排队** 状态的 VIP 请求（`priority >= vip_priority_threshold`），`vip_active` 即为 `true`；多 VIP 严格按 `(priority DESC, arrival_seq ASC)` 排序调度。

### `GET /v1/control/qos`

返回当前策略及实时统计：`vip_priority_threshold`、`isolate_vip_batch`、`background_decode_stride`、`background_prefill_chunk_cap`、`defer_background_prefill`、`active_vip_lanes`、`vip_prefill_lanes`、`queued_vip_requests`、`active_background_lanes`、`vip_decode_rounds`、`vip_only_rounds`、`background_only_rounds`、`background_strided_rounds`、`background_prefill_deferred_rounds`。

### `POST /v1/control/qos`

支持增量部分更新：

```json
{
  "vip_priority_threshold": 50,
  "isolate_vip_batch": true,
  "background_decode_stride": 4,
  "background_prefill_chunk_cap": 256,
  "defer_background_prefill": true
}
```

- `vip_priority_threshold`（`int32 | null`，默认 `null`）：`priority >= threshold` 进入 VIP 车道；设为 `null` 或 `enabled: false` 关闭。
- `isolate_vip_batch`（`bool`，QoS 开启时默认 `true`）：当 VIP 与后台同时可运行时，`stride - 1` 轮运行**纯 VIP 独占 batch**（`vip_only_rounds`），第 `stride` 轮运行**纯后台 batch**（`background_only_rounds`），彻底消除后台批宽对 VIP 单步 CUDA 执行的拖慢并保证零饿死。
- `background_decode_stride`（`uint32 >= 1`，默认 `1`）：`vip_active` 为 `true` 时后台解码/混合步进周期。
- `background_prefill_chunk_cap`（`uint32 >= 64 | null`，默认 `null`）：与 64-token 页对齐（`< 64` 返回 `400 Bad Request`），限制后台单块 prefill 长度并在每块边界立即重检新到 VIP。
- `defer_background_prefill`（`bool`，默认 `false`）：`true` 时只要 `vip_active` 为 `true` 即暂停接入后台 prefill。

```bash
# 启用全生命周期 VIP 隔离并在压测后一键归零
curl -sS -X POST http://127.0.0.1:5095/v1/control/qos \
  -H 'Content-Type: application/json' \
  -d '{"vip_priority_threshold": 50, "isolate_vip_batch": true, "background_decode_stride": 4, "background_prefill_chunk_cap": 256, "defer_background_prefill": true}' | jq .

curl -sS -X POST http://127.0.0.1:5095/v1/control/qos \
  -H 'Content-Type: application/json' \
  -d '{"enabled": false, "background_decode_stride": null, "background_prefill_chunk_cap": null}' | jq .
```
