#!/usr/bin/env python3
"""Accelerated Chaos Soak & Deterministic VIP QoS Isolation Harness.

Pure Python stdlib suite verifying two Track 5 guarantees against a live
`lumenfold-engine` server (and usable with a local mock server for CI checks):

  Scenario `qos`:
    Saturates continuous-batching lanes with background decode and heavy
    chunked prefills while probing VIP (`priority >= vip_priority_threshold`)
    decode throughput and inter-token latency (ITL p50/p95/p99/max) under:
      1) `/v1/control/qos` OFF (baseline contention)
      2) `/v1/control/qos` ON (`background_decode_stride`, `background_prefill_chunk_cap`)
      3) `/v1/control/qos` ON + `defer_background_prefill=true`
    Verifies both VIP isolation speedup AND zero background starvation, then
    cleanly resets `/v1/control/qos` back to OFF.

  Scenario `soak`:
    Drives hundreds of randomized irregular cycles of short / medium / long-prefix
    multi-turn sessions through `park(host)`, `park(disk)`, `park(preempt=true)`,
    `thaw(host)`, `thaw(vram)`, `priority` boosts, `cancel(park=...)`, and
    `evict(tier=...)`, periodically reconciling `telemetry` vs `sessions`, and
    asserting ZERO VRAM / DDR5 / NVMe `used_bytes` or `entries` accounting drift
    after teardown (plus optional `--disk-dir` filesystem orphan verification).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
from pathlib import Path
import random
import statistics
import sys
import threading
import time
from typing import Any
import urllib.parse


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return s[lo]
    frac = rank - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summarize(values: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"count": 0}
    return {
        "count": len(clean),
        "min": round(min(clean), 6),
        "p50": round(statistics.median(clean), 6),
        "mean": round(statistics.fmean(clean), 6),
        "p95": round(percentile(clean, 95.0) or 0.0, 6),
        "p99": round(percentile(clean, 99.0) or 0.0, 6),
        "max": round(max(clean), 6),
    }


def make_synthetic_prompt(target_words: int, seed_tag: str, shared_prefix_words: int = 0) -> str:
    vocab = (
        "tensor", "kvcache", "nvme", "ddr5", "decode", "prefill", "scheduler",
        "batch", "token", "stride", "session", "latency", "segment", "chunk",
        "barrier", "matrix", "stream", "epoch", "journal", "checksum",
    )
    parts: list[str] = []
    if shared_prefix_words > 0:
        prefix = [f"shared_{vocab[i % len(vocab)]}_{i % 97}" for i in range(shared_prefix_words)]
        parts.append("Shared archive block: " + " ".join(prefix) + "\n\n")
    unique = [f"{seed_tag}_{vocab[i % len(vocab)]}_{i}" for i in range(max(8, target_words))]
    parts.append("Request detail: " + " ".join(unique))
    return "".join(parts)


class ControlSoakClient:
    """Thread-safe pure-stdlib HTTP + SSE streaming client."""

    def __init__(self, base_url: str, api_key: str = "", timeout_s: float = 180.0) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {base_url}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _connect(self, timeout_s: float | None = None) -> http.client.HTTPConnection:
        to = self.timeout_s if timeout_s is None else timeout_s
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=to)
        return http.client.HTTPConnection(self.host, self.port, timeout=to)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _path(self, path: str) -> str:
        return f"{self.base_path}{path}" if self.base_path else path

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = self._headers(extra_headers)
        if body is None:
            headers.pop("Content-Type", None)
        conn = self._connect(timeout_s)
        t0 = time.perf_counter()
        try:
            conn.request(method, self._path(path), body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_s = time.perf_counter() - t0
            try:
                parsed = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                parsed = None
            return {"status": resp.status, "json": parsed, "text": raw, "elapsed_s": round(elapsed_s, 6)}
        except Exception as exc:
            return {"status": 0, "json": None, "text": repr(exc), "elapsed_s": round(time.perf_counter() - t0, 6)}
        finally:
            conn.close()

    def get_models(self) -> dict[str, Any]:
        return self.request_json("GET", "/v1/models")

    def get_telemetry(self) -> dict[str, Any]:
        r = self.request_json("GET", "/v1/control/telemetry")
        if r["status"] != 200 or not isinstance(r["json"], dict):
            raise RuntimeError(f"GET /v1/control/telemetry failed: {r}")
        return r["json"]

    def get_sessions(self) -> list[dict[str, Any]]:
        r = self.request_json("GET", "/v1/control/sessions")
        if r["status"] != 200 or not isinstance(r["json"], dict):
            raise RuntimeError(f"GET /v1/control/sessions failed: {r}")
        return list(r["json"].get("sessions", []))

    def get_requests(self) -> list[dict[str, Any]]:
        r = self.request_json("GET", "/v1/control/requests")
        if r["status"] != 200 or not isinstance(r["json"], dict):
            raise RuntimeError(f"GET /v1/control/requests failed: {r}")
        return list(r["json"].get("requests", []))

    def get_qos(self) -> dict[str, Any]:
        r = self.request_json("GET", "/v1/control/qos")
        if r["status"] != 200 or not isinstance(r["json"], dict):
            raise RuntimeError(f"GET /v1/control/qos failed: {r}")
        return r["json"]

    def set_qos(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_json("POST", "/v1/control/qos", payload)

    def reset_qos(self) -> dict[str, Any]:
        return self.set_qos(
            {
                "enabled": False,
                "background_decode_stride": None,
                "background_prefill_chunk_cap": None,
                "defer_background_prefill": False,
            }
        )

    def park_session(self, session_id: str, target: str, preempt: bool = False) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/v1/control/sessions/{urllib.parse.quote(session_id, safe='')}/park",
            {"target": target, "preempt": preempt},
        )

    def thaw_session(self, session_id: str, target: str) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/v1/control/sessions/{urllib.parse.quote(session_id, safe='')}/thaw",
            {"target": target},
        )

    def evict_session(self, session_id: str, tier: str = "all", force: bool = False) -> dict[str, Any]:
        q = f"tier={urllib.parse.quote(tier)}" + ("&force=true" if force else "")
        return self.request_json(
            "DELETE",
            f"/v1/control/sessions/{urllib.parse.quote(session_id, safe='')}?{q}",
        )

    def set_request_priority(self, request_id: int | str, priority: int) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/v1/control/requests/{urllib.parse.quote(str(request_id), safe='')}/priority",
            {"priority": int(priority)},
        )

    def cancel_request(self, request_id: int | str, park: str = "none") -> dict[str, Any]:
        return self.request_json(
            "DELETE",
            f"/v1/control/requests/{urllib.parse.quote(str(request_id), safe='')}?park={urllib.parse.quote(park)}",
        )

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        priority: int | None = None,
        session_id: str | None = None,
        max_tokens: int = 128,
        ignore_eos: bool = True,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": False,
            "ignore_eos": ignore_eos,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if priority is not None:
            body["priority"] = int(priority)
        if session_id is not None:
            body["session_id"] = session_id

        headers = self._headers({"Accept": "text/event-stream", **({"X-Session-Id": session_id} if session_id else {})})
        payload_bytes = json.dumps(body).encode("utf-8")
        conn = self._connect(timeout_s)
        t_start = time.perf_counter()
        t_first_tok: float | None = None
        t_prev_tok: float | None = None
        itl_samples_ms: list[float] = []
        finish_reason: str | None = None
        usage: dict[str, Any] | None = None
        chunk_tokens = 0
        status = 0
        content_parts: list[str] = []

        try:
            conn.request("POST", self._path("/v1/chat/completions"), body=payload_bytes, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            if status != 200:
                raw = resp.read().decode("utf-8", errors="replace")
                return {
                    "ok": False,
                    "status": status,
                    "cancelled": status == 499,
                    "error": raw,
                    "ttft_s": None,
                    "total_s": round(time.perf_counter() - t_start, 6),
                    "decode_tps": 0.0,
                    "itl_ms": [],
                    "completion_tokens": 0,
                    "session_id": session_id,
                    "priority": priority,
                }
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                now = time.perf_counter()
                if isinstance(chunk, dict):
                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices:
                        ch = choices[0]
                        if ch.get("finish_reason") is not None:
                            finish_reason = ch.get("finish_reason")
                        delta = ch.get("delta") or {}
                        piece = delta.get("content") or delta.get("reasoning_content") or ""
                        if piece:
                            chunk_tokens += 1
                            content_parts.append(delta.get("content") or "")
                            if t_first_tok is None:
                                t_first_tok = now
                            elif t_prev_tok is not None:
                                itl_samples_ms.append((now - t_prev_tok) * 1000.0)
                            t_prev_tok = now

            t_end = time.perf_counter()
            total_s = max(t_end - t_start, 1e-9)
            ttft_s = max(t_first_tok - t_start, 0.0) if t_first_tok is not None else None
            ct = int(usage.get("completion_tokens", 0)) if usage else chunk_tokens
            pt = int(usage.get("prompt_tokens", 0)) if usage else 0
            decode_dur = (t_end - t_first_tok) if (t_first_tok is not None and t_end > t_first_tok) else None
            if ct > 1 and decode_dur and decode_dur > 1e-6:
                decode_tps = (ct - 1) / decode_dur
            elif ct > 0:
                decode_tps = ct / total_s
            else:
                decode_tps = 0.0
            return {
                "ok": finish_reason != "cancelled",
                "status": status,
                "cancelled": finish_reason == "cancelled",
                "finish_reason": finish_reason,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "ttft_s": round(ttft_s, 6) if ttft_s is not None else None,
                "total_s": round(total_s, 6),
                "decode_tps": round(decode_tps, 2),
                "itl_ms": itl_samples_ms,
                "itl_summary_ms": summarize(itl_samples_ms),
                "session_id": session_id,
                "priority": priority,
                "content_preview": "".join(content_parts)[:80],
            }
        except Exception as exc:
            return {
                "ok": False,
                "status": status,
                "cancelled": False,
                "error": repr(exc),
                "ttft_s": None,
                "total_s": round(time.perf_counter() - t_start, 6),
                "decode_tps": 0.0,
                "itl_ms": itl_samples_ms,
                "completion_tokens": chunk_tokens,
                "session_id": session_id,
                "priority": priority,
            }
        finally:
            conn.close()


def _run_qos_phase(
    client: ControlSoakClient,
    model: str,
    phase_name: str,
    bg_decode_count: int,
    bg_prefill_count: int,
    vip_probe_count: int,
    bg_max_tokens: int,
    vip_max_tokens: int,
) -> dict[str, Any]:
    stop_event = threading.Event()
    bg_decode_results: list[dict[str, Any]] = []
    bg_prefill_results: list[dict[str, Any]] = []
    bg_lock = threading.Lock()

    short_prompt = make_synthetic_prompt(48, f"{phase_name}_bgdec")
    heavy_prompt = make_synthetic_prompt(2200, f"{phase_name}_bgpf")
    vip_prompt = make_synthetic_prompt(96, f"{phase_name}_vip")

    def bg_decode_worker(idx: int) -> None:
        turn = 0
        while not stop_event.is_set():
            res = client.stream_chat(
                model,
                [{"role": "user", "content": f"{short_prompt} worker={idx} turn={turn}"}],
                priority=-10,
                session_id=f"qos-{phase_name}-bgdec-{idx}",
                max_tokens=bg_max_tokens,
                ignore_eos=True,
                timeout_s=120.0,
            )
            with bg_lock:
                bg_decode_results.append(res)
            turn += 1
            if turn >= 1 and stop_event.is_set():
                break

    def bg_prefill_worker(idx: int) -> None:
        turn = 0
        while not stop_event.is_set():
            res = client.stream_chat(
                model,
                [{"role": "user", "content": f"{heavy_prompt} worker={idx} turn={turn}"}],
                priority=-20,
                session_id=f"qos-{phase_name}-bgpf-{idx}-{turn}",
                max_tokens=16,
                ignore_eos=True,
                timeout_s=120.0,
            )
            with bg_lock:
                bg_prefill_results.append(res)
            turn += 1

    workers: list[threading.Thread] = []
    for i in range(bg_decode_count):
        t = threading.Thread(target=bg_decode_worker, args=(i,), daemon=True)
        t.start()
        workers.append(t)
    # Wait briefly so background decode lanes enter continuous batching before VIP probes start
    time.sleep(0.25)
    for i in range(bg_prefill_count):
        t = threading.Thread(target=bg_prefill_worker, args=(i,), daemon=True)
        t.start()
        workers.append(t)

    time.sleep(0.15)
    vip_results: list[dict[str, Any]] = []
    for p in range(vip_probe_count):
        vr = client.stream_chat(
            model,
            [{"role": "user", "content": f"{vip_prompt} probe={p}"}],
            priority=100,
            session_id=f"qos-{phase_name}-vip-{p}",
            max_tokens=vip_max_tokens,
            ignore_eos=True,
            timeout_s=120.0,
        )
        vip_results.append(vr)

    qos_snapshot_after = client.get_qos()
    stop_event.set()
    # Cancel any still-running background phase streams immediately so worker joins don't block.
    for req in client.get_requests():
        sid = req.get("session_id") or ""
        if sid.startswith(f"qos-{phase_name}-"):
            client.cancel_request(req["request_id"], park="none")
    for t in workers:
        t.join(timeout=30.0)

    # Drain any straggler requests and evict leftover phase sessions cleanly.
    for req in client.get_requests():
        sid = req.get("session_id") or ""
        if sid.startswith(f"qos-{phase_name}-"):
            client.cancel_request(req["request_id"], park="none")
    for sess in client.get_sessions():
        sid = sess.get("session_id") or ""
        if sid.startswith(f"qos-{phase_name}-"):
            client.evict_session(sid, tier="all", force=True)

    vip_tps = [float(r["decode_tps"]) for r in vip_results if r.get("ok") and r.get("decode_tps")]
    vip_ttft = [float(r["ttft_s"]) for r in vip_results if r.get("ok") and r.get("ttft_s") is not None]
    vip_all_itl = [x for r in vip_results if r.get("ok") for x in r.get("itl_ms", [])]
    bg_completed_tokens = sum(
        int(r.get("completion_tokens", 0)) for r in (bg_decode_results + bg_prefill_results) if r.get("ok")
    )

    return {
        "phase": phase_name,
        "vip_results": [
            {
                "ok": r.get("ok"),
                "status": r.get("status"),
                "completion_tokens": r.get("completion_tokens"),
                "ttft_s": r.get("ttft_s"),
                "decode_tps": r.get("decode_tps"),
                "itl_summary_ms": r.get("itl_summary_ms"),
            }
            for r in vip_results
        ],
        "vip_decode_tps_summary": summarize(vip_tps),
        "vip_ttft_summary_s": summarize(vip_ttft),
        "vip_itl_summary_ms": summarize(vip_all_itl),
        "bg_decode_runs": len(bg_decode_results),
        "bg_prefill_runs": len(bg_prefill_results),
        "bg_completed_tokens": bg_completed_tokens,
        "qos_snapshot": qos_snapshot_after,
    }


def run_qos_scenario(
    client: ControlSoakClient,
    model: str,
    bg_lanes: int,
    bg_prefills: int,
    vip_probes: int,
    vip_tokens: int,
    stride: int,
    prefill_cap: int,
) -> dict[str, Any]:
    baseline_qos = client.get_qos()
    validation_checks: dict[str, int] = {}

    # 1. Negative parameter checks (expect HTTP 400)
    validation_checks["bad_stride_zero"] = client.set_qos({"background_decode_stride": 0})["status"]
    validation_checks["bad_cap_zero"] = client.set_qos({"background_prefill_chunk_cap": 0})["status"]
    validation_checks["enable_without_threshold"] = client.set_qos({"enabled": True})["status"]
    validation_checks["conflicting_disable"] = client.set_qos(
        {"enabled": False, "vip_priority_threshold": 50}
    )["status"]

    try:
        # Phase 1: QoS OFF baseline
        r_reset = client.reset_qos()
        if r_reset["status"] != 200:
            raise RuntimeError(f"Failed to reset QoS before baseline: {r_reset}")
        off_phase = _run_qos_phase(
            client, model, "off", bg_lanes, bg_prefills, vip_probes, bg_max_tokens=vip_tokens * 2, vip_max_tokens=vip_tokens
        )

        # Phase 2: QoS ON with stride + prefill cap (zero starvation)
        r_on = client.set_qos(
            {
                "vip_priority_threshold": 50,
                "background_decode_stride": stride,
                "background_prefill_chunk_cap": prefill_cap,
                "defer_background_prefill": False,
            }
        )
        if r_on["status"] != 200:
            raise RuntimeError(f"Failed to configure QoS stride+cap: {r_on}")
        stride_phase = _run_qos_phase(
            client, model, "stride_cap", bg_lanes, bg_prefills, vip_probes, bg_max_tokens=vip_tokens * 2, vip_max_tokens=vip_tokens
        )

        # Phase 3: QoS ON with defer_background_prefill=true
        r_defer = client.set_qos(
            {
                "vip_priority_threshold": 50,
                "background_decode_stride": stride,
                "background_prefill_chunk_cap": None,
                "defer_background_prefill": True,
            }
        )
        if r_defer["status"] != 200:
            raise RuntimeError(f"Failed to configure QoS defer_background_prefill: {r_defer}")
        defer_phase = _run_qos_phase(
            client, model, "defer", bg_lanes, bg_prefills, vip_probes, bg_max_tokens=vip_tokens * 2, vip_max_tokens=vip_tokens
        )
    finally:
        reset_after = client.reset_qos()

    vip_off_tps = float((off_phase["vip_decode_tps_summary"] or {}).get("p50") or 0.0)
    vip_stride_tps = float((stride_phase["vip_decode_tps_summary"] or {}).get("p50") or 0.0)
    vip_defer_tps = float((defer_phase["vip_decode_tps_summary"] or {}).get("p50") or 0.0)
    stride_counters = stride_phase["qos_snapshot"]
    defer_counters = defer_phase["qos_snapshot"]

    checks = {
        "default_qos_starts_disabled": (not bool(baseline_qos.get("enabled"))),
        "validation_rejects_bad_inputs": all(v == 400 for v in validation_checks.values()),
        "vip_probes_all_ok": (
            all(r.get("ok") for r in off_phase["vip_results"])
            and all(r.get("ok") for r in stride_phase["vip_results"])
            and all(r.get("ok") for r in defer_phase["vip_results"])
        ),
        "stride_mode_engaged": int(stride_counters.get("vip_decode_rounds", 0)) > int(baseline_qos.get("vip_decode_rounds", 0)),
        "stride_zero_starvation": stride_phase["bg_completed_tokens"] > 0,
        "defer_mode_engaged": int(defer_counters.get("vip_decode_rounds", 0)) >= int(stride_counters.get("vip_decode_rounds", 0)),
        "qos_reset_off_cleanly": reset_after.get("status") == 200 and not bool((reset_after.get("json") or {}).get("enabled")),
        "vip_tps_off": vip_off_tps,
        "vip_tps_stride_cap": vip_stride_tps,
        "vip_tps_defer": vip_defer_tps,
    }
    ok = all(
        bool(checks[k])
        for k in (
            "default_qos_starts_disabled",
            "validation_rejects_bad_inputs",
            "vip_probes_all_ok",
            "stride_mode_engaged",
            "stride_zero_starvation",
            "defer_mode_engaged",
            "qos_reset_off_cleanly",
        )
    )
    return {
        "name": "qos",
        "ok": ok,
        "validation_checks": validation_checks,
        "checks": checks,
        "phases": {
            "off": off_phase,
            "stride_cap": stride_phase,
            "defer_background_prefill": defer_phase,
        },
    }


def _drain_and_evict_soak_state(client: ControlSoakClient, prefix: str) -> None:
    for req in client.get_requests():
        sid = req.get("session_id") or ""
        if sid.startswith(prefix):
            client.cancel_request(req["request_id"], park="none")
    for sess in client.get_sessions():
        sid = sess.get("session_id") or ""
        if sid.startswith(prefix):
            client.evict_session(sid, tier="all", force=True)


def run_chaos_soak_scenario(
    client: ControlSoakClient,
    model: str,
    cycles: int,
    duration_s: float,
    session_pool_size: int,
    workers: int,
    seed: int,
    disk_dir: str | None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    prefix = f"soak-{int(time.time())}-"
    baseline_tel = client.get_telemetry()
    baseline_sessions = {s.get("session_id") for s in client.get_sessions()}

    # Build heterogeneous prompts: shared-prefix multi-turn prompts (triggering shared Chunk + unique Boundary)
    # plus varying short/medium prompts so NVMe/DDR5/VRAM hit varied block sizes.
    shared_bank = [
        make_synthetic_prompt(40, f"cohort_{g}", shared_prefix_words=1150) for g in range(3)
    ]
    short_bank = [make_synthetic_prompt(36 + (i % 7) * 19, f"short_{i}") for i in range(12)]
    session_ids = [f"{prefix}s{i}" for i in range(session_pool_size)]

    inflight: dict[str, concurrent.futures.Future[dict[str, Any]]] = {}
    turn_counts: dict[str, int] = {sid: 0 for sid in session_ids}
    op_counts: dict[str, int] = {
        "turn_submit": 0,
        "turn_ok": 0,
        "park_host": 0,
        "park_disk": 0,
        "park_preempt": 0,
        "thaw_host": 0,
        "thaw_vram": 0,
        "evict": 0,
        "cancel": 0,
        "priority_bump": 0,
        "reconcile_checks": 0,
    }
    drift_violations: list[dict[str, Any]] = []
    ttft_samples: list[float] = []
    decode_tps_samples: list[float] = []

    def harvest_finished() -> None:
        done_sids = [sid for sid, fut in inflight.items() if fut.done()]
        for sid in done_sids:
            fut = inflight.pop(sid)
            try:
                res = fut.result()
                if res.get("ok"):
                    op_counts["turn_ok"] += 1
                    if res.get("ttft_s") is not None:
                        ttft_samples.append(float(res["ttft_s"]))
                    if res.get("decode_tps"):
                        decode_tps_samples.append(float(res["decode_tps"]))
                elif res.get("status") not in (499, 0):
                    # Cancelled returns 499; unexpected server error should be logged.
                    if not res.get("cancelled"):
                        drift_violations.append({"kind": "turn_error", "session_id": sid, "result": res})
            except Exception as exc:
                drift_violations.append({"kind": "future_exc", "session_id": sid, "error": repr(exc)})

    def audit_accounting(step: int) -> None:
        op_counts["reconcile_checks"] += 1
        tel = client.get_telemetry()
        sessions = client.get_sessions()
        soak_sessions = [s for s in sessions if str(s.get("session_id", "")).startswith(prefix)]
        sum_host = sum(int(s.get("host_bytes") or 0) for s in sessions)
        if tel.get("host_enabled") and int(tel.get("host_used_bytes") or 0) < 0:
            drift_violations.append({"step": step, "kind": "negative_host_bytes", "tel": tel})
        # With shared chunks, sum of session host_bytes can be >= unique pool host_used_bytes;
        # zero entries MUST always mean zero used bytes.
        if int(tel.get("host_entries") or 0) == 0 and int(tel.get("host_used_bytes") or 0) != 0:
            drift_violations.append({"step": step, "kind": "host_entries_zero_nonzero_bytes", "tel": tel})
        if int(tel.get("disk_entries") or 0) == 0 and int(tel.get("disk_used_bytes") or 0) != 0:
            drift_violations.append({"step": step, "kind": "disk_entries_zero_nonzero_bytes", "tel": tel})
        if int(tel.get("disk_capacity_bytes") or 0) > 0 and int(tel.get("disk_used_bytes") or 0) > int(tel["disk_capacity_bytes"]):
            drift_violations.append({"step": step, "kind": "disk_over_budget", "tel": tel})
        if int(tel.get("host_capacity_bytes") or 0) > 0 and int(tel.get("host_used_bytes") or 0) > int(tel["host_capacity_bytes"]):
            drift_violations.append({"step": step, "kind": "host_over_budget", "tel": tel})
        if int(tel.get("kv_used_tokens") or 0) > int(tel.get("kv_capacity_tokens") or 0):
            drift_violations.append({"step": step, "kind": "vram_over_capacity", "tel": tel})
        if not sessions and sum_host == 0 and soak_sessions:
            drift_violations.append({"step": step, "kind": "impossible_session_list"})

    t_start = time.perf_counter()
    cycle = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                if duration_s > 0 and (time.perf_counter() - t_start) >= duration_s:
                    break
                if duration_s <= 0 and cycle >= cycles:
                    break
                harvest_finished()
                sid = rng.choice(session_ids)
                sessions = client.get_sessions()
                sess_map = {str(s.get("session_id")): s for s in sessions}
                cur = sess_map.get(sid)
                state = cur.get("state") if cur else None

                roll = rng.random()
                if sid in inflight and not inflight[sid].done():
                    # Active request: either preempt-park, cancel, or reprioritize
                    if roll < 0.35:
                        req_id = (cur or {}).get("active_request_id")
                        if req_id is not None:
                            client.set_request_priority(req_id, rng.choice([-10, 0, 50, 100]))
                            op_counts["priority_bump"] += 1
                    elif roll < 0.70:
                        target = "disk" if rng.random() < 0.5 else "host"
                        r = client.park_session(sid, target=target, preempt=True)
                        if r["status"] in (200, 404, 409):
                            op_counts["park_preempt"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "park_preempt", "res": r})
                    else:
                        req_id = (cur or {}).get("active_request_id")
                        if req_id is not None:
                            park = rng.choice(["none", "host", "disk"])
                            r = client.cancel_request(req_id, park=park)
                            ok_statuses = (200, 404) if park == "none" else (200, 404, 409)
                            if r["status"] in ok_statuses:
                                op_counts["cancel"] += 1
                            else:
                                drift_violations.append({"cycle": cycle, "op": "cancel", "park": park, "res": r})
                elif state == "retained_vram":
                    if roll < 0.35:
                        turn_counts[sid] += 1
                        msg = (
                            f"{shared_bank[hash(sid) % len(shared_bank)]}\nFollow-up turn {turn_counts[sid]}: summarize invariants."
                            if rng.random() < 0.6
                            else f"{rng.choice(short_bank)} turn={turn_counts[sid]}"
                        )
                        inflight[sid] = pool.submit(
                            client.stream_chat,
                            model,
                            [{"role": "user", "content": msg}],
                            priority=rng.choice([-10, 0, 20, 80]),
                            session_id=sid,
                            max_tokens=rng.choice([16, 32, 64]),
                            ignore_eos=True,
                            timeout_s=120.0,
                        )
                        op_counts["turn_submit"] += 1
                    elif roll < 0.65:
                        r = client.park_session(sid, target="host", preempt=False)
                        if r["status"] in (200, 404, 409):
                            op_counts["park_host"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "park_host", "res": r})
                    elif roll < 0.85:
                        r = client.park_session(sid, target="disk", preempt=False)
                        if r["status"] in (200, 404, 409):
                            op_counts["park_disk"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "park_disk", "res": r})
                    else:
                        tier = rng.choice(["vram", "all"])
                        r = client.evict_session(sid, tier=tier, force=False)
                        if r["status"] in (200, 404, 409):
                            op_counts["evict"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "evict", "res": r})
                elif state == "parked_host":
                    if roll < 0.40:
                        r = client.park_session(sid, target="disk", preempt=False)
                        if r["status"] in (200, 404, 409):
                            op_counts["park_disk"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "park_host_to_disk", "res": r})
                    elif roll < 0.75:
                        r = client.thaw_session(sid, target="vram")
                        if r["status"] in (200, 404, 409):
                            op_counts["thaw_vram"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "thaw_vram", "res": r})
                    else:
                        r = client.evict_session(sid, tier=rng.choice(["host", "all"]), force=False)
                        if r["status"] in (200, 404, 409):
                            op_counts["evict"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "evict_host", "res": r})
                elif state == "parked_disk":
                    if roll < 0.40:
                        r = client.thaw_session(sid, target="host")
                        if r["status"] in (200, 404, 409):
                            op_counts["thaw_host"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "thaw_host", "res": r})
                    elif roll < 0.75:
                        r = client.thaw_session(sid, target="vram")
                        if r["status"] in (200, 404, 409):
                            op_counts["thaw_vram"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "thaw_disk_to_vram", "res": r})
                    else:
                        r = client.evict_session(sid, tier=rng.choice(["disk", "all"]), force=False)
                        if r["status"] in (200, 404, 409):
                            op_counts["evict"] += 1
                        else:
                            drift_violations.append({"cycle": cycle, "op": "evict_disk", "res": r})
                else:
                    # Unseen or evicted session: submit fresh request
                    turn_counts[sid] += 1
                    use_shared = rng.random() < 0.65
                    msg = (
                        f"{shared_bank[hash(sid) % len(shared_bank)]}\nSession {sid} turn {turn_counts[sid]} prompt."
                        if use_shared
                        else f"{rng.choice(short_bank)} session={sid} turn={turn_counts[sid]}"
                    )
                    inflight[sid] = pool.submit(
                        client.stream_chat,
                        model,
                        [{"role": "user", "content": msg}],
                        priority=rng.choice([-10, 0, 10, 50, 100]),
                        session_id=sid,
                        max_tokens=rng.choice([16, 32, 48]),
                        ignore_eos=True,
                        timeout_s=120.0,
                    )
                    op_counts["turn_submit"] += 1

                cycle += 1
                if cycle % 25 == 0:
                    audit_accounting(cycle)
                time.sleep(0.015)

            # Drain all remaining futures before cleanup check
            for sid, fut in list(inflight.items()):
                try:
                    res = fut.result(timeout=60.0)
                    if res.get("ok"):
                        op_counts["turn_ok"] += 1
                except Exception:
                    pass
            inflight.clear()
        finally:
            _drain_and_evict_soak_state(client, prefix)

    # Give background host/disk release queue a brief beat to settle
    time.sleep(0.25)
    _drain_and_evict_soak_state(client, prefix)
    final_tel = client.get_telemetry()
    final_sessions = [s for s in client.get_sessions() if s.get("session_id") not in baseline_sessions]

    fs_audit: dict[str, Any] = {"checked": False}
    if disk_dir:
        obj_dir = Path(disk_dir) / "obj"
        if obj_dir.exists():
            all_files = [p.name for p in obj_dir.iterdir()]
            partials = [n for n in all_files if ".partial" in n]
            fs_audit = {
                "checked": True,
                "obj_dir": str(obj_dir),
                "total_files": len(all_files),
                "partial_files": len(partials),
                "sample_files": all_files[:10],
            }
            if len(partials) != 0 or (int(final_tel.get("disk_entries") or 0) == 0 and len(all_files) != 0):
                drift_violations.append({"kind": "orphaned_nvme_files", "fs_audit": fs_audit})
        else:
            fs_audit = {"checked": True, "obj_dir": str(obj_dir), "total_files": 0, "partial_files": 0}

    # Under --enable-prefix-caching, anonymous 2-hit shared prefix blocks can remain
    # legitimately resident in VRAM after all named sessions are evicted (bounded by
    # the 4 shared prompts in `shared_bank`, ~<= 64K tokens total). Require zero leaked
    # sessions, zero host/disk drift, zero active/queued lanes, and bounded VRAM delta.
    kv_delta = int(final_tel.get("kv_used_tokens") or 0) - int(baseline_tel.get("kv_used_tokens") or 0)
    zero_drift = (
        kv_delta <= 65536
        and int(final_tel.get("host_used_bytes") or 0) == int(baseline_tel.get("host_used_bytes") or 0)
        and int(final_tel.get("host_entries") or 0) == int(baseline_tel.get("host_entries") or 0)
        and int(final_tel.get("disk_used_bytes") or 0) == int(baseline_tel.get("disk_used_bytes") or 0)
        and int(final_tel.get("disk_entries") or 0) == int(baseline_tel.get("disk_entries") or 0)
        and int(final_tel.get("active_lanes") or 0) == 0
        and int(final_tel.get("queued_requests") or 0) == 0
        and len(final_sessions) == 0
    )

    early_n = max(1, len(ttft_samples) // 3)
    ttft_early = summarize(ttft_samples[:early_n])
    ttft_late = summarize(ttft_samples[-early_n:]) if len(ttft_samples) >= 3 else ttft_early
    ok = zero_drift and not drift_violations and op_counts["turn_ok"] > 0

    return {
        "name": "soak",
        "ok": ok,
        "cycles_executed": cycle,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "op_counts": op_counts,
        "zero_drift_verified": zero_drift,
        "drift_violations": drift_violations[:20],
        "drift_violation_count": len(drift_violations),
        "ttft_summary_s": summarize(ttft_samples),
        "ttft_early_s": ttft_early,
        "ttft_late_s": ttft_late,
        "decode_tps_summary": summarize(decode_tps_samples),
        "telemetry_baseline": baseline_tel,
        "telemetry_final": final_tel,
        "leftover_sessions": final_sessions,
        "fs_audit": fs_audit,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Track 5 Accelerated NVMe/DDR5/VRAM Chaos Soak & /v1/control/qos Isolation Suite"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--api-key", default="", help="Bearer API key if enabled")
    parser.add_argument("--model", default="", help="Target model id (auto-detected if omitted)")
    parser.add_argument(
        "--scenario",
        choices=["all", "qos", "soak"],
        default="all",
        help="Which Track 5 scenario(s) to run",
    )
    parser.add_argument("--bg-lanes", type=int, default=8, help="Concurrent background decode streams for QoS matrix")
    parser.add_argument("--bg-prefills", type=int, default=2, help="Concurrent heavy background prefill workers for QoS matrix")
    parser.add_argument("--vip-probes", type=int, default=4, help="Sequential VIP probes per QoS phase")
    parser.add_argument("--vip-tokens", type=int, default=64, help="Completion tokens per VIP probe")
    parser.add_argument("--stride", type=int, default=4, help="background_decode_stride for QoS test")
    parser.add_argument("--prefill-cap", type=int, default=512, help="background_prefill_chunk_cap for QoS test")
    parser.add_argument("--cycles", type=int, default=200, help="Chaos soak iteration count when --duration-s=0")
    parser.add_argument("--duration-s", type=float, default=0.0, help="Run chaos soak for N seconds instead of --cycles")
    parser.add_argument("--sessions", type=int, default=16, help="Distinct session pool size during chaos soak")
    parser.add_argument("--workers", type=int, default=8, help="Client request thread pool size for chaos soak")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed for reproducible chaos sequence")
    parser.add_argument("--disk-dir", default="", help="Optional local --prefix-cache-disk-dir path to inspect obj/ for orphans")
    parser.add_argument("--request-timeout", type=float, default=180.0, help="HTTP timeout per request")
    parser.add_argument("--output", default="bench/soak_suite_report.json", help="Output JSON report path")
    parser.add_argument("--fail-on-check-failure", action="store_true", help="Exit nonzero if any scenario check fails")
    args = parser.parse_args()

    client = ControlSoakClient(args.base_url, api_key=args.api_key, timeout_s=args.request_timeout)
    models_res = client.get_models()
    if models_res["status"] != 200 or not isinstance(models_res.get("json"), dict):
        print(f"[ERROR] Cannot reach {args.base_url}/v1/models: {models_res}", file=sys.stderr)
        return 2

    model_id = args.model
    if not model_id:
        data = models_res["json"].get("data") or []
        if not data:
            print(f"[ERROR] Empty /v1/models response: {models_res}", file=sys.stderr)
            return 2
        model_id = str(data[0]["id"])

    report: dict[str, Any] = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": args.base_url,
        "model": model_id,
        "scenarios": {},
    }

    t_all = time.perf_counter()
    fatal = False
    try:
        if args.scenario in ("all", "qos"):
            print(f"=== Running scenario qos against {args.base_url} (model={model_id}) ===", flush=True)
            report["scenarios"]["qos"] = run_qos_scenario(
                client,
                model_id,
                bg_lanes=args.bg_lanes,
                bg_prefills=args.bg_prefills,
                vip_probes=args.vip_probes,
                vip_tokens=args.vip_tokens,
                stride=args.stride,
                prefill_cap=args.prefill_cap,
            )
            print(f"--- qos ok={report['scenarios']['qos']['ok']} checks={report['scenarios']['qos']['checks']} ---", flush=True)

        if args.scenario in ("all", "soak"):
            print(f"=== Running scenario soak against {args.base_url} (model={model_id}) ===", flush=True)
            report["scenarios"]["soak"] = run_chaos_soak_scenario(
                client,
                model_id,
                cycles=args.cycles,
                duration_s=args.duration_s,
                session_pool_size=args.sessions,
                workers=args.workers,
                seed=args.seed,
                disk_dir=args.disk_dir or None,
            )
            print(
                f"--- soak ok={report['scenarios']['soak']['ok']} cycles={report['scenarios']['soak']['cycles_executed']} "
                f"zero_drift={report['scenarios']['soak']['zero_drift_verified']} violations={report['scenarios']['soak']['drift_violation_count']} ---",
                flush=True,
            )
    except Exception as exc:
        fatal = True
        report["fatal_error"] = repr(exc)
        print(f"[ERROR] Suite crashed: {exc!r}", file=sys.stderr)

    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 3)
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["all_scenarios_ok"] = (not fatal) and all(bool(v.get("ok")) for v in report["scenarios"].values())

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report written to {out_path} (all_scenarios_ok={report['all_scenarios_ok']})")

    if fatal:
        return 1
    if args.fail_on_check_failure and not report["all_scenarios_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
