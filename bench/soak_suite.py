#!/usr/bin/env python3
"""Strict Accelerated Chaos Soak, VIP QoS Isolation & Zero-Implicit-Eviction Suite.

Pure Python stdlib suite verifying end-to-end Lumenfold control-plane & tier guarantees:

  Scenario `qos`:
    1) Negative/boundary validation on `/v1/control/qos` (stride=0, cap=0, cap<64 -> 400).
    2) VIP decode throughput & ITL under:
         - `off`
         - `stride_cap` (`isolate_vip_batch=false`)
         - `isolated` (`isolate_vip_batch=true`) -> asserts `vip_tps_isolated > vip_tps_off`
         - `defer` (`defer_background_prefill=true`) -> asserts `vip_tps_defer > vip_tps_off`
       and `zero_starvation` in every throttled mode.
    3) VIP Prefill Protection under heavy background long-prefill flood:
       asserts VIP TTFT is strictly protected vs `off` (no runnable_vip_decode_lanes==0 blind spot).
    4) Control-Plane Thread/Port Isolation (`--control-base-url` vs saturated `--base-url`):
       saturates inference port with concurrent connections and asserts control-plane
       P99 latency < 20 ms with 100% HTTP 200 OK.

  Scenario `soak`:
    Drives randomized multi-turn sessions through park(host/disk/preempt), thaw(host/vram),
    priority boosts, cancel(park=...), and evict(tier=...). Calls
    `POST /v1/control/prefix-cache/clear` before baseline and after cleanup, and strictly
    asserts `kv_delta == 0`, `final_tel["kv_used_tokens"] == 0` (when baseline empty),
    zero host/disk accounting drift, zero leftover sessions, and unconditional exact
    `obj_dir` filesystem consistency vs `final_tel["disk_entries"]` (zero `.partial`/`.tmp`
    or orphan files).

  Scenario `no_evict`:
    Pins named `session_id` sessions occupying ~72% of VRAM KV pool, then applies high VRAM
    pressure (`thaw` -> 409 Conflict, oversized queued request, and concurrent anonymous
    burst). Asserts pinned named sessions are NEVER implicitly evicted until explicit `park`
    or `DELETE`, and verifies retained KV hit on Turn 2.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import random
import re
import statistics
import sys
import threading
import time
from typing import Any

from _qa_common import (
    QaHttpClient,
    collect_provenance,
    make_python_codebase,
    make_synthetic_prompt,
    summarize,
)


HEX_KEY_RE = re.compile(r"^[0-9a-f]{32}$")


def _cleanup_prefix(client: QaHttpClient, prefix: str) -> None:
    for req in client.get_requests():
        sid = req.get("session_id") or ""
        if sid.startswith(prefix):
            client.cancel_request(req["request_id"], park="none")
    for sess in client.get_sessions():
        sid = sess.get("session_id") or ""
        if sid.startswith(prefix):
            client.evict_session(sid, tier="all", force=True)


def _run_qos_phase(
    client: QaHttpClient,
    model: str,
    phase_name: str,
    bg_decode_count: int,
    bg_prefill_count: int,
    vip_probe_count: int,
    bg_max_tokens: int,
    vip_max_tokens: int,
    *,
    bg_prefill_words: int = 2200,
    vip_prompt_words: int = 96,
    probe_gap_s: float = 0.0,
) -> dict[str, Any]:
    stop_event = threading.Event()
    bg_decode_results: list[dict[str, Any]] = []
    bg_prefill_results: list[dict[str, Any]] = []
    bg_lock = threading.Lock()
    qos_before = client.get_qos()

    short_prompt = make_synthetic_prompt(48, f"{phase_name}_bgdec")
    heavy_prompt = make_synthetic_prompt(bg_prefill_words, f"{phase_name}_bgpf")
    vip_prompt = make_synthetic_prompt(vip_prompt_words, f"{phase_name}_vip")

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
    time.sleep(0.25)
    for i in range(bg_prefill_count):
        t = threading.Thread(target=bg_prefill_worker, args=(i,), daemon=True)
        t.start()
        workers.append(t)

    time.sleep(0.20)
    vip_results: list[dict[str, Any]] = []
    for p in range(vip_probe_count):
        if p > 0 and probe_gap_s > 0:
            time.sleep(probe_gap_s)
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
    _cleanup_prefix(client, f"qos-{phase_name}-")
    for t in workers:
        t.join(timeout=30.0)
    _cleanup_prefix(client, f"qos-{phase_name}-")

    vip_tps = [float(r["decode_tps"]) for r in vip_results if r.get("ok") and r.get("decode_tps")]
    vip_ttft_s = [float(r["ttft_s"]) for r in vip_results if r.get("ok") and r.get("ttft_s") is not None]
    vip_ttft_ms = [v * 1000.0 for v in vip_ttft_s]
    vip_all_itl = [x for r in vip_results if r.get("ok") for x in r.get("itl_ms", [])]
    bg_completed_streams = sum(
        1 for r in (bg_decode_results + bg_prefill_results)
        if r.get("ok") and int(r.get("completion_tokens", 0)) > 0
    )
    bg_completed_tokens = sum(
        int(r.get("completion_tokens", 0)) for r in (bg_decode_results + bg_prefill_results) if r.get("ok")
    )
    bg_streamed_tokens = sum(
        int(r.get("completion_tokens", 0))
        for r in (bg_decode_results + bg_prefill_results)
        if (r.get("ok") or r.get("cancelled"))
    )
    bg_decode_completed_tokens = sum(
        int(r.get("completion_tokens", 0)) for r in bg_decode_results if r.get("ok")
    )
    bg_decode_streamed_tokens = sum(
        int(r.get("completion_tokens", 0))
        for r in bg_decode_results
        if (r.get("ok") or r.get("cancelled"))
    )

    return {
        "phase": phase_name,
        "vip_results": [
            {
                "ok": r.get("ok"),
                "status": r.get("status"),
                "prompt_tokens": r.get("prompt_tokens"),
                "completion_tokens": r.get("completion_tokens"),
                "ttft_s": r.get("ttft_s"),
                "ttft_ms": round(float(r["ttft_s"]) * 1000.0, 2) if r.get("ttft_s") is not None else None,
                "decode_tps": r.get("decode_tps"),
                "itl_summary_ms": r.get("itl_summary_ms"),
            }
            for r in vip_results
        ],
        "vip_decode_tps_summary": summarize(vip_tps),
        "vip_ttft_summary_s": summarize(vip_ttft_s),
        "vip_ttft_summary_ms": summarize(vip_ttft_ms),
        "vip_itl_summary_ms": summarize(vip_all_itl),
        "bg_decode_runs": len(bg_decode_results),
        "bg_prefill_runs": len(bg_prefill_results),
        "bg_completed_streams": bg_completed_streams,
        "bg_completed_tokens": bg_completed_tokens,
        "bg_streamed_tokens": bg_streamed_tokens,
        "bg_decode_completed_tokens": bg_decode_completed_tokens,
        "bg_decode_streamed_tokens": bg_decode_streamed_tokens,
        "qos_snapshot_before": qos_before,
        "qos_snapshot": qos_snapshot_after,
    }


def run_control_isolation_scenario(
    client: QaHttpClient,
    model: str,
    *,
    stress_conns: int = 200,
    poll_count: int = 200,
    poll_workers: int = 8,
    p99_max_ms: float = 20.0,
) -> dict[str, Any]:
    """Saturate inference port with concurrent connections and measure control-plane latency."""
    stop_event = threading.Event()
    stress_errors: list[dict[str, Any]] = []
    stress_lock = threading.Lock()
    ready_counter = {"count": 0}
    ready_lock = threading.Lock()
    prompt_base = make_synthetic_prompt(64, "ctrl_iso_stress")

    def stress_worker(idx: int) -> None:
        with ready_lock:
            ready_counter["count"] += 1
        turn = 0
        while not stop_event.is_set():
            res = client.stream_chat(
                model,
                [{"role": "user", "content": f"{prompt_base} conn={idx} turn={turn}"}],
                priority=-10,
                session_id=f"qos-ctrliso-{idx}",
                max_tokens=192,
                ignore_eos=True,
                timeout_s=90.0,
            )
            if not res.get("ok") and not res.get("cancelled") and res.get("status") not in (429, 503, 0):
                with stress_lock:
                    stress_errors.append({"conn": idx, "status": res.get("status"), "error": res.get("error")})
            turn += 1
            if stop_event.is_set():
                break

    stress_threads: list[threading.Thread] = []
    for i in range(stress_conns):
        t = threading.Thread(target=stress_worker, args=(i,), daemon=True)
        t.start()
        stress_threads.append(t)

    t_wait = time.perf_counter()
    while time.perf_counter() - t_wait < 5.0:
        with ready_lock:
            if ready_counter["count"] >= stress_conns:
                break
        time.sleep(0.02)
    # Give connections a moment to occupy HTTP inference worker threads and active/queued lanes.
    time.sleep(0.6)

    endpoints = (
        "/v1/control/telemetry",
        "/v1/control/qos",
        "/v1/control/requests",
        "/v1/control/sessions",
        "/health",
    )
    poll_records: list[dict[str, Any]] = []
    poll_lock = threading.Lock()

    def poll_once(seq: int) -> None:
        path = endpoints[seq % len(endpoints)]
        res = client.request_raw("GET", path, use_control=True, timeout_s=10.0)
        with poll_lock:
            poll_records.append(
                {
                    "seq": seq,
                    "path": path,
                    "status": res["status"],
                    "elapsed_ms": res["elapsed_ms"],
                    "ok": res["status"] == 200 and isinstance(res.get("json"), dict),
                }
            )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=poll_workers) as pool:
            futs = [pool.submit(poll_once, i) for i in range(poll_count)]
            for f in futs:
                f.result(timeout=30.0)
    finally:
        stop_event.set()
        _cleanup_prefix(client, "qos-ctrliso-")
        for t in stress_threads:
            t.join(timeout=20.0)
        _cleanup_prefix(client, "qos-ctrliso-")

    latencies_ms = [float(r["elapsed_ms"]) for r in poll_records]
    ok_polls = sum(1 for r in poll_records if r["ok"])
    non_200 = [r for r in poll_records if not r["ok"]]
    lat_summary = summarize(latencies_ms)
    p99_ms = float(lat_summary.get("p99") or 999999.0)
    all_200 = ok_polls == poll_count and len(non_200) == 0
    p99_ok = p99_ms < p99_max_ms

    return {
        "name": "control_isolation",
        "ok": all_200 and p99_ok,
        "inference_base_url": client.base_url,
        "control_base_url": client.control_base_url,
        "stress_conns": stress_conns,
        "poll_count": poll_count,
        "poll_workers": poll_workers,
        "poll_ok_count": ok_polls,
        "non_200_samples": non_200[:10],
        "all_200_ok": all_200,
        "p99_threshold_ms": p99_max_ms,
        "p99_lt_threshold": p99_ok,
        "latency_ms": lat_summary,
        "stress_unexpected_errors": stress_errors[:10],
    }


def run_qos_scenario(
    client: QaHttpClient,
    model: str,
    bg_lanes: int,
    bg_prefills: int,
    vip_probes: int,
    vip_tokens: int,
    stride: int,
    prefill_cap: int,
    *,
    vip_prefill_probes: int = 5,
    bg_prefill_flood_workers: int = 4,
    control_stress_conns: int = 200,
    control_poll_count: int = 200,
    control_poll_workers: int = 8,
    control_p99_max_ms: float = 20.0,
) -> dict[str, Any]:
    client.clear_prefix_cache_strict("all")
    baseline_qos = client.get_qos()
    validation_checks: dict[str, int] = {}

    # 1. Negative & boundary parameter checks
    validation_checks["bad_stride_zero"] = client.set_qos({"background_decode_stride": 0})["status"]
    validation_checks["bad_cap_zero"] = client.set_qos({"background_prefill_chunk_cap": 0})["status"]
    validation_checks["bad_cap_below_64"] = client.set_qos({"background_prefill_chunk_cap": 32})["status"]
    validation_checks["enable_without_threshold"] = client.set_qos({"enabled": True})["status"]
    validation_checks["conflicting_disable"] = client.set_qos(
        {"enabled": False, "vip_priority_threshold": 50}
    )["status"]
    validation_checks["bad_isolate_type"] = client.set_qos(
        {"vip_priority_threshold": 50, "isolate_vip_batch": "yes"}
    )["status"]
    valid_cap_64_status = client.set_qos(
        {"vip_priority_threshold": 50, "background_prefill_chunk_cap": 64}
    )["status"]

    try:
        r_reset = client.reset_qos()
        if r_reset["status"] != 200:
            raise RuntimeError(f"Failed to reset QoS before baseline: {r_reset}")

        # Phase 1: QoS OFF baseline
        qos_bg_max_tokens = max(16, min(48, vip_tokens))
        off_phase = _run_qos_phase(
            client, model, "off", bg_lanes, bg_prefills, vip_probes,
            bg_max_tokens=qos_bg_max_tokens, vip_max_tokens=vip_tokens,
        )

        # Phase 2: QoS ON with stride + prefill cap (isolate_vip_batch=False)
        r_stride = client.set_qos(
            {
                "vip_priority_threshold": 50,
                "background_decode_stride": stride,
                "background_prefill_chunk_cap": prefill_cap,
                "defer_background_prefill": False,
                "isolate_vip_batch": False,
            }
        )
        if r_stride["status"] != 200:
            raise RuntimeError(f"Failed to configure QoS stride_cap: {r_stride}")
        stride_phase = _run_qos_phase(
            client, model, "stride_cap", bg_lanes, bg_prefills, vip_probes,
            bg_max_tokens=qos_bg_max_tokens, vip_max_tokens=vip_tokens,
        )

        # Phase 3: QoS ON with isolate_vip_batch=True (strict pure-VIP / pure-BG split rounds)
        r_iso = client.set_qos(
            {
                "vip_priority_threshold": 50,
                "background_decode_stride": stride,
                "background_prefill_chunk_cap": prefill_cap,
                "defer_background_prefill": False,
                "isolate_vip_batch": True,
            }
        )
        if r_iso["status"] != 200:
            raise RuntimeError(f"Failed to configure QoS isolated: {r_iso}")
        isolated_phase = _run_qos_phase(
            client, model, "isolated", bg_lanes, bg_prefills, vip_probes,
            bg_max_tokens=qos_bg_max_tokens, vip_max_tokens=vip_tokens,
        )

        # Phase 4: QoS ON with defer_background_prefill=True + isolate_vip_batch=True
        r_defer = client.set_qos(
            {
                "vip_priority_threshold": 50,
                "background_decode_stride": stride,
                "background_prefill_chunk_cap": None,
                "defer_background_prefill": True,
                "isolate_vip_batch": True,
            }
        )
        if r_defer["status"] != 200:
            raise RuntimeError(f"Failed to configure QoS defer_background_prefill: {r_defer}")
        defer_phase = _run_qos_phase(
            client, model, "defer", bg_lanes, bg_prefills, vip_probes,
            bg_max_tokens=qos_bg_max_tokens, vip_max_tokens=vip_tokens,
        )

        # Phase 5: VIP Prefill Protection under heavy background long-prefill flood
        r_reset_pf = client.reset_qos()
        if r_reset_pf["status"] != 200:
            raise RuntimeError(f"Failed to reset QoS before VIP prefill protection test: {r_reset_pf}")
        prefill_off_phase = _run_qos_phase(
            client,
            model,
            "pf_off",
            max(2, bg_lanes // 2),
            bg_prefill_flood_workers,
            vip_prefill_probes,
            bg_max_tokens=48,
            vip_max_tokens=24,
            bg_prefill_words=4500,
            vip_prompt_words=1000,
            probe_gap_s=0.15,
        )

        r_pf_on = client.set_qos(
            {
                "vip_priority_threshold": 50,
                "background_decode_stride": stride,
                "background_prefill_chunk_cap": min(256, prefill_cap),
                "defer_background_prefill": True,
                "isolate_vip_batch": True,
            }
        )
        if r_pf_on["status"] != 200:
            raise RuntimeError(f"Failed to configure QoS for VIP prefill protection: {r_pf_on}")
        prefill_protected_phase = _run_qos_phase(
            client,
            model,
            "pf_prot",
            max(2, bg_lanes // 2),
            bg_prefill_flood_workers,
            vip_prefill_probes,
            bg_max_tokens=48,
            vip_max_tokens=24,
            bg_prefill_words=4500,
            vip_prompt_words=1000,
            probe_gap_s=0.15,
        )

        # Phase 6: Control-plane thread/port isolation under saturated inference connections
        control_iso = run_control_isolation_scenario(
            client,
            model,
            stress_conns=control_stress_conns,
            poll_count=control_poll_count,
            poll_workers=control_poll_workers,
            p99_max_ms=control_p99_max_ms,
        )
    finally:
        reset_after = client.reset_qos()
        _cleanup_prefix(client, "qos-")
        client.clear_prefix_cache("all")

    vip_off_tps = float((off_phase["vip_decode_tps_summary"] or {}).get("p50") or 0.0)
    vip_stride_tps = float((stride_phase["vip_decode_tps_summary"] or {}).get("p50") or 0.0)
    vip_isolated_tps = float((isolated_phase["vip_decode_tps_summary"] or {}).get("p50") or 0.0)
    vip_defer_tps = float((defer_phase["vip_decode_tps_summary"] or {}).get("p50") or 0.0)

    stride_counters = stride_phase["qos_snapshot"]
    isolated_before = isolated_phase["qos_snapshot_before"]
    isolated_counters = isolated_phase["qos_snapshot"]
    defer_counters = defer_phase["qos_snapshot"]

    pf_off_ttft_ms = float((prefill_off_phase["vip_ttft_summary_ms"] or {}).get("p50") or 0.0)
    pf_prot_ttft_ms = float((prefill_protected_phase["vip_ttft_summary_ms"] or {}).get("p50") or 0.0)
    pf_before = prefill_protected_phase["qos_snapshot_before"]
    pf_after = prefill_protected_phase["qos_snapshot"]

    vip_only_delta = int(isolated_counters.get("vip_only_rounds", 0)) - int(
        isolated_before.get("vip_only_rounds", 0)
    )
    bg_only_delta = int(isolated_counters.get("background_only_rounds", 0)) - int(
        isolated_before.get("background_only_rounds", 0)
    )
    pf_deferred_delta = int(pf_after.get("background_prefill_deferred_rounds", 0)) - int(
        pf_before.get("background_prefill_deferred_rounds", 0)
    )

    checks = {
        "default_qos_starts_disabled": (not bool(baseline_qos.get("enabled"))),
        "validation_rejects_bad_inputs": all(v == 400 for v in validation_checks.values()),
        "validation_accepts_cap_64": valid_cap_64_status == 200,
        "vip_probes_all_ok": (
            all(r.get("ok") for r in off_phase["vip_results"])
            and all(r.get("ok") for r in stride_phase["vip_results"])
            and all(r.get("ok") for r in isolated_phase["vip_results"])
            and all(r.get("ok") for r in defer_phase["vip_results"])
        ),
        "stride_mode_engaged": int(stride_counters.get("vip_decode_rounds", 0))
        > int(baseline_qos.get("vip_decode_rounds", 0)),
        "isolate_vip_batch_engaged": (
            bool(isolated_counters.get("isolate_vip_batch"))
            and vip_only_delta > 0
            and bg_only_delta > 0
        ),
        "vip_tps_isolated_gt_off": vip_isolated_tps > vip_off_tps and vip_off_tps > 0.0,
        "vip_tps_defer_gt_off": vip_defer_tps > vip_off_tps and vip_off_tps > 0.0,
        "stride_zero_starvation": stride_phase["bg_streamed_tokens"] > 0,
        "isolated_zero_starvation": isolated_phase["bg_streamed_tokens"] > 0,
        "defer_zero_starvation": defer_phase["bg_streamed_tokens"] > 0,
        "vip_prefill_probes_all_ok": (
            all(r.get("ok") for r in prefill_off_phase["vip_results"])
            and all(r.get("ok") for r in prefill_protected_phase["vip_results"])
        ),
        "vip_prefill_ttft_protected": pf_prot_ttft_ms > 0.0 and pf_prot_ttft_ms < pf_off_ttft_ms,
        "vip_prefill_defer_engaged": pf_deferred_delta > 0,
        "vip_prefill_zero_starvation": prefill_protected_phase["bg_streamed_tokens"] > 0,
        "control_isolation_all_200": bool(control_iso.get("all_200_ok")),
        "control_isolation_p99_lt_20ms": bool(control_iso.get("p99_lt_threshold")),
        "qos_reset_off_cleanly": reset_after.get("status") == 200
        and not bool((reset_after.get("json") or {}).get("enabled")),
        # Numeric telemetry fields (must not break strict bool pass check below)
        "vip_tps_off": vip_off_tps,
        "vip_tps_stride_cap": vip_stride_tps,
        "vip_tps_isolated": vip_isolated_tps,
        "vip_tps_defer": vip_defer_tps,
        "vip_only_rounds_delta": vip_only_delta,
        "background_only_rounds_delta": bg_only_delta,
        "vip_prefill_ttft_off_p50_ms": pf_off_ttft_ms,
        "vip_prefill_ttft_protected_p50_ms": pf_prot_ttft_ms,
        "vip_prefill_ttft_speedup": round(pf_off_ttft_ms / pf_prot_ttft_ms, 2) if pf_prot_ttft_ms > 0 else None,
        "control_poll_p99_ms": (control_iso.get("latency_ms") or {}).get("p99"),
        "stride_bg_streamed_tokens": stride_phase["bg_streamed_tokens"],
        "stride_bg_completed_streams": stride_phase["bg_completed_streams"],
        "isolated_bg_streamed_tokens": isolated_phase["bg_streamed_tokens"],
        "isolated_bg_completed_streams": isolated_phase["bg_completed_streams"],
        "defer_bg_streamed_tokens": defer_phase["bg_streamed_tokens"],
        "defer_bg_completed_streams": defer_phase["bg_completed_streams"],
        "pf_prot_bg_streamed_tokens": prefill_protected_phase["bg_streamed_tokens"],
        "pf_prot_bg_completed_streams": prefill_protected_phase["bg_completed_streams"],
    }

    required_bool_checks = (
        "default_qos_starts_disabled",
        "validation_rejects_bad_inputs",
        "validation_accepts_cap_64",
        "vip_probes_all_ok",
        "stride_mode_engaged",
        "isolate_vip_batch_engaged",
        "vip_tps_isolated_gt_off",
        "vip_tps_defer_gt_off",
        "stride_zero_starvation",
        "isolated_zero_starvation",
        "defer_zero_starvation",
        "vip_prefill_probes_all_ok",
        "vip_prefill_ttft_protected",
        "vip_prefill_defer_engaged",
        "vip_prefill_zero_starvation",
        "control_isolation_all_200",
        "control_isolation_p99_lt_20ms",
        "qos_reset_off_cleanly",
    )
    ok = all(bool(checks[k]) for k in required_bool_checks)

    return {
        "name": "qos",
        "ok": ok,
        "validation_checks": {**validation_checks, "valid_cap_64": valid_cap_64_status},
        "checks": checks,
        "phases": {
            "off": off_phase,
            "stride_cap": stride_phase,
            "isolated": isolated_phase,
            "defer_background_prefill": defer_phase,
            "vip_prefill_off": prefill_off_phase,
            "vip_prefill_protected": prefill_protected_phase,
            "control_isolation": control_iso,
        },
    }


def _audit_disk_dir_unconditional(
    disk_dir: str | None,
    expected_disk_entries: int,
    expected_disk_bytes: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Unconditionally validate disk_dir & obj_dir against telemetry disk_entries/used_bytes."""
    violations: list[dict[str, Any]] = []
    if not disk_dir:
        return {"checked": False}, violations

    root = Path(disk_dir)
    if not root.exists():
        violations.append({"kind": "disk_dir_missing", "disk_dir": str(root)})
        return {"checked": True, "disk_dir": str(root), "exists": False}, violations

    temp_files: list[str] = []
    for p in root.rglob("*"):
        if ".partial" in p.name or p.name.endswith(".tmp") or ".tmp." in p.name:
            temp_files.append(str(p.relative_to(root)))

    obj_dir = root / "obj"
    all_obj_entries: list[str] = []
    valid_obj_files: list[str] = []
    invalid_obj_entries: list[str] = []
    actual_bytes = 0
    if obj_dir.exists():
        for entry in obj_dir.iterdir():
            all_obj_entries.append(entry.name)
            if entry.is_file() and HEX_KEY_RE.match(entry.name):
                valid_obj_files.append(entry.name)
                try:
                    actual_bytes += entry.stat().st_size
                except OSError:
                    pass
            else:
                invalid_obj_entries.append(entry.name)

    fs_audit = {
        "checked": True,
        "disk_dir": str(root),
        "obj_dir": str(obj_dir),
        "obj_dir_exists": obj_dir.exists(),
        "temp_files_count": len(temp_files),
        "temp_files_sample": temp_files[:10],
        "total_obj_entries": len(all_obj_entries),
        "valid_obj_files": len(valid_obj_files),
        "invalid_obj_entries": invalid_obj_entries[:10],
        "expected_disk_entries": expected_disk_entries,
        "actual_obj_bytes": actual_bytes,
        "expected_disk_bytes": expected_disk_bytes,
        "sample_files": sorted(valid_obj_files)[:10],
    }
    if temp_files:
        violations.append({"kind": "disk_temp_files_found", "fs_audit": fs_audit})
    if invalid_obj_entries:
        violations.append({"kind": "invalid_obj_dir_entries", "fs_audit": fs_audit})
    if len(valid_obj_files) != expected_disk_entries or len(all_obj_entries) != expected_disk_entries:
        violations.append({"kind": "orphaned_nvme_files", "fs_audit": fs_audit})
    if actual_bytes != expected_disk_bytes:
        violations.append({"kind": "disk_bytes_fs_mismatch", "fs_audit": fs_audit})
    return fs_audit, violations


def run_chaos_soak_scenario(
    client: QaHttpClient,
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
    _cleanup_prefix(client, "soak-")
    clear_before = client.clear_prefix_cache_strict("all")
    baseline_tel = client.get_telemetry()
    baseline_sessions = {s.get("session_id") for s in client.get_sessions()}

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
    if not baseline_sessions and int(baseline_tel.get("kv_used_tokens") or 0) != 0:
        drift_violations.append({"kind": "nonzero_baseline_kv_after_clear", "baseline_tel": baseline_tel})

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

            for sid, fut in list(inflight.items()):
                try:
                    res = fut.result(timeout=60.0)
                    if res.get("ok"):
                        op_counts["turn_ok"] += 1
                except Exception:
                    pass
            inflight.clear()
        finally:
            _cleanup_prefix(client, prefix)

    time.sleep(0.25)
    _cleanup_prefix(client, prefix)
    clear_after = client.clear_prefix_cache_strict("all")
    final_tel = client.get_telemetry()
    final_sessions = [s for s in client.get_sessions() if s.get("session_id") not in baseline_sessions]

    fs_audit, fs_violations = _audit_disk_dir_unconditional(
        disk_dir,
        int(final_tel.get("disk_entries") or 0),
        int(final_tel.get("disk_used_bytes") or 0),
    )
    drift_violations.extend(fs_violations)

    kv_delta = int(final_tel.get("kv_used_tokens") or 0) - int(baseline_tel.get("kv_used_tokens") or 0)
    exact_zero_when_clean = (
        int(final_tel.get("kv_used_tokens") or 0) == 0 if len(baseline_sessions) == 0 else True
    )
    zero_drift = (
        kv_delta == 0
        and exact_zero_when_clean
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
        "kv_delta": kv_delta,
        "zero_drift_verified": zero_drift,
        "prefix_cache_clear_before": clear_before,
        "prefix_cache_clear_after": clear_after,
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


def run_no_implicit_eviction_scenario(client: QaHttpClient, model: str) -> dict[str, Any]:
    """Verify named session_id retained_vram is NEVER implicitly evicted under high VRAM/slot pressure."""
    prefix = f"noevict-{int(time.time())}-"
    _cleanup_prefix(client, "noevict-")
    client.clear_prefix_cache_strict("all")
    baseline_tel = client.get_telemetry()
    baseline_sessions = {s.get("session_id") for s in client.get_sessions()}
    kv_cap = int(baseline_tel.get("kv_capacity_tokens") or 0)
    max_seqs = max(int(baseline_tel.get("max_num_seqs") or 32), 1)
    if kv_cap <= 0:
        raise RuntimeError(f"Invalid kv_capacity_tokens in telemetry: {baseline_tel}")

    # Fill VRAM with distinct pinned named sessions until free KV < victim_actual_tokens.
    victim_tokens = max(512, int(kv_cap * 0.34))
    pinned_each_tokens = max(384, int(kv_cap * 0.18))

    victim_sid = f"{prefix}victim"
    pinned_sids: list[str] = []
    pressure_sid = f"{prefix}pressure-big"

    eviction_violations: list[dict[str, Any]] = []
    pinned_prompts: dict[str, str] = {}
    pinned_baseline: dict[str, dict[str, Any]] = {}

    try:
        # 1. Create victim session -> park to host so VRAM is free
        vp, _, _ = make_python_codebase(victim_tokens, f"{prefix}victim")
        vr = client.stream_chat(
            model,
            [{"role": "user", "content": vp}],
            priority=10,
            session_id=victim_sid,
            max_tokens=16,
            ignore_eos=True,
            timeout_s=180.0,
        )
        if not vr.get("ok"):
            raise RuntimeError(f"Failed to seed victim session: {vr}")
        victim_actual_tokens = int(vr.get("prompt_tokens") or victim_tokens)
        park_victim = client.park_session(victim_sid, target="host", preempt=False)
        if park_victim["status"] != 200 or (park_victim.get("json") or {}).get("state") != "parked_host":
            raise RuntimeError(f"Failed to park victim session to host: {park_victim}")

        # 2. Seed pinned named sessions until free KV < victim_actual_tokens (guaranteed VRAM pressure!)
        idx = 0
        while True:
            tel_pre = client.get_telemetry()
            free_now = int(tel_pre.get("kv_free_tokens") or 0)
            if idx >= 3 and free_now < victim_actual_tokens:
                break
            if free_now < int(pinned_each_tokens * 0.6) or idx >= 8:
                break
            psid = f"{prefix}pinned-{idx}"
            target_pin_tok = min(pinned_each_tokens, max(384, int(free_now * 0.8))) if idx >= 3 else pinned_each_tokens
            prompt_p, _, _ = make_python_codebase(target_pin_tok, f"{prefix}pin-{idx}")
            pr = client.stream_chat(
                model,
                [{"role": "user", "content": prompt_p}],
                priority=-5 if idx == 0 else 10,  # Give pinned-0 lowest priority to catch priority-based eviction!
                session_id=psid,
                max_tokens=16,
                ignore_eos=True,
                timeout_s=180.0,
            )
            if not pr.get("ok"):
                raise RuntimeError(f"Failed to seed pinned session {psid}: {pr}")
            pinned_sids.append(psid)
            pinned_prompts[psid] = prompt_p
            idx += 1

        tel_pinned = client.get_telemetry()
        sess_pinned = {s["session_id"]: s for s in client.get_sessions() if s.get("session_id") in pinned_sids}
        for psid in pinned_sids:
            row = sess_pinned.get(psid)
            if not row or row.get("state") != "retained_vram" or int(row.get("vram_bytes") or 0) <= 0:
                raise RuntimeError(f"Pinned session {psid} not retained_vram after seeding: {row}")
            pinned_baseline[psid] = {
                "token_count": int(row.get("token_count") or 0),
                "vram_bytes": int(row.get("vram_bytes") or 0),
            }

        def check_pinned_intact(stage: str) -> None:
            cur_map = {s["session_id"]: s for s in client.get_sessions()}
            for psid in pinned_sids:
                row = cur_map.get(psid)
                base = pinned_baseline[psid]
                if not row:
                    eviction_violations.append({"stage": stage, "session_id": psid, "reason": "missing_evicted"})
                elif row.get("state") != "retained_vram":
                    eviction_violations.append({"stage": stage, "session_id": psid, "reason": f"state_changed_to_{row.get('state')}", "row": row})
                elif int(row.get("token_count") or 0) != base["token_count"] or int(row.get("vram_bytes") or 0) <= 0:
                    eviction_violations.append({"stage": stage, "session_id": psid, "reason": "token_or_vram_shrunk", "base": base, "row": row})

        # 3. High VRAM pressure #1: thaw(victim -> vram) MUST return 409 Conflict and NOT evict pinned sessions
        thaw_conflict = client.thaw_session(victim_sid, target="vram")
        thaw_returns_409 = thaw_conflict["status"] == 409
        check_pinned_intact("after_thaw_conflict_409")

        # 4. High VRAM pressure #2: oversized request exceeding free VRAM queues/blocks without evicting pinned
        big_prompt, _, _ = make_python_codebase(victim_tokens, f"{prefix}bigpressure")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            big_fut = pool.submit(
                client.stream_chat,
                model,
                [{"role": "user", "content": big_prompt}],
                priority=100,
                session_id=pressure_sid,
                max_tokens=16,
                ignore_eos=True,
                timeout_s=30.0,
            )
            for step in range(8):
                time.sleep(0.25)
                check_pinned_intact(f"during_oversized_pressure_{step}")
            _cleanup_prefix(client, pressure_sid)
            try:
                big_fut.result(timeout=15.0)
            except Exception:
                pass
        check_pinned_intact("after_oversized_pressure")

        # 5. Concurrency slot + anonymous transient burst pressure
        burst_count = min(48, max_seqs + 16)
        short_anon = make_synthetic_prompt(48, f"{prefix}burst")
        with concurrent.futures.ThreadPoolExecutor(max_workers=burst_count) as pool:
            futs = [
                pool.submit(
                    client.stream_chat,
                    model,
                    [{"role": "user", "content": f"{short_anon} idx={k}"}],
                    priority=50,
                    session_id=None,
                    max_tokens=24,
                    ignore_eos=True,
                    timeout_s=60.0,
                )
                for k in range(burst_count)
            ]
            while any(not f.done() for f in futs):
                check_pinned_intact("during_anon_burst")
                time.sleep(0.2)
            burst_results = [f.result(timeout=30.0) for f in futs]
        check_pinned_intact("after_anon_burst")

        # 6. Verify Turn 2 on lowest-priority pinned-0 still gets VRAM prefix hit (never recomputed!)
        turn2_res = client.stream_chat(
            model,
            [
                {"role": "user", "content": pinned_prompts[pinned_sids[0]]},
                {"role": "assistant", "content": "Acknowledged."},
                {"role": "user", "content": "Confirm snapshot status in one word."},
            ],
            priority=10,
            session_id=pinned_sids[0],
            max_tokens=16,
            ignore_eos=True,
            timeout_s=60.0,
        )
        pinned0_cached = int(turn2_res.get("cached") or 0)
        pinned0_base_tokens = pinned_baseline[pinned_sids[0]]["token_count"]
        turn2_vram_retained_hit = bool(turn2_res.get("ok")) and pinned0_cached >= max(64, int(pinned0_base_tokens * 0.85))

        # 7. Explicit park & explicit DELETE work cleanly
        explicit_park = client.park_session(pinned_sids[0], target="host", preempt=False)
        explicit_park_ok = explicit_park["status"] == 200 and (explicit_park.get("json") or {}).get("state") == "parked_host"
    finally:
        _cleanup_prefix(client, prefix)
        client.clear_prefix_cache("all")

    time.sleep(0.2)
    _cleanup_prefix(client, prefix)
    client.clear_prefix_cache_strict("all")
    final_tel = client.get_telemetry()
    final_sessions = [s for s in client.get_sessions() if s.get("session_id") not in baseline_sessions]
    kv_delta = int(final_tel.get("kv_used_tokens") or 0) - int(baseline_tel.get("kv_used_tokens") or 0)

    checks = {
        "thaw_under_pressure_409": thaw_returns_409,
        "zero_implicit_evictions": len(eviction_violations) == 0,
        "anon_burst_all_ok": all(r.get("ok") for r in burst_results),
        "turn2_vram_retained_hit": turn2_vram_retained_hit,
        "explicit_park_ok": explicit_park_ok,
        "final_zero_drift": kv_delta == 0 and len(final_sessions) == 0,
    }
    return {
        "name": "no_evict",
        "ok": all(checks.values()),
        "checks": checks,
        "kv_capacity_tokens": kv_cap,
        "pinned_baseline": pinned_baseline,
        "telemetry_while_pinned": tel_pinned,
        "thaw_conflict_status": thaw_conflict["status"],
        "turn2_cached_tokens": pinned0_cached,
        "eviction_violations": eviction_violations[:20],
        "kv_delta": kv_delta,
        "telemetry_final": final_tel,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strict Accelerated Chaos Soak, VIP QoS Isolation & Zero-Implicit-Eviction Suite"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:5094", help="Inference server base URL")
    parser.add_argument(
        "--control-base-url",
        default="",
        help="Optional isolated control-plane base URL (e.g. http://127.0.0.1:5095 or Station proxy)",
    )
    parser.add_argument("--api-key", default="", help="Bearer API key if enabled")
    parser.add_argument("--model", default="", help="Target model id (auto-detected if omitted)")
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Repository root for provenance git SHA",
    )
    parser.add_argument("--engine-bin", default="", help="Optional lumenfold-engine binary path")
    parser.add_argument("--server-log", default="", help="Optional server log path for YaRN check")
    parser.add_argument(
        "--scenario",
        choices=["all", "qos", "control_isolation", "soak", "no_evict"],
        default="all",
        help="Which scenario(s) to run (default: all)",
    )
    parser.add_argument("--bg-lanes", type=int, default=8, help="Concurrent background decode streams for QoS matrix")
    parser.add_argument("--bg-prefills", type=int, default=2, help="Concurrent heavy background prefill workers for QoS matrix")
    parser.add_argument("--vip-probes", type=int, default=4, help="Sequential VIP probes per QoS phase")
    parser.add_argument("--vip-tokens", type=int, default=64, help="Completion tokens per VIP probe")
    parser.add_argument("--stride", type=int, default=4, help="background_decode_stride for QoS test")
    parser.add_argument("--prefill-cap", type=int, default=256, help="background_prefill_chunk_cap for QoS test")
    parser.add_argument("--vip-prefill-probes", type=int, default=5, help="VIP probes in VIP prefill protection test")
    parser.add_argument("--bg-prefill-flood-workers", type=int, default=4, help="Heavy background prefill flood workers")
    parser.add_argument("--control-stress-conns", type=int, default=200, help="Concurrent inference conns during control isolation test")
    parser.add_argument("--control-poll-count", type=int, default=200, help="Control-plane polls during saturation")
    parser.add_argument("--control-poll-workers", type=int, default=8, help="Concurrent control-plane poller threads")
    parser.add_argument("--control-p99-max-ms", type=float, default=20.0, help="Max allowed control-plane P99 latency (ms)")
    parser.add_argument("--cycles", type=int, default=200, help="Chaos soak iteration count when --duration-s=0")
    parser.add_argument("--duration-s", type=float, default=0.0, help="Run chaos soak for N seconds instead of --cycles")
    parser.add_argument("--sessions", type=int, default=16, help="Distinct session pool size during chaos soak")
    parser.add_argument("--workers", type=int, default=8, help="Client request thread pool size for chaos soak")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed for reproducible chaos sequence")
    parser.add_argument("--disk-dir", default="", help="Optional local --prefix-cache-disk-dir path to inspect obj/ for orphans")
    parser.add_argument("--request-timeout", type=float, default=180.0, help="HTTP timeout per request")
    parser.add_argument("--output", default="bench/soak_suite_report.json", help="Output JSON report path")
    parser.add_argument(
        "--fail-on-check-failure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit non-zero if any scenario check fails (default: True)",
    )
    args = parser.parse_args()

    client = QaHttpClient(
        args.base_url,
        control_base_url=args.control_base_url,
        api_key=args.api_key,
        timeout_s=args.request_timeout,
    )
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

    repo_root = Path(args.repo_root).resolve()
    provenance = collect_provenance(
        client,
        model_id,
        repo_root,
        engine_bin=args.engine_bin,
        server_log=args.server_log,
    )

    report: dict[str, Any] = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": client.base_url,
        "control_base_url": client.control_base_url,
        "model": model_id,
        "provenance": provenance,
        "scenarios": {},
    }

    t_all = time.perf_counter()
    fatal = False
    try:
        if args.scenario in ("all", "qos"):
            print(f"=== Running scenario qos against {client.base_url} (ctrl={client.control_base_url}, model={model_id}) ===", flush=True)
            report["scenarios"]["qos"] = run_qos_scenario(
                client,
                model_id,
                bg_lanes=args.bg_lanes,
                bg_prefills=args.bg_prefills,
                vip_probes=args.vip_probes,
                vip_tokens=args.vip_tokens,
                stride=args.stride,
                prefill_cap=args.prefill_cap,
                vip_prefill_probes=args.vip_prefill_probes,
                bg_prefill_flood_workers=args.bg_prefill_flood_workers,
                control_stress_conns=args.control_stress_conns,
                control_poll_count=args.control_poll_count,
                control_poll_workers=args.control_poll_workers,
                control_p99_max_ms=args.control_p99_max_ms,
            )
            print(f"--- qos ok={report['scenarios']['qos']['ok']} checks={report['scenarios']['qos']['checks']} ---", flush=True)

        if args.scenario == "control_isolation":
            print(f"=== Running scenario control_isolation against {client.base_url} (ctrl={client.control_base_url}) ===", flush=True)
            report["scenarios"]["control_isolation"] = run_control_isolation_scenario(
                client,
                model_id,
                stress_conns=args.control_stress_conns,
                poll_count=args.control_poll_count,
                poll_workers=args.control_poll_workers,
                p99_max_ms=args.control_p99_max_ms,
            )
            print(f"--- control_isolation ok={report['scenarios']['control_isolation']['ok']} latency_ms={report['scenarios']['control_isolation']['latency_ms']} ---", flush=True)

        if args.scenario in ("all", "soak"):
            print(f"=== Running scenario soak against {client.base_url} (model={model_id}) ===", flush=True)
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
                f"kv_delta={report['scenarios']['soak']['kv_delta']} zero_drift={report['scenarios']['soak']['zero_drift_verified']} "
                f"violations={report['scenarios']['soak']['drift_violation_count']} ---",
                flush=True,
            )

        if args.scenario in ("all", "no_evict"):
            print(f"=== Running scenario no_evict against {client.base_url} (model={model_id}) ===", flush=True)
            report["scenarios"]["no_evict"] = run_no_implicit_eviction_scenario(client, model_id)
            print(
                f"--- no_evict ok={report['scenarios']['no_evict']['ok']} checks={report['scenarios']['no_evict']['checks']} ---",
                flush=True,
            )
    except Exception as exc:
        fatal = True
        report["fatal_error"] = repr(exc)
        print(f"[ERROR] Suite crashed: {exc!r}", file=sys.stderr)

    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 3)
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["all_scenarios_ok"] = (
        (not fatal)
        and bool(report["scenarios"])
        and all(bool(v.get("ok")) for v in report["scenarios"].values())
    )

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
