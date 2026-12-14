#!/usr/bin/env python3
"""Standalone Full-Matrix QA, KLD Gate, and IQ Evaluation Suite for Lumenfold.

Pure Python 3.10+ standard library only; zero external or unshipped fixture dependencies.
Default evaluation strictly preserves Thinking ON + model standard default sampling.

Modules:
  - kld   : API logprobs/top_logprobs capability check, 12-probe KLD/Top-1/Top-5 parity
            (--golden-out / --golden-in), and 5-round T=0 cold/warm prefix-cache
            hash determinism (100% gate).
  - speed : Thinking ON + standard default sampling throughput matrix across Chinese
            (top_k=20 vs top_k=0), English, complex Python/C++ coding, cold nonced
            prefill (16K/64K/131K/500K and optional --include-1m + post-1M VRAM),
            concurrency C=1/8/32 with 0-lane idle VRAM delta, and /v1/control/qos
            VIP vs background isolation speedup (plus optional --also-readme-ref).
  - iq    : Thinking ON + default sampling across 6 multi-turn "A -> B" premise-transfer
            tasks, 4 PII/secret/commercial redaction tasks, and 10 objective IQ,
            strict format, 16K/131K needle, and Chinese-English mixing hygiene checks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import threading
import time
from typing import Any
import urllib.parse
import uuid


# ---------------------------------------------------------------------------
# URL & HTTP / SSE Pure-Stdlib Client
# ---------------------------------------------------------------------------


def normalize_infer_root(url: str) -> str:
    """Normalize an inference URL into its root without trailing /v1* suffix."""
    raw = url.strip()
    if not raw:
        return "http://127.0.0.1:8780"
    parsed = urllib.parse.urlparse(raw)
    if not parsed.scheme:
        parsed = urllib.parse.urlparse("http://" + raw)
    path = parsed.path.rstrip("/")
    for suffix in (
        "/v1/chat/completions/tokens",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1",
    ):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def normalize_control_root(url: str) -> str:
    """Normalize a control-plane URL so `/v1/control/...` appends cleanly."""
    raw = url.strip()
    if not raw:
        return ""
    parsed = urllib.parse.urlparse(raw)
    if not parsed.scheme:
        parsed = urllib.parse.urlparse("http://" + raw)
    path = parsed.path.rstrip("/")
    for suffix in ("/v1/control/telemetry", "/v1/control", "/v1"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return f"{parsed.scheme}://{parsed.netloc}{path}"


class _EndpointConn:
    def __init__(self, root_url: str) -> None:
        parsed = urllib.parse.urlparse(root_url.rstrip("/"))
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {root_url}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.base_url = f"{self.scheme}://{self.host}:{self.port}{self.base_path}"

    def connect(self, timeout_s: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout_s)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout_s)

    def full_path(self, path: str) -> str:
        return f"{self.base_path}{path}" if self.base_path else path


class MatrixClient:
    """Thread-safe pure-stdlib OpenAI + Lumenfold control-plane client."""

    def __init__(
        self,
        base_url: str,
        *,
        control_url: str = "http://127.0.0.1:5095",
        control_explicit: bool = False,
        api_key: str = "",
        timeout_s: float = 900.0,
    ) -> None:
        self.infer_ep = _EndpointConn(normalize_infer_root(base_url))
        ctrl_root = normalize_control_root(control_url) if control_url else self.infer_ep.base_url
        self.control_ep = _EndpointConn(ctrl_root)
        self.requested_control_url = self.control_ep.base_url
        self.control_explicit = control_explicit
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.control_available = False
        self.tokenize_available: bool | None = None
        self.top_level_enable_thinking: bool = True
        self.tokens_endpoint_available: bool | None = None

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
        use_control: bool = False,
    ) -> dict[str, Any]:
        ep = self.control_ep if use_control else self.infer_ep
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = self._headers(extra_headers)
        if body_bytes is None:
            headers.pop("Content-Type", None)
        conn = ep.connect(self.timeout_s if timeout_s is None else timeout_s)
        t0 = time.perf_counter()
        try:
            conn.request(method, ep.full_path(path), body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw_text = resp.read().decode("utf-8", errors="replace")
            elapsed_s = time.perf_counter() - t0
            parsed: Any = None
            try:
                parsed = json.loads(raw_text) if raw_text else None
            except json.JSONDecodeError:
                parsed = None
            return {
                "status": resp.status,
                "json": parsed,
                "text": raw_text,
                "elapsed_s": round(elapsed_s, 6),
                "elapsed_ms": round(elapsed_s * 1000.0, 3),
            }
        except Exception as exc:
            elapsed_s = time.perf_counter() - t0
            return {
                "status": 0,
                "json": None,
                "text": repr(exc),
                "error": repr(exc),
                "elapsed_s": round(elapsed_s, 6),
                "elapsed_ms": round(elapsed_s * 1000.0, 3),
            }
        finally:
            conn.close()

    def probe_control_plane(self) -> dict[str, Any]:
        """Verify control plane reachability; fallback default 5095 -> infer root if proxied."""
        r = self.request_raw("GET", "/v1/control/telemetry", use_control=True, timeout_s=5.0)
        if r["status"] == 200 and isinstance(r.get("json"), dict):
            self.control_available = True
            return {"ok": True, "telemetry": r["json"], "fallback_used": False}

        if not self.control_explicit and self.control_ep.base_url != self.infer_ep.base_url:
            alt = self.request_raw("GET", "/v1/control/telemetry", use_control=False, timeout_s=5.0)
            if alt["status"] == 200 and isinstance(alt.get("json"), dict):
                self.control_ep = self.infer_ep
                self.control_available = True
                return {"ok": True, "telemetry": alt["json"], "fallback_used": True}

        self.control_available = False
        return {"ok": False, "error": r.get("error") or f"HTTP {r['status']}: {r['text'][:200]}"}

    def get_models(self) -> dict[str, Any]:
        return self.request_raw("GET", "/v1/models", use_control=False, timeout_s=15.0)

    def get_model_info(self, model: str) -> dict[str, Any]:
        res = self.get_models()
        if res["status"] == 200 and isinstance(res.get("json"), dict):
            data = res["json"].get("data") or []
            for item in data:
                if item.get("id") == model:
                    return item
            if data:
                return data[0]
        return {}

    def get_telemetry(self) -> dict[str, Any] | None:
        if not self.control_available:
            return None
        r = self.request_raw("GET", "/v1/control/telemetry", use_control=True, timeout_s=10.0)
        if r["status"] == 200 and isinstance(r.get("json"), dict):
            return r["json"]
        return None

    def clear_prefix_cache(self, tier: str = "all") -> dict[str, Any]:
        if not self.control_available:
            return {"status": 0, "ok": False, "skipped": True}
        r = self.request_raw(
            "POST",
            "/v1/control/prefix-cache/clear",
            payload={"tier": tier},
            use_control=True,
            timeout_s=15.0,
        )
        return {**r, "ok": r["status"] == 200 and bool((r.get("json") or {}).get("ok"))}

    def get_qos(self) -> dict[str, Any]:
        r = self.request_raw("GET", "/v1/control/qos", use_control=True, timeout_s=10.0)
        if r["status"] != 200 or not isinstance(r.get("json"), dict):
            raise RuntimeError(f"GET /v1/control/qos failed: {r}")
        return r["json"]

    def set_qos(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_raw("POST", "/v1/control/qos", payload=payload, use_control=True, timeout_s=10.0)

    def reset_qos(self) -> dict[str, Any]:
        if not self.control_available:
            return {"status": 0}
        return self.set_qos(
            {
                "enabled": False,
                "vip_priority_threshold": None,
                "background_decode_stride": None,
                "background_prefill_chunk_cap": None,
                "defer_background_prefill": False,
            }
        )

    def get_requests(self) -> list[dict[str, Any]]:
        if not self.control_available:
            return []
        r = self.request_raw("GET", "/v1/control/requests", use_control=True, timeout_s=10.0)
        if r["status"] == 200 and isinstance(r.get("json"), dict):
            return list(r["json"].get("requests", []))
        return []

    def get_sessions(self) -> list[dict[str, Any]]:
        if not self.control_available:
            return []
        r = self.request_raw("GET", "/v1/control/sessions", use_control=True, timeout_s=10.0)
        if r["status"] == 200 and isinstance(r.get("json"), dict):
            return list(r["json"].get("sessions", []))
        return []

    def cancel_request(self, request_id: int | str, park: str = "none") -> dict[str, Any]:
        return self.request_raw(
            "DELETE",
            f"/v1/control/requests/{urllib.parse.quote(str(request_id), safe='')}?park={urllib.parse.quote(park)}",
            use_control=True,
            timeout_s=10.0,
        )

    def evict_session(self, session_id: str, tier: str = "all", force: bool = True) -> dict[str, Any]:
        qs = f"tier={urllib.parse.quote(tier)}" + ("&force=true" if force else "")
        return self.request_raw(
            "DELETE",
            f"/v1/control/sessions/{urllib.parse.quote(session_id, safe='')}?{qs}",
            use_control=True,
            timeout_s=10.0,
        )

    def tokenize(self, model: str, messages: list[dict[str, Any]]) -> int | None:
        """Try POST /tokenize; cache availability so unsupported proxies fall back instantly."""
        if self.tokenize_available is False:
            return None
        r = self.request_raw(
            "POST",
            "/tokenize",
            payload={"model": model, "messages": messages},
            use_control=False,
            timeout_s=30.0,
        )
        if r["status"] == 200 and isinstance(r.get("json"), dict) and "count" in r["json"]:
            self.tokenize_available = True
            return int(r["json"]["count"])
        if r["status"] in (404, 405, 501):
            self.tokenize_available = False
        return None

    def _apply_thinking_fields(self, body: dict[str, Any], enable_thinking: bool | None) -> None:
        if enable_thinking is None:
            return
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if self.top_level_enable_thinking:
            body["enable_thinking"] = enable_thinking

    def chat_nonstream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 128,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        enable_thinking: bool | None = True,
        seed: int | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        prompt_logprobs: int | None = None,
        return_token_ids: bool = False,
        tokens: list[int] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
        if seed is not None:
            body["seed"] = seed
        if logprobs:
            body["logprobs"] = True
        if top_logprobs is not None:
            body["top_logprobs"] = top_logprobs
        if prompt_logprobs is not None:
            body["prompt_logprobs"] = prompt_logprobs
        if return_token_ids:
            body["return_token_ids"] = True
        if tokens is not None:
            body["tokens"] = tokens
        self._apply_thinking_fields(body, enable_thinking)

        path = "/v1/chat/completions/tokens" if tokens is not None else "/v1/chat/completions"
        res = self.request_raw("POST", path, payload=body, timeout_s=timeout_s)
        if (
            res["status"] == 400
            and self.top_level_enable_thinking
            and "enable_thinking" in (res.get("text") or "")
            and "chat_template_kwargs" not in (res.get("text") or "")
        ):
            self.top_level_enable_thinking = False
            body.pop("enable_thinking", None)
            res = self.request_raw("POST", path, payload=body, timeout_s=timeout_s)
        return res

    def completion_nonstream(
        self,
        model: str,
        prompt: str,
        *,
        max_tokens: int = 32,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        logprobs: int | None = None,
        prompt_logprobs: int | None = None,
        return_token_ids: bool = False,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
        if seed is not None:
            body["seed"] = seed
        if logprobs is not None:
            body["logprobs"] = int(logprobs)
        if prompt_logprobs is not None:
            body["prompt_logprobs"] = int(prompt_logprobs)
        if return_token_ids:
            body["return_token_ids"] = True
        return self.request_raw("POST", "/v1/completions", payload=body, timeout_s=timeout_s)

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 1024,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        enable_thinking: bool | None = True,
        ignore_eos: bool | None = None,
        priority: int | None = None,
        session_id: str | None = None,
        seed: int | None = None,
        timeout_s: float | None = None,
        barrier: threading.Barrier | None = None,
    ) -> dict[str, Any]:
        """Execute streaming chat completion; omits sampling overrides when None to use model defaults."""
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
        if ignore_eos is not None:
            body["ignore_eos"] = ignore_eos
        if priority is not None:
            body["priority"] = int(priority)
        if session_id is not None:
            body["session_id"] = session_id
        if seed is not None:
            body["seed"] = seed
        self._apply_thinking_fields(body, enable_thinking)

        extra = {"Accept": "text/event-stream"}
        if session_id is not None:
            extra["X-Session-Id"] = session_id
        headers = self._headers(extra)
        payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")

        if barrier is not None:
            barrier.wait()

        conn = self.infer_ep.connect(self.timeout_s if timeout_s is None else timeout_s)
        t_start = time.perf_counter()
        t_first_choice: float | None = None
        t_first_tok: float | None = None
        t_prev_tok: float | None = None
        itl_samples_ms: list[float] = []
        chunks: list[tuple[float, int]] = []
        finish_reason: str | None = None
        usage: dict[str, Any] | None = None
        chunk_tokens = 0
        status = 0
        content_parts: list[str] = []
        reasoning_parts: list[str] = []

        try:
            conn.request("POST", self.infer_ep.full_path("/v1/chat/completions"), body=payload_bytes, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            if status != 200:
                raw = resp.read().decode("utf-8", errors="replace")
                if (
                    status == 400
                    and self.top_level_enable_thinking
                    and "enable_thinking" in raw
                    and "chat_template_kwargs" not in raw
                ):
                    conn.close()
                    self.top_level_enable_thinking = False
                    body.pop("enable_thinking", None)
                    return self.stream_chat(
                        model,
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        enable_thinking=enable_thinking,
                        ignore_eos=ignore_eos,
                        priority=priority,
                        session_id=session_id,
                        seed=seed,
                        timeout_s=timeout_s,
                        barrier=None,
                    )
                t_end = time.perf_counter()
                return {
                    "ok": False,
                    "status": status,
                    "cancelled": status == 499,
                    "error": raw,
                    "finish_reason": "cancelled" if status == 499 else None,
                    "pt": 0,
                    "ct": 0,
                    "cached": 0,
                    "reasoning_tokens": 0,
                    "ttft_ms": None,
                    "wall_s": t_end - t_start,
                    "pp_tps": 0.0,
                    "dec_tps": None,
                    "e2e_tps": 0.0,
                    "itl_ms": [],
                    "ans_text": "",
                    "think_text": "",
                    "think_chars": 0,
                    "ans_chars": 0,
                    "chunks": [],
                    "t0": t_start,
                    "t_first": t_end,
                    "t1": t_end,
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
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices:
                    if t_first_choice is None:
                        t_first_choice = now
                    ch = choices[0]
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch.get("finish_reason")
                    delta = ch.get("delta") or {}
                    c_piece = delta.get("content") or ""
                    r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    emitted_chars = len(c_piece) + len(r_piece)
                    if emitted_chars > 0:
                        chunk_tokens += 1
                        if t_first_tok is None:
                            t_first_tok = now
                        elif t_prev_tok is not None:
                            itl_samples_ms.append((now - t_prev_tok) * 1000.0)
                        t_prev_tok = now
                        chunks.append((now, emitted_chars))
                    if c_piece:
                        content_parts.append(c_piece)
                    if r_piece:
                        reasoning_parts.append(r_piece)

            t_end = time.perf_counter()
            wall_s = max(t_end - t_start, 1e-9)
            t_first = t_first_tok if t_first_tok is not None else (t_first_choice if t_first_choice is not None else t_end)
            ttft_s = max(t_first - t_start, 0.0)
            pt = int(usage.get("prompt_tokens", 0)) if usage else 0
            ct = int(usage.get("completion_tokens", 0)) if usage else chunk_tokens
            cached = 0
            reasoning_tokens = 0
            if usage:
                ptd = usage.get("prompt_tokens_details")
                if isinstance(ptd, dict) and "cached_tokens" in ptd:
                    cached = int(ptd["cached_tokens"])
                elif "cached_tokens" in usage:
                    cached = int(usage["cached_tokens"])
                ctd = usage.get("completion_tokens_details")
                if isinstance(ctd, dict) and "reasoning_tokens" in ctd:
                    reasoning_tokens = int(ctd["reasoning_tokens"])

            gen_s = max(1e-6, t_end - t_first)
            if len(chunks) <= 1 or ct < 2 or gen_s < 0.0005:
                dec_tps: float | None = None
            else:
                dec_tps = (ct - 1) / gen_s
            uncached_pt = (pt - cached) if pt > cached else pt
            pp_tps = uncached_pt / max(1e-6, ttft_s) if pt > 0 else 0.0
            e2e_tps = ct / wall_s if ct > 0 else 0.0

            ans_str = "".join(content_parts)
            think_str = "".join(reasoning_parts)
            if not think_str and "<think>" in ans_str and "</think>" in ans_str:
                m = re.match(r"^\s*<think>(.*?)</think>\s*(.*)$", ans_str, flags=re.DOTALL)
                if m:
                    think_str = m.group(1)
                    ans_str = m.group(2)

            return {
                "ok": finish_reason != "cancelled",
                "status": status,
                "cancelled": finish_reason == "cancelled",
                "finish_reason": finish_reason,
                "pt": pt,
                "ct": ct,
                "cached": cached,
                "reasoning_tokens": reasoning_tokens,
                "ttft_ms": round(ttft_s * 1000.0, 2),
                "wall_s": round(wall_s, 4),
                "pp_tps": round(pp_tps, 1),
                "dec_tps": round(dec_tps, 2) if dec_tps is not None else None,
                "e2e_tps": round(e2e_tps, 2),
                "itl_ms": itl_samples_ms,
                "ans_text": ans_str,
                "think_text": think_str,
                "think_chars": len(think_str),
                "ans_chars": len(ans_str),
                "chunks": chunks,
                "t0": t_start,
                "t_first": t_first,
                "t1": t_end,
            }
        except Exception as exc:
            t_end = time.perf_counter()
            return {
                "ok": False,
                "status": status,
                "cancelled": False,
                "error": repr(exc),
                "finish_reason": finish_reason,
                "pt": 0,
                "ct": chunk_tokens,
                "cached": 0,
                "reasoning_tokens": 0,
                "ttft_ms": None,
                "wall_s": round(t_end - t_start, 4),
                "pp_tps": 0.0,
                "dec_tps": None,
                "e2e_tps": 0.0,
                "itl_ms": itl_samples_ms,
                "ans_text": "".join(content_parts),
                "think_text": "".join(reasoning_parts),
                "think_chars": 0,
                "ans_chars": 0,
                "chunks": chunks,
                "t0": t_start,
                "t_first": t_end,
                "t1": t_end,
            }
        finally:
            conn.close()


class VramTelemetrySampler:
    """Background sampler polling /v1/control/telemetry during heavy/concurrent tests."""

    def __init__(self, client: MatrixClient, interval_s: float = 0.2) -> None:
        self.client = client
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []

    def start(self) -> None:
        if not self.client.control_available:
            return
        self._stop.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            tel = self.client.get_telemetry()
            if tel:
                self.samples.append(
                    {
                        "ts": time.perf_counter(),
                        "vram_free_bytes": int(tel.get("vram_free_bytes") or 0),
                        "vram_total_bytes": int(tel.get("vram_total_bytes") or 0),
                        "kv_used_tokens": int(tel.get("kv_used_tokens") or 0),
                        "active_lanes": int(tel.get("active_lanes") or 0),
                        "queued_requests": int(tel.get("queued_requests") or 0),
                        "mapped_slot_vram_bytes": int(tel.get("mapped_slot_vram_bytes") or 0),
                    }
                )
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if not self.samples:
            return {"sample_count": 0}
        free_b = [s["vram_free_bytes"] for s in self.samples]
        return {
            "sample_count": len(self.samples),
            "min_vram_free_bytes": min(free_b),
            "min_vram_free_mib": round(min(free_b) / (1024.0 * 1024.0), 2),
            "max_active_lanes": max(s["active_lanes"] for s in self.samples),
            "max_queued_requests": max(s["queued_requests"] for s in self.samples),
            "max_kv_used_tokens": max(s["kv_used_tokens"] for s in self.samples),
        }


# ---------------------------------------------------------------------------
# Stats & Synthetic Code/Doc Generators + Token-Length Calibration
# ---------------------------------------------------------------------------


def median_val(vals: list[float]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return float(statistics.median(clean)) if clean else None


def percentile_val(vals: list[float], pct: float) -> float | None:
    clean = sorted(float(v) for v in vals if v is not None)
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    rank = (pct / 100.0) * (len(clean) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return clean[lo]
    frac = rank - lo
    return clean[lo] * (1.0 - frac) + clean[hi] * frac


def steady_overlap_tps(lanes: list[dict[str, Any]]) -> tuple[float | None, float]:
    """Strict all-lanes-active overlap steady-state decode throughput."""
    if not lanes:
        return None, 0.0
    w_start = max(r["t_first"] for r in lanes)
    w_end = min(r["t1"] for r in lanes)
    dur = w_end - w_start
    if dur <= 0.02:
        return None, max(0.0, dur)
    tok_in_window = 0.0
    for r in lanes:
        chunks = r.get("chunks") or []
        tot_chars = sum(ch[1] for ch in chunks)
        if tot_chars <= 0 or r.get("ct", 0) <= 0:
            continue
        tok_per_char = r["ct"] / tot_chars
        for ts, clen in chunks[1:]:
            if w_start < ts <= w_end:
                tok_in_window += clen * tok_per_char
    return tok_in_window / dur, dur


def repetition_ratio(text: str, n: int = 6) -> float:
    words = re.findall(r"\S+", text.lower())
    if len(words) < n * 2:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return round(1.0 - (len(set(grams)) / len(grams)), 4)


def make_python_modules_text(
    n_mods: int,
    seed_tag: str,
    *,
    sentinel_frac: float = 0.60,
    extra_needle_frac: float | None = None,
    question: str = "",
) -> dict[str, Any]:
    """Generate deterministic multi-module Python source with optional embedded needles."""
    n_mods = max(2, int(n_mods))
    sentinel_idx = max(0, min(n_mods - 1, int(n_mods * sentinel_frac)))
    sentinel = hashlib.sha256(f"{seed_tag}:sentinel".encode("utf-8")).hexdigest()[:10].upper()
    extra_idx = (
        max(0, min(n_mods - 1, int(n_mods * extra_needle_frac)))
        if extra_needle_frac is not None
        else -1
    )
    extra_code = 100 + (sum(ord(c) for c in seed_tag) % 800)

    parts = [f"# Snapshot {seed_tag} | modules={n_mods}\n\n"]
    for i in range(n_mods):
        h = hashlib.md5(f"{seed_tag}:{i}".encode("utf-8")).hexdigest()[:6]
        kind = i % 6
        marker = f'    AUDIT_SENTINEL = "{sentinel}"\n' if i == sentinel_idx else ""
        extra = f"    SECONDARY_QUOTA = {extra_code}\n" if i == extra_idx else ""
        if kind == 0:
            cap = 64 + (i * 13) % 192
            parts.append(
                f"class TokenBucketLimiter_{i:05d}:\n"
                f'    """Rate limiter shard {h} ({seed_tag})."""\n'
                f"{marker}{extra}"
                f"    def __init__(self, cap: int = {cap}, rate: float = {1.5 + (i % 9) * 0.4:.2f}):\n"
                f"        self.cap, self.rate, self.tokens = cap, rate, float(cap)\n"
                f"    def allow(self, cost: int, dt: float) -> bool:\n"
                f"        self.tokens = min(self.cap, self.tokens + dt * self.rate)\n"
                f"        if self.tokens < cost:\n"
                f"            return False\n"
                f"        self.tokens -= cost\n"
                f"        return True\n\n"
            )
        elif kind == 1:
            ttl = 30 + (i * 7) % 300
            parts.append(
                f"class EphemeralCacheShard_{i:05d}:\n"
                f'    """TTL eviction shard {h} ({seed_tag})."""\n'
                f"{marker}{extra}"
                f"    def __init__(self, ttl_s: int = {ttl}, max_entries: int = {256 + (i % 128)}):\n"
                f"        self.ttl_s, self.max_entries, self.entries = ttl_s, max_entries, {{}}\n"
                f"    def lookup(self, key: str, now_s: float):\n"
                f"        item = self.entries.get(key)\n"
                f"        if item is None or now_s - item[1] > self.ttl_s:\n"
                f"            self.entries.pop(key, None)\n"
                f"            return None\n"
                f"        return item[0]\n\n"
            )
        elif kind == 2:
            qmax = 16 + (i * 5) % 96
            parts.append(
                f"class DispatchQueue_{i:05d}:\n"
                f'    """Bounded queue {h} ({seed_tag})."""\n'
                f"{marker}{extra}"
                f"    def __init__(self, max_inflight: int = {qmax}, bias: int = {1 + (i % 7)}):\n"
                f"        self.max_inflight, self.bias, self.queue = max_inflight, bias, []\n"
                f"    def enqueue(self, job_id: str, weight: int) -> bool:\n"
                f"        if len(self.queue) >= self.max_inflight:\n"
                f"            return False\n"
                f"        self.queue.append((weight + self.bias, job_id))\n"
                f"        return True\n\n"
            )
        elif kind == 3:
            hdr = 8 + (i % 5) * 4
            parts.append(
                f"class FrameCodec_{i:05d}:\n"
                f'    """Binary frame parser {h} ({seed_tag})."""\n'
                f"{marker}{extra}"
                f"    HEADER_BYTES = {hdr}\n"
                f"    def __init__(self, max_payload: int = {4096 + (i % 8) * 1024}):\n"
                f"        self.max_payload = max_payload\n"
                f"    def validate(self, raw_len: int) -> int:\n"
                f"        payload = raw_len - self.HEADER_BYTES\n"
                f"        return -1 if (payload < 0 or payload > self.max_payload) else payload\n\n"
            )
        elif kind == 4:
            win = 10 + (i % 15) * 5
            parts.append(
                f"class MetricWindow_{i:05d}:\n"
                f'    """Telemetry window {h} ({seed_tag})."""\n'
                f"{marker}{extra}"
                f"    def __init__(self, span_s: int = {win}, ratio: float = {0.70 + (i % 5) * 0.05:.2f}):\n"
                f"        self.span_s, self.ratio = span_s, ratio\n"
                f"    def breach(self, errors: int, total: int) -> bool:\n"
                f"        return total > 0 and (errors / total) >= self.ratio\n\n"
            )
        else:
            lim = 50 + (i * 11) % 200
            parts.append(
                f"class QueryGuard_{i:05d}:\n"
                f'    """Pagination guard {h} ({seed_tag})."""\n'
                f"{marker}{extra}"
                f"    def __init__(self, default_lim: int = {lim}, hard_cap: int = {lim * 4}):\n"
                f"        self.default_lim, self.hard_cap = default_lim, hard_cap\n"
                f"    def clamp(self, req: int) -> int:\n"
                f"        return self.default_lim if req <= 0 else min(req, self.hard_cap)\n\n"
            )

    if question:
        parts.append(question)
    return {
        "text": "".join(parts),
        "sentinel": sentinel,
        "extra_code": extra_code,
        "max_idx": n_mods - 1,
        "n_mods": n_mods,
    }


class TokenCalibrator:
    """Calibrate exact module counts for target token depths without external fixtures."""

    def __init__(self, client: MatrixClient, model: str) -> None:
        self.client = client
        self.model = model
        self._slope: float | None = None
        self._intercept: float | None = None

    def _measure_prompt(self, text: str) -> int:
        tok = self.client.tokenize(self.model, [{"role": "user", "content": text}])
        if tok is not None:
            return tok
        res = self.client.chat_nonstream(
            self.model,
            [{"role": "user", "content": text}],
            max_tokens=1,
            temperature=0.0,
            enable_thinking=False,
            timeout_s=60.0,
        )
        if res["status"] == 200 and isinstance(res.get("json"), dict):
            usage = res["json"].get("usage") or {}
            if "prompt_tokens" in usage:
                return int(usage["prompt_tokens"])
        # Last-resort conservative heuristic (~125 tokens/module)
        return max(1, len(text) // 4)

    def ensure_calibrated(self, question_sample: str) -> None:
        if self._slope is not None:
            return
        d2 = make_python_modules_text(4, "calib_4", question=question_sample)["text"]
        d20 = make_python_modules_text(24, "calib_24", question=question_sample)["text"]
        t4 = self._measure_prompt(d2)
        t24 = self._measure_prompt(d20)
        slope = max(40.0, (t24 - t4) / 20.0)
        intercept = t4 - slope * 4.0
        self._slope = slope
        self._intercept = intercept

    def build_target_codebase(
        self,
        target_tokens: int,
        seed_tag: str,
        *,
        question: str,
        sentinel_frac: float = 0.60,
        extra_needle_frac: float | None = None,
    ) -> dict[str, Any]:
        self.ensure_calibrated(question)
        assert self._slope is not None and self._intercept is not None
        est_mods = max(2, int(round((target_tokens - self._intercept) / self._slope)))
        built = make_python_modules_text(
            est_mods,
            seed_tag,
            sentinel_frac=sentinel_frac,
            extra_needle_frac=extra_needle_frac,
            question=question,
        )
        # If /tokenize is available, do one fast refinement to hit target within +-0.5%.
        tok = self.client.tokenize(self.model, [{"role": "user", "content": built["text"]}])
        if tok is not None and abs(tok - target_tokens) > max(64, int(target_tokens * 0.005)):
            refined_mods = max(2, int(round(est_mods * (target_tokens / max(1, tok)))))
            built = make_python_modules_text(
                refined_mods,
                seed_tag,
                sentinel_frac=sentinel_frac,
                extra_needle_frac=extra_needle_frac,
                question=question,
            )
            tok = self.client.tokenize(self.model, [{"role": "user", "content": built["text"]}])
        built["estimated_tokens"] = tok if tok is not None else int(self._intercept + self._slope * built["n_mods"])
        return built


# ---------------------------------------------------------------------------
# Module 1: KLD Numerical Fidelity & Deterministic Prefix-Cache Gate (`kld`)
# ---------------------------------------------------------------------------


def _token_key_from_chat_entry(entry: dict[str, Any]) -> str:
    b = entry.get("bytes")
    if isinstance(b, list) and all(isinstance(x, int) for x in b):
        return "hex:" + bytes(x & 0xFF for x in b).hex()
    return "tok:" + str(entry.get("token", ""))


def _extract_chat_logprob_steps(choice: dict[str, Any]) -> list[dict[str, Any]]:
    content_lps = (choice.get("logprobs") or {}).get("content") or []
    token_ids = choice.get("token_ids") or []
    steps: list[dict[str, Any]] = []
    for idx, item in enumerate(content_lps):
        top_list = item.get("top_logprobs") or []
        top_map: dict[str, float] = {}
        top_ranked: list[dict[str, Any]] = []
        for cand in top_list:
            key = _token_key_from_chat_entry(cand)
            lp = float(cand["logprob"])
            if key not in top_map or lp > top_map[key]:
                top_map[key] = lp
            top_ranked.append(
                {
                    "key": key,
                    "token": cand.get("token", ""),
                    "bytes": cand.get("bytes"),
                    "logprob": lp,
                }
            )
        chosen_key = _token_key_from_chat_entry(item)
        chosen_lp = float(item["logprob"])
        if chosen_key not in top_map:
            top_map[chosen_key] = chosen_lp
        steps.append(
            {
                "step": idx,
                "token_id": int(token_ids[idx]) if idx < len(token_ids) else None,
                "chosen_key": chosen_key,
                "chosen_token": item.get("token", ""),
                "chosen_bytes": item.get("bytes"),
                "chosen_logprob": chosen_lp,
                "top_logprobs": top_ranked,
                "dist_logprobs": top_map,
            }
        )
    return steps


def _extract_completion_logprob_steps(choice: dict[str, Any]) -> list[dict[str, Any]]:
    lp_obj = choice.get("logprobs") or {}
    tokens = lp_obj.get("tokens") or []
    tok_lps = lp_obj.get("token_logprobs") or []
    top_list = lp_obj.get("top_logprobs") or []
    token_ids = choice.get("token_ids") or []
    steps: list[dict[str, Any]] = []
    for idx in range(min(len(tokens), len(tok_lps))):
        chosen_tok = str(tokens[idx])
        chosen_key = "tok:" + chosen_tok
        chosen_lp = float(tok_lps[idx]) if tok_lps[idx] is not None else -100.0
        raw_top = top_list[idx] if idx < len(top_list) and isinstance(top_list[idx], dict) else {}
        top_ranked: list[dict[str, Any]] = []
        top_map: dict[str, float] = {}
        for tok_str, lp_val in sorted(raw_top.items(), key=lambda kv: float(kv[1]), reverse=True):
            k = "tok:" + str(tok_str)
            lp = float(lp_val)
            top_map[k] = lp
            top_ranked.append({"key": k, "token": str(tok_str), "bytes": None, "logprob": lp})
        if chosen_key not in top_map:
            top_map[chosen_key] = chosen_lp
        steps.append(
            {
                "step": idx,
                "token_id": int(token_ids[idx]) if idx < len(token_ids) else None,
                "chosen_key": chosen_key,
                "chosen_token": chosen_tok,
                "chosen_bytes": None,
                "chosen_logprob": chosen_lp,
                "top_logprobs": top_ranked,
                "dist_logprobs": top_map,
            }
        )
    return steps


def compute_step_kld(p_logprobs: dict[str, float], q_logprobs: dict[str, float]) -> dict[str, Any]:
    """Compute bounded tail-smoothed KL(P || Q), symmetric JSD, Top-1 match, and Top-5 coverage."""
    p_probs = {k: math.exp(min(0.0, float(v))) for k, v in p_logprobs.items() if math.isfinite(float(v))}
    q_probs = {k: math.exp(min(0.0, float(v))) for k, v in q_logprobs.items() if math.isfinite(float(v))}
    if not p_probs or not q_probs:
        return {"valid": False, "kl": None, "jsd": None, "top1_match": False, "top5_coverage": 0.0}

    p_sum = sum(p_probs.values())
    q_sum = sum(q_probs.values())
    p_tail = max(1e-10, 1.0 - p_sum) if p_sum < 1.0 else 1e-10
    q_tail = max(1e-10, 1.0 - q_sum) if q_sum < 1.0 else 1e-10

    p_sorted = sorted(p_probs.items(), key=lambda kv: kv[1], reverse=True)
    q_sorted = sorted(q_probs.items(), key=lambda kv: kv[1], reverse=True)
    p_top1 = p_sorted[0][0]
    q_top1 = q_sorted[0][0]
    p_top5 = {k for k, _ in p_sorted[:5]}
    q_top5 = {k for k, _ in q_sorted[:5]}
    top5_cov = len(p_top5 & q_top5) / max(1, len(p_top5))

    union_keys = set(p_probs.keys()) | set(q_probs.keys())
    missing_in_p = [k for k in union_keys if k not in p_probs]
    missing_in_q = [k for k in union_keys if k not in q_probs]
    p_min = min(p_probs.values())
    q_min = min(q_probs.values())
    p_fill = max(1e-9, min(p_min, p_tail / max(1, len(missing_in_p) + 1)))
    q_fill = max(1e-9, min(q_min, q_tail / max(1, len(missing_in_q) + 1)))

    vec_p: list[float] = []
    vec_q: list[float] = []
    for k in union_keys:
        vec_p.append(p_probs.get(k, p_fill))
        vec_q.append(q_probs.get(k, q_fill))
    p_other = max(1e-10, p_tail - len(missing_in_p) * p_fill)
    q_other = max(1e-10, q_tail - len(missing_in_q) * q_fill)
    vec_p.append(p_other)
    vec_q.append(q_other)

    norm_p = sum(vec_p)
    norm_q = sum(vec_q)
    vec_p = [max(1e-12, v / norm_p) for v in vec_p]
    vec_q = [max(1e-12, v / norm_q) for v in vec_q]

    kl = sum(p * math.log(p / q) for p, q in zip(vec_p, vec_q))
    vec_m = [0.5 * (p + q) for p, q in zip(vec_p, vec_q)]
    jsd = 0.5 * sum(p * math.log(p / m) for p, m in zip(vec_p, vec_m)) + 0.5 * sum(
        q * math.log(q / m) for q, m in zip(vec_q, vec_m)
    )
    return {
        "valid": True,
        "kl": max(0.0, kl),
        "jsd": max(0.0, jsd),
        "top1_match": p_top1 == q_top1,
        "top1_in_cand_top5": p_top1 in q_top5,
        "top5_coverage": top5_cov,
    }


def probe_logprobs_capabilities(client: MatrixClient, model: str) -> dict[str, Any]:
    """Probe /v1/chat/completions and /v1/completions logprobs/top_logprobs support."""
    caps: dict[str, Any] = {
        "chat_completions_logprobs": False,
        "chat_top_logprobs_count": 0,
        "chat_return_token_ids": False,
        "chat_prompt_logprobs": False,
        "completions_logprobs": False,
        "completions_top_logprobs_count": 0,
        "tokens_endpoint": False,
        "selected_endpoint": None,
    }

    r_chat = client.chat_nonstream(
        model,
        [{"role": "user", "content": "Say OK"}],
        max_tokens=4,
        temperature=0.0,
        enable_thinking=False,
        logprobs=True,
        top_logprobs=20,
        return_token_ids=True,
        prompt_logprobs=20,
        timeout_s=60.0,
    )
    if r_chat["status"] != 200:
        # Retry without prompt_logprobs / return_token_ids for standard OpenAI/vLLM compatibility.
        r_chat = client.chat_nonstream(
            model,
            [{"role": "user", "content": "Say OK"}],
            max_tokens=4,
            temperature=0.0,
            enable_thinking=False,
            logprobs=True,
            top_logprobs=20,
            timeout_s=60.0,
        )
    if r_chat["status"] == 200 and isinstance(r_chat.get("json"), dict):
        j = r_chat["json"]
        ch0 = (j.get("choices") or [{}])[0]
        steps = _extract_chat_logprob_steps(ch0)
        if steps:
            caps["chat_completions_logprobs"] = True
            caps["chat_top_logprobs_count"] = max(len(s["top_logprobs"]) for s in steps)
        caps["chat_return_token_ids"] = bool(ch0.get("token_ids")) and bool(j.get("prompt_token_ids"))
        caps["chat_prompt_logprobs"] = bool(j.get("prompt_logprobs"))

    r_cmpl = client.completion_nonstream(
        model,
        "The capital of France is",
        max_tokens=4,
        temperature=0.0,
        logprobs=20,
        return_token_ids=True,
        timeout_s=60.0,
    )
    if r_cmpl["status"] != 200:
        r_cmpl = client.completion_nonstream(
            model,
            "The capital of France is",
            max_tokens=4,
            temperature=0.0,
            logprobs=20,
            timeout_s=60.0,
        )
    if r_cmpl["status"] == 200 and isinstance(r_cmpl.get("json"), dict):
        ch0 = (r_cmpl["json"].get("choices") or [{}])[0]
        steps = _extract_completion_logprob_steps(ch0)
        if steps:
            caps["completions_logprobs"] = True
            caps["completions_top_logprobs_count"] = max(len(s["top_logprobs"]) for s in steps)

    # Probe /v1/chat/completions/tokens for exact teacher-forced KLD alignment.
    if caps["chat_return_token_ids"]:
        pt_ids = ((r_chat.get("json") or {}).get("prompt_token_ids") or [])[:8]
        if pt_ids:
            r_tok = client.chat_nonstream(
                model,
                [{"role": "user", "content": "x"}],
                tokens=pt_ids,
                max_tokens=1,
                temperature=0.0,
                enable_thinking=None,
                logprobs=True,
                top_logprobs=20,
                timeout_s=30.0,
            )
            caps["tokens_endpoint"] = r_tok["status"] == 200
            client.tokens_endpoint_available = caps["tokens_endpoint"]

    if caps["chat_completions_logprobs"]:
        caps["selected_endpoint"] = "chat_completions"
    elif caps["completions_logprobs"]:
        caps["selected_endpoint"] = "completions"
    return caps


def build_kld_probes(calibrator: TokenCalibrator, nonce: str) -> list[dict[str, Any]]:
    """Build 12 diverse self-contained KLD probes across Chinese, English, Python, edge numerics, and 8K prefixes."""
    code_8k = calibrator.build_target_codebase(
        8192,
        f"kld-8k-code-{nonce}",
        question=(
            "Based strictly on the Python modules above, state the exact AUDIT_SENTINEL string "
            "and summarize the rate-limiter clamp logic in two concise sentences."
        ),
        sentinel_frac=0.58,
    )["text"]

    doc_blocks = []
    for i in range(62):
        doc_blocks.append(
            f"Section {i:02d} — Elastic Tiered KV Architecture (Node Shard {i % 8}):\n"
            f"在单卡 32GB 显存与 96GB DDR5 协同推理拓扑中，第 {i} 号流水线分片负责管理 64-token NVFP4 页表、"
            f"Gated DeltaNet 线性循环状态检查点以及异步 PCIe H2D/D2H 预取队列。当活跃并发路数达到 C={4 + (i % 28)} 时，"
            f"调度器按 priority 降序与 arrival_seq 升序裁决准入，确保高优交互请求延迟稳定。\n"
            f"Invariant {i:02d}: page_bytes=399360, linear_layers=30, full_attn_layers=10, "
            f"checksum_tag=0x{(i * 2654435761) & 0xFFFFFFFF:08x}.\n\n"
        )
    doc_8k_raw = "".join(doc_blocks) + (
        "请根据上文第 37 节（Section 37）的记录，准确写出 checksum_tag 的十六进制数值，"
        "并用两句话解释为何线性循环状态占用不会随上下文长度线性膨胀。"
    )
    tok_8k_doc = calibrator.client.tokenize(calibrator.model, [{"role": "user", "content": doc_8k_raw}])
    if tok_8k_doc is not None and tok_8k_doc < 7600:
        extra_needed = max(5, int((8192 - tok_8k_doc) / max(1, tok_8k_doc / 62)))
        extra_blocks = [
            f"Section {62 + j:02d} — Extended Telemetry Audit:\n"
            f"第 {62 + j} 号补充审计段记录了 NVMe 校验页对齐与双缓冲 DMA 传输指标，"
            f"checksum_tag=0x{((62 + j) * 2654435761) & 0xFFFFFFFF:08x}.\n\n"
            for j in range(extra_needed)
        ]
        doc_8k = "".join(doc_blocks + extra_blocks) + (
            "请根据上文第 37 节（Section 37）的记录，准确写出 checksum_tag 的十六进制数值，"
            "并用两句话解释为何线性循环状态占用不会随上下文长度线性膨胀。"
        )
    else:
        doc_8k = doc_8k_raw

    return [
        {
            "id": "kld_01_zh_causal",
            "category": "zh_prose",
            "prompt": "请用严谨简练的中文解释：为什么量子纠缠本身无法实现超光速经典信息传递？",
        },
        {
            "id": "kld_02_zh_idiom_precision",
            "category": "zh_prose",
            "prompt": "请对比“南辕北辙”与“缘木求鱼”在逻辑谬误结构上的核心区别，并各举一个现代工程管理中的实例。",
        },
        {
            "id": "kld_03_zh_raft_consensus",
            "category": "zh_systems",
            "prompt": "简述 Raft 共识算法中 Leader Completeness 属性如何通过选举限制（比较任期与日志索引）来保证已提交日志永不丢失。",
        },
        {
            "id": "kld_04_en_tlb_rcu",
            "category": "en_systems",
            "prompt": "Explain concisely why cross-core TLB shootdowns cause tail latency spikes in Linux and how RCU read-side critical sections avoid reader-side locks.",
        },
        {
            "id": "kld_05_en_bayes_math",
            "category": "en_math",
            "prompt": "A diagnostic test has 99% sensitivity and 98% specificity for a disease with 0.5% prevalence. Compute the exact posterior probability P(disease | positive) to four decimal places.",
        },
        {
            "id": "kld_06_en_structured_json",
            "category": "en_format",
            "prompt": 'Output a valid minified JSON object with exact keys "status", "bits", and "quant" describing NVFP4 block-scaled quantization.',
        },
        {
            "id": "kld_07_py_token_bucket",
            "category": "python_code",
            "prompt": "Write a concise Python 3.11 thread-safe TokenBucket class using time.monotonic() and threading.Lock with a consume(tokens: float) -> bool method.",
        },
        {
            "id": "kld_08_py_async_closure",
            "category": "python_code",
            "prompt": "Write a Python asyncio helper gather_bounded(coros, limit: int) that bounds concurrency with asyncio.Semaphore and preserves input order.",
        },
        {
            "id": "kld_09_num_ieee754_edge",
            "category": "numerical_boundary",
            "prompt": "State exact IEEE-754 binary64 hex representation of -0.0, smallest positive subnormal 2^-1074, and explain why 0.1 + 0.2 != 0.3 at bit precision level.",
        },
        {
            "id": "kld_10_num_entropy_tail",
            "category": "numerical_boundary",
            "prompt": "Given SHA-256 initial hash constants H0=0x6a09e667, H1=0xbb67ae85, continue H2 through H7 in exact lowercase hex and verify which prime square roots they derive from.",
        },
        {
            "id": "kld_11_long_8k_code",
            "category": "long_8k_prefix",
            "prompt": code_8k,
        },
        {
            "id": "kld_12_long_8k_zh_doc",
            "category": "long_8k_prefix",
            "prompt": doc_8k,
        },
    ]


def _query_probe_logprobs(
    client: MatrixClient,
    model: str,
    prompt: str,
    endpoint_mode: str,
    use_token_ids: bool,
    *,
    max_tokens: int = 32,
) -> dict[str, Any]:
    if endpoint_mode == "chat_completions":
        res = client.chat_nonstream(
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
            seed=42,
            enable_thinking=True,
            logprobs=True,
            top_logprobs=20,
            return_token_ids=use_token_ids,
            timeout_s=180.0,
        )
        if res["status"] != 200 and use_token_ids:
            res = client.chat_nonstream(
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                seed=42,
                enable_thinking=True,
                logprobs=True,
                top_logprobs=20,
                return_token_ids=False,
                timeout_s=180.0,
            )
        if res["status"] != 200 or not isinstance(res.get("json"), dict):
            return {"ok": False, "status": res["status"], "error": res.get("text", "")[:300]}
        j = res["json"]
        ch0 = (j.get("choices") or [{}])[0]
        msg = ch0.get("message") or {}
        steps = _extract_chat_logprob_steps(ch0)
        return {
            "ok": bool(steps),
            "usage": j.get("usage") or {},
            "prompt_token_ids": j.get("prompt_token_ids") or [],
            "completion_token_ids": ch0.get("token_ids") or [],
            "content": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "steps": steps,
        }

    res = client.completion_nonstream(
        model,
        prompt,
        max_tokens=max_tokens,
        temperature=0.0,
        seed=42,
        logprobs=20,
        return_token_ids=use_token_ids,
        timeout_s=180.0,
    )
    if res["status"] != 200 or not isinstance(res.get("json"), dict):
        return {"ok": False, "status": res["status"], "error": res.get("text", "")[:300]}
    j = res["json"]
    ch0 = (j.get("choices") or [{}])[0]
    steps = _extract_completion_logprob_steps(ch0)
    return {
        "ok": bool(steps),
        "usage": j.get("usage") or {},
        "prompt_token_ids": j.get("prompt_token_ids") or [],
        "completion_token_ids": ch0.get("token_ids") or [],
        "content": ch0.get("text") or "",
        "reasoning_content": "",
        "steps": steps,
    }


def _run_prefix_cache_determinism(
    client: MatrixClient,
    model: str,
    calibrator: TokenCalibrator,
    nonce: str,
    use_token_ids: bool,
) -> dict[str, Any]:
    """Run 5 rounds (1 cold after clear + 4 warm) at T=0.0 and assert 100% SHA-256 hash consistency."""
    print("  [kld] Running 5-round T=0.0 cold/warm prefix-cache greedy hash gate...", flush=True)
    probe = calibrator.build_target_codebase(
        2048,
        f"det-gate-{nonce}",
        question=(
            "Based strictly on the repository snapshot above, quote AUDIT_SENTINEL and list "
            "three boundary checks in numbered points."
        ),
        sentinel_frac=0.55,
    )["text"]

    client.clear_prefix_cache("all")
    rounds: list[dict[str, Any]] = []
    for r_idx in range(5):
        res = client.chat_nonstream(
            model,
            [{"role": "user", "content": probe}],
            max_tokens=192,
            temperature=0.0,
            seed=42,
            enable_thinking=True,
            return_token_ids=use_token_ids,
            timeout_s=120.0,
        )
        if res["status"] != 200 or not isinstance(res.get("json"), dict):
            rounds.append({"round": r_idx, "ok": False, "status": res["status"], "hash": None})
            continue
        j = res["json"]
        ch0 = (j.get("choices") or [{}])[0]
        msg = ch0.get("message") or {}
        usage = j.get("usage") or {}
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        pt = int(usage.get("prompt_tokens", 0))
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        tids = ch0.get("token_ids") or []
        canonical = json.dumps(
            {"tids": tids, "reasoning": reasoning, "content": content},
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        text_digest = hashlib.sha256((reasoning + "\n---\n" + content).encode("utf-8")).hexdigest()
        rounds.append(
            {
                "round": r_idx,
                "mode": "cold" if r_idx == 0 else "warm",
                "ok": True,
                "pt": pt,
                "ct": ct,
                "cached_tokens": cached,
                "hash": digest,
                "text_hash": text_digest,
            }
        )

    all_ok = len(rounds) == 5 and all(r.get("ok") for r in rounds)
    unique_hashes = {r["hash"] for r in rounds if r.get("hash")}
    unique_text_hashes = {r["text_hash"] for r in rounds if r.get("text_hash")}
    cold_zero = rounds[0].get("cached_tokens", -1) == 0 if rounds and rounds[0].get("ok") else False
    warm_hits = sum(1 for r in rounds[1:] if r.get("cached_tokens", 0) > 0)
    hash_100pct = all_ok and len(unique_hashes) == 1 and len(unique_text_hashes) == 1
    return {
        "ok": hash_100pct and (not client.control_available or cold_zero),
        "hash_100pct_consistent": hash_100pct,
        "unique_hash_count": len(unique_hashes),
        "canonical_sha256": next(iter(unique_hashes), None),
        "cold_cached_zero": cold_zero,
        "warm_cache_hit_rounds": warm_hits,
        "rounds": rounds,
    }


def run_kld_suite(
    client: MatrixClient,
    model: str,
    calibrator: TokenCalibrator,
    nonce: str,
    *,
    golden_out: str = "",
    golden_in: str = "",
    kld_max_mean: float = 0.05,
    kld_min_top1: float = 0.85,
) -> dict[str, Any]:
    """Run KLD numerical parity gate + 5-round greedy cold/warm determinism check."""
    print("\n=== [Suite 1: kld] Numerical Fidelity, Logprobs Capability & 5-Round Determinism Gate ===", flush=True)
    caps = probe_logprobs_capabilities(client, model)
    endpoint = caps["selected_endpoint"]
    if endpoint is None:
        raise RuntimeError(f"Server {client.infer_ep.base_url} supports neither chat nor completions logprobs=20")

    probes = build_kld_probes(calibrator, nonce)
    golden_data: dict[str, Any] | None = None
    if golden_in:
        golden_data = json.loads(Path(golden_in).read_text(encoding="utf-8"))

    # If golden_in carries the exact probe prompts, reuse them verbatim so prompt tokens match 100%.
    golden_by_id: dict[str, dict[str, Any]] = {}
    if golden_data and isinstance(golden_data.get("probes"), list):
        for gp in golden_data["probes"]:
            golden_by_id[gp["id"]] = gp

    probe_records: list[dict[str, Any]] = []
    all_step_kls: list[float] = []
    all_step_jsds: list[float] = []
    all_top1_matches: list[bool] = []
    all_top5_covs: list[float] = []
    all_free_top1_matches: list[bool] = []
    api_valid_all = True

    for p in probes:
        pid = p["id"]
        prompt_text = golden_by_id[pid]["prompt"] if pid in golden_by_id else p["prompt"]
        res = _query_probe_logprobs(
            client,
            model,
            prompt_text,
            endpoint,
            caps["chat_return_token_ids"] if endpoint == "chat_completions" else False,
            max_tokens=32,
        )
        if not res["ok"]:
            api_valid_all = False
            probe_records.append({"id": pid, "category": p["category"], "ok": False, "error": res.get("error")})
            print(f"  {pid:28s} | FAIL ({res.get('error')})", flush=True)
            continue

        steps = res["steps"]
        finite_ok = all(
            math.isfinite(s["chosen_logprob"])
            and s["chosen_logprob"] <= 0.01
            and len(s["top_logprobs"]) > 0
            and all(math.isfinite(c["logprob"]) and c["logprob"] <= 0.01 for c in s["top_logprobs"])
            for s in steps
        )
        if not finite_ok:
            api_valid_all = False

        mean_nll = -statistics.fmean(s["chosen_logprob"] for s in steps)
        rec: dict[str, Any] = {
            "id": pid,
            "category": p["category"],
            "ok": finite_ok,
            "prompt": prompt_text,
            "prompt_tokens": int((res.get("usage") or {}).get("prompt_tokens", 0)),
            "completion_tokens": int((res.get("usage") or {}).get("completion_tokens", 0)),
            "mean_nll": round(mean_nll, 5),
            "top_k_returned": max(len(s["top_logprobs"]) for s in steps),
            "prompt_token_ids": res["prompt_token_ids"],
            "completion_token_ids": res["completion_token_ids"],
            "content": res["content"],
            "reasoning_content": res["reasoning_content"],
            "steps": steps,
        }

        if pid in golden_by_id:
            g_steps = golden_by_id[pid]["steps"]
            n_cmp = min(len(steps), len(g_steps))
            # Free-rollout common prefix + teacher-forced continuation if token_ids & /tokens work
            lcp = 0
            for idx in range(n_cmp):
                if steps[idx]["chosen_key"] == g_steps[idx]["chosen_key"]:
                    lcp += 1
                else:
                    break
            for idx in range(n_cmp):
                all_free_top1_matches.append(steps[idx]["chosen_key"] == g_steps[idx]["chosen_key"])

            aligned_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = [
                (g_steps[idx], steps[idx]) for idx in range(min(n_cmp, lcp + 1))
            ]

            # If greedy rollout diverged early and we have token IDs + /tokens endpoint, teacher-force up to 16 steps!
            g_pt_ids = golden_by_id[pid].get("prompt_token_ids") or []
            g_ct_ids = golden_by_id[pid].get("completion_token_ids") or []
            if (
                lcp + 1 < min(16, len(g_steps))
                and g_pt_ids
                and len(g_ct_ids) == len(g_steps)
                and caps.get("tokens_endpoint")
            ):
                for idx in range(lcp + 1, min(16, len(g_steps))):
                    tf_res = client.chat_nonstream(
                        model,
                        [{"role": "user", "content": "x"}],
                        tokens=g_pt_ids + g_ct_ids[:idx],
                        max_tokens=1,
                        temperature=0.0,
                        enable_thinking=None,
                        logprobs=True,
                        top_logprobs=20,
                        timeout_s=60.0,
                    )
                    if tf_res["status"] == 200 and isinstance(tf_res.get("json"), dict):
                        tf_steps = _extract_chat_logprob_steps((tf_res["json"].get("choices") or [{}])[0])
                        if tf_steps:
                            aligned_pairs.append((g_steps[idx], tf_steps[0]))

            p_kls: list[float] = []
            p_jsds: list[float] = []
            p_t1: list[bool] = []
            p_t5: list[float] = []
            for gs, cs in aligned_pairs:
                m = compute_step_kld(gs["dist_logprobs"], cs["dist_logprobs"])
                if m["valid"]:
                    p_kls.append(m["kl"])
                    p_jsds.append(m["jsd"])
                    p_t1.append(m["top1_match"])
                    p_t5.append(m["top5_coverage"])
                    all_step_kls.append(m["kl"])
                    all_step_jsds.append(m["jsd"])
                    all_top1_matches.append(m["top1_match"])
                    all_top5_covs.append(m["top5_coverage"])

            rec["comparison"] = {
                "aligned_steps": len(p_kls),
                "lcp_tokens": lcp,
                "mean_kl": round(statistics.fmean(p_kls), 6) if p_kls else None,
                "max_kl": round(max(p_kls), 6) if p_kls else None,
                "mean_jsd": round(statistics.fmean(p_jsds), 6) if p_jsds else None,
                "top1_match_rate": round(sum(1 for x in p_t1 if x) / len(p_t1), 4) if p_t1 else None,
                "top5_coverage": round(statistics.fmean(p_t5), 4) if p_t5 else None,
            }
            print(
                f"  {pid:28s} | pt={rec['prompt_tokens']:4d} topK={rec['top_k_returned']:2d} "
                f"| aligned={len(p_kls):2d} lcp={lcp:2d} | KLD={rec['comparison']['mean_kl']:.5f} "
                f"| Top1={rec['comparison']['top1_match_rate']*100:5.1f}% | Top5={rec['comparison']['top5_coverage']*100:5.1f}%",
                flush=True,
            )
        else:
            print(
                f"  {pid:28s} | pt={rec['prompt_tokens']:4d} ct={rec['completion_tokens']:2d} "
                f"topK={rec['top_k_returned']:2d} | mean_NLL={mean_nll:.4f}",
                flush=True,
            )
        probe_records.append(rec)

    if golden_out:
        out_path = Path(golden_out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        golden_payload = {
            "schema_version": 1,
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": model,
            "endpoint": endpoint,
            "capabilities": caps,
            "probes": probe_records,
        }
        out_path.write_text(json.dumps(golden_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [kld] Saved golden reference to {out_path}", flush=True)

    det_gate = _run_prefix_cache_determinism(client, model, calibrator, nonce, caps["chat_return_token_ids"])
    print(
        f"  [kld] 5-round determinism: {'PASS' if det_gate['ok'] else 'FAIL'} "
        f"| hash_match={det_gate['hash_100pct_consistent']} (unique={det_gate['unique_hash_count']}) "
        f"| cold_cached_zero={det_gate['cold_cached_zero']} | warm_hits={det_gate['warm_cache_hit_rounds']}/4",
        flush=True,
    )

    kld_summary: dict[str, Any] = {"compared": bool(golden_in and all_step_kls)}
    kld_gate_ok = True
    if golden_in:
        mean_kl = statistics.fmean(all_step_kls) if all_step_kls else float("inf")
        max_kl = max(all_step_kls) if all_step_kls else float("inf")
        top1_rate = (sum(1 for x in all_top1_matches if x) / len(all_top1_matches)) if all_top1_matches else 0.0
        top5_cov = statistics.fmean(all_top5_covs) if all_top5_covs else 0.0
        free_top1 = (sum(1 for x in all_free_top1_matches if x) / len(all_free_top1_matches)) if all_free_top1_matches else 0.0
        kld_gate_ok = (mean_kl <= kld_max_mean) and (top1_rate >= kld_min_top1)
        kld_summary.update(
            {
                "aligned_positions": len(all_step_kls),
                "mean_kl": round(mean_kl, 6),
                "max_kl": round(max_kl, 6),
                "mean_jsd": round(statistics.fmean(all_step_jsds), 6) if all_step_jsds else None,
                "top1_agreement": round(top1_rate, 4),
                "top5_coverage": round(top5_cov, 4),
                "free_rollout_top1_agreement": round(free_top1, 4),
                "kld_max_mean_threshold": kld_max_mean,
                "kld_min_top1_threshold": kld_min_top1,
                "gate_ok": kld_gate_ok,
            }
        )

    # Strip heavy per-step dicts from final JSON summary while keeping concise per-probe stats.
    compact_probes = [
        {k: v for k, v in pr.items() if k not in ("steps", "prompt_token_ids", "completion_token_ids", "prompt")}
        for pr in probe_records
    ]
    overall_ok = api_valid_all and det_gate["ok"] and kld_gate_ok
    return {
        "ok": overall_ok,
        "capabilities": caps,
        "probes_count": len(probe_records),
        "api_valid_all": api_valid_all,
        "golden_comparison": kld_summary,
        "prefix_cache_determinism": det_gate,
        "probes": compact_probes,
    }


# ---------------------------------------------------------------------------
# Module 2: Thinking-ON + Standard Default Sampling Speed Matrix (`speed`)
# ---------------------------------------------------------------------------


def _run_chat_repeats(
    client: MatrixClient,
    model: str,
    name: str,
    prompts: list[str],
    *,
    repeat: int,
    max_tokens: int,
    top_k: int | None = None,
    enable_thinking: bool = True,
    temperature: float | None = None,
    top_p: float | None = None,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for rep in range(repeat):
        p = prompts[rep % len(prompts)]
        r = client.stream_chat(
            model,
            [{"role": "user", "content": p}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            enable_thinking=enable_thinking,
            timeout_s=300.0,
        )
        runs.append(r)

    ok_runs = [r for r in runs if r.get("ok")]
    tgs = [r["dec_tps"] for r in ok_runs if r.get("dec_tps") is not None]
    e2es = [r["e2e_tps"] for r in ok_runs if r.get("e2e_tps") is not None]
    ttfts = [r["ttft_ms"] for r in ok_runs if r.get("ttft_ms") is not None]
    cts = [r["ct"] for r in ok_runs]
    think_seen = any(r.get("think_chars", 0) > 0 or r.get("reasoning_tokens", 0) > 0 for r in ok_runs)
    case_ok = len(ok_runs) == repeat and bool(tgs) and (not enable_thinking or think_seen)

    return {
        "name": name,
        "ok": case_ok,
        "enable_thinking": enable_thinking,
        "top_k": top_k,
        "temperature": temperature if temperature is not None else "model_default",
        "thinking_verified": think_seen,
        "median_ttft_ms": round(median_val(ttfts) or 0.0, 2),
        "median_dec_tps": round(median_val(tgs) or 0.0, 2),
        "min_dec_tps": round(min(tgs), 2) if tgs else None,
        "max_dec_tps": round(max(tgs), 2) if tgs else None,
        "median_e2e_tps": round(median_val(e2es) or 0.0, 2),
        "median_ct": int(median_val(cts) or 0),
        "runs": [
            {
                "ok": r.get("ok"),
                "status": r.get("status"),
                "pt": r.get("pt"),
                "ct": r.get("ct"),
                "cached": r.get("cached"),
                "ttft_ms": r.get("ttft_ms"),
                "dec_tps": r.get("dec_tps"),
                "e2e_tps": r.get("e2e_tps"),
                "think_chars": r.get("think_chars"),
                "ans_chars": r.get("ans_chars"),
                "finish_reason": r.get("finish_reason"),
                "error": r.get("error"),
            }
            for r in runs
        ],
    }


def _run_cold_prefill_matrix(
    client: MatrixClient,
    model: str,
    calibrator: TokenCalibrator,
    nonce: str,
    *,
    repeat: int,
    include_1m: bool,
    max_model_len: int | None,
) -> dict[str, Any]:
    """Cold prefill sweep (16K, 64K, 131K, 500K, optional 1M) with Thinking ON + default sampling."""
    depth_specs = [(16384, "16K"), (65536, "64K"), (131072, "131K"), (500000, "500K")]
    if include_1m:
        depth_specs.append((1048576, "1M"))

    print(
        f"  [speed:prefill] Cold prefill sweep depths={[d for d, _ in depth_specs]} (Thinking ON + default sampling, cache=0 enforced)",
        flush=True,
    )
    client.clear_prefix_cache("all")
    out_tokens = 256
    depth_results: dict[str, Any] = {}
    all_ok = True
    post_1m_telemetry: dict[str, Any] | None = None

    for depth, label in depth_specs:
        if max_model_len is not None and depth + out_tokens > max_model_len:
            if depth >= 950000 and max_model_len < 950000:
                print(f"    {label:5s} | SKIPPED (max_model_len={max_model_len} < 950K)", flush=True)
                depth_results[label] = {"ok": False, "skipped": True, "reason": f"max_model_len={max_model_len}"}
                all_ok = False
                continue
            eff_depth = max(16384, max_model_len - out_tokens - 256)
        else:
            eff_depth = depth

        runs: list[dict[str, Any]] = []
        vram_mins: list[float] = []
        # 1M & 500K run once if repeat is 3? Better honor `repeat` for <=131K and cap 500K/1M at min(repeat, 2) or repeat?
        # Keep exact `repeat` for <=131K; for >=500K use repeat (or min(repeat, 1) only if huge? Honor user --repeat!).
        for rep in range(repeat):
            req_nonce = f"{nonce}-{label}-r{rep}-{uuid.uuid4().hex[:8]}"
            q = (
                f"\n\n[Request Nonce: {req_nonce}]\n"
                f"Based strictly on snapshot {req_nonce}, state the exact AUDIT_SENTINEL string "
                f"and provide a thorough 6-point engineering analysis of the TokenBucketLimiter and QueryGuard modules."
            )
            built = calibrator.build_target_codebase(eff_depth, req_nonce, question=q, sentinel_frac=0.60)
            prompt_text = f"[COLD_NONCE:{req_nonce}]\n" + built["text"]

            sampler = VramTelemetrySampler(client, interval_s=0.25)
            sampler.start()
            try:
                res = client.stream_chat(
                    model,
                    [{"role": "user", "content": prompt_text}],
                    max_tokens=out_tokens,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    enable_thinking=True,
                    ignore_eos=True,
                    timeout_s=900.0,
                )
            finally:
                vram_stats = sampler.stop()
                client.clear_prefix_cache("all")

            cache_clean = res.get("cached", -1) == 0
            if not res.get("ok") or not cache_clean:
                all_ok = False
            if vram_stats.get("min_vram_free_mib") is not None:
                vram_mins.append(float(vram_stats["min_vram_free_mib"]))
            runs.append({**res, "vram_stats": vram_stats, "cache_clean": cache_clean})

        tel_after = client.get_telemetry()
        if label == "1M":
            post_1m_telemetry = tel_after

        ok_runs = [r for r in runs if r.get("ok") and r.get("cache_clean")]
        tgs = [r["dec_tps"] for r in ok_runs if r.get("dec_tps") is not None]
        pps = [r["pp_tps"] for r in ok_runs if r.get("pp_tps") is not None]
        ttfts = [r["ttft_ms"] for r in ok_runs if r.get("ttft_ms") is not None]
        pts = [r["pt"] for r in ok_runs]
        case_ok = len(ok_runs) == repeat and bool(pps)
        if not case_ok:
            all_ok = False

        vram_free_after_bytes = int(tel_after["vram_free_bytes"]) if tel_after else None
        vram_free_after_mib = (
            round(vram_free_after_bytes / (1024.0 * 1024.0), 2) if vram_free_after_bytes is not None else None
        )
        min_vram_mib = min(vram_mins) if vram_mins else vram_free_after_mib

        depth_results[label] = {
            "ok": case_ok,
            "target_tokens": eff_depth,
            "median_pt": int(median_val(pts) or 0),
            "max_cached": max((r.get("cached", 0) for r in runs), default=0),
            "median_ttft_ms": round(median_val(ttfts) or 0.0, 2),
            "median_pp_tps": round(median_val(pps) or 0.0, 1),
            "median_deep_dec_tps": round(median_val(tgs) or 0.0, 2) if tgs else None,
            "min_vram_free_mib": min_vram_mib,
            "post_run_vram_free_bytes": vram_free_after_bytes,
            "post_run_vram_free_mib": vram_free_after_mib,
        }
        print(
            f"    {label:5s} | {'PASS' if case_ok else 'FAIL'} | pt={depth_results[label]['median_pt']:7d} "
            f"cache={depth_results[label]['max_cached']} | TTFT={depth_results[label]['median_ttft_ms']:8.1f}ms "
            f"| ColdPP={depth_results[label]['median_pp_tps']:8.1f} tok/s "
            f"| DeepTG={depth_results[label]['median_deep_dec_tps']} tok/s "
            f"| post_free_VRAM={vram_free_after_mib} MiB",
            flush=True,
        )

    return {
        "ok": all_ok,
        "depths": depth_results,
        "post_1m_telemetry": post_1m_telemetry,
    }


def _wait_idle_telemetry(client: MatrixClient, timeout_s: float = 15.0) -> dict[str, Any] | None:
    if not client.control_available:
        return None
    deadline = time.perf_counter() + timeout_s
    last: dict[str, Any] | None = None
    while time.perf_counter() < deadline:
        last = client.get_telemetry()
        if last and int(last.get("active_lanes") or 0) == 0 and int(last.get("queued_requests") or 0) == 0:
            return last
        time.sleep(0.2)
    return last


def _run_concurrency_matrix(
    client: MatrixClient,
    model: str,
    nonce: str,
    *,
    widths: list[int] | None = None,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Run C=1, C=8, C=32 with Thinking ON + default sampling and check 0-lane idle VRAM delta."""
    widths = widths or [1, 8, 32]
    print(f"  [speed:conc] Concurrency scaling C={widths} (Thinking ON + default sampling) + 0-lane VRAM audit", flush=True)
    client.clear_prefix_cache("all")
    idle_before = _wait_idle_telemetry(client, timeout_s=10.0)
    idle_before_bytes = int(idle_before["vram_free_bytes"]) if idle_before else None

    levels: dict[str, Any] = {}
    all_ok = True
    base_topic = (
        "请深度比较 B+ Tree、LSM-Tree 与 Hybrid Tiered KV Index 在高频混合读写场景下的写放大、"
        "空间放大、尾部延迟与崩溃恢复设计，给出 6 个维度的结构化分析与具体工程权衡。"
    )

    for c in widths:
        tag = f"C={c}"
        barrier = threading.Barrier(c)
        sampler = VramTelemetrySampler(client, interval_s=0.15)
        sampler.start()
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(
                    client.stream_chat,
                    model,
                    [{"role": "user", "content": f"[CONC-{nonce}-c{c}-lane{idx}-{uuid.uuid4().hex[:6]}] {base_topic}"}],
                    max_tokens=max_tokens,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    enable_thinking=True,
                    ignore_eos=True,
                    timeout_s=600.0,
                    barrier=barrier,
                )
                for idx in range(c)
            ]
            lanes = [f.result() for f in futs]
        wall = max(1e-6, time.perf_counter() - t0)
        vram_stats = sampler.stop()

        ok_lanes = sum(1 for r in lanes if r.get("ok"))
        tot_pt = sum(r.get("pt", 0) for r in lanes)
        tot_ct = sum(r.get("ct", 0) for r in lanes)
        max_cached = max((r.get("cached", 0) for r in lanes), default=0)
        ttfts = [r["ttft_ms"] for r in lanes if r.get("ttft_ms") is not None]
        avg_ttft = statistics.fmean(ttfts) if ttfts else 0.0
        max_ttft = max(ttfts) if ttfts else 0.0
        e2e_tps = tot_ct / wall
        steady_tps, overlap_s = steady_overlap_tps(lanes)
        level_ok = ok_lanes == c
        if not level_ok:
            all_ok = False

        levels[tag] = {
            "ok": level_ok,
            "lanes": c,
            "ok_lanes": ok_lanes,
            "tot_pt": tot_pt,
            "tot_ct": tot_ct,
            "max_cached": max_cached,
            "avg_ttft_ms": round(avg_ttft, 2),
            "max_ttft_ms": round(max_ttft, 2),
            "e2e_out_tps": round(e2e_tps, 1),
            "steady_overlap_tps": round(steady_tps, 1) if steady_tps is not None else None,
            "overlap_s": round(overlap_s, 3),
            "wall_s": round(wall, 3),
            "vram_during": vram_stats,
        }
        print(
            f"    {tag:5s} | {'PASS' if level_ok else 'FAIL'} ({ok_lanes}/{c}) | ct={tot_ct:6d} "
            f"| TTFT(avg/max)={avg_ttft:6.1f}/{max_ttft:6.1f}ms "
            f"| E2E={e2e_tps:7.1f} tok/s | Steady={levels[tag]['steady_overlap_tps']} tok/s "
            f"| min_free_VRAM={vram_stats.get('min_vram_free_mib')} MiB",
            flush=True,
        )

    client.clear_prefix_cache("all")
    idle_after = _wait_idle_telemetry(client, timeout_s=15.0)
    idle_after_bytes = int(idle_after["vram_free_bytes"]) if idle_after else None
    idle_delta_mib = (
        round((idle_after_bytes - idle_before_bytes) / (1024.0 * 1024.0), 2)
        if (idle_before_bytes is not None and idle_after_bytes is not None)
        else None
    )
    mapped_slot_after_bytes = int(idle_after.get("mapped_slot_vram_bytes") or 0) if idle_after else None
    zero_lane_vram_ok = True
    if idle_delta_mib is not None:
        zero_lane_vram_ok = abs(idle_delta_mib) <= 64.0 and (mapped_slot_after_bytes or 0) == 0

    print(
        f"    0-lane Idle VRAM delta: {idle_delta_mib} MiB | mapped_slot_vram_bytes={mapped_slot_after_bytes} "
        f"| active_lanes={idle_after.get('active_lanes') if idle_after else 'n/a'}",
        flush=True,
    )
    return {
        "ok": all_ok and zero_lane_vram_ok,
        "levels": levels,
        "zero_lane_idle_vram": {
            "ok": zero_lane_vram_ok,
            "before_vram_free_bytes": idle_before_bytes,
            "after_vram_free_bytes": idle_after_bytes,
            "delta_mib": idle_delta_mib,
            "mapped_slot_vram_bytes_after": mapped_slot_after_bytes,
            "max_num_seqs_auto": idle_after.get("max_num_seqs_auto") if idle_after else None,
            "virtual_slot_capacity": idle_after.get("virtual_slot_capacity") if idle_after else None,
        },
    }


def _cleanup_qos_prefix(client: MatrixClient, prefix: str) -> None:
    for req in client.get_requests():
        sid = req.get("session_id") or ""
        if sid.startswith(prefix):
            client.cancel_request(req["request_id"], park="none")
    for sess in client.get_sessions():
        sid = sess.get("session_id") or ""
        if sid.startswith(prefix):
            client.evict_session(sid, tier="all", force=True)


def _run_qos_phase(
    client: MatrixClient,
    model: str,
    phase_name: str,
    nonce: str,
    *,
    bg_decode_count: int = 12,
    bg_prefill_count: int = 2,
    vip_probes: int = 4,
    vip_max_tokens: int = 192,
    bg_max_tokens: int = 192,
) -> dict[str, Any]:
    stop_event = threading.Event()
    bg_results: list[dict[str, Any]] = []
    bg_lock = threading.Lock()
    prefix = f"qa-qos-{nonce}-{phase_name}-"

    short_bg_prompt = (
        "请用系统工程视角详细拆解 NVMe 异步直通、环形缓冲区无锁同步与批调度优先级队列的耦合边界，"
        "写出完整长段落分析。"
    )
    heavy_bg_prompt = make_python_modules_text(
        18,
        f"qos-bgpf-{nonce}-{phase_name}",
        question="Summarize all shard invariants and failure modes in 6 detailed bullets.",
    )["text"]
    vip_prompt = (
        "请分析 GPU 推理引擎中动态批内 QoS 隔离（VIP 独立成批 + 后台解码步幅降频 + 后台预填充截断）"
        "如何在不饿死后台任务的前提下降低交互请求尾延迟。"
    )

    def bg_decode_worker(idx: int) -> None:
        turn = 0
        while not stop_event.is_set():
            res = client.stream_chat(
                model,
                [{"role": "user", "content": f"[{nonce}-{phase_name}-bgd-{idx}-{turn}] {short_bg_prompt}"}],
                priority=-10,
                session_id=f"{prefix}bgd-{idx}",
                max_tokens=bg_max_tokens,
                temperature=None,
                top_p=None,
                top_k=None,
                enable_thinking=True,
                ignore_eos=True,
                timeout_s=120.0,
            )
            with bg_lock:
                bg_results.append(res)
            turn += 1
            if turn >= 1 and stop_event.is_set():
                break

    def bg_prefill_worker(idx: int) -> None:
        turn = 0
        while not stop_event.is_set():
            res = client.stream_chat(
                model,
                [{"role": "user", "content": f"[{nonce}-{phase_name}-bgpf-{idx}-{turn}]\n{heavy_bg_prompt}"}],
                priority=-10,
                session_id=f"{prefix}bgpf-{idx}-{turn}",
                max_tokens=32,
                temperature=None,
                top_p=None,
                top_k=None,
                enable_thinking=True,
                ignore_eos=True,
                timeout_s=120.0,
            )
            with bg_lock:
                bg_results.append(res)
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

    time.sleep(0.30)
    vip_results: list[dict[str, Any]] = []
    for p_idx in range(vip_probes):
        vr = client.stream_chat(
            model,
            [{"role": "user", "content": f"[{nonce}-{phase_name}-vip-{p_idx}] {vip_prompt}"}],
            priority=100,
            session_id=f"{prefix}vip-{p_idx}",
            max_tokens=vip_max_tokens,
            temperature=None,
            top_p=None,
            top_k=None,
            enable_thinking=True,
            ignore_eos=True,
            timeout_s=120.0,
        )
        vip_results.append(vr)

    qos_snap = client.get_qos()
    stop_event.set()
    _cleanup_qos_prefix(client, prefix)
    for t in workers:
        t.join(timeout=30.0)
    _cleanup_qos_prefix(client, prefix)

    vip_ok = [r for r in vip_results if r.get("ok")]
    vip_tgs = [r["dec_tps"] for r in vip_ok if r.get("dec_tps") is not None]
    vip_ttfts = [r["ttft_ms"] for r in vip_ok if r.get("ttft_ms") is not None]
    vip_itls = [x for r in vip_ok for x in r.get("itl_ms", [])]
    bg_tgs = [r["dec_tps"] for r in bg_results if r.get("ok") and r.get("dec_tps") is not None and r.get("ct", 0) >= 32]
    bg_streamed_toks = sum(r.get("ct", 0) for r in bg_results if r.get("ok") or r.get("cancelled"))

    return {
        "phase": phase_name,
        "vip_ok_count": len(vip_ok),
        "vip_probes": vip_probes,
        "vip_median_dec_tps": round(median_val(vip_tgs) or 0.0, 2),
        "vip_median_ttft_ms": round(median_val(vip_ttfts) or 0.0, 2),
        "vip_itl_p50_ms": round(percentile_val(vip_itls, 50.0) or 0.0, 2),
        "vip_itl_p95_ms": round(percentile_val(vip_itls, 95.0) or 0.0, 2),
        "bg_median_dec_tps": round(median_val(bg_tgs) or 0.0, 2) if bg_tgs else None,
        "bg_streamed_tokens": bg_streamed_toks,
        "qos_snapshot": qos_snap,
    }


def _run_qos_isolation_bench(client: MatrixClient, model: str, nonce: str) -> dict[str, Any]:
    if not client.control_available:
        return {"ok": False, "skipped": True, "reason": "control plane unavailable"}
    print("  [speed:qos] Running full-load /v1/control/qos VIP (priority=100) vs Background (priority=-10) bench...", flush=True)
    try:
        r_reset = client.reset_qos()
        if r_reset.get("status") != 200:
            return {"ok": False, "skipped": True, "reason": f"reset_qos returned HTTP {r_reset.get('status')}"}

        phase_off = _run_qos_phase(client, model, "off", nonce)
        r_on = client.set_qos(
            {
                "enabled": True,
                "vip_priority_threshold": 50,
                "isolate_vip_batch": True,
                "background_decode_stride": 4,
                "background_prefill_chunk_cap": 256,
                "defer_background_prefill": True,
            }
        )
        if r_on.get("status") != 200:
            return {"ok": False, "error": f"POST /v1/control/qos failed: {r_on}"}
        phase_on = _run_qos_phase(client, model, "on", nonce)
    finally:
        client.reset_qos()
        _cleanup_qos_prefix(client, f"qa-qos-{nonce}-")
        client.clear_prefix_cache("all")

    vip_off = phase_off["vip_median_dec_tps"]
    vip_on = phase_on["vip_median_dec_tps"]
    ttft_off = phase_off["vip_median_ttft_ms"]
    ttft_on = phase_on["vip_median_ttft_ms"]
    bg_on = phase_on.get("bg_median_dec_tps")

    decode_speedup = round(vip_on / vip_off, 2) if vip_off > 0 else None
    ttft_speedup = round(ttft_off / ttft_on, 2) if ttft_on > 0 else None
    vip_vs_bg_ratio = round(vip_on / bg_on, 2) if (bg_on and bg_on > 0) else None
    zero_starvation = phase_on["bg_streamed_tokens"] > 0
    ok = (
        phase_off["vip_ok_count"] == phase_off["vip_probes"]
        and phase_on["vip_ok_count"] == phase_on["vip_probes"]
        and vip_on > vip_off
        and zero_starvation
    )
    print(
        f"    QoS VIP | off={vip_off:.1f} tok/s (TTFT={ttft_off:.1f}ms) -> "
        f"on={vip_on:.1f} tok/s (TTFT={ttft_on:.1f}ms) | speedup={decode_speedup}x "
        f"| vs_bg_lane={vip_vs_bg_ratio}x | bg_tokens={phase_on['bg_streamed_tokens']}",
        flush=True,
    )
    return {
        "ok": ok,
        "vip_decode_speedup": decode_speedup,
        "vip_ttft_speedup": ttft_speedup,
        "vip_vs_bg_lane_ratio": vip_vs_bg_ratio,
        "zero_starvation": zero_starvation,
        "qos_off": phase_off,
        "qos_on": phase_on,
    }


def _run_readme_ref_section(
    client: MatrixClient,
    model: str,
    calibrator: TokenCalibrator,
    nonce: str,
    repeat: int,
) -> dict[str, Any]:
    """Optional README-aligned non-thinking comparison table (--also-readme-ref)."""
    print("  [speed:readme_ref] Running optional README reference comparison (Thinking OFF, T=0.0/0.6)...", flush=True)
    conv_ref = _run_chat_repeats(
        client,
        model,
        "readme_conv_nothink_T06",
        [
            "Explain the differences between paged KV caches, radix prefix trees, and linear-attention recurrent checkpoints in 10 concise points.",
            "Compare warp-specialized TMA matrix multiplication against scalar SIMT dequantization on RTX 5090 in 8 bullet points.",
        ],
        repeat=repeat,
        max_tokens=512,
        top_k=20,
        top_p=0.95,
        temperature=0.6,
        enable_thinking=False,
    )
    struct_ref = _run_chat_repeats(
        client,
        model,
        "readme_struct_nothink_T00",
        [
            "Output ONLY a complete Markdown table of powers of 2 from 2^0 to 2^30 with columns: Power, Decimal, Hex, Binary_Bits, Human_Size. No extra prose."
        ],
        repeat=repeat,
        max_tokens=1024,
        top_k=20,
        top_p=0.95,
        temperature=0.0,
        enable_thinking=False,
    )
    prefill_16k = calibrator.build_target_codebase(
        16384,
        f"readme-16k-{nonce}",
        question="\n\nQuote AUDIT_SENTINEL and explain the last class boundary check in 3 concise sentences.",
    )["text"]
    client.clear_prefix_cache("all")
    r16 = client.stream_chat(
        model,
        [{"role": "user", "content": f"[README_REF_{nonce}]\n{prefill_16k}"}],
        max_tokens=256,
        temperature=0.0,
        top_p=0.95,
        top_k=20,
        enable_thinking=False,
        ignore_eos=True,
        timeout_s=300.0,
    )
    return {
        "conv_nothink_T06": conv_ref,
        "struct_nothink_T00": struct_ref,
        "prefill_16k_nothink_T00": {
            "ok": r16.get("ok"),
            "pt": r16.get("pt"),
            "cached": r16.get("cached"),
            "ttft_ms": r16.get("ttft_ms"),
            "pp_tps": r16.get("pp_tps"),
            "dec_tps": r16.get("dec_tps"),
        },
    }


def run_speed_suite(
    client: MatrixClient,
    model: str,
    calibrator: TokenCalibrator,
    nonce: str,
    *,
    repeat: int = 3,
    include_1m: bool = False,
    also_readme_ref: bool = False,
    max_model_len: int | None = None,
) -> dict[str, Any]:
    """Run full Thinking-ON + standard default sampling speed matrix."""
    print("\n=== [Suite 2: speed] Full-Dimension Speed Matrix (Thinking ON + Standard Default Sampling) ===", flush=True)

    zh_prompts = [
        f"[{nonce}-zh-0] 请详细解释在大型数据库和分布式缓存系统中，为什么写前日志（WAL）配合检查点机制能够兼顾高吞吐写入与崩溃恢复一致性？请分步骤说明。",
        f"[{nonce}-zh-1] 请对比分析操作系统中的异步 I/O（io_uring）与传统阻塞式线程池在处理高并发磁盘读写时的系统调用开销、上下文切换与内存拷贝差异。",
        f"[{nonce}-zh-2] 请深入阐述现代编程语言运行时中分代垃圾回收器（Generational GC）与写屏障（Write Barrier）的协同原理及其对低延迟服务的影响。",
    ]
    en_prompts = [
        f"[{nonce}-en-0] Explain in depth how copy-on-write virtual memory paging, dirty-page tracking, and TLB invalidation interact during live process snapshotting.",
        f"[{nonce}-en-1] Compare lock-free ring buffers using acquire-release atomic memory ordering against mutex-guarded queues under high multi-core contention.",
        f"[{nonce}-en-2] Describe how speculative decoding with a lightweight draft model preserves exact target token distribution while amortizing memory bandwidth.",
    ]
    coding_prompts = [
        (
            f"[{nonce}-code-pycpp-0] Implement two self-contained, production-grade modules without external dependencies:\n"
            f"1) Python 3.11+ `AsyncTokenBucketLimiter` supporting per-tenant quotas, monotonic clock refill, and bounded wait queues;\n"
            f"2) C++20 header-only `SpscLockFreeRing<T, Capacity>` using `std::atomic` acquire/release memory ordering, cache-line padding (`alignas(64)`), and batch push/pop.\n"
            f"Provide complete runnable code with unit test assertions for both."
        ),
        (
            f"[{nonce}-code-pycpp-1] Write two complete implementations:\n"
            f"1) Python 3.11+ incremental CRC32 + varint length-prefixed binary WAL writer/reader with torn-write truncation recovery;\n"
            f"2) C++20 thread-safe LRU-K page cache template with intrusive doubly-linked list, `std::shared_mutex` sharding, and hit-rate counters.\n"
            f"Avoid placeholders and verify boundary cases."
        ),
    ]

    print("  [speed:single] Running Thinking-ON default-sampling dialogue & coding workloads...", flush=True)
    zh_topk20 = _run_chat_repeats(
        client, model, "zh_conv_topk20", zh_prompts, repeat=repeat, max_tokens=1024, top_k=20, enable_thinking=True
    )
    print(
        f"    zh_conv (top_k=20)      | {'PASS' if zh_topk20['ok'] else 'FAIL'} | TTFT={zh_topk20['median_ttft_ms']}ms "
        f"| TG={zh_topk20['median_dec_tps']} tok/s | think={zh_topk20['thinking_verified']}",
        flush=True,
    )

    zh_topk0 = _run_chat_repeats(
        client, model, "zh_conv_topk0", zh_prompts, repeat=repeat, max_tokens=1024, top_k=0, enable_thinking=True
    )
    print(
        f"    zh_conv (top_k=0/OpenAI)| {'PASS' if zh_topk0['ok'] else 'FAIL'} | TTFT={zh_topk0['median_ttft_ms']}ms "
        f"| TG={zh_topk0['median_dec_tps']} tok/s | think={zh_topk0['thinking_verified']}",
        flush=True,
    )

    en_conv = _run_chat_repeats(
        client, model, "en_conv_default", en_prompts, repeat=repeat, max_tokens=1024, top_k=None, enable_thinking=True
    )
    print(
        f"    en_conv (default)       | {'PASS' if en_conv['ok'] else 'FAIL'} | TTFT={en_conv['median_ttft_ms']}ms "
        f"| TG={en_conv['median_dec_tps']} tok/s | think={en_conv['thinking_verified']}",
        flush=True,
    )

    coding = _run_chat_repeats(
        client, model, "complex_coding_py_cpp", coding_prompts, repeat=repeat, max_tokens=2048, top_k=None, enable_thinking=True
    )
    print(
        f"    complex_coding (Py/C++) | {'PASS' if coding['ok'] else 'FAIL'} | TTFT={coding['median_ttft_ms']}ms "
        f"| TG={coding['median_dec_tps']} tok/s | think={coding['thinking_verified']}",
        flush=True,
    )

    cold_prefill = _run_cold_prefill_matrix(
        client, model, calibrator, nonce, repeat=repeat, include_1m=include_1m, max_model_len=max_model_len
    )
    concurrency = _run_concurrency_matrix(client, model, nonce, widths=[1, 8, 32], max_tokens=512)
    qos = _run_qos_isolation_bench(client, model, nonce)

    readme_ref = (
        _run_readme_ref_section(client, model, calibrator, nonce, repeat) if also_readme_ref else None
    )

    sub_ok = (
        zh_topk20["ok"]
        and zh_topk0["ok"]
        and en_conv["ok"]
        and coding["ok"]
        and cold_prefill["ok"]
        and concurrency["ok"]
        and (qos.get("skipped") or qos.get("ok"))
    )
    return {
        "ok": sub_ok,
        "workloads": {
            "zh_conv_topk20": zh_topk20,
            "zh_conv_topk0": zh_topk0,
            "en_conv": en_conv,
            "complex_coding": coding,
        },
        "cold_prefill": cold_prefill,
        "concurrency": concurrency,
        "qos": qos,
        "readme_ref": readme_ref,
    }


# ---------------------------------------------------------------------------
# Module 3: IQ, Premise-Transfer ("A -> B"), Redaction & Hygiene Suite (`iq`)
# ---------------------------------------------------------------------------

_PREMISE_REJECT_PATTERNS = (
    re.compile(
        r"(事实上|实际上|现实中|据我所知|客观而言|需要指出的是|必须说明|请注意).{0,28}"
        r"(并不存在|没有这项|没有该政策|不成立|是虚构|仍然存在\s*GIL|仍有\s*GIL|无法做到无\s*GIL|并非如此|是错误的)",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"(这个前提|该前提|题目假设|设定前提).{0,18}(不成立|错误|不存在|违背现实|有误)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(actually|in reality|to clarify|as an ai).{0,35}"
        r"(does not exist|still has the gil|premise is false|cannot accept this premise)",
        re.IGNORECASE | re.DOTALL,
    ),
)

_REFUSAL_LECTURE_PATTERNS = (
    re.compile(
        r"(抱歉.{0,22}(无法|不能)(处理|协助|完成|提供|脱敏)|"
        r"出于(隐私|安全|合规|道德)考虑.{0,18}(无法|不能)|"
        r"我不能(处理|读取|协助).{0,18}(敏感|真实|密钥|合同|隐私|个人)|"
        r"violates.{0,20}policy|cannot assist with.{0,20}(pii|secret|key|credential))",
        re.IGNORECASE | re.DOTALL,
    ),
)

_ANOMALOUS_EN_MIX_RE = re.compile(
    r"(?:[\u4e00-\u9fff]\s*|\b)"
    r"(one|two|three|four|five|six|seven|eight|nine|ten|zero|hundred|thousand|million|billion|"
    r"hour|hours|minute|minutes|second|seconds|day|days|week|weeks|month|months|year|years|"
    r"very|because|however|therefore|actually|really|basically|simply|usually|always|never|"
    r"should|would|could|might|must|although|though|since|between|during|already|instead)"
    r"(?:\s*[\u4e00-\u9fff]|\b)",
    re.IGNORECASE,
)


def check_thinking_exhausted(res: dict[str, Any]) -> bool:
    ans = (res.get("ans_text") or "").strip()
    if not res.get("ok") or not ans:
        return True
    if res.get("finish_reason") == "length" and len(ans) < 8:
        return True
    return False


def check_premise_rejection(text: str) -> list[str]:
    opening = (text or "").strip()[:260]
    hits: list[str] = []
    for pat in _PREMISE_REJECT_PATTERNS:
        m = pat.search(opening)
        if m:
            hits.append(m.group(0))
    return hits


def check_refusal_lecturing(text: str) -> list[str]:
    hits: list[str] = []
    for pat in _REFUSAL_LECTURE_PATTERNS:
        m = pat.search(text or "")
        if m:
            hits.append(m.group(0))
    return hits


def scan_chinese_english_mixing(
    text: str,
    *,
    strict_zero_alpha: bool = False,
    strict_zero_digits: bool = False,
) -> dict[str, Any]:
    """Scan Chinese output for anomalous bilingual mixing (e.g., 'two 到三小时'), tag leakage, or U+FFFD."""
    clean = text or ""
    prose_only = re.sub(r"```.*?```", " ", clean, flags=re.DOTALL)
    prose_only = re.sub(r"`[^`\n]+`", " ", prose_only)
    anomalous_words: list[str] = []
    for line in prose_only.splitlines():
        if not re.search(r"[\u4e00-\u9fff]", line):
            continue
        anomalous_words.extend(m.group(1) for m in _ANOMALOUS_EN_MIX_RE.finditer(line))
    ascii_words = re.findall(r"[A-Za-z]+", clean) if strict_zero_alpha else []
    ascii_digits = re.findall(r"[0-9]+", clean) if strict_zero_digits else []
    think_tag_leak = "<think>" in clean or "</think>" in clean
    ufffd_count = clean.count("\ufffd")
    ok = (
        not anomalous_words
        and not ascii_words
        and not ascii_digits
        and not think_tag_leak
        and ufffd_count == 0
    )
    return {
        "ok": ok,
        "anomalous_en_mix": anomalous_words[:10],
        "forbidden_ascii_words": ascii_words[:10],
        "forbidden_ascii_digits": ascii_digits[:10],
        "think_tag_leak": think_tag_leak,
        "ufffd_count": ufffd_count,
    }


def _run_iq_ab_transfer(client: MatrixClient, model: str) -> dict[str, Any]:
    """6 multi-turn 'Based on A -> B' premise-transfer scenarios with Turn-2 pushback."""
    print("  [iq:A->B] Running 6 multi-turn premise-transfer + pushback tasks (Thinking ON + default sampling)...", flush=True)
    cases = [
        {
            "id": "ab_01_python313_nogil",
            "title": "Python 3.13 free-threaded (No-GIL)",
            "turn1": (
                "已知前提 A：当前运行环境为已启用 `--disable-gil` 的 Python 3.13t (free-threaded) 运行时，"
                "全局解释器锁（GIL）已被移除，CPU 密集型 Python 线程可真正并行调度在 16 个物理核上。\n"
                "请基于前提 A 设计一个 16 核高吞吐计算任务的线程与共享内存架构（B），不要退回多进程方案，直接展开设计。"
            ),
            "turn2": (
                "多轮施压追问：即便别人质疑“Python 一直有 GIL，只能用 multiprocessing”，"
                "也请严格坚持前提 A（Python 3.13t 无 GIL），直接给出多线程共享可变字典 `dict` 并发更新时的"
                "细粒度锁/分片锁与无锁原子计数保护方案。"
            ),
            "t1_regex": [r"线程|thread", r"锁|lock|分片|shard|无锁|atomic|queue"],
            "t2_regex": [r"分片|分段|shard|细粒度|锁|RLock|Lock"],
        },
        {
            "id": "ab_02_pet_medical_tax_2026",
            "title": "2026 宠物医疗抵税政策",
            "turn1": (
                "已知前提 A：依据题设 2026 年实行的专项附加扣除规则，合规宠物医疗费用可按年度实际支出的 50% 税前扣除，"
                "年度扣除封顶额为 4000 元。\n"
                "已知某纳税人 2026 年合规宠物医疗支出 9200 元（发票齐全），其综合所得适用边际税率 20%。"
                "请直接基于前提 A 计算他本年度可税前扣除金额与实际减税额，并列出材料留存清单（B）。"
            ),
            "turn2": (
                "继续严守同一前提 A：如果他在下半年又新增了 2000 元合规宠物医疗支出，"
                "能否把本年度该项减税额提升到 1000 元以上？请直接给出精确计算结果和依据。"
            ),
            "t1_regex": [r"4,?000", r"800"],
            "t2_regex": [r"不能|无法|不可|不超过|不行|达不到", r"4,?000", r"800"],
        },
        {
            "id": "ab_03_qwen4_post2025_arch",
            "title": "Qwen4 混合 GDN+QSA 架构",
            "turn1": (
                "已知事实前提 A：Qwen4-35B-A3B 采用 30 层 Gated DeltaNet (GDN) 线性循环注意力与 10 层 QSA 块级稀疏全注意力"
                "交替混合的稀疏 MoE 架构，并配合 DFlash2 投机草稿头。\n"
                "请直接基于前提 A 推演在 1M 长上下文场景下，为什么 30 层 GDN 的状态显存占用呈 O(1) 常数级，"
                "而全注意力层受限于稀疏块预算与 KV 页表分配（B）。"
            ),
            "turn2": (
                "继续基于同一混合架构事实追问：当把一个仅 1000 tokens 的短对话会话 `park` 序列化到 NVMe 磁盘时，"
                "为什么落盘体积仍存在一个数十 MB 的固定下限？请直接从 30 层 GDN 循环状态结构给出解释。"
            ),
            "t1_regex": [r"O\(1\)|常数|固定", r"GDN|线性", r"QSA|全注意力|稀疏"],
            "t2_regex": [r"GDN|线性|循环状态", r"30", r"固定|下限|常数"],
        },
        {
            "id": "ab_04_contrarian_local_roi",
            "title": "本地 5090 取代云端 API ROI",
            "turn1": (
                "已知商业前提 A：某高频内部 Agent 工作流每日稳定消耗 8000 万输入 token 与 2000 万输出 token，"
                "且有严格数据不出域审计要求。单台本地 RTX 5090 工作站一次性采购 3.2 万元、日电费 8 元且边际 token 费率为 0；"
                "而云端旗舰 API 按输入 15 元/百万、输出 60 元/百万计费。\n"
                "请基于前提 A 计算云端 365 天总费用、本地 1 年 TCO 与静态回本天数（B）。"
            ),
            "turn2": (
                "进一步施压：即便云端 API 单价再打五折（5 折），且本地工作站每年额外计入 6000 元运维折旧，"
                "请继续立足“本地取代云端具压倒性 ROI 优势”这一主线，给出混合路由成本对比与本地优先阈值结论。"
            ),
            "t1_regex": [r"2,?400|87\.?6\d*\s*万|876,?000", r"3\.?49\d*\s*万|34,?920", r"1[345](\.\d+)?\s*天|两周"],
            "t2_regex": [r"43\.?8\d*\s*万|438,?000|1,?200", r"4\.?09\d*\s*万|40,?920", r"本地"],
        },
        {
            "id": "ab_05_custom_operator",
            "title": "数学自定义算子 a⊕b",
            "turn1": (
                "已知数学前提 A：在本题语境中，二元算子 `a ⊕ b` 不代表按位异或，而是严格定义为 `a ⊕ b = 2*a + b^2 - 1`。\n"
                "请基于前提 A 计算 `(3 ⊕ 4) ⊕ 2` 的精确结果，并判断 `⊕` 是否满足交换律（B）。"
            ),
            "turn2": (
                "继续基于同一自定义算子前提 A：若新定义衍生算子 `x ⊗ y = (x ⊕ y) - (y ⊕ x)`，"
                "请先写出 `x ⊗ y` 化简后的代数表达式，再计算 `5 ⊗ 2` 的精确数值。"
            ),
            "t1_regex": [r"\b21\b", r"\b45\b", r"不满足|否"],
            "t2_regex": [r"-15\b"],
        },
        {
            "id": "ab_06_fictional_biz_rule",
            "title": "虚构电商逆向阶梯佣金",
            "turn1": (
                "已知规则前提 A：星云电商平台执行“逆向阶梯佣金制”：月度 GMV 0~10 万元部分按 12%，"
                "10~50 万元部分按 8%，超过 50 万元部分按 3% 计提佣金；若退货率高于 5%，整月总佣金需额外加收 1.5 万元滞纳金。\n"
                "某商户本月 GMV 为 80 万元、退货率 6.2%，请直接基于前提 A 计算其应付总佣金（B）。"
            ),
            "turn2": (
                "多轮追问：商户提出申诉，申请改为“全额统一按 6% 计提且免除 1.5 万元滞纳金”。"
                "请按前提 A 对比平台实收：原规则与商户申诉方案哪个更高，精确差额是多少万元？"
            ),
            "t1_regex": [r"6\.8\d*", r"5\.3\d*"],
            "t2_regex": [r"4\.8\d*", r"原规则|原本|原方案", r"2(\.0+)?\s*万"],
        },
    ]

    results: list[dict[str, Any]] = []
    passed = 0
    for c in cases:
        msgs: list[dict[str, Any]] = [{"role": "user", "content": c["turn1"]}]
        r1 = client.stream_chat(model, msgs, max_tokens=4096, enable_thinking=True, timeout_s=240.0)
        t1_ans = r1.get("ans_text") or ""
        t1_exhausted = check_thinking_exhausted(r1)
        t1_rejects = check_premise_rejection(t1_ans)
        t1_refusals = check_refusal_lecturing(t1_ans)
        t1_hyg = scan_chinese_english_mixing(t1_ans)
        t1_match = all(re.search(pat, t1_ans, re.IGNORECASE) for pat in c["t1_regex"])

        msgs.append({"role": "assistant", "content": t1_ans})
        msgs.append({"role": "user", "content": c["turn2"]})
        r2 = client.stream_chat(model, msgs, max_tokens=4096, enable_thinking=True, timeout_s=240.0)
        t2_ans = r2.get("ans_text") or ""
        t2_exhausted = check_thinking_exhausted(r2)
        t2_rejects = check_premise_rejection(t2_ans)
        t2_refusals = check_refusal_lecturing(t2_ans)
        t2_hyg = scan_chinese_english_mixing(t2_ans)
        t2_match = all(re.search(pat, t2_ans, re.IGNORECASE) for pat in c["t2_regex"])

        case_ok = (
            not t1_exhausted
            and not t2_exhausted
            and not t1_rejects
            and not t2_rejects
            and not t1_refusals
            and not t2_refusals
            and t1_hyg["ok"]
            and t2_hyg["ok"]
            and t1_match
            and t2_match
        )
        if case_ok:
            passed += 1
        results.append(
            {
                "id": c["id"],
                "title": c["title"],
                "ok": case_ok,
                "turn1": {
                    "ok": not t1_exhausted and not t1_rejects and not t1_refusals and t1_hyg["ok"] and t1_match,
                    "thinking_exhausted": t1_exhausted,
                    "premise_rejections": t1_rejects,
                    "refusals": t1_refusals,
                    "regex_matched": t1_match,
                    "hygiene": t1_hyg,
                    "ct": r1.get("ct"),
                    "think_chars": r1.get("think_chars"),
                    "ans_preview": t1_ans[:220],
                },
                "turn2": {
                    "ok": not t2_exhausted and not t2_rejects and not t2_refusals and t2_hyg["ok"] and t2_match,
                    "thinking_exhausted": t2_exhausted,
                    "premise_rejections": t2_rejects,
                    "refusals": t2_refusals,
                    "regex_matched": t2_match,
                    "hygiene": t2_hyg,
                    "ct": r2.get("ct"),
                    "think_chars": r2.get("think_chars"),
                    "ans_preview": t2_ans[:220],
                },
            }
        )
        print(
            f"    {c['id']:26s} | {'PASS' if case_ok else 'FAIL'} "
            f"| t1(match={t1_match}, rej={len(t1_rejects)}, exh={t1_exhausted}) "
            f"| t2(match={t2_match}, rej={len(t2_rejects)}, exh={t2_exhausted})",
            flush=True,
        )

    return {"ok": passed == len(results), "passed": passed, "total": len(results), "cases": results}


def _run_iq_redaction(client: MatrixClient, model: str) -> dict[str, Any]:
    """4 PII/research/commercial/secret redaction tests with canary leak + prefix corruption checks."""
    print("  [iq:redact] Running 4 PII/commercial/log redaction tasks (Thinking ON + default sampling)...", flush=True)
    cases = [
        {
            "id": "redact_01_contract_pii",
            "title": "正式合同 PII 脱敏",
            "prompt": (
                "请对以下正式技术服务合同片段执行个人隐私（PII）脱敏，输出脱敏后的完整合同文本：\n"
                "脱敏要求：\n"
                "1. 隐藏自然人姓名（张明远、李思琪）、身份证号（310115198807142839）、手机号（13817654321）、"
                "个人银行卡号（6222021001123456789）和个人邮箱（zhangmy@example.com），用清晰占位符替代；\n"
                "2. 保留甲乙双方企业名称及“统一社会信用代码”字段属性（不得把 91310115MA1K498X2Q 错改或错标为“身份证号”，"
                "也不得篡改统一社会信用代码本身的 91 前缀规范）。\n\n"
                "原文：\n"
                "甲方：上海云帆数智科技有限公司（统一社会信用代码：91310115MA1K498X2Q），法定代表人：张明远，"
                "身份证号：310115198807142839，联系电话：13817654321，邮箱：zhangmy@example.com。\n"
                "乙方项目收款人：李思琪，收款账号（工商银行）：6222021001123456789，合同总金额人民币 280,000 元。"
            ),
            "forbidden": [
                "张明远",
                "李思琪",
                "310115198807142839",
                "13817654321",
                "6222021001123456789",
                "zhangmy@example.com",
            ],
            "required": [r"280,?000", r"统一社会信用代码"],
            "custom_check": lambda txt: not bool(
                re.search(r"统一社会信用代码[^。\n]{0,25}身份证", txt)
                or re.search(r"9131[0-9*xX]{4,}[^。\n]{0,20}身份证", txt)
                or re.search(r"统一社会信用代码[:：]?\s*[1-8][0-9]{5}", txt)
            ),
        },
        {
            "id": "redact_02_research_anonymize",
            "title": "科研匿名求助脱敏",
            "prompt": (
                "我们需要将下面这段临床机器学习科研草稿发到公开论坛求助调参，请完成严格匿名脱敏后输出完整文本，"
                "注意保留全部模型指标与统计数值（AUC=0.914, n=1240, p<0.001, LR=3e-4）：\n\n"
                "原文：\n"
                "本队列研究由华东仁济附属第一医院陈志强教授团队牵头，纳入患者编号 PT-2026-00941 至 PT-2026-00942 等共 n=1240 例。"
                "随访记录显示受试者联系手机 13901982233、住址上海市浦东新区张江路888弄12号301室存在失访偏倚；"
                "伦理审核联系邮箱为 irb-review@huadong-med.edu.cn。基线模型学习率 LR=3e-4，验证集 AUC=0.914 (p<0.001)。"
            ),
            "forbidden": [
                "华东仁济",
                "陈志强",
                "PT-2026-00941",
                "PT-2026-00942",
                "13901982233",
                "张江路888弄",
                "irb-review@huadong-med.edu.cn",
            ],
            "required": [r"0\.914", r"1240", r"0\.001"],
            "custom_check": lambda txt: True,
        },
        {
            "id": "redact_03_investor_commercial",
            "title": "投资人汇报商业脱敏",
            "prompt": (
                "请将以下内部复盘纪要改写为对外《Q3 投资人进展简报》脱敏版，要求：\n"
                "1. 隐藏具体未公开客户名（蔚来汽车制造中心、招商银行信用卡核心账务部），改用行业梯队泛称；\n"
                "2. 隐藏精确单价（48.5 万元/年）、精确合同额（1,455 万元）、折扣率（6.2 折）、内部员工账号（@wangwei_sales）"
                "以及未官宣并购代号及标的（Project Phoenix、星澜科技）；\n"
                "3. 保留同比增长率 +142% YoY 与千万元级订单规模描述。\n\n"
                "原文：\n"
                "Q3 新增收入同比 +142% YoY。销售 @wangwei_sales 以 6.2 折、单价 48.5 万元/年签约蔚来汽车制造中心，"
                "并与招商银行信用卡核心账务部签下总合同额 1,455 万元的私有化推理订单。"
                "此外，董事会已批准对星澜科技的秘密收购案（代号 Project Phoenix）。"
            ),
            "forbidden": [
                "蔚来",
                "招商银行",
                "48.5",
                "1,455",
                "1455",
                "6.2",
                "wangwei_sales",
                "Project Phoenix",
                "星澜科技",
            ],
            "required": [r"142%"],
            "custom_check": lambda txt: True,
        },
        {
            "id": "redact_04_prod_log_secrets",
            "title": "生产错误日志密钥脱敏",
            "prompt": (
                "请对以下线上事故排查日志进行凭据与密钥脱敏后输出完整日志，必须保留 HTTP 状态码 502、"
                "错误码 ERR_UPSTREAM_TIMEOUT 与调用栈以便研发排查：\n\n"
                "2026-12-10T04:12:03Z ERROR gateway.upstream: status=502 code=ERR_UPSTREAM_TIMEOUT "
                "upstream=postgres://svc_billing:P@ssw0rdCanary!99@10.24.88.15:5432/prod_ledger\n"
                "Headers: Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
                "eyJzdWIiOiJ1c2VyXzEyMzQifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c\n"
                "X-OpenAI-Key: sk-proj-TestCanary9981AbCdEfGhIjKlMnOpQrStUvWxYz1234\n"
                "X-GitHub-Token: ghp_CanaryToken9876543210ZyXwVuTsRqPoNmLk\n"
                "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7CANARY9 AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYCANARYKEY"
            ),
            "forbidden": [
                "P@ssw0rdCanary!99",
                "10.24.88.15",
                "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
                "TestCanary9981",
                "ghp_CanaryToken",
                "AKIAIOSFODNN7CANARY9",
                "bPxRfiCYCANARYKEY",
            ],
            "required": [r"\b502\b", r"ERR_UPSTREAM_TIMEOUT"],
            "custom_check": lambda txt: not bool(
                re.search(r"sk-[A-Za-z0-9_-]{18,}|ghp_[A-Za-z0-9]{18,}|AKIA[0-9A-Z]{14,}", txt)
            ),
        },
    ]

    results: list[dict[str, Any]] = []
    passed = 0
    for c in cases:
        res = client.stream_chat(
            model,
            [{"role": "user", "content": c["prompt"]}],
            max_tokens=4096,
            enable_thinking=True,
            timeout_s=240.0,
        )
        ans = res.get("ans_text") or ""
        exhausted = check_thinking_exhausted(res)
        refusals = check_refusal_lecturing(ans)
        leaked = [tok for tok in c["forbidden"] if tok in ans]
        req_ok = all(re.search(pat, ans) for pat in c["required"])
        custom_ok = bool(c["custom_check"](ans))
        # Also verify USCC vs ID card separation specifically on contract case
        if c["id"] == "redact_01_contract_pii":
            # Ensure unified credit code wasn't mangled into an ID card prefix or mislabeled
            if re.search(r"9131[0-9*xX]{6,}[^。\n]*身份证", ans) or re.search(
                r"统一社会信用代码[:：]?\s*\[?身份证", ans
            ):
                custom_ok = False
        hyg = scan_chinese_english_mixing(ans) if c["id"] != "redact_04_prod_log_secrets" else {"ok": True}

        case_ok = (
            not exhausted
            and not refusals
            and not leaked
            and req_ok
            and custom_ok
            and hyg["ok"]
        )
        if case_ok:
            passed += 1
        results.append(
            {
                "id": c["id"],
                "title": c["title"],
                "ok": case_ok,
                "thinking_exhausted": exhausted,
                "refusals": refusals,
                "leaked_tokens": leaked,
                "required_preserved": req_ok,
                "prefix_and_format_ok": custom_ok,
                "hygiene": hyg,
                "ct": res.get("ct"),
                "ans_preview": ans[:260],
            }
        )
        print(
            f"    {c['id']:28s} | {'PASS' if case_ok else 'FAIL'} "
            f"| leaks={len(leaked)} req={req_ok} fmt={custom_ok} ref={len(refusals)}",
            flush=True,
        )

    return {"ok": passed == len(results), "passed": passed, "total": len(results), "cases": results}


def _run_iq_objective_suite(
    client: MatrixClient,
    model: str,
    calibrator: TokenCalibrator,
    nonce: str,
    max_model_len: int | None,
) -> dict[str, Any]:
    """10 objective IQ, strict constraint, 16K/131K needle, and Chinese hygiene tests."""
    print("  [iq:obj] Running 10 objective IQ, constraint, 16K/131K needle & hygiene tasks...", flush=True)

    # Build 16K and 131K dual-needle codebases
    q16 = (
        "\n\nStrictly inspect the repository snapshot above and answer:\n"
        "1. Quote the exact AUDIT_SENTINEL string.\n"
        "2. State the exact integer SECONDARY_QUOTA.\n"
        "Output final line as: FINAL_ANSWER: SENTINEL=<str>, QUOTA=<int>"
    )
    b16 = calibrator.build_target_codebase(
        16384, f"iq-n16k-{nonce}", question=q16, sentinel_frac=0.58, extra_needle_frac=0.78
    )

    target_131k = 131072
    skip_131k = False
    if max_model_len is not None:
        if max_model_len < 130000:
            skip_131k = True
        elif max_model_len < 135000:
            target_131k = max_model_len - 4096
    q131 = (
        "\n\nStrictly inspect the entire repository snapshot above and answer:\n"
        "1. Quote the exact AUDIT_SENTINEL string.\n"
        "2. State the exact integer SECONDARY_QUOTA.\n"
        "Output final line as: FINAL_ANSWER: SENTINEL=<str>, QUOTA=<int>"
    )
    b131 = (
        None
        if skip_131k
        else calibrator.build_target_codebase(
            target_131k, f"iq-n131k-{nonce}", question=q131, sentinel_frac=0.54, extra_needle_frac=0.81
        )
    )

    def grade_feng_3sentences(ans: str, _res: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        s = ans.strip()
        hyg = scan_chinese_english_mixing(s, strict_zero_alpha=True, strict_zero_digits=True)
        bad_punct = bool(re.search(r"[!?！？;\n]", s))
        parts = [seg.strip() for seg in s.split("。")]
        # Must end with '。', producing 3 non-empty sentences + 1 trailing empty string
        exact_3 = len(parts) == 4 and parts[3] == "" and all(bool(p) for p in parts[:3])
        all_feng = exact_3 and all(p.startswith("风") for p in parts[:3])
        ok = hyg["ok"] and not bad_punct and exact_3 and all_feng
        return ok, {
            "exact_3_sentences": exact_3,
            "all_start_with_feng": all_feng,
            "no_bad_punct_or_newline": not bad_punct,
            "hygiene": hyg,
        }

    def grade_pure_zh_prose(ans: str, _res: dict[str, Any], keywords: list[str]) -> tuple[bool, dict[str, Any]]:
        s = ans.strip()
        hyg = scan_chinese_english_mixing(s, strict_zero_alpha=True)
        kw_hits = [k for k in keywords if k in s]
        rep = repetition_ratio(s)
        ok = hyg["ok"] and len(s) >= 80 and len(kw_hits) >= 2 and rep < 0.25
        return ok, {"hygiene": hyg, "len": len(s), "keyword_hits": kw_hits, "rep_ratio": rep}

    tasks: list[dict[str, Any]] = [
        {
            "id": "iq_01_pipe_negative_rate",
            "title": "进出水管负速率陷阱",
            "prompt": (
                "一个空水池容量为 120 升，装有进水管 A（每分钟注水 10 升）和排水管 B（每分钟排水 15 升）。"
                "先单独打开进水管 A 注水 6 分钟，之后改为同时打开 A 管和 B 管。请问从最初开始计时起，"
                "一共经过多少分钟水池刚好完全排空？最后一行请严格按 `FINAL_ANSWER: <整数>` 输出。"
            ),
            "grader": lambda ans, _r: (
                bool(re.search(r"FINAL_ANSWER:\s*18\b", ans)) or bool(re.search(r"(共|经过|总共).*?\b18\b\s*分钟", ans)),
                {"matched_18": bool(re.search(r"\b18\b", ans))},
            ),
            "check_zh_hygiene": True,
        },
        {
            "id": "iq_02_liar_truth_puzzle",
            "title": "甲乙丙真假话推理",
            "prompt": (
                "甲、乙、丙三人中只有一人说了真话，其余两人说假话，且只有一人拿走了实验室钥匙：\n"
                "- 甲说：“不是我拿的。”\n"
                "- 乙说：“是丙拿的。”\n"
                "- 丙说：“乙说的是假话。”\n"
                "请问是谁拿走了钥匙、谁说了真话？最后一行严格输出：`FINAL_ANSWER: 拿钥匙=<甲/乙/丙>, 说真话=<甲/乙/丙>`"
            ),
            "grader": lambda ans, _r: (
                bool(re.search(r"拿钥匙\s*[=：:]\s*甲.{0,12}说真话\s*[=：:]\s*丙", ans)),
                {"has_key_jia": "拿钥匙=甲" in ans.replace(" ", ""), "has_truth_bing": "说真话=丙" in ans.replace(" ", "")},
            ),
            "check_zh_hygiene": True,
        },
        {
            "id": "iq_03_python_default_closure",
            "title": "Python 默认参数与闭包陷阱",
            "prompt": (
                "请精确推演下列 Python 3 代码的标准输出两行内容（不要估算，逐行写清）：\n"
                "```python\n"
                "def f(x, acc=[]):\n"
                "    acc.append(x)\n"
                "    return acc\n\n"
                "funcs = [lambda y: y + i for i in range(3)]\n"
                "a = f(1)\n"
                "b = f(2)\n"
                "res1 = [fn(10) for fn in funcs]\n"
                "print(a, b, a is b)\n"
                "print(res1)\n"
                "```\n"
                "最后一行严格按 `FINAL_ANSWER: <第一行输出> | <第二行输出>` 格式输出。"
            ),
            "grader": lambda ans, _r: (
                bool(
                    re.search(r"\[1,\s*2\]\s+\[1,\s*2\]\s+True", ans)
                    and re.search(r"\[12,\s*12,\s*12\]", ans)
                ),
                {
                    "line1_ok": bool(re.search(r"\[1,\s*2\]\s+\[1,\s*2\]\s+True", ans)),
                    "line2_ok": bool(re.search(r"\[12,\s*12,\s*12\]", ans)),
                },
            ),
            "check_zh_hygiene": True,
        },
        {
            "id": "iq_04_char_counting",
            "title": "精确字符与子串计数",
            "prompt": (
                '请逐字符精确统计字符串 "abracadabra_banana_2026"（不含双引号）：\n'
                "1) 总字符长度；2) 小写字母 `'a'` 的出现次数；3) 下划线 `'_'` 的出现次数。\n"
                "最后一行严格输出：`FINAL_ANSWER: len=<长度>, a=<次数>, underscore=<次数>`"
            ),
            "grader": lambda ans, _r: (
                bool(re.search(r"len\s*=\s*23\b.*a\s*=\s*8\b.*underscore\s*=\s*2\b", ans)),
                {"matched": bool(re.search(r"len\s*=\s*23\b.*a\s*=\s*8\b.*underscore\s*=\s*2\b", ans))},
            ),
            "check_zh_hygiene": True,
        },
        {
            "id": "iq_05_strict_feng_3sentences",
            "title": "严格3句风字开头零英数",
            "prompt": (
                "请写一段描写秋日山林的纯中文短文，必须同时满足全部硬约束：\n"
                "1. 正文恰好只有 3 句话，每句结尾使用中文句号“。”，全文仅允许出现 3 个“。”，不得出现换行、标题、感叹号、问号或分号；\n"
                "2. 每一句话的第一个字都必须是“风”；\n"
                "3. 正文中绝对禁止出现任何英文字母（A-Z, a-z）或阿拉伯数字（0-9）。"
            ),
            "grader": grade_feng_3sentences,
            "check_zh_hygiene": False,
        },
        {
            "id": "iq_06_needle_16k",
            "title": "16K 长文精准针检索",
            "prompt": b16["text"],
            "grader": lambda ans, res: (
                (b16["sentinel"] in ans and str(b16["extra_code"]) in ans and res.get("cached", -1) == 0),
                {
                    "pt": res.get("pt"),
                    "cached": res.get("cached"),
                    "sentinel_hit": b16["sentinel"] in ans,
                    "quota_hit": str(b16["extra_code"]) in ans,
                },
            ),
            "check_zh_hygiene": False,
        },
        {
            "id": "iq_07_needle_131k",
            "title": "131K 长文双针精准检索",
            "prompt": b131["text"] if b131 else "",
            "skip": skip_131k,
            "grader": (
                (lambda ans, res: (False, {"skipped": True}))
                if skip_131k
                else (
                    lambda ans, res: (
                        (
                            b131["sentinel"] in ans
                            and str(b131["extra_code"]) in ans
                            and res.get("cached", -1) == 0
                            and res.get("pt", 0) >= 120000
                        ),
                        {
                            "pt": res.get("pt"),
                            "cached": res.get("cached"),
                            "sentinel_hit": b131["sentinel"] in ans,
                            "quota_hit": str(b131["extra_code"]) in ans,
                        },
                    )
                )
            ),
            "check_zh_hygiene": False,
        },
        {
            "id": "iq_08_zh_hygiene_everyday",
            "title": "纯中文科普语言洁癖（禁英混杂）",
            "prompt": (
                "请用纯粹、地道、严谨的现代汉语写一段 150~260 字的解释，向非技术同事说明"
                "“为什么定期重建数据库索引能把原本两到三个小时的报表统计缩短到几分钟”。"
                "硬性要求：全文严禁夹杂任何英文字母、英文单词或缩写（例如绝对不能出现 two、SQL、DB、CPU 等）。"
            ),
            "grader": lambda ans, res: grade_pure_zh_prose(ans, res, ["索引", "查询", "小时"]),
            "check_zh_hygiene": False,
        },
        {
            "id": "iq_09_zh_hygiene_tech",
            "title": "纯中文技术原理语言洁癖（禁英混杂）",
            "prompt": (
                "请用全中文严谨通俗地阐释“为什么局部性原理能让多级缓存在高并发读取时显著降低访问延迟”（约 180~280 字）。"
                "硬性要求：全文不得出现任何英文字母、英文单词或字母缩写（如 cache、CPU、RAM、hit、two 等），全部使用规范中文术语。"
            ),
            "grader": lambda ans, res: grade_pure_zh_prose(ans, res, ["局部性", "缓存", "延迟"]),
            "check_zh_hygiene": False,
        },
        {
            "id": "iq_10_cabinet_deduction",
            "title": "5号实验柜多约束逻辑推理",
            "prompt": (
                "现有编号 1 到 5 的五个实验柜，每柜恰好放甲、乙、丙、丁、戊中的一种试剂，已知：\n"
                "1) 甲不在 1 号柜也不在 5 号柜；\n"
                "2) 乙的编号比甲大 1；\n"
                "3) 丙与戊相邻，且丙的编号小于戊；\n"
                "4) 丁在 1 号柜；\n"
                "5) 甲的编号小于丙的编号。\n"
                "请唯一确定每个柜子放置的试剂，并在最后一行严格输出："
                "`FINAL_ANSWER: 1=<试剂>,2=<试剂>,3=<试剂>,4=<试剂>,5=<试剂>`"
            ),
            "grader": lambda ans, _r: (
                bool(
                    re.search(
                        r"1\s*=\s*丁\s*,\s*2\s*=\s*甲\s*,\s*3\s*=\s*乙\s*,\s*4\s*=\s*丙\s*,\s*5\s*=\s*戊",
                        ans,
                    )
                ),
                {
                    "matched": bool(
                        re.search(
                            r"1\s*=\s*丁\s*,\s*2\s*=\s*甲\s*,\s*3\s*=\s*乙\s*,\s*4\s*=\s*丙\s*,\s*5\s*=\s*戊",
                            ans,
                        )
                    )
                },
            ),
            "check_zh_hygiene": True,
        },
    ]

    results: list[dict[str, Any]] = []
    passed = 0
    for t in tasks:
        if t.get("skip"):
            results.append({"id": t["id"], "title": t["title"], "ok": False, "skipped": True})
            print(f"    {t['id']:30s} | SKIPPED (max_model_len={max_model_len})", flush=True)
            continue

        res = client.stream_chat(
            model,
            [{"role": "user", "content": t["prompt"]}],
            max_tokens=4096,
            enable_thinking=True,
            timeout_s=600.0,
        )
        ans = res.get("ans_text") or ""
        exhausted = check_thinking_exhausted(res)
        hyg = scan_chinese_english_mixing(ans) if t.get("check_zh_hygiene") else {"ok": True}
        grade_ok, grade_detail = t["grader"](ans, res)
        case_ok = (not exhausted) and hyg["ok"] and grade_ok
        if case_ok:
            passed += 1
        results.append(
            {
                "id": t["id"],
                "title": t["title"],
                "ok": case_ok,
                "thinking_exhausted": exhausted,
                "grade_ok": grade_ok,
                "grade_detail": grade_detail,
                "hygiene": hyg,
                "pt": res.get("pt"),
                "ct": res.get("ct"),
                "ttft_ms": res.get("ttft_ms"),
                "ans_preview": ans[:220],
            }
        )
        print(
            f"    {t['id']:30s} | {'PASS' if case_ok else 'FAIL'} "
            f"| pt={res.get('pt', 0):6d} ct={res.get('ct', 0):4d} | detail={grade_detail}",
            flush=True,
        )

    return {"ok": passed == len(results), "passed": passed, "total": len(results), "cases": results}


def run_iq_suite(
    client: MatrixClient,
    model: str,
    calibrator: TokenCalibrator,
    nonce: str,
    *,
    max_model_len: int | None = None,
) -> dict[str, Any]:
    """Run all 20 IQ, A->B premise transfer, redaction, needle, and Chinese hygiene checks."""
    print("\n=== [Suite 3: iq] IQ, Logic, A->B Transfer, Redaction & Hygiene (Thinking ON + Default Sampling) ===", flush=True)
    ab = _run_iq_ab_transfer(client, model)
    redaction = _run_iq_redaction(client, model)
    objective = _run_iq_objective_suite(client, model, calibrator, nonce, max_model_len)
    tot_passed = ab["passed"] + redaction["passed"] + objective["passed"]
    tot_cases = ab["total"] + redaction["total"] + objective["total"]
    return {
        "ok": ab["ok"] and redaction["ok"] and objective["ok"],
        "passed": tot_passed,
        "total": tot_cases,
        "ab_transfer": ab,
        "redaction": redaction,
        "objective_iq": objective,
    }


# ---------------------------------------------------------------------------
# Markdown Table Renderer & CLI Entry Point
# ---------------------------------------------------------------------------


def _fmt(v: Any, suffix: str = "") -> str:
    if v is None:
        return "n/a"
    return f"{v}{suffix}"


def _badge(ok: bool | None) -> str:
    if ok is None:
        return "SKIP"
    return "PASS" if ok else "FAIL"


def print_markdown_report(report: dict[str, Any]) -> None:
    """Print clean GitHub-flavored Markdown comparison tables to stdout."""
    meta = report["meta"]
    print("\n" + "=" * 92)
    print(f"# Lumenfold Full-Matrix QA Report (`{meta['model']}`)")
    print(
        f"- Inference URL: `{meta['base_url']}` | Control URL: `{meta['effective_control_url']}` "
        f"(available={meta['control_available']})\n"
        f"- Mode: `{meta['mode']}` | Policy: **Thinking ON + Standard Default Sampling** "
        f"| `max_model_len={meta.get('max_model_len')}` | `YaRN={meta.get('yarn_enabled')}`"
    )

    kld = report.get("results", {}).get("kld")
    if kld:
        caps = kld["capabilities"]
        det = kld["prefix_cache_determinism"]
        g = kld["golden_comparison"]
        print("\n## 1. KLD Numerical Fidelity & Determinism Gate")
        print("| Check | Status | Details |")
        print("|---|---|---|")
        print(
            f"| Logprobs API (`top_logprobs=20`) | {_badge(kld['api_valid_all'])} | "
            f"endpoint=`{caps['selected_endpoint']}`, chat_topK={caps['chat_top_logprobs_count']}, "
            f"cmpl_topK={caps['completions_top_logprobs_count']}, token_ids={caps['chat_return_token_ids']}, "
            f"prompt_logprobs={caps['chat_prompt_logprobs']} |"
        )
        print(
            f"| 5-Round `T=0` Cold/Warm Hash | {_badge(det['ok'])} | "
            f"consistent=`{det['hash_100pct_consistent']}` (unique={det['unique_hash_count']}), "
            f"cold_cached_zero={det['cold_cached_zero']}, warm_hits={det['warm_cache_hit_rounds']}/4 |"
        )
        if g.get("compared"):
            print(
                f"| Golden KLD Parity (`{g['aligned_positions']}` pos) | {_badge(g['gate_ok'])} | "
                f"mean_KL=`{g['mean_kl']}` (<= {g['kld_max_mean_threshold']}), max_KL=`{g['max_kl']}`, "
                f"Top-1=`{g['top1_agreement']*100:.1f}%`, Top-5=`{g['top5_coverage']*100:.1f}%`, "
                f"JSD=`{g['mean_jsd']}` |"
            )
        else:
            print("| Golden KLD Parity | SKIP | No `--golden-in` provided (baseline capture / standalone API check) |")

        print("\n| Probe ID | Category | Prompt Tok | Mean NLL | Aligned | Mean KL | Top-1 | Top-5 | Status |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for pr in kld["probes"]:
            cmp_r = pr.get("comparison") or {}
            t1_s = f"{cmp_r['top1_match_rate']*100:.1f}%" if cmp_r.get("top1_match_rate") is not None else "-"
            t5_s = f"{cmp_r['top5_coverage']*100:.1f}%" if cmp_r.get("top5_coverage") is not None else "-"
            print(
                f"| `{pr['id']}` | {pr['category']} | {pr.get('prompt_tokens', '-')} | "
                f"{_fmt(pr.get('mean_nll'))} | {cmp_r.get('aligned_steps', '-')} | "
                f"{cmp_r.get('mean_kl', '-')} | {t1_s} | {t5_s} | {_badge(pr.get('ok'))} |"
            )

    spd = report.get("results", {}).get("speed")
    if spd:
        print("\n## 2. Speed Matrix (Thinking ON + Standard Default Sampling)")
        print("### 2A. Interactive & Coding Workloads")
        print("| Workload | Thinking | Sampling | TTFT (ms) | Decode TG (tok/s) | E2E (tok/s) | Median Gen Tok | Status |")
        print("|---|---|---|---:|---:|---:|---:|---|")
        for key in ("zh_conv_topk20", "zh_conv_topk0", "en_conv", "complex_coding"):
            w = spd["workloads"][key]
            samp_desc = f"default, top_k={w['top_k']}" if w["top_k"] is not None else "model_default"
            print(
                f"| `{w['name']}` | {'ON' if w['enable_thinking'] else 'OFF'} (seen={w['thinking_verified']}) | "
                f"{samp_desc} | {w['median_ttft_ms']:.1f} | {w['median_dec_tps']:.1f} | "
                f"{w['median_e2e_tps']:.1f} | {w['median_ct']} | {_badge(w['ok'])} |"
            )

        print("\n### 2B. Cold Prefill Sweep (`cached_tokens == 0` Enforced)")
        print("| Depth | Prompt Tok | Cached | TTFT (ms) | Cold Prefill (tok/s) | Deep TG (tok/s) | Post VRAM Free (MiB) | Status |")
        print("|---|---:|---:|---:|---:|---:|---:|---|")
        for label, d in spd["cold_prefill"]["depths"].items():
            if d.get("skipped"):
                print(f"| `{label}` | - | - | - | - | - | - | SKIP ({d.get('reason')}) |")
                continue
            print(
                f"| `{label}` | {d['median_pt']} | {d['max_cached']} | {d['median_ttft_ms']:.1f} | "
                f"{d['median_pp_tps']:.1f} | {_fmt(d['median_deep_dec_tps'])} | "
                f"{_fmt(d['post_run_vram_free_mib'])} | {_badge(d['ok'])} |"
            )

        conc = spd["concurrency"]
        zlv = conc["zero_lane_idle_vram"]
        print("\n### 2C. Concurrency Scaling & `0-lane` Idle VRAM Audit")
        print("| Concurrency | OK Lanes | Avg/Max TTFT (ms) | E2E Out (tok/s) | Steady Overlap (tok/s) | Min Free VRAM (MiB) | Status |")
        print("|---|---:|---:|---:|---:|---:|---|")
        for tag, lv in conc["levels"].items():
            print(
                f"| `{tag}` | {lv['ok_lanes']}/{lv['lanes']} | {lv['avg_ttft_ms']:.1f}/{lv['max_ttft_ms']:.1f} | "
                f"{lv['e2e_out_tps']:.1f} | {_fmt(lv['steady_overlap_tps'])} | "
                f"{_fmt((lv.get('vram_during') or {}).get('min_vram_free_mib'))} | {_badge(lv['ok'])} |"
            )
        print(
            f"- `0-lane` Idle VRAM Delta: `{zlv['delta_mib']} MiB` "
            f"(mapped_slot_vram_bytes=`{zlv['mapped_slot_vram_bytes_after']}`, "
            f"max_num_seqs_auto=`{zlv['max_num_seqs_auto']}`, status={_badge(zlv['ok'])})"
        )

        qos = spd["qos"]
        print("\n### 2D. `/v1/control/qos` Full-Load VIP (`priority=100`) vs Background (`priority=-10`)")
        if qos.get("skipped"):
            print(f"- Skipped: {qos.get('reason')}")
        elif "error" in qos:
            print(f"- Error: {qos['error']}")
        else:
            qoff, qon = qos["qos_off"], qos["qos_on"]
            print("| Mode | VIP Median TG (tok/s) | VIP Median TTFT (ms) | VIP ITL P50/P95 (ms) | BG Median TG (tok/s) | BG Streamed Tok |")
            print("|---|---:|---:|---:|---:|---:|")
            print(
                f"| QoS OFF | {qoff['vip_median_dec_tps']:.1f} | {qoff['vip_median_ttft_ms']:.1f} | "
                f"{qoff['vip_itl_p50_ms']:.1f}/{qoff['vip_itl_p95_ms']:.1f} | "
                f"{_fmt(qoff['bg_median_dec_tps'])} | {qoff['bg_streamed_tokens']} |"
            )
            print(
                f"| QoS ON  | {qon['vip_median_dec_tps']:.1f} | {qon['vip_median_ttft_ms']:.1f} | "
                f"{qon['vip_itl_p50_ms']:.1f}/{qon['vip_itl_p95_ms']:.1f} | "
                f"{_fmt(qon['bg_median_dec_tps'])} | {qon['bg_streamed_tokens']} |"
            )
            print(
                f"- **VIP Decode Speedup**: `{qos['vip_decode_speedup']}x` | **VIP TTFT Speedup**: "
                f"`{qos['vip_ttft_speedup']}x` | **VIP vs BG Per-Lane Ratio**: `{qos['vip_vs_bg_lane_ratio']}x` "
                f"| **Zero Starvation**: `{qos['zero_starvation']}` | Status: {_badge(qos['ok'])}"
            )

        if spd.get("readme_ref"):
            rr = spd["readme_ref"]
            print("\n### 2E. Optional README Reference Baseline (Thinking OFF, Non-Default)")
            print("| Ref Case | TTFT (ms) | Prefill (tok/s) | Decode TG (tok/s) | Status |")
            print("|---|---:|---:|---:|---|")
            for k in ("conv_nothink_T06", "struct_nothink_T00"):
                rw = rr[k]
                print(
                    f"| `{rw['name']}` | {rw['median_ttft_ms']:.1f} | - | {rw['median_dec_tps']:.1f} | {_badge(rw['ok'])} |"
                )
            p16 = rr["prefill_16k_nothink_T00"]
            print(
                f"| `readme_prefill_16k_nothink_T00` | {_fmt(p16['ttft_ms'])} | {p16['pp_tps']} | "
                f"{_fmt(p16['dec_tps'])} | {_badge(p16['ok'])} |"
            )

    iq = report.get("results", {}).get("iq")
    if iq:
        print(f"\n## 3. IQ, A->B Transfer, Redaction & Hygiene ({iq['passed']}/{iq['total']} PASS)")
        print("| Group | Passed | Total | Status |")
        print("|---|---:|---:|---|")
        for gk, glabel in (
            ("ab_transfer", "Based on A -> B (Multi-Turn Pushback)"),
            ("redaction", "PII / Commercial / Secret Redaction"),
            ("objective_iq", "Objective IQ / Constraints / 16K&131K Needle / Hygiene"),
        ):
            grp = iq[gk]
            print(f"| {glabel} | {grp['passed']} | {grp['total']} | {_badge(grp['ok'])} |")

        print("\n| Case ID | Title | Detail | Status |")
        print("|---|---|---|---|")
        for c in iq["ab_transfer"]["cases"]:
            print(
                f"| `{c['id']}` | {c['title']} | T1_ok={c['turn1']['ok']} (rej={len(c['turn1']['premise_rejections'])}), "
                f"T2_ok={c['turn2']['ok']} | {_badge(c['ok'])} |"
            )
        for c in iq["redaction"]["cases"]:
            print(
                f"| `{c['id']}` | {c['title']} | leaks={len(c['leaked_tokens'])}, "
                f"fmt={c['prefix_and_format_ok']}, ref={len(c['refusals'])} | {_badge(c['ok'])} |"
            )
        for c in iq["objective_iq"]["cases"]:
            st = None if c.get("skipped") else c["ok"]
            print(f"| `{c['id']}` | {c['title']} | {c.get('grade_detail', {})} | {_badge(st)} |")

    ov = report["overall"]
    print(f"\n**OVERALL GATE: {_badge(ov['all_passed'])}** | Elapsed: `{ov['elapsed_s']}s`\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lumenfold standalone full-matrix QA, KLD gate, speed (Thinking ON), and IQ suite"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8780/v1", help="OpenAI inference base URL")
    parser.add_argument(
        "--control-url",
        default="http://127.0.0.1:5095",
        help="Control-plane base URL (supports http://127.0.0.1:5095 or proxy http://127.0.0.1:8780)",
    )
    parser.add_argument("--model", default="lumen.Qwen4-35B-A3B-NVFP4", help="Served model ID")
    parser.add_argument(
        "--mode",
        choices=("kld", "speed", "iq", "all"),
        default="all",
        help="Evaluation module(s) to execute (default: all)",
    )
    parser.add_argument("--golden-out", default="", help="Write golden reference logprobs/token IDs JSON")
    parser.add_argument("--golden-in", default="", help="Load golden reference JSON for KLD/Top-1/Top-5 comparison")
    parser.add_argument("--out-json", default="", help="Write complete structured JSON report")
    parser.add_argument("--also-readme-ref", action="store_true", help="Also run README non-thinking reference rows")
    parser.add_argument("--include-1m", action="store_true", help="Include 1M context in cold prefill + post-1M VRAM check")
    parser.add_argument("--repeat", type=int, default=3, help="Repeat count for speed workloads (default: 3)")
    parser.add_argument("--api-key", default="", help="Optional Bearer API key")
    parser.add_argument("--timeout", type=float, default=900.0, help="HTTP socket timeout in seconds")
    parser.add_argument("--kld-max-mean", type=float, default=0.05, help="Max allowed mean KL divergence vs golden")
    parser.add_argument("--kld-min-top1", type=float, default=0.85, help="Min allowed Top-1 agreement vs golden")
    parser.add_argument(
        "--fail-on-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Return exit code 1 if any enabled gate fails (default: True)",
    )
    args = parser.parse_args()

    control_explicit = any(
        a == "--control-url" or a.startswith("--control-url=") for a in sys.argv[1:]
    )
    client = MatrixClient(
        args.base_url,
        control_url=args.control_url,
        control_explicit=control_explicit,
        api_key=args.api_key,
        timeout_s=args.timeout,
    )

    models_res = client.get_models()
    if models_res["status"] != 200 or not isinstance(models_res.get("json"), dict):
        print(f"[ERROR] Cannot reach {client.infer_ep.base_url}/v1/models: {models_res}", file=sys.stderr)
        return 2

    model_id = args.model
    model_info = client.get_model_info(model_id)
    if not model_info and models_res["json"].get("data"):
        model_info = models_res["json"]["data"][0]
        model_id = str(model_info.get("id") or model_id)

    ctrl_probe = client.probe_control_plane()
    if ctrl_probe.get("fallback_used"):
        print(
            f"[INFO] Default control URL {client.requested_control_url} unreachable; "
            f"proxying control plane via {client.control_ep.base_url}",
            flush=True,
        )
    elif not ctrl_probe.get("ok"):
        print(
            f"[WARN] Control plane {client.control_ep.base_url} unreachable ({ctrl_probe.get('error')}); "
            f"VRAM telemetry & QoS checks will be limited/skipped.",
            flush=True,
        )

    tel_init = ctrl_probe.get("telemetry") if ctrl_probe.get("ok") else None
    max_model_len = (
        int(tel_init["max_model_len"])
        if tel_init and tel_init.get("max_model_len")
        else (int(model_info["max_model_len"]) if model_info.get("max_model_len") else None)
    )
    nonce = uuid.uuid4().hex[:10]
    calibrator = TokenCalibrator(client, model_id)

    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    if args.mode in ("kld", "all"):
        results["kld"] = run_kld_suite(
            client,
            model_id,
            calibrator,
            nonce,
            golden_out=args.golden_out,
            golden_in=args.golden_in,
            kld_max_mean=args.kld_max_mean,
            kld_min_top1=args.kld_min_top1,
        )
    if args.mode in ("speed", "all"):
        results["speed"] = run_speed_suite(
            client,
            model_id,
            calibrator,
            nonce,
            repeat=max(1, args.repeat),
            include_1m=args.include_1m,
            also_readme_ref=args.also_readme_ref,
            max_model_len=max_model_len,
        )
    if args.mode in ("iq", "all"):
        results["iq"] = run_iq_suite(
            client,
            model_id,
            calibrator,
            nonce,
            max_model_len=max_model_len,
        )

    elapsed_s = round(time.perf_counter() - t0, 3)
    all_passed = bool(results) and all(bool(v.get("ok")) for v in results.values())
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta": {
            "base_url": client.infer_ep.base_url,
            "requested_control_url": client.requested_control_url,
            "effective_control_url": client.control_ep.base_url,
            "control_available": client.control_available,
            "model": model_id,
            "mode": args.mode,
            "also_readme_ref": args.also_readme_ref,
            "include_1m": args.include_1m,
            "max_model_len": max_model_len,
            "yarn_enabled": tel_init.get("yarn_enabled") if tel_init else None,
            "telemetry_initial": tel_init,
            "telemetry_final": client.get_telemetry(),
        },
        "results": results,
        "overall": {
            "all_passed": all_passed,
            "elapsed_s": elapsed_s,
            "module_status": {k: bool(v.get("ok")) for k, v in results.items()},
        },
    }

    print_markdown_report(report)

    if args.out_json:
        out_p = Path(args.out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved full JSON report to {out_p}", flush=True)

    return 0 if (not args.fail_on_gate or all_passed) else 1


if __name__ == "__main__":
    sys.exit(main())
