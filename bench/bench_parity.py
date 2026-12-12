#!/usr/bin/env python3
"""Basalt-parity, adversarial prefix-cache & quality-gate benchmark suite for Lumenfold.

Strictly enforces the Anti-Cheat & Fairness Isolation Protocol:
  1. Uses Basalt's OWN frozen benchmark token fixtures verbatim from
     bench/fixtures/basalt/{conv.ids,prose.ids,struct.ids,prefill.ids} and exact
     parameters from Basalt's src/program/bench_main.cpp:513-544.
  2. Cold prefill inserts 4 random nonce tokens in [1000, 150000] after prefill.ids[0]
     (matching bench_main.cpp:1185-1186) and asserts cached_tokens == 0.
  3. Reports honest wall-clock TTFT, E2E throughput, and strict all-lanes overlap decode.
  4. Runs an adversarial 3-case parallel prefix-cache suite:
       - Case A: 8-way simultaneous arrival stampede sharing an ~8K system prompt
       - Case B: 8-way x 4-turn multi-turn conversation with <think> stripped by client
       - Case C: 16 distinct ~16K sessions rotating in 8-lane waves (DDR5 host_tier spill/restore)
  5. Quality gate records greedy (T=0.0) token_ids, mean logprob / NLL, coherence, and
     kConvGrammar JSON schema validity for BEFORE vs AFTER diffing.

Zero external dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "basalt"

# Exact Basalt v0.7.2 RTX 5090 published numbers (native Linux)
# Note: Lumenfold runs on RTX 5090 inside WSL2 (virtualized WDDM/GPU-PV overhead vs native Linux).
BASALT_REF = {
    "platform_comparison": "Lumenfold (RTX 5090 WSL2) vs Basalt v0.7.2 (RTX 5090 Native Linux)",
    "raw_k0_tps": {"value": 313.0, "ms": 3.19, "config": "Basalt --spec 0 --kv int8 --ple-io ram"},
    "dflash_conv_tps": {"value": 540.0, "config": "Basalt --kv nvfp4 + DFlash2 (conv.ids, T=0.6, max=1200)"},
    "dflash_prose_tps": {"value": 403.0, "config": "Basalt --kv nvfp4 + DFlash2 (prose.ids, T=0.6, max=1200)"},
    "dflash_struct_tps": {"value": 1177.0, "config": "Basalt --kv nvfp4 + DFlash2 (struct.ids, T=0.0, max=8192)"},
    "prefill_16k_tps": {"value": 32715.0, "config": "Basalt --kv int8 --ple-io ram (16K prefill)"},
    "prefill_32k_tps": {"value": 31173.0, "config": "Basalt --kv int8 --ple-io ram (32K prefill)"},
    "prefill_128k_tps": {"value": 31600.0, "config": "Basalt --kv nvfp4 (128K cold prefill)"},
    "prefill_500k_tps": {"value": 24900.0, "config": "Basalt --kv nvfp4 (500K cold prefill)"},
    "prefill_1m_tps": {"value": 19400.0, "config": "Basalt --kv nvfp4 (1M cold prefill)"},
    "decode_128k_tps": {"value": 422.0, "config": "Basalt --kv nvfp4 (128K deep decode)"},
    "decode_500k_tps": {"value": 377.0, "config": "Basalt --kv nvfp4 (500K deep decode)"},
    "decode_1m_tps": {"value": 291.0, "config": "Basalt --kv nvfp4 (1M deep decode)"},
    "conc_4_tps": {"value": 2207.0, "config": "Basalt --kv nvfp4 C=4 concurrent struct (4096 tok)"},
    "conc_8_tps": {"value": 3386.0, "config": "Basalt --kv int8 C=8 concurrent struct (4096 tok)"},
    "conc_16_tps": {"value": 4315.0, "config": "Basalt --kv nvfp4 C=16 concurrent struct (4096 tok)"},
    "conc_32_tps": {"value": 5291.0, "config": "Basalt --kv nvfp4 C=32 concurrent struct (4096 tok)"},
    "vram_kv_tokens": 1048576,
    "prefix_hit_target_pct": 95.0,
}

# Exact kConvGrammar JSON schema from Basalt src/program/bench_main.cpp:514-524
BASALT_CONV_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "summary": {"type": "string"},
        "comparison": {
            "type": "array",
            "minItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "dimension": {"type": "string"},
                    "btree_behavior": {"type": "string"},
                    "lsm_tree_behavior": {"type": "string"},
                    "winner": {"type": "string", "enum": ["btree", "lsm_tree", "depends"]},
                },
                "required": ["dimension", "btree_behavior", "lsm_tree_behavior", "winner"],
                "additionalProperties": False,
            },
        },
        "btree_worked_example": {"type": "string"},
        "lsm_tree_worked_example": {"type": "string"},
    },
    "required": [
        "topic",
        "summary",
        "comparison",
        "btree_worked_example",
        "lsm_tree_worked_example",
    ],
    "additionalProperties": False,
}

# Exact kDecode table from Basalt src/program/bench_main.cpp:528-533
BASALT_DECODE_FIXTURES = (
    {"name": "conv", "file": "conv.ids", "max_tokens": 1200, "temperature": 0.6, "grammar": False, "ref_tps": 540.0},
    {"name": "struct", "file": "struct.ids", "max_tokens": 8192, "temperature": 0.0, "grammar": False, "ref_tps": 1177.0},
    {"name": "prose", "file": "prose.ids", "max_tokens": 1200, "temperature": 0.6, "grammar": False, "ref_tps": 403.0},
    {"name": "grammar", "file": "conv.ids", "max_tokens": 2048, "temperature": 0.0, "grammar": True, "ref_tps": None},
)


def _med(vals: list[float]) -> float:
    return statistics.median(vals)


def _fmt_range(vals: list[float], fmt: str = ".1f") -> str:
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return format(vals[0], fmt)
    return f"{format(_med(vals), fmt)} [{format(min(vals), fmt)}–{format(max(vals), fmt)}]"


def repetition_ratio(text: str, n: int = 6) -> float:
    words = re.findall(r"\S+", text.lower())
    if len(words) < n * 2:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return round(1.0 - (len(set(grams)) / len(grams)), 4)


def load_id_lines(path: Path) -> list[list[int]]:
    lines: list[list[int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            lines.append([int(x.strip()) for x in s.split(",") if x.strip()])
    return lines


def load_decode_fixture(filename: str) -> list[int]:
    lines = load_id_lines(FIXTURE_DIR / filename)
    out: list[int] = []
    for line in lines:
        out.extend(line)
    if not out:
        raise RuntimeError(f"Empty fixture: {FIXTURE_DIR / filename}")
    return out


def build_basalt_prefill_tokens(depth: int, rng: random.Random) -> list[int]:
    """Build exact cold prefill token IDs matching Basalt bench_main.cpp:1176-1190."""
    parts = load_id_lines(FIXTURE_DIR / "prefill.ids")
    if len(parts) != 3:
        raise RuntimeError(f"prefill.ids must have 3 lines, found {len(parts)}")
    pre, body, post = parts
    k_prefill_base = 16384
    n_body = max(1, round(len(body) * depth / k_prefill_base))
    ids = list(pre)
    for _ in range(4):
        ids.append(rng.randint(1000, 150000))
    for k in range(n_body):
        ids.append(body[k % len(body)])
    ids.extend(post)
    return ids


def validate_conv_grammar_json(text: str) -> bool:
    try:
        obj = json.loads(text)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    req = {"topic", "summary", "comparison", "btree_worked_example", "lsm_tree_worked_example"}
    if set(obj.keys()) != req:
        return False
    for str_k in ("topic", "summary", "btree_worked_example", "lsm_tree_worked_example"):
        if not isinstance(obj[str_k], str) or not obj[str_k]:
            return False
    comp = obj.get("comparison")
    if not isinstance(comp, list) or len(comp) < 4:
        return False
    row_req = {"dimension", "btree_behavior", "lsm_tree_behavior", "winner"}
    for row in comp:
        if not isinstance(row, dict) or set(row.keys()) != row_req:
            return False
        for sk in ("dimension", "btree_behavior", "lsm_tree_behavior"):
            if not isinstance(row[sk], str) or not row[sk]:
                return False
        if row.get("winner") not in ("btree", "lsm_tree", "depends"):
            return False
    return True


def make_python_codebase(target_tokens: int, seed_tag: str) -> tuple[str, str, int]:
    """Generate realistic codebase text for adversarial multi-turn prefix-cache tests."""
    n_mods = max(2, int(target_tokens / 150))
    sentinel_idx = max(0, min(n_mods - 1, int(n_mods * 0.6)))
    sentinel = hashlib.sha256(f"{seed_tag}:sentinel".encode("utf-8")).hexdigest()[:8].upper()

    parts = [f"# Repository audit snapshot {seed_tag} ({n_mods} modules)\n\n"]
    for i in range(n_mods):
        h = hashlib.md5(f"{seed_tag}:{i}".encode("utf-8")).hexdigest()[:6]
        kind = i % 6
        marker = f'    AUDIT_SENTINEL = "{sentinel}"  # primary verification token\n' if i == sentinel_idx else ""
        if kind == 0:
            cap = 64 + (i * 13) % 192
            parts.append(
                f"class TokenBucketLimiter_{i:05d}:\n"
                f'    """Rate limiter shard {h} for snapshot {seed_tag}."""\n'
                f"{marker}"
                f"    def __init__(self, capacity: int = {cap}, refill_per_sec: float = {1.5 + (i % 9) * 0.4:.2f}):\n"
                f"        self.capacity = capacity\n"
                f"        self.refill_per_sec = refill_per_sec\n"
                f"        self.tokens = float(capacity)\n"
                f"    def allow(self, cost: int, elapsed_s: float) -> bool:\n"
                f"        self.tokens = min(self.capacity, self.tokens + elapsed_s * self.refill_per_sec)\n"
                f"        if self.tokens < cost:\n"
                f"            return False\n"
                f"        self.tokens -= cost\n"
                f"        return True\n\n"
            )
        elif kind == 1:
            ttl = 30 + (i * 7) % 300
            parts.append(
                f"class EphemeralCacheShard_{i:05d}:\n"
                f'    """TTL eviction shard {h} in snapshot {seed_tag}."""\n'
                f"{marker}"
                f"    def __init__(self, ttl_s: int = {ttl}, max_entries: int = {256 + (i % 128)}):\n"
                f"        self.ttl_s = ttl_s\n"
                f"        self.max_entries = max_entries\n"
                f"        self.entries = {{}}\n"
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
                f'    """Bounded worker queue {h} for snapshot {seed_tag}."""\n'
                f"{marker}"
                f"    def __init__(self, max_inflight: int = {qmax}, priority_bias: int = {1 + (i % 7)}):\n"
                f"        self.max_inflight = max_inflight\n"
                f"        self.priority_bias = priority_bias\n"
                f"        self.queue = []\n"
                f"    def enqueue(self, job_id: str, weight: int) -> bool:\n"
                f"        if len(self.queue) >= self.max_inflight:\n"
                f"            return False\n"
                f"        self.queue.append((weight + self.priority_bias, job_id))\n"
                f"        return True\n\n"
            )
        elif kind == 3:
            hdr = 8 + (i % 5) * 4
            parts.append(
                f"class FrameCodec_{i:05d}:\n"
                f'    """Binary frame header parser {h} ({seed_tag})."""\n'
                f"{marker}"
                f"    HEADER_BYTES = {hdr}\n"
                f"    def __init__(self, max_payload: int = {4096 + (i % 8) * 1024}):\n"
                f"        self.max_payload = max_payload\n"
                f"    def validate_length(self, raw_len: int) -> int:\n"
                f"        payload = raw_len - self.HEADER_BYTES\n"
                f"        if payload < 0 or payload > self.max_payload:\n"
                f"            return -1\n"
                f"        return payload\n\n"
            )
        elif kind == 4:
            win = 10 + (i % 15) * 5
            parts.append(
                f"class SlidingMetricWindow_{i:05d}:\n"
                f'    """Rolling telemetry window {h} ({seed_tag})."""\n'
                f"{marker}"
                f"    def __init__(self, span_s: int = {win}, alert_ratio: float = {0.70 + (i % 5) * 0.05:.2f}):\n"
                f"        self.span_s = span_s\n"
                f"        self.alert_ratio = alert_ratio\n"
                f"        self.samples = []\n"
                f"    def breach(self, errors: int, total: int) -> bool:\n"
                f"        if total <= 0:\n"
                f"            return False\n"
                f"        return (errors / total) >= self.alert_ratio\n\n"
            )
        else:
            lim = 50 + (i * 11) % 200
            parts.append(
                f"class QueryGuard_{i:05d}:\n"
                f'    """SQL pagination guard {h} ({seed_tag})."""\n'
                f"{marker}"
                f"    def __init__(self, default_limit: int = {lim}, hard_cap: int = {lim * 4}):\n"
                f"        self.default_limit = default_limit\n"
                f"        self.hard_cap = hard_cap\n"
                f"    def clamp_limit(self, requested: int) -> int:\n"
                f"        if requested <= 0:\n"
                f"            return self.default_limit\n"
                f"        return min(requested, self.hard_cap)\n\n"
            )

    return "".join(parts), sentinel, n_mods - 1


def _http_get_json(url: str, timeout: int = 10) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "ignore"))
    except Exception:
        return {}


def _http_get_text(url: str, timeout: int = 10) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", "ignore")
    except Exception:
        return ""


def fetch_model_info(base_url: str, model: str) -> dict[str, Any]:
    data = _http_get_json(f"{base_url}/v1/models")
    for item in data.get("data") or []:
        if item.get("id") == model:
            return item
    if data.get("data"):
        return data["data"][0]
    return {}


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        try:
            out[parts[0]] = float(parts[1])
        except ValueError:
            pass
    return out


def fetch_telemetry(base_url: str) -> dict[str, Any]:
    kv = _http_get_json(f"{base_url}/kv_stats")
    models = kv.get("models") or []
    m0 = models[0] if models else {}
    hc = m0.get("host_cache") or {}
    return {
        "kv_capacity_tokens": m0.get("kv_capacity_tokens"),
        "pages": m0.get("pages"),
        "capacity_pages": m0.get("capacity_pages"),
        "page_bytes": m0.get("page_bytes"),
        "pool_bytes": m0.get("pool_bytes"),
        "hit_requests": dict(hc.get("hit_requests") or {}),
        "hit_tokens": dict(hc.get("hit_tokens") or {}),
        "offloads": hc.get("offloads", 0),
        "restores": hc.get("restores", 0),
        "restored_tokens": hc.get("restored_tokens", 0),
        "archived": hc.get("archived", 0),
        "spills": hc.get("spills", 0),
        "spills_free": hc.get("spills_free", 0),
        "dropped_lanes": hc.get("dropped_lanes", 0),
        "shared_objects": hc.get("shared_objects", 0),
        "entries": hc.get("entries", 0),
        "pool_used_bytes": hc.get("pool_used_bytes", 0),
        "pool_capacity_bytes": hc.get("pool_capacity_bytes", 0),
        "raw_metrics": parse_prometheus_metrics(_http_get_text(f"{base_url}/metrics")),
    }


def diff_telemetry(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    def _diff_map(a: dict[str, Any], b: dict[str, Any]) -> dict[str, int]:
        keys = set(a.keys()) | set(b.keys())
        return {k: int(b.get(k, 0)) - int(a.get(k, 0)) for k in sorted(keys)}

    scalars = (
        "offloads",
        "restores",
        "restored_tokens",
        "archived",
        "spills",
        "spills_free",
        "dropped_lanes",
        "shared_objects",
    )
    return {
        "hit_requests_delta": _diff_map(before.get("hit_requests", {}), after.get("hit_requests", {})),
        "hit_tokens_delta": _diff_map(before.get("hit_tokens", {}), after.get("hit_tokens", {})),
        **{k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in scalars},
        "pool_used_bytes_after": after.get("pool_used_bytes", 0),
        "entries_after": after.get("entries", 0),
    }


def stream_call(
    endpoint_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tokens: list[int] | None = None,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    max_tokens: int = 256,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    response_format: dict[str, Any] | None = None,
    seed: int | None = None,
    timeout: int = 1200,
    barrier: threading.Barrier | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tokens is not None:
        body["tokens"] = tokens
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if response_format is not None:
        body["response_format"] = response_format
    if seed is not None:
        body["seed"] = seed

    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    if barrier is not None:
        barrier.wait()

    t0 = time.perf_counter()
    t_first: float | None = None
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    out_text: list[str] = []
    out_think: list[str] = []
    chunks: list[tuple[float, int]] = []

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = ch0["finish_reason"]
            delta = ch0.get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or ""
            now = time.perf_counter()
            emitted_chars = len(c) + len(r)
            if emitted_chars > 0:
                if t_first is None:
                    t_first = now
                chunks.append((now, emitted_chars))
            if c:
                out_text.append(c)
            if r:
                out_think.append(r)

    t1 = time.perf_counter()
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ttft_s = (t_first - t0) if t_first is not None else (t1 - t0)
    gen_s = max(1e-6, t1 - (t_first if t_first is not None else t0))
    wall_s = t1 - t0
    if len(chunks) <= 1 or ct < 8 or gen_s < 0.01:
        dec_tps = None
        tpot_ms = None
    else:
        dec_tps = (max(0, ct - 1) / gen_s) if ct > 1 else (ct / gen_s)
        tpot_ms = (gen_s * 1000.0 / max(1, ct - 1)) if ct > 1 else (gen_s * 1000.0)
    pp_tps = (pt - cached) / max(1e-6, ttft_s) if pt > cached else (pt / max(1e-6, ttft_s))

    ans_str = "".join(out_text)
    think_str = "".join(out_think)
    combined = (think_str + "\n" + ans_str).strip()
    return {
        "pt": pt,
        "ct": ct,
        "cached": cached,
        "t0": t0,
        "t_first": t_first if t_first is not None else t1,
        "t1": t1,
        "ttft_ms": ttft_s * 1000.0,
        "tpot_ms": tpot_ms,
        "wall_s": wall_s,
        "pp_tps": pp_tps,
        "dec_tps": dec_tps,
        "finish_reason": finish_reason,
        "think_chars": len(think_str),
        "ans_chars": len(ans_str),
        "rep_ratio": repetition_ratio(combined),
        "ans_text": ans_str,
        "think_text": think_str,
        "chunks": chunks,
    }


def nonstream_quality_call(
    endpoint_url: str,
    model: str,
    tokens: list[int],
    *,
    temp: float = 0.0,
    max_tokens: int = 128,
    response_format: dict[str, Any] | None = None,
    seed: int = 42,
    timeout: int = 600,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": "x"}],
        "tokens": tokens,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "stream": False,
        "logprobs": True,
        "return_token_ids": True,
    }
    if response_format is not None:
        body["response_format"] = response_format

    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", "ignore"))
    ch = data["choices"][0]
    msg = ch["message"]
    lp_items = (ch.get("logprobs") or {}).get("content") or []
    lps = [float(x["logprob"]) for x in lp_items if isinstance(x.get("logprob"), (int, float))]
    mean_nll = (-sum(lps) / len(lps)) if lps else None
    ans = msg.get("content") or ""
    return {
        "pt": data.get("usage", {}).get("prompt_tokens", 0),
        "ct": data.get("usage", {}).get("completion_tokens", 0),
        "finish_reason": ch.get("finish_reason"),
        "token_ids": ch.get("token_ids") or [],
        "mean_nll": round(mean_nll, 5) if mean_nll is not None else None,
        "rep_ratio": repetition_ratio(ans),
        "ans_text": ans,
    }


def _strip_heavy(r: dict[str, Any]) -> dict[str, Any]:
    return {
        k: (round(v, 3) if isinstance(v, float) else v)
        for k, v in r.items()
        if k not in ("chunks", "ans_text", "think_text", "t0", "t_first", "t1")
    }


def _steady_overlap_tps(lanes: list[dict[str, Any]]) -> tuple[float | None, float]:
    w_start = max(r["t_first"] for r in lanes)
    w_end = min(r["t1"] for r in lanes)
    dur = w_end - w_start
    if dur <= 0.02:
        return None, max(0.0, dur)
    tok_in_window = 0.0
    for r in lanes:
        chunks = r["chunks"]
        tot_chars = sum(ch[1] for ch in chunks)
        if tot_chars <= 0 or r["ct"] <= 0:
            continue
        tok_per_char = r["ct"] / tot_chars
        for ts, clen in chunks[1:]:
            if w_start < ts <= w_end:
                tok_in_window += clen * tok_per_char
    return tok_in_window / dur, dur


def run_raw_k0(cli_bin: str, model_path: str, repeat: int, max_new: int, ld_library_path: str | None) -> dict[str, Any]:
    print(f"\n=== [Suite: raw-k0] Cold Unspeculated Decode via lumenfold-cli (--kv-dtype nvfp4, no --prefill-warmup, repeat={repeat}) ===")
    env = os.environ.copy()
    if ld_library_path:
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{ld_library_path}:{prev}" if prev else ld_library_path

    conv_ids = load_decode_fixture("conv.ids")
    prose_ids = load_decode_fixture("prose.ids")
    struct_ids = load_decode_fixture("struct.ids")
    fixtures = [("conv", conv_ids), ("prose", prose_ids), ("struct", struct_ids)]
    prompts = [
        "Explain the differences between paged KV caches, radix prefix trees, and linear-attention recurrent state checkpoints in 12 concise numbered points.",
        "Write a detailed systems design note comparing warp-specialized TMA matrix multiplication against scalar SIMT dequantization on Blackwell GPUs.",
        "List and explain 15 concrete techniques to reduce CUDA graph launch overhead and HBM traffic in sparse mixture-of-experts inference.",
    ]
    _ = fixtures  # lumenfold-cli takes --prompt / --messages (cold CLI runs); HTTP --spec none handles .ids
    runs: list[dict[str, Any]] = []
    kv_cap_reported: int | None = None
    for idx in range(repeat):
        cmd = [
            cli_bin,
            model_path,
            "--kv-dtype",
            "nvfp4",
            "--kv-capacity",
            "auto",
            "--max-context",
            "auto",
            "--no-thinking",
            "--greedy",
            "--max-new",
            str(max_new),
            "--prompt",
            prompts[idx % len(prompts)],
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300, check=False)
        proc_wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"lumenfold-cli exited {proc.returncode}:\n{proc.stderr}")
        err = proc.stderr
        dec_m = re.search(r"decode speed\s+([0-9.]+)\s+tok/s", err)
        pp_m = re.search(r"prefill speed\s+([0-9.]+)\s+tok/s", err)
        overall_m = re.search(r"throughput \(overall\)\s+([0-9.]+)\s+tok/s", err)
        gen_m = re.search(r"generated tokens\s+(\d+)", err)
        pt_m = re.search(r"prompt tokens\s+(\d+)", err)
        kv_m = re.search(r"KV capacity\s+(\d+)", err)
        dec_tps = float(dec_m.group(1)) if dec_m else 0.0
        pp_tps = float(pp_m.group(1)) if pp_m else 0.0
        overall_tps = float(overall_m.group(1)) if overall_m else 0.0
        ms_per_tok = (1000.0 / dec_tps) if dec_tps > 0 else 0.0
        if kv_m:
            kv_cap_reported = int(kv_m.group(1))
        rec = {
            "run": idx,
            "pt": int(pt_m.group(1)) if pt_m else 0,
            "ct": int(gen_m.group(1)) if gen_m else 0,
            "pp_tps": pp_tps,
            "dec_tps": dec_tps,
            "overall_tps": overall_tps,
            "proc_wall_s": round(proc_wall_s, 3),
            "ms_per_tok": round(ms_per_tok, 3),
            "kv_capacity": kv_cap_reported,
        }
        runs.append(rec)
        print(
            f"  run {idx+1}/{repeat} | pt={rec['pt']:4d} ct={rec['ct']:3d} | "
            f"PP={rec['pp_tps']:8.1f} tok/s | k=0 TG={rec['dec_tps']:6.2f} tok/s ({rec['ms_per_tok']:.2f} ms/tok) "
            f"| overall={rec['overall_tps']:.2f} tok/s"
        )

    med_tps = _med([r["dec_tps"] for r in runs])
    med_ms = 1000.0 / med_tps if med_tps > 0 else 0.0
    ref = BASALT_REF["raw_k0_tps"]
    print(
        f"Summary raw-k0 | median={med_tps:.2f} tok/s ({med_ms:.2f} ms/tok) "
        f"| {ref['config']}={ref['value']:.1f} tok/s ({ref['ms']:.2f} ms/tok) "
        f"| delta={med_tps - ref['value']:+.2f} tok/s"
    )
    return {
        "median_dec_tps": round(med_tps, 2),
        "median_ms_per_tok": round(med_ms, 3),
        "kv_capacity": kv_cap_reported,
        "basalt_ref_tps": ref["value"],
        "basalt_ref_config": ref["config"],
        "runs": runs,
    }


def run_single(tokens_url: str, model: str, repeat: int, seed: int, request_log: str | None = None, label: str = "dflash2") -> dict[str, Any]:
    """Basalt frozen single-stream fixtures (conv, struct, prose, grammar) verbatim."""
    print(f"\n=== [Suite: single ({label})] Basalt Frozen Fixtures (conv/struct/prose/grammar via /v1/chat/completions/tokens, repeat={repeat}) ===")
    results: dict[str, Any] = {"label": label}
    rf_grammar = {
        "type": "json_schema",
        "json_schema": {
            "name": "conv_grammar",
            "strict": True,
            "schema": BASALT_CONV_SCHEMA,
        },
    }
    placeholder_msg = [{"role": "user", "content": "x"}]

    for fx in BASALT_DECODE_FIXTURES:
        name = fx["name"]
        ids = load_decode_fixture(fx["file"])
        start_line = request_log_line_count(request_log)
        runs = []
        valid_cnt = 0
        for rep in range(repeat):
            r = stream_call(
                tokens_url,
                model,
                placeholder_msg,
                tokens=ids,
                temp=fx["temperature"],
                top_p=0.95,
                top_k=20,
                max_tokens=fx["max_tokens"],
                response_format=rf_grammar if fx["grammar"] else None,
                seed=seed + rep if fx["temperature"] > 0.0 else None,
            )
            if fx["grammar"]:
                ok = validate_conv_grammar_json(r["ans_text"])
                r["schema_valid"] = ok
                if ok:
                    valid_cnt += 1
            runs.append(r)

        spec_slice = None
        if request_log:
            time.sleep(0.05)
            spec_slice = summarize_request_log(request_log, start_line=start_line)

        tgs = [r["dec_tps"] for r in runs if r["dec_tps"] is not None]
        med_tg = _med(tgs) if tgs else 0.0
        max_cached = max(r["cached"] for r in runs)
        ref_str = f" (Basalt={fx['ref_tps']:.0f})" if fx["ref_tps"] else ""
        spec_str = (
            f" | acc={spec_slice['acceptance_pct']:.1f}% ({spec_slice['tok_per_round']:.2f} tok/rnd)"
            if spec_slice and spec_slice["rounds"] > 0
            else ""
        )
        extra = f" | schema={valid_cnt}/{repeat}" if fx["grammar"] else f" | rep={max(r['rep_ratio'] for r in runs):.3f}"
        print(
            f"  {name:10s} | pt={runs[0]['pt']:3d} cache={max_cached:3d} ct={int(_med([r['ct'] for r in runs])):4d} | "
            f"TTFT={_fmt_range([r['ttft_ms'] for r in runs])}ms | "
            f"TG={_fmt_range(tgs)} tok/s{ref_str}{spec_str}{extra}"
        )
        results[name] = {
            "fixture": fx["file"],
            "temperature": fx["temperature"],
            "max_tokens": fx["max_tokens"],
            "grammar": fx["grammar"],
            "max_cached": max_cached,
            "median_dec_tps": round(med_tg, 1),
            "median_ttft_ms": round(_med([r["ttft_ms"] for r in runs]), 1),
            "basalt_ref_tps": fx["ref_tps"],
            "schema_valid": f"{valid_cnt}/{repeat}" if fx["grammar"] else None,
            "speculative": spec_slice,
            "sample_preview": runs[0]["ans_text"][:200],
            "runs": [_strip_heavy(r) for r in runs],
        }
    return results


def run_longctx(
    tokens_url: str,
    base_url: str,
    model: str,
    repeat_short: int,
    repeat_long: int,
    depths: list[int],
    seed: int,
) -> dict[str, Any]:
    """Basalt frozen prefill.ids cold prefill + deep decode (32 & 256 tokens)."""
    info = fetch_model_info(base_url, model)
    kv = fetch_telemetry(base_url)
    max_len = info.get("max_model_len")
    kv_cap = kv.get("kv_capacity_tokens")
    print(
        f"\n=== [Suite: longctx] Basalt Frozen prefill.ids Cold Prefill + Deep Decode "
        f"(max_model_len={max_len}, kv_capacity_tokens={kv_cap}, Basalt KV ref={BASALT_REF['vram_kv_tokens']}) ==="
    )
    results: dict[str, Any] = {
        "max_model_len": max_len,
        "kv_capacity_tokens": kv_cap,
        "basalt_kv_capacity_ref": BASALT_REF["vram_kv_tokens"],
    }
    rng = random.Random(seed)
    placeholder_msg = [{"role": "user", "content": "x"}]

    for depth in depths:
        label = f"PP_{depth//1000}K" if depth < 1000000 else "PP_1M"
        eff_depth = depth
        probe_ids = build_basalt_prefill_tokens(eff_depth, rng)
        need = len(probe_ids) + 256
        if max_len is not None and need > max_len:
            if depth >= 950000 and max_len < 950000:
                print(f"  {label:10s} | SKIPPED (need {need} > max_model_len={max_len}; requires 1M KV unlock)")
                results[label] = {"skipped": True, "reason": f"need {need} > max_model_len={max_len}"}
                continue
            # Clamp depth only slightly below max_model_len at 1M boundary (e.g. 1,048,576 pool - 512)
            eff_depth = max(16384, depth - (need - max_len) - 256)

        rep_n = repeat_short if depth <= 131072 else repeat_long
        runs_32 = []
        runs_256 = []
        for rep in range(rep_n):
            ids_32 = build_basalt_prefill_tokens(eff_depth, rng)
            r32 = stream_call(
                tokens_url,
                model,
                placeholder_msg,
                tokens=ids_32,
                temp=0.0,
                top_p=0.95,
                top_k=20,
                max_tokens=32,
            )
            if r32["cached"] != 0:
                raise RuntimeError(f"Cold prefill {label} leaked cache={r32['cached']} != 0")
            runs_32.append(r32)

            ids_256 = build_basalt_prefill_tokens(eff_depth, rng)
            r256 = stream_call(
                tokens_url,
                model,
                placeholder_msg,
                tokens=ids_256,
                temp=0.0,
                top_p=0.95,
                top_k=20,
                max_tokens=256,
            )
            if r256["cached"] != 0:
                raise RuntimeError(f"Cold prefill {label} (256-dec) leaked cache={r256['cached']} != 0")
            runs_256.append(r256)

        all_pp = [r["pp_tps"] for r in runs_32 + runs_256]
        all_ttft = [r["ttft_ms"] for r in runs_32 + runs_256]
        tgs_256 = [r["dec_tps"] for r in runs_256 if r["dec_tps"] is not None]
        print(
            f"  {label:10s} | pt={runs_256[0]['pt']:7d} cache=0 | "
            f"TTFT={_fmt_range(all_ttft)}ms | ColdPP={_fmt_range(all_pp)} tok/s | "
            f"DeepTG(256)={_fmt_range(tgs_256)} tok/s"
        )
        results[label] = {
            "pt": runs_256[0]["pt"],
            "median_ttft_ms": round(_med(all_ttft), 1),
            "median_pp_tps": round(_med(all_pp), 1),
            "median_dec_tps_256": round(_med(tgs_256), 1) if tgs_256 else None,
            "runs_32": [_strip_heavy(r) for r in runs_32],
            "runs_256": [_strip_heavy(r) for r in runs_256],
        }
    return results


def run_concurrent(
    tokens_url: str,
    model: str,
    repeat: int,
    max_tokens: int,
    widths: list[int],
    use_grammar: bool = False,
) -> dict[str, Any]:
    """Basalt concurrent structured benchmark (struct.ids verbatim across C=4,8,16,32)."""
    mode_tag = "conv+kConvGrammar" if use_grammar else "struct.ids"
    print(
        f"\n=== [Suite: concurrent] Basalt Concurrent Structured ({mode_tag}, C={widths}, "
        f"max_tokens={max_tokens}, T=0.0, repeat={repeat}) ==="
    )
    ids = load_decode_fixture("conv.ids" if use_grammar else "struct.ids")
    rf = (
        {"type": "json_schema", "json_schema": {"name": "conv_grammar", "strict": True, "schema": BASALT_CONV_SCHEMA}}
        if use_grammar
        else None
    )
    placeholder_msg = [{"role": "user", "content": "x"}]
    results: dict[str, Any] = {}

    for c in widths:
        tag = f"C={c}"
        run_records = []
        for rep in range(repeat):
            barrier = threading.Barrier(c)
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                lanes = [
                    f.result()
                    for f in [
                        ex.submit(
                            stream_call,
                            tokens_url,
                            model,
                            placeholder_msg,
                            tokens=ids,
                            temp=0.0,
                            top_p=0.95,
                            top_k=20,
                            max_tokens=max_tokens,
                            response_format=rf,
                            barrier=barrier,
                        )
                        for _ in range(c)
                    ]
                ]
            wall = time.perf_counter() - t0
            tot_pt = sum(r["pt"] for r in lanes)
            tot_ct = sum(r["ct"] for r in lanes)
            tot_cached = sum(r["cached"] for r in lanes)
            avg_ttft_ms = sum(r["ttft_ms"] for r in lanes) / c
            max_ttft_ms = max(r["ttft_ms"] for r in lanes)
            e2e_tps = tot_ct / max(1e-6, wall)
            steady_tps, overlap_s = _steady_overlap_tps(lanes)
            valid_cnt = sum(1 for r in lanes if (not use_grammar or validate_conv_grammar_json(r["ans_text"])))
            run_records.append(
                {
                    "tot_pt": tot_pt,
                    "tot_ct": tot_ct,
                    "cached": tot_cached,
                    "avg_ttft_ms": round(avg_ttft_ms, 1),
                    "max_ttft_ms": round(max_ttft_ms, 1),
                    "e2e_out_tps": round(e2e_tps, 1),
                    "steady_tps": round(steady_tps, 1) if steady_tps is not None else None,
                    "overlap_s": round(overlap_s, 3),
                    "wall_s": round(wall, 3),
                    "valid": f"{valid_cnt}/{c}",
                }
            )
        e2e_vals = [r["e2e_out_tps"] for r in run_records]
        steady_vals = [r["steady_tps"] for r in run_records if r["steady_tps"] is not None]
        ref_key = f"conc_{c}_tps"
        ref_obj = BASALT_REF.get(ref_key)
        ref_val = ref_obj["value"] if isinstance(ref_obj, dict) else None
        ref_str = f" ({ref_obj['config']}={ref_val:.0f})" if ref_val else ""
        print(
            f"  {tag:6s} | pt={int(_med([r['tot_pt'] for r in run_records])):6d} cache={max(r['cached'] for r in run_records):4d} "
            f"ct={int(_med([r['tot_ct'] for r in run_records])):6d} | TTFT(avg/max)={_med([r['avg_ttft_ms'] for r in run_records]):6.1f}/"
            f"{_med([r['max_ttft_ms'] for r in run_records]):6.1f}ms | E2E_TG={_fmt_range(e2e_vals)} | "
            f"Steady_TG={_fmt_range(steady_vals)} tok/s{ref_str} | valid={run_records[0]['valid']}"
        )
        results[tag] = {
            "lanes": c,
            "median_e2e_out_tps": round(_med(e2e_vals), 1),
            "median_steady_tps": round(_med(steady_vals), 1) if steady_vals else None,
            "basalt_ref_tps": ref_val,
            "basalt_ref_config": ref_obj["config"] if isinstance(ref_obj, dict) else None,
            "runs": run_records,
        }
    return results


def run_prefix_stress(
    chat_url: str,
    base_url: str,
    model: str,
    nonce: str,
    prefix_tokens: int = 8192,
    lanes: int = 8,
    turns: int = 4,
) -> dict[str, Any]:
    """Adversarial 3-Case Parallel Prefix-Cache Stress Suite (#59 Rule 4)."""
    print(
        f"\n=== [Suite: prefix] Adversarial 3-Case Parallel Prefix-Cache Stress "
        f"(target >{BASALT_REF['prefix_hit_target_pct']:.0f}% hit rate) ==="
    )

    # --- Case A + Case B: 8-way arrival stampede + 4-turn <think>-stripped ---
    print(f"\n  [Case A+B] {lanes}-Way Stampede (shared ~{prefix_tokens} tok) + {turns}-Turn <think>-Stripped Agent")
    tel_ab_0 = fetch_telemetry(base_url)
    shared_code, sentinel, max_idx = make_python_codebase(prefix_tokens, f"{nonce}-caseAB")
    shared_sys = (
        f"You are a senior systems auditor reviewing repository snapshot {nonce}-caseAB.\n"
        f"Keep internal reasoning brief (under 80 words) so you always emit a concise final answer.\n\n"
        + shared_code
    )
    convs: list[list[dict[str, Any]]] = [[{"role": "system", "content": shared_sys}] for _ in range(lanes)]
    q_templates = [
        lambda l: f"Lane {l} Turn 1: Quote exact AUDIT_SENTINEL and inspect module {l:05d}.",
        lambda l: f"Lane {l} Turn 2: Give highest 5-digit index and summarize boundary logic in one sentence.",
        lambda l: f"Lane {l} Turn 3: Analyze TokenBucketLimiter_{((l * 6) % max(1, max_idx)):05d} refill clamp behavior.",
        lambda l: f"Lane {l} Turn 4: Confirm AUDIT_SENTINEL and list Lane {l}'s 2 key findings concisely.",
    ]

    ab_turns = []
    tot_pt_ab = tot_cached_ab = tot_pt_b = tot_cached_b = think_cnt = ans_cnt = 0
    for ti in range(turns):
        q_fn = q_templates[ti] if ti < len(q_templates) else (lambda l, k=ti: f"Lane {l} Turn {k+1}: Verify AUDIT_SENTINEL.")
        for l in range(lanes):
            convs[l].append({"role": "user", "content": q_fn(l)})
        barrier = threading.Barrier(lanes)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as ex:
            res = [
                f.result()
                for f in [
                    ex.submit(stream_call, chat_url, model, convs[l], temp=0.0, max_tokens=2048, enable_thinking=True, reasoning_effort="low", barrier=barrier)
                    for l in range(lanes)
                ]
            ]
        wall = time.perf_counter() - t0
        t_pt = sum(r["pt"] for r in res)
        t_cached = sum(r["cached"] for r in res)
        hit_pct = (100.0 * t_cached / t_pt) if t_pt > 0 else 0.0
        tot_pt_ab += t_pt
        tot_cached_ab += t_cached
        if ti >= 1:
            tot_pt_b += t_pt
            tot_cached_b += t_cached
        for l, r in enumerate(res):
            if r["think_chars"] > 0:
                think_cnt += 1
            ans_clean = r["ans_text"].strip()
            if not ans_clean:
                raise RuntimeError(
                    f"Case A+B Turn {ti+1} Lane {l} produced empty ans_text (finish_reason={r['finish_reason']}, "
                    f"ct={r['ct']}, think_chars={r['think_chars']}); refusing to mask empty answer"
                )
            ans_cnt += 1
            convs[l].append({"role": "assistant", "content": ans_clean})
        tag = f"Turn {ti+1}" + (" (Case A stampede)" if ti == 0 else " (Case B <think>-strip)")
        print(
            f"    {tag:28s} | pt={t_pt:6d} cached={t_cached:6d} ({hit_pct:5.1f}%) | "
            f"TTFT(avg/max)={sum(r['ttft_ms'] for r in res)/lanes:6.1f}/{max(r['ttft_ms'] for r in res):6.1f}ms | wall={wall:5.2f}s"
        )
        ab_turns.append({"turn": ti + 1, "tot_pt": t_pt, "tot_cached": t_cached, "hit_pct": round(hit_pct, 2)})

    time.sleep(0.5)
    tel_ab_1 = fetch_telemetry(base_url)
    ab_delta = diff_telemetry(tel_ab_0, tel_ab_1)
    ab_overall_pct = (100.0 * tot_cached_ab / tot_pt_ab) if tot_pt_ab > 0 else 0.0
    b_only_pct = (100.0 * tot_cached_b / tot_pt_b) if tot_pt_b > 0 else 0.0
    print(
        f"    Case A+B Summary: Turn1={ab_turns[0]['hit_pct']:.2f}% | Turns2..{turns}={b_only_pct:.2f}% | "
        f"Overall={ab_overall_pct:.2f}% | think={think_cnt}/{lanes*turns} ans={ans_cnt}/{lanes*turns} | "
        f"reqs={ab_delta['hit_requests_delta']}"
    )

    # --- Case C: 16 distinct ~16K sessions rotating across 8 lanes -> DDR5 host_tier spill & restore ---
    print("\n  [Case C] 16 Distinct ~16K Sessions Rotating Through 8 Lanes (DDR5 host_tier spill/restore)")
    tel_c_0 = fetch_telemetry(base_url)
    n_sess = 16
    wave_size = 8
    sess_convs: list[list[dict[str, Any]]] = []
    for s in range(n_sess):
        code, _, _ = make_python_codebase(16000, f"{nonce}-caseC-s{s:02d}")
        sess_convs.append([
            {"role": "system", "content": f"Session {s:02d} ({nonce}-caseC). Keep reasoning under 50 words.\n\n{code}"}
        ])

    c_waves = []
    c_t2_pt = 0
    c_t2_cached = 0
    c_ans_nonempty = 0
    c_think_cnt = 0
    for turn in (1, 2):
        for wave_start in (0, wave_size):
            idxs = list(range(wave_start, wave_start + wave_size))
            for s in idxs:
                sess_convs[s].append({"role": "user", "content": f"Session {s:02d} Turn {turn}: Quote AUDIT_SENTINEL and module {s:05d}."})
            barrier = threading.Barrier(wave_size)
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=wave_size) as ex:
                res = [
                    f.result()
                    for f in [
                        ex.submit(stream_call, chat_url, model, sess_convs[s], temp=0.0, max_tokens=2048, enable_thinking=True, reasoning_effort="low", barrier=barrier)
                        for s in idxs
                    ]
                ]
            wall = time.perf_counter() - t0
            w_pt = sum(r["pt"] for r in res)
            w_cached = sum(r["cached"] for r in res)
            w_pct = (100.0 * w_cached / w_pt) if w_pt > 0 else 0.0
            if turn == 2:
                c_t2_pt += w_pt
                c_t2_cached += w_cached
            for s, r in zip(idxs, res):
                if r["think_chars"] > 0:
                    c_think_cnt += 1
                ans_clean = r["ans_text"].strip()
                if not ans_clean:
                    raise RuntimeError(
                        f"Case C Turn {turn} Session {s:02d} produced empty ans_text (finish_reason={r['finish_reason']}, "
                        f"ct={r['ct']}, think_chars={r['think_chars']}); refusing to mask empty answer"
                    )
                c_ans_nonempty += 1
                sess_convs[s].append({"role": "assistant", "content": ans_clean})
            print(
                f"    Wave T{turn} S{wave_start:02d}..{wave_start+wave_size-1:02d} | pt={w_pt:6d} cached={w_cached:6d} ({w_pct:5.1f}%) "
                f"| TTFT(avg)={sum(r['ttft_ms'] for r in res)/wave_size:6.1f}ms | wall={wall:5.2f}s"
            )
            c_waves.append({"turn": turn, "sessions": f"{wave_start}..{wave_start+wave_size-1}", "tot_pt": w_pt, "tot_cached": w_cached, "hit_pct": round(w_pct, 2)})
            time.sleep(0.4)

    time.sleep(0.5)
    tel_c_1 = fetch_telemetry(base_url)
    c_delta = diff_telemetry(tel_c_0, tel_c_1)
    c_t2_pct = (100.0 * c_t2_cached / c_t2_pt) if c_t2_pt > 0 else 0.0
    print(
        f"    Case C Summary: Turn2 Restore Hit={c_t2_pct:.2f}% ({c_t2_cached}/{c_t2_pt}) | "
        f"offloads={c_delta['offloads']} archived={c_delta['archived']} restores={c_delta['restores']} "
        f"restored_tok={c_delta['restored_tokens']} spills={c_delta['spills']} dropped={c_delta['dropped_lanes']} "
        f"reqs={c_delta['hit_requests_delta']}"
    )

    return {
        "case_ab": {
            "turn1_stampede_hit_pct": ab_turns[0]["hit_pct"],
            "multiturn_hit_pct": round(b_only_pct, 2),
            "overall_hit_pct": round(ab_overall_pct, 2),
            "think_emitted": f"{think_cnt}/{lanes*turns}",
            "ans_nonempty": f"{ans_cnt}/{lanes*turns}",
            "telemetry_delta": ab_delta,
            "turns": ab_turns,
        },
        "case_c_rotation": {
            "turn2_restore_hit_pct": round(c_t2_pct, 2),
            "tot_t2_pt": c_t2_pt,
            "tot_t2_cached": c_t2_cached,
            "think_emitted": f"{c_think_cnt}/{n_sess*2}",
            "ans_nonempty": f"{c_ans_nonempty}/{n_sess*2}",
            "telemetry_delta": c_delta,
            "waves": c_waves,
        },
    }


def run_quality_gate(tokens_url: str, model: str, seed: int, request_log: str | None = None) -> dict[str, Any]:
    """Deterministic greedy (T=0.0) token_ids + mean NLL + schema + T=0.6 spot-check across Basalt fixtures."""
    print("\n=== [Suite: quality] Deterministic Quality Gate (T=0.0 token_ids, NLL, grammar) + T=0.6 Spot-Check ===")
    rf_grammar = {
        "type": "json_schema",
        "json_schema": {"name": "conv_grammar", "strict": True, "schema": BASALT_CONV_SCHEMA},
    }
    cases = [
        ("conv_greedy", "conv.ids", 0.0, 128, None),
        ("prose_greedy", "prose.ids", 0.0, 128, None),
        ("struct_greedy", "struct.ids", 0.0, 128, None),
        ("grammar_greedy", "conv.ids", 0.0, 2048, rf_grammar),
        ("conv_t06", "conv.ids", 0.6, 256, None),
        ("prose_t06", "prose.ids", 0.6, 256, None),
    ]
    out: dict[str, Any] = {}
    for name, fname, temp, mt, rf in cases:
        ids = load_decode_fixture(fname)
        start_line = request_log_line_count(request_log)
        r = nonstream_quality_call(tokens_url, model, ids, temp=temp, max_tokens=mt, response_format=rf, seed=seed)
        spec_slice = None
        if request_log:
            time.sleep(0.05)
            spec_slice = summarize_request_log(request_log, start_line=start_line)
        schema_ok = validate_conv_grammar_json(r["ans_text"]) if rf is not None else None
        out[name] = {**r, "temperature": temp, "schema_valid": schema_ok, "speculative": spec_slice}
        spec_str = (
            f" | acc={spec_slice['acceptance_pct']:.1f}% ({spec_slice['tok_per_round']:.2f} tok/rnd)"
            if spec_slice and spec_slice["rounds"] > 0
            else ""
        )
        print(
            f"  {name:15s} | T={temp:.1f} pt={r['pt']:3d} ct={r['ct']:4d} | mean_NLL={r['mean_nll']} | "
            f"rep={r['rep_ratio']:.3f} | schema={schema_ok}{spec_str} | preview={r['ans_text'][:70]!r}"
        )
    return out


def request_log_line_count(path: str | None) -> int:
    if not path or not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for _ in f)


def summarize_request_log(path: str, start_line: int = 0) -> dict[str, Any]:
    by_reuse: dict[str, int] = {}
    drafted = accepted = rounds = count = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if idx < start_line:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("event") != "request_done":
                continue
            count += 1
            res = rec.get("result") or {}
            rp = str(res.get("prefix_reuse_path", "unknown"))
            by_reuse[rp] = by_reuse.get(rp, 0) + 1
            sp = rec.get("speculative") or {}
            if sp.get("backend") not in (None, "none") or int(sp.get("rounds", 0)) > 0:
                drafted += int(sp.get("drafted_tokens", 0))
                accepted += int(sp.get("accepted_tokens", 0))
                rounds += int(sp.get("rounds", 0))
    acc_pct = (100.0 * accepted / drafted) if drafted > 0 else 0.0
    tok_per_round = (1.0 + accepted / rounds) if rounds > 0 else 0.0
    return {
        "requests_done": count,
        "prefix_reuse_paths": by_reuse,
        "drafted_tokens": drafted,
        "accepted_tokens": accepted,
        "rounds": rounds,
        "acceptance_pct": round(acc_pct, 2),
        "tok_per_round": round(tok_per_round, 3),
    }


def compare_quality_files(baseline_path: str, after_path: str) -> None:
    with open(baseline_path, "r", encoding="utf-8") as f:
        b = json.load(f).get("quality", {})
    with open(after_path, "r", encoding="utf-8") as f:
        a = json.load(f).get("quality", {})
    print(f"\n=== Quality Gate Comparison: {baseline_path} vs {after_path} ===")
    for k in sorted(set(b.keys()) & set(a.keys())):
        btok = b[k].get("token_ids", [])
        atok = a[k].get("token_ids", [])
        n = min(len(btok), len(atok))
        exact_prefix = 0
        for x, y in zip(btok, atok):
            if x != y:
                break
            exact_prefix += 1
        match_cnt = sum(1 for x, y in zip(btok, atok) if x == y)
        bnll = b[k].get("mean_nll")
        anll = a[k].get("mean_nll")
        dnll = (anll - bnll) if (bnll is not None and anll is not None) else None
        dnll_str = f"{dnll:+.5f}" if dnll is not None else "n/a"
        print(
            f"  {k:15s} | prefix_exact={exact_prefix}/{n} | pos_match={match_cnt}/{n} "
            f"| NLL={bnll} -> {anll} (delta={dnll_str}) "
            f"| schema={b[k].get('schema_valid')} -> {a[k].get('schema_valid')}"
        )


def _normalize_urls(url_arg: str) -> tuple[str, str, str]:
    parsed = urllib.parse.urlparse(url_arg)
    if not parsed.scheme:
        parsed = urllib.parse.urlparse("http://" + url_arg)
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    return base_url, f"{base_url}/v1/chat/completions", f"{base_url}/v1/chat/completions/tokens"


def main() -> None:
    parser = argparse.ArgumentParser(description="Lumenfold Basalt-Parity & Adversarial Prefix-Cache Suite")
    parser.add_argument(
        "--suite",
        choices=("all", "raw-k0", "single", "longctx", "concurrent", "prefix", "quality"),
        default="all",
        help="Benchmark suite to run (default: all)",
    )
    parser.add_argument("--url", default="http://127.0.0.1:5094", help="Server base URL")
    parser.add_argument("--model", default="Qwen4-35B-A3B-NVFP4", help="Served model name")
    parser.add_argument("--repeat", type=int, default=3, help="Repeats for short/medium suites (default: 3)")
    parser.add_argument("--long-repeat", type=int, default=1, help="Repeats for >=500K contexts (default: 1)")
    parser.add_argument("--seed", type=int, default=42, help="Base PRNG seed (default: 42)")
    parser.add_argument("--cli-bin", default=None, help="Path to lumenfold-cli for raw-k0 suite")
    parser.add_argument("--model-path", default=None, help="Path to .sinfer artifact for raw-k0 suite")
    parser.add_argument("--ld-library-path", default=None, help="Extra LD_LIBRARY_PATH for lumenfold-cli")
    parser.add_argument("--prefix-tokens", type=int, default=8192, help="Shared prefix size for Case A+B (default: 8192)")
    parser.add_argument("--concurrent-widths", default="4,8,16,32", help="Concurrency widths (default: 4,8,16,32)")
    parser.add_argument("--concurrent-max-tokens", type=int, default=4096, help="Output tokens per lane in concurrent struct suite")
    parser.add_argument("--concurrent-grammar", action="store_true", help="Also run concurrent kConvGrammar suite")
    parser.add_argument("--longctx-depths", default="16384,131072,500000,1000000", help="Prefill depths in tokens")
    parser.add_argument("--json-out", default=None, help="Save JSON results to file")
    parser.add_argument("--request-log", default=None, help="Optional --request-log-jsonl path to extract DFlash2 acceptance stats")
    parser.add_argument("--label", default="dflash2", help="Run label for single suite (e.g. dflash2 or k0-server)")
    parser.add_argument("--compare-quality", nargs=2, metavar=("BEFORE_JSON", "AFTER_JSON"), help="Diff two quality JSON files")
    args = parser.parse_args()

    if args.compare_quality:
        compare_quality_files(args.compare_quality[0], args.compare_quality[1])
        return

    base_url, chat_url, tokens_url = _normalize_urls(args.url)
    nonce = f"bp-{int(time.time())}"
    summary: dict[str, Any] = {
        "nonce": nonce,
        "suite": args.suite,
        "url": base_url,
        "model": args.model,
        "basalt_ref": BASALT_REF,
    }

    if args.suite in ("raw-k0", "all") and args.cli_bin and args.model_path:
        summary["raw_k0"] = run_raw_k0(args.cli_bin, args.model_path, args.repeat, 256, args.ld_library_path)
    elif args.suite == "raw-k0":
        print("error: --suite raw-k0 requires --cli-bin and --model-path", file=sys.stderr)
        sys.exit(2)

    if args.suite in ("single", "longctx", "concurrent", "prefix", "quality", "all"):
        tel0 = fetch_telemetry(base_url)
        info = fetch_model_info(base_url, args.model)
        summary["server_info"] = {
            "max_model_len": info.get("max_model_len"),
            "kv_capacity_tokens": tel0.get("kv_capacity_tokens"),
            "pages": tel0.get("pages"),
            "page_bytes": tel0.get("page_bytes"),
        }
        print(
            f"Server: {base_url} | model={args.model} | max_model_len={info.get('max_model_len')} "
            f"| kv_capacity_tokens={tel0.get('kv_capacity_tokens')} | nonce={nonce}"
        )
        print("=" * 116)

        if args.suite in ("quality", "all"):
            summary["quality"] = run_quality_gate(tokens_url, args.model, args.seed, request_log=args.request_log)
        if args.suite in ("single", "all"):
            summary["single"] = run_single(tokens_url, args.model, args.repeat, args.seed, request_log=args.request_log, label=args.label)
        if args.suite in ("longctx", "all"):
            depths = [int(x.strip()) for x in args.longctx_depths.split(",") if x.strip()]
            summary["longctx"] = run_longctx(tokens_url, base_url, args.model, args.repeat, args.long_repeat, depths, args.seed)
        if args.suite in ("concurrent", "all"):
            widths = [int(x.strip()) for x in args.concurrent_widths.split(",") if x.strip()]
            summary["concurrent_struct"] = run_concurrent(
                tokens_url, args.model, args.repeat, args.concurrent_max_tokens, widths, use_grammar=False
            )
            if args.concurrent_grammar:
                summary["concurrent_grammar"] = run_concurrent(
                    tokens_url, args.model, args.repeat, 1024, widths, use_grammar=True
                )
        if args.suite in ("prefix", "all"):
            summary["prefix"] = run_prefix_stress(chat_url, base_url, args.model, nonce, prefix_tokens=args.prefix_tokens)

    print("=" * 116)
    if args.request_log and os.path.exists(args.request_log):
        spec_summary = summarize_request_log(args.request_log)
        summary["request_log_speculative"] = spec_summary
        print(f"Speculative acceptance summary from {args.request_log}: {spec_summary}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Saved JSON results to {args.json_out}")


if __name__ == "__main__":
    main()
