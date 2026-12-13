#!/usr/bin/env python3
"""Shared pure-stdlib HTTP, workload-fixture, provenance, and stats helpers for Lumenfold QA."""

from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import statistics
import struct
import subprocess
import threading
import time
from typing import Any
import urllib.parse
import zlib


WORKLOAD_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "workloads"

CONV_GRAMMAR_SCHEMA: dict[str, Any] = {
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

WORKLOAD_DECODE_FIXTURES = (
    {"name": "conv", "file": "conv.ids", "max_tokens": 1200, "temperature": 0.6, "grammar": False},
    {"name": "struct", "file": "struct.ids", "max_tokens": 8192, "temperature": 0.0, "grammar": False},
    {"name": "prose", "file": "prose.ids", "max_tokens": 1200, "temperature": 0.6, "grammar": False},
    {"name": "grammar", "file": "conv.ids", "max_tokens": 2048, "temperature": 0.0, "grammar": True},
)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(float(v) for v in values)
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


def med(vals: list[float]) -> float:
    return float(statistics.median(vals))


def fmt_range(vals: list[float], fmt: str = ".1f") -> str:
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return format(vals[0], fmt)
    return f"{format(med(vals), fmt)} [{format(min(vals), fmt)}–{format(max(vals), fmt)}]"


def repetition_ratio(text: str, n: int = 6) -> float:
    words = re.findall(r"\S+", text.lower())
    if len(words) < n * 2:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return round(1.0 - (len(set(grams)) / len(grams)), 4)


def steady_overlap_tps(lanes: list[dict[str, Any]]) -> tuple[float | None, float]:
    """Strict all-lanes-active overlap steady-state decode throughput."""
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


def strip_heavy(r: dict[str, Any]) -> dict[str, Any]:
    skip = {
        "chunks",
        "ans_text",
        "content",
        "think_text",
        "reasoning",
        "t0",
        "t_first",
        "t1",
        "itl_ms",
        "usage",
    }
    return {
        k: (round(v, 3) if isinstance(v, float) else v)
        for k, v in r.items()
        if k not in skip
    }


def _encode_png_rgb(w: int, h: int, rows: list[bytes]) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + row for row in rows)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )


def make_solid_png(w: int, h: int, r: int, g: int, b: int) -> bytes:
    row = bytes([r, g, b]) * w
    return _encode_png_rgb(w, h, [row for _ in range(h)])


def make_split_color_png(
    w: int,
    h: int,
    left_rgb: tuple[int, int, int],
    right_rgb: tuple[int, int, int],
) -> bytes:
    half = w // 2
    row = bytes(left_rgb) * half + bytes(right_rgb) * (w - half)
    return _encode_png_rgb(w, h, [row for _ in range(h)])


def make_grid_squares_png(
    w: int,
    h: int,
    bg_rgb: tuple[int, int, int],
    sq_rgb: tuple[int, int, int],
    boxes: list[tuple[int, int, int, int]],
) -> bytes:
    """Render solid colored rectangles `(x0, y0, x1, y1)` onto a background."""
    rows: list[bytes] = []
    for y in range(h):
        row = bytearray(bytes(bg_rgb) * w)
        for x0, y0, x1, y1 in boxes:
            if y0 <= y < y1:
                cx0 = max(0, x0)
                cx1 = min(w, x1)
                if cx1 > cx0:
                    row[cx0 * 3 : cx1 * 3] = bytes(sq_rgb) * (cx1 - cx0)
        rows.append(bytes(row))
    return _encode_png_rgb(w, h, rows)


def load_id_lines(path: Path) -> list[list[int]]:
    lines: list[list[int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            lines.append([int(x.strip()) for x in s.split(",") if x.strip()])
    return lines


def load_decode_fixture(filename: str, fixture_dir: Path = WORKLOAD_FIXTURE_DIR) -> list[int]:
    lines = load_id_lines(fixture_dir / filename)
    out: list[int] = []
    for line in lines:
        out.extend(line)
    if not out:
        raise RuntimeError(f"Empty fixture: {fixture_dir / filename}")
    return out


def build_prefill_tokens(
    depth: int,
    rng: random.Random,
    *,
    exact_length: bool = False,
    fixture_dir: Path = WORKLOAD_FIXTURE_DIR,
) -> list[int]:
    """Build cold prefill token IDs with 4 random nonce tokens after `pre`."""
    parts = load_id_lines(fixture_dir / "prefill.ids")
    if len(parts) != 3:
        raise RuntimeError(f"prefill.ids must have 3 lines, found {len(parts)}")
    pre, body, post = parts
    overhead = len(pre) + 4 + len(post)
    if exact_length:
        n_body = max(1, depth - overhead)
    else:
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


def validate_json_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Pure-stdlib JSON Schema validator supporting strict schemas."""
    errors: list[str] = []

    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")
        return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum {schema['enum']!r}")

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        branch_ok = False
        branch_errs: list[list[str]] = []
        for sub in schema["anyOf"]:
            sub_err = validate_json_schema(value, sub, path)
            if not sub_err:
                branch_ok = True
                break
            branch_errs.append(sub_err)
        if not branch_ok:
            errors.append(f"{path}: matched none of anyOf branches ({branch_errs[0] if branch_errs else []})")
            return errors

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = expected_type if isinstance(expected_type, list) else [expected_type]
        type_ok = False
        for t in allowed_types:
            if t == "null" and value is None:
                type_ok = True
            elif t == "boolean" and isinstance(value, bool):
                type_ok = True
            elif t == "integer" and isinstance(value, int) and not isinstance(value, bool):
                type_ok = True
            elif t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                    type_ok = False
                else:
                    type_ok = True
            elif t == "string" and isinstance(value, str):
                type_ok = True
            elif t == "array" and isinstance(value, list):
                type_ok = True
            elif t == "object" and isinstance(value, dict):
                type_ok = True
        if not type_ok:
            errors.append(f"{path}: expected type {expected_type!r}, got {type(value).__name__}")
            return errors

    if isinstance(value, dict):
        props = schema.get("properties", {})
        for req_key in schema.get("required", []):
            if req_key not in value:
                errors.append(f"{path}: missing required key {req_key!r}")
        addl = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                errors.extend(validate_json_schema(v, props[k], f"{path}.{k}"))
            elif addl is False:
                errors.append(f"{path}: unexpected additional property {k!r}")
            elif isinstance(addl, dict):
                errors.extend(validate_json_schema(v, addl, f"{path}.{k}"))
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            errors.append(f"{path}: fewer than {schema['minProperties']} properties")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errors.append(f"{path}: more than {schema['maxProperties']} properties")

    elif isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: len={len(value)} < minItems={schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: len={len(value)} > maxItems={schema['maxItems']}")
        if schema.get("uniqueItems"):
            seen: list[str] = []
            for item in value:
                enc = json.dumps(item, sort_keys=True)
                if enc in seen:
                    errors.append(f"{path}: duplicate item in uniqueItems array")
                    break
                seen.append(enc)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(validate_json_schema(item, item_schema, f"{path}[{idx}]"))

    elif isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: len={len(value)} < minLength={schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: len={len(value)} > maxLength={schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append(f"{path}: string does not match pattern {schema['pattern']!r}")

    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum={schema['minimum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {value} <= exclusiveMinimum={schema['exclusiveMinimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum={schema['maximum']}")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: {value} >= exclusiveMaximum={schema['exclusiveMaximum']}")

    return errors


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


def make_python_codebase(target_tokens: int, seed_tag: str) -> tuple[str, str, int]:
    """Generate multi-module Python source with unique header salt (cache=0) and 60%-depth sentinel."""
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

    parts.append(
        f"Answer strictly based on snapshot {seed_tag}:\n"
        f"1. Quote the exact AUDIT_SENTINEL string.\n"
        f"2. Give the highest 5-digit module index.\n"
        f"3. Briefly describe the boundary check in the last class in 3 concise bullet points."
    )
    return "".join(parts), sentinel, n_mods - 1


def normalize_server_urls(url_arg: str) -> tuple[str, str, str]:
    raw = url_arg.strip()
    parsed = urllib.parse.urlparse(raw)
    if not parsed.scheme:
        parsed = urllib.parse.urlparse("http://" + raw)
    path = parsed.path.rstrip("/")
    for suffix in ("/v1/chat/completions/tokens", "/v1/chat/completions", "/v1"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    base_url = f"{parsed.scheme}://{parsed.netloc}{path}"
    return base_url, f"{base_url}/v1/chat/completions", f"{base_url}/v1/chat/completions/tokens"


class _EndpointConn:
    def __init__(self, url: str) -> None:
        parsed = urllib.parse.urlparse(url.rstrip("/"))
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {url}")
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


class QaHttpClient:
    """Thread-safe pure-stdlib HTTP + SSE client with optional dedicated control-plane URL."""

    def __init__(
        self,
        base_url: str,
        *,
        control_base_url: str = "",
        api_key: str = "",
        timeout_s: float = 300.0,
    ) -> None:
        norm_base, _, _ = normalize_server_urls(base_url)
        self.infer_ep = _EndpointConn(norm_base)
        if control_base_url:
            norm_ctrl, _, _ = normalize_server_urls(control_base_url)
            self.control_ep = _EndpointConn(norm_ctrl)
        else:
            self.control_ep = self.infer_ep
        self.base_url = self.infer_ep.base_url
        self.control_base_url = self.control_ep.base_url
        self.api_key = api_key
        self.timeout_s = timeout_s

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
        body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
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

    def get_health(self, *, use_control: bool = True) -> dict[str, Any]:
        return self.request_raw("GET", "/health", use_control=use_control, timeout_s=10.0)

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

    def get_kv_stats(self) -> dict[str, Any]:
        r = self.request_raw("GET", "/kv_stats", use_control=False, timeout_s=15.0)
        return r["json"] if r["status"] == 200 and isinstance(r.get("json"), dict) else {}

    def tokenize(
        self,
        model: str,
        messages: list[dict[str, Any]] | None = None,
        prompt: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model}
        if messages is not None:
            body["messages"] = messages
        elif prompt is not None:
            body["prompt"] = prompt
        return self.request_raw("POST", "/tokenize", payload=body, use_control=False)

    def get_telemetry(self) -> dict[str, Any]:
        r = self.request_raw("GET", "/v1/control/telemetry", use_control=True)
        if r["status"] != 200 or not isinstance(r.get("json"), dict):
            raise RuntimeError(f"GET /v1/control/telemetry failed: {r}")
        return r["json"]

    def get_sessions(self) -> list[dict[str, Any]]:
        r = self.request_raw("GET", "/v1/control/sessions", use_control=True)
        if r["status"] != 200 or not isinstance(r.get("json"), dict):
            raise RuntimeError(f"GET /v1/control/sessions failed: {r}")
        return list(r["json"].get("sessions", []))

    def get_requests(self) -> list[dict[str, Any]]:
        r = self.request_raw("GET", "/v1/control/requests", use_control=True)
        if r["status"] != 200 or not isinstance(r.get("json"), dict):
            raise RuntimeError(f"GET /v1/control/requests failed: {r}")
        return list(r["json"].get("requests", []))

    def get_qos(self) -> dict[str, Any]:
        r = self.request_raw("GET", "/v1/control/qos", use_control=True)
        if r["status"] != 200 or not isinstance(r.get("json"), dict):
            raise RuntimeError(f"GET /v1/control/qos failed: {r}")
        return r["json"]

    def set_qos(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request_raw("POST", "/v1/control/qos", payload=payload, use_control=True)

    def reset_qos(self) -> dict[str, Any]:
        return self.set_qos(
            {
                "enabled": False,
                "background_decode_stride": None,
                "background_prefill_chunk_cap": None,
                "defer_background_prefill": False,
            }
        )

    def clear_prefix_cache(self, tier: str = "all") -> dict[str, Any]:
        return self.request_raw(
            "POST",
            "/v1/control/prefix-cache/clear",
            payload={"tier": tier},
            use_control=True,
        )

    def clear_prefix_cache_strict(self, tier: str = "all") -> dict[str, Any]:
        r = self.clear_prefix_cache(tier=tier)
        if r["status"] != 200 or not isinstance(r.get("json"), dict) or not r["json"].get("ok"):
            raise RuntimeError(f"POST /v1/control/prefix-cache/clear failed: {r}")
        return r["json"]

    def park_session(self, session_id: str, target: str, preempt: bool = False) -> dict[str, Any]:
        return self.request_raw(
            "POST",
            f"/v1/control/sessions/{urllib.parse.quote(str(session_id), safe='')}/park",
            payload={"target": target, "preempt": preempt},
            use_control=True,
        )

    def thaw_session(self, session_id: str, target: str) -> dict[str, Any]:
        return self.request_raw(
            "POST",
            f"/v1/control/sessions/{urllib.parse.quote(str(session_id), safe='')}/thaw",
            payload={"target": target},
            use_control=True,
        )

    def evict_session(
        self,
        session_id: str,
        tier: str | None = "all",
        force: bool = False,
    ) -> dict[str, Any]:
        qs: list[str] = []
        if tier:
            qs.append(f"tier={urllib.parse.quote(str(tier))}")
        if force:
            qs.append("force=true")
        suffix = ("?" + "&".join(qs)) if qs else ""
        return self.request_raw(
            "DELETE",
            f"/v1/control/sessions/{urllib.parse.quote(str(session_id), safe='')}{suffix}",
            use_control=True,
        )

    def set_request_priority(self, request_id: int | str, priority: int) -> dict[str, Any]:
        return self.request_raw(
            "POST",
            f"/v1/control/requests/{urllib.parse.quote(str(request_id), safe='')}/priority",
            payload={"priority": int(priority)},
            use_control=True,
        )

    def cancel_request(self, request_id: int | str, park: str = "none") -> dict[str, Any]:
        return self.request_raw(
            "DELETE",
            f"/v1/control/requests/{urllib.parse.quote(str(request_id), safe='')}?park={urllib.parse.quote(str(park))}",
            use_control=True,
        )

    def chat_nonstream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tokens: list[int] | None = None,
        priority: int | None = None,
        session_id: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        enable_thinking: bool | None = None,
        ignore_eos: bool | None = None,
        response_format: dict[str, Any] | None = None,
        seed: int | None = None,
        logprobs: bool = False,
        return_token_ids: bool = False,
        timeout_s: float | None = None,
        use_tokens_endpoint: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
        if tokens is not None:
            body["tokens"] = tokens
        if enable_thinking is not None:
            body["enable_thinking"] = enable_thinking
            body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if ignore_eos is not None:
            body["ignore_eos"] = ignore_eos
        if priority is not None:
            body["priority"] = int(priority)
        if session_id is not None:
            body["session_id"] = session_id
        if response_format is not None:
            body["response_format"] = response_format
        if seed is not None:
            body["seed"] = seed
        if logprobs:
            body["logprobs"] = True
        if return_token_ids:
            body["return_token_ids"] = True

        extra = {"X-Session-Id": session_id} if session_id else None
        path = "/v1/chat/completions/tokens" if (use_tokens_endpoint or tokens is not None) else "/v1/chat/completions"
        res = self.request_raw("POST", path, payload=body, extra_headers=extra, timeout_s=timeout_s)
        j = res.get("json") or {}
        content = ""
        finish_reason = None
        token_ids: list[int] = []
        mean_nll: float | None = None
        if isinstance(j, dict) and j.get("choices"):
            ch = j["choices"][0]
            finish_reason = ch.get("finish_reason")
            msg = ch.get("message") or {}
            content = msg.get("content") or ""
            token_ids = ch.get("token_ids") or []
            lp_items = (ch.get("logprobs") or {}).get("content") or []
            lps = [float(x["logprob"]) for x in lp_items if isinstance(x.get("logprob"), (int, float))]
            if lps:
                mean_nll = round(-sum(lps) / len(lps), 5)
        usage = j.get("usage") if isinstance(j, dict) else None
        pt = int(usage.get("prompt_tokens", 0)) if isinstance(usage, dict) else 0
        ct = int(usage.get("completion_tokens", 0)) if isinstance(usage, dict) else 0
        return {
            "ok": res["status"] == 200,
            "status": res["status"],
            "cancelled": res["status"] == 499 or finish_reason == "cancelled",
            "content": content,
            "ans_text": content,
            "finish_reason": finish_reason,
            "usage": usage,
            "pt": pt,
            "ct": ct,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "token_ids": token_ids,
            "mean_nll": mean_nll,
            "rep_ratio": repetition_ratio(content),
            "raw_json": j,
            "total_s": res["elapsed_s"],
            "session_id": session_id,
            "priority": priority,
        }

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tokens: list[int] | None = None,
        priority: int | None = None,
        session_id: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        ignore_eos: bool | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
        seed: int | None = None,
        timeout_s: float | None = None,
        barrier: threading.Barrier | None = None,
        use_tokens_endpoint: bool = False,
        raise_on_error: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
        if tokens is not None:
            body["tokens"] = tokens
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        if enable_thinking is not None:
            body["enable_thinking"] = enable_thinking
            body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if ignore_eos is not None:
            body["ignore_eos"] = ignore_eos
        if priority is not None:
            body["priority"] = int(priority)
        if session_id is not None:
            body["session_id"] = session_id
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = response_format
        if seed is not None:
            body["seed"] = seed

        extra = {"Accept": "text/event-stream"}
        if session_id is not None:
            extra["X-Session-Id"] = session_id
        headers = self._headers(extra)
        payload_bytes = json.dumps(body).encode("utf-8")
        path = "/v1/chat/completions/tokens" if (use_tokens_endpoint or tokens is not None) else "/v1/chat/completions"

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
        tool_calls_acc: dict[int, dict[str, str]] = {}

        try:
            conn.request("POST", self.infer_ep.full_path(path), body=payload_bytes, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            if status != 200:
                raw = resp.read().decode("utf-8", errors="replace")
                if raise_on_error:
                    raise RuntimeError(f"POST {path} returned HTTP {status}: {raw}")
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
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": None,
                    "ttft_s": None,
                    "ttft_ms": None,
                    "tpot_ms": None,
                    "total_s": round(t_end - t_start, 6),
                    "wall_s": t_end - t_start,
                    "pp_tps": 0.0,
                    "dec_tps": None,
                    "decode_tps": 0.0,
                    "overall_tps": 0.0,
                    "prefill_tps": 0.0,
                    "itl_ms": [],
                    "itl_summary_ms": {"count": 0},
                    "rep_ratio": 0.0,
                    "ans_text": "",
                    "content": "",
                    "think_text": "",
                    "reasoning": "",
                    "think_chars": 0,
                    "ans_chars": 0,
                    "tool_calls": [],
                    "chunks": [],
                    "t0": t_start,
                    "t_first": t_end,
                    "t1": t_end,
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
                        if t_first_choice is None:
                            t_first_choice = now
                        ch = choices[0]
                        if ch.get("finish_reason") is not None:
                            finish_reason = ch.get("finish_reason")
                        delta = ch.get("delta") or {}
                        c_piece = delta.get("content") or ""
                        r_piece = delta.get("reasoning_content") or ""
                        tc_list = delta.get("tool_calls") or []
                        emitted_chars = len(c_piece) + len(r_piece)
                        if tc_list:
                            for tc in tc_list:
                                idx = int(tc.get("index", 0))
                                entry = tool_calls_acc.setdefault(idx, {"name": "", "arguments": ""})
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    entry["name"] += fn["name"]
                                    emitted_chars += len(fn["name"])
                                if fn.get("arguments"):
                                    entry["arguments"] += fn["arguments"]
                                    emitted_chars += len(fn["arguments"])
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
            ttft_s = max(t_first - t_start, 0.0) if (t_first_tok is not None or t_first_choice is not None) else None
            pt = int(usage.get("prompt_tokens", 0)) if usage else 0
            ct = int(usage.get("completion_tokens", 0)) if usage else chunk_tokens
            cached = 0
            if usage:
                ptd = usage.get("prompt_tokens_details")
                if isinstance(ptd, dict) and "cached_tokens" in ptd:
                    cached = int(ptd["cached_tokens"])
                elif "cached_tokens" in usage:
                    cached = int(usage["cached_tokens"])

            gen_s = max(1e-6, t_end - t_first)
            if len(chunks) <= 1 or ct < 8 or gen_s < 0.01:
                dec_tps: float | None = None
                tpot_ms: float | None = None
            else:
                dec_tps = (max(0, ct - 1) / gen_s) if ct > 1 else (ct / gen_s)
                tpot_ms = (gen_s * 1000.0 / max(1, ct - 1)) if ct > 1 else (gen_s * 1000.0)

            if ct > 1 and t_end > t_first and gen_s > 1e-6:
                decode_tps_val = (ct - 1) / gen_s
            elif ct > 0:
                decode_tps_val = ct / wall_s
            else:
                decode_tps_val = 0.0

            eff_ttft_s = ttft_s if (ttft_s is not None and ttft_s > 0) else wall_s
            uncached_pt = (pt - cached) if pt > cached else pt
            pp_tps = uncached_pt / max(1e-6, eff_ttft_s) if pt > 0 else 0.0
            overall_tps = ct / wall_s if ct > 0 else 0.0

            ans_str = "".join(content_parts)
            think_str = "".join(reasoning_parts)
            combined = (think_str + "\n" + ans_str).strip()
            return {
                "ok": finish_reason != "cancelled",
                "status": status,
                "cancelled": finish_reason == "cancelled",
                "finish_reason": finish_reason,
                "usage": usage,
                "pt": pt,
                "ct": ct,
                "cached": cached,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cached_tokens": cached,
                "t0": t_start,
                "t_first": t_first,
                "t1": t_end,
                "ttft_s": round(ttft_s, 6) if ttft_s is not None else None,
                "ttft_ms": (ttft_s * 1000.0) if ttft_s is not None else (wall_s * 1000.0),
                "first_choice_s": round(t_first_choice - t_start, 6) if t_first_choice else None,
                "tpot_ms": tpot_ms,
                "total_s": round(wall_s, 6),
                "wall_s": wall_s,
                "pp_tps": pp_tps,
                "prefill_tps": round(pp_tps, 2),
                "dec_tps": dec_tps,
                "decode_tps": round(decode_tps_val, 2),
                "overall_tps": round(overall_tps, 2),
                "itl_ms": itl_samples_ms,
                "itl_summary_ms": summarize(itl_samples_ms),
                "think_chars": len(think_str),
                "ans_chars": len(ans_str),
                "rep_ratio": repetition_ratio(combined),
                "ans_text": ans_str,
                "content": ans_str,
                "think_text": think_str,
                "reasoning": think_str,
                "tool_calls": [tool_calls_acc[k] for k in sorted(tool_calls_acc)],
                "chunks": chunks,
                "session_id": session_id,
                "priority": priority,
            }
        except Exception as exc:
            if raise_on_error:
                raise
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
                "prompt_tokens": 0,
                "completion_tokens": chunk_tokens,
                "cached_tokens": None,
                "ttft_s": round(t_first_tok - t_start, 6) if t_first_tok else None,
                "ttft_ms": None,
                "tpot_ms": None,
                "total_s": round(t_end - t_start, 6),
                "wall_s": t_end - t_start,
                "pp_tps": 0.0,
                "dec_tps": None,
                "decode_tps": 0.0,
                "overall_tps": 0.0,
                "prefill_tps": 0.0,
                "itl_ms": itl_samples_ms,
                "itl_summary_ms": summarize(itl_samples_ms),
                "think_chars": 0,
                "ans_chars": 0,
                "rep_ratio": 0.0,
                "ans_text": "".join(content_parts),
                "content": "".join(content_parts),
                "think_text": "".join(reasoning_parts),
                "reasoning": "".join(reasoning_parts),
                "tool_calls": [],
                "chunks": chunks,
                "t0": t_start,
                "t_first": t_end,
                "t1": t_end,
                "session_id": session_id,
                "priority": priority,
            }
        finally:
            conn.close()


def _parse_num(s: str) -> float | None:
    txt = s.strip()
    if not txt or txt.upper() in ("[N/A]", "N/A", "NONE"):
        return None
    try:
        return float(txt)
    except ValueError:
        return None


def query_nvidia_smi() -> dict[str, Any]:
    """Query GPU model, temperature, power, and VRAM counters via nvidia-smi if available."""
    candidates = ["/usr/lib/wsl/lib/nvidia-smi", shutil.which("nvidia-smi") or ""]
    smi_bin = next((c for c in candidates if c and os.path.exists(c)), "")
    if not smi_bin:
        return {"available": False}
    try:
        proc = subprocess.run(
            [
                smi_bin,
                "--query-gpu=name,driver_version,temperature.gpu,power.draw,memory.used,memory.total,memory.free,utilization.gpu,clocks.gr",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "error": proc.stderr.strip()}
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            return {"available": False, "raw": line}
        return {
            "available": True,
            "smi_bin": smi_bin,
            "gpu_model": parts[0],
            "driver_version": parts[1],
            "temperature_c": _parse_num(parts[2]),
            "power_draw_w": _parse_num(parts[3]),
            "memory_used_mib": _parse_num(parts[4]),
            "memory_total_mib": _parse_num(parts[5]),
            "memory_free_mib": _parse_num(parts[6]),
            "utilization_gpu_pct": _parse_num(parts[7]),
            "clock_gr_mhz": _parse_num(parts[8]),
        }
    except Exception as exc:
        return {"available": False, "error": repr(exc)}


def collect_git_info(repo_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"repo_root": str(repo_root)}
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        short = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out["git_sha"] = sha.stdout.strip() if sha.returncode == 0 else None
        out["git_short_sha"] = short.stdout.strip() if short.returncode == 0 else None
        out["git_dirty"] = bool(dirty.stdout.strip()) if dirty.returncode == 0 else None
    except Exception as exc:
        out["git_error"] = repr(exc)
    return out


def _binary_build_time_utc(bin_path: str) -> str | None:
    if not bin_path:
        return None
    p = Path(bin_path)
    if not p.exists():
        return None
    try:
        st = p.stat()
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime))
    except OSError:
        return None


def inspect_local_process(
    port: int,
    *,
    engine_bin: str = "",
    startup_cmdline_override: str = "",
) -> dict[str, Any]:
    """Inspect local running lumenfold-engine PID, cmdline, and binary build timestamp."""
    info: dict[str, Any] = {
        "server_pid": None,
        "startup_cmdline": startup_cmdline_override or None,
        "engine_bin": engine_bin or None,
        "build_time_utc": _binary_build_time_utc(engine_bin) if engine_bin else None,
    }
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw_cmd = (entry / "cmdline").read_bytes()
                argv = [a.decode("utf-8", errors="replace") for a in raw_cmd.split(b"\x00") if a]
                if not argv:
                    continue
                joined = " ".join(shlex.quote(a) for a in argv)
                if "lumenfold-engine" not in Path(argv[0]).name and "lumenfold-engine" not in argv[0]:
                    continue
                port_match = f"--port {port}" in " ".join(argv) or f"--port={port}" in " ".join(argv)
                if port_match or info["server_pid"] is None:
                    info["server_pid"] = int(entry.name)
                    if not startup_cmdline_override:
                        info["startup_cmdline"] = joined
                    exe_link = ""
                    try:
                        exe_link = os.readlink(entry / "exe")
                    except OSError:
                        exe_link = argv[0]
                    resolved_bin = engine_bin or exe_link
                    info["engine_bin"] = resolved_bin
                    info["build_time_utc"] = _binary_build_time_utc(resolved_bin)
                    if port_match:
                        break
            except Exception:
                continue
    return info


def inspect_server_log_for_yarn(server_log: str) -> dict[str, Any]:
    if not server_log:
        return {"checked": False, "yarn_stretch_detected": False}
    p = Path(server_log)
    if not p.is_file():
        return {"checked": False, "path": server_log, "yarn_stretch_detected": False}
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
        matches = [
            ln.strip()
            for ln in text.splitlines()
            if ("YaRN factor" in ln or "yarn" in ln.lower())
            and "--rope-scaling" not in ln
        ]
        return {
            "checked": True,
            "path": str(p),
            "yarn_stretch_detected": len(matches) > 0,
            "matching_lines": matches[:10],
        }
    except Exception as exc:
        return {"checked": False, "path": server_log, "error": repr(exc), "yarn_stretch_detected": False}


def collect_provenance(
    client: QaHttpClient,
    model: str,
    repo_root: Path,
    *,
    engine_bin: str = "",
    server_log: str = "",
    startup_cmdline_override: str = "",
) -> dict[str, Any]:
    """Collect immutable run provenance from Git, process cmdline, GPU telemetry, and server APIs."""
    git_info = collect_git_info(repo_root)
    proc_info = inspect_local_process(
        client.infer_ep.port,
        engine_bin=engine_bin,
        startup_cmdline_override=startup_cmdline_override,
    )
    gpu_info = query_nvidia_smi()
    model_info = client.get_model_info(model)
    kv_stats = client.get_kv_stats()
    try:
        tel = client.get_telemetry()
    except Exception:
        tel = {}

    if not server_log:
        default_log = Path("/home/lena/station/logs/lumenfold.log")
        if default_log.is_file():
            server_log = str(default_log)
    log_audit = inspect_server_log_for_yarn(server_log)

    actual_max_model_len = tel.get("max_model_len") or model_info.get("max_model_len")
    yarn_enabled = tel.get("yarn_enabled")
    rope_scaling_factor = tel.get("rope_scaling_factor")
    yarn_off_verified = (
        (yarn_enabled is False)
        and (rope_scaling_factor is not None and abs(float(rope_scaling_factor) - 1.0) < 1e-6)
        and (not log_audit.get("yarn_stretch_detected", False))
    )

    return {
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": git_info.get("git_sha"),
        "git_short_sha": git_info.get("git_short_sha"),
        "git_dirty": git_info.get("git_dirty"),
        "build_time_utc": proc_info.get("build_time_utc"),
        "server_pid": proc_info.get("server_pid"),
        "engine_bin": proc_info.get("engine_bin"),
        "startup_cmdline": proc_info.get("startup_cmdline"),
        "base_url": client.base_url,
        "control_base_url": client.control_base_url,
        "model": model,
        "actual_max_model_len": actual_max_model_len,
        "actual_rope_scaling": {
            "yarn_enabled": yarn_enabled,
            "rope_scaling_factor": rope_scaling_factor,
            "log_audit": log_audit,
            "yarn_off_verified": yarn_off_verified,
        },
        "gpu": gpu_info,
        "telemetry_initial": tel,
        "kv_stats_initial": kv_stats,
    }


class VramTelemetrySampler:
    """Background sampler tracking minimum free VRAM and peak GPU temperature during heavy runs."""

    def __init__(self, client: QaHttpClient, interval_s: float = 0.25) -> None:
        self.client = client
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []

    def start(self) -> None:
        self._stop.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            rec: dict[str, Any] = {"ts": time.perf_counter()}
            try:
                tel = self.client.get_telemetry()
                rec["vram_free_mib"] = round(float(tel.get("vram_free_bytes") or 0) / (1024.0 * 1024.0), 2)
                rec["kv_used_tokens"] = int(tel.get("kv_used_tokens") or 0)
            except Exception:
                pass
            gpu = query_nvidia_smi()
            if gpu.get("available"):
                rec["smi_free_mib"] = gpu.get("memory_free_mib")
                rec["smi_used_mib"] = gpu.get("memory_used_mib")
                rec["temperature_c"] = gpu.get("temperature_c")
            self.samples.append(rec)
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        tel_free = [s["vram_free_mib"] for s in self.samples if "vram_free_mib" in s]
        smi_free = [s["smi_free_mib"] for s in self.samples if s.get("smi_free_mib") is not None]
        temps = [s["temperature_c"] for s in self.samples if s.get("temperature_c") is not None]
        return {
            "sample_count": len(self.samples),
            "min_telemetry_vram_free_mib": min(tel_free) if tel_free else None,
            "last_telemetry_vram_free_mib": tel_free[-1] if tel_free else None,
            "min_smi_vram_free_mib": min(smi_free) if smi_free else None,
            "peak_temperature_c": max(temps) if temps else None,
        }


def run_concurrent_stream_group(
    client: QaHttpClient,
    model: str,
    calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    barrier = threading.Barrier(len(calls))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(calls)) as ex:
        futs = [
            ex.submit(client.stream_chat, model, c["messages"], barrier=barrier, **c["kwargs"])
            for c in calls
        ]
        return [f.result() for f in futs]
