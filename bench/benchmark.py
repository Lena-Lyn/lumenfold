#!/usr/bin/env python3
"""Zero-dependency reproducible benchmark & verification suite for Lumenfold (OpenAI-compatible API).

Suites:
  - functional : live end-to-end checks for thinking=on, thinking=off, auto tool calling, and vision
  - sweep      : single-stream uncached codebase sweep (1K..128K, cache=0) with 60%-depth needle checks
  - batch      : continuous batching scaling (2x / 4x / 8x @ T=0.6 & T=0.0, plus mixed 16K+1K)
                 reporting BOTH standard E2E output throughput (tot_ct / wall) AND strict
                 all-lanes-active overlap steady-state decode throughput
  - sampling   : 3-domain stochastic sampling throughput (T=0.0 vs T=0.6 vs T=1.0, within-round ratios)
  - prefix     : 16K shared repository prefix cold -> 2-Hit promote -> hot TTFT across 2K distractors
  - 512k       : opt-in single-stream uncached 512K context stress & needle retrieval test

Usage:
    python3 bench/benchmark.py [URL] [MODEL] [--suite all|functional|sweep|batch|sampling|prefix|512k]
                               [--repeat 3] [--batch-max-tokens 256] [--include-512k] [--json-out FILE]
Example:
    python3 bench/benchmark.py http://127.0.0.1:5094/v1/chat/completions Qwen4-35B-A3B-NVFP4 --repeat 3 --include-512k
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import re
import statistics
import struct
import time
import urllib.parse
import urllib.request
import zlib


def _make_solid_png(w: int, h: int, r: int, g: int, b: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def repetition_ratio(text: str, n: int = 6) -> float:
    """Fraction of repeated word n-grams in generated text (0.0 = no loops)."""
    words = re.findall(r"\S+", text.lower())
    if len(words) < n * 2:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return round(1.0 - (len(set(grams)) / len(grams)), 4)


def make_python_codebase(target_tokens: int, seed_tag: str) -> tuple[str, str, int]:
    """Generate varied multi-module Python source with a unique header salt (cache=0)
    and a deterministic 8-hex audit sentinel planted at ~60% depth for retrieval verification.

    Returns (prompt_text, expected_sentinel, highest_module_index).
    """
    # Empirically ~145-155 tokens per module under Qwen4 BPE tokenizer.
    n_mods = max(2, int(target_tokens / 150))
    sentinel_idx = max(0, min(n_mods - 1, int(n_mods * 0.6)))
    sentinel = hashlib.sha256(f"{seed_tag}:sentinel".encode("utf-8")).hexdigest()[:8].upper()

    parts = [f"# Repository audit snapshot {seed_tag} ({n_mods} modules)\n\n"]
    for i in range(n_mods):
        h = hashlib.md5(f"{seed_tag}:{i}".encode("utf-8")).hexdigest()[:6]
        kind = i % 6
        marker = f"    AUDIT_SENTINEL = \"{sentinel}\"  # primary verification token\n" if i == sentinel_idx else ""
        if kind == 0:
            cap = 64 + (i * 13) % 192
            parts.append(
                f"class TokenBucketLimiter_{i:05d}:\n"
                f"    \"\"\"Rate limiter shard {h} for snapshot {seed_tag}.\"\"\"\n"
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
                f"    \"\"\"TTL eviction shard {h} in snapshot {seed_tag}.\"\"\"\n"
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
                f"    \"\"\"Bounded worker queue {h} for snapshot {seed_tag}.\"\"\"\n"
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
                f"    \"\"\"Binary frame header parser {h} ({seed_tag}).\"\"\"\n"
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
                f"    \"\"\"Rolling telemetry window {h} ({seed_tag}).\"\"\"\n"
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
                f"    \"\"\"SQL pagination guard {h} ({seed_tag}).\"\"\"\n"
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


def fetch_model_info(chat_url: str, model: str) -> dict:
    parsed = urllib.parse.urlparse(chat_url)
    models_url = f"{parsed.scheme}://{parsed.netloc}/v1/models"
    try:
        with urllib.request.urlopen(models_url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
        for item in data.get("data") or []:
            if item.get("id") == model:
                return item
    except Exception:
        pass
    return {}


def stream_call(
    url: str,
    model: str,
    messages: list[dict],
    *,
    temp: float = 0.0,
    max_tokens: int = 192,
    enable_thinking: bool | None = None,
    tools: list[dict] | None = None,
    tool_choice: str | None = None,
    seed: int | None = None,
    timeout: int = 600,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95 if temp > 0 else 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temp > 0:
        body["top_k"] = 20
    if enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if seed is not None:
        body["seed"] = seed

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    usage: dict = {}
    finish_reason: str | None = None
    out_text: list[str] = []
    out_think: list[str] = []
    tool_calls_acc: dict[int, dict] = {}
    # Each entry: (timestamp_s, char_len) for non-empty emitted deltas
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
            tc_list = delta.get("tool_calls") or []
            now = time.perf_counter()
            emitted_chars = len(c) + len(r)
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
    pp_tps = pt / max(1e-6, ttft_s)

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
        "tool_calls": [tool_calls_acc[k] for k in sorted(tool_calls_acc)],
        "chunks": chunks,
    }


def _strip_heavy(r: dict) -> dict:
    """Keep compact JSON-serializable summary fields."""
    return {
        k: (round(v, 3) if isinstance(v, float) else v)
        for k, v in r.items()
        if k not in ("chunks", "ans_text", "think_text", "t0", "t_first", "t1")
    }


def _steady_overlap_tps(lanes: list[dict]) -> tuple[float | None, float]:
    """Compute strict all-lanes-active steady-state decode throughput.

    Window = [max_i(t_first_i), min_i(t1_i)].
    Only chunks emitted strictly AFTER W_start and AT OR BEFORE W_end are counted,
    weighted by each chunk's share of total emitted characters times that lane's
    server-reported completion_tokens. Zero prefill-overlap or tail-stagger inflation.
    """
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
        # Exclude chunk index 0 (first token emitted at t_first <= w_start)
        for ts, clen in chunks[1:]:
            if w_start < ts <= w_end:
                tok_in_window += clen * tok_per_char
    return tok_in_window / dur, dur


def _med(vals: list[float]) -> float:
    return statistics.median(vals)


def _fmt_range(vals: list[float], fmt: str = ".1f") -> str:
    if len(vals) == 1:
        return format(vals[0], fmt)
    return f"{format(_med(vals), fmt)} [{format(min(vals), fmt)}–{format(max(vals), fmt)}]"


def run_functional(url: str, model: str, nonce: str) -> dict:
    print("\n=== [1/5] Production Capability Gate (Thinking / No-Think / Tools / Vision) ===")
    out: dict = {}

    # 1. Thinking ON
    r_th = stream_call(
        url,
        model,
        [{"role": "user", "content": f"[{nonce}-fn-think] Compute 17 * 23 and give the exact integer."}],
        temp=0.0,
        max_tokens=160,
        enable_thinking=True,
    )
    ok_th = r_th["think_chars"] > 0 and "391" in r_th["ans_text"] and r_th["rep_ratio"] < 0.15
    out["thinking_on"] = {"pass": ok_th, **_strip_heavy(r_th)}
    print(
        f"thinking_on    | {'PASS' if ok_th else 'FAIL'} | think={r_th['think_chars']:4d}c ans={r_th['ans_chars']:3d}c "
        f"| ct={r_th['ct']:3d} | rep={r_th['rep_ratio']:.3f} | finish={r_th['finish_reason']}"
    )

    # 2. Thinking OFF
    r_nt = stream_call(
        url,
        model,
        [{"role": "user", "content": f"[{nonce}-fn-nothink] Reply with exactly: OK-42"}],
        temp=0.0,
        max_tokens=32,
        enable_thinking=False,
    )
    ok_nt = r_nt["think_chars"] == 0 and "OK-42" in r_nt["ans_text"]
    out["thinking_off"] = {"pass": ok_nt, **_strip_heavy(r_nt)}
    print(
        f"thinking_off   | {'PASS' if ok_nt else 'FAIL'} | think={r_nt['think_chars']:4d}c ans={r_nt['ans_chars']:3d}c "
        f"| ct={r_nt['ct']:3d} | finish={r_nt['finish_reason']} | text={r_nt['ans_text'].strip()!r}"
    )

    # 3. Auto tool calling
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    r_tc = stream_call(
        url,
        model,
        [{"role": "user", "content": f"[{nonce}-fn-tool] Get the current weather in Tokyo in celsius."}],
        temp=0.0,
        max_tokens=128,
        enable_thinking=False,
        tools=tools,
        tool_choice="auto",
    )
    ok_tc = False
    if r_tc["finish_reason"] == "tool_calls" and r_tc["tool_calls"]:
        tc0 = r_tc["tool_calls"][0]
        try:
            args = json.loads(tc0["arguments"])
            ok_tc = tc0["name"] == "get_weather" and args.get("city", "").lower() == "tokyo"
        except Exception:
            ok_tc = False
    out["tool_calling"] = {"pass": ok_tc, **_strip_heavy(r_tc)}
    print(
        f"tool_calling   | {'PASS' if ok_tc else 'FAIL'} | finish={r_tc['finish_reason']} "
        f"| calls={r_tc['tool_calls']}"
    )

    # 4. Multimodal vision (--vision --offload-vision)
    b64_red = base64.b64encode(_make_solid_png(64, 64, 220, 20, 20)).decode("ascii")
    r_vis = stream_call(
        url,
        model,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_red}"}},
                    {"type": "text", "text": f"[{nonce}-fn-vis] What single color fills this image? Reply in one word."},
                ],
            }
        ],
        temp=0.0,
        max_tokens=32,
        enable_thinking=False,
    )
    ok_vis = "red" in r_vis["ans_text"].lower()
    out["vision"] = {"pass": ok_vis, **_strip_heavy(r_vis)}
    print(
        f"vision_offload | {'PASS' if ok_vis else 'FAIL'} | pt={r_vis['pt']:4d} ct={r_vis['ct']:2d} "
        f"| TTFT={r_vis['ttft_ms']:6.1f}ms | text={r_vis['ans_text'].strip()!r}"
    )
    return out


def run_sweep(url: str, model: str, nonce: str, repeat: int, temp: float) -> dict:
    print(
        f"\n=== [2/5] Single-Stream Uncached Sweep (1K..128K, cache=0, T={temp:.1f}, "
        f"enable_thinking=False, repeat={repeat}) ==="
    )
    results: dict = {}

    # Structured peak (explicitly thinking=False to isolate direct structured output)
    math_runs = []
    for rep in range(repeat):
        mp = (
            f"[{nonce}-math-r{rep}] Output only a Markdown table of powers of 2 from 2^0 to 2^20 "
            f"with decimal, hex, and KiB/MiB columns. No extra prose."
        )
        r = stream_call(
            url,
            model,
            [{"role": "user", "content": mp}],
            temp=temp,
            max_tokens=192,
            enable_thinking=False,
        )
        math_runs.append(r)
    results["structured_peak"] = {
        "median_dec_tps": round(_med([r["dec_tps"] for r in math_runs]), 1),
        "median_ttft_ms": round(_med([r["ttft_ms"] for r in math_runs]), 1),
        "runs": [_strip_heavy(r) for r in math_runs],
    }
    print(
        f"{'struct_peak':12s} | pt={math_runs[0]['pt']:6d} cache={max(r['cached'] for r in math_runs):4d} "
        f"ct={int(_med([r['ct'] for r in math_runs])):3d} | TTFT={_fmt_range([r['ttft_ms'] for r in math_runs])}ms "
        f"| TG={_fmt_range([r['dec_tps'] for r in math_runs])} tok/s | rep={max(r['rep_ratio'] for r in math_runs):.3f}"
    )

    # Codebase context sweep: 1K .. 128K (with 60%-depth needle verification)
    for label, target in [
        ("PP_1K", 1024),
        ("PP_4K", 4096),
        ("PP_8K", 8192),
        ("PP_16K", 16384),
        ("PP_32K", 32768),
        ("PP_64K", 65536),
        ("PP_128K", 131072),
    ]:
        runs = []
        passes = 0
        for rep in range(repeat):
            prompt, sentinel, max_idx = make_python_codebase(target, f"{nonce}-{label}-r{rep}")
            r = stream_call(
                url,
                model,
                [{"role": "user", "content": prompt}],
                temp=temp,
                max_tokens=192,
                enable_thinking=False,
            )
            hit = sentinel in r["ans_text"] and f"{max_idx:05d}" in r["ans_text"]
            if hit:
                passes += 1
            r["needle_pass"] = hit
            runs.append(r)
        results[label] = {
            "median_pt": int(_med([r["pt"] for r in runs])),
            "median_ttft_ms": round(_med([r["ttft_ms"] for r in runs]), 1),
            "median_pp_tps": round(_med([r["pp_tps"] for r in runs]), 1),
            "median_dec_tps": round(_med([r["dec_tps"] for r in runs]), 1),
            "median_wall_s": round(_med([r["wall_s"] for r in runs]), 3),
            "needle_pass": f"{passes}/{repeat}",
            "runs": [_strip_heavy(r) for r in runs],
        }
        print(
            f"{label:12s} | pt={int(_med([r['pt'] for r in runs])):6d} cache={max(r['cached'] for r in runs):4d} "
            f"ct={int(_med([r['ct'] for r in runs])):3d} | TTFT={_fmt_range([r['ttft_ms'] for r in runs])}ms "
            f"| PP={_fmt_range([r['pp_tps'] for r in runs])} | TG={_fmt_range([r['dec_tps'] for r in runs])} tok/s "
            f"| needle={passes}/{repeat} | rep={max(r['rep_ratio'] for r in runs):.3f}"
        )

    # Reference point with thinking=True at 4K (T=0.6) so thinking-mode speed is measured explicitly
    th_runs = []
    for rep in range(repeat):
        prompt, sentinel, _ = make_python_codebase(4096, f"{nonce}-4Kthink-r{rep}")
        r = stream_call(
            url,
            model,
            [{"role": "user", "content": prompt}],
            temp=0.6,
            max_tokens=384,
            enable_thinking=True,
        )
        r["needle_pass"] = sentinel in r["ans_text"]
        th_runs.append(r)
    results["PP_4K_think_T06"] = {
        "median_pp_tps": round(_med([r["pp_tps"] for r in th_runs]), 1),
        "median_dec_tps": round(_med([r["dec_tps"] for r in th_runs]), 1),
        "needle_pass": f"{sum(1 for r in th_runs if r['needle_pass'])}/{repeat}",
        "runs": [_strip_heavy(r) for r in th_runs],
    }
    print(
        f"{'4K_think_0.6':12s} | pt={int(_med([r['pt'] for r in th_runs])):6d} cache={max(r['cached'] for r in th_runs):4d} "
        f"ct={int(_med([r['ct'] for r in th_runs])):3d} | PP={_fmt_range([r['pp_tps'] for r in th_runs])} "
        f"| TG={_fmt_range([r['dec_tps'] for r in th_runs])} tok/s "
        f"| think={int(_med([r['think_chars'] for r in th_runs]))}c ans={int(_med([r['ans_chars'] for r in th_runs]))}c "
        f"| needle={sum(1 for r in th_runs if r['needle_pass'])}/{repeat}"
    )
    return results


def _run_batch_group(
    url: str,
    model: str,
    nonce: str,
    tag: str,
    targets: list[int],
    temp: float,
    max_tokens: int,
    repeat: int,
) -> dict:
    n = len(targets)
    run_records = []
    for rep in range(repeat):
        built = [make_python_codebase(tgt, f"{nonce}-{tag}-r{rep}-lane{k}") for k, tgt in enumerate(targets)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [
                ex.submit(
                    stream_call,
                    url,
                    model,
                    [{"role": "user", "content": p}],
                    temp=temp,
                    max_tokens=max_tokens,
                    enable_thinking=False,
                )
                for p, _, _ in built
            ]
            lanes = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_pt = sum(r["pt"] for r in lanes)
        tot_ct = sum(r["ct"] for r in lanes)
        tot_cached = sum(r["cached"] for r in lanes)
        avg_ttft_ms = sum(r["ttft_ms"] for r in lanes) / n
        max_ttft_s = max(r["ttft_ms"] for r in lanes) / 1000.0
        e2e_out_tps = tot_ct / max(1e-6, wall)
        agg_pp_tps = tot_pt / max(1e-6, max_ttft_s)
        steady_tps, overlap_s = _steady_overlap_tps(lanes)
        passes = sum(1 for r, (_, sent, _) in zip(lanes, built) if sent in r["ans_text"])
        run_records.append(
            {
                "tot_pt": tot_pt,
                "tot_ct": tot_ct,
                "cached": tot_cached,
                "avg_ttft_ms": round(avg_ttft_ms, 1),
                "max_ttft_ms": round(max_ttft_s * 1000.0, 1),
                "agg_pp_tps": round(agg_pp_tps, 1),
                "e2e_out_tps": round(e2e_out_tps, 1),
                "steady_tps": round(steady_tps, 1) if steady_tps is not None else None,
                "overlap_s": round(overlap_s, 3),
                "wall_s": round(wall, 3),
                "needle_pass": f"{passes}/{n}",
            }
        )

    e2e_vals = [r["e2e_out_tps"] for r in run_records]
    steady_vals = [r["steady_tps"] for r in run_records if r["steady_tps"] is not None]
    pp_vals = [r["agg_pp_tps"] for r in run_records]
    wall_vals = [r["wall_s"] for r in run_records]
    steady_str = _fmt_range(steady_vals) if steady_vals else "n/a"
    print(
        f"{tag:14s} | pt={int(_med([r['tot_pt'] for r in run_records])):6d} cache={max(r['cached'] for r in run_records):3d} "
        f"ct={int(_med([r['tot_ct'] for r in run_records])):4d} | TTFT(avg/max)={_med([r['avg_ttft_ms'] for r in run_records]):5.1f}/{_med([r['max_ttft_ms'] for r in run_records]):5.1f}ms "
        f"| PP={_fmt_range(pp_vals)} | E2E_TG={_fmt_range(e2e_vals)} | Steady_TG={steady_str} tok/s "
        f"| E2E={_fmt_range(wall_vals, '.3f')}s | needle={run_records[0]['needle_pass']}"
    )
    return {
        "lanes": n,
        "temp": temp,
        "max_tokens": max_tokens,
        "median_e2e_out_tps": round(_med(e2e_vals), 1),
        "median_steady_tps": round(_med(steady_vals), 1) if steady_vals else None,
        "median_pp_tps": round(_med(pp_vals), 1),
        "median_wall_s": round(_med(wall_vals), 3),
        "runs": run_records,
    }


def run_batch(url: str, model: str, nonce: str, repeat: int, max_tokens: int) -> dict:
    print(
        f"\n=== [3/5] Continuous Batching Scaling (cache=0, max_tokens={max_tokens}, enable_thinking=False, repeat={repeat}) ==="
    )
    print("  E2E_TG    = total_output_tokens / total_wall_time (end-to-end serving throughput)")
    print("  Steady_TG = tokens emitted strictly inside [max(t_first_i), min(t1_i)] all-lanes overlap window")
    results: dict = {}
    for temp in (0.6, 0.0):
        tlabel = f"T{temp:.1f}"
        for n in (2, 4, 8):
            key = f"{n}x_{tlabel}"
            results[key] = _run_batch_group(
                url, model, nonce, key, [1024] * n, temp=temp, max_tokens=max_tokens, repeat=repeat
            )
    # Mixed long + short concurrent lanes (1x 16K + 3x 1K @ T=0.6)
    results["mixed_4x_T0.6"] = _run_batch_group(
        url, model, nonce, "mixed_4x_T0.6", [16384, 1024, 1024, 1024], temp=0.6, max_tokens=max_tokens, repeat=repeat
    )
    return results


def run_sampling(url: str, model: str, nonce: str, repeat: int) -> dict:
    print(
        f"\n=== [4/5] Stochastic Sampling Throughput (T=0.0 vs T=0.6 vs T=1.0, thinking=ON, 3 domains, cache=0, repeat={repeat}) ==="
    )
    templates = [
        (
            "zh_sys",
            "请用工程视角分析：在单张 32GB 显存显卡上并发运行混合注意力 MoE 大模型时，为什么带宽和 KV 页分配会同时成为瓶颈？列出 4 条实操优化点。",
            384,
        ),
        (
            "py_code",
            "Write a clean Python asyncio LRU cache with TTL expiration, per-key singleflight deduplication, and hit/miss stats. Keep reasoning brief and output full code.",
            512,
        ),
        (
            "math_step",
            "A factory runs 3 lines: Line A makes 45/hr (2% defect), Line B makes 60/hr (3.5% defect), Line C makes 35/hr (1% defect). Over an 8-hour shift, compute total good units and overall defect rate step by step.",
            384,
        ),
    ]
    per_round: list[dict] = []
    for rep in range(repeat):
        round_data: dict = {}
        t0_mean = None
        for temp in (0.0, 0.6, 1.0):
            speeds = []
            detail = {}
            for dom, body, mt in templates:
                tag = f"[{nonce}-samp-r{rep}-T{temp}-{dom}] "
                r = stream_call(
                    url,
                    model,
                    [{"role": "user", "content": tag + body}],
                    temp=temp,
                    max_tokens=mt,
                    enable_thinking=True,
                )
                speeds.append(r["dec_tps"])
                detail[dom] = {
                    "dec_tps": round(r["dec_tps"], 1),
                    "ct": r["ct"],
                    "rep": r["rep_ratio"],
                }
            mean_tps = sum(speeds) / len(speeds)
            if temp == 0.0:
                t0_mean = mean_tps
            ratio_pct = (mean_tps / t0_mean * 100.0) if t0_mean else 100.0
            round_data[f"T={temp:.1f}"] = {
                "mean_tps": round(mean_tps, 2),
                "within_round_pct": round(ratio_pct, 1),
                "domains": detail,
            }
        per_round.append(round_data)

    summary: dict = {"rounds": per_round}
    for temp in (0.0, 0.6, 1.0):
        k = f"T={temp:.1f}"
        means = [rd[k]["mean_tps"] for rd in per_round]
        pcts = [rd[k]["within_round_pct"] for rd in per_round]
        summary[k] = {
            "median_tps": round(_med(means), 1),
            "min_tps": round(min(means), 1),
            "max_tps": round(max(means), 1),
            "median_within_round_pct": round(_med(pcts), 1),
            "min_within_round_pct": round(min(pcts), 1),
            "max_within_round_pct": round(max(pcts), 1),
        }
        print(
            f"{k:14s} | mean={_fmt_range(means)} tok/s | within-round vs T=0: {_fmt_range(pcts)}%"
        )
    return summary


def run_prefix(url: str, model: str, nonce: str, repeat: int) -> dict:
    print(
        f"\n=== [5/5] 16K Shared Prefix Cold -> 2-Hit Promote -> Hot TTFT (across 2x 2K distractors, repeat={repeat}) ==="
    )
    rounds = []
    for rep in range(repeat):
        shared_body, sentinel, _ = make_python_codebase(16384, f"{nonce}-pref-r{rep}")
        shared_sys = f"You are auditing repository snapshot {nonce}-pref-r{rep}.\n\n" + shared_body
        q1 = "Question 1: Quote the exact AUDIT_SENTINEL string in one short line."
        q2 = "Question 2: Quote the exact AUDIT_SENTINEL string and explain the last class boundary check in one sentence."
        q3 = "Question 3: Quote the exact AUDIT_SENTINEL string and state its length in characters."

        r_cold = stream_call(
            url,
            model,
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": q1}],
            temp=0.0,
            max_tokens=64,
            enable_thinking=False,
        )
        r_promote = stream_call(
            url,
            model,
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": q2}],
            temp=0.0,
            max_tokens=64,
            enable_thinking=False,
        )
        # Two non-trivial 2K-token unrelated distractors to verify cross-request persistence
        for d in range(2):
            dist_prompt, _, _ = make_python_codebase(2048, f"{nonce}-pref-r{rep}-dist{d}")
            stream_call(
                url,
                model,
                [{"role": "user", "content": dist_prompt}],
                temp=0.0,
                max_tokens=32,
                enable_thinking=False,
            )
        r_hot = stream_call(
            url,
            model,
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": q3}],
            temp=0.0,
            max_tokens=64,
            enable_thinking=False,
        )
        speedup = r_cold["ttft_ms"] / max(1e-6, r_hot["ttft_ms"])
        hot_ok = sentinel in r_hot["ans_text"] and r_hot["cached"] >= 15000
        rounds.append(
            {
                "cold": _strip_heavy(r_cold),
                "promote": _strip_heavy(r_promote),
                "hot": _strip_heavy(r_hot),
                "speedup": round(speedup, 2),
                "hot_verified": hot_ok,
            }
        )
    cold_ms = [rd["cold"]["ttft_ms"] for rd in rounds]
    hot_ms = [rd["hot"]["ttft_ms"] for rd in rounds]
    spds = [rd["speedup"] for rd in rounds]
    print(
        f"cold (1st)     | pt={rounds[0]['cold']['pt']:6d} cache={max(rd['cold']['cached'] for rd in rounds):6d} "
        f"| TTFT={_fmt_range(cold_ms, '.2f')}ms | PP={_fmt_range([rd['cold']['pp_tps'] for rd in rounds])} tok/s"
    )
    print(
        f"promote (2nd)  | pt={rounds[0]['promote']['pt']:6d} cache={max(rd['promote']['cached'] for rd in rounds):6d} "
        f"| TTFT={_fmt_range([rd['promote']['ttft_ms'] for rd in rounds], '.2f')}ms (captures hybrid GDN+KV snapshot)"
    )
    print(
        f"hot (3rd+)     | pt={rounds[0]['hot']['pt']:6d} cache={int(_med([rd['hot']['cached'] for rd in rounds])):6d} "
        f"| TTFT={_fmt_range(hot_ms, '.2f')}ms | speedup={_fmt_range(spds)}x "
        f"| verified={sum(1 for rd in rounds if rd['hot_verified'])}/{repeat}"
    )
    return {
        "median_cold_ms": round(_med(cold_ms), 2),
        "median_hot_ms": round(_med(hot_ms), 2),
        "median_speedup": round(_med(spds), 2),
        "rounds": rounds,
    }


def run_512k(url: str, model: str, nonce: str, max_model_len: int | None) -> dict:
    native_ctx = 262144
    yarn_note = (
        f"exceeds native {native_ctx:,} via automatic static YaRN (~{max_model_len / native_ctx:.2f}x)"
        if max_model_len and max_model_len > native_ctx
        else f"server max_model_len={max_model_len}"
    )
    print(f"\n=== [Extra] Single-Stream Uncached 512K Stress & Needle Retrieval ({yarn_note}) ===")
    prompt, sentinel, max_idx = make_python_codebase(520000, f"{nonce}-512k")
    r = stream_call(
        url,
        model,
        [{"role": "user", "content": prompt}],
        temp=0.0,
        max_tokens=128,
        enable_thinking=False,
        timeout=900,
    )
    needle_hit = sentinel in r["ans_text"]
    idx_hit = f"{max_idx:05d}" in r["ans_text"]
    print(
        f"{'PP_512K':12s} | pt={r['pt']:6d} cache={r['cached']:5d} ct={r['ct']:3d} | "
        f"TTFT={r['ttft_ms']/1000.0:6.2f}s | PP={r['pp_tps']:7.1f} | TG={r['dec_tps']:6.1f} tok/s | "
        f"E2E={r['wall_s']:6.2f}s | sentinel={'PASS' if needle_hit else 'FAIL'} | "
        f"max_idx={'PASS' if idx_hit else 'FAIL'} | rep={r['rep_ratio']:.3f}"
    )
    return {
        **_strip_heavy(r),
        "expected_sentinel": sentinel,
        "expected_max_idx": f"{max_idx:05d}",
        "sentinel_pass": needle_hit,
        "max_idx_pass": idx_hit,
        "ans_preview": r["ans_text"][:240],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Lumenfold reproducible uncached benchmark & verification suite")
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:5094/v1/chat/completions")
    parser.add_argument("model", nargs="?", default="Qwen4-35B-A3B-NVFP4")
    parser.add_argument(
        "--suite",
        choices=("all", "functional", "sweep", "batch", "sampling", "prefix", "512k"),
        default="all",
        help="Suite to run (default: all = functional+sweep+batch+sampling+prefix)",
    )
    parser.add_argument("--repeat", type=int, default=3, help="Independent uncached repeats per case (default: 3)")
    parser.add_argument("--sweep-temp", type=float, default=0.0, help="Temperature for 1K..128K sweep (default: 0.0)")
    parser.add_argument("--batch-max-tokens", type=int, default=256, help="Output tokens per lane in batch suite (default: 256)")
    parser.add_argument("--include-512k", action="store_true", help="Also run the 512K single-stream stress & retrieval test")
    parser.add_argument("--json-out", default=None, help="Optional path to save full JSON results")
    args = parser.parse_args()

    nonce = f"lf-{int(time.time())}"
    info = fetch_model_info(args.url, args.model)
    max_model_len = info.get("max_model_len")
    print(
        f"Endpoint: {args.url}  |  Model: {args.model}  |  max_model_len: {max_model_len}  "
        f"|  repeat: {args.repeat}  |  Nonce: {nonce}"
    )
    print("=" * 116)

    summary: dict = {
        "url": args.url,
        "model": args.model,
        "max_model_len": max_model_len,
        "repeat": args.repeat,
        "nonce": nonce,
    }
    if args.suite in ("all", "functional"):
        summary["functional"] = run_functional(args.url, args.model, nonce)
    if args.suite in ("all", "sweep"):
        summary["sweep"] = run_sweep(args.url, args.model, nonce, args.repeat, args.sweep_temp)
    if args.suite in ("all", "batch"):
        summary["batch"] = run_batch(args.url, args.model, nonce, args.repeat, args.batch_max_tokens)
    if args.suite in ("all", "sampling"):
        summary["sampling"] = run_sampling(args.url, args.model, nonce, args.repeat)
    if args.suite in ("all", "prefix"):
        summary["prefix"] = run_prefix(args.url, args.model, nonce, args.repeat)
    if args.suite == "512k" or args.include_512k:
        summary["512k"] = run_512k(args.url, args.model, nonce, max_model_len)

    print("=" * 116)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Saved JSON results to {args.json_out}")


if __name__ == "__main__":
    main()
