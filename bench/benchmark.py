#!/usr/bin/env python3
"""Zero-dependency uncached live benchmark for Lumenfold (OpenAI-compatible /v1/chat/completions).

Every prompt includes a unique timestamp nonce so prefix cache cannot inflate numbers.
Usage:
    python3 bench/benchmark.py [URL] [MODEL]
Example:
    python3 bench/benchmark.py http://127.0.0.1:8000/v1/chat/completions Qwen4-35B-A3B-NVFP4
"""
import concurrent.futures
import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1/chat/completions"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen4-35B-A3B-NVFP4"
NONCE = f"run-{int(time.time())}"


def stream_call(prompt: str, temp: float = 0.6, max_tokens: int = 512):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95 if temp > 0 else 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temp > 0:
        body["top_k"] = 20
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage = {}
    out_text = []
    out_think = []
    with urllib.request.urlopen(req, timeout=240) as resp:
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
            if choices:
                d = choices[0].get("delta") or {}
                c = d.get("content") or ""
                r = d.get("reasoning_content") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    out_text.append(c)
                if r:
                    out_think.append(r)
    t1 = time.perf_counter()
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft = (t_first - t0) if t_first else (t1 - t0)
    gen_s = max(1e-6, t1 - (t_first or t0))
    wall = t1 - t0
    return {
        "pt": pt,
        "ct": ct,
        "cached": cached,
        "ttft_ms": ttft * 1000.0,
        "wall_s": wall,
        "dec_tps": ct / gen_s,
        "prefill_tps": pt / max(1e-6, ttft),
        "think_chars": len("".join(out_think)),
        "ans_chars": len("".join(out_text)),
    }


def run_concurrent(label: str, prompts: list[str], temp: float, max_tokens: int = 1024):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        futs = [ex.submit(stream_call, p, temp, max_tokens) for p in prompts]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_ct = sum(r["ct"] for r in res)
    tot_pt = sum(r["pt"] for r in res)
    max_ttft = max(r["ttft_ms"] for r in res) / 1000.0
    pure_s = max(1e-6, wall - max_ttft)
    per_lane = [round(r["dec_tps"], 1) for r in res]
    cached_any = sum(r["cached"] for r in res)
    print(
        f"{label:22s} | pt={tot_pt:5d} cache={cached_any} | ct={tot_ct:4d} | "
        f"wall={wall:5.2f}s | e2e={tot_ct/wall:6.1f} | pure_dec={tot_ct/pure_s:6.1f} tok/s | lanes={per_lane}"
    )


if __name__ == "__main__":
    print(f"Endpoint: {URL}  |  Model: {MODEL}  |  Nonce: {NONCE}")
    print("=" * 108)

    singles = [
        (
            "1x_ZH_Chat_T0.6",
            f"[{NONCE}-zh] 请用通俗、具体的工程视角分析：在本地 32GB 显存单卡上部署 MoE 大模型时，为什么瓶颈往往同时出现在显存带宽和 KV Cache 容量？给出 4 条可执行建议。",
            0.6,
            600,
        ),
        (
            "1x_Python_Code_T0.6",
            f"[{NONCE}-py] Write a clean Python asyncio LRU cache with TTL expiration, per-key singleflight deduplication, hit/miss stats, and 4 pytest unit tests. Keep your reasoning brief and output full code.",
            0.6,
            1400,
        ),
        (
            "1x_Math_Step_T0.6",
            f"[{NONCE}-m6] A factory produces widgets on 3 lines: Line A makes 45/hr with 2% defect rate, Line B makes 60/hr with 3.5% defect rate, Line C makes 35/hr with 1% defect rate. In an 8-hour shift, how many non-defective widgets are produced in total, and what is the overall defect percentage? Show step-by-step arithmetic.",
            0.6,
            600,
        ),
        (
            "1x_Math_Step_T0",
            f"[{NONCE}-m0] Compute the exact sum of squares 1^2 + 2^2 + ... + 40^2 and sum of cubes 1^3 + 2^3 + ... + 20^3, verifying both with closed-form formulas step by step.",
            0.0,
            600,
        ),
    ]
    for label, prompt, temp, mt in singles:
        r = stream_call(prompt, temp=temp, max_tokens=mt)
        print(
            f"{label:22s} | pt={r['pt']:5d} cache={r['cached']} | ct={r['ct']:4d} | "
            f"ttft={r['ttft_ms']:6.1f}ms | dec={r['dec_tps']:6.1f} tok/s | "
            f"(think={r['think_chars']}c ans={r['ans_chars']}c)"
        )

    long_doc = "\n".join(
        f"Record #{i} [{NONCE}]: service=gateway-{i%17} latency_ms={12 + (i*37)%180} "
        f"status={200 if i%19 else 503} bytes={1024 + (i*97)%8192} region=ap-east-{i%4}"
        for i in range(650)
    )
    r_long = stream_call(
        f"Below are server telemetry records ({NONCE}). Count status=503 records and summarize latency range in 3 bullets:\n\n{long_doc}",
        temp=0.6,
        max_tokens=200,
    )
    print(
        f"{'1x_31K_Cold_Prefill':22s} | pt={r_long['pt']:5d} cache={r_long['cached']} | ct={r_long['ct']:4d} | "
        f"ttft={r_long['ttft_ms']:6.1f}ms ({r_long['prefill_tps']:7.1f} tok/s) | dec={r_long['dec_tps']:6.1f} tok/s"
    )

    conc_py = [
        f"[{NONCE}-c1] Keep thinking brief and write a complete Python thread-safe ring buffer class with blocking push/pop and timeout support.",
        f"[{NONCE}-c2] Keep thinking brief and write a complete Python sliding-window rate limiter with burst credits and key expiry.",
        f"[{NONCE}-c3] Keep thinking brief and write a complete Python incremental JSONL log tailer handling log rotation and byte-offset checkpoints.",
        f"[{NONCE}-c4] Keep thinking brief and write a complete Python dependency-graph topological sorter with shortest-cycle detection.",
    ]
    run_concurrent("4x_Python_Code_T0.6", conc_py, temp=0.6, max_tokens=1100)

    conc_math = [
        f"[{NONCE}-cm1] Compute the prime factorization of 360360, total divisor count, and Euler totient phi(360360) step by step.",
        f"[{NONCE}-cm2] Solve 2x + 3y - z = 5, 4x - y + 2z = 11, -x + 2y + 3z = 14 via Gaussian elimination step by step and verify.",
        f"[{NONCE}-cm3] Compute compound balance of $12,500 at 6% APR compounded monthly for 5 years with yearly table.",
        f"[{NONCE}-cm4] Output a clean Markdown table of powers of 2 from 2^0 to 2^20 with hex values and KiB/MiB notes.",
    ]
    run_concurrent("4x_MathStruct_T0", conc_math, temp=0.0, max_tokens=700)
    print("=" * 108)
