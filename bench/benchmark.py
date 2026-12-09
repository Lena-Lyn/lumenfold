#!/usr/bin/env python3
"""Zero-dependency reproducible benchmark suite for Lumenfold (OpenAI-compatible API).

Covers every benchmark table in README.md / README.zh-CN.md / docs/architecture.md:
  - sweep    : single-stream math peak + uncached Python code sweep (1K..128K, cache=0)
  - batch    : continuous batching uncached scaling (2x / 4x / 8x @ ~1K Python, cache=0)
  - sampling : 3-domain lossless random sampling check (T=0.0 vs T=0.6 vs T=1.0, cache=0)
  - prefix   : 16K shared repository prefix cold vs hot TTFT across distractors
  - 512k     : single-stream uncached 512K-token stress verification (opt-in)

Usage:
    python3 bench/benchmark.py [URL] [MODEL] [--suite all|sweep|batch|sampling|prefix|512k] [--include-512k]
Example:
    python3 bench/benchmark.py http://127.0.0.1:5094/v1/chat/completions Qwen4-35B-A3B-NVFP4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request


def make_python_context(target_tokens: int, seed_tag: str) -> str:
    """Generate realistic, non-trivial Python code with a unique seed_tag to prevent prefix hits."""
    # Empirically ~142 tokens per module block under Qwen4 BPE tokenizer.
    n_blocks = max(1, int(target_tokens / 142))
    parts = [f"# Unique benchmark codebase snapshot: {seed_tag}\n"]
    for i in range(n_blocks):
        mod = (i * 17 + 3) % 97
        parts.append(
            f"class WorkerStage_{i:05d}:\n"
            f"    \"\"\"Pipeline stage {i} for snapshot {seed_tag} shard {mod}.\"\"\"\n"
            f"    def __init__(self, limit: int = {128 + (i % 64)}, weight: float = {0.25 + (i % 19) * 0.03:.2f}):\n"
            f"        self.limit = limit\n"
            f"        self.weight = weight\n"
            f"        self.pending = []\n"
            f"    def route(self, slot: int, load: int) -> int:\n"
            f"        score = (slot * {mod + 5} + load * {3 + (i % 11)}) % max(1, self.limit)\n"
            f"        return score if load < self.limit else -1\n\n"
        )
    parts.append(
        f"Summarize the highest WorkerStage index in snapshot {seed_tag} and explain how route() "
        f"handles load >= self.limit in 3 concise bullet points."
    )
    return "".join(parts)


def stream_call(
    url: str,
    model: str,
    messages: list[dict],
    temp: float = 0.0,
    max_tokens: int = 128,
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
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage: dict = {}
    out_text: list[str] = []
    out_think: list[str] = []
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
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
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
    dec_tps = (max(0, ct - 1) / gen_s) if ct > 1 else (ct / gen_s)
    tpot_ms = (gen_s * 1000.0 / max(1, ct - 1)) if ct > 1 else (gen_s * 1000.0)
    pp_tps = pt / max(1e-6, ttft_s)
    return {
        "pt": pt,
        "ct": ct,
        "cached": cached,
        "ttft_ms": ttft_s * 1000.0,
        "tpot_ms": tpot_ms,
        "wall_s": wall_s,
        "pp_tps": pp_tps,
        "dec_tps": dec_tps,
        "think_chars": len("".join(out_think)),
        "ans_chars": len("".join(out_text)),
    }


def run_sweep(url: str, model: str, nonce: str) -> dict:
    print("\n=== [1/4] Single-Stream Sweep (Uncached cache=0) ===")
    results = {}

    # Structured math peak (concise table, disable thinking to isolate pure structured peak)
    math_prompt = (
        f"[{nonce}-math] Output only a Markdown table of powers of 2 from 2^0 to 2^20 "
        f"with decimal, hex, and KiB/MiB columns. No extra prose."
    )
    r_math = stream_call(url, model, [{"role": "user", "content": math_prompt}], temp=0.0, max_tokens=192)
    results["math_peak"] = r_math
    print(
        f"{'math_peak':14s} | pt={r_math['pt']:6d} cache={r_math['cached']:5d} ct={r_math['ct']:3d} | "
        f"TTFT={r_math['ttft_ms']:7.1f}ms | TPOT={r_math['tpot_ms']:4.2f}ms | "
        f"TG={r_math['dec_tps']:6.1f} tok/s | E2E={r_math['wall_s']:5.3f}s"
    )

    # Python code context sweep: 1K .. 128K
    for label, target in [
        ("PP_1K", 1024),
        ("PP_4K", 4096),
        ("PP_8K", 8192),
        ("PP_16K", 16384),
        ("PP_32K", 32768),
        ("PP_64K", 65536),
        ("PP_128K", 131072),
    ]:
        prompt = make_python_context(target, f"{nonce}-{label}")
        r = stream_call(url, model, [{"role": "user", "content": prompt}], temp=0.0, max_tokens=128)
        results[label] = r
        print(
            f"{label:14s} | pt={r['pt']:6d} cache={r['cached']:5d} ct={r['ct']:3d} | "
            f"TTFT={r['ttft_ms']:7.1f}ms | PP={r['pp_tps']:7.1f} tok/s | "
            f"TG={r['dec_tps']:6.1f} tok/s | TPOT={r['tpot_ms']:4.2f}ms | E2E={r['wall_s']:5.3f}s"
        )
    return results


def run_batch(url: str, model: str, nonce: str) -> dict:
    print("\n=== [2/4] Continuous Batching Scaling (2x / 4x / 8x @ ~1K Python, cache=0) ===")
    results = {}
    for n in (2, 4, 8):
        prompts = [make_python_context(1024, f"{nonce}-b{n}-lane{k}") for k in range(n)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [
                ex.submit(stream_call, url, model, [{"role": "user", "content": p}], 0.0, 128)
                for p in prompts
            ]
            res = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_pt = sum(r["pt"] for r in res)
        tot_ct = sum(r["ct"] for r in res)
        tot_cached = sum(r["cached"] for r in res)
        max_ttft_s = max(r["ttft_ms"] for r in res) / 1000.0
        avg_ttft_ms = sum(r["ttft_ms"] for r in res) / n
        pure_dec_s = max(1e-6, wall - max_ttft_s)
        agg_pp = tot_pt / max(1e-6, max_ttft_s)
        agg_dec = tot_ct / pure_dec_s
        lane_sum = sum(r["dec_tps"] for r in res)
        results[f"{n}x"] = {
            "tot_pt": tot_pt,
            "tot_ct": tot_ct,
            "cached": tot_cached,
            "avg_ttft_ms": avg_ttft_ms,
            "max_ttft_ms": max_ttft_s * 1000.0,
            "agg_pp_tps": agg_pp,
            "agg_dec_tps": agg_dec,
            "lane_sum_tps": lane_sum,
            "wall_s": wall,
        }
        print(
            f"{f'{n}x_batch':14s} | pt={tot_pt:6d} cache={tot_cached:4d} ct={tot_ct:4d} | "
            f"TTFT(avg/max)={avg_ttft_ms:5.1f}/{max_ttft_s*1000:5.1f}ms | "
            f"PP={agg_pp:7.1f} tok/s | TG(agg)={agg_dec:6.1f} tok/s (sum={lane_sum:6.1f}) | E2E={wall:5.3f}s"
        )
    return results


def run_sampling(url: str, model: str, nonce: str) -> dict:
    print("\n=== [3/4] Lossless Random Sampling Check (T=0.0 vs T=0.6 vs T=1.0, 3 domains, cache=0) ===")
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
    results = {}
    t0_mean = None
    for temp in (0.0, 0.6, 1.0):
        speeds = []
        detail = {}
        for dom, body, mt in templates:
            tag = f"[{nonce}-samp-T{temp}-{dom}] "
            r = stream_call(url, model, [{"role": "user", "content": tag + body}], temp=temp, max_tokens=mt)
            speeds.append(r["dec_tps"])
            detail[dom] = round(r["dec_tps"], 2)
        mean_tps = sum(speeds) / len(speeds)
        if temp == 0.0:
            t0_mean = mean_tps
        pct = (mean_tps / t0_mean * 100.0) if t0_mean else 100.0
        results[f"T={temp}"] = {"mean_tps": round(mean_tps, 2), "pct_of_greedy": round(pct, 1), "domains": detail}
        print(
            f"T={temp:<3.1f}          | mean={mean_tps:6.2f} tok/s ({pct:5.1f}% of T=0) | "
            f"zh={detail['zh_sys']:6.1f}  py={detail['py_code']:6.1f}  math={detail['math_step']:6.1f}"
        )
    return results


def run_prefix(url: str, model: str, nonce: str) -> dict:
    print("\n=== [4/4] 16K Shared Prefix Cold -> Promote -> Hot TTFT (Hybrid GDN 2-Hit Promotion) ===")
    shared_sys = (
        f"You are auditing repository snapshot {nonce}-shared-prefix.\n\n"
        + make_python_context(16384, f"{nonce}-shared-repo")
    )
    q1 = "Question 1: State the exact snapshot tag and explain route() return value when load == self.limit."
    q2 = "Question 2: State the exact snapshot tag and explain what self.weight controls in __init__."
    q3 = "Question 3: State the exact snapshot tag and explain what self.pending stores in WorkerStage."

    # 1st request: cold prefill, records 64-tok page hashes into shared_prefix_seen
    r_cold = stream_call(
        url,
        model,
        [{"role": "system", "content": shared_sys}, {"role": "user", "content": q1}],
        temp=0.0,
        max_tokens=64,
    )
    # 2nd request with same prefix: triggers automatic hybrid GDN+KV capture at deepest shared page boundary
    r_promote = stream_call(
        url,
        model,
        [{"role": "system", "content": shared_sys}, {"role": "user", "content": q2}],
        temp=0.0,
        max_tokens=64,
    )
    # Two unrelated distractors to verify cross-request persistence
    for d in range(2):
        stream_call(
            url,
            model,
            [{"role": "user", "content": f"[{nonce}-distractor-{d}] List 5 prime numbers above 100."}],
            temp=0.0,
            max_tokens=32,
        )
    # 3rd request: hot shared_prefix hit after distractors
    r_hot = stream_call(
        url,
        model,
        [{"role": "system", "content": shared_sys}, {"role": "user", "content": q3}],
        temp=0.0,
        max_tokens=64,
    )
    speedup = r_cold["ttft_ms"] / max(1e-6, r_hot["ttft_ms"])
    print(
        f"cold (1st)     | pt={r_cold['pt']:6d} cache={r_cold['cached']:6d} | TTFT={r_cold['ttft_ms']:7.2f}ms "
        f"(PP={r_cold['pp_tps']:7.1f} tok/s)"
    )
    print(
        f"promote (2nd)  | pt={r_promote['pt']:6d} cache={r_promote['cached']:6d} | TTFT={r_promote['ttft_ms']:7.2f}ms "
        f"(captures shared GDN+KV snapshot)"
    )
    print(
        f"hot (3rd+)     | pt={r_hot['pt']:6d} cache={r_hot['cached']:6d} | TTFT={r_hot['ttft_ms']:7.2f}ms "
        f"| speedup={speedup:5.1f}x"
    )
    return {"cold": r_cold, "promote": r_promote, "hot": r_hot, "speedup": round(speedup, 2)}


def run_512k(url: str, model: str, nonce: str) -> dict:
    print("\n=== [Extra] Single-Stream Uncached 512K Context Stress Test (cache=0) ===")
    prompt = make_python_context(520000, f"{nonce}-512k")
    r = stream_call(url, model, [{"role": "user", "content": prompt}], temp=0.0, max_tokens=64, timeout=900)
    print(
        f"{'PP_512K':14s} | pt={r['pt']:6d} cache={r['cached']:5d} ct={r['ct']:3d} | "
        f"TTFT={r['ttft_ms']/1000.0:6.2f}s | PP={r['pp_tps']:7.1f} tok/s | "
        f"TG={r['dec_tps']:6.1f} tok/s | E2E={r['wall_s']:6.2f}s"
    )
    return r


def main() -> None:
    parser = argparse.ArgumentParser(description="Lumenfold reproducible uncached benchmark suite")
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:5094/v1/chat/completions")
    parser.add_argument("model", nargs="?", default="Qwen4-35B-A3B-NVFP4")
    parser.add_argument(
        "--suite",
        choices=("all", "sweep", "batch", "sampling", "prefix", "512k"),
        default="all",
        help="Which benchmark suite to run (default: all = sweep+batch+sampling+prefix)",
    )
    parser.add_argument("--include-512k", action="store_true", help="Also run the 512K single-stream stress test")
    parser.add_argument("--json-out", default=None, help="Optional path to save raw JSON results")
    args = parser.parse_args()

    nonce = f"lf-{int(time.time())}"
    print(f"Endpoint: {args.url}  |  Model: {args.model}  |  Nonce: {nonce}")
    print("=" * 108)

    summary: dict = {"url": args.url, "model": args.model, "nonce": nonce}
    if args.suite in ("all", "sweep"):
        summary["sweep"] = run_sweep(args.url, args.model, nonce)
    if args.suite in ("all", "batch"):
        summary["batch"] = run_batch(args.url, args.model, nonce)
    if args.suite in ("all", "sampling"):
        summary["sampling"] = run_sampling(args.url, args.model, nonce)
    if args.suite in ("all", "prefix"):
        summary["prefix"] = run_prefix(args.url, args.model, nonce)
    if args.suite == "512k" or args.include_512k:
        summary["512k"] = run_512k(args.url, args.model, nonce)

    print("=" * 108)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Saved JSON results to {args.json_out}")


if __name__ == "__main__":
    main()
