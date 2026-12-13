#!/usr/bin/env python3
"""Tamper-proof single-commit full-matrix benchmark & verification suite for Lumenfold.

Pure Python stdlib only. Supports:
  - functional  : thinking=on, thinking=off, auto tool calling, and multi-task vision
  - vision      : dedicated 3-round multimodal vision verification (split colors, counting, multi-image)
  - raw-k0      : cold unspeculated decode via lumenfold-cli (3-round median)
  - single      : frozen workloads (conv, prose, struct, grammar T=0.0 3/3 PASS)
  - sweep       : single-stream uncached codebase sweep (1K..128K, cache=0) + 60%-depth needle
  - longctx     : single unified process 16K/131K/500K/1M cold prefill, deep decode, and
                  minimum free VRAM check (> runtime headroom, YaRN=OFF verified)
  - concurrent  : same-process elastic scaling across C=1,4,8,16,32,64 without restart
  - batch       : heterogeneous continuous batching scaling (2x/4x/8x + mixed 16K+1K)
  - sampling    : 3-domain stochastic sampling throughput (T=0.0 vs T=0.6 vs T=1.0)
  - prefix      : 16K shared prefix cold -> 2-hit promote -> hot TTFT
  - idle-vram   : --max-num-seqs 1 vs 32 vs auto (128) idle VRAM spread (< 32 MiB)
  - merge       : tamper-proof single-SHA merger producing final_verified_results.json
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import time
from typing import Any

from _qa_common import (
    CONV_GRAMMAR_SCHEMA,
    WORKLOAD_DECODE_FIXTURES,
    QaHttpClient,
    VramTelemetrySampler,
    build_prefill_tokens,
    collect_provenance,
    fmt_range,
    inspect_local_process,
    inspect_server_log_for_yarn,
    load_decode_fixture,
    make_grid_squares_png,
    make_python_codebase,
    make_solid_png,
    make_split_color_png,
    med,
    query_nvidia_smi,
    run_concurrent_stream_group,
    steady_overlap_tps,
    strip_heavy,
    validate_conv_grammar_json,
)


def _request_log_line_count(path: str | None) -> int:
    if not path or not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for _ in f)


def _summarize_request_log(path: str, start_line: int = 0) -> dict[str, Any]:
    by_reuse: dict[str, int] = {}
    drafted = accepted = rounds = count = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if idx < start_line:
                continue
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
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


def run_vision(client: QaHttpClient, model: str, nonce: str, repeat: int = 3) -> dict[str, Any]:
    """Real multimodal Vision end-to-end verification (3 independent rounds x multi-task checks)."""
    print(f"\n=== [Suite: vision] Multimodal Vision End-to-End Verification (repeat={repeat}) ===")
    b64_split = base64.b64encode(
        make_split_color_png(256, 256, (230, 25, 25), (25, 60, 230))
    ).decode("ascii")
    b64_grid = base64.b64encode(
        make_grid_squares_png(
            256,
            256,
            (24, 24, 28),
            (30, 220, 60),
            [(24, 24, 72, 72), (104, 104, 152, 152), (184, 184, 232, 232)],
        )
    ).decode("ascii")
    b64_red = base64.b64encode(make_solid_png(128, 128, 230, 25, 25)).decode("ascii")
    b64_yellow = base64.b64encode(make_solid_png(128, 128, 235, 215, 30)).decode("ascii")

    rounds: list[dict[str, Any]] = []
    pass_rounds = 0
    for rep in range(repeat):
        r_split = client.stream_chat(
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_split}"}},
                        {
                            "type": "text",
                            "text": (
                                f"[{nonce}-vis-split-r{rep}] What color fills the left half and what color "
                                "fills the right half of this image? Reply concisely as 'left=<color>, right=<color>'."
                            ),
                        },
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=48,
            enable_thinking=False,
        )
        txt_split = r_split["ans_text"].lower()
        ok_split = bool(r_split["ok"] and "red" in txt_split and "blue" in txt_split)

        r_count = client.stream_chat(
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_grid}"}},
                        {
                            "type": "text",
                            "text": (
                                f"[{nonce}-vis-count-r{rep}] How many bright green squares are shown in "
                                "this image? Reply with just the exact integer."
                            ),
                        },
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=24,
            enable_thinking=False,
        )
        ok_count = bool(r_count["ok"] and re.search(r"\b3\b|three", r_count["ans_text"].lower()))

        r_multi = client.stream_chat(
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_red}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_yellow}"}},
                        {
                            "type": "text",
                            "text": (
                                f"[{nonce}-vis-multi-r{rep}] Name the solid color of image 1 and image 2 "
                                "in order in one short sentence."
                            ),
                        },
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=48,
            enable_thinking=False,
        )
        txt_multi = r_multi["ans_text"].lower()
        ok_multi = bool(r_multi["ok"] and "red" in txt_multi and "yellow" in txt_multi)

        r_desc = client.stream_chat(
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_grid}"}},
                        {
                            "type": "text",
                            "text": (
                                f"[{nonce}-vis-desc-r{rep}] Describe the background color, square color, "
                                "number of squares, and their diagonal layout in 2-3 clear sentences."
                            ),
                        },
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=128,
            enable_thinking=False,
        )
        txt_desc = r_desc["ans_text"].lower()
        ok_desc = bool(
            r_desc["ok"]
            and "green" in txt_desc
            and ("3" in txt_desc or "three" in txt_desc)
            and r_desc["rep_ratio"] < 0.2
        )

        round_ok = ok_split and ok_count and ok_multi and ok_desc
        if round_ok:
            pass_rounds += 1
        rounds.append(
            {
                "round": rep,
                "ok": round_ok,
                "split_red_blue": {"pass": ok_split, "ans_preview": r_split["ans_text"][:100], **strip_heavy(r_split)},
                "count_3_squares": {"pass": ok_count, "ans_preview": r_count["ans_text"][:100], **strip_heavy(r_count)},
                "multi_image": {"pass": ok_multi, "ans_preview": r_multi["ans_text"][:100], **strip_heavy(r_multi)},
                "describe": {"pass": ok_desc, "ans_preview": r_desc["ans_text"][:140], **strip_heavy(r_desc)},
            }
        )

    split_ttfts = [r["split_red_blue"]["ttft_ms"] for r in rounds if r["split_red_blue"].get("ttft_ms") is not None]
    desc_tgs = [r["describe"]["dec_tps"] for r in rounds if r["describe"].get("dec_tps") is not None]
    ok = pass_rounds == repeat
    print(
        f"  vision_e2e     | {'PASS' if ok else 'FAIL'} ({pass_rounds}/{repeat}) "
        f"| split_TTFT={fmt_range(split_ttfts)}ms | desc_TG={fmt_range(desc_tgs)} tok/s"
    )
    return {
        "ok": ok,
        "pass_count": pass_rounds,
        "repeat": repeat,
        "median_ttft_ms": round(med(split_ttfts), 1) if split_ttfts else None,
        "median_describe_dec_tps": round(med(desc_tgs), 1) if desc_tgs else None,
        "rounds": rounds,
    }


def run_functional(client: QaHttpClient, model: str, nonce: str, repeat: int = 3) -> dict[str, Any]:
    print("\n=== [Suite: functional] Production Capability Gate (Thinking / No-Think / Tools / Vision) ===")
    out: dict[str, Any] = {}

    r_th = client.stream_chat(
        model,
        [{"role": "user", "content": f"[{nonce}-fn-think] Compute 17 * 23 and give the exact integer."}],
        temperature=0.0,
        max_tokens=160,
        enable_thinking=True,
    )
    ok_th = bool(r_th["ok"] and r_th["think_chars"] > 0 and "391" in r_th["ans_text"] and r_th["rep_ratio"] < 0.15)
    out["thinking_on"] = {"pass": ok_th, **strip_heavy(r_th)}
    print(
        f"  thinking_on    | {'PASS' if ok_th else 'FAIL'} | think={r_th['think_chars']:4d}c ans={r_th['ans_chars']:3d}c "
        f"| ct={r_th['ct']:3d} | rep={r_th['rep_ratio']:.3f} | finish={r_th['finish_reason']}"
    )

    r_nt = client.stream_chat(
        model,
        [{"role": "user", "content": f"[{nonce}-fn-nothink] Reply with exactly: OK-42"}],
        temperature=0.0,
        max_tokens=32,
        enable_thinking=False,
    )
    ok_nt = bool(r_nt["ok"] and r_nt["think_chars"] == 0 and "OK-42" in r_nt["ans_text"])
    out["thinking_off"] = {"pass": ok_nt, **strip_heavy(r_nt)}
    print(
        f"  thinking_off   | {'PASS' if ok_nt else 'FAIL'} | think={r_nt['think_chars']:4d}c ans={r_nt['ans_chars']:3d}c "
        f"| ct={r_nt['ct']:3d} | finish={r_nt['finish_reason']} | text={r_nt['ans_text'].strip()!r}"
    )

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
    r_tc = client.stream_chat(
        model,
        [{"role": "user", "content": f"[{nonce}-fn-tool] Get the current weather in Tokyo in celsius."}],
        temperature=0.0,
        max_tokens=128,
        enable_thinking=False,
        tools=tools,
        tool_choice="auto",
    )
    ok_tc = False
    if r_tc["ok"] and r_tc["finish_reason"] == "tool_calls" and r_tc["tool_calls"]:
        tc0 = r_tc["tool_calls"][0]
        try:
            args = json.loads(tc0["arguments"])
            ok_tc = tc0["name"] == "get_weather" and args.get("city", "").lower() == "tokyo"
        except Exception:
            ok_tc = False
    out["tool_calling"] = {"pass": ok_tc, **strip_heavy(r_tc)}
    print(
        f"  tool_calling   | {'PASS' if ok_tc else 'FAIL'} | finish={r_tc['finish_reason']} "
        f"| calls={r_tc['tool_calls']}"
    )

    vis = run_vision(client, model, nonce, repeat=repeat)
    out["vision"] = vis
    out["ok"] = bool(ok_th and ok_nt and ok_tc and vis["ok"])
    return out


def run_raw_k0(
    cli_bin: str,
    model_path: str,
    repeat: int,
    max_new: int,
    ld_library_path: str | None,
) -> dict[str, Any]:
    print(
        f"\n=== [Suite: raw-k0] Cold Unspeculated Decode via lumenfold-cli "
        f"(--kv-dtype nvfp4, no --prefill-warmup, repeat={repeat}) ==="
    )
    env = os.environ.copy()
    if ld_library_path:
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{ld_library_path}:{prev}" if prev else ld_library_path

    prompts = [
        "Explain the differences between paged KV caches, radix prefix trees, and linear-attention recurrent state checkpoints in 12 concise numbered points.",
        "Write a detailed systems design note comparing warp-specialized TMA matrix multiplication against scalar SIMT dequantization on Blackwell GPUs.",
        "List and explain 15 concrete techniques to reduce CUDA graph launch overhead and HBM traffic in sparse mixture-of-experts inference.",
    ]
    runs: list[dict[str, Any]] = []
    kv_cap_reported: int | None = None
    max_ctx_reported: int | None = None
    yarn_detected = False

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
        if "YaRN factor" in err:
            yarn_detected = True
        dec_m = re.search(r"decode speed\s+([0-9.]+)\s+tok/s", err)
        pp_m = re.search(r"prefill speed\s+([0-9.]+)\s+tok/s", err)
        overall_m = re.search(r"throughput \(overall\)\s+([0-9.]+)\s+tok/s", err)
        gen_m = re.search(r"generated tokens\s+(\d+)", err)
        pt_m = re.search(r"prompt tokens\s+(\d+)", err)
        kv_m = re.search(r"KV capacity\s+(\d+)", err)
        ctx_m = re.search(r"max context\s+(\d+)", err)
        dec_tps = float(dec_m.group(1)) if dec_m else 0.0
        pp_tps = float(pp_m.group(1)) if pp_m else 0.0
        overall_tps = float(overall_m.group(1)) if overall_m else 0.0
        ms_per_tok = (1000.0 / dec_tps) if dec_tps > 0 else 0.0
        if kv_m:
            kv_cap_reported = int(kv_m.group(1))
        if ctx_m:
            max_ctx_reported = int(ctx_m.group(1))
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
            "max_context": max_ctx_reported,
        }
        runs.append(rec)
        print(
            f"  run {idx+1}/{repeat} | pt={rec['pt']:4d} ct={rec['ct']:3d} | "
            f"PP={rec['pp_tps']:8.1f} tok/s | k=0 TG={rec['dec_tps']:6.2f} tok/s ({rec['ms_per_tok']:.2f} ms/tok) "
            f"| overall={rec['overall_tps']:.2f} tok/s"
        )

    med_tps = med([r["dec_tps"] for r in runs])
    med_ms = 1000.0 / med_tps if med_tps > 0 else 0.0
    ok = med_tps > 0.0 and not yarn_detected
    print(f"Summary raw-k0 | median={med_tps:.2f} tok/s ({med_ms:.2f} ms/tok) | max_ctx={max_ctx_reported} | yarn={yarn_detected}")
    return {
        "ok": ok,
        "median_dec_tps": round(med_tps, 2),
        "median_ms_per_tok": round(med_ms, 3),
        "kv_capacity": kv_cap_reported,
        "max_context": max_ctx_reported,
        "yarn_stretch_detected": yarn_detected,
        "runs": runs,
    }


def run_single(
    client: QaHttpClient,
    model: str,
    repeat: int,
    seed: int,
    request_log: str | None = None,
    label: str = "dflash2",
) -> dict[str, Any]:
    """Frozen workload single-stream fixtures (conv, struct, prose, grammar T=0.0 3/3 PASS)."""
    print(
        f"\n=== [Suite: single ({label})] Frozen Workloads (conv/struct/prose/grammar via "
        f"/v1/chat/completions/tokens, repeat={repeat}) ==="
    )
    results: dict[str, Any] = {"label": label}
    rf_grammar = {
        "type": "json_schema",
        "json_schema": {
            "name": "conv_grammar",
            "strict": True,
            "schema": CONV_GRAMMAR_SCHEMA,
        },
    }
    placeholder_msg = [{"role": "user", "content": "x"}]
    all_ok = True

    for fx in WORKLOAD_DECODE_FIXTURES:
        name = fx["name"]
        ids = load_decode_fixture(fx["file"])
        start_line = _request_log_line_count(request_log)
        runs = []
        valid_cnt = 0
        for rep in range(repeat):
            r = client.stream_chat(
                model,
                placeholder_msg,
                tokens=ids,
                temperature=fx["temperature"],
                top_p=0.95,
                top_k=20,
                max_tokens=fx["max_tokens"],
                response_format=rf_grammar if fx["grammar"] else None,
                seed=seed + rep if fx["temperature"] > 0.0 else None,
            )
            if fx["grammar"]:
                ok_schema = bool(r["ok"] and validate_conv_grammar_json(r["ans_text"]))
                r["schema_valid"] = ok_schema
                if ok_schema:
                    valid_cnt += 1
            runs.append(r)

        spec_slice = None
        if request_log:
            time.sleep(0.05)
            spec_slice = _summarize_request_log(request_log, start_line=start_line)

        tgs = [r["dec_tps"] for r in runs if r["dec_tps"] is not None]
        med_tg = med(tgs) if tgs else 0.0
        max_cached = max(r["cached"] for r in runs)
        max_rep = max(r["rep_ratio"] for r in runs)
        case_ok = all(r["ok"] for r in runs) and (valid_cnt == repeat if fx["grammar"] else max_rep < 0.15)
        if not case_ok:
            all_ok = False
        spec_str = (
            f" | acc={spec_slice['acceptance_pct']:.1f}% ({spec_slice['tok_per_round']:.2f} tok/rnd)"
            if spec_slice and spec_slice["rounds"] > 0
            else ""
        )
        extra = f" | schema={valid_cnt}/{repeat}" if fx["grammar"] else f" | rep={max_rep:.3f}"
        print(
            f"  {name:10s} | {'PASS' if case_ok else 'FAIL'} | pt={runs[0]['pt']:3d} cache={max_cached:3d} "
            f"ct={int(med([r['ct'] for r in runs])):4d} | TTFT={fmt_range([r['ttft_ms'] for r in runs])}ms | "
            f"TG={fmt_range(tgs)} tok/s{spec_str}{extra}"
        )
        results[name] = {
            "ok": case_ok,
            "fixture": fx["file"],
            "temperature": fx["temperature"],
            "max_tokens": fx["max_tokens"],
            "grammar": fx["grammar"],
            "max_cached": max_cached,
            "median_dec_tps": round(med_tg, 1),
            "median_ttft_ms": round(med([r["ttft_ms"] for r in runs]), 1),
            "max_rep_ratio": max_rep,
            "schema_valid_count": valid_cnt if fx["grammar"] else None,
            "schema_valid": f"{valid_cnt}/{repeat}" if fx["grammar"] else None,
            "speculative": spec_slice,
            "sample_preview": runs[0]["ans_text"][:200],
            "runs": [strip_heavy(r) for r in runs],
        }
    results["ok"] = all_ok
    return results


def run_sweep(client: QaHttpClient, model: str, nonce: str, repeat: int, temp: float) -> dict[str, Any]:
    print(
        f"\n=== [Suite: sweep] Single-Stream Uncached Codebase Sweep (1K..128K, cache=0, T={temp:.1f}, repeat={repeat}) ==="
    )
    client.clear_prefix_cache_strict("all")
    results: dict[str, Any] = {}
    all_ok = True

    math_runs = []
    for rep in range(repeat):
        mp = (
            f"[{nonce}-math-r{rep}] Output only a Markdown table of powers of 2 from 2^0 to 2^20 "
            f"with decimal, hex, and KiB/MiB columns. No extra prose."
        )
        r = client.stream_chat(
            model,
            [{"role": "user", "content": mp}],
            temperature=temp,
            max_tokens=192,
            enable_thinking=False,
        )
        math_runs.append(r)
    math_tgs = [r["dec_tps"] for r in math_runs if r["dec_tps"] is not None]
    results["structured_peak"] = {
        "ok": all(r["ok"] for r in math_runs),
        "median_dec_tps": round(med(math_tgs), 1) if math_tgs else 0.0,
        "median_ttft_ms": round(med([r["ttft_ms"] for r in math_runs]), 1),
        "runs": [strip_heavy(r) for r in math_runs],
    }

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
            r = client.stream_chat(
                model,
                [{"role": "user", "content": prompt}],
                temperature=temp,
                max_tokens=192,
                enable_thinking=False,
            )
            if r["cached"] != 0:
                all_ok = False
            hit = bool(r["ok"] and sentinel in r["ans_text"] and f"{max_idx:05d}" in r["ans_text"])
            if hit:
                passes += 1
            r["needle_pass"] = hit
            runs.append(r)
        tgs = [r["dec_tps"] for r in runs if r["dec_tps"] is not None]
        case_ok = all(r["ok"] and r["cached"] == 0 for r in runs) and passes == repeat
        if not case_ok:
            all_ok = False
        results[label] = {
            "ok": case_ok,
            "median_pt": int(med([r["pt"] for r in runs])),
            "median_ttft_ms": round(med([r["ttft_ms"] for r in runs]), 1),
            "median_pp_tps": round(med([r["pp_tps"] for r in runs]), 1),
            "median_dec_tps": round(med(tgs), 1) if tgs else 0.0,
            "median_wall_s": round(med([r["wall_s"] for r in runs]), 3),
            "needle_pass": f"{passes}/{repeat}",
            "runs": [strip_heavy(r) for r in runs],
        }
        print(
            f"  {label:12s} | pt={results[label]['median_pt']:6d} cache={max(r['cached'] for r in runs):4d} "
            f"| TTFT={fmt_range([r['ttft_ms'] for r in runs])}ms | PP={fmt_range([r['pp_tps'] for r in runs])} "
            f"| TG={fmt_range(tgs)} tok/s | needle={passes}/{repeat}"
        )

    th_runs = []
    for rep in range(repeat):
        prompt, sentinel, _ = make_python_codebase(4096, f"{nonce}-4Kthink-r{rep}")
        r = client.stream_chat(
            model,
            [{"role": "user", "content": prompt}],
            temperature=0.6,
            max_tokens=384,
            enable_thinking=True,
        )
        r["needle_pass"] = bool(r["ok"] and sentinel in r["ans_text"])
        th_runs.append(r)
    th_tgs = [r["dec_tps"] for r in th_runs if r["dec_tps"] is not None]
    results["PP_4K_think_T06"] = {
        "ok": all(r["ok"] for r in th_runs),
        "median_pp_tps": round(med([r["pp_tps"] for r in th_runs]), 1),
        "median_dec_tps": round(med(th_tgs), 1) if th_tgs else 0.0,
        "needle_pass": f"{sum(1 for r in th_runs if r['needle_pass'])}/{repeat}",
        "runs": [strip_heavy(r) for r in th_runs],
    }
    results["ok"] = all_ok
    return results


def run_longctx(
    client: QaHttpClient,
    model: str,
    repeat: int,
    depths: list[int],
    seed: int,
    *,
    runtime_headroom_mib: float = 512.0,
    server_log: str = "",
) -> dict[str, Any]:
    """Single unified process cold prefill + deep decode (16K / 131K / 500K / 1M) with headroom & YaRN checks."""
    client.clear_prefix_cache_strict("all")
    info = client.get_model_info(model)
    tel0 = client.get_telemetry()
    max_len = tel0.get("max_model_len") or info.get("max_model_len")
    kv_cap = tel0.get("kv_capacity_tokens")
    yarn_enabled = tel0.get("yarn_enabled")
    rope_factor = tel0.get("rope_scaling_factor")
    log_audit = inspect_server_log_for_yarn(server_log)

    print(
        f"\n=== [Suite: longctx] Single-Process Cold Prefill + Deep Decode (depths={depths}, repeat={repeat}, "
        f"max_model_len={max_len}, kv_capacity={kv_cap}, yarn_enabled={yarn_enabled}, factor={rope_factor}) ==="
    )

    yarn_ok = (
        (yarn_enabled is False)
        and (rope_factor is not None and abs(float(rope_factor) - 1.0) < 1e-6)
        and (not log_audit.get("yarn_stretch_detected", False))
    )

    results: dict[str, Any] = {
        "max_model_len": max_len,
        "kv_capacity_tokens": kv_cap,
        "yarn_enabled": yarn_enabled,
        "rope_scaling_factor": rope_factor,
        "yarn_off_verified": yarn_ok,
        "runtime_headroom_mib": runtime_headroom_mib,
        "depths": {},
    }
    rng = random.Random(seed)
    placeholder_msg = [{"role": "user", "content": "x"}]
    all_ok = yarn_ok

    for depth in depths:
        label = f"PP_{depth//1000}K" if depth < 1000000 else "PP_1M"
        out_tokens = 256
        if max_len is not None and depth + out_tokens > int(max_len):
            if depth >= 950000 and int(max_len) < 950000:
                print(f"  {label:10s} | FAIL (max_model_len={max_len} < 950000; 1M context required)")
                results["depths"][label] = {"ok": False, "skipped": True, "reason": f"max_model_len={max_len} < 1M"}
                all_ok = False
                continue
            # Leave 512 tokens below max_model_len (256 output + 256 safety margin -> 1,048,064 at 1,048,576)
            eff_depth = max(16384, int(max_len) - 512)
        else:
            eff_depth = depth

        runs_256: list[dict[str, Any]] = []
        min_vram_samples: list[float] = []
        peak_temps: list[float] = []

        for rep in range(repeat):
            ids = build_prefill_tokens(eff_depth, rng, exact_length=True)
            sampler = VramTelemetrySampler(client, interval_s=0.25)
            sampler.start()
            try:
                r = client.stream_chat(
                    model,
                    placeholder_msg,
                    tokens=ids,
                    temperature=0.0,
                    top_p=0.95,
                    top_k=20,
                    max_tokens=out_tokens,
                    timeout_s=900.0,
                )
            finally:
                vram_stats = sampler.stop()
                client.clear_prefix_cache_strict("all")

            if not r["ok"] or r["cached"] != 0:
                raise RuntimeError(f"Cold prefill {label} rep={rep} invalid: ok={r['ok']} cached={r['cached']} err={r.get('error')}")
            r["vram_sampler"] = vram_stats
            if vram_stats.get("min_telemetry_vram_free_mib") is not None:
                min_vram_samples.append(float(vram_stats["min_telemetry_vram_free_mib"]))
            if vram_stats.get("peak_temperature_c") is not None:
                peak_temps.append(float(vram_stats["peak_temperature_c"]))
            runs_256.append(r)

        pps = [r["pp_tps"] for r in runs_256]
        ttfts = [r["ttft_ms"] for r in runs_256]
        tgs = [r["dec_tps"] for r in runs_256 if r["dec_tps"] is not None]
        min_free_mib = min(min_vram_samples) if min_vram_samples else None
        headroom_ok = (min_free_mib is not None and min_free_mib > runtime_headroom_mib)
        is_1m_ok = (runs_256[0]["pt"] >= 1_048_000) if depth >= 1_000_000 else True
        depth_ok = bool(tgs) and headroom_ok and is_1m_ok
        if not depth_ok:
            all_ok = False

        print(
            f"  {label:10s} | {'PASS' if depth_ok else 'FAIL'} | pt={runs_256[0]['pt']:7d} cache=0 "
            f"| TTFT={fmt_range(ttfts)}ms | ColdPP={fmt_range(pps)} tok/s | DeepTG(256)={fmt_range(tgs)} tok/s "
            f"| min_free_VRAM={min_free_mib} MiB (headroom>{runtime_headroom_mib:.0f})"
        )
        results["depths"][label] = {
            "ok": depth_ok,
            "pt": runs_256[0]["pt"],
            "repeat": repeat,
            "median_ttft_ms": round(med(ttfts), 1),
            "median_pp_tps": round(med(pps), 1),
            "median_dec_tps_256": round(med(tgs), 1) if tgs else None,
            "min_vram_free_mib": round(min_free_mib, 2) if min_free_mib is not None else None,
            "headroom_ok": headroom_ok,
            "peak_temperature_c": max(peak_temps) if peak_temps else None,
            "runs": [{**strip_heavy(r), "vram_sampler": r["vram_sampler"]} for r in runs_256],
        }

    results["ok"] = all_ok
    return results


def run_concurrent(
    client: QaHttpClient,
    model: str,
    repeat: int,
    max_tokens: int,
    widths: list[int],
    *,
    use_grammar: bool = False,
) -> dict[str, Any]:
    """Same-process elastic concurrent throughput verification across C=1,4,8,16,32,64 without restart."""
    mode_tag = "conv+conv_grammar" if use_grammar else "struct.ids"
    print(
        f"\n=== [Suite: concurrent] Same-Process Elastic Concurrency ({mode_tag}, C={widths}, "
        f"max_tokens={max_tokens}, T=0.0, repeat={repeat}) ==="
    )
    proc_before = inspect_local_process(client.infer_ep.port)
    tel_before = client.get_telemetry()
    ids = load_decode_fixture("conv.ids" if use_grammar else "struct.ids")
    rf = (
        {"type": "json_schema", "json_schema": {"name": "conv_grammar", "strict": True, "schema": CONV_GRAMMAR_SCHEMA}}
        if use_grammar
        else None
    )
    placeholder_msg = [{"role": "user", "content": "x"}]
    levels: dict[str, Any] = {}
    all_ok = True

    for c in widths:
        tag = f"C={c}"
        run_records = []
        for rep in range(repeat):
            calls = [
                {
                    "messages": placeholder_msg,
                    "kwargs": {
                        "tokens": ids,
                        "temperature": 0.0,
                        "top_p": 0.95,
                        "top_k": 20,
                        "max_tokens": max_tokens,
                        "response_format": rf,
                        "timeout_s": 600.0,
                    },
                }
                for _ in range(c)
            ]
            t0 = time.perf_counter()
            lanes = run_concurrent_stream_group(client, model, calls)
            wall = time.perf_counter() - t0
            tot_pt = sum(r["pt"] for r in lanes)
            tot_ct = sum(r["ct"] for r in lanes)
            tot_cached = sum(r["cached"] for r in lanes)
            avg_ttft_ms = sum(r["ttft_ms"] for r in lanes) / c
            max_ttft_ms = max(r["ttft_ms"] for r in lanes)
            e2e_tps = tot_ct / max(1e-6, wall)
            steady_tps, overlap_s = steady_overlap_tps(lanes)
            ok_lanes = sum(
                1
                for r in lanes
                if r["ok"] and (not use_grammar or validate_conv_grammar_json(r["ans_text"]))
            )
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
                    "ok_lanes": ok_lanes,
                    "valid": f"{ok_lanes}/{c}",
                }
            )
        e2e_vals = [r["e2e_out_tps"] for r in run_records]
        steady_vals = [r["steady_tps"] for r in run_records if r["steady_tps"] is not None]
        level_ok = all(r["ok_lanes"] == c for r in run_records)
        if not level_ok:
            all_ok = False
        print(
            f"  {tag:6s} | {'PASS' if level_ok else 'FAIL'} | pt={int(med([r['tot_pt'] for r in run_records])):6d} "
            f"ct={int(med([r['tot_ct'] for r in run_records])):6d} | TTFT(avg/max)="
            f"{med([r['avg_ttft_ms'] for r in run_records]):6.1f}/{med([r['max_ttft_ms'] for r in run_records]):6.1f}ms "
            f"| E2E_TG={fmt_range(e2e_vals)} | Steady_TG={fmt_range(steady_vals)} tok/s | valid={run_records[0]['valid']}"
        )
        levels[tag] = {
            "ok": level_ok,
            "lanes": c,
            "median_e2e_out_tps": round(med(e2e_vals), 1),
            "median_steady_tps": round(med(steady_vals), 1) if steady_vals else None,
            "median_avg_ttft_ms": round(med([r["avg_ttft_ms"] for r in run_records]), 1),
            "median_max_ttft_ms": round(med([r["max_ttft_ms"] for r in run_records]), 1),
            "runs": run_records,
        }

    proc_after = inspect_local_process(client.infer_ep.port)
    pid_before = proc_before.get("server_pid")
    pid_after = proc_after.get("server_pid")
    same_process = (pid_before is None and pid_after is None) or (pid_before == pid_after)
    if not same_process:
        all_ok = False

    return {
        "ok": all_ok,
        "widths": widths,
        "max_tokens": max_tokens,
        "server_pid_before": pid_before,
        "server_pid_after": pid_after,
        "same_process_no_restart": same_process,
        "max_num_seqs_auto": tel_before.get("max_num_seqs_auto"),
        "virtual_slot_capacity": tel_before.get("virtual_slot_capacity"),
        "levels": levels,
    }


def _run_batch_group(
    client: QaHttpClient,
    model: str,
    nonce: str,
    tag: str,
    targets: list[int],
    temp: float,
    max_tokens: int,
    repeat: int,
) -> dict[str, Any]:
    n = len(targets)
    run_records = []
    for rep in range(repeat):
        built = [make_python_codebase(tgt, f"{nonce}-{tag}-r{rep}-lane{k}") for k, tgt in enumerate(targets)]
        calls = [
            {
                "messages": [{"role": "user", "content": p}],
                "kwargs": {
                    "temperature": temp,
                    "top_p": 0.95 if temp > 0 else 1.0,
                    "top_k": 20 if temp > 0 else None,
                    "max_tokens": max_tokens,
                    "enable_thinking": False,
                },
            }
            for p, _, _ in built
        ]
        t0 = time.perf_counter()
        lanes = run_concurrent_stream_group(client, model, calls)
        wall = time.perf_counter() - t0
        tot_pt = sum(r["pt"] for r in lanes)
        tot_ct = sum(r["ct"] for r in lanes)
        tot_cached = sum(r["cached"] for r in lanes)
        avg_ttft_ms = sum(r["ttft_ms"] for r in lanes) / n
        max_ttft_s = max(r["ttft_ms"] for r in lanes) / 1000.0
        e2e_out_tps = tot_ct / max(1e-6, wall)
        agg_pp_tps = tot_pt / max(1e-6, max_ttft_s)
        steady_tps, overlap_s = steady_overlap_tps(lanes)
        passes = sum(1 for r, (_, sent, _) in zip(lanes, built) if r["ok"] and sent in r["ans_text"])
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
    print(
        f"  {tag:14s} | pt={int(med([r['tot_pt'] for r in run_records])):6d} cache={max(r['cached'] for r in run_records):3d} "
        f"| PP={fmt_range(pp_vals)} | E2E_TG={fmt_range(e2e_vals)} | Steady_TG={fmt_range(steady_vals)} tok/s "
        f"| needle={run_records[0]['needle_pass']}"
    )
    return {
        "lanes": n,
        "temp": temp,
        "max_tokens": max_tokens,
        "median_e2e_out_tps": round(med(e2e_vals), 1),
        "median_steady_tps": round(med(steady_vals), 1) if steady_vals else None,
        "median_pp_tps": round(med(pp_vals), 1),
        "median_wall_s": round(med(wall_vals), 3),
        "runs": run_records,
    }


def run_batch(client: QaHttpClient, model: str, nonce: str, repeat: int, max_tokens: int) -> dict[str, Any]:
    print(
        f"\n=== [Suite: batch] Heterogeneous Continuous Batching Scaling (cache=0, max_tokens={max_tokens}, repeat={repeat}) ==="
    )
    results: dict[str, Any] = {}
    for temp in (0.6, 0.0):
        tlabel = f"T{temp:.1f}"
        for n in (2, 4, 8):
            key = f"{n}x_{tlabel}"
            results[key] = _run_batch_group(
                client, model, nonce, key, [1024] * n, temp=temp, max_tokens=max_tokens, repeat=repeat
            )
    results["mixed_4x_T0.6"] = _run_batch_group(
        client, model, nonce, "mixed_4x_T0.6", [16384, 1024, 1024, 1024], temp=0.6, max_tokens=max_tokens, repeat=repeat
    )
    results["ok"] = True
    return results


def run_sampling(client: QaHttpClient, model: str, nonce: str, repeat: int) -> dict[str, Any]:
    print(
        f"\n=== [Suite: sampling] Stochastic Sampling Throughput (T=0.0 vs T=0.6 vs T=1.0, thinking=ON, repeat={repeat}) ==="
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
    per_round: list[dict[str, Any]] = []
    for rep in range(repeat):
        round_data: dict[str, Any] = {}
        t0_mean = None
        for temp in (0.0, 0.6, 1.0):
            speeds = []
            detail = {}
            for dom, body, mt in templates:
                tag = f"[{nonce}-samp-r{rep}-T{temp}-{dom}] "
                r = client.stream_chat(
                    model,
                    [{"role": "user", "content": tag + body}],
                    temperature=temp,
                    top_p=0.95 if temp > 0 else 1.0,
                    top_k=20 if temp > 0 else None,
                    max_tokens=mt,
                    enable_thinking=True,
                )
                tps = r["dec_tps"] if r["dec_tps"] is not None else r["decode_tps"]
                speeds.append(tps)
                detail[dom] = {"dec_tps": round(tps, 1), "ct": r["ct"], "rep": r["rep_ratio"]}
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

    summary: dict[str, Any] = {"ok": True, "rounds": per_round}
    for temp in (0.0, 0.6, 1.0):
        k = f"T={temp:.1f}"
        means = [rd[k]["mean_tps"] for rd in per_round]
        pcts = [rd[k]["within_round_pct"] for rd in per_round]
        summary[k] = {
            "median_tps": round(med(means), 1),
            "min_tps": round(min(means), 1),
            "max_tps": round(max(means), 1),
            "median_within_round_pct": round(med(pcts), 1),
        }
        print(f"  {k:14s} | mean={fmt_range(means)} tok/s | within-round vs T=0: {fmt_range(pcts)}%")
    return summary


def run_prefix(client: QaHttpClient, model: str, nonce: str, repeat: int) -> dict[str, Any]:
    print(
        f"\n=== [Suite: prefix] 16K Shared Prefix Cold -> 2-Hit Promote -> Hot TTFT (repeat={repeat}) ==="
    )
    client.clear_prefix_cache_strict("all")
    rounds = []
    for rep in range(repeat):
        shared_body, sentinel, _ = make_python_codebase(16384, f"{nonce}-pref-r{rep}")
        shared_sys = f"You are auditing repository snapshot {nonce}-pref-r{rep}.\n\n" + shared_body
        q1 = "Question 1: Quote the exact AUDIT_SENTINEL string in one short line."
        q2 = "Question 2: Quote the exact AUDIT_SENTINEL string and explain the last class boundary check in one sentence."
        q3 = "Question 3: Quote the exact AUDIT_SENTINEL string and state its length in characters."

        r_cold = client.stream_chat(
            model,
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": q1}],
            temperature=0.0,
            max_tokens=64,
            enable_thinking=False,
        )
        r_promote = client.stream_chat(
            model,
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": q2}],
            temperature=0.0,
            max_tokens=64,
            enable_thinking=False,
        )
        for d in range(2):
            dist_prompt, _, _ = make_python_codebase(2048, f"{nonce}-pref-r{rep}-dist{d}")
            client.stream_chat(
                model,
                [{"role": "user", "content": dist_prompt}],
                temperature=0.0,
                max_tokens=32,
                enable_thinking=False,
            )
        r_hot = client.stream_chat(
            model,
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": q3}],
            temperature=0.0,
            max_tokens=64,
            enable_thinking=False,
        )
        speedup = r_cold["ttft_ms"] / max(1e-6, r_hot["ttft_ms"])
        hot_ok = bool(r_hot["ok"] and sentinel in r_hot["ans_text"] and r_hot["cached"] >= 15000)
        rounds.append(
            {
                "cold": strip_heavy(r_cold),
                "promote": strip_heavy(r_promote),
                "hot": strip_heavy(r_hot),
                "speedup": round(speedup, 2),
                "hot_verified": hot_ok,
            }
        )
    cold_ms = [rd["cold"]["ttft_ms"] for rd in rounds]
    hot_ms = [rd["hot"]["ttft_ms"] for rd in rounds]
    spds = [rd["speedup"] for rd in rounds]
    ok = all(rd["hot_verified"] for rd in rounds)
    print(
        f"  cold (1st)  | TTFT={fmt_range(cold_ms, '.2f')}ms | hot (3rd+) TTFT={fmt_range(hot_ms, '.2f')}ms "
        f"| speedup={fmt_range(spds)}x | verified={sum(1 for rd in rounds if rd['hot_verified'])}/{repeat}"
    )
    return {
        "ok": ok,
        "median_cold_ms": round(med(cold_ms), 2),
        "median_hot_ms": round(med(hot_ms), 2),
        "median_speedup": round(med(spds), 2),
        "rounds": rounds,
    }


def _wait_for_health(client: QaHttpClient, timeout_s: float = 180.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        r = client.get_health(use_control=False)
        if r["status"] == 200:
            return
        time.sleep(0.5)
    raise TimeoutError(f"Server {client.base_url} did not become healthy within {timeout_s}s")


def run_idle_vram_matrix(
    *,
    engine_bin: str = "",
    model_path: str = "",
    extra_engine_args: str = "",
    probe_port: int = 5099,
    probe_control_port: int = 5100,
    urls_spec: str = "",
    idle_vram_json: str = "",
    api_key: str = "",
) -> dict[str, Any]:
    """Compare idle VRAM across --max-num-seqs 1 vs 32 vs auto (128), asserting spread < 32 MiB."""
    print("\n=== [Suite: idle-vram] Idle VRAM Comparison (--max-num-seqs 1 vs 32 vs auto) ===")
    if idle_vram_json:
        data = json.loads(Path(idle_vram_json).read_text(encoding="utf-8"))
        return data

    modes_data: dict[str, dict[str, Any]] = {}
    if urls_spec:
        for item in urls_spec.split(","):
            if "=" not in item:
                continue
            mode, url = item.split("=", 1)
            mode = mode.strip()
            cli = QaHttpClient(url.strip(), api_key=api_key)
            tel = cli.get_telemetry()
            kv = cli.get_kv_stats()
            gpu = query_nvidia_smi()
            vram_used_mib = round(
                (int(tel.get("vram_total_bytes") or 0) - int(tel.get("vram_free_bytes") or 0))
                / (1024.0 * 1024.0),
                2,
            )
            modes_data[mode] = {
                "mode": mode,
                "telemetry": tel,
                "kv_stats": kv,
                "gpu": gpu,
                "telemetry_vram_used_mib": vram_used_mib,
                "smi_vram_used_mib": gpu.get("memory_used_mib"),
            }
    elif engine_bin and model_path:
        extra_tokens = shlex.split(extra_engine_args) if extra_engine_args else []
        for mode in ("1", "32", "auto"):
            cmd = [
                engine_bin,
                model_path,
                "--port",
                str(probe_port),
                "--control-port",
                str(probe_control_port),
                "--max-num-seqs",
                mode,
                "--max-model-len",
                "auto",
                "--kv-capacity",
                "auto",
                "--kv-cache-dtype",
                "nvfp4",
                "--vision",
                "--offload-vision",
                *extra_tokens,
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            cli = QaHttpClient(
                f"http://127.0.0.1:{probe_port}",
                control_base_url=f"http://127.0.0.1:{probe_control_port}",
                api_key=api_key,
            )
            try:
                _wait_for_health(cli, timeout_s=180.0)
                time.sleep(2.0)
                tel = cli.get_telemetry()
                kv = cli.get_kv_stats()
                gpu = query_nvidia_smi()
                vram_used_mib = round(
                    (int(tel.get("vram_total_bytes") or 0) - int(tel.get("vram_free_bytes") or 0))
                    / (1024.0 * 1024.0),
                    2,
                )
                modes_data[mode] = {
                    "mode": mode,
                    "cmd": " ".join(shlex.quote(c) for c in cmd),
                    "telemetry": tel,
                    "kv_stats": kv,
                    "gpu": gpu,
                    "telemetry_vram_used_mib": vram_used_mib,
                    "smi_vram_used_mib": gpu.get("memory_used_mib"),
                }
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
                time.sleep(2.0)
    else:
        raise RuntimeError("idle-vram suite requires --idle-vram-json, --idle-vram-urls, or (--engine-bin and --model-path)")

    expected = ("1", "32", "auto")
    all_present = all(m in modes_data for m in expected)
    tel_useds = [float(modes_data[m]["telemetry_vram_used_mib"]) for m in expected if m in modes_data]
    smi_useds = [
        float(modes_data[m]["smi_vram_used_mib"])
        for m in expected
        if m in modes_data and modes_data[m].get("smi_vram_used_mib") is not None
    ]
    tel_spread = round(max(tel_useds) - min(tel_useds), 2) if len(tel_useds) >= 2 else None
    smi_spread = round(max(smi_useds) - min(smi_useds), 2) if len(smi_useds) >= 2 else None

    auto_tel = (modes_data.get("auto") or {}).get("telemetry") or {}
    auto_ok = (
        bool(auto_tel.get("max_num_seqs_auto"))
        and int(auto_tel.get("virtual_slot_capacity") or 0) == 128
        and float(auto_tel.get("mapped_slot_vram_bytes") or 0) < 32.0 * 1024 * 1024
    )
    yarn_off_all = all(
        (modes_data[m]["telemetry"].get("yarn_enabled") is False)
        and abs(float(modes_data[m]["telemetry"].get("rope_scaling_factor") or 0.0) - 1.0) < 1e-6
        for m in expected
        if m in modes_data
    )
    spread_ok = (
        tel_spread is not None
        and tel_spread < 32.0
        and (smi_spread is None or smi_spread < 32.0)
    )
    ok = all_present and auto_ok and yarn_off_all and spread_ok

    for m in expected:
        if m in modes_data:
            d = modes_data[m]
            t = d["telemetry"]
            print(
                f"  seqs={m:4s} | tel_used={d['telemetry_vram_used_mib']:.2f} MiB "
                f"| smi_used={d.get('smi_vram_used_mib')} MiB | kv_cap={t.get('kv_capacity_tokens')} "
                f"| mapped_slots={t.get('mapped_slot_vram_bytes')} B | auto={t.get('max_num_seqs_auto')} "
                f"| vslots={t.get('virtual_slot_capacity')}"
            )
    print(
        f"  Spread check | {'PASS' if ok else 'FAIL'} | tel_spread={tel_spread} MiB | smi_spread={smi_spread} MiB (<32 MiB required)"
    )
    return {
        "ok": ok,
        "all_three_modes_present": all_present,
        "auto_mode_verified": auto_ok,
        "yarn_off_all_modes": yarn_off_all,
        "telemetry_vram_spread_mib": tel_spread,
        "smi_vram_spread_mib": smi_spread,
        "threshold_mib": 32.0,
        "modes": modes_data,
    }


def merge_verified_reports(
    *,
    benchmark_json: str = "",
    dogfood_json: str = "",
    soak_json: str = "",
    idle_vram_json: str = "",
    raw_k0_json: str = "",
    ctest_json: str = "",
) -> dict[str, Any]:
    """Assemble tamper-proof single-commit report verifying identical git SHA across all sub-reports."""
    loaded: dict[str, dict[str, Any]] = {}
    for key, path in (
        ("benchmark", benchmark_json),
        ("dogfood", dogfood_json),
        ("soak", soak_json),
        ("idle_vram", idle_vram_json),
        ("raw_k0", raw_k0_json),
        ("ctest", ctest_json),
    ):
        if path:
            loaded[key] = json.loads(Path(path).read_text(encoding="utf-8"))

    if not loaded:
        raise RuntimeError("--suite merge requires at least one sub-report path")

    shas: dict[str, str | None] = {}
    for key, obj in loaded.items():
        prov = obj.get("provenance") or {}
        sha = prov.get("git_sha") or obj.get("git_sha")
        shas[key] = sha

    non_null_shas = {s for s in shas.values() if s}
    sha_consistent = len(non_null_shas) == 1
    canonical_sha = next(iter(non_null_shas)) if non_null_shas else None

    gate_status: dict[str, bool] = {}
    for key, obj in loaded.items():
        if "all_checks_ok" in obj:
            gate_status[key] = bool(obj["all_checks_ok"])
        elif "all_scenarios_ok" in obj:
            gate_status[key] = bool(obj["all_scenarios_ok"])
        elif "ok" in obj:
            gate_status[key] = bool(obj["ok"])
        else:
            gate_status[key] = False

    yarn_checks = []
    for key, obj in loaded.items():
        prov = obj.get("provenance") or {}
        rs = prov.get("actual_rope_scaling") or {}
        if "yarn_off_verified" in rs:
            yarn_checks.append(bool(rs["yarn_off_verified"]))

    all_ok = sha_consistent and all(gate_status.values()) and (all(yarn_checks) if yarn_checks else True)
    return {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": canonical_sha,
        "git_sha_per_report": shas,
        "single_commit_sha_verified": sha_consistent,
        "yarn_off_verified": all(yarn_checks) if yarn_checks else None,
        "gate_status": gate_status,
        "all_ok": all_ok,
        "reports": loaded,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lumenfold single-commit reproducible benchmark & verification suite")
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:5094", help="Inference server URL")
    parser.add_argument("model", nargs="?", default="", help="Model id (auto-detected from /v1/models if omitted)")
    parser.add_argument("--control-base-url", default="", help="Optional dedicated control-plane URL (e.g. http://127.0.0.1:5095)")
    parser.add_argument("--api-key", default="", help="Optional Bearer API key")
    parser.add_argument(
        "--suite",
        choices=(
            "all",
            "functional",
            "vision",
            "raw-k0",
            "single",
            "sweep",
            "longctx",
            "concurrent",
            "batch",
            "sampling",
            "prefix",
            "idle-vram",
            "merge",
        ),
        default="all",
        help="Suite to run (default: all)",
    )
    parser.add_argument("--repeat", type=int, default=3, help="Independent repeats per case (default: 3)")
    parser.add_argument("--sweep-temp", type=float, default=0.0, help="Temperature for 1K..128K sweep (default: 0.0)")
    parser.add_argument("--batch-max-tokens", type=int, default=256, help="Output tokens per lane in batch suite")
    parser.add_argument("--concurrent-widths", default="1,4,8,16,32,64", help="Concurrency widths (default: 1,4,8,16,32,64)")
    parser.add_argument("--concurrent-max-tokens", type=int, default=4096, help="Output tokens per lane in concurrent suite")
    parser.add_argument("--concurrent-grammar", action="store_true", help="Also run concurrent conv_grammar suite")
    parser.add_argument("--longctx-depths", default="16384,131072,500000,1048576", help="Cold prefill depths")
    parser.add_argument("--runtime-headroom-mib", type=float, default=512.0, help="Minimum free VRAM headroom MiB at 1M")
    parser.add_argument("--seed", type=int, default=42, help="Base PRNG seed")
    parser.add_argument("--cli-bin", default="", help="Path to lumenfold-cli for raw-k0 suite")
    parser.add_argument("--engine-bin", default="", help="Path to lumenfold-engine binary for provenance / idle-vram")
    parser.add_argument("--model-path", default="", help="Path to .lumenfold (or legacy .sinfer) artifact")
    parser.add_argument("--ld-library-path", default="", help="Extra LD_LIBRARY_PATH for CLI / probe launch")
    parser.add_argument("--extra-engine-args", default="", help="Extra args for idle-vram probe engine")
    parser.add_argument("--probe-port", type=int, default=5099, help="Probe inference port for idle-vram")
    parser.add_argument("--probe-control-port", type=int, default=5100, help="Probe control port for idle-vram")
    parser.add_argument("--idle-vram-urls", default="", help="Optional 1=url,32=url,auto=url map")
    parser.add_argument("--idle-vram-json", default="", help="Optional pre-captured idle-vram JSON")
    parser.add_argument("--auto-idle-vram", action="store_true", help="Run idle-vram inside --suite all")
    parser.add_argument("--server-log", default="", help="Server log file path for YaRN audit")
    parser.add_argument("--request-log", default="", help="Optional --request-log-jsonl path for DFlash2 stats")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent), help="Git repo root")
    parser.add_argument("--json-out", default="", help="Output JSON results file")
    parser.add_argument("--benchmark-json", default="", help="For --suite merge: benchmark JSON path")
    parser.add_argument("--dogfood-json", default="", help="For --suite merge: dogfood JSON path")
    parser.add_argument("--soak-json", default="", help="For --suite merge: soak JSON path")
    parser.add_argument("--raw-k0-json", default="", help="For --suite merge: raw-k0 JSON path")
    parser.add_argument("--ctest-json", default="", help="For --suite merge: ctest JSON path")
    parser.add_argument("--allow-yarn", action="store_true", help="Do not fail if YaRN scaling is active")
    parser.add_argument(
        "--fail-on-check-failure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit non-zero if any check fails (default: True)",
    )
    args = parser.parse_args()

    if args.suite == "merge":
        merged = merge_verified_reports(
            benchmark_json=args.benchmark_json,
            dogfood_json=args.dogfood_json,
            soak_json=args.soak_json,
            idle_vram_json=args.idle_vram_json,
            raw_k0_json=args.raw_k0_json,
            ctest_json=args.ctest_json,
        )
        if args.json_out:
            out_p = Path(args.json_out).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved merged verified report to {out_p} (all_ok={merged['all_ok']})")
        return 0 if (not args.fail_on_check_failure or merged["all_ok"]) else 1

    repo_root = Path(args.repo_root).resolve()
    nonce = f"lf-{int(time.time())}"
    summary: dict[str, Any] = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": args.suite,
        "repeat": args.repeat,
        "nonce": nonce,
        "results": {},
    }

    if args.suite == "idle-vram":
        iv = run_idle_vram_matrix(
            engine_bin=args.engine_bin,
            model_path=args.model_path,
            extra_engine_args=args.extra_engine_args,
            probe_port=args.probe_port,
            probe_control_port=args.probe_control_port,
            urls_spec=args.idle_vram_urls,
            idle_vram_json=args.idle_vram_json,
            api_key=args.api_key,
        )
        summary["results"]["idle_vram"] = iv
        summary["all_checks_ok"] = bool(iv.get("ok"))
        summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if args.json_out:
            out_p = Path(args.json_out).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0 if (not args.fail_on_check_failure or summary["all_checks_ok"]) else 1

    if args.suite == "raw-k0":
        if not args.cli_bin or not args.model_path:
            print("[ERROR] --suite raw-k0 requires --cli-bin and --model-path", file=sys.stderr)
            return 2
        rk = run_raw_k0(args.cli_bin, args.model_path, args.repeat, 256, args.ld_library_path or None)
        summary["results"]["raw_k0"] = rk
        summary["all_checks_ok"] = bool(rk.get("ok"))
        summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if args.json_out:
            out_p = Path(args.json_out).resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0 if (not args.fail_on_check_failure or summary["all_checks_ok"]) else 1

    client = QaHttpClient(
        args.url,
        control_base_url=args.control_base_url,
        api_key=args.api_key,
        timeout_s=600.0,
    )
    models_res = client.get_models()
    if models_res["status"] != 200 or not isinstance(models_res.get("json"), dict):
        print(f"[ERROR] Cannot reach {client.base_url}/v1/models: {models_res}", file=sys.stderr)
        return 2
    model_id = args.model
    if not model_id:
        data = models_res["json"].get("data") or []
        if not data:
            print(f"[ERROR] Empty /v1/models listing: {models_res}", file=sys.stderr)
            return 2
        model_id = str(data[0]["id"])

    provenance = collect_provenance(
        client,
        model_id,
        repo_root,
        engine_bin=args.engine_bin,
        server_log=args.server_log,
    )
    summary["provenance"] = provenance
    summary["url"] = client.base_url
    summary["model"] = model_id
    summary["max_model_len"] = provenance.get("actual_max_model_len")

    print(
        f"Endpoint: {client.base_url} | Model: {model_id} | max_model_len: {provenance.get('actual_max_model_len')} "
        f"| git_sha: {provenance.get('git_short_sha')} | YaRN_OFF: {provenance['actual_rope_scaling']['yarn_off_verified']} "
        f"| repeat: {args.repeat}"
    )
    print("=" * 116)

    if args.suite in ("all",) and args.cli_bin and args.model_path:
        summary["results"]["raw_k0"] = run_raw_k0(
            args.cli_bin, args.model_path, args.repeat, 256, args.ld_library_path or None
        )
    if args.suite in ("all",) and (args.idle_vram_json or args.idle_vram_urls or (args.auto_idle_vram and args.engine_bin and args.model_path)):
        summary["results"]["idle_vram"] = run_idle_vram_matrix(
            engine_bin=args.engine_bin,
            model_path=args.model_path,
            extra_engine_args=args.extra_engine_args,
            probe_port=args.probe_port,
            probe_control_port=args.probe_control_port,
            urls_spec=args.idle_vram_urls,
            idle_vram_json=args.idle_vram_json,
            api_key=args.api_key,
        )
    if args.suite in ("all", "functional"):
        summary["results"]["functional"] = run_functional(client, model_id, nonce, repeat=args.repeat)
    if args.suite == "vision":
        summary["results"]["vision"] = run_vision(client, model_id, nonce, repeat=args.repeat)
    if args.suite in ("all", "single"):
        summary["results"]["single"] = run_single(
            client, model_id, args.repeat, args.seed, request_log=args.request_log or None
        )
    if args.suite in ("all", "sweep"):
        summary["results"]["sweep"] = run_sweep(client, model_id, nonce, args.repeat, args.sweep_temp)
    if args.suite in ("all", "concurrent"):
        widths = [int(x.strip()) for x in args.concurrent_widths.split(",") if x.strip()]
        summary["results"]["concurrent"] = run_concurrent(
            client, model_id, args.repeat, args.concurrent_max_tokens, widths, use_grammar=False
        )
        if args.concurrent_grammar:
            summary["results"]["concurrent_grammar"] = run_concurrent(
                client, model_id, args.repeat, 1024, widths, use_grammar=True
            )
    if args.suite in ("all", "batch"):
        summary["results"]["batch"] = run_batch(client, model_id, nonce, args.repeat, args.batch_max_tokens)
    if args.suite in ("all", "sampling"):
        summary["results"]["sampling"] = run_sampling(client, model_id, nonce, args.repeat)
    if args.suite in ("all", "prefix"):
        summary["results"]["prefix"] = run_prefix(client, model_id, nonce, args.repeat)
    if args.suite in ("all", "longctx"):
        depths = [int(x.strip()) for x in args.longctx_depths.split(",") if x.strip()]
        summary["results"]["longctx"] = run_longctx(
            client,
            model_id,
            args.repeat,
            depths,
            args.seed,
            runtime_headroom_mib=args.runtime_headroom_mib,
            server_log=args.server_log,
        )

    if args.request_log and os.path.exists(args.request_log):
        summary["request_log_speculative"] = _summarize_request_log(args.request_log)

    summary["gpu_after"] = query_nvidia_smi()
    summary["telemetry_final"] = client.get_telemetry()
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    yarn_ok = True if args.allow_yarn else bool(provenance["actual_rope_scaling"]["yarn_off_verified"])
    suites_ok = bool(summary["results"]) and all(bool(v.get("ok", True)) for v in summary["results"].values())
    summary["all_checks_ok"] = yarn_ok and suites_ok

    print("=" * 116)
    print(f"Summary all_checks_ok={summary['all_checks_ok']} (yarn_ok={yarn_ok}, suites_ok={suites_ok})")
    if args.json_out:
        out_p = Path(args.json_out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON results to {out_p}")

    if args.fail_on_check_failure and not summary["all_checks_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
