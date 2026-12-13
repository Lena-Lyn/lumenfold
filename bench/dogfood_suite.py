#!/usr/bin/env python3
"""Live end-to-end dogfooding & park/thaw latency harness for Lumenfold + Control Plane.

Pure Python standard-library harness designed to measure real model quality,
long-context throughput, strict structured outputs, and Bitter-Lesson control-plane
mechanisms under live multi-tenant load on a running `lumenfold-engine` instance.

Recommended server launch flags (on 5090-WSL):
  lumenfold-engine <model_dir> --port 5094 --control-port 5095 \
    --max-num-seqs auto --max-model-len auto --kv-capacity auto \
    --vision --offload-vision \
    --max-pending-requests 128 --pending-timeout-ms 120000 \
    --prefix-cache-host-gb 4 --prefix-cache-disk-gb 16 \
    --prefix-cache-disk-dir /tmp/lumenfold_dogfood_disk \
    --kv-cache-dtype nvfp4
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

from _qa_common import (
    QaHttpClient,
    collect_provenance,
    med,
    percentile,
    query_nvidia_smi,
    validate_json_schema,
)


def summarize_timings(values: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"count": 0}
    return {
        "count": len(clean),
        "min": round(min(clean), 5),
        "median": round(statistics.median(clean), 5),
        "mean": round(statistics.fmean(clean), 5),
        "p95": round(percentile(clean, 95.0) or 0.0, 5),
        "max": round(max(clean), 5),
    }


LumenfoldClient = QaHttpClient


def extract_python_code(raw_text: str) -> str:
    """Extract the most likely runnable Python code from model output."""
    fenced_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    valid_blocks: list[str] = []
    for blk in fenced_blocks:
        stripped = blk.strip()
        try:
            ast.parse(stripped)
            valid_blocks.append(stripped)
        except SyntaxError:
            pass
    if valid_blocks:
        return max(valid_blocks, key=len)
    if fenced_blocks:
        return max((b.strip() for b in fenced_blocks), key=len)
    return raw_text.strip()


def run_scenario_1a(
    client: LumenfoldClient, model: str, artifact_dir: Path
) -> dict[str, Any]:
    """Scenario 1A: Single-user complete self-contained Python LSM-tree implementation."""
    sid = "dogfood-1a"
    client.evict_session(sid, force=True)

    prompt = (
        "Write ONE complete, self-contained, dependency-free Python 3 script (standard library only) "
        "implementing a disk-backed LSM-tree storage engine with ALL of the following components:\n"
        "1. Write-Ahead Log (`WAL`): length-prefixed + CRC32-checksummed append-only log with fsync on writes "
        "and crash-recovery replay on reopen.\n"
        "2. `MemTable`: in-memory sorted write buffer supporting `put(key, value)`, `delete(key)` with an "
        "explicit tombstone marker, byte-size tracking, and automatic flush threshold.\n"
        "3. `SSTable`: immutable sorted string table segment written to disk with a sparse key index, binary "
        "search lookup, tombstone preservation, and file cleanup/replacement on compaction.\n"
        "4. Multi-level `compaction()`: merges overlapping SSTables cleanly so newer writes win, overwritten "
        "values are dropped, and tombstones are purged ONLY when compacting to the bottommost level.\n"
        "5. `range_scan(start_key, end_key)` merging MemTable + all SSTables newest-first while excluding deleted keys.\n"
        "6. Comprehensive `run_self_tests()` called under `if __name__ == '__main__':` that verifies:\n"
        "   - basic put/get/overwrite across MemTable and flushed SSTables,\n"
        "   - delete tombstones shadowing older SSTable entries and disappearing after bottommost compaction,\n"
        "   - simulated crash (truncate/close without MemTable flush, reopen and verify WAL replay restores state),\n"
        "   - range_scan ordering and exclusion of deleted keys,\n"
        "   - deterministic randomized differential fuzz test (>= 500 put/delete/get/scan steps vs a Python dict).\n"
        "Keep docstrings and inline comments concise so the entire runnable script + self-tests fit comfortably.\n"
        "Output ONLY one valid ```python ... ``` code fence with no placeholders or TODOs."
    )

    resp = client.stream_chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        session_id=sid,
        max_tokens=8192,
        temperature=0.6,
        enable_thinking=False,
    )
    tel_during = client.get_telemetry()
    cleanup = client.evict_session(sid, force=True)

    code = extract_python_code(resp.get("content", ""))
    script_path = artifact_dir / "lsm_tree_generated.py"
    script_path.write_text(code + "\n", encoding="utf-8")

    syntax_ok = False
    syntax_err = None
    try:
        ast.parse(code)
        syntax_ok = True
    except SyntaxError as exc:
        syntax_err = f"{exc.msg} (line {exc.lineno})"

    exec_rc = None
    exec_elapsed_s = None
    stdout_text = ""
    stderr_text = ""
    if syntax_ok and code:
        with tempfile.TemporaryDirectory(prefix="dogfood_1a_") as tmpdir:
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                exec_rc = proc.returncode
                stdout_text = proc.stdout[-4000:]
                stderr_text = proc.stderr[-4000:]
            except subprocess.TimeoutExpired as exc:
                exec_rc = -1
                stderr_text = f"TimeoutExpired after {exc.timeout}s"
            exec_elapsed_s = round(time.perf_counter() - t0, 4)

    return {
        "name": "1A_lsm_tree_coding",
        "ok": bool(resp.get("ok") and syntax_ok and exec_rc == 0),
        "finish_reason": resp.get("finish_reason"),
        "prompt_tokens": resp.get("prompt_tokens"),
        "completion_tokens": resp.get("completion_tokens"),
        "ttft_s": resp.get("ttft_s"),
        "total_s": resp.get("total_s"),
        "decode_tps": resp.get("decode_tps"),
        "overall_tps": resp.get("overall_tps"),
        "script_path": str(script_path),
        "extracted_lines": len(code.splitlines()),
        "extracted_bytes": len(code.encode("utf-8")),
        "syntax_ok": syntax_ok,
        "syntax_error": syntax_err,
        "exec_exit_code": exec_rc,
        "exec_elapsed_s": exec_elapsed_s,
        "exec_passed": bool(syntax_ok and exec_rc == 0),
        "stdout_tail": stdout_text,
        "stderr_tail": stderr_text,
        "telemetry_while_resident": tel_during,
        "evict_status": cleanup.get("status"),
    }


def collect_serve_files(repo_root: Path) -> list[tuple[str, str]]:
    """Collect real C++/header source files under csrc/src/serve deterministically."""
    serve_dir = repo_root / "csrc" / "src" / "serve"
    if not serve_dir.is_dir():
        raise FileNotFoundError(f"Missing serve directory: {serve_dir}")

    priority_rel = [
        "family/impl/kv_tier/file_store.cpp",
        "family/impl/kv_tier/host_pool.h",
        "family/impl/kv_tier/host_pool.cpp",
        "serve/http_server.cpp",
        "family/impl/runtime/host_tier_impl.h",
        "family/impl/runtime/prefix_cache_impl.h",
        "runtime/engine/concurrent_executor.h",
        "family/impl/runtime/program_impl.h",
        "serve/generation_service.cpp",
        "serve/openai_schema.cpp",
    ]
    ordered_paths: list[Path] = []
    seen: set[Path] = set()
    for rel in priority_rel:
        p = (serve_dir / rel).resolve()
        if p.is_file():
            ordered_paths.append(p)
            seen.add(p)

    for ext in ("*.h", "*.hpp", "*.cpp", "*.cuh", "*.cu"):
        for p in sorted(serve_dir.rglob(ext)):
            rp = p.resolve()
            if rp not in seen:
                ordered_paths.append(rp)
                seen.add(rp)

    files: list[tuple[str, str]] = []
    for p in ordered_paths:
        rel = p.relative_to(repo_root).as_posix()
        txt = p.read_text(encoding="utf-8", errors="replace")
        files.append((rel, txt))
    return files


def build_tokenized_bundle(
    client: LumenfoldClient,
    model: str,
    files: list[tuple[str, str]],
    target_tokens: int,
    *,
    required_count: int = 6,
    header_tag: str = "",
    sample_question: str = "Summarize the key constants.",
    max_overshoot: int = 4000,
) -> dict[str, Any]:
    """Assemble real repo files and binary-search exact target token size via /tokenize."""
    parts: list[str] = []
    if header_tag:
        parts.append(header_tag.rstrip() + "\n\n")

    included_files: list[str] = []
    for rel, content in files[:required_count]:
        parts.append(f"=== FILE: {rel} ===\n{content}\n\n")
        included_files.append(rel)

    core_text = "".join(parts)

    def measure(ctx_text: str) -> int:
        tok = client.tokenize(
            model,
            messages=[{"role": "user", "content": f"{ctx_text}\n\n{sample_question}"}],
        )
        if tok["status"] != 200 or not isinstance(tok.get("json"), dict):
            raise RuntimeError(f"POST /tokenize failed: {tok}")
        return int(tok["json"]["count"])

    core_tokens = measure(core_text)
    if core_tokens >= target_tokens:
        if core_tokens <= target_tokens + max_overshoot:
            return {
                "text": core_text,
                "token_count": core_tokens,
                "files": included_files,
                "trimmed_extra_lines": 0,
            }
        core_lines = core_text.splitlines(keepends=True)
        lo_c, hi_c = 1, len(core_lines)
        best_c_idx, best_c_tok = hi_c, core_tokens
        while lo_c <= hi_c:
            mid_c = (lo_c + hi_c) // 2
            tok_c = measure("".join(core_lines[:mid_c]))
            if tok_c >= target_tokens:
                best_c_idx, best_c_tok = mid_c, tok_c
                hi_c = mid_c - 1
            else:
                lo_c = mid_c + 1
        return {
            "text": "".join(core_lines[:best_c_idx]),
            "token_count": best_c_tok,
            "files": included_files,
            "trimmed_core_lines": best_c_idx,
        }

    # Gather extra lines from remaining real files.
    extra_lines: list[str] = []
    extra_files_used: list[str] = []
    for rel, content in files[required_count:]:
        extra_files_used.append(rel)
        extra_lines.append(f"=== FILE: {rel} ===\n")
        for ln in content.splitlines(keepends=True):
            extra_lines.append(ln)
        extra_lines.append("\n")
        if len(extra_lines) > max(12000, int(target_tokens * 0.45)):
            # Verify whether already enough tokens; add more only if short.
            probe = core_text + "".join(extra_lines)
            if measure(probe) >= target_tokens + max_overshoot:
                break

    probe_all = core_text + "".join(extra_lines)
    all_tokens = measure(probe_all)
    if all_tokens < target_tokens:
        # Keep extending across remaining files if still short.
        used_count = required_count + len(extra_files_used)
        for rel, content in files[used_count:]:
            extra_files_used.append(rel)
            extra_lines.append(f"=== FILE: {rel} ===\n")
            for ln in content.splitlines(keepends=True):
                extra_lines.append(ln)
            extra_lines.append("\n")
            all_tokens = measure(core_text + "".join(extra_lines))
            if all_tokens >= target_tokens:
                break

    if all_tokens <= target_tokens + max_overshoot:
        return {
            "text": core_text + "".join(extra_lines),
            "token_count": all_tokens,
            "files": included_files + extra_files_used,
            "extra_lines": len(extra_lines),
        }

    lo = 0
    hi = len(extra_lines)
    best_idx = hi
    best_tokens = all_tokens
    while lo <= hi:
        mid = (lo + hi) // 2
        tok_n = measure(core_text + "".join(extra_lines[:mid]))
        if tok_n >= target_tokens:
            best_idx = mid
            best_tokens = tok_n
            hi = mid - 1
        else:
            lo = mid + 1

    final_text = core_text + "".join(extra_lines[:best_idx])
    return {
        "text": final_text,
        "token_count": best_tokens,
        "files": included_files + extra_files_used,
        "extra_lines": best_idx,
    }


def _check_facts(answer: str, rules: list[tuple[str, str]]) -> dict[str, Any]:
    details: dict[str, bool] = {}
    for label, pattern in rules:
        details[label] = re.search(pattern, answer, flags=re.IGNORECASE) is not None
    passed = all(details.values())
    return {"passed": passed, "checks": details}


def run_scenario_1b(
    client: LumenfoldClient, model: str, repo_root: Path
) -> dict[str, Any]:
    """Scenario 1B: 104K+ real repo comprehension + VRAM telemetry + multi-turn DeepTG."""
    sid = "dogfood-1b"
    client.evict_session(sid, force=True)

    tel_before = client.get_telemetry()
    kv_cap = int(tel_before.get("kv_capacity_tokens") or 0)
    target_tokens = 105_000
    feasible_104k = True
    if kv_cap > 0 and kv_cap < 110_000:
        feasible_104k = False
        target_tokens = max(16_000, int(kv_cap * 0.78))

    files = collect_serve_files(repo_root)
    q1 = (
        "Question 1 (check `file_store.cpp`, `host_pool.h`, `host_pool.cpp`, `host_tier_impl.h`):\n"
        "State the exact values/identifiers for:\n"
        "- v2 disk magic constant (`kMagicV2` 4-char string),\n"
        "- `kHeaderV2Bytes` and `kSectorBytes` integer values,\n"
        "- `kHeaderHashSeed` hex value,\n"
        "- host KV pool class name (`HostKvPool`) and disk-to-RAM snapshot loader method (`lease_host_snapshot`).\n"
        "Be concise and cite exact identifiers and numbers."
    )
    bundle = build_tokenized_bundle(
        client,
        model,
        files,
        target_tokens=target_tokens,
        required_count=5,
        sample_question=q1,
        max_overshoot=12000,
    )

    msg_1 = f"{bundle['text']}\n\n{q1}"
    messages: list[dict[str, str]] = [{"role": "user", "content": msg_1}]
    turn1 = client.stream_chat(
        model=model,
        messages=messages,
        session_id=sid,
        max_tokens=1024,
        temperature=0.0,
        enable_thinking=False,
    )
    tel_resident = client.get_telemetry()
    sessions_resident = [s for s in client.get_sessions() if s.get("session_id") == sid]

    messages.append({"role": "assistant", "content": turn1.get("content", "")})
    q2 = (
        "Question 2 (check `http_server.cpp` Control Plane endpoints):\n"
        "1. What exact HTTP status code is returned by `POST /v1/control/sessions/{id}/park` when the session "
        "is actively `running` and `preempt` is `false`?\n"
        "2. What exact HTTP status code is returned by a non-streaming `POST /v1/chat/completions` request that "
        "was cancelled (`FinishReason::Cancelled`)?\n"
        "3. How are rows in `GET /v1/control/requests` sorted (fields and direction)?"
    )
    messages.append({"role": "user", "content": q2})
    turn2 = client.stream_chat(
        model=model,
        messages=messages,
        session_id=sid,
        max_tokens=1024,
        temperature=0.0,
        enable_thinking=False,
    )

    messages.append({"role": "assistant", "content": turn2.get("content", "")})
    q3 = (
        "Question 3 (check `host_pool.cpp`, `host_tier_impl.h`, `program_impl.h`):\n"
        "1. In `HostKvPool`, does `ObjectId` start at 0 or 1, while `EntryId` starts at 0 or 1? Why does "
        "`stage_disk_put_for_snapshot` check structural bounds instead of `!= 0`?\n"
        "2. When a request carries a non-empty `session_id`, is its KV/state automatically stored into or shared "
        "via the implicit prefix cache offloads, or kept isolated to explicit control-plane management?"
    )
    messages.append({"role": "user", "content": q3})
    turn3 = client.stream_chat(
        model=model,
        messages=messages,
        session_id=sid,
        max_tokens=1024,
        temperature=0.0,
        enable_thinking=False,
    )

    evict_res = client.evict_session(sid, force=True)
    tel_after_evict = client.get_telemetry()

    # Programmatically assert ground-truth markers also exist in loaded corpus text.
    corpus_text = bundle["text"]
    corpus_has_refs = {
        "SGK2": "'S', 'G', 'K', '2'" in corpus_text or "SGK2" in corpus_text,
        "HostKvPool": "HostKvPool" in corpus_text,
        "499": "499" in corpus_text,
        "stage_disk_put_for_snapshot": "stage_disk_put_for_snapshot" in corpus_text,
    }

    q1_eval = _check_facts(
        turn1.get("content", ""),
        [
            ("magic_sgk2", r"(?:SGK2|['\"]S['\"]\s*,\s*['\"]G['\"]\s*,\s*['\"]K['\"]\s*,\s*['\"]2['\"])"),
            ("sector_or_header_4096", r"4096"),
            ("hash_seed_4c465f4b5632", r"4C465F4B5632"),
            ("class_host_kv_pool", r"HostKvPool"),
            ("method_lease_host_snapshot", r"lease_host_snapshot"),
        ],
    )
    q2_eval = _check_facts(
        turn2.get("content", ""),
        [
            ("park_conflict_409", r"\b409\b"),
            ("cancel_status_499", r"\b499\b"),
            ("sort_priority", r"priority"),
            ("sort_request_id", r"request_id"),
        ],
    )
    q3_eval = _check_facts(
        turn3.get("content", ""),
        [
            ("object_id_zero", r"(ObjectId[^.\n]*0|0-based)"),
            ("entry_id_one", r"(EntryId[^.\n]*1|1-based)"),
            ("stage_or_bounds", r"(stage_disk_put_for_snapshot|chunk_objects|has_checkpoint)"),
            ("session_isolation", r"(session_id|isolat|explicit|control)"),
        ],
    )

    all_turns_ok = all(t.get("ok") for t in (turn1, turn2, turn3))
    qa_score = sum(1 for ev in (q1_eval, q2_eval, q3_eval) if ev["passed"])

    return {
        "name": "1B_104k_repo_comprehension",
        "ok": bool(all_turns_ok and qa_score == 3 and bundle["token_count"] >= 104_000),
        "meets_104k_tokens": bundle["token_count"] >= 104_000,
        "target_104k_feasible_in_vram": feasible_104k,
        "tokenized_prompt_tokens": bundle["token_count"],
        "files_included_count": len(bundle["files"]),
        "files_included_head": bundle["files"][:10],
        "corpus_reference_sanity": corpus_has_refs,
        "qa_passed_count": qa_score,
        "qa_total_count": 3,
        "turn1_cold_105k": {
            "prompt_tokens": turn1.get("prompt_tokens"),
            "completion_tokens": turn1.get("completion_tokens"),
            "ttft_s": turn1.get("ttft_s"),
            "total_s": turn1.get("total_s"),
            "prefill_tps": turn1.get("prefill_tps"),
            "decode_tps": turn1.get("decode_tps"),
            "eval": q1_eval,
            "answer_preview": turn1.get("content", "")[:600],
        },
        "turn2_deep_ctx": {
            "prompt_tokens": turn2.get("prompt_tokens"),
            "completion_tokens": turn2.get("completion_tokens"),
            "cached_tokens": turn2.get("cached_tokens"),
            "ttft_s": turn2.get("ttft_s"),
            "total_s": turn2.get("total_s"),
            "decode_tps": turn2.get("decode_tps"),
            "eval": q2_eval,
            "answer_preview": turn2.get("content", "")[:600],
        },
        "turn3_deep_ctx": {
            "prompt_tokens": turn3.get("prompt_tokens"),
            "completion_tokens": turn3.get("completion_tokens"),
            "cached_tokens": turn3.get("cached_tokens"),
            "ttft_s": turn3.get("ttft_s"),
            "total_s": turn3.get("total_s"),
            "decode_tps": turn3.get("decode_tps"),
            "eval": q3_eval,
            "answer_preview": turn3.get("content", "")[:600],
        },
        "telemetry_before": tel_before,
        "telemetry_at_105k": tel_resident,
        "session_at_105k": sessions_resident,
        "evict_status": evict_res.get("status"),
        "telemetry_after_evict": tel_after_evict,
    }


def _schema_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "incident_postmortem",
            "prompt": (
                "Extract a structured incident postmortem JSON from this report:\n"
                "Incident INC-2026-884 affected service `edge-auth-gateway` at severity `sev1`.\n"
                "Root cause: Expired intermediate TLS cert on us-west-2 ingress pool caused 502 spikes.\n"
                "Customer impact: 14.2% of login requests failed for 18 minutes (~42000 users).\n"
                "Timeline:\n"
                "- 09:12Z: Automated cert rotation failed silently due to IAM permission drift.\n"
                "- 09:30Z: Primary cert expired; 502 error rate jumped from 0.02% to 14.2%.\n"
                "- 09:41Z: On-call rotated intermediate bundle manually; recovery started.\n"
                "- 09:48Z: Error rate returned below 0.05%; incident mitigated.\n"
                "Action items:\n"
                "1) Add TLS expiry alert at 14 days (owner: sre-platform, priority: p0).\n"
                "2) Fix Terraform IAM role for ACME updater (owner: sec-infra, priority: p1)."
            ),
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["incident_id", "service", "severity", "duration_minutes", "impacted_users", "root_cause", "timeline", "action_items"],
                "properties": {
                    "incident_id": {"type": "string", "minLength": 1},
                    "service": {"type": "string", "minLength": 1},
                    "severity": {"type": "string", "enum": ["sev0", "sev1", "sev2", "sev3"]},
                    "duration_minutes": {"type": "integer", "minimum": 1},
                    "impacted_users": {"type": "integer", "minimum": 0},
                    "root_cause": {"type": "string", "minLength": 5},
                    "timeline": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["time_utc", "event"],
                            "properties": {
                                "time_utc": {"type": "string", "minLength": 3},
                                "event": {"type": "string", "minLength": 5},
                            },
                        },
                    },
                    "action_items": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["owner", "priority", "summary"],
                            "properties": {
                                "owner": {"type": "string", "minLength": 2},
                                "priority": {"type": "string", "enum": ["p0", "p1", "p2"]},
                                "summary": {"type": "string", "minLength": 5},
                            },
                        },
                    },
                },
            },
        },
        {
            "id": "sql_query_ast",
            "prompt": (
                "Convert this analytics request into a strict SQL AST JSON:\n"
                "Query table `inference_requests`. Select columns `tenant_id` and `model_name`, "
                "filter where `status_code == 200`, `prompt_tokens >= 4096`, and `region in [us-east, eu-west]`. "
                "Group by `tenant_id` and `model_name`, order by `tenant_id` `asc`, and limit to 50 rows."
            ),
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["operation", "table", "columns", "filters", "group_by", "order_by", "limit"],
                "properties": {
                    "operation": {"type": "string", "enum": ["select"]},
                    "table": {"type": "string", "minLength": 1},
                    "columns": {"type": "array", "minItems": 2, "maxItems": 4, "items": {"type": "string", "minLength": 1}},
                    "filters": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["field", "op", "value"],
                            "properties": {
                                "field": {"type": "string", "minLength": 1},
                                "op": {"type": "string", "enum": ["eq", "gte", "lte", "in"]},
                                "value": {
                                    "anyOf": [
                                        {"type": "string"},
                                        {"type": "integer"},
                                        {"type": "array", "items": {"type": "string"}},
                                    ]
                                },
                            },
                        },
                    },
                    "group_by": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "string", "minLength": 1}},
                    "order_by": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["field", "direction"],
                        "properties": {
                            "field": {"type": "string", "minLength": 1},
                            "direction": {"type": "string", "enum": ["asc", "desc"]},
                        },
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
                },
            },
        },
        {
            "id": "gpu_benchmark_matrix",
            "prompt": (
                "Parse these RTX 5090 benchmark results into JSON:\n"
                "GPU: RTX 5090, Runtime: Lumenfold-Engine.\n"
                "Runs:\n"
                "1. scenario=single_prose, concurrency=1, ttft_ms=18.5, decode_tps=412.7, passed=true\n"
                "2. scenario=batch_32_chat, concurrency=32, ttft_ms=64.2, decode_tps=1890.4, passed=true\n"
                "3. scenario=longctx_128k, concurrency=1, ttft_ms=4210.0, decode_tps=142.3, passed=true"
            ),
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["gpu", "runtime", "all_passed", "runs"],
                "properties": {
                    "gpu": {"type": "string", "minLength": 2},
                    "runtime": {"type": "string", "minLength": 2},
                    "all_passed": {"type": "boolean"},
                    "runs": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["scenario", "concurrency", "ttft_ms", "decode_tps", "passed"],
                            "properties": {
                                "scenario": {"type": "string", "minLength": 2},
                                "concurrency": {"type": "integer", "minimum": 1},
                                "ttft_ms": {"type": "number", "minimum": 0},
                                "decode_tps": {"type": "number", "minimum": 0},
                                "passed": {"type": "boolean"},
                            },
                        },
                    },
                },
            },
        },
        {
            "id": "invoice_ledger",
            "prompt": (
                "Extract this commercial invoice into strict JSON:\n"
                "Invoice INV-90412 from vendor `Silicon Forge Corp`, currency `USD`, paid=true.\n"
                "Items:\n"
                "- SKU `NVME-GEN5-4TB`: qty 4, unit_price 399.50\n"
                "- SKU `DDR5-ECC-64G`: qty 8, unit_price 210.00\n"
                "- SKU `OPTIC-QSFP-400G`: qty 2, unit_price 145.00\n"
                "Subtotal: 3568.00, Tax: 285.44, Shipping: 45.00, Total: 3898.44."
            ),
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["invoice_id", "vendor", "currency", "paid", "line_items", "subtotal", "tax", "shipping", "total"],
                "properties": {
                    "invoice_id": {"type": "string", "minLength": 3},
                    "vendor": {"type": "string", "minLength": 3},
                    "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
                    "paid": {"type": "boolean"},
                    "line_items": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["sku", "qty", "unit_price"],
                            "properties": {
                                "sku": {"type": "string", "minLength": 2},
                                "qty": {"type": "integer", "minimum": 1},
                                "unit_price": {"type": "number", "minimum": 0},
                            },
                        },
                    },
                    "subtotal": {"type": "number", "minimum": 0},
                    "tax": {"type": "number", "minimum": 0},
                    "shipping": {"type": "number", "minimum": 0},
                    "total": {"type": "number", "minimum": 0},
                },
            },
        },
        {
            "id": "k8s_rollout_plan",
            "prompt": (
                "Build a Kubernetes canary rollout spec JSON from this change request:\n"
                "Workload `token-router` in namespace `prod-infer`, strategy `canary`, max_surge 2.\n"
                "Stages: step 1 weight 10% pause 300s; step 2 weight 50% pause 600s; step 3 weight 100% pause 0s.\n"
                "Health probe path `/healthz`, timeout_seconds 5.\n"
                "Rollback rules: abort if p99_ttft_ms > 800 or error_rate_pct > 0.5."
            ),
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["workload", "namespace", "strategy", "max_surge", "stages", "health_probe", "rollback_triggers"],
                "properties": {
                    "workload": {"type": "string", "minLength": 2},
                    "namespace": {"type": "string", "minLength": 2},
                    "strategy": {"type": "string", "enum": ["canary", "blue_green", "rolling"]},
                    "max_surge": {"type": "integer", "minimum": 1},
                    "stages": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["weight_pct", "pause_seconds"],
                            "properties": {
                                "weight_pct": {"type": "integer", "minimum": 1, "maximum": 100},
                                "pause_seconds": {"type": "integer", "minimum": 0},
                            },
                        },
                    },
                    "health_probe": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["path", "timeout_seconds"],
                        "properties": {
                            "path": {"type": "string", "minLength": 1},
                            "timeout_seconds": {"type": "integer", "minimum": 1},
                        },
                    },
                    "rollback_triggers": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["metric", "threshold"],
                            "properties": {
                                "metric": {"type": "string", "minLength": 2},
                                "threshold": {"type": "number"},
                            },
                        },
                    },
                },
            },
        },
    ]


def run_scenario_1c(client: LumenfoldClient, model: str) -> dict[str, Any]:
    """Scenario 1C: 5 diverse structured JSON Schema extractions."""
    results: list[dict[str, Any]] = []
    passed = 0
    for task in _schema_tasks():
        resp_fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": task["id"],
                "strict": True,
                "schema": task["schema"],
            },
        }
        res = client.stream_chat(
            model=model,
            messages=[{"role": "user", "content": task["prompt"]}],
            max_tokens=1024,
            temperature=0.0,
            enable_thinking=False,
            response_format=resp_fmt,
        )
        raw_content = res.get("content", "")
        json_ok = False
        parsed_obj: Any = None
        schema_errors: list[str] = []
        parse_err: str | None = None
        try:
            parsed_obj = json.loads(raw_content)
            json_ok = True
            schema_errors = validate_json_schema(parsed_obj, task["schema"])
        except Exception as exc:
            parse_err = repr(exc)

        # Extra numerical consistency verification on invoice_ledger.
        extra_ok = True
        extra_note = None
        if task["id"] == "invoice_ledger" and json_ok and not schema_errors:
            calc_sub = sum(x["qty"] * x["unit_price"] for x in parsed_obj["line_items"])
            calc_tot = parsed_obj["subtotal"] + parsed_obj["tax"] + parsed_obj["shipping"]
            if abs(calc_sub - parsed_obj["subtotal"]) > 0.05 or abs(calc_tot - parsed_obj["total"]) > 0.05:
                extra_ok = False
                extra_note = f"arithmetic mismatch: calc_sub={calc_sub}, calc_tot={calc_tot}"

        task_ok = bool(res.get("ok") and json_ok and not schema_errors and extra_ok)
        if task_ok:
            passed += 1
        results.append(
            {
                "id": task["id"],
                "ok": task_ok,
                "finish_reason": res.get("finish_reason"),
                "json_parsed": json_ok,
                "parse_error": parse_err,
                "schema_errors": schema_errors,
                "extra_note": extra_note,
                "prompt_tokens": res.get("prompt_tokens"),
                "completion_tokens": res.get("completion_tokens"),
                "ttft_s": res.get("ttft_s"),
                "total_s": res.get("total_s"),
                "decode_tps": res.get("decode_tps"),
                "output_preview": raw_content[:400],
            }
        )

    return {
        "name": "1C_structured_json_schemas",
        "ok": passed == len(results),
        "passed_count": passed,
        "total_count": len(results),
        "tasks": results,
    }


def _extract_ttft_list(results: list[dict[str, Any]]) -> list[float]:
    return [float(r["ttft_s"]) for r in results if r.get("ok") and r.get("ttft_s") is not None]


def run_scenario_2(client: LumenfoldClient, model: str, repo_root: Path) -> dict[str, Any]:
    """Scenario 2: Multi-tenant heterogeneous pool + live Control Plane orchestration."""
    all_sids = (
        [f"vip-{i}" for i in range(4)]
        + [f"coder-{i}" for i in range(8)]
        + [f"batch-{i}" for i in range(10)]
        + ["analyst-0", "analyst-1", "cold-control", "coder0-cold-control"]
    )
    for sid in all_sids:
        client.evict_session(sid, force=True)
    client.clear_prefix_cache_strict("all")

    baseline_sessions_s2 = {s.get("session_id") for s in client.get_sessions()}
    tel_start = client.get_telemetry()
    max_num_seqs = max(int(tel_start.get("max_num_seqs") or 32), 1)
    kv_cap = int(tel_start.get("kv_capacity_tokens") or 0)

    files = collect_serve_files(repo_root)
    shared_4k = build_tokenized_bundle(
        client,
        model,
        files,
        target_tokens=4096,
        required_count=2,
        sample_question="Review the code change above.",
        max_overshoot=1200,
    )
    batch8_8k = build_tokenized_bundle(
        client,
        model,
        files,
        target_tokens=8192,
        required_count=3,
        header_tag="[EMPLOYEE: batch-8 AUDIT CONTEXT TURN-1]",
        sample_question="List 3 key invariants enforced across the code above in <= 80 words.",
        max_overshoot=1500,
    )

    analyst_target = 48_000
    analyst_scaled = False
    if kv_cap > 0 and kv_cap < 110_000:
        analyst_scaled = True
        analyst_target = max(12_000, int(kv_cap * 0.40))

    analyst0_ctx = build_tokenized_bundle(
        client,
        model,
        files,
        target_tokens=analyst_target,
        required_count=5,
        header_tag="[ANALYST-0 ISOLATED WORKSPACE 0xA001]",
        sample_question="Summarize the NVMe sector header validation logic concisely.",
        max_overshoot=3000,
    )
    analyst1_ctx = build_tokenized_bundle(
        client,
        model,
        files,
        target_tokens=analyst_target,
        required_count=5,
        header_tag="[ANALYST-1 ISOLATED WORKSPACE 0xB102]",
        sample_question="Summarize how control-plane park/thaw interacts with HostKvPool.",
        max_overshoot=3000,
    )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(320, max_num_seqs * 2 + 64))
    background_filler_futures: list[concurrent.futures.Future[dict[str, Any]]] = []
    bg_queued_futures: list[concurrent.futures.Future[dict[str, Any]]] = []
    topup_futures: list[concurrent.futures.Future[dict[str, Any]]] = []
    batch_futures: dict[str, concurrent.futures.Future[dict[str, Any]]] = {}
    batch9_active_future: concurrent.futures.Future[dict[str, Any]] | None = None

    try:
        # 2.1 Phase A: Fill active lanes (`batch-0..9` + `filler_count` anonymous lanes)
        for i in range(8):
            sid = f"batch-{i}"
            prompt = (
                f"Batch worker {sid}: concisely analyze shard #{i} consistency checkpoints and emit a "
                "numbered checklist of 6 failure modes."
            )
            batch_futures[sid] = pool.submit(
                client.stream_chat,
                model,
                [{"role": "user", "content": prompt}],
                priority=-10,
                session_id=sid,
                max_tokens=180,
                temperature=0.0,
                enable_thinking=False,
            )

        batch8_user_msg = (
            f"{batch8_8k['text']}\n\n"
            "List 3 concrete invariants enforced in the code above in concise bullet points."
        )
        batch_futures["batch-8"] = pool.submit(
            client.stream_chat,
            model,
            [{"role": "user", "content": batch8_user_msg}],
            priority=-10,
            session_id="batch-8",
            max_tokens=160,
            temperature=0.0,
            enable_thinking=False,
        )

        # batch-9 is long-running so it stays `running` for 409 conflict & preemptive park(disk).
        batch9_active_future = pool.submit(
            client.stream_chat,
            model,
            [
                {
                    "role": "user",
                    "content": (
                        "Write an exhaustive, extremely detailed step-by-step trace of every possible "
                        "state transition in a multi-tier distributed storage engine, repeating numbered "
                        "edge-case scenarios thoroughly without stopping early."
                    ),
                }
            ],
            priority=-10,
            session_id="batch-9",
            max_tokens=3072,
            temperature=0.2,
            enable_thinking=False,
            ignore_eos=True,
        )
        batch_futures["batch-9"] = batch9_active_future

        filler_count = max(8, max_num_seqs - 10)
        bg_filler = "Background batch ledger reconciliation item: " + ("check_kv_epoch_invariant " * 40)
        for idx in range(filler_count):
            fut = pool.submit(
                client.stream_chat,
                model,
                [{"role": "user", "content": f"Lane filler batch #{idx}: {bg_filler}"}],
                priority=-10,
                session_id=None,
                max_tokens=512,
                temperature=0.0,
                enable_thinking=False,
                ignore_eos=True,
            )
            background_filler_futures.append(fut)

        t_fill_start = time.perf_counter()
        while time.perf_counter() - t_fill_start < 10.0:
            tel_fill = client.get_telemetry()
            if int(tel_fill.get("active_lanes") or 0) >= max_num_seqs:
                break
            time.sleep(0.025)

        # Phase B: Submit background queued wave BEFORE VIP/Coders so FIFO would block VIPs.
        queued_wave_count = 12
        for idx in range(queued_wave_count):
            bg_queued_futures.append(
                pool.submit(
                    client.stream_chat,
                    model,
                    [{"role": "user", "content": f"Queued background worker #{idx}: {bg_filler}"}],
                    priority=-10,
                    session_id=None,
                    max_tokens=256,
                    temperature=0.0,
                    enable_thinking=False,
                    ignore_eos=True,
                )
            )

        tel_saturated = client.get_telemetry()
        t_poll_start = time.perf_counter()
        while time.perf_counter() - t_poll_start < 6.0:
            tel_saturated = client.get_telemetry()
            if (
                int(tel_saturated.get("active_lanes") or 0) >= max_num_seqs
                and int(tel_saturated.get("queued_requests") or 0) >= 6
            ):
                break
            time.sleep(0.025)
        reqs_saturated = client.get_requests()

        # Phase C: Submit 4 VIP interactive (priority=100) + 8 shared-4K coding agents (priority=10) AFTER bg-queued!
        vip_futures: dict[str, concurrent.futures.Future[dict[str, Any]]] = {}
        coder_futures: dict[str, concurrent.futures.Future[dict[str, Any]]] = {}
        for i in range(4):
            sid = f"vip-{i}"
            vip_futures[sid] = pool.submit(
                client.stream_chat,
                model,
                [{"role": "user", "content": f"VIP interactive query #{i}: Explain PagedKvCache in 4 crisp bullets."}],
                priority=100,
                session_id=sid,
                max_tokens=128,
                temperature=0.0,
                enable_thinking=False,
            )
        for i in range(8):
            sid = f"coder-{i}"
            prompt_c = (
                f"{shared_4k['text']}\n\n"
                f"Reviewer agent {sid}: inspect module slice #{i} above and write a 3-point concise review."
            )
            coder_futures[sid] = pool.submit(
                client.stream_chat,
                model,
                [{"role": "user", "content": prompt_c}],
                priority=10,
                session_id=sid,
                max_tokens=160,
                temperature=0.0,
                enable_thinking=False,
            )

        time.sleep(0.08)
        tel_during_vip = client.get_telemetry()
        reqs_during_vip = client.get_requests()

        vip_results = {sid: f.result(timeout=180) for sid, f in vip_futures.items()}
        coder_results = {sid: f.result(timeout=180) for sid, f in coder_futures.items()}
        batch_early_results = {
            f"batch-{i}": batch_futures[f"batch-{i}"].result(timeout=180) for i in range(9)
        }
        overflow_count = filler_count + queued_wave_count

        # Snapshot telemetry right after VIP/coder finish while background batch is still running/queued.
        tel_after_vip = client.get_telemetry()

        # 2.2 Live priority boost + request cancellation
        reqs_live = client.get_requests()
        queued_anon = [r for r in reqs_live if r.get("state") == "queued" and r.get("session_id") is None]
        running_anon = [r for r in reqs_live if r.get("state") == "running" and r.get("session_id") is None]

        used_queue_topup = False
        if len(queued_anon) < 2:
            used_queue_topup = True
            for k in range(max_num_seqs + 6):
                topup_futures.append(
                    pool.submit(
                        client.stream_chat,
                        model,
                        [{"role": "user", "content": f"Topup queue probe #{k}: repeat numbers 1 to 500."}],
                        priority=-20,
                        session_id=None,
                        max_tokens=1536,
                        temperature=0.0,
                        enable_thinking=False,
                        ignore_eos=True,
                    )
                )
            t_top = time.perf_counter()
            while time.perf_counter() - t_top < 5.0:
                reqs_live = client.get_requests()
                queued_anon = [r for r in reqs_live if r.get("state") == "queued" and r.get("session_id") is None]
                running_anon = [r for r in reqs_live if r.get("state") == "running" and r.get("session_id") is None]
                if len(queued_anon) >= 2 and len(running_anon) >= 1:
                    break
                time.sleep(0.03)

        priority_boost_res = None
        reqs_after_boost = None
        cancel_queued_res = None
        cancel_running_res = None

        if queued_anon:
            target_q_id = queued_anon[-1]["request_id"]
            priority_boost_res = client.set_request_priority(target_q_id, 250)
            reqs_after_boost = client.get_requests()
            # Re-fetch queued list after boost so we don't cancel target_q_id if still queued.
            remaining_q = [
                r for r in reqs_after_boost
                if r.get("state") == "queued" and r.get("session_id") is None and r.get("request_id") != target_q_id
            ]
            if remaining_q:
                cancel_queued_res = client.cancel_request(remaining_q[0]["request_id"], park="none")

        if running_anon:
            cancel_running_res = client.cancel_request(running_anon[0]["request_id"], park="none")

        # Explicit non-stream HTTP 499 cancel probe (unique priority=199 makes lookup unambiguous).
        nonstream_probe_fut = pool.submit(
            client.chat_nonstream,
            model,
            [{"role": "user", "content": "Count sequentially forever starting from 1 with detailed commentary."}],
            priority=199,
            session_id=None,
            max_tokens=2048,
            temperature=0.0,
            enable_thinking=False,
            ignore_eos=True,
        )
        nonstream_req_id = None
        t_ns = time.perf_counter()
        while time.perf_counter() - t_ns < 5.0:
            for r in client.get_requests():
                if int(r.get("priority") or 0) == 199:
                    nonstream_req_id = r["request_id"]
                    break
            if nonstream_req_id is not None:
                break
            time.sleep(0.02)
        nonstream_cancel_api = (
            client.cancel_request(nonstream_req_id, park="none") if nonstream_req_id is not None else None
        )
        nonstream_probe_result = nonstream_probe_fut.result(timeout=30)

        # 2.3 Tier migration: 409 Conflict -> cancel background noise -> park(host) -> park(disk) -> preempt park(disk)
        # Ensure batch-9 is actively running right now.
        need_batch9_turn2 = False
        b9_sessions = [s for s in client.get_sessions() if s.get("session_id") == "batch-9"]
        if not b9_sessions or b9_sessions[0].get("state") != "running":
            need_batch9_turn2 = True
            batch9_active_future = pool.submit(
                client.stream_chat,
                model,
                [{"role": "user", "content": "Continue enumerating storage recovery corner cases in extreme detail."}],
                priority=80,
                session_id="batch-9",
                max_tokens=3072,
                temperature=0.2,
                enable_thinking=False,
                ignore_eos=True,
            )
            t_b9 = time.perf_counter()
            while time.perf_counter() - t_b9 < 6.0:
                b9_sessions = [s for s in client.get_sessions() if s.get("session_id") == "batch-9"]
                if b9_sessions and b9_sessions[0].get("state") == "running":
                    break
                time.sleep(0.025)

        park_conflict_res = client.park_session("batch-9", target="disk", preempt=False)

        # Cancel remaining anonymous overflow/topup requests so lanes clear for accurate VRAM/tier measurements.
        for r in client.get_requests():
            if r.get("session_id") is None:
                client.cancel_request(r["request_id"], park="none")

        # Gather TTFTs for any queued/filler jobs that admitted and emitted tokens before cancellation.
        filler_results: list[dict[str, Any]] = []
        bg_queued_results: list[dict[str, Any]] = []
        for f in background_filler_futures:
            try:
                filler_results.append(f.result(timeout=20))
            except Exception as exc:
                filler_results.append({"ok": False, "error": repr(exc)})
        for f in bg_queued_futures:
            try:
                bg_queued_results.append(f.result(timeout=20))
            except Exception as exc:
                bg_queued_results.append({"ok": False, "error": repr(exc)})
        overflow_results = filler_results + bg_queued_results
        for f in topup_futures:
            try:
                f.result(timeout=20)
            except Exception:
                pass

        tel_before_park = client.get_telemetry()

        host_park_results: dict[str, Any] = {}
        for i in range(8):
            host_park_results[f"coder-{i}"] = client.park_session(f"coder-{i}", target="host", preempt=False)
            host_park_results[f"batch-{i}"] = client.park_session(f"batch-{i}", target="host", preempt=False)

        batch8_disk_park = client.park_session("batch-8", target="disk", preempt=False)
        batch9_preempt_park = client.park_session("batch-9", target="disk", preempt=True)
        batch9_client_outcome = batch9_active_future.result(timeout=30)

        tel_after_park = client.get_telemetry()
        sessions_after_park = client.get_sessions()

        # 2.4 Launch 2 Heavy ~48K Analysts (priority=50) -> resident -> DELETE reclaim
        f_a0 = pool.submit(
            client.stream_chat,
            model,
            [{"role": "user", "content": f"{analyst0_ctx['text']}\n\nSummarize sector header validation in 4 bullets."}],
            priority=50,
            session_id="analyst-0",
            max_tokens=128,
            temperature=0.0,
            enable_thinking=False,
        )
        f_a1 = pool.submit(
            client.stream_chat,
            model,
            [{"role": "user", "content": f"{analyst1_ctx['text']}\n\nSummarize HostKvPool park/thaw interaction in 4 bullets."}],
            priority=50,
            session_id="analyst-1",
            max_tokens=128,
            temperature=0.0,
            enable_thinking=False,
        )
        res_a0 = f_a0.result(timeout=240)
        res_a1 = f_a1.result(timeout=240)

        tel_analysts_resident = client.get_telemetry()
        sessions_analysts_resident = client.get_sessions()

        evict_a0 = client.evict_session("analyst-0")
        evict_a1 = client.evict_session("analyst-1")
        tel_after_analyst_evict = client.get_telemetry()
        sessions_after_analyst_evict = client.get_sessions()

        # 2.5 Explicit Thaw: batch-8 (parked_disk -> parked_host -> retained_vram) + Turn 2 reuse vs cold prefill
        thaw_host_res = client.thaw_session("batch-8", target="host")
        tel_after_thaw_host = client.get_telemetry()
        thaw_vram_res = client.thaw_session("batch-8", target="vram")
        tel_after_thaw_vram = client.get_telemetry()

        b8_turn1_text = batch_early_results["batch-8"].get("content", "")
        b8_turn2_msgs = [
            {"role": "user", "content": batch8_user_msg},
            {"role": "assistant", "content": b8_turn1_text},
            {"role": "user", "content": "Based ONLY on the 3 invariants you listed above, which single one guards crash safety most directly? Answer in 2 sentences."},
        ]
        warm_turn2_res = client.stream_chat(
            model=model,
            messages=b8_turn2_msgs,
            priority=50,
            session_id="batch-8",
            max_tokens=96,
            temperature=0.0,
            enable_thinking=False,
        )

        # Identical-size cold control (different prefix token-0 header -> zero session & radix overlap).
        cold_turn2_msgs = [
            {"role": "user", "content": "[COLD-CONTROL-0001]\n" + batch8_user_msg},
            {"role": "assistant", "content": b8_turn1_text},
            {"role": "user", "content": "Based ONLY on the 3 invariants you listed above, which single one guards crash safety most directly? Answer in 2 sentences."},
        ]
        cold_control_res = client.stream_chat(
            model=model,
            messages=cold_turn2_msgs,
            priority=50,
            session_id="cold-control",
            max_tokens=96,
            temperature=0.0,
            enable_thinking=False,
        )

        # Also test DDR5 -> VRAM thaw + Turn 2 on coder-0 vs identical-size cold control.
        coder0_thaw_res = client.thaw_session("coder-0", target="vram")
        coder0_turn1_prompt = (
            f"{shared_4k['text']}\n\n"
            "Reviewer agent coder-0: inspect module slice #0 above and write a 3-point concise review."
        )
        coder0_turn2_res = client.stream_chat(
            model=model,
            messages=[
                {"role": "user", "content": coder0_turn1_prompt},
                {"role": "assistant", "content": coder_results["coder-0"].get("content", "")},
                {"role": "user", "content": "Give the single top risk from your review in 1 sentence."},
            ],
            priority=50,
            session_id="coder-0",
            max_tokens=64,
            temperature=0.0,
            enable_thinking=False,
        )
        coder0_cold_res = client.stream_chat(
            model=model,
            messages=[
                {"role": "user", "content": "[CODER0-COLD-CONTROL]\n" + coder0_turn1_prompt},
                {"role": "assistant", "content": coder_results["coder-0"].get("content", "")},
                {"role": "user", "content": "Give the single top risk from your review in 1 sentence."},
            ],
            priority=50,
            session_id="coder0-cold-control",
            max_tokens=64,
            temperature=0.0,
            enable_thinking=False,
        )

        # 2.6 Clean up all remaining sessions, clear prefix cache & verify strict zero drift
        evict_cleanup = {sid: client.evict_session(sid, force=True).get("status") for sid in all_sids}
        time.sleep(0.15)
        clear_final_res = client.clear_prefix_cache_strict("all")
        tel_final = client.get_telemetry()
        sessions_final = client.get_sessions()

        # Summaries & assertions
        vip_ttfts = _extract_ttft_list(list(vip_results.values()))
        coder_ttfts = _extract_ttft_list(list(coder_results.values()))
        pre_vip_filler_ttfts = [float(r["ttft_s"]) for r in filler_results if r.get("ttft_s") is not None]
        bg_queued_ttfts = [float(r["ttft_s"]) for r in bg_queued_results if r.get("ttft_s") is not None]
        overflow_admitted_ttfts = [float(r["ttft_s"]) for r in overflow_results if r.get("ttft_s") is not None]

        host_park_ok = sum(
            1 for r in host_park_results.values()
            if r.get("status") == 200 and (r.get("json") or {}).get("state") == "parked_host"
        )
        warm_ttft = warm_turn2_res.get("ttft_s")
        cold_ttft = cold_control_res.get("ttft_s")
        thaw_d2h_ms = round(float(thaw_host_res.get("elapsed_s") or 0.0) * 1000.0, 2)
        thaw_h2v_ms = round(float(thaw_vram_res.get("elapsed_s") or 0.0) * 1000.0, 2)
        thaw_total_ms = round(thaw_d2h_ms + thaw_h2v_ms, 2)
        warm_ttft_ms = round(float(warm_ttft) * 1000.0, 2) if warm_ttft is not None else None
        cold_ttft_ms = round(float(cold_ttft) * 1000.0, 2) if cold_ttft is not None else None
        pure_ttft_speedup = (
            round(cold_ttft_ms / warm_ttft_ms, 2)
            if (warm_ttft_ms and cold_ttft_ms and warm_ttft_ms > 0)
            else None
        )
        e2e_from_host_ms = round(thaw_h2v_ms + warm_ttft_ms, 2) if warm_ttft_ms is not None else None
        e2e_from_disk_ms = round(thaw_total_ms + warm_ttft_ms, 2) if warm_ttft_ms is not None else None
        e2e_net_speedup_from_host = (
            round(cold_ttft_ms / e2e_from_host_ms, 2)
            if (e2e_from_host_ms and cold_ttft_ms and e2e_from_host_ms > 0)
            else None
        )
        e2e_net_speedup_from_disk = (
            round(cold_ttft_ms / e2e_from_disk_ms, 2)
            if (e2e_from_disk_ms and cold_ttft_ms and e2e_from_disk_ms > 0)
            else None
        )

        c0_thaw_ms = round(float(coder0_thaw_res.get("elapsed_s") or 0.0) * 1000.0, 2)
        c0_warm_ms = round(float(coder0_turn2_res["ttft_s"]) * 1000.0, 2) if coder0_turn2_res.get("ttft_s") is not None else None
        c0_cold_ms = round(float(coder0_cold_res["ttft_s"]) * 1000.0, 2) if coder0_cold_res.get("ttft_s") is not None else None
        c0_e2e_ms = round(c0_thaw_ms + c0_warm_ms, 2) if c0_warm_ms is not None else None
        c0_pure_speedup = round(c0_cold_ms / c0_warm_ms, 2) if (c0_cold_ms and c0_warm_ms and c0_warm_ms > 0) else None
        c0_net_speedup = round(c0_cold_ms / c0_e2e_ms, 2) if (c0_cold_ms and c0_e2e_ms and c0_e2e_ms > 0) else None

        kv_reclaimed_analysts = (
            int(tel_analysts_resident.get("kv_used_tokens") or 0)
            - int(tel_after_analyst_evict.get("kv_used_tokens") or 0)
        )
        kv_freed_host_disk_park = (
            int(tel_before_park.get("kv_used_tokens") or 0)
            - int(tel_after_park.get("kv_used_tokens") or 0)
        )
        kv_delta_final = int(tel_final.get("kv_used_tokens") or 0) - int(tel_start.get("kv_used_tokens") or 0)

        # Never fall back to pre-VIP background_filler_futures (admitted before VIP arrival).
        ref_batch_ttfts = bg_queued_ttfts or coder_ttfts
        ref_comparator_source = "bg_queued" if bg_queued_ttfts else ("coder_prio10" if coder_ttfts else "none")
        vip_med_ttft = round(statistics.median(vip_ttfts), 6) if vip_ttfts else None
        coder_med_ttft = round(statistics.median(coder_ttfts), 6) if coder_ttfts else None
        bg_queued_med_ttft = round(statistics.median(bg_queued_ttfts), 6) if bg_queued_ttfts else None
        pre_vip_filler_med_ttft = (
            round(statistics.median(pre_vip_filler_ttfts), 6) if pre_vip_filler_ttfts else None
        )
        checks = {
            "vip_all_ok": all(r.get("ok") for r in vip_results.values()),
            "coders_all_ok": all(r.get("ok") for r in coder_results.values()),
            "vip_faster_median_than_queued_batch": (
                statistics.median(vip_ttfts) < statistics.median(ref_batch_ttfts)
            ) if (vip_ttfts and ref_batch_ttfts) else False,
            "priority_boost_200": bool(priority_boost_res and priority_boost_res.get("status") == 200),
            "cancel_running_200": bool(cancel_running_res and cancel_running_res.get("status") == 200),
            "nonstream_cancel_499": bool(nonstream_probe_result.get("status") == 499 and nonstream_probe_result.get("cancelled")),
            "park_running_conflict_409": bool(
                park_conflict_res.get("status") == 409
                and (park_conflict_res.get("json") or {}).get("state") == "running"
            ),
            "host_parks_all_16_ok": host_park_ok == 16,
            "batch8_parked_disk_ok": (
                batch8_disk_park.get("status") == 200
                and (batch8_disk_park.get("json") or {}).get("state") == "parked_disk"
                and int((batch8_disk_park.get("json") or {}).get("disk_bytes") or 0) > 0
            ),
            "batch9_preempt_parked_disk_ok": (
                batch9_preempt_park.get("status") == 200
                and (batch9_preempt_park.get("json") or {}).get("state") == "parked_disk"
                and bool(batch9_client_outcome.get("cancelled"))
            ),
            "analysts_both_ok": bool(res_a0.get("ok") and res_a1.get("ok")),
            "analysts_delete_reclaimed_kv": kv_reclaimed_analysts > 0,
            "thaw_disk_to_host_ok": (
                thaw_host_res.get("status") == 200
                and (thaw_host_res.get("json") or {}).get("state") == "parked_host"
            ),
            "thaw_host_to_vram_ok": (
                thaw_vram_res.get("status") == 200
                and (thaw_vram_res.get("json") or {}).get("state") == "retained_vram"
            ),
            "warm_turn2_ok": bool(warm_turn2_res.get("ok")),
            "coder0_thaw_turn2_ok": bool(coder0_thaw_res.get("status") == 200 and coder0_turn2_res.get("ok") and coder0_cold_res.get("ok")),
            "final_clean_zero_sessions": (
                len([s for s in sessions_final if s.get("session_id") not in baseline_sessions_s2]) == 0
                and int(tel_final.get("active_lanes") or 0) == 0
                and kv_delta_final == 0
                and (int(tel_final.get("kv_used_tokens") or 0) == 0 if not baseline_sessions_s2 else True)
                and int(tel_final.get("host_used_bytes") or 0) == int(tel_start.get("host_used_bytes") or 0)
                and int(tel_final.get("disk_used_bytes") or 0) == int(tel_start.get("disk_used_bytes") or 0)
            ),
        }

        return {
            "name": "2_multi_tenant_24_employees",
            "ok": all(checks.values()),
            "checks": checks,
            "config": {
                "max_num_seqs": max_num_seqs,
                "kv_capacity_tokens": kv_cap,
                "shared_4k_tokens": shared_4k["token_count"],
                "batch8_8k_tokens": batch8_8k["token_count"],
                "analyst0_tokens": analyst0_ctx["token_count"],
                "analyst1_tokens": analyst1_ctx["token_count"],
                "analyst_scaled_for_vram": analyst_scaled,
                "overflow_count": overflow_count,
                "used_queue_topup_for_step_2_2": used_queue_topup,
                "needed_batch9_turn2_for_step_2_3": need_batch9_turn2,
            },
            "step_2_1_priority_saturation": {
                "telemetry_saturated": tel_saturated,
                "telemetry_during_vip": tel_during_vip,
                "requests_during_vip_head": reqs_during_vip[:16],
                "telemetry_after_vip": tel_after_vip,
                "vip_ttft_summary_s": summarize_timings(vip_ttfts),
                "coder_ttft_summary_s": summarize_timings(coder_ttfts),
                "bg_queued_ttft_summary_s": summarize_timings(bg_queued_ttfts),
                "pre_vip_filler_ttft_summary_s": summarize_timings(pre_vip_filler_ttfts),
                "overflow_admitted_ttft_summary_s": summarize_timings(overflow_admitted_ttfts),
                "vip_med_ttft": vip_med_ttft,
                "coder_med_ttft": coder_med_ttft,
                "bg_queued_med_ttft": bg_queued_med_ttft,
                "pre_vip_filler_med_ttft": pre_vip_filler_med_ttft,
                "comparator_source": ref_comparator_source,
                "vip_per_tenant": {
                    sid: {
                        "ttft_s": r.get("ttft_s"),
                        "total_s": r.get("total_s"),
                        "decode_tps": r.get("decode_tps"),
                        "completion_tokens": r.get("completion_tokens"),
                    }
                    for sid, r in vip_results.items()
                },
                "coder_per_tenant": {
                    sid: {
                        "ttft_s": r.get("ttft_s"),
                        "total_s": r.get("total_s"),
                        "decode_tps": r.get("decode_tps"),
                        "cached_tokens": r.get("cached_tokens"),
                        "prompt_tokens": r.get("prompt_tokens"),
                    }
                    for sid, r in coder_results.items()
                },
            },
            "step_2_2_live_request_control": {
                "priority_boost": priority_boost_res,
                "requests_after_boost_head": (reqs_after_boost or [])[:12],
                "cancel_queued": cancel_queued_res,
                "cancel_running": cancel_running_res,
                "nonstream_cancel_api": nonstream_cancel_api,
                "nonstream_probe_outcome": {
                    "status": nonstream_probe_result.get("status"),
                    "cancelled": nonstream_probe_result.get("cancelled"),
                    "finish_reason": nonstream_probe_result.get("finish_reason"),
                },
            },
            "step_2_3_park_and_preempt": {
                "park_running_conflict_409": park_conflict_res,
                "telemetry_before_park": tel_before_park,
                "host_park_ok_count": host_park_ok,
                "batch8_disk_park": batch8_disk_park,
                "batch9_preempt_disk_park": batch9_preempt_park,
                "batch9_client_outcome": {
                    "status": batch9_client_outcome.get("status"),
                    "cancelled": batch9_client_outcome.get("cancelled"),
                    "finish_reason": batch9_client_outcome.get("finish_reason"),
                    "partial_chars": len(batch9_client_outcome.get("content", "")),
                },
                "telemetry_after_park": tel_after_park,
                "kv_tokens_freed_by_park": kv_freed_host_disk_park,
                "sessions_after_park_count": len(sessions_after_park),
                "sessions_after_park_states": {
                    s.get("session_id"): {
                        "state": s.get("state"),
                        "vram_bytes": s.get("vram_bytes"),
                        "host_bytes": s.get("host_bytes"),
                        "disk_bytes": s.get("disk_bytes"),
                    }
                    for s in sessions_after_park
                },
            },
            "step_2_4_heavy_analysts_and_evict": {
                "analyst_0": {
                    "prompt_tokens": res_a0.get("prompt_tokens"),
                    "completion_tokens": res_a0.get("completion_tokens"),
                    "ttft_s": res_a0.get("ttft_s"),
                    "prefill_tps": res_a0.get("prefill_tps"),
                    "decode_tps": res_a0.get("decode_tps"),
                },
                "analyst_1": {
                    "prompt_tokens": res_a1.get("prompt_tokens"),
                    "completion_tokens": res_a1.get("completion_tokens"),
                    "ttft_s": res_a1.get("ttft_s"),
                    "prefill_tps": res_a1.get("prefill_tps"),
                    "decode_tps": res_a1.get("decode_tps"),
                },
                "telemetry_analysts_resident": tel_analysts_resident,
                "analyst_sessions_resident": [
                    s for s in sessions_analysts_resident if str(s.get("session_id", "")).startswith("analyst-")
                ],
                "evict_a0_status": evict_a0.get("status"),
                "evict_a1_status": evict_a1.get("status"),
                "telemetry_after_evict": tel_after_analyst_evict,
                "kv_tokens_reclaimed_immediately": kv_reclaimed_analysts,
                "remaining_sessions_count": len(sessions_after_analyst_evict),
            },
            "step_2_5_thaw_and_turn2_reuse": {
                "thaw_disk_to_host": thaw_host_res,
                "thaw_disk_to_host_ms": thaw_d2h_ms,
                "telemetry_after_thaw_host": tel_after_thaw_host,
                "thaw_host_to_vram": thaw_vram_res,
                "thaw_host_to_vram_ms": thaw_h2v_ms,
                "thaw_total_ms": thaw_total_ms,
                "telemetry_after_thaw_vram": tel_after_thaw_vram,
                "batch8_warm_turn2": {
                    "prompt_tokens": warm_turn2_res.get("prompt_tokens"),
                    "cached_tokens": warm_turn2_res.get("cached_tokens"),
                    "ttft_s": warm_ttft,
                    "ttft_ms": warm_ttft_ms,
                    "decode_tps": warm_turn2_res.get("decode_tps"),
                    "answer_preview": warm_turn2_res.get("content", "")[:300],
                },
                "cold_control": {
                    "prompt_tokens": cold_control_res.get("prompt_tokens"),
                    "cached_tokens": cold_control_res.get("cached_tokens"),
                    "ttft_s": cold_ttft,
                    "ttft_ms": cold_ttft_ms,
                    "decode_tps": cold_control_res.get("decode_tps"),
                    "answer_preview": cold_control_res.get("content", "")[:300],
                },
                "pure_ttft_speedup": pure_ttft_speedup,
                "ttft_speedup_cold_over_warm": pure_ttft_speedup,
                "e2e_from_host_ms": e2e_from_host_ms,
                "e2e_net_speedup_from_host": e2e_net_speedup_from_host,
                "e2e_from_disk_ms": e2e_from_disk_ms,
                "e2e_net_speedup_from_disk": e2e_net_speedup_from_disk,
                "coder0_thaw_status": coder0_thaw_res.get("status"),
                "coder0_thaw_host_to_vram_ms": c0_thaw_ms,
                "coder0_warm_ttft_ms": c0_warm_ms,
                "coder0_cold_ttft_ms": c0_cold_ms,
                "coder0_e2e_from_host_ms": c0_e2e_ms,
                "coder0_pure_ttft_speedup": c0_pure_speedup,
                "coder0_e2e_net_speedup_from_host": c0_net_speedup,
                "coder0_turn2": {
                    "prompt_tokens": coder0_turn2_res.get("prompt_tokens"),
                    "cached_tokens": coder0_turn2_res.get("cached_tokens"),
                    "ttft_s": coder0_turn2_res.get("ttft_s"),
                    "decode_tps": coder0_turn2_res.get("decode_tps"),
                },
            },
            "step_2_6_final_cleanup": {
                "evict_statuses": evict_cleanup,
                "clear_prefix_cache": clear_final_res,
                "kv_delta": kv_delta_final,
                "telemetry_final": tel_final,
                "sessions_final": sessions_final,
            },
        }
    finally:
        for f in background_filler_futures + bg_queued_futures + topup_futures:
            f.cancel()
        pool.shutdown(wait=True)
        for sid in all_sids:
            try:
                client.evict_session(sid, force=True)
            except Exception:
                pass


def run_scenario_park_thaw(
    client: LumenfoldClient,
    model: str,
    repo_root: Path,
    *,
    repeat: int = 3,
    target_tokens: int = 8400,
) -> dict[str, Any]:
    """3-round median measurement of park/thaw reporting pure TTFT speedup and E2E net speedup separately."""
    files = collect_serve_files(repo_root)
    rounds: list[dict[str, Any]] = []
    nonce = int(time.time())

    for rep in range(repeat):
        tag = f"ptbench-{nonce}-r{rep}"
        sids = [f"{tag}-cold", f"{tag}-host", f"{tag}-disk"]
        for sid in sids:
            client.evict_session(sid, force=True)
        client.clear_prefix_cache_strict("all")

        bundle = build_tokenized_bundle(
            client,
            model,
            files,
            target_tokens=target_tokens,
            required_count=3,
            header_tag=f"[PARK_THAW_BENCH_ROUND_{rep}_{nonce}]",
            sample_question="List 3 invariants in <= 60 words.",
            max_overshoot=1000,
        )
        turn1_msg = f"{bundle['text']}\n\nList 3 invariants in the code above concisely."
        follow_q = "Which single invariant most directly prevents memory corruption? Answer in 1 sentence."

        # 1) Cold control
        cold_t1 = client.stream_chat(
            model,
            [{"role": "user", "content": f"[COLD-{rep}-{nonce}]\n" + turn1_msg}],
            session_id=f"{tag}-cold",
            max_tokens=64,
            temperature=0.0,
            enable_thinking=False,
        )
        cold_ttft_ms = round(float(cold_t1["ttft_s"]) * 1000.0, 2) if cold_t1.get("ttft_s") is not None else 0.0
        client.evict_session(f"{tag}-cold", force=True)

        # 2) Host tier: Turn 1 -> park(host) -> thaw(vram) -> Turn 2
        h_t1 = client.stream_chat(
            model,
            [{"role": "user", "content": f"[HOST-{rep}-{nonce}]\n" + turn1_msg}],
            session_id=f"{tag}-host",
            max_tokens=64,
            temperature=0.0,
            enable_thinking=False,
        )
        h_park = client.park_session(f"{tag}-host", target="host", preempt=False)
        h_thaw = client.thaw_session(f"{tag}-host", target="vram")
        h_thaw_ms = round(float(h_thaw.get("elapsed_s") or 0.0) * 1000.0, 2)
        h_t2 = client.stream_chat(
            model,
            [
                {"role": "user", "content": f"[HOST-{rep}-{nonce}]\n" + turn1_msg},
                {"role": "assistant", "content": h_t1.get("content", "")},
                {"role": "user", "content": follow_q},
            ],
            session_id=f"{tag}-host",
            max_tokens=64,
            temperature=0.0,
            enable_thinking=False,
        )
        h_warm_ttft_ms = round(float(h_t2["ttft_s"]) * 1000.0, 2) if h_t2.get("ttft_s") is not None else 0.0
        h_e2e_ms = round(h_thaw_ms + h_warm_ttft_ms, 2)
        client.evict_session(f"{tag}-host", force=True)

        # 3) Disk tier: Turn 1 -> park(disk) -> thaw(host) -> thaw(vram) -> Turn 2
        d_t1 = client.stream_chat(
            model,
            [{"role": "user", "content": f"[DISK-{rep}-{nonce}]\n" + turn1_msg}],
            session_id=f"{tag}-disk",
            max_tokens=64,
            temperature=0.0,
            enable_thinking=False,
        )
        d_park = client.park_session(f"{tag}-disk", target="disk", preempt=False)
        d_thaw_host = client.thaw_session(f"{tag}-disk", target="host")
        d_thaw_vram = client.thaw_session(f"{tag}-disk", target="vram")
        d_d2h_ms = round(float(d_thaw_host.get("elapsed_s") or 0.0) * 1000.0, 2)
        d_h2v_ms = round(float(d_thaw_vram.get("elapsed_s") or 0.0) * 1000.0, 2)
        d_thaw_total_ms = round(d_d2h_ms + d_h2v_ms, 2)
        d_t2 = client.stream_chat(
            model,
            [
                {"role": "user", "content": f"[DISK-{rep}-{nonce}]\n" + turn1_msg},
                {"role": "assistant", "content": d_t1.get("content", "")},
                {"role": "user", "content": follow_q},
            ],
            session_id=f"{tag}-disk",
            max_tokens=64,
            temperature=0.0,
            enable_thinking=False,
        )
        d_warm_ttft_ms = round(float(d_t2["ttft_s"]) * 1000.0, 2) if d_t2.get("ttft_s") is not None else 0.0
        d_e2e_ms = round(d_thaw_total_ms + d_warm_ttft_ms, 2)
        client.evict_session(f"{tag}-disk", force=True)
        client.clear_prefix_cache_strict("all")

        host_ok = bool(
            cold_t1.get("ok")
            and h_t1.get("ok")
            and h_park.get("status") == 200
            and h_thaw.get("status") == 200
            and h_t2.get("ok")
            and int(h_t2.get("cached_tokens") or 0) >= int(bundle["token_count"] * 0.8)
            and h_warm_ttft_ms > 0
        )
        disk_ok = bool(
            d_t1.get("ok")
            and d_park.get("status") == 200
            and d_thaw_host.get("status") == 200
            and d_thaw_vram.get("status") == 200
            and d_t2.get("ok")
            and int(d_t2.get("cached_tokens") or 0) >= int(bundle["token_count"] * 0.8)
            and d_warm_ttft_ms > 0
        )
        rounds.append(
            {
                "round": rep,
                "prompt_tokens": cold_t1.get("prompt_tokens"),
                "cold_ttft_ms": cold_ttft_ms,
                "host_ok": host_ok,
                "disk_ok": disk_ok,
                "host": {
                    "thaw_host_to_vram_ms": h_thaw_ms,
                    "warm_ttft_ms": h_warm_ttft_ms,
                    "e2e_net_ms": h_e2e_ms,
                    "pure_ttft_speedup": round(cold_ttft_ms / h_warm_ttft_ms, 2) if h_warm_ttft_ms > 0 else None,
                    "e2e_net_speedup": round(cold_ttft_ms / h_e2e_ms, 2) if h_e2e_ms > 0 else None,
                    "cached_tokens": h_t2.get("cached_tokens"),
                },
                "disk": {
                    "thaw_disk_to_host_ms": d_d2h_ms,
                    "thaw_host_to_vram_ms": d_h2v_ms,
                    "thaw_total_ms": d_thaw_total_ms,
                    "warm_ttft_ms": d_warm_ttft_ms,
                    "e2e_net_ms": d_e2e_ms,
                    "pure_ttft_speedup": round(cold_ttft_ms / d_warm_ttft_ms, 2) if d_warm_ttft_ms > 0 else None,
                    "e2e_net_speedup": round(cold_ttft_ms / d_e2e_ms, 2) if d_e2e_ms > 0 else None,
                    "cached_tokens": d_t2.get("cached_tokens"),
                },
            }
        )

    med_cold = round(med([r["cold_ttft_ms"] for r in rounds]), 2)
    med_h_thaw = round(med([r["host"]["thaw_host_to_vram_ms"] for r in rounds]), 2)
    med_h_warm = round(med([r["host"]["warm_ttft_ms"] for r in rounds]), 2)
    med_h_e2e = round(med([r["host"]["e2e_net_ms"] for r in rounds]), 2)
    med_h_pure = round(med([r["host"]["pure_ttft_speedup"] for r in rounds if r["host"]["pure_ttft_speedup"]]), 2)
    med_h_net = round(med([r["host"]["e2e_net_speedup"] for r in rounds if r["host"]["e2e_net_speedup"]]), 2)

    med_d_d2h = round(med([r["disk"]["thaw_disk_to_host_ms"] for r in rounds]), 2)
    med_d_h2v = round(med([r["disk"]["thaw_host_to_vram_ms"] for r in rounds]), 2)
    med_d_thaw = round(med([r["disk"]["thaw_total_ms"] for r in rounds]), 2)
    med_d_warm = round(med([r["disk"]["warm_ttft_ms"] for r in rounds]), 2)
    med_d_e2e = round(med([r["disk"]["e2e_net_ms"] for r in rounds]), 2)
    med_d_pure = round(med([r["disk"]["pure_ttft_speedup"] for r in rounds if r["disk"]["pure_ttft_speedup"]]), 2)
    med_d_net = round(med([r["disk"]["e2e_net_speedup"] for r in rounds if r["disk"]["e2e_net_speedup"]]), 2)

    ok = all(r["host_ok"] and r["disk_ok"] for r in rounds)
    return {
        "name": "park_thaw_3round_median",
        "ok": ok,
        "repeat": repeat,
        "prompt_tokens_median": int(med([r["prompt_tokens"] for r in rounds if r.get("prompt_tokens")])),
        "cold_ttft_ms_median": med_cold,
        "host_tier_median": {
            "thaw_host_to_vram_ms": med_h_thaw,
            "warm_ttft_ms": med_h_warm,
            "e2e_net_ms": med_h_e2e,
            "pure_ttft_speedup": med_h_pure,
            "e2e_net_speedup": med_h_net,
        },
        "disk_tier_median": {
            "thaw_disk_to_host_ms": med_d_d2h,
            "thaw_host_to_vram_ms": med_d_h2v,
            "thaw_total_ms": med_d_thaw,
            "warm_ttft_ms": med_d_warm,
            "e2e_net_ms": med_d_e2e,
            "pure_ttft_speedup": med_d_pure,
            "e2e_net_speedup": med_d_net,
        },
        "rounds": rounds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lumenfold + Control Plane live dogfooding harness")
    parser.add_argument("--base-url", default="http://127.0.0.1:5094", help="Lumenfold inference base URL")
    parser.add_argument("--control-base-url", default="", help="Optional dedicated control-plane URL (e.g. http://127.0.0.1:5095)")
    parser.add_argument("--api-key", default="", help="Optional Bearer API key")
    parser.add_argument("--model", default="", help="Model id (auto-detected from /v1/models if omitted)")
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Path to lumenfold repo containing csrc/src/serve",
    )
    parser.add_argument("--engine-bin", default="", help="Optional lumenfold-engine binary path for provenance")
    parser.add_argument("--server-log", default="", help="Optional server log path for YaRN check")
    parser.add_argument("--output", default="/tmp/dogfood_report.json", help="Output JSON report path")
    parser.add_argument("--artifact-dir", default="/tmp/dogfood_artifacts", help="Directory for generated 1A script")
    parser.add_argument(
        "--scenario",
        default="all",
        choices=["all", "1", "1a", "1b", "1c", "2", "park_thaw"],
        help="Scenario subset to execute",
    )
    parser.add_argument("--repeat", type=int, default=3, help="Independent repeats for park_thaw (default: 3)")
    parser.add_argument("--request-timeout", type=float, default=300.0, help="HTTP socket timeout in seconds")
    parser.add_argument("--allow-yarn", action="store_true", help="Do not fail if YaRN scaling is active")
    parser.add_argument(
        "--fail-on-check-failure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit non-zero if any scenario check fails (default: True)",
    )
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    artifact_dir = Path(args.artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    client = LumenfoldClient(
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
            print(f"[ERROR] Empty model listing from /v1/models: {models_res['json']}", file=sys.stderr)
            return 2
        model_id = str(data[0]["id"])

    provenance = collect_provenance(
        client,
        model_id,
        repo_root,
        engine_bin=args.engine_bin,
        server_log=args.server_log,
    )
    tel_initial = provenance.get("telemetry_initial") or client.get_telemetry()
    report: dict[str, Any] = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": client.base_url,
        "control_base_url": client.control_base_url,
        "model": model_id,
        "repo_root": str(repo_root),
        "provenance": provenance,
        "telemetry_initial": tel_initial,
        "scenarios": {},
    }

    want = args.scenario
    runners: list[tuple[str, Any]] = []
    if want in ("all", "1", "1a"):
        runners.append(("1a", lambda: run_scenario_1a(client, model_id, artifact_dir)))
    if want in ("all", "1", "1b"):
        runners.append(("1b", lambda: run_scenario_1b(client, model_id, repo_root)))
    if want in ("all", "1", "1c"):
        runners.append(("1c", lambda: run_scenario_1c(client, model_id)))
    if want in ("all", "2"):
        runners.append(("2", lambda: run_scenario_2(client, model_id, repo_root)))
    if want in ("all", "park_thaw"):
        runners.append(("park_thaw", lambda: run_scenario_park_thaw(client, model_id, repo_root, repeat=args.repeat)))

    t_suite = time.perf_counter()
    fatal_error = False
    for key, fn in runners:
        print(f"=== Running scenario {key} against {client.base_url} (ctrl={client.control_base_url}, model={model_id}) ===", flush=True)
        t0 = time.perf_counter()
        try:
            res = fn()
            res["elapsed_s"] = round(time.perf_counter() - t0, 3)
            report["scenarios"][key] = res
            print(f"--- Scenario {key}: ok={res.get('ok')} elapsed={res['elapsed_s']}s ---", flush=True)
        except Exception as exc:
            fatal_error = True
            report["scenarios"][key] = {
                "name": key,
                "ok": False,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
            print(f"[ERROR] Scenario {key} crashed: {exc!r}", file=sys.stderr, flush=True)

    report["total_elapsed_s"] = round(time.perf_counter() - t_suite, 3)
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["gpu_after"] = query_nvidia_smi()
    report["telemetry_final"] = client.get_telemetry()
    yarn_ok = True if args.allow_yarn else bool(provenance["actual_rope_scaling"]["yarn_off_verified"])
    report["yarn_off_verified"] = yarn_ok
    report["all_scenarios_ok"] = (
        (not fatal_error)
        and yarn_ok
        and bool(report["scenarios"])
        and all(bool(v.get("ok")) for v in report["scenarios"].values())
    )

    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport written to: {output_path} (all_scenarios_ok={report['all_scenarios_ok']}, yarn_ok={yarn_ok})")
    for sk, sv in report["scenarios"].items():
        print(f"  [{sk}] ok={sv.get('ok')} elapsed={sv.get('elapsed_s')}s")
        if sk == "1a":
            print(
                f"       ttft={sv.get('ttft_s')}s decode_tps={sv.get('decode_tps')} "
                f"ct={sv.get('completion_tokens')} exec_passed={sv.get('exec_passed')}"
            )
        elif sk == "1b":
            t1 = sv.get("turn1_cold_105k") or {}
            t2 = sv.get("turn2_deep_ctx") or {}
            print(
                f"       prompt_tokens={sv.get('tokenized_prompt_tokens')} qa={sv.get('qa_passed_count')}/{sv.get('qa_total_count')} "
                f"cold_ttft={t1.get('ttft_s')}s prefill_tps={t1.get('prefill_tps')} "
                f"t2_ttft={t2.get('ttft_s')}s t2_decode_tps={t2.get('decode_tps')}"
            )
        elif sk == "1c":
            print(f"       passed={sv.get('passed_count')}/{sv.get('total_count')}")
        elif sk == "2":
            s21 = sv.get("step_2_1_priority_saturation") or {}
            s25 = sv.get("step_2_5_thaw_and_turn2_reuse") or {}
            print(
                f"       vip_med_ttft={s21.get('vip_med_ttft')}s "
                f"coder_med_ttft={s21.get('coder_med_ttft')}s "
                f"bg_queued_med_ttft={s21.get('bg_queued_med_ttft')}s "
                f"pre_vip_filler_med_ttft={s21.get('pre_vip_filler_med_ttft')}s "
                f"(cmp={s21.get('comparator_source')}) "
                f"warm_turn2_ttft={(s25.get('batch8_warm_turn2') or {}).get('ttft_s')}s "
                f"cold_ttft={(s25.get('cold_control') or {}).get('ttft_s')}s "
                f"pure_ttft_speedup={s25.get('pure_ttft_speedup')}x "
                f"e2e_net_host={s25.get('e2e_net_speedup_from_host')}x "
                f"e2e_net_disk={s25.get('e2e_net_speedup_from_disk')}x"
            )
        elif sk == "park_thaw":
            hm = sv.get("host_tier_median") or {}
            dm = sv.get("disk_tier_median") or {}
            print(
                f"       cold={sv.get('cold_ttft_ms_median')}ms | "
                f"host(thaw={hm.get('thaw_host_to_vram_ms')}ms, warm={hm.get('warm_ttft_ms')}ms, "
                f"pure={hm.get('pure_ttft_speedup')}x, net={hm.get('e2e_net_speedup')}x) | "
                f"disk(thaw={dm.get('thaw_total_ms')}ms, warm={dm.get('warm_ttft_ms')}ms, "
                f"pure={dm.get('pure_ttft_speedup')}x, net={dm.get('e2e_net_speedup')}x)"
            )

    if fatal_error:
        return 1
    if args.fail_on_check_failure and not report["all_scenarios_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
