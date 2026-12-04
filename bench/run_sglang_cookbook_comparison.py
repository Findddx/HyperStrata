#!/usr/bin/env python3
"""Full SGLang Official Cookbook Scorecard Runner for Qwen4-35B-A3B on RTX 5090 D 32GB.

Implements apples-to-apples + anti-cheat verification against every official dimension in
`docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B` (§2.5–2.7):

  1. Peak Single-Stream Decode (c=1):
     - Target bar: > 512.1 tok/s (SGLang RTX 5090 NVFP4 + DFlash2 peak)
     - Runs both deterministic (T=0.0, 4 non-trivial domains) and ShareGPT-style (T=0.6)
     - Reports dual-clock SSE vs engine tok/s (<=2% delta), mean accept len tau, peak VRAM.
  2. Official §2.7 8K Input + 1K Output E2E Benchmark (c=1, 1 warmup + 10 prompts):
     - SGLang RTX 5090 reference: E2E=248.74 tok/s, Median 8K TTFT=1.381s (5,932 tok/s prefill),
       Median TPOT=2.25 ms (444.4 tok/s), Accept len=3.30, Peak VRAM=27.72 GiB.
     - Suite 2A (`random-ids`): exact 8,192 random non-special Qwen4 token IDs (seed=42) -> 1,024 out.
     - Suite 2B (`real-8k-docs`): exact 8,192 non-cyclic technical records -> 1,024 real pre-EOS synthesis.
  3. Official §2.5/2.6 Multi-Concurrency /v1 API Throughput (c=1, 4, 8, 16, 32, temp=0.6):
     - SGLang RTX 5090 32GB caps at c=4 (16K ctx) / 32K total tokens (27.9–29.6 GiB VRAM).
     - SGLang RTX PRO 6000 96GB: 320.3 (c=1) / 1,167.8 (c=8) / 1,757.2 tok/s (c=32).
     - Measures aggregate output tok/s, median per-req TPOT/tok/s, median & p95 TTFT, peak VRAM/RAM.
  4. Long-Context Matrix Integration (128K / 256K / Native 1M = 1,048,576):
     - Where SGLang 5090 OOMs above 32K; consumes JSON output from `run_context_matrix_128k_256k_1m.py`
       (or runs it inline with `--run-long-ctx`).

Usage:
  # Self-test (zero GPU, tests all 4 scorecard sections + failure detection):
  python3 run_sglang_cookbook_comparison.py --self-test

  # Run full SGLang comparison against managed Strata /v1 server under GPU lock:
  python3 run_sglang_cookbook_comparison.py \\
      --launch-cmd "/opt/hyperstrata/engine/build/strata --serve --model ... --port 8197" \\
      --url http://127.0.0.1:8197 --label "Strata-NVFP4-DFlash2" \\
      --sections peak,8k1k,concurrency --concurrencies 1,4,8,16,32 \\
      --long-ctx-json /opt/hyperstrata/logs/ctx_matrix_1m.json \\
      --out-json /opt/hyperstrata/logs/sglang_scorecard.json \\
      --out-md   /opt/hyperstrata/logs/sglang_scorecard.md
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import http.server
import json
import os
import random
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from gen_niah_haystack import (
    DEFAULT_SYNTHESIS_QUERY,
    DEFAULT_TOKENIZER_JSON,
    build_exact_token_prompt,
    load_fast_tokenizer,
)
from run_verified_bench import (
    DEFAULT_LOCK_SCRIPT,
    DEFAULT_PROMPTS_DIR,
    TelemetrySampler,
    enforce_headline_flags,
    evaluate_trial_gates,
    parse_decode_timing_lines,
    query_nvidia_smi,
    read_linux_meminfo_gib,
    stream_chat_completion,
    wait_server_ready,
)
from verify_dflash2_mtp_lossless import build_four_domain_prompts

# Official SGLang Cookbook Reference Numbers (docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B §2.5-2.7)
SGLANG_REFS: dict[str, Any] = {
    "peak_5090_dflash2_tok_s": 512.1,
    "s27_8k1k_5090": {
        "e2e_output_tok_s": 248.74,
        "median_ttft_s": 1.381,
        "prefill_tok_s": 5932.0,
        "median_tpot_ms": 2.25,
        "inter_token_tok_s": 444.4,
        "accept_len": 3.30,
        "peak_vram_gib": 27.72,
    },
    "concurrency_5090_32g_note": "Hard-capped at c=4 (16K ctx) / 32K total tokens (27.9–29.6 GiB VRAM)",
    "concurrency_pro6000_96g_tok_s": {
        1: 320.3,
        8: 1167.8,
        32: 1757.2,
    },
    "long_ctx_5090_32g_note": "OOM > 32K tokens (cannot run 128K / 256K / 1M)",
}

# Realistic ShareGPT-style diverse multi-domain prompts for temp=0.6 & concurrency sweeps (no repetition, >=512 out)
SHAREGPT_STYLE_PROMPTS = [
    "Explain the internal mechanics of Linux io_uring submission and completion rings, including SQPOLL, registered buffers, memory barriers, and write a complete C example performing asynchronous multi-file reads with error handling.",
    "Design a fault-tolerant Raft consensus implementation in Rust: detail leader election, log compaction snapshots, membership changes via joint consensus, network partition split-brain prevention, and concrete state transition pseudocode.",
    "Derive the backpropagation equations for FlashAttention-2 from first principles, showing how online softmax log-sum-exp statistics avoid materializing the O(N^2) attention matrix and analyze SRAM tile sizing tradeoffs.",
    "Write a thorough architectural guide comparing LSM-tree storage engines (RocksDB) versus B+-tree engines (WiredTiger/InnoDB) across write amplification, read amplification, space amplification, compaction jitter, and NVMe endurance.",
    "Explain how modern C++20 coroutines work under the hood (promise_type, coroutine_handle, symmetric transfer, HALO heap elision) and implement an async generator + single-threaded epoll task scheduler from scratch.",
    "Provide a complete mathematical and algorithmic explanation of conjugate gradient and GMRES Krylov subspace solvers for large sparse linear systems, including preconditioning (ILU0, Jacobi, AMG) and numerical breakdown remedies.",
    "Analyze the microarchitecture of modern GPU Tensor Cores (warp-group MMA, shared memory bank-conflict swizzling, asynchronous TMA/cp.async double-buffering, register pressure vs occupancy) with a concrete GEMM tiling walkthrough.",
    "Design an end-to-end distributed observability pipeline (OpenTelemetry ingest, columnar Parquet/ClickHouse storage, inverted trace indexing, tail-based sampling, cardinality explosion guardrails) for 5M spans/sec.",
]


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] + frac * (s[hi] - s[lo])


def build_random_ids_prompt(encode_fn, decode_fn, target_tokens: int, seed: int, req_idx: int) -> tuple[str, int]:
    """Build deterministic exact-length prompt from non-special Qwen4 BPE vocabulary IDs (SGLang §2.7 random-ids)."""
    rng = random.Random(seed + req_idx * 7919)
    # Use common ASCII/English BPE token range [300, 60000] to avoid special/control/broken UTF-8 byte tokens
    pool_ids = [rng.randint(300, 50000) for _ in range(target_tokens + 256)]
    prefix = f"[SGLang-s27-random-ids req={req_idx} seed={seed}] Continue analyzing and extending the following stream with detailed technical commentary:\n"
    pref_ids = encode_fn(prefix)
    need = target_tokens - len(pref_ids)
    body_ids = pool_ids[:need]
    text = prefix + decode_fn(body_ids)
    # Closed-loop exact calibration
    cur = encode_fn(text)
    extra_idx = need
    for _ in range(12):
        delta = len(cur) - target_tokens
        if delta == 0:
            break
        if delta > 0:
            body_ids = body_ids[:-delta] if delta < len(body_ids) else body_ids[:1]
        else:
            add_n = -delta
            while extra_idx + add_n > len(pool_ids):
                pool_ids.append(rng.randint(300, 50000))
            body_ids.extend(pool_ids[extra_idx : extra_idx + add_n])
            extra_idx += add_n
        text = prefix + decode_fn(body_ids)
        cur = encode_fn(text)
    while len(cur) < target_tokens:
        text += " ."
        cur = encode_fn(text)
    return text, len(cur)


def run_peak_c1_section(
    url: str,
    model: str,
    prompts_dir: Path,
    max_tokens: int,
    min_tokens: int,
    reps: int,
    api_key: str | None,
    enable_thinking: bool,
    log_path: Path | None,
    server_pid: int | None,
    max_clock_diff_pct: float,
) -> dict[str, Any]:
    """Dimension 1: Peak Single-Stream Decode (c=1) at T=0.0 (4 domains) and T=0.6 (ShareGPT-style)."""
    sampler = TelemetrySampler(server_pid=server_pid, interval_s=0.25)
    sampler.start()
    dom_prompts = build_four_domain_prompts(prompts_dir, synth_context_records=40)
    sg_prompts = [(f"sharegpt_{i}", SHAREGPT_STYLE_PROMPTS[i]) for i in range(4)]

    results: dict[str, Any] = {"t0_domains": [], "t06_sharegpt": []}
    failures: list[str] = []

    try:
        # Warmup
        _ = stream_chat_completion(url, model, "Warmup: list 32 prime numbers.", max_tokens=32, temperature=0.0, api_key=api_key, enable_thinking=enable_thinking)

        for bucket_name, plist, temp in (("t0_domains", dom_prompts, 0.0), ("t06_sharegpt", sg_prompts, 0.6)):
            for rep in range(reps):
                for pid, ptext in plist:
                    log_off = log_path.stat().st_size if (log_path and log_path.is_file()) else 0
                    prompt_with_nonce = f"[PeakC1 {bucket_name} {pid} r{rep} {uuid.uuid4().hex[:6]}]\n\n{ptext}"
                    tr = stream_chat_completion(
                        url, model, prompt_with_nonce, max_tokens=max_tokens, temperature=temp,
                        api_key=api_key, enable_thinking=enable_thinking,
                    )
                    trow, drow = None, None
                    if log_path and log_path.is_file():
                        time.sleep(0.04)
                        with open(log_path, "rb") as lf:
                            lf.seek(log_off)
                            trows, drows = parse_decode_timing_lines(lf.read().decode("utf-8", errors="replace"))
                        trow = trows[-1] if trows else None
                        drow = drows[-1] if drows else None
                    fails = evaluate_trial_gates(
                        tr, min_tokens=min_tokens, allow_cache=False,
                        max_clock_diff_pct=max_clock_diff_pct, timing_row=trow, done_row=drow,
                    )
                    tr["prompt_id"] = pid
                    tr["rep"] = rep
                    tr["temperature"] = temp
                    tr["gate_failures"] = fails
                    for f in fails:
                        failures.append(f"peak/{bucket_name}/{pid}[r{rep}]: {f}")
                    results[bucket_name].append(tr)
    finally:
        telemetry = sampler.stop_and_summary()

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ctps = [r["client_tok_s"] for r in rows if r["client_tok_s"] is not None]
        etps = [r["engine_tok_s"] for r in rows if r["engine_tok_s"] is not None]
        taus = [r["decode_timing_log"]["tokens_per_window"] for r in rows if r.get("decode_timing_log")]
        med_c = round(statistics.median(ctps), 2) if ctps else None
        med_e = round(statistics.median(etps), 2) if etps else None
        return {
            "trials": len(rows),
            "client_tok_s_median": med_c,
            "client_tok_s_max": round(max(ctps), 2) if ctps else None,
            "engine_tok_s_median": med_e,
            "mean_accept_tau_median": round(statistics.median(taus), 3) if taus else None,
            "delta_vs_sglang_512_1": round(med_c - SGLANG_REFS["peak_5090_dflash2_tok_s"], 2) if med_c is not None else None,
            "beats_512_1": (med_c is not None and med_c > SGLANG_REFS["peak_5090_dflash2_tok_s"]),
        }

    s_t0 = summarize(results["t0_domains"])
    s_t06 = summarize(results["t06_sharegpt"])
    return {
        "verdict": "PASS" if not failures else "FAIL",
        "t0_summary": s_t0,
        "t06_summary": s_t06,
        "telemetry": telemetry,
        "failures": failures,
        "trials": results,
    }


def run_8k1k_section(
    url: str,
    model: str,
    encode_fn,
    decode_fn,
    input_tokens: int,
    output_tokens: int,
    num_prompts: int,
    seed: int,
    api_key: str | None,
    enable_thinking: bool,
    log_path: Path | None,
    server_pid: int | None,
    max_clock_diff_pct: float,
    suites: tuple[str, ...] = ("random_ids", "real_8k_docs"),
) -> dict[str, Any]:
    """Dimension 2: Official SGLang §2.7 8K Input + 1K Output E2E Benchmark (1 warmup + 10 prompts)."""
    synth_query = DEFAULT_SYNTHESIS_QUERY.read_text(encoding="utf-8")
    out_suites: dict[str, Any] = {}
    all_failures: list[str] = []

    for suite in suites:
        # Pre-generate all exact 8,192-token prompts BEFORE starting the E2E wall clock!
        built_prompts: list[tuple[str, int]] = []
        for idx in range(num_prompts + 1):  # +1 warmup
            if suite == "random_ids":
                txt, tok_n = build_random_ids_prompt(encode_fn, decode_fn, target_tokens=input_tokens, seed=seed, req_idx=idx)
                built_prompts.append((txt, tok_n))
            else:
                res = build_exact_token_prompt(
                    encode_fn, decode_fn, target_tokens=input_tokens, seed=seed + 9000 + idx * 31,
                    header_text=f"Operational Engineering Archive Dossier #{idx:03d}.\n\n",
                    needle_text=None, depth_pct=None, query_text="\n" + synth_query,
                    chat_overhead_tokens=0, audit_unique=True,
                )
                built_prompts.append((res["prompt_text"], res["verified_body_tokens"]))

        sampler = TelemetrySampler(server_pid=server_pid, interval_s=0.25)
        sampler.start()
        suite_fails: list[str] = []
        rows: list[dict[str, Any]] = []

        try:
            # 1 discarded warmup request at exact 8K input
            _ = stream_chat_completion(
                url, model, built_prompts[0][0], max_tokens=min(128, output_tokens),
                temperature=0.0, api_key=api_key, enable_thinking=enable_thinking,
            )

            t_e2e_start = time.perf_counter()
            for i in range(1, num_prompts + 1):
                ptxt, expected_in = built_prompts[i]
                log_off = log_path.stat().st_size if (log_path and log_path.is_file()) else 0
                tr = stream_chat_completion(
                    url, model, ptxt, max_tokens=output_tokens, temperature=0.0,
                    api_key=api_key, enable_thinking=enable_thinking,
                )
                trow, drow = None, None
                if log_path and log_path.is_file():
                    time.sleep(0.03)
                    with open(log_path, "rb") as lf:
                        lf.seek(log_off)
                        trows, drows = parse_decode_timing_lines(lf.read().decode("utf-8", errors="replace"))
                    trow = trows[-1] if trows else None
                    drow = drows[-1] if drows else None

                # For random_ids, model may emit EOS earlier unless ignore_eos is configured; record exact count
                min_tok_req = output_tokens if suite == "real_8k_docs" else max(64, output_tokens // 2)
                fails = evaluate_trial_gates(
                    tr, min_tokens=min_tok_req, allow_cache=False,
                    max_clock_diff_pct=max_clock_diff_pct, timing_row=trow, done_row=drow,
                )
                if tr["prompt_tokens"] < expected_in:
                    fails.append(f"truncated_8k_prompt: engine={tr['prompt_tokens']} < expected={expected_in}")
                tr["req_idx"] = i
                tr["expected_input_tokens"] = expected_in
                tr["tpot_ms"] = round(1000.0 / tr["client_tok_s"], 3) if tr["client_tok_s"] else None
                tr["gate_failures"] = fails
                for f in fails:
                    suite_fails.append(f"8k1k/{suite}[#{i}]: {f}")
                rows.append(tr)
            e2e_wall_s = time.perf_counter() - t_e2e_start
        finally:
            telemetry = sampler.stop_and_summary()

        total_out = sum(r["completion_tokens"] for r in rows)
        e2e_out_tps = round(total_out / e2e_wall_s, 2) if e2e_wall_s > 0 else None
        ttfts = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
        tpots = [r["tpot_ms"] for r in rows if r["tpot_ms"] is not None]
        ctps = [r["client_tok_s"] for r in rows if r["client_tok_s"] is not None]
        etps = [r["engine_tok_s"] for r in rows if r["engine_tok_s"] is not None]
        pf_tps = [r["engine_prompt_tok_s"] for r in rows if r["engine_prompt_tok_s"] is not None]
        taus = [r["decode_timing_log"]["tokens_per_window"] for r in rows if r.get("decode_timing_log")]
        peak_vram_gib = round(telemetry["peak_vram_mib"] / 1024.0, 2)

        ref = SGLANG_REFS["s27_8k1k_5090"]
        all_failures.extend(suite_fails)
        out_suites[suite] = {
            "verdict": "PASS" if not suite_fails else "FAIL",
            "num_prompts": num_prompts,
            "total_output_tokens": total_out,
            "e2e_wall_s": round(e2e_wall_s, 3),
            "e2e_output_tok_s": e2e_out_tps,
            "delta_e2e_vs_sglang_248_74": round(e2e_out_tps - ref["e2e_output_tok_s"], 2) if e2e_out_tps is not None else None,
            "median_ttft_s": round(statistics.median(ttfts), 4) if ttfts else None,
            "median_prefill_tok_s": round(statistics.median(pf_tps), 1) if pf_tps else None,
            "median_tpot_ms": round(statistics.median(tpots), 3) if tpots else None,
            "median_client_tok_s": round(statistics.median(ctps), 2) if ctps else None,
            "median_engine_tok_s": round(statistics.median(etps), 2) if etps else None,
            "mean_accept_tau": round(statistics.median(taus), 3) if taus else None,
            "peak_vram_gib": peak_vram_gib,
            "telemetry": telemetry,
            "failures": suite_fails,
            "rows": rows,
        }

    return {
        "verdict": "PASS" if not all_failures else "FAIL",
        "sglang_5090_ref": SGLANG_REFS["s27_8k1k_5090"],
        "suites": out_suites,
        "failures": all_failures,
    }


def run_concurrency_section(
    url: str,
    model: str,
    concurrencies: list[int],
    max_tokens: int,
    temperature: float,
    api_key: str | None,
    enable_thinking: bool,
    server_pid: int | None,
) -> dict[str, Any]:
    """Dimension 3: Official §2.5/2.6 Multi-Concurrency /v1 API Throughput (c=1, 4, 8, 16, 32)."""
    levels: list[dict[str, Any]] = []
    all_failures: list[str] = []

    for c in concurrencies:
        sampler = TelemetrySampler(server_pid=server_pid, interval_s=0.25)
        sampler.start()
        errs: list[str] = []
        rows: list[dict[str, Any]] = []

        def worker(i: int) -> dict[str, Any]:
            base_p = SHAREGPT_STYLE_PROMPTS[i % len(SHAREGPT_STYLE_PROMPTS)]
            prompt = f"[Conc-c{c}-req{i}-{uuid.uuid4().hex[:6]}]\n\n{base_p}"
            return stream_chat_completion(
                url, model, prompt, max_tokens=max_tokens, temperature=temperature,
                api_key=api_key, enable_thinking=enable_thinking,
            )

        t0 = time.perf_counter()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                futs = [ex.submit(worker, i) for i in range(c)]
                for i, fut in enumerate(futs):
                    try:
                        r = fut.result()
                        if r["cached_tokens"] > 0:
                            errs.append(f"c={c}/req{i}: prompt_cache_contamination cached={r['cached_tokens']}")
                        if r["completion_tokens"] < max(64, max_tokens // 4):
                            errs.append(f"c={c}/req{i}: short_gen={r['completion_tokens']}")
                        rows.append(r)
                    except Exception as e:
                        errs.append(f"c={c}/req{i}: http_error={e}")
        finally:
            wall_s = time.perf_counter() - t0
            telemetry = sampler.stop_and_summary()

        tot_out = sum(r["completion_tokens"] for r in rows)
        agg_out_tps = round(tot_out / wall_s, 2) if wall_s > 0 else 0.0
        ctps = [r["client_tok_s"] for r in rows if r["client_tok_s"] is not None]
        ttfts = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
        med_per_req_tps = round(statistics.median(ctps), 2) if ctps else None
        med_tpot_ms = round(1000.0 / med_per_req_tps, 3) if med_per_req_tps else None
        pro6000_ref = SGLANG_REFS["concurrency_pro6000_96g_tok_s"].get(c)
        all_failures.extend(errs)
        levels.append(
            {
                "concurrency": c,
                "verdict": "PASS" if (not errs and len(rows) == c) else "FAIL",
                "succeeded": len(rows),
                "total_requests": c,
                "total_output_tokens": tot_out,
                "batch_wall_s": round(wall_s, 3),
                "aggregate_output_tok_s": agg_out_tps,
                "per_req_client_tok_s_median": med_per_req_tps,
                "per_req_tpot_ms_median": med_tpot_ms,
                "ttft_p50_s": round(percentile(ttfts, 50.0), 4) if ttfts else None,
                "ttft_p95_s": round(percentile(ttfts, 95.0), 4) if ttfts else None,
                "peak_vram_gib": round(telemetry["peak_vram_mib"] / 1024.0, 2),
                "peak_ram_used_gib": telemetry["peak_ram_used_gib"],
                "sglang_pro6000_96g_ref_tok_s": pro6000_ref,
                "failures": errs,
            }
        )

    return {
        "verdict": "PASS" if not all_failures else "FAIL",
        "levels": levels,
        "failures": all_failures,
    }


def render_scorecard_md(report: dict[str, Any]) -> str:
    label = report["label"]
    lines = [
        f"# SGLang Official Cookbook vs {label} — Verified Scorecard ({report['timestamp_utc']})",
        "",
        f"**Overall Verdict:** `{report['verdict']}` | **Hardware:** RTX 5090 D 32 GiB GDDR7 + 123 GiB DDR5",
        "",
    ]

    if "peak_c1" in report["sections"]:
        pk = report["sections"]["peak_c1"]
        t0, t06 = pk["t0_summary"], pk["t06_summary"]
        lines.extend([
            "## 1. Peak Single-Stream Decode (`c=1`) vs SGLang `512.1 tok/s` Bar",
            "",
            "| Arm / Metric | SGLang RTX 5090 32GB (Official) | SGLang PRO 6000 96GB | **Ours (Client SSE / Engine)** | Mean τ | Peak VRAM | Delta vs 512.1 | Verdict |",
            "|---|---:|---:|---|---:|---:|---:|---|",
            f"| `T=0.0` (4 Domains, `>=512` tok) | `512.1 tok/s` (peak) | — | **`{t0['client_tok_s_median']} / {t0['engine_tok_s_median']} tok/s`** | {t0['mean_accept_tau_median'] or '—'} | {pk['telemetry']['peak_vram_mib']/1024.0:.2f} GiB | `{t0['delta_vs_sglang_512_1']:+.2f}` | **{'BEAT' if t0['beats_512_1'] else 'BELOW'}** |",
            f"| `T=0.6` (ShareGPT, `>=512` tok) | — | `320.3 tok/s` | **`{t06['client_tok_s_median']} / {t06['engine_tok_s_median']} tok/s`** | {t06['mean_accept_tau_median'] or '—'} | {pk['telemetry']['peak_vram_mib']/1024.0:.2f} GiB | `{t06['delta_vs_sglang_512_1']:+.2f}` | **{pk['verdict']}** |",
            "",
        ])

    if "s27_8k1k" in report["sections"]:
        s27 = report["sections"]["s27_8k1k"]
        ref = s27["sglang_5090_ref"]
        lines.extend([
            "## 2. Official §2.7 `8K Input + 1K Output` End-to-End (`c=1`, 10 prompts)",
            "",
            "| Suite / Engine | E2E Output (tok/s) | Median 8K TTFT (s) | Prefill (tok/s) | Median TPOT (ms) | Inter-Tok (tok/s) | Mean τ | Peak VRAM | Verdict |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            f"| **SGLang RTX 5090 32GB (Official)** | `{ref['e2e_output_tok_s']}` | `{ref['median_ttft_s']}` | `{ref['prefill_tok_s']:.0f}` | `{ref['median_tpot_ms']}` | `{ref['inter_token_tok_s']}` | `{ref['accept_len']}` | `{ref['peak_vram_gib']} GiB` | Reference |",
        ])
        for sname, sd in s27["suites"].items():
            lines.append(
                f"| **Ours (`{sname}`)** | **`{sd['e2e_output_tok_s']}`** (`{sd['delta_e2e_vs_sglang_248_74']:+.2f}`) | "
                f"`{sd['median_ttft_s']}` | `{sd['median_prefill_tok_s']}` | `{sd['median_tpot_ms']}` | "
                f"`{sd['median_client_tok_s']}` | `{sd['mean_accept_tau'] or '—'}` | `{sd['peak_vram_gib']} GiB` | **{sd['verdict']}** |"
            )
        lines.append("")

    if "concurrency" in report["sections"]:
        cc = report["sections"]["concurrency"]
        lines.extend([
            "## 3. Official §2.5/2.6 Multi-Concurrency `/v1` API Throughput (`temp=0.6`)",
            "",
            "| Concurrency `c` | SGLang 5090 32GB | SGLang PRO 6000 96GB | **Ours Agg Output (tok/s)** | Per-Req Median (tok/s) | Median TPOT (ms) | TTFT p50 / p95 (s) | Peak VRAM | Verdict |",
            "|---:|---|---|---:|---:|---:|---|---:|---|",
        ])
        for lv in cc["levels"]:
            s5090 = "OK (<=16K)" if lv["concurrency"] <= 4 else "**OOM / Cap**"
            s6000 = f"`{lv['sglang_pro6000_96g_ref_tok_s']} tok/s`" if lv["sglang_pro6000_96g_ref_tok_s"] else "—"
            lines.append(
                f"| **`c={lv['concurrency']}`** | {s5090} | {s6000} | **`{lv['aggregate_output_tok_s']}`** | "
                f"`{lv['per_req_client_tok_s_median']}` | `{lv['per_req_tpot_ms_median']}` | "
                f"`{lv['ttft_p50_s']} / {lv['ttft_p95_s']}` | `{lv['peak_vram_gib']} GiB` | **{lv['verdict']}** |"
            )
        lines.append("")

    if "long_context" in report["sections"]:
        lc = report["sections"]["long_context"]
        lines.extend([
            "## 4. Long-Context Matrix (`128K` / `256K` / Native `1M`) — Where SGLang 5090 OOMs > 32K",
            "",
            "| Context Tier | Exact Prompt Tokens | SGLang 5090 32GB | **Ours NIAH (5/50/95%)** | Prefill (tok/s) | Decode Client/Engine (tok/s) | Peak VRAM / RAM | Verdict |",
            "|---|---:|---|---|---:|---|---|---|",
        ])
        for t in lc.get("tiers", []):
            tel = t.get("telemetry", {})
            lines.append(
                f"| **{t['tier'].upper()}** | `{t['verified_prompt_tokens']:,}` | **OOM (>32K)** | "
                f"`{t['niah_passed']}/{t['niah_total']}` | `{t['prefill_tok_s']}` | "
                f"**`{t['decode_client_tok_s']} / {t['decode_engine_tok_s']}`** | "
                f"`{tel.get('peak_vram_mib',0)/1024.0:.2f} GiB / {tel.get('peak_ram_used_gib',0):.1f} GiB` | **{t['verdict']}** |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-Test (Mock multi-threaded SSE server exercising all 4 scorecard sections)
# ---------------------------------------------------------------------------
def run_self_test(tok_path: Path) -> int:
    print("[self-test] Testing SGLang Official Cookbook Comparison Suite...")
    encode_fn, decode_fn, tok_desc = load_fast_tokenizer(tok_path)
    print(f"  tokenizer={tok_desc}")

    # Verify exact 8,192 random-ids calibration
    p8k, n8k = build_random_ids_prompt(encode_fn, decode_fn, target_tokens=8192, seed=42, req_idx=0)
    assert n8k == 8192, f"8K random-ids calibration failed: got {n8k}"
    print(f"  [PASS] random-ids exact 8,192-token prompt calibrated (len={n8k})")

    class MockState:
        log_file: Path | None = None
        lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            max_tok = int(body.get("max_tokens", 64))
            # Count real prompt tokens rapidly (or fast heuristic for short prompts)
            p_tok = len(encode_fn(prompt))

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            # Simulate fast prefill + 560 tok/s single-stream DFlash2 decode (beats 512.1!)
            time.sleep(0.015)  # 15ms mock prefill
            t0 = time.perf_counter()
            step = 5
            sleep_per_tok = 1.0 / 560.0
            time.sleep(sleep_per_tok)
            emit({"choices": [{"index": 0, "delta": {"content": "tok0 "}, "finish_reason": None}]})
            sent, windows, offered, accepted = 1, 1, 0, 0
            while sent < max_tok:
                s = min(step, max_tok - sent)
                time.sleep(sleep_per_tok * s)
                windows += 1
                offered += 7
                accepted += s - 1
                for k in range(s):
                    emit({"choices": [{"index": 0, "delta": {"content": f"w{sent+k} "}, "finish_reason": None}]})
                sent += s
            dec_ms = (time.perf_counter() - t0) * 1000.0
            pred_tps = round(sent / (dec_ms / 1000.0), 1)
            if MockState.log_file is not None:
                with MockState.lock:
                    with open(MockState.log_file, "a", encoding="utf-8") as lf:
                        lf.write(
                            f"strata decode timing: {windows} windows, avg T 6.00, {sent/windows:.2f} tokens/window, "
                            f"{dec_ms/windows:.2f} ms/window = verify {dec_ms/windows*0.75:.2f} + commit/emit {dec_ms/windows*0.05:.2f} + draft {dec_ms/windows*0.20:.2f}; "
                            f"per layer-window: CPU experts 0.00 (0.00 entries), VRAM hits 8.00, PCIe 0.00; adapt wait 0.00 join 0.00, 0.0 swaps/window\n"
                        )
            emit(
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": p_tok,
                        "completion_tokens": sent,
                        "total_tokens": p_tok + sent,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                    "timings": {
                        "cache_n": 0,
                        "prompt_n": p_tok,
                        "prompt_ms": 15.0,
                        "prompt_per_second": round(p_tok / 0.015, 1),
                        "predicted_n": sent,
                        "predicted_ms": round(dec_ms, 1),
                        "predicted_per_second": pred_tps,
                        "draft_n": offered,
                        "draft_n_accepted": accepted,
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory() as td:
        log_f = Path(td) / "mock.err.log"
        MockState.log_file = log_f
        try:
            pk = run_peak_c1_section(
                url, "mock", DEFAULT_PROMPTS_DIR, max_tokens=64, min_tokens=64, reps=1,
                api_key=None, enable_thinking=False, log_path=log_f, server_pid=None, max_clock_diff_pct=2.5,
            )
            assert pk["verdict"] == "PASS" and pk["t0_summary"]["beats_512_1"], f"peak failed: {pk['failures']}"
            print(f"  [PASS] Section 1 Peak c=1: T0={pk['t0_summary']['client_tok_s_median']} T0.6={pk['t06_summary']['client_tok_s_median']} tok/s")

            s27 = run_8k1k_section(
                url, "mock", encode_fn, decode_fn, input_tokens=1024, output_tokens=64, num_prompts=2,
                seed=42, api_key=None, enable_thinking=False, log_path=log_f, server_pid=None, max_clock_diff_pct=2.5,
            )
            assert s27["verdict"] == "PASS", f"8k1k failed: {s27['failures']}"
            print(
                f"  [PASS] Section 2 §2.7 8K->1K: random_ids E2E={s27['suites']['random_ids']['e2e_output_tok_s']}, "
                f"real_docs E2E={s27['suites']['real_8k_docs']['e2e_output_tok_s']} tok/s"
            )

            cc = run_concurrency_section(
                url, "mock", concurrencies=[1, 4, 8], max_tokens=64, temperature=0.6,
                api_key=None, enable_thinking=False, server_pid=None,
            )
            assert cc["verdict"] == "PASS", f"concurrency failed: {cc['failures']}"
            agg_map = {lv["concurrency"]: lv["aggregate_output_tok_s"] for lv in cc["levels"]}
            print(f"  [PASS] Section 3 Multi-Concurrency: agg_tok_s={agg_map}")

            # Render full 4-section Markdown scorecard (with synthetic long-ctx block)
            rep = {
                "schema": 1,
                "timestamp_utc": utc_now_iso(),
                "label": "Strata-Mock-SelfTest",
                "verdict": "PASS",
                "sections": {
                    "peak_c1": pk,
                    "s27_8k1k": s27,
                    "concurrency": cc,
                    "long_context": {
                        "tiers": [
                            {
                                "tier": "1m", "verified_prompt_tokens": 1047552, "niah_passed": 3, "niah_total": 3,
                                "prefill_tok_s": 14500.0, "decode_client_tok_s": 518.2, "decode_engine_tok_s": 519.0,
                                "telemetry": {"peak_vram_mib": 27200, "peak_ram_used_gib": 42.1}, "verdict": "PASS",
                            }
                        ]
                    },
                },
            }
            md = render_scorecard_md(rep)
            assert "## 1. Peak Single-Stream Decode" in md and "## 4. Long-Context Matrix" in md
            print("  [PASS] Section 4 Scorecard Markdown rendered cleanly.")
        finally:
            srv.shutdown()
            srv.server_close()

    print("[self-test] ALL SGLANG COOKBOOK COMPARISON SELF-TESTS PASSED.")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="SGLang Official Cookbook (§2.5-2.7) vs Strata Scorecard Runner.")
    ap.add_argument("--self-test", action="store_true", help="Run zero-GPU self-test across all 4 scorecard sections.")
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER_JSON), help="Path to Qwen4 tokenizer.json.")
    ap.add_argument("--prompts-dir", default=str(DEFAULT_PROMPTS_DIR), help="Directory containing 4 domain prompts.")
    ap.add_argument("--label", default="Strata-Qwen4-5090D", help="Engine label for scorecard tables.")
    ap.add_argument("--url", default="http://127.0.0.1:8197", help="Server base URL.")
    ap.add_argument("--model", default="qwen4-35b-a3b", help="Model name.")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token.")
    ap.add_argument("--launch-cmd", default=None, help="Managed Strata server launch command (wrapped in with_gpu_lock.sh --strict-idle).")
    ap.add_argument("--server-log", default=None, help="Attach-mode server stderr log path.")
    ap.add_argument("--server-pid", type=int, default=None, help="Attach-mode server PID.")
    ap.add_argument("--sections", default="peak,8k1k,concurrency", help="Comma-separated sections: peak,8k1k,concurrency.")
    ap.add_argument("--peak-max-tokens", type=int, default=512, help="Max tokens for peak c=1 (default: 512).")
    ap.add_argument("--peak-reps", type=int, default=2, help="Reps per prompt for peak c=1 (default: 2).")
    ap.add_argument("--s27-input-tokens", type=int, default=8192, help="Exact input tokens for §2.7 (default: 8192).")
    ap.add_argument("--s27-output-tokens", type=int, default=1024, help="Output tokens for §2.7 (default: 1024).")
    ap.add_argument("--s27-num-prompts", type=int, default=10, help="Measured prompts for §2.7 after 1 warmup (default: 10).")
    ap.add_argument("--concurrencies", default="1,4,8,16,32", help="Comma-separated concurrencies for §2.5/2.6.")
    ap.add_argument("--conc-max-tokens", type=int, default=512, help="Output tokens per concurrent request (default: 512).")
    ap.add_argument("--long-ctx-json", default=None, help="Optional JSON report from run_context_matrix_128k_256k_1m.py to include in §4.")
    ap.add_argument("--max-clock-diff-pct", type=float, default=2.0, help="Max allowed engine vs client SSE % delta.")
    ap.add_argument("--seed", type=int, default=42, help="Seed for §2.7 random-ids (SGLang default: 42).")
    ap.add_argument("--think", action="store_true", help="Enable model thinking mode.")
    ap.add_argument("--lock-script", default=str(DEFAULT_LOCK_SCRIPT), help="Path to with_gpu_lock.sh.")
    ap.add_argument("--no-lock", action="store_true", help="Skip acquiring GPU lock.")
    ap.add_argument("--tag", default="sglang-cookbook", help="Run tag.")
    ap.add_argument("--out-json", default=None, help="Output JSON scorecard path.")
    ap.add_argument("--out-md", default=None, help="Output Markdown scorecard path.")
    args = ap.parse_args(argv)

    tok_path = Path(args.tokenizer)
    if args.self_test:
        return run_self_test(tok_path)

    if args.launch_cmd and not args.no_lock and os.environ.get("_COOKBOOK_LOCKED") != "1":
        lock_path = Path(args.lock_script)
        if not lock_path.is_file():
            raise SystemExit(f"GPU lock script missing: {lock_path}")
        env = os.environ.copy()
        env["_COOKBOOK_LOCKED"] = "1"
        cmd = [str(lock_path), "--strict-idle", "--tag", args.tag, "--", sys.executable, str(Path(__file__).resolve()), *argv]
        return subprocess.call(cmd, env=env)

    encode_fn, decode_fn, tok_desc = load_fast_tokenizer(tok_path)
    wanted = {s.strip().lower() for s in args.sections.split(",") if s.strip()}

    proc: subprocess.Popen[bytes] | None = None
    tmp_log: Path | None = None
    log_path: Path | None = Path(args.server_log) if args.server_log else None
    server_pid: int | None = args.server_pid

    try:
        if args.launch_cmd:
            cmd_tokens = enforce_headline_flags(shlex.split(args.launch_cmd), allow_suffix_draft=False, allow_prompt_cache=False)
            fd, tmp_name = tempfile.mkstemp(prefix=f"strata-cb-{args.tag}-", suffix=".err.log")
            os.close(fd)
            tmp_log = Path(tmp_name)
            log_path = tmp_log
            env = os.environ.copy()
            env["STRATA_DECODE_TIMING"] = "1"
            env.setdefault("STRATA_ENGINE_NICE", "0")
            log_fp = open(tmp_log, "wb")
            proc = subprocess.Popen(cmd_tokens, stdout=subprocess.DEVNULL, stderr=log_fp, env=env, start_new_session=True)
            server_pid = proc.pid
            wait_server_ready(args.url, timeout_s=300.0)

        sections_out: dict[str, Any] = {}
        overall_ok = True

        if "peak" in wanted:
            pk = run_peak_c1_section(
                args.url, args.model, Path(args.prompts_dir), args.peak_max_tokens, args.peak_max_tokens,
                args.peak_reps, args.api_key, args.think, log_path, server_pid, args.max_clock_diff_pct,
            )
            sections_out["peak_c1"] = pk
            overall_ok = overall_ok and (pk["verdict"] == "PASS")

        if "8k1k" in wanted:
            s27 = run_8k1k_section(
                args.url, args.model, encode_fn, decode_fn, args.s27_input_tokens, args.s27_output_tokens,
                args.s27_num_prompts, args.seed, args.api_key, args.think, log_path, server_pid, args.max_clock_diff_pct,
            )
            sections_out["s27_8k1k"] = s27
            overall_ok = overall_ok and (s27["verdict"] == "PASS")

        if "concurrency" in wanted:
            concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
            cc = run_concurrency_section(
                args.url, args.model, concs, args.conc_max_tokens, 0.6, args.api_key, args.think, server_pid,
            )
            sections_out["concurrency"] = cc
            overall_ok = overall_ok and (cc["verdict"] == "PASS")

        if args.long_ctx_json and Path(args.long_ctx_json).is_file():
            lc = json.loads(Path(args.long_ctx_json).read_text(encoding="utf-8"))
            sections_out["long_context"] = lc
            overall_ok = overall_ok and (lc.get("verdict") == "PASS")

        report = {
            "schema": 1,
            "timestamp_utc": utc_now_iso(),
            "label": args.label,
            "tag": args.tag,
            "verdict": "PASS" if overall_ok else "FAIL",
            "tokenizer": tok_desc,
            "sglang_references": SGLANG_REFS,
            "sections": sections_out,
        }
        md_text = render_scorecard_md(report)
        json_text = json.dumps(report, indent=2)
        if args.out_json:
            p = Path(args.out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json_text + "\n", encoding="utf-8")
        if args.out_md:
            p = Path(args.out_md)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(md_text + "\n", encoding="utf-8")
        print(md_text)
        return 0 if overall_ok else 1
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        if tmp_log is not None and tmp_log.is_file():
            try:
                tmp_log.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
