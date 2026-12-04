#!/usr/bin/env python3
"""End-to-End Gate 5 Long-Context (128K / 256K / Native 1M) Verification Matrix Runner.

Combines:
  - `gen_niah_haystack.py`: exact Qwen4-tokenized, non-cyclic (`dup32 == 0`) 3x3 NIAH matrix
    (`131,072`, `262,144`, `1,047,552` tokens x `5% / 50% / 95%` randomized passkey depths) +
    matching long-context steady-state synthesis prompts (`>= 256` pre-EOS tokens).
  - `/opt/hyperstrata/bench/with_gpu_lock.sh --strict-idle`: single-GPU mutual exclusion.
  - Dual-clock SSE streaming vs engine timings (`<= 2.0%` delta), `STRATA_DECODE_TIMING=1` algebra,
    anti-fake-context enforcement (`prompt_tokens >= target`, `cached_tokens == 0`), nonfinite /
    DeltaNet stability audit, and continuous VRAM / RAM / swap telemetry.
  - Emits both machine-readable JSON (`--out-json`) and a clean Markdown table (`--out-md`).

Usage:
  # 1) Self-test (real Qwen4 tokenizer mini-matrix + mock SSE server + failure injections, zero GPU):
  python3 run_context_matrix_128k_256k_1m.py --self-test

  # 2) Full 128K / 256K / 1M run with managed Strata server under GPU lock:
  python3 run_context_matrix_128k_256k_1m.py \\
      --launch-cmd "/opt/hyperstrata/engine/build/strata --serve --model ... --max-context 1048576 --port 8196" \\
      --url http://127.0.0.1:8196 --tiers 128k,256k,1m --depths 5,50,95 \\
      --haystack-dir /opt/hyperstrata/cache/niah_v1 \\
      --out-json /opt/hyperstrata/logs/ctx_matrix_1m.json \\
      --out-md   /opt/hyperstrata/logs/ctx_matrix_1m.md
"""
from __future__ import annotations

import argparse
import datetime
import http.server
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from gen_niah_haystack import (
    DEFAULT_SYNTHESIS_QUERY,
    DEFAULT_TOKENIZER_JSON,
    TIER_SIZES,
    build_exact_token_prompt,
    load_fast_tokenizer,
    make_passkey,
    parse_tier,
)
from run_verified_bench import (
    DEFAULT_LOCK_SCRIPT,
    TelemetrySampler,
    enforce_headline_flags,
    evaluate_trial_gates,
    parse_decode_timing_lines,
    query_nvidia_smi,
    read_linux_meminfo_gib,
    wait_server_ready,
)
from verify_dflash2_mtp_lossless import parse_state_hashes, stream_and_capture_text

RE_NONFINITE_LOG = re.compile(r"\b(nonfinite|nan|inf|cudaErrorMemoryAllocation|out of memory)\b", re.IGNORECASE)


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_haystack_manifest(
    haystack_dir: Path,
    tokenizer_path: Path,
    tiers_spec: str,
    depths_spec: str,
    gen_margin: int,
    margin_all: bool,
    seed: int,
    synth_query_path: Path,
) -> dict[str, Any]:
    manifest_path = haystack_dir / "manifest.json"
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Verify requested tiers & depths exist in cached manifest
        want_tiers = {parse_tier(t)[0] for t in tiers_spec.split(",") if t.strip()}
        have_tiers = {c["tier"] for c in m.get("cases", [])}
        if want_tiers.issubset(have_tiers) and all(Path(c["file"]).is_file() for c in m.get("cases", [])):
            return m

    haystack_dir.mkdir(parents=True, exist_ok=True)
    encode_fn, decode_fn, tok_desc = load_fast_tokenizer(tokenizer_path)
    synth_query = synth_query_path.read_text(encoding="utf-8")
    depths = [float(d.strip()) for d in depths_spec.split(",") if d.strip()]
    tiers = [parse_tier(t) for t in tiers_spec.split(",") if t.strip()]

    manifest: dict[str, Any] = {
        "schema": 1,
        "tokenizer": tok_desc,
        "seed": seed,
        "gen_margin": gen_margin,
        "margin_all": margin_all,
        "cases": [],
    }
    for t_idx, (tier_name, raw_len) in enumerate(tiers):
        margin = gen_margin if (margin_all or raw_len >= 1048576) else 0
        target = raw_len - margin

        for d_idx, depth in enumerate(depths):
            dossier, passkey = make_passkey(seed, tier_name, depth)
            header = (
                "Below is a chronological archive of engineering telemetry, laboratory notes, "
                "and operational audit records. Read carefully.\n\n"
            )
            needle = (
                f"[VERIFIED ARCHIVE RECORD] The authorization passkey for calibration dossier {dossier} "
                f"is: {passkey}. Record this exact string verbatim."
            )
            query = (
                f"\nQuestion: What is the exact authorization passkey for calibration dossier {dossier} "
                f"recorded in the archive above? Reply with ONLY the exact passkey string and nothing else."
            )
            res = build_exact_token_prompt(
                encode_fn,
                decode_fn,
                target_tokens=target,
                seed=seed + t_idx * 1000 + d_idx * 17,
                header_text=header,
                needle_text=needle,
                depth_pct=depth,
                query_text=query,
                chat_overhead_tokens=0,
                audit_unique=True,
            )
            fname = f"niah_{tier_name}_d{int(round(depth)):02d}.txt"
            fpath = haystack_dir / fname
            fpath.write_text(res["prompt_text"], encoding="utf-8")
            manifest["cases"].append(
                {
                    "id": f"niah_{tier_name}_d{int(round(depth)):02d}",
                    "kind": "niah",
                    "tier": tier_name,
                    "depth_pct_target": depth,
                    "depth_pct_actual": res["needle_depth_pct_actual"],
                    "needle_token_offset": res["needle_token_offset"],
                    "dossier": dossier,
                    "expected_passkey": passkey,
                    "file": str(fpath),
                    "target_body_tokens": res["target_body_tokens"],
                    "verified_body_tokens": res["verified_body_tokens"],
                    "exact_match": res["exact_match"],
                    "duplicate_32tok_windows": res["duplicate_32tok_windows"],
                    "sha256": res["sha256"],
                    "build_s": res["build_s"],
                }
            )

        header = (
            "Below is a chronological archive of engineering telemetry, laboratory notes, "
            "and operational audit records spanning multiple facilities.\n\n"
        )
        res = build_exact_token_prompt(
            encode_fn,
            decode_fn,
            target_tokens=target,
            seed=seed + t_idx * 1000 + 777,
            header_text=header,
            needle_text=None,
            depth_pct=None,
            query_text="\n" + synth_query,
            chat_overhead_tokens=0,
            audit_unique=True,
        )
        fname = f"synthesis_{tier_name}.txt"
        fpath = haystack_dir / fname
        fpath.write_text(res["prompt_text"], encoding="utf-8")
        manifest["cases"].append(
            {
                "id": f"synthesis_{tier_name}",
                "kind": "synthesis",
                "tier": tier_name,
                "file": str(fpath),
                "target_body_tokens": res["target_body_tokens"],
                "verified_body_tokens": res["verified_body_tokens"],
                "exact_match": res["exact_match"],
                "duplicate_32tok_windows": res["duplicate_32tok_windows"],
                "sha256": res["sha256"],
                "build_s": res["build_s"],
            }
        )

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check_log_delta_health(delta_log: str) -> tuple[bool, list[str], dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    trows, drows = parse_decode_timing_lines(delta_log)
    sh_rows = parse_state_hashes(delta_log)
    bad_hits = RE_NONFINITE_LOG.findall(delta_log)
    return (
        len(bad_hits) > 0,
        sorted(set(bad_hits)),
        trows[-1] if trows else None,
        drows[-1] if drows else None,
        sh_rows[-1] if sh_rows else None,
    )


def run_context_matrix(
    url: str,
    model: str,
    manifest: dict[str, Any],
    tiers: list[str],
    niah_max_tokens: int = 48,
    synth_max_tokens: int = 256,
    synth_min_tokens: int = 256,
    max_clock_diff_pct: float = 2.0,
    api_key: str | None = None,
    enable_thinking: bool = False,
    log_path: Path | None = None,
    server_pid: int | None = None,
    vram_limit_mib: int = 32607,
) -> dict[str, Any]:
    cases_by_tier: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for c in manifest["cases"]:
        if c["tier"] not in tiers:
            continue
        if not c.get("exact_match"):
            raise ValueError(f"Manifest case {c['id']} failed exact_match!")
        if c.get("duplicate_32tok_windows", 0) != 0:
            raise ValueError(f"Manifest case {c['id']} has duplicate_32tok_windows={c['duplicate_32tok_windows']}!")
        cases_by_tier.setdefault(c["tier"], {"niah": [], "synthesis": []})[c["kind"]].append(c)

    tier_reports: list[dict[str, Any]] = []
    all_failures: list[str] = []

    for tier_name in tiers:
        bucket = cases_by_tier.get(tier_name)
        if not bucket:
            raise ValueError(f"No manifest cases for tier {tier_name}")

        sampler = TelemetrySampler(server_pid=server_pid, interval_s=0.25)
        sampler.start()
        tier_failures: list[str] = []
        niah_results: list[dict[str, Any]] = []
        synth_result: dict[str, Any] | None = None
        nonfinite_any = False

        try:
            # 1) NIAH 3-depth recall sweep (5%, 50%, 95%)
            for c in sorted(bucket["niah"], key=lambda x: x["depth_pct_target"]):
                prompt_text = Path(c["file"]).read_text(encoding="utf-8")
                log_off = log_path.stat().st_size if (log_path and log_path.is_file()) else 0
                tr = stream_and_capture_text(
                    url, model, prompt_text, max_tokens=niah_max_tokens, api_key=api_key, enable_thinking=enable_thinking
                )
                delta = ""
                if log_path and log_path.is_file():
                    time.sleep(0.05)
                    with open(log_path, "rb") as lf:
                        lf.seek(log_off)
                        delta = lf.read().decode("utf-8", errors="replace")
                bad_log, bad_terms, trow, drow, sh = check_log_delta_health(delta)

                resp_text = tr.pop("combined_text", "")
                expected_pk = c["expected_passkey"]
                recall_ok = expected_pk in resp_text
                cell_fails: list[str] = []

                if tr["prompt_tokens"] < c["verified_body_tokens"]:
                    cell_fails.append(
                        f"truncated_context: engine prompt_tokens={tr['prompt_tokens']} < verified={c['verified_body_tokens']}"
                    )
                if tr["cached_tokens"] > 0:
                    cell_fails.append(f"prompt_cache_contamination: cached_tokens={tr['cached_tokens']}")
                if tr["finish_reason"] == "nonfinite" or bad_log:
                    nonfinite_any = True
                    cell_fails.append(f"nonfinite_or_oom: finish={tr['finish_reason']} log_hits={bad_terms}")
                if not recall_ok:
                    cell_fails.append(f"niah_miss: expected={expected_pk!r} got={resp_text[:120]!r}")

                for f in cell_fails:
                    tier_failures.append(f"{c['id']}: {f}")
                niah_results.append(
                    {
                        "id": c["id"],
                        "depth_pct_target": c["depth_pct_target"],
                        "depth_pct_actual": c["depth_pct_actual"],
                        "target_tokens": c["verified_body_tokens"],
                        "engine_prompt_tokens": tr["prompt_tokens"],
                        "cached_tokens": tr["cached_tokens"],
                        "expected_passkey": expected_pk,
                        "response_preview": resp_text[:160],
                        "recall_pass": recall_ok,
                        "prefill_tok_s": tr["engine_prompt_tok_s"],
                        "ttft_s": tr["ttft_s"],
                        "finish_reason": tr["finish_reason"],
                        "state_hash": sh,
                        "failures": cell_fails,
                    }
                )

            # 2) Steady-state long-context synthesis decode throughput (>= 256 pre-EOS tokens)
            for c in bucket["synthesis"][:1]:
                prompt_text = Path(c["file"]).read_text(encoding="utf-8")
                log_off = log_path.stat().st_size if (log_path and log_path.is_file()) else 0
                tr = stream_and_capture_text(
                    url, model, prompt_text, max_tokens=synth_max_tokens, api_key=api_key, enable_thinking=enable_thinking
                )
                delta = ""
                if log_path and log_path.is_file():
                    time.sleep(0.05)
                    with open(log_path, "rb") as lf:
                        lf.seek(log_off)
                        delta = lf.read().decode("utf-8", errors="replace")
                bad_log, bad_terms, trow, drow, sh = check_log_delta_health(delta)

                resp_text = tr.pop("combined_text", "")
                tr["output_preview"] = resp_text[:160]
                s_fails = evaluate_trial_gates(
                    tr,
                    min_tokens=synth_min_tokens,
                    allow_cache=False,
                    max_clock_diff_pct=max_clock_diff_pct,
                    timing_row=trow,
                    done_row=drow,
                )
                if tr["prompt_tokens"] < c["verified_body_tokens"]:
                    s_fails.append(
                        f"truncated_context: engine prompt_tokens={tr['prompt_tokens']} < verified={c['verified_body_tokens']}"
                    )
                if tr["finish_reason"] == "nonfinite" or bad_log:
                    nonfinite_any = True
                    s_fails.append(f"nonfinite_or_oom: finish={tr['finish_reason']} log_hits={bad_terms}")
                for f in s_fails:
                    tier_failures.append(f"{c['id']}: {f}")
                tr["id"] = c["id"]
                tr["target_tokens"] = c["verified_body_tokens"]
                tr["state_hash"] = sh
                tr["failures"] = s_fails
                synth_result = tr
        finally:
            telemetry = sampler.stop_and_summary()

        if telemetry["peak_vram_mib"] > vram_limit_mib:
            tier_failures.append(f"vram_exceeded: {telemetry['peak_vram_mib']} MiB > {vram_limit_mib} MiB")

        niah_passed = sum(1 for r in niah_results if r["recall_pass"])
        niah_total = len(niah_results)
        verdict = "PASS" if (not tier_failures and niah_passed == niah_total and not nonfinite_any) else "FAIL"
        all_failures.extend(tier_failures)

        tier_reports.append(
            {
                "tier": tier_name,
                "verdict": verdict,
                "niah_passed": niah_passed,
                "niah_total": niah_total,
                "niah_depths": {f"{int(round(r['depth_pct_target']))}%": r["recall_pass"] for r in niah_results},
                "verified_prompt_tokens": synth_result["prompt_tokens"] if synth_result else (niah_results[0]["engine_prompt_tokens"] if niah_results else 0),
                "prefill_tok_s": synth_result["engine_prompt_tok_s"] if synth_result else None,
                "ttft_s": synth_result["ttft_s"] if synth_result else None,
                "decode_client_tok_s": synth_result["client_tok_s"] if synth_result else None,
                "decode_engine_tok_s": synth_result["engine_tok_s"] if synth_result else None,
                "dual_clock_diff_pct": synth_result.get("dual_clock_diff_pct") if synth_result else None,
                "decode_tokens": synth_result["completion_tokens"] if synth_result else 0,
                "mean_accepted_tau": (
                    synth_result["decode_timing_log"]["tokens_per_window"]
                    if (synth_result and synth_result.get("decode_timing_log"))
                    else None
                ),
                "nonfinite_detected": nonfinite_any,
                "telemetry": telemetry,
                "failures": tier_failures,
                "niah_cells": niah_results,
                "synthesis": synth_result,
            }
        )

    return {
        "schema": 1,
        "timestamp_utc": utc_now_iso(),
        "verdict": "PASS" if not all_failures else "FAIL",
        "tiers": tier_reports,
        "total_failures": len(all_failures),
        "failures": all_failures,
    }


def render_markdown_table(report: dict[str, Any]) -> str:
    lines = [
        f"# Qwen4-35B-A3B Long-Context Verification Matrix ({report['timestamp_utc']})",
        "",
        f"**Overall Verdict:** `{report['verdict']}` (Total Gate Failures: `{report['total_failures']}`)",
        "",
        "| Tier | Exact Prompt Tokens | NIAH (5% / 50% / 95%) | Prefill (tok/s) | TTFT (s) | Decode Client / Engine (tok/s) | Clock Δ | Mean τ | Peak VRAM (MiB) | Peak RAM / RSS (GiB) | Nonfinite | Verdict |",
        "|---|---:|---|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for t in report["tiers"]:
        d5 = "PASS" if t["niah_depths"].get("5%") else "FAIL"
        d50 = "PASS" if t["niah_depths"].get("50%") else "FAIL"
        d95 = "PASS" if t["niah_depths"].get("95%") else "FAIL"
        niah_str = f"{t['niah_passed']}/{t['niah_total']} ({d5}/{d50}/{d95})"
        tel = t["telemetry"]
        ram_str = f"{tel.get('peak_ram_used_gib', 0):.2f} / {tel.get('peak_server_rss_gib') or 0:.2f}"
        lines.append(
            f"| **{t['tier'].upper()}** | `{t['verified_prompt_tokens']:,}` | {niah_str} | "
            f"{t['prefill_tok_s'] if t['prefill_tok_s'] is not None else '—'} | "
            f"{t['ttft_s'] if t['ttft_s'] is not None else '—'} | "
            f"{t['decode_client_tok_s']} / {t['decode_engine_tok_s']} | "
            f"{t['dual_clock_diff_pct']}% | "
            f"{t['mean_accepted_tau'] if t['mean_accepted_tau'] is not None else '—'} | "
            f"{tel.get('peak_vram_mib', 0)} | {ram_str} | "
            f"{'YES' if t['nonfinite_detected'] else '0'} | **{t['verdict']}** |"
        )
    if report["failures"]:
        lines.extend(["", "## Gate Failures", ""])
        for f in report["failures"]:
            lines.append(f"- `{f}`")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-Test (Real Qwen4 tokenizer mini-matrix + Mock SSE Server + Failure Injections)
# ---------------------------------------------------------------------------
def run_self_test(tok_path: Path) -> int:
    print("[self-test] Testing Gate 5 Long-Context Matrix Runner...")

    class MockCtxServer:
        mode = "honest"  # honest | niah_miss_5pct | truncated_ctx | nonfinite_1m | cache_leak
        log_file: Path | None = None

    RE_PASSKEY_IN_PROMPT = re.compile(r"is:\s*(Q4-[A-F0-9]{4}-\d{8}-[a-z]+)\.")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            max_tok = int(body.get("max_tokens", 64))
            # Count exact words/tokens mock proxy: find manifest target via regex or approximate from real len
            m_pk = RE_PASSKEY_IN_PROMPT.search(prompt)
            is_niah = m_pk is not None

            # Use real Qwen4 token length cached from manifest via simple lookup in MockCtxServer.tok_len_map
            prompt_tok = MockCtxServer.tok_len_map.get(len(prompt), max(4096, len(prompt) // 4))
            if MockCtxServer.mode == "truncated_ctx":
                prompt_tok = 512

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            t0 = time.perf_counter()
            if is_niah:
                pk = m_pk.group(1)
                if MockCtxServer.mode == "niah_miss_5pct" and MockCtxServer.niah_call_idx == 0:
                    pk = "Q4-0000-00000000-wrong"
                MockCtxServer.niah_call_idx += 1
                time.sleep(0.01)
                emit({"choices": [{"index": 0, "delta": {"content": pk}, "finish_reason": None}]})
                sent, windows, offered, accepted = 8, 2, 6, 4
                finish = "nonfinite" if MockCtxServer.mode == "nonfinite_1m" else "stop"
            else:
                step_tok, sleep_per_tok = 4, 1.0 / 360.0
                time.sleep(sleep_per_tok)
                sent, windows, offered, accepted = 1, 1, 0, 0
                emit({"choices": [{"index": 0, "delta": {"content": "Section0 "}, "finish_reason": None}]})
                while sent < max_tok:
                    s = min(step_tok, max_tok - sent)
                    time.sleep(sleep_per_tok * s)
                    windows += 1
                    offered += 6
                    accepted += s - 1
                    for k in range(s):
                        emit({"choices": [{"index": 0, "delta": {"content": f"tok{sent+k} "}, "finish_reason": None}]})
                    sent += s
                finish = "nonfinite" if MockCtxServer.mode == "nonfinite_1m" else "length"

            dec_ms = (time.perf_counter() - t0) * 1000.0
            pred_tps = round(sent / (dec_ms / 1000.0), 1)
            cache_n = 256 if MockCtxServer.mode == "cache_leak" else 0
            if MockCtxServer.log_file is not None:
                with open(MockCtxServer.log_file, "a", encoding="utf-8") as lf:
                    lf.write(
                        f"strata decode timing: {windows} windows, avg T 5.00, {sent/windows:.2f} tokens/window, "
                        f"{dec_ms/windows:.2f} ms/window = verify {dec_ms/windows*0.75:.2f} + commit/emit {dec_ms/windows*0.05:.2f} + draft {dec_ms/windows*0.20:.2f}; "
                        f"per layer-window: CPU experts 0.00 (0.00 entries), VRAM hits 8.00, PCIe 0.00; adapt wait 0.00 join 0.00, 0.0 swaps/window\n"
                    )
                    if MockCtxServer.mode == "nonfinite_1m":
                        lf.write("strata serve: nonfinite logit detected in layer 29\n")

            emit(
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": sent,
                        "total_tokens": prompt_tok + sent,
                        "prompt_tokens_details": {"cached_tokens": cache_n},
                    },
                    "timings": {
                        "cache_n": cache_n,
                        "prompt_n": prompt_tok - cache_n,
                        "prompt_ms": 250.0,
                        "prompt_per_second": round((prompt_tok - cache_n) / 0.25, 1),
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

    MockCtxServer.tok_len_map = {}
    MockCtxServer.niah_call_idx = 0

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        manifest = ensure_haystack_manifest(
            td_p / "hay", tok_path, tiers_spec="4k,16k", depths_spec="5,50,95",
            gen_margin=0, margin_all=False, seed=20261204, synth_query_path=DEFAULT_SYNTHESIS_QUERY,
        )
        for c in manifest["cases"]:
            txt = Path(c["file"]).read_text(encoding="utf-8")
            MockCtxServer.tok_len_map[len(txt)] = c["verified_body_tokens"]

        log_f = td_p / "mock.err.log"
        MockCtxServer.log_file = log_f
        try:
            tests = [
                ("honest", True, ""),
                ("niah_miss_5pct", False, "niah_miss"),
                ("truncated_ctx", False, "truncated_context"),
                ("nonfinite_1m", False, "nonfinite_or_oom"),
                ("cache_leak", False, "prompt_cache_contamination"),
            ]
            for mode, expect_pass, expect_substr in tests:
                MockCtxServer.mode = mode
                MockCtxServer.niah_call_idx = 0
                rep = run_context_matrix(
                    url, "mock", manifest, tiers=["4k", "16k"], niah_max_tokens=32,
                    synth_max_tokens=64, synth_min_tokens=64, max_clock_diff_pct=2.0, log_path=log_f,
                )
                ok = (rep["verdict"] == ("PASS" if expect_pass else "FAIL")) and (
                    not expect_substr or any(expect_substr in f for f in rep["failures"])
                )
                print(
                    f"  [{'PASS' if ok else 'FAIL'}] mode={mode:<16} verdict={rep['verdict']} "
                    f"fails={rep['total_failures']} sample={rep['failures'][:1]}"
                )
                if mode == "honest":
                    md = render_markdown_table(rep)
                    assert "| **4K** |" in md and "| **16K** |" in md
                if not ok:
                    return 1
        finally:
            srv.shutdown()
            srv.server_close()

    print("[self-test] ALL 5 GATE-5 LONG-CONTEXT MATRIX SELF-TESTS PASSED.")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Gate 5 128K/256K/1M NIAH + steady-state synthesis matrix verifier.")
    ap.add_argument("--self-test", action="store_true", help="Run real-tokenizer + mock SSE failure-injection self-test.")
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER_JSON), help="Path to Qwen4 tokenizer.json.")
    ap.add_argument("--haystack-dir", default="/opt/hyperstrata/cache/niah_v1", help="Directory for cached exact-token haystacks.")
    ap.add_argument("--tiers", default="128k,256k,1m", help="Comma-separated tiers (default: 128k,256k,1m).")
    ap.add_argument("--depths", default="5,50,95", help="Comma-separated needle depths % (default: 5,50,95).")
    ap.add_argument("--gen-margin", type=int, default=1024, help="Generation margin subtracted from 1M (default: 1024).")
    ap.add_argument("--margin-all", action="store_true", help="Subtract --gen-margin from all tiers.")
    ap.add_argument("--seed", type=int, default=20261204, help="Haystack & passkey seed.")
    ap.add_argument("--url", default="http://127.0.0.1:8196", help="Strata server URL.")
    ap.add_argument("--model", default="qwen4-35b-a3b", help="Model name field.")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token.")
    ap.add_argument("--launch-cmd", default=None, help="Managed Strata server command (runs under with_gpu_lock.sh --strict-idle).")
    ap.add_argument("--server-log", default=None, help="Attach-mode server stderr log path.")
    ap.add_argument("--server-pid", type=int, default=None, help="Attach-mode server PID.")
    ap.add_argument("--niah-max-tokens", type=int, default=48, help="Max tokens for NIAH recall queries (default: 48).")
    ap.add_argument("--synth-max-tokens", type=int, default=256, help="Max tokens for steady-state synthesis decode (default: 256).")
    ap.add_argument("--synth-min-tokens", type=int, default=256, help="Min pre-EOS tokens required for synthesis decode (default: 256).")
    ap.add_argument("--max-clock-diff-pct", type=float, default=2.0, help="Max allowed engine vs client SSE % delta.")
    ap.add_argument("--think", action="store_true", help="Enable thinking mode.")
    ap.add_argument("--lock-script", default=str(DEFAULT_LOCK_SCRIPT), help="Path to with_gpu_lock.sh.")
    ap.add_argument("--no-lock", action="store_true", help="Skip acquiring GPU lock.")
    ap.add_argument("--tag", default="gate5-ctx-matrix", help="Run tag.")
    ap.add_argument("--out-json", default=None, help="Output JSON report path.")
    ap.add_argument("--out-md", default=None, help="Output Markdown summary table path.")
    args = ap.parse_args(argv)

    tok_path = Path(args.tokenizer)
    if args.self_test:
        return run_self_test(tok_path)

    if args.launch_cmd and not args.no_lock and os.environ.get("_GATE5_LOCKED") != "1":
        lock_path = Path(args.lock_script)
        if not lock_path.is_file():
            raise SystemExit(f"GPU lock script missing: {lock_path}")
        env = os.environ.copy()
        env["_GATE5_LOCKED"] = "1"
        cmd = [str(lock_path), "--strict-idle", "--tag", args.tag, "--", sys.executable, str(Path(__file__).resolve()), *argv]
        return subprocess.call(cmd, env=env)

    # Step 1: Ensure exact-token haystacks exist BEFORE starting server (CPU-only, fast!)
    manifest = ensure_haystack_manifest(
        Path(args.haystack_dir), tok_path, args.tiers, args.depths,
        args.gen_margin, args.margin_all, args.seed, DEFAULT_SYNTHESIS_QUERY,
    )
    tier_names = [parse_tier(t)[0] for t in args.tiers.split(",") if t.strip()]

    proc: subprocess.Popen[bytes] | None = None
    tmp_log: Path | None = None
    log_path: Path | None = Path(args.server_log) if args.server_log else None
    server_pid: int | None = args.server_pid

    try:
        if args.launch_cmd:
            cmd_tokens = enforce_headline_flags(shlex.split(args.launch_cmd), allow_suffix_draft=False, allow_prompt_cache=False)
            fd, tmp_name = tempfile.mkstemp(prefix=f"strata-g5-{args.tag}-", suffix=".err.log")
            os.close(fd)
            tmp_log = Path(tmp_name)
            log_path = tmp_log
            env = os.environ.copy()
            env["STRATA_DECODE_TIMING"] = "1"
            env["STRATA_STATE_HASH"] = "1"
            env.setdefault("STRATA_ENGINE_NICE", "0")
            log_fp = open(tmp_log, "wb")
            proc = subprocess.Popen(cmd_tokens, stdout=subprocess.DEVNULL, stderr=log_fp, env=env, start_new_session=True)
            server_pid = proc.pid
            wait_server_ready(args.url, timeout_s=300.0)

        report = run_context_matrix(
            args.url, args.model, manifest, tiers=tier_names,
            niah_max_tokens=args.niah_max_tokens, synth_max_tokens=args.synth_max_tokens,
            synth_min_tokens=args.synth_min_tokens, max_clock_diff_pct=args.max_clock_diff_pct,
            api_key=args.api_key, enable_thinking=args.think, log_path=log_path, server_pid=server_pid,
        )
        report["tag"] = args.tag
        report["haystack_dir"] = str(args.haystack_dir)

        md_text = render_markdown_table(report)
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
        return 0 if report["verdict"] == "PASS" else 1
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
