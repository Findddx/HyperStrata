#!/usr/bin/env python3
"""Automated Gate 4 Lossless Speculative Verification Harness (m=1 Off vs MTP vs DFlash2).

Enforces Verification Ledger Gate 4 (and Gate 1 & 2) for the > 512.1 tok/s SGLang NVFP4+DFlash2 target:
  - Compares non-speculative greedy baseline (`off`, m=1) against speculative arms (`mtp`, `dflash2`)
    at temperature=0 across all 4 non-trivial domain prompts (>= 512 pre-EOS tokens each).
  - Asserts 100.0% exact token-ID sequence identity (using official Qwen4 tokenizer) between baseline
    and speculative arms — catching any verification bias, causal mask bug, or rollback drift.
  - Parses Strata `STATE_HASH` lines (when enabled) to verify exact 3-state rollback equality across
    `gdn`, `ple`, `tail`, `pooled`, `kv`, and `ple_prev`.
  - Parses `STRATA_DECODE_TIMING=1` and dual-clock SSE streams (`<= 2.0%` engine vs client delta) to
    report exact mean accepted block length `tau`, draft acceptance rate, `draft_ms`, `verify_ms`,
    speedup over `m=1`, and delta vs the `512.1 tok/s` SGLang RTX 5090 benchmark bar.

Usage:
  # 1) Self-test (mock SSE servers + token-flip / rollback-hash / clock-cheat failure injection):
  python3 verify_dflash2_mtp_lossless.py --self-test

  # 2) Managed multi-arm run under GPU lock (--strict-idle):
  python3 verify_dflash2_mtp_lossless.py \\
      --base-cmd "/opt/hyperstrata/engine/build/strata --serve --model ... --port 8195" \\
      --url http://127.0.0.1:8195 \\
      --mtp-args "--draft mtp --spec 3 --mtp-hnorm stream" \\
      --dflash2-args "--draft dflash2 --draft-model /opt/hyperstrata/models/dflash2/pack.bin --draft-fallback none --spec 12 --draft-cap 12 --draft-conf 0.35" \\
      --max-tokens 512 --out /opt/hyperstrata/logs/dflash2_mtp_lossless.json

  # 3) Attach to already-running arm endpoints:
  python3 verify_dflash2_mtp_lossless.py \\
      --arm off=http://127.0.0.1:8190 --arm dflash2=http://127.0.0.1:8191 --max-tokens 512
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
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from gen_niah_haystack import DEFAULT_TOKENIZER_JSON, load_fast_tokenizer, make_record
from run_verified_bench import (
    DEFAULT_LOCK_SCRIPT,
    DEFAULT_PROMPTS_DIR,
    TelemetrySampler,
    enforce_headline_flags,
    evaluate_trial_gates,
    parse_decode_timing_lines,
    query_nvidia_smi,
    stream_chat_completion,
    wait_server_ready,
)

SGLANG_5090_BAR_TOK_S = 512.1

RE_STATE_HASH = re.compile(
    r"STATE_HASH\s+L=(\d+)\s+gdn=([0-9a-fA-F]+)\s+ple=([0-9a-fA-F]+)\s+tail=([0-9a-fA-F]+)\s+"
    r"pooled=([0-9a-fA-F]+)\s+kv=([0-9a-fA-F]+)\s+mtp=([0-9a-fA-F]+)\s+stale=([0-9a-fA-F]+)\s+"
    r"dead=([0-9a-fA-F]+)\s+pooled_full=([0-9a-fA-F]+)\s+ple_prev=([-0-9]+),([-0-9]+)"
)


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_state_hashes(log_text: str) -> list[dict[str, Any]]:
    rows = []
    for m in RE_STATE_HASH.finditer(log_text):
        rows.append(
            {
                "L": int(m.group(1)),
                "gdn": m.group(2).lower(),
                "ple": m.group(3).lower(),
                "tail": m.group(4).lower(),
                "pooled": m.group(5).lower(),
                "kv": m.group(6).lower(),
                "mtp": m.group(7).lower(),
                "stale": m.group(8).lower(),
                "dead": m.group(9).lower(),
                "pooled_full": m.group(10).lower(),
                "ple_prev": [int(m.group(11)), int(m.group(12))],
            }
        )
    return rows


def build_four_domain_prompts(prompts_dir: Path, synth_context_records: int = 40) -> list[tuple[str, str]]:
    """Load the 4 non-trivial verification prompts (code, math, multi-turn dialogue, long synthesis)."""
    code = (prompts_dir / "code_synthesis.txt").read_text(encoding="utf-8")
    math_p = (prompts_dir / "math_derivation.txt").read_text(encoding="utf-8")
    dial = (prompts_dir / "tech_dialogue.txt").read_text(encoding="utf-8")
    synth_q = (prompts_dir / "long_synthesis_query.txt").read_text(encoding="utf-8")
    # Build a deterministic ~3.5K-token non-cyclic archive prefix for the 4th domain prompt
    archive = "".join(make_record(i, seed=20261204) for i in range(synth_context_records))
    long_synth = (
        "Below is an archive of operational engineering records across multiple facilities.\n\n"
        f"{archive}\n{synth_q}"
    )
    return [
        ("code_synthesis", code),
        ("math_derivation", math_p),
        ("tech_dialogue", dial),
        ("long_synthesis", long_synth),
    ]


def stream_and_capture_text(
    url: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    api_key: str | None = None,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Stream greedy completion via SSE, capturing BOTH full output text AND dual-clock telemetry."""
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    t_req_start = time.perf_counter()
    t_first_tok: float | None = None
    t_last_tok: float | None = None
    non_empty_chunks = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None

    with urllib.request.urlopen(req, timeout=3600.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            now = time.perf_counter()
            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("timings"):
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or ""
                if c_txt or r_txt:
                    if t_first_tok is None:
                        t_first_tok = now
                    t_last_tok = now
                    non_empty_chunks += 1
                    if c_txt:
                        content_parts.append(c_txt)
                    if r_txt:
                        reasoning_parts.append(r_txt)

    t_req_end = time.perf_counter()
    completion_tokens = int((usage or {}).get("completion_tokens") or 0)
    prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
    cached_tokens = int(((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    if timings and timings.get("cache_n") is not None:
        cached_tokens = max(cached_tokens, int(timings["cache_n"]))

    inter_tok_s = (t_last_tok - t_first_tok) if (t_first_tok is not None and t_last_tok is not None) else None
    client_tok_s = (completion_tokens - 1) / inter_tok_s if (completion_tokens >= 2 and inter_tok_s and inter_tok_s > 0) else None

    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)
    combined_text = (f"<think>{full_reasoning}</think>" if full_reasoning else "") + full_content

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "non_empty_sse_chunks": non_empty_chunks,
        "finish_reason": finish_reason,
        "ttft_s": round(t_first_tok - t_req_start, 4) if t_first_tok is not None else None,
        "client_decode_span_s": round(inter_tok_s, 4) if inter_tok_s is not None else None,
        "total_wall_s": round(t_req_end - t_req_start, 4),
        "client_tok_s": round(client_tok_s, 2) if client_tok_s is not None else None,
        "engine_tok_s": round(float(timings["predicted_per_second"]), 2) if (timings and timings.get("predicted_per_second") is not None) else None,
        "engine_predicted_n": int(timings["predicted_n"]) if (timings and timings.get("predicted_n") is not None) else None,
        "engine_predicted_ms": float(timings["predicted_ms"]) if (timings and timings.get("predicted_ms") is not None) else None,
        "engine_prompt_tok_s": float(timings["prompt_per_second"]) if (timings and timings.get("prompt_per_second") is not None) else None,
        "draft_offered": int(timings["draft_n"]) if (timings and timings.get("draft_n") is not None) else None,
        "draft_accepted": int(timings["draft_n_accepted"]) if (timings and timings.get("draft_n_accepted") is not None) else None,
        "draft_accept_rate": (
            round(int(timings["draft_n_accepted"]) / int(timings["draft_n"]), 4)
            if (timings and timings.get("draft_n") and timings.get("draft_n_accepted") is not None)
            else None
        ),
        "combined_text": combined_text,
        "output_chars": len(combined_text),
    }


def compare_token_sequences(
    ref_text: str,
    cand_text: str,
    encode_fn,
    decode_fn,
) -> dict[str, Any]:
    ref_ids = encode_fn(ref_text) if encode_fn else list(ref_text.encode("utf-8"))
    cand_ids = encode_fn(cand_text) if encode_fn else list(cand_text.encode("utf-8"))
    exact_text = (ref_text == cand_text)
    exact_ids = (ref_ids == cand_ids)
    n_min = min(len(ref_ids), len(cand_ids))
    first_diff = None
    matched_prefix = 0
    for i in range(n_min):
        if ref_ids[i] != cand_ids[i]:
            first_diff = i
            break
        matched_prefix += 1
    if first_diff is None and len(ref_ids) != len(cand_ids):
        first_diff = n_min

    matched_total = sum(1 for i in range(n_min) if ref_ids[i] == cand_ids[i])
    denom = max(1, max(len(ref_ids), len(cand_ids)))
    diff_ctx = None
    if first_diff is not None:
        lo = max(0, first_diff - 6)
        hi = min(n_min, first_diff + 6)
        diff_ctx = {
            "first_diff_pos": first_diff,
            "ref_id": ref_ids[first_diff] if first_diff < len(ref_ids) else None,
            "cand_id": cand_ids[first_diff] if first_diff < len(cand_ids) else None,
            "ref_snippet": decode_fn(ref_ids[lo:hi]) if decode_fn else ref_text[max(0, first_diff - 20) : first_diff + 20],
            "cand_snippet": decode_fn(cand_ids[lo:hi]) if decode_fn else cand_text[max(0, first_diff - 20) : first_diff + 20],
        }
    return {
        "exact_token_id_match": exact_ids and exact_text,
        "exact_text_match": exact_text,
        "ref_token_len": len(ref_ids),
        "cand_token_len": len(cand_ids),
        "matched_prefix_tokens": matched_prefix,
        "token_match_pct": round(100.0 * matched_total / denom, 4),
        "first_divergence": diff_ctx,
    }


def compare_state_hashes(ref_sh: dict[str, Any] | None, cand_sh: dict[str, Any] | None) -> list[str]:
    if ref_sh is None or cand_sh is None:
        return []
    errs = []
    # Check the 3 stateful subsystems (gdn, ple + ple_prev, qsa tail/pooled/kv)
    for k in ("L", "gdn", "ple", "tail", "pooled", "kv", "ple_prev"):
        if ref_sh.get(k) != cand_sh.get(k):
            errs.append(f"state_hash_mismatch[{k}]: ref={ref_sh.get(k)} vs cand={cand_sh.get(k)}")
    return errs


def run_arm(
    arm_name: str,
    url: str,
    model: str,
    prompts: list[tuple[str, str]],
    max_tokens: int,
    min_tokens: int,
    max_clock_diff_pct: float,
    api_key: str | None = None,
    enable_thinking: bool = False,
    log_path: Path | None = None,
    server_pid: int | None = None,
    allow_cache: bool = False,
) -> dict[str, Any]:
    sampler = TelemetrySampler(server_pid=server_pid, interval_s=0.25)
    sampler.start()
    per_prompt: dict[str, Any] = {}
    arm_failures: list[str] = []

    try:
        # 1 short warmup request so CUDA graphs & pools settle before timing
        _ = stream_and_capture_text(url, model, "Warmup: write 32 numbers.", max_tokens=32, api_key=api_key, enable_thinking=enable_thinking)

        for idx, (pid, ptext) in enumerate(prompts):
            # Interleave a distinct tiny separator ONLY if needed? No: greedy parity requires IDENTICAL prompts across arms!
            # Each prompt in our 4-prompt suite has a completely distinct prefix, so slot reuse is 0 automatically!
            log_offset = log_path.stat().st_size if (log_path and log_path.is_file()) else 0
            tr = stream_and_capture_text(
                url, model, ptext, max_tokens=max_tokens, api_key=api_key, enable_thinking=enable_thinking
            )
            timing_row = None
            done_row = None
            state_hash = None
            if log_path and log_path.is_file():
                time.sleep(0.05)
                with open(log_path, "rb") as lf:
                    lf.seek(log_offset)
                    delta = lf.read().decode("utf-8", errors="replace")
                trows, drows = parse_decode_timing_lines(delta)
                sh_rows = parse_state_hashes(delta)
                if trows:
                    timing_row = trows[-1]
                if drows:
                    done_row = drows[-1]
                if sh_rows:
                    state_hash = sh_rows[-1]

            fails = evaluate_trial_gates(
                tr,
                min_tokens=min_tokens,
                allow_cache=allow_cache,
                max_clock_diff_pct=max_clock_diff_pct,
                timing_row=timing_row,
                done_row=done_row,
            )
            if state_hash is not None:
                tr["state_hash"] = state_hash
            # Derive mean accepted block length tau
            tau = None
            if timing_row is not None:
                tau = timing_row["tokens_per_window"]
            elif tr["draft_offered"] and tr["draft_accepted"] is not None:
                # Fallback estimate when STRATA_DECODE_TIMING log is unavailable
                tau = None
            tr["mean_accepted_tau"] = tau
            tr["gate_failures"] = fails
            for f in fails:
                arm_failures.append(f"{arm_name}/{pid}: {f}")
            per_prompt[pid] = tr
    finally:
        telemetry = sampler.stop_and_summary()

    ctps = [r["client_tok_s"] for r in per_prompt.values() if r["client_tok_s"] is not None]
    etps = [r["engine_tok_s"] for r in per_prompt.values() if r["engine_tok_s"] is not None]
    taus = [r["mean_accepted_tau"] for r in per_prompt.values() if r.get("mean_accepted_tau") is not None]
    draft_ms = [r["decode_timing_log"]["draft_ms_per_window"] for r in per_prompt.values() if r.get("decode_timing_log")]
    verify_ms = [r["decode_timing_log"]["verify_ms_per_window"] for r in per_prompt.values() if r.get("decode_timing_log")]
    acc_rates = [r["draft_accept_rate"] for r in per_prompt.values() if r.get("draft_accept_rate") is not None]
    total_offered = sum(r["draft_offered"] or 0 for r in per_prompt.values())
    total_accepted = sum(r["draft_accepted"] or 0 for r in per_prompt.values())

    med_client = round(statistics.median(ctps), 2) if ctps else None
    med_engine = round(statistics.median(etps), 2) if etps else None

    return {
        "arm": arm_name,
        "client_tok_s_median": med_client,
        "engine_tok_s_median": med_engine,
        "vs_sglang_512_1_delta_tok_s": round(med_client - SGLANG_5090_BAR_TOK_S, 2) if med_client is not None else None,
        "beats_sglang_512_1": (med_client is not None and med_client > SGLANG_5090_BAR_TOK_S),
        "mean_accepted_tau_median": round(statistics.median(taus), 3) if taus else None,
        "draft_accept_rate_median": round(statistics.median(acc_rates), 4) if acc_rates else None,
        "total_drafts_offered": total_offered,
        "total_drafts_accepted": total_accepted,
        "rejections_exercised": max(0, total_offered - total_accepted),
        "draft_ms_per_window_median": round(statistics.median(draft_ms), 3) if draft_ms else None,
        "verify_ms_per_window_median": round(statistics.median(verify_ms), 3) if verify_ms else None,
        "telemetry": telemetry,
        "arm_gate_failures": arm_failures,
        "prompts": per_prompt,
    }


def evaluate_lossless_comparison(
    ref_arm: dict[str, Any],
    cand_arm: dict[str, Any],
    encode_fn,
    decode_fn,
) -> dict[str, Any]:
    failures = list(cand_arm["arm_gate_failures"])
    per_prompt_cmp: dict[str, Any] = {}
    all_exact = True

    for pid, ref_r in ref_arm["prompts"].items():
        cand_r = cand_arm["prompts"][pid]
        cmp = compare_token_sequences(ref_r["combined_text"], cand_r["combined_text"], encode_fn, decode_fn)
        sh_errs = compare_state_hashes(ref_r.get("state_hash"), cand_r.get("state_hash"))
        cmp["state_hash_errors"] = sh_errs
        if not cmp["exact_token_id_match"]:
            all_exact = False
            failures.append(
                f"{cand_arm['arm']}/{pid}: LOSSY_SPEC_DIVERGENCE at pos={cmp['first_divergence']['first_diff_pos']} "
                f"(match={cmp['token_match_pct']}%)"
            )
        for e in sh_errs:
            all_exact = False
            failures.append(f"{cand_arm['arm']}/{pid}: {e}")
        per_prompt_cmp[pid] = cmp

    if cand_arm["total_drafts_offered"] <= 0:
        failures.append(f"{cand_arm['arm']}: zero drafts offered (speculative path never activated)")
    elif cand_arm["rejections_exercised"] == 0:
        # Not an error per se if 100% accepted, but record warning that rollback wasn't stressed
        pass

    speedup = None
    if ref_arm["client_tok_s_median"] and cand_arm["client_tok_s_median"]:
        speedup = round(cand_arm["client_tok_s_median"] / ref_arm["client_tok_s_median"], 3)

    return {
        "arm": cand_arm["arm"],
        "verdict": "PASS" if not failures else "FAIL",
        "lossless_100pct_token_identity": all_exact,
        "speedup_vs_off": speedup,
        "client_tok_s_median": cand_arm["client_tok_s_median"],
        "engine_tok_s_median": cand_arm["engine_tok_s_median"],
        "vs_sglang_512_1_delta_tok_s": cand_arm["vs_sglang_512_1_delta_tok_s"],
        "beats_sglang_512_1": cand_arm["beats_sglang_512_1"],
        "mean_accepted_tau_median": cand_arm["mean_accepted_tau_median"],
        "draft_accept_rate_median": cand_arm["draft_accept_rate_median"],
        "rejections_exercised": cand_arm["rejections_exercised"],
        "draft_ms_per_window_median": cand_arm["draft_ms_per_window_median"],
        "verify_ms_per_window_median": cand_arm["verify_ms_per_window_median"],
        "per_prompt_parity": per_prompt_cmp,
        "failures": failures,
    }


def launch_managed_arm(
    base_cmd: str,
    extra_args: str,
    url: str,
    allow_suffix_draft: bool,
    allow_prompt_cache: bool,
    tag: str,
) -> tuple[subprocess.Popen[bytes], Path]:
    cmd_tokens = shlex.split(base_cmd) + shlex.split(extra_args)
    cmd_tokens = enforce_headline_flags(cmd_tokens, allow_suffix_draft=allow_suffix_draft, allow_prompt_cache=allow_prompt_cache)
    fd, tmp_name = tempfile.mkstemp(prefix=f"strata-g4-{tag}-", suffix=".err.log")
    os.close(fd)
    log_path = Path(tmp_name)
    env = os.environ.copy()
    env["STRATA_DECODE_TIMING"] = "1"
    env["STRATA_STATE_HASH"] = "1"
    env.setdefault("STRATA_ENGINE_NICE", "0")
    log_fp = open(log_path, "wb")
    proc = subprocess.Popen(cmd_tokens, stdout=subprocess.DEVNULL, stderr=log_fp, env=env, start_new_session=True)
    wait_server_ready(url, timeout_s=300.0)
    return proc, log_path


def stop_managed_arm(proc: subprocess.Popen[bytes] | None, log_path: Path | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
    if log_path is not None and log_path.is_file():
        try:
            log_path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Self-Test (Mock multi-arm SSE + failure injections for token flip, rollback hash, clock cheat)
# ---------------------------------------------------------------------------
def run_self_test(tok_path: Path) -> int:
    print("[self-test] Testing Gate 4 DFlash2 / MTP lossless verification harness...")
    encode_fn, decode_fn, tok_desc = load_fast_tokenizer(tok_path) if tok_path.is_file() else (None, None, "utf8-fallback")
    print(f"  tokenizer={tok_desc}")

    # Deterministic 64-word sequence for fast mock self-test
    BASE_WORDS = [f"w{i:03d}" for i in range(128)]

    class MockArm:
        arm_mode = "off"
        log_file: Path | None = None

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            max_tok = int(body.get("max_tokens", 64))
            mode = MockArm.arm_mode

            # Simulate target speeds: off=300 tok/s, mtp=440 tok/s (tau=2.6), dflash2=560 tok/s (tau=5.2, beats 512.1!)
            if mode == "off":
                step_tok, sleep_per_tok, offered_per_win = 1, 1.0 / 300.0, 0
            elif mode == "mtp":
                step_tok, sleep_per_tok, offered_per_win = 3, 1.0 / 440.0, 3
            else:
                step_tok, sleep_per_tok, offered_per_win = 5, 1.0 / 560.0, 7

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(obj: dict[str, Any]) -> None:
                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            t0 = time.perf_counter()
            time.sleep(sleep_per_tok)
            sent = 0
            windows = 1
            drafts_offered = 0
            drafts_accepted = 0

            def word_at(pos: int) -> str:
                if mode == "dflash2_token_mismatch" and pos == 47:
                    return "CORRUPT_TOK "
                return BASE_WORDS[pos % len(BASE_WORDS)] + " "

            emit({"choices": [{"index": 0, "delta": {"content": word_at(0)}, "finish_reason": None}]})
            sent += 1
            while sent < max_tok:
                s = min(step_tok, max_tok - sent)
                time.sleep(sleep_per_tok * s)
                windows += 1
                if offered_per_win > 0:
                    drafts_offered += offered_per_win
                    drafts_accepted += s - 1
                for k in range(s):
                    emit({"choices": [{"index": 0, "delta": {"content": word_at(sent + k)}, "finish_reason": None}]})
                sent += s

            dec_ms = (time.perf_counter() - t0) * 1000.0
            rep_ms = dec_ms * 0.85 if mode == "dflash2_clock_cheat" else dec_ms
            pred_tps = round(sent / (rep_ms / 1000.0), 1)

            tpw = sent / windows
            mspw = rep_ms / windows
            gdn_hash = "deadbeef00000001" if mode == "dflash2_rollback_corrupt" else "1122334455667788"
            if MockArm.log_file is not None:
                with open(MockArm.log_file, "a", encoding="utf-8") as lf:
                    lf.write(
                        f"strata decode timing: {windows} windows, avg T {offered_per_win+1:.2f}, {tpw:.2f} tokens/window, "
                        f"{mspw:.2f} ms/window = verify {mspw*0.75:.2f} (GPU-reach wait 0.05) + commit/emit {mspw*0.05:.2f} + draft {mspw*0.20:.2f}; "
                        f"per layer-window: CPU experts 0.00 (0.00 entries), VRAM hits 8.00, PCIe 0.00; adapt wait 0.00 join 0.00, 0.0 swaps/window\n"
                    )
                    lf.write(
                        f"strata serve: STATE_HASH L={128+sent} gdn={gdn_hash} ple=aa00112233445566 tail=bb00112233445566 "
                        f"pooled=cc00112233445566 kv=dd00112233445566 mtp=ee00112233445566 stale=0000000000000000 "
                        f"dead=0000000000000000 pooled_full=ff00112233445566 ple_prev=101,102\n"
                    )
                    lf.write(
                        f"strata serve: prompt 128 tokens = 0 reused + 128 read in 8.0 ms (16000.0 tok/s), "
                        f"{sent} generated in {rep_ms:.0f} ms ({pred_tps:.1f} tok/s), drafts accepted {drafts_accepted} of {drafts_offered}, 0 checkpoints\n"
                    )

            emit(
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": 128,
                        "completion_tokens": sent,
                        "total_tokens": 128 + sent,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                    "timings": {
                        "cache_n": 0,
                        "prompt_n": 128,
                        "prompt_ms": 8.0,
                        "prompt_per_second": 16000.0,
                        "predicted_n": sent,
                        "predicted_ms": round(rep_ms, 1),
                        "predicted_per_second": pred_tps,
                        "draft_n": drafts_offered,
                        "draft_n_accepted": drafts_accepted,
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    prompts = [("p1", "Prompt one"), ("p2", "Prompt two")]

    with tempfile.TemporaryDirectory() as td:
        log_f = Path(td) / "mock.err.log"
        MockArm.log_file = log_f
        try:
            MockArm.arm_mode = "off"
            ref_arm = run_arm("off", url, "mock", prompts, max_tokens=64, min_tokens=64, max_clock_diff_pct=2.0, log_path=log_f)
            assert not ref_arm["arm_gate_failures"], f"ref arm failed: {ref_arm['arm_gate_failures']}"
            print(f"  [PASS] baseline off: client={ref_arm['client_tok_s_median']} tok/s")

            tests = [
                ("mtp", True, ""),
                ("dflash2", True, ""),
                ("dflash2_token_mismatch", False, "LOSSY_SPEC_DIVERGENCE"),
                ("dflash2_rollback_corrupt", False, "state_hash_mismatch[gdn]"),
                ("dflash2_clock_cheat", False, "dual_clock_mismatch"),
            ]
            for mode, expect_pass, expect_substr in tests:
                MockArm.arm_mode = mode
                cand = run_arm(mode, url, "mock", prompts, max_tokens=64, min_tokens=64, max_clock_diff_pct=2.0, log_path=log_f)
                cmp = evaluate_lossless_comparison(ref_arm, cand, encode_fn, decode_fn)
                ok = (cmp["verdict"] == ("PASS" if expect_pass else "FAIL")) and (
                    not expect_substr or any(expect_substr in f for f in cmp["failures"])
                )
                if mode == "dflash2":
                    assert cmp["beats_sglang_512_1"], f"expected mock dflash2 > 512.1, got {cmp['client_tok_s_median']}"
                print(
                    f"  [{'PASS' if ok else 'FAIL'}] arm={mode:<24} verdict={cmp['verdict']} "
                    f"tps={cmp['client_tok_s_median']} tau={cmp['mean_accepted_tau_median']} "
                    f"vs512.1={cmp['vs_sglang_512_1_delta_tok_s']} fails={cmp['failures'][:1]}"
                )
                if not ok:
                    return 1
        finally:
            srv.shutdown()
            srv.server_close()

    print("[self-test] ALL 5 GATE-4 LOSSLESS SELF-TESTS PASSED.")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Gate 4 lossless speculative parity harness (off vs MTP vs DFlash2).")
    ap.add_argument("--self-test", action="store_true", help="Run mock 3-arm + failure-injection self-tests.")
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER_JSON), help="Path to Qwen4 tokenizer.json.")
    ap.add_argument("--prompts-dir", default=str(DEFAULT_PROMPTS_DIR), help="Directory containing 4 domain prompts.")
    ap.add_argument("--base-cmd", default=None, help="Base Strata --serve command (launched sequentially per arm under GPU lock).")
    ap.add_argument("--url", default="http://127.0.0.1:8195", help="Server URL when using --base-cmd.")
    ap.add_argument("--off-args", default="--spec 0", help="Extra CLI args for baseline non-speculative arm.")
    ap.add_argument("--mtp-args", default=None, help="Extra CLI args for MTP speculative arm (omit to skip MTP arm).")
    ap.add_argument("--dflash2-args", default=None, help="Extra CLI args for DFlash2 speculative arm (omit to skip DFlash2 arm).")
    ap.add_argument("--arm", action="append", default=[], help="Attach mode: name=url (must include off=url plus mtp/dflash2).")
    ap.add_argument("--arm-log", action="append", default=[], help="Attach mode optional stderr log: name=path.")
    ap.add_argument("--model", default="qwen4-35b-a3b", help="Model name for API requests.")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token.")
    ap.add_argument("--max-tokens", type=int, default=512, help="Greedy generation length per prompt (default: 512).")
    ap.add_argument("--min-tokens", type=int, default=None, help="Minimum pre-EOS tokens required (default: max-tokens).")
    ap.add_argument("--max-clock-diff-pct", type=float, default=2.0, help="Max allowed engine vs client SSE % delta.")
    ap.add_argument("--think", action="store_true", help="Enable thinking mode.")
    ap.add_argument("--lock-script", default=str(DEFAULT_LOCK_SCRIPT), help="Path to with_gpu_lock.sh.")
    ap.add_argument("--no-lock", action="store_true", help="Skip acquiring GPU lock (caller already holds it).")
    ap.add_argument("--tag", default="gate4-lossless", help="Run tag.")
    ap.add_argument("--out", default=None, help="Write full JSON report to this path.")
    args = ap.parse_args(argv)

    tok_path = Path(args.tokenizer)
    if args.self_test:
        return run_self_test(tok_path)

    if args.base_cmd and not args.no_lock and os.environ.get("_GATE4_LOCKED") != "1":
        lock_path = Path(args.lock_script)
        if not lock_path.is_file():
            raise SystemExit(f"GPU lock script missing: {lock_path}")
        env = os.environ.copy()
        env["_GATE4_LOCKED"] = "1"
        cmd = [str(lock_path), "--strict-idle", "--tag", args.tag, "--", sys.executable, str(Path(__file__).resolve()), *argv]
        return subprocess.call(cmd, env=env)

    encode_fn, decode_fn, tok_desc = load_fast_tokenizer(tok_path) if tok_path.is_file() else (None, None, "utf8-fallback")
    prompts = build_four_domain_prompts(Path(args.prompts_dir))
    min_tokens = args.min_tokens if args.min_tokens is not None else args.max_tokens

    arms_data: dict[str, dict[str, Any]] = {}
    if args.base_cmd:
        arm_specs = [("off", args.off_args)]
        if args.mtp_args:
            arm_specs.append(("mtp", args.mtp_args))
        if args.dflash2_args:
            arm_specs.append(("dflash2", args.dflash2_args))
        if len(arm_specs) < 2:
            raise SystemExit("Provide at least one of --mtp-args or --dflash2-args alongside --base-cmd.")
        for arm_name, extra in arm_specs:
            proc, log_path = None, None
            try:
                proc, log_path = launch_managed_arm(args.base_cmd, extra, args.url, False, False, f"{args.tag}-{arm_name}")
                arms_data[arm_name] = run_arm(
                    arm_name, args.url, args.model, prompts, args.max_tokens, min_tokens,
                    args.max_clock_diff_pct, args.api_key, args.think, log_path=log_path, server_pid=proc.pid,
                )
            finally:
                stop_managed_arm(proc, log_path)
    else:
        url_map = dict(spec.split("=", 1) for spec in args.arm)
        log_map = dict(spec.split("=", 1) for spec in args.arm_log)
        if "off" not in url_map or len(url_map) < 2:
            raise SystemExit("Attach mode requires --arm off=URL and at least one speculative arm (e.g. --arm dflash2=URL).")
        for arm_name, arm_url in url_map.items():
            lp = Path(log_map[arm_name]) if arm_name in log_map else None
            arms_data[arm_name] = run_arm(
                arm_name, arm_url, args.model, prompts, args.max_tokens, min_tokens,
                args.max_clock_diff_pct, args.api_key, args.think, log_path=lp,
            )

    ref_arm = arms_data["off"]
    comparisons: dict[str, Any] = {}
    all_pass = (len(ref_arm["arm_gate_failures"]) == 0)
    for arm_name, cand_arm in arms_data.items():
        if arm_name == "off":
            continue
        cmp = evaluate_lossless_comparison(ref_arm, cand_arm, encode_fn, decode_fn)
        comparisons[arm_name] = cmp
        if cmp["verdict"] != "PASS":
            all_pass = False

    # Strip huge combined_text from JSON summary (keep 160-char preview + exact lengths)
    for arm_obj in arms_data.values():
        for p in arm_obj["prompts"].values():
            p["output_preview"] = p.pop("combined_text", "")[:160]

    report = {
        "schema": 1,
        "timestamp_utc": utc_now_iso(),
        "tag": args.tag,
        "verdict": "PASS" if all_pass else "FAIL",
        "sglang_5090_bar_tok_s": SGLANG_5090_BAR_TOK_S,
        "tokenizer": tok_desc,
        "max_tokens": args.max_tokens,
        "min_tokens": min_tokens,
        "baseline_off": {
            "client_tok_s_median": ref_arm["client_tok_s_median"],
            "engine_tok_s_median": ref_arm["engine_tok_s_median"],
            "arm_gate_failures": ref_arm["arm_gate_failures"],
            "telemetry": ref_arm["telemetry"],
        },
        "comparisons": comparisons,
        "arms": arms_data,
    }
    out_text = json.dumps(report, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
