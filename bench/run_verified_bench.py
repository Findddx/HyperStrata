#!/usr/bin/env python3
"""Independent dual-clock SSE + engine timing + GPU/RAM telemetry benchmark verifier.

Enforces Verification Ledger Gates 1 & 2 (d:\\Desktop\\strata\\qwen4\\docs\\verification_ledger.md):
  - Single-GPU mutual exclusion via /opt/hyperstrata/bench/with_gpu_lock.sh (--strict-idle in managed mode)
  - Headline runs enforce --prompt-cache 0 --suffix-draft 0 --lookup-chain 0 (no prefix/suffix inflation)
  - Dual-clock verification: client SSE inter-token tok/s vs engine `timings.predicted_per_second` (<= 2.0% delta)
  - Engine `STRATA_DECODE_TIMING=1` log parsing & algebraic consistency check (<= 1.5% delta, no unaccepted drafts)
  - Pre-EOS real token floor (>= 512 short-ctx, >= 256 long-ctx; never post-EOS padding)
  - Background GPU (VRAM, SM clock, temp, power) + host RAM (RSS, system used) telemetry
  - Warmup + >= 3 measured repetitions reporting median, min, max, and per-category breakdown

Usage:
  # 1) Self-test (mock SSE server + failure injection, zero GPU needed):
  python3 run_verified_bench.py --self-test

  # 2) Managed server launch (automatically acquires GPU lock --strict-idle):
  python3 run_verified_bench.py \\
    --launch-cmd "/opt/hyperstrata/engine/strata --serve ... --port 8195" \\
    --url http://127.0.0.1:8195 --reps 3 --max-tokens 512 --out /opt/hyperstrata/logs/bench.json

  # 3) Attach to already-running server (caller holds GPU lock):
  python3 run_verified_bench.py --url http://127.0.0.1:8080 --server-log /tmp/strata.err \\
    --reps 3 --max-tokens 512 --out /opt/hyperstrata/logs/bench.json
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import http.server
import json
import math
import os
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPTS_DIR = SCRIPT_DIR / "prompts"
DEFAULT_LOCK_SCRIPT = Path("/opt/hyperstrata/bench/with_gpu_lock.sh")

DEFAULT_SHORT_PROMPTS = [
    ("code_synthesis", "code_synthesis.txt"),
    ("math_derivation", "math_derivation.txt"),
    ("tech_dialogue", "tech_dialogue.txt"),
]

# Regex matching Strata's generate.cpp STRATA_DECODE_TIMING=1 line (both non-pipeline & pipeline forms):
# "strata decode timing: 120 windows, avg T 4.00, 3.12 tokens/window, 11.45 ms/window = [adapt wait 0.00 + ]verify 8.20 ..."
RE_DECODE_TIMING = re.compile(
    r"strata decode timing:\s*(\d+)\s+windows,\s*avg T\s+([0-9.]+),\s*([0-9.]+)\s+tokens/window,\s*"
    r"([0-9.]+)\s+ms/window\s*=\s*(?:adapt wait\s+[0-9.]+\s*\+\s*)?verify\s+([0-9.]+).*?\+\s*commit/emit\s+([0-9.]+)\s*\+\s*draft\s+([0-9.]+)"
)
RE_SERVE_DONE = re.compile(
    r"strata serve: prompt\s+(\d+)\s+tokens\s*=\s*(\d+)\s+reused\s*\+\s*([0-9]+(?:\s+of\s+\d+)?)\s+read in\s+"
    r"([0-9.]+)\s+ms\s*\(([0-9.]+)\s+tok/s\),\s*(\d+)\s+generated in\s+([0-9.]+)\s+ms\s*\(([0-9.]+)\s+tok/s\),\s*"
    r"drafts accepted\s+(\d+)\s+of\s+(\d+)"
)


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def query_nvidia_smi() -> dict[str, Any] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 8:
            return None
        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "vram_used_mib": int(float(parts[2])),
            "vram_total_mib": int(float(parts[3])),
            "temp_c": int(float(parts[4])),
            "power_w": float(parts[5]),
            "sm_clock_mhz": int(float(parts[6])),
            "gpu_util_pct": int(float(parts[7])),
        }
    except Exception:
        return None


def read_linux_meminfo_gib() -> dict[str, float] | None:
    path = Path("/proc/meminfo")
    if not path.is_file():
        return None
    kv: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
        if m:
            kv[m.group(1)] = int(m.group(2))
    if "MemTotal" not in kv:
        return None
    total = kv["MemTotal"] / (1024.0 * 1024.0)
    avail = kv.get("MemAvailable", kv.get("MemFree", 0)) / (1024.0 * 1024.0)
    swap_total = kv.get("SwapTotal", 0) / (1024.0 * 1024.0)
    swap_free = kv.get("SwapFree", 0) / (1024.0 * 1024.0)
    return {
        "ram_total_gib": round(total, 3),
        "ram_used_gib": round(max(0.0, total - avail), 3),
        "swap_used_gib": round(max(0.0, swap_total - swap_free), 3),
    }


def read_process_tree_rss_gib(root_pid: int | None) -> float | None:
    if root_pid is None or not Path("/proc").is_dir():
        return None
    try:
        # Collect root_pid and all descendant PIDs via /proc/<pid>/stat
        children: dict[int, list[int]] = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat.rfind(")")
                if rparen == -1:
                    continue
                ppid = int(stat[rparen + 2 :].split()[1])
                children.setdefault(ppid, []).append(pid)
            except Exception:
                continue
        stack = [root_pid]
        visited: set[int] = set()
        total_kb = 0
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(children.get(cur, ()))
            try:
                status = Path(f"/proc/{cur}/status").read_text(encoding="utf-8", errors="ignore")
                m = re.search(r"^VmRSS:\s+(\d+)\s+kB", status, re.MULTILINE)
                if m:
                    total_kb += int(m.group(1))
            except Exception:
                continue
        return round(total_kb / (1024.0 * 1024.0), 4)
    except Exception:
        return None


class TelemetrySampler(threading.Thread):
    def __init__(self, server_pid: int | None = None, interval_s: float = 0.25):
        super().__init__(daemon=True)
        self.server_pid = server_pid
        self.interval_s = interval_s
        self._stop_evt = threading.Event()
        self.peak_vram_mib = 0
        self.peak_temp_c = 0
        self.peak_power_w = 0.0
        self.sm_clocks: list[int] = []
        self.peak_ram_used_gib = 0.0
        self.peak_swap_used_gib = 0.0
        self.peak_rss_gib = 0.0
        self.samples = 0

    def run(self) -> None:
        while not self._stop_evt.is_set():
            g = query_nvidia_smi()
            if g:
                self.peak_vram_mib = max(self.peak_vram_mib, g["vram_used_mib"])
                self.peak_temp_c = max(self.peak_temp_c, g["temp_c"])
                self.peak_power_w = max(self.peak_power_w, g["power_w"])
                self.sm_clocks.append(g["sm_clock_mhz"])
            m = read_linux_meminfo_gib()
            if m:
                self.peak_ram_used_gib = max(self.peak_ram_used_gib, m["ram_used_gib"])
                self.peak_swap_used_gib = max(self.peak_swap_used_gib, m["swap_used_gib"])
            rss = read_process_tree_rss_gib(self.server_pid)
            if rss is not None:
                self.peak_rss_gib = max(self.peak_rss_gib, rss)
            self.samples += 1
            self._stop_evt.wait(self.interval_s)

    def stop_and_summary(self) -> dict[str, Any]:
        self._stop_evt.set()
        self.join(timeout=2.0)
        return {
            "samples": self.samples,
            "peak_vram_mib": self.peak_vram_mib,
            "peak_temp_c": self.peak_temp_c,
            "peak_power_w": round(self.peak_power_w, 2),
            "median_sm_clock_mhz": int(statistics.median(self.sm_clocks)) if self.sm_clocks else None,
            "peak_ram_used_gib": round(self.peak_ram_used_gib, 3),
            "peak_swap_used_gib": round(self.peak_swap_used_gib, 3),
            "peak_server_rss_gib": round(self.peak_rss_gib, 4) if self.server_pid is not None else None,
        }


def parse_decode_timing_lines(log_text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    timing_rows = []
    for m in RE_DECODE_TIMING.finditer(log_text):
        timing_rows.append(
            {
                "windows": int(m.group(1)),
                "avg_T": float(m.group(2)),
                "tokens_per_window": float(m.group(3)),
                "ms_per_window": float(m.group(4)),
                "verify_ms_per_window": float(m.group(5)),
                "commit_ms_per_window": float(m.group(6)),
                "draft_ms_per_window": float(m.group(7)),
            }
        )
    done_rows = []
    for m in RE_SERVE_DONE.finditer(log_text):
        done_rows.append(
            {
                "prompt_tokens": int(m.group(1)),
                "reused_tokens": int(m.group(2)),
                "read_expr": m.group(3),
                "prompt_ms": float(m.group(4)),
                "prompt_tok_s": float(m.group(5)),
                "generated": int(m.group(6)),
                "decode_ms": float(m.group(7)),
                "decode_tok_s": float(m.group(8)),
                "drafts_accepted": int(m.group(9)),
                "drafts_offered": int(m.group(10)),
            }
        )
    return timing_rows, done_rows


def stream_chat_completion(
    url: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    api_key: str | None = None,
    enable_thinking: bool = False,
    timeout_s: float = 3600.0,
) -> dict[str, Any]:
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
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

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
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

    ttft_s = (t_first_tok - t_req_start) if t_first_tok is not None else None
    inter_tok_s = (t_last_tok - t_first_tok) if (t_first_tok is not None and t_last_tok is not None) else None
    # Client SSE inter-token rate spans tokens 2..N (N - 1 intervals after window-0 first token)
    client_tok_s = None
    if completion_tokens >= 2 and inter_tok_s is not None and inter_tok_s > 0:
        client_tok_s = (completion_tokens - 1) / inter_tok_s

    engine_tok_s = None
    engine_pred_n = None
    engine_pred_ms = None
    engine_prompt_tok_s = None
    draft_offered = None
    draft_accepted = None
    if timings:
        if timings.get("predicted_per_second") is not None:
            engine_tok_s = float(timings["predicted_per_second"])
        if timings.get("predicted_n") is not None:
            engine_pred_n = int(timings["predicted_n"])
        if timings.get("predicted_ms") is not None:
            engine_pred_ms = float(timings["predicted_ms"])
        if timings.get("prompt_per_second") is not None:
            engine_prompt_tok_s = float(timings["prompt_per_second"])
        if timings.get("draft_n") is not None:
            draft_offered = int(timings["draft_n"])
        if timings.get("draft_n_accepted") is not None:
            draft_accepted = int(timings["draft_n_accepted"])

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "non_empty_sse_chunks": non_empty_chunks,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
        "client_decode_span_s": round(inter_tok_s, 4) if inter_tok_s is not None else None,
        "total_wall_s": round(t_req_end - t_req_start, 4),
        "client_tok_s": round(client_tok_s, 2) if client_tok_s is not None else None,
        "engine_tok_s": round(engine_tok_s, 2) if engine_tok_s is not None else None,
        "engine_predicted_n": engine_pred_n,
        "engine_predicted_ms": engine_pred_ms,
        "engine_prompt_tok_s": engine_prompt_tok_s,
        "draft_offered": draft_offered,
        "draft_accepted": draft_accepted,
        "draft_accept_rate": (
            round(draft_accepted / draft_offered, 4) if (draft_offered and draft_accepted is not None) else None
        ),
        "output_chars": sum(len(s) for s in content_parts) + sum(len(s) for s in reasoning_parts),
        "output_preview": ("".join(content_parts) or "".join(reasoning_parts))[:160],
    }


def evaluate_trial_gates(
    trial: dict[str, Any],
    min_tokens: int,
    allow_cache: bool,
    max_clock_diff_pct: float = 2.0,
    timing_row: dict[str, Any] | None = None,
    done_row: dict[str, Any] | None = None,
) -> list[str]:
    failures: list[str] = []
    comp = trial["completion_tokens"]
    if comp < min_tokens:
        failures.append(f"early_eos_or_short_gen: completion_tokens={comp} < min_tokens={min_tokens} (finish={trial['finish_reason']})")
    if not allow_cache and trial["cached_tokens"] > 0:
        failures.append(f"prompt_cache_contamination: cached_tokens={trial['cached_tokens']} > 0 on cold run")
    if trial["non_empty_sse_chunks"] <= 1:
        failures.append(f"insufficient_sse_chunks: {trial['non_empty_sse_chunks']} (cannot verify inter-token streaming)")

    c_tps = trial["client_tok_s"]
    e_tps = trial["engine_tok_s"]
    if c_tps is None or c_tps <= 0:
        failures.append("missing_client_tok_s")
    if e_tps is None or e_tps <= 0:
        failures.append("missing_engine_tok_s")
    if c_tps and e_tps:
        rel_diff_pct = abs(e_tps - c_tps) / c_tps * 100.0
        trial["dual_clock_diff_pct"] = round(rel_diff_pct, 3)
        if rel_diff_pct > max_clock_diff_pct:
            failures.append(
                f"dual_clock_mismatch: engine={e_tps:.2f} vs client={c_tps:.2f} tok/s (diff={rel_diff_pct:.2f}% > {max_clock_diff_pct:.2f}%)"
            )

    if timing_row is not None:
        trial["decode_timing_log"] = timing_row
        w = timing_row["windows"]
        tpw = timing_row["tokens_per_window"]
        mspw = timing_row["ms_per_window"]
        if w <= 0 or mspw <= 0:
            failures.append(f"invalid_decode_timing_log: windows={w}, ms_per_window={mspw}")
        else:
            derived_tps = (tpw / (mspw / 1000.0))
            trial["timing_log_derived_tok_s"] = round(derived_tps, 2)
            if e_tps and abs(derived_tps - e_tps) / e_tps * 100.0 > 1.5:
                failures.append(
                    f"timing_log_algebra_mismatch: derived={derived_tps:.2f} vs engine={e_tps:.2f} tok/s (>1.5%)"
                )
            drafts_off = trial["draft_offered"]
            if drafts_off is None and done_row is not None:
                drafts_off = done_row["drafts_offered"]
            if drafts_off is not None:
                max_possible_tpw = 1.0 + (drafts_off / w) + 0.02  # 0.02 rounding margin on %.2f printout
                if tpw > max_possible_tpw:
                    failures.append(
                        f"unaccepted_drafts_counted: tokens/window={tpw:.2f} > 1 + drafts_offered/windows={max_possible_tpw:.2f}"
                    )
                if tpw < 0.98:
                    failures.append(f"impossible_tokens_per_window: {tpw:.2f} < 1.0")
    return failures


def wait_server_ready(url: str, timeout_s: float = 300.0, proc: subprocess.Popen[bytes] | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server process exited prematurely with code {proc.returncode}")
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(url.rstrip("/") + path, timeout=3.0) as r:
                    if 200 <= r.status < 300:
                        return
            except Exception as e:
                last_err = str(e)
        time.sleep(0.3)
    raise RuntimeError(f"Server at {url} did not become ready within {timeout_s}s (last error: {last_err})")


def enforce_headline_flags(cmd_tokens: list[str], allow_suffix_draft: bool, allow_prompt_cache: bool) -> list[str]:
    """Validate and enforce clean headline flags on a managed Strata launch command."""
    out = list(cmd_tokens)

    def ensure_opt(flag: str, value: str) -> None:
        if flag in out:
            idx = out.index(flag)
            if idx + 1 < len(out):
                if out[idx + 1] != value:
                    raise SystemExit(f"Headline gate violation: {flag} is set to {out[idx + 1]!r}, expected {value!r}")
        else:
            out.extend([flag, value])

    if not allow_prompt_cache:
        ensure_opt("--prompt-cache", "0")
    if not allow_suffix_draft:
        ensure_opt("--suffix-draft", "0")
        ensure_opt("--lookup-chain", "0")
    return out


# ---------------------------------------------------------------------------
# Self-Test Harness (Mock SSE server + failure injection, zero GPU needed)
# ---------------------------------------------------------------------------
def run_self_test() -> int:
    print("[self-test] Starting mock Strata SSE server & gate verification...")

    class MockState:
        mode = "honest"  # honest | cache_leak | clock_drift | early_eos | algebra_bad | draft_cheat
        log_lines: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/models"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            max_tok = int(body.get("max_tokens", 64))
            n_emit = 12 if MockState.mode == "early_eos" else max_tok
            # Target honest rate: 250 tok/s => 4ms/token; emit 2 tokens per window (8ms/window) after window 0 (1 tok)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            t_dec0 = time.perf_counter()
            time.sleep(0.004)  # window 0: 1st token
            sent = 0
            windows = 1
            drafts_offered = 0
            drafts_accepted = 0

            def send_evt(obj: dict[str, Any]) -> None:
                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            send_evt({"choices": [{"index": 0, "delta": {"content": "tok0 "}, "finish_reason": None}]})
            sent += 1
            while sent < n_emit:
                step = min(2, n_emit - sent)
                time.sleep(0.004 * step)
                windows += 1
                drafts_offered += 2
                drafts_accepted += step - 1
                for k in range(step):
                    send_evt({"choices": [{"index": 0, "delta": {"content": f"t{sent + k} "}, "finish_reason": None}]})
                sent += step

            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
            reported_decode_ms = decode_ms * 0.85 if MockState.mode == "clock_drift" else decode_ms
            pred_tps = round(sent / (reported_decode_ms / 1000.0), 1)
            cache_n = 128 if MockState.mode == "cache_leak" else 0
            finish = "stop" if MockState.mode == "early_eos" else "length"

            tpw = sent / windows
            mspw = reported_decode_ms / windows
            if MockState.mode == "algebra_bad":
                mspw *= 0.75
            if MockState.mode == "draft_cheat":
                tpw = 1.0 + (drafts_offered / windows) + 1.5
                mspw = tpw * 1000.0 / pred_tps

            MockState.log_lines.append(
                f"strata decode timing: {windows} windows, avg T 3.00, {tpw:.2f} tokens/window, "
                f"{mspw:.2f} ms/window = verify {mspw*0.7:.2f} (GPU-reach wait 0.10) + commit/emit {mspw*0.1:.2f} + draft {mspw*0.2:.2f}; "
                f"per layer-window: CPU experts 0.00 (0.00 entries), VRAM hits 8.00, PCIe 0.00; adapt wait 0.00 join 0.00, 0.0 swaps/window"
            )
            MockState.log_lines.append(
                f"strata serve: prompt 128 tokens = {cache_n} reused + {128-cache_n} read in 12.0 ms (10666.7 tok/s), "
                f"{sent} generated in {reported_decode_ms:.0f} ms ({pred_tps:.1f} tok/s), drafts accepted {drafts_accepted} of {drafts_offered}, 0 checkpoints"
            )

            send_evt(
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": 128,
                        "completion_tokens": sent,
                        "total_tokens": 128 + sent,
                        "prompt_tokens_details": {"cached_tokens": cache_n},
                    },
                    "timings": {
                        "cache_n": cache_n,
                        "prompt_n": 128 - cache_n,
                        "prompt_ms": 12.0,
                        "prompt_per_second": 10666.7,
                        "predicted_n": sent,
                        "predicted_ms": round(reported_decode_ms, 1),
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
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    url = f"http://127.0.0.1:{port}"
    try:
        cases = [
            ("honest", True, ""),
            ("cache_leak", False, "prompt_cache_contamination"),
            ("clock_drift", False, "dual_clock_mismatch"),
            ("early_eos", False, "early_eos_or_short_gen"),
            ("algebra_bad", False, "timing_log_algebra_mismatch"),
            ("draft_cheat", False, "unaccepted_drafts_counted"),
        ]
        for mode, expect_pass, expect_substr in cases:
            MockState.mode = mode
            MockState.log_lines.clear()
            tr = stream_chat_completion(url, "mock-qwen4", "hello", max_tokens=64, temperature=0.0)
            trows, drows = parse_decode_timing_lines("\n".join(MockState.log_lines))
            fails = evaluate_trial_gates(
                tr,
                min_tokens=64,
                allow_cache=False,
                max_clock_diff_pct=2.0,
                timing_row=trows[-1] if trows else None,
                done_row=drows[-1] if drows else None,
            )
            ok = (len(fails) == 0) == expect_pass and (not expect_substr or any(expect_substr in f for f in fails))
            status = "PASS" if ok else "FAIL"
            print(
                f"  [{status}] mode={mode:<12} client={tr['client_tok_s']} engine={tr['engine_tok_s']} "
                f"diff={tr.get('dual_clock_diff_pct')}% fails={fails}"
            )
            if not ok:
                return 1
    finally:
        srv.shutdown()
        srv.server_close()
    print("[self-test] ALL 6 GATE SELF-TESTS PASSED.")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Verified dual-clock Strata benchmark runner (Gates 1 & 2).")
    ap.add_argument("--self-test", action="store_true", help="Run mock SSE server + failure-injection self-tests.")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL.")
    ap.add_argument("--model", default="qwen4-35b-a3b", help="Model name field in OpenAI API request.")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token.")
    ap.add_argument("--launch-cmd", default=None, help="Optional Strata server command to launch under GPU lock.")
    ap.add_argument("--lock-script", default=str(DEFAULT_LOCK_SCRIPT), help="Path to with_gpu_lock.sh.")
    ap.add_argument("--no-lock", action="store_true", help="Skip wrapping --launch-cmd in with_gpu_lock.sh (caller holds lock).")
    ap.add_argument("--server-log", default=None, help="Existing server stderr log path (for attach mode STRATA_DECODE_TIMING parsing).")
    ap.add_argument("--server-pid", type=int, default=None, help="Existing server PID (for attach mode RSS telemetry).")
    ap.add_argument("--prompts-dir", default=str(DEFAULT_PROMPTS_DIR), help="Directory containing prompt .txt files.")
    ap.add_argument("--prompt-file", action="append", default=[], help="Explicit prompt file(s) (name=path or path). Overrides default short suite.")
    ap.add_argument("--max-tokens", type=int, default=512, help="Generation length per trial (default: 512 short-ctx; >=256 long-ctx).")
    ap.add_argument("--min-tokens", type=int, default=None, help="Minimum pre-EOS tokens required (default: min(max_tokens, 512)).")
    ap.add_argument("--reps", type=int, default=3, help="Measured repetitions per prompt after 1 warmup (default: 3).")
    ap.add_argument("--warmup", type=int, default=1, help="Warmup requests before measured reps (default: 1).")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    ap.add_argument("--think", action="store_true", help="Enable model thinking mode.")
    ap.add_argument("--allow-suffix-draft", action="store_true", help="Non-headline arm: permit --suffix-draft / --lookup-chain.")
    ap.add_argument("--allow-prompt-cache", action="store_true", help="Non-headline arm: permit cached prompt tokens > 0.")
    ap.add_argument("--no-unique-nonce", action="store_true", help="Do not prepend unique per-rep nonce (only safe if server resets slot state).")
    ap.add_argument("--max-clock-diff-pct", type=float, default=2.0, help="Max allowed % delta between engine and client SSE tok/s (default: 2.0).")
    ap.add_argument("--tag", default="verified-bench", help="Run tag for GPU lock and output metadata.")
    ap.add_argument("--out", default=None, help="Output JSON report path.")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    min_tokens = args.min_tokens if args.min_tokens is not None else min(args.max_tokens, 512)
    if min_tokens < 256:
        print(f"[warn] min_tokens={min_tokens} is below Verification Ledger floor (256); run will be marked non-headline.", file=sys.stderr)

    # Load prompts
    prompts: list[tuple[str, str]] = []
    if args.prompt_file:
        for spec in args.prompt_file:
            if "=" in spec:
                name, path_s = spec.split("=", 1)
            else:
                path_s = spec
                name = Path(path_s).stem
            prompts.append((name, Path(path_s).read_text(encoding="utf-8")))
    else:
        pdir = Path(args.prompts_dir)
        for name, fname in DEFAULT_SHORT_PROMPTS:
            prompts.append((name, (pdir / fname).read_text(encoding="utf-8")))

    headline_eligible = (
        not args.allow_suffix_draft
        and not args.allow_prompt_cache
        and min_tokens >= 256
    )

    # Managed launch under GPU lock if --launch-cmd given
    if args.launch_cmd and not args.no_lock and os.environ.get("_VERIFIED_BENCH_LOCKED") != "1":
        lock_path = Path(args.lock_script)
        if not lock_path.is_file():
            raise SystemExit(f"GPU lock script missing: {lock_path}")
        env = os.environ.copy()
        env["_VERIFIED_BENCH_LOCKED"] = "1"
        cmd = [str(lock_path), "--strict-idle", "--tag", args.tag, "--", sys.executable, str(Path(__file__).resolve()), *argv]
        return subprocess.call(cmd, env=env)

    proc: subprocess.Popen[bytes] | None = None
    tmp_log_path: Path | None = None
    log_path: Path | None = Path(args.server_log) if args.server_log else None
    server_pid: int | None = args.server_pid

    try:
        if args.launch_cmd:
            cmd_tokens = enforce_headline_flags(
                shlex.split(args.launch_cmd),
                allow_suffix_draft=args.allow_suffix_draft,
                allow_prompt_cache=args.allow_prompt_cache,
            )
            fd, tmp_name = tempfile.mkstemp(prefix=f"strata-bench-{args.tag}-", suffix=".err.log")
            os.close(fd)
            tmp_log_path = Path(tmp_name)
            log_path = tmp_log_path
            srv_env = os.environ.copy()
            srv_env["STRATA_DECODE_TIMING"] = "1"
            srv_env.setdefault("STRATA_ENGINE_NICE", "0")
            log_fp = open(tmp_log_path, "wb")
            proc = subprocess.Popen(cmd_tokens, stdout=subprocess.DEVNULL, stderr=log_fp, env=srv_env, start_new_session=True)
            server_pid = proc.pid
            wait_server_ready(args.url, timeout_s=300.0)

        gpu_pre = query_nvidia_smi()
        mem_pre = read_linux_meminfo_gib()
        sampler = TelemetrySampler(server_pid=server_pid, interval_s=0.25)
        sampler.start()

        # Warmup
        for w in range(args.warmup):
            w_prompt = f"[Warmup-{w}-{uuid.uuid4().hex[:8]}]\n" + prompts[0][1]
            _ = stream_chat_completion(
                args.url, args.model, w_prompt, max_tokens=min(64, args.max_tokens),
                temperature=args.temperature, api_key=args.api_key, enable_thinking=args.think,
            )

        results_by_prompt: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in prompts}
        all_failures: list[str] = []

        for rep in range(args.reps):
            # Alternate prompt order across repetitions to mitigate thermal drift bias
            ordered = prompts if (rep % 2 == 0) else list(reversed(prompts))
            for name, raw_text in ordered:
                log_offset = log_path.stat().st_size if (log_path and log_path.is_file()) else 0
                if args.no_unique_nonce:
                    prompt_text = raw_text
                else:
                    prompt_text = f"[Bench-Rep: {name}-r{rep}-{uuid.uuid4().hex[:8]}]\n\n{raw_text}"

                tr = stream_chat_completion(
                    args.url,
                    args.model,
                    prompt_text,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    api_key=args.api_key,
                    enable_thinking=args.think,
                )
                tr["prompt_id"] = name
                tr["rep"] = rep

                timing_row = None
                done_row = None
                if log_path and log_path.is_file():
                    time.sleep(0.05)  # allow stderr flush
                    with open(log_path, "rb") as lf:
                        lf.seek(log_offset)
                        delta_log = lf.read().decode("utf-8", errors="replace")
                    trows, drows = parse_decode_timing_lines(delta_log)
                    if trows:
                        timing_row = trows[-1]
                    if drows:
                        done_row = drows[-1]

                fails = evaluate_trial_gates(
                    tr,
                    min_tokens=min_tokens,
                    allow_cache=args.allow_prompt_cache,
                    max_clock_diff_pct=args.max_clock_diff_pct,
                    timing_row=timing_row,
                    done_row=done_row,
                )
                tr["gate_failures"] = fails
                tr["verdict"] = "PASS" if not fails else "FAIL"
                for f in fails:
                    all_failures.append(f"{name}[r{rep}]: {f}")
                results_by_prompt[name].append(tr)

        telemetry = sampler.stop_and_summary()
        gpu_post = query_nvidia_smi()

        # Aggregate per-category and global medians
        summary_by_prompt: dict[str, Any] = {}
        all_client_tps: list[float] = []
        all_engine_tps: list[float] = []
        for name, rows in results_by_prompt.items():
            ctps = [r["client_tok_s"] for r in rows if r["client_tok_s"] is not None]
            etps = [r["engine_tok_s"] for r in rows if r["engine_tok_s"] is not None]
            all_client_tps.extend(ctps)
            all_engine_tps.extend(etps)
            summary_by_prompt[name] = {
                "reps": len(rows),
                "pass_reps": sum(1 for r in rows if r["verdict"] == "PASS"),
                "client_tok_s_median": round(statistics.median(ctps), 2) if ctps else None,
                "client_tok_s_min": round(min(ctps), 2) if ctps else None,
                "client_tok_s_max": round(max(ctps), 2) if ctps else None,
                "engine_tok_s_median": round(statistics.median(etps), 2) if etps else None,
                "prompt_tokens_median": int(statistics.median([r["prompt_tokens"] for r in rows])) if rows else None,
                "completion_tokens_min": min(r["completion_tokens"] for r in rows) if rows else None,
                "draft_accept_rate_median": (
                    round(statistics.median([r["draft_accept_rate"] for r in rows if r["draft_accept_rate"] is not None]), 4)
                    if any(r["draft_accept_rate"] is not None for r in rows)
                    else None
                ),
            }

        overall_verdict = "PASS" if not all_failures else "FAIL"
        report = {
            "schema": 1,
            "timestamp_utc": utc_now_iso(),
            "tag": args.tag,
            "verdict": overall_verdict,
            "headline_eligible": headline_eligible,
            "config": {
                "url": args.url,
                "model": args.model,
                "launch_cmd": args.launch_cmd,
                "max_tokens": args.max_tokens,
                "min_tokens": min_tokens,
                "reps": args.reps,
                "warmup": args.warmup,
                "temperature": args.temperature,
                "enable_thinking": args.think,
                "allow_suffix_draft": args.allow_suffix_draft,
                "allow_prompt_cache": args.allow_prompt_cache,
                "max_clock_diff_pct": args.max_clock_diff_pct,
            },
            "hardware": {
                "gpu_pre": gpu_pre,
                "gpu_post": gpu_post,
                "mem_pre": mem_pre,
                "telemetry": telemetry,
            },
            "overall": {
                "client_tok_s_median": round(statistics.median(all_client_tps), 2) if all_client_tps else None,
                "engine_tok_s_median": round(statistics.median(all_engine_tps), 2) if all_engine_tps else None,
                "client_tok_s_min": round(min(all_client_tps), 2) if all_client_tps else None,
                "client_tok_s_max": round(max(all_client_tps), 2) if all_client_tps else None,
                "total_trials": sum(len(v) for v in results_by_prompt.values()),
                "total_failures": len(all_failures),
            },
            "by_prompt": summary_by_prompt,
            "failures": all_failures,
            "trials": results_by_prompt,
        }

        out_json = json.dumps(report, indent=2)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(out_json + "\n", encoding="utf-8")
        print(out_json)
        return 0 if overall_verdict == "PASS" else 1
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
        if tmp_log_path is not None and tmp_log_path.is_file():
            try:
                tmp_log_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
