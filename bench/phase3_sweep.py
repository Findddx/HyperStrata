#!/usr/bin/env python3
"""Phase 3 Master Sweep & Audit Runner for Qwen4-35B-A3B on RTX 5090 D.

Launches `/opt/hyperstrata/engine/build-master/strata` via Strata's
OpenAI-compatible `serve.server`, enforcing Verification Ledger Gates 1, 2, 4:
  - Headline invariants: --prompt-cache 0, --suffix-draft 0, --lookup-chain 0, STRATA_ENGINE_NICE=0
  - Dual-clock SSE streaming vs engine timings (<= 2.0% delta)
  - Full STRATA_DECODE_TIMING=1 algebra & breakdown (tau, verify_ms, commit_ms, draft_ms)
  - Optional STRATA_VERIFY_PROFILE=1 GPU stage breakdown
  - Verifies `all_resident_ = true` ("100% VRAM resident: zero-doorbell graph")
  - Exact Qwen4 token-ID capture for deterministic pairwise equality audits
  - GPU & host RAM telemetry via TelemetrySampler
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from gen_niah_haystack import DEFAULT_TOKENIZER_JSON, load_fast_tokenizer
from run_verified_bench import (
    DEFAULT_PROMPTS_DIR,
    TelemetrySampler,
    evaluate_trial_gates,
    parse_decode_timing_lines,
)
from verify_dflash2_mtp_lossless import (
    build_four_domain_prompts,
    parse_state_hashes,
    stream_and_capture_text,
)
from run_sglang_cookbook_comparison import SHAREGPT_STYLE_PROMPTS

HYPERSTRATA_ROOT = os.environ.get("HYPERSTRATA_ROOT", "/opt/hyperstrata")
DEFAULT_EXE = os.environ.get("HYPERSTRATA_EXE", f"{HYPERSTRATA_ROOT}/engine/build-master/strata")
DEFAULT_PYTHON = os.environ.get("PYTHON_BIN", sys.executable)
DEFAULT_PLE = f"{HYPERSTRATA_ROOT}/models/packs/ple-fp8.gguf"
DEFAULT_EMBD = f"{HYPERSTRATA_ROOT}/models/packs/token-embd-bf16.gguf"
DEFAULT_TOKENIZER_DIR = f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q8dense/pack/tokenizer"

PACK_PRESETS: dict[str, tuple[str, str]] = {
    "q8dense": (
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q8dense/pack",
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q8dense/qwen4-35b-a3b-nvfp4-q8dense.gguf",
    ),
    "q8dense_sm12": (
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q8dense_sm12/pack",
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q8dense/qwen4-35b-a3b-nvfp4-q8dense.gguf",
    ),
    "q6dense": (
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense/pack",
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense/qwen4-35b-a3b-nvfp4-q6dense.gguf",
    ),
    "q6dense_sm12": (
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense_sm12/pack",
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense/qwen4-35b-a3b-nvfp4-q6dense.gguf",
    ),
    "q4kdense": (
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q4kdense/pack",
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q4kdense/qwen4-35b-a3b-nvfp4-q4kdense.gguf",
    ),
    "q4kdense_sm12": (
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q4kdense_sm12/pack",
        f"{HYPERSTRATA_ROOT}/models/packs/nvfp4_q4kdense_sm12/qwen4-35b-a3b-nvfp4-q4kdense.gguf",
    ),
}


def resolve_pack(pack_key: str) -> tuple[str, str]:
    pack_dir, native_gguf = PACK_PRESETS[pack_key]
    # If the sm12 dir carries its own gguf, prefer it; otherwise fall back to companion dense gguf.
    sm12_candidate = Path(pack_dir).parent
    ggufs = sorted(sm12_candidate.glob("*.gguf"))
    if ggufs:
        native_gguf = str(ggufs[0])
    return pack_dir, native_gguf


def build_prompt_list(suite: str) -> list[tuple[str, str]]:
    four = build_four_domain_prompts(DEFAULT_PROMPTS_DIR)
    if suite == "quick2":
        return four[:2]
    if suite == "four":
        return four
    if suite == "sharegpt4":
        return [(f"sharegpt_{i}", p) for i, p in enumerate(SHAREGPT_STYLE_PROMPTS[:4])]
    raise ValueError(f"Unknown suite: {suite}")


def stream_sse_with_temp(
    url: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    seed: int = 42,
) -> dict[str, Any]:
    if temperature == 0.0:
        return stream_and_capture_text(
            url=url,
            model=model,
            prompt_text=prompt_text,
            max_tokens=max_tokens,
            enable_thinking=False,
        )
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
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
    combined_text = (f"<think>{''.join(reasoning_parts)}</think>" if reasoning_parts else "") + "".join(content_parts)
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


def run_arm(
    *,
    label: str,
    exe: str,
    pack_key: str,
    extra_args: list[str],
    extra_env: dict[str, str],
    suite: str,
    max_tokens: int,
    temperature: float,
    port: int,
    max_context: int,
    kv_type: str,
    prompt_cache: int,
    state_hash: bool,
    verify_profile: bool,
    expert_cache: str,
    expert_profile: str | None,
    drafting_mode: str,
) -> dict[str, Any]:
    encode_fn, _, _ = load_fast_tokenizer(DEFAULT_TOKENIZER_JSON)
    pack_dir, native_gguf = resolve_pack(pack_key)
    prompts = build_prompt_list(suite)

    base_args = [
        "--pack", pack_dir,
        "--native", native_gguf,
        "--ple-gguf", DEFAULT_PLE,
        "--ple-io", "ram",
        "--embd-gguf", DEFAULT_EMBD,
        "--expert-cache", expert_cache,
        "--prefill", "auto",
        "--max-context", str(max_context),
        "--kv", kv_type,
        "--prompt-cache", str(prompt_cache),
        "--suffix-draft", "0",
        "--lookup-chain", "0",
    ]
    if expert_profile:
        base_args.extend(["--expert-profile", expert_profile])
    base_args.extend(extra_args)

    with tempfile.TemporaryDirectory(prefix=f"strata_{label}_") as td:
        cfg_path = Path(td) / "strata.json"
        srv_log_path = Path(td) / "server.out.log"
        eng_log_path = Path(td) / "engine.err.log"

        cfg = {
            "exe": exe,
            "args": base_args,
            "drafting": drafting_mode,
            "cwd": f"{HYPERSTRATA_ROOT}/engine",
            "tokenizer": DEFAULT_TOKENIZER_DIR,
            "model_name": "qwen4-35b-a3b",
            "log": str(eng_log_path),
            "host": "127.0.0.1",
            "port": port,
        }
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env["STRATA_ENGINE_NICE"] = "0"
        env["STRATA_DECODE_TIMING"] = "1"
        env["PYTHONPATH"] = f"{HYPERSTRATA_ROOT}/engine/terminal"
        if state_hash:
            env["STRATA_STATE_HASH"] = "1"
        if verify_profile:
            env["STRATA_VERIFY_PROFILE"] = "1"
        env.update(extra_env)

        srv_fp = open(srv_log_path, "wb")
        t_load0 = time.perf_counter()
        proc = subprocess.Popen(
            [
                DEFAULT_PYTHON,
                "-m",
                "serve.server",
                "--engine",
                "strata",
                "--config",
                str(cfg_path),
                "--port",
                str(port),
                "--no-api-key",
            ],
            cwd=f"{HYPERSTRATA_ROOT}/engine/terminal",
            stdout=srv_fp,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        url = f"http://127.0.0.1:{port}"
        sampler = TelemetrySampler(server_pid=proc.pid, interval_s=0.2)
        sampler.start()
        load_s = 0.0
        trials: dict[str, Any] = {}
        error: str | None = None
        try:
            deadline = time.monotonic() + 120.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited early rc={proc.returncode}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2.0) as r:
                        if 200 <= r.status < 300:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.25)
            if not ready:
                raise RuntimeError("server /health timeout after 120s")
            load_s = time.perf_counter() - t_load0

            for name, prompt_text in prompts:
                log_before = eng_log_path.stat().st_size if eng_log_path.is_file() else 0
                trial = stream_sse_with_temp(
                    url=url,
                    model="qwen4-35b-a3b",
                    prompt_text=prompt_text,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=42,
                )
                time.sleep(0.15)
                eng_delta = ""
                if eng_log_path.is_file():
                    with open(eng_log_path, "rb") as f:
                        f.seek(log_before)
                        eng_delta = f.read().decode("utf-8", errors="replace")

                timing_rows, done_rows = parse_decode_timing_lines(eng_delta)
                timing_row = timing_rows[-1] if timing_rows else None
                done_row = done_rows[-1] if done_rows else None
                sh_rows = parse_state_hashes(eng_delta)

                gpu_stage_lines = [
                    ln.strip()
                    for ln in eng_delta.splitlines()
                    if "strata decode GPU stages" in ln
                ]
                nonfinite_hits = [
                    ln.strip()
                    for ln in eng_delta.splitlines()
                    if re.search(r"nonfinite|nan\b|inf\b", ln, re.I)
                    and "nonfinite=0" not in ln.lower()
                    and "0 nonfinite" not in ln.lower()
                ]

                gate_failures = evaluate_trial_gates(
                    trial,
                    min_tokens=min(max_tokens, 256),
                    allow_cache=(prompt_cache > 0),
                    timing_row=timing_row,
                    done_row=done_row,
                )
                combined_text = trial["combined_text"]
                tok_ids = encode_fn(combined_text)
                c_tps = trial["client_tok_s"] or 0.0
                ttft = trial["ttft_s"] or 0.0
                trials[name] = {
                    "prompt_tokens": trial["prompt_tokens"],
                    "cached_tokens": trial["cached_tokens"],
                    "completion_tokens": trial["completion_tokens"],
                    "finish_reason": trial["finish_reason"],
                    "ttft_s": round(ttft, 4),
                    "prefill_tok_s": round(trial["prompt_tokens"] / ttft, 1) if ttft > 0 else 0.0,
                    "client_decode_tok_s": round(c_tps, 2),
                    "engine_decode_tok_s": trial["engine_tok_s"],
                    "clock_diff_pct": trial.get("dual_clock_diff_pct"),
                    "draft_offered": trial.get("draft_offered"),
                    "draft_accepted": trial.get("draft_accepted"),
                    "draft_accept_rate": trial.get("draft_accept_rate"),
                    "gate_pass": len(gate_failures) == 0,
                    "gate_failures": gate_failures,
                    "timing_row": timing_row,
                    "done_row": done_row,
                    "state_hashes": sh_rows,
                    "gpu_stage_lines": gpu_stage_lines,
                    "nonfinite_hits": nonfinite_hits,
                    "token_ids": tok_ids,
                    "text_head": combined_text[:220],
                    "text_tail": combined_text[-160:],
                }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            telemetry = sampler.stop_and_summary()
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            srv_fp.close()
            eng_full = eng_log_path.read_text(encoding="utf-8", errors="replace") if eng_log_path.is_file() else ""
            srv_full = srv_log_path.read_text(encoding="utf-8", errors="replace") if srv_log_path.is_file() else ""

    all_resident_flag = (
        "(100% VRAM resident: zero-doorbell graph)" in eng_full
        or "all_resident=1" in eng_full
    )
    interesting_lines = [
        ln.strip()
        for ln in eng_full.splitlines()
        if any(
            k in ln.lower()
            for k in (
                "resident",
                "expert cache",
                "dflash",
                "mtp",
                "kv ",
                "sm120",
                "sm12",
                "w4a4",
                "nvfp4",
                "graph",
                "error",
                "warn",
                "fail",
                "abort",
                "auto-pop",
                "hnorm",
            )
        )
    ][:50]

    tok_rates = [t["client_decode_tok_s"] for t in trials.values() if t["client_decode_tok_s"] > 0]
    taus = [
        t["timing_row"]["tokens_per_window"]
        for t in trials.values()
        if t.get("timing_row") is not None
    ]
    ms_wins = [
        t["timing_row"]["ms_per_window"]
        for t in trials.values()
        if t.get("timing_row") is not None
    ]

    return {
        "label": label,
        "exe": exe,
        "pack_key": pack_key,
        "pack_dir": pack_dir,
        "native_gguf": native_gguf,
        "extra_args": extra_args,
        "extra_env": extra_env,
        "suite": suite,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "max_context": max_context,
        "kv_type": kv_type,
        "prompt_cache": prompt_cache,
        "load_s": round(load_s, 3),
        "all_resident_verified": all_resident_flag,
        "telemetry": telemetry,
        "mean_client_tok_s": round(statistics.mean(tok_rates), 2) if tok_rates else 0.0,
        "median_client_tok_s": round(statistics.median(tok_rates), 2) if tok_rates else 0.0,
        "mean_tau": round(statistics.mean(taus), 3) if taus else None,
        "mean_ms_per_window": round(statistics.mean(ms_wins), 3) if ms_wins else None,
        "all_gates_pass": (error is None) and bool(trials) and all(t["gate_pass"] for t in trials.values()),
        "error": error,
        "trials": trials,
        "startup_highlights": interesting_lines,
        "server_log_tail": srv_full[-1200:],
        "engine_log_tail": eng_full[-2000:],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--pack", choices=sorted(PACK_PRESETS.keys()), default="q8dense_sm12")
    ap.add_argument("--extra-args-json", default="[]")
    ap.add_argument("--extra-env-json", default="{}")
    ap.add_argument("--suite", choices=["quick2", "four", "sharegpt4"], default="quick2")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--port", type=int, default=8194)
    ap.add_argument("--max-context", type=int, default=8192)
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--prompt-cache", type=int, default=0)
    ap.add_argument("--state-hash", action="store_true")
    ap.add_argument("--verify-profile", action="store_true")
    ap.add_argument("--expert-cache", default="auto")
    ap.add_argument("--expert-profile", default=None)
    ap.add_argument("--drafting", choices=["off", "mtp", "dflash2", "auto"], default="off")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = run_arm(
        label=args.label,
        exe=args.exe,
        pack_key=args.pack,
        extra_args=json.loads(args.extra_args_json),
        extra_env=json.loads(args.extra_env_json),
        suite=args.suite,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        port=args.port,
        max_context=args.max_context,
        kv_type=args.kv,
        prompt_cache=args.prompt_cache,
        state_hash=args.state_hash,
        verify_profile=args.verify_profile,
        expert_cache=args.expert_cache,
        expert_profile=args.expert_profile,
        drafting_mode=args.drafting,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(
        f"[{res['label']}] err={res['error']} all_res={res['all_resident_verified']} "
        f"gates={res['all_gates_pass']} load={res['load_s']:.2f}s "
        f"mean={res['mean_client_tok_s']:.2f} tok/s tau={res['mean_tau']} "
        f"ms/win={res['mean_ms_per_window']} vram={res['telemetry']['peak_vram_mib']} MiB "
        f"({res['telemetry']['peak_vram_mib']/1024:.2f} GiB) ram={res['telemetry']['peak_ram_used_gib']:.2f} GiB"
    )
    for name, tr in res["trials"].items():
        row = tr.get("timing_row") or {}
        fr = str(tr.get("finish_reason") or "None")
        print(
            f"  - {name:16s} tok={tr['completion_tokens']:4d} ({fr:6s}) "
            f"cli={tr['client_decode_tok_s']:6.2f} eng={tr['engine_decode_tok_s']} "
            f"diff={tr['clock_diff_pct']}% ttft={tr['ttft_s']:.3f}s ({tr['prefill_tok_s']:.0f} t/s) "
            f"tau={row.get('tokens_per_window')} win={row.get('ms_per_window')}ms "
            f"(ver={row.get('verify_ms_per_window')} cmt={row.get('commit_ms_per_window')} drf={row.get('draft_ms_per_window')}) "
            f"gate={tr['gate_pass']} fails={tr['gate_failures']}"
        )
        for gl in tr.get("gpu_stage_lines", []):
            print(f"    GPU: {gl}")
    if res["error"]:
        print("  --- SERVER TAIL ---")
        print(res["server_log_tail"][-600:])
        print("  --- ENGINE TAIL ---")
        print(res["engine_log_tail"][-800:])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
