#!/usr/bin/env python3
"""Managed Strata `serve.server` wrapper for `run_sglang_cookbook_comparison.py`.

Starts `/opt/hyperstrata/engine/build-master/strata` via Strata's OpenAI
`serve.server` with exact config/env controls (`drafting`, `parallel`/`--batch`,
`kv`, `max-context`, `STRATA_DECODE_TIMING=1`, `STRATA_ENGINE_NICE=0`), waits for
`/health`, executes `run_sglang_cookbook_comparison.py` in attach mode (`--url`,
`--server-log`, `--server-pid`), and cleanly tears down the server process group.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from phase3_sweep import (
    DEFAULT_EMBD,
    DEFAULT_EXE,
    DEFAULT_PLE,
    DEFAULT_PYTHON,
    DEFAULT_TOKENIZER_DIR,
    PACK_PRESETS,
    resolve_pack,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--pack", choices=sorted(PACK_PRESETS.keys()), default="q8dense")
    ap.add_argument("--drafting", choices=["off", "mtp", "dflash2", "auto"], default="dflash2")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--max-context", type=int, default=12288)
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--extra-args-json", default="[]")
    ap.add_argument("--extra-env-json", default="{}")
    ap.add_argument("--port", type=int, default=8197)
    ap.add_argument("--sections", default="peak,8k1k")
    ap.add_argument("--concurrencies", default="1,4,8,16,32")
    ap.add_argument("--peak-max-tokens", type=int, default=512)
    ap.add_argument("--s27-num-prompts", type=int, default=10)
    ap.add_argument("--s27-input-tokens", type=int, default=8192)
    ap.add_argument("--s27-output-tokens", type=int, default=1024)
    ap.add_argument("--conc-max-tokens", type=int, default=512)
    ap.add_argument("--long-ctx-json", default=None)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    pack_dir, native_gguf = resolve_pack(args.pack)
    extra_args = json.loads(args.extra_args_json)
    extra_env = json.loads(args.extra_env_json)

    base_args = [
        "--pack", pack_dir,
        "--native", native_gguf,
        "--ple-gguf", DEFAULT_PLE,
        "--ple-io", "ram",
        "--embd-gguf", DEFAULT_EMBD,
        "--expert-cache", "auto",
        "--prefill", "auto",
        "--max-context", str(args.max_context),
        "--kv", args.kv,
        "--prompt-cache", "0",
        "--suffix-draft", "0",
        "--lookup-chain", "0",
    ]
    if args.parallel > 1:
        base_args.extend(["--batch", str(args.parallel)])
    base_args.extend(extra_args)

    with tempfile.TemporaryDirectory(prefix=f"sglang_cmp_{args.label}_") as td:
        cfg_path = Path(td) / "strata.json"
        srv_log = Path(td) / "server.out.log"
        eng_log = Path(td) / "engine.err.log"

        cfg = {
            "exe": args.exe,
            "args": base_args,
            "drafting": args.drafting,
            "cwd": "/opt/hyperstrata/engine",
            "tokenizer": DEFAULT_TOKENIZER_DIR,
            "model_name": "qwen4-35b-a3b",
            "log": str(eng_log),
            "host": "127.0.0.1",
            "port": args.port,
        }
        if args.parallel > 1:
            cfg["parallel"] = args.parallel
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env["STRATA_ENGINE_NICE"] = "0"
        env["STRATA_DECODE_TIMING"] = "1"
        env["PYTHONPATH"] = "/opt/hyperstrata/engine/terminal"
        env.update(extra_env)

        sfp = open(srv_log, "wb")
        t0 = time.perf_counter()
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
                str(args.port),
                "--no-api-key",
            ],
            cwd="/opt/hyperstrata/engine/terminal",
            stdout=sfp,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        url = f"http://127.0.0.1:{args.port}"
        rc = 1
        try:
            deadline = time.monotonic() + 150.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    sfp.flush()
                    print("SERVER EXITED EARLY:\n", srv_log.read_text(errors="replace")[-1200:])
                    if eng_log.exists():
                        print("ENGINE LOG:\n", eng_log.read_text(errors="replace")[-1200:])
                    return 1
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2.0) as r:
                        if 200 <= r.status < 300:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.25)
            if not ready:
                print("SERVER HEALTH TIMEOUT")
                return 1
            print(f"[wrapper] Server ready in {time.perf_counter() - t0:.2f}s (pid={proc.pid}, parallel={args.parallel})")

            cmd = [
                sys.executable,
                str(SCRIPT_DIR / "run_sglang_cookbook_comparison.py"),
                "--label", args.label,
                "--url", url,
                "--model", "qwen4-35b-a3b",
                "--server-log", str(eng_log),
                "--server-pid", str(proc.pid),
                "--sections", args.sections,
                "--concurrencies", args.concurrencies,
                "--peak-max-tokens", str(args.peak_max_tokens),
                "--s27-num-prompts", str(args.s27_num_prompts),
                "--s27-input-tokens", str(args.s27_input_tokens),
                "--s27-output-tokens", str(args.s27_output_tokens),
                "--conc-max-tokens", str(args.conc_max_tokens),
                "--out-json", args.out_json,
                "--out-md", args.out_md,
            ]
            if args.long_ctx_json:
                cmd.extend(["--long-ctx-json", args.long_ctx_json])
            rc = subprocess.call(cmd)

            # Save a copy of the engine startup/tail log next to out_json
            eng_copy = Path(args.out_json).with_suffix(".engine.log")
            if eng_log.exists():
                eng_copy.write_text(eng_log.read_text(errors="replace"), encoding="utf-8")
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            sfp.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
