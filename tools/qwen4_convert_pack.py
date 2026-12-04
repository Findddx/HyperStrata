#!/usr/bin/env python3
"""terminal/tools/qwen4_convert_pack.py - One-command Qwen4-35B-A3B -> Strata pack pipeline.

Supports:
  1. RadixArk/Qwen4-35B-A3B-NVFP4 (ModelOpt NVFP4 experts + BF16 dense/MTP + FP8 PLE):
       python terminal/tools/qwen4_convert_pack.py \
         --model /opt/hyperstrata/models/Qwen4-35B-A3B-NVFP4 \
         --out-dir /opt/hyperstrata/models/packs/qwen4-nvfp4 \
         --dense-type q8_0 --mtp-experts q4_0
  2. Official Qwen/Qwen4-35B-A3B (BF16) or Qwen/Qwen4-35B-A3B-FP8:
       python terminal/tools/qwen4_convert_pack.py \
         --model /opt/hyperstrata/models/Qwen4-35B-A3B-FP8 \
         --out-dir /opt/hyperstrata/models/packs/qwen4-fp8-to-nvfp4 \
         --expert-type nvfp4 --dense-type q8_0 --mtp-experts q4_0

Steps selectable via --steps trunk,pack,ple,mtp (default: all).
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_step(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("[qwen4_convert_pack] +", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        raise SystemExit(f"command failed (exit {rc}): {' '.join(cmd)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HuggingFace checkpoint directory (with model.safetensors.index.json)")
    ap.add_argument("--out-dir", required=True, help="Output directory on NVMe for GGUFs and Strata pack/")
    ap.add_argument("--expert-type", choices=["keep", "nvfp4", "q8_0"], default="keep",
                    help="keep ModelOpt NVFP4, or quantize BF16/FP8 experts to NVFP4")
    ap.add_argument("--dense-type", choices=["q8_0", "q6_k"], default="q8_0",
                    help="quantize 2-D dense trunk projections + lm_head to Q8_0 (enables vhead_bitplane!) or Q6_K")
    ap.add_argument("--ple-dtype", choices=["auto", "fp8", "bf16"], default="auto")
    ap.add_argument("--mtp-experts", choices=["q2_0", "q4_0", "iq4_nl", "q8_0"], default="q4_0")
    ap.add_argument("--steps", default="trunk,pack,ple,mtp",
                    help="comma-separated subset of {trunk,pack,ple,mtp}")
    a = ap.parse_args()

    model = Path(a.model).resolve()
    out_dir = Path(a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = {s.strip() for s in a.steps.split(",") if s.strip()}
    py = sys.executable

    trunk_gguf = out_dir / "qwen4-35b-a3b-trunk.gguf"
    pack_dir = out_dir / "pack"
    ple_gguf = out_dir / "qwen4-35b-a3b-ple.gguf"
    mtp_gguf = out_dir / f"mtp-{a.mtp_experts}.gguf"
    mtp_rt_dir = out_dir / f"mtp-rt-{a.mtp_experts}"

    env = os.environ.copy()
    env.setdefault("TMPDIR", str(out_dir))

    if "ple" in steps:
        run_step([py, str(HERE / "ple_fp8_pack.py"), "--model", str(model), "--out", str(ple_gguf), "--dtype", a.ple_dtype], env)

    if "trunk" in steps:
        run_step([py, str(HERE / "nvfp4_convert.py"), "--model", str(model), "--outfile", str(trunk_gguf),
                  "--expert-type", a.expert_type, "--dense-type", a.dense_type], env)

    if "pack" in steps:
        run_step([py, str(HERE / "iq_pack.py"), "--gguf", str(trunk_gguf), "--out", str(pack_dir),
                  "--experts-bin", "--compat-bf16"], env)

    if "mtp" in steps:
        run_step([py, str(HERE / "mtp_pack.py"), "--src", str(model), "--experts", a.mtp_experts, "--out", str(mtp_gguf)], env)
        run_step([py, str(HERE / "mtp_rt.py"), "--gguf", str(mtp_gguf), "--out", str(mtp_rt_dir)], env)

    print(f"[qwen4_convert_pack] Completed requested steps ({sorted(steps)}) in {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
