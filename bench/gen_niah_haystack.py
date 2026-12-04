#!/usr/bin/env python3
"""Exact-token non-cyclic haystack & 3x3 NIAH builder for Qwen4-35B-A3B (128K / 256K / 1M).

Run with python3 (has fast Rust `tokenizers` + `transformers 5.21.1`).

Key guarantees (Verification Ledger Gate 5):
  1. Exact token budgeting verified by full round-trip encoding with the real Qwen4 tokenizer
     (`/opt/hyperstrata/models/Qwen4-35B-A3B-BF16-meta/tokenizer-compat/tokenizer.json`).
  2. Guaranteed non-cyclic unique multi-domain haystack (zero verbatim chunk repetition; audited via
     rolling 32-token window hash uniqueness so suffix-drafting cannot cheat and positions stay distinct).
  3. Fresh randomized composite passkeys (never in pretraining corpora) injected at exact 5%, 50%, 95%
     token depths across 128K (131,072), 256K (262,144), and native 1M (1,048,576 - gen_margin).
  4. Supports both NIAH recall prompts (`--mode niah`) and long-context steady-state synthesis prompts
     (`--mode synthesis`, appending `prompts/long_synthesis_query.txt` for >=256 pre-EOS decode tok/s).

Usage:
  # Build full 3x3 NIAH matrix (128k, 256k, 1m x 5%, 50%, 95%) + synthesis prompts:
  python3 gen_niah_haystack.py \\
      --tiers 128k,256k,1m --depths 5,50,95 --mode both --out-dir /opt/hyperstrata/cache/niah_v1

  # Fast self-test (tests exact token calibration, 0 duplicate 32-tok windows, 5/50/95 depth accuracy):
  python3 gen_niah_haystack.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TOKENIZER_JSON = Path(
    "/opt/hyperstrata/models/Qwen4-35B-A3B-BF16-meta/tokenizer-compat/tokenizer.json"
)
DEFAULT_SYNTHESIS_QUERY = SCRIPT_DIR / "prompts" / "long_synthesis_query.txt"

TIER_SIZES = {
    "4k": 4096,
    "16k": 16384,
    "32k": 32768,
    "128k": 131072,
    "256k": 262144,
    "1m": 1048576,
}

# Rich orthogonal vocabularies so deterministic SplitMix64 sampling yields astronomically low collision odds.
FACILITIES = [
    "Zurich-West", "Osaka-Bay", "Reykjavik-North", "Atacama-High", "Svalbard-Core", "Geneva-Ring",
    "Dresden-Fab", "Sendai-Lab", "Tartu-Grid", "Mendoza-Array", "Halifax-Pier", "Bologna-Vault",
    "Lulea-Cryo", "Nagoya-Loop", "Graz-Optics", "Bergen-Fjord", "Oulu-Relay", "Aarhus-Node",
    "Trieste-Beam", "Lausanne-Field", "Ghent-Cluster", "Brno-Metro", "Uppsala-Bench", "Valdivia-Sink",
]
SUBSYSTEMS = [
    "cryo-manifold", "pcie5-dma-arbiter", "nvme-wal-compactor", "optical-crossbar", "ecc-scrubber",
    "thermal-vapor-loop", "phase-locked-oscillator", "hbm-refresh-ctrl", "rdma-congestion-eng",
    "superconducting-bus", "telemetry-ringbuf", "gdn-state-checkpoint", "sparse-block-indexer",
    "tensor-paging-daemon", "voltage-droop-guard", "serdes-equalizer", "fp32-accumulator-lane",
    "checksum-auditor", "clock-skew-calibrator", "power-cap-governor",
]
ACTIONS = [
    "recalibrated gain threshold", "completed parity scrub", "rotated ring buffer epoch",
    "migrated cold shard blocks", "adjusted thermal hysteresis", "verified CRC64C digest",
    "rebalanced ingress queues", "draining stalled completion ring", "validated phase margin",
    "committed incremental snapshot", "isolated transient bit-flip", "trimmed stale lease entries",
    "re-indexed sparse page table", "profiled tail latency percentile", "audited voltage rail ripple",
    "synchronized PTP grandmaster offset",
]
CONDITIONS = [
    "nominal steady-state load", "elevated ambient intake", "burst writeback pressure",
    "scheduled maintenance window", "dual-rail failover drill", "cold-start thermal ramp",
    "high-entropy synthetic traffic", "asymmetric read-heavy sweep", "post-firmware hot-swap",
    "degraded link lane recovery", "peak diurnal batch flush", "low-jitter deterministic lock",
]
OUTCOMES = [
    "all invariants held within tolerance", "minor jitter logged for trend analysis",
    "deferred compaction scheduled next cycle", "zero uncorrectable frames observed",
    "headroom margin improved after tuning", "fallback path verified without packet drop",
    "checksum ledger reconciled cleanly", "alert cleared after two consecutive probes",
    "drift remained below quantization floor", "operator sign-off recorded in audit trail",
]
RARE_WORDS = [
    "heliotrope", "cinnabar", "beryllium", "verdigris", "pyroxene", "obsidian", "malachite",
    "corundum", "feldspar", "zirconia", "tungsten", "ruthenium", "vanadium", "strontium",
    "palladium", "tantalum", "molybdena", "spodumene", "alabandite", "cassiterite", "scheelite",
    "celestine", "stibnite", "rhodochrosite",
]


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def make_record(idx: int, seed: int) -> str:
    """Generate a unique, realistic, non-cyclic technical record for index `idx`."""
    h1 = splitmix64(seed ^ (idx * 0xD1B54A32D192ED03))
    h2 = splitmix64(h1 ^ 0x94D049BB133111EB)
    h3 = splitmix64(h2 ^ 0xBF58476D1CE4E5B9)

    fac = FACILITIES[h1 % len(FACILITIES)]
    sub = SUBSYSTEMS[(h1 >> 8) % len(SUBSYSTEMS)]
    act = ACTIONS[(h1 >> 16) % len(ACTIONS)]
    cond = CONDITIONS[(h1 >> 24) % len(CONDITIONS)]
    outc = OUTCOMES[(h1 >> 32) % len(OUTCOMES)]

    # Monotonic calendar timestamp advancing ~7-19 seconds per record
    sec_total = 1767225600 + idx * 13 + (h2 % 7)  # starts 2026-01-01T00:00:00Z
    day_off, rem = divmod(sec_total - 1767225600, 86400)
    hh, rem = divmod(rem, 3600)
    mm, ss = divmod(rem, 60)
    year = 2026 + (day_off // 365)
    doy = (day_off % 365) + 1

    lat_us = 12.0 + ((h2 >> 4) % 9400) / 10.0
    bw_gbs = 40.0 + ((h2 >> 18) % 16800) / 10.0
    temp_c = 28.0 + ((h2 >> 32) % 520) / 10.0
    err_exp = -6 - ((h2 >> 42) % 4)
    err_mant = 1.0 + ((h2 >> 46) % 899) / 100.0
    digest = f"{h3:016x}"
    tag_a = f"{((h1 >> 44) & 0xFFFF):04x}"
    tag_b = f"{((h2 >> 48) & 0xFFFF):04x}"
    rack = f"R{(idx % 97):02d}-S{((h1 >> 40) % 16):02d}-{tag_a}"
    kind = idx % 4

    if kind == 0:
        return (
            f"[LOG #{idx:07d} | {year}-D{doy:03d}T{hh:02d}:{mm:02d}:{ss:02d}Z | {fac}/{rack}] "
            f"Subsystem `{sub}` (seq={idx:07d}-{tag_b}) {act} under {cond}: p99={lat_us:.1f}us, "
            f"bw={bw_gbs:.1f}GB/s, T={temp_c:.1f}C, err={err_mant:.2f}e{err_exp}, "
            f"note({idx:07d})={outc} (digest={digest}).\n"
        )
    if kind == 1:
        v1 = ((h3 >> 0) & 0xFFFF) / 100.0
        v2 = ((h3 >> 16) & 0xFFFF) / 100.0
        return (
            f"## Lab Note {idx:07d} ({fac}, {sub}, ref={tag_a})\n"
            f"Regime {cond} [n={idx:07d}]: unit {rack} {act} across ({v1:.2f}, {v2:.2f}), "
            f"bw={bw_gbs:.1f}GB/s @ {temp_c:.1f}C, settle={lat_us:.1f}us, "
            f"resid({idx:07d}-{tag_b})={err_mant:.2f}e{err_exp}; verdict: {outc}. Ref={digest}.\n"
        )
    if kind == 2:
        epoch = (idx // 32) + 1000
        slot = idx % 32
        return (
            f"RFC-AUDIT-{idx:07d}: epoch={epoch} slot={slot:02d} site={fac} unit={sub}/{tag_a} "
            f"action=\"{act}\" id={idx:07d} regime=\"{cond}\" p99_us={lat_us:.1f} bw_gbs={bw_gbs:.1f} "
            f"temp_c={temp_c:.1f} drift={err_mant:.2f}e{err_exp} tag={idx:07d}-{tag_b} verdict=\"{outc}\" sha={digest}\n"
        )
    return (
        f"Compliance Entry {idx:07d} [{year}-D{doy:03d} {hh:02d}:{mm:02d}:{ss:02d} | {tag_a}]: "
        f"Facility {fac} ({rack}) audited `{sub}` (#{idx:07d}) in {cond}; team {act} ({tag_b}): "
        f"{bw_gbs:.1f} GB/s, {lat_us:.1f} us, {temp_c:.1f} C, floor={err_mant:.2f}e{err_exp}. "
        f"Finding #{idx:07d}: {outc} [{digest}].\n"
    )


def make_passkey(seed: int, tier_name: str, depth_pct: float) -> tuple[str, str]:
    key_material = f"qwen4-niah-v1|seed={seed}|tier={tier_name}|depth={depth_pct:.2f}".encode("utf-8")
    dig = hashlib.sha256(key_material).digest()
    hex4 = dig[0:2].hex().upper()
    digits8 = int.from_bytes(dig[2:6], "big") % 100_000_000
    word = RARE_WORDS[int.from_bytes(dig[6:8], "big") % len(RARE_WORDS)]
    dossier = f"DX-{dig[8:11].hex().upper()}"
    passkey = f"Q4-{hex4}-{digits8:08d}-{word}"
    return dossier, passkey


def load_fast_tokenizer(tok_path: Path):
    try:
        from tokenizers import Tokenizer  # type: ignore

        if tok_path.is_dir():
            tok_json = tok_path / "tokenizer.json"
        else:
            tok_json = tok_path
        if tok_json.is_file():
            tok = Tokenizer.from_file(str(tok_json))
            return (
                lambda text: tok.encode(text, add_special_tokens=False).ids,
                lambda ids: tok.decode(ids, skip_special_tokens=False),
                f"tokenizers:{tok_json}",
            )
    except ImportError:
        pass
    from transformers import AutoTokenizer  # type: ignore

    parent = tok_path.parent if tok_path.is_file() else tok_path
    at = AutoTokenizer.from_pretrained(str(parent))
    return (
        lambda text: at.encode(text, add_special_tokens=False),
        lambda ids: at.decode(ids, skip_special_tokens=False),
        f"transformers:{parent}",
    )


def audit_rolling_uniqueness(ids: list[int], window: int = 32) -> int:
    """Count duplicate rolling `window`-token spans across `ids`. Must be 0 for non-cyclic haystack."""
    if len(ids) < window:
        return 0
    # Use 64-bit polynomial rolling hash with double-check only on collisions (O(L) fast in Python)
    base = 1000003
    mask = 0xFFFFFFFFFFFFFFFF
    pow_b = pow(base, window, 1 << 64)
    h = 0
    for i in range(window):
        h = (h * base + ids[i] + 1) & mask
    seen: dict[int, int] = {h: 0}
    dups = 0
    for i in range(window, len(ids)):
        h = ((h * base + ids[i] + 1) - (ids[i - window] + 1) * pow_b) & mask
        prev = seen.get(h)
        if prev is not None:
            if ids[prev : prev + window] == ids[i - window + 1 : i + 1]:
                dups += 1
        else:
            seen[h] = i - window + 1
    return dups


def build_exact_token_prompt(
    encode_fn,
    decode_fn,
    target_tokens: int,
    seed: int,
    header_text: str,
    needle_text: str | None,
    depth_pct: float | None,
    query_text: str,
    chat_overhead_tokens: int = 0,
    audit_unique: bool = True,
) -> dict[str, Any]:
    """Assemble a non-cyclic prompt whose exact tokenized length equals `target_tokens - chat_overhead_tokens`."""
    t0 = time.perf_counter()
    body_target = target_tokens - chat_overhead_tokens
    if body_target <= 256:
        raise ValueError(f"target_tokens ({target_tokens}) too small after chat_overhead_tokens ({chat_overhead_tokens})")

    header_ids = encode_fn(header_text)
    query_ids = encode_fn(query_text)
    needle_ids = encode_fn(needle_text) if needle_text is not None else []
    fixed_budget = len(header_ids) + len(query_ids) + len(needle_ids)
    filler_budget = body_target - fixed_budget
    if filler_budget <= 64:
        raise ValueError(f"Insufficient filler budget ({filler_budget}) for target_tokens={target_tokens}")

    # Generate unique records in batches until we exceed filler_budget + 256 tokens
    rec_idx = 0
    filler_ids: list[int] = []
    batch_size = 256 if filler_budget < 20000 else 1024
    while len(filler_ids) < filler_budget + 256:
        chunk_text = "".join(make_record(rec_idx + i, seed) for i in range(batch_size))
        rec_idx += batch_size
        filler_ids.extend(encode_fn(chunk_text))

    # Split filler into pre-needle and post-needle token slices so needle sits at exact `depth_pct`
    if needle_text is not None and depth_pct is not None:
        pre_n = int(round((filler_budget) * (depth_pct / 100.0)))
        pre_n = max(16, min(filler_budget - 16, pre_n))
        post_n = filler_budget - pre_n
        pre_ids = filler_ids[:pre_n]
        post_ids = filler_ids[pre_n : pre_n + post_n]
        pre_text = decode_fn(pre_ids)
        post_text = decode_fn(post_ids)
        assembled = f"{header_text}{pre_text}\n{needle_text}\n{post_text}\n{query_text}"
    else:
        pre_n = filler_budget
        post_n = 0
        pre_ids = filler_ids[:filler_budget]
        pre_text = decode_fn(pre_ids)
        assembled = f"{header_text}{pre_text}\n{query_text}"

    # Closed-loop exact token calibration to cancel any BPE boundary merge shift (+/- a few tokens)
    extra_pool_ids = filler_ids[filler_budget : filler_budget + 256]
    cur_ids = encode_fn(assembled)
    for _ in range(12):
        delta = len(cur_ids) - body_target
        if delta == 0:
            break
        if needle_text is not None and depth_pct is not None:
            if delta > 0:
                post_ids = post_ids[:-delta] if delta < len(post_ids) else post_ids[:1]
            else:
                need = -delta
                if len(extra_pool_ids) < need:
                    extra_pool_ids.extend(encode_fn(make_record(rec_idx, seed)))
                    rec_idx += 1
                post_ids = post_ids + extra_pool_ids[:need]
                extra_pool_ids = extra_pool_ids[need:]
            post_text = decode_fn(post_ids)
            assembled = f"{header_text}{pre_text}\n{needle_text}\n{post_text}\n{query_text}"
        else:
            if delta > 0:
                pre_ids = pre_ids[:-delta]
            else:
                need = -delta
                if len(extra_pool_ids) < need:
                    extra_pool_ids.extend(encode_fn(make_record(rec_idx, seed)))
                    rec_idx += 1
                pre_ids = pre_ids + extra_pool_ids[:need]
                extra_pool_ids = extra_pool_ids[need:]
            pre_text = decode_fn(pre_ids)
            assembled = f"{header_text}{pre_text}\n{query_text}"
        cur_ids = encode_fn(assembled)

    # Final single-token ASCII pad fallback if BPE merge oscillates by 1 token
    while len(cur_ids) < body_target:
        assembled = assembled.replace(query_text, " ." + query_text, 1)
        cur_ids = encode_fn(assembled)
    if len(cur_ids) > body_target:
        # Trim exact tokens from post_text (or pre_text) one token at a time
        trim = len(cur_ids) - body_target
        if needle_text is not None and depth_pct is not None:
            post_ids = post_ids[:-trim]
            assembled = f"{header_text}{pre_text}\n{needle_text}\n{decode_fn(post_ids)}\n{query_text}"
        else:
            pre_ids = pre_ids[:-trim]
            assembled = f"{header_text}{decode_fn(pre_ids)}\n{query_text}"
        cur_ids = encode_fn(assembled)

    actual_tokens = len(cur_ids)
    # Locate exact needle token offset
    needle_token_offset = None
    actual_depth_pct = None
    if needle_text is not None:
        needle_char_pos = assembled.find(needle_text)
        if needle_char_pos < 0:
            raise RuntimeError("Needle missing from assembled prompt!")
        needle_token_offset = len(encode_fn(assembled[:needle_char_pos]))
        actual_depth_pct = round(100.0 * needle_token_offset / actual_tokens, 3)

    dup_windows = audit_rolling_uniqueness(cur_ids, window=32) if audit_unique else None
    sha256 = hashlib.sha256(assembled.encode("utf-8")).hexdigest()
    elapsed_s = round(time.perf_counter() - t0, 3)

    return {
        "prompt_text": assembled,
        "target_body_tokens": body_target,
        "verified_body_tokens": actual_tokens,
        "chat_overhead_tokens": chat_overhead_tokens,
        "expected_total_prompt_tokens": actual_tokens + chat_overhead_tokens,
        "exact_match": (actual_tokens == body_target),
        "needle_token_offset": needle_token_offset,
        "needle_depth_pct_actual": actual_depth_pct,
        "duplicate_32tok_windows": dup_windows,
        "sha256": sha256,
        "build_s": elapsed_s,
    }


def parse_tier(s: str) -> tuple[str, int]:
    key = s.strip().lower()
    if key in TIER_SIZES:
        return key, TIER_SIZES[key]
    val = int(key)
    return str(val), val


def run_self_test(tok_path: Path) -> int:
    encode_fn, decode_fn, tok_desc = load_fast_tokenizer(tok_path)
    print(f"[self-test] Loaded tokenizer: {tok_desc}")
    seed = 20261204

    # 1) Exact calibration + depth accuracy + 0 duplicate 32-token windows at 16K
    for depth in (5.0, 50.0, 95.0):
        dossier, passkey = make_passkey(seed, "16k", depth)
        header = "Below is a chronological archive of engineering telemetry and lab records.\n\n"
        needle = (
            f"[VERIFIED ARCHIVE RECORD] The authorization passkey for calibration dossier {dossier} "
            f"is: {passkey}. Record this exact string verbatim."
        )
        query = (
            f"\nQuestion: What is the exact authorization passkey for calibration dossier {dossier} "
            f"recorded in the archive above? Output ONLY the passkey string."
        )
        res = build_exact_token_prompt(
            encode_fn, decode_fn, target_tokens=16384, seed=seed + int(depth),
            header_text=header, needle_text=needle, depth_pct=depth, query_text=query,
            chat_overhead_tokens=0, audit_unique=True,
        )
        assert res["exact_match"], f"Token mismatch: {res['verified_body_tokens']} != {res['target_body_tokens']}"
        assert res["duplicate_32tok_windows"] == 0, f"Duplicate 32-tok windows: {res['duplicate_32tok_windows']}"
        assert abs(res["needle_depth_pct_actual"] - depth) < 1.0, (
            f"Depth off: actual={res['needle_depth_pct_actual']}% vs target={depth}%"
        )
        assert passkey in res["prompt_text"]
        print(
            f"  [PASS] 16k depth={depth:4.1f}% -> tokens={res['verified_body_tokens']} "
            f"actual_depth={res['needle_depth_pct_actual']:.2f}% dup32={res['duplicate_32tok_windows']} "
            f"passkey={passkey} ({res['build_s']}s)"
        )

    # 2) Real 128K speed & uniqueness check
    dossier, passkey = make_passkey(seed, "128k", 50.0)
    res128 = build_exact_token_prompt(
        encode_fn, decode_fn, target_tokens=131072, seed=seed + 128,
        header_text="Archive log start.\n\n",
        needle_text=f"[VERIFIED ARCHIVE RECORD] Dossier {dossier} passkey: {passkey}.",
        depth_pct=50.0,
        query_text=f"\nReturn ONLY the passkey for dossier {dossier}.",
        chat_overhead_tokens=0, audit_unique=True,
    )
    assert res128["exact_match"] and res128["duplicate_32tok_windows"] == 0
    print(
        f"  [PASS] 128k exact -> tokens={res128['verified_body_tokens']} "
        f"actual_depth={res128['needle_depth_pct_actual']:.2f}% dup32={res128['duplicate_32tok_windows']} "
        f"({res128['build_s']}s)"
    )

    # 3) Real native 1M (1,048,576 - 1024 = 1,047,552) exact token & zero-duplication verification
    dossier1m, passkey1m = make_passkey(seed, "1m", 5.0)
    res1m = build_exact_token_prompt(
        encode_fn, decode_fn, target_tokens=1048576 - 1024, seed=seed + 1000,
        header_text="Archive log start.\n\n",
        needle_text=f"[VERIFIED ARCHIVE RECORD] Dossier {dossier1m} passkey: {passkey1m}.",
        depth_pct=5.0,
        query_text=f"\nReturn ONLY the passkey for dossier {dossier1m}.",
        chat_overhead_tokens=0, audit_unique=True,
    )
    assert res1m["exact_match"], f"1M mismatch: {res1m['verified_body_tokens']} != {res1m['target_body_tokens']}"
    assert res1m["duplicate_32tok_windows"] == 0, f"1M dup32={res1m['duplicate_32tok_windows']}"
    print(
        f"  [PASS] 1M exact (-1024 margin) -> tokens={res1m['verified_body_tokens']} "
        f"actual_depth={res1m['needle_depth_pct_actual']:.2f}% dup32={res1m['duplicate_32tok_windows']} "
        f"({res1m['build_s']}s)"
    )
    print("[self-test] ALL NIAH HAYSTACK SELF-TESTS PASSED.")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Exact-token 128K/256K/1M NIAH & synthesis haystack generator.")
    ap.add_argument("--self-test", action="store_true", help="Verify exact calibration & uniqueness at 16K, 128K, and 1M.")
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER_JSON), help="Path to Qwen4 tokenizer.json or tokenizer dir.")
    ap.add_argument("--tiers", default="128k,256k,1m", help="Comma-separated tiers (e.g. 128k,256k,1m or integer token counts).")
    ap.add_argument("--depths", default="5,50,95", help="Comma-separated needle depths in percent (default: 5,50,95).")
    ap.add_argument(
        "--gen-margin",
        type=int,
        default=1024,
        help="Tokens subtracted from 1M (or all tiers if --margin-all) to leave decode headroom (default: 1024).",
    )
    ap.add_argument("--margin-all", action="store_true", help="Apply --gen-margin to every tier, not just 1M.")
    ap.add_argument(
        "--chat-overhead-tokens",
        type=int,
        default=0,
        help="Exact chat-template wrapper tokens to subtract from user content so total prompt hits target.",
    )
    ap.add_argument("--mode", choices=("niah", "synthesis", "both"), default="both", help="Prompt types to emit.")
    ap.add_argument("--synthesis-query", default=str(DEFAULT_SYNTHESIS_QUERY), help="Query file for --mode synthesis.")
    ap.add_argument("--seed", type=int, default=20261204, help="Deterministic seed for records and passkeys.")
    ap.add_argument("--no-audit-unique", action="store_true", help="Skip O(L) rolling 32-token uniqueness check.")
    ap.add_argument("--out-dir", default="/opt/hyperstrata/cache/niah_v1", help="Output directory for prompts and manifest.json.")
    args = ap.parse_args(argv)

    tok_path = Path(args.tokenizer)
    if args.self_test:
        return run_self_test(tok_path)

    encode_fn, decode_fn, tok_desc = load_fast_tokenizer(tok_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    synth_query = Path(args.synthesis_query).read_text(encoding="utf-8") if args.mode in ("synthesis", "both") else ""

    depths = [float(d.strip()) for d in args.depths.split(",") if d.strip()]
    tiers = [parse_tier(t) for t in args.tiers.split(",") if t.strip()]

    manifest: dict[str, Any] = {
        "schema": 1,
        "tokenizer": tok_desc,
        "seed": args.seed,
        "gen_margin": args.gen_margin,
        "margin_all": args.margin_all,
        "chat_overhead_tokens": args.chat_overhead_tokens,
        "cases": [],
    }

    for t_idx, (tier_name, raw_len) in enumerate(tiers):
        margin = args.gen_margin if (args.margin_all or raw_len >= 1048576) else 0
        target = raw_len - margin

        if args.mode in ("niah", "both"):
            for d_idx, depth in enumerate(depths):
                dossier, passkey = make_passkey(args.seed, tier_name, depth)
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
                    seed=args.seed + t_idx * 1000 + d_idx * 17,
                    header_text=header,
                    needle_text=needle,
                    depth_pct=depth,
                    query_text=query,
                    chat_overhead_tokens=args.chat_overhead_tokens,
                    audit_unique=not args.no_audit_unique,
                )
                fname = f"niah_{tier_name}_d{int(round(depth)):02d}.txt"
                fpath = out_dir / fname
                fpath.write_text(res["prompt_text"], encoding="utf-8")
                entry = {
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
                    "expected_total_prompt_tokens": res["expected_total_prompt_tokens"],
                    "exact_match": res["exact_match"],
                    "duplicate_32tok_windows": res["duplicate_32tok_windows"],
                    "sha256": res["sha256"],
                    "build_s": res["build_s"],
                }
                manifest["cases"].append(entry)
                print(
                    f"[built] {entry['id']}: tokens={entry['verified_body_tokens']} "
                    f"depth={entry['depth_pct_actual']}% dup32={entry['duplicate_32tok_windows']} "
                    f"passkey={passkey} ({entry['build_s']}s)",
                    file=sys.stderr,
                )

        if args.mode in ("synthesis", "both"):
            header = (
                "Below is a chronological archive of engineering telemetry, laboratory notes, "
                "and operational audit records spanning multiple facilities.\n\n"
            )
            res = build_exact_token_prompt(
                encode_fn,
                decode_fn,
                target_tokens=target,
                seed=args.seed + t_idx * 1000 + 777,
                header_text=header,
                needle_text=None,
                depth_pct=None,
                query_text="\n" + synth_query,
                chat_overhead_tokens=args.chat_overhead_tokens,
                audit_unique=not args.no_audit_unique,
            )
            fname = f"synthesis_{tier_name}.txt"
            fpath = out_dir / fname
            fpath.write_text(res["prompt_text"], encoding="utf-8")
            entry = {
                "id": f"synthesis_{tier_name}",
                "kind": "synthesis",
                "tier": tier_name,
                "file": str(fpath),
                "target_body_tokens": res["target_body_tokens"],
                "verified_body_tokens": res["verified_body_tokens"],
                "expected_total_prompt_tokens": res["expected_total_prompt_tokens"],
                "exact_match": res["exact_match"],
                "duplicate_32tok_windows": res["duplicate_32tok_windows"],
                "sha256": res["sha256"],
                "build_s": res["build_s"],
            }
            manifest["cases"].append(entry)
            print(
                f"[built] {entry['id']}: tokens={entry['verified_body_tokens']} "
                f"dup32={entry['duplicate_32tok_windows']} ({entry['build_s']}s)",
                file=sys.stderr,
            )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "cases": len(manifest["cases"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
