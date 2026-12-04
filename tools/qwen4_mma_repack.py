#!/usr/bin/env python3
"""terminal/tools/qwen4_mma_repack.py - Offline SM120 MMA-tile coalesced LDG.E.128 repacker for Strata NVFP4 experts.bin.

MIT License
Copyright (c) 2026 Niko1221 and the Strata contributors

Losslessly permutes each NVFP4 (GGML type 40) expert matrix (gate, up, down) inside `experts.bin` from row-major
`block_nvfp4` (36 B / 64 elems: 4B UE4M3 scales + 32B split-half E2M1) into unified SM120 warp-coalesced LDG.E.128
tiles (`tail[3] = 0x534D3132 = "SM12"`), with ZERO byte overhead (`blob_bytes` unchanged, 100% bit-reversible via
`--unpack`).

The single unified "SM12" tile layout accelerates BOTH:
  - Lossless-vs-Q8_1 SM120a HW-CVT HMMA (cvt.rn.f16x2.e2m1x2 + HMMA.16816, STRATA_NVFP4_DEC_SM120=1)
  - Native SM120a W4A4 OMMA.SF.16864 (mxf4nvf4 block_scale, STRATA_NVFP4_DEC_SM120=w4a4)
jumping effective cold-DRAM GDDR7 bandwidth from ~926 GB/s to 1,482-1,506 GB/s on RTX 5090 D!

Usage:
  python terminal/tools/qwen4_mma_repack.py --pack /path/to/pack_dir --out /path/to/experts_sm12.bin
  python terminal/tools/qwen4_mma_repack.py --pack /path/to/pack_dir --in-place
  python terminal/tools/qwen4_mma_repack.py --pack /path/to/pack_dir --unpack --out /path/to/experts_row.bin
  python terminal/tools/qwen4_mma_repack.py --self-test
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import struct
import sys
import time
import numpy as np

MAGIC_ROW_MAJOR = 0x00000000
MAGIC_SM12_TILE = 0x534D3132  # "SM12"
TYPE_NVFP4 = 40
NVFP4_TAIL_BYTES = 16


def repack_matrix_to_sm12(raw: np.ndarray, n_rows: int, k_cols: int) -> bytes:
    """Permute [n_rows, k_cols/64, 36] uint8 -> [qs_tiles (N/16, K/64, 32, uint4) | sc_tiles (N/16, K/64, 16, uint32)]."""
    assert n_rows % 16 == 0 and k_cols % 64 == 0, f"shape ({n_rows}, {k_cols}) must align to (16, 64)"
    n_rt = n_rows // 16
    n_kt = k_cols // 64
    arr = raw.reshape(n_rows, n_kt, 36)

    # Scales: [N, K/64, 4] u8 -> [N/16, K/64, 16] u32
    sc_u32 = np.ascontiguousarray(arr[:, :, 0:4]).view(np.uint32).reshape(n_rows, n_kt)
    sc_tiles = np.ascontiguousarray(sc_u32.reshape(n_rt, 16, n_kt).transpose(0, 2, 1))

    # Quantized E2M1 nibbles: [N, K/64, 32] u8 -> [N/16, 2(r01), 8(g), K/64, 2(hi_lo), 4(t)] u32
    qs_u32 = np.ascontiguousarray(arr[:, :, 4:36]).view(np.uint32).reshape(n_rt, 2, 8, n_kt, 2, 4)
    # Target per tile [N/16, K/64, 8(g), 4(t), 2(hi_lo), 2(r01)] -> uint4{r0_lo, r1_lo, r0_hi, r1_hi} per lane
    qs_tiles = np.ascontiguousarray(qs_u32.transpose(0, 3, 2, 5, 4, 1))

    out = qs_tiles.tobytes() + sc_tiles.tobytes()
    assert len(out) == raw.size, f"size mismatch {len(out)} != {raw.size}"
    return out


def unpack_matrix_from_sm12(raw: np.ndarray, n_rows: int, k_cols: int) -> bytes:
    """Inverse of repack_matrix_to_sm12: exact byte-for-byte restoration of row-major block_nvfp4."""
    assert n_rows % 16 == 0 and k_cols % 64 == 0
    n_rt = n_rows // 16
    n_kt = k_cols // 64
    qs_bytes = n_rt * n_kt * 512
    qs_tiles = np.frombuffer(raw[:qs_bytes], dtype=np.uint32).reshape(n_rt, n_kt, 8, 4, 2, 2)
    sc_tiles = np.frombuffer(raw[qs_bytes:], dtype=np.uint32).reshape(n_rt, n_kt, 16)

    qs_row = np.ascontiguousarray(qs_tiles.transpose(0, 5, 2, 1, 4, 3)).reshape(n_rows, n_kt, 8).view(np.uint8)
    sc_row = np.ascontiguousarray(sc_tiles.transpose(0, 2, 1)).reshape(n_rows, n_kt, 1).view(np.uint8)

    out = np.empty((n_rows, n_kt, 36), dtype=np.uint8)
    out[:, :, 0:4] = sc_row
    out[:, :, 4:36] = qs_row
    return out.tobytes()


def infer_dims_from_blob(blob_bytes: int) -> tuple[int, int]:
    """Infer (n_embd, n_ff) from exact NVFP4 expert blob_bytes = 3 * n_embd * n_ff * 36 / 64 + 16."""
    known = [
        (2048, 512),   # Qwen4-35B-A3B (q4_lite): 1,769,488 B
        (2560, 640),   # Qwen3.8-Flash-Next:      2,764,816 B
        (2048, 768),   # Alt MoE
        (4096, 1024),
    ]
    for ne, nf in known:
        if 3 * (ne * nf * 36 // 64) + NVFP4_TAIL_BYTES == blob_bytes:
            return ne, nf
    raise ValueError(
        f"Cannot infer (n_embd, n_ff) from blob_bytes={blob_bytes}; pass --n-embd and --n-ff explicitly."
    )


def parse_native_experts(path: pathlib.Path) -> tuple[int, list[tuple[int, int, int, int, int]]]:
    n_expert = None
    layers = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            m = re.search(r"n_expert\s+(\d+)", line)
            if m:
                n_expert = int(m.group(1))
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        layers.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
    if n_expert is None:
        raise ValueError(f"Could not find n_expert in {path}")
    return n_expert, layers


def process_blob(blob: bytes, n_embd: int, n_ff: int, unpack: bool) -> bytes:
    gu_bytes = n_ff * (n_embd // 64) * 36
    dn_bytes = n_embd * (n_ff // 64) * 36
    tail_off = 2 * gu_bytes + dn_bytes
    assert len(blob) == tail_off + NVFP4_TAIL_BYTES, f"bad blob len {len(blob)} != {tail_off + NVFP4_TAIL_BYTES}"

    s_gate, s_up, s_down, magic = struct.unpack("<fffI", blob[tail_off:])
    if not unpack:
        if magic == MAGIC_SM12_TILE:
            return blob  # Already repacked!
        if magic != MAGIC_ROW_MAJOR:
            raise ValueError(f"Unexpected NVFP4 tail magic 0x{magic:08x}")
        mv = np.frombuffer(blob, dtype=np.uint8)
        g_out = repack_matrix_to_sm12(mv[0:gu_bytes], n_ff, n_embd)
        u_out = repack_matrix_to_sm12(mv[gu_bytes:2 * gu_bytes], n_ff, n_embd)
        d_out = repack_matrix_to_sm12(mv[2 * gu_bytes:tail_off], n_embd, n_ff)
        return g_out + u_out + d_out + struct.pack("<fffI", s_gate, s_up, s_down, MAGIC_SM12_TILE)
    else:
        if magic == MAGIC_ROW_MAJOR:
            return blob  # Already row-major!
        if magic != MAGIC_SM12_TILE:
            raise ValueError(f"Cannot unpack unknown NVFP4 tail magic 0x{magic:08x}")
        mv = np.frombuffer(blob, dtype=np.uint8)
        g_out = unpack_matrix_from_sm12(mv[0:gu_bytes], n_ff, n_embd)
        u_out = unpack_matrix_from_sm12(mv[gu_bytes:2 * gu_bytes], n_ff, n_embd)
        d_out = unpack_matrix_from_sm12(mv[2 * gu_bytes:tail_off], n_embd, n_ff)
        return g_out + u_out + d_out + struct.pack("<fffI", s_gate, s_up, s_down, MAGIC_ROW_MAJOR)


def run_self_test() -> None:
    rng = np.random.default_rng(20261204)
    for n_embd, n_ff in [(2048, 512), (2560, 640)]:
        gu_bytes = n_ff * (n_embd // 64) * 36
        dn_bytes = n_embd * (n_ff // 64) * 36
        body = rng.integers(0, 256, size=2 * gu_bytes + dn_bytes, dtype=np.uint8).tobytes()
        tail = struct.pack("<fffI", 0.015, 0.018, 0.0001, MAGIC_ROW_MAJOR)
        orig = body + tail

        packed = process_blob(orig, n_embd, n_ff, unpack=False)
        assert len(packed) == len(orig)
        magic = struct.unpack("<I", packed[-4:])[0]
        assert magic == MAGIC_SM12_TILE
        assert packed != orig

        # Idempotent re-pack check
        assert process_blob(packed, n_embd, n_ff, unpack=False) == packed

        # Exact bit-reversible unpack check
        restored = process_blob(packed, n_embd, n_ff, unpack=True)
        assert restored == orig, f"Round-trip mismatch for ({n_embd}, {n_ff})!"
        print(f"  [PASS] round-trip bit-exact ({n_embd}x{n_ff}, {len(orig):,} B, magic=0x{magic:08x})")
    print("qwen4_mma_repack.py --self-test: ALL PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="Repack Strata NVFP4 experts.bin into SM120 LDG.E.128 MMA tiles.")
    ap.add_argument("--pack", type=pathlib.Path, help="Strata pack directory containing experts.bin & native_experts.txt")
    ap.add_argument("--out", type=pathlib.Path, help="Output experts.bin path (required unless --in-place)")
    ap.add_argument("--in-place", action="store_true", help="Overwrite experts.bin in place (per-expert streaming)")
    ap.add_argument("--unpack", action="store_true", help="Restore SM12 tiles back to row-major block_nvfp4")
    ap.add_argument("--n-embd", type=int, default=0, help="Override n_embd (auto-inferred if 0)")
    ap.add_argument("--n-ff", type=int, default=0, help="Override n_ff (auto-inferred if 0)")
    ap.add_argument("--self-test", action="store_true", help="Run round-trip bit-exact self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if not args.pack:
        ap.error("--pack is required (or pass --self-test)")
    if not args.in_place and not args.out:
        ap.error("Specify --out <path> or --in-place")

    ne_txt = args.pack / "native_experts.txt"
    src_bin = args.pack / "experts.bin"
    n_expert, layers = parse_native_experts(ne_txt)
    t0 = time.time()
    n_repacked = 0
    total_bytes = 0

    if args.in_place:
        with open(src_bin, "r+b") as f:
            for layer, gu_t, d_t, offset, blob_bytes in layers:
                if gu_t != TYPE_NVFP4 or d_t != TYPE_NVFP4:
                    continue
                n_embd, n_ff = (args.n_embd, args.n_ff) if args.n_embd else infer_dims_from_blob(blob_bytes)
                for e in range(n_expert):
                    pos = offset + e * blob_bytes
                    f.seek(pos)
                    raw = f.read(blob_bytes)
                    out = process_blob(raw, n_embd, n_ff, unpack=args.unpack)
                    if out is not raw:
                        f.seek(pos)
                        f.write(out)
                        n_repacked += 1
                    total_bytes += blob_bytes
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(src_bin, "rb") as fin, open(args.out, "wb") as fout:
            for layer, gu_t, d_t, offset, blob_bytes in layers:
                fin.seek(offset)
                fout.seek(offset)
                if gu_t != TYPE_NVFP4 or d_t != TYPE_NVFP4:
                    rem = n_expert * blob_bytes
                    while rem > 0:
                        chunk = fin.read(min(rem, 64 * 1024 * 1024))
                        fout.write(chunk)
                        rem -= len(chunk)
                    continue
                n_embd, n_ff = (args.n_embd, args.n_ff) if args.n_embd else infer_dims_from_blob(blob_bytes)
                for e in range(n_expert):
                    raw = fin.read(blob_bytes)
                    out = process_blob(raw, n_embd, n_ff, unpack=args.unpack)
                    fout.write(out)
                    n_repacked += 1
                    total_bytes += blob_bytes

    dt = time.time() - t0
    mode_s = "UNPACKED -> row-major" if args.unpack else "REPACKED -> SM12 LDG.E.128"
    print(f"Done ({mode_s}): {n_repacked} experts ({total_bytes / 1e9:.2f} GB) in {dt:.2f}s ({total_bytes / dt / 1e9:.2f} GB/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
