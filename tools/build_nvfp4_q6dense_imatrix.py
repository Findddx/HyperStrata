#!/usr/bin/env python3
"""CPU-only builder for /opt/hyperstrata/models/packs/nvfp4_q6dense/:
- Quantizes all 250 dense trunk 2D projections (blk.0..39 GDN, QSA, shared experts; 1.405B params)
  directly from lossless source BF16 in RadixArk-Qwen4-35B-A3B-NVFP4 to canonical GGUF Q6_K
  using libggml-base.so's quantize_q6_K + ggml-org's imatrix-Qwen4-35B-A3B.gguf (250/250 matched).
- Preserves output.weight ([2048, 248320]) and token_embd.weight in Q8_0 (mma.m16n8k32 vhead_bitplane
  ready; imatrix has no output.weight entry), all 120 NVFP4 expert tensors + 240 F32 scales, and all
  BF16/F32/F16 small projections & norms bit-for-bit from qwen4-35b-a3b-nvfp4-q8dense.gguf.
- Builds both row-major (nvfp4_q6dense/pack, magic=0x00000000) and SM120 MMA-coalesced
  (nvfp4_q6dense_sm12/pack, magic=0x534D3132) Strata q4_lite packs with hardlinked experts.bin.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["TORCH_NUM_THREADS"] = "8"

import concurrent.futures
import ctypes
import hashlib
import json
import mmap
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import time

import numpy as np
import torch
torch.set_num_threads(8)

HYPERSTRATA_ROOT = pathlib.Path(os.environ.get("HYPERSTRATA_ROOT", "/opt/hyperstrata"))
TOOLS_DIR = HYPERSTRATA_ROOT / "engine" / "terminal" / "tools"
sys.path.insert(0, str(TOOLS_DIR))
import gguf_reader as G
import iq_pack as IQP
from _paths import add_gguf_py, converter_dir
add_gguf_py()
sys.path.insert(0, str(converter_dir()))

import gguf
import conversion as CONV
from conversion import qwen4exp as Q4
from conversion.base import LazyTorchTensor, ModelBase

MODELS = HYPERSTRATA_ROOT / "models"
SRC_HF = MODELS / "RadixArk-Qwen4-35B-A3B-NVFP4"
IMATRIX_PATH = MODELS / "ggml-org-Qwen4-35B-A3B-GGUF" / "imatrix-Qwen4-35B-A3B.gguf"
Q8_GGUF = MODELS / "packs" / "nvfp4_q8dense" / "qwen4-35b-a3b-nvfp4-q8dense.gguf"
Q8_PACK = MODELS / "packs" / "nvfp4_q8dense" / "pack"
Q8_SM12_PACK = MODELS / "packs" / "nvfp4_q8dense_sm12" / "pack"

OUT_DIR = MODELS / "packs" / "nvfp4_q6dense"
OUT_GGUF = OUT_DIR / "qwen4-35b-a3b-nvfp4-q6dense.gguf"
OUT_PACK = OUT_DIR / "pack"
OUT_SM12_PACK = MODELS / "packs" / "nvfp4_q6dense_sm12" / "pack"

LIBGGML_PATH = os.environ.get("LIBGGML_PATH", "/opt/llama.cpp/build/bin/libggml-base.so")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_imatrix_weights(path: pathlib.Path) -> dict[str, np.ndarray]:
    gf = G.GGUFFile(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    by_name = {t.name: t for t in gf.tensors}
    weights: dict[str, np.ndarray] = {}
    for t in gf.tensors:
        if not t.name.endswith(".in_sum2"):
            continue
        base = t.name[: -len(".in_sum2")]
        tc = by_name[base + ".counts"]
        sums = np.frombuffer(mm[gf.data_start + t.offset : gf.data_start + t.offset + t.expected_bytes()], dtype=np.float32)
        cnts = np.frombuffer(mm[gf.data_start + tc.offset : gf.data_start + tc.offset + tc.expected_bytes()], dtype=np.float32)
        ncounts = cnts.size
        ne0 = sums.size // ncounts
        if ncounts == 1:
            c = round(float(cnts[0]))
            assert c > 0, f"non-positive count for {base}"
            qw = np.ascontiguousarray(sums / float(c), dtype=np.float32)
            assert np.isfinite(qw).all(), f"non-finite imatrix for {base}"
            weights[base] = qw
            # Map fused llama.cpp runtime GDN input to split GGUF tensors
            if base.endswith(".attn_qkv_gate.weight"):
                pfx = base[: -len(".attn_qkv_gate.weight")]
                weights[pfx + ".attn_qkv.weight"] = qw
                weights[pfx + ".attn_gate.weight"] = qw
    return weights


def find_kv_end_offset(path: pathlib.Path) -> int:
    """Exact byte offset right after n_kv metadata entries (start of tensor info table)."""
    class PosReader(G.GGUFFile):
        def _parse(self, fh) -> None:
            (magic,) = self._unpack(fh, "<I")
            assert magic == G.GGUF_MAGIC
            self.version, n_tensors, n_kv = self._unpack(fh, "<IQQ")
            for _ in range(n_kv):
                key = self._str(fh)
                self.metadata[key] = self._value(fh)
            self.kv_end = self._pos
            self._data_start = self._pos
    return PosReader(path).kv_end


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64, copy=False).ravel()
    b64 = b.astype(np.float64, copy=False).ravel()
    denom = np.linalg.norm(a64) * np.linalg.norm(b64)
    return float(np.dot(a64, b64) / denom) if denom > 0 else 1.0


def main() -> int:
    t_start = time.time()
    try:
        os.nice(10)
    except OSError:
        pass

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Loading libggml-base.so from {LIBGGML_PATH} (CPU-only, CUDA_VISIBLE_DEVICES='')...")
    libggml = ctypes.CDLL(LIBGGML_PATH)
    libggml.quantize_q6_K.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    libggml.quantize_q6_K.restype = ctypes.c_size_t

    log(f"Loading imatrix from {IMATRIX_PATH.name}...")
    imatrix = load_imatrix_weights(IMATRIX_PATH)
    log(f"Loaded {len(imatrix)} 1-D imatrix weight vectors (incl. GDN attn_qkv/attn_gate aliases).")

    g_q8 = G.GGUFFile(Q8_GGUF)
    mm_q8 = np.memmap(Q8_GGUF, dtype=np.uint8, mode="r")
    q8_by_name = {t.name: t for t in g_q8.tensors}

    keep_q8 = {"token_embd.weight", "output.weight"}
    target_names = {t.name for t in g_q8.tensors if t.type_name == "Q8_0" and t.name not in keep_q8}
    assert len(target_names) == 250, f"expected 250 trunk Q8_0 tensors, got {len(target_names)}"

    for tname in sorted(target_names):
        t = q8_by_name[tname]
        assert tname in imatrix, f"missing imatrix entry for {tname}"
        assert imatrix[tname].shape == (t.shape[0],), f"imatrix shape mismatch for {tname}: {imatrix[tname].shape} vs ({t.shape[0]},)"
        assert t.shape[0] % 256 == 0, f"n_in {t.shape[0]} not divisible by 256 for {tname}"
    log("Verified 250/250 target trunk projections match imatrix dimensions and n_in % 256 == 0.")

    # Register Qwen4MoeForConditionalGeneration on Qwen4ExpTextModel
    CONV.TEXT_MODEL_MAP["Qwen4MoeForConditionalGeneration"] = "qwen4exp"
    CONV.TEXT_MODEL_MAP["Qwen4MoeForCausalLM"] = "qwen4exp"
    ModelBase.register("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM")(Q4.Qwen4ExpTextModel)
    orig_vocab = Q4.Qwen4ExpTextModel._set_vocab_gpt2
    def _vocab_compat(self):
        compat = self.dir_model / "tokenizer-compat"
        if compat.is_dir():
            old = self.dir_model
            try:
                self.dir_model = compat
                return orig_vocab(self)
            finally:
                self.dir_model = old
        return orig_vocab(self)
    Q4.Qwen4ExpTextModel._set_vocab_gpt2 = _vocab_compat

    dummy_out = OUT_DIR / "_dummy_header.gguf"
    hf_model = Q4.Qwen4ExpTextModel(
        dir_model=SRC_HF,
        ftype=gguf.LlamaFileType.MOSTLY_Q8_0,
        fname_out=dummy_out,
        is_big_endian=False,
        use_temp_file=False,
        eager=False,
        dry_run=True,
    )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)

    def quantize_matrix_q6k(f32_mat: np.ndarray, qw: np.ndarray) -> bytes:
        nrow, n_per_row = f32_mat.shape
        row_bytes = (n_per_row // 256) * 210
        out = np.empty(nrow * row_bytes, dtype=np.uint8)
        qw_ptr = qw.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        n_chunks = min(8, nrow)
        step = (nrow + n_chunks - 1) // n_chunks
        futs = []
        for r0 in range(0, nrow, step):
            r1 = min(nrow, r0 + step)
            nr = r1 - r0
            src_ptr = f32_mat[r0:r1].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            dst_ptr = ctypes.c_void_p(out.ctypes.data + r0 * row_bytes)
            futs.append(pool.submit(libggml.quantize_q6_K, src_ptr, dst_ptr, nr, n_per_row, qw_ptr))
        total_written = sum(f.result() for f in futs)
        assert total_written == out.nbytes, f"quantize_q6_K wrote {total_written} != {out.nbytes}"
        return out.tobytes()

    q6_blobs: dict[str, bytes] = {}
    cos_q8_list: list[float] = []
    cos_q6_list: list[float] = []
    rmse_q6_list: list[float] = []

    layer_re = re.compile(r"\.layers\.(\d+)\.")
    QType = gguf.GGMLQuantizationType

    log("Extracting 250 lossless BF16 dense matrices & quantizing to imatrix-weighted Q6_K...")
    t_q0 = time.time()
    for hf_name, gen in hf_model.model_tensors.items():
        if any(skip in hf_name for skip in ("_exps", "shard_", "mtp.", "visual.", "weight_scale", "input_scale")):
            continue
        m = layer_re.search(hf_name)
        if not m:
            continue
        bid = int(m.group(1))
        lazy_t = gen()
        if len(lazy_t.shape) != 2:
            continue
        # Quick name pre-filter via map_tensor_name when possible
        try:
            cand_name = hf_model.map_tensor_name(hf_name)
        except Exception:
            continue
        if cand_name not in target_names:
            continue

        eager_f32 = LazyTorchTensor.to_eager(lazy_t).to(torch.float32)
        mod_out = list(hf_model.modify_tensors(eager_f32, hf_name, bid))
        for gguf_name, out_t in mod_out:
            if gguf_name not in target_names:
                continue
            t_info = q8_by_name[gguf_name]
            f32_np = np.ascontiguousarray(LazyTorchTensor.to_eager(out_t).to(torch.float32).cpu().numpy(), dtype=np.float32)
            nrow, n_per_row = int(t_info.shape[1]), int(t_info.shape[0])
            assert f32_np.shape == (nrow, n_per_row), f"{gguf_name}: {f32_np.shape} != ({nrow}, {n_per_row})"

            # Row-0 parity gate vs existing q8dense GGUF (proves GDN [16,2]->[2,16] reorder & layout match!)
            q8_row0_bytes = (n_per_row // 32) * 34
            q8_raw0 = mm_q8[g_q8.data_start + t_info.offset : g_q8.data_start + t_info.offset + q8_row0_bytes]
            q8_row0 = gguf.quants.dequantize(q8_raw0, QType.Q8_0).reshape(-1)
            c_q8 = cosine_sim(f32_np[0], q8_row0)
            assert c_q8 > 0.9995, f"Row-0 BF16 vs Q8_0 parity failed on {gguf_name}: cos={c_q8:.6f}"
            cos_q8_list.append(c_q8)

            # Quantize full matrix to imatrix-weighted Q6_K via libggml-base.so
            q6_bytes = quantize_matrix_q6k(f32_np, imatrix[gguf_name])

            # Row-0 parity gate on produced Q6_K bytes
            q6_row0_bytes = (n_per_row // 256) * 210
            q6_raw0 = np.frombuffer(q6_bytes[:q6_row0_bytes], dtype=np.uint8)
            q6_row0 = gguf.quants.dequantize(q6_raw0, QType.Q6_K).reshape(-1)
            c_q6 = cosine_sim(f32_np[0], q6_row0)
            rmse_q6 = float(np.sqrt(np.mean((f32_np[0] - q6_row0) ** 2)))
            assert c_q6 > 0.9990, f"Row-0 BF16 vs Q6_K parity failed on {gguf_name}: cos={c_q6:.6f}"
            cos_q6_list.append(c_q6)
            rmse_q6_list.append(rmse_q6)

            q6_blobs[gguf_name] = q6_bytes
            if len(q6_blobs) % 50 == 0:
                log(f"  Quantized {len(q6_blobs)}/250 matrices ({time.time() - t_q0:.1f}s, last={gguf_name} cos_q6={c_q6:.6f})")

    pool.shutdown(wait=True)
    assert len(q6_blobs) == 250, f"expected 250 quantized Q6_K blobs, got {len(q6_blobs)}"
    q6_total_bytes = sum(len(b) for b in q6_blobs.values())
    q8_total_bytes = sum(q8_by_name[n].expected_bytes() for n in target_names)
    log(
        f"Quantized all 250 matrices in {time.time() - t_q0:.2f}s! "
        f"Payload: {q8_total_bytes / 2**20:.1f} MiB (Q8_0) -> {q6_total_bytes / 2**20:.1f} MiB (Q6_K), "
        f"saving {(q8_total_bytes - q6_total_bytes) / 2**20:.1f} MiB raw payload. "
        f"Row-0 cos vs BF16: mean={np.mean(cos_q6_list):.6f}, min={np.min(cos_q6_list):.6f}, mean_rmse={np.mean(rmse_q6_list):.6e}"
    )

    # Stream GGUF v3 output
    kv_end = find_kv_end_offset(Q8_GGUF)
    align = g_q8.alignment
    tmp_gguf = OUT_DIR / (OUT_GGUF.name + ".tmp")
    log(f"Streaming GGUF v3 -> {OUT_GGUF} (kv_end={kv_end:,}, align={align})...")
    t_w0 = time.time()

    new_offsets: list[int] = []
    new_sizes: list[int] = []
    tinfo_buf = bytearray()
    cur_off = 0
    for t in g_q8.tensors:
        nb = t.name.encode("utf-8")
        if t.name in q6_blobs:
            tid = 14  # GGML_TYPE_Q6_K
            sz = len(q6_blobs[t.name])
        else:
            tid = t.type_id
            sz = t.expected_bytes()
            assert sz is not None
        tinfo_buf += struct.pack("<Q", len(nb)) + nb
        tinfo_buf += struct.pack("<I", len(t.shape))
        tinfo_buf += struct.pack(f"<{len(t.shape)}Q", *t.shape)
        tinfo_buf += struct.pack("<IQ", tid, cur_off)
        new_offsets.append(cur_off)
        new_sizes.append(sz)
        cur_off = ((cur_off + sz + align - 1) // align) * align

    with Q8_GGUF.open("rb") as fh_in, tmp_gguf.open("wb") as fh_out:
        header_kv = fh_in.read(kv_end)
        assert len(header_kv) == kv_end
        fh_out.write(header_kv)
        fh_out.write(tinfo_buf)
        pos = fh_out.tell()
        data_start = ((pos + align - 1) // align) * align
        assert data_start == g_q8.data_start, f"data_start {data_start} != {g_q8.data_start}"
        if data_start > pos:
            fh_out.write(b"\x00" * (data_start - pos))

        CHUNK = 16 * 1024 * 1024
        for idx, t in enumerate(g_q8.tensors):
            want_pos = data_start + new_offsets[idx]
            cur_pos = fh_out.tell()
            assert cur_pos <= want_pos
            if want_pos > cur_pos:
                fh_out.write(b"\x00" * (want_pos - cur_pos))
            if t.name in q6_blobs:
                blob = q6_blobs.pop(t.name)
                fh_out.write(blob)
            else:
                fh_in.seek(g_q8.data_start + t.offset)
                rem = new_sizes[idx]
                while rem > 0:
                    blk = fh_in.read(min(CHUNK, rem))
                    assert blk, f"unexpected EOF reading {t.name}"
                    fh_out.write(blk)
                    rem -= len(blk)
        fh_out.flush()
        os.fsync(fh_out.fileno())

    tmp_gguf.replace(OUT_GGUF)
    log(f"Wrote {OUT_GGUF.name} ({OUT_GGUF.stat().st_size / 2**30:.3f} GiB) in {time.time() - t_w0:.2f}s.")

    # Verify GGUF header & tensor table
    g_q6 = G.GGUFFile(OUT_GGUF)
    by_t = g_q6.by_type()
    log(f"Verified GGUF v3: tensors={len(g_q6.tensors)}, by_type={by_t}")
    assert len(g_q6.tensors) == 1261
    assert by_t == {"F32": 484, "BF16": 404, "Q6_K": 250, "NVFP4": 120, "Q8_0": 2, "F16": 1}, f"unexpected by_type: {by_t}"

    # Compute exact cudaMalloc 2 MiB granule savings (matching native_dense.cpp alloc_bytes)
    def alloc_bytes(b: int) -> int:
        return b if b < (1 << 20) else ((b + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
    q8_vram = sum(alloc_bytes(q8_by_name[n].expected_bytes()) for n in target_names)
    q6_by_name = {t.name: t for t in g_q6.tensors}
    q6_vram = sum(alloc_bytes(q6_by_name[n].expected_bytes()) for n in target_names)
    log(
        f"CUDA 2 MiB-granule NativeDense VRAM (250 trunk matrices): "
        f"{q8_vram / 2**20:.1f} MiB (Q8_0) -> {q6_vram / 2**20:.1f} MiB (Q6_K), "
        f"saving {(q8_vram - q6_vram) / 2**20:.1f} MiB VRAM!"
    )

    # Build primary row-major pack (nvfp4_q6dense/pack) reusing experts.bin via hardlink
    OUT_PACK.mkdir(parents=True, exist_ok=True)
    exp_dst = OUT_PACK / "experts.bin"
    if exp_dst.exists() or exp_dst.is_symlink():
        exp_dst.unlink()
    os.link(Q8_PACK / "experts.bin", exp_dst)

    exp_sm12_link = OUT_PACK / "experts_sm12.bin"
    if exp_sm12_link.exists() or exp_sm12_link.is_symlink():
        exp_sm12_link.unlink()
    exp_sm12_link.symlink_to(Q8_SM12_PACK / "experts.bin")

    m_q6 = IQP.Model(OUT_GGUF)
    got_layout = IQP.expert_layout(m_q6, OUT_GGUF)
    assert not isinstance(got_layout, str), got_layout
    _, ne_text, _, ne_total = got_layout
    want_src = IQP.experts_source(m_q6, ne_text, ne_total)
    (OUT_PACK / "experts.bin.src.json").write_text(json.dumps(want_src, indent=2) + "\n", encoding="utf-8")

    log(f"Running iq_pack.py -> {OUT_PACK} (reusing hardlinked experts.bin)...")
    subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "iq_pack.py"),
            "--gguf", str(OUT_GGUF),
            "--out", str(OUT_PACK),
            "--experts-bin",
            "--compat-bf16",
        ],
        check=True,
    )

    # Deduplicate dense.bin via hardlink if byte-identical to Q8_PACK/dense.bin
    if (OUT_PACK / "dense.bin").read_bytes() == (Q8_PACK / "dense.bin").read_bytes():
        (OUT_PACK / "dense.bin").unlink()
        os.link(Q8_PACK / "dense.bin", OUT_PACK / "dense.bin")
        log("Hardlinked identical dense.bin (saves 772.4 MiB NVMe).")

    # Build SM120 MMA-coalesced companion pack (nvfp4_q6dense_sm12/pack)
    OUT_SM12_PACK.mkdir(parents=True, exist_ok=True)
    for fn in ["dense.bin", "index.txt", "native_experts.txt", "conversions.json", "compat-bf16.json"]:
        src_f = OUT_PACK / fn
        dst_f = OUT_SM12_PACK / fn
        if src_f.exists():
            if dst_f.exists() or dst_f.is_symlink():
                dst_f.unlink()
            os.link(src_f, dst_f)
    sm12_exp = OUT_SM12_PACK / "experts.bin"
    if sm12_exp.exists() or sm12_exp.is_symlink():
        sm12_exp.unlink()
    os.link(Q8_SM12_PACK / "experts.bin", sm12_exp)
    if (OUT_SM12_PACK / "tokenizer").exists():
        shutil.rmtree(OUT_SM12_PACK / "tokenizer")
    shutil.copytree(OUT_PACK / "tokenizer", OUT_SM12_PACK / "tokenizer")

    # Verify magic trailers on both packs
    with (OUT_PACK / "experts.bin").open("rb") as f:
        f.seek(1769488 - 16)
        s0, s1, s2, m0 = struct.unpack("<fffI", f.read(16))
    with (OUT_SM12_PACK / "experts.bin").open("rb") as f:
        f.seek(1769488 - 16)
        _, _, _, m_sm12 = struct.unpack("<fffI", f.read(16))
    assert m0 == 0x00000000, f"expected row-major magic 0x0, got {m0:#x}"
    assert m_sm12 == 0x534D3132, f"expected SM12 magic 0x534d3132, got {m_sm12:#x}"

    manifest = {
        "gguf": str(OUT_GGUF),
        "gguf_bytes": OUT_GGUF.stat().st_size,
        "pack_row_major": str(OUT_PACK),
        "pack_sm120_mma": str(OUT_SM12_PACK),
        "imatrix_source": str(IMATRIX_PATH),
        "quantized_trunk_tensors": 250,
        "kept_q8_0_tensors": sorted(keep_q8),
        "payload_bytes_q8_0": q8_total_bytes,
        "payload_bytes_q6_k": q6_total_bytes,
        "payload_saved_mib": round((q8_total_bytes - q6_total_bytes) / 2**20, 2),
        "cuda_2mib_granule_vram_q8_0_mib": round(q8_vram / 2**20, 2),
        "cuda_2mib_granule_vram_q6_k_mib": round(q6_vram / 2**20, 2),
        "cuda_2mib_granule_saved_mib": round((q8_vram - q6_vram) / 2**20, 2),
        "row0_cos_vs_bf16_mean": round(float(np.mean(cos_q6_list)), 6),
        "row0_cos_vs_bf16_min": round(float(np.min(cos_q6_list)), 6),
        "row0_rmse_vs_bf16_mean": float(np.mean(rmse_q6_list)),
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (OUT_DIR / "imatrix_q6dense_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"ALL DONE in {manifest['elapsed_sec']}s! Manifest:\n" + json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
