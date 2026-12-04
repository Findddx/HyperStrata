#!/usr/bin/env python3
"""CPU-only builder for /opt/hyperstrata/models/packs/nvfp4_q4kdense_sm12/ (& nvfp4_q4kdense/):
- Quantizes the 230 large dense trunk 2D projections (attn_qkv, attn_gate, ssm_out, attn_q,
  attn_output, ffn_{gate,up,down}_shexp; 1.384B params, n_in % 256 == 0) directly from lossless
  source BF16 in RadixArk-Qwen4-35B-A3B-NVFP4 to imatrix-guided Q4_K via libggml-base.so.
- Keeps the 20 small QSA attn_k & attn_v [2048, 512] projections in imatrix-guided Q6_K for KV fidelity.
- Keeps output.weight ([2048, 248320]) & token_embd.weight in Q8_0 (1,625 GB/s lm_head), plus all
  BF16 HC/routers/gates, F32 norms/scales, F16 ple_conv1d, and 120 NVFP4 expert tensors untouched.
- Builds both SM120 MMA-coalesced (nvfp4_q4kdense_sm12/pack, magic=0x534D3132) and row-major
  (nvfp4_q4kdense/pack, magic=0x00000000) Strata q4_lite packs with hardlinked experts.bin & dense.bin.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["TORCH_NUM_THREADS"] = "8"

import concurrent.futures
import ctypes
import json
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
Q6_GGUF = MODELS / "packs" / "nvfp4_q6dense" / "qwen4-35b-a3b-nvfp4-q6dense.gguf"
Q8_PACK = MODELS / "packs" / "nvfp4_q8dense" / "pack"
Q8_SM12_PACK = MODELS / "packs" / "nvfp4_q8dense_sm12" / "pack"

OUT_BASE_DIR = MODELS / "packs" / "nvfp4_q4kdense"
OUT_SM12_DIR = MODELS / "packs" / "nvfp4_q4kdense_sm12"
GGUF_NAME = "qwen4-35b-a3b-nvfp4-q4kdense.gguf"
OUT_GGUF = OUT_BASE_DIR / GGUF_NAME
OUT_SM12_GGUF_LINK = OUT_SM12_DIR / GGUF_NAME
OUT_PACK = OUT_BASE_DIR / "pack"
OUT_SM12_PACK = OUT_SM12_DIR / "pack"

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
        if cnts.size == 1:
            c = round(float(cnts[0]))
            assert c > 0
            qw = np.ascontiguousarray(sums / float(c), dtype=np.float32)
            assert np.isfinite(qw).all()
            weights[base] = qw
            if base.endswith(".attn_qkv_gate.weight"):
                pfx = base[: -len(".attn_qkv_gate.weight")]
                weights[pfx + ".attn_qkv.weight"] = qw
                weights[pfx + ".attn_gate.weight"] = qw
    return weights


def find_kv_end_offset(path: pathlib.Path) -> int:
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


def cosine_sim(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    a64 = a.astype(np.float64, copy=False).ravel()
    b64 = b.astype(np.float64, copy=False).ravel()
    if w is not None:
        sw = np.sqrt(np.maximum(w.astype(np.float64, copy=False).ravel(), 1e-30))
        a64 = a64 * sw
        b64 = b64 * sw
    denom = np.linalg.norm(a64) * np.linalg.norm(b64)
    return float(np.dot(a64, b64) / denom) if denom > 0 else 1.0


def main() -> int:
    t_start = time.time()
    try:
        os.nice(10)
    except OSError:
        pass

    OUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_SM12_DIR.mkdir(parents=True, exist_ok=True)

    libggml = ctypes.CDLL(LIBGGML_PATH)
    for fn_name in ("quantize_q4_K", "quantize_q5_K", "quantize_q6_K"):
        fn = getattr(libggml, fn_name)
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        fn.restype = ctypes.c_size_t

    imatrix = load_imatrix_weights(IMATRIX_PATH)
    g_q8 = G.GGUFFile(Q8_GGUF)
    mm_q8 = np.memmap(Q8_GGUF, dtype=np.uint8, mode="r")
    q8_by_name = {t.name: t for t in g_q8.tensors}

    g_q6 = G.GGUFFile(Q6_GGUF)
    q6_by_name = {t.name: t for t in g_q6.tensors}

    keep_q8 = {"token_embd.weight", "output.weight"}
    target_names = {t.name for t in g_q8.tensors if t.type_name == "Q8_0" and t.name not in keep_q8}
    assert len(target_names) == 250

    q6_kv_names = {n for n in target_names if n.endswith((".attn_k.weight", ".attn_v.weight"))}
    q4k_names = target_names - q6_kv_names
    assert len(q6_kv_names) == 20 and len(q4k_names) == 230
    log(f"Policy: {len(q4k_names)} large trunk matrices -> imatrix Q4_K; {len(q6_kv_names)} QSA attn_k/v -> imatrix Q6_K; {len(keep_q8)} -> Q8_0.")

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

    dummy_out = OUT_BASE_DIR / "_dummy_header.gguf"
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

    def quantize_matrix(f32_mat: np.ndarray, qw: np.ndarray, qtype: str) -> bytes:
        nrow, n_per_row = f32_mat.shape
        blk_bytes = 144 if qtype == "Q4_K" else (176 if qtype == "Q5_K" else 210)
        fn = getattr(libggml, f"quantize_{qtype.lower().replace('_k', '_K')}")
        row_bytes = (n_per_row // 256) * blk_bytes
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
            futs.append(pool.submit(fn, src_ptr, dst_ptr, nr, n_per_row, qw_ptr))
        total_written = sum(f.result() for f in futs)
        assert total_written == out.nbytes
        return out.tobytes()

    blobs: dict[str, tuple[int, bytes]] = {}
    raw_cos_list: list[float] = []
    iw_cos_list: list[float] = []
    rmse_list: list[float] = []
    low_raw_cos: list[tuple[str, float, float]] = []

    layer_re = re.compile(r"\.layers\.(\d+)\.")
    QType = gguf.GGMLQuantizationType

    log("Extracting 250 lossless BF16 dense matrices & quantizing (230 Q4_K + 20 Q6_K)...")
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
            assert f32_np.shape == (nrow, n_per_row)

            # Row-0 layout check against q8dense
            q8_row0_bytes = (n_per_row // 32) * 34
            q8_raw0 = mm_q8[g_q8.data_start + t_info.offset : g_q8.data_start + t_info.offset + q8_row0_bytes]
            q8_row0 = gguf.quants.dequantize(q8_raw0, QType.Q8_0).reshape(-1)
            assert cosine_sim(f32_np[0], q8_row0) > 0.9995

            is_kv = gguf_name in q6_kv_names
            qt_str = "Q6_K" if is_kv else "Q4_K"
            tid = 14 if is_kv else 12
            blk_b = 210 if is_kv else 144
            gg_qt = QType.Q6_K if is_kv else QType.Q4_K

            qw = imatrix[gguf_name]
            q_bytes = quantize_matrix(f32_np, qw, qt_str)

            row0_bytes = (n_per_row // 256) * blk_b
            # Sample up to 16 evenly spaced rows for stable matrix cosine check
            step_r = max(1, nrow // 16)
            sample_idx = list(range(0, nrow, step_r))[:16]
            raw_sample = np.concatenate([np.frombuffer(q_bytes[r * row0_bytes : (r + 1) * row0_bytes], dtype=np.uint8) for r in sample_idx])
            deq_sample = gguf.quants.dequantize(raw_sample, gg_qt).reshape(len(sample_idx), n_per_row)
            f32_sample = f32_np[sample_idx]
            c_raw = cosine_sim(f32_sample, deq_sample)
            if not is_kv and c_raw < 0.9935:
                # UD-Q4_K_XL dynamic outlier promotion -> imatrix Q5_K
                qt_str, tid, blk_b, gg_qt = "Q5_K", 13, 176, QType.Q5_K
                q_bytes = quantize_matrix(f32_np, qw, qt_str)
                row0_bytes = (n_per_row // 256) * blk_b
                raw_sample = np.concatenate([np.frombuffer(q_bytes[r * row0_bytes : (r + 1) * row0_bytes], dtype=np.uint8) for r in sample_idx])
                deq_sample = gguf.quants.dequantize(raw_sample, gg_qt).reshape(len(sample_idx), n_per_row)
                c_raw = cosine_sim(f32_sample, deq_sample)
            c_iw = cosine_sim(f32_sample, deq_sample, np.broadcast_to(qw, f32_sample.shape))
            rmse = float(np.sqrt(np.mean((f32_sample - deq_sample) ** 2)))
            assert c_raw > 0.990, f"Parity check failed on {gguf_name}: raw={c_raw:.6f}, iw={c_iw:.6f}"
            raw_cos_list.append(c_raw)
            iw_cos_list.append(c_iw)
            rmse_list.append(rmse)
            if c_raw < 0.996:
                low_raw_cos.append((gguf_name, qt_str, round(c_raw, 6), round(c_iw, 6)))

            blobs[gguf_name] = (tid, q_bytes)
            if len(blobs) % 50 == 0:
                log(f"  Quantized {len(blobs)}/250 ({time.time() - t_q0:.1f}s, last={gguf_name} [{qt_str}] raw_cos={c_raw:.6f} imatrix_cos={c_iw:.6f})")

    pool.shutdown(wait=True)
    if dummy_out.exists():
        dummy_out.unlink()
    assert len(blobs) == 250

    q4k_total_bytes = sum(len(b) for _, b in blobs.values())
    q6_total_bytes = sum(q6_by_name[n].expected_bytes() for n in target_names)
    q8_total_bytes = sum(q8_by_name[n].expected_bytes() for n in target_names)
    log(
        f"Quantized all 250 matrices in {time.time() - t_q0:.2f}s!\n"
        f"  Active trunk payload: {q8_total_bytes / 1e6:.2f} MB (Q8_0) -> {q6_total_bytes / 1e6:.2f} MB (Q6_K) -> {q4k_total_bytes / 1e6:.2f} MB (Q4_K+Q6_K_KV)\n"
        f"  Saved vs Q6_K: {(q6_total_bytes - q4k_total_bytes) / 1e6:.2f} MB ({(q6_total_bytes - q4k_total_bytes) / 2**20:.2f} MiB)/window\n"
        f"  Saved vs Q8_0: {(q8_total_bytes - q4k_total_bytes) / 1e6:.2f} MB ({(q8_total_bytes - q4k_total_bytes) / 2**20:.2f} MiB)/window\n"
        f"  Row-0 unweighted cos vs BF16: mean={np.mean(raw_cos_list):.6f}, min={np.min(raw_cos_list):.6f} ({250 - len(low_raw_cos)}/250 >= 0.996)\n"
        f"  Row-0 imatrix-weighted cos vs BF16: mean={np.mean(iw_cos_list):.6f}, min={np.min(iw_cos_list):.6f}"
    )

    kv_end = find_kv_end_offset(Q8_GGUF)
    align = g_q8.alignment
    tmp_gguf = OUT_BASE_DIR / (GGUF_NAME + ".tmp")
    log(f"Streaming GGUF v3 -> {OUT_GGUF}...")
    t_w0 = time.time()

    new_offsets: list[int] = []
    new_sizes: list[int] = []
    tinfo_buf = bytearray()
    cur_off = 0
    for t in g_q8.tensors:
        nb = t.name.encode("utf-8")
        if t.name in blobs:
            tid, bdata = blobs[t.name]
            sz = len(bdata)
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
        fh_out.write(header_kv)
        fh_out.write(tinfo_buf)
        pos = fh_out.tell()
        data_start = ((pos + align - 1) // align) * align
        assert data_start == g_q8.data_start
        if data_start > pos:
            fh_out.write(b"\x00" * (data_start - pos))

        CHUNK = 16 * 1024 * 1024
        for idx, t in enumerate(g_q8.tensors):
            want_pos = data_start + new_offsets[idx]
            cur_pos = fh_out.tell()
            if want_pos > cur_pos:
                fh_out.write(b"\x00" * (want_pos - cur_pos))
            if t.name in blobs:
                _, blob = blobs.pop(t.name)
                fh_out.write(blob)
            else:
                fh_in.seek(g_q8.data_start + t.offset)
                rem = new_sizes[idx]
                while rem > 0:
                    blk = fh_in.read(min(CHUNK, rem))
                    assert blk
                    fh_out.write(blk)
                    rem -= len(blk)
        fh_out.flush()
        os.fsync(fh_out.fileno())

    tmp_gguf.replace(OUT_GGUF)
    if OUT_SM12_GGUF_LINK.exists() or OUT_SM12_GGUF_LINK.is_symlink():
        OUT_SM12_GGUF_LINK.unlink()
    os.link(OUT_GGUF, OUT_SM12_GGUF_LINK)
    log(f"Wrote {OUT_GGUF} (hardlinked at {OUT_SM12_GGUF_LINK}, {OUT_GGUF.stat().st_size / 2**30:.3f} GiB) in {time.time() - t_w0:.2f}s.")

    g_q4 = G.GGUFFile(OUT_GGUF)
    by_t = g_q4.by_type()
    log(f"Verified GGUF v3: tensors={len(g_q4.tensors)}, by_type={by_t}")
    assert len(g_q4.tensors) == 1261
    assert sum(by_t.get(k, 0) for k in ("Q4_K", "Q5_K", "Q6_K")) == 250 and by_t.get("Q8_0") == 2 and by_t.get("NVFP4") == 120, f"unexpected by_type: {by_t}"

    def alloc_bytes(b: int) -> int:
        return b if b < (1 << 20) else ((b + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
    q8_vram = sum(alloc_bytes(q8_by_name[n].expected_bytes()) for n in target_names)
    q6_vram = sum(alloc_bytes(q6_by_name[n].expected_bytes()) for n in target_names)
    q4_by_name = {t.name: t for t in g_q4.tensors}
    q4_vram = sum(alloc_bytes(q4_by_name[n].expected_bytes()) for n in target_names)
    log(
        f"CUDA 2 MiB-granule NativeDense VRAM: {q8_vram / 2**20:.1f} MiB (Q8_0) -> {q6_vram / 2**20:.1f} MiB (Q6_K) -> {q4_vram / 2**20:.1f} MiB (Q4_K+Q6_K_KV), "
        f"saving {(q6_vram - q4_vram) / 2**20:.1f} MiB vs Q6_K and {(q8_vram - q4_vram) / 2**20:.1f} MiB vs Q8_0!"
    )

    # Build row-major pack (nvfp4_q4kdense/pack) reusing experts.bin via hardlink
    OUT_PACK.mkdir(parents=True, exist_ok=True)
    exp_dst = OUT_PACK / "experts.bin"
    if exp_dst.exists() or exp_dst.is_symlink():
        exp_dst.unlink()
    os.link(Q8_PACK / "experts.bin", exp_dst)

    exp_sm12_link = OUT_PACK / "experts_sm12.bin"
    if exp_sm12_link.exists() or exp_sm12_link.is_symlink():
        exp_sm12_link.unlink()
    exp_sm12_link.symlink_to(Q8_SM12_PACK / "experts.bin")

    m_q4 = IQP.Model(OUT_GGUF)
    got_layout = IQP.expert_layout(m_q4, OUT_GGUF)
    assert not isinstance(got_layout, str), got_layout
    _, ne_text, _, ne_total = got_layout
    want_src = IQP.experts_source(m_q4, ne_text, ne_total)
    (OUT_PACK / "experts.bin.src.json").write_text(json.dumps(want_src, indent=2) + "\n", encoding="utf-8")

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

    if (OUT_PACK / "dense.bin").read_bytes() == (Q8_PACK / "dense.bin").read_bytes():
        (OUT_PACK / "dense.bin").unlink()
        os.link(Q8_PACK / "dense.bin", OUT_PACK / "dense.bin")

    # Build SM120 MMA-coalesced pack (nvfp4_q4kdense_sm12/pack)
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

    with (OUT_PACK / "experts.bin").open("rb") as f:
        f.seek(1769488 - 16)
        _, _, _, m0 = struct.unpack("<fffI", f.read(16))
    with (OUT_SM12_PACK / "experts.bin").open("rb") as f:
        f.seek(1769488 - 16)
        _, _, _, m_sm12 = struct.unpack("<fffI", f.read(16))
    assert m0 == 0x00000000 and m_sm12 == 0x534D3132

    manifest = {
        "gguf": str(OUT_SM12_GGUF_LINK),
        "gguf_alt": str(OUT_GGUF),
        "gguf_bytes": OUT_GGUF.stat().st_size,
        "pack_sm120_mma": str(OUT_SM12_PACK),
        "pack_row_major": str(OUT_PACK),
        "imatrix_source": str(IMATRIX_PATH),
        "by_type": by_t,
        "kept_q8_0_tensors": sorted(keep_q8),
        "payload_bytes_q8_0": q8_total_bytes,
        "payload_bytes_q6_k": q6_total_bytes,
        "payload_bytes_q4k_mix": q4k_total_bytes,
        "saved_vs_q6k_mb": round((q6_total_bytes - q4k_total_bytes) / 1e6, 2),
        "saved_vs_q6k_mib": round((q6_total_bytes - q4k_total_bytes) / 2**20, 2),
        "saved_vs_q80_mb": round((q8_total_bytes - q4k_total_bytes) / 1e6, 2),
        "saved_vs_q80_mib": round((q8_total_bytes - q4k_total_bytes) / 2**20, 2),
        "cuda_2mib_granule_vram_q8_0_mib": round(q8_vram / 2**20, 2),
        "cuda_2mib_granule_vram_q6_k_mib": round(q6_vram / 2**20, 2),
        "cuda_2mib_granule_vram_q4k_mib": round(q4_vram / 2**20, 2),
        "cuda_2mib_granule_saved_vs_q6k_mib": round((q6_vram - q4_vram) / 2**20, 2),
        "cuda_2mib_granule_saved_vs_q80_mib": round((q8_vram - q4_vram) / 2**20, 2),
        "row0_raw_cos_mean": round(float(np.mean(raw_cos_list)), 6),
        "row0_raw_cos_min": round(float(np.min(raw_cos_list)), 6),
        "row0_raw_cos_ge_0996_count": 250 - len(low_raw_cos),
        "row0_imatrix_weighted_cos_mean": round(float(np.mean(iw_cos_list)), 6),
        "row0_imatrix_weighted_cos_min": round(float(np.min(iw_cos_list)), 6),
        "row0_rmse_mean": float(np.mean(rmse_list)),
        "low_raw_cos_samples": low_raw_cos[:10],
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (OUT_SM12_DIR / "imatrix_q4kdense_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (OUT_BASE_DIR / "imatrix_q4kdense_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"ALL DONE in {manifest['elapsed_sec']}s! Manifest:\n" + json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
