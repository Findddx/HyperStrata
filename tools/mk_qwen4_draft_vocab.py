#!/usr/bin/env python3
"""Build Qwen4-native DFlash2 draft vocabulary files (little-endian int32 sorted token IDs).

Qwen4-35B-A3B uses a 248,320-token BPE vocabulary whose token IDs differ completely
from Qwen3.8. Reusing a Qwen3.8 draft_vocab_en.bin drops 2.3%-6.1% of common English,
technical, and math tokens (breaking DFlash2 draft chains mid-block).

Usage:
  python mk_qwen4_draft_vocab.py --tokenizer /path/to/tokenizer.json --out-dir /opt/hyperstrata/models/dflash2
"""
import argparse
import json
import os
import struct


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def classify_vocab(tok_path: str, vocab_size: int = 248320):
    with open(tok_path, "r", encoding="utf-8") as f:
        t = json.load(f)
    vocab = t["model"]["vocab"]
    id2tok = {v: k for k, v in vocab.items()}
    added_ids = set()
    for x in t.get("added_tokens", []):
        id2tok[x["id"]] = x["content"]
        added_ids.add(x["id"])

    u2b = {v: k for k, v in bytes_to_unicode().items()}
    cats = {}
    for tid in range(vocab_size):
        if tid in added_ids or tid >= 248044:
            cats[tid] = "special"
            continue
        s = id2tok.get(tid)
        if s is None:
            cats[tid] = "unused"
            continue
        try:
            txt = bytes(u2b[c] for c in s).decode("utf-8", errors="strict")
        except Exception:
            cats[tid] = "byte_frag"
            continue
        if not txt:
            cats[tid] = "ascii"
            continue
        max_cp = max(ord(ch) for ch in txt)
        if max_cp < 128:
            cats[tid] = "ascii"
        elif max_cp < 0x0250:
            cats[tid] = "latin"
        elif max_cp < 0x0500:
            cats[tid] = "greek_cyr"
        elif max_cp < 0x3000:
            cats[tid] = "math_sym"
        elif any(
            0x4E00 <= ord(ch) <= 0x9FFF
            or 0x3000 <= ord(ch) <= 0x30FF
            or 0xFF00 <= ord(ch) <= 0xFFEF
            for ch in txt
        ):
            cats[tid] = "cjk"
        else:
            cats[tid] = "other"
    return cats


def write_bin(path: str, ids: list[int]):
    ids_sorted = sorted(set(ids))
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(ids_sorted)}i", *ids_sorted))
    mb = len(ids_sorted) * 1152 / 1048576.0
    print(f"wrote {path}: {len(ids_sorted)} tokens (NVFP4 draft head = {mb:.1f} MiB)")


def main():
    root = os.environ.get("HYPERSTRATA_ROOT", "/opt/hyperstrata")
    default_tok = f"{root}/models/RadixArk-Qwen4-35B-A3B-NVFP4/tokenizer.json"
    compat_tok = f"{root}/models/RadixArk-Qwen4-35B-A3B-NVFP4/tokenizer-compat/tokenizer.json"
    if not os.path.exists(default_tok) and os.path.exists(compat_tok):
        default_tok = compat_tok
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=default_tok)
    ap.add_argument("--out-dir", default=f"{root}/models/dflash2")
    ap.add_argument("--vocab-size", type=int, default=248320)
    args = ap.parse_args()

    cats = classify_vocab(args.tokenizer, args.vocab_size)
    special = [i for i in range(args.vocab_size) if cats[i] == "special"]
    en_pool = [
        i
        for i in range(args.vocab_size)
        if cats[i] in ("ascii", "math_sym", "latin", "greek_cyr")
    ]
    ascii_lat_sym = [
        i
        for i in range(args.vocab_size)
        if cats[i] in ("ascii", "latin", "math_sym", "special")
    ]

    os.makedirs(args.out_dir, exist_ok=True)
    # 1. Compact 98,304-token Qwen4 EN+Math+Code+Special vocab (108.0 MiB NVFP4)
    write_bin(
        os.path.join(args.out_dir, "draft_vocab_qwen4_96k.bin"),
        en_pool[: 98304 - len(special)] + special,
    )
    # 2. Balanced 131,072-token Qwen4 EN+Math+Code+Special vocab (144.0 MiB NVFP4)
    write_bin(
        os.path.join(args.out_dir, "draft_vocab_qwen4_en.bin"),
        en_pool[: 131072 - len(special)] + special,
    )
    # 3. Complete 161,220-token Qwen4 ASCII+Latin+Math/Symbols+Special vocab (177.1 MiB NVFP4, 0/2048 misses)
    write_bin(
        os.path.join(args.out_dir, "draft_vocab_qwen4_160k.bin"),
        ascii_lat_sym,
    )
    # 4. Multilingual 196,608-token Qwen4 EN+Math+Top35K CJK+Special vocab (216.0 MiB NVFP4)
    cjk_pool = [i for i in range(args.vocab_size) if cats[i] == "cjk"]
    write_bin(
        os.path.join(args.out_dir, "draft_vocab_qwen4_multi.bin"),
        ascii_lat_sym + cjk_pool[: 196608 - len(ascii_lat_sym)],
    )


if __name__ == "__main__":
    main()
