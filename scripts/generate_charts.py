#!/usr/bin/env python3
"""Publication-grade SVG figure generator for HyperStrata.

Palette: Mineral Prussian & Celadon Observatory (#FFFFFF pure white canvas,
92:6:2 visual restraint, 1px #E2E8F0 hairlines, hidden top/right spines,
zero solid pastel card fills, tabular numerals).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PAL = {
    "bg": "#FFFFFF",
    "ink": "#0F2942",
    "ink_sec": "#334E68",
    "ink_muted": "#627D98",
    "axis": "#829AB1",
    "grid": "#E2E8F0",
    "primary": "#0F3557",
    "secondary": "#1F7A73",
    "cobalt": "#1D5B8C",
    "amber": "#B45309",
    "slate": "#94A3B8",
    "slate_light": "#CBD5E1",
}

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

DEFAULT_METRICS = {
    "c1_math": 928.57,
    "c1_mean": 693.10,
    "c1_dialogue": 677.39,
    "c1_long_synth": 622.89,
    "c1_code": 543.56,
    "c1_t06_mean": 534.68,
    "sglang_5090_peak": 512.10,
    "sglang_pro6000_c1": 320.30,
    "e2e_q8": 460.26,
    "e2e_q6": 424.04,
    "e2e_sglang": 248.74,
    "ttft_q8": 0.493,
    "ttft_q6": 0.580,
    "ttft_sglang": 1.381,
    "conc_levels": [1, 4, 8, 16, 32, 64],
    "conc_w4a4": [271.9, 616.1, 859.8, 982.7, 1084.4, 1102.9],
    "conc_df2": [443.7, 495.8, 658.5, 838.8, 853.1, None],
}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_benchmark_svg(m: dict) -> str:
    w, h = 1200, 470
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{PAL["bg"]};font-family:{FONT};font-variant-numeric:tabular-nums;">',
        f'<rect width="{w}" height="{h}" fill="{PAL["bg"]}"/>',
        # Header
        f'<text x="36" y="32" font-size="17" font-weight="700" fill="{PAL["ink"]}">'
        f'HyperStrata vs. Official SGLang Cookbook — Qwen4-35B-A3B on 32 GB Blackwell (SM120a)</text>',
        f'<text x="36" y="52" font-size="11.2" fill="{PAL["ink_muted"]}">'
        f'Hardware-mutex verified, dual-clock SSE (&lt;= 0.48% delta), 100% VRAM-resident experts, lossless speculation</text>',
        # Frameless legend (top right)
        f'<circle cx="771" cy="48" r="4.5" fill="{PAL["primary"]}"/>',
        f'<text x="781" y="52" font-size="11" font-weight="600" fill="{PAL["ink_sec"]}">HyperStrata (RTX 5090 32GB)</text>',
        f'<circle cx="956" cy="48" r="4.5" fill="{PAL["slate"]}"/>',
        f'<text x="966" y="52" font-size="11" fill="{PAL["ink_sec"]}">SGLang (RTX 5090 32GB)</text>',
        f'<circle cx="1112" cy="48" r="4.5" fill="{PAL["amber"]}"/>',
        f'<text x="1122" y="52" font-size="11" fill="{PAL["ink_sec"]}">Limit / Bar</text>',
        f'<line x1="36" y1="66" x2="1164" y2="66" stroke="{PAL["grid"]}" stroke-width="1"/>',
    ]

    # ---------------- Panel A: Single-Stream Decode (x=36..430) ----------------
    out.append(f'<text x="36" y="92" font-size="13" font-weight="700" fill="{PAL["ink"]}">A. Single-Stream Decode (c=1, tok/s)</text>')
    out.append(f'<text x="36" y="108" font-size="10.5" fill="{PAL["ink_muted"]}">4 non-trivial domains (&gt;= 512 tok), lossless T=0 &amp; ShareGPT T=0.6</text>')

    ax_x0, ax_x1 = 166, 392
    ax_y0, ax_y1 = 132, 422
    max_tok = 1020.0

    def x_tok(v: float) -> float:
        return ax_x0 + (v / max_tok) * (ax_x1 - ax_x0)

    for gv in [0, 300, 600, 900]:
        gx = x_tok(gv)
        out.append(f'<line x1="{gx:.1f}" y1="{ax_y0}" x2="{gx:.1f}" y2="{ax_y1}" stroke="{PAL["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{ax_y1 + 16}" text-anchor="middle" font-size="10" fill="{PAL["ink_muted"]}">{gv}</text>')

    # SGLang 512.1 reference dashed line
    bx = x_tok(m["sglang_5090_peak"])
    out.append(f'<line x1="{bx:.1f}" y1="{ax_y0 - 6}" x2="{bx:.1f}" y2="{ax_y1}" stroke="{PAL["amber"]}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    out.append(f'<text x="{bx:.1f}" y="{ax_y0 - 10}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{PAL["amber"]}">512.1 SGLang Peak</text>')

    rows_a = [
        ("Math Derivation", m["c1_math"], PAL["primary"], True),
        ("4-Domain Mean", m["c1_mean"], PAL["secondary"], True),
        ("Tech Dialogue", m["c1_dialogue"], PAL["primary"], False),
        ("6.3K Doc Synth", m["c1_long_synth"], PAL["primary"], False),
        ("Code Synthesis", m["c1_code"], PAL["primary"], False),
        ("ShareGPT (T=0.6)", m["c1_t06_mean"], PAL["cobalt"], False),
        ("SGLang 5090 Peak", m["sglang_5090_peak"], PAL["slate"], False),
        ("SGLang PRO 6000", m["sglang_pro6000_c1"], PAL["slate_light"], False),
    ]
    step_y = (ax_y1 - ax_y0) / len(rows_a)
    for idx, (label, val, col, bold) in enumerate(rows_a):
        cy = ax_y0 + (idx + 0.5) * step_y
        bh = 16
        bw = max(2.0, x_tok(val) - ax_x0)
        fw = "700" if bold else "500"
        lcol = PAL["ink"] if bold else PAL["ink_sec"]
        out.append(f'<text x="{ax_x0 - 8}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" font-weight="{fw}" fill="{lcol}">{esc(label)}</text>')
        out.append(f'<rect x="{ax_x0}" y="{cy - bh/2:.1f}" width="{bw:.1f}" height="{bh}" rx="2.5" fill="{col}"/>')
        out.append(f'<rect x="{ax_x0 + bw + 4:.1f}" y="{cy - 7:.1f}" width="36" height="14" fill="{PAL["bg"]}" opacity="0.92"/>')
        out.append(f'<text x="{ax_x0 + bw + 6:.1f}" y="{cy + 4:.1f}" font-size="11" font-weight="{fw}" fill="{lcol}">{val:.1f}</text>')

    out.append(f'<line x1="{ax_x0}" y1="{ax_y0}" x2="{ax_x0}" y2="{ax_y1}" stroke="{PAL["axis"]}" stroke-width="1"/>')
    out.append(f'<line x1="{ax_x0}" y1="{ax_y1}" x2="{ax_x1}" y2="{ax_y1}" stroke="{PAL["axis"]}" stroke-width="1"/>')

    # Vertical divider
    out.append(f'<line x1="448" y1="80" x2="448" y2="440" stroke="{PAL["grid"]}" stroke-width="1"/>')

    # ---------------- Panel B: 8K In + 1K Out E2E & TTFT (x=468..792) ----------------
    out.append(f'<text x="468" y="92" font-size="13" font-weight="700" fill="{PAL["ink"]}">B. Cookbook §2.7: 8K In + 1K Out (10 Reqs)</text>')
    out.append(f'<text x="468" y="108" font-size="10.5" fill="{PAL["ink_muted"]}">End-to-end tok/s (+85%) &amp; 8K prefill TTFT (2.80x faster)</text>')

    # Top sub-chart: E2E tok/s (y=138..258)
    out.append(f'<text x="468" y="132" font-size="11" font-weight="600" fill="{PAL["ink_sec"]}">End-to-End Throughput (tok/s, higher is better)</text>')
    b_x0, b_x1 = 588, 752
    e2e_max = 520.0
    e2e_rows = [
        ("Ours (Q8 Dense)", m["e2e_q8"], PAL["primary"], "+85.0%"),
        ("Ours (Q6 Dense)", m["e2e_q6"], PAL["secondary"], "+70.5%"),
        ("SGLang 5090", m["e2e_sglang"], PAL["slate"], "baseline"),
    ]
    for i, (lbl, v, col, tag) in enumerate(e2e_rows):
        cy = 156 + i * 32
        bw = (v / e2e_max) * (b_x1 - b_x0)
        out.append(f'<text x="{b_x0 - 8}" y="{cy + 4}" text-anchor="end" font-size="11" fill="{PAL["ink_sec"]}">{esc(lbl)}</text>')
        out.append(f'<rect x="{b_x0}" y="{cy - 8}" width="{bw:.1f}" height="16" rx="2.5" fill="{col}"/>')
        out.append(f'<text x="{b_x0 + bw + 6:.1f}" y="{cy + 4}" font-size="10.5" font-weight="600" fill="{PAL["ink"]}">{v:.1f} ({tag})</text>')
    out.append(f'<line x1="{b_x0}" y1="142" x2="{b_x0}" y2="236" stroke="{PAL["axis"]}" stroke-width="1"/>')

    # Hairline between sub-charts
    out.append(f'<line x1="468" y1="258" x2="788" y2="258" stroke="{PAL["grid"]}" stroke-width="1"/>')

    # Bottom sub-chart: TTFT seconds (y=282..392)
    out.append(f'<text x="468" y="280" font-size="11" font-weight="600" fill="{PAL["ink_sec"]}">8,192-Token Prefill TTFT (seconds, lower is better)</text>')
    ttft_max = 1.60
    ttft_rows = [
        ("Ours (Q8 Dense)", m["ttft_q8"], PAL["primary"], "0.493s (17.0K/s)"),
        ("Ours (Q6 Dense)", m["ttft_q6"], PAL["secondary"], "0.580s (14.4K/s)"),
        ("SGLang 5090", m["ttft_sglang"], PAL["slate"], "1.381s (5.9K/s)"),
    ]
    for i, (lbl, v, col, tag) in enumerate(ttft_rows):
        cy = 304 + i * 32
        bw = (v / ttft_max) * (b_x1 - b_x0 - 30)
        out.append(f'<text x="{b_x0 - 8}" y="{cy + 4}" text-anchor="end" font-size="11" fill="{PAL["ink_sec"]}">{esc(lbl)}</text>')
        out.append(f'<rect x="{b_x0}" y="{cy - 8}" width="{bw:.1f}" height="16" rx="2.5" fill="{col}"/>')
        out.append(f'<text x="{b_x0 + bw + 6:.1f}" y="{cy + 4}" font-size="10.5" font-weight="600" fill="{PAL["ink"]}">{tag}</text>')
    out.append(f'<line x1="{b_x0}" y1="290" x2="{b_x0}" y2="384" stroke="{PAL["axis"]}" stroke-width="1"/>')
    out.append(f'<text x="468" y="422" font-size="10" fill="{PAL["ink_muted"]}">Peak VRAM: 23.21 GiB (Ours) vs. 27.72 GiB (SGLang) — saves 4.51 GiB</text>')

    # Vertical divider
    out.append(f'<line x1="808" y1="80" x2="808" y2="440" stroke="{PAL["grid"]}" stroke-width="1"/>')

    # ---------------- Panel C: /v1 Concurrency Scaling (x=828..1168) ----------------
    out.append(f'<text x="828" y="92" font-size="13" font-weight="700" fill="{PAL["ink"]}">C. OpenAI /v1 Concurrency Scaling (c=1..64)</text>')
    out.append(f'<text x="828" y="108" font-size="10.5" fill="{PAL["ink_muted"]}">Aggregate tok/s (T=0.6); SGLang 5090 32GB caps at c=4 (OOM &gt;= 8)</text>')

    cx0, cx1 = 866, 1154
    cy0, cy1 = 136, 404
    ymax = 1250.0
    xs = [cx0 + i * (cx1 - cx0) / 5.0 for i in range(6)]

    def y_val(v: float) -> float:
        return cy1 - (v / ymax) * (cy1 - cy0)

    for gv in [0, 300, 600, 900, 1200]:
        gy = y_val(gv)
        out.append(f'<line x1="{cx0}" y1="{gy:.1f}" x2="{cx1}" y2="{gy:.1f}" stroke="{PAL["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{cx0 - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{PAL["ink_muted"]}">{gv}</text>')

    for i, c_lbl in enumerate(m["conc_levels"]):
        out.append(f'<line x1="{xs[i]:.1f}" y1="{cy1}" x2="{xs[i]:.1f}" y2="{cy1 + 4}" stroke="{PAL["axis"]}" stroke-width="1"/>')
        out.append(f'<text x="{xs[i]:.1f}" y="{cy1 + 17}" text-anchor="middle" font-size="10" fill="{PAL["ink_sec"]}">c={c_lbl}</text>')

    # SGLang c=4 OOM vertical boundary
    oom_x = xs[1] + 10
    out.append(f'<line x1="{oom_x:.1f}" y1="{cy0 + 8}" x2="{oom_x:.1f}" y2="{cy1}" stroke="{PAL["amber"]}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    out.append(f'<text x="{oom_x + 5:.1f}" y="{cy1 - 12}" font-size="9.5" font-weight="600" fill="{PAL["amber"]}">SGLang 32GB OOM (c&gt;=8)</text>')

    # DFlash2 batched curve (c=1..32)
    pts_df2 = [(xs[i], y_val(v)) for i, v in enumerate(m["conc_df2"]) if v is not None]
    poly_df2 = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts_df2)
    out.append(f'<polyline fill="none" stroke="{PAL["secondary"]}" stroke-width="1.9" stroke-dasharray="7,4" points="{poly_df2}"/>')
    for (px, py), v in zip(pts_df2, [x for x in m["conc_df2"] if x is not None]):
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{PAL["secondary"]}"/>')

    # W4A4 Batch32/64 curve (c=1..64)
    pts_w4 = [(xs[i], y_val(v)) for i, v in enumerate(m["conc_w4a4"])]
    poly_w4 = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts_w4)
    out.append(f'<polyline fill="none" stroke="{PAL["primary"]}" stroke-width="2.3" points="{poly_w4}"/>')
    for i, ((px, py), v) in enumerate(zip(pts_w4, m["conc_w4a4"])):
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.3" fill="{PAL["primary"]}"/>')
        if i in (0, 2, 4, 5):
            dy = -9 if i != 0 else 15
            anchor = "end" if i == 5 else "middle"
            dx = 4 if i == 5 else 0
            out.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" font-size="10" font-weight="700" fill="{PAL["primary"]}">{v:.1f}</text>')

    # Curve inline labels
    out.append(f'<text x="{xs[4]:.1f}" y="{y_val(853.1) + 20:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{PAL["secondary"]}">Batch16+DFlash2 (853.1)</text>')
    out.append(f'<text x="828" y="442" font-size="10" fill="{PAL["ink_muted"]}">Solid: Batch32/64 W4A4 (OMMA.SF.16864) · Dashed: Batch16 + DFlash2</text>')

    out.append(f'<line x1="{cx0}" y1="{cy0}" x2="{cx0}" y2="{cy1}" stroke="{PAL["axis"]}" stroke-width="1"/>')
    out.append(f'<line x1="{cx0}" y1="{cy1}" x2="{cx1}" y2="{cy1}" stroke="{PAL["axis"]}" stroke-width="1"/>')
    out.append("</svg>")
    return "\n".join(out)


def build_architecture_svg() -> str:
    w, h = 1200, 430
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{PAL["bg"]};font-family:{FONT};font-variant-numeric:tabular-nums;">',
        "<defs>",
        f'<marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="{PAL["axis"]}"/></marker>',
        f'<marker id="arr_teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="{PAL["secondary"]}"/></marker>',
        "</defs>",
        f'<rect width="{w}" height="{h}" fill="{PAL["bg"]}"/>',
        f'<text x="36" y="32" font-size="17" font-weight="700" fill="{PAL["ink"]}">'
        f'HyperStrata SM120a Execution &amp; Memory-Hierarchy Architecture (Qwen4-35B-A3B)</text>',
        f'<text x="36" y="52" font-size="11.5" fill="{PAL["ink_muted"]}">'
        f'Zero-copy 2 MiB THP host PLE + 100% VRAM-resident SM12 NVFP4 experts + Q4_K/Q6_K INT8 TC trunk + causal DFlash2 loop</text>',
        f'<line x1="36" y1="66" x2="1164" y2="66" stroke="{PAL["grid"]}" stroke-width="1"/>',
    ]

    def card(x: int, y: int, cw: int, ch: int, dot_col: str, title: str, lines: list[str], border: str = PAL["grid"]) -> None:
        out.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="8" fill="{PAL["bg"]}" stroke="{border}" stroke-width="1.2"/>')
        out.append(f'<circle cx="{x + 16}" cy="{y + 20}" r="4.2" fill="{dot_col}"/>')
        out.append(f'<text x="{x + 28}" y="{y + 24}" font-size="12" font-weight="700" fill="{PAL["ink"]}">{esc(title)}</text>')
        for i, ln in enumerate(lines):
            out.append(f'<text x="{x + 16}" y="{y + 45 + i * 18}" font-size="10.8" fill="{PAL["ink_sec"]}">{esc(ln)}</text>')

    # Column 1: Host DDR5 Tier (x=36, w=260)
    out.append(f'<text x="36" y="90" font-size="11" font-weight="700" letter-spacing="0.04em" fill="{PAL["ink_muted"]}">HOST DDR5 RAM (0 B GPU VRAM)</text>')
    card(36, 104, 264, 148, PAL["secondary"], "2 MiB THP Zero-Copy PLE", [
        "20.48B params (19.07 GiB FP8-E4M3)",
        "128 shards · SplitMix64 3-gram hash",
        "Prime moduli [10000019..10000339]",
        "MADV_HUGEPAGE + cudaHostRegisterMapped",
        "16 KB/tok PCIe gather (< 2 us, 0 spin)",
    ])
    card(36, 270, 264, 120, PAL["slate"], "Host-Mapped BF16 Embeddings", [
        "248,320 x 2,048 BF16 (0.95 GiB RAM)",
        "Zero VRAM footprint; EOS=248044 reset",
        "Frees 20.0 GiB VRAM so all 10,240",
        "MoE experts stay 100% GPU-resident",
    ])

    # Connector Host -> GPU
    out.append(f'<line x1="300" y1="178" x2="346" y2="178" stroke="{PAL["secondary"]}" stroke-width="1.5" marker-end="url(#arr_teal)"/>')
    out.append(f'<text x="323" y="170" text-anchor="middle" font-size="9.5" font-weight="600" fill="{PAL["secondary"]}">PCIe</text>')
    out.append(f'<line x1="300" y1="330" x2="346" y2="330" stroke="{PAL["axis"]}" stroke-width="1.3" marker-end="url(#arr)"/>')

    # Column 2: GPU Trunk Compute (x=350, w=486)
    out.append(f'<text x="350" y="90" font-size="11" font-weight="700" letter-spacing="0.04em" fill="{PAL["ink_muted"]}">32 GB GDDR7 WHOLE-WINDOW CUDA GRAPH (0 REGISTER SPILLS)</text>')
    card(350, 104, 486, 86, PAL["primary"], "81x 4-Stream Hyper-Connections + Q4_K/Q6_K/Q8_0 Dense Trunk", [
        "69.7% active params (2.32B) -> 0.80 GB Q4_K+Q6_K_KV; NTILES=1..8 INT8 TC",
        "Fused 4x2048 grouped RMSNorm + Q8_1 quant + CUDA 13 PDL (786 edges, 0-spill)",
    ], border="#CBD5E1")

    card(350, 204, 236, 104, PAL["cobalt"], "30x Gated DeltaNet", [
        "16 K / 32 V heads (dim 128)",
        "Exact FP32 128x128 state S_t",
        "Fused conv1d (K=4) + sigmoid gate",
    ])
    card(600, 204, 236, 104, PAL["cobalt"], "10x Qwen Sparse Attention", [
        "Exact FP64 M-RoPE (theta=1e7, 1M)",
        "2-CTA Cluster Top-512 (34.1 us)",
        "5.625 GiB QAT NVFP4 KV @ 1M ctx",
    ])

    card(350, 322, 486, 82, PAL["primary"], "40x SM12 Pre-Swizzled NVFP4 MoE (10,240 / 10,240 Resident = 16.88 GiB)", [
        "Zero CPU doorbells · Dual TC: sm12 HMMA (48.9 us/L @ T=8) & w4a4 OMMA.SF.16864",
        "Native Q8_0 / Q6_K lm_head (248,320 vocab: 341 us @ T=8 at 1,585 GB/s GDDR7)",
    ], border="#CBD5E1")

    # Internal vertical flow arrows
    out.append(f'<line x1="468" y1="190" x2="468" y2="202" stroke="{PAL["axis"]}" stroke-width="1.3" marker-end="url(#arr)"/>')
    out.append(f'<line x1="718" y1="190" x2="718" y2="202" stroke="{PAL["axis"]}" stroke-width="1.3" marker-end="url(#arr)"/>')
    out.append(f'<line x1="468" y1="308" x2="468" y2="320" stroke="{PAL["axis"]}" stroke-width="1.3" marker-end="url(#arr)"/>')
    out.append(f'<line x1="718" y1="308" x2="718" y2="320" stroke="{PAL["axis"]}" stroke-width="1.3" marker-end="url(#arr)"/>')

    # Column 3: Speculative Loop (x=884, w=280)
    out.append(f'<text x="884" y="90" font-size="11" font-weight="700" letter-spacing="0.04em" fill="{PAL["ink_muted"]}">LOSSLESS SPECULATIVE ENGINE</text>')
    card(884, 104, 280, 178, PAL["secondary"], "Causal DFlash2 Block Drafter", [
        "5L Diffusion Drafter (312 MiB VRAM)",
        "W4A16 SM120a NVFP4 MLP + Q8_0 attn",
        "is_causal=true lower-triangular mask",
        "Zero-compute layer[l+1].attn_hc.mix",
        "taps at L={20,24,28,32,36} -> AL 5.41",
        "98.3K / 128.5K Qwen4 head (0-spill topk)",
        "0.54 ms/step · 2K sliding ring (opt sink)",
    ], border="#94A3B8")

    card(884, 298, 280, 106, PAL["primary"], "Exact 3-State Rollback Gate", [
        "Atomic prefix commit across:",
        "1. 30L FP32 GDN state & conv1d",
        "2. Layer-1 PLE dilated conv & 3-gram",
        "3. 10L QSA KV & block-indexer caches",
    ])

    # Tap & proposal arrows between Trunk and Drafter
    out.append(f'<line x1="836" y1="152" x2="882" y2="152" stroke="{PAL["secondary"]}" stroke-width="1.5" marker-end="url(#arr_teal)"/>')
    out.append(f'<text x="859" y="145" text-anchor="middle" font-size="9" font-weight="600" fill="{PAL["secondary"]}">5 Taps</text>')
    out.append(f'<line x1="884" y1="240" x2="838" y2="240" stroke="{PAL["primary"]}" stroke-width="1.5" marker-end="url(#arr)"/>')
    out.append(f'<text x="860" y="233" text-anchor="middle" font-size="9" font-weight="600" fill="{PAL["primary"]}">B=8</text>')
    out.append(f'<line x1="836" y1="362" x2="882" y2="362" stroke="{PAL["axis"]}" stroke-width="1.3" marker-end="url(#arr)"/>')

    out.append("</svg>")
    return "\n".join(out)


def build_long_context_svg() -> str:
    w, h = 1200, 390
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{PAL["bg"]};font-family:{FONT};font-variant-numeric:tabular-nums;">',
        f'<rect width="{w}" height="{h}" fill="{PAL["bg"]}"/>',
        f'<text x="36" y="32" font-size="17" font-weight="700" fill="{PAL["ink"]}">'
        f'100% GPU-Resident Long-Context Scaling (128K / 256K / Native 1M) &amp; 32 GB VRAM Budget</text>',
        f'<text x="36" y="52" font-size="11.5" fill="{PAL["ink_muted"]}">'
        f'18 / 18 Needle-in-a-Haystack passkey recall (5% / 50% / 95% depths, zero cyclic duplication), 0 PCIe KV swaps</text>',
        f'<line x1="36" y1="66" x2="1164" y2="66" stroke="{PAL["grid"]}" stroke-width="1"/>',
    ]

    # Left Panel: 128K / 256K / Native 1M Decode tok/s
    out.append(f'<text x="36" y="92" font-size="13" font-weight="700" fill="{PAL["ink"]}">A. Steady-State Decode Across Context Tiers (tok/s)</text>')
    out.append(f'<circle cx="40" cy="108" r="4.2" fill="{PAL["primary"]}"/><text x="50" y="112" font-size="10.5" fill="{PAL["ink_sec"]}">+DFlash2 Speculative</text>')
    out.append(f'<circle cx="192" cy="108" r="4.2" fill="{PAL["secondary"]}"/><text x="202" y="112" font-size="10.5" fill="{PAL["ink_sec"]}">Pure m=1</text>')
    out.append(f'<line x1="278" y1="108" x2="298" y2="108" stroke="{PAL["amber"]}" stroke-width="1.5" stroke-dasharray="4,3"/><text x="304" y="112" font-size="10.5" font-weight="600" fill="{PAL["amber"]}">PRO 6000 96GB Short-Ctx (320.3)</text>')

    lx0, lx1 = 82, 558
    ly0, ly1 = 132, 336
    lmax = 520.0

    def ly(v: float) -> float:
        return ly1 - (v / lmax) * (ly1 - ly0)

    for gv in [0, 150, 300, 450]:
        gy = ly(gv)
        out.append(f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx1}" y2="{gy:.1f}" stroke="{PAL["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{lx0 - 8}" y="{gy + 3.5:.1f}" text-anchor="middle" font-size="10" fill="{PAL["ink_muted"]}">{gv}</text>')

    # PRO 6000 short-ctx reference line (320.3)
    py_pro = ly(320.3)
    out.append(f'<line x1="{lx0}" y1="{py_pro:.1f}" x2="{lx1}" y2="{py_pro:.1f}" stroke="{PAL["amber"]}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    tiers = [
        ("128K (131,095 tok)", "INT8 KV · 3/3 NIAH", 463.86, 244.09),
        ("256K (262,167 tok)", "K8-NVFP4 · 3/3 NIAH", 429.35, 222.62),
        ("Native 1M (1,047,575)", "NVFP4 KV · 3/3 NIAH", 337.48, 187.02),
    ]
    gw = (lx1 - lx0) / 3.0
    for i, (tname, sub, v_df2, v_m1) in enumerate(tiers):
        cx = lx0 + (i + 0.5) * gw
        bw = 34
        # +DFlash2 bar
        y1 = ly(v_df2)
        out.append(f'<rect x="{cx - bw - 3:.1f}" y="{y1:.1f}" width="{bw}" height="{ly1 - y1:.1f}" rx="2.5" fill="{PAL["primary"]}"/>')
        out.append(f'<text x="{cx - bw/2 - 3:.1f}" y="{y1 - 6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{PAL["primary"]}">{v_df2:.1f}</text>')
        # m=1 bar
        y2 = ly(v_m1)
        out.append(f'<rect x="{cx + 3:.1f}" y="{y2:.1f}" width="{bw}" height="{ly1 - y2:.1f}" rx="2.5" fill="{PAL["secondary"]}"/>')
        out.append(f'<text x="{cx + bw/2 + 3:.1f}" y="{y2 - 6:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{PAL["secondary"]}">{v_m1:.1f}</text>')
        # X labels
        out.append(f'<text x="{cx:.1f}" y="{ly1 + 17}" text-anchor="middle" font-size="10.8" font-weight="600" fill="{PAL["ink"]}">{esc(tname)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{ly1 + 32}" text-anchor="middle" font-size="9.5" fill="{PAL["ink_muted"]}">{esc(sub)}</text>')

    out.append(f'<line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly1}" stroke="{PAL["axis"]}" stroke-width="1"/>')
    out.append(f'<line x1="{lx0}" y1="{ly1}" x2="{lx1}" y2="{ly1}" stroke="{PAL["axis"]}" stroke-width="1"/>')

    # Divider
    out.append(f'<line x1="588" y1="80" x2="588" y2="368" stroke="{PAL["grid"]}" stroke-width="1"/>')

    # Right Panel: 31.84 GiB (32,607 MiB) VRAM Budget at Native 1M Context
    out.append(f'<text x="612" y="92" font-size="13" font-weight="700" fill="{PAL["ink"]}">B. 32 GB GDDR7 Allocation at Native 1M Context (29.98 / 31.84 GiB)</text>')
    out.append(f'<text x="612" y="108" font-size="10.5" fill="{PAL["ink_muted"]}">Zero OOM, +1.86 GiB free headroom; 20.48B PLE (19.07 GiB) + Embd (0.95 GiB) in DDR5 THP</text>')

    bx0, bx1 = 612, 1160
    bw_tot = bx1 - bx0
    total_gib = 31.843
    segs = [
        ("10,240 SM12 NVFP4 Experts (100% Resident)", 16.88, PAL["primary"]),
        ("Native 1M QAT NVFP4 KV + FP16 Indexer", 5.88, PAL["secondary"]),
        ("CUDA Graphs, Scratch & Runtime Context", 5.01, PAL["cobalt"]),
        ("Q6_K Dense Trunk & lm_head", 1.90, "#475569"),
        ("DFlash2 Drafter + 40.5K L2 Head", 0.31, PAL["amber"]),
        ("Free GDDR7 Headroom (Zero OOM)", 1.86, PAL["grid"]),
    ]

    cur_x = float(bx0)
    bar_y, bar_h = 126, 28
    for label, gib, col in segs:
        sw = (gib / total_gib) * bw_tot
        stroke = f' stroke="{PAL["axis"]}" stroke-width="0.8"' if col == PAL["grid"] else ""
        out.append(f'<rect x="{cur_x:.1f}" y="{bar_y}" width="{max(2.0, sw - 1.2):.1f}" height="{bar_h}" rx="2" fill="{col}"{stroke}/>')
        cur_x += sw

    # Tabular legend rows below stacked bar
    for idx, (label, gib, col) in enumerate(segs):
        ry = 184 + idx * 30
        pct = 100.0 * gib / total_gib
        stroke = f' stroke="{PAL["axis"]}" stroke-width="1"' if col == PAL["grid"] else ""
        out.append(f'<rect x="612" y="{ry - 9}" width="11" height="11" rx="2" fill="{col}"{stroke}/>')
        out.append(f'<text x="632" y="{ry}" font-size="11" fill="{PAL["ink_sec"]}">{esc(label)}</text>')
        out.append(f'<text x="1058" y="{ry}" text-anchor="end" font-size="11" font-weight="700" fill="{PAL["ink"]}">{gib:5.2f} GiB</text>')
        out.append(f'<text x="1156" y="{ry}" text-anchor="end" font-size="10.5" fill="{PAL["ink_muted"]}">({pct:4.1f}%)</text>')
        if idx < len(segs) - 1:
            out.append(f'<line x1="612" y1="{ry + 10}" x2="1160" y2="{ry + 10}" stroke="{PAL["grid"]}" stroke-width="0.8"/>')

    out.append("</svg>")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=Path, default=Path(__file__).resolve().parent.parent / "assets")
    ap.add_argument("--metrics-json", type=Path, default=None, help="Optional JSON overriding DEFAULT_METRICS")
    args = ap.parse_args()

    metrics = dict(DEFAULT_METRICS)
    if args.metrics_json and args.metrics_json.exists():
        metrics.update(json.loads(args.metrics_json.read_text(encoding="utf-8")))

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    (args.assets_dir / "benchmark_head_to_head.svg").write_text(build_benchmark_svg(metrics), encoding="utf-8", newline="\n")
    (args.assets_dir / "architecture_pipeline.svg").write_text(build_architecture_svg(), encoding="utf-8", newline="\n")
    (args.assets_dir / "long_context_1m_scaling.svg").write_text(build_long_context_svg(), encoding="utf-8", newline="\n")
    print(f"Generated 3 SVGs in {args.assets_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
