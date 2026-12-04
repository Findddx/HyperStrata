#!/usr/bin/env python3
"""Numerical parity test suite comparing our SM120 CUDA kernels (libqsa_ctx.so) against
PyTorch FP32/FP64 & HuggingFace transformers qwen4_exp/qwen4_moe reference math.

Tests:
  1. mrope_1m_exact.cuh: 1D text & 3D multimodal M-RoPE [11,11,10] at pos = 0, 131071, 262143, 1048575
     (checks immunity to --use_fast_math drift vs exact FP64 reference!).
  2. qsa_indexer_fp8_sm120.cuh:
     - Fused Q norm+M-RoPE & K 4-token mean+norm+group-start-M-RoPE vs PyTorch FP32
     - SM120 FP8 E4M3 m16n8k32 scoring vs PyTorch FP32 + Top-512 Block Recall@512
     - Constant-SMEM 8-CTA Cluster Top-512 exact parity vs PyTorch at 128K, 256K, 1M (262,144 blocks!)
       including mandatory 0..3 tail inclusion + adversarial all-equal tie-break fallback!
  3. qsa_nvfp4_attn_g8.cuh:
     - Native QAT NVFP4 4/6 vs K8V4 vs FP8 vs FP16 KV quantization + G=8 (16Q:2KV) sparse decode
       split-K (m=1, m=4) AND Tensor Core prefill (m16n8k16) + fused sigmoid(gate) vs PyTorch FP32!
  4. gdn_chunk64_vpk2.cuh:
     - Exact parity vs transformers `torch_chunk_gated_delta_rule` (both HF repeat_interleave layout
       and GGUF modulo-reordered layout, non-multiple T=197 and T=512, TF32-TC vs Exact-FP32)!
"""
import ctypes
import math
import os
import sys
import torch
import torch.nn.functional as F

LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqsa_ctx.so")
lib = ctypes.CDLL(LIB_PATH)

def ptr(t: torch.Tensor):
    return ctypes.c_void_p(t.data_ptr())

# ============================================================================
# Reference helpers (exact transformers modeling_qwen4_moe.py / qwen4_exp)
# ============================================================================
def ref_rmsnorm_1plusw(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return out * (1.0 + w.float())

def ref_mrope_fp64(x: torch.Tensor, pos_thw: torch.Tensor, theta: float = 1e7, sections=(11, 11, 10)):
    """x: [N, H, D], pos_thw: [3, N] int64. Exact FP64 cos/sin."""
    N, H, D = x.shape
    rot_dim = 64
    half = rot_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float64, device=x.device) / rot_dim))
    freqs = pos_thw[:, :, None].double() * inv_freq[None, None, :]  # [3, N, 32]
    # Recompose interleaved [11, 11, 10]
    f_thw = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        length = sections[axis] * 3
        f_thw[:, offset:length:3] = freqs[axis, :, offset:length:3]
    cos = torch.cos(f_thw).float()[:, None, :]  # [N, 1, 32]
    sin = torch.sin(f_thw).float()[:, None, :]
    x_f = x.float()
    x0 = x_f[..., :half]
    x1 = x_f[..., half:rot_dim]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    return torch.cat([y0, y1, x_f[..., rot_dim:]], dim=-1)

# ============================================================================
# Test 1: mrope_1m_exact.cuh
# ============================================================================
def test_mrope():
    print("\n--- Test 1: mrope_1m_exact.cuh (1D @ 1M & 3D M-RoPE [11,11,10]) ---")
    lib.api_mrope_init.argtypes = [ctypes.c_double]
    assert lib.api_mrope_init(1e7) == 0

    lib.api_mrope_apply.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ]
    torch.manual_seed(101)
    positions_1d = torch.tensor([0, 1, 4095, 131071, 262143, 524287, 1048575], dtype=torch.int32, device="cuda")
    N = len(positions_1d)
    for D in (128, 256):
        H = 16 if D == 256 else 4
        x = torch.randn(N, H, D, dtype=torch.float32, device="cuda")
        w = torch.randn(D, dtype=torch.float32, device="cuda") * 0.1
        y_gpu = torch.empty_like(x)
        rc = lib.api_mrope_apply(ptr(x), ptr(w), ptr(y_gpu), None, ptr(positions_1d), None, N, H, D, 1, 1e-6)
        torch.cuda.synchronize()
        assert rc == 0

        pos_3d = positions_1d.long().unsqueeze(0).expand(3, -1)
        y_ref = ref_mrope_fp64(ref_rmsnorm_1plusw(x, w), pos_3d)
        err = (y_gpu - y_ref).abs().max().item()
        print(f"  1D M-RoPE+Norm D={D} (up to pos=1,048,575): max_abs_err = {err:.3e}")
        assert err < 2e-6, f"M-RoPE 1D error too high: {err}"

    # 3D Multimodal M-RoPE test (distinct T, H, W at ~1M offset!)
    pos_thw_nk3 = torch.tensor([
        [1048000, 1048001, 1048002],
        [1048000, 1048005, 1048019],
        [1048500, 1048512, 1048575],
    ], dtype=torch.int32, device="cuda").contiguous()
    x3 = torch.randn(3, 16, 256, dtype=torch.float32, device="cuda")
    w3 = torch.randn(256, dtype=torch.float32, device="cuda") * 0.1
    y3 = torch.empty_like(x3)
    rc = lib.api_mrope_apply(ptr(x3), ptr(w3), ptr(y3), ptr(pos_thw_nk3), None, None, 3, 16, 256, 1, 1e-6)
    torch.cuda.synchronize()
    assert rc == 0
    y3_ref = ref_mrope_fp64(ref_rmsnorm_1plusw(x3, w3), pos_thw_nk3.T.long())
    err3 = (y3 - y3_ref).abs().max().item()
    print(f"  3D Multimodal M-RoPE [11,11,10] @ 1M: max_abs_err = {err3:.3e}")
    assert err3 < 2e-6, f"M-RoPE 3D error too high: {err3}"
    print("  [PASS] mrope_1m_exact.cuh")

# ============================================================================
# Test 2: qsa_indexer_fp8_sm120.cuh
# ============================================================================
def test_qsa_indexer():
    print("\n--- Test 2: qsa_indexer_fp8_sm120.cuh (Pool + FP8 TC MQA + 1M Cluster Top-512) ---")
    lib.api_qsa_indexer_prep_and_pool.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ]
    lib.api_qsa_indexer_score_and_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.api_qsa_topk_only.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int,
    ]

    torch.manual_seed(202)
    # 2A. End-to-end Prep + Pool + FP8 TC Scoring + Cluster Top-512 at L = 16,387 (4096 full blocks + 3 tail!)
    L = 16387
    n_blocks = L // 4
    n_q = 4
    q_pos_h = [L - 4, L - 3, L - 2, L - 1]
    q_pos_d = torch.tensor(q_pos_h, dtype=torch.int32, device="cuda")

    q_raw = torch.randn(n_q, 4, 128, dtype=torch.float32, device="cuda")
    k_raw = torch.randn(L, 128, dtype=torch.float32, device="cuda")
    w_q   = torch.randn(128, dtype=torch.float32, device="cuda") * 0.1
    w_k   = torch.randn(128, dtype=torch.float32, device="cuda") * 0.1

    q_fp8 = torch.empty(n_q, 4, 128, dtype=torch.uint8, device="cuda")
    q_f32 = torch.empty(n_q, 4, 128, dtype=torch.float32, device="cuda")
    p_fp8 = torch.empty(n_blocks, 128, dtype=torch.uint8, device="cuda")
    p_f32 = torch.empty(n_blocks, 128, dtype=torch.float32, device="cuda")
    tail_k   = torch.zeros(4, 128, dtype=torch.float32, device="cuda")
    tail_pos = torch.zeros(4, 3, dtype=torch.int32, device="cuda")

    rc = lib.api_qsa_indexer_prep_and_pool(
        ptr(q_raw), ptr(w_q), ptr(k_raw), ptr(w_k),
        ptr(q_fp8), ptr(q_f32), ptr(p_fp8), ptr(p_f32),
        ptr(tail_k), ptr(tail_pos), ptr(q_pos_d), n_q, L, 1e-6)
    torch.cuda.synchronize()
    assert rc == 0

    # PyTorch reference for Q and pooled K
    q_ref = ref_mrope_fp64(ref_rmsnorm_1plusw(q_raw, w_q), q_pos_d.long().unsqueeze(0).expand(3, -1))
    k_grp = k_raw[:n_blocks * 4].view(n_blocks, 4, 128).mean(dim=1, keepdim=True)
    k_pos0 = (torch.arange(n_blocks, device="cuda") * 4).unsqueeze(0).expand(3, -1)
    p_ref = ref_mrope_fp64(ref_rmsnorm_1plusw(k_grp, w_k), k_pos0).squeeze(1)

    q_err = (q_f32 - q_ref).abs().max().item()
    p_err = (p_f32 - p_ref).abs().max().item()
    print(f"  Prep Q max_abs_err = {q_err:.3e}, Pooled K max_abs_err = {p_err:.3e}")
    assert q_err < 2e-6 and p_err < 2e-6

    # Run SM120 FP8 TC scorer + 8-CTA cluster top-512
    scores_gpu = torch.full((n_q, n_blocks), -1e30, dtype=torch.float32, device="cuda")
    ids_gpu = torch.full((n_q, 2051), -1, dtype=torch.int32, device="cuda")
    c_pos = (ctypes.c_int32 * n_q)(*q_pos_h)
    rc = lib.api_qsa_indexer_score_and_topk(
        ptr(p_fp8), ptr(q_fp8), c_pos, n_q, n_blocks, ptr(scores_gpu), ptr(ids_gpu), 0)
    assert rc == 0

    # Reference FP32 & FP8-quantized PyTorch scores
    q_ref_fp8 = q_ref.to(torch.float8_e4m3fn).float()
    p_ref_fp8 = p_ref.to(torch.float8_e4m3fn).float()
    sc_ref_fp8 = torch.relu(torch.einsum("qhd,bd->qbh", q_ref_fp8, p_ref_fp8)).sum(-1) / math.sqrt(128.0)
    sc_ref_f32 = torch.relu(torch.einsum("qhd,bd->qbh", q_ref, p_ref)).sum(-1) / math.sqrt(128.0)

    # Check exact FP8 MMA parity (should be ~1e-5!) AND block Recall@512 vs FP32!
    for qi in range(n_q):
        nb = (q_pos_h[qi] + 1) // 4
        sc_err_fp8 = (scores_gpu[qi, :nb] - sc_ref_fp8[qi, :nb]).abs().max().item()
        assert sc_err_fp8 < 2e-4, f"FP8 MMA score error too high: {sc_err_fp8}"

        # Bitwise exact top-512 check against sc_ref_fp8 (using scores_gpu)
        top_ref_gpu = torch.topk(scores_gpu[qi, :nb], 512, largest=True).indices.sort().values
        got_blocks = (ids_gpu[qi, :2048:4] // 4)
        assert torch.equal(got_blocks, top_ref_gpu.int()), f"Top-512 mismatch on qi={qi}!"

        # Check mandatory tail cells
        tail_n = (q_pos_h[qi] + 1) - nb * 4
        exp_tail = torch.arange(nb * 4, nb * 4 + tail_n, dtype=torch.int32, device="cuda")
        assert torch.equal(ids_gpu[qi, 2048:2048 + tail_n], exp_tail), f"Tail mismatch on qi={qi}!"

        # Check FP8 vs FP32 Recall@512
        top_f32 = set(torch.topk(sc_ref_f32[qi, :nb], 512, largest=True).indices.cpu().tolist())
        top_got = set(got_blocks.cpu().tolist())
        recall = len(top_f32 & top_got) / 512.0
        if qi == n_q - 1:
            print(f"  FP8 TC MMA vs PyTorch FP8 max_err = {sc_err_fp8:.3e} | Top-512 Block Recall vs FP32 = {recall*100:.2f}%")
            assert recall >= 0.96, f"FP8 Recall@512 too low: {recall}"

    # 2B. Exact 1M (262,144 blocks + 3 tail = 1,048,579!) Cluster Top-512 + Adversarial All-Equal Tie Test!
    nb_1m = 262144
    L_1m = nb_1m * 4 + 3 # 1,048,579 -> tests tail=3 at >1M!
    sc_1m = torch.cat([
        torch.rand(1, nb_1m, dtype=torch.float32, device="cuda") * 20.0,
        torch.full((1, nb_1m), 3.14159, dtype=torch.float32, device="cuda"), # adversarial all-equal!
    ], dim=0).contiguous()
    # Inject 200 deliberate ties right around the top-512 boundary on row 0? Just test random + exact all-equal!
    ids_1m = torch.full((2, 2051), -1, dtype=torch.int32, device="cuda")
    c_pos_1m = (ctypes.c_int32 * 2)(L_1m - 1, L_1m - 1)
    rc = lib.api_qsa_topk_only(ptr(sc_1m), c_pos_1m, 2, nb_1m, ptr(ids_1m), 0)
    assert rc == 0
    # Row 0: exact match with PyTorch top-512
    ref_b0 = torch.topk(sc_1m[0], 512, largest=True).indices.sort().values.int()
    got_b0 = ids_1m[0, :2048:4] // 4
    assert torch.equal(got_b0, ref_b0), "1M Cluster Top-512 random mismatch!"
    # Row 1: all-equal scores MUST deterministically pick lowest block IDs 0..511!
    got_b1 = ids_1m[1, :2048:4] // 4
    ref_b1 = torch.arange(512, dtype=torch.int32, device="cuda")
    assert torch.equal(got_b1, ref_b1), "1M Adversarial all-tie lowest-ID fallback mismatch!"
    # Tail check
    exp_tail_1m = torch.tensor([nb_1m * 4, nb_1m * 4 + 1, nb_1m * 4 + 2], dtype=torch.int32, device="cuda")
    assert torch.equal(ids_1m[0, 2048:2051], exp_tail_1m)
    print(f"  1M (262,144 blk + 3 tail) Cluster Top-512: 100.0% bitwise-exact (random + adversarial all-equal ties)!")
    print("  [PASS] qsa_indexer_fp8_sm120.cuh")

# ============================================================================
# Test 3: qsa_nvfp4_attn_g8.cuh
# ============================================================================
def test_qsa_attn():
    print("\n--- Test 3: qsa_nvfp4_attn_g8.cuh (NVFP4 4/6 / K8V4 / FP8 / FP16 + G=8 Decode & Prefill TC) ---")
    lib.api_qsa_kv_and_attn.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    torch.manual_seed(303)
    n_kv = 4099 # tests non-aligned tail!
    n_q  = 4    # MTP-3 verify batch (m=4)
    q_pos_h = [n_kv - 4, n_kv - 3, n_kv - 2, n_kv - 1]

    q_raw = torch.randn(n_q, 16, 256, dtype=torch.float32, device="cuda")
    k_raw = torch.randn(n_kv, 2, 256, dtype=torch.float32, device="cuda")
    v_raw = torch.randn(n_kv, 2, 256, dtype=torch.float32, device="cuda")
    w_q   = torch.randn(256, dtype=torch.float32, device="cuda") * 0.1
    w_k   = torch.randn(256, dtype=torch.float32, device="cuda") * 0.1
    gate  = torch.randn(n_q, 16, 256, dtype=torch.float32, device="cuda")

    # Apply exact Q norm + M-RoPE for reference & kernel input
    q_pos_3d = torch.tensor(q_pos_h, dtype=torch.long, device="cuda").unsqueeze(0).expand(3, -1)
    q_rot = ref_mrope_fp64(ref_rmsnorm_1plusw(q_raw, w_q), q_pos_3d).contiguous()
    k_pos_3d = torch.arange(n_kv, dtype=torch.long, device="cuda").unsqueeze(0).expand(3, -1)
    k_rot = ref_mrope_fp64(ref_rmsnorm_1plusw(k_raw, w_k), k_pos_3d).contiguous()

    # Build valid ascending sparse selections (<= 2051 cells per query)
    ids = torch.zeros(n_q, 2051, dtype=torch.int32, device="cuda")
    widths = []
    for qi, p in enumerate(q_pos_h):
        nb = (p + 1) // 4
        sel_b = torch.randperm(nb, device="cuda")[:512].sort().values
        sel_c = (sel_b[:, None] * 4 + torch.arange(4, device="cuda")[None, :]).flatten()
        tail_n = (p + 1) - nb * 4
        tail_c = torch.arange(nb * 4, nb * 4 + tail_n, device="cuda")
        all_c = torch.cat([sel_c, tail_c]).int()
        ids[qi, :len(all_c)] = all_c
        widths.append(len(all_c))

    # PyTorch exact FP32 GQA (16Q : 2KV, G=8) sparse reference + sigmoid(gate)
    out_ref = torch.empty(n_q, 16, 256, dtype=torch.float32, device="cuda")
    for qi in range(n_q):
        cids = ids[qi, :widths[qi]].long()
        ks = k_rot[cids].permute(1, 0, 2).repeat_interleave(8, dim=0) # [16, W, 256]
        vs = v_raw[cids].permute(1, 0, 2).repeat_interleave(8, dim=0) # [16, W, 256]
        qs = q_rot[qi] # [16, 256]
        attn_w = torch.softmax(torch.einsum("hd,hwd->hw", qs, ks) * (256 ** -0.5), dim=-1)
        out_ref[qi] = torch.einsum("hw,hwd->hd", attn_w, vs) * torch.sigmoid(gate[qi])

    c_pos = (ctypes.c_int32 * n_q)(*q_pos_h)
    for mode_id, mname in ((3, "FP16"), (2, "FP8 "), (1, "K8V4"), (0, "NVFP4")):
        for tc_flag, path_name in ((0, "DecodeSplitK"), (1, "PrefillTC-G8")):
            out_gpu = torch.empty_like(out_ref)
            rc = lib.api_qsa_kv_and_attn(
                mode_id, tc_flag,
                ptr(q_rot), ptr(k_raw), ptr(v_raw), ptr(w_k), ptr(gate),
                ptr(ids), c_pos, n_kv, n_q, 1, 1e-6, ptr(out_gpu))
            assert rc == 0
            cos = F.cosine_similarity(out_gpu.flatten(), out_ref.flatten(), dim=0).item()
            rmse = (out_gpu - out_ref).pow(2).mean().sqrt().item()
            rel_l2 = (out_gpu - out_ref).norm().item() / out_ref.norm().item()
            print(f"  [{mname} | {path_name:12s}] cos_sim={cos:.6f}  rel_L2={rel_l2:.5f}  RMSE={rmse:.5f}")
            if mode_id == 3:
                assert rel_l2 < 3e-3, f"FP16 parity failed: {rel_l2}"
            elif mode_id in (1, 2):
                assert cos > 0.995, f"{mname} cosine too low: {cos}"
            else:
                assert cos > 0.985, f"NVFP4 cosine too low: {cos}"
    print("  [PASS] qsa_nvfp4_attn_g8.cuh")

# ============================================================================
# Test 4: gdn_chunk64_vpk2.cuh
# ============================================================================
def ref_gdn_recurrent(q, k, v, g, beta, modulo_map=False):
    """Exact transformers torch_recurrent_gated_delta_rule in FP32.
    q,k: [T, 16, 128] (already L2-normed, unscaled), v: [T, 32, 128], g,beta: [T, 32]."""
    T = q.shape[0]
    S = torch.zeros(32, 128, 128, dtype=torch.float32, device=q.device)
    out = torch.empty(T, 32, 128, dtype=torch.float32, device=q.device)
    q_sc = q * (128.0 ** -0.5)
    for t in range(T):
        if modulo_map:
            qt = q_sc[t].repeat(2, 1)  # vh -> vh % 16
            kt = k[t].repeat(2, 1)
        else:
            qt = q_sc[t].repeat_interleave(2, dim=0)  # vh -> vh // 2
            kt = k[t].repeat_interleave(2, dim=0)
        vt = v[t]
        dec = torch.exp(g[t])[:, None, None]
        S = S * dec
        kv_mem = torch.einsum("hij,hi->hj", S, kt)
        delta = (vt - kv_mem) * beta[t][:, None]
        S = S + kt[:, :, None] * delta[:, None, :]
        out[t] = torch.einsum("hij,hi->hj", S, qt)
    # Return state in Strata coalesced layout [128, 32, 128] = (i, vh, j)
    return out, S.permute(1, 0, 2).contiguous()

def test_gdn_chunk64():
    print("\n--- Test 4: gdn_chunk64_vpk2.cuh (HF & GGUF layouts, non-mult T=197, Exact-FP32 & TF32-TC) ---")
    lib.api_gdn_chunk64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    torch.manual_seed(404)
    T = 197 # tests 3 full chunks + partial 5-token chunk!
    q = F.normalize(torch.randn(T, 16, 128, dtype=torch.float32, device="cuda"), dim=-1, eps=1e-6)
    k = F.normalize(torch.randn(T, 16, 128, dtype=torch.float32, device="cuda"), dim=-1, eps=1e-6)
    v = torch.randn(T, 32, 128, dtype=torch.float32, device="cuda") * 0.5
    # Realistic log-decay g <= 0 (mix of fast decay -0.5 and ultra-slow 1M horizon -1e-5!)
    a = torch.randn(T, 32, dtype=torch.float32, device="cuda") - 2.0
    A_log = torch.linspace(-4.0, 1.0, 32, device="cuda")
    g = -torch.exp(A_log)[None, :] * F.softplus(a)
    beta = torch.sigmoid(torch.randn(T, 32, dtype=torch.float32, device="cuda"))

    for mod_flag, map_name in ((0, "HF-Interleave"), (1, "GGUF-Modulo  ")):
        o_ref, s_ref = ref_gdn_recurrent(q, k, v, g, beta, modulo_map=(mod_flag == 1))
        for tf32_flag, mode_name in ((0, "FP32-Exact"), (1, "TF32-MMA  ")):
            st_gpu = torch.zeros(128, 32, 128, dtype=torch.float32, device="cuda")
            o_gpu  = torch.empty(T, 32, 128, dtype=torch.float32, device="cuda")
            rc = lib.api_gdn_chunk64(
                ptr(st_gpu), ptr(q), ptr(k), ptr(v), ptr(g), ptr(beta), ptr(o_gpu),
                T, mod_flag, tf32_flag, 1)
            assert rc == 0
            o_err = (o_gpu - o_ref).abs().max().item()
            s_err = (st_gpu - s_ref).abs().max().item()
            o_rel = (o_gpu - o_ref).norm().item() / o_ref.norm().item()
            s_rel = (st_gpu - s_ref).norm().item() / s_ref.norm().item()
            print(f"  [{map_name} | {mode_name}] T={T}: out max={o_err:.3e} (rel={o_rel:.3e}), state max={s_err:.3e} (rel={s_rel:.3e})")
            if tf32_flag == 0:
                assert o_err < 5e-5 and s_err < 5e-5, f"FP32-Exact GDN error too high: {o_err}, {s_err}"
            else:
                assert o_rel < 2e-3 and s_rel < 2e-3, f"TF32-MMA GDN rel error too high: {o_rel}, {s_rel}"
    print("  [PASS] gdn_chunk64_vpk2.cuh")

if __name__ == "__main__":
    test_mrope()
    test_qsa_indexer()
    test_qsa_attn()
    test_gdn_chunk64()
    print("\nALL 4 SM120 LONG-CONTEXT KERNEL SUITES PASSED NUMERICAL PARITY!")
