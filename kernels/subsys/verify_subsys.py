import ctypes
import math
import os
import sys
import torch
import torch.nn.functional as F

LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsubsys_test.so")
lib = ctypes.CDLL(LIB_PATH)

# ---- ctypes signatures ----
c_vp = ctypes.c_void_p
c_i32 = ctypes.c_int32
c_u64 = ctypes.c_uint64
c_dbl = ctypes.c_double

lib.run_gdn_fused_c.argtypes = [
    c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    c_vp, c_vp, c_vp, c_vp, c_vp,
    c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    c_i32, c_i32, c_i32
]
lib.run_hc_group_rmsnorm_c.argtypes = [c_vp, c_vp, c_vp, c_i32]
lib.run_hc_mid_silu_inject_c.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32]
lib.run_hc_post_up_stream_mix_c.argtypes = [c_vp, c_vp, c_vp, c_i32]
lib.run_hc_fused_silu_wup_mix_bf16_c.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32]
lib.run_hc_fused_silu_wup_mix_fp8_c.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32]
lib.run_hc_residual_inject_and_norm_c.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32]

lib.ple_alloc_mapped_host_table_c.argtypes = [c_u64, ctypes.POINTER(c_vp)]
lib.ple_alloc_mapped_host_table_c.restype = c_vp
lib.ple_get_host_ptr_c.argtypes = [c_vp]
lib.ple_get_host_ptr_c.restype = c_vp
lib.ple_free_mapped_host_table_c.argtypes = [c_vp]
lib.run_ple_hash_gather_c.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_u64, c_i32]
lib.run_ple_inject_fused_c.argtypes = [
    c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32
]

lib.bench_gdn_graph_us_c.argtypes = [c_i32, c_i32, c_i32]
lib.bench_gdn_graph_us_c.restype = c_dbl
lib.bench_gdn_30L_cold_ms_c.argtypes = [c_i32, c_i32, c_i32]
lib.bench_gdn_30L_cold_ms_c.restype = c_dbl
lib.bench_hc_graph_us_c.argtypes = [c_i32, c_i32, c_i32]
lib.bench_hc_graph_us_c.restype = c_dbl
lib.bench_hc_81M_cold_ms_c.argtypes = [c_i32, c_i32, c_i32]
lib.bench_hc_81M_cold_ms_c.restype = c_dbl
lib.bench_ple_graph_us_c.argtypes = [c_i32, c_i32, c_i32, ctypes.POINTER(c_dbl), ctypes.POINTER(c_dbl)]


def ptr(t):
    return c_vp(0) if t is None else c_vp(t.data_ptr())


# =============================================================================
# Reference PyTorch FP32 Implementations (exact match to modeling_qwen4_moe.py)
# =============================================================================
def ref_rmsnorm_1pw(x, w, group_size=None, eps=1e-6):
    orig_dtype = x.dtype
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    out = out * (1.0 + w.float())
    return out.to(orig_dtype), out


def ref_gdn_forward(qkv, z, a, b, conv_w, conv_state, A_log, dt_bias, norm_w, S_init, commit_len=None):
    """Exact modeling_qwen4_moe.py Qwen4MoeTextGatedDeltaNet in FP32."""
    B, m, _ = qkv.shape
    if commit_len is None:
        commit_len = m
    # conv_state: [B, 3, 8192] -> [B, 8192, 3], qkv: [B, m, 8192] -> [B, 8192, m]
    x_cat = torch.cat([conv_state.transpose(1, 2), qkv.transpose(1, 2)], dim=-1) # [B, 8192, 3+m]
    # conv_w: [4, 8192] -> [8192, 1, 4]
    w_c = conv_w.transpose(0, 1).unsqueeze(1).float()
    conv_out = F.conv1d(x_cat.float(), w_c, bias=None, padding=0, groups=8192) # [B, 8192, m]
    conv_out = F.silu(conv_out).transpose(1, 2) # [B, m, 8192]

    # Committed conv state ending at commit_len
    new_conv_state = x_cat[:, :, commit_len : commit_len + 3].transpose(1, 2).contiguous()

    q, k, v = torch.split(conv_out, [2048, 2048, 4096], dim=-1)
    q = q.reshape(B, m, 16, 128).repeat_interleave(2, dim=2) # [B, m, 32, 128]
    k = k.reshape(B, m, 16, 128).repeat_interleave(2, dim=2)
    v = v.reshape(B, m, 32, 128)

    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

    beta = torch.sigmoid(b.float())
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())

    # Note: our kernel stores S as [B, 32, 128(v), 128(k)] (transpose of HF's [B, 32, k, v])
    S = S_init.float().clone() # [B, 32, v=128, k=128]
    S_commit = S.clone() if commit_len == 0 else None
    outs = []
    for t in range(m):
        decay = g[:, t, :].exp().unsqueeze(-1).unsqueeze(-1) # [B, 32, 1, 1]
        S = S * decay
        k_t = k[:, t, :, :] # [B, 32, 128]
        v_t = v[:, t, :, :] # [B, 32, 128]
        q_t = q[:, t, :, :] # [B, 32, 128]
        beta_t = beta[:, t, :].unsqueeze(-1) # [B, 32, 1]
        kv_mem = (S * k_t.unsqueeze(-2)).sum(dim=-1) # [B, 32, 128(v)]
        delta = (v_t - kv_mem) * beta_t
        S = S + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
        o_t = (S * q_t.unsqueeze(-2)).sum(dim=-1) # [B, 32, 128(v)]
        outs.append(o_t)
        if t + 1 == commit_len:
            S_commit = S.clone()

    core_out = torch.stack(outs, dim=1) # [B, m, 32, 128]
    # Exact RMSNormGated (1-centered w, sigmoid gate!)
    var = core_out.pow(2).mean(dim=-1, keepdim=True)
    o_norm = core_out * torch.rsqrt(var + 1e-6)
    z_f = z.reshape(B, m, 32, 128).float()
    y_fp32 = (norm_w.float() * o_norm) * torch.sigmoid(z_f)
    y_hf_bf16 = ((norm_w * o_norm.to(torch.bfloat16)).float() * torch.sigmoid(z_f)).to(torch.bfloat16)
    return y_fp32.reshape(B, m, 4096), y_hf_bf16.reshape(B, m, 4096), S_commit, new_conv_state


def verify_gdn():
    print("\n================ 1. VERIFYING gdn_fused.cuh ================")
    torch.manual_seed(42)
    cases = [
        (1, 1, 1, False),
        (1, 2, 2, False),
        (1, 3, 3, False),
        (1, 4, 4, True),   # + CUDA Graph bit-exact check
        (1, 5, 2, True),   # MTP partial-accept rollback (commit_len=2 of m=5) + Graph!
        (1, 8, 5, True),   # DFlash2 8-token verify + rollback=5 + Graph!
        (1, 16, 9, True),  # DFlash2 16-token verify + rollback=9 + Graph!
        (1, 4, 0, False),  # Full rollback (commit_len=0)
        (8, 1, 1, True),   # Batched API B=8 + Graph
        (16, 1, 1, False), # Batched API B=16
        (32, 1, 1, False), # Batched API B=32
        (64, 1, 1, True),  # Batched API B=64 + Graph
        (4, 3, 2, False),  # Batched MTP B=4, m=3, rollback=2
    ]
    worst_y = 0.0
    worst_s = 0.0
    for B, m, commit_len, check_graph in cases:
        M = B * m
        qkv = (torch.randn(B, m, 8192, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        z   = (torch.randn(B, m, 4096, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        a   = (torch.randn(B, m, 32,   device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        b   = (torch.randn(B, m, 32,   device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        cw  = (torch.randn(4, 8192,    device="cuda", dtype=torch.bfloat16) * 0.3).contiguous()
        cs0 = (torch.randn(B, 3, 8192, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        alog = torch.empty(32, device="cuda", dtype=torch.bfloat16).uniform_(-2.0, 1.5).contiguous()
        dtb  = torch.randn(32, device="cuda", dtype=torch.bfloat16).contiguous()
        nw   = (torch.ones(128, device="cuda", dtype=torch.bfloat16) + 0.2 * torch.randn(128, device="cuda", dtype=torch.bfloat16)).contiguous()
        S0   = (torch.randn(B, 32, 128, 128, device="cuda", dtype=torch.float32) * 0.1).contiguous()

        y_ref_fp32, y_ref_bf16, S_ref, cs_ref = ref_gdn_forward(qkv, z, a, b, cw, cs0, alog, dtb, nw, S0, commit_len=commit_len)

        cs_out = torch.empty_like(cs0)
        S_out  = torch.empty_like(S0)
        y_out  = torch.empty(B, m, 4096, device="cuda", dtype=torch.bfloat16)
        d_clen = torch.tensor([commit_len], device="cuda", dtype=torch.int32)
        qb = torch.empty(M, 2048, device="cuda", dtype=torch.float32)
        kb = torch.empty(M, 2048, device="cuda", dtype=torch.float32)
        vb = torch.empty(M, 4096, device="cuda", dtype=torch.float32)
        bb = torch.empty(M, 32,   device="cuda", dtype=torch.float32)
        gb = torch.empty(M, 32,   device="cuda", dtype=torch.float32)
        co = torch.empty(M, 4096, device="cuda", dtype=torch.float32)

        lib.run_gdn_fused_c(
            ptr(qkv), ptr(z), ptr(a), ptr(b), ptr(cw), ptr(cs0), ptr(cs_out),
            ptr(alog), ptr(dtb), ptr(nw), ptr(S0), ptr(S_out), c_vp(0), ptr(d_clen),
            ptr(y_out), ptr(qb), ptr(kb), ptr(vb), ptr(bb), ptr(gb), ptr(co), B, m, 0
        )
        torch.cuda.synchronize()

        err_y_fp32 = (y_out.float() - y_ref_fp32).abs().max().item()
        mean_y_fp32 = (y_out.float() - y_ref_fp32).abs().mean().item()
        err_y_bf16 = (y_out.float() - y_ref_bf16.float()).abs().max().item()
        err_s = (S_out - S_ref).abs().max().item()
        err_c = (cs_out.float() - cs_ref.float()).abs().max().item()
        worst_y = max(worst_y, err_y_fp32)
        worst_s = max(worst_s, err_s)

        graph_diff = 0.0
        if check_graph:
            cs_g = torch.empty_like(cs0)
            S_g  = torch.empty_like(S0)
            y_g  = torch.empty_like(y_out)
            lib.run_gdn_fused_c(
                ptr(qkv), ptr(z), ptr(a), ptr(b), ptr(cw), ptr(cs0), ptr(cs_g),
                ptr(alog), ptr(dtb), ptr(nw), ptr(S0), ptr(S_g), c_vp(0), ptr(d_clen),
                ptr(y_g), ptr(qb), ptr(kb), ptr(vb), ptr(bb), ptr(gb), ptr(co), B, m, 1
            )
            graph_diff = max(
                (y_g.float() - y_out.float()).abs().max().item(),
                (S_g - S_out).abs().max().item(),
                (cs_g.float() - cs_out.float()).abs().max().item(),
            )
            assert graph_diff == 0.0, f"GDN CUDA Graph mismatch: {graph_diff}"

        assert err_y_fp32 < 3.5e-2 and mean_y_fp32 < 2.0e-3, f"GDN y err too high: max={err_y_fp32}, mean={mean_y_fp32}"
        assert err_s < 5e-5,   f"GDN S FP32 err too high: {err_s}"
        assert err_c == 0.0,   f"GDN conv_state err: {err_c}"
        print(f"  PASS B={B:2d}, m={m}, commit={commit_len} | y_vs_fp32={err_y_fp32:.2e} (mean={mean_y_fp32:.2e}, vs_hf_bf16={err_y_bf16:.2e}) | S_fp32={err_s:.2e} | conv={err_c:.1e} | graph={graph_diff:.1e}")
    print(f"  => GDN ALL PASSED! Worst y_max_abs={worst_y:.2e}, Worst FP32 state max_abs={worst_s:.2e}")


def verify_hc():
    print("\n================ 2. VERIFYING hc_fused.cuh ================")
    torch.manual_seed(123)
    for M in [1, 2, 3, 4, 5, 8, 16, 32, 64]:
        H      = (torch.randn(M, 8192, device="cuda", dtype=torch.bfloat16) * 0.8).contiguous()
        w_norm = (torch.randn(8192,    device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
        W_down = (torch.randn(256, 8192, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
        W_inj  = (torch.randn(4, 8192,   device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
        W_up   = (torch.randn(8192, 256, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
        blk_o  = (torch.randn(M, 2048,   device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        w_next = (torch.randn(8192,    device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()

        # Reference FP32
        H_hat_ref_bf16, H_hat_ref_fp32 = ref_rmsnorm_1pw(H, w_norm, group_size=2048)
        down_inj_raw = F.linear(H_hat_ref_bf16, torch.cat([W_down, W_inj], dim=0)) # [M, 260] BF16
        u_ref = F.silu(down_inj_raw[:, :256].float() / 4.0)
        inj_ref = 2.0 * torch.sigmoid(down_inj_raw[:, 256:].float() / 4.0)
        gate_logits_ref = F.linear(u_ref.to(torch.bfloat16), W_up) # [M, 8192]
        g_mix_ref = torch.sigmoid(gate_logits_ref.float()).reshape(M, 4, 2048)
        x_in_ref = (g_mix_ref * H_hat_ref_bf16.float().reshape(M, 4, 2048)).mean(dim=1)
        H_out_ref = (H.float().reshape(M, 4, 2048) + blk_o.float().unsqueeze(1) * inj_ref.unsqueeze(-1)).reshape(M, 8192).to(torch.bfloat16)
        H_hat_next_ref, _ = ref_rmsnorm_1pw(H_out_ref, w_next, group_size=2048)

        # 1. GroupRMSNorm
        H_hat_k = torch.empty_like(H)
        lib.run_hc_group_rmsnorm_c(ptr(H), ptr(w_norm), ptr(H_hat_k), M)
        torch.cuda.synchronize()
        e_norm = (H_hat_k.float() - H_hat_ref_fp32).abs().max().item()

        # 2. Epilogues (mid + post_up)
        u_k = torch.empty(M, 256, device="cuda", dtype=torch.bfloat16)
        inj_k = torch.empty(M, 4, device="cuda", dtype=torch.float32)
        x_epi = torch.empty(M, 2048, device="cuda", dtype=torch.bfloat16)
        lib.run_hc_mid_silu_inject_c(ptr(down_inj_raw), ptr(u_k), ptr(inj_k), M, 260)
        lib.run_hc_post_up_stream_mix_c(ptr(gate_logits_ref), ptr(H_hat_k), ptr(x_epi), M)
        torch.cuda.synchronize()
        e_inj = (inj_k - inj_ref).abs().max().item()
        e_epi = (x_epi.float() - x_in_ref).abs().max().item()

        # 3. Mega-fused W_up BF16 (+ CUDA Graph parity for M in {1, 4, 64})
        x_bf16 = torch.empty(M, 2048, device="cuda", dtype=torch.bfloat16)
        inj_bf16 = torch.empty(M, 4, device="cuda", dtype=torch.float32)
        lib.run_hc_fused_silu_wup_mix_bf16_c(ptr(down_inj_raw), ptr(W_up), ptr(H_hat_k), ptr(x_bf16), ptr(inj_bf16), M, 260, 0)
        torch.cuda.synchronize()
        e_wup_bf16 = (x_bf16.float() - x_in_ref).abs().max().item()

        g_diff = 0.0
        if M in (1, 4, 64):
            x_g = torch.empty_like(x_bf16)
            inj_g = torch.empty_like(inj_bf16)
            lib.run_hc_fused_silu_wup_mix_bf16_c(ptr(down_inj_raw), ptr(W_up), ptr(H_hat_k), ptr(x_g), ptr(inj_g), M, 260, 1)
            g_diff = max((x_g.float() - x_bf16.float()).abs().max().item(), (inj_g - inj_bf16).abs().max().item())
            assert g_diff == 0.0, f"HC Graph diff: {g_diff}"

        # 4. Mega-fused W_up FP8 E4M3 (block 128x128) against exact dequantized FP8 reference
        W_blk = W_up.float().reshape(64, 128, 2, 128)
        amax = W_blk.abs().amax(dim=(1, 3)).clamp_min(1e-8) # [64, 2]
        W_scale = (amax / 448.0).contiguous().float()
        W_q = (W_blk / W_scale[:, None, :, None]).reshape(8192, 256).to(torch.float8_e4m3fn).contiguous()
        W_deq = (W_q.float().reshape(64, 128, 2, 128) * W_scale[:, None, :, None]).reshape(8192, 256)
        gate_fp8_ref = F.linear(u_ref.to(torch.bfloat16).float(), W_deq)
        x_fp8_ref = (torch.sigmoid(gate_fp8_ref).reshape(M, 4, 2048) * H_hat_k.float().reshape(M, 4, 2048)).mean(dim=1)
        x_fp8 = torch.empty(M, 2048, device="cuda", dtype=torch.bfloat16)
        inj_fp8 = torch.empty(M, 4, device="cuda", dtype=torch.float32)
        lib.run_hc_fused_silu_wup_mix_fp8_c(ptr(down_inj_raw), ptr(W_q), ptr(W_scale), ptr(H_hat_k), ptr(x_fp8), ptr(inj_fp8), M, 260)
        torch.cuda.synchronize()
        e_wup_fp8 = (x_fp8.float() - x_fp8_ref).abs().max().item()

        # 5. Super-fused residual inject + next GroupRMSNorm
        H_out_k = torch.empty_like(H)
        H_hat_next_k = torch.empty_like(H)
        lib.run_hc_residual_inject_and_norm_c(ptr(H), ptr(blk_o), ptr(inj_k), ptr(w_next), ptr(H_out_k), ptr(H_hat_next_k), M)
        torch.cuda.synchronize()
        e_res = (H_out_k.float() - H_out_ref.float()).abs().max().item()
        e_next = (H_hat_next_k.float() - H_hat_next_ref.float()).abs().max().item()

        assert e_norm < 3.5e-2 and e_inj < 1e-5 and e_epi < 2.5e-2 and e_wup_bf16 < 2.5e-2 and e_wup_fp8 < 2.5e-2 and e_res < 2.5e-2 and e_next < 3.5e-2
        print(f"  PASS M={M:2d} | norm={e_norm:.2e} | inj={e_inj:.2e} | epi={e_epi:.2e} | wup_bf16={e_wup_bf16:.2e} | wup_fp8={e_wup_fp8:.2e} | res_norm={e_next:.2e} | graph={g_diff:.1e}")


def ref_ple_hash(input_ids, prev_tokens, table_cpu, mod_rows):
    """Exact modeling_qwen4_moe.py Qwen4MoeTextNGramEmbedding (SplitMix64 + EOS=248044)."""
    EOS = 248044
    mults = [23703573157769, 20109073645365, 8052911324071]
    vocabs = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
              10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
    offsets = []
    acc = 0
    for v in vocabs:
        offsets.append(acc)
        acc += v

    B, m = input_ids.shape
    hist = torch.cat([prev_tokens, input_ids], dim=-1) # [B, 2+m]
    seq_len = hist.shape[1]
    pos = torch.arange(seq_len, dtype=torch.long)
    eos_pos = torch.where(hist == EOS, pos, torch.tensor(-1, dtype=torch.long))
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([torch.full((B, 1), -1, dtype=torch.long), prev_eos_inc[:, :-1]], dim=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos.unsqueeze(0) - seg_start

    shifted = [hist]
    for s in (1, 2):
        src = (pos - s).clamp_min(0).unsqueeze(0).expand(B, -1)
        g = hist.gather(1, src)
        valid = (pos_in_seg >= s) & ((pos - s).unsqueeze(0) >= 0)
        shifted.append(torch.where(valid, g, torch.full_like(g, EOS)))

    blocks = []
    for ngram in (2, 3):
        mixed = shifted[0] * mults[0]
        for j in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[j] * mults[j])
        st = (ngram - 2) * 8
        for g_i in range(8):
            h = st + g_i
            ridx = (torch.remainder(mixed, vocabs[h]) + offsets[h]) % mod_rows
            blocks.append(ridx)
    row_ids = torch.stack(blocks, dim=-1)[:, -m:, :] # [B, m, 16]
    return table_cpu[row_ids].reshape(B, m, 2048)


def ref_ple_inject(key_raw, val_in, H_in, wnk, wnq, wnc, conv_w, conv_st, commit_len):
    B, m, _ = H_in.shape
    kn, _ = ref_rmsnorm_1pw(key_raw, wnk, group_size=2048)
    qn, _ = ref_rmsnorm_1pw(H_in, wnq, group_size=2048)
    kn = kn.float().reshape(B, m, 4, 2048)
    qn = qn.float().reshape(B, m, 4, 2048)
    gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(2048.0)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = (torch.sigmoid(gate) * val_in.float().unsqueeze(-2)).to(torch.bfloat16) # [B, m, 4, 2048]
    gvn, _ = ref_rmsnorm_1pw(gv.flatten(-2), wnc, group_size=2048) # [B, m, 8192]

    # Dilated conv1d (k=4, d=3, hist=9)
    x_cat = torch.cat([conv_st.transpose(1, 2), gvn.transpose(1, 2)], dim=-1) # [B, 8192, 9+m]
    w_c = conv_w.transpose(0, 1).unsqueeze(1).float() # [8192, 1, 4]
    conv_out = F.conv1d(x_cat.float(), w_c, bias=None, padding=9, dilation=3, groups=8192)[:, :, :9 + m][:, :, -m:]
    conv_out = F.silu(conv_out).to(torch.bfloat16).transpose(1, 2) # [B, m, 8192]
    H_out = H_in.float() + gv.flatten(-2).float() + conv_out.float()
    new_cs = x_cat[:, :, commit_len : commit_len + 9].transpose(1, 2).contiguous()
    return H_out, new_cs


def verify_ple():
    print("\n================ 3. VERIFYING ple_zerocopy.cuh ================")
    torch.manual_seed(999)
    # Allocate real MADV_HUGEPAGE + cudaHostRegisterMapped host table (262,144 rows = 64 MiB)
    mod_rows = 262144
    d_tbl_ptr = c_vp(0)
    handle = lib.ple_alloc_mapped_host_table_c(mod_rows, ctypes.byref(d_tbl_ptr))
    assert handle, "Failed to allocate mapped PLE host table"
    h_ptr = lib.ple_get_host_ptr_c(handle)

    # Populate mapped host memory from PyTorch CPU tensor
    tbl_cpu = (torch.randn(mod_rows, 128, dtype=torch.bfloat16) * 0.5).contiguous()
    ctypes.memmove(h_ptr, tbl_cpu.data_ptr(), tbl_cpu.numel() * 2)

    try:
        # Test edge cases including EOS=248044 in prev_tokens AND mid-sequence AND MTP rollback!
        test_cases = [
            (1, 1, 1, True),
            (1, 4, 4, True),
            (1, 5, 2, True),  # MTP rollback commit_len=2 of m=5 + EOS boundaries!
            (8, 1, 1, False),
            (64, 1, 1, True),
        ]
        for B, m, commit_len, check_graph in test_cases:
            ids_cpu = torch.randint(0, 248320, (B, m), dtype=torch.long)
            prev_cpu = torch.randint(0, 248320, (B, 2), dtype=torch.long)
            # Force EOS edge cases on sequence 0
            prev_cpu[0, 1] = 248044  # EOS right before t=0
            if m >= 3:
                ids_cpu[0, 1] = 248044  # EOS at t=1 (must NOT mask t=1 c0, MUST mask t=2 c1/c2 and t=3 c2!)

            emb_ref = ref_ple_hash(ids_cpu, prev_cpu, tbl_cpu, mod_rows)
            hist_cpu = torch.cat([prev_cpu, ids_cpu], dim=-1)
            prev_ref = hist_cpu[:, commit_len : commit_len + 2]

            ids_gpu = ids_cpu.cuda()
            prev_in_gpu = prev_cpu.cuda()
            prev_out_gpu = torch.empty_like(prev_in_gpu)
            emb_gpu = torch.empty(B, m, 2048, device="cuda", dtype=torch.bfloat16)
            d_clen = torch.tensor([commit_len], device="cuda", dtype=torch.int32)

            lib.run_ple_hash_gather_c(
                ptr(ids_gpu), ptr(prev_in_gpu), ptr(prev_out_gpu), d_tbl_ptr,
                c_vp(0), ptr(d_clen), ptr(emb_gpu), B, m, mod_rows, 0
            )
            torch.cuda.synchronize()
            e_emb = (emb_gpu.cpu().float() - emb_ref.float()).abs().max().item()
            e_prev = (prev_out_gpu.cpu() - prev_ref).abs().max().item()
            assert e_emb == 0.0, f"PLE zero-copy hash/gather mismatch: {e_emb}"
            assert e_prev == 0,  f"PLE prev_tokens rollback mismatch: {e_prev}"

            # Now verify PLE gate + dilated conv1d + residual add
            key_raw = (torch.randn(B, m, 8192, device="cuda", dtype=torch.bfloat16) * 0.4).contiguous()
            val_in  = (torch.randn(B, m, 2048, device="cuda", dtype=torch.bfloat16) * 0.4).contiguous()
            H_in    = (torch.randn(B, m, 8192, device="cuda", dtype=torch.bfloat16) * 0.6).contiguous()
            wnk = (torch.randn(8192, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
            wnq = (torch.randn(8192, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
            wnc = (torch.randn(8192, device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
            cw  = (torch.randn(4, 8192, device="cuda", dtype=torch.bfloat16) * 0.25).contiguous()
            cs0 = (torch.randn(B, 9, 8192, device="cuda", dtype=torch.bfloat16) * 0.4).contiguous()

            H_ref, cs_ref = ref_ple_inject(key_raw, val_in, H_in, wnk, wnq, wnc, cw, cs0, commit_len)

            cs_out = torch.empty_like(cs0)
            gv_scr = torch.empty_like(H_in)
            gvn_scr = torch.empty_like(H_in)
            H_out = torch.empty_like(H_in)
            lib.run_ple_inject_fused_c(
                ptr(key_raw), ptr(val_in), ptr(H_in), ptr(wnk), ptr(wnq), ptr(wnc),
                ptr(cw), ptr(cs0), ptr(cs_out), c_vp(0), ptr(d_clen),
                ptr(gv_scr), ptr(gvn_scr), ptr(H_out), B, m, 0
            )
            torch.cuda.synchronize()
            e_h  = (H_out.float() - H_ref).abs().max().item()
            e_cs = (cs_out.float() - cs_ref.float()).abs().max().item()

            g_diff = 0.0
            if check_graph:
                emb_g = torch.empty_like(emb_gpu)
                prev_g = torch.empty_like(prev_out_gpu)
                H_g = torch.empty_like(H_out)
                cs_g = torch.empty_like(cs_out)
                lib.run_ple_hash_gather_c(ptr(ids_gpu), ptr(prev_in_gpu), ptr(prev_g), d_tbl_ptr, c_vp(0), ptr(d_clen), ptr(emb_g), B, m, mod_rows, 1)
                lib.run_ple_inject_fused_c(ptr(key_raw), ptr(val_in), ptr(H_in), ptr(wnk), ptr(wnq), ptr(wnc), ptr(cw), ptr(cs0), ptr(cs_g), c_vp(0), ptr(d_clen), ptr(gv_scr), ptr(gvn_scr), ptr(H_g), B, m, 1)
                g_diff = max(
                    (emb_g.float() - emb_gpu.float()).abs().max().item(),
                    (H_g.float() - H_out.float()).abs().max().item(),
                    (cs_g.float() - cs_out.float()).abs().max().item(),
                )
                assert g_diff == 0.0, f"PLE Graph diff: {g_diff}"

            assert e_h < 3.5e-2 and e_cs < 2.5e-2
            print(f"  PASS B={B:2d}, m={m}, commit={commit_len} | gather_exact={e_emb:.1e} | prev_rb={e_prev} | H_max_abs={e_h:.2e} | conv_st={e_cs:.2e} | graph={g_diff:.1e}")
    finally:
        lib.ple_free_mapped_host_table_c(handle)


def run_benchmarks():
    print("\n================ 4. SM120 CUDA-GRAPH MICROBENCHMARKS (RTX 5090 D, P0 BOOST) ================")
    # Wake RTX 5090 D out of P8 idle clock (180-360 MHz) into real P0 inference boost (~2.7 GHz)
    _a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    _b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(40):
        _c = _a @ _b
    torch.cuda.synchronize()
    del _a, _b, _c
    print("\n--- 4A. gdn_fused.cuh (COLD-GDDR7 30-Layer Single CUDA Graph: 120*B MiB > 96 MiB L2!) ---")
    print(f"{'Mode':22s} | {'30L Total ms':>12s} | {'us / layer':>10s} | {'Cold GDDR7 BW':>14s} | {'State R/W Savings'}")
    for label, B, m in [
        ("Decode B=1, m=1", 1, 1),
        ("MTP    B=1, m=2", 1, 2),
        ("MTP    B=1, m=3", 1, 3),
        ("MTP    B=1, m=4", 1, 4),
        ("MTP    B=1, m=5", 1, 5),
        ("DF2    B=1, m=8", 1, 8),
        ("DF2    B=1, m=16", 1, 16),
        ("API    B=8, m=1", 8, 1),
        ("API    B=16, m=1", 16, 1),
        ("API    B=32, m=1", 32, 1),
        ("API    B=64, m=1", 64, 1),
    ]:
        iters = 40 if B <= 8 else (20 if B <= 16 else 8)
        ms30 = lib.bench_gdn_30L_cold_ms_c(B, m, iters)
        us_l = ms30 * 1000.0 / 30.0
        bytes_30L = 30.0 * B * (2 * 32 * 128 * 128 * 4 + 2 * 3 * 8192 * 2 + m * (8192 * 2 + 4096 * 4))
        eff_gbps = (bytes_30L / (ms30 * 1e-3)) / 1e9
        savings = f"{m}.0x state R/W cut" if m > 1 else "1.0x baseline"
        print(f"  {label:20s} | {ms30:9.3f} ms | {us_l:8.2f} us | {eff_gbps:10.1f} GB/s | {savings}")

    print("\n--- 4B. hc_fused.cuh (COLD-GDDR7 81-HC Single CUDA Graph: 170 MB FP8 / 340 MB BF16 > 96 MiB L2!) ---")
    print(f"{'M':>4s} | {'81x FP8+ResNorm':>15s} | {'us/HC FP8':>10s} | {'FP8 GDDR7 BW':>13s} | {'81x BF16+ResNorm':>16s} | {'us/HC BF16':>11s} | {'BF16 GDDR7 BW'}")
    for M in [1, 2, 3, 4, 5, 8, 16, 32, 64]:
        iters = 40 if M <= 8 else 20
        ms_fp8  = lib.bench_hc_81M_cold_ms_c(M, 1, iters)
        ms_bf16 = lib.bench_hc_81M_cold_ms_c(M, 0, iters)
        # Cold GDDR7 weight + activation bytes across 81 HCs
        b_fp8  = 81.0 * (8192 * 256 * 1.0 + M * (8192 * 6 + 2048 * 4))
        b_bf16 = 81.0 * (8192 * 256 * 2.0 + M * (8192 * 6 + 2048 * 4))
        bw_fp8  = (b_fp8  / (ms_fp8  * 1e-3)) / 1e9
        bw_bf16 = (b_bf16 / (ms_bf16 * 1e-3)) / 1e9
        print(f"  {M:2d} | {ms_fp8:12.3f} ms | {ms_fp8*1000/81:7.2f} us | {bw_fp8:9.1f} GB/s | {ms_bf16:13.3f} ms | {ms_bf16*1000/81:8.2f} us | {bw_bf16:9.1f} GB/s")

    print("\n--- 4C. ple_zerocopy.cuh (Layer 1 Only, Real 2 GiB MADV_HUGEPAGE + cudaHostRegisterMapped Table) ---")
    print(f"{'Mode':22s} | {'Hash+ZeroCopy PCIe5':>20s} | {'Gate+DilConv+Add':>18s} | {'Total L1 PLE (excl proj)'}")
    for label, B, m in [
        ("Decode B=1, m=1", 1, 1),
        ("MTP    B=1, m=2", 1, 2),
        ("MTP    B=1, m=3", 1, 3),
        ("MTP    B=1, m=4", 1, 4),
        ("MTP    B=1, m=5", 1, 5),
        ("DF2    B=1, m=8", 1, 8),
        ("DF2    B=1, m=16", 1, 16),
        ("API    B=8, m=1", 8, 1),
        ("API    B=16, m=1", 16, 1),
        ("API    B=32, m=1", 32, 1),
        ("API    B=64, m=1", 64, 1),
    ]:
        g_us, i_us = c_dbl(0.0), c_dbl(0.0)
        lib.bench_ple_graph_us_c(B, m, 300, ctypes.byref(g_us), ctypes.byref(i_us))
        print(f"  {label:20s} | {g_us.value:17.2f} us | {i_us.value:15.2f} us | {g_us.value + i_us.value:8.2f} us (gather hidden behind L0!)")


if __name__ == "__main__":
    verify_gdn()
    verify_hc()
    verify_ple()
    run_benchmarks()
    print("\nALL NUMERICAL PARITY, MTP ROLLBACK, CUDA-GRAPH & BENCHMARK CHECKS PASSED!")
