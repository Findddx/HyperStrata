#pragma once
// =============================================================================
// Qwen4-35B-A3B Fused Gated DeltaNet (GDN) Kernels — SM120 (Blackwell)
// =============================================================================
// Exact architecture specs (verified from Qwen/Qwen4-35B-A3B & modeling_qwen4_moe.py):
//   - 30 linear_attention layers (layers 0,1,2, 4,5,6, ..., 36,37,38)
//   - num_k_heads = 16, head_k_dim = 128 (key_dim = 2048)
//   - num_v_heads = 32, head_v_dim = 128 (value_dim = 4096), GVA ratio = 2
//   - conv_dim = 2048 + 2048 + 4096 = 8192, conv_kernel_size = 4 (state_len = 3)
//   - Recurrent state: FP32 [B, 32, 128(v), 128(k)] = 2.00 MiB/seq/layer (60 MiB/30L)
//   - Output gate: Qwen4MoeTextRMSNormGated(128, eps=1e-6, activation="sigmoid")
//                  CRITICAL: 1-centered weight `w` (NO `1 + w`) + sigmoid(z)!
//
// CUDA-Graph-Safe Design:
//   - Zero host syncs, zero dynamic allocations, device-pointer commit_len support.
//   - Single-pass multi-token (m = 1..8) FP32 state recurrence keeps S in warp
//     registers across all m steps (1 read + 1 write instead of m reads + m writes).
//   - Splits 128 v-rows per head across TV=8 CTAs (256 CTAs for B=1 -> saturates
//     all 170 SMs on RTX 5090 D!) when B <= 2, and uses TV=1 fully-fused single
//     kernel (with in-register RMSNormGated!) when B >= 4 (128..2048 CTAs).
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace qwen4 {
namespace subsys {

constexpr int GDN_NUM_K_HEADS    = 16;
constexpr int GDN_NUM_V_HEADS    = 32;
constexpr int GDN_HEAD_DIM       = 128;
constexpr int GDN_KEY_DIM        = GDN_NUM_K_HEADS * GDN_HEAD_DIM;       // 2048
constexpr int GDN_VAL_DIM        = GDN_NUM_V_HEADS * GDN_HEAD_DIM;       // 4096
constexpr int GDN_CONV_DIM       = 2 * GDN_KEY_DIM + GDN_VAL_DIM;        // 8192
constexpr int GDN_CONV_KERNEL    = 4;
constexpr int GDN_CONV_STATE_LEN = GDN_CONV_KERNEL - 1;                  // 3
constexpr int GDN_MAX_MTP_M      = 16;                                   // supports MTP (m=1..5) & DFlash2 (m=8..16) single-pass!
constexpr float GDN_RMS_EPS      = 1e-6f;
constexpr float GDN_Q_SCALE      = 0.08838834764831844f;                 // 1 / sqrt(128)

__device__ __forceinline__ float gdn_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float gdn_softplus(float x) {
    // Matches torch.nn.functional.softplus(x, beta=1, threshold=20)
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float gdn_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// =============================================================================
// Kernel 1: Fused Conv1D (K=4, dim=8192) + SiLU + Q/K FP32 L2Norm + Beta/G Prep
// =============================================================================
// Layout:
//   qkv_in:         [B, m, 8192] BF16 (channel order: Q[2048], K[2048], V[4096])
//   a_in, b_in:     [B, m, 32]   BF16
//   conv_w:         [4, 8192]    BF16 (transposed from [8192, 1, 4] for 100% coalescing!)
//                   where tap j=0 is oldest (t-3) and tap j=3 is current (t)
//   conv_state_in:  [num_slots, 3, 8192] BF16 (time-major [slot][0..2][c], 0=oldest, 2=most recent)
//   conv_state_out: [num_slots, 3, 8192] BF16 (may alias conv_state_in for in-place commit,
//                   or separate buffer for zero-copy MTP rollback!)
//   A_log, dt_bias: [32] BF16
//   slot_ids:       [B] int32_t (nullable -> identity slot = b)
//   d_commit_len:   [1] int32_t device pointer (nullable -> commit all m tokens).
//                   If non-null, conv_state_out records the 3-step history ending at
//                   token index (*d_commit_len - 1), enabling Graph-safe MTP rollback!
// Outputs (FP32, contiguous per [B, m, head, 128]):
//   q_out:    [B, m, 16, 128] FP32 (L2-normalized & scaled by 1/sqrt(128))
//   k_out:    [B, m, 16, 128] FP32 (L2-normalized)
//   v_out:    [B, m, 32, 128] FP32 (SiLU(conv1d))
//   beta_out: [B, m, 32]      FP32 (sigmoid(b))
//   g_out:    [B, m, 32]      FP32 (-exp(A_log) * softplus(a + dt_bias))
//
// Grid: (65, B), Block: 32 (1 warp per 128-channel head: 16 Q + 16 K + 32 V + 1 beta/g)
// =============================================================================
__global__ void gdn_conv1d_norm_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_state_in,
    __nv_bfloat16*       __restrict__ conv_state_out,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const int32_t*       __restrict__ slot_ids,
    const int32_t*       __restrict__ d_commit_len,
    float*               __restrict__ q_out,
    float*               __restrict__ k_out,
    float*               __restrict__ v_out,
    float*               __restrict__ beta_out,
    float*               __restrict__ g_out,
    int m
) {
    const int head_blk = blockIdx.x; // 0..15: Q, 16..31: K, 32..63: V, 64: beta & g
    const int b        = blockIdx.y;
    const int lane     = threadIdx.x; // 0..31

    // Block 64 computes beta & g for all 32 value heads across m steps
    if (head_blk == 64) {
        const float alog_exp = expf(__bfloat162float(A_log[lane]));
        const float dtb      = __bfloat162float(dt_bias[lane]);
        for (int t = 0; t < m; ++t) {
            const size_t idx = ((size_t)b * m + t) * GDN_NUM_V_HEADS + lane;
            const float a_val = __bfloat162float(a_in[idx]);
            const float b_val = __bfloat162float(b_in[idx]);
            beta_out[idx] = gdn_sigmoid(b_val);
            g_out[idx]    = -alog_exp * gdn_softplus(a_val + dtb);
        }
        return;
    }

    const int slot = slot_ids ? slot_ids[b] : b;
    int commit_len = d_commit_len ? *d_commit_len : m;
    if (commit_len < 0) commit_len = 0;
    if (commit_len > m) commit_len = m;

    // Each lane owns 4 contiguous channels within this 128-channel head (4 * 32 = 128)
    const int base_c = head_blk * GDN_HEAD_DIM + lane * 4;

    // Load 4 conv taps x 4 channels (coalesced 64-bit / uint2 loads)
    float w0[4], w1[4], w2[4], w3[4];
    {
        const __nv_bfloat162* pw0 = reinterpret_cast<const __nv_bfloat162*>(conv_w + 0 * GDN_CONV_DIM + base_c);
        const __nv_bfloat162* pw1 = reinterpret_cast<const __nv_bfloat162*>(conv_w + 1 * GDN_CONV_DIM + base_c);
        const __nv_bfloat162* pw2 = reinterpret_cast<const __nv_bfloat162*>(conv_w + 2 * GDN_CONV_DIM + base_c);
        const __nv_bfloat162* pw3 = reinterpret_cast<const __nv_bfloat162*>(conv_w + 3 * GDN_CONV_DIM + base_c);
        __nv_bfloat162 t0a = pw0[0], t0b = pw0[1];
        __nv_bfloat162 t1a = pw1[0], t1b = pw1[1];
        __nv_bfloat162 t2a = pw2[0], t2b = pw2[1];
        __nv_bfloat162 t3a = pw3[0], t3b = pw3[1];
        w0[0] = __bfloat162float(t0a.x); w0[1] = __bfloat162float(t0a.y); w0[2] = __bfloat162float(t0b.x); w0[3] = __bfloat162float(t0b.y);
        w1[0] = __bfloat162float(t1a.x); w1[1] = __bfloat162float(t1a.y); w1[2] = __bfloat162float(t1b.x); w1[3] = __bfloat162float(t1b.y);
        w2[0] = __bfloat162float(t2a.x); w2[1] = __bfloat162float(t2a.y); w2[2] = __bfloat162float(t2b.x); w2[3] = __bfloat162float(t2b.y);
        w3[0] = __bfloat162float(t3a.x); w3[1] = __bfloat162float(t3a.y); w3[2] = __bfloat162float(t3b.x); w3[3] = __bfloat162float(t3b.y);
    }

    // Load 3-step conv history into registers: h0 (t-3), h1 (t-2), h2 (t-1)
    __nv_bfloat162 bh0a, bh0b, bh1a, bh1b, bh2a, bh2b;
    const size_t st_base = (size_t)slot * GDN_CONV_STATE_LEN * GDN_CONV_DIM + base_c;
    {
        const __nv_bfloat162* ps0 = reinterpret_cast<const __nv_bfloat162*>(conv_state_in + st_base + 0 * GDN_CONV_DIM);
        const __nv_bfloat162* ps1 = reinterpret_cast<const __nv_bfloat162*>(conv_state_in + st_base + 1 * GDN_CONV_DIM);
        const __nv_bfloat162* ps2 = reinterpret_cast<const __nv_bfloat162*>(conv_state_in + st_base + 2 * GDN_CONV_DIM);
        bh0a = ps0[0]; bh0b = ps0[1];
        bh1a = ps1[0]; bh1b = ps1[1];
        bh2a = ps2[0]; bh2b = ps2[1];
    }

    float h0[4] = {__bfloat162float(bh0a.x), __bfloat162float(bh0a.y), __bfloat162float(bh0b.x), __bfloat162float(bh0b.y)};
    float h1[4] = {__bfloat162float(bh1a.x), __bfloat162float(bh1a.y), __bfloat162float(bh1b.x), __bfloat162float(bh1b.y)};
    float h2[4] = {__bfloat162float(bh2a.x), __bfloat162float(bh2a.y), __bfloat162float(bh2b.x), __bfloat162float(bh2b.y)};

    // Rolling BF16 snapshots for commit_len state writeout
    __nv_bfloat162 c0a = bh0a, c0b = bh0b, c1a = bh1a, c1b = bh1b, c2a = bh2a, c2b = bh2b;

    const bool is_q = (head_blk < 16);
    const bool is_k = (head_blk >= 16 && head_blk < 32);

    for (int t = 0; t < m; ++t) {
        const size_t in_off = ((size_t)b * m + t) * GDN_CONV_DIM + base_c;
        const __nv_bfloat162* pin = reinterpret_cast<const __nv_bfloat162*>(qkv_in + in_off);
        __nv_bfloat162 xa = pin[0], xb = pin[1];
        float x[4] = {__bfloat162float(xa.x), __bfloat162float(xa.y), __bfloat162float(xb.x), __bfloat162float(xb.y)};

        float y[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float conv_val = w0[i] * h0[i] + w1[i] * h1[i] + w2[i] * h2[i] + w3[i] * x[i];
            y[i] = gdn_silu(conv_val);
            h0[i] = h1[i];
            h1[i] = h2[i];
            h2[i] = x[i];
        }

        // Advance committed BF16 history only up to commit_len
        if (t < commit_len) {
            c0a = c1a; c0b = c1b;
            c1a = c2a; c1b = c2b;
            c2a = xa;  c2b = xb;
        }

        if (is_q || is_k) {
            float sq = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
            sq = gdn_warp_sum(sq);
            float inv = rsqrtf(sq + GDN_RMS_EPS);
            if (is_q) inv *= GDN_Q_SCALE;

            float4 out4 = make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
            const int kh = is_q ? head_blk : (head_blk - 16);
            float* dst = is_q ? q_out : k_out;
            const size_t out_off = (((size_t)b * m + t) * GDN_NUM_K_HEADS + kh) * GDN_HEAD_DIM + lane * 4;
            *reinterpret_cast<float4*>(dst + out_off) = out4;
        } else {
            float4 out4 = make_float4(y[0], y[1], y[2], y[3]);
            const int vh = head_blk - 32;
            const size_t out_off = (((size_t)b * m + t) * GDN_NUM_V_HEADS + vh) * GDN_HEAD_DIM + lane * 4;
            *reinterpret_cast<float4*>(v_out + out_off) = out4;
        }
    }

    // Write committed 3-step conv state (skipped if conv_state_out == nullptr)
    if (conv_state_out != nullptr) {
        __nv_bfloat162* po0 = reinterpret_cast<__nv_bfloat162*>(conv_state_out + st_base + 0 * GDN_CONV_DIM);
        __nv_bfloat162* po1 = reinterpret_cast<__nv_bfloat162*>(conv_state_out + st_base + 1 * GDN_CONV_DIM);
        __nv_bfloat162* po2 = reinterpret_cast<__nv_bfloat162*>(conv_state_out + st_base + 2 * GDN_CONV_DIM);
        po0[0] = c0a; po0[1] = c0b;
        po1[0] = c1a; po1[1] = c1b;
        po2[0] = c2a; po2[1] = c2b;
    }
}

// =============================================================================
// Kernel 2A: High-Occupancy Multi-Token (m = 1..8) Single-Pass FP32 Recurrence
//            Split across V-tiles (TV = 8 -> 256 CTAs for B=1 -> saturates 170 SMs!)
// =============================================================================
// State layout: S[slot, h_v (0..31), v_row (0..127), k_col (0..127)] FP32
//   - Notice v_row is outer, k_col is contiguous (innermost):
//     Every v_row is 100% independent across all m steps -> ZERO cross-CTA sync!
//   - Each CTA processes ROWS_PER_CTA = 128 / TV = 16 v-rows (4 warps x 4 rows/warp).
//   - Each thread holds 4 rows x 4 k-elems = 16 FP32 state registers -> ZERO spill!
//   - Single pass: reads S_in ONCE, steps m tokens in registers, writes S_out ONCE
//     at step == commit_len - 1 (supporting Graph-safe MTP rollback / ping-pong!).
// =============================================================================
template <int TV = 8, bool GGUF_MODULO_GVA = false>
__global__ void gdn_recurrent_multistep_tiled_kernel(
    const float*   __restrict__ q_in,        // [B, m, 16, 128] FP32
    const float*   __restrict__ k_in,        // [B, m, 16, 128] FP32
    const float*   __restrict__ v_in,        // [B, m, 32, 128] FP32
    const float*   __restrict__ beta_in,     // [B, m, 32]      FP32
    const float*   __restrict__ g_in,        // [B, m, 32]      FP32
    const float*   __restrict__ S_in,        // [slots, 32, 128, 128] FP32
    float*         __restrict__ S_out,       // [slots, 32, 128, 128] FP32 (may alias S_in)
    const int32_t* __restrict__ slot_ids,    // [B] nullable
    const int32_t* __restrict__ d_commit_len,// [1] nullable (commit state at step+1 == *d_commit_len)
    float*         __restrict__ core_out,    // [B, m, 32, 128] FP32 (L2-resident for epilogue)
    int m
) {
    static_assert(GDN_HEAD_DIM % TV == 0, "TV must divide 128");
    constexpr int ROWS_PER_CTA = GDN_HEAD_DIM / TV;  // 16 when TV=8
    constexpr int WARPS        = 4;
    static_assert(ROWS_PER_CTA % WARPS == 0, "ROWS_PER_CTA must divide by 4 warps");
    constexpr int ROWS_PER_WARP = ROWS_PER_CTA / WARPS; // 4 when TV=8

    const int tile_v = blockIdx.x; // 0..TV-1
    const int vh     = blockIdx.y; // 0..31
    const int b      = blockIdx.z; // 0..B-1
    const int kh     = GGUF_MODULO_GVA ? (vh & 15) : (vh >> 1); // HF repeat_interleave vs GGUF/Strata modulo

    const int tid    = threadIdx.x; // 0..127
    const int warp   = tid >> 5;    // 0..3
    const int lane   = tid & 31;    // 0..31

    const int slot = slot_ids ? slot_ids[b] : b;
    int commit_len = d_commit_len ? *d_commit_len : m;
    if (commit_len < 0) commit_len = 0;
    if (commit_len > m) commit_len = m;

    // Shared memory caches q[m][128], k[m][128], decay[m], beta[m] (8.1 KiB max for m=8)
    __shared__ float4 s_q[GDN_MAX_MTP_M][32];
    __shared__ float4 s_k[GDN_MAX_MTP_M][32];
    __shared__ float  s_decay[GDN_MAX_MTP_M];
    __shared__ float  s_beta[GDN_MAX_MTP_M];

    // Cooperatively load q, k, exp(g), beta for all m steps into SMEM
    for (int t = 0; t < m; ++t) {
        if (tid < 32) {
            const size_t qk_off = (((size_t)b * m + t) * GDN_NUM_K_HEADS + kh) * GDN_HEAD_DIM + tid * 4;
            s_q[t][tid] = *reinterpret_cast<const float4*>(q_in + qk_off);
            s_k[t][tid] = *reinterpret_cast<const float4*>(k_in + qk_off);
        }
        if (tid == 0) {
            const size_t bg_off = ((size_t)b * m + t) * GDN_NUM_V_HEADS + vh;
            s_decay[t] = expf(g_in[bg_off]);
            s_beta[t]  = beta_in[bg_off];
        }
    }
    __syncthreads();

    // Load this warp's ROWS_PER_WARP rows of S_in into registers (ONCE!)
    const int v_base = tile_v * ROWS_PER_CTA + warp * ROWS_PER_WARP;
    const size_t head_s_base = ((size_t)slot * GDN_NUM_V_HEADS + vh) * (GDN_HEAD_DIM * GDN_HEAD_DIM);

    float4 reg_s[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const size_t off = head_s_base + (size_t)(v_base + r) * GDN_HEAD_DIM + lane * 4;
        reg_s[r] = *reinterpret_cast<const float4*>(S_in + off);
    }

    // If commit_len == 0 (full rollback / dry verify), preserve S_in into S_out if distinct
    if (commit_len == 0 && S_out != nullptr && S_out != S_in) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const size_t off = head_s_base + (size_t)(v_base + r) * GDN_HEAD_DIM + lane * 4;
            *reinterpret_cast<float4*>(S_out + off) = reg_s[r];
        }
    }

    // Step through m tokens strictly inside warp registers!
    for (int t = 0; t < m; ++t) {
        const float  decay = s_decay[t];
        const float  beta  = s_beta[t];
        const float4 k4    = s_k[t][lane];
        const float4 q4    = s_q[t][lane];
        const size_t v_off = (((size_t)b * m + t) * GDN_NUM_V_HEADS + vh) * GDN_HEAD_DIM + v_base;

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            // 1. Decay old state: S = exp(g_t) * S
            float4 s = reg_s[r];
            s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;

            // 2. Read predicted value: kv_mem = sum_k S[v, k] * k[k]
            float kv_part = s.x * k4.x + s.y * k4.y + s.z * k4.z + s.w * k4.w;
            float kv_mem  = gdn_warp_sum(kv_part);

            // 3. Delta rule update: delta = (v_t[v] - kv_mem) * beta_t
            float v_val = v_in[v_off + r];
            float delta = (v_val - kv_mem) * beta;
            s.x = fmaf(k4.x, delta, s.x);
            s.y = fmaf(k4.y, delta, s.y);
            s.z = fmaf(k4.z, delta, s.z);
            s.w = fmaf(k4.w, delta, s.w);
            reg_s[r] = s;

            // 4. Query read: o_t[v] = sum_k S_new[v, k] * q[k]
            float o_part = s.x * q4.x + s.y * q4.y + s.z * q4.z + s.w * q4.w;
            float o_val  = gdn_warp_sum(o_part);
            if (lane == 0) {
                core_out[v_off + r] = o_val;
            }
        }

        // Write committed state exactly once at step + 1 == commit_len
        if (S_out != nullptr && (t + 1) == commit_len) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const size_t off = head_s_base + (size_t)(v_base + r) * GDN_HEAD_DIM + lane * 4;
                *reinterpret_cast<float4*>(S_out + off) = reg_s[r];
            }
        }
    }
}

// =============================================================================
// Kernel 2B: Fused Qwen4MoeTextRMSNormGated Epilogue (1-centered `w` + sigmoid(z)!)
// =============================================================================
// Exact match to modeling_qwen4_moe.py:111-120:
//   rms = rsqrt(mean(o_fp32^2) + eps)
//   o_norm = bf16(o_fp32 * rms) * w_bf16    (1-centered `w`, NO `1 + w`!)
//   out = bf16(float(o_norm) * sigmoid(z_fp32))
// Grid: (32, B * m), Block: 32 (1 warp per 128-dim head, reads 40 KiB L2-hot core_out)
// =============================================================================
__global__ void gdn_rmsnorm_gated_sigmoid_kernel(
    const float*         __restrict__ core_out, // [B*m, 32, 128] FP32
    const __nv_bfloat16* __restrict__ z_in,     // [B*m, 32, 128] BF16
    const __nv_bfloat16* __restrict__ norm_w,   // [128]          BF16 (1-centered!)
    __nv_bfloat16*       __restrict__ y_out,    // [B*m, 32, 128] BF16
    int total_tokens
) {
    const int vh   = blockIdx.x; // 0..31
    const int tok  = blockIdx.y; // 0..B*m-1
    const int lane = threadIdx.x; // 0..31
    if (tok >= total_tokens) return;

    const size_t off = ((size_t)tok * GDN_NUM_V_HEADS + vh) * GDN_HEAD_DIM + lane * 4;
    float4 o4 = *reinterpret_cast<const float4*>(core_out + off);

    float sq = o4.x * o4.x + o4.y * o4.y + o4.z * o4.z + o4.w * o4.w;
    sq = gdn_warp_sum(sq);
    float inv_rms = rsqrtf(sq * (1.0f / (float)GDN_HEAD_DIM) + GDN_RMS_EPS);

    const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(norm_w + lane * 4);
    const __nv_bfloat162* pz = reinterpret_cast<const __nv_bfloat162*>(z_in + off);
    __nv_bfloat162 wa = pw[0], wb = pw[1];
    __nv_bfloat162 za = pz[0], zb = pz[1];

    // Match exact PyTorch cast order: (w * bf16(o * inv_rms)) * sigmoid(z_fp32)
    float r0 = __bfloat162float(__float2bfloat16(o4.x * inv_rms)) * __bfloat162float(wa.x) * gdn_sigmoid(__bfloat162float(za.x));
    float r1 = __bfloat162float(__float2bfloat16(o4.y * inv_rms)) * __bfloat162float(wa.y) * gdn_sigmoid(__bfloat162float(za.y));
    float r2 = __bfloat162float(__float2bfloat16(o4.z * inv_rms)) * __bfloat162float(wb.x) * gdn_sigmoid(__bfloat162float(zb.x));
    float r3 = __bfloat162float(__float2bfloat16(o4.w * inv_rms)) * __bfloat162float(wb.y) * gdn_sigmoid(__bfloat162float(zb.y));

    __nv_bfloat162* py = reinterpret_cast<__nv_bfloat162*>(y_out + off);
    py[0] = __floats2bfloat162_rn(r0, r1);
    py[1] = __floats2bfloat162_rn(r2, r3);
}

// =============================================================================
// Kernel 2C: Fully-Fused Single-Kernel Recurrence + RMSNormGated for Batched API (B >= 4)
// =============================================================================
// For B >= 4, 32 * B >= 128 CTAs already saturate RTX 5090 D (170 SMs)!
// Keeping all 128 v-rows inside ONE CTA (8 warps x 16 rows/warp -> wait: 16*4=64 regs
// or 16 warps x 8 rows/warp -> 512 threads, 32 state regs/thread, ZERO spill!) lets us
// compute RMSNormGated in SMEM inside the SAME kernel with ZERO core_out global traffic!
// Grid: (32, B), Block: 512 (16 warps x 8 v-rows/warp)
// =============================================================================
template <bool GGUF_MODULO_GVA = false>
__global__ void gdn_recurrent_fused_norm_batched_kernel(
    const float*         __restrict__ q_in,
    const float*         __restrict__ k_in,
    const float*         __restrict__ v_in,
    const float*         __restrict__ beta_in,
    const float*         __restrict__ g_in,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ norm_w,
    const float*         __restrict__ S_in,
    float*               __restrict__ S_out,
    const int32_t*       __restrict__ slot_ids,
    const int32_t*       __restrict__ d_commit_len,
    __nv_bfloat16*       __restrict__ y_out,
    int m
) {
    constexpr int WARPS = 16;
    constexpr int ROWS_PER_WARP = GDN_HEAD_DIM / WARPS; // 8

    const int vh   = blockIdx.x;
    const int b    = blockIdx.y;
    const int kh   = GGUF_MODULO_GVA ? (vh & 15) : (vh >> 1);
    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31

    const int slot = slot_ids ? slot_ids[b] : b;
    int commit_len = d_commit_len ? *d_commit_len : m;
    if (commit_len < 0) commit_len = 0;
    if (commit_len > m) commit_len = m;

    __shared__ float4 s_q[GDN_MAX_MTP_M][32];
    __shared__ float4 s_k[GDN_MAX_MTP_M][32];
    __shared__ float  s_decay[GDN_MAX_MTP_M];
    __shared__ float  s_beta[GDN_MAX_MTP_M];
    __shared__ float  s_o[GDN_HEAD_DIM];

    for (int t = 0; t < m; ++t) {
        if (tid < 32) {
            const size_t qk_off = (((size_t)b * m + t) * GDN_NUM_K_HEADS + kh) * GDN_HEAD_DIM + tid * 4;
            s_q[t][tid] = *reinterpret_cast<const float4*>(q_in + qk_off);
            s_k[t][tid] = *reinterpret_cast<const float4*>(k_in + qk_off);
        }
        if (tid == 0) {
            const size_t bg_off = ((size_t)b * m + t) * GDN_NUM_V_HEADS + vh;
            s_decay[t] = expf(g_in[bg_off]);
            s_beta[t]  = beta_in[bg_off];
        }
    }
    __syncthreads();

    const int v_base = warp * ROWS_PER_WARP;
    const size_t head_s_base = ((size_t)slot * GDN_NUM_V_HEADS + vh) * (GDN_HEAD_DIM * GDN_HEAD_DIM);

    float4 reg_s[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const size_t off = head_s_base + (size_t)(v_base + r) * GDN_HEAD_DIM + lane * 4;
        reg_s[r] = *reinterpret_cast<const float4*>(S_in + off);
    }

    if (commit_len == 0 && S_out != nullptr && S_out != S_in) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const size_t off = head_s_base + (size_t)(v_base + r) * GDN_HEAD_DIM + lane * 4;
            *reinterpret_cast<float4*>(S_out + off) = reg_s[r];
        }
    }

    for (int t = 0; t < m; ++t) {
        const float  decay = s_decay[t];
        const float  beta  = s_beta[t];
        const float4 k4    = s_k[t][lane];
        const float4 q4    = s_q[t][lane];
        const size_t v_off = (((size_t)b * m + t) * GDN_NUM_V_HEADS + vh) * GDN_HEAD_DIM;

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float4 s = reg_s[r];
            s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
            float kv_mem = gdn_warp_sum(s.x * k4.x + s.y * k4.y + s.z * k4.z + s.w * k4.w);
            float delta  = (v_in[v_off + v_base + r] - kv_mem) * beta;
            s.x = fmaf(k4.x, delta, s.x);
            s.y = fmaf(k4.y, delta, s.y);
            s.z = fmaf(k4.z, delta, s.z);
            s.w = fmaf(k4.w, delta, s.w);
            reg_s[r] = s;
            float o_val = gdn_warp_sum(s.x * q4.x + s.y * q4.y + s.z * q4.z + s.w * q4.w);
            if (lane == 0) s_o[v_base + r] = o_val;
        }
        __syncthreads();

        // Warp 0 reduces 128 elements of s_o for RMSNormGated
        if (tid < 32) {
            float4 o4 = *reinterpret_cast<const float4*>(s_o + tid * 4);
            float sq = gdn_warp_sum(o4.x * o4.x + o4.y * o4.y + o4.z * o4.z + o4.w * o4.w);
            float inv_rms = rsqrtf(sq * (1.0f / (float)GDN_HEAD_DIM) + GDN_RMS_EPS);

            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(norm_w + tid * 4);
            const __nv_bfloat162* pz = reinterpret_cast<const __nv_bfloat162*>(z_in + v_off + tid * 4);
            __nv_bfloat162 wa = pw[0], wb = pw[1];
            __nv_bfloat162 za = pz[0], zb = pz[1];

            float r0 = __bfloat162float(__float2bfloat16(o4.x * inv_rms)) * __bfloat162float(wa.x) * gdn_sigmoid(__bfloat162float(za.x));
            float r1 = __bfloat162float(__float2bfloat16(o4.y * inv_rms)) * __bfloat162float(wa.y) * gdn_sigmoid(__bfloat162float(za.y));
            float r2 = __bfloat162float(__float2bfloat16(o4.z * inv_rms)) * __bfloat162float(wb.x) * gdn_sigmoid(__bfloat162float(zb.x));
            float r3 = __bfloat162float(__float2bfloat16(o4.w * inv_rms)) * __bfloat162float(wb.y) * gdn_sigmoid(__bfloat162float(zb.y));

            __nv_bfloat162* py = reinterpret_cast<__nv_bfloat162*>(y_out + v_off + tid * 4);
            py[0] = __floats2bfloat162_rn(r0, r1);
            py[1] = __floats2bfloat162_rn(r2, r3);
        }
        __syncthreads();

        if (S_out != nullptr && (t + 1) == commit_len) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const size_t off = head_s_base + (size_t)(v_base + r) * GDN_HEAD_DIM + lane * 4;
                *reinterpret_cast<float4*>(S_out + off) = reg_s[r];
            }
        }
    }
}

// =============================================================================
// Graph-Safe Launcher for Full Fused GDN Core (Conv1D + Norm + DeltaNet + RMSNormGated)
// =============================================================================
struct GdnWorkspace {
    float* q_buf;        // [B * m * 2048] FP32
    float* k_buf;        // [B * m * 2048] FP32
    float* v_buf;        // [B * m * 4096] FP32
    float* beta_buf;     // [B * m * 32]   FP32
    float* g_buf;        // [B * m * 32]   FP32
    float* core_out_buf; // [B * m * 4096] FP32 (used only when B < 4 tiled path)
};

template <bool GGUF_MODULO_GVA = false>
inline void launch_gdn_fused(
    const __nv_bfloat16* qkv_in,
    const __nv_bfloat16* z_in,
    const __nv_bfloat16* a_in,
    const __nv_bfloat16* b_in,
    const __nv_bfloat16* conv_w,         // [4, 8192] BF16
    const __nv_bfloat16* conv_state_in,  // [slots, 3, 8192] BF16
    __nv_bfloat16*       conv_state_out, // [slots, 3, 8192] BF16
    const __nv_bfloat16* A_log,          // [32] BF16
    const __nv_bfloat16* dt_bias,        // [32] BF16
    const __nv_bfloat16* norm_w,         // [128] BF16 (1-centered!)
    const float*         S_in,           // [slots, 32, 128, 128] FP32
    float*               S_out,          // [slots, 32, 128, 128] FP32
    const int32_t*       slot_ids,       // [B] nullable
    const int32_t*       d_commit_len,   // [1] nullable
    __nv_bfloat16*       y_out,          // [B, m, 4096] BF16
    const GdnWorkspace&  ws,
    int B,
    int m,
    cudaStream_t stream = 0
) {
    // Stage 1: Fused Conv1D + SiLU + Q/K L2Norm + Beta/G (1 kernel)
    gdn_conv1d_norm_prep_kernel<<<dim3(65, B), 32, 0, stream>>>(
        qkv_in, a_in, b_in, conv_w, conv_state_in, conv_state_out,
        A_log, dt_bias, slot_ids, d_commit_len,
        ws.q_buf, ws.k_buf, ws.v_buf, ws.beta_buf, ws.g_buf, m
    );

    // Stage 2: Adaptive SM120 occupancy dispatch (supports m=1..16 single-pass!)
    if (B < 4) {
        // Low-batch single-stream decode / MTP / DFlash2 verify: TV=8 -> 256*B CTAs saturates 170 SMs!
        gdn_recurrent_multistep_tiled_kernel<8, GGUF_MODULO_GVA><<<dim3(8, GDN_NUM_V_HEADS, B), 128, 0, stream>>>(
            ws.q_buf, ws.k_buf, ws.v_buf, ws.beta_buf, ws.g_buf,
            S_in, S_out, slot_ids, d_commit_len, ws.core_out_buf, m
        );
        gdn_rmsnorm_gated_sigmoid_kernel<<<dim3(GDN_NUM_V_HEADS, B * m), 32, 0, stream>>>(
            ws.core_out_buf, z_in, norm_w, y_out, B * m
        );
    } else {
        // Batched API serving (B >= 4 -> 128..2048 CTAs): 100% fused single kernel!
        gdn_recurrent_fused_norm_batched_kernel<GGUF_MODULO_GVA><<<dim3(GDN_NUM_V_HEADS, B), 512, 0, stream>>>(
            ws.q_buf, ws.k_buf, ws.v_buf, ws.beta_buf, ws.g_buf,
            z_in, norm_w, S_in, S_out, slot_ids, d_commit_len, y_out, m
        );
    }
}

} // namespace subsys
} // namespace qwen4
