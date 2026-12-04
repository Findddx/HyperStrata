// gdn_chunk64_vpk2.cuh - SM120 Chunkwise Parallel WY/UT Gated DeltaNet Prefill (`chunk_size = 64, VPK = 2`)
//                        for Qwen4-35B-A3B (30 GDN layers, H_k = 16, H_v = 32, S = 128, FP32 state).
//
// Exact specification (Qwen/Qwen4-35B-A3B config.json & transformers modeling_qwen4_moe.py::torch_chunk_gated_delta_rule):
//   - Dimensions: H_k = 16, H_v = 32 (VPK = H_v / H_k = 2), S = d_k = d_v = 128, C = 2*16*128 + 32*128 = 8192.
//   - Head pairing template `MODULO_HEAD_MAP`:
//       * `MODULO_HEAD_MAP = true`  (GGUF/Strata canonical after `_LinearAttentionVReorderBase`):
//           value head `vh = qh + j * 16` (`j in {0, 1}`, i.e., `qh = vh % 16`)
//       * `MODULO_HEAD_MAP = false` (Raw HuggingFace safetensors `repeat_interleave(2)`):
//           value head `vh = qh * 2 + j`  (`j in {0, 1}`, i.e., `qh = vh / 2`)
//   - Input contract:
//       * `q_in [T, 16, 128]`, `k_in [T, 16, 128]` already L2-normalized (`x / sqrt(sum(x^2) + 1e-6)`), and
//         `q_in` optionally pre-scaled or scaled inside (`SCALE_Q = true` applies `1 / sqrt(128)` to q).
//       * `v_in [T, 32, 128]`
//       * `gate_in [T, 32]` = log-decay `g_t <= 0` (`-exp(A_log) * softplus(a + dt_bias)`)
//       * `beta_in [T, 32]` = `sigmoid(b_t) in (0, 1)`
//       * `state [128, 32, 128]` in STRICT FP32 (`[row_i][vh][col_j]`, col_j fastest — coalesced layout!).
//   - WY / UT Chunked Recurrence (`GCH = 64`, all `gamma_t - gamma_i <= 0` => zero exp() overflow!):
//       Stage 1 (`gdn_chunk64_prep_kernel`, parallel across ALL chunks in super-block):
//         1. Shared per key head `qh`: `KK = K @ K^T` [64x64], `QK = Q @ K^T` [64x64] (SM120 TF32 MMA or exact FP32)
//         2. Per value head `vh` (j=0,1):
//            `gamma_t = cumsum(g_0..g_t)`
//            `A[t][i] = beta_t * exp(gamma_t - gamma_i) * KK[t][i]` (i < t), `0` otherwise
//            `P[t][i] = exp(gamma_t - gamma_i) * QK[t][i]` (i <= t), `0` otherwise
//            Exact hierarchical 2x2 block-32 inversion of unit lower-triangular `T = (I + A)^{-1}` in FP32:
//              `T_11 = (I + A_11)^{-1}` (warp 0), `T_22 = (I + A_22)^{-1}` (warp 1), `T_21 = -T_22 @ (A_21 @ T_11)`!
//       Stage 2 (`gdn_chunk64_scan_kernel`, 128 CTAs = 16 key heads x 8 col-tiles of GDV=16 -> 1 wave on 170 SMs!):
//         Holds FP32 state slice `S[128][16]` 100% resident in registers across all chunks of the super-block!
//         For each chunk c:
//            `Y[t] = beta_t * (V[t] - exp(gamma_t) * (K[t] @ S_0))`
//            `D = T @ Y`
//            `S_1 = exp(gamma_last) * S_0 + (exp(gamma_last - gamma) * K)^T @ D`   (STRICT FP32!)
//            `O[t] = exp(gamma_t) * (Q[t] @ S_0) + P @ D`
//       Optional Stage 3 (`gdn_out_norm_sigmoid_kernel`):
//            `y = w_norm * rmsnorm(O, eps=1e-6) * sigmoid(z)` (bare 1-centered `w_norm`, sigmoid gate!)

#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace qwen4_ctx {

constexpr int kGdnHK   = 16;
constexpr int kGdnHV   = 32;
constexpr int kGdnVPK  = kGdnHV / kGdnHK; // 2
constexpr int kGdnS    = 128;
constexpr int kGdnCH   = 64;              // chunk_size = 64
constexpr int kGdnSB   = 2048;            // tokens per super-block (32 chunks)
constexpr int kGdnGDV  = 16;              // value columns per scan CTA (128 / 16 = 8 -> 16*8 = 128 CTAs!)
constexpr int kGdnKPad = kGdnS + 4;       // 132 (bank-conflict-free float4)
constexpr int kGdnTPad = kGdnCH + 1;      // 65
constexpr float kGdnInvSqrtS = 0.08838834764831844f; // 1 / sqrt(128)

// SM120 / SM80 TF32 Tensor Core MMA: D[16x8] = A[16x8] * B[8x8] + C[16x8] (FP32 accumulation).
__device__ __forceinline__ void mma_m16n8k8_tf32(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

__device__ __forceinline__ uint32_t f32_to_tf32_bits(float f) {
    uint32_t r;
    asm volatile("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(f));
    return r;
}

template <bool MODULO_HEAD_MAP>
__device__ __forceinline__ int gdn_vh_of(int qh, int j) {
    if constexpr (MODULO_HEAD_MAP) return qh + j * kGdnHK;
    else                           return qh * kGdnVPK + j;
}

// ============================================================================
// Stage 1: Chunk-64 Prep Kernel (KK, QK, gamma, P, and exact hierarchical 2x2 block-32 T = (I + A)^{-1})
// ============================================================================
// Dynamic SMEM:
//   sk[64][132] (33.8 KiB) + sq[64][132] (33.8 KiB) -> reused after KK/QK for A/T/M [64][65] (16.6 KiB) x 2!
//   s_kk[64][65] (16.6 KiB) + s_qk[64][65] (16.6 KiB) -> wait: 33.8+33.8+16.6+16.6 = 100.8 KiB > 99 KiB!
//   SO keep K+Q padded to `129` (33.0 KiB each = 66.0 KiB) OR stage K (33.8 KiB) for KK, then Q (33.8 KiB) for QK:
//   Look how clean:
//     s_k[64][132]  = 33.8 KiB
//     s_q[64][132]  = 33.8 KiB   (after computing KK and QK? No, store s_kk/s_qk in 32 KiB? 33.8+33.8+16.4+16.4=100.4)
//     Even better: compute `KK[64][64]` into `s_kk` (16.6 KiB) using ONLY `s_k` (33.8 KiB), THEN stage `s_q`
//     into `s_buf2` (33.8 KiB) -> peak = 33.8 + 33.8 + 16.6 = 84.2 KiB <= 99 KiB! Write `s_qk` directly into
//     `pm` (or alias `s_qk` over `s_q` after `QK`? Wait: we compute `QK[64][64]` into registers and write straight
//     into `s_qk` AFTER computing `s_kk`, OR `s_k` + `s_q` + `s_kk` + `s_qk` with stride 64 (no pad needed for MMA!):
//     Check exact bytes:
//       s_k[64][128]  = 32,768 B (32 KiB)
//       s_q[64][128]  = 32,768 B (32 KiB)
//       s_kk[64][64]  = 16,384 B (16 KiB)
//       s_qk[64][64]  = 16,384 B (16 KiB)
//       TOTAL = 98,304 B (96.0 KiB < 101,376 B SM120 opt-in SMEM!)
//     Even cleaner and ONLY 68.5 KiB (higher occupancy!):
//       1. Load `s_k[64][132]` (33.8 KiB). Compute `KK[64][64]` -> store in `s_kk[64][65]` (16.6 KiB).
//       2. Load `s_q[64][132]` into `s_q` (33.8 KiB, total 84.2 KiB). Compute `QK[64][64]` -> store directly
//          into `s_a`? No, write `QK` into `s_qk[64][64]`? Instead, during step 2, each warp computes a 16x64
//          strip of `QK`, keeps it in registers, and writes `exp(gamma_t - gamma_i) * QK[t][i]` STRAIGHT to
//          global `pm` for BOTH value heads `j=0,1` — ZERO `s_qk` SMEM needed at all!!
//       3. After `QK` -> `pm` finishes, `s_k` and `s_q` are DEAD (67.6 KiB free!), so `s_a[64][65]` (16.6 KiB)
//          and `s_t[64][65]` (16.6 KiB) and `s_m[32][33]` (4.2 KiB) sit right on top of `s_k`/`s_q`!
//       PEAK SMEM = 33.8 + 33.8 + 16.6 = **84.2 KiB** (comfortably <= 99 KiB SM120 opt-in SMEM!).

constexpr size_t kGdnPrepSmem = sizeof(float) * (2 * kGdnCH * kGdnKPad + kGdnCH * kGdnTPad + 2 * kGdnCH + 128);
// = 4 * (16896 + 4160 + 256) = 85,248 B = 83.25 KiB <= 101,376 B!

template <bool MODULO_HEAD_MAP, bool USE_TF32_MMA, bool SCALE_Q>
__global__ void __launch_bounds__(256) gdn_chunk64_prep_kernel(
    const float* __restrict__ q_in,   // [T, 16, 128]
    const float* __restrict__ k_in,   // [T, 16, 128]
    const float* __restrict__ gate,   // [T, 32] (log-decay <= 0)
    const float* __restrict__ beta,   // [T, 32] (sigmoid in (0, 1))
    float* __restrict__ tm,           // [n_ch, 32, 64, 64] unit lower-triangular T = (I+A)^{-1}
    float* __restrict__ pm,           // [n_ch, 32, 64, 64] causal P = exp(gamma_t - gamma_i) * QK
    float* __restrict__ gm,           // [n_ch, 32, 64]     cumulative log-decay gamma
    int64_t t0,
    int64_t T) {
    extern __shared__ __align__(16) float smem[];
    float* sk    = smem;                                 // [64][132]
    float* sq    = sk + kGdnCH * kGdnKPad;               // [64][132]
    float* skk   = sq + kGdnCH * kGdnKPad;               // [64][65]
    float* s_gam = skk + kGdnCH * kGdnTPad;              // [2][64]
    float* s_bet = s_gam + kGdnVPK * kGdnCH;             // [2][64]

    const int ch   = blockIdx.x;
    const int qh   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int64_t tb = t0 + (int64_t)ch * kGdnCH;
    const int n = (int)((T - tb < kGdnCH) ? (T - tb) : kGdnCH);
    const float qscale = SCALE_Q ? kGdnInvSqrtS : 1.0f;

    // 1. Load K[64][128] and Q[64][128] as float4 (256 threads x 8 float4 = 2048 float4 = 64*128 floats)
    for (int p = tid; p < kGdnCH * (kGdnS / 4); p += 256) {
        const int t = p >> 5;           // 0..63
        const int r = (p & 31) << 2;    // 0,4,..,124
        float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) {
            const int64_t off = ((tb + t) * kGdnHK + qh) * kGdnS + r;
            kv = __ldg(reinterpret_cast<const float4*>(k_in + off));
            qv = __ldg(reinterpret_cast<const float4*>(q_in + off));
            qv.x *= qscale; qv.y *= qscale; qv.z *= qscale; qv.w *= qscale;
        }
        *reinterpret_cast<float4*>(sk + t * kGdnKPad + r) = kv;
        *reinterpret_cast<float4*>(sq + t * kGdnKPad + r) = qv;
    }

    // Also compute cumulative log-decay `gamma[j][0..63]` and load `beta[j][0..63]` for both V heads!
    if (warp < kGdnVPK) {
        const int j  = warp;
        const int vh = gdn_vh_of<MODULO_HEAD_MAP>(qh, j);
        // 32 lanes handle 2 halves: 0..31 and 32..63
        const float g_lo = (lane < n)      ? __ldg(gate + (tb + lane)      * kGdnHV + vh) : 0.0f;
        const float g_hi = (lane + 32 < n) ? __ldg(gate + (tb + lane + 32) * kGdnHV + vh) : 0.0f;
        const float b_lo = (lane < n)      ? __ldg(beta + (tb + lane)      * kGdnHV + vh) : 0.0f;
        const float b_hi = (lane + 32 < n) ? __ldg(beta + (tb + lane + 32) * kGdnHV + vh) : 0.0f;

        float sum_lo = g_lo;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, sum_lo, o);
            if (lane >= o) sum_lo += prev;
        }
        const float carry = __shfl_sync(0xffffffffu, sum_lo, 31);
        float sum_hi = g_hi;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, sum_hi, o);
            if (lane >= o) sum_hi += prev;
        }
        sum_hi += carry;

        s_gam[j * kGdnCH + lane]      = sum_lo;
        s_gam[j * kGdnCH + lane + 32] = sum_hi;
        s_bet[j * kGdnCH + lane]      = b_lo;
        s_bet[j * kGdnCH + lane + 32] = b_hi;

        float* gm_out = gm + ((int64_t)ch * kGdnHV + vh) * kGdnCH;
        gm_out[lane]      = sum_lo;
        gm_out[lane + 32] = sum_hi;
    }
    __syncthreads();

    // 2. Compute KK[64][64] (into skk) and QK[64][64] -> write P directly to global `pm` for both V heads!
    //    8 warps partition the 64x64 output into 4 M-strips (16 rows) x 2 N-halves (32 cols = 4 tiles of N=8)!
    const int w_m = warp >> 1; // 0..3 -> rows [w_m*16 .. w_m*16+15]
    const int w_n = warp & 1;  // 0..1 -> cols [w_n*32 .. w_n*32+31]
    const int group = lane >> 2; // 0..7
    const int lk    = lane & 3;  // 0..3

    if constexpr (USE_TF32_MMA) {
        // 4 tiles of N=8 per warp
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int r0 = w_m * 16 + group;
            const int r1 = r0 + 8;
            const int c0 = w_n * 32 + nt * 8 + lk * 2;
            const int c1 = c0 + 1;
            const int b_row = w_n * 32 + nt * 8 + group;

            float c_kk[4] = {0.f, 0.f, 0.f, 0.f};
            float c_qk[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < kGdnS; k += 8) {
                uint32_t ak[4], aq[4], bk[2];
                ak[0] = f32_to_tf32_bits(sk[r0 * kGdnKPad + k + lk]);
                ak[1] = f32_to_tf32_bits(sk[r1 * kGdnKPad + k + lk]);
                ak[2] = f32_to_tf32_bits(sk[r0 * kGdnKPad + k + lk + 4]);
                ak[3] = f32_to_tf32_bits(sk[r1 * kGdnKPad + k + lk + 4]);

                aq[0] = f32_to_tf32_bits(sq[r0 * kGdnKPad + k + lk]);
                aq[1] = f32_to_tf32_bits(sq[r1 * kGdnKPad + k + lk]);
                aq[2] = f32_to_tf32_bits(sq[r0 * kGdnKPad + k + lk + 4]);
                aq[3] = f32_to_tf32_bits(sq[r1 * kGdnKPad + k + lk + 4]);

                bk[0] = f32_to_tf32_bits(sk[b_row * kGdnKPad + k + lk]);
                bk[1] = f32_to_tf32_bits(sk[b_row * kGdnKPad + k + lk + 4]);

                mma_m16n8k8_tf32(c_kk, ak, bk);
                mma_m16n8k8_tf32(c_qk, aq, bk);
            }
            skk[r0 * kGdnTPad + c0] = c_kk[0];
            skk[r0 * kGdnTPad + c1] = c_kk[1];
            skk[r1 * kGdnTPad + c0] = c_kk[2];
            skk[r1 * kGdnTPad + c1] = c_kk[3];

            // Write P[j] = (c <= r ? exp(gamma[r] - gamma[c]) * QK[r][c] : 0) directly to global pm!
#pragma unroll
            for (int j = 0; j < kGdnVPK; ++j) {
                const int vh = gdn_vh_of<MODULO_HEAD_MAP>(qh, j);
                float* P_out = pm + ((int64_t)ch * kGdnHV + vh) * kGdnCH * kGdnCH;
                const float gr0 = s_gam[j * kGdnCH + r0];
                const float gr1 = s_gam[j * kGdnCH + r1];
                const float gc0 = s_gam[j * kGdnCH + c0];
                const float gc1 = s_gam[j * kGdnCH + c1];
                P_out[r0 * kGdnCH + c0] = (c0 <= r0) ? expf(gr0 - gc0) * c_qk[0] : 0.0f;
                P_out[r0 * kGdnCH + c1] = (c1 <= r0) ? expf(gr0 - gc1) * c_qk[1] : 0.0f;
                P_out[r1 * kGdnCH + c0] = (c0 <= r1) ? expf(gr1 - gc0) * c_qk[2] : 0.0f;
                P_out[r1 * kGdnCH + c1] = (c1 <= r1) ? expf(gr1 - gc1) * c_qk[3] : 0.0f;
            }
        }
    } else {
        // Exact FP32 FMA path (zero TF32 rounding; 16 rows x 32 cols per warp -> 16 entries per lane)
        for (int dr = 0; dr < 16; ++dr) {
            const int r = w_m * 16 + dr;
            const int c = w_n * 32 + lane;
            float kk_v = 0.0f, qk_v = 0.0f;
            const float* kr = sk + r * kGdnKPad;
            const float* qr = sq + r * kGdnKPad;
            const float* kc = sk + c * kGdnKPad;
            for (int k = 0; k < kGdnS; ++k) {
                const float kv = kc[k];
                kk_v = fmaf(kr[k], kv, kk_v);
                qk_v = fmaf(qr[k], kv, qk_v);
            }
            skk[r * kGdnTPad + c] = kk_v;
#pragma unroll
            for (int j = 0; j < kGdnVPK; ++j) {
                const int vh = gdn_vh_of<MODULO_HEAD_MAP>(qh, j);
                float* P_out = pm + ((int64_t)ch * kGdnHV + vh) * kGdnCH * kGdnCH;
                P_out[r * kGdnCH + c] = (c <= r) ? expf(s_gam[j * kGdnCH + r] - s_gam[j * kGdnCH + c]) * qk_v : 0.0f;
            }
        }
    }
    __syncthreads();

    // 3. Exact Hierarchical 2x2 Block-32 Unit Lower-Triangular Inversion: T = (I + A)^{-1} for BOTH V heads!
    //    `sk` and `sq` are dead now (67.6 KiB free!), reuse them for `s_A[2][64][65]` and `s_T[2][64][65]`!
    //    2 * 64 * 65 * 4 = 33.3 KiB + 33.3 KiB = 66.6 KiB <= 67.6 KiB!
    float* s_A = sk;                                   // [2][64][65]
    float* s_T = s_A + kGdnVPK * kGdnCH * kGdnTPad;    // [2][64][65]

    // Build strictly lower-triangular A[j][r][c] = beta[r] * exp(gamma[r] - gamma[c]) * KK[r][c] (c < r)
    for (int idx = tid; idx < kGdnVPK * kGdnCH * kGdnCH; idx += 256) {
        const int j = idx >> 12;          // 0..1
        const int r = (idx >> 6) & 63;    // 0..63
        const int c = idx & 63;           // 0..63
        float a_val = 0.0f;
        if (c < r) {
            a_val = s_bet[j * kGdnCH + r] * expf(s_gam[j * kGdnCH + r] - s_gam[j * kGdnCH + c]) *
                    skk[r * kGdnTPad + c];
        }
        s_A[(j * kGdnCH + r) * kGdnTPad + c] = a_val;
        s_T[(j * kGdnCH + r) * kGdnTPad + c] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 4 warps (warps 0..3) invert the 4 diagonal 32x32 blocks in parallel!
    //   warp 0: j=0, block 0 (rows/cols 0..31)
    //   warp 1: j=0, block 1 (rows/cols 32..63)
    //   warp 2: j=1, block 0 (rows/cols 0..31)
    //   warp 3: j=1, block 1 (rows/cols 32..63)
    if (warp < 4) {
        const int j    = warp >> 1;
        const int blk  = warp & 1;
        const int off  = blk * 32;
        const int col  = lane; // 0..31
        float* A_j = s_A + j * kGdnCH * kGdnTPad;
        float* T_j = s_T + j * kGdnCH * kGdnTPad;

        // Forward substitution: T[r, col] = -A[r, col] - sum_{k=col+1}^{r-1} A[r, k] * T[k, col]
        // (for col < r; diagonal T[r, r] = 1). Each lane owns one column `col`!
        for (int r = 1; r < 32; ++r) {
            float sum = 0.0f;
            if (col < r) {
                sum = -A_j[(off + r) * kGdnTPad + (off + col)];
                for (int k = col + 1; k < r; ++k) {
                    sum = fmaf(-A_j[(off + r) * kGdnTPad + (off + k)], T_j[(off + k) * kGdnTPad + (off + col)], sum);
                }
            }
            __syncwarp();
            if (col < r) T_j[(off + r) * kGdnTPad + (off + col)] = sum;
            __syncwarp();
        }
    }
    __syncthreads();

    // Off-diagonal 32x32 Schur block: T_21 = -T_22 @ (A_21 @ T_11) for both V heads!
    // First compute M_21 = A_21 @ T_11 into s_A[j, 0..31, 32..63] (strictly upper triangle of s_A is unused zeros!)
    // 256 threads = 8 warps -> 4 warps per V head, each warp computes 8 rows of 32 cols!
    {
        const int j   = warp >> 2;      // 0..1
        const int wm  = warp & 3;       // 0..3 -> rows 8*wm .. 8*wm+7 of 32x32
        const int col = lane;           // 0..31
        float* A_j = s_A + j * kGdnCH * kGdnTPad;
        float* T_j = s_T + j * kGdnCH * kGdnTPad;
        for (int dr = 0; dr < 8; ++dr) {
            const int r = wm * 8 + dr; // 0..31 (row 32+r in A_21)
            float acc = 0.0f;
            // T_11 is lower triangular: k >= col!
            for (int k = col; k < 32; ++k) {
                acc = fmaf(A_j[(32 + r) * kGdnTPad + k], T_j[k * kGdnTPad + col], acc);
            }
            // Store M_21[r, col] into upper-right scratch of s_A: s_A[r, 32 + col]
            A_j[r * kGdnTPad + 32 + col] = acc;
        }
    }
    __syncthreads();

    // Second: T_21[r, col] = -sum_{k=0..r} T_22[r, k] * M_21[k, col] (T_22 is lower triangular!)
    {
        const int j   = warp >> 2;
        const int wm  = warp & 3;
        const int col = lane;
        float* A_j = s_A + j * kGdnCH * kGdnTPad;
        float* T_j = s_T + j * kGdnCH * kGdnTPad;
        for (int dr = 0; dr < 8; ++dr) {
            const int r = wm * 8 + dr;
            float acc = 0.0f;
            for (int k = 0; k <= r; ++k) {
                acc = fmaf(-T_j[(32 + r) * kGdnTPad + (32 + k)], A_j[k * kGdnTPad + 32 + col], acc);
            }
            T_j[(32 + r) * kGdnTPad + col] = acc;
        }
    }
    __syncthreads();

    // Write final T[64][64] for both V heads to global `tm`
    for (int idx = tid; idx < kGdnVPK * kGdnCH * kGdnCH; idx += 256) {
        const int j  = idx >> 12;
        const int r  = (idx >> 6) & 63;
        const int c  = idx & 63;
        const int vh = gdn_vh_of<MODULO_HEAD_MAP>(qh, j);
        tm[(((int64_t)ch * kGdnHV + vh) * kGdnCH + r) * kGdnCH + c] = s_T[(j * kGdnCH + r) * kGdnTPad + c];
    }
}

// ============================================================================
// Stage 2: Chunk-64 Inter-Chunk Scan Kernel (128 CTAs = 16 key heads x 8 col-tiles of GDV=16)
// ============================================================================
// Dynamic SMEM:
//   s_kq[64][132]  = 33.8 KiB  (stages K, then reused for Q!)
//   Per V head (x2):
//     s_state[128][16] = 8.0 KiB (chunk-start FP32 state S_0)
//     s_Y[64][16]      = 4.0 KiB
//     s_D[64][16]      = 4.0 KiB
//     s_T[64][64]? Too big (16 KiB x 2)! Read T & P directly from L2 (cached across all 8 col-tile CTAs!)
//   Total SMEM = 33.8 + 2 * 16.0 = **65.8 KiB** (<< 99 KiB SM120 limit!).
//   And `T` & `P` for one super-block of 32 chunks x 32 heads = 32 MiB fits inside RTX 5090 D's **96 MiB L2 Cache**,
//   shared across all 8 column-tile CTAs of each head!

constexpr size_t kGdnScanSmem = sizeof(float) * (kGdnCH * kGdnKPad + kGdnVPK * (kGdnS * kGdnGDV + 2 * kGdnCH * kGdnGDV));
// = 4 * (8448 + 2 * 4096) = 66,560 B = 65.0 KiB!

template <bool MODULO_HEAD_MAP, bool USE_TF32_MMA, bool SCALE_Q>
__global__ void __launch_bounds__(256) gdn_chunk64_scan_kernel(
    float* __restrict__ state,        // [128, 32, 128] FP32 ([row][vh][col], col fastest)
    const float* __restrict__ q_in,   // [T, 16, 128]
    const float* __restrict__ k_in,   // [T, 16, 128]
    const float* __restrict__ v_in,   // [T, 32, 128]
    const float* __restrict__ beta,   // [T, 32]
    const float* __restrict__ tm,     // [n_ch, 32, 64, 64]
    const float* __restrict__ pm,     // [n_ch, 32, 64, 64]
    const float* __restrict__ gm,     // [n_ch, 32, 64]
    float* __restrict__ o_out,        // [T, 32, 128] unnormalized GDN output (before RMSNormGated)
    int64_t t0,
    int n_ch,
    int64_t T) {
    extern __shared__ __align__(16) float smem[];
    float* s_kq = smem; // [64][132]
    constexpr int kHeadFloats = kGdnS * kGdnGDV + 2 * kGdnCH * kGdnGDV; // 4096 floats/head

    const int qh   = blockIdx.x;          // 0..15
    const int c0   = blockIdx.y * kGdnGDV;// 0, 16, ..., 112
    const int tid  = threadIdx.x;         // 0..255
    const int j    = tid >> 7;            // 0..1 (value head index within key head)
    const int ltid = tid & 127;           // 0..127 within this value head (4 warps!)
    const int lwarp = ltid >> 5;          // 0..3
    const int lane  = ltid & 31;
    const int group = lane >> 2;          // 0..7
    const int lk    = lane & 3;           // 0..3
    const int vh    = gdn_vh_of<MODULO_HEAD_MAP>(qh, j);

    float* s_S0 = s_kq + kGdnCH * kGdnKPad + j * kHeadFloats; // [128][16]
    float* s_Y  = s_S0 + kGdnS * kGdnGDV;                     // [64][16]
    float* s_D  = s_Y  + kGdnCH * kGdnGDV;                    // [64][16]

    // Each of the 128 threads per value head owns 16 FP32 state elements:
    //   row_base = (ltid >> 2) * 4 (0,4,..,124), col_base = (ltid & 3) * 4 (0,4,8,12) => 4x4 state tile!
    const int sr0 = (ltid >> 2) * 4;
    const int sc0 = (ltid & 3) * 4;
    const size_t row_stride = (size_t)kGdnHV * kGdnS;

    float s_reg[4][4];
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
        const float4 sv = *reinterpret_cast<const float4*>(
            state + (size_t)(sr0 + dr) * row_stride + (size_t)vh * kGdnS + c0 + sc0);
        s_reg[dr][0] = sv.x; s_reg[dr][1] = sv.y; s_reg[dr][2] = sv.z; s_reg[dr][3] = sv.w;
    }

    const float qscale = SCALE_Q ? kGdnInvSqrtS : 1.0f;

    for (int ch = 0; ch < n_ch; ++ch) {
        const int64_t tb = t0 + (int64_t)ch * kGdnCH;
        const int n = (int)((T - tb < kGdnCH) ? (T - tb) : kGdnCH);

        // 1. Copy current chunk-start FP32 state S_reg -> s_S0[128][16] and stage K[64][128] -> s_kq
#pragma unroll
        for (int dr = 0; dr < 4; ++dr) {
            *reinterpret_cast<float4*>(s_S0 + (sr0 + dr) * kGdnGDV + sc0) =
                make_float4(s_reg[dr][0], s_reg[dr][1], s_reg[dr][2], s_reg[dr][3]);
        }
        for (int p = tid; p < kGdnCH * (kGdnS / 4); p += 256) {
            const int t = p >> 5;
            const int r = (p & 31) << 2;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < n) kv = __ldg(reinterpret_cast<const float4*>(k_in + ((tb + t) * kGdnHK + qh) * kGdnS + r));
            *reinterpret_cast<float4*>(s_kq + t * kGdnKPad + r) = kv;
        }
        __syncthreads();

        const float* g_ptr = gm + ((int64_t)ch * kGdnHV + vh) * kGdnCH;
        const float  g_last = __ldg(g_ptr + kGdnCH - 1);

        // 2. Compute Y[64][16] = beta[t] * (V[t] - exp(gamma[t]) * (K[t] @ S_0))
        //    4 warps per value head -> warp lwarp handles 16 tokens [lwarp*16 .. lwarp*16+15], 2 tiles of N=8!
        if constexpr (USE_TF32_MMA) {
            const int r0 = lwarp * 16 + group;
            const int r1 = r0 + 8;
            const float g0 = __ldg(g_ptr + r0), g1 = __ldg(g_ptr + r1);
            const float eg0 = expf(g0), eg1 = expf(g1);
            const float b0 = (r0 < n) ? __ldg(beta + (tb + r0) * kGdnHV + vh) : 0.0f;
            const float b1 = (r1 < n) ? __ldg(beta + (tb + r1) * kGdnHV + vh) : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + lk * 2;
                const int col1 = col0 + 1;
                const int scol = nt * 8 + group;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                for (int k = 0; k < kGdnS; k += 8) {
                    uint32_t a[4], b[2];
                    a[0] = f32_to_tf32_bits(s_kq[r0 * kGdnKPad + k + lk]);
                    a[1] = f32_to_tf32_bits(s_kq[r1 * kGdnKPad + k + lk]);
                    a[2] = f32_to_tf32_bits(s_kq[r0 * kGdnKPad + k + lk + 4]);
                    a[3] = f32_to_tf32_bits(s_kq[r1 * kGdnKPad + k + lk + 4]);
                    b[0] = f32_to_tf32_bits(s_S0[(k + lk)     * kGdnGDV + scol]);
                    b[1] = f32_to_tf32_bits(s_S0[(k + lk + 4) * kGdnGDV + scol]);
                    mma_m16n8k8_tf32(acc, a, b);
                }
                const float v00 = (r0 < n) ? __ldg(v_in + ((tb + r0) * kGdnHV + vh) * kGdnS + c0 + col0) : 0.0f;
                const float v01 = (r0 < n) ? __ldg(v_in + ((tb + r0) * kGdnHV + vh) * kGdnS + c0 + col1) : 0.0f;
                const float v10 = (r1 < n) ? __ldg(v_in + ((tb + r1) * kGdnHV + vh) * kGdnS + c0 + col0) : 0.0f;
                const float v11 = (r1 < n) ? __ldg(v_in + ((tb + r1) * kGdnHV + vh) * kGdnS + c0 + col1) : 0.0f;
                s_Y[r0 * kGdnGDV + col0] = b0 * (v00 - eg0 * acc[0]);
                s_Y[r0 * kGdnGDV + col1] = b0 * (v01 - eg0 * acc[1]);
                s_Y[r1 * kGdnGDV + col0] = b1 * (v10 - eg1 * acc[2]);
                s_Y[r1 * kGdnGDV + col1] = b1 * (v11 - eg1 * acc[3]);
            }
        } else {
            // Exact FP32 FMA: 128 threads -> 64 tokens x 2 halves of 16 cols (8 cols per thread)
            const int t   = ltid >> 1;          // 0..63
            const int cb  = (ltid & 1) * 8;     // 0 or 8
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const float* kr = s_kq + t * kGdnKPad;
            for (int k = 0; k < kGdnS; ++k) {
                const float kv = kr[k];
                const float* sr = s_S0 + k * kGdnGDV + cb;
#pragma unroll
                for (int u = 0; u < 8; ++u) acc[u] = fmaf(kv, sr[u], acc[u]);
            }
            const float eg = expf(__ldg(g_ptr + t));
            const float bt = (t < n) ? __ldg(beta + (tb + t) * kGdnHV + vh) : 0.0f;
            const float* vr = (t < n) ? (v_in + ((tb + t) * kGdnHV + vh) * kGdnS + c0 + cb) : nullptr;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float vu = (t < n) ? __ldg(vr + u) : 0.0f;
                s_Y[t * kGdnGDV + cb + u] = bt * (vu - eg * acc[u]);
            }
        }
        __syncthreads();

        // 3. Compute D[64][16] = T[64][64] @ Y[64][16] (exact FP32! T is lower-triangular -> half FLOPs!)
        {
            const float* T_ptr = tm + ((int64_t)ch * kGdnHV + vh) * kGdnCH * kGdnCH;
            const int t  = ltid >> 1;      // 0..63
            const int cb = (ltid & 1) * 8; // 0 or 8
            const float* Tr = T_ptr + t * kGdnCH;
            float d_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i <= t; ++i) {
                const float tv = __ldg(Tr + i);
                const float* yr = s_Y + i * kGdnGDV + cb;
#pragma unroll
                for (int u = 0; u < 8; ++u) d_acc[u] = fmaf(tv, yr[u], d_acc[u]);
            }
            // Synchronize before overwriting s_Y with decayed D_dec so slower warps finish reading s_Y[0..t]!
            __syncthreads();
            const float dec = expf(g_last - __ldg(g_ptr + t));
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                s_D[t * kGdnGDV + cb + u] = d_acc[u];
                s_Y[t * kGdnGDV + cb + u] = d_acc[u] * dec;
            }
        }
        __syncthreads();

        // 4. Update FP32 state S_reg = exp(g_last) * S_reg + K^T @ D_dec (STRICT FP32!)
        //    Note: s_S0 STILL holds chunk-start S_0 for step 6!
        {
            const float ch_dec = expf(g_last);
#pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
#pragma unroll
                for (int dc = 0; dc < 4; ++dc) s_reg[dr][dc] *= ch_dec;
            }
            for (int t = 0; t < n; ++t) {
                const float* kr = s_kq + t * kGdnKPad + sr0;
                const float4 dv = *reinterpret_cast<const float4*>(s_Y + t * kGdnGDV + sc0);
                const float k0 = kr[0], k1 = kr[1], k2 = kr[2], k3 = kr[3];
                s_reg[0][0] = fmaf(k0, dv.x, s_reg[0][0]); s_reg[0][1] = fmaf(k0, dv.y, s_reg[0][1]);
                s_reg[0][2] = fmaf(k0, dv.z, s_reg[0][2]); s_reg[0][3] = fmaf(k0, dv.w, s_reg[0][3]);
                s_reg[1][0] = fmaf(k1, dv.x, s_reg[1][0]); s_reg[1][1] = fmaf(k1, dv.y, s_reg[1][1]);
                s_reg[1][2] = fmaf(k1, dv.z, s_reg[1][2]); s_reg[1][3] = fmaf(k1, dv.w, s_reg[1][3]);
                s_reg[2][0] = fmaf(k2, dv.x, s_reg[2][0]); s_reg[2][1] = fmaf(k2, dv.y, s_reg[2][1]);
                s_reg[2][2] = fmaf(k2, dv.z, s_reg[2][2]); s_reg[2][3] = fmaf(k2, dv.w, s_reg[2][3]);
                s_reg[3][0] = fmaf(k3, dv.x, s_reg[3][0]); s_reg[3][1] = fmaf(k3, dv.y, s_reg[3][1]);
                s_reg[3][2] = fmaf(k3, dv.z, s_reg[3][2]); s_reg[3][3] = fmaf(k3, dv.w, s_reg[3][3]);
            }
        }
        __syncthreads();

        // 5. Stage Q[64][128] into s_kq (reusing K's SMEM buffer!)
        for (int p = tid; p < kGdnCH * (kGdnS / 4); p += 256) {
            const int t = p >> 5;
            const int r = (p & 31) << 2;
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < n) {
                qv = __ldg(reinterpret_cast<const float4*>(q_in + ((tb + t) * kGdnHK + qh) * kGdnS + r));
                qv.x *= qscale; qv.y *= qscale; qv.z *= qscale; qv.w *= qscale;
            }
            *reinterpret_cast<float4*>(s_kq + t * kGdnKPad + r) = qv;
        }
        __syncthreads();

        // 6. Compute O[64][16] = exp(gamma[t]) * (Q[t] @ S_0) + P @ D and store to o_out!
        const float* P_ptr = pm + ((int64_t)ch * kGdnHV + vh) * kGdnCH * kGdnCH;
        if constexpr (USE_TF32_MMA) {
            const int r0 = lwarp * 16 + group;
            const int r1 = r0 + 8;
            const float eg0 = expf(__ldg(g_ptr + r0));
            const float eg1 = expf(__ldg(g_ptr + r1));
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = nt * 8 + lk * 2;
                const int col1 = col0 + 1;
                const int scol = nt * 8 + group;
                // Inter-chunk: Q @ S_0
                float inter[4] = {0.f, 0.f, 0.f, 0.f};
                for (int k = 0; k < kGdnS; k += 8) {
                    uint32_t a[4], b[2];
                    a[0] = f32_to_tf32_bits(s_kq[r0 * kGdnKPad + k + lk]);
                    a[1] = f32_to_tf32_bits(s_kq[r1 * kGdnKPad + k + lk]);
                    a[2] = f32_to_tf32_bits(s_kq[r0 * kGdnKPad + k + lk + 4]);
                    a[3] = f32_to_tf32_bits(s_kq[r1 * kGdnKPad + k + lk + 4]);
                    b[0] = f32_to_tf32_bits(s_S0[(k + lk)     * kGdnGDV + scol]);
                    b[1] = f32_to_tf32_bits(s_S0[(k + lk + 4) * kGdnGDV + scol]);
                    mma_m16n8k8_tf32(inter, a, b);
                }
                // Intra-chunk: P @ D (64 k-dim = 8 TF32 MMA steps)
                float intra[4] = {0.f, 0.f, 0.f, 0.f};
                for (int k = 0; k < kGdnCH; k += 8) {
                    uint32_t a[4], b[2];
                    a[0] = f32_to_tf32_bits(__ldg(P_ptr + r0 * kGdnCH + k + lk));
                    a[1] = f32_to_tf32_bits(__ldg(P_ptr + r1 * kGdnCH + k + lk));
                    a[2] = f32_to_tf32_bits(__ldg(P_ptr + r0 * kGdnCH + k + lk + 4));
                    a[3] = f32_to_tf32_bits(__ldg(P_ptr + r1 * kGdnCH + k + lk + 4));
                    b[0] = f32_to_tf32_bits(s_D[(k + lk)     * kGdnGDV + scol]);
                    b[1] = f32_to_tf32_bits(s_D[(k + lk + 4) * kGdnGDV + scol]);
                    mma_m16n8k8_tf32(intra, a, b);
                }
                if (r0 < n) {
                    float* out0 = o_out + ((tb + r0) * kGdnHV + vh) * kGdnS + c0;
                    out0[col0] = fmaf(eg0, inter[0], intra[0]);
                    out0[col1] = fmaf(eg0, inter[1], intra[1]);
                }
                if (r1 < n) {
                    float* out1 = o_out + ((tb + r1) * kGdnHV + vh) * kGdnS + c0;
                    out1[col0] = fmaf(eg1, inter[2], intra[2]);
                    out1[col1] = fmaf(eg1, inter[3], intra[3]);
                }
            }
        } else {
            const int t  = ltid >> 1;
            const int cb = (ltid & 1) * 8;
            if (t < n) {
                float inter[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const float* qr = s_kq + t * kGdnKPad;
                for (int k = 0; k < kGdnS; ++k) {
                    const float qv = qr[k];
                    const float* sr = s_S0 + k * kGdnGDV + cb;
#pragma unroll
                    for (int u = 0; u < 8; ++u) inter[u] = fmaf(qv, sr[u], inter[u]);
                }
                const float eg = expf(__ldg(g_ptr + t));
                float intra[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const float* Pr = P_ptr + t * kGdnCH;
                for (int i = 0; i <= t; ++i) {
                    const float pv = __ldg(Pr + i);
                    const float* dr = s_D + i * kGdnGDV + cb;
#pragma unroll
                    for (int u = 0; u < 8; ++u) intra[u] = fmaf(pv, dr[u], intra[u]);
                }
                float* out_r = o_out + ((tb + t) * kGdnHV + vh) * kGdnS + c0 + cb;
#pragma unroll
                for (int u = 0; u < 8; ++u) out_r[u] = fmaf(eg, inter[u], intra[u]);
            }
        }
        __syncthreads();
    }

    // Write final updated FP32 state back to global memory
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
        *reinterpret_cast<float4*>(
            state + (size_t)(sr0 + dr) * row_stride + (size_t)vh * kGdnS + c0 + sc0) =
            make_float4(s_reg[dr][0], s_reg[dr][1], s_reg[dr][2], s_reg[dr][3]);
    }
}

// Optional Stage 3: Fused RMSNormGated(sigmoid) output norm (bare 1-initialized `w_norm`, NOT 1+w!).
// Grid: (32 heads, T), Block: 128 threads.
__global__ void __launch_bounds__(128) gdn_out_norm_sigmoid_kernel(
    const float* __restrict__ o_in,   // [T, 32, 128]
    const float* __restrict__ z_in,   // [T, 32, 128]
    const float* __restrict__ w_norm, // [128] bare weight (ones-init)
    float* __restrict__ y_out,        // [T, 32, 128]
    float eps) {
    __shared__ float s_wsum[4];
    const int vh   = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t off = ((int64_t)t * kGdnHV + vh) * kGdnS + tid;

    const float ov = o_in[off];
    float sq = ov * ov;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) s_wsum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_wsum[lane] : 0.0f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        if (lane == 0) s_wsum[0] = rsqrtf(tot * (1.0f / (float)kGdnS) + eps);
    }
    __syncthreads();
    const float zv = z_in[off];
    const float sig = 1.0f / (1.0f + __expf(-zv));
    y_out[off] = ov * s_wsum[0] * __ldg(w_norm + tid) * sig;
}

inline size_t gdn_chunk64_scratch_bytes(int superblock_tokens = kGdnSB) {
    const int n_ch = (superblock_tokens + kGdnCH - 1) / kGdnCH;
    return (size_t)n_ch * kGdnHV * (2 * kGdnCH * kGdnCH + kGdnCH) * sizeof(float);
    // At GSB=2048 (32 chunks): 32 * 32 * (8192 + 64) * 4 = 33.82 MiB
}

template <bool MODULO_HEAD_MAP = true, bool USE_TF32_MMA = true, bool SCALE_Q = true>
inline cudaError_t launch_gdn_chunk64_vpk2(
    float* state,         // [128, 32, 128] FP32
    const float* q_in,    // [T, 16, 128]
    const float* k_in,    // [T, 16, 128]
    const float* v_in,    // [T, 32, 128]
    const float* gate,    // [T, 32]
    const float* beta,    // [T, 32]
    float* o_out,         // [T, 32, 128]
    float* scratch_buf,   // gdn_chunk64_scratch_bytes(kGdnSB)
    int64_t T,
    cudaStream_t stream) {
    if (T <= 0) return cudaSuccess;

    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e1 = cudaFuncSetAttribute(
            gdn_chunk64_prep_kernel<MODULO_HEAD_MAP, USE_TF32_MMA, SCALE_Q>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kGdnPrepSmem);
        cudaError_t e2 = cudaFuncSetAttribute(
            gdn_chunk64_scan_kernel<MODULO_HEAD_MAP, USE_TF32_MMA, SCALE_Q>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kGdnScanSmem);
        if (e1 != cudaSuccess) return e1;
        if (e2 != cudaSuccess) return e2;
        attr_set = true;
    }

    const int max_ch = kGdnSB / kGdnCH;
    float* tm = scratch_buf;
    float* pm = tm + (size_t)max_ch * kGdnHV * kGdnCH * kGdnCH;
    float* gm = pm + (size_t)max_ch * kGdnHV * kGdnCH * kGdnCH;

    for (int64_t t0 = 0; t0 < T; t0 += kGdnSB) {
        const int64_t rem = T - t0;
        const int64_t sb  = (rem < kGdnSB) ? rem : kGdnSB;
        const int n_ch    = (int)((sb + kGdnCH - 1) / kGdnCH);
        gdn_chunk64_prep_kernel<MODULO_HEAD_MAP, USE_TF32_MMA, SCALE_Q>
            <<<dim3(n_ch, kGdnHK), 256, kGdnPrepSmem, stream>>>(
                q_in, k_in, gate, beta, tm, pm, gm, t0, T);
        gdn_chunk64_scan_kernel<MODULO_HEAD_MAP, USE_TF32_MMA, SCALE_Q>
            <<<dim3(kGdnHK, kGdnS / kGdnGDV), 256, kGdnScanSmem, stream>>>(
                state, q_in, k_in, v_in, beta, tm, pm, gm, o_out, t0, n_ch, T);
    }
    return cudaGetLastError();
}

}  // namespace qwen4_ctx
