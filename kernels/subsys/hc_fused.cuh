#pragma once
// =============================================================================
// Qwen4-35B-A3B Fused 4-Stream Hyper-Connections (Gated Residual) — SM120
// =============================================================================
// Exact architecture specs (verified from modeling_qwen4_moe.py:1491-1572):
//   - hc_count = 4, hidden_size = 2048 -> hc_dim = 8192, hc_lowrank = 256
//   - 81 instances per trunk pass (40 attn_hc + 40 mlp_hc + 1 final mixer) + 3 in MTP
//   - Equations:
//       H_hat     = GroupRMSNorm(H, group_size=2048, eps=1e-6) * (1.0 + w_norm)
//       [u_raw, inj_raw] = H_hat @ [W_down ; W_inj]^T     ([260, 8192] fused GEMV!)
//       u         = SiLU(u_raw / 4.0)                     ([M, 256])
//       alpha_inj = 2.0 * sigmoid(inj_raw / 4.0)          ([M, 4], omitted in final mixer)
//       g_mix     = sigmoid(u @ W_up^T)                   ([M, 4, 2048])
//       x_in      = 0.25 * sum_{s=0..3} (g_mix_s * H_hat_s) ([M, 2048])
//       H_out_s   = H_s + alpha_inj_s * block_out         ([M, 4, 2048])
//
// Fused Kernels Provided (100% CUDA-Graph-Safe):
//   1. hc_group_rmsnorm_kernel: Standalone 4x2048 GroupRMSNorm (1+w) for Layer 0 entry.
//   2. hc_residual_inject_and_norm_kernel: SUPER-FUSED residual scatter update
//      `H_next = H + alpha_inj * block_out` + NEXT block's GroupRMSNorm (1+w)
//      in a SINGLE pass (eliminates 80 full H reads + 80 launches per step!).
//   3. hc_mid_silu_inject_kernel: Fused post-[260,8192]-GEMV epilogue emitting
//      `u = SiLU(raw/4)` + `alpha_inj = 2*sigmoid(raw/4)` (for cuBLAS/FP8 GEMM path).
//   4. hc_post_up_stream_mix_kernel: Fused post-W_up sigmoid + 4-stream weighted mean.
//   5. hc_fused_silu_wup_mix_bf16_kernel / hc_fused_silu_wup_mix_fp8_kernel:
//      MEGA-FUSED single-kernel `SiLU(u/4)` + `alpha_inj` + `W_up [8192,256]` GEMV/GEMM +
//      `sigmoid` + `0.25 * sum_s(g_mix_s * H_hat_s)` -> ZERO 8192-wide gate_logits
//      materialization! Cuts 5 ops down to 1 kernel for M=1..8!
//   6. hc_residual_inject_kernel: Standalone scatter update (e.g. after Layer 39 MoE).
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace qwen4 {
namespace subsys {

constexpr int   HC_COUNT    = 4;
constexpr int   HC_HIDDEN   = 2048;
constexpr int   HC_DIM      = HC_COUNT * HC_HIDDEN; // 8192
constexpr int   HC_LOWRANK  = 256;
constexpr int   HC_FUSED_OUT = HC_LOWRANK + HC_COUNT; // 260
constexpr float HC_INV_COUNT = 0.25f;
constexpr float HC_RMS_EPS   = 1e-6f;

__device__ __forceinline__ float hc_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float hc_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float hc_block_sum_256(float v) {
    // 256 threads = 8 warps
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    __shared__ float smem[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, offset);
        }
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// =============================================================================
// 1. Standalone 4-Stream Grouped RMSNorm (1 + w)
// Grid: (4, M), Block: 256 (each thread handles 8 contiguous BF16 via uint4!)
// =============================================================================
__global__ void hc_group_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [M, 4, 2048]
    const __nv_bfloat16* __restrict__ w_norm, // [4, 2048] (zero-centered: 1 + w)
    __nv_bfloat16*       __restrict__ H_hat,  // [M, 4, 2048]
    int M
) {
    const int s   = blockIdx.x; // 0..3
    const int tok = blockIdx.y; // 0..M-1
    const int tid = threadIdx.x; // 0..255 -> 8 elems each = 2048
    if (tok >= M) return;

    const size_t h_off = ((size_t)tok * HC_COUNT + s) * HC_HIDDEN + tid * 8;
    const size_t w_off = (size_t)s * HC_HIDDEN + tid * 8;

    uint4 h_raw = *reinterpret_cast<const uint4*>(H_in + h_off);
    uint4 w_raw = *reinterpret_cast<const uint4*>(w_norm + w_off);
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&h_raw);
    const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&w_raw);

    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = __bfloat162float(hv[i].x);
        float b = __bfloat162float(hv[i].y);
        xf[2 * i]     = a;
        xf[2 * i + 1] = b;
        sq = fmaf(a, a, fmaf(b, b, sq));
    }

    float inv_rms = rsqrtf(hc_block_sum_256(sq) * (1.0f / (float)HC_HIDDEN) + HC_RMS_EPS);

    uint4 out_raw;
    __nv_bfloat162* ov = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float wa = 1.0f + __bfloat162float(wv[i].x);
        float wb = 1.0f + __bfloat162float(wv[i].y);
        ov[i] = __floats2bfloat162_rn(xf[2 * i] * inv_rms * wa, xf[2 * i + 1] * inv_rms * wb);
    }
    *reinterpret_cast<uint4*>(H_hat + h_off) = out_raw;
}

// =============================================================================
// 2. SUPER-FUSED Residual Injection + NEXT Block's Grouped RMSNorm (1 + w)
//    H_out[tok, s, d] = H_in[tok, s, d] + alpha_inj[tok, s] * block_out[tok, d]
//    H_hat_next[tok, s, d] = RMSNorm_{1+w_next}(H_out[tok, s, :])
// Eliminates 80 full residual reads + 80 kernel launches per forward pass!
// Grid: (4, M), Block: 256
// =============================================================================
__global__ void hc_residual_inject_and_norm_kernel(
    const __nv_bfloat16* __restrict__ H_in,       // [M, 4, 2048]
    const __nv_bfloat16* __restrict__ block_out,  // [M, 2048]
    const float*         __restrict__ alpha_inj,  // [M, 4] FP32 (already 2*sigmoid(inj/4))
    const __nv_bfloat16* __restrict__ w_norm_next,// [4, 2048] (nullable -> skip norm!)
    __nv_bfloat16*       __restrict__ H_out,      // [M, 4, 2048] (may alias H_in)
    __nv_bfloat16*       __restrict__ H_hat_next, // [M, 4, 2048] (nullable if w_norm_next==nullptr)
    int M
) {
    const int s   = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    if (tok >= M) return;

    const size_t h_off = ((size_t)tok * HC_COUNT + s) * HC_HIDDEN + tid * 8;
    const size_t b_off = (size_t)tok * HC_HIDDEN + tid * 8;

    const float alpha = alpha_inj[(size_t)tok * HC_COUNT + s];
    uint4 h_raw = *reinterpret_cast<const uint4*>(H_in + h_off);
    uint4 b_raw = *reinterpret_cast<const uint4*>(block_out + b_off);
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&h_raw);
    const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&b_raw);

    float xf[8];
    uint4 h_new_raw;
    __nv_bfloat162* hnv = reinterpret_cast<__nv_bfloat162*>(&h_new_raw);
    float sq = 0.0f;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Compute updated residual in BF16 (matches PyTorch `hyper_input + injection`)
        float a = __bfloat162float(hv[i].x) + alpha * __bfloat162float(bv[i].x);
        float b = __bfloat162float(hv[i].y) + alpha * __bfloat162float(bv[i].y);
        __nv_bfloat162 ab = __floats2bfloat162_rn(a, b);
        hnv[i] = ab;
        float ar = __bfloat162float(ab.x);
        float br = __bfloat162float(ab.y);
        xf[2 * i]     = ar;
        xf[2 * i + 1] = br;
        sq = fmaf(ar, ar, fmaf(br, br, sq));
    }
    *reinterpret_cast<uint4*>(H_out + h_off) = h_new_raw;

    if (w_norm_next != nullptr && H_hat_next != nullptr) {
        const size_t w_off = (size_t)s * HC_HIDDEN + tid * 8;
        uint4 w_raw = *reinterpret_cast<const uint4*>(w_norm_next + w_off);
        const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        float inv_rms = rsqrtf(hc_block_sum_256(sq) * (1.0f / (float)HC_HIDDEN) + HC_RMS_EPS);

        uint4 out_raw;
        __nv_bfloat162* ov = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float wa = 1.0f + __bfloat162float(wv[i].x);
            float wb = 1.0f + __bfloat162float(wv[i].y);
            ov[i] = __floats2bfloat162_rn(xf[2 * i] * inv_rms * wa, xf[2 * i + 1] * inv_rms * wb);
        }
        *reinterpret_cast<uint4*>(H_hat_next + h_off) = out_raw;
    }
}

// =============================================================================
// 3. Fused Mid-HC Epilogue after [260, 8192] GEMV/GEMM
//    Input:  down_inj_raw [M, 260] (or [M, 256] when alpha_inj == nullptr) BF16
//    Output: u_out [M, 256] BF16 = SiLU(down_raw / 4.0)
//            alpha_inj [M, 4] FP32 = 2.0 * sigmoid(inj_raw / 4.0) (if non-null)
// Grid: M, Block: 260 (or 256 when alpha_inj == nullptr)
// =============================================================================
__global__ void hc_mid_silu_inject_kernel(
    const __nv_bfloat16* __restrict__ down_inj_raw, // [M, stride_in]
    __nv_bfloat16*       __restrict__ u_out,        // [M, 256]
    float*               __restrict__ alpha_inj,    // [M, 4] FP32 (nullable for final mixer)
    int M,
    int stride_in
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    if (tok >= M) return;

    if (tid < HC_LOWRANK) {
        float v = __bfloat162float(down_inj_raw[(size_t)tok * stride_in + tid]) * HC_INV_COUNT;
        u_out[(size_t)tok * HC_LOWRANK + tid] = __float2bfloat16(hc_silu(v));
    } else if (alpha_inj != nullptr && tid < HC_FUSED_OUT) {
        int s = tid - HC_LOWRANK;
        float v = __bfloat162float(down_inj_raw[(size_t)tok * stride_in + tid]) * HC_INV_COUNT;
        alpha_inj[(size_t)tok * HC_COUNT + s] = 2.0f * hc_sigmoid(v);
    }
}

// =============================================================================
// 4. Fused Post-W_up Sigmoid + 4-Stream Weighted Mean Reduction (vectorized bfloat162)
// Grid: (4, M), Block: 256 (each thread handles 2 contiguous dims -> 4*256*2 = 2048)
// =============================================================================
__global__ void hc_post_up_stream_mix_kernel(
    const __nv_bfloat16* __restrict__ gate_logits, // [M, 4, 2048]
    const __nv_bfloat16* __restrict__ H_hat,       // [M, 4, 2048]
    __nv_bfloat16*       __restrict__ x_in,        // [M, 2048]
    int M
) {
    const int d2  = blockIdx.x * 256 + threadIdx.x; // 0..1023
    const int tok = blockIdx.y;
    if (tok >= M || d2 >= (HC_HIDDEN / 2)) return;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < HC_COUNT; ++s) {
        const size_t off2 = ((size_t)tok * HC_COUNT + s) * (HC_HIDDEN / 2) + d2;
        __nv_bfloat162 g2 = reinterpret_cast<const __nv_bfloat162*>(gate_logits)[off2];
        __nv_bfloat162 h2 = reinterpret_cast<const __nv_bfloat162*>(H_hat)[off2];
        acc0 = fmaf(hc_sigmoid(__bfloat162float(g2.x)), __bfloat162float(h2.x), acc0);
        acc1 = fmaf(hc_sigmoid(__bfloat162float(g2.y)), __bfloat162float(h2.y), acc1);
    }
    reinterpret_cast<__nv_bfloat162*>(x_in)[(size_t)tok * (HC_HIDDEN / 2) + d2] =
        __floats2bfloat162_rn(acc0 * HC_INV_COUNT, acc1 * HC_INV_COUNT);
}

// =============================================================================
// 5A. MEGA-FUSED W_up (BF16) + SiLU + Alpha_Inj + Sigmoid + 4-Stream Mean
// =============================================================================
// Tuned for SM120 (RTX 5090 D, 170 SMs):
//   - 8 warps/CTA (256 threads, 8 output dims/CTA -> 256 CTAs): single-pass s_u[256]
//     load + minimal CTA dispatch overhead across 81 back-to-back HC launches!
//   - Compile-time M_STATIC unrolling (M = 1, 2, 3, 4, 5, 8) reads W_up [8192,256]
//     ONLY ONCE from GDDR7 across all M_STATIC tokens with zero 8192-wide intermediate.
//   - Note: For M >= 16 batched API, prefer cuBLAS/SM120 TC GEMM + hc_mid_silu_inject
//     + hc_post_up_stream_mix epilogues (~4.1 us epilogues + ~2.5 us TC GEMM).
// =============================================================================
template <int M_TILE, bool EXACT_M = false>
__global__ void hc_fused_silu_wup_mix_bf16_kernel(
    const __nv_bfloat16* __restrict__ down_inj_raw, // [M, stride_in] BF16
    const __nv_bfloat16* __restrict__ W_up,         // [4, 2048, 256] BF16 (row-major [8192, 256])
    const __nv_bfloat16* __restrict__ H_hat,        // [M, 4, 2048]   BF16
    __nv_bfloat16*       __restrict__ x_in,         // [M, 2048]      BF16
    float*               __restrict__ alpha_inj,    // [M, 4] FP32 (nullable)
    int M,
    int stride_in
) {
    const int d_block  = blockIdx.x;        // 0..255 (8 output dims per CTA)
    const int tok_base = blockIdx.y * M_TILE;
    const int n_tok    = EXACT_M ? M_TILE : min(M_TILE, M - tok_base);
    if (!EXACT_M && n_tok <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7 -> output dim within block
    const int lane = tid & 31;    // 0..31 -> 8 k-elements along HC_LOWRANK=256

    __shared__ float s_u[M_TILE][HC_LOWRANK];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        if (EXACT_M || t < n_tok) {
            const int tok = tok_base + t;
            float v = __bfloat162float(down_inj_raw[(size_t)tok * stride_in + tid]) * HC_INV_COUNT;
            s_u[t][tid] = __bfloat162float(__float2bfloat16(hc_silu(v)));
            if (d_block == 0 && alpha_inj != nullptr && tid < HC_COUNT) {
                float iv = __bfloat162float(down_inj_raw[(size_t)tok * stride_in + HC_LOWRANK + tid]) * HC_INV_COUNT;
                alpha_inj[(size_t)tok * HC_COUNT + tid] = 2.0f * hc_sigmoid(iv);
            }
        }
    }
    __syncthreads();

    const int d  = d_block * 8 + warp;
    const int k0 = lane * 8;

    float4 ua[M_TILE], ub[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        if (EXACT_M || t < n_tok) {
            ua[t] = *reinterpret_cast<const float4*>(&s_u[t][k0]);
            ub[t] = *reinterpret_cast<const float4*>(&s_u[t][k0 + 4]);
        }
    }

    float mix_acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) mix_acc[t] = 0.0f;

    #pragma unroll
    for (int s = 0; s < HC_COUNT; ++s) {
        const size_t w_off = ((size_t)(s * HC_HIDDEN + d)) * HC_LOWRANK + k0;
        uint4 w_raw = __ldg(reinterpret_cast<const uint4*>(W_up + w_off));
        const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        const float2 f0 = __bfloat1622float2(wv[0]);
        const float2 f1 = __bfloat1622float2(wv[1]);
        const float2 f2 = __bfloat1622float2(wv[2]);
        const float2 f3 = __bfloat1622float2(wv[3]);

        float dots[M_TILE];
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            if (EXACT_M || t < n_tok) {
                float d0 = fmaf(f0.x, ua[t].x, fmaf(f0.y, ua[t].y, fmaf(f1.x, ua[t].z, f1.y * ua[t].w)));
                float d1 = fmaf(f2.x, ub[t].x, fmaf(f2.y, ub[t].y, fmaf(f3.x, ub[t].z, f3.y * ub[t].w)));
                dots[t] = d0 + d1;
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                if (EXACT_M || t < n_tok) {
                    dots[t] += __shfl_xor_sync(0xFFFFFFFFu, dots[t], offset);
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                if (EXACT_M || t < n_tok) {
                    const int tok = tok_base + t;
                    float g = hc_sigmoid(dots[t]);
                    float h = __bfloat162float(H_hat[((size_t)tok * HC_COUNT + s) * HC_HIDDEN + d]);
                    mix_acc[t] = fmaf(g, h, mix_acc[t]);
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            if (EXACT_M || t < n_tok) {
                x_in[(size_t)(tok_base + t) * HC_HIDDEN + d] = __float2bfloat16(mix_acc[t] * HC_INV_COUNT);
            }
        }
    }
}

// =============================================================================
// 5B. MEGA-FUSED W_up (FP8 E4M3 block-128x128) + SiLU + Alpha_Inj + Sigmoid + Mix
//     256-CTA single-pass s_u + Hardware __nv_fp8x2_e4m3 -> half2 PTX conversion
//     + Single post-dot block-scale multiply (8x fewer scale muls!)
// =============================================================================
template <int M_TILE, bool EXACT_M = false>
__global__ void hc_fused_silu_wup_mix_fp8_kernel(
    const __nv_bfloat16* __restrict__ down_inj_raw, // [M, stride_in] BF16
    const __nv_fp8_e4m3* __restrict__ W_up_fp8,     // [8192, 256] FP8 E4M3
    const float*         __restrict__ W_up_scale,   // [64, 2] FP32
    const __nv_bfloat16* __restrict__ H_hat,        // [M, 4, 2048] BF16
    __nv_bfloat16*       __restrict__ x_in,         // [M, 2048] BF16
    float*               __restrict__ alpha_inj,    // [M, 4] FP32 (nullable)
    int M,
    int stride_in
) {
    const int d_block  = blockIdx.x;        // 0..255 (8 output dims per CTA)
    const int tok_base = blockIdx.y * M_TILE;
    const int n_tok    = EXACT_M ? M_TILE : min(M_TILE, M - tok_base);
    if (!EXACT_M && n_tok <= 0) return;

    const int tid   = threadIdx.x; // 0..255
    const int warp  = tid >> 5;    // 0..7
    const int lane  = tid & 31;    // 0..31
    const int k_blk = lane >> 4;   // 0 for k in [0..127], 1 for k in [128..255]

    __shared__ float s_u[M_TILE][HC_LOWRANK];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        if (EXACT_M || t < n_tok) {
            const int tok = tok_base + t;
            float v = __bfloat162float(down_inj_raw[(size_t)tok * stride_in + tid]) * HC_INV_COUNT;
            s_u[t][tid] = __bfloat162float(__float2bfloat16(hc_silu(v)));
            if (d_block == 0 && alpha_inj != nullptr && tid < HC_COUNT) {
                float iv = __bfloat162float(down_inj_raw[(size_t)tok * stride_in + HC_LOWRANK + tid]) * HC_INV_COUNT;
                alpha_inj[(size_t)tok * HC_COUNT + tid] = 2.0f * hc_sigmoid(iv);
            }
        }
    }
    __syncthreads();

    const int d  = d_block * 8 + warp;
    const int k0 = lane * 8;

    float4 ua[M_TILE], ub[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) {
        if (EXACT_M || t < n_tok) {
            ua[t] = *reinterpret_cast<const float4*>(&s_u[t][k0]);
            ub[t] = *reinterpret_cast<const float4*>(&s_u[t][k0 + 4]);
        }
    }

    float mix_acc[M_TILE];
    #pragma unroll
    for (int t = 0; t < M_TILE; ++t) mix_acc[t] = 0.0f;

    #pragma unroll
    for (int s = 0; s < HC_COUNT; ++s) {
        const int row = s * HC_HIDDEN + d;
        const float sc = __ldg(W_up_scale + (row >> 7) * 2 + k_blk);
        const size_t w_off = (size_t)row * HC_LOWRANK + k0;
        uint2 w_raw = __ldg(reinterpret_cast<const uint2*>(W_up_fp8 + w_off));
        const __nv_fp8x2_e4m3* wp = reinterpret_cast<const __nv_fp8x2_e4m3*>(&w_raw);
        const float2 f0 = __half22float2(__half2(wp[0]));
        const float2 f1 = __half22float2(__half2(wp[1]));
        const float2 f2 = __half22float2(__half2(wp[2]));
        const float2 f3 = __half22float2(__half2(wp[3]));

        float dots[M_TILE];
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            if (EXACT_M || t < n_tok) {
                float d0 = fmaf(f0.x, ua[t].x, fmaf(f0.y, ua[t].y, fmaf(f1.x, ua[t].z, f1.y * ua[t].w)));
                float d1 = fmaf(f2.x, ub[t].x, fmaf(f2.y, ub[t].y, fmaf(f3.x, ub[t].z, f3.y * ub[t].w)));
                dots[t] = (d0 + d1) * sc;
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                if (EXACT_M || t < n_tok) {
                    dots[t] += __shfl_xor_sync(0xFFFFFFFFu, dots[t], offset);
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < M_TILE; ++t) {
                if (EXACT_M || t < n_tok) {
                    const int tok = tok_base + t;
                    float g = hc_sigmoid(dots[t]);
                    float h = __bfloat162float(H_hat[((size_t)tok * HC_COUNT + s) * HC_HIDDEN + d]);
                    mix_acc[t] = fmaf(g, h, mix_acc[t]);
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M_TILE; ++t) {
            if (EXACT_M || t < n_tok) {
                x_in[(size_t)(tok_base + t) * HC_HIDDEN + d] = __float2bfloat16(mix_acc[t] * HC_INV_COUNT);
            }
        }
    }
}

// =============================================================================
// Ergonomic Graph-Safe Launchers
// =============================================================================
inline void launch_hc_group_rmsnorm(
    const __nv_bfloat16* H_in,
    const __nv_bfloat16* w_norm,
    __nv_bfloat16*       H_hat,
    int M,
    cudaStream_t stream = 0
) {
    hc_group_rmsnorm_kernel<<<dim3(HC_COUNT, M), 256, 0, stream>>>(H_in, w_norm, H_hat, M);
}

inline void launch_hc_residual_inject_and_norm(
    const __nv_bfloat16* H_in,
    const __nv_bfloat16* block_out,
    const float*         alpha_inj,
    const __nv_bfloat16* w_norm_next, // pass nullptr for pure residual inject
    __nv_bfloat16*       H_out,
    __nv_bfloat16*       H_hat_next,  // pass nullptr for pure residual inject
    int M,
    cudaStream_t stream = 0
) {
    hc_residual_inject_and_norm_kernel<<<dim3(HC_COUNT, M), 256, 0, stream>>>(
        H_in, block_out, alpha_inj, w_norm_next, H_out, H_hat_next, M
    );
}

inline void launch_hc_mid_silu_inject(
    const __nv_bfloat16* down_inj_raw,
    __nv_bfloat16*       u_out,
    float*               alpha_inj, // nullptr for final mixer
    int M,
    int stride_in,
    cudaStream_t stream = 0
) {
    int nthreads = (alpha_inj != nullptr) ? HC_FUSED_OUT : HC_LOWRANK;
    hc_mid_silu_inject_kernel<<<M, nthreads, 0, stream>>>(down_inj_raw, u_out, alpha_inj, M, stride_in);
}

inline void launch_hc_post_up_stream_mix(
    const __nv_bfloat16* gate_logits,
    const __nv_bfloat16* H_hat,
    __nv_bfloat16*       x_in,
    int M,
    cudaStream_t stream = 0
) {
    hc_post_up_stream_mix_kernel<<<dim3(HC_HIDDEN / 512, M), 256, 0, stream>>>(
        gate_logits, H_hat, x_in, M
    );
}

inline void launch_hc_fused_silu_wup_mix_bf16(
    const __nv_bfloat16* down_inj_raw,
    const __nv_bfloat16* W_up,
    const __nv_bfloat16* H_hat,
    __nv_bfloat16*       x_in,
    float*               alpha_inj,
    int M,
    int stride_in,
    cudaStream_t stream = 0
) {
    const dim3 blk(256);
    if      (M == 1) hc_fused_silu_wup_mix_bf16_kernel<1, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 2) hc_fused_silu_wup_mix_bf16_kernel<2, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 3) hc_fused_silu_wup_mix_bf16_kernel<3, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 4) hc_fused_silu_wup_mix_bf16_kernel<4, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 5) hc_fused_silu_wup_mix_bf16_kernel<5, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 8) hc_fused_silu_wup_mix_bf16_kernel<8, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up, H_hat, x_in, alpha_inj, M, stride_in);
    else             hc_fused_silu_wup_mix_bf16_kernel<8, false><<<dim3(HC_HIDDEN / 8, (M + 7) / 8), blk, 0, stream>>>(down_inj_raw, W_up, H_hat, x_in, alpha_inj, M, stride_in);
}

inline void launch_hc_fused_silu_wup_mix_fp8(
    const __nv_bfloat16* down_inj_raw,
    const __nv_fp8_e4m3* W_up_fp8,
    const float*         W_up_scale,
    const __nv_bfloat16* H_hat,
    __nv_bfloat16*       x_in,
    float*               alpha_inj,
    int M,
    int stride_in,
    cudaStream_t stream = 0
) {
    const dim3 blk(256);
    if      (M == 1) hc_fused_silu_wup_mix_fp8_kernel<1, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up_fp8, W_up_scale, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 2) hc_fused_silu_wup_mix_fp8_kernel<2, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up_fp8, W_up_scale, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 3) hc_fused_silu_wup_mix_fp8_kernel<3, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up_fp8, W_up_scale, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 4) hc_fused_silu_wup_mix_fp8_kernel<4, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up_fp8, W_up_scale, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 5) hc_fused_silu_wup_mix_fp8_kernel<5, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up_fp8, W_up_scale, H_hat, x_in, alpha_inj, M, stride_in);
    else if (M == 8) hc_fused_silu_wup_mix_fp8_kernel<8, true> <<<dim3(HC_HIDDEN / 8, 1), blk, 0, stream>>>(down_inj_raw, W_up_fp8, W_up_scale, H_hat, x_in, alpha_inj, M, stride_in);
    else             hc_fused_silu_wup_mix_fp8_kernel<8, false><<<dim3(HC_HIDDEN / 8, (M + 7) / 8), blk, 0, stream>>>(down_inj_raw, W_up_fp8, W_up_scale, H_hat, x_in, alpha_inj, M, stride_in);
}

} // namespace subsys
} // namespace qwen4
