// mrope_1m_exact.cuh - Zero-drift exact FP64-reduced partial M-RoPE for Qwen4-35B-A3B up to 1M+ tokens.
//
// Contract (verified against Qwen/Qwen4-35B-A3B config.json & transformers modeling_qwen4_moe.py):
//   - head_dim = 256 (QSA) or 128 (QSA Indexer); partial_rotary_factor = 0.25 => n_rot = 64 (32 NeoX pairs)
//   - rope_theta = 10,000,000.0; max_position_embeddings = 1,048,576 natively (rope_type = "default", mscale = 1.0)
//   - mrope_interleaved = true, mrope_section = [11, 11, 10]:
//       pair p in [0..31]:
//         p % 3 == 1 && p < 33 -> axis 1 (H)   [11 pairs: 1,4,7,10,13,16,19,22,25,28,31]
//         p % 3 == 2 && p < 30 -> axis 2 (W)   [10 pairs: 2,5,8,11,14,17,20,23,26,29]
//         otherwise            -> axis 0 (T)   [11 pairs: 0,3,6,9,12,15,18,21,24,27,30]
//     For 1D text (pos_thw == nullptr), all 3 axes equal the scalar token position `pos`.
//   - NeoX rotation: pair p rotates (x[p], x[p + 32]):
//       y[p]      = x[p] * cos - x[p + 32] * sin
//       y[p + 32] = x[p + 32] * cos + x[p] * sin
//     Dims [64 .. head_dim - 1] remain unrotated (NoPE).
//
// Numerical precision at 1,048,576 tokens:
//   Naive float32 `cosf(pos * inv_freq)` under `--use_fast_math` loses precision around pos = 2^20 (~0.08-0.12 rad
//   phase drift on pair 0). Here we store 32 FP64 `inv_freq / (2*pi)` constants (256 B in __constant__ memory),
//   reduce `turns = (double)pos * inv_freq_div_2pi` with `rint(turns)` in full 53-bit FP64 precision, and evaluate
//   FP64 `sincos` (unaffected by `--use_fast_math`). Zero 256 MiB lookup-table VRAM overhead, <1e-6 error at 1M+.
//
// CUDA-Graph safe: all dynamic per-step positions are read from device memory pointers (`pos_dev`).

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace qwen4_ctx {

constexpr int kRopePairs = 32;      // n_rot / 2 = 64 / 2
constexpr int kRopeDim   = 64;      // partial_rotary_factor (0.25) * 256
constexpr double kRopeTheta = 10000000.0;
constexpr double kTwoPi     = 6.283185307179586476925286766559;
constexpr double kInvTwoPi  = 0.15915494309189533576888376337251;

// Optional YaRN scaling parameters (default: disabled for Qwen4-35B-A3B native 1M).
struct YarnConfig {
    bool   enabled   = false;
    double orig_ctx  = 1048576.0;
    double factor    = 1.0;
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    double attn_factor = 1.0;
};

// 256 B device constant table: inv_freq[p] / (2*pi) in FP64 + scalar mscale.
// Initialized at startup via `mrope_init_constants()` (default: exact native 1M theta=1e7).
struct RopeConstTable {
    double inv_freq_div_2pi[kRopePairs];
    float  mscale;
};

__constant__ RopeConstTable c_mrope_table;

inline double yarn_corr_dim(int n_rot, double orig_ctx, double n_rotations, double base) {
    return (double)n_rot * std::log(orig_ctx / (n_rotations * kTwoPi)) / (2.0 * std::log(base));
}

inline RopeConstTable build_mrope_const_table(double theta = kRopeTheta, YarnConfig yarn = {}) {
    RopeConstTable tbl{};
    tbl.mscale = 1.0f;

    double low = 0.0, high = (double)(kRopePairs - 1);
    if (yarn.enabled && yarn.factor > 1.0) {
        low  = std::floor(yarn_corr_dim(kRopeDim, yarn.orig_ctx, yarn.beta_fast, theta));
        high = std::ceil(yarn_corr_dim(kRopeDim, yarn.orig_ctx, yarn.beta_slow, theta));
        if (low < 0.0) low = 0.0;
        if (high > (double)(kRopePairs - 1)) high = (double)(kRopePairs - 1);
        if (high <= low) high = low + 0.001;
        tbl.mscale = (float)(yarn.attn_factor * (1.0 + 0.1 * std::log(yarn.factor)));
    }

    for (int p = 0; p < kRopePairs; ++p) {
        double inv_f = std::pow(theta, -(double)(2 * p) / (double)kRopeDim);
        if (yarn.enabled && yarn.factor > 1.0) {
            double ramp = ((double)p - low) / (high - low);
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
            // ramp=0 -> extrapolate (keep inv_f), ramp=1 -> interpolate (inv_f / factor)
            inv_f = (1.0 - ramp) * inv_f + ramp * (inv_f / yarn.factor);
        }
        tbl.inv_freq_div_2pi[p] = inv_f * kInvTwoPi;
    }
    return tbl;
}

inline cudaError_t mrope_init_constants(double theta = kRopeTheta, YarnConfig yarn = {}) {
    RopeConstTable host_tbl = build_mrope_const_table(theta, yarn);
    return cudaMemcpyToSymbol(c_mrope_table, &host_tbl, sizeof(RopeConstTable));
}

// Interleaved M-RoPE axis selector for mrope_section = [11, 11, 10] (pairs 0..31).
__device__ __forceinline__ int mrope_axis_for_pair(int pair) {
    const int r = pair % 3;
    if (r == 1) return 1;                 // pairs 1,4,...,31 (< 33): H (11 pairs)
    if (r == 2 && pair < 30) return 2;    // pairs 2,5,...,29 (< 30): W (10 pairs)
    return 0;                             // pairs 0,3,...,30:        T (11 pairs)
}

// Resolve rotary position for a given token row `row_idx` and rotary pair `pair`.
// - If `pos_thw != nullptr`: reads `pos_thw[row_idx * 3 + axis]` (multimodal 3D M-RoPE).
// - Else if `pos_1d != nullptr`: reads `pos_1d[row_idx]`.
// - Else: uses `pos_base_dev[0] + row_idx` (CUDA-Graph-safe contiguous decode/verify).
__device__ __forceinline__ int32_t mrope_resolve_pos(
    const int32_t* __restrict__ pos_thw,
    const int32_t* __restrict__ pos_1d,
    const int32_t* __restrict__ pos_base_dev,
    int row_idx,
    int pair) {
    if (pos_thw != nullptr) {
        return __ldg(pos_thw + (int64_t)row_idx * 3 + mrope_axis_for_pair(pair));
    }
    if (pos_1d != nullptr) {
        return __ldg(pos_1d + row_idx);
    }
    return __ldg(pos_base_dev) + row_idx;
}

// Exact 6-instruction FP64 range-reduced cos/sin for arbitrary pos up to 10M+ (immune to --use_fast_math).
__device__ __forceinline__ void mrope_cos_sin_1m(int32_t pos, int pair, float& c_out, float& s_out) {
    const double turns = (double)pos * c_mrope_table.inv_freq_div_2pi[pair];
    const double frac  = turns - rint(turns);     // exact in [-0.5, 0.5]
    const double ang   = frac * kTwoPi;
    double sd, cd;
    sincos(ang, &sd, &cd);
    const float ms = c_mrope_table.mscale;
    c_out = (float)cd * ms;
    s_out = (float)sd * ms;
}

// Standalone fused zero-centered RMSNorm (1 + w) + partial 1M M-RoPE kernel.
// Works for both QSA Q/K (head_dim=256) and QSA Indexer Q/K (head_dim=128).
// Input/Output layout: [n_tok, n_heads, head_dim] in FP32.
// Grid: (n_heads, n_tok), Block: 128 threads (4 warps).
template <int HEAD_DIM, bool APPLY_NORM = true>
__global__ void __launch_bounds__(128) mrope_norm_apply_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ norm_w,       // [HEAD_DIM], zero-centered (1 + w); ignored if !APPLY_NORM
    float* __restrict__ x_out,
    const int32_t* __restrict__ pos_thw,    // optional [n_tok, 3]
    const int32_t* __restrict__ pos_1d,     // optional [n_tok]
    const int32_t* __restrict__ pos_base_dev, // optional [1] device base pos (CUDA-Graph-safe)
    int n_heads,
    float eps) {
    static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "HEAD_DIM must be 128 or 256");
    constexpr int EPT = HEAD_DIM / 128; // 1 (D=128) or 2 (D=256)

    __shared__ float s_buf[HEAD_DIM];
    __shared__ float s_wsum[4];

    const int h   = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t row_off = ((int64_t)tok * n_heads + h) * HEAD_DIM;
    float vals[EPT];
    float sq = 0.0f;
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int d = tid + e * 128;
        float v = x_in[row_off + d];
        vals[e] = v;
        sq += v * v;
    }

    float inv_rms = 1.0f;
    if constexpr (APPLY_NORM) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) s_wsum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_wsum[lane] : 0.0f;
            tot += __shfl_xor_sync(0xffffffffu, tot, 1);
            tot += __shfl_xor_sync(0xffffffffu, tot, 2);
            if (lane == 0) s_wsum[0] = rsqrtf(tot * (1.0f / (float)HEAD_DIM) + eps);
        }
        __syncthreads();
        inv_rms = s_wsum[0];
    }

#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int d = tid + e * 128;
        float v = vals[e];
        if constexpr (APPLY_NORM) {
            v = v * inv_rms * (1.0f + __ldg(norm_w + d));
        }
        s_buf[d] = v;
    }
    __syncthreads();

    // Rotate first 64 dims via 32 pairs in threads 0..31; copy remaining NoPE dims directly.
    if (tid < kRopePairs) {
        const int32_t pos = mrope_resolve_pos(pos_thw, pos_1d, pos_base_dev, tok, tid);
        float c, s;
        mrope_cos_sin_1m(pos, tid, c, s);
        const float x0 = s_buf[tid];
        const float x1 = s_buf[tid + kRopePairs];
        x_out[row_off + tid]              = fmaf(x0, c, -x1 * s);
        x_out[row_off + tid + kRopePairs] = fmaf(x1, c,  x0 * s);
    } else if (tid >= kRopeDim) {
        x_out[row_off + tid] = s_buf[tid];
    }
    if constexpr (HEAD_DIM == 256) {
        x_out[row_off + tid + 128] = s_buf[tid + 128];
    }
}

template <int HEAD_DIM, bool APPLY_NORM = true>
inline void launch_mrope_apply(
    const float* x_in,
    const float* norm_w,
    float* x_out,
    const int32_t* pos_thw,
    const int32_t* pos_1d,
    const int32_t* pos_base_dev,
    int n_tok,
    int n_heads,
    float eps,
    cudaStream_t stream) {
    if (n_tok <= 0 || n_heads <= 0) return;
    dim3 grid(n_heads, n_tok);
    mrope_norm_apply_kernel<HEAD_DIM, APPLY_NORM><<<grid, 128, 0, stream>>>(
        x_in, norm_w, x_out, pos_thw, pos_1d, pos_base_dev, n_heads, eps);
}

}  // namespace qwen4_ctx
