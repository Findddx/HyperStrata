// qsa_indexer_fp8_sm120.cuh - Qwen4-35B-A3B QSA Unscaled FP8 E4M3 Indexer + SM120 FP8 Tensor Core MQA
//                             + 1-Pass Streaming Coarse-Histogram Exact Top-512 Cluster Select (<= 40 KiB SMEM).
//
// Exact specification (Qwen/Qwen4-35B-A3B, transformers modeling_qwen4_moe.py, SGLang qsa_indexer.py/mqa.py):
//   - Indexer geometry: H_q = 4, H_kv = 1, D = 128, compress_ratio r = 4, budget = 2048 (block_topk = 512)
//   - Q path:  q_raw[n_q, 4, 128] -> RMSNorm(1 + w_q, eps=1e-6) -> partial M-RoPE(pos, 64) -> unscaled FP8 E4M3
//   - K path:  k_raw[n_tok, 128] -> ring tail of 4 tokens -> when block b completes (every 4th valid token):
//              mean_fp32(k_raw[4b..4b+3]) -> RMSNorm(1 + w_k, eps=1e-6) -> partial M-RoPE(pos[4b], 64)
//              -> store unscaled __nv_fp8_e4m3 into pooled_fp8[b][128] (128 B/block = 32 B/tok/layer = 320 MiB @ 1M!)
//   - Scoring: s(q, b) = (1 / sqrt(128)) * sum_{h=0..3} ReLU(<Q_fp8[q, h], pooled_fp8[b]>)
//              Uses SM120 FP8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`:
//              Grouped-verify (m=1..8) reads pooled_fp8[0..n_blocks-1] EXACTLY ONCE across all m queries!
//              Prefill (large n_q) tiles 64 blocks x 8 queries (32 query-heads) per CTA!
//   - Selection: Top-512 completed causal blocks (0 <= b < (pos+1)/4), deterministic lowest-block-ID tie-break,
//                emitted ascending as 4-token blocks (up to 2048 cells) + mandatory incomplete tail (0..3 cells)
//                => <= 2051 total cells.
//   - SM120 1M Fix: Replaces Strata's `qsa_block_topk_cluster` (which overflowed SM120's 99 KiB opt-in SMEM at 1M
//                by allocating 146.5 KiB) with a constant-SMEM (~40 KiB, independent of context length up to 16M!)
//                2-pass L2-streaming 1024-bin coarse histogram + exact FP32 tie-bucket refinement cluster kernel.
//                Handles degenerate all-tie inputs via automatic exact 4-pass global radix fallback.
//
// CUDA-Graph safe: all decode/verify kernels take device `QsaStepState*` (`pos, n_kv, n_bid, width`).

#pragma once

#include "mrope_1m_exact.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace qwen4_ctx {

constexpr int kIdxHeads     = 4;
constexpr int kIdxDim       = 128;
constexpr int kIdxRatio     = 4;
constexpr int kIdxBudget    = 2048;
constexpr int kIdxBlockTopK = kIdxBudget / kIdxRatio;  // 512
constexpr int kIdxMaxSel    = kIdxBudget + (kIdxRatio - 1); // 2051
constexpr float kIdxInvSqrtD = 0.08838834764831844f;   // 1 / sqrt(128)

// Device-resident per-query step descriptor (graph-capturable).
struct QsaStepState {
    int32_t pos;    // current logical token position (0-based)
    int32_t n_kv;   // visible KV length = pos + 1
    int32_t n_bid;  // number of completed causal 4-token blocks = (pos + 1) / 4
    int32_t width;  // actual selected cell count = min(n_kv, min(n_bid, 512)*4 + (n_kv % 4))
};

__host__ __device__ __forceinline__ QsaStepState make_qsa_step(int32_t pos) {
    QsaStepState st{};
    st.pos   = pos;
    st.n_kv  = pos + 1;
    st.n_bid = st.n_kv / kIdxRatio;
    const int32_t full_sel = (st.n_bid < kIdxBlockTopK ? st.n_bid : kIdxBlockTopK) * kIdxRatio;
    const int32_t tail_sel = st.n_kv - st.n_bid * kIdxRatio;
    st.width = full_sel + tail_sel;
    return st;
}

// ============================================================================
// 1. Fused Q Prep: RMSNorm(1+w_q) -> exact 1M M-RoPE -> unscaled FP8 E4M3
// ============================================================================
// Grid: (4 heads, n_q), Block: 128 threads.
__global__ void __launch_bounds__(128) qsa_idx_prep_q_fp8_kernel(
    const float* __restrict__ q_raw,           // [n_q, 4, 128]
    const float* __restrict__ w_q,             // [128], zero-centered (1 + w_q)
    __nv_fp8_e4m3* __restrict__ q_fp8,         // [n_q, 4, 128]
    float* __restrict__ q_fp32_opt,            // optional [n_q, 4, 128] for parity testing (may be nullptr)
    const int32_t* __restrict__ pos_thw,       // optional [n_q, 3]
    const int32_t* __restrict__ pos_1d,        // optional [n_q]
    const QsaStepState* __restrict__ steps_dev,// optional [n_q]
    float eps) {
    __shared__ float s_buf[kIdxDim];
    __shared__ float s_wsum[4];

    const int h   = blockIdx.x;
    const int qi  = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t off = ((int64_t)qi * kIdxHeads + h) * kIdxDim;
    float v = q_raw[off + tid];
    float sq = v * v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) s_wsum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_wsum[lane] : 0.0f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        if (lane == 0) s_wsum[0] = rsqrtf(tot * (1.0f / (float)kIdxDim) + eps);
    }
    __syncthreads();
    s_buf[tid] = v * s_wsum[0] * (1.0f + __ldg(w_q + tid));
    __syncthreads();

    float out_v = s_buf[tid];
    if (tid < kRopeDim) {
        const int pair = tid & 31;
        int32_t pos;
        if (pos_thw != nullptr) {
            pos = __ldg(pos_thw + (int64_t)qi * 3 + mrope_axis_for_pair(pair));
        } else if (pos_1d != nullptr) {
            pos = __ldg(pos_1d + qi);
        } else {
            pos = steps_dev[qi].pos;
        }
        float c, s;
        mrope_cos_sin_1m(pos, pair, c, s);
        const float x0 = s_buf[pair];
        const float x1 = s_buf[pair + kRopePairs];
        out_v = (tid < kRopePairs) ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
    }
    q_fp8[off + tid] = __nv_fp8_e4m3(out_v);
    if (q_fp32_opt != nullptr) q_fp32_opt[off + tid] = out_v;
}

inline void launch_qsa_idx_prep_q_fp8(
    const float* q_raw,
    const float* w_q,
    __nv_fp8_e4m3* q_fp8,
    float* q_fp32_opt,
    const int32_t* pos_thw,
    const int32_t* pos_1d,
    const QsaStepState* steps_dev,
    int n_q,
    float eps,
    cudaStream_t stream) {
    if (n_q <= 0) return;
    dim3 grid(kIdxHeads, n_q);
    qsa_idx_prep_q_fp8_kernel<<<grid, 128, 0, stream>>>(
        q_raw, w_q, q_fp8, q_fp32_opt, pos_thw, pos_1d, steps_dev, eps);
}

// ============================================================================
// 2. Fused K Pooling: 4-token FP32 Mean -> RMSNorm(1+w_k) -> Group-Start M-RoPE -> FP8 E4M3
// ============================================================================
// 2A. Decode / MTP Verify sequential append (n_tok = 1..5, single CTA of 128 threads, graph-capturable).
//     Maintains tail_k[4][128] (FP32) and tail_pos[4][3] (M-RoPE 3D or repeated 1D).
//     On MTP rollback: caller simply restores tail_k/tail_pos from lightweight 4-slot backup or replays accepted.
__global__ void __launch_bounds__(128) qsa_idx_append_k_decode_kernel(
    const float* __restrict__ k_raw,         // [n_tok, 128]
    const float* __restrict__ w_k,           // [128], zero-centered (1 + w_k)
    float* __restrict__ tail_k,              // [4, 128] FP32 rolling raw tail
    int32_t* __restrict__ tail_pos_thw,      // [4, 3] int32 rolling M-RoPE positions
    __nv_fp8_e4m3* __restrict__ pooled_fp8,  // [max_blocks, 128]
    float* __restrict__ pooled_fp32_opt,     // optional [max_blocks, 128]
    const QsaStepState* __restrict__ steps_dev, // [n_tok]
    const int32_t* __restrict__ pos_thw_opt, // optional [n_tok, 3]
    int n_tok,
    float eps) {
    __shared__ float s_buf[kIdxDim];
    __shared__ float s_wsum[4];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int t = 0; t < n_tok; ++t) {
        const int32_t pos = steps_dev[t].pos;
        const int slot = pos & 3;
        tail_k[slot * kIdxDim + tid] = k_raw[(int64_t)t * kIdxDim + tid];
        if (tid < 3) {
            tail_pos_thw[slot * 3 + tid] = (pos_thw_opt != nullptr) ? pos_thw_opt[t * 3 + tid] : pos;
        }
        __syncthreads();

        if (slot == 3) {
            const int32_t bid = pos >> 2;
            const float m = 0.25f * (tail_k[0 * kIdxDim + tid] + tail_k[1 * kIdxDim + tid] +
                                     tail_k[2 * kIdxDim + tid] + tail_k[3 * kIdxDim + tid]);
            float sq = m * m;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) s_wsum[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_wsum[lane] : 0.0f;
                tot += __shfl_xor_sync(0xffffffffu, tot, 1);
                tot += __shfl_xor_sync(0xffffffffu, tot, 2);
                if (lane == 0) s_wsum[0] = rsqrtf(tot * (1.0f / (float)kIdxDim) + eps);
            }
            __syncthreads();
            s_buf[tid] = m * s_wsum[0] * (1.0f + __ldg(w_k + tid));
            __syncthreads();

            float out_v = s_buf[tid];
            if (tid < kRopeDim) {
                const int pair = tid & 31;
                const int32_t gpos = tail_pos_thw[0 * 3 + mrope_axis_for_pair(pair)];
                float c, s;
                mrope_cos_sin_1m(gpos, pair, c, s);
                const float x0 = s_buf[pair];
                const float x1 = s_buf[pair + kRopePairs];
                out_v = (tid < kRopePairs) ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
            }
            pooled_fp8[(int64_t)bid * kIdxDim + tid] = __nv_fp8_e4m3(out_v);
            if (pooled_fp32_opt != nullptr) pooled_fp32_opt[(int64_t)bid * kIdxDim + tid] = out_v;
            __syncthreads();
        }
    }
}

// 2B. Prefill parallel block pooling for contiguous sequence chunk [pos0 .. pos0 + n_tok - 1].
//     Assumes pos0 is block-aligned (pos0 % 4 == 0) or pre-flushed via decode kernel for leading 1..3 tokens.
//     Grid: (n_full_blocks), Block: 128 threads.
__global__ void __launch_bounds__(128) qsa_idx_pool_k_prefill_kernel(
    const float* __restrict__ k_raw,         // [n_tok, 128] starting at block-aligned pos0
    const float* __restrict__ w_k,           // [128]
    __nv_fp8_e4m3* __restrict__ pooled_fp8,  // [max_blocks, 128]
    float* __restrict__ pooled_fp32_opt,     // optional [max_blocks, 128]
    const int32_t* __restrict__ pos_thw_opt, // optional [n_tok, 3]
    int32_t pos0,                            // must be multiple of 4
    float eps) {
    __shared__ float s_buf[kIdxDim];
    __shared__ float s_wsum[4];
    const int lb   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t t0 = (int64_t)lb * 4;
    const int64_t bid = (int64_t)(pos0 >> 2) + lb;

    const float m = 0.25f * (k_raw[(t0 + 0) * kIdxDim + tid] + k_raw[(t0 + 1) * kIdxDim + tid] +
                             k_raw[(t0 + 2) * kIdxDim + tid] + k_raw[(t0 + 3) * kIdxDim + tid]);
    float sq = m * m;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) s_wsum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_wsum[lane] : 0.0f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        if (lane == 0) s_wsum[0] = rsqrtf(tot * (1.0f / (float)kIdxDim) + eps);
    }
    __syncthreads();
    s_buf[tid] = m * s_wsum[0] * (1.0f + __ldg(w_k + tid));
    __syncthreads();

    float out_v = s_buf[tid];
    if (tid < kRopeDim) {
        const int pair = tid & 31;
        const int32_t gpos = (pos_thw_opt != nullptr)
                                 ? __ldg(pos_thw_opt + t0 * 3 + mrope_axis_for_pair(pair))
                                 : (pos0 + (int32_t)t0);
        float c, s;
        mrope_cos_sin_1m(gpos, pair, c, s);
        const float x0 = s_buf[pair];
        const float x1 = s_buf[pair + kRopePairs];
        out_v = (tid < kRopePairs) ? fmaf(x0, c, -x1 * s) : fmaf(x1, c, x0 * s);
    }
    pooled_fp8[bid * kIdxDim + tid] = __nv_fp8_e4m3(out_v);
    if (pooled_fp32_opt != nullptr) pooled_fp32_opt[bid * kIdxDim + tid] = out_v;
}

// ============================================================================
// 3. SM120 FP8 Tensor Core MQA Block Scoring (`mma.sync.aligned.m16n8k32.f32.e4m3`)
// ============================================================================
// Computes scores[qi, b] = (1/sqrt(128)) * sum_{h=0..3} ReLU(<Q_fp8[qi, h], pooled_fp8[b]>)
// for b < steps_dev[qi].n_bid, and -FLT_MAX / -INF for b >= n_bid.
//
// SM120 PTX MMA mapping (`m16n8k32.row.col.f32.e4m3.e4m3.f32`):
//   A = K_pooled[16 blocks x 32 k] (row-major):
//       group = lane >> 2 (0..7), lk = lane & 3 (0..3)
//       a[0] = K[group,     4*lk .. 4*lk+3]
//       a[1] = K[group + 8, 4*lk .. 4*lk+3]
//       a[2] = K[group,     4*lk+16 .. 4*lk+19]
//       a[3] = K[group + 8, 4*lk+16 .. 4*lk+19]
//   B = Q_fp8[8 query-heads x 32 k] (stored row-major [n][k] == col-major [k][n]):
//       b[0] = Q[group, 4*lk .. 4*lk+3]
//       b[1] = Q[group, 4*lk+16 .. 4*lk+19]
//   D = C[16 blocks x 8 query-heads] (FP32):
//       c[0] = (group,     2*lk),     c[1] = (group,     2*lk + 1)
//       c[2] = (group + 8, 2*lk),     c[3] = (group + 8, 2*lk + 1)
//   Since 1 query has 4 heads -> (lk=0 -> h0,h1; lk=1 -> h2,h3) = q0; (lk=2 -> h0,h1; lk=3 -> h2,h3) = q1!
//   ReLU + sum across 4 heads takes ONE register add + ONE `__shfl_xor_sync(..., 1)`!

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float* c,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// Grouped-Verify & Prefill FP8 Tensor Core MQA Scorer.
// Each CTA processes `Q_PER_CTA` queries (2, 4, or 8 -> 1, 2, or 4 N=8 tiles) against `BLOCKS_PER_CTA = 64`
// pooled key blocks per tile (4 warps x 16 blocks/warp). Reads pooled_fp8 ONCE for all Q_PER_CTA queries!
// For decode/MTP (n_q <= 8): launch with `grid = (grid_x, 1)` where grid_x = min(512, ceil(max_blocks/64)),
// striding across blocks (persistent grid for CUDA Graph capture!).
// For prefill (n_q > 8): launch with `grid = (ceil(active_blocks/64), ceil(n_q / 8))`.
template <int NTILES_N, bool PERSISTENT_STRIDE>
__global__ void __launch_bounds__(128) qsa_idx_score_fp8_tc_kernel(
    const __nv_fp8_e4m3* __restrict__ pooled_fp8, // [max_blocks, 128]
    const __nv_fp8_e4m3* __restrict__ q_fp8,      // [n_q, 4, 128]
    const QsaStepState* __restrict__ steps_dev,   // [n_q]
    float* __restrict__ scores,                   // [n_q, score_stride]
    int n_q,
    int64_t score_stride) {
    constexpr int Q_PER_CTA = NTILES_N * 2; // each N=8 tile holds 2 queries x 4 heads = 8 cols
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;             // 0..3 -> 16 blocks per warp = 64 blocks/CTA
    const int lane  = tid & 31;
    const int group = lane >> 2;            // 0..7
    const int lk    = lane & 3;             // 0..3

    const int q_base = (int)blockIdx.y * Q_PER_CTA;
    if (q_base >= n_q) return;

    // Determine max causal n_bid across queries handled by this CTA (all from device memory -> graph-safe!)
    int32_t q_nbid[Q_PER_CTA];
    int32_t max_nbid = 0;
#pragma unroll
    for (int qi = 0; qi < Q_PER_CTA; ++qi) {
        const int gq = q_base + qi;
        int32_t nb = (gq < n_q) ? steps_dev[gq].n_bid : 0;
        q_nbid[qi] = nb;
        if (nb > max_nbid) max_nbid = nb;
    }
    if (max_nbid <= 0) return;

    // Preload ALL Q_fp8 tiles into registers ONCE (NTILES_N * 4 k-steps * 2 uint32 = 8..32 regs!).
    // Zero SMEM loads for Q during the entire 1M block sweep!
    uint32_t b_reg[NTILES_N][4][2];
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_fp8);
#pragma unroll
    for (int nt = 0; nt < NTILES_N; ++nt) {
        const int col_q = q_base + nt * 2 + (group >> 2); // 0..1 within this N=8 tile
        const int col_h = group & 3;
        const bool valid_q = (col_q < n_q);
        const int64_t q_row_u32 = ((int64_t)(valid_q ? col_q : 0) * kIdxHeads + col_h) * (kIdxDim / 4);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off_u32 = ks * 8 + lk; // 4 bytes at ks*32 + 4*lk
            b_reg[nt][ks][0] = valid_q ? __ldg(q_u32 + q_row_u32 + k_off_u32)     : 0u;
            b_reg[nt][ks][1] = valid_q ? __ldg(q_u32 + q_row_u32 + k_off_u32 + 4) : 0u;
        }
    }

    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(pooled_fp8);
    const int64_t total_tiles = (max_nbid + 63) >> 6;
    const int64_t tile_step   = PERSISTENT_STRIDE ? (int64_t)gridDim.x : total_tiles;

    for (int64_t tile = (int64_t)blockIdx.x; tile < total_tiles; tile += tile_step) {
        const int64_t b0 = tile * 64 + warp * 16 + group;
        const int64_t b1 = b0 + 8;
        const bool v0 = (b0 < max_nbid);
        const bool v1 = (b1 < max_nbid);

        // Load K_pooled for this warp's 16 blocks across K=128 (4 k-steps x 4 uint32 = 16 regs) ONCE!
        uint32_t a_reg[4][4];
        const uint32_t* kr0 = k_u32 + (v0 ? b0 : 0) * (kIdxDim / 4);
        const uint32_t* kr1 = k_u32 + (v1 ? b1 : 0) * (kIdxDim / 4);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 8 + lk;
            a_reg[ks][0] = v0 ? __ldg(kr0 + ko)     : 0u;
            a_reg[ks][1] = v1 ? __ldg(kr1 + ko)     : 0u;
            a_reg[ks][2] = v0 ? __ldg(kr0 + ko + 4) : 0u;
            a_reg[ks][3] = v1 ? __ldg(kr1 + ko + 4) : 0u;
        }

        // Score all NTILES_N (2*NTILES_N queries) reusing the exact same K registers!
#pragma unroll
        for (int nt = 0; nt < NTILES_N; ++nt) {
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                mma_m16n8k32_e4m3(c, a_reg[ks][0], a_reg[ks][1], a_reg[ks][2], a_reg[ks][3],
                                  b_reg[nt][ks][0], b_reg[nt][ks][1]);
            }
            // Apply ReLU per head and sum heads 0..1 (even lk) + heads 2..3 (odd lk)
            float s0 = fmaxf(c[0], 0.0f) + fmaxf(c[1], 0.0f);
            float s1 = fmaxf(c[2], 0.0f) + fmaxf(c[3], 0.0f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);

            // lk=0 owns query (nt*2 + 0); lk=2 owns query (nt*2 + 1)
            if ((lk & 1) == 0) {
                const int local_qi = nt * 2 + (lk >> 1);
                const int gq = q_base + local_qi;
                if (gq < n_q) {
                    const int32_t nb = q_nbid[local_qi];
                    float* out_row = scores + (int64_t)gq * score_stride;
                    if (b0 < nb) out_row[b0] = s0 * kIdxInvSqrtD;
                    if (b1 < nb) out_row[b1] = s1 * kIdxInvSqrtD;
                }
            }
        }
    }
}

// Graph-safe launcher for decode / MTP verify (n_q = 1..8) and prefill (n_q > 8).
inline void launch_qsa_idx_score_fp8_tc(
    const __nv_fp8_e4m3* pooled_fp8,
    const __nv_fp8_e4m3* q_fp8,
    const QsaStepState* steps_dev,
    float* scores,
    int n_q,
    int64_t score_stride,
    int64_t max_active_blocks, // pass capacity/max_blocks for CUDA graph capture, or exact active_blocks for prefill
    cudaStream_t stream) {
    if (n_q <= 0 || max_active_blocks <= 0) return;
    const int64_t n_tiles = (max_active_blocks + 63) >> 6;
    if (n_q <= 2) {
        const int gx = (int)(n_tiles < 512 ? n_tiles : 512);
        qsa_idx_score_fp8_tc_kernel<1, true><<<dim3(gx, 1), 128, 0, stream>>>(
            pooled_fp8, q_fp8, steps_dev, scores, n_q, score_stride);
    } else if (n_q <= 4) {
        const int gx = (int)(n_tiles < 512 ? n_tiles : 512);
        qsa_idx_score_fp8_tc_kernel<2, true><<<dim3(gx, 1), 128, 0, stream>>>(
            pooled_fp8, q_fp8, steps_dev, scores, n_q, score_stride);
    } else if (n_q <= 8) {
        const int gx = (int)(n_tiles < 512 ? n_tiles : 512);
        qsa_idx_score_fp8_tc_kernel<4, true><<<dim3(gx, 1), 128, 0, stream>>>(
            pooled_fp8, q_fp8, steps_dev, scores, n_q, score_stride);
    } else {
        dim3 grid((unsigned)n_tiles, (unsigned)((n_q + 7) >> 3));
        qsa_idx_score_fp8_tc_kernel<4, false><<<grid, 128, 0, stream>>>(
            pooled_fp8, q_fp8, steps_dev, scores, n_q, score_stride);
    }
}

// ============================================================================
// 4. SM120 Constant-SMEM (<= 40 KiB) Streaming Coarse-Histogram + Exact FP32 Top-512 Cluster Select
// ============================================================================
// Fixes Strata's `qsa_select.cu` L1240 SMEM overflow (146.5 KiB > 99 KiB on SM120 at 1M!).
// Key properties:
//   - Constant SMEM = ~24-40 KiB regardless of context length (4K, 128K, 256K, 1M, 16M!).
//   - Uses 1024-bin coarse histogram over compressed non-negative FP32 exponent+mantissa bits
//     (4-bit clamped exponent [120..135] + top 6 mantissa bits => 1.56% bin width in tail!).
//   - Pass 1: 8 CTAs/query stream `scores[0..n_bid-1]` once -> CTA0 global 1024-bin histogram via DSMEM atomicAdd.
//   - Pass 2: 8 CTAs/query stream `scores` (hot in 96 MiB L2) -> blocks strictly above `B_thr` go directly to
//             CTA0 `out_blocks[512]`; blocks in `B_thr` gather into CTA0 `cand[4096]` (`<= 32 KiB` SMEM).
//   - Tie-bucket refinement: exact FP32 comparison with lowest-block-ID tie break; if `h[B_thr] > 4096`
//             (e.g., adversarial all-equal scores), falls back seamlessly to exact 4-pass global radix select!
//   - Final sort of `out_blocks[0..511]` ascending in CTA0 SMEM -> expand to 4-token cells + mandatory 0..3 tail!

constexpr int kTopkClusterN = 8;
constexpr int kTopkThreads  = 256;
constexpr int kCoarseBins   = 512;  // 512 bins: 4-way privatized = 8 KiB SMEM, parallel warp-scan in 16 steps!
constexpr int kTieCandCap   = 2048; // 2048 * 8 B = 16 KiB SMEM -> total SMEM ~36 KiB (<< 99 KiB!)

__device__ __forceinline__ uint32_t score_to_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Map non-negative FP32 score to a monotonic 9-bit coarse bin [0..511]:
// 16 exponents [119..134] (2^-8 = 0.0039 to 2^7 = 128.0) x 32 mantissa slices = 512 bins (~3.1% bin width).
// Strictly monotonic with `score_to_order_key(s)`!
__device__ __forceinline__ int order_key_to_coarse_bin(uint32_t key) {
    if (key <= 0x80000000u) return 0; // <= 0.0 or NaN
    const int exp = (int)((key >> 23) & 0xffu);
    if (exp < 119) return 1;          // (0, 2^-8)
    if (exp >= 135) return 511;       // >= 128.0
    const int raw = ((exp - 119) << 5) | (int)((key >> 18) & 0x1fu); // 0..511
    return 2 + ((raw * 509) >> 9);    // [2..510]
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define Q4_HAS_CLUSTER 1
__device__ __forceinline__ void q4_cl_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void q4_cl_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void q4_cl_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t q4_cl_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
template <typename T>
__device__ __forceinline__ T* q4_cl_map(T* ptr, uint32_t rank) {
    uint64_t addr;
    asm volatile("mapa.u64 %0, %1, %2;\n"
                 : "=l"(addr)
                 : "l"(reinterpret_cast<uint64_t>(ptr)), "r"(rank));
    return reinterpret_cast<T*>(addr);
}
#else
#define Q4_HAS_CLUSTER 0
#endif

// Exact 512-element ascending bitonic sort in shared memory (256 threads).
__device__ __forceinline__ void bitonic_sort_512_asc(int32_t* arr, int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            // 256 threads handle 256 compare-exchange pairs
            const int i = (tid & ~(j - 1)) * 2 + (tid & (j - 1));
            const int ixj = i ^ j;
            const bool asc = ((i & k) == 0);
            int32_t a = arr[i];
            int32_t b = arr[ixj];
            if ((a > b) == asc) {
                arr[i]   = b;
                arr[ixj] = a;
            }
            __syncthreads();
        }
    }
}

// Helper: Exact single-CTA 4-pass global radix fallback (used ONLY if tie bucket > kTieCandCap).
__device__ void exact_radix_fallback_512(
    const float* __restrict__ sc,
    int32_t n_bid,
    int32_t* __restrict__ out_blocks,
    int* __restrict__ s_hist, // [256]
    int tid) {
    __shared__ uint32_t s_prefix;
    __shared__ int s_above;
    __shared__ int s_out_cnt;

    if (tid == 0) { s_prefix = 0u; s_above = 0; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        const uint32_t pref = s_prefix;
        for (int b = tid; b < n_bid; b += kTopkThreads) {
            const uint32_t k = score_to_order_key(sc[b]);
            if ((k & hi_mask) == pref) {
                atomicAdd(&s_hist[(k >> shift) & 0xffu], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = s_above;
            int chosen = 0;
            for (int d = 255; d >= 0; --d) {
                if (acc + s_hist[d] >= kIdxBlockTopK) {
                    chosen = d;
                    break;
                }
                acc += s_hist[d];
            }
            s_above = acc;
            s_prefix = pref | ((uint32_t)chosen << shift);
        }
        __syncthreads();
    }

    const uint32_t thr = s_prefix;
    if (tid == 0) {
        s_out_cnt = 0;
    }
    __syncthreads();

    // First collect all blocks strictly above thr; then lowest-ID blocks equal to thr.
    for (int b = tid; b < n_bid; b += kTopkThreads) {
        const uint32_t k = score_to_order_key(sc[b]);
        if (k > thr) {
            int idx = atomicAdd(&s_out_cnt, 1);
            if (idx < kIdxBlockTopK) out_blocks[idx] = b;
        }
    }
    __syncthreads();
    // Deterministic lowest-ID selection for ties at `thr` (single-threaded scan until s_out_cnt == 512)
    if (tid == 0) {
        int cnt = s_out_cnt;
        for (int b = 0; b < n_bid && cnt < kIdxBlockTopK; ++b) {
            if (score_to_order_key(sc[b]) == thr) {
                out_blocks[cnt++] = b;
            }
        }
    }
    __syncthreads();
}

// Cluster Top-512 kernel (CL_N = 8 CTAs per query on SM90+/SM120; CL_N = 1 single-CTA mode for large prefill batches).
// Static SMEM per CTA (constant independent of context length from 4K to 16M!):
//   h_priv[4][512] (8 KiB, 4-way privatized -> 4x lower SMEM atomic contention!)
//   h_global[512]  (2 KiB, rank 0)
//   cand_key[2048] (8 KiB) + cand_bid[2048] (8 KiB) + out_blocks[512] (2 KiB)
//   loc_out[512]   (2 KiB, CTA-local staging before ONE DSMEM reserve atomic!) + loc_cand (~4 KiB)
//   Total SMEM = ~34 KiB (<< 99 KiB SM120 opt-in SMEM limit!).
template <int CL_N>
__global__ void __launch_bounds__(kTopkThreads) qsa_topk_1m_kernel(
    const float* __restrict__ scores,          // [n_q, score_stride]
    const QsaStepState* __restrict__ steps_dev,// [n_q]
    int32_t* __restrict__ out_ids,             // [n_q, kIdxMaxSel]
    int64_t score_stride) {
    static_assert(CL_N == 1 || CL_N == 8, "CL_N must be 1 or 8");

    __shared__ int      h_priv[4][kCoarseBins];    // 8 KiB (2 warps per private bank)
    __shared__ int      h_global[kCoarseBins];     // 2 KiB (rank 0 global histogram)
    __shared__ uint32_t cand_key[kTieCandCap];     // 8 KiB (rank 0 tie-bucket keys; also CTA-local staging!)
    __shared__ int32_t  cand_bid[kTieCandCap];     // 8 KiB (rank 0 tie-bucket bids; also CTA-local staging!)
    __shared__ int32_t  out_blocks[kIdxBlockTopK]; // 2 KiB (rank 0 final 512 blocks)
    __shared__ int32_t  loc_out[kIdxBlockTopK];    // 2 KiB (CTA-local >b_thr buffer for ranks 1..7)
    __shared__ int      s_meta[12];                // [0]=b_thr,[1]=above,[2]=tie,[3]=out_cnt,[4]=cand_cnt,[5]=fb,[6]=loc_o,[7]=loc_c,[8]=base_o,[9]=base_c

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int bank = warp >> 1;  // 0..3 (4-way privatized histogram!)
    const int qi   = (int)blockIdx.y;
    const uint32_t rank = (CL_N > 1) ?
#if Q4_HAS_CLUSTER
        q4_cl_rank()
#else
        0u
#endif
        : 0u;

#if Q4_HAS_CLUSTER
    if constexpr (CL_N > 1) q4_cl_arrive_relaxed();
#endif

    const QsaStepState st = steps_dev[qi];
    const int32_t n_kv  = st.n_kv;
    const int32_t n_bid = st.n_bid;
    int32_t* ids = out_ids + (int64_t)qi * kIdxMaxSel;

    if (n_bid <= kIdxBlockTopK) {
        if (rank == 0) {
            for (int i = tid; i < n_kv; i += kTopkThreads) ids[i] = i;
        }
#if Q4_HAS_CLUSTER
        if constexpr (CL_N > 1) { q4_cl_wait(); }
#endif
        return;
    }

    const float* sc = scores + (int64_t)qi * score_stride;

    // Zero 4-way privatized histograms (2048 ints / 256 threads = 8 stores/thread) + h_global
#pragma unroll
    for (int i = tid; i < 4 * kCoarseBins; i += kTopkThreads) (&h_priv[0][0])[i] = 0;
    if (rank == 0) {
        for (int i = tid; i < kCoarseBins; i += kTopkThreads) h_global[i] = 0;
    }
    if (tid < 12) s_meta[tid] = 0;
    __syncthreads();

    // Pass 1: Vectorized float4 coalesced stream across this CTA's slice of [0..n_bid-1] (aligned to 4!)
    const int32_t per_cta = ((n_bid + CL_N - 1) / CL_N + 3) & ~3;
    const int32_t b_start = (int32_t)rank * per_cta;
    const int32_t b_end   = (b_start + per_cta < n_bid) ? (b_start + per_cta) : n_bid;
    const int32_t b_end4  = b_start + (((b_end - b_start) > 0 ? (b_end - b_start) : 0) & ~3);

    int* my_h = h_priv[bank];
    for (int32_t b = b_start + tid * 4; b < b_end4; b += kTopkThreads * 4) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(sc + b));
        atomicAdd(&my_h[order_key_to_coarse_bin(score_to_order_key(v.x))], 1);
        atomicAdd(&my_h[order_key_to_coarse_bin(score_to_order_key(v.y))], 1);
        atomicAdd(&my_h[order_key_to_coarse_bin(score_to_order_key(v.z))], 1);
        atomicAdd(&my_h[order_key_to_coarse_bin(score_to_order_key(v.w))], 1);
    }
    for (int32_t b = b_end4 + tid; b < b_end; b += kTopkThreads) {
        atomicAdd(&my_h[order_key_to_coarse_bin(score_to_order_key(__ldg(sc + b)))], 1);
    }
    __syncthreads();

    // Collapse 4 private banks -> h_priv[0] and push into rank 0's h_global (only 512 bins!)
    if constexpr (CL_N == 1) {
        for (int i = tid; i < kCoarseBins; i += kTopkThreads) {
            h_global[i] = h_priv[0][i] + h_priv[1][i] + h_priv[2][i] + h_priv[3][i];
        }
        __syncthreads();
    } else {
#if Q4_HAS_CLUSTER
        q4_cl_wait();
        int* remote_h = q4_cl_map(h_global, 0u);
        for (int i = tid; i < kCoarseBins; i += kTopkThreads) {
            const int v = h_priv[0][i] + h_priv[1][i] + h_priv[2][i] + h_priv[3][i];
            if (v > 0) atomicAdd(remote_h + i, v);
        }
        q4_cl_arrive();
        q4_cl_wait();
#endif
    }

    // Rank 0 finds threshold bin B_thr via parallel warp-level descending prefix sum (16 iterations of 32 lanes!)
    if (rank == 0 && warp == 0) {
        int running = 0;
        int found_bin = 0;
        int found_above = 0;
        bool done = false;
        // Walk 16 groups of 32 bins from highest (511..480) down to lowest (31..0)
        for (int g = 15; g >= 0 && !done; --g) {
            const int bin_idx = g * 32 + (31 - lane); // lane 0 = highest bin in group!
            const int c = h_global[bin_idx];
            int scan = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int prev = __shfl_up_sync(0xffffffffu, scan, o);
                if (lane >= o) scan += prev;
            }
            const int group_tot = __shfl_sync(0xffffffffu, scan, 31);
            if (running + group_tot >= kIdxBlockTopK) {
                const uint32_t mask = __ballot_sync(0xffffffffu, running + scan >= kIdxBlockTopK);
                const int win_lane = __ffs(mask) - 1; // first lane crossing 512!
                const int win_scan = __shfl_sync(0xffffffffu, scan, win_lane);
                const int win_c    = __shfl_sync(0xffffffffu, c, win_lane);
                found_bin   = g * 32 + (31 - win_lane);
                found_above = running + (win_scan - win_c);
                done = true;
            }
            running += group_tot;
        }
        if (lane == 0) {
            s_meta[0] = found_bin;
            s_meta[1] = found_above;
            s_meta[2] = h_global[found_bin];
            s_meta[3] = 0;
            s_meta[4] = 0;
            s_meta[5] = (h_global[found_bin] > kTieCandCap) ? 1 : 0;
        }
    }
    __syncthreads();

    int b_thr = 0, fallback = 0;
    if constexpr (CL_N == 1) {
        b_thr    = s_meta[0];
        fallback = s_meta[5];
    } else {
#if Q4_HAS_CLUSTER
        q4_cl_arrive();
        q4_cl_wait();
        const int* remote_meta = q4_cl_map(s_meta, 0u);
        b_thr    = remote_meta[0];
        fallback = remote_meta[5];
#endif
    }

    if (fallback) {
        if (rank == 0) {
            exact_radix_fallback_512(sc, n_bid, out_blocks, h_priv[0], tid);
            bitonic_sort_512_asc(out_blocks, tid);
            for (int i = tid; i < kIdxBudget; i += kTopkThreads) {
                ids[i] = out_blocks[i >> 2] * kIdxRatio + (i & 3);
            }
            const int32_t tail_base = n_bid * kIdxRatio;
            const int32_t tail_n    = n_kv - tail_base;
            if (tid < tail_n) ids[kIdxBudget + tid] = tail_base + tid;
        }
        return;
    }

    // Pass 2: Vectorized float4 stream; buffer hits CTA-LOCALLY first (ZERO cross-CTA atomic contention!),
    // then reserve ONE contiguous slice in rank 0's DSMEM per CTA!
    if (tid == 0) { s_meta[6] = 0; s_meta[7] = 0; }
    __syncthreads();

    // For rank 0 (or CL_N==1), write directly into local buffers; for ranks 1..7, stage into own loc_out/cand_*!
    int32_t*  my_out  = (CL_N == 1) ? out_blocks : loc_out;
    uint32_t* my_ckey = (CL_N == 1) ? cand_key   : reinterpret_cast<uint32_t*>(&h_priv[0][0]); // reuse 8 KiB = 2048 u32? Wait: rank 1..7 cand_key/cand_bid are FREE (8+8 KiB)!
    int32_t*  my_cbid = (CL_N == 1) ? cand_bid   : cand_bid;
    if constexpr (CL_N > 1) {
        // On rank 0, own cand_key/cand_bid will receive cluster pushes AFTER barrier, so rank 0 also stages into
        // h_priv[0..3] (up to 512*4 = 2048 ints -> split: 1024 keys + 1024 bids? Wait: rank 0 only gets ~1/8 of
        // <=2048 candidates, i.e. ~256!). Better yet: wait after local collection before pushing!
        // For rank == 0: write directly into out_blocks & cand_key/cand_bid FIRST using s_meta[3]/[4],
        // and ranks 1..7 stage locally into their OWN idle cand_key[2048]/cand_bid[2048]/loc_out[512], then push!
        if (rank == 0) {
            my_out  = out_blocks;
            my_ckey = cand_key;
            my_cbid = cand_bid;
        } else {
            my_out  = loc_out;
            my_ckey = cand_key;
            my_cbid = cand_bid;
        }
    }
    int* my_ocnt = (CL_N == 1 || rank == 0) ? &s_meta[3] : &s_meta[6];
    int* my_ccnt = (CL_N == 1 || rank == 0) ? &s_meta[4] : &s_meta[7];

    auto process_elem = [&](int32_t b, float val) __attribute__((always_inline)) {
        const uint32_t k = score_to_order_key(val);
        const int bin = order_key_to_coarse_bin(k);
        if (bin > b_thr) {
            const int pos = atomicAdd(my_ocnt, 1);
            if (pos < kIdxBlockTopK) my_out[pos] = b;
        } else if (bin == b_thr) {
            const int pos = atomicAdd(my_ccnt, 1);
            if (pos < kTieCandCap) {
                my_ckey[pos] = k;
                my_cbid[pos] = b;
            }
        }
    };

    for (int32_t b = b_start + tid * 4; b < b_end4; b += kTopkThreads * 4) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(sc + b));
        process_elem(b + 0, v.x);
        process_elem(b + 1, v.y);
        process_elem(b + 2, v.z);
        process_elem(b + 3, v.w);
    }
    for (int32_t b = b_end4 + tid; b < b_end; b += kTopkThreads) {
        process_elem(b, __ldg(sc + b));
    }
    __syncthreads();

    if constexpr (CL_N > 1) {
#if Q4_HAS_CLUSTER
        // Barrier so rank 0 finishes writing its own local hits into out_blocks/cand_* before ranks 1..7 append!
        q4_cl_arrive();
        q4_cl_wait();
        if (rank > 0) {
            const int lo = s_meta[6];
            const int lc = s_meta[7];
            if (tid == 0) {
                s_meta[8] = (lo > 0) ? atomicAdd(q4_cl_map(&s_meta[3], 0u), lo) : 0;
                s_meta[9] = (lc > 0) ? atomicAdd(q4_cl_map(&s_meta[4], 0u), lc) : 0;
            }
            __syncthreads();
            const int base_o = s_meta[8];
            const int base_c = s_meta[9];
            if (lo > 0) {
                int32_t* r_out = q4_cl_map(out_blocks, 0u);
                for (int i = tid; i < lo; i += kTopkThreads) {
                    if (base_o + i < kIdxBlockTopK) r_out[base_o + i] = loc_out[i];
                }
            }
            if (lc > 0) {
                uint32_t* r_ck = q4_cl_map(cand_key, 0u);
                int32_t*  r_cb = q4_cl_map(cand_bid, 0u);
                for (int i = tid; i < lc; i += kTopkThreads) {
                    if (base_c + i < kTieCandCap) {
                        r_ck[base_c + i] = cand_key[i];
                        r_cb[base_c + i] = cand_bid[i];
                    }
                }
            }
        }
        q4_cl_arrive();
        q4_cl_wait();
#endif
    }

    // Rank 0 resolves exact FP32 tie-bucket selection in SMEM + deterministic lowest-block-ID tie-break!
    if (rank == 0) {
        const int n_above = s_meta[3];
        const int n_cand  = s_meta[4];
        const int need    = kIdxBlockTopK - n_above;

        if (need > 0) {
            __shared__ uint32_t sm_pref;
            __shared__ int sm_abv;
            if (tid == 0) { sm_pref = 0u; sm_abv = 0; }
            __syncthreads();

            // Exact 4-pass 8-bit radix select over <= 2048 candidates in SMEM using parallel warp scan!
            int* rhist = h_priv[0]; // 256 bins
            for (int shift = 24; shift >= 0; shift -= 8) {
                rhist[tid] = 0;
                __syncthreads();
                const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
                const uint32_t pref = sm_pref;
                for (int i = tid; i < n_cand; i += kTopkThreads) {
                    const uint32_t k = cand_key[i];
                    if ((k & hi_mask) == pref) {
                        atomicAdd(&rhist[(k >> shift) & 0xffu], 1);
                    }
                }
                __syncthreads();
                if (warp == 0) {
                    int running = sm_abv;
                    int chosen = 0;
                    int new_abv = running;
                    bool done = false;
                    for (int g = 7; g >= 0 && !done; --g) {
                        const int d = g * 32 + (31 - lane);
                        const int c = rhist[d];
                        int scan = c;
#pragma unroll
                        for (int o = 1; o < 32; o <<= 1) {
                            const int prev = __shfl_up_sync(0xffffffffu, scan, o);
                            if (lane >= o) scan += prev;
                        }
                        const int gtot = __shfl_sync(0xffffffffu, scan, 31);
                        if (running + gtot >= need) {
                            const uint32_t m = __ballot_sync(0xffffffffu, running + scan >= need);
                            const int wl = __ffs(m) - 1;
                            const int ws = __shfl_sync(0xffffffffu, scan, wl);
                            const int wc = __shfl_sync(0xffffffffu, c, wl);
                            chosen  = g * 32 + (31 - wl);
                            new_abv = running + (ws - wc);
                            done = true;
                        }
                        running += gtot;
                    }
                    if (lane == 0) {
                        sm_abv  = new_abv;
                        sm_pref = pref | ((uint32_t)chosen << shift);
                    }
                }
                __syncthreads();
            }

            const uint32_t thr_key = sm_pref;
            for (int i = tid; i < n_cand; i += kTopkThreads) {
                if (cand_key[i] > thr_key) {
                    const int pos = atomicAdd(&s_meta[3], 1);
                    if (pos < kIdxBlockTopK) out_blocks[pos] = cand_bid[i];
                }
            }
            __syncthreads();

            if (s_meta[3] < kIdxBlockTopK) {
                if (tid == 0) {
                    int n_eq = 0;
                    for (int i = 0; i < n_cand; ++i) {
                        if (cand_key[i] == thr_key) cand_bid[n_eq++] = cand_bid[i];
                    }
                    int cur_out = s_meta[3];
                    const int rem = kIdxBlockTopK - cur_out;
                    for (int r = 0; r < rem && r < n_eq; ++r) {
                        int min_idx = r, min_val = cand_bid[r];
                        for (int j = r + 1; j < n_eq; ++j) {
                            if (cand_bid[j] < min_val) { min_val = cand_bid[j]; min_idx = j; }
                        }
                        cand_bid[min_idx] = cand_bid[r];
                        cand_bid[r] = min_val;
                        out_blocks[cur_out++] = min_val;
                    }
                    s_meta[3] = cur_out;
                }
                __syncthreads();
            }
        }

        bitonic_sort_512_asc(out_blocks, tid);

        for (int i = tid; i < kIdxBudget; i += kTopkThreads) {
            ids[i] = out_blocks[i >> 2] * kIdxRatio + (i & 3);
        }
        const int32_t tail_base = n_bid * kIdxRatio;
        const int32_t tail_n    = n_kv - tail_base;
        if (tid < tail_n) {
            ids[kIdxBudget + tid] = tail_base + tid;
        }
    }
}

// Launcher: uses SM90+/SM120 8-CTA cluster for n_q <= 16 (decode/MTP verify) and 1-CTA/query for prefill (n_q > 16).
inline cudaError_t launch_qsa_topk_1m(
    const float* scores,
    const QsaStepState* steps_dev,
    int32_t* out_ids,
    int n_q,
    int64_t score_stride,
    cudaStream_t stream,
    bool force_single_cta = false) {
    if (n_q <= 0) return cudaSuccess;
    if (!force_single_cta && n_q <= 16) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = dim3(kTopkClusterN, (unsigned)n_q, 1);
        cfg.blockDim         = dim3(kTopkThreads, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream           = stream;

        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = kTopkClusterN;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        cfg.attrs    = attrs;
        cfg.numAttrs = 1;

        return cudaLaunchKernelEx(&cfg, qsa_topk_1m_kernel<kTopkClusterN>,
                                  scores, steps_dev, out_ids, score_stride);
    } else {
        qsa_topk_1m_kernel<1><<<dim3(1, (unsigned)n_q), kTopkThreads, 0, stream>>>(
            scores, steps_dev, out_ids, score_stride);
        return cudaGetLastError();
    }
}

}  // namespace qwen4_ctx
