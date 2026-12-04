// qsa_nvfp4_attn_g8.cuh - Qwen4-35B-A3B Native QAT NVFP4 KV Cache + Generalized G=8 Sparse Attention
//                         (Decode, m=2..5 MTP Causal Verify, and Tensor Core Prefill + Fused Sigmoid Gate).
//
// Exact specification (Qwen/Qwen4-35B-A3B, vLLM Qwen4-35B-A3B.yaml & nvfp4_kv_cache_kernels.cu):
//   - QSA Attention Geometry: N_HEAD = 16, N_KV = 2 (G = 8), HEAD_DIM = 256, n_rot = 64, PAGE_SIZE = 4 (=1 idx block)
//   - Native QAT NVFP4 KV Layout (`KvMode::NVFP4`, 576 B/token/layer = 5.625 GiB for 10 layers @ 1M!):
//       Per (page, kv_head, slot in 0..3):
//         data:  uint8_t[128]        (256 packed FP4 E2M1 nibbles: low nibble = even dim, high nibble = odd dim)
//         scale: __nv_fp8_e4m3[16]   (1 dynamic FP8 E4M3 scale per 16 dims, selected via 4/6 minimum-MSE search!)
//       Native SM120 PTX: `cvt.rn.satfinite.e2m1x2.f32` (store) and `cvt.rn.f16x2.e2m1x2` (dequant-in-registers).
//       Zero Hadamard transform overhead on Q/K/V/O!
//   - Optional Modes (same paged API, compile-time dispatch):
//       - `KvMode::K8V4` (816 B/token/layer): INT8-g64 K (256 B + 8 B fp16 scales) + NVFP4 V (144 B)
//       - `KvMode::FP8`  (1056 B/token/layer): FP8-E4M3 K & V with FP16 per-64 scale (or unscaled)
//       - `KvMode::FP16` (2048 B/token/layer): Reference lossless FP16 K & V
//   - MTP Rollback Support:
//       KV append writes purely positionally at `page_table[(pos0 + t) >> 2]`, slot `(pos0 + t) & 3`.
//       Rolling back rejected draft tokens only decrements `pos_dev`; no KV invalidation or copy required.
//   - Generalized G = 8 Attention:
//       - Decode & MTP verify (`n_q = 1..5`): Split-K over `<= 2,051` selected cells (`SPLIT=64`, 8 warps = 1 warp
//         per query head sharing one K/V SMEM load!) + fused log-sum-exp merge & `sigmoid(gate)` output gate.
//       - Prefill (`n_q >= 8`): SM120 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` online-softmax
//         kernel (zero split-K scratch!), generalized for `G = 8` (eliminates Strata's `G=12` silent fallback!),
//         dequantizing NVFP4/K8V4/FP8/FP16 directly in registers + fused `sigmoid(gate)`.
//
// CUDA-Graph safe: decode/verify kernels read `steps_dev[qi].pos` and `steps_dev[qi].width` from device memory.

#pragma once

#include "mrope_1m_exact.cuh"
#include "qsa_indexer_fp8_sm120.cuh"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace qwen4_ctx {

constexpr int kQsaHeadQ    = 16;
constexpr int kQsaHeadKV   = 2;
constexpr int kQsaG        = kQsaHeadQ / kQsaHeadKV; // 8
constexpr int kQsaHeadDim  = 256;
constexpr int kQsaPageSize = 4;
constexpr int kFp4Blk      = 16;
constexpr int kFp4BlocksPerHead = kQsaHeadDim / kFp4Blk; // 16
constexpr int kFp4BytesPerHead  = kQsaHeadDim / 2;       // 128
constexpr int kQ8Group          = 64;
constexpr int kQ8ScalesPerHead  = kQsaHeadDim / kQ8Group; // 4
constexpr float kQsaAttnScale   = 0.0625f;                // 1 / sqrt(256)

enum class KvMode : int {
    NVFP4 = 0, // 576 B/tok/layer (Primary QAT-trained format)
    K8V4  = 1, // 816 B/tok/layer (INT8-g64 K + NVFP4 V)
    FP8   = 2, // 1056 B/tok/layer (FP8-E4M3 + FP16/64 scale)
    FP16  = 3, // 2048 B/tok/layer (Reference FP16)
};

// Paged KV Pool Descriptor (all pointers device-resident; unused pointers may be nullptr).
// Physical index for cell `c` and kv_head `g`:
//   page = page_table[c >> 2],  slot = c & 3,  row = ((int64_t)page * kQsaHeadKV + g) * kQsaPageSize + slot.
struct QsaKvPool {
    // NVFP4 (and V side of K8V4)
    uint8_t*       k_fp4 = nullptr; // [num_pages, 2, 4, 128]
    uint8_t*       v_fp4 = nullptr; // [num_pages, 2, 4, 128]
    __nv_fp8_e4m3* k_sf  = nullptr; // [num_pages, 2, 4, 16]
    __nv_fp8_e4m3* v_sf  = nullptr; // [num_pages, 2, 4, 16]

    // K8V4 (K side) / FP8
    int8_t*        k_i8  = nullptr; // [num_pages, 2, 4, 256]
    __nv_fp8_e4m3* k_fp8 = nullptr; // [num_pages, 2, 4, 256]
    __nv_fp8_e4m3* v_fp8 = nullptr; // [num_pages, 2, 4, 256]
    __half*        k_s64 = nullptr; // [num_pages, 2, 4, 4]
    __half*        v_s64 = nullptr; // [num_pages, 2, 4, 4]

    // FP16 reference
    __half*        k_f16 = nullptr; // [num_pages, 2, 4, 256]
    __half*        v_f16 = nullptr; // [num_pages, 2, 4, 256]

    const int32_t* page_table = nullptr; // [max_pages], logical block -> physical page
};

// ============================================================================
// 1. Native SM120 NVFP4 4/6 Quantizer & Register Dequantizer Primitives
// ============================================================================

__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float a, float b) {
    float2 v = make_float2(a, b);
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest));
}

__device__ __forceinline__ __half2 cvt_e2m1x2_to_f16x2(uint8_t packed) {
    __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    return *reinterpret_cast<__half2*>(&raw);
}

// Quantize 16 floats into 8 packed FP4 E2M1 bytes + 1 FP8 E4M3 scale using dynamic 4/6 minimum-MSE search.
// Matches vLLM `nvfp4_kv_cache_kernels.cu::cvt_warp_fp16_to_fp4_4over6` with native SM120 PTX instructions.
__device__ __forceinline__ void quantize_block16_nvfp4_4over6(
    const float x[16],
    uint8_t out_bytes[8],
    __nv_fp8_e4m3& out_sf) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(x[i]));

    if (amax == 0.0f) {
        out_sf = __nv_fp8_e4m3(0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) out_bytes[i] = 0u;
        return;
    }

    // Candidate scales: denominator 6.0 (full E2M1 dynamic range) vs 4.0 (finer precision on dense core)
    __nv_fp8_e4m3 sf6 = __nv_fp8_e4m3(amax * (1.0f / 6.0f));
    __nv_fp8_e4m3 sf4 = __nv_fp8_e4m3(amax * (1.0f / 4.0f));
    const float s6 = (float)sf6;
    const float s4 = (float)sf4;
    const float inv6 = (s6 > 0.0f) ? (1.0f / s6) : 0.0f;
    const float inv4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;

    uint8_t pk6[8], pk4[8];
    float err6 = 0.0f, err4 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x0 = x[2 * i];
        const float x1 = x[2 * i + 1];

        pk6[i] = cvt_f32x2_to_e2m1x2(x0 * inv6, x1 * inv6);
        const __half2 d6 = cvt_e2m1x2_to_f16x2(pk6[i]);
        const float r6_0 = __low2float(d6) * s6 - x0;
        const float r6_1 = __high2float(d6) * s6 - x1;
        err6 = fmaf(r6_0, r6_0, fmaf(r6_1, r6_1, err6));

        pk4[i] = cvt_f32x2_to_e2m1x2(x0 * inv4, x1 * inv4);
        const __half2 d4 = cvt_e2m1x2_to_f16x2(pk4[i]);
        const float r4_0 = __low2float(d4) * s4 - x0;
        const float r4_1 = __high2float(d4) * s4 - x1;
        err4 = fmaf(r4_0, r4_0, fmaf(r4_1, r4_1, err4));
    }

    const bool use4 = (s4 > 0.0f) && (err4 < err6);
    out_sf = use4 ? sf4 : sf6;
#pragma unroll
    for (int i = 0; i < 8; ++i) out_bytes[i] = use4 ? pk4[i] : pk6[i];
}

// ============================================================================
// 2. Fused K-Norm + Exact 1M M-RoPE + Quantized Paged KV Append (NVFP4 / K8V4 / FP8 / FP16)
// ============================================================================
// Accepts raw `k_in [n_tok, 2, 256]` (pre-norm or post-norm controlled by `APPLY_KNORM_ROPE`)
// and `v_in [n_tok, 2, 256]`.
// Grid: (2 kv_heads, n_tok), Block: 128 threads.
// CUDA-Graph safe: reads position from `steps_dev[t].pos` (or `pos_base_dev[0] + t` / `pos_1d[t]`).
template <KvMode MODE, bool APPLY_KNORM_ROPE = true>
__global__ void __launch_bounds__(128) qsa_kv_append_kernel(
    const float* __restrict__ k_in,          // [n_tok, 2, 256]
    const float* __restrict__ v_in,          // [n_tok, 2, 256]
    const float* __restrict__ k_norm_w,      // [256] zero-centered (1 + w) if APPLY_KNORM_ROPE
    QsaKvPool pool,
    const QsaStepState* __restrict__ steps_dev, // optional [n_tok]
    const int32_t* __restrict__ pos_thw,     // optional [n_tok, 3]
    const int32_t* __restrict__ pos_1d,      // optional [n_tok]
    int32_t pos0_static,                     // used if steps_dev==nullptr && pos_1d==nullptr
    float eps) {
    __shared__ float sk[kQsaHeadDim];
    __shared__ float sv[kQsaHeadDim];
    __shared__ float s_wsum[4];

    const int g    = blockIdx.x; // 0..1
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t pos = (steps_dev != nullptr) ? steps_dev[tok].pos
                      : (pos_1d != nullptr)    ? __ldg(pos_1d + tok)
                                               : (pos0_static + tok);

    const int64_t in_off = ((int64_t)tok * kQsaHeadKV + g) * kQsaHeadDim;
    float k0 = k_in[in_off + tid];
    float k1 = k_in[in_off + tid + 128];
    sv[tid]       = v_in[in_off + tid];
    sv[tid + 128] = v_in[in_off + tid + 128];

    if constexpr (APPLY_KNORM_ROPE) {
        float sq = k0 * k0 + k1 * k1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) s_wsum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_wsum[lane] : 0.0f;
            tot += __shfl_xor_sync(0xffffffffu, tot, 1);
            tot += __shfl_xor_sync(0xffffffffu, tot, 2);
            if (lane == 0) s_wsum[0] = rsqrtf(tot * (1.0f / (float)kQsaHeadDim) + eps);
        }
        __syncthreads();
        const float inv_rms = s_wsum[0];
        sk[tid]       = k0 * inv_rms * (1.0f + __ldg(k_norm_w + tid));
        sk[tid + 128] = k1 * inv_rms * (1.0f + __ldg(k_norm_w + tid + 128));
        __syncthreads();

        if (tid < kRopePairs) {
            const int32_t rpos = (pos_thw != nullptr)
                                     ? __ldg(pos_thw + (int64_t)tok * 3 + mrope_axis_for_pair(tid))
                                     : pos;
            float c, s;
            mrope_cos_sin_1m(rpos, tid, c, s);
            const float x0 = sk[tid];
            const float x1 = sk[tid + kRopePairs];
            sk[tid]              = fmaf(x0, c, -x1 * s);
            sk[tid + kRopePairs] = fmaf(x1, c,  x0 * s);
        }
    } else {
        sk[tid]       = k0;
        sk[tid + 128] = k1;
    }
    __syncthreads();

    // Physical paged row index
    const int32_t page = __ldg(pool.page_table + (pos >> 2));
    const int32_t slot = pos & 3;
    const int64_t row  = ((int64_t)page * kQsaHeadKV + g) * kQsaPageSize + slot;

    if constexpr (MODE == KvMode::NVFP4) {
        // Threads 0..15 quantize the 16 K micro-blocks; threads 16..31 quantize the 16 V micro-blocks!
        if (tid < 32) {
            const bool is_v = (tid >= 16);
            const int blk   = tid & 15;
            const float* src = (is_v ? sv : sk) + blk * kFp4Blk;
            float x[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = src[i];
            uint8_t pk[8];
            __nv_fp8_e4m3 sf;
            quantize_block16_nvfp4_4over6(x, pk, sf);
            uint8_t*       dst_d = (is_v ? pool.v_fp4 : pool.k_fp4) + row * kFp4BytesPerHead + blk * 8;
            __nv_fp8_e4m3* dst_s = (is_v ? pool.v_sf  : pool.k_sf)  + row * kFp4BlocksPerHead + blk;
            *reinterpret_cast<uint2*>(dst_d) = *reinterpret_cast<uint2*>(pk);
            *dst_s = sf;
        }
    } else if constexpr (MODE == KvMode::K8V4) {
        // K: 4 groups of 64 (1 warp per group -> 4 warps = 128 threads, 2 elems/lane)
        const int grp = warp; // 0..3
        const int d0  = grp * 64 + lane;
        const int d1  = d0 + 32;
        float ak = fmaxf(fabsf(sk[d0]), fabsf(sk[d1]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
        const __half sh = __float2half_rn(ak * (1.0f / 127.0f));
        const float  sf = __half2float(sh);
        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        int8_t* kd = pool.k_i8 + row * kQsaHeadDim;
        kd[d0] = (int8_t)max(-127, min(127, __float2int_rn(sk[d0] * inv)));
        kd[d1] = (int8_t)max(-127, min(127, __float2int_rn(sk[d1] * inv)));
        if (lane == 0) pool.k_s64[row * kQ8ScalesPerHead + grp] = sh;

        // V: NVFP4 in threads 0..15
        if (tid < 16) {
            const float* src = sv + tid * kFp4Blk;
            float x[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = src[i];
            uint8_t pk[8];
            __nv_fp8_e4m3 vsf;
            quantize_block16_nvfp4_4over6(x, pk, vsf);
            *reinterpret_cast<uint2*>(pool.v_fp4 + row * kFp4BytesPerHead + tid * 8) = *reinterpret_cast<uint2*>(pk);
            pool.v_sf[row * kFp4BlocksPerHead + tid] = vsf;
        }
    } else if constexpr (MODE == KvMode::FP8) {
        const int grp = warp;
        const int d0  = grp * 64 + lane;
        const int d1  = d0 + 32;
        float ak = fmaxf(fabsf(sk[d0]), fabsf(sk[d1]));
        float av = fmaxf(fabsf(sv[d0]), fabsf(sv[d1]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
            av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
        }
        const __half shk = __float2half_rn(ak * (1.0f / 448.0f));
        const __half shv = __float2half_rn(av * (1.0f / 448.0f));
        const float sfk = __half2float(shk), sfv = __half2float(shv);
        const float invk = (sfk > 0.0f) ? (1.0f / sfk) : 0.0f;
        const float invv = (sfv > 0.0f) ? (1.0f / sfv) : 0.0f;
        pool.k_fp8[row * kQsaHeadDim + d0] = __nv_fp8_e4m3(sk[d0] * invk);
        pool.k_fp8[row * kQsaHeadDim + d1] = __nv_fp8_e4m3(sk[d1] * invk);
        pool.v_fp8[row * kQsaHeadDim + d0] = __nv_fp8_e4m3(sv[d0] * invv);
        pool.v_fp8[row * kQsaHeadDim + d1] = __nv_fp8_e4m3(sv[d1] * invv);
        if (lane == 0) {
            pool.k_s64[row * kQ8ScalesPerHead + grp] = shk;
            pool.v_s64[row * kQ8ScalesPerHead + grp] = shv;
        }
    } else { // FP16
        __half* kd = pool.k_f16 + row * kQsaHeadDim;
        __half* vd = pool.v_f16 + row * kQsaHeadDim;
        kd[tid]       = __float2half_rn(sk[tid]);
        kd[tid + 128] = __float2half_rn(sk[tid + 128]);
        vd[tid]       = __float2half_rn(sv[tid]);
        vd[tid + 128] = __float2half_rn(sv[tid + 128]);
    }
}

template <KvMode MODE, bool APPLY_KNORM_ROPE = true>
inline void launch_qsa_kv_append(
    const float* k_in,
    const float* v_in,
    const float* k_norm_w,
    const QsaKvPool& pool,
    const QsaStepState* steps_dev,
    const int32_t* pos_thw,
    const int32_t* pos_1d,
    int32_t pos0_static,
    int n_tok,
    float eps,
    cudaStream_t stream) {
    if (n_tok <= 0) return;
    dim3 grid(kQsaHeadKV, n_tok);
    qsa_kv_append_kernel<MODE, APPLY_KNORM_ROPE><<<grid, 128, 0, stream>>>(
        k_in, v_in, k_norm_w, pool, steps_dev, pos_thw, pos_1d, pos0_static, eps);
}

// ============================================================================
// 3. Generalized G=8 Decode & MTP Causal-Verify Split-K Sparse Attention + Fused Sigmoid Gate
// ============================================================================
// Each CTA handles 1 split of `SPLIT_CELLS = 64` selected cells for 1 KV head (`g = 0..1`) and ALL `G = 8`
// query heads sharing that KV head!
// 256 threads = 8 warps (1 warp per query head):
//   - Each lane `l in 0..31` owns 8 contiguous head dims `8*l .. 8*l + 7` (exact half of 1 FP4 micro-block!).
//   - All 8 warps cooperatively stage `TILE_C = 16` cells into SMEM ONCE, achieving 8x KV bandwidth reuse!
//   - Native SM120 `cvt.rn.f16x2.e2m1x2` register dequantization, FP32 online softmax accumulation.

constexpr int kSplitCells  = 64;
constexpr int kMaxSplits   = (kIdxMaxSel + kSplitCells - 1) / kSplitCells; // 33
constexpr int kDecodeTileC = 16;

// Helper: load 8 contiguous dequantized floats for lane `l` (dims 8*l..8*l+7) from staged SMEM row `c`.
// For NVFP4: staged row is 128 B data + 16 B scales = 144 B (stride 144 B, aligned to 16 B!).
// For K8V4:  K is 256 B int8 + 8 B fp16 scales = 272 B (16B aligned); V is NVFP4 144 B.
// For FP8:   256 B fp8 + 8 B fp16 scales = 272 B.
// For FP16:  512 B fp16.

template <KvMode MODE>
__device__ __forceinline__ void dequant_lane8_k(
    const uint8_t* __restrict__ sm_k_row, int lane, float out[8]) {
    if constexpr (MODE == KvMode::NVFP4) {
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(sm_k_row + lane * 4);
        const float sc    = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(sm_k_row + 128 + (lane >> 1)));
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __half2 h2 = cvt_e2m1x2_to_f16x2((uint8_t)((pk >> (b * 8)) & 0xffu));
            out[2 * b]     = __low2float(h2)  * sc;
            out[2 * b + 1] = __high2float(h2) * sc;
        }
    } else if constexpr (MODE == KvMode::K8V4) {
        const uint2 q8 = *reinterpret_cast<const uint2*>(sm_k_row + lane * 8);
        const int8_t* qb = reinterpret_cast<const int8_t*>(&q8);
        const float sc = __half2float(*reinterpret_cast<const __half*>(sm_k_row + 256 + (lane >> 3) * 2));
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = (float)qb[i] * sc;
    } else if constexpr (MODE == KvMode::FP8) {
        const uint2 q8 = *reinterpret_cast<const uint2*>(sm_k_row + lane * 8);
        const __nv_fp8_e4m3* qb = reinterpret_cast<const __nv_fp8_e4m3*>(&q8);
        const float sc = __half2float(*reinterpret_cast<const __half*>(sm_k_row + 256 + (lane >> 3) * 2));
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = (float)qb[i] * sc;
    } else {
        const uint4 h8 = *reinterpret_cast<const uint4*>(sm_k_row + lane * 16);
        const __half2* h2 = reinterpret_cast<const __half2*>(&h8);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            out[2 * b]     = __low2float(h2[b]);
            out[2 * b + 1] = __high2float(h2[b]);
        }
    }
}

template <KvMode MODE>
__device__ __forceinline__ void dequant_lane8_v(
    const uint8_t* __restrict__ sm_v_row, int lane, float out[8]) {
    if constexpr (MODE == KvMode::NVFP4 || MODE == KvMode::K8V4) {
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(sm_v_row + lane * 4);
        const float sc    = (float)(*reinterpret_cast<const __nv_fp8_e4m3*>(sm_v_row + 128 + (lane >> 1)));
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __half2 h2 = cvt_e2m1x2_to_f16x2((uint8_t)((pk >> (b * 8)) & 0xffu));
            out[2 * b]     = __low2float(h2)  * sc;
            out[2 * b + 1] = __high2float(h2) * sc;
        }
    } else if constexpr (MODE == KvMode::FP8) {
        const uint2 q8 = *reinterpret_cast<const uint2*>(sm_v_row + lane * 8);
        const __nv_fp8_e4m3* qb = reinterpret_cast<const __nv_fp8_e4m3*>(&q8);
        const float sc = __half2float(*reinterpret_cast<const __half*>(sm_v_row + 256 + (lane >> 3) * 2));
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = (float)qb[i] * sc;
    } else {
        const uint4 h8 = *reinterpret_cast<const uint4*>(sm_v_row + lane * 16);
        const __half2* h2 = reinterpret_cast<const __half2*>(&h8);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            out[2 * b]     = __low2float(h2[b]);
            out[2 * b + 1] = __high2float(h2[b]);
        }
    }
}

template <KvMode MODE>
__host__ __device__ constexpr int kv_smem_k_stride() {
    if constexpr (MODE == KvMode::NVFP4) return 144;
    else if constexpr (MODE == KvMode::K8V4 || MODE == KvMode::FP8) return 272;
    else return 512;
}

template <KvMode MODE>
__host__ __device__ constexpr int kv_smem_v_stride() {
    if constexpr (MODE == KvMode::NVFP4 || MODE == KvMode::K8V4) return 144;
    else if constexpr (MODE == KvMode::FP8) return 272;
    else return 512;
}

// Cooperatively stage `n_cells` (<= kDecodeTileC) K and V rows into SMEM using 256 threads.
template <KvMode MODE>
__device__ __forceinline__ void stage_kv_tile_256(
    const QsaKvPool& pool,
    const int32_t* __restrict__ cell_ids,
    int n_cells,
    int kv_head,
    uint8_t* __restrict__ sm_k,
    uint8_t* __restrict__ sm_v,
    int tid) {
    constexpr int KS = kv_smem_k_stride<MODE>();
    constexpr int VS = kv_smem_v_stride<MODE>();
    // Each of 16 warps/sub-groups: 256 threads / 16 cells = 16 threads per cell!
    const int c = tid >> 4;   // 0..15
    const int t = tid & 15;   // 0..15 within cell
    if (c >= n_cells) return;

    const int32_t cid  = cell_ids[c];
    const int32_t page = __ldg(pool.page_table + (cid >> 2));
    const int32_t slot = cid & 3;
    const int64_t row  = ((int64_t)page * kQsaHeadKV + kv_head) * kQsaPageSize + slot;

    uint8_t* dk = sm_k + c * KS;
    uint8_t* dv = sm_v + c * VS;

    if constexpr (MODE == KvMode::NVFP4) {
        // 16 threads x 8 B = 128 B data; thread t also copies 1 scale byte (16 scales total)
        *reinterpret_cast<uint2*>(dk + t * 8) = __ldg(reinterpret_cast<const uint2*>(pool.k_fp4 + row * 128 + t * 8));
        *reinterpret_cast<uint2*>(dv + t * 8) = __ldg(reinterpret_cast<const uint2*>(pool.v_fp4 + row * 128 + t * 8));
        dk[128 + t] = reinterpret_cast<const uint8_t*>(pool.k_sf + row * 16)[t];
        dv[128 + t] = reinterpret_cast<const uint8_t*>(pool.v_sf + row * 16)[t];
    } else if constexpr (MODE == KvMode::K8V4) {
        *reinterpret_cast<uint4*>(dk + t * 16) = __ldg(reinterpret_cast<const uint4*>(pool.k_i8 + row * 256 + t * 16));
        if (t < 4) reinterpret_cast<__half*>(dk + 256)[t] = __ldg(pool.k_s64 + row * 4 + t);
        *reinterpret_cast<uint2*>(dv + t * 8) = __ldg(reinterpret_cast<const uint2*>(pool.v_fp4 + row * 128 + t * 8));
        dv[128 + t] = reinterpret_cast<const uint8_t*>(pool.v_sf + row * 16)[t];
    } else if constexpr (MODE == KvMode::FP8) {
        *reinterpret_cast<uint4*>(dk + t * 16) = __ldg(reinterpret_cast<const uint4*>(pool.k_fp8 + row * 256 + t * 16));
        *reinterpret_cast<uint4*>(dv + t * 16) = __ldg(reinterpret_cast<const uint4*>(pool.v_fp8 + row * 256 + t * 16));
        if (t < 4) {
            reinterpret_cast<__half*>(dk + 256)[t] = __ldg(pool.k_s64 + row * 4 + t);
            reinterpret_cast<__half*>(dv + 256)[t] = __ldg(pool.v_s64 + row * 4 + t);
        }
    } else {
        // FP16: 16 threads x 32 B (2x uint4) = 512 B
        *reinterpret_cast<uint4*>(dk + t * 32)      = __ldg(reinterpret_cast<const uint4*>(pool.k_f16 + row * 256 + t * 16));
        *reinterpret_cast<uint4*>(dk + t * 32 + 16) = __ldg(reinterpret_cast<const uint4*>(pool.k_f16 + row * 256 + t * 16 + 8));
        *reinterpret_cast<uint4*>(dv + t * 32)      = __ldg(reinterpret_cast<const uint4*>(pool.v_f16 + row * 256 + t * 16));
        *reinterpret_cast<uint4*>(dv + t * 32 + 16) = __ldg(reinterpret_cast<const uint4*>(pool.v_f16 + row * 256 + t * 16 + 8));
    }
}

// Split-K Decode / MTP Verify Kernel (Grid: (n_splits, 2, n_q), Block: 256 threads = 8 warps = G=8 Q heads!).
// Scratch layout per (q, head, split):
//   partial_acc: [n_q, 16, n_splits, 256] float
//   partial_m:   [n_q, 16, n_splits] float
//   partial_l:   [n_q, 16, n_splits] float
template <KvMode MODE>
__global__ void __launch_bounds__(256) qsa_decode_splitk_g8_kernel(
    const float* __restrict__ q_in,            // [n_q, 16, 256] (post-norm + M-RoPE)
    QsaKvPool pool,
    const int32_t* __restrict__ ids,           // [n_q, kIdxMaxSel]
    const QsaStepState* __restrict__ steps_dev,// [n_q]
    float* __restrict__ partial_acc,           // [n_q, 16, n_splits, 256]
    float* __restrict__ partial_m,             // [n_q, 16, n_splits]
    float* __restrict__ partial_l,             // [n_q, 16, n_splits]
    int n_splits) {
    constexpr int KS = kv_smem_k_stride<MODE>();
    constexpr int VS = kv_smem_v_stride<MODE>();
    __shared__ alignas(16) uint8_t sm_k[kDecodeTileC * KS];
    __shared__ alignas(16) uint8_t sm_v[kDecodeTileC * VS];
    __shared__ int32_t sm_cids[kDecodeTileC];

    const int sp   = blockIdx.x;
    const int g    = blockIdx.y; // 0..1
    const int qi   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 (query head offset within KV group)
    const int lane = tid & 31;   // owns 8 dims: 8*lane .. 8*lane + 7
    const int hq   = g * kQsaG + warp;

    const int32_t width = steps_dev[qi].width;
    const int c_begin   = sp * kSplitCells;
    const int c_end     = (c_begin + kSplitCells < width) ? (c_begin + kSplitCells) : width;

    const int64_t ml_idx = ((int64_t)qi * kQsaHeadQ + hq) * n_splits + sp;
    if (c_begin >= width) {
        if (lane == 0) {
            partial_m[ml_idx] = -FLT_MAX;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    // Load this warp's query head into 8 registers (stays register-resident for the whole split!)
    const float* q_ptr = q_in + ((int64_t)qi * kQsaHeadQ + hq) * kQsaHeadDim + lane * 8;
    float q_reg[8];
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4);
    q_reg[0] = q0.x; q_reg[1] = q0.y; q_reg[2] = q0.z; q_reg[3] = q0.w;
    q_reg[4] = q1.x; q_reg[5] = q1.y; q_reg[6] = q1.z; q_reg[7] = q1.w;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_max  = -FLT_MAX;
    float l_sum  = 0.0f;

    const int32_t* q_ids = ids + (int64_t)qi * kIdxMaxSel;

    for (int t0 = c_begin; t0 < c_end; t0 += kDecodeTileC) {
        const int nc = (t0 + kDecodeTileC < c_end) ? kDecodeTileC : (c_end - t0);
        if (tid < nc) sm_cids[tid] = __ldg(q_ids + t0 + tid);
        __syncthreads();

        stage_kv_tile_256<MODE>(pool, sm_cids, nc, g, sm_k, sm_v, tid);
        __syncthreads();

        for (int c = 0; c < nc; ++c) {
            float kv[8];
            dequant_lane8_k<MODE>(sm_k + c * KS, lane, kv);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], kv[i], dot);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            dot *= kQsaAttnScale;

            const float m_new = fmaxf(m_max, dot);
            const float alpha = (m_max > -FLT_MAX * 0.5f) ? __expf(m_max - m_new) : 0.0f;
            const float p     = __expf(dot - m_new);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = m_new;

            float vv[8];
            dequant_lane8_v<MODE>(sm_v + c * VS, lane, vv);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, p * vv[i]);
        }
        __syncthreads();
    }

    if (lane == 0) {
        partial_m[ml_idx] = m_max;
        partial_l[ml_idx] = l_sum;
    }
    float* acc_out = partial_acc + ml_idx * kQsaHeadDim + lane * 8;
    *reinterpret_cast<float4*>(acc_out)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(acc_out + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Merge splits with exact log-sum-exp + fused `sigmoid(gate)` output gate!
// Grid: (16 heads, n_q), Block: 256 threads (1 thread per head_dim element).
__global__ void __launch_bounds__(256) qsa_decode_merge_gate_kernel(
    const float* __restrict__ partial_acc, // [n_q, 16, n_splits, 256]
    const float* __restrict__ partial_m,   // [n_q, 16, n_splits]
    const float* __restrict__ partial_l,   // [n_q, 16, n_splits]
    const float* __restrict__ gate,        // [n_q, 16, 256] (optional; if nullptr skip gate)
    float* __restrict__ attn_out,          // [n_q, 16, 256]
    int n_splits) {
    __shared__ float sm_m[kMaxSplits];
    __shared__ float sm_l[kMaxSplits];
    __shared__ float sm_inv_l;

    const int hq  = blockIdx.x;
    const int qi  = blockIdx.y;
    const int d   = threadIdx.x; // 0..255
    const int64_t base_sp = ((int64_t)qi * kQsaHeadQ + hq) * n_splits;

    if (d < n_splits) {
        sm_m[d] = partial_m[base_sp + d];
        sm_l[d] = partial_l[base_sp + d];
    }
    __syncthreads();

    if (d == 0) {
        float gm = -FLT_MAX;
        for (int s = 0; s < n_splits; ++s) gm = fmaxf(gm, sm_m[s]);
        float gl = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            if (sm_l[s] > 0.0f) {
                const float w = __expf(sm_m[s] - gm);
                sm_m[s] = w; // store rescale weight directly in sm_m[s]!
                gl += sm_l[s] * w;
            } else {
                sm_m[s] = 0.0f;
            }
        }
        sm_inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float w = sm_m[s];
        if (w > 0.0f) {
            sum = fmaf(partial_acc[(base_sp + s) * kQsaHeadDim + d], w, sum);
        }
    }
    float out_v = sum * sm_inv_l;
    const int64_t out_idx = ((int64_t)qi * kQsaHeadQ + hq) * kQsaHeadDim + d;
    if (gate != nullptr) {
        const float gv = gate[out_idx];
        out_v *= 1.0f / (1.0f + __expf(-gv));
    }
    attn_out[out_idx] = out_v;
}

inline size_t qsa_decode_scratch_bytes(int n_q, int n_splits = kMaxSplits) {
    const size_t n_slots = (size_t)n_q * kQsaHeadQ * n_splits;
    return n_slots * (kQsaHeadDim + 2) * sizeof(float);
}

template <KvMode MODE>
inline void launch_qsa_decode_attn_g8(
    const float* q_in,
    const QsaKvPool& pool,
    const int32_t* ids,
    const QsaStepState* steps_dev,
    const float* gate,
    float* scratch_buf, // at least qsa_decode_scratch_bytes(n_q, n_splits)
    float* attn_out,
    int n_q,
    int n_splits,
    cudaStream_t stream) {
    if (n_q <= 0) return;
    const size_t n_slots = (size_t)n_q * kQsaHeadQ * n_splits;
    float* p_acc = scratch_buf;
    float* p_m   = p_acc + n_slots * kQsaHeadDim;
    float* p_l   = p_m + n_slots;

    qsa_decode_splitk_g8_kernel<MODE><<<dim3(n_splits, kQsaHeadKV, n_q), 256, 0, stream>>>(
        q_in, pool, ids, steps_dev, p_acc, p_m, p_l, n_splits);
    qsa_decode_merge_gate_kernel<<<dim3(kQsaHeadQ, n_q), 256, 0, stream>>>(
        p_acc, p_m, p_l, gate, attn_out, n_splits);
}

// ============================================================================
// 4. Generalized G=8 Tensor Core Sparse Prefill Attention (Online Softmax, Zero Split-K Scratch!)
// ============================================================================
// Fixes Strata's `qsa_prompt_attn.cu` L24 hardcoded `G=12` silent fallback on Qwen4-35B-A3B (`G=8`)!
// Uses SM120 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`:
//   - Grid: (2 kv_heads, n_q), Block: 128 threads (4 warps).
//   - Walks all `width <= 2,051` selected cells in chunks of `CH = 32` cells:
//       * Q [8 heads (+8 zero pad) x 256] FP16 in SMEM (with hi+lo split OR direct FP16 -> FP32 accum)
//       * K_tile [32 cells x 256] dequantized in registers from NVFP4 (`cvt.rn.f16x2.e2m1x2`) / K8V4 / FP8 / FP16
//         directly into SMEM FP16 -> 4 warps compute 8 cells each (`m16n8k16` x 16 k-steps) -> exact `S[8 x 32]`!
//       * Online softmax across the 32 cells per query head in FP32 -> `P[8 x 32]` FP16!
//       * V_tile [32 cells x 256] dequantized directly into SMEM FP16 -> 4 warps compute 64 output dims each
//         (`m16n8k16` x 8 n-tiles x 2 k-steps) -> FP32 `O[8 x 256]`!
//       * Finalize `O / l_sum * sigmoid(gate)` in registers -> zero extra kernel launch!

__device__ __forceinline__ void mma_m16n8k16_f16(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

template <KvMode MODE>
__device__ __forceinline__ void dequant_row_to_f16_smem(
    const QsaKvPool& pool,
    int32_t cid,
    int kv_head,
    __half* __restrict__ dst_k_f16, // [256] (may be nullptr if only V)
    __half* __restrict__ dst_v_f16, // [256] (may be nullptr if only K)
    int t32) { // lane 0..31 -> handles 8 dims (t32*8 .. t32*8 + 7)
    const int32_t page = __ldg(pool.page_table + (cid >> 2));
    const int32_t slot = cid & 3;
    const int64_t row  = ((int64_t)page * kQsaHeadKV + kv_head) * kQsaPageSize + slot;

    if (dst_k_f16 != nullptr) {
        if constexpr (MODE == KvMode::NVFP4) {
            const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(pool.k_fp4 + row * 128 + t32 * 4));
            __nv_fp8_e4m3 sf_e;
            *reinterpret_cast<uint8_t*>(&sf_e) = __ldg(reinterpret_cast<const uint8_t*>(pool.k_sf + row * 16) + (t32 >> 1));
            const __half2 sh2 = __float2half2_rn((float)sf_e);
            __half2* out2 = reinterpret_cast<__half2*>(dst_k_f16 + t32 * 8);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                out2[b] = __hmul2(cvt_e2m1x2_to_f16x2((uint8_t)((pk >> (b * 8)) & 0xffu)), sh2);
            }
        } else if constexpr (MODE == KvMode::K8V4) {
            const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(pool.k_i8 + row * 256 + t32 * 8));
            const int8_t* qb = reinterpret_cast<const int8_t*>(&q8);
            const float sc = __half2float(__ldg(pool.k_s64 + row * 4 + (t32 >> 3)));
            __half2* out2 = reinterpret_cast<__half2*>(dst_k_f16 + t32 * 8);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                out2[b] = __floats2half2_rn((float)qb[2 * b] * sc, (float)qb[2 * b + 1] * sc);
            }
        } else if constexpr (MODE == KvMode::FP8) {
            const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(pool.k_fp8 + row * 256 + t32 * 8));
            const __nv_fp8_e4m3* qb = reinterpret_cast<const __nv_fp8_e4m3*>(&q8);
            const float sc = __half2float(__ldg(pool.k_s64 + row * 4 + (t32 >> 3)));
            __half2* out2 = reinterpret_cast<__half2*>(dst_k_f16 + t32 * 8);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                out2[b] = __floats2half2_rn((float)qb[2 * b] * sc, (float)qb[2 * b + 1] * sc);
            }
        } else {
            *reinterpret_cast<uint4*>(dst_k_f16 + t32 * 8) =
                __ldg(reinterpret_cast<const uint4*>(pool.k_f16 + row * 256 + t32 * 8));
        }
    }

    if (dst_v_f16 != nullptr) {
        if constexpr (MODE == KvMode::NVFP4 || MODE == KvMode::K8V4) {
            const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(pool.v_fp4 + row * 128 + t32 * 4));
            __nv_fp8_e4m3 sf_e;
            *reinterpret_cast<uint8_t*>(&sf_e) = __ldg(reinterpret_cast<const uint8_t*>(pool.v_sf + row * 16) + (t32 >> 1));
            const __half2 sh2 = __float2half2_rn((float)sf_e);
            __half2* out2 = reinterpret_cast<__half2*>(dst_v_f16 + t32 * 8);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                out2[b] = __hmul2(cvt_e2m1x2_to_f16x2((uint8_t)((pk >> (b * 8)) & 0xffu)), sh2);
            }
        } else if constexpr (MODE == KvMode::FP8) {
            const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(pool.v_fp8 + row * 256 + t32 * 8));
            const __nv_fp8_e4m3* qb = reinterpret_cast<const __nv_fp8_e4m3*>(&q8);
            const float sc = __half2float(__ldg(pool.v_s64 + row * 4 + (t32 >> 3)));
            __half2* out2 = reinterpret_cast<__half2*>(dst_v_f16 + t32 * 8);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                out2[b] = __floats2half2_rn((float)qb[2 * b] * sc, (float)qb[2 * b + 1] * sc);
            }
        } else {
            *reinterpret_cast<uint4*>(dst_v_f16 + t32 * 8) =
                __ldg(reinterpret_cast<const uint4*>(pool.v_f16 + row * 256 + t32 * 8));
        }
    }
}

template <KvMode MODE>
__global__ void __launch_bounds__(128) qsa_prefill_tc_g8_kernel(
    const float* __restrict__ q_in,            // [n_q, 16, 256]
    QsaKvPool pool,
    const int32_t* __restrict__ ids,           // [n_q, kIdxMaxSel]
    const QsaStepState* __restrict__ steps_dev,// [n_q]
    const float* __restrict__ gate,            // [n_q, 16, 256] (optional)
    float* __restrict__ attn_out) {            // [n_q, 16, 256]
    constexpr int CH = 32;
    constexpr int STR = kQsaHeadDim + 8; // 264 halves -> bank-conflict-free!

    __shared__ __half s_q[16 * STR];       // 8.4 KiB (rows 0..7 = G=8 heads, rows 8..15 = 0)
    __shared__ __half s_k[CH * STR];       // 16.9 KiB (dedicated K tile -> load K+V together, fewer barriers!)
    __shared__ __half s_v[CH * STR];       // 16.9 KiB (dedicated V tile -> total ~44 KiB => 2 CTAs/SM on SM120!)
    __shared__ float  s_scores[8 * CH];    // 1.0 KiB
    __shared__ __half s_p[16 * CH];        // 1.0 KiB (rows 0..7 = P, rows 8..15 = 0)
    __shared__ float  s_alpha[8];
    __shared__ float  s_m[8];
    __shared__ float  s_l[8];
    __shared__ int32_t s_cids[CH];

    const int g     = blockIdx.x; // 0..1
    const int qi    = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..3
    const int lane  = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int lk    = lane & 3;   // 0..3

    const int32_t width = steps_dev[qi].width;
    if (width <= 0) return;

    // Load Q[8 x 256] (pre-scaled by 1/sqrt(256)) into s_q[0..7], zero pad rows 8..15
    const float* q_base = q_in + ((int64_t)qi * kQsaHeadQ + g * kQsaG) * kQsaHeadDim;
    for (int i = tid; i < 8 * kQsaHeadDim; i += 128) {
        const int h = i >> 8;
        const int d = i & 255;
        s_q[h * STR + d] = __float2half_rn(q_base[i] * kQsaAttnScale);
        s_q[(h + 8) * STR + d] = __float2half(0.0f);
    }
    if (tid < 8) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    // Output accumulator in registers: warp w owns output dims [w*64 .. w*64 + 63] = 8 tiles of N=8!
    // In m16n8k16, each thread holds c[0..3] where c[0],c[1] are row `group` (0..7 = our 8 heads!),
    // cols `2*lk, 2*lk+1`! (c[2],c[3] are pad rows 8..15 -> unused!).
    float o_reg[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { o_reg[nt][0] = 0.0f; o_reg[nt][1] = 0.0f; }

    const int32_t* q_ids = ids + (int64_t)qi * kIdxMaxSel;

    for (int c0 = 0; c0 < width; c0 += CH) {
        const int nc = (c0 + CH < width) ? CH : (width - c0);
        if (tid < nc) s_cids[tid] = __ldg(q_ids + c0 + tid);
        __syncthreads();

        // 1. Dequantize BOTH K and V tiles [nc x 256] into separate s_k / s_v in ONE coalesced pass!
        for (int c = warp; c < CH; c += 4) {
            if (c < nc) {
                dequant_row_to_f16_smem<MODE>(pool, s_cids[c], g, s_k + c * STR, s_v + c * STR, lane);
            } else {
                *reinterpret_cast<uint4*>(s_k + c * STR + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(s_v + c * STR + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. Q[16 x 256] @ K[32 x 256]^T via m16n8k16: warp w computes 8 cells [w*8 .. w*8+7]!
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        const int cell_base = warp * 8;
        for (int k = 0; k < kQsaHeadDim; k += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&s_q[group * STR + k + lk * 2]);
            a[1] = 0u;
            a[2] = *reinterpret_cast<const uint32_t*>(&s_q[group * STR + k + lk * 2 + 8]);
            a[3] = 0u;
            uint32_t b[2];
            b[0] = *reinterpret_cast<const uint32_t*>(&s_k[(cell_base + group) * STR + k + lk * 2]);
            b[1] = *reinterpret_cast<const uint32_t*>(&s_k[(cell_base + group) * STR + k + lk * 2 + 8]);
            mma_m16n8k16_f16(sc, a, b);
        }
        s_scores[group * CH + cell_base + lk * 2]     = sc[0];
        s_scores[group * CH + cell_base + lk * 2 + 1] = sc[1];
        __syncthreads();

        // 3. Online softmax over nc cells for all 8 heads
        for (int hh = warp; hh < 8; hh += 4) {
            const float val = (lane < nc) ? s_scores[hh * CH + lane] : -FLT_MAX;
            float row_max = val;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, o));
            const float m_old = s_m[hh];
            const float m_new = fmaxf(m_old, row_max);
            const float alpha = (m_old > -FLT_MAX * 0.5f) ? __expf(m_old - m_new) : 0.0f;
            const float p     = (lane < nc) ? __expf(val - m_new) : 0.0f;
            float p_sum = p;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p_sum += __shfl_xor_sync(0xffffffffu, p_sum, o);
            s_p[hh * CH + lane] = __float2half_rn(p);
            if (lane == 0) {
                s_alpha[hh] = alpha;
                s_m[hh]     = m_new;
                s_l[hh]     = fmaf(s_l[hh], alpha, p_sum);
            }
        }
        __syncthreads();

        const float al = s_alpha[group];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_reg[nt][0] *= al;
            o_reg[nt][1] *= al;
        }

        // 4. P[8 x 32] @ V[32 x 256] directly from pre-loaded s_v (eliminated extra V-load barrier!)
        const int d_warp = warp * 64;
        for (int ks = 0; ks < CH; ks += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&s_p[group * CH + ks + lk * 2]);
            a[1] = 0u;
            a[2] = *reinterpret_cast<const uint32_t*>(&s_p[group * CH + ks + lk * 2 + 8]);
            a[3] = 0u;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col = d_warp + nt * 8 + group;
                __half2 b0h = __halves2half2(s_v[(ks + lk * 2) * STR + col],
                                             s_v[(ks + lk * 2 + 1) * STR + col]);
                __half2 b1h = __halves2half2(s_v[(ks + lk * 2 + 8) * STR + col],
                                             s_v[(ks + lk * 2 + 9) * STR + col]);
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&b0h);
                b[1] = *reinterpret_cast<const uint32_t*>(&b1h);
                float c[4] = {o_reg[nt][0], o_reg[nt][1], 0.0f, 0.0f};
                mma_m16n8k16_f16(c, a, b);
                o_reg[nt][0] = c[0];
                o_reg[nt][1] = c[1];
            }
        }
        __syncthreads();
    }

    // 6. Finalize O / l_sum * sigmoid(gate) directly from registers!
    const float inv_l = (s_l[group] > 0.0f) ? (1.0f / s_l[group]) : 0.0f;
    const int hq = g * kQsaG + group;
    const int64_t row_off = ((int64_t)qi * kQsaHeadQ + hq) * kQsaHeadDim;
    const int d_warp = warp * 64;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d0 = d_warp + nt * 8 + lk * 2;
        const int d1 = d0 + 1;
        float v0 = o_reg[nt][0] * inv_l;
        float v1 = o_reg[nt][1] * inv_l;
        if (gate != nullptr) {
            v0 *= 1.0f / (1.0f + __expf(-gate[row_off + d0]));
            v1 *= 1.0f / (1.0f + __expf(-gate[row_off + d1]));
        }
        attn_out[row_off + d0] = v0;
        attn_out[row_off + d1] = v1;
    }
}

template <KvMode MODE>
inline void launch_qsa_prefill_tc_g8(
    const float* q_in,
    const QsaKvPool& pool,
    const int32_t* ids,
    const QsaStepState* steps_dev,
    const float* gate,
    float* attn_out,
    int n_q,
    cudaStream_t stream) {
    if (n_q <= 0) return;
    dim3 grid(kQsaHeadKV, n_q);
    qsa_prefill_tc_g8_kernel<MODE><<<grid, 128, 0, stream>>>(
        q_in, pool, ids, steps_dev, gate, attn_out);
}

}  // namespace qwen4_ctx
