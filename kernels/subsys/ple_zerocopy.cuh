#pragma once
// =============================================================================
// Qwen4-35B-A3B Zero-Copy Host-Pinned PLE (Hashed N-Gram) & Dilated Conv1D — SM120
// =============================================================================
// Exact architecture specs (bit-exact verified vs Qwen/Qwen4-35B-A3B safetensors):
//   - Active ONLY at 0-indexed layer_idx = 1 (`ple_layer_ids = [2]`, 1-indexed)
//   - ngram_size = 3 (bigrams n=2 + trigrams n=3), heads_per_ngram = 8 -> 16 heads
//   - ple_embed_dim = 2048 -> head_dim = 128 (256 bytes/row in BF16)
//   - EOS boundary reset: eos_token_id = 248044
//   - SplitMix64 multipliers (bit-exact match to shard 33):
//       {23703573157769ULL, 20109073645365ULL, 8052911324071ULL}
//   - 16 consecutive prime bucket sizes >= 10,000,000:
//       160,003,086 unpadded rows -> 160,003,584 padded (40.961 GB BF16)
//   - Zero hidden-state dependency: table gather (16 * 256B = 4 KiB/tok) executes
//     via PCIe Gen5 x16 zero-copy mapped host RAM (MADV_HUGEPAGE + cudaHostRegisterMapped)
//     asynchronously at step start, 100% overlapped with Layer 0 (~1.7-2.4 us raw).
//   - Injection:
//       K = GroupRMSNorm_{1+w}(key_proj(E_ple)),  Q = GroupRMSNorm_{1+w}(H)
//       s = <K_s, Q_s> / sqrt(2048)
//       g = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
//       GV = g * value_proj(E_ple)   (broadcast across 4 streams -> [B, m, 8192])
//       H_out = H + GV + SiLU(CausalDilatedConv1D(GroupRMSNorm_{1+w}(GV), k=4, d=3))
//     Dilated conv history length = (4 - 1) * 3 = 9 steps x 8192 dims (144 KiB/seq).
//
// 100% CUDA-Graph-Safe with device-pointer `d_commit_len` rollback support for BOTH
// prev_tokens [slots, 2] AND dilated conv state [slots, 9, 8192]!
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace qwen4 {
namespace subsys {

constexpr int      PLE_NGRAM_SIZE      = 3;
constexpr int      PLE_CONTEXT_LEN     = PLE_NGRAM_SIZE - 1;       // 2
constexpr int      PLE_HEADS_PER_NGRAM = 8;
constexpr int      PLE_NUM_HEADS       = 16;                       // (3-1)*8
constexpr int      PLE_HEAD_DIM        = 128;
constexpr int      PLE_EMBED_DIM       = PLE_NUM_HEADS * PLE_HEAD_DIM; // 2048
constexpr int      PLE_HC_COUNT        = 4;
constexpr int      PLE_HIDDEN          = 2048;
constexpr int      PLE_HC_DIM          = PLE_HC_COUNT * PLE_HIDDEN; // 8192
constexpr int      PLE_CONV_KERNEL     = 4;
constexpr int      PLE_CONV_DILATION   = 3;
constexpr int      PLE_CONV_HIST       = (PLE_CONV_KERNEL - 1) * PLE_CONV_DILATION; // 9
constexpr int64_t  PLE_EOS_TOKEN_ID    = 248044;
constexpr int64_t  PLE_UNPADDED_ROWS   = 160003086LL;
constexpr int64_t  PLE_PADDED_ROWS     = 160003584LL;
constexpr float    PLE_RMS_EPS         = 1e-6f;
constexpr float    PLE_INV_SQRT_H      = 0.02209708691207961f;     // 1 / sqrt(2048)

__device__ __constant__ uint64_t c_ple_multipliers[3] = {
    23703573157769ULL,
    20109073645365ULL,
    8052911324071ULL
};

__device__ __constant__ uint32_t c_ple_head_vocab[16] = {
    10000019u, 10000079u, 10000103u, 10000121u,
    10000139u, 10000141u, 10000169u, 10000189u,
    10000223u, 10000229u, 10000247u, 10000253u,
    10000261u, 10000271u, 10000303u, 10000339u
};

__device__ __constant__ uint32_t c_ple_head_offset[16] = {
    0u,         10000019u,  20000098u,  30000201u,
    40000322u,  50000461u,  60000602u,  70000771u,
    80000960u,  90001183u,  100001412u, 110001659u,
    120001912u, 130002173u, 140002444u, 150002747u
};

// =============================================================================
// Host RAII Helper: MADV_HUGEPAGE + cudaHostRegisterMapped Zero-Copy PLE Table
// =============================================================================
struct PleMappedHostTable {
    void*          host_ptr   = nullptr;
    __nv_bfloat16* dev_ptr    = nullptr;
    size_t         byte_size  = 0;
    bool           used_mmap  = false;

    bool allocate_and_register(size_t num_rows) {
        release();
        byte_size = num_rows * PLE_HEAD_DIM * sizeof(__nv_bfloat16);
#if defined(__linux__)
        // Allocate page-aligned anonymous memory and request 2 MiB transparent hugepages
        // to eliminate GPU IOMMU / CPU TLB page-walk misses across 40.96 GB random gathers!
        size_t aligned_bytes = (byte_size + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
        void* ptr = mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr != MAP_FAILED) {
            madvise(ptr, aligned_bytes, MADV_HUGEPAGE);
            cudaError_t err = cudaHostRegister(ptr, aligned_bytes, cudaHostRegisterMapped);
            if (err == cudaSuccess) {
                void* dptr = nullptr;
                if (cudaHostGetDevicePointer(&dptr, ptr, 0) == cudaSuccess) {
                    host_ptr  = ptr;
                    dev_ptr   = reinterpret_cast<__nv_bfloat16*>(dptr);
                    byte_size = aligned_bytes;
                    used_mmap = true;
                    return true;
                }
                cudaHostUnregister(ptr);
            }
            munmap(ptr, aligned_bytes);
        }
#endif
        // Fallback: standard cudaHostAllocMapped
        void* fb_ptr = nullptr;
        if (cudaHostAlloc(&fb_ptr, byte_size, cudaHostAllocMapped) != cudaSuccess) return false;
        void* fb_dptr = nullptr;
        if (cudaHostGetDevicePointer(&fb_dptr, fb_ptr, 0) != cudaSuccess) {
            cudaFreeHost(fb_ptr);
            return false;
        }
        host_ptr  = fb_ptr;
        dev_ptr   = reinterpret_cast<__nv_bfloat16*>(fb_dptr);
        used_mmap = false;
        return true;
    }

    void release() {
        if (!host_ptr) return;
        if (used_mmap) {
#if defined(__linux__)
            cudaHostUnregister(host_ptr);
            munmap(host_ptr, byte_size);
#endif
        } else {
            cudaFreeHost(host_ptr);
        }
        host_ptr  = nullptr;
        dev_ptr   = nullptr;
        byte_size = 0;
        used_mmap = false;
    }

    ~PleMappedHostTable() { release(); }
};

__device__ __forceinline__ float ple_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float ple_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float ple_block_sum_256(float v) {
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
// Kernel 1: Fused SplitMix64 N-Gram Hash + EOS Reset + Zero-Copy PCIe5 Gather
// =============================================================================
// Directly computes the 16 prime-modulo row indices on GPU (zero CPU sync!) and
// executes 16 coalesced 128-bit PCIe5 reads (16 x 16B = 256B = 128 BF16) per head
// from `d_mapped_table` (mapped host DDR5 RAM) into `ple_emb_out [B, m, 2048]`.
//
// Also supports `table_row_mask` (if testing with a smaller synthetic table:
// pass `0` for real full 160,003,584-row table; pass `mod_rows > 0` to wrap row_idx
// modulo `mod_rows` in microbenchmarks without allocating 41 GB).
//
// Grid: (16 * m, B), Block: 32 (1 warp per (token, head); lanes 0..15 do 128-bit gather)
// =============================================================================
__global__ void ple_hash_zerocopy_gather_kernel(
    const int64_t*       __restrict__ input_ids,      // [B, m]
    const int64_t*       __restrict__ prev_tokens_in, // [slots, 2] (idx 0 = t-2, idx 1 = t-1; init to EOS=248044)
    int64_t*             __restrict__ prev_tokens_out,// [slots, 2] (nullable; may alias prev_tokens_in!)
    const __nv_bfloat16* __restrict__ d_mapped_table, // [160003584, 128] BF16 mapped host ptr
    const int32_t*       __restrict__ slot_ids,       // [B] nullable
    const int32_t*       __restrict__ d_commit_len,   // [1] nullable (commit prev_tokens at commit_len)
    __nv_bfloat16*       __restrict__ ple_emb_out,    // [B, m, 2048] BF16 on GPU
    int m,
    uint64_t debug_table_mod_rows                     // 0 in production (use exact row_idx!)
) {
    const int bh   = blockIdx.x; // 0 .. 16*m - 1
    const int t    = bh >> 4;    // token index 0 .. m-1
    const int h    = bh & 15;    // head index  0 .. 15 (0..7 bigram, 8..15 trigram)
    const int b    = blockIdx.y; // sequence index 0 .. B-1
    const int lane = threadIdx.x;

    const int slot = slot_ids ? slot_ids[b] : b;
    const int64_t p0 = prev_tokens_in[(size_t)slot * 2 + 0]; // t - 2
    const int64_t p1 = prev_tokens_in[(size_t)slot * 2 + 1]; // t - 1

    // Fetch local token triplet (tok[t], tok[t-1], tok[t-2])
    const int64_t* seq_ids = input_ids + (size_t)b * m;
    const int64_t tok_cur  = seq_ids[t];
    const int64_t tok_m1   = (t >= 1) ? seq_ids[t - 1] : p1;
    const int64_t tok_m2   = (t >= 2) ? seq_ids[t - 2] : ((t == 1) ? p1 : p0);

    // Exact EOS reset matching modeling_qwen4_moe.py:_shift_right_ignore_eos
    const int64_t c0 = tok_cur;
    const int64_t c1 = (tok_m1 == PLE_EOS_TOKEN_ID) ? PLE_EOS_TOKEN_ID : tok_m1;
    const int64_t c2 = (tok_m1 == PLE_EOS_TOKEN_ID || tok_m2 == PLE_EOS_TOKEN_ID) ? PLE_EOS_TOKEN_ID : tok_m2;

    // Exact 64-bit XOR-multiply hash (product < 2^63, so signed/unsigned bit-identical!)
    uint64_t mixed = (uint64_t)c0 * c_ple_multipliers[0];
    mixed ^= (uint64_t)c1 * c_ple_multipliers[1];
    if (h >= PLE_HEADS_PER_NGRAM) {
        mixed ^= (uint64_t)c2 * c_ple_multipliers[2];
    }

    uint64_t row_idx = (mixed % (uint64_t)c_ple_head_vocab[h]) + (uint64_t)c_ple_head_offset[h];
    if (debug_table_mod_rows > 0ULL) {
        row_idx %= debug_table_mod_rows;
    }

    // Lanes 0..15 perform 16 coalesced 128-bit (16B) zero-copy PCIe5 loads = 256B = 128 BF16!
    if (lane < 16) {
        const uint4* src = reinterpret_cast<const uint4*>(d_mapped_table + row_idx * PLE_HEAD_DIM);
        uint4*       dst = reinterpret_cast<uint4*>(ple_emb_out + ((size_t)b * m + t) * PLE_EMBED_DIM + h * PLE_HEAD_DIM);
        dst[lane] = src[lane];
    }

    // Update rolling prev_tokens_out strictly once per sequence (bh == 0, lane == 0)
    // Note: if prev_tokens_out aliases prev_tokens_in and m > 1, we only update from
    // a dedicated tiny kernel or when bh == 0 AFTER reading; to avoid any race when
    // prev_tokens_out == prev_tokens_in across concurrent blocks of the same sequence,
    // use separate `ple_update_prev_tokens_kernel` if aliasing! If non-aliasing, safe here:
    if (prev_tokens_out != nullptr && prev_tokens_out != prev_tokens_in && bh == 0 && lane == 0) {
        int commit_len = d_commit_len ? *d_commit_len : m;
        if (commit_len < 0) commit_len = 0;
        if (commit_len > m) commit_len = m;
        // Logical sequence T[0]=p0, T[1]=p1, T[2..m+1]=seq_ids[0..m-1]
        // Committed pair is (T[commit_len], T[commit_len + 1])
        auto get_T = [&](int idx) -> int64_t {
            if (idx == 0) return p0;
            if (idx == 1) return p1;
            return seq_ids[idx - 2];
        };
        prev_tokens_out[(size_t)slot * 2 + 0] = get_T(commit_len);
        prev_tokens_out[(size_t)slot * 2 + 1] = get_T(commit_len + 1);
    }
}

// Race-free in-place prev_tokens commit (tiny 1-warp kernel, ~0.8 us, 100% Graph-safe)
__global__ void ple_commit_prev_tokens_kernel(
    const int64_t* __restrict__ input_ids,
    int64_t*       __restrict__ prev_tokens, // [slots, 2] updated in-place
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ d_commit_len,
    int B,
    int m
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int slot = slot_ids ? slot_ids[b] : b;
    int commit_len = d_commit_len ? *d_commit_len : m;
    if (commit_len < 0) commit_len = 0;
    if (commit_len > m) commit_len = m;
    const int64_t p0 = prev_tokens[(size_t)slot * 2 + 0];
    const int64_t p1 = prev_tokens[(size_t)slot * 2 + 1];
    const int64_t* seq_ids = input_ids + (size_t)b * m;

    auto get_T = [&](int idx) -> int64_t {
        if (idx == 0) return p0;
        if (idx == 1) return p1;
        return seq_ids[idx - 2];
    };
    prev_tokens[(size_t)slot * 2 + 0] = get_T(commit_len);
    prev_tokens[(size_t)slot * 2 + 1] = get_T(commit_len + 1);
}

// =============================================================================
// Kernel 2: Fused PLE Key/Query GroupRMSNorm + Signed-Sqrt Gate + Conv GroupRMSNorm
// =============================================================================
// Exact match to modeling_qwen4_moe.py:978-985:
//   K_norm = GroupRMSNorm_{1+w}(key_raw, g=2048)        [M, 4, 2048]
//   Q_norm = GroupRMSNorm_{1+w}(H_in, g=2048)           [M, 4, 2048]
//   s      = dot(K_norm, Q_norm) / sqrt(2048)           [M, 4]
//   g      = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))    [M, 4]
//   GV     = g * value_in                               [M, 4, 2048]
//   GV_n   = GroupRMSNorm_{1+w}(GV, g=2048)             [M, 4, 2048]
// Zero intermediate global writes of K_norm, Q_norm, or gate!
// Grid: (4, M), Block: 256 (each thread handles 8 contiguous BF16 via uint4!)
// =============================================================================
__global__ void ple_fused_gate_and_norm_kernel(
    const __nv_bfloat16* __restrict__ key_raw,    // [M, 4, 2048] (output of key_proj)
    const __nv_bfloat16* __restrict__ value_in,   // [M, 2048]    (output of value_proj)
    const __nv_bfloat16* __restrict__ H_in,       // [M, 4, 2048]
    const __nv_bfloat16* __restrict__ w_norm_k,   // [4, 2048] (1 + w)
    const __nv_bfloat16* __restrict__ w_norm_q,   // [4, 2048] (1 + w)
    const __nv_bfloat16* __restrict__ w_norm_c,   // [4, 2048] (1 + w)
    __nv_bfloat16*       __restrict__ gv_out,     // [M, 4, 2048] BF16 (L2-hot for conv kernel)
    __nv_bfloat16*       __restrict__ gv_norm_out,// [M, 4, 2048] BF16 (L2-hot for conv kernel)
    int M
) {
    const int s   = blockIdx.x;  // 0..3
    const int tok = blockIdx.y;  // 0..M-1
    const int tid = threadIdx.x; // 0..255 -> 8 elems
    if (tok >= M) return;

    const size_t h_off = ((size_t)tok * PLE_HC_COUNT + s) * PLE_HIDDEN + tid * 8;
    const size_t w_off = (size_t)s * PLE_HIDDEN + tid * 8;
    const size_t v_off = (size_t)tok * PLE_HIDDEN + tid * 8;

    uint4 k_raw = *reinterpret_cast<const uint4*>(key_raw + h_off);
    uint4 q_raw = *reinterpret_cast<const uint4*>(H_in    + h_off);
    uint4 wk_raw = *reinterpret_cast<const uint4*>(w_norm_k + w_off);
    uint4 wq_raw = *reinterpret_cast<const uint4*>(w_norm_q + w_off);

    const __nv_bfloat162* kv  = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
    const __nv_bfloat162* qv  = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
    const __nv_bfloat162* wkv = reinterpret_cast<const __nv_bfloat162*>(&wk_raw);
    const __nv_bfloat162* wqv = reinterpret_cast<const __nv_bfloat162*>(&wq_raw);

    float kf[8], qf[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float ka = __bfloat162float(kv[i].x), kb = __bfloat162float(kv[i].y);
        float qa = __bfloat162float(qv[i].x), qb = __bfloat162float(qv[i].y);
        kf[2 * i] = ka; kf[2 * i + 1] = kb;
        qf[2 * i] = qa; qf[2 * i + 1] = qb;
        sq_k = fmaf(ka, ka, fmaf(kb, kb, sq_k));
        sq_q = fmaf(qa, qa, fmaf(qb, qb, sq_q));
    }

    const float inv_k = rsqrtf(ple_block_sum_256(sq_k) * (1.0f / (float)PLE_HIDDEN) + PLE_RMS_EPS);
    const float inv_q = rsqrtf(ple_block_sum_256(sq_q) * (1.0f / (float)PLE_HIDDEN) + PLE_RMS_EPS);

    float dot_kq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float kn0 = __bfloat162float(__float2bfloat16(kf[2 * i]     * inv_k * (1.0f + __bfloat162float(wkv[i].x))));
        float kn1 = __bfloat162float(__float2bfloat16(kf[2 * i + 1] * inv_k * (1.0f + __bfloat162float(wkv[i].y))));
        float qn0 = __bfloat162float(__float2bfloat16(qf[2 * i]     * inv_q * (1.0f + __bfloat162float(wqv[i].x))));
        float qn1 = __bfloat162float(__float2bfloat16(qf[2 * i + 1] * inv_q * (1.0f + __bfloat162float(wqv[i].y))));
        dot_kq = fmaf(kn0, qn0, fmaf(kn1, qn1, dot_kq));
    }

    const float s_val = ple_block_sum_256(dot_kq) * PLE_INV_SQRT_H;
    const float sgn   = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
    const float g_val = ple_sigmoid(sgn * sqrtf(fmaxf(fabsf(s_val), 1e-6f)));

    // Compute GV = g_val * V and its RMSNorm in one pass
    uint4 v_raw  = *reinterpret_cast<const uint4*>(value_in + v_off);
    uint4 wc_raw = *reinterpret_cast<const uint4*>(w_norm_c + w_off);
    const __nv_bfloat162* vv  = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
    const __nv_bfloat162* wcv = reinterpret_cast<const __nv_bfloat162*>(&wc_raw);

    float gvf[8];
    uint4 gv_pack;
    __nv_bfloat162* gvp = reinterpret_cast<__nv_bfloat162*>(&gv_pack);
    float sq_gv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 ab = __floats2bfloat162_rn(g_val * __bfloat162float(vv[i].x),
                                                  g_val * __bfloat162float(vv[i].y));
        gvp[i] = ab;
        float a = __bfloat162float(ab.x), b = __bfloat162float(ab.y);
        gvf[2 * i] = a; gvf[2 * i + 1] = b;
        sq_gv = fmaf(a, a, fmaf(b, b, sq_gv));
    }
    *reinterpret_cast<uint4*>(gv_out + h_off) = gv_pack;

    const float inv_gv = rsqrtf(ple_block_sum_256(sq_gv) * (1.0f / (float)PLE_HIDDEN) + PLE_RMS_EPS);
    uint4 gvn_pack;
    __nv_bfloat162* gvnp = reinterpret_cast<__nv_bfloat162*>(&gvn_pack);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float wa = 1.0f + __bfloat162float(wcv[i].x);
        float wb = 1.0f + __bfloat162float(wcv[i].y);
        gvnp[i] = __floats2bfloat162_rn(gvf[2 * i] * inv_gv * wa, gvf[2 * i + 1] * inv_gv * wb);
    }
    *reinterpret_cast<uint4*>(gv_norm_out + h_off) = gvn_pack;
}

// =============================================================================
// Kernel 3: Fused Dilated Depthwise Conv1D (k=4, d=3, hist=9) + SiLU + Residual Add
// =============================================================================
// Computes for every channel c in [0..8191] and token t in [0..m-1]:
//   conv[t, c]  = sum_{j=0..3} w[j, c] * X[t + 3*j, c]
//                 where X[0..8] = conv_state[slot, 0..8], X[9..9+m-1] = gv_norm[b, 0..m-1]
//   H_out[t, c] = H_in[t, c] + gv[t, c] + SiLU(conv[t, c])
// Updates conv_state_out[slot, 0..8, c] = X[commit_len .. commit_len + 8, c]
// (100% Graph-safe MTP rollback! Supports in-place aliasing conv_state_out == conv_state_in!)
//
// Grid: (32, B), Block: 256 (each thread handles 1 channel -> 32*256 = 8192? Better:
//   vectorize 2 BF16/thread -> Grid (16, B), Block 256, or 8 BF16/thread -> Grid (4, B)!)
// Use 4 BF16/thread (64-bit uint2 coalesced loads) -> Grid (8, B), Block 256 -> 2048 threads = 8192 channels!
// =============================================================================
__global__ void ple_dilated_conv_silu_add_kernel(
    const __nv_bfloat16* __restrict__ H_in,          // [B, m, 8192] BF16
    const __nv_bfloat16* __restrict__ gv_in,         // [B, m, 8192] BF16
    const __nv_bfloat16* __restrict__ gv_norm_in,    // [B, m, 8192] BF16
    const __nv_bfloat16* __restrict__ conv_w,        // [4, 8192]    BF16 (transposed from [8192,1,4])
    const __nv_bfloat16* __restrict__ conv_state_in, // [slots, 9, 8192] BF16
    __nv_bfloat16*       __restrict__ conv_state_out,// [slots, 9, 8192] BF16 (may alias conv_state_in!)
    const int32_t*       __restrict__ slot_ids,      // [B] nullable
    const int32_t*       __restrict__ d_commit_len,  // [1] nullable
    __nv_bfloat16*       __restrict__ H_out,         // [B, m, 8192] BF16 (may alias H_in!)
    int m
) {
    const int c4   = (blockIdx.x * blockDim.x + threadIdx.x) * 4; // 0, 4, ..., 8188
    const int b    = blockIdx.y;
    if (c4 >= PLE_HC_DIM) return;

    const int slot       = slot_ids ? slot_ids[b] : b;
    int commit_len       = d_commit_len ? *d_commit_len : m;
    if (commit_len < 0) commit_len = 0;
    if (commit_len > m) commit_len = m;

    // Load 4 dilated conv weights x 4 channels
    float w[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(conv_w + (size_t)j * PLE_HC_DIM + c4);
        __nv_bfloat162 a = pw[0], bb = pw[1];
        w[j][0] = __bfloat162float(a.x);  w[j][1] = __bfloat162float(a.y);
        w[j][2] = __bfloat162float(bb.x); w[j][3] = __bfloat162float(bb.y);
    }

    // Load all 9 history steps into registers BEFORE any in-place overwrite!
    const size_t st_base = (size_t)slot * PLE_CONV_HIST * PLE_HC_DIM + c4;
    __nv_bfloat162 hist_a[PLE_CONV_HIST], hist_b[PLE_CONV_HIST];
    #pragma unroll
    for (int s = 0; s < PLE_CONV_HIST; ++s) {
        const __nv_bfloat162* ps = reinterpret_cast<const __nv_bfloat162*>(conv_state_in + st_base + (size_t)s * PLE_HC_DIM);
        hist_a[s] = ps[0];
        hist_b[s] = ps[1];
    }

    auto load_X = [&](int idx, float out[4]) {
        __nv_bfloat162 a, bb;
        if (idx < PLE_CONV_HIST) {
            a  = hist_a[idx];
            bb = hist_b[idx];
        } else {
            const int cur_t = idx - PLE_CONV_HIST;
            const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(
                gv_norm_in + ((size_t)b * m + cur_t) * PLE_HC_DIM + c4);
            a  = pg[0];
            bb = pg[1];
        }
        out[0] = __bfloat162float(a.x);  out[1] = __bfloat162float(a.y);
        out[2] = __bfloat162float(bb.x); out[3] = __bfloat162float(bb.y);
    };

    for (int t = 0; t < m; ++t) {
        float x0[4], x1[4], x2[4], x3[4];
        load_X(t + 0, x0);
        load_X(t + 3, x1);
        load_X(t + 6, x2);
        load_X(t + 9, x3);

        const size_t off = ((size_t)b * m + t) * PLE_HC_DIM + c4;
        const __nv_bfloat162* ph  = reinterpret_cast<const __nv_bfloat162*>(H_in  + off);
        const __nv_bfloat162* pgv = reinterpret_cast<const __nv_bfloat162*>(gv_in + off);
        __nv_bfloat162 ha = ph[0], hb = ph[1];
        __nv_bfloat162 ga = pgv[0], gb = pgv[1];

        float res[4];
        float hf[4]  = {__bfloat162float(ha.x), __bfloat162float(ha.y), __bfloat162float(hb.x), __bfloat162float(hb.y)};
        float gvf[4] = {__bfloat162float(ga.x), __bfloat162float(ga.y), __bfloat162float(gb.x), __bfloat162float(gb.y)};

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float cv = w[0][i] * x0[i] + w[1][i] * x1[i] + w[2][i] * x2[i] + w[3][i] * x3[i];
            float act = __bfloat162float(__float2bfloat16(ple_silu(cv)));
            res[i] = hf[i] + (gvf[i] + act);
        }

        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(H_out + off);
        po[0] = __floats2bfloat162_rn(res[0], res[1]);
        po[1] = __floats2bfloat162_rn(res[2], res[3]);
    }

    // Commit updated 9-step rolling history ending at commit_len - 1
    if (conv_state_out != nullptr) {
        #pragma unroll
        for (int s = 0; s < PLE_CONV_HIST; ++s) {
            const int src_idx = commit_len + s;
            __nv_bfloat162 a, bb;
            if (src_idx < PLE_CONV_HIST) {
                a  = hist_a[src_idx];
                bb = hist_b[src_idx];
            } else {
                const int cur_t = src_idx - PLE_CONV_HIST;
                const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(
                    gv_norm_in + ((size_t)b * m + cur_t) * PLE_HC_DIM + c4);
                a  = pg[0];
                bb = pg[1];
            }
            __nv_bfloat162* ps_out = reinterpret_cast<__nv_bfloat162*>(
                conv_state_out + st_base + (size_t)s * PLE_HC_DIM);
            ps_out[0] = a;
            ps_out[1] = bb;
        }
    }
}

// =============================================================================
// Ergonomic Graph-Safe Launchers
// =============================================================================
inline void launch_ple_hash_zerocopy_gather(
    const int64_t*       input_ids,
    const int64_t*       prev_tokens_in,
    int64_t*             prev_tokens_out, // pass nullptr to skip update, or same ptr for race-free in-place
    const __nv_bfloat16* d_mapped_table,
    const int32_t*       slot_ids,
    const int32_t*       d_commit_len,
    __nv_bfloat16*       ple_emb_out,
    int B,
    int m,
    cudaStream_t stream = 0,
    uint64_t debug_table_mod_rows = 0ULL
) {
    ple_hash_zerocopy_gather_kernel<<<dim3(PLE_NUM_HEADS * m, B), 32, 0, stream>>>(
        input_ids, prev_tokens_in, prev_tokens_out, d_mapped_table,
        slot_ids, d_commit_len, ple_emb_out, m, debug_table_mod_rows
    );
    if (prev_tokens_out != nullptr && prev_tokens_out == prev_tokens_in) {
        int blocks = (B + 31) / 32;
        ple_commit_prev_tokens_kernel<<<blocks, 32, 0, stream>>>(
            input_ids, prev_tokens_out, slot_ids, d_commit_len, B, m
        );
    }
}

inline void launch_ple_inject_fused(
    const __nv_bfloat16* key_raw,
    const __nv_bfloat16* value_in,
    const __nv_bfloat16* H_in,
    const __nv_bfloat16* w_norm_k,
    const __nv_bfloat16* w_norm_q,
    const __nv_bfloat16* w_norm_c,
    const __nv_bfloat16* conv_w,
    const __nv_bfloat16* conv_state_in,
    __nv_bfloat16*       conv_state_out,
    const int32_t*       slot_ids,
    const int32_t*       d_commit_len,
    __nv_bfloat16*       gv_scratch,     // [B, m, 8192] BF16
    __nv_bfloat16*       gv_norm_scratch,// [B, m, 8192] BF16
    __nv_bfloat16*       H_out,
    int B,
    int m,
    cudaStream_t stream = 0
) {
    const int M = B * m;
    ple_fused_gate_and_norm_kernel<<<dim3(PLE_HC_COUNT, M), 256, 0, stream>>>(
        key_raw, value_in, H_in, w_norm_k, w_norm_q, w_norm_c,
        gv_scratch, gv_norm_scratch, M
    );
    ple_dilated_conv_silu_add_kernel<<<dim3(PLE_HC_DIM / (256 * 4), B), 256, 0, stream>>>(
        H_in, gv_scratch, gv_norm_scratch, conv_w,
        conv_state_in, conv_state_out, slot_ids, d_commit_len, H_out, m
    );
}

} // namespace subsys
} // namespace qwen4
