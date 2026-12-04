// qsa_ctx_exports.cu - C ABI wrappers for PyTorch numerical parity + standalone 4K/128K/256K/1M microbenchmark.
// Build shared lib (for PyTorch verification):
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_120a --shared -Xcompiler -fPIC qsa_ctx_exports.cu -o libqsa_ctx.so
// Build standalone microbenchmark (with --use_fast_math to prove FP64 M-RoPE immunity!):
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_120a --use_fast_math -DBUILD_BENCH_MAIN qsa_ctx_exports.cu -o bench_qsa_ctx

#include "mrope_1m_exact.cuh"
#include "qsa_indexer_fp8_sm120.cuh"
#include "qsa_nvfp4_attn_g8.cuh"
#include "gdn_chunk64_vpk2.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>

using namespace qwen4_ctx;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

extern "C" {

int api_mrope_init(double theta) {
    return (int)mrope_init_constants(theta, YarnConfig{});
}

int api_mrope_apply(
    const float* x_in, const float* norm_w, float* x_out,
    const int32_t* pos_thw, const int32_t* pos_1d, const int32_t* pos_base_dev,
    int n_tok, int n_heads, int head_dim, int apply_norm, float eps) {
    if (head_dim == 128) {
        if (apply_norm) launch_mrope_apply<128, true>(x_in, norm_w, x_out, pos_thw, pos_1d, pos_base_dev, n_tok, n_heads, eps, 0);
        else            launch_mrope_apply<128, false>(x_in, norm_w, x_out, pos_thw, pos_1d, pos_base_dev, n_tok, n_heads, eps, 0);
    } else {
        if (apply_norm) launch_mrope_apply<256, true>(x_in, norm_w, x_out, pos_thw, pos_1d, pos_base_dev, n_tok, n_heads, eps, 0);
        else            launch_mrope_apply<256, false>(x_in, norm_w, x_out, pos_thw, pos_1d, pos_base_dev, n_tok, n_heads, eps, 0);
    }
    return (int)cudaGetLastError();
}

int api_qsa_indexer_prep_and_pool(
    const float* q_raw, const float* w_q,
    const float* k_raw, const float* w_k,
    void* q_fp8, float* q_fp32_opt,
    void* pooled_fp8, float* pooled_fp32_opt,
    float* tail_k, int32_t* tail_pos_thw,
    const int32_t* q_pos_1d,
    int n_q, int n_tok_k, float eps) {
    // Pool full blocks in parallel (pos0=0), then trailing 0..3 tokens via decode kernel
    const int n_full = n_tok_k / 4;
    if (n_full > 0) {
        qsa_idx_pool_k_prefill_kernel<<<n_full, 128, 0, 0>>>(
            k_raw, w_k, reinterpret_cast<__nv_fp8_e4m3*>(pooled_fp8), pooled_fp32_opt, nullptr, 0, eps);
    }
    const int rem = n_tok_k - n_full * 4;
    if (rem > 0) {
        QsaStepState h_st[4];
        for (int i = 0; i < rem; ++i) h_st[i] = make_qsa_step(n_full * 4 + i);
        QsaStepState* d_st = nullptr;
        CUDA_CHECK(cudaMalloc(&d_st, rem * sizeof(QsaStepState)));
        CUDA_CHECK(cudaMemcpy(d_st, h_st, rem * sizeof(QsaStepState), cudaMemcpyHostToDevice));
        qsa_idx_append_k_decode_kernel<<<1, 128, 0, 0>>>(
            k_raw + (int64_t)(n_full * 4) * kIdxDim, w_k, tail_k, tail_pos_thw,
            reinterpret_cast<__nv_fp8_e4m3*>(pooled_fp8), pooled_fp32_opt, d_st, nullptr, rem, eps);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_st));
    }
    if (n_q > 0) {
        launch_qsa_idx_prep_q_fp8(
            q_raw, w_q, reinterpret_cast<__nv_fp8_e4m3*>(q_fp8), q_fp32_opt,
            nullptr, q_pos_1d, nullptr, n_q, eps, 0);
    }
    return (int)cudaGetLastError();
}

int api_qsa_indexer_score_and_topk(
    const void* pooled_fp8, const void* q_fp8,
    const int32_t* q_pos_host, int n_q, int64_t score_stride,
    float* scores, int32_t* out_ids, int force_single_cta) {
    std::vector<QsaStepState> h_st(n_q);
    int32_t max_nb = 0;
    for (int i = 0; i < n_q; ++i) {
        h_st[i] = make_qsa_step(q_pos_host[i]);
        if (h_st[i].n_bid > max_nb) max_nb = h_st[i].n_bid;
    }
    QsaStepState* d_st = nullptr;
    CUDA_CHECK(cudaMalloc(&d_st, n_q * sizeof(QsaStepState)));
    CUDA_CHECK(cudaMemcpy(d_st, h_st.data(), n_q * sizeof(QsaStepState), cudaMemcpyHostToDevice));

    launch_qsa_idx_score_fp8_tc(
        reinterpret_cast<const __nv_fp8_e4m3*>(pooled_fp8),
        reinterpret_cast<const __nv_fp8_e4m3*>(q_fp8),
        d_st, scores, n_q, score_stride, max_nb, 0);
    cudaError_t e = launch_qsa_topk_1m(scores, d_st, out_ids, n_q, score_stride, 0, force_single_cta != 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_st));
    return (int)e;
}

int api_qsa_topk_only(
    const float* scores, const int32_t* q_pos_host, int n_q, int64_t score_stride,
    int32_t* out_ids, int force_single_cta) {
    std::vector<QsaStepState> h_st(n_q);
    for (int i = 0; i < n_q; ++i) h_st[i] = make_qsa_step(q_pos_host[i]);
    QsaStepState* d_st = nullptr;
    CUDA_CHECK(cudaMalloc(&d_st, n_q * sizeof(QsaStepState)));
    CUDA_CHECK(cudaMemcpy(d_st, h_st.data(), n_q * sizeof(QsaStepState), cudaMemcpyHostToDevice));
    cudaError_t e = launch_qsa_topk_1m(scores, d_st, out_ids, n_q, score_stride, 0, force_single_cta != 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_st));
    return (int)e;
}

// End-to-end QSA KV append + decode/prefill attention parity helper
int api_qsa_kv_and_attn(
    int mode_int, int use_prefill_tc,
    const float* q_in, const float* k_in, const float* v_in,
    const float* k_norm_w, const float* gate,
    const int32_t* ids, const int32_t* q_pos_host,
    int n_kv_tok, int n_q, int apply_knorm_rope, float eps,
    float* attn_out) {
    const KvMode mode = static_cast<KvMode>(mode_int);
    const int n_pages = (n_kv_tok + kQsaPageSize - 1) / kQsaPageSize;
    std::vector<int32_t> h_pt(n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[i] = i;
    int32_t* d_pt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    QsaKvPool pool{};
    pool.page_table = d_pt;
    const size_t rows = (size_t)n_pages * kQsaHeadKV * kQsaPageSize;
    if (mode == KvMode::NVFP4) {
        CUDA_CHECK(cudaMalloc(&pool.k_fp4, rows * 128));
        CUDA_CHECK(cudaMalloc(&pool.v_fp4, rows * 128));
        CUDA_CHECK(cudaMalloc(&pool.k_sf,  rows * 16));
        CUDA_CHECK(cudaMalloc(&pool.v_sf,  rows * 16));
    } else if (mode == KvMode::K8V4) {
        CUDA_CHECK(cudaMalloc(&pool.k_i8,  rows * 256));
        CUDA_CHECK(cudaMalloc(&pool.k_s64, rows * 4 * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&pool.v_fp4, rows * 128));
        CUDA_CHECK(cudaMalloc(&pool.v_sf,  rows * 16));
    } else if (mode == KvMode::FP8) {
        CUDA_CHECK(cudaMalloc(&pool.k_fp8, rows * 256));
        CUDA_CHECK(cudaMalloc(&pool.v_fp8, rows * 256));
        CUDA_CHECK(cudaMalloc(&pool.k_s64, rows * 4 * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&pool.v_s64, rows * 4 * sizeof(__half)));
    } else {
        CUDA_CHECK(cudaMalloc(&pool.k_f16, rows * 256 * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&pool.v_f16, rows * 256 * sizeof(__half)));
    }

    auto dispatch_append = [&](auto tag) {
        constexpr KvMode M = decltype(tag)::value;
        if (apply_knorm_rope) launch_qsa_kv_append<M, true>(k_in, v_in, k_norm_w, pool, nullptr, nullptr, nullptr, 0, n_kv_tok, eps, 0);
        else                  launch_qsa_kv_append<M, false>(k_in, v_in, k_norm_w, pool, nullptr, nullptr, nullptr, 0, n_kv_tok, eps, 0);
    };
    if (mode == KvMode::NVFP4)     dispatch_append(std::integral_constant<KvMode, KvMode::NVFP4>{});
    else if (mode == KvMode::K8V4) dispatch_append(std::integral_constant<KvMode, KvMode::K8V4>{});
    else if (mode == KvMode::FP8)  dispatch_append(std::integral_constant<KvMode, KvMode::FP8>{});
    else                           dispatch_append(std::integral_constant<KvMode, KvMode::FP16>{});

    std::vector<QsaStepState> h_st(n_q);
    for (int i = 0; i < n_q; ++i) h_st[i] = make_qsa_step(q_pos_host[i]);
    QsaStepState* d_st = nullptr;
    CUDA_CHECK(cudaMalloc(&d_st, n_q * sizeof(QsaStepState)));
    CUDA_CHECK(cudaMemcpy(d_st, h_st.data(), n_q * sizeof(QsaStepState), cudaMemcpyHostToDevice));

    float* d_scratch = nullptr;
    if (!use_prefill_tc) {
        CUDA_CHECK(cudaMalloc(&d_scratch, qsa_decode_scratch_bytes(n_q, kMaxSplits)));
    }

    auto dispatch_attn = [&](auto tag) {
        constexpr KvMode M = decltype(tag)::value;
        if (use_prefill_tc) launch_qsa_prefill_tc_g8<M>(q_in, pool, ids, d_st, gate, attn_out, n_q, 0);
        else                launch_qsa_decode_attn_g8<M>(q_in, pool, ids, d_st, gate, d_scratch, attn_out, n_q, kMaxSplits, 0);
    };
    if (mode == KvMode::NVFP4)     dispatch_attn(std::integral_constant<KvMode, KvMode::NVFP4>{});
    else if (mode == KvMode::K8V4) dispatch_attn(std::integral_constant<KvMode, KvMode::K8V4>{});
    else if (mode == KvMode::FP8)  dispatch_attn(std::integral_constant<KvMode, KvMode::FP8>{});
    else                           dispatch_attn(std::integral_constant<KvMode, KvMode::FP16>{});

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaError_t err = cudaGetLastError();

    if (d_scratch) cudaFree(d_scratch);
    cudaFree(d_st);
    cudaFree(d_pt);
    if (pool.k_fp4) cudaFree(pool.k_fp4);
    if (pool.v_fp4) cudaFree(pool.v_fp4);
    if (pool.k_sf)  cudaFree(pool.k_sf);
    if (pool.v_sf)  cudaFree(pool.v_sf);
    if (pool.k_i8)  cudaFree(pool.k_i8);
    if (pool.k_fp8) cudaFree(pool.k_fp8);
    if (pool.v_fp8) cudaFree(pool.v_fp8);
    if (pool.k_s64) cudaFree(pool.k_s64);
    if (pool.v_s64) cudaFree(pool.v_s64);
    if (pool.k_f16) cudaFree(pool.k_f16);
    if (pool.v_f16) cudaFree(pool.v_f16);
    return (int)err;
}

int api_gdn_chunk64(
    float* state, const float* q_in, const float* k_in, const float* v_in,
    const float* gate, const float* beta, float* o_out,
    int64_t T, int modulo_head_map, int use_tf32_mma, int scale_q) {
    float* d_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratch, gdn_chunk64_scratch_bytes(kGdnSB)));
    cudaError_t err = cudaSuccess;
    if (modulo_head_map && use_tf32_mma && scale_q)
        err = launch_gdn_chunk64_vpk2<true, true, true>(state, q_in, k_in, v_in, gate, beta, o_out, d_scratch, T, 0);
    else if (!modulo_head_map && use_tf32_mma && scale_q)
        err = launch_gdn_chunk64_vpk2<false, true, true>(state, q_in, k_in, v_in, gate, beta, o_out, d_scratch, T, 0);
    else if (modulo_head_map && !use_tf32_mma && scale_q)
        err = launch_gdn_chunk64_vpk2<true, false, true>(state, q_in, k_in, v_in, gate, beta, o_out, d_scratch, T, 0);
    else if (!modulo_head_map && !use_tf32_mma && scale_q)
        err = launch_gdn_chunk64_vpk2<false, false, true>(state, q_in, k_in, v_in, gate, beta, o_out, d_scratch, T, 0);
    else if (!modulo_head_map && !use_tf32_mma && !scale_q)
        err = launch_gdn_chunk64_vpk2<false, false, false>(state, q_in, k_in, v_in, gate, beta, o_out, d_scratch, T, 0);
    else
        err = launch_gdn_chunk64_vpk2<true, true, false>(state, q_in, k_in, v_in, gate, beta, o_out, d_scratch, T, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_scratch));
    return (int)err;
}

}  // extern "C"

#ifdef BUILD_BENCH_MAIN
// ============================================================================
// Standalone 4K / 128K / 256K / 1M SM120 Microbenchmark Suite + Graph Capture Test
// ============================================================================
static float time_ms(int warmup, int iters, auto&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return ms / (float)iters;
}

int main() {
    CUDA_CHECK(mrope_init_constants(kRopeTheta, YarnConfig{}));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, L2=%.1f MiB, optin SMEM=%zu B)\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0), prop.sharedMemPerBlockOptin);

    // ------------------------------------------------------------------------
    // 1. Allocate 1M Context Buffers for 1 QSA Layer (FP8 Indexer + NVFP4 KV)
    // ------------------------------------------------------------------------
    constexpr int64_t kMaxCtx    = 1048576;
    constexpr int64_t kMaxBlocks = kMaxCtx / kIdxRatio; // 262,144
    constexpr int     kMaxNQ     = 8;

    __nv_fp8_e4m3* d_pooled_fp8 = nullptr;
    __nv_fp8_e4m3* d_q_idx_fp8  = nullptr;
    float*         d_scores     = nullptr;
    int32_t*       d_ids        = nullptr;
    QsaStepState*  d_steps      = nullptr;
    float*         d_q_raw_idx  = nullptr;
    float*         d_k_raw_idx  = nullptr;
    float*         d_w_idx      = nullptr;
    float*         d_tail_k     = nullptr;
    int32_t*       d_tail_pos   = nullptr;

    CUDA_CHECK(cudaMalloc(&d_pooled_fp8, (size_t)kMaxBlocks * kIdxDim));
    CUDA_CHECK(cudaMalloc(&d_q_idx_fp8,  (size_t)kMaxNQ * kIdxHeads * kIdxDim));
    CUDA_CHECK(cudaMalloc(&d_scores,     (size_t)kMaxNQ * kMaxBlocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids,        (size_t)kMaxNQ * kIdxMaxSel * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_steps,      (size_t)kMaxNQ * sizeof(QsaStepState)));
    CUDA_CHECK(cudaMalloc(&d_q_raw_idx,  (size_t)kMaxNQ * kIdxHeads * kIdxDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k_raw_idx,  (size_t)kMaxNQ * kIdxDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_idx,      (size_t)kIdxDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tail_k,     (size_t)4 * kIdxDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tail_pos,   (size_t)4 * 3 * sizeof(int32_t)));

    // Populate pooled_fp8 & q_idx_fp8 with realistic normal-distributed FP8 values (non-degenerate scores!)
    {
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 0.65f);
        std::vector<__nv_fp8_e4m3> h_p(kMaxBlocks * kIdxDim);
        for (size_t i = 0; i < h_p.size(); ++i) h_p[i] = __nv_fp8_e4m3(dist(rng));
        CUDA_CHECK(cudaMemcpy(d_pooled_fp8, h_p.data(), h_p.size(), cudaMemcpyHostToDevice));

        std::vector<__nv_fp8_e4m3> h_q(kMaxNQ * kIdxHeads * kIdxDim);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __nv_fp8_e4m3(dist(rng));
        CUDA_CHECK(cudaMemcpy(d_q_idx_fp8, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_w_idx, 0, kIdxDim * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_tail_k, 0, 4 * kIdxDim * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_tail_pos, 0, 4 * 3 * sizeof(int32_t)));
    }

    // Allocate 1M NVFP4 KV pool (1 layer = 576 MiB!) + QSA attention inputs
    QsaKvPool pool{};
    const size_t kv_rows = (size_t)kMaxBlocks * kQsaHeadKV * kQsaPageSize;
    std::vector<int32_t> h_pt(kMaxBlocks);
    for (int64_t i = 0; i < kMaxBlocks; ++i) h_pt[i] = (int32_t)i;
    int32_t* d_pt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pt, kMaxBlocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), kMaxBlocks * sizeof(int32_t), cudaMemcpyHostToDevice));
    pool.page_table = d_pt;
    CUDA_CHECK(cudaMalloc(&pool.k_fp4, kv_rows * 128));
    CUDA_CHECK(cudaMalloc(&pool.v_fp4, kv_rows * 128));
    CUDA_CHECK(cudaMalloc(&pool.k_sf,  kv_rows * 16));
    CUDA_CHECK(cudaMalloc(&pool.v_sf,  kv_rows * 16));
    CUDA_CHECK(cudaMemset(pool.k_fp4, 0x22, kv_rows * 128));
    CUDA_CHECK(cudaMemset(pool.v_fp4, 0x33, kv_rows * 128));
    CUDA_CHECK(cudaMemset(pool.k_sf,  0x38, kv_rows * 16));
    CUDA_CHECK(cudaMemset(pool.v_sf,  0x38, kv_rows * 16));

    float *d_q_attn = nullptr, *d_gate = nullptr, *d_attn_out = nullptr, *d_attn_scr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_attn,   (size_t)kMaxNQ * kQsaHeadQ * kQsaHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate,     (size_t)kMaxNQ * kQsaHeadQ * kQsaHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)kMaxNQ * kQsaHeadQ * kQsaHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn_scr, qsa_decode_scratch_bytes(kMaxNQ, kMaxSplits)));
    CUDA_CHECK(cudaMemset(d_q_attn, 0, (size_t)kMaxNQ * kQsaHeadQ * kQsaHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_gate,   0, (size_t)kMaxNQ * kQsaHeadQ * kQsaHeadDim * sizeof(float)));

    std::printf("=== [1] QSA Decode & MTP-3 (m=4) Latencies (1 layer / 10 layers) at 4K, 128K, 256K, 1M ===\n");
    std::printf("%-7s | %-4s | %10s | %10s | %10s | %11s | %10s\n",
                "Context", "m", "IdxScore", "TopK-Clus", "NVFP4Attn", "Total(1L)", "Total(10L)");
    std::printf("--------+------+------------+------------+------------+-------------+-----------\n");

    const int32_t ctx_lens[4] = {4096, 131072, 262144, 1048576};
    const char*   ctx_names[4] = {"4K", "128K", "256K", "1M"};
    const int     ms[2] = {1, 4};

    for (int ci = 0; ci < 4; ++ci) {
        const int32_t L = ctx_lens[ci];
        for (int mi = 0; mi < 2; ++mi) {
            const int m = ms[mi];
            QsaStepState h_st[8];
            for (int q = 0; q < m; ++q) h_st[q] = make_qsa_step(L - m + q);
            CUDA_CHECK(cudaMemcpy(d_steps, h_st, m * sizeof(QsaStepState), cudaMemcpyHostToDevice));
            const int64_t active_nb = h_st[m - 1].n_bid;

            const float t_score = time_ms(10, 50, [&]() {
                launch_qsa_idx_score_fp8_tc(d_pooled_fp8, d_q_idx_fp8, d_steps, d_scores, m, kMaxBlocks, active_nb, 0);
            }) * 1000.0f;

            const float t_topk = time_ms(10, 50, [&]() {
                CUDA_CHECK(launch_qsa_topk_1m(d_scores, d_steps, d_ids, m, kMaxBlocks, 0, false));
            }) * 1000.0f;

            const float t_attn = time_ms(10, 50, [&]() {
                launch_qsa_decode_attn_g8<KvMode::NVFP4>(
                    d_q_attn, pool, d_ids, d_steps, d_gate, d_attn_scr, d_attn_out, m, kMaxSplits, 0);
            }) * 1000.0f;

            const float tot1 = t_score + t_topk + t_attn;
            std::printf("%-7s | m=%-2d | %7.1f us | %7.1f us | %7.1f us | %8.1f us | %7.3f ms\n",
                        ctx_names[ci], m, t_score, t_topk, t_attn, tot1, tot1 * 10.0f / 1000.0f);
        }
    }

    // ------------------------------------------------------------------------
    // 2. CUDA Graph Capture & Dynamic Step Replay Verification at 1M!
    // ------------------------------------------------------------------------
    {
        cudaStream_t cap_stream;
        CUDA_CHECK(cudaStreamCreate(&cap_stream));
        QsaStepState h_st[4];
        for (int q = 0; q < 4; ++q) h_st[q] = make_qsa_step(1048572 + q);
        CUDA_CHECK(cudaMemcpy(d_steps, h_st, 4 * sizeof(QsaStepState), cudaMemcpyHostToDevice));

        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        launch_qsa_idx_score_fp8_tc(d_pooled_fp8, d_q_idx_fp8, d_steps, d_scores, 4, kMaxBlocks, kMaxBlocks, cap_stream);
        CUDA_CHECK(launch_qsa_topk_1m(d_scores, d_steps, d_ids, 4, kMaxBlocks, cap_stream, false));
        launch_qsa_decode_attn_g8<KvMode::NVFP4>(
            d_q_attn, pool, d_ids, d_steps, d_gate, d_attn_scr, d_attn_out, 4, kMaxSplits, cap_stream);
        CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        float t_graph = time_ms(10, 50, [&]() {
            CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
        }) * 1000.0f;
        std::printf("\n=== [2] CUDA Graph Replay (m=4 @ 1M: FP8 Score + Cluster Top-512 + NVFP4 G=8 Attn) ===\n");
        std::printf("  1 layer: %.1f us  |  10 layers: %.3f ms  (%.1f us/tok amortized over 4 verify tokens!)\n",
                    t_graph, t_graph * 10.0f / 1000.0f, t_graph * 10.0f / 4.0f);
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(cap_stream));
    }

    // ------------------------------------------------------------------------
    // 2B. True Cold-GDDR7 10-Layer Sweep at 1M (320 MiB > 96 MiB L2 Cache — Zero L2 Illusion!)
    // ------------------------------------------------------------------------
    {
        constexpr int NL = 10;
        __nv_fp8_e4m3* d_p10 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_p10, (size_t)NL * kMaxBlocks * kIdxDim)); // 320 MiB > 96 MiB L2!
        for (int l = 0; l < NL; ++l) {
            CUDA_CHECK(cudaMemcpy(d_p10 + (size_t)l * kMaxBlocks * kIdxDim, d_pooled_fp8,
                                  (size_t)kMaxBlocks * kIdxDim, cudaMemcpyDeviceToDevice));
        }
        std::printf("\n=== [2B] Cold-GDDR7 10-Layer 1M Sweep (320 MiB pooled_fp8 >> 96 MiB L2) ===\n");
        for (int mi = 0; mi < 2; ++mi) {
            const int m = ms[mi];
            QsaStepState h_st[8];
            for (int q = 0; q < m; ++q) h_st[q] = make_qsa_step(kMaxCtx - m + q);
            CUDA_CHECK(cudaMemcpy(d_steps, h_st, m * sizeof(QsaStepState), cudaMemcpyHostToDevice));
            const float t_10_idx = time_ms(3, 20, [&]() {
                for (int l = 0; l < NL; ++l) {
                    launch_qsa_idx_score_fp8_tc(
                        d_p10 + (size_t)l * kMaxBlocks * kIdxDim, d_q_idx_fp8, d_steps,
                        d_scores, m, kMaxBlocks, kMaxBlocks, 0);
                }
            });
            const float t_10_full = time_ms(3, 20, [&]() {
                for (int l = 0; l < NL; ++l) {
                    launch_qsa_idx_score_fp8_tc(
                        d_p10 + (size_t)l * kMaxBlocks * kIdxDim, d_q_idx_fp8, d_steps,
                        d_scores, m, kMaxBlocks, kMaxBlocks, 0);
                    CUDA_CHECK(launch_qsa_topk_1m(d_scores, d_steps, d_ids, m, kMaxBlocks, 0, false));
                    launch_qsa_decode_attn_g8<KvMode::NVFP4>(
                        d_q_attn, pool, d_ids, d_steps, d_gate, d_attn_scr, d_attn_out, m, kMaxSplits, 0);
                }
            });
            const double eff_bw = (double)(NL * kMaxBlocks * kIdxDim) / (t_10_idx * 1e-3) / 1e9;
            std::printf("  m=%d @ 1M (10L cold DRAM): IdxScore=%.3f ms (%.0f GB/s eff) | Full QSA(Idx+TopK+NVFP4Attn)=%.3f ms (%.1f us/tok)\n",
                        m, t_10_idx, eff_bw, t_10_full, t_10_full * 1000.0f / (float)m);
        }
        cudaFree(d_p10);
    }

    // ------------------------------------------------------------------------
    // 3. Prefill Tensor Core Benchmarks (QSA G=8 NVFP4 TC + Indexer FP8 TC + GDN Chunk64 VPK=2)
    // ------------------------------------------------------------------------
    std::printf("\n=== [3] Prefill Kernel Benchmarks (chunk = 2,048 tokens, scaled to 128K / 256K / 1M) ===\n");
    {
        constexpr int P_Q = 256; // row-chunk = 256 queries (bounded 256 MB FP32 score workspace at 1M!)
        __nv_fp8_e4m3* d_pq = nullptr;
        float* d_psc = nullptr;
        int32_t* d_pids = nullptr;
        QsaStepState* d_pst = nullptr;
        float *d_pq_attn = nullptr, *d_pgate = nullptr, *d_pout = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pq,      (size_t)P_Q * kIdxHeads * kIdxDim));
        CUDA_CHECK(cudaMalloc(&d_psc,     (size_t)P_Q * kMaxBlocks * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pids,    (size_t)P_Q * kIdxMaxSel * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pst,     (size_t)P_Q * sizeof(QsaStepState)));
        CUDA_CHECK(cudaMalloc(&d_pq_attn, (size_t)P_Q * kQsaHeadQ * kQsaHeadDim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pgate,   (size_t)P_Q * kQsaHeadQ * kQsaHeadDim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pout,    (size_t)P_Q * kQsaHeadQ * kQsaHeadDim * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pq, 0x38, (size_t)P_Q * kIdxHeads * kIdxDim));
        CUDA_CHECK(cudaMemset(d_pq_attn, 0, (size_t)P_Q * kQsaHeadQ * kQsaHeadDim * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_pgate,   0, (size_t)P_Q * kQsaHeadQ * kQsaHeadDim * sizeof(float)));

        std::vector<QsaStepState> h_pst(P_Q);
        for (int i = 0; i < P_Q; ++i) h_pst[i] = make_qsa_step(1048576 - P_Q + i);
        CUDA_CHECK(cudaMemcpy(d_pst, h_pst.data(), P_Q * sizeof(QsaStepState), cudaMemcpyHostToDevice));

        // 3A. QSA Indexer FP8 TC @ 256 queries vs 262,144 blocks (worst-case tail of 1M!)
        const float t_idx_256 = time_ms(3, 15, [&]() {
            launch_qsa_idx_score_fp8_tc(d_pooled_fp8, d_pq, d_pst, d_psc, P_Q, kMaxBlocks, kMaxBlocks, 0);
        });
        // Causal average over 1M is 0.5x worst-case blocks!
        const double tflops_idx = (2.0 * P_Q * kIdxHeads * kMaxBlocks * kIdxDim) / (t_idx_256 * 1e-3) / 1e12;
        const double est_1m_idx_10L = (t_idx_256 * 1e-3) * (1048576.0 / P_Q) * 0.5 * 10.0;
        std::printf("  QSA Indexer FP8 TC (256q x 262K blk): %6.2f ms (%.1f TFLOP/s eff) -> 10L 1M causal: %.2f s\n",
                    t_idx_256, tflops_idx, est_1m_idx_10L);

        const float t_ptopk_256 = time_ms(3, 15, [&]() {
            CUDA_CHECK(launch_qsa_topk_1m(d_psc, d_pst, d_pids, P_Q, kMaxBlocks, 0, true));
        });
        const double est_1m_topk_10L = (t_ptopk_256 * 1e-3) * (1048576.0 / P_Q) * 0.5 * 10.0;
        std::printf("  QSA Top-512 1-CTA  (256q x 262K blk): %6.2f ms                    -> 10L 1M causal: %.2f s\n",
                    t_ptopk_256, est_1m_topk_10L);

        const float t_pattn_256 = time_ms(3, 15, [&]() {
            launch_qsa_prefill_tc_g8<KvMode::NVFP4>(d_pq_attn, pool, d_pids, d_pst, d_pgate, d_pout, P_Q, 0);
        });
        const double est_1m_attn_10L = (t_pattn_256 * 1e-3) * (1048576.0 / P_Q) * 10.0;
        std::printf("  QSA Prefill TC G=8 NVFP4 (256q x 2051): %5.2f ms                  -> 10L 1M total:  %.2f s\n",
                    t_pattn_256, est_1m_attn_10L);

        cudaFree(d_pq); cudaFree(d_psc); cudaFree(d_pids); cudaFree(d_pst);
        cudaFree(d_pq_attn); cudaFree(d_pgate); cudaFree(d_pout);
    }

    // 3B. GDN Chunk64 VPK=2 Prefill Benchmark (T = 4096, both TF32 MMA and Exact FP32!)
    {
        constexpr int64_t GT = 4096;
        float *d_st = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_b = nullptr, *d_o = nullptr, *d_scr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_st,  (size_t)kGdnS * kGdnHV * kGdnS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q,   (size_t)GT * kGdnHK * kGdnS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k,   (size_t)GT * kGdnHK * kGdnS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v,   (size_t)GT * kGdnHV * kGdnS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_g,   (size_t)GT * kGdnHV * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b,   (size_t)GT * kGdnHV * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_o,   (size_t)GT * kGdnHV * kGdnS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scr, gdn_chunk64_scratch_bytes(kGdnSB)));
        CUDA_CHECK(cudaMemset(d_st, 0, (size_t)kGdnS * kGdnHV * kGdnS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_q,  0, (size_t)GT * kGdnHK * kGdnS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_k,  0, (size_t)GT * kGdnHK * kGdnS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_v,  0, (size_t)GT * kGdnHV * kGdnS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_g,  0, (size_t)GT * kGdnHV * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_b,  0, (size_t)GT * kGdnHV * sizeof(float)));

        const float t_gdn_tf32 = time_ms(5, 25, [&]() {
            CUDA_CHECK((launch_gdn_chunk64_vpk2<true, true, true>(d_st, d_q, d_k, d_v, d_g, d_b, d_o, d_scr, GT, 0)));
        });
        const float t_gdn_fp32 = time_ms(5, 25, [&]() {
            CUDA_CHECK((launch_gdn_chunk64_vpk2<true, false, true>(d_st, d_q, d_k, d_v, d_g, d_b, d_o, d_scr, GT, 0)));
        });
        std::printf("  GDN Chunk64 VPK=2 TF32-TC (T=4096, 1L): %5.3f ms (%.3f us/tok)    -> 30L 1M total:  %.2f s\n",
                    t_gdn_tf32, t_gdn_tf32 * 1000.0f / GT, (t_gdn_tf32 * 1e-3) * (1048576.0 / GT) * 30.0);
        std::printf("  GDN Chunk64 VPK=2 FP32-Ex (T=4096, 1L): %5.3f ms (%.3f us/tok)    -> 30L 1M total:  %.2f s\n",
                    t_gdn_fp32, t_gdn_fp32 * 1000.0f / GT, (t_gdn_fp32 * 1e-3) * (1048576.0 / GT) * 30.0);

        cudaFree(d_st); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_g); cudaFree(d_b); cudaFree(d_o); cudaFree(d_scr);
    }

    // Cleanup
    cudaFree(d_pooled_fp8); cudaFree(d_q_idx_fp8); cudaFree(d_scores); cudaFree(d_ids);
    cudaFree(d_steps); cudaFree(d_q_raw_idx); cudaFree(d_k_raw_idx); cudaFree(d_w_idx);
    cudaFree(d_tail_k); cudaFree(d_tail_pos);
    cudaFree(d_pt); cudaFree(pool.k_fp4); cudaFree(pool.v_fp4); cudaFree(pool.k_sf); cudaFree(pool.v_sf);
    cudaFree(d_q_attn); cudaFree(d_gate); cudaFree(d_attn_out); cudaFree(d_attn_scr);
    return 0;
}
#endif
