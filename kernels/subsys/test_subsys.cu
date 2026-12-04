// =============================================================================
// C ABI Wrapper + CUDA-Graph Capture/Replay + Microbenchmark Harness
// for Qwen4-35B-A3B Subsystem Kernels (gdn_fused.cuh, hc_fused.cuh, ple_zerocopy.cuh)
// =============================================================================
#include "gdn_fused.cuh"
#include "hc_fused.cuh"
#include "ple_zerocopy.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace qwen4::subsys;

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

extern "C" {

// ---- 1. GDN C ABI ----
void run_gdn_fused_c(
    const void* qkv_in, const void* z_in, const void* a_in, const void* b_in,
    const void* conv_w, const void* conv_state_in, void* conv_state_out,
    const void* A_log, const void* dt_bias, const void* norm_w,
    const float* S_in, float* S_out,
    const int32_t* slot_ids, const int32_t* d_commit_len,
    void* y_out,
    float* q_buf, float* k_buf, float* v_buf, float* beta_buf, float* g_buf, float* core_out_buf,
    int B, int m, int use_cuda_graph
) {
    GdnWorkspace ws{q_buf, k_buf, v_buf, beta_buf, g_buf, core_out_buf};
    cudaStream_t stream = 0;
    if (!use_cuda_graph) {
        launch_gdn_fused(
            (const __nv_bfloat16*)qkv_in, (const __nv_bfloat16*)z_in,
            (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
            (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_state_in,
            (__nv_bfloat16*)conv_state_out,
            (const __nv_bfloat16*)A_log, (const __nv_bfloat16*)dt_bias,
            (const __nv_bfloat16*)norm_w,
            S_in, S_out, slot_ids, d_commit_len, (__nv_bfloat16*)y_out, ws, B, m, stream
        );
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    cudaStream_t cap_stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    launch_gdn_fused(
        (const __nv_bfloat16*)qkv_in, (const __nv_bfloat16*)z_in,
        (const __nv_bfloat16*)a_in, (const __nv_bfloat16*)b_in,
        (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_state_in,
        (__nv_bfloat16*)conv_state_out,
        (const __nv_bfloat16*)A_log, (const __nv_bfloat16*)dt_bias,
        (const __nv_bfloat16*)norm_w,
        S_in, S_out, slot_ids, d_commit_len, (__nv_bfloat16*)y_out, ws, B, m, cap_stream
    );
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));
}

// ---- 2. HC C ABI ----
void run_hc_group_rmsnorm_c(const void* H_in, const void* w_norm, void* H_hat, int M) {
    launch_hc_group_rmsnorm((const __nv_bfloat16*)H_in, (const __nv_bfloat16*)w_norm, (__nv_bfloat16*)H_hat, M, 0);
    CUDA_CHECK(cudaGetLastError());
}

void run_hc_mid_silu_inject_c(const void* down_inj_raw, void* u_out, float* alpha_inj, int M, int stride_in) {
    launch_hc_mid_silu_inject((const __nv_bfloat16*)down_inj_raw, (__nv_bfloat16*)u_out, alpha_inj, M, stride_in, 0);
    CUDA_CHECK(cudaGetLastError());
}

void run_hc_post_up_stream_mix_c(const void* gate_logits, const void* H_hat, void* x_in, int M) {
    launch_hc_post_up_stream_mix((const __nv_bfloat16*)gate_logits, (const __nv_bfloat16*)H_hat, (__nv_bfloat16*)x_in, M, 0);
    CUDA_CHECK(cudaGetLastError());
}

void run_hc_fused_silu_wup_mix_bf16_c(
    const void* down_inj_raw, const void* W_up, const void* H_hat,
    void* x_in, float* alpha_inj, int M, int stride_in, int use_cuda_graph
) {
    if (!use_cuda_graph) {
        launch_hc_fused_silu_wup_mix_bf16(
            (const __nv_bfloat16*)down_inj_raw, (const __nv_bfloat16*)W_up,
            (const __nv_bfloat16*)H_hat, (__nv_bfloat16*)x_in, alpha_inj, M, stride_in, 0
        );
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    cudaStream_t cap_stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    launch_hc_fused_silu_wup_mix_bf16(
        (const __nv_bfloat16*)down_inj_raw, (const __nv_bfloat16*)W_up,
        (const __nv_bfloat16*)H_hat, (__nv_bfloat16*)x_in, alpha_inj, M, stride_in, cap_stream
    );
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));
}

void run_hc_fused_silu_wup_mix_fp8_c(
    const void* down_inj_raw, const void* W_up_fp8, const float* W_up_scale,
    const void* H_hat, void* x_in, float* alpha_inj, int M, int stride_in
) {
    launch_hc_fused_silu_wup_mix_fp8(
        (const __nv_bfloat16*)down_inj_raw, (const __nv_fp8_e4m3*)W_up_fp8, W_up_scale,
        (const __nv_bfloat16*)H_hat, (__nv_bfloat16*)x_in, alpha_inj, M, stride_in, 0
    );
    CUDA_CHECK(cudaGetLastError());
}

void run_hc_residual_inject_and_norm_c(
    const void* H_in, const void* block_out, const float* alpha_inj,
    const void* w_norm_next, void* H_out, void* H_hat_next, int M
) {
    launch_hc_residual_inject_and_norm(
        (const __nv_bfloat16*)H_in, (const __nv_bfloat16*)block_out, alpha_inj,
        (const __nv_bfloat16*)w_norm_next, (__nv_bfloat16*)H_out, (__nv_bfloat16*)H_hat_next, M, 0
    );
    CUDA_CHECK(cudaGetLastError());
}

// ---- 3. PLE C ABI (including real MADV_HUGEPAGE + cudaHostRegisterMapped zero-copy test!) ----
void* ple_alloc_mapped_host_table_c(uint64_t num_rows, void** out_dev_ptr) {
    PleMappedHostTable* tbl = new PleMappedHostTable();
    if (!tbl->allocate_and_register((size_t)num_rows)) {
        delete tbl;
        return nullptr;
    }
    *out_dev_ptr = tbl->dev_ptr;
    return tbl;
}

void* ple_get_host_ptr_c(void* handle) {
    return reinterpret_cast<PleMappedHostTable*>(handle)->host_ptr;
}

void ple_free_mapped_host_table_c(void* handle) {
    delete reinterpret_cast<PleMappedHostTable*>(handle);
}

void run_ple_hash_gather_c(
    const int64_t* input_ids, const int64_t* prev_in, int64_t* prev_out,
    const void* d_mapped_table, const int32_t* slot_ids, const int32_t* d_commit_len,
    void* ple_emb_out, int B, int m, uint64_t mod_rows, int use_cuda_graph
) {
    if (!use_cuda_graph) {
        launch_ple_hash_zerocopy_gather(
            input_ids, prev_in, prev_out, (const __nv_bfloat16*)d_mapped_table,
            slot_ids, d_commit_len, (__nv_bfloat16*)ple_emb_out, B, m, 0, mod_rows
        );
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    cudaStream_t cap_stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    launch_ple_hash_zerocopy_gather(
        input_ids, prev_in, prev_out, (const __nv_bfloat16*)d_mapped_table,
        slot_ids, d_commit_len, (__nv_bfloat16*)ple_emb_out, B, m, cap_stream, mod_rows
    );
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));
}

void run_ple_inject_fused_c(
    const void* key_raw, const void* value_in, const void* H_in,
    const void* w_nk, const void* w_nq, const void* w_nc,
    const void* conv_w, const void* conv_st_in, void* conv_st_out,
    const int32_t* slot_ids, const int32_t* d_commit_len,
    void* gv_scratch, void* gv_norm_scratch, void* H_out,
    int B, int m, int use_cuda_graph
) {
    if (!use_cuda_graph) {
        launch_ple_inject_fused(
            (const __nv_bfloat16*)key_raw, (const __nv_bfloat16*)value_in, (const __nv_bfloat16*)H_in,
            (const __nv_bfloat16*)w_nk, (const __nv_bfloat16*)w_nq, (const __nv_bfloat16*)w_nc,
            (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_st_in, (__nv_bfloat16*)conv_st_out,
            slot_ids, d_commit_len, (__nv_bfloat16*)gv_scratch, (__nv_bfloat16*)gv_norm_scratch,
            (__nv_bfloat16*)H_out, B, m, 0
        );
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    cudaStream_t cap_stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    launch_ple_inject_fused(
        (const __nv_bfloat16*)key_raw, (const __nv_bfloat16*)value_in, (const __nv_bfloat16*)H_in,
        (const __nv_bfloat16*)w_nk, (const __nv_bfloat16*)w_nq, (const __nv_bfloat16*)w_nc,
        (const __nv_bfloat16*)conv_w, (const __nv_bfloat16*)conv_st_in, (__nv_bfloat16*)conv_st_out,
        slot_ids, d_commit_len, (__nv_bfloat16*)gv_scratch, (__nv_bfloat16*)gv_norm_scratch,
        (__nv_bfloat16*)H_out, B, m, cap_stream
    );
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));
}

// ---- 4. Graph-Captured Precision Microbenchmark Suite (returns us/iter) ----
double bench_gdn_graph_us_c(int B, int m, int iters) {
    const int M = B * m;
    __nv_bfloat16 *qkv, *z, *a, *b, *cw, *cs_in, *cs_out, *alog, *dtb, *nw, *yout;
    float *S_in, *S_out, *qb, *kb, *vb, *bb, *gb, *co;
    CUDA_CHECK(cudaMalloc(&qkv, (size_t)M * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMalloc(&z,   (size_t)M * GDN_VAL_DIM * 2));
    CUDA_CHECK(cudaMalloc(&a,   (size_t)M * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMalloc(&b,   (size_t)M * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMalloc(&cw,  (size_t)GDN_CONV_KERNEL * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMalloc(&cs_in,  (size_t)B * GDN_CONV_STATE_LEN * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMalloc(&cs_out, (size_t)B * GDN_CONV_STATE_LEN * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMalloc(&alog, GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMalloc(&dtb,  GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMalloc(&nw,   GDN_HEAD_DIM * 2));
    CUDA_CHECK(cudaMalloc(&yout, (size_t)M * GDN_VAL_DIM * 2));
    CUDA_CHECK(cudaMalloc(&S_in,  (size_t)B * GDN_NUM_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * 4));
    CUDA_CHECK(cudaMalloc(&S_out, (size_t)B * GDN_NUM_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * 4));
    CUDA_CHECK(cudaMalloc(&qb, (size_t)M * GDN_KEY_DIM * 4));
    CUDA_CHECK(cudaMalloc(&kb, (size_t)M * GDN_KEY_DIM * 4));
    CUDA_CHECK(cudaMalloc(&vb, (size_t)M * GDN_VAL_DIM * 4));
    CUDA_CHECK(cudaMalloc(&bb, (size_t)M * GDN_NUM_V_HEADS * 4));
    CUDA_CHECK(cudaMalloc(&gb, (size_t)M * GDN_NUM_V_HEADS * 4));
    CUDA_CHECK(cudaMalloc(&co, (size_t)M * GDN_VAL_DIM * 4));
    CUDA_CHECK(cudaMemset(S_in, 0, (size_t)B * GDN_NUM_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * 4));
    CUDA_CHECK(cudaMemset(qkv, 0, (size_t)M * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMemset(z, 0, (size_t)M * GDN_VAL_DIM * 2));
    CUDA_CHECK(cudaMemset(a, 0, (size_t)M * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMemset(b, 0, (size_t)M * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMemset(cw, 0, (size_t)GDN_CONV_KERNEL * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMemset(cs_in, 0, (size_t)B * GDN_CONV_STATE_LEN * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMemset(alog, 0, GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMemset(dtb, 0, GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMemset(nw, 0, GDN_HEAD_DIM * 2));

    GdnWorkspace ws{qb, kb, vb, bb, gb, co};
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_gdn_fused(qkv, z, a, b, cw, cs_in, cs_out, alog, dtb, nw, S_in, S_out, nullptr, nullptr, yout, ws, B, m, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    for (int i = 0; i < 30; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    cudaFree(qkv); cudaFree(z); cudaFree(a); cudaFree(b); cudaFree(cw);
    cudaFree(cs_in); cudaFree(cs_out); cudaFree(alog); cudaFree(dtb); cudaFree(nw);
    cudaFree(yout); cudaFree(S_in); cudaFree(S_out);
    cudaFree(qb); cudaFree(kb); cudaFree(vb); cudaFree(bb); cudaFree(gb); cudaFree(co);
    return (ms * 1000.0) / iters;
}

double bench_hc_graph_us_c(int M, int mode, int iters) {
    // mode 0: group_rmsnorm, mode 1: residual_inject_and_norm,
    // mode 2: fused_silu_wup_mix_bf16, mode 3: fused_silu_wup_mix_fp8,
    // mode 4: mid_silu_inject + post_up_stream_mix (epilogues only)
    __nv_bfloat16 *H, *H_hat, *w_norm, *blk_out, *down_raw, *u_out, *W_up, *gate_log, *x_in;
    __nv_fp8_e4m3 *W_up_fp8;
    float *alpha_inj, *W_up_scale;
    CUDA_CHECK(cudaMalloc(&H, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&H_hat, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&w_norm, HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&blk_out, (size_t)M * HC_HIDDEN * 2));
    CUDA_CHECK(cudaMalloc(&down_raw, (size_t)M * HC_FUSED_OUT * 2));
    CUDA_CHECK(cudaMalloc(&u_out, (size_t)M * HC_LOWRANK * 2));
    CUDA_CHECK(cudaMalloc(&W_up, (size_t)HC_DIM * HC_LOWRANK * 2));
    CUDA_CHECK(cudaMalloc(&W_up_fp8, (size_t)HC_DIM * HC_LOWRANK));
    CUDA_CHECK(cudaMalloc(&W_up_scale, 64 * 2 * 4));
    CUDA_CHECK(cudaMalloc(&gate_log, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&x_in, (size_t)M * HC_HIDDEN * 2));
    CUDA_CHECK(cudaMalloc(&alpha_inj, (size_t)M * HC_COUNT * 4));
    CUDA_CHECK(cudaMemset(H, 0, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMemset(H_hat, 0, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMemset(w_norm, 0, HC_DIM * 2));
    CUDA_CHECK(cudaMemset(blk_out, 0, (size_t)M * HC_HIDDEN * 2));
    CUDA_CHECK(cudaMemset(down_raw, 0, (size_t)M * HC_FUSED_OUT * 2));
    CUDA_CHECK(cudaMemset(W_up, 0, (size_t)HC_DIM * HC_LOWRANK * 2));
    CUDA_CHECK(cudaMemset(W_up_fp8, 0, (size_t)HC_DIM * HC_LOWRANK));
    CUDA_CHECK(cudaMemset(W_up_scale, 0, 64 * 2 * 4));
    CUDA_CHECK(cudaMemset(gate_log, 0, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMemset(alpha_inj, 0, (size_t)M * HC_COUNT * 4));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    if (mode == 0) {
        launch_hc_group_rmsnorm(H, w_norm, H_hat, M, stream);
    } else if (mode == 1) {
        launch_hc_residual_inject_and_norm(H, blk_out, alpha_inj, w_norm, H, H_hat, M, stream);
    } else if (mode == 2) {
        launch_hc_fused_silu_wup_mix_bf16(down_raw, W_up, H_hat, x_in, alpha_inj, M, HC_FUSED_OUT, stream);
    } else if (mode == 3) {
        launch_hc_fused_silu_wup_mix_fp8(down_raw, W_up_fp8, W_up_scale, H_hat, x_in, alpha_inj, M, HC_FUSED_OUT, stream);
    } else {
        launch_hc_mid_silu_inject(down_raw, u_out, alpha_inj, M, HC_FUSED_OUT, stream);
        launch_hc_post_up_stream_mix(gate_log, H_hat, x_in, M, stream);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    for (int i = 0; i < 30; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    cudaFree(H); cudaFree(H_hat); cudaFree(w_norm); cudaFree(blk_out); cudaFree(down_raw);
    cudaFree(u_out); cudaFree(W_up); cudaFree(W_up_fp8); cudaFree(W_up_scale);
    cudaFree(gate_log); cudaFree(x_in); cudaFree(alpha_inj);
    return (ms * 1000.0) / iters;
}

// Cold-GDDR7 Multi-Layer CUDA-Graph Benchmark: ALL 30 distinct GDN layers in ONE graph!
// (30 * 2 MiB R + 30 * 2 MiB W = 120 MiB > 96 MiB L2 cache -> 100% genuine GDDR7!)
double bench_gdn_30L_cold_ms_c(int B, int m, int iters) {
    const int NL = 30;
    const int M = B * m;
    __nv_bfloat16 *qkv, *z, *a, *b, *cw, *cs_in, *cs_out, *alog, *dtb, *nw, *yout;
    float *S_in, *S_out, *qb, *kb, *vb, *bb, *gb, *co;
    const size_t s_layer_elems = (size_t)B * GDN_NUM_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM;
    const size_t cs_layer_elems = (size_t)B * GDN_CONV_STATE_LEN * GDN_CONV_DIM;
    CUDA_CHECK(cudaMalloc(&qkv, (size_t)M * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMalloc(&z,   (size_t)M * GDN_VAL_DIM * 2));
    CUDA_CHECK(cudaMalloc(&a,   (size_t)M * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMalloc(&b,   (size_t)M * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMalloc(&cw,  (size_t)NL * GDN_CONV_KERNEL * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMalloc(&cs_in,  (size_t)NL * cs_layer_elems * 2));
    CUDA_CHECK(cudaMalloc(&cs_out, (size_t)NL * cs_layer_elems * 2));
    CUDA_CHECK(cudaMalloc(&alog, (size_t)NL * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMalloc(&dtb,  (size_t)NL * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMalloc(&nw,   (size_t)NL * GDN_HEAD_DIM * 2));
    CUDA_CHECK(cudaMalloc(&yout, (size_t)M * GDN_VAL_DIM * 2));
    CUDA_CHECK(cudaMalloc(&S_in,  (size_t)NL * s_layer_elems * 4));
    CUDA_CHECK(cudaMalloc(&S_out, (size_t)NL * s_layer_elems * 4));
    CUDA_CHECK(cudaMalloc(&qb, (size_t)M * GDN_KEY_DIM * 4));
    CUDA_CHECK(cudaMalloc(&kb, (size_t)M * GDN_KEY_DIM * 4));
    CUDA_CHECK(cudaMalloc(&vb, (size_t)M * GDN_VAL_DIM * 4));
    CUDA_CHECK(cudaMalloc(&bb, (size_t)M * GDN_NUM_V_HEADS * 4));
    CUDA_CHECK(cudaMalloc(&gb, (size_t)M * GDN_NUM_V_HEADS * 4));
    CUDA_CHECK(cudaMalloc(&co, (size_t)M * GDN_VAL_DIM * 4));
    CUDA_CHECK(cudaMemset(S_in, 0, (size_t)NL * s_layer_elems * 4));
    CUDA_CHECK(cudaMemset(cs_in, 0, (size_t)NL * cs_layer_elems * 2));
    CUDA_CHECK(cudaMemset(qkv, 0, (size_t)M * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMemset(z, 0, (size_t)M * GDN_VAL_DIM * 2));
    CUDA_CHECK(cudaMemset(a, 0, (size_t)M * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMemset(b, 0, (size_t)M * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMemset(cw, 0, (size_t)NL * GDN_CONV_KERNEL * GDN_CONV_DIM * 2));
    CUDA_CHECK(cudaMemset(alog, 0, (size_t)NL * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMemset(dtb, 0, (size_t)NL * GDN_NUM_V_HEADS * 2));
    CUDA_CHECK(cudaMemset(nw, 0, (size_t)NL * GDN_HEAD_DIM * 2));

    GdnWorkspace ws{qb, kb, vb, bb, gb, co};
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph; cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < NL; ++l) {
        launch_gdn_fused(
            qkv, z, a, b,
            cw + (size_t)l * GDN_CONV_KERNEL * GDN_CONV_DIM,
            cs_in + (size_t)l * cs_layer_elems,
            cs_out + (size_t)l * cs_layer_elems,
            alog + (size_t)l * GDN_NUM_V_HEADS,
            dtb + (size_t)l * GDN_NUM_V_HEADS,
            nw + (size_t)l * GDN_HEAD_DIM,
            S_in + (size_t)l * s_layer_elems,
            S_out + (size_t)l * s_layer_elems,
            nullptr, nullptr, yout, ws, B, m, stream
        );
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    for (int i = 0; i < 15; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    cudaFree(qkv); cudaFree(z); cudaFree(a); cudaFree(b); cudaFree(cw);
    cudaFree(cs_in); cudaFree(cs_out); cudaFree(alog); cudaFree(dtb); cudaFree(nw);
    cudaFree(yout); cudaFree(S_in); cudaFree(S_out);
    cudaFree(qb); cudaFree(kb); cudaFree(vb); cudaFree(bb); cudaFree(gb); cudaFree(co);
    return (double)ms / iters;
}

// Cold-GDDR7 81-HC CUDA-Graph Benchmark: ALL 81 distinct HC modules in ONE graph!
// (81 * 2.10 MB = 170 MB FP8 / 340 MB BF16 > 96 MiB L2 cache -> 100% genuine GDDR7!)
double bench_hc_81M_cold_ms_c(int M, int fp8_mode, int iters) {
    const int NH = 81;
    __nv_bfloat16 *H, *H_hat, *w_norm, *blk_out, *down_raw, *W_up, *x_in;
    __nv_fp8_e4m3 *W_up_fp8;
    float *alpha_inj, *W_up_scale;
    const size_t wup_elems = (size_t)HC_DIM * HC_LOWRANK;
    CUDA_CHECK(cudaMalloc(&H, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&H_hat, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&w_norm, (size_t)NH * HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&blk_out, (size_t)M * HC_HIDDEN * 2));
    CUDA_CHECK(cudaMalloc(&down_raw, (size_t)M * HC_FUSED_OUT * 2));
    CUDA_CHECK(cudaMalloc(&x_in, (size_t)M * HC_HIDDEN * 2));
    CUDA_CHECK(cudaMalloc(&alpha_inj, (size_t)M * HC_COUNT * 4));
    W_up = nullptr; W_up_fp8 = nullptr; W_up_scale = nullptr;
    if (fp8_mode) {
        CUDA_CHECK(cudaMalloc(&W_up_fp8, (size_t)NH * wup_elems));
        CUDA_CHECK(cudaMalloc(&W_up_scale, (size_t)NH * 128 * 4));
        CUDA_CHECK(cudaMemset(W_up_fp8, 0, (size_t)NH * wup_elems));
        CUDA_CHECK(cudaMemset(W_up_scale, 0, (size_t)NH * 128 * 4));
    } else {
        CUDA_CHECK(cudaMalloc(&W_up, (size_t)NH * wup_elems * 2));
        CUDA_CHECK(cudaMemset(W_up, 0, (size_t)NH * wup_elems * 2));
    }
    CUDA_CHECK(cudaMemset(H, 0, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMemset(H_hat, 0, (size_t)M * HC_DIM * 2));
    CUDA_CHECK(cudaMemset(w_norm, 0, (size_t)NH * HC_DIM * 2));
    CUDA_CHECK(cudaMemset(blk_out, 0, (size_t)M * HC_HIDDEN * 2));
    CUDA_CHECK(cudaMemset(down_raw, 0, (size_t)M * HC_FUSED_OUT * 2));
    CUDA_CHECK(cudaMemset(alpha_inj, 0, (size_t)M * HC_COUNT * 4));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph; cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_hc_group_rmsnorm(H, w_norm, H_hat, M, stream);
    for (int h = 0; h < NH; ++h) {
        if (fp8_mode) {
            launch_hc_fused_silu_wup_mix_fp8(down_raw, W_up_fp8 + (size_t)h * wup_elems, W_up_scale + (size_t)h * 128,
                                             H_hat, x_in, (h < NH - 1) ? alpha_inj : nullptr, M, HC_FUSED_OUT, stream);
        } else {
            launch_hc_fused_silu_wup_mix_bf16(down_raw, W_up + (size_t)h * wup_elems,
                                              H_hat, x_in, (h < NH - 1) ? alpha_inj : nullptr, M, HC_FUSED_OUT, stream);
        }
        if (h < NH - 1) {
            launch_hc_residual_inject_and_norm(H, blk_out, alpha_inj, w_norm + (size_t)(h + 1) * HC_DIM, H, H_hat, M, stream);
        }
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    for (int i = 0; i < 15; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    cudaFree(H); cudaFree(H_hat); cudaFree(w_norm); cudaFree(blk_out); cudaFree(down_raw);
    if (W_up) cudaFree(W_up); if (W_up_fp8) cudaFree(W_up_fp8); if (W_up_scale) cudaFree(W_up_scale);
    cudaFree(x_in); cudaFree(alpha_inj);
    return (double)ms / iters;
}

void bench_ple_graph_us_c(int B, int m, int iters, double* out_gather_us, double* out_inject_us) {
    // Allocate a realistic 2 GiB (8,388,608 rows x 256B) MADV_HUGEPAGE + cudaHostRegisterMapped table!
    const uint64_t bench_rows = 8388608ULL; // 2 GiB pinned hugepage table
    PleMappedHostTable tbl;
    if (!tbl.allocate_and_register(bench_rows)) {
        fprintf(stderr, "Failed to allocate 2 GiB mapped host PLE table\n");
        exit(1);
    }
    // Touch pages so hugepages are physically faulted in
    memset(tbl.host_ptr, 0x3C, (size_t)bench_rows * PLE_HEAD_DIM * 2);

    const int M = B * m;
    int64_t *d_ids, *d_prev_in, *d_prev_out;
    __nv_bfloat16 *ple_emb, *key_raw, *val_in, *H_in, *H_out, *wnk, *wnq, *wnc, *cw, *cs_in, *cs_out, *gv, *gvn;
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t)M * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_prev_in, (size_t)B * 2 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_prev_out, (size_t)B * 2 * sizeof(int64_t)));
    std::vector<int64_t> h_ids(M), h_prev(B * 2, PLE_EOS_TOKEN_ID);
    for (int i = 0; i < M; ++i) h_ids[i] = 1000 + i * 7919;
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), (size_t)M * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev_in, h_prev.data(), (size_t)B * 2 * sizeof(int64_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&ple_emb, (size_t)M * PLE_EMBED_DIM * 2));
    CUDA_CHECK(cudaMalloc(&key_raw, (size_t)M * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&val_in,  (size_t)M * PLE_HIDDEN * 2));
    CUDA_CHECK(cudaMalloc(&H_in,    (size_t)M * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&H_out,   (size_t)M * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&wnk,     PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&wnq,     PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&wnc,     PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&cw,      PLE_CONV_KERNEL * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&cs_in,   (size_t)B * PLE_CONV_HIST * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&cs_out,  (size_t)B * PLE_CONV_HIST * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&gv,      (size_t)M * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMalloc(&gvn,     (size_t)M * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMemset(key_raw, 0, (size_t)M * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMemset(val_in,  0, (size_t)M * PLE_HIDDEN * 2));
    CUDA_CHECK(cudaMemset(H_in,    0, (size_t)M * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMemset(wnk, 0, PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMemset(wnq, 0, PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMemset(wnc, 0, PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMemset(cw,  0, PLE_CONV_KERNEL * PLE_HC_DIM * 2));
    CUDA_CHECK(cudaMemset(cs_in, 0, (size_t)B * PLE_CONV_HIST * PLE_HC_DIM * 2));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    // 1. Bench zero-copy hash + gather
    {
        cudaGraph_t g; cudaGraphExec_t ex;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_ple_hash_zerocopy_gather(d_ids, d_prev_in, d_prev_out, tbl.dev_ptr, nullptr, nullptr, ple_emb, B, m, stream, bench_rows);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ex, g, 0));
        for (int i = 0; i < 30; ++i) CUDA_CHECK(cudaGraphLaunch(ex, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(ex, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        *out_gather_us = (ms * 1000.0) / iters;
        cudaGraphExecDestroy(ex); cudaGraphDestroy(g);
    }

    // 2. Bench fused gate + dilated conv1d + residual add
    {
        cudaGraph_t g; cudaGraphExec_t ex;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_ple_inject_fused(key_raw, val_in, H_in, wnk, wnq, wnc, cw, cs_in, cs_out, nullptr, nullptr, gv, gvn, H_out, B, m, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ex, g, 0));
        for (int i = 0; i < 30; ++i) CUDA_CHECK(cudaGraphLaunch(ex, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(ex, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        *out_inject_us = (ms * 1000.0) / iters;
        cudaGraphExecDestroy(ex); cudaGraphDestroy(g);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(stream);
    cudaFree(d_ids); cudaFree(d_prev_in); cudaFree(d_prev_out);
    cudaFree(ple_emb); cudaFree(key_raw); cudaFree(val_in); cudaFree(H_in); cudaFree(H_out);
    cudaFree(wnk); cudaFree(wnq); cudaFree(wnc); cudaFree(cw);
    cudaFree(cs_in); cudaFree(cs_out); cudaFree(gv); cudaFree(gvn);
}

} // extern "C"
