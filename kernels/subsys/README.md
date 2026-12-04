# Qwen4-35B-A3B SM120 Non-MoE Critical-Path Kernels (`kernels_subsys`)

Production-ready, 100% CUDA-Graph-safe `.cuh` headers compiled and verified on `rtx5090-testbed` (RTX 5090 D, `sm_120a`, CUDA 13.2, **0 bytes register spill** across all 14 kernels) against exact PyTorch FP32 reference (`modeling_qwen4_moe.py` in `python3`).

## Files
- `gdn_fused.cuh`: Fused Gated DeltaNet (`conv1d K=4, dim=8192` + SiLU + Q/K FP32 L2-norm + `beta/g` + single-pass multi-token `m=1..16` FP32 state recurrence for MTP & DFlash2 + 1-centered `w` sigmoid `RMSNormGated` + `GGUF_MODULO_GVA` compile-time toggle for HF `vh>>1` vs Strata/GGUF `vh&15`). Adaptive SM120 dispatch: `TV=8` (256 CTAs) for `B < 4`; fully-fused single-kernel (`32*B` CTAs) for `B >= 4` batched API.
- `hc_fused.cuh`: Fused 4-Stream Hyper-Connections (`GroupRMSNorm 1+w`, super-fused `hc_residual_inject_and_norm`, mega-fused `hc_fused_silu_wup_mix_{fp8,bf16}` with compile-time `M=1,2,3,4,5,8` weight reuse + PTX `__nv_fp8x2_e4m3`, plus standalone `hc_mid_silu_inject` + vectorized `hc_post_up_stream_mix` epilogues for `M >= 16` Tensor Core GEMM).
- `ple_zerocopy.cuh`: `PleMappedHostTable` (`MADV_HUGEPAGE` + `cudaHostRegisterMapped`), bit-exact SplitMix64 GPU hash (`23703573157769, 20109073645365, 8052911324071`) + 16 primes + `eos=248044` reset + zero-copy PCIe Gen5 16-row gather, fused signed-sqrt gate + 3 GroupRMSNorms + dilated `k=4, d=3` causal depthwise conv1d (`9`-step state) + residual add.
- `test_subsys.cu` & `verify_subsys.py`: C ABI test wrapper + PyTorch FP32 numerical parity, MTP partial-accept `d_commit_len` rollback, CUDA Graph bit-exactness, and cold-GDDR7 multi-layer benchmarks.

## Build & Verify
```bash
nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler -fPIC test_subsys.cu -o libsubsys_test.so
/opt/hyperstrata/bench/with_gpu_lock.sh --strict-idle --tag subsys-kern -- \
    python3 /opt/hyperstrata/kernels_subsys/verify_subsys.py
```

## Verified Parity & Cold-GDDR7 SM120 Latencies (RTX 5090 D)
All tests pass with **`graph_diff = 0.0e+00`** (bit-exact CUDA Graph capture/replay) and exact MTP `d_commit_len` rollback (`commit=0, 2, m`):

| Subsystem | Numerical Parity vs PyTorch FP32 | Cold-GDDR7 `B=1, m=1` | Cold-GDDR7 MTP `m=4` / DFlash2 `m=8, 16` | Cold-GDDR7 Batched API (`B=8 / 64`) |
| :--- | :--- | ---: | ---: | ---: |
| **`gdn_fused.cuh`** (30 layers) | `S_fp32 <= 8.94e-8` (1–2 ULP), `conv_st = 0.0`, `y mean = 6.0e-4` (BF16 1-ULP) | **0.202 ms** (`6.73 µs/L`) | `m=4`: **0.303 ms** · `m=8`: **0.448 ms** · `m=16`: **0.749 ms** *(4×/8×/16× state R/W cut)* | **0.633 ms** (`1,641 GB/s`) / **5.445 ms** (`1,525 GB/s`) |
| **`hc_fused.cuh`** (81 HCs, FP8 `W_up`+ResNorm) | `inj <= 1.19e-7`, `wup_fp8 <= 3.90e-3`, `res_norm <= 3.91e-3` | **0.429 ms** (`5.29 µs/HC`) | `m=4`: **0.690 ms** · `m=8`: **1.079 ms** *(for `M>=16` use TC GEMM + `4.1 µs` epilogues)* | `4.10 µs` epilogues (`hc_mid`+`hc_post`) + TC GEMM |
| **`ple_zerocopy.cuh`** (Layer 1, 2 GiB Hugepage) | `gather = 0.0` (bit-exact w/ EOS=248044), `prev_rb = 0`, `H <= 9.77e-3` | **4.10 µs** gather *(hidden)* + **6.15 µs** inject | `m=4`: **4.10 + 8.19 µs** · `m=8`: **4.10 + 12.28 µs** · `m=16`: **4.21 + 18.31 µs** | `B=8`: **4.10 + 6.15 µs** · `B=64`: **8.99 + 12.29 µs** |
