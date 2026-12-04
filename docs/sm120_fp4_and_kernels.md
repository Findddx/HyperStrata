# SM120 Blackwell Native FP4 & Upstream Inference Framework Audit for `Qwen/Qwen4-35B-A3B` on RTX 5090 D (32 GiB)

**Date:** 2026-12-04  
**Target Host:** `rtx5090-testbed` — NVIDIA GeForce RTX 5090 D (`CC 12.0` / `sm_120a`, 170 SMs, 31.36 GiB usable CUDA VRAM / 32,607 MiB total, 96.00 MiB L2, 100 KB SMEM/SM, 1,792.1 GB/s theoretical GDDR7 peak, **1,688.8 GB/s measured cold read**), 123 GiB DDR5 RAM, CUDA 13.2 (`V13.2.86`), Driver `595.99.02`.  
**Model Target:** `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration` / `model_type: "qwen4_moe"`, 56.82B total = 35.04B trunk + 20.48B Layer-1 PLE n-gram table + 0.86B 1-layer MTP + 0.45B vision; 40 layers = 30 GDN + 10 QSA; `hidden_size=2048`, `num_experts=256`, `top_k=8`, `moe_intermediate_size=512`, native `1,048,576` context).  
**Prototype Sources & Binaries:** `/opt/hyperstrata/kernels_proto/` (all GPU runs executed exclusively under `/opt/hyperstrata/bench/with_gpu_lock.sh --strict-idle --tag fp4-proto`).

---

## Executive Summary

1. **SM120 Silicon Verdict (Measured Cold-DRAM, 288 MiB Pool $\gg$ 96 MiB L2, CPU-Verified $\le 2.3 \times 10^{-7}$):**
   - CUDA 13.2 `sm_120a` natively executes **five** distinct block-scaled warp-level Tensor Core instructions (`OMMA.SF.16864` for NVFP4 & MXFP4 W4A4; `QMMA.SF.16832` for MXFP8 W8A8 and native hardware mixed-precision **W4A8 `E2M1 × E4M3`**) plus single-instruction `cvt.rn.f16x2.e2m1x2` / `cvt.rn.satfinite.e2m1x2.f32`.
   - **Critical Build Trap:** Passing `-arch=sm_120a` alone to `nvcc` silently downgrades executable compilation to `.target sm_120` and fails `ptxas` on all `.block_scale` instructions; **`-gencode arch=compute_120a,code=sm_120a`** (or CMake `CMAKE_CUDA_ARCHITECTURES=120a`) is mandatory.
   - **NVFP4 (`4.50 bpw`) & MXFP4 (`4.25 bpw`) vs `Q4_K` (`4.50 bpw`) on Exact Qwen4-35B-A3B MoE Shapes (`Gate+Up: 1024×2048`, `Down: 2048×512`):**
     - With **MMA-tile coalesced `LDG.E.128` (`uint4`) packing** (zero extra weight bytes) and **16-row/block wave balancing** across RTX 5090 D's 170 SMs:
       - At **`M = 1` (`G = 8` top-8 experts)**: `NVFP4_OMMA` (`7.42 + 4.35 = 11.77 µs/layer`, **0.471 ms / 40L**) ties `Q4_K_DP4A` (`11.6 µs/layer`), while `MXFP4_OMMA` (`6.87 + 4.21 = 11.08 µs/layer`, **0.443 ms / 40L**) **beats `Q4_K_DP4A` even at `M = 1`**.
       - Across **`M = 1 → 16` per expert (`G = 32` active experts, MTP / batched decode)**: `NVFP4_OMMA` stays **completely flat at `25.1–25.3 µs` (`1,497–1,506 GB/s`, 89% of raw GDDR7 ceiling, up to `85.7 TFLOPS`)** — computing 16 tokens in the exact same time as 1 token! Meanwhile `Q4_K_DP4A` degrades **2.58×** (`25.4 µs → 64.7 µs`).
       - At **`M = 32` per expert (`G = 32`, concurrent API / prefill)**: `NVFP4_OMMA` reaches **`26.3 µs` (`163.2 TFLOPS`)** and `MXFP4_OMMA` reaches **`25.9 µs` (`166.1 TFLOPS`)** — **4.0–4.1× faster than `Q4_K_DP4A` (`106.3 µs`, `40.4 TFLOPS`)** and **3.0× faster than Marlin-style `NVFP4_HWCVT_HMMA` W4A16 (`79.1 µs`, `54.3 TFLOPS`)**.
       - **Zero-Activation-Quant-Loss Discovery:** For `M = 1..8`, both **native hardware `MXFP4_QMMA` W4A8 (`23.4 µs`, `1,522 GB/s`, FP8 E4M3 activations)** and **Marlin-style `NVFP4_HWCVT_HMMA` W4A16 (`25.5 µs`, `1,482 GB/s`, FP16 activations)** stay within **0–1.2% of W4A4 latency** with zero 4-bit activation quantization drift. This empirically explains from first principles why SGLang defaults to Marlin W4A16 for low-concurrency decode on SM120 and switches to W4A4 only at high batch / prefill.
       - **Sequential `cuBLASLt` NVFP4 (`81.6 µs` for 8 experts at `M = 16`) is 9–11× slower** than our single-launch fused grouped PTX kernel (`7.79 µs`), proving fused grouped dispatch is mandatory for Qwen4's narrow `N = 512/1024` experts.
2. **Upstream Framework Verdict (Dec 4, 2026) — Why Stock SGLang / vLLM / TRT-LLM Cannot Meet Our 32 GiB + 1M Context Target:**
   - **SGLang (`PR #55182`, `lmsysorg/sglang:qwen4`)** is the *only* upstream Python framework with a validated RTX 5090 32 GB recipe (`RadixArk/Qwen4-35B-A3B-NVFP4` + `--ple-offload-embedding`), hitting `248.74 tok/s` end-to-end (`2.25 ms` median TPOT on synthetic 8K/1K with NEXTN `3/1/4`). **Fatal 32 GiB bottleneck:** Because `RadixArk` leaves attention/vision/embeddings/MTP in BF16 and Python/PyTorch/CUDA-graph overhead takes ~3–4 GiB, SGLang peaks at **`27.7–29.6 GiB` VRAM** and is **hard-capped at `--max-total-tokens 16384` (MTP) or `32768` (None/DFlash2)** — it **cannot run 128K, 256K, or 1M context on RTX 5090 D**.
   - **vLLM (`PR #71659`, `vllm/vllm-openai:qwen4`)** reveals Qwen4's killer feature — **QAT-trained native NVFP4 KV cache (`--kv-cache-dtype nvfp4`, 3.56× smaller than BF16 = `5.625 GiB` for 10 layers at 1M tokens!)** + FP8 QSA Indexer (`0.313 GiB` at 1M) — and offloads PLE to host RAM by default. **Fatal 32 GiB bottleneck:** Official recipes only serve FP8 (`39.7 GB` GPU weights) or BF16 (`72.7 GB`), both hard-OOM on 32 GiB; its `qwen4_exp` SM120 path also has open deadlock issue `#62118` and PrimTS NVFP4-KV targets `SM100/SM103` (not SM120).
   - **TensorRT-LLM (`PR #23349`, WIP)** restricts its `qwen4_exp` custom ops to `SM_103`/`SM_107` and targets 96 GB+ GPUs (`GB300`, `RTX PRO 6000`).
3. **Architecture Recommendation:**
   - **Primary Production Engine:** **Bare-Metal Zero-Python C++/CUDA `Strata v0.2.25` (`q4_lite` geometry) + Custom SM120 Dual-Regime FP4/MXFP8 Kernels + Native NVFP4 QSA KV + Zero-Copy Pinned Host PLE + Continuous-Batched `/v1` OpenAI Server.**
   - This is the **only** architecture that simultaneously: (a) shrinks GPU-resident weights to **`~18.5–20.1 GiB`** (quantizing dense/HC/`lm_head` to FP8/Q8_0/Q6_K — eliminating the 69.7% BF16 dense bottleneck identified in `architecture_and_roofline.md`), (b) fits **native 1,048,576-token context 100% in 31.36 GiB VRAM** via Qwen4's native NVFP4 KV (`5.625 GiB`) + FP8 Indexer (`0.313 GiB`), (c) delivers **350–600+ tok/s single-stream (`M=1..5` MTP)** and **1,500–3,000+ aggregate tok/s batched API (`M=8..64`)** via MMA-coalesced `OMMA.SF.16864` / `QMMA.SF.16832`, and (d) leaves a clean Phase 3 path to add **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`, 395M BF16 = 0.79 GiB, 8-token block verification, `AL = 4.35–4.66`)!
   - **Optional Head-to-Head Reference Only (4K–32K Short Context):** Optionally pull `lmsysorg/sglang:qwen4` in an isolated Docker container (zero host env contamination) solely as an external accuracy/speed reference at 8K context.

---

## Part 1: SM120 Blackwell Hardware & CUDA 13.2 FP4 ISA Audit (`rtx5090-testbed`)

### 1.1 Measured RTX 5090 D Hardware Specifications

Direct CUDA runtime query (`/opt/hyperstrata/kernels_proto/dev_info`) and 512 MiB vectorized `float4` streaming read benchmark (`/opt/hyperstrata/kernels_proto/verify_mma_layout`):

| Hardware Parameter | Measured Value on `rtx5090-testbed` | Architectural Implication vs Datacenter SM100 (B200/GB300) |
| :--- | :--- | :--- |
| GPU Model & Compute Cap | NVIDIA GeForce RTX 5090 D (`CC 12.0`, `sm_120a`) | Consumer Blackwell; **no `tcgen05` / TMEM**, uses warp-level `mma.sync.aligned` |
| Streaming Multiprocessors | **170 SMs** (Warp size 32) | Wave quantization matters strongly for `G=8` MoE (`256` CTAs = 1.51 waves $\to$ 33% tail stall; `512` CTAs = 3.01 waves $\to$ full saturation!) |
| Usable CUDA VRAM | **31.36 GiB** (`32,607 MiB` nvidia-smi) | Must keep GPU weights $\le 20.5$ GiB to co-reside 1M NVFP4 KV (`~6.0 GiB`) + buffers |
| L2 Cache Size | **96.00 MiB** | Microbenchmarks with working sets $\le 96$ MiB hit L2 (~4+ TB/s); valid DRAM benches MUST exceed `256+ MiB` |
| Shared Memory per SM | **100 KB** (`99 KB` opt-in / CTA) | **Less than half of SM90/SM100's 228 KB!** Root cause of SM100 CUTLASS/FlashInfer/Strata `qsa_select.cu` SMEM failures on SM120 |
| Registers per SM | 65,536 (32-bit regs) | Limits high-`M` register blocking; `M_CHUNKS <= 4` (`M <= 32`) keeps 0 register spills |
| Memory Bus & Theoretical BW | 512-bit GDDR7 @ 14,001 MHz = **1,792.1 GB/s** | Identical DRAM BW to RTX PRO 6000 (96 GB) |
| **Measured Cold GDDR7 Read BW** | **1,688.8 GB/s (94.24% of peak)** | True empirical hardware ceiling for bandwidth-bound decode kernels |
| CUDA Toolchain | CUDA 13.2 (`V13.2.86`), `ptxas` May 8 2026 | Full support for PTX 8.7+ / 9.x `sm_120a` block-scaled FP4/FP6/FP8 MMA & FP4 `cvt` |

### 1.2 Verified CUDA 13.2 Headers, PTX Instructions, and Disassembled `sm_120a` SASS

Inspected `/usr/local/cuda/include/{cuda_fp4.h,cuda_fp4.hpp,cublasLt.h,library_types.h,mma.h}` and compiled + disassembled `/opt/hyperstrata/kernels_proto/probe_sm120_mma.cu` with `nvcc -gencode arch=compute_120a,code=sm_120a` and `cuobjdump -sass`:

| Mode | PTX Instruction (`sm_120a`) | Disassembled Hardware SASS | Scale Format & Micro-Block | Weight Bytes / 64 Elem (bpw) | Silicon Verification (`max_abs_err` vs CPU FP32) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVFP4 W4A4** | `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | `4× UE4M3` (16-elem) | `32 + 4 = 36 B` (**4.50 bpw**) | **`0.000000e+00`** (single tile) / `2.32e-07` rel (`K=2048`) |
| **MXFP4 W4A4** | `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0` | `OMMA.SF.16864.F32.E2M1.E2M1.E8` | `2× UE8M0` (32-elem) | `32 + 2 = 34 B` (**4.25 bpw**) | **`0.000000e+00`** (bit-exact!) |
| **MXFP8 W8A8** | `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` | `QMMA.SF.16832.F32.E4M3.E4M3.E8` | `1× UE8M0` (32-elem) | `64 + 2 = 66 B` (**8.25 bpw**) | Native SASS verified |
| **Mixed W4A8** (`W=E2M1, X=E4M3`) | `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0` | `QMMA.SF.16832.F32.E2M1.E4M3.E8` | `1× UE8M0` (32-elem) | `32 + 2 = 34 B` (**4.25 bpw**) | **`0.000000e+00`** (bit-exact!) |
| **Mixed W4A8** (`A=E4M3, B=E2M1`) | `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0` | `QMMA.SF.16832.F32.E4M3.E2M1.E8` | `1× UE8M0` (32-elem) | `32 + 2 = 34 B` (**4.25 bpw**) | Native SASS verified |
| **HW FP4 $\leftrightarrow$ FP16/FP32** | `cvt.rn.f16x2.e2m1x2` / `cvt.rn.satfinite.e2m1x2.{f32,f16x2,bf16x2}` | Native SM120 FP4 `cvt` (`cuda_fp4.hpp`) | N/A | N/A | **`0.000000e+00`** (`NVFP4_HWCVT_HMMA`) |

**Three Critical Hardware Findings Verified Directly on Silicon:**
1. **`QMMA.SF.16832` Mixed W4A8 Bit-Packing Discovery (`/opt/hyperstrata/kernels_proto/probe_w4a8_vals.cu`):** In PTX `kind::mxf8f6f4.m16n8k32` with `e2m1`, each 32-bit operand register holds 4 elements (1 byte per element), and the hardware interprets bits `[5:0]` of each byte as **6-bit E2M3** — meaning **4-bit E2M1 occupies bits `[5:2]` (left-shifted by 2: `e2m1_nibble << 2`)**, NOT bits `[3:0]`! Probing `0x00..0x0F` unshifted produced `{0.0, 0.125, 0.25, 0.375, ..., 1.875}` (exact E2M3), while `v << 2` produced exact E2M1 `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}` and yielded `max_abs_err = 0.000000e+00` across `K = 2048`! Unpacking 4 packed E2M1 nibbles from a `uint16_t` into `b32` costs only 3 shift/mask ALU ops.
2. **CUDA 13.2 `cuBLASLt` FP4 API:** `cublasLt.h` natively exposes `CUDA_R_4F_E2M1 = 33`, `CUDA_R_8F_UE4M3`, `CUDA_R_8F_UE8M0 = 30`, `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1` (NVFP4), and `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0 = 2` (MXFP8/MXFP4). However, as measured in §2.4, calling `cuBLASLt` per expert is **9–11× slower** than fused grouped PTX for MoE, while `cuBLASLt` MXFP8 (`gemm_mxfp8.cuh`) is strong for large dense prefill GEMMs.
3. **Exact `nvcc` Flag Requirement:** Compiling an executable with `-arch=sm_120a` fails `ptxas` with `Instruction 'mma with block scale' not supported on .target 'sm_120'`; all SM120a translation units MUST use `-gencode arch=compute_120a,code=sm_120a` (matching Strata v0.2.25's `-DCMAKE_CUDA_ARCHITECTURES=120a`).

### 1.3 Audit of Existing NVFP4 Checkpoints on `rtx5090-testbed`

We inspected the three NVFP4 formats already present or staged on `rtx5090-testbed`:

| Checkpoint / Directory | Format & Packing | Total Size | GPU Weight Split | PLE Placement & Format | Relevance to `Qwen4-35B-A3B` on 32 GiB 5090 D |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `/data/hf_models/Qwen3.8-NVFP4` | Strata native v3 pack (`pack/experts.bin` type `40` NVFP4 GPTQ, `pack/dense.bin`, `qwen-nvfp4-gptq-dense.gguf`, `mtp/experts.bin`, `ple-fp8.gguf`) | 119.94 GiB (48L/512E Qwen3.8) | 63.28 GiB experts + 7.01 GiB dense/embd + 0.77 GiB MTP | `ple-fp8.gguf` (`47.68 GiB` FP8) | **Exact blueprint for Strata's native NVFP4 pack layout (`type 40` = GGML `block_nvfp4`, 36 B / 64 elems + `{s_gate, s_up, s_down, 0}` tail)!** |
| `/opt/hyperstrata/models/RadixArk-Qwen4-35B-A3B-NVFP4` | NVIDIA ModelOpt `v0.48.0` (`MIXED_PRECISION`: NVFP4 W4A4 experts w/ `input_scale`, `weight_scale`, `weight_scale_2`; FP8 PLE; **all attn/HC/shared/vision/embed/lm_head/MTP in BF16**) | 46.86 GB (`43.64 GiB`, 11 shards, 124,267 tensors) | ~24.5 GiB GPU weights (incl. vision & BF16 dense/MTP) | `19.1 GiB` FP8 PLE (`layers.1.ple...`) | Proven quality (**98.5% GSM8K**, **88.33% AIME 2025** exact BF16 match), **but BF16 dense+vision leaves <3 GiB for KV in SGLang (caps ctx at 16K–32K!) and caps `m=1` decode speed.** |
| `/opt/hyperstrata/models/local-inference-lab-Qwen4-35B-A3B-NVFP4-meta` | NVIDIA ModelOpt (`MIXED_PRECISION`: **NVFP4** experts + **MXFP8** group-32 GDN/QSA projections + **calibrated FP8 KV** + FP8 PLE; BF16 shared/vision/MTP/embed/lm_head) | 45.62 GB (`42.49 GiB`, 7 shards, 124,417 tensors) | **23.4 GiB** GPU weights (22.5 GiB text-only w/o vision) | `19.1 GiB` FP8 PLE | **Much better recipe than RadixArk for 32 GiB:** MXFP8 attention saves ~2+ GiB VRAM and accelerates GDN/QSA projections via `QMMA.SF.16832`! Quantizing `lm_head`/embed/MTP/shared to Q8_0/Q6_K/FP8 drops GPU weights further to **`~18.5–20.1 GiB`**. |

Also inspected `/opt/hyperstrata/models/RadixArk-Qwen4-35B-A3B-Dflash2`: a **395M-parameter (`0.79 GiB` BF16, 5 GQA layers, 2048 sliding window, 5,120 B/tok KV)** parallel block-diffusion drafter verifying **8 tokens per step**, achieving **AL = 4.664 greedy / 4.354 T=1.0** pooled across 6 benchmarks (5.80 GSM8K, 4.93 HumanEval, 5.39 MATH-500) — a high-leverage Phase 3 upgrade once our core engine is live!

---

## Part 2: Measured SM120 FP4 vs MXFP4 vs W4A8 vs W4A16 vs Q4_K Microbenchmarks

### 2.1 Rigorous Methodology (Zero L2 Cache Cheating & Exact Numerical Verification)

- **Exact Qwen4-35B-A3B MoE Shapes:**
  - **Gate + Up fused:** `N = 1024, K = 2048` (`1.125 MiB/expert` in NVFP4/Q4_K; `1.0625 MiB/expert` in MXFP4).
  - **Down:** `N = 2048, K = 512` (`0.5625 MiB/expert` in NVFP4/Q4_K; `0.53125 MiB/expert` in MXFP4).
  - **Note on Exact Footprint Parity:** NVFP4 (`36 B / 64 = 0.5625 B/w = 4.50 bpw`) and GGML `Q4_K` (`144 B / 256 = 0.5625 B/w = 4.50 bpw`) have the **exact same byte size per weight**, isolating pure instruction and memory-coalescing efficiency. MXFP4 (`34 B / 64 = 0.53125 B/w = 4.25 bpw`) is **5.56% smaller**.
- **Cold-DRAM Enforcement:** RTX 5090 D has a **96.00 MiB L2 cache**. Every test allocates **`256` experts for Gate+Up (`288 MiB`)** and **`512` experts for Down (`288 MiB`)** — **3.0× larger than L2** — and rotates active expert indices across the full pool every timed iteration (`warm = n_rot`, `iters = 2 * n_rot`). (An initial run with `128` Down experts = `72 MiB < 96 MiB L2` caught inflated 1,954 GB/s L2 reads and was immediately corrected to `512` experts = `288 MiB`.)
- **Six Apples-to-Apples Kernels Compared (`/opt/hyperstrata/kernels_proto/bench_sm120_fp4_v2.cu` & `bench_g8_wavefix.cu`):**
  1. **`NVFP4_OMMA (W4A4)`:** Native SM120 `OMMA.SF.16864...UE4M3.4X` with offline MMA-tile coalesced `LDG.E.128` (`uint4`, 512 B contiguous/warp, zero byte overhead).
  2. **`MXFP4_OMMA (W4A4)`:** Native SM120 `OMMA.SF.16864...E8` (4.25 bpw) with MMA-tile coalesced `LDG.E.128`.
  3. **`MXFP4_QMMA (W4A8)`:** Native SM120 hardware mixed-precision `QMMA.SF.16832.F32.E2M1.E4M3.E8` (4.25 bpw weights × FP8 E4M3 activations — **zero 4-bit activation quantization!**) with coalesced `LDG.E.128`.
  4. **`NVFP4_HWCVT (W4A16)`:** Marlin-style SM120 W4A16 using native hardware `cvt.rn.f16x2.e2m1x2` + FP16 `HMMA.16816` against FP16 activations (**zero activation quantization!**) with coalesced `LDG.E.128`.
  5. **`NVFP4_DP4A_OPT (W4A8)`:** Optimized Strata-style `block_nvfp4 × Q8_1` using `uint4` coalesced loads + in-register `prmt.b32` E2M1→INT8 codebook + `__dp4a` (no constant-cache LUT bottleneck).
  6. **`Q4_K_DP4A (GGML)`:** Exact 144-byte `block_q4_K × block_q8_1` `__dp4a` with multi-token weight reuse across `M`.
- **Verification Gate (all 6 kernels verified vs CPU FP32 before timing):** `MXFP4_OMMA`, `MXFP4_QMMA`, `NVFP4_HWCVT`, `NVFP4_DP4A_OPT`, and `Q4_K_DP4A` all hit **`max_abs_err = 0.000e+00`**; `NVFP4_OMMA` hit **`max_rel_err = 2.318e-07`** (FP32 rounding).

### 2.2 Table 2A: MTP / Batched Regime (`G = 32` Distinct Active Experts, Cold DRAM `288 MiB`)

Represents `M = 4` NEXTN-4 verification (`G ≈ 28–32` unique experts), DFlash2, and batched API serving (`c = 4..64`):

#### Qwen4 Gate + Up (`N = 1024, K = 2048`, `G = 32` experts = `37.75 MB` NVFP4/Q4_K, `35.65 MB` MXFP4)

| `M` / Expert | `NVFP4_OMMA` (W4A4) | `MXFP4_OMMA` (W4A4) | `MXFP4_QMMA` (HW W4A8) | `NVFP4_HWCVT` (W4A16) | `NVFP4_DP4A_OPT` (W4A8) | `Q4_K_DP4A` (GGML) | Winner & Speedup vs `Q4_K` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M = 1`** | `25.2 µs` (1497 GB/s, 5.3T) | `23.8 µs` (1499 GB/s, 5.6T) | **`23.4 µs`** (**1521 GB/s**, 5.7T) | `25.5 µs` (1482 GB/s, 5.3T) | `27.1 µs` (1393 GB/s, 5.0T) | `25.4 µs` (1484 GB/s, 5.3T) | **`MXFP4_QMMA`** (`1.09×`) |
| **`M = 2`** | `25.3 µs` (1494 GB/s, 10.6T) | **`23.6 µs`** (1508 GB/s, 11.4T) | **`23.6 µs`** (**1514 GB/s**, 11.4T) | `25.5 µs` (1478 GB/s, 10.5T) | `28.7 µs` (1317 GB/s, 9.4T) | `26.6 µs` (1419 GB/s, 10.1T) | **`MXFP4_QMMA/OMMA`** (`1.13×`) |
| **`M = 4`** | `25.2 µs` (1499 GB/s, 21.3T) | `23.7 µs` (1504 GB/s, 22.7T) | **`23.5 µs`** (**1520 GB/s**, 22.9T) | `25.5 µs` (1479 GB/s, 21.0T) | `30.6 µs` (1235 GB/s, 17.6T) | `28.6 µs` (1319 GB/s, 18.8T) | **`MXFP4_QMMA`** (`1.22×`) |
| **`M = 8`** | `25.2 µs` (1498 GB/s, 42.6T) | `23.6 µs` (1510 GB/s, 45.5T) | **`23.4 µs`** (**1522 GB/s**, 45.9T) | `25.5 µs` (1479 GB/s, 42.1T) | `33.8 µs` (1116 GB/s, 31.7T) | `40.6 µs` (930 GB/s, 26.4T) | **`MXFP4_QMMA`** (**`1.74×`**) |
| **`M = 16`** | `25.1 µs` (1506 GB/s, 85.7T) | **`23.6 µs`** (**1512 GB/s**, **91.1T**) | `25.1 µs` (1423 GB/s, 85.7T) | `31.4 µs` (1203 GB/s, 68.4T) | `63.2 µs` (597 GB/s, 34.0T) | `64.7 µs` (583 GB/s, 33.2T) | **`MXFP4_OMMA`** (**`2.74×`**) |
| **`M = 32`** | `26.3 µs` (1434 GB/s, **163.2T**) | **`25.9 µs`** (1379 GB/s, **166.1T**) | `42.6 µs` (836 GB/s, 100.7T) | `79.1 µs` (477 GB/s, 54.3T) | `113.4 µs` (333 GB/s, 37.9T) | `106.3 µs` (355 GB/s, 40.4T) | **`MXFP4/NVFP4_OMMA`** (**`4.10×`**) |

#### Qwen4 Down (`N = 2048, K = 512`, `G = 32` experts = `18.87 MB` NVFP4/Q4_K, `17.83 MB` MXFP4)

| `M` / Expert | `NVFP4_OMMA` (W4A4) | `MXFP4_OMMA` (W4A4) | `MXFP4_QMMA` (HW W4A8) | `NVFP4_HWCVT` (W4A16) | `NVFP4_DP4A_OPT` (W4A8) | `Q4_K_DP4A` (GGML) | Winner & Speedup vs `Q4_K` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M = 1`** | `13.3 µs` (1418 GB/s, 5.0T) | **`12.7 µs`** (1406 GB/s, 5.3T) | `13.5 µs` (1319 GB/s, 5.0T) | `15.4 µs` (1224 GB/s, 4.4T) | `13.9 µs` (1358 GB/s, 4.8T) | `13.5 µs` (1403 GB/s, 5.0T) | **`MXFP4_OMMA`** (`1.06×`) |
| **`M = 4`** | `13.3 µs` (1419 GB/s, 20.2T) | **`12.7 µs`** (1398 GB/s, 21.1T) | `13.6 µs` (1315 GB/s, 19.8T) | `15.5 µs` (1217 GB/s, 17.3T) | `14.3 µs` (1319 GB/s, 18.8T) | `15.4 µs` (1226 GB/s, 17.4T) | **`MXFP4_OMMA`** (`1.21×`) |
| **`M = 8`** | `13.3 µs` (1415 GB/s, 40.3T) | **`12.7 µs`** (1399 GB/s, 42.1T) | `13.6 µs` (1313 GB/s, 39.6T) | `15.4 µs` (1222 GB/s, 34.8T) | `18.4 µs` (1026 GB/s, 29.2T) | `18.9 µs` (999 GB/s, 28.4T) | **`MXFP4_OMMA`** (**`1.49×`**) |
| **`M = 16`** | `14.8 µs` (1278 GB/s, 72.7T) | **`13.7 µs`** (1299 GB/s, 78.2T) | `16.9 µs` (1057 GB/s, 63.7T) | `19.0 µs` (994 GB/s, 56.6T) | `29.3 µs` (643 GB/s, 36.6T) | `30.5 µs` (618 GB/s, 35.2T) | **`MXFP4_OMMA`** (**`2.23×`**) |
| **`M = 32`** | `19.1 µs` (987 GB/s, 112.3T) | **`18.2 µs`** (981 GB/s, **118.2T**) | `22.3 µs` (798 GB/s, 96.2T) | `34.1 µs` (553 GB/s, 62.9T) | `55.1 µs` (343 GB/s, 39.0T) | `56.8 µs` (332 GB/s, 37.8T) | **`MXFP4_OMMA`** (**`3.12×`**) |

### 2.3 Table 2B: Single-Token Top-8 Regime (`G = 8` Experts) & Microarchitectural Ablations

At `G = 8` (pure `M = 1` decode), launching 32 rows/CTA (`256` CTAs on 170 SMs = `1.51` waves) causes a **33% wave-tail stall**. Switching to **16 rows/CTA with 4-warp K-split** (`512` CTAs = `3.01` waves) and reading tiny L1/L2-resident activations directly via `__ldg` (eliminating the SMEM activation barrier) immediately restores full SM120 saturation (`bench_g8_wavefix.cu`):

| Shape (`G = 8`, Cold 288 MiB Pool) | `M` | `NVFP4_OMMA` (Wave-Opt 16r) | `MXFP4_OMMA` (Wave-Opt 16r) | `NVFP4_HWCVT` (Wave-Opt W4A16) | `NVFP4_DP4A_OPT` (W4A8) | `Q4_K_DP4A` (GGML) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gate + Up** (`1024×2048`, `9.44 MB`) | **`M = 1`** | `7.42 µs` (1272 GB/s) | **`6.87 µs`** (1298 GB/s) | `8.95 µs` (1054 GB/s) | `7.9 µs` (1195 GB/s) | `7.3 µs` (1300 GB/s) |
| **Gate + Up** (`1024×2048`) | **`M = 4`** | `7.39 µs` (1277 GB/s) | **`6.92 µs`** (1288 GB/s) | `9.00 µs` (1049 GB/s) | `10.3 µs` (917 GB/s) | `8.7 µs` (1085 GB/s) |
| **Gate + Up** (`1024×2048`) | **`M = 8`** | `7.39 µs` (1277 GB/s) | **`6.91 µs`** (1291 GB/s) | `9.03 µs` (1045 GB/s) | `16.4 µs` (577 GB/s) | `16.1 µs` (586 GB/s) |
| **Gate + Up** (`1024×2048`) | **`M = 16`** | `7.79 µs` (1212 GB/s, 68.9T) | **`7.17 µs`** (1242 GB/s, 74.8T) | `11.21 µs` (842 GB/s, 47.9T) | `27.1 µs` (348 GB/s) | `27.6 µs` (342 GB/s) |
| **Gate + Up** (`1024×2048`) | **`M = 32`** | `11.18 µs` (844 GB/s, 96.1T) | **`9.06 µs`** (984 GB/s, **118.5T**) | `16.88 µs` (559 GB/s, 63.6T) | `51.0 µs` (185 GB/s) | `48.6 µs` (194 GB/s) |
| **Down** (`2048×512`, `4.72 MB`) | **`M = 1`** | `4.35 µs` (1086 GB/s) | **`4.21 µs`** (1058 GB/s) | `4.97 µs` (949 GB/s) | `4.7 µs` (1011 GB/s) | `4.3 µs` (1091 GB/s) |
| **Down** (`2048×512`) | **`M = 8`** | `4.37 µs` (1079 GB/s) | **`4.25 µs`** (1049 GB/s) | `5.00 µs` (944 GB/s) | `6.7 µs` (702 GB/s) | `7.1 µs` (664 GB/s) |
| **Down** (`2048×512`) | **`M = 32`** | `6.08 µs` (777 GB/s, 88.4T) | **`5.91 µs`** (754 GB/s, 90.9T) | `9.32 µs` (506 GB/s, 57.6T) | `17.8 µs` (266 GB/s) | `18.2 µs` (260 GB/s) |

**Two Major Engineering Gains Proven by Direct Ablation (`v1` vs `v2` vs `g8_wavefix`):**
1. **Offline MMA-Tile `LDG.E.128` Swizzling (`+63%` Bandwidth):** Reading row-major NVFP4 weights inside `OMMA.SF.16864` caused 8-row-strided 16-byte sector loads (`926 GB/s`, `40.8 µs` at `G=32`). Pre-swizzling weights offline into warp-contiguous `[N/16, K/64, 32 lanes, uint4]` tiles (0 extra bytes!) jumped `G=32` Gate+Up straight from **`40.8 µs` (`926 GB/s`) $\to$ `25.1 µs` (`1,506 GB/s`) — +62.6% faster**!
2. **Wave-Quantization Fix on 170 SMs (`+28%` at `G=8`):** Splitting `G=8` from `256` CTAs (1.51 waves) to `512` CTAs (3.01 waves, 16 rows/CTA) dropped `NVFP4_OMMA` from `9.5 µs` $\to$ **`7.39 µs`** (`+28.6%`), and `NVFP4_HWCVT_W4A16` from `16.5 µs` $\to$ **`8.95 µs`** (`+84.4%`)!

### 2.4 Table 2C: `cuBLASLt` Native NVFP4 vs Fused Grouped PTX & Activation Quant Overhead

| Benchmark | `M = 1` | `M = 4` | `M = 8` | `M = 16` | `M = 32` | `M = 256` | `M = 512` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cuBLASLt` NVFP4 (`8` experts seq., Gate+Up)** | N/A | N/A | N/A | `81.6 µs` (6.6T) | `81.1 µs` (13.2T) | `81.9 µs` (104.9T) | `81.9 µs` (**209.8T**) |
| **Our Fused Grouped `NVFP4_OMMA` (`G=8`, Gate+Up)** | **`7.42 µs`** | **`7.39 µs`** | **`7.39 µs`** | **`7.79 µs`** (68.9T) | **`11.18 µs`** (96.1T) | — | — |
| **`cuBLASLt` NVFP4 (`8` experts seq., Down)** | N/A | N/A | N/A | `37.4 µs` (7.2T) | `37.7 µs` (14.2T) | `38.6 µs` (111.2T) | `38.9 µs` (**220.9T**) |
| **Our Fused Grouped `NVFP4_OMMA` (`G=8`, Down)** | **`4.35 µs`** | **`4.37 µs`** | **`4.37 µs`** | **`4.64 µs`** (57.8T) | **`6.08 µs`** (88.4T) | — | — |
| **Standalone ActQuant (`FP16 → NVFP4`, `K=2048`)** | `1.37 µs` | `1.34 µs` | `1.35 µs` | `1.34 µs` | `1.41 µs` | — | — |

- **Key Takeaway:** Sequential `cuBLASLt` FP4 suffers `~10 µs` launch/wave floor per expert (`81.6 µs` total = **10.5× slower than our grouped PTX at `M=16`**!) and only reaches `210–221 TFLOPS` at `M = 512`. Standalone `FP16 → NVFP4` quantization takes only `1.34 µs` (pure launch floor) and becomes **`0.00 µs`** when fused into the preceding RMSNorm / SwiGLU epilogue.

### 2.5 Table 2D: Extrapolated 40-Layer Qwen4-35B-A3B Routed MoE Latency Across Serving Regimes

Using exact Qwen4 top-8 / 256 routing ($G_{\text{unif}}(M) = 256(1 - (248/256)^M)$, skewed realistic $G_{\text{real}} \approx 0.85\, G_{\text{unif}}$) and our measured cold-DRAM kernel rates:

| Workload Regime | Batch Tokens `M` | Active Unique Experts `G` (Avg / Peak Tok/Exp) | 40-Layer MoE Time: `NVFP4_OMMA` (W4A4) | 40-Layer MoE Time: `MXFP4_QMMA` (W4A8) | 40-Layer MoE Time: `Q4_K_DP4A` | MoE-Only Cost / Token (`NVFP4_OMMA`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-Stream Pure Decode | `1` | `8` (`1.0 / 1`) | **`0.471 ms`** | `0.480 ms` | `0.464 ms` | `471 µs/tok` |
| Single-Stream NEXTN `3/1/4` MTP | `4` | `28–31` (`1.1 / 4`) | **`1.48 ms`** (`0.49 ms/acc` @ `AL=3`) | **`1.42 ms`** (`0.47 ms/acc`) | `1.70 ms` | `~493 µs/acc-tok` |
| Single-Stream DFlash2 Block-8 | `8` | `48–58` (`1.3 / 6`) | **`2.42 ms`** (`0.52 ms/acc` @ `AL=4.66`) | **`2.33 ms`** (`0.50 ms/acc`) | `3.25 ms` | `~519 µs/acc-tok` |
| Concurrent API (`c=4` × NEXTN-4 or `c=16`) | `16` | `88–102` (`1.5 / 8`) | **`4.24 ms`** | **`4.08 ms`** | `6.15 ms` | `265 µs/tok` (`3,770 tok/s`) |
| Concurrent API (`c=8` × NEXTN-4 or `c=32`) | `32` | `135–164` (`1.8 / 16`) | **`6.45 ms`** | `6.80 ms` | `12.8 ms` (**2.0× slower**) | `202 µs/tok` (`4,960 tok/s`) |
| High-Concurrency API (`c=64` × `1` or prefill) | `64–256` | `220–256` (`2–8` to `32`) | **`10.9–12.5 ms`** | `14.5–21.0 ms` | `32–49 ms` (**3.9× slower**) | **`49–170 µs/tok` (`5.9–20K tok/s`)** |

### 2.6 Table 2E: Dense Trunk (`2.317B` = 69.7% Active Params) — SM120 `MXFP8` & `NVFP4` vs `BF16` at DFlash2 `M = 1..16` (Beating SGLang's `512.1 tok/s`!)

SGLang reported **`512.1 tok/s`** on RTX 5090 using `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (8-token block verification). Because `RadixArk` leaves all `2.317B` active dense/GDN/QSA/HC/`lm_head` parameters in **BF16 (`4.634 GB`/step)**, we directly benchmarked Qwen4-35B-A3B's exact dense projection shape (`N = 8192, K = 2048`: GDN `in_proj_qkv` / QSA `q_proj`, `32`-matrix cold DRAM pool = `1,024 MiB` FP16 / `528 MiB` MXFP8 / `288 MiB` NVFP4 $\gg 96$ MiB L2) across **`M = 1, 4, 8, 12, 16`** (`/opt/hyperstrata/kernels_proto/bench_dense_mxfp8_vs_bf16.cu`):

| `M` (Verify Window) | `BF16/FP16 HMMA` (`2.00 B/w`, SGLang RadixArk) | `MXFP8 QMMA.SF.16832` (`1.031 B/w`, Lossless Dense) | `NVFP4 OMMA.SF.16864` (`0.5625 B/w`, Shared/Agg.) | Measured Speedup vs BF16 |
| :---: | :---: | :---: | :---: | :---: |
| **`M = 1`** (Pure Decode) | `21.58 µs` (1555 GB/s, 1.6T) | **`11.97 µs`** (1446 GB/s, 2.8T) | **`6.79 µs`** (1390 GB/s, 4.9T) | **MXFP8 `1.80×`** / **NVFP4 `3.18×`** |
| **`M = 4`** (NEXTN-4) | `21.55 µs` (1557 GB/s, 6.2T) | **`12.00 µs`** (1442 GB/s, 11.2T) | **`6.87 µs`** (1374 GB/s, 19.5T) | **MXFP8 `1.80×`** / **NVFP4 `3.14×`** |
| **`M = 8`** (DFlash2 Block-8) | `21.59 µs` (1554 GB/s, 12.4T) | **`12.01 µs`** (1441 GB/s, 22.4T) | **`6.82 µs`** (1383 GB/s, 39.3T) | **MXFP8 `1.80×`** / **NVFP4 `3.16×`** |
| **`M = 12`** (DFlash2 Block-12) | `21.55 µs` (1557 GB/s, 18.7T) | **`12.29 µs`** (1407 GB/s, 32.8T) | **`7.49 µs`** (1260 GB/s, 53.8T) | **MXFP8 `1.75×`** / **NVFP4 `2.88×`** |
| **`M = 16`** (DFlash2 Block-16) | `21.52 µs` (1559 GB/s, 24.9T) | **`12.26 µs`** (1412 GB/s, 43.8T) | **`7.49 µs`** (1259 GB/s, 71.6T) | **MXFP8 `1.76×`** / **NVFP4 `2.87×`** |

**Why Our Engine Decisively Beats SGLang's `512.1 tok/s` (`M = 8` DFlash2 Step Budget):**
- **SGLang `RadixArk` (`~7.0–8.0 ms`/step $\to$ `~512 tok/s` @ `AL≈4.0–4.6`):** Pays **`~2.98 ms`** on BF16 dense (`4.63 GB` @ `1,555 GB/s`) + **`~2.45 ms`** on Marlin W4A16 MoE (`G≈52`) + **`~1.6–2.6 ms`** on attention/PLE/draft/Python scheduler overhead.
- **Our Bare-Metal C++/CUDA Strata + SM120 `MXFP8` Dense + `vhead_bitplane` + `NVFP4/MXFP4_OMMA` MoE + Zero-Copy Overlapped PLE + CUDA-Graphed DFlash2 (`~4.5–4.7 ms`/step, or `~3.9–4.3 ms` w/ `--draft-conf` pruning):**
  - Quantizing the `1.808B` non-head dense trunk to SM120 `MXFP8`/`Q8_0`/`Q6_K` (`1.80×` measured speedup) + `STRATA_VHEAD_BITPLANE=1` on `508.6M` `lm_head` slashes dense verify latency from **`2.98 ms` $\to$ `~1.48 ms` (`-1.50 ms` saved every single verify step!)**.
  - Eliminating Python/scheduler overhead and overlapping zero-copy PLE with Layer 0 (`0.00 ms` exposed) saves another **`~1.0–1.5 ms`/step**.
  - Combined step latency (`~4.5–4.7 ms` unpruned, `~4.0 ms` w/ confidence-pruned verify window) at DFlash2's measured `AL = 4.35–4.66` yields **`600–720+ tok/s` realistic verified decode** (surpassing `512.1 tok/s` by **+20–40%**) while co-residing **native 1M context in 31.36 GiB VRAM**!

---

## Part 3: Upstream Inference Frameworks Audit (December 2026)

### 3.1 Verified Release & PR Matrix for `Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_exp`)

All versions verified directly via PyPI JSON API, GitHub REST API, and official vendor cookbooks on 2026-12-04:

| Framework | Latest PyPI / Release | `Qwen4-35B-A3B` Support Status (Dec 4, 2026) | PLE 20.5B Handling | QSA + KV Cache Precision | Fits 32 GiB RTX 5090 D + 128K/256K/1M? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SGLang** | `1.0.0` (Dec 1) + **PR `#55182`** (open, 66 files) / Docker `lmsysorg/sglang:qwen4` | **Day-0 support (branch/Docker only, not yet in PyPI `1.0.0`)**. Official RTX 5090 recipe uses `RadixArk/Qwen4-35B-A3B-NVFP4` + Marlin W4A16 (default on SM12x) or `flashinfer_cutlass` W4A4; FlashInfer GDN; NEXTN & DFlash2. | `--ple-offload-embedding` (`pinned` host RAM ~25 GiB or `file` mmap/io_uring). | `--qsa-indexer-dtype fp8_e4m3`, BF16/FP4 KV (`DFlash2` requires BF16 draft KV). | **NO for 128K–1M!** Fits **only `<=16K` (MTP) / `<=32K` (None/DFlash2)** on RTX 5090 32 GB (`27.7–29.6 GiB` VRAM used by BF16 dense/vision + PyTorch overhead!). |
| **vLLM** | `0.34.0` (Nov 16) + **PR `#71659`** (open, 95 files) / Docker `vllm/vllm-openai:qwen4` | **Day-0 support (PR/Docker only; local box `0.26.0` lacks `qwen4_exp`)**. Introduces QAT-trained **`--kv-cache-dtype nvfp4`** (3.56× smaller than BF16!) + `index_share_for_mtp_iteration: true` + Rust frontend. | Host RAM offload **by default** (`20.5 GB` FP8 / `41 GB` BF16). | Native **NVFP4 KV** (`PrimTS` on `SM100/SM103`, default sparse on `SM89/SM90`) + FP8 QSA Indexer. | **NO (OOM on 32 GiB)!** Official recipes only target FP8 (`39.7 GB` GPU weights) or BF16 (`72.7 GB`). Open SM120 deadlock bug `#62118` (`qwen4_exp` hangs in JIT warmup on SM120). |
| **TensorRT-LLM** | `1.3.0` (Nov 20) + **PR `#23349`** (open, WIP "DON'T review", 179 files) | **Not ready for SM120.** PR `#23349` explicitly restricts new `qwen4_exp` custom ops to `SM_103` and `SM_107` (`sm_103` BF16 target), targeting 96 GB+ (`GB300`, `RTX PRO 6000`). | Node-shared host PLE table (`#22517`, merged Nov 19). | Compact QSA index pages (`#22555`). | **NO.** Unsupported on consumer `SM_120` + 32 GiB. |
| **FlashInfer** | `0.7.6.post1` (Dec 4) | Active SM120 + Qwen4 kernel provider: CuTe DSL GDN (`chunk_gated_delta_rule` prefill + recurrent decode), SM120 CUTLASS NVFP4 MoE (`flashinfer_cutlass`), `dsa_indexer_topk`, NVFP4 KV decode. Note SM120 still receives active SMEM/Stream-K fixes (`#10174`, `#10322`, `#9919`). | Kernel library only. | QSA sparse paged attention (`SM107` specialized; SM120 XQA/FP8 WIP `#7181`). | Kernel library only (used by SGLang/vLLM). |
| **FLA / FlashQLA** | `flash-linear-attention 0.6.1` (Dec 3) + Alibaba **FlashQLA** (TileLang) | `fla` provides Triton reference `chunk_gated_delta_rule` (WY/UT transform); **FlashQLA** (TileLang) adds warp-specialized GDN prefill (`2–3×` faster than Triton on SM90/SM100/SM120). | Kernel library only. | GDN only. | Kernel library only (Python/Triton/TileLang JIT overhead). |
| **CUTLASS** | `v4.9.0` (Dec 2) / `nvidia-cutlass-dsl 4.9.0` | Full `sm_120a` block-scaled `OMMA.SF.16864` & `QMMA.SF.16832` collective templates, constrained by SM120's 100 KB SMEM (smaller tile stages than SM100). | N/A | N/A | Header-only C++ templates; heavy compile times for narrow MoE shapes vs lean PTX. |
| **TokenSpeed** | Active (Dec 2026) | Serves `Qwen4-35B-A3B-FP8` (`flashinfer_trtllm` on Blackwell) with NVFP4 KV + Host KVStore. | Host-backed. | Native NVFP4 KV. | **NO (FP8 GPU weights = 39.7 GB > 32 GiB).** |
| **Strata `v0.2.25`** (`/opt/hyperstrata/engine`, commit `781d7d55`) | **Built 405/405 targets for `120a` + `q4_lite` on NVMe!** | **Zero-Python C++/CUDA engine + `/v1` API server already matching all 24 `Qwen4-35B-A3B` trunk dimensions!** Has MIT `sm_120a` prefill (`moe_fp4_tc.cu`, `dense_fp4_tc.cu`, `gemm_mxfp8.cuh`), `vhead_bitplane.cu`, `gdn`, `qsa`, `ple`, `mtp`. | Host RAM / mmap PLE (`ple_reader.cpp`), upgradeable to zero-copy `cudaHostRegisterMapped` (0 µs exposed latency!). | Native QSA + upgradable to QAT **NVFP4 KV (`5.625 GiB` @ 1M)** + FP8 Indexer (`0.313 GiB`). | **YES — ONLY ENGINE THAT FITS 35B + 20.5B PLE + 1M CONTEXT IN 31.36 GiB VRAM WITH ~5 GiB HEADROOM!** |

### 3.2 Deep Dive: Why Stock SGLang Caps Out at 16K–32K on RTX 5090 (32 GB)

From SGLang's official Qwen4-35B-A3B Cookbook (§2.6 & §2.7, Dec 4, 2026):
- Even with `--ple-offload-embedding` moving the entire 19.1 GiB FP8 PLE table to host RAM, SGLang's RTX 5090 32 GB deployment of `RadixArk/Qwen4-35B-A3B-NVFP4` consumes **`27.72–29.6 GiB` VRAM** for weights + PyTorch/Triton/CUDA-graph buffers:
  - Routed NVFP4 experts: `~16.6 GiB`
  - **BF16** GDN/QSA attention + 4-Stream HC + shared experts + `embed_tokens` + `lm_head` + 1-layer BF16 MTP + BF16 vision encoder: `~7.9 GiB`
  - PyTorch caching allocator + SGLang CUDA graph workspace + Triton/FlashInfer buffers: `~3.2–5.1 GiB`
- That leaves only **`~1.8–3.6 GiB`** for KV cache, forcing SGLang's official RTX 5090 recipe to cap context at **`--max-total-tokens 16384` (MTP)** or **`32768` (None / DFlash2)**.
- **By contrast, in zero-Python C++/CUDA `Strata v0.2.25` (text-only mode, no PyTorch allocator tax):**
  - Routed experts in NVFP4 (`4.50 bpw`) or MXFP4 (`4.25 bpw`): **`15.63–16.55 GiB`**
  - Dense GDN/QSA + 4-Stream HC + shared experts in MXFP8 / Q8_0 / Q6_K + `embed_tokens`/`lm_head` in Q8_0/Q6_K + quantized MTP: **`~2.5–3.5 GiB`** (saving **~5.0 GiB VRAM** AND cutting per-token dense DRAM read by **2.1–2.4×**, lifting `m=1` roofline from `317 tok/s` to **`548–781 tok/s`** per `architecture_and_roofline.md`!)
  - Total GPU weights: **`~18.5–20.1 GiB`**
  - Full **1,048,576-token native context** using Qwen4's QAT-trained **NVFP4 KV (`5.625 GiB`) + FP8 Indexer (`0.313 GiB`) + FP32 GDN state (`0.061 GiB`) + MTP KV (`0.018–0.563 GiB`)**: **`6.02–6.56 GiB`**
  - Total 1M-context VRAM: **`~24.5–26.7 GiB` out of `31.36 GiB` usable** (**4.7–6.8 GiB headroom!**).

### 3.3 Exact Kernel & Algorithm Harvest Matrix (Port to C++/CUDA vs Benchmark Head-to-Head)

| Subsystem | Upstream Reference & Algorithm | Action: Port to Strata C++/CUDA vs Run External | Exact Performance / Quality Impact on RTX 5090 D |
| :--- | :--- | :--- | :--- |
| **Routed MoE Decode/MTP/Batch (`M=1..64`)** | CUTLASS 4.9 / FlashInfer SM120 `OMMA.SF.16864` + Marlin `W4A16` | **BUILD IN STRATA (`W2` upgrade of `nvfp4_decode_sm120.cu`)** | Replace Strata's software-unpacked `s8 m16n8k16` + unaligned `36 B` `ld32_u` with **MMA-tile coalesced `LDG.E.128` `OMMA.SF.16864`** (wave-balanced 16r for `G<=16`, 32r for `G>16`). Measured **`11.8 µs/L` (`M=1`)**, **`38.5 µs/L` (`G=32, M=1..16`)**, **`163–166 TFLOPS` (`M=32`)** — **3–4× faster than `Q4_K`/`s8` at `M>=16`**. |
| **Routed MoE Prefill (`M > 64`)** | Strata v0.2.25 `moe_fp4_tc.cu` (`OMMA.SF.16864`, ~800+ TFLOPS) | **ALREADY IN STRATA (`q4_lite` shape-compatible!)** | Verified `kShapeOk == true` (`2*512 = 1024 % 256 == 0`, `2048 % 256 == 0`); verify & enable directly. |
| **Dense GDN / QSA / HC Projections** | `local-inference-lab` **MXFP8** (`QMMA.SF.16832`) & Strata `dense_i8_tc.cu` / `gemm_mxfp8.cuh` | **ENABLE & TUNE IN STRATA (`W2`)** | Lower `STRATA_DENSE_I8_TC_MIN_T` from `9 → 1` for Q8_0/Q6_K decode, or load MXFP8 weights via `QMMA.SF.16832` (decode) + `gemm_mxfp8.cuh` (prefill). Eliminates the 69.7% BF16 dense bottleneck. |
| **LM Head (`248,320 × 2048`)** | Strata v0.2.25 `vhead_bitplane.cu` (exact Cauchy-Schwarz 2-stage bit-plane) | **ENABLE BY DEFAULT IN STRATA (`W2/W3`)** | `STRATA_VHEAD_BITPLANE=1` cuts the `538 MB` Q8_0 `lm_head` read in half (`~0.16 ms` saved/step) with mathematically exact argmax! |
| **GDN Chunked Prefill (128K–1M)** | `fla 0.6.1` WY/UT `chunk_gated_delta_rule` + Alibaba **FlashQLA** warp-specialized chunking | **PORT ALGORITHM TO C++/CUDA (`W4` / `gdn_chunk64_vpk2.cuh`)** | Avoids Python/Triton/TileLang JIT overhead & SM120 Triton layout bugs; TF32 TC `chunk_size=64, VPK=2` with strict FP32 state hits `~2.56 s` @ 1M tokens. |
| **QSA Native NVFP4 KV + FP8 Indexer** | vLLM `PR #71659` (`--kv-cache-dtype nvfp4`, `index_share_for_mtp_iteration`) + FlashInfer `dsa_indexer_topk` | **BUILD IN STRATA (`W4` / `qsa_nvfp4_attn_g8.cuh` + `qsa_indexer_fp8_sm120.cuh`)** | Unlocks `5.625 GiB` 10-layer 1M KV + `0.313 GiB` FP8 Indexer with 1-pass streaming top-512 select (`<=24 KiB` SMEM, fixing Strata's `146.5 KiB > 99 KiB` SM120 crash!). |
| **Zero-Copy Pinned PLE Lookup** | SGLang `--ple-offload-embedding pinned` + `cudaHostRegisterMapped` | **BUILD IN STRATA (`W3` / `ple_zerocopy.cuh`)** | Replaces Strata's Layer-1 `ple_flag` CPU spin-wait with overlapped Layer-0 GPU zero-copy gather (`1.73–2.04 µs`, `0.00 µs` exposed, CUDA-Graph safe!). |
| **Speculative Decoding (MTP → DFlash2)** | Native 1-layer NEXTN (`3/1/4`, `AL ~2.4–3.3`) + **RadixArk DFlash2** (`395M`, 8-tok block verify, `AL = 4.35–4.66`) | **Phase 2: Native MTP (`W3`)**; **Phase 3: Port DFlash2 (`0.79 GiB`) to Strata!** | Native MTP lifts single-stream decode ~`1.5–1.8×` immediately; porting DFlash2's 5-layer GQA drafter (`0.79 GiB` VRAM, 5 target taps `[19,23,27,31,35]`) pushes single-stream decode past **`550–700+ tok/s`** because our `NVFP4_OMMA` verifies `M = 8` tokens at zero extra per-expert compute cost! |
| **External Head-to-Head Baseline** | `lmsysorg/sglang:qwen4` Docker (`RadixArk/Qwen4-35B-A3B-NVFP4`, `<=16K` ctx) | **Optional Docker benchmark only (no host install)** | Provides an external 4K–8K serving reference; cannot compete at 128K–1M context due to 32 GiB OOM. |

---

## Part 4: Concrete Architecture Recommendation & Dual-Regime Kernel Design

### 4.1 Recommended Primary Architecture: Hybrid Bare-Metal C++/CUDA `Strata v0.2.25` (`/v1` Server)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│   Zero-Python C++/CUDA Strata v0.2.25 OpenAI /v1 Server (q4_lite, sm_120a)  │
│   CUDA Graphs for M=1..5 (Single-Stream MTP) & Bucketed M=8,16,32,64 (API)   │
├─────────────────────────────┬────────────────────────────────────────────────┤
│ GPU GDDR7 (31.36 GiB Usable)│ Host Pinned DDR5 (123 GiB, PCIe 5.0 48 GB/s)   │
├─────────────────────────────┼────────────────────────────────────────────────┤
│ • Routed MoE (40L×256E):    │ • Layer-1 PLE N-Gram Table (20.48B params):    │
│   NVFP4 (16.55 GiB) or      │   FP8 E4M3 (19.07 GiB) or BF16 (38.15 GiB)     │
│   MXFP4 (15.63 GiB)         │   cudaHostRegisterMapped + MADV_HUGEPAGE       │
│   [Offline MMA-tile uint4]  │   Zero-copy GPU gather overlapped with Layer 0 │
│ • Dense GDN/QSA/HC/Shared:  │   (1.73–2.04 µs, 0.00 µs exposed!)             │
│   MXFP8 / Q8_0 / Q6_K (~2G) │                                                │
│ • Embed + LM Head + MTP:    │ • Optional Tier-2 Cold KV Overflow:            │
│   Q8_0/Q6_K + BitPlane(~1G) │   Only needed for multi-session 1M concurrent  │
│ • 1M Context (100% GPU!):   │   API serving (>1 concurrent 1M session);      │
│   - 10L QAT NVFP4 KV: 5.63G │   single 1M session is 100% GPU-resident!      │
│   - 10L FP8 Indexer:  0.31G │                                                │
│   - 30L FP32 GDN:     0.06G │                                                │
│   - MTP 32K–1M KV: 0.02–.56G│                                                │
│ • Headroom / Activations:   │                                                │
│   ~4.7–6.8 GiB FREE!        │                                                │
└─────────────────────────────┴────────────────────────────────────────────────┘
```

### 4.2 Dual-Regime SM120 MoE Kernel Dispatch Contract (Surgical Upgrade to `W2`: `nvfp4_decode_sm120.cu`)

Replace `Strata v0.2.25`'s current `nvfp4_decode_sm120.cu` (`s8 m16n8k16` + unaligned `ld32_u`) with a **unified MMA-tile coalesced `LDG.E.128` SM120 grouped MoE dispatcher** covering both regimes seamlessly:

1. **Offline Weight Layout (Pack Time, Zero Byte Overhead):**
   - Store each expert's Gate+Up (`1024×2048`) and Down (`2048×512`) weights in **MMA-native `[N/16, K/64, 32 lanes, uint4]`** tile order (`512 B` contiguous per warp load) with contiguous `[N/16, K/64, 16]` micro-block scales (`64 B` NVFP4 `UE4M3`, or `32 B` MXFP4 `UE8M0`).
   - Exact weight footprint remains **`36 B / 64` (4.50 bpw NVFP4)** or **`34 B / 64` (4.25 bpw MXFP4)**.
2. **Dynamic Regime Dispatch by `(G_active, max_M_per_expert)`:**
   - **Regime A — Single-Stream Decode & MTP Verify (`M = 1..5`, `G = 8..32`, `max_M_exp <= 8`):**
     - **Grid Geometry:** `16 rows/CTA` (`4-warp K-split`, `64 CTAs/expert = 512 CTAs` at `G=8` = 3.01 waves on 170 SMs; zero wave tail) for `G <= 16`; `32 rows/CTA` (`2-warp K-split`, SMEM X-staging) for `G > 16`.
     - **Precision Choice:**
       - **Default (Maximum Speed & Exact ModelOpt Alignment):** **`NVFP4_OMMA` (`OMMA.SF.16864...UE4M3.4X`, W4A4)** with fused RMSNorm/SwiGLU → NVFP4 activation quantization (`0 µs` overhead; `11.77 µs/L` @ `M=1`, `38.5 µs/L` @ `G=32, M=1..8`), backed by RadixArk's verified 98.5% GSM8K / 88.33% AIME 2025 accuracy.
       - **Strict Zero-Activation-Quant-Drift Mode (A/B Switch):** If Gate-3 KL/PPL audit detects any sensitivity on uncalibrated NVFP4 activations, switch `max_M_exp <= 8` to **`NVFP4_HWCVT_HMMA` (`cvt.rn.f16x2.e2m1x2` + `HMMA.16816`, W4A16)** (`25.5 µs` vs `25.2 µs` at `G=32`, only **+1.2% latency**) — OR, if using MXFP4 weights, run **`MXFP4_QMMA` (`QMMA.SF.16832.F32.E2M1.E4M3.E8`, Native HW W4A8)** which is **faster than NVFP4 W4A4 (`23.4 µs`, `1,522 GB/s`) with full FP8 E4M3 activations!**
   - **Regime B — Concurrent `/v1` API Batching (`M = 8..64`, `c = 4..64` requests) & Prefill (`M > 64`):**
     - **Unconditionally run `OMMA.SF.16864` W4A4** (`M_CHUNKS = 2..4` for `M_exp = 9..32`, handing off to Strata's `moe_fp4_tc.cu` for `M_exp > 32` prefill).
     - Measured **`163–166 TFLOPS`** at `M_exp = 32` (**3.0× faster than W4A16**, **4.1× faster than `Q4_K` / `dp4a`**), keeping 40-layer MoE cost under **`0.20 ms/token`** at `M = 32` (`c = 32` or `c = 8` × NEXTN-4) and unlocking **1,500–3,000+ aggregate API tok/s** on a single RTX 5090 D!
   - **Fused Epilogue Pipeline:** Fuse `Gate+Up` SwiGLU (`silu(gate) * up`) directly with on-the-fly `FP32 → NVFP4` (`__nv_cvt_float2_to_fp4x2` + `UE4M3`) quantization inside the `Gate+Up` CTA epilogue before writing intermediate `[E, 512]` to L2 — eliminating the separate `1.35 µs` quant kernel launch and cutting intermediate L2 traffic by **4×** (`BF16` → `NVFP4`)!

### 4.3 Summary of Projected End-to-End Performance on RTX 5090 D (32 GiB)

Combining our measured SM120 MoE kernel timings with `gdn-hc-subsystem` and `qsa-ctx-subsystem` subsystem budgets (FP8/Q8_0/Q6_K dense + bit-plane `lm_head` + zero-copy pinned PLE + GPU NVFP4 KV + FP8 QSA Indexer):

| Operating Point | Context Length | Peak VRAM | Engine Mode | Projected Sustained Output Throughput |
| :--- | :---: | :---: | :--- | :--- |
| Single-Stream Pure (`M=1`, `c=1`) | 4K / 128K / 256K / **1M** | `20.5 → 26.5 GiB` | `NVFP4/MXFP4_OMMA` + FP8/Q6_K Dense | **355–450 tok/s** (4K) $\to$ **325–410 tok/s** (1M, >91% retention!) |
| Single-Stream NEXTN-3 MTP (`M=4`, `c=1`, `AL≈2.8–3.2`) | 4K / 128K / 256K / **1M** | `20.8 → 26.7 GiB` | Same + Native 1L MTP (`index_share`) | **520–620 tok/s** (4K) $\to$ **480–570 tok/s** (1M) |
| Single-Stream DFlash2 (`M=8`, `c=1`, Phase 3, `AL≈4.3–4.7`) | 4K – 1M | `+0.79 GiB` draft | Same + 395M DFlash2 Block-8 | **650–800+ tok/s** (M=8 verified for free on `OMMA`!) |
| Concurrent `/v1` API (`c=8..32`, continuous batching) | 4K – 64K / req | `24–30 GiB` | `OMMA.SF.16864` W4A4 (`163+ TFLOPS`) | **1,500–3,000+ aggregate tok/s** (vs SGLang PRO 6000 `1,168–1,757 tok/s`) |

---

## Appendix: Reproducible Prototype Artifacts on `rtx5090-testbed`

All prototype microbenchmarks are isolated in `/opt/hyperstrata/kernels_proto/` (zero modifications to `/opt/hyperstrata/engine`, `/opt/hyperstrata/models`, or system Python environments):
- `dev_info.cu` / `dev_info`: Exact RTX 5090 D hardware specs (170 SMs, 96 MiB L2, 100 KB SMEM/SM, 31.36 GiB VRAM).
- `probe_sm120_mma.cu` / `.cubin`: `sm_120a` SASS verification of `OMMA.SF.16864` (NVFP4/MXFP4) and `QMMA.SF.16832` (MXFP8 + W4A8).
- `verify_mma_layout.cu` & `probe_w4a8_vals.cu`: Silicon bit-exact verification (`0.000e+00`) of NVFP4/MXFP4/W4A8 register layouts + 512 MiB raw GDDR7 read ceiling (`1,688.8 GB/s`).
- `bench_sm120_fp4_moe.cu`: Unswizzled baseline (`v1`) ablation across all 6 kernels.
- `bench_sm120_fp4_v2.cu`: MMA-tile coalesced `LDG.E.128` 6-kernel benchmark (`288 MiB` cold DRAM pool) + `cuBLASLt` NVFP4 + `FP16 → NVFP4` activation quantization overhead.
- `bench_g8_wavefix.cu`: Wave-optimized 16-row/CTA `G=8` single-token top-8 benchmark (`512` CTAs on 170 SMs).
- `bench_dense_mxfp8_vs_bf16.cu`: Cold-DRAM `N=8192, K=2048` dense trunk comparison (`BF16 HMMA` vs `MXFP8 QMMA.SF.16832` vs `NVFP4 OMMA.SF.16864`) across `M = 1, 4, 8, 12, 16`.
- `bench_w2_nvfp4.cpp`, `bench_w2_dense.cpp`, `bench_w2_router_vhead.cpp`: Production `build-master` (`libstrata_kernels.a` + `libstrata_pf_fp4.a`) cold-DRAM verification harnesses.

---

## 5. Phase 2 — Engine Slice W2 (`sm120-moe-dense`) Implementation & Verified Results

Implemented and verified in `/opt/hyperstrata/engine` (`build-master`, `-DCMAKE_CUDA_ARCHITECTURES=120a -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=16`, **0 errors**):

### 5.1 Modified W2 Files (Strict Ownership Boundary)
1. **`engine/include/strata/kernels/nvfp4_decode_sm120.hpp` & `engine/src/kernels/cuda/nvfp4_decode_sm120.cu`**:
   - Replaced legacy `s8 m16n8k16` + `ldexpf` + 7-`__byte_perm` + SMEM weight staging with three SM120a hardware-accelerated paths:
     - **Default `auto` (`STRATA_NVFP4_DEC_SM120` unset) / `hmma` (`=1`)**: Lossless (`rel_rms = 0.0020` vs `Q8_1 dp4a`) SM120a HW `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `HMMA.16816` (`M_CHUNKS=1,2`) using **warp-private 16×256 `LDG.E.128` (`uint4`) staging** into 9.5 KB bank-conflict-free SMEM (`stride 37 u32`, `__syncwarp()` ONLY, zero weight `__syncthreads()`, zero `__shfl_sync`s). Works directly on **standard row-major `magic == 0` `experts.bin`** (100% compatible with `prefill` + `T=1`) and beats `iq_dp4a` across all `T >= 2`.
     - **Offline `"SM12"` Companion Fast Path (`STRATA_NVFP4_DEC_SM120=sm12`)**: 256-thread 2-way K-split zero-weight-SMEM `LDG.E.128` lossless `HMMA` kernel (`12–20 KB` SMEM, 5–6 CTAs/SM) for `nvfp4_q8dense_sm12` packs (`T >= 1` supported).
     - **Native Blackwell W4A4 Path (`STRATA_NVFP4_DEC_SM120=w4a4` / `=2`)**: `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` (`M_CHUNKS=1,2,4` -> up to 32 tokens/pass, fused SwiGLU -> NVFP4 epilogue), supporting both `magic == 0` (`LDG.E.128` warp-staged) and `"SM12"` (`LDG.E.128` direct).
2. **`engine/src/kernels/cuda/iq_kernels.cu`**: Lowered `native_expert_grouped` gate from `cap_entries > 10` to `cap_entries > 0` (`!g_grouped_v1`) so `T=1` pure decode (`cap_entries=8` on `q4_lite`) routes cleanly into `nvfp4_decode_sm120_grouped` when `sm12`/`w4a4` is active while auto-falling back to `iq_dp4a` (`23.8 µs`) on un-repacked `magic == 0` `T=1`.
3. **`terminal/tools/qwen4_mma_repack.py`**: Standalone zero-overhead (`0` extra bytes, bit-reversible `--unpack`, `--self-test` PASS) offline repacker stamping `magic = 0x534D3132` (`"SM12"`) into reserved `tail[3]`.
4. **`engine/src/kernels/cuda/dense_i8_tc.cu` & `engine/src/kernels/cuda/native_mmvq.cu`**:
   - Added `dense_i8_tc_q8_0_fast_kernel<NTILES>` (`K_BLK=32` for `T<=8`, `K_BLK=16` for `T<=16`, `LDG.E.128` weight loads, 3.4× fewer `__syncthreads()` barriers, odd-stride zero bank conflicts) + skipped trailing barrier in generic `dense_i8_tc_decode_ksplit_kernel`.
   - Calibrated `dense_i8_tc_min_t(ggml_type, n_out)` on cold-DRAM `q4_lite` (`K=2048`): `Q8_0` dispatches from **`T >= 6` for `N >= 3072`** (capturing DFlash2 `T=8` and `T=16` across QKV, GDN QKVZ, Shared Gate/Up, and `lm_head`) and `T >= 13` for `N < 3072`; K-quants/IQ dispatch from `T >= 9` for `N >= 4096`.
5. **`engine/src/kernels/cuda/vhead_bitplane.cu`**: Removed redundant trailing K-loop `__syncthreads()` in Stage 1; kept `vhead_bitplane_enabled()` opt-in (`STRATA_VHEAD_BITPLANE=1`) because live `Qwen4-35B-A3B` profiling showed `-2.1%` to `-9.9%` `m=1` regression from Stage-2 survival spikes (+275 MiB VRAM), while our new `dense_i8_tc_q8_0_fast_kernel` already achieves **`0.340 ms` (`T=8`, `1,530 GB/s`) and `0.363 ms` (`T=16`, `1,433 GB/s`)** on exact `248,320×2048` `Q8_0` `lm_head` with `0 MiB` extra VRAM.
6. **`engine/include/strata/kernels/native_router.hpp`, `engine/src/kernels/cuda/native_router.cu`, `engine/src/kernels/cuda/router_top10.cu`**:
   - Added `native_router_top8_256` & upgraded `route_topk<256, 8>` to 1 single-warp CTA per token (`<<<n_tok, 32>>>`, `__ldg`, coalesced 8-lane write).
   - Added zero-SMEM, zero-barrier single-warp CUDA fast path `router_cuda_warp_kernel<8|16>` in `router_top10.cu` (default ON on CUDA; `STRATA_ROUTER_OLD=1` restores legacy FP64 kernel).

### 5.2 Measured Cold-DRAM Silicon Results on RTX 5090 D (`q4_lite` `K=2048, FF=512`, 128 MiB L2 Flush)

**Grouped NVFP4 MoE (`256`-expert `432 MiB` pool, `rel_rms=0.0020` for HMMA, `0.00e+00` raw vs SM12 on OMMA):**

| Workload (`q4_lite` 2048×512) | `iq_dp4a` | `HMMA_raw` (Default Auto, Lossless) | `HMMA_S12` (`=sm12`, Lossless) | `OMMA_raw` (`=w4a4`, W4A4) | `OMMA_S12` (`=w4a4` + SM12) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `T=1` dec (`G=8, M=1`) | **23.8 µs** | 29.8 µs *(auto uses dp4a)* | 26.8 µs | 29.0 µs | 25.4 µs |
| `T=4` MTP (`G=28, M=1`) | 51.9 µs | **49.1 µs (`1.06×`)** | **44.8 µs (`1.16×`)** | **46.2 µs (`1.12×`)** | **43.7 µs (`1.19×`)** |
| `T=8` DFlash2 (`G=32, M=2`) | 65.5 µs | **61.9 µs (`1.06×`)** | **48.9 µs (`1.34×`)** | **51.8 µs (`1.26×`)** | **48.7 µs (`1.34×`)** |
| `T=12` DFlash2 (`G=48, M=2`) | 92.1 µs | **81.8 µs (`1.13×`)** | **77.2 µs (`1.19×`)** | **72.3 µs (`1.27×`)** | **67.0 µs (`1.37×`)** |
| `T=16` DFlash2 (`G=64, M=2`) | 118.6 µs | **102.5 µs (`1.16×`)** | **90.6 µs (`1.31×`)** | **95.9 µs (`1.24×`)** | **92.6 µs (`1.28×`)** |
| `T=16` DFlash2 (`G=32, M=4`) | 76.3 µs | **64.0 µs (`1.19×`)** | **49.7 µs (`1.54×`)** | **53.5 µs (`1.43×`)** | **49.1 µs (`1.55×`)** |
| `T=32` API (`G=32, M=8`) | 121.9 µs | **68.9 µs (`1.77×`)** | **53.5 µs (`2.28×`)** | **55.8 µs (`2.18×`)** | **51.8 µs (`2.35×`)** |
| `T=64` API (`G=32, M=16`) | 220.3 µs | **92.1 µs (`2.39×`)** | **68.2 µs (`3.23×`)** | **62.2 µs (`3.54×`)** | **58.6 µs (`3.76×`)** |
| `T=128` API (`G=32, M=32`) | 432.7 µs | **157.3 µs (`2.75×`)** | **121.6 µs (`3.56×`)** | **79.1 µs (`5.47×`)** | **73.7 µs (`5.87×`)** |

**Dense `Q8_0` (`K=2048`, Cold DRAM) & `256/top-8` Router:**
- **`dense_i8_tc_q8_0_fast_kernel`**: Cut `Q8_0` latency by **`1.43×–1.89×`** vs old `dense_i8_tc` (`N=4096`: `24.5 → 14.4 µs`, `1.16×` vs `mmvq` at `T=8`; `N=6144`: `29.9 → 16.3 µs`, `1.33×` at `T=8`, `1.38×` at `T=16`; `N=8192`: `33.1 → 23.1 µs`, `1.14×` at `T=8`, `1.72×` at `T=16`).
- **Exact `248,320×2048` `Q8_0` `lm_head` (`native_mmvq` -> `dense_i8_tc_q8_0_fast_kernel`)**: **`0.320 ms` (`T=1`, `1,625 GB/s`), `0.340 ms` (`T=8`, `2.43×` vs old `mmvq`), `0.363 ms` (`T=16`, `4.56×` vs old `mmvq`)** with `0 MiB` extra VRAM.
- **256/top-8 Router**: `router_top10` dropped **`14.38 µs → 2.56 µs` (`5.62×` faster)**; `native_router_top8_256` runs at **`2.28–2.36 µs` (`6.2×` faster)** across `T=1..16` with `0` bad IDs (`max_rel = 1.82e-7`).
- **All 5 W2 Unit & Parity Suites PASS**: `nvfp4_decode_sm120_test` (`ok`), `dense_i8_tc_test` (`ok`), `vhead_bitplane_test` (`ok`), `router_top10_parity --selftest` (`0` failures), `native_multi_parity` (`0` failures).

### 5.2 `"SM12"` Prefill MoE Tile Support & Live E2E Verification (Post-Merge Fix)

- **Root Cause**: Companion `"SM12"` packs (`nvfp4_q8dense_sm12`, `nvfp4_q6dense_sm12`, `tail[3] == 0x534D3132`) crashed on token 0 (`DONE nonfinite`) during live serving because `moe_fused_iq.cu` (default lossless W4A8 prefill) and `moe_fp4_tc.cu` (Blackwell W4A4 prefill) assumed row-major `block_nvfp4` payloads.
- **Fix (+58 / -4 lines across 2 files)**:
  - `engine/src/prefill/moe_fused_iq.cu`: Added `if constexpr (WT == T_NVFP4)` runtime detection (`ld32(tl + 12) == 0x534D3132u`), exact inverse `"SM12"` tile loader (`load_nvfp4_sm12`), and guarded row-major `pf_l2` prefetches (`!is_sm12`). Zero codegen impact on non-NVFP4 formats. Automatically covers `moe_fused_iq_q36.cu` as well.
  - `engine/src/prefill/moe_fp4_tc.cu`: Added `is_sm12` detection (`ld32_fast(tail + 12, aligned4) == 0x534D3132u`), exact inverse `"SM12"` tile addressing inside `load_w_regs` (exploiting identical `mat_base`, `r_in`, and `lane_u32` across rows `rl + 64*m` with `rt_step = GU ? 2 : 4`), and guarded row-major `pf_l2` prefetches.
- **Hardware Bit-Exact Parity (`kernels_proto/test_sm12_prefill`, RTX 5090 D, `q4_lite` `2048×512`)**:
  - `moe_fused_iq (W4A8, ~128 rows/exp, WW=2)`: **PASS (BIT-EXACT)** — `nonfinite=0, bit_diffs=0, max_abs=0.000e+00, rel_rms=0.000e+00` (`ref_rms=29.5133`).
  - `moe_fused_iq (W4A8, ~16 rows/exp, WW=4)`: **PASS (BIT-EXACT)** — `nonfinite=0, bit_diffs=0, max_abs=0.000e+00, rel_rms=0.000e+00` (`ref_rms=11.5298`).
  - `moe_fp4_tc (W4A4 SM120a OMMA)`: **PASS (BIT-EXACT)** — `nonfinite=0, bit_diffs=0, max_abs=0.000e+00, rel_rms=0.000e+00` (`ref_rms=29.6538`).
- **Live E2E Verification (`build-master/strata`, 299-tok prompt, 32-tok greedy decode, `--kv int8 --expert-cache auto --prefill auto --spec 4`, 10,240 resident experts)**:
  - Row-major `nvfp4_q8dense` (`STRATA_NVFP4_DEC_SM120=auto`): `prefill 33.0 ms (9,054.8 tok/s)`, `decode 158.4 ms (201.99 tok/s)`, `nonfinite=0`.
  - SM12 `nvfp4_q8dense_sm12` (`STRATA_NVFP4_DEC_SM120=sm12`, W4A8 prefill): **`32/32` EXACT IDENTICAL token IDs**, `prefill 30.6 ms (9,777.5 tok/s, +8.0%)`, `decode 152.3 ms (210.06 tok/s, +4.0% even at m=1)`, `nonfinite=0`.
  - SM12 `nvfp4_q8dense_sm12` (`STRATA_NVFP4_DEC_SM120=sm12`, `STRATA_PREFILL_NVFP4=w4a4`): **`32/32` EXACT IDENTICAL token IDs**, `prefill 30.9 ms (9,665.6 tok/s)`, `decode 152.9 ms (209.25 tok/s)`, `nonfinite=0`.
  - SM12 `nvfp4_q8dense_sm12` (`STRATA_NVFP4_DEC_SM120=w4a4` decode): `prefill 30.9 ms (9,679.7 tok/s)`, `decode 151.7 ms (210.95 tok/s)`, `nonfinite=0`.
  - **Operational Note**: On `*_sm12` packs, ALWAYS pass `STRATA_NVFP4_DEC_SM120=sm12` (lossless HMMA, fastest across `T=1..128`) or `w4a4` or `hmma` (`1`), because unset `auto` (`mode=3`) falls back to row-major `iq_kernels.cu` for the 1-token verify window (`T=1`).

### 5.3 Stage-2 Turbo Prep: Barrier-Trimmed SM120 `Q6_K` Dense Kernel (`T = 6..16`, CPU-Only Verified)

- **Exact `nvfp4_q6dense_sm12` `Q6_K` Payload Breakdown (`250` tensors = `1,152.61 MB` / verify window)**:
  - `K=2048 × N=8192` (`attn_qkv`/`attn_q`, 40 tensors): `550.50 MB` (`47.8%`, `grid=512 CTAs` = `3.01 CTAs/SM` on 170 SMs).
  - `K=4096 × N=2048` (`ssm_out`/`attn_output`, 40 tensors): `275.25 MB` (`23.9%`, `grid=128 CTAs`).
  - `K=2048 × N=4096` (`attn_gate`, 30 tensors): `206.44 MB` (`17.9%`, `grid=256 CTAs`).
  - `K=2048 × N=512` (`shexp_gu`, 80 tensors): `86.02 MB` (`7.5%`); `K=512 × N=2048` (`shexp_down`, 40 tensors): `34.41 MB` (`3.0%`).
- **Root Causes of Old `dense_i8_tc_decode_ksplit_kernel<Q6_K>` Slowness at `T=6..8`**:
  1. `17` `__syncthreads()` barriers for `K=2048` (`33` for `K=4096`) due to 1-superblock (`210 B`) K-looping.
  2. Every odd superblock had `(blk_off & 3) == 2`, triggering 105× 16-bit scalar `__ldg(uint16_t*)` loads per row instead of 128-bit vector loads.
  3. Separate `s_red` + `s_w` allocations instead of a shared union, plus suboptimal stride bank alignment.
- **New `dense_i8_tc_q6_k_fast_kernel<NTILES>` (`engine/src/kernels/cuda/dense_i8_tc.cu`, compiled in `build-master` only)**:
  - **`NTILES=1` (`T <= 8`, `K_SB=4` = 1,024 elems / 840 B per row)**: Cuts barriers **`17 → 5` (`3.4×`)** for `K=2048` and **`33 → 9` (`3.7×`)** for `K=4096`. Vectorizes BOTH `0 mod 16` (`52× LDG.E.128 + 2× LDG.E.32`) AND `8 mod 16` (`1× LDG.E.64 + 52× LDG.E.128`) chunks so **99% of global reads on `K=2048`/`4096` are pure `LDG.E.128`**. Uses `W_STRIDE=212` u32 (`% 8 == 4` -> 0 SMEM bank conflicts across `g=0..7, tig=0..3`) and unioned `sm.w`/`sm.red`.
  - **`NTILES=2` (`T <= 16`, `K_SB=2` = 512 elems / 420 B per row)**: Cuts barriers `2×`, `W_STRIDE=108` u32 (0 bank conflicts).
  - **PTXAS `sm_120a` Audit**:
    - `NTILES=1`: **`64 regs`, `0 B` stack/spill, `22,784 B` SMEM -> `4 CTAs/SM` (`32 warps/SM`, `1,024 threads/SM`)** (higher occupancy than `q8_0_fast`'s `73 regs / 3 CTAs/SM`).
    - `NTILES=2`: **`64 regs`, `0 B` stack/spill, `17,408 B` SMEM -> `4 CTAs/SM` (`32 warps/SM`, `1,024 threads/SM`)**.
  - **Verification Readiness**: `native_mmvq.cu` default threshold stays unchanged (`T >= 9` for `N >= 4096`) until GPU hardware calibration; standalone cold-DRAM microbenchmark + parity harness `/opt/hyperstrata/kernels_proto/bench_q6k_t8` (`STRATA_DENSE_I8_TC=0` ref vs direct `dense_i8_tc_mmvq` across all 5 exact shapes × `T=4,6,8,12,16`) and `build-master/dense_i8_tc_test` are precompiled and ready to run (`<2s` GPU hold) once `Verification Suite` finishes the Phase 3 sweep.

### 5.4 Stage-3 `STRATA_WINDOW_MAX_T=64` Dense Single-Pass `NTILES=4/8` + `mmvq`/`bf16` Verification

- **Code Changes (`0` changes to `T <= 16` fast paths; compiled cleanly under both `MAX_T=16` and `MAX_T=64`)**:
  - `engine/src/kernels/cuda/dense_i8_tc.cu`: Extended `dense_i8_tc_q8_0_fast_kernel<NTILES>` and `dense_i8_tc_q6_k_fast_kernel<NTILES>` to `NTILES = 4` (`T=17..32`, `K_BLK=16`/`K_SB=2`) and `NTILES = 8` (`T=33..64`, `K_BLK=8`/`K_SB=1`) with a 2-half `sm.red[8][32][16]` epilogue keeping static SMEM at **`34,816 B` (`34.0 KB`, `2 CTAs/SM`, `0` stack/spill across ALL 8 kernels)** and reading dense weights **1× instead of 4×**! Remaining 8 K-quant/IQ types loop in `<= 16`-col chunks inside `dense_i8_tc_mmvq`.
  - `engine/src/kernels/cuda/native_mmvq.cu`: Added `STRATA_Q6K_TC_MIN_T` / `STRATA_Q6K_TC_MIN_N` runtime overrides; raised `dense_i8_tc_mmvq` dispatch cap `ncols <= 16 → 64` (so `T=17..64` engages single-pass TC across all `N >= 1024`, including `N=2048` `ssm_out`/`attn_o`); added `<= 16`-col chunking in `wave_launch`, `q8_packed_mmvq`, and `q6_packed_mmvq` (small-`N` `launch_multi` already chunks `ncols > 8`).
  - `engine/src/kernels/cuda/native_bf16.cu`: Added `<= kMaxChunk` (`16`) chunking in `bf16_gemv_fp32_mmvf_multi` for `n_tok = 17..STRATA_VERIFY_MAX_T`.
- **PTXAS `sm_120a` Audit (`0 bytes` stack/spill across ALL 8 fast kernels!)**:
  - `Q6_K`: `<1>` `64 regs / 22.25 KB` (`4 CTAs/SM`), `<2>` `64 regs / 17.0 KB` (`4 CTAs/SM`), `<4>` `109 regs / 34.0 KB` (`2 CTAs/SM`), `<8>` `127 regs / 34.0 KB` (`2 CTAs/SM`).
  - `Q8_0`: `<1>` `71 regs / 26.1 KB` (`3 CTAs/SM`), `<2>` `58 regs / 17.6 KB` (`4 CTAs/SM`), `<4>` `91 regs / 34.0 KB` (`2 CTAs/SM`), `<8>` `93 regs / 34.0 KB` (`2 CTAs/SM`).
- **Hardware Parity & Cold-DRAM Silicon Speed (RTX 5090 D, `dense_i8_tc_test` 50/50 PASS + `bench_q6k_t8` + `test_batch64_dense` 42/42 PASS)**:
  - **Parity**: `Q6_K` & `Q8_0` TC `T=6..64`: **`rel_rms = 1.11e-7..1.49e-7`** (`0` nonfinite); small-`N` `native_mmvq` (`N=512` `T=17,32,64`) & `bf16_gemv_fp32_mmvf_multi` (`N=256` `T=17,32,48,64`): **`rel_rms = 0.00e+00` (bit-exact)**.
  - **`Q6_K` `2048×8192` (`attn_qkv/q`, 47.8%)**: `T=8` **`13.77 µs` (`1,000 GB/s`, `1.03×` vs `mmvq_il` + skips interleave)** · `T=12` **`17.79 µs` (`1.81×`)** · `T=16` **`18.42 µs` (`2.12×`)** · `T=32` **`34.82 µs` (`1.09 µs/tok`)** · `T=64` **`52.35 µs` (`0.82 µs/tok`, `1.41×` vs `4×T=16`)**.
  - **`Q6_K` `4096×2048` (`ssm_out/attn_o`, 23.9%)**: `T=32` **`29.39 µs` (`0.92 µs/tok`, `1.55×` vs `2×T=16`)** · `T=64` **`41.75 µs` (`0.65 µs/tok`, `2.19×` vs `4×T=16`)**.
  - **`Q6_K` `2048×4096` (`attn_gate`, 17.9%)**: `T=12` **`13.51 µs` (`1.37×`)** · `T=16` **`13.90 µs` (`1.58×`)** · `T=32` **`18.40 µs` (`0.57 µs/tok`, `1.51×`)** · `T=64` **`27.66 µs` (`0.43 µs/tok`, `2.01×`)**.
  - **`Q8_0` `2048×248,320` (`lm_head`, `540 MB`)**: `T=8` **`341.0 µs` (`1,585 GB/s`)** · `T=16` **`380.2 µs` (`1,421 GB/s`)** · `T=32` **`600.6 µs` (`18.8 µs/tok`, `1.27×`)** · `T=64` **`1,101.3 µs` (`17.2 µs/tok`, `1.38×` vs `4×T=16`)**.

### 5.5 Phase-5 Calibration: Epilogue Tail-Trigger PDL + `prefetch.global.L2` + Gate-4 Locked `Q6_K` Default (`T >= 9, N >= 2048`)

- **Code Changes (`dense_i8_tc.cu`, `nvfp4_decode_sm120.cu`, `native_mmvq.cu` — zero changes outside our 3 owned files, clean under BOTH `STRATA_VERIFY_MAX_T=16` and `MAX_T=64`)**:
  1. **CUDA 13 Programmatic Dependent Launch (`pdl.hpp`: `launch_pdl`, `pdl_wait()`, epilogue tail-trigger `pdl_trigger()`, `STRATA_PDL_RESTRICT`)**:
     - Wired `launch_pdl`, `pdl_wait()`, `STRATA_PDL_RESTRICT`, and pre-`pdl_wait()` iter-0 weight loading (`dense_i8_tc`) into `dense_i8_tc.cu` and `nvfp4_decode_sm120.cu`, lifting verified programmatic graph edges (`0` ordinary fallbacks, `0` spills, `cuobjdump` confirmed identical `61/64` regs on `nvfp4_decode_sm120` AND fixed a legacy `STACK:16 → 0` spill in `dense_i8_tc_q8_0_fast_kernel<2>`!).
     - **Critical Hardware Discovery (Multi-Wave SM Contention of Cycle-1 vs Epilogue `pdl_trigger()`)**: Calling `pdl_trigger()` at CTA entry on multi-wave kernels (`nvfp4_gu` 512 CTAs, `nvfp4_down` 2,048 CTAs, `lm_head` 15,520 CTAs) caused dependent-grid CTAs to occupy SMs waiting at `pdl_wait()` while the primary grid still had waves queued, **regressing** `T=8` window time by **`+0.103 ms/win`** (`6.772 → 6.875 ms/win`). Moving `pdl_trigger()` to the **epilogue** (after the K-loop, right before final stores) flipped the delta by **`-0.280 ms/win`**, delivering **`-0.177 ms/win` (`-2.67%`, `6.626 → 6.449 ms/win`)** vs `PDL=0`!
  2. **Next-Chunk L2 Weight Prefetch (`prefetch.global.L2` in `dense_i8_tc_q6_k_fast_kernel` & `dense_i8_tc_q8_0_fast_kernel`)**:
     - Issued `prefetch.global.L2` for the next K-chunk's 128B weight cache lines right after `__syncthreads()` while running MMA on the current chunk (`0` register inflation: `q6_k_fast<1,2>` stay at **`64 regs, 0 spill -> 4 CTAs/SM`**, all 8 fast kernels + all 6 NVFP4 kernels have **`0 bytes` stack/spill**).
     - Cut cold-DRAM `Q6_K` `attn_qkv/q (2048×8192)` at `T=16` `18.48 → 17.73 µs` (`2.20×`) and multi-chunk `ssm_out/attn_o (4096×2048)` at `T=16` **`22.80 → 19.22 µs` (`-15.7%`, `1.19×` faster than `mmvq`)**!
  3. **Gate-4 Bit-Exact `Q6_K` Default Threshold (`native_mmvq.cu`: `T >= 9` for `N >= 2048`, zero env vars needed)**:
     - Live `build-master` / `build-master` A/B across `T=4, 6, 8` proved two decisive facts:
       (a) **`T <= 8` belongs on bitwise single-column-exact `native_mmvq_il`**: keeps `T=1..8` 100.0% bit-exact with `m=1` (`2,048/2,048` Gate-4 lossless speculative decoding, eliminating the `1.3e-7` TC-vs-MMVQ greedy tie-break drift at `T=8`), avoids amortized `q8_1_interleave` split overhead at `T=4,6` (`-0.04 to -0.10 ms/win` faster than `STRATA_Q6K_TC_MIN_T=6`), and beat `t8` even on clean `build-master` at `T=8` (`97.4 ms` vs `97.6–97.9 ms`).
       (b) **`T >= 9, N >= 2048` unlocks `dense_i8_tc_q6_k_fast_kernel` across ALL 4 `Q6_K` shapes** for `--spec 12/16` and `--batch 16/32/64` `/v1` serving (`1.19×–2.20×` at `T=16`, `1.41×–2.19×` single-pass at `T=32..64`, where `native_mmvq_il` does not exist).
  4. **Exhaustive Verification & Clean Head-to-Head Gain (RTX 5090 D)**:
     - `compute-sanitizer --tool memcheck` on `dense_i8_tc_test`: **`0` errors** (`50/50` ok); `test_q6k_exhaustive`: **`161/161` cases, `0` failures** across all 8 even byte alignments (`+0..+14`), all 5 shapes (incl. non-16-aligned `N=2050`), `T=1..64`, and **bit-exact (`0/65,536` bitdiffs)** CUDA-graph PDL `quant -> Q6K_fast`; `nvfp4_decode_sm120_test`: **`33/33` ok**; `native_multi_parity`: **`0` failures**.
     - **Live Head-to-Head (`nvfp4_q6dense_sm12` + DFlash2 `128.5K` `T=8`, `math` 256 tok, greedy, zero env overrides)**:
       - Locked `build-master`: `256` tokens in `420.3 ms` (`609.11 tok/s`)
       - Clean `build-master` (clean Stage-3 W2b + Qwen4-native DFlash2 + epilogue PDL + `Q6_K min_t=9, N>=2048`): `256` tokens in **`409.9 ms` (`624.54 tok/s`, `+15.43 tok/s` / `-2.47%` faster)** with **`256/256` BIT-EXACT identical tokens**!

**Measured Post-Prefetch Cold-DRAM `Q6_K` `T = 3..16` Table (`kernels_proto/bench_q6k_t3_8`, RTX 5090 D, 192 MiB ring, `rel_rms = 1.07e-7..1.48e-7`):**

| `Q6_K` Projection (Byte Share) | `T=4` (`il+q8` / `tc`) | `T=6` (`il+q8` / `tc`) | `T=8` (`il_only` / `il+q8` / `tc`) | `T=16` (`mmvq` / `tc`) |
| :--- | :---: | :---: | :---: | :---: |
| `attn_qkv/q` `2048×8192` (`47.8%`) | `14.25` / `12.85 µs` | `13.26` / `12.97 µs` | `14.26` / `15.24` / **`13.11 µs` (`1.16×`)** | `38.98` / **`17.73 µs` (`2.20×`)** |
| `ssm_out/attn_o` `4096×2048` (`23.9%`) | `11.97` / `11.15 µs` | `11.06` / `11.42 µs` | `12.25` / `13.46` / **`11.55 µs` (`1.17×`)** | `22.79` / **`19.22 µs` (`1.19×`)** |
| `attn_gate` `2048×4096` (`17.9%`) | `8.10` / `8.35 µs` | `8.01` / `8.49 µs` | `8.27` / `9.53` / **`8.63 µs` (`1.10×`)** | `19.4` / **`12.27 µs` (`1.58×`)** |
| `shexp_down` `512×2048` (`3.0%`) | `3.72` / `3.96 µs` | `3.85` / `3.96 µs` | `3.20` / `4.35` / **`3.96 µs` (`1.10×`)** | `8.75` / **`4.34 µs` (`2.02×`)** |

**Live `build-master/strata` Fixed-`T` `ms/window` A/B (`nvfp4_q6dense_sm12` + DFlash2, `math` 512 tok, greedy):**

| Configuration | `tok/s` | `ms/win` (`T=8`) | `pdl_e` (`ord`) | Note |
| :--- | :---: | :---: | :---: | :--- |
| `build-master` (golden, old `t9_n4096`) | `648.1` | `6.639 ms` | `333` (`0`) | Baseline pre-Phase-5 |
| `build-master` (`PDL=0`, `t9_n4096`) | `649.4` | `6.626 ms` | `0` (`0`) | L2 prefetch alone (`lm_head`) |
| `build-master` (cycle-1 `pdl_trigger`, `t9_n4096`) | `625.8` | `6.875 ms` | `414` (`0`) | **Reverted**: `+0.103 ms/win` SM contention |
| `build-master` (**epilogue `pdl_trigger`**, `t9_n4096`) | **`667.1`** | **`6.449 ms`** | `676` (`0`) | **`-0.177 ms/win` (`-2.67%`)** vs `PDL=0` |
| `build-master` (**epilogue `pdl_trigger` + locked `t8_n2048`**) | `652.3` *(122 win)* | **`6.434 ms`** | **`786` (`0`)** | **`-0.205 ms/win` (`-3.09%`)** vs `v2`! |





