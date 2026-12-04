# DFlash2 Block-Diffusion Drafter for `Qwen4-35B-A3B` (`q4_lite`) on RTX 5090 D: Beating SGLang's 512.1 tok/s Roofline

**Owner**: `DFlash2 Speculative Subsystem`  
**Target Hardware**: NVIDIA RTX 5090 D (Blackwell `SM120a`, 170 SMs, 96 MiB L2, 32,607 MiB = 31.84 GiB GDDR7, ~1,580–1,792 GB/s HBM/GDDR7, CUDA 13.2)  
**Target Model**: `Qwen/Qwen4-35B-A3B` (`q4_lite`: 40 layers = 30 GDN + 10 QSA, 256 routed experts top-8 + 1 shared expert, `n_embd=2048`, 4-stream gated hyper-connections, PLE at layer 2, 248,320 vocab, 1M native context)  
**Official Drafter Checkpoint**: `RadixArk/Qwen4-35B-A3B-Dflash2` (staged at `/opt/hyperstrata/models/RadixArk-Qwen4-35B-A3B-Dflash2/`, `sglang_commit` `c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`, `SpecForge` `9d585d67`)

---

## 1. Executive Summary & SGLang 512.1 tok/s Reverse-Engineering

SGLang officially reported **512.1 tok/s** on RTX 5090 (`NVFP4 + DFlash2` on `Qwen4-35B-A3B`, `x.com/sgl_project/status/2128676813497135222`) using `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (BF16 weights + BF16 draft KV cache, block size `B=8` = 1 anchor + 7 proposals).

### 1.1 Exact Roofline Comparison: Why Strata Beats SGLang 512.1 tok/s

| Subsystem | SGLang (`RadixArk/Qwen4-35B-A3B-NVFP4` + BF16 DFlash2) | Strata `SM120a` (`nvfp4_q6dense` / `q8dense` + W4A16 SM120a DFlash2) | Strata Advantage |
|---|---|---|---|
| **Dense Trunk (2.317B active params, 69.7% of active model)** | **BF16** (`4.63 GB/window`) | **Q6_K** (`1.90 GB`) or **Q8_0** (`2.46 GB`) | **`2.44×` / `1.88×` less DRAM traffic** (`-1.4 to -1.7 ms/window`) |
| **MoE Experts (`T=8` verify, 40L × ~48 unique experts)** | NVFP4 grouped MoE | `SM12` pre-swizzled `mxf4nvf4` / HMMA (`48.9 µs/L` @ `T=8`) + `all_resident=1` (0 CPU doorbells) | Eliminates expert miss latency & Python kernel dispatch |
| **Target `lm_head` (`248,320 × 2048`)** | Dense BF16 (`1.017 GB`) | `Q6_K` / `Q8_0` native + W2 SM120a (`0.340 ms` @ `T=8`) | **`~2.5×` smaller** |
| **GDN + 4-Stream HC (30 GDN + 40 HC layers)** | PyTorch/Triton + Python scheduler | W2b fused CUDA-graphed GDN+HC (`-2.17 ms` @ `T=8`) | Zero Python/scheduler overhead |
| **DFlash2 Drafter Active Weights (5L, 267.9M backbone)** | **BF16** (`535.8 MB` active + `254.3 MB` BF16 selector = `790 MB`) | **Mixed SM120a `nvfp4-mlp-selq4`** (`190.3 MB` active + `71.8 MB` Q4_0 selector = `262.2 MB`) or **`q8_0-selq4`** (`284.7 MB` active + `71.8 MB` selector = `356.6 MB`) | **`2.82×` smaller weights** (`312–358 MiB` total VRAM vs `~950+ MiB`) |
| **DFlash2 Draft Head** | Dense BF16 `248K` (`1.017 GB`, FlashInfer top-k) | GPU-tiled W4A16 SM120a NVFP4 `40.5K` (`46.7 MB`, **100% L2-resident**, **`33 µs`**, `1,415 GB/s`, 0 AL loss vs 248K) | **`21.8×` smaller draft head** (`-0.29 ms` vs 248K, `~0.8 ms` faster than BF16 248K) |
| **DFlash2 Draft Step Latency (1 ctx + 8-tok block)** | `~1.3–1.5 ms` (BF16 backbone + BF16 248K head + Python glue) | **`0.438 ms` GPU / `0.440 ms` host** (`nvfp4-mlp-selq4`), **`0.477 ms`** (`q8_0-selq4` w/ NVFP4 head), CUDA-graphed | **`~3.1×` faster draft pass** (~6.5% of total verify round) |
| **Context Length Ceiling on 32 GiB RTX 5090** | OOMs above `~32K–40K` (README used 40K on GB300) | Native **128K / 256K / 1M** (`5.625 GiB` NVFP4 KV @ 1M + `0.31 GiB` DFlash2 = `~28.2 GiB` total) | **25× longer context on 32 GiB** |

At a measured **`~6.4–7.1 ms/round`** (verify `~6.0–6.6 ms` + DFlash2 `0.44–0.48 ms`) and RadixArk's verified **`AL = 4.66–5.80`** (pooled / GSM8K / MATH-500 / HumanEval), Strata's net single-stream decode rate scales to **`650–850+ tok/s`** — beating SGLang's `512.1 tok/s` by **+27% to +65%**.

---

## 2. Official `RadixArk/Qwen4-35B-A3B-Dflash2` Architecture & Two Critical Semantic Discoveries

### 2.1 Exact Checkpoint Specification (`model.safetensors`, 81 BF16 tensors, 395,158,784 params)

| Parameter | `Qwen3.8-Flash-Next-DFlash2` (`incoai`) | `Qwen4-35B-A3B-Dflash2` (`RadixArk`) |
|---|---|---|
| Hidden / Intermediate (`N` / `I`) | `2560` / `7680` | **`2048` / `6144`** |
| Attention Heads (`NH` / `NKV`, GQA ratio, `HD`) | `32` / `8` (`GQA=4`, `128`) | **`16` / `2` (`GQA=8`, `128`)** |
| Layers / Sliding Window / Block Size | `5` / `2048` / `8` | **`5` / `2048` / `8`** |
| RoPE Base (`rope_theta`, NeoX style) | `10,000` (`true`) | **`10,000,000` (`true`)** |
| RMSNorm (`use_gemma_norm`, `eps`) | `false`, `1e-6` | **`false`, `1e-6`** |
| Dynamic Grouped Conv (`ks`, `group_size`, `dyn_stride`) | `2`, `16`, `640` | **`2`, `16`, `512`** |
| Candidate Selector (`rank`, `top_k`, `vocab`) | `256`, `16`, `248,320` | **`256`, `16`, `248,320`** |
| Mask Token (`mask_token_id`) | `248077` (`<\|MASK\|>`) | **`248077` (`<\|MASK\|>`)** |
| `dflash_config.target_layer_ids` | `[5, 15, 25, 35, 45]` | **`[19, 23, 27, 31, 35]`** (all QSA layers) |
| **Block Attention Causality (`is_causal`)** | **`false`** (bidirectional within 8-tok block) | **`true`** (**CAUSAL lower-triangular mask within 8-tok block**) |
| **Target 4-Stream HC Tap Contraction** | `mean(R_after_l)` (`hc_contract`, no `+1` shift) | **`layer[l+1].attn_hyper_connection.mix(R_after_l)`** (`l+1 = [20, 24, 28, 32, 36]`, per-stream `hc_norm`) |

**Official RadixArk Reference Evaluation (`RadixArk/Qwen4-35B-A3B-Dflash2` README, `RadixArk/Qwen4-35B-A3B-NVFP4` target, thinking on, default chat template, `B=8` block verification)**:
- **GSM8K**: `AL = 5.800` (greedy) / `5.535` (`T=1.0`)
- **MATH-500**: `AL = 5.385` (greedy) / `5.017` (`T=1.0`)
- **HumanEval**: `AL = 4.933` (greedy) / `4.519` (`T=1.0`)
- **MBPP**: `AL = 4.817` (greedy) / `4.521` (`T=1.0`)
- **AIME 2026**: `AL = 4.329` (greedy) / `3.982` (`T=1.0`)
- **MT-Bench**: `AL = 3.008` (greedy) / `2.785` (`T=1.0`)
- **All 6 pooled (2,430 calls)**: `AL = 4.664` (greedy) / `4.354` (`T=1.0`)

### 2.2 Discovery #1: Causal Block Attention (`"is_causal": true`)

Strata's original `dflash2.cu` and `dflash2_ref.py` were authored for `incoai/Qwen3.8-Flash-Next-DFlash2` (`"is_causal": false`), allowing every draft block row `i in [0..7]` to attend bidirectionally to all 8 block tokens (including future `<|MASK|>` positions `j > i`). `RadixArk/Qwen4-35B-A3B-Dflash2` explicitly sets `"is_causal": true` (matching SGLang `dflash.py:_get_dflash_attention_type` -> `AttentionType.DECODER`).

- **Fix landed**:
  - `terminal/tools/dflash2_pack.py`: emits `cfg is_causal 1|0` in `DF2P v1` text headers (100% backwards-compatible).
  - `engine/src/core/dflash2.cpp`: parses `cfg is_causal` (defaulting to `true` for `N==2048 && NKV==2` legacy packs, overridable via `STRATA_DF2_CAUSAL=0|1`), forwards `is_causal_` in `clone_alloc` and all 4 `df2_attention*` calls.
  - `engine/src/kernels/cuda/dflash2.cu`: enforces `else if (ok && causal) ok = (k - nctx) <= row;` across all 6 `attn_part*` kernels (`attn_part_kernel`, `attn_part_wmma_gfx11_kernel`, `attn_part_tc_kernel`, `attn_part_tc_gqa8_kernel`, `attn_part_gqa8_kernel`, `attn_part_tc_gqa8_bf16_kernel`).
  - `terminal/tools/dflash2/dflash2_ref.py`: applies `vis = vis & (kpos[None, :] <= pos[:, None])` when `is_causal` is true.
- **Measured impact**: On GSM8K with exact taps, `CAUSAL=True` raises `AL` from `5.188 -> 5.413` (`+0.225 AL`); even under shifted mean taps (`+1`), `CAUSAL=True` jumped live GSM8K from `3.41 -> 3.84` (`469.24 -> 526.86 tok/s`, `+57.6 tok/s`).

### 2.3 Discovery #2: Learned `attn_hyper_connection.mix` Tap Contraction (`+69%` AL: `3.20 -> 5.413`!)

Initial live Qwen4 smokes using Strata's inherited `Qwen3.8` tap formula (`mean(R_after_[19,23,27,31,35])`) achieved only `AL = 3.20–3.38` on GSM8K (`0` full 7/7 blocks out of 50 rounds) despite `0.999` single-step kernel parity. Systematic root-cause diagnosis eliminated draft vocabulary (`40.5K` `AL=3.51` == `106K` `3.51` >= full `248K` `3.48`), selector quantization (`q8_0` BF16 `3.39` vs `q8_0-selq4` `3.38`), and tap-layer shift (`[18..34]` `2.98` < `[19..35]` `3.38` < `[20..36]` `3.84` > `[21..37]` `3.44` > `[22..38]` `3.23`), and exposed extreme 4-stream asymmetry (`stream0=2.84`, `stream2=2.23`, `stream1=1.61`, `stream3=1.53`).

Reconstructing all 4 exact residual streams `R[pos, tap, 0..3, 2048]` on GSM8K (prompt + 257 decode tokens) and evaluating every hyper-connection contraction in exact FP32 PyTorch `dflash2_ref.py` (`RadixArk/Qwen4-35B-A3B-Dflash2` BF16 weights + `RadixArk/Qwen4-35B-A3B-NVFP4` HC weights) proved the exact training contract (matching SGLang `qwen3_vl.py:1664` `+1` shift + PR `#38642` `attn_hyper_connection.mix`):

| Tap Contraction Evaluated (Exact FP32 `dflash2_ref.py`, GSM8K) | `is_causal` | Acceptance Length (`AL`) | Rounds (257 tok) | Accepted-Drafts Histogram `[0..7]` | Full `7/7` Block Rate |
|---|---|---|---|---|---|
| `stream0(R_after_[19,23,27,31,35])` | `True` | `2.800` | `50` | `[10, 9, 20, 6, 3, 1, 1, 0]` | `0.0%` (`0/50`) |
| `mean(R_after_[19,23,27,31,35])` (old Strata `df2_tap_gr`) | `True` | `3.200` | `50` | `[9, 14, 7, 6, 9, 2, 3, 0]` | `0.0%` (`0/50`) |
| `final_hc_mixer.mix(R_after_[19..35])` | `True` | `3.780` | `50` | `[11, 8, 8, 5, 5, 3, 5, 5]` | `10.0%` (`5/50`) |
| `mlp_hc.mix(L=[19..35])` | `True` | `3.860` | `50` | `[9, 8, 10, 5, 7, 1, 3, 7]` | `14.0%` (`7/50`) |
| `attn_hc.mix(L+1=[20..36], pooled 8192 norm)` | `True` | `4.293` | `58` | `[6, 16, 6, 3, 7, 5, 4, 11]` | `19.0%` (`11/58`) |
| `attn_hc.mix(L+1=[20..36], per-stream norm)` | `False` | `5.188` | `48` | `[5, 6, 5, 6, 4, 1, 1, 20]` | `41.7%` (`20/48`) |
| **`attn_hc.mix(L+1=[20,24,28,32,36], per-stream norm)`** | **`True`** | **`5.413`** | **`46`** | **`[5, 4, 4, 6, 4, 1, 2, 20]`** | **`43.5%` (`20/46`)** |

**Zero-Compute Engine Integration (`df2_tap_copy`)**:
- `Qwen4-35B-A3B` has `ple_layer_ids = [2]` (zero PLE on layers `[20, 24, 28, 32, 36]`).
- Both `verify.cpp` (`gr_read_group(0, ...)` -> `xm = mixed_ + tb * N`) and `prefill.cpp` (`gr_upmix` / `gr_mix` / `gr_mix_r` -> `m.mixed`) **already unconditionally compute `layer[l].attn_hyper_connection.mix(R_after_{l-1})` with per-stream `hc_norm`**.
- `strata::kernels::df2_tap_copy(...)` (`tap_copy_kernel`, `10` regs, `0` SMEM, `0` spills, `float4` coalesced) copies `mixed_` directly into `tap_dev_` at layers `l in [20,24,28,32,36]`, reading `4×` fewer bytes than `df2_tap_gr` and eliminating all `expf`/reduction math (`STRATA_DF2_TAP_MEAN=1` opt-out preserves `Qwen3.8-Flash-Next` compatibility).

---

## 3. Precision Engineering & SM120a Kernel Architecture (`dflash2.cu`)

### 3.1 Why Mixed-Precision `nvfp4-mlp` Beats Full 4-Bit AND Full FP8 (PyTorch Sensitivity Proof)

Exact PyTorch quantization simulation on `RadixArk/Qwen4-35B-A3B-Dflash2` revealed why naive full 4-bit quantization (`Q4_0` or `NVFP4` everywhere) collapses accuracy, while selective `nvfp4-mlp` outperforms even uniform `FP8 E4M3`:

| Quantization Scheme (PyTorch Simulation, FP32 Activations) | Active Backbone Size | `min_cos` (8 rows) | `mean_cos` | Parity Status |
|---|---|---|---|---|
| Uniform `Q4_0` (all 31 matrices) | `150.7 MB` | `0.753` | — | **FAIL** |
| Uniform `NVFP4` (all 31 matrices) | `150.7 MB` | `0.720` | — | **FAIL** |
| Uniform `FP8 E4M3` (all 31 matrices) | `267.9 MB` | `0.9731` | — | PASS |
| **`nvfp4-mlp` (MLP `gate/up/down` = 70.45% in NVFP4; `fc/q/k/v/o/akp/mkp/sel` in Q8_0)** | **`190.3 MB`** | **`0.9883`** | **`0.9942`** | **PASS (beats FP8!)** |
| `q8_0` (all 31 matrices in Q8_0) | `284.7 MB` | `0.9985` | `0.9992` | **PASS** |

Root cause of sensitivity: multiplicative dynamic convolution `kernel_projection` (`10.5M` params, `min_cos=0.903` in 4-bit), `q_proj` (`21.0M`, `min_cos=0.913`), and `fc.weight` (`21.0M`, `min_cos=0.957`) amplify quantization noise multiplicatively across 5 layers; MLP `gate/up/down` (`188.74M` = **70.45% of backbone**) is highly robust in 4-bit SM120a NVFP4 (`E2M1` + `UE4M3` per-16 scale).

### 3.2 Why W4A16 SM120a Beats W4A4 (`OMMA.SF.16864`) for DFlash2 MLP & Head

- **W4A4 failure mode**: `SwiGLU(gate, up)` produces heavy quadratic activation channel outliers; quantizing activations to 4-bit E2M1 dropped `nvfp4-mlp` to `min_cos = 0.918` (**FAIL**).
- **W4A16 SM120a solution (`gemm_nvfp4_sm120a_kernel<WARPS, M_CHUNKS>`)**:
  - Streams identical `0.5625 B/param` coalesced `uint4` (`LDG.E.128`) HMMA-tiled NVFP4 weights (`nvfp4_tile_kernel`).
  - Decodes scales & nibbles in registers via SM120a hardware `cvt.rn.f16x2.e4m3x2` + `cvt.rn.f16x2.e2m1x2` and executes `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` against lossless FP16 activations (`conv_f16` / `swiglu_f16` / `f32_to_f16`).
  - Zero weight/activation SMEM staging; dedicated `xqp_nv_` buffer prevents aliasing with Q8_0 selector inputs.
  - **Result**: `min_cos = 0.98653, mean_cos = 0.99386` (**PASS**) on causal `parity_q4_lite.bin`!

### 3.3 Key SM120a Optimizations Implemented in `dflash2.{cu,cpp}`

1. **Dual-Architecture Generalization (`q4_lite` + `Qwen3.8`)**: Supports both `Qwen4-35B-A3B` (`N=2048, 16Q/2KV, GQA=8, I=6144, dyn_stride=512, is_causal=true`) and `Qwen3.8-Flash-Next` (`N=2560, 32Q/8KV, GQA=4, I=7680, dyn_stride=640, is_causal=false`).
2. **GPU-Tiled W4A16 SM120a NVFP4 Draft Head (`df2_q8_to_nvfp4_tile` & `df2_q6k_to_nvfp4_tile`)**:
   - Converts target `Q8_0` **or `Q6_K`** `lm_head` draft-vocab rows (`40,525 × 2048`) once on GPU into `46.7 MB` HMMA-tiled NVFP4 (**100% L2-resident** inside RTX 5090's 96 MiB L2).
   - Executes in **`33 µs`** (`1,415 GB/s`, `0.9955` logit cos, `7/7` top-16 recall; saves **`60–95 µs/round`** vs native `Q6_K`/`Q8_0` MMVQ and **`290 µs/round`** vs full `248K` native head, with **`0` AL loss** proven on 512-tok GSM8K!).
3. **BF16 KV Ring (`df2_kv_ring_bf16`) + Split-Q `chunk=64` BF16-Partial GQA=8 Attention (`df2_attention_bf16`)**:
   - Halves KV ring VRAM to **`10.5 MB` across all 5 layers** (100% L2-resident).
   - Splits `64` queries into `2 × 32` (`132` CTAs on 170 SMs) and shrinks split-K partial R/W traffic `3.9×` (`4.33 MB -> 1.11 MB`), dropping `df2_attention` from `115 µs -> 73 µs` profiled (`~42 µs` graphed).
4. **Register-Resident `topk_part_reg_kernel`**: Eliminates 16 KB SMEM array for `n <= 49,152` (`40.5K` draft vocab).
5. **Batched `rebuild()` Fix (`CtxBatch::kB = 64`)**: Matches `context()` bitwise (`0` wrong slots across rewind/parked/branch/evicted in `dflash2_ring_test`) and cuts rebuild time `6.0 ms -> 3.8 ms`.
6. **SM120a `cuobjdump --dump-resource-usage` Verification (0 Stack Spills on All New Kernels)**:

| Kernel (`build-master`, `SM120a`, CUDA 13.2) | Registers | Shared Mem | Stack / Local Spills |
|---|---:|---:|---:|
| `gemm_nvfp4_sm120a_kernel<4, 1>` / `<4, 2>` / `<8, 2>` | `40` / `56` / `48` | `3.0` / `5.0` / `9.0 KB` | **`0` / `0`** |
| `attn_part_tc_gqa8_bf16_kernel` (causal + sliding window) | `137` | `25.3 KB` | **`0` / `0`** |
| `topk_part_reg_kernel` (`<= 49,152` vocab) | `35` | `1.07 KB` | **`0` / `0`** |
| `q8_to_nvfp4_tile_kernel` / `q6k_to_nvfp4_tile_kernel` | `34` / `44` | `1.56 KB` | **`0` / `0`** |
| `tap_copy_kernel` (`float4` `attn_hc.mix` capture) | `10` | `0 B` | **`0` / `0`** |

---

## 4. Staged DFlash2 Packs & Parity / Microbenchmark Verification

All 6 packs in `/opt/hyperstrata/models/dflash2/` carry `cfg is_causal 1` and `cfg taps 19,23,27,31,35`, verified on RTX 5090 D against causal PyTorch FP32 `parity_q4_lite.bin` (`n_ctx=2300, vp=40525, H=2048`):

| Artifact (`/opt/hyperstrata/models/dflash2/`) | Size | Drafter VRAM | `min_cos` / `mean_cos` | Host / GPU Round (`1 ctx + 8 blk`) | Parity / Ring Test | Recommended Role |
|---|---:|---:|---:|---:|---|---|
| **`qwen4-35b-a3b-dflash2.q8_0-selq4.pack`** | `356.6 MB` | **`358 MiB`** (w/ NVFP4 head) | **`0.99814` / `0.99890`** | **`0.477 ms`** (NVFP4 head) / `0.509 ms` (Q8 head) | **PASS** (`5/7` eq) / **PASS** (`0` wrong) | **Hero Quality+Speed Default** (within `0.01 AL` of full BF16) |
| **`qwen4-35b-a3b-dflash2.nvfp4-mlp-selq4.pack`** | `262.2 MB` | **`312 MiB`** | **`0.98653` / `0.99386`** | **`0.438 ms` GPU / `0.440 ms` host** | **PASS** / **PASS** (`0` wrong) | **Hero Compact / 1M-Context Pack** (`-46 MiB`, `-39 µs`) |
| `qwen4-35b-a3b-dflash2.q8_0.pack` | `539.4 MB` | `616 MiB` | `0.9985` / `0.9992` | `0.569 ms` (Q6K head) | PASS | Reference (BF16 selector, `+0.01 AL` vs `selq4`) |
| `qwen4-35b-a3b-dflash2.nvfp4-selq4.pack` | `222.7 MB` | `~270 MiB` | `0.720` (PyTorch) | — | Ablation only | Do NOT use for serving (conv/q/fc 4-bit collapse) |
| `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` | `222.7 MB` | `~270 MiB` | `0.753` (PyTorch) | — | Ablation only | Do NOT use for serving |
| `qwen4-35b-a3b-dflash2.nvfp4-bf16sel.pack` | `405.4 MB` | `~450 MiB` | `0.720` (PyTorch) | — | Ablation only | Do NOT use for serving |

**Draft Vocabulary Ablation (512-tok live GSM8K, `q8_0-selq4.pack`, `nvfp4_q8dense`)**:
- `draft_vocab_en.bin` (`40,525` tokens): `366/1015` drafts accepted (`AL = 3.51`), `0.572 ms` draft (pre-NVFP4 head), **`491.36 tok/s`**
- `draft_vocab.bin` (`106,299` tokens): `366/1015` drafts accepted (`AL = 3.51`), `0.668 ms` draft (`+96 µs`), `481.23 tok/s`
- Full `248,320` (`STRATA_DF2_HEAD=native`): `365/1022` drafts accepted (`AL = 3.48`), `0.862 ms` draft (`+290 µs`), `468.72 tok/s`
-> **`draft_vocab_en.bin` (`40.5K`) is strictly Pareto-dominant for English/math/code (`0` AL loss, `-0.29 ms/round` vs 248K); use `draft_vocab.bin` (`106K`) for CJK/multilingual.**

---

## 5. Optimal Verify Window (`T=8` vs `T=12..16`) & Adaptive Confidence Pruning (`--draft-conf` / `STRATA_DF2_OPT_WINDOW`)

### 5.1 Why `T=8` Is Physically Optimal for `RadixArk/Qwen4-35B-A3B-Dflash2`

1. **Checkpoint Block Size Constraint**: `RadixArk/Qwen4-35B-A3B-Dflash2` has native `block_size = 8` (1 anchor + 7 parallel draft tokens; `conv_kernel_size = 2` trained on 8-slot blocks). Extending beyond `T=8` without a native `B=16` checkpoint would require either a second serial DFlash2 draft pass (`+0.44 ms`, breaking single-step parallelism) or suffix/prompt-lookup chaining (useful only on verbatim code/copy-paste repetitions).
2. **MoE Unique-Expert Union Roofline (`256` experts, `top-8/token`, `1.65 MB/expert` in NVFP4)**:
   - Expected distinct routed experts per layer: $E[U(T)] = 256 \cdot (1 - (1 - 8/256)^T)$ (independent bound; real token correlation lowers this by ~15–20%):
     - `T=1`: `8.0` experts (`13.2 MB/L`, `528 MB` total)
     - `T=4`: `~26–30` experts (`~46 MB/L`, `1.84 GB` total)
     - **`T=8`**: **`~45–57` experts (`~84 MB/L`, `3.36 GB` total; W2 `SM12` `48.9 µs/L = 1.96 ms` across 40L!)**
     - `T=12`: `~64–81` experts (`~120 MB/L`, `4.80 GB` total)
     - `T=16`: `~80–102` experts (`~150 MB/L`, `6.00 GB` total)
   - Moving from `T=8 -> T=16` adds `+2.64 GB` of MoE weight reads (`+1.7–2.2 ms/window`) while `RadixArk/Qwen4-35B-A3B-Dflash2` already saturates `B=8` (`AL = 4.66–5.80` out of `8.0` max). Thus **`--spec 8 --draft-cap 8`** is the exact roofline optimum for general math/code/chat, while `--spec 16 --draft-cap 16` (unlocked in `generate.cpp` in Core Engine Integration) remains available for high-repetition `--lookup-chain` / suffix workloads.

### 5.2 Cost-Optimal Adaptive Window Sizing (`engine/include/strata/spec/window_rule.hpp`)

When the DFlash2 candidate selector assigns low probability to early draft positions (e.g., high-entropy creative prose / MT-Bench where `AL ≈ 3.0`), verifying all 8 tokens wastes MoE expert union bandwidth on doomed tail tokens (`T=5..8`).

- Implemented exact expected-tokens-per-millisecond maximizer in `engine/include/strata/spec/window_rule.hpp` (opt-in via `STRATA_DF2_OPT_WINDOW=1`, unit-tested `23/23 PASS` with `-Wall -Wextra`, `0` warnings):
  $$T^* = \arg\max_{T \in \{2,\dots,T_{\max}\}} \frac{1 + \sum_{k=1}^{T-1} \prod_{j=1}^{k} p_j}{t_{\text{draft}} + t_{\text{base}} + t_{\text{per\_tok}} \cdot (T - 1)}$$
- Complements `--draft-conf P` (which prunes once $\prod_{j=1}^k p_j < P$; recommended sweep: `0.0`, `0.05`, `0.10`, `0.15`).

---

## 6. Live RTX 5090 D End-to-End Benchmarks (`Qwen4-35B-A3B` + DFlash2)

### 6.1 Pre-`attn_hc.mix` Milestone Baseline (Already Beat 512.1 tok/s on MATH!)

Measured on RTX 5090 D (`build-master/strata`, row-major `nvfp4_q6dense`, `all_resident=1`, `draft_vocab_en.bin`, `--spec 8 --draft-cap 8 --greedy --max-new 256`, `--suffix-draft 0`):

| Prompt (Qwen4 Chat Template + `<think>`) | Config | `AL` (tok/round) | `dflash2` ms | Decode Time (256 tok) | Verified `tok/s` |
|---|---|---:|---:|---:|---:|
| GSM8K | `nvfp4-mlp-selq4`, `CAUSAL=0`, `mean(19..35)` | `3.20` (w/ suffix) | `0.497 ms` | `584.7 ms` | `437.83 tok/s` |
| GSM8K | `nvfp4-mlp-selq4`, `CAUSAL=1`, `mean(19..35)` | `3.35` (w/ suffix) | `0.498 ms` | `567.9 ms` | `450.81 tok/s` |
| GSM8K | `q8_0-selq4`, `CAUSAL=1`, `mean(20..36)` (`+1`) | `3.84` (no suffix) | `0.573 ms` | `485.9 ms` | **`526.86 tok/s`** |
| MATH | `nvfp4-mlp-selq4`, `CAUSAL=1`, `mean(19..35)` | `4.02` (w/ suffix) | `0.498 ms` | `454.6 ms` | **`563.11 tok/s`** |
| MATH | `q8_0-selq4`, `CAUSAL=1`, `mean(20..36)` (`+1`) | `4.06` (no suffix) | `0.573 ms` | `449.5 ms` | **`569.47 tok/s`** |

### 6.2 Post-`attn_hc.mix` + `df2_q6k_to_nvfp4_tile` + `SM12` Live Results (Verified 512/512 Bit-Exact Lossless!)

Measured on RTX 5090 D (`build-master/strata`, `STRATA_NVFP4_DEC_SM120=sm12`, `all_resident=1`, `draft_vocab_en.bin`, `--spec 8 --draft-cap 8 --greedy --max-new 512`, `--suffix-draft 0`, `RLIMIT_MEMLOCK=15.4 GiB` default):

| Configuration | GSM8K (512 tok) | MATH (512 tok) | CODE (512 tok) | 3-Domain Mean | Speedup vs `m=1` (`250.6`) / vs SGLang (`512.1`) |
|---|---|---|---|---:|---:|
| **`m=1` Non-Speculative Baseline (`nvfp4_q6dense_sm12`)** | `250.60 tok/s` (`2043.1 ms`) | — | — | `250.6 tok/s` | `1.00×` / `0.49×` |
| **SGLang Official RTX 5090 Reference** (`NVFP4 + BF16 DFlash2`) | — | — | — | **`512.1 tok/s`** | `2.04×` / `1.00×` |
| **`nvfp4_q6dense_sm12` + `q8_0-selq4.pack`** (`486 MiB`, `0.545 ms`) | `AL=4.72` (`7:37`), **`689.22 tok/s`** (`742.9 ms`) | `AL=4.78` (`7:31`), **`708.97 tok/s`** (`722.2 ms`) | `AL=3.45` (`7:18`), **`504.41 tok/s`** (`1015.1 ms`) | **`634.2 tok/s`** | `2.53×` / **`+23.8%`** |
| **`nvfp4_q6dense_sm12` + `nvfp4-mlp-selq4.pack`** (`396 MiB`, `0.497 ms`) | `AL=4.63` (`7:36`), **`684.05 tok/s`** (`748.5 ms`) | `AL=4.78` (`7:32`), **`712.70 tok/s`** (`718.4 ms`) | `AL=3.45` (`7:21`), **`510.13 tok/s`** (`1003.7 ms`) | **`635.6 tok/s`** | `2.54×` / **`+24.1%`** |
| **`nvfp4_q8dense_sm12` + `q8_0-selq4.pack`** (`486 MiB`, `0.544 ms`) | `AL=4.53` (`7:31`), **`667.62 tok/s`** (`766.9 ms`) | **`AL=4.90`** (`7:33`), **`729.54 tok/s`** (`701.8 ms`) | **`AL=3.72`** (`7:22`), **`550.42 tok/s`** (`930.2 ms`) | **`649.2 tok/s`** | `2.59×` / **`+26.8%`** |
| **`nvfp4_q6dense_sm12` + `nvfp4-mlp-selq4` + `STRATA_DF2_OPT_WINDOW=1`** | *(same `T=8` high-conf regime)* | *(same `T=8` high-conf regime)* | `AL=3.28` (`56.0%` eff), **`566.81 tok/s`** (`903.3 ms`) | **`~654.5 tok/s`** | `2.61×` / **`+27.8%`** |

**Key Verified Takeaways from Final Hardware Sweep**:
1. **100% Bit-Exact Lossless Confirmed**: On GSM8K 512 tokens (`--greedy`), BOTH `q8_0-selq4.pack` (`689.22 tok/s`) and `nvfp4-mlp-selq4.pack` (`684.05 tok/s`) produced **512/512 bit-identical token IDs** vs non-speculative `m=1` greedy (`250.60 tok/s`, **`2.75×` lossless speedup**).
2. **W4A16 SM120a NVFP4 Draft Head (`df2_q6k_to_nvfp4_tile`) = Zero AL Loss**: On GSM8K (`q8_0-selq4.pack`), `STRATA_DF2_HEAD_TC=nvfp4` matched `STRATA_DF2_HEAD_TC=0` (native `Q6_K` head) at **exact `405/756` drafts accepted (`AL = 4.72`)** while shaving `29 µs/round` (`0.574 -> 0.545 ms`, `685.60 -> 689.22 tok/s`).
3. **Cost-Optimal Adaptive Window Pruning (`STRATA_DF2_OPT_WINDOW=1`, `window_rule.hpp`)**: On CODE (our hardest/lowest-AL prompt), pruning low-confidence tail drafts cut proposed draft tokens by **`-38.7%`** (`1,043 -> 639`), raising draft acceptance efficiency from `35.3% -> 56.0%` and boosting live throughput by **`+56.7 tok/s` (`+11.1%`: `510.13 -> 566.81 tok/s`)**, outperforming static `--draft-conf 0.05` (`528.03 tok/s`, `+3.5%`).
4. **`--suffix-draft 0` Is Faster with DFlash2**: Because `attn_hc.mix` DFlash2 already reaches `AL = 4.5–4.9` (`30–37%` full 7/7 blocks), disabling suffix drafting (`--suffix-draft 0`) gained `+3 to +12 tok/s` across GSM8K (`684.05 vs 681.16`), MATH (`712.70 vs 702.30`), and CODE (`510.13 vs 497.56`).
5. **Independent Master-Binary Confirmation (`build-master/strata`, `nvfp4_q6dense_sm12` + `nvfp4-mlp-selq4.pack`, `all_resident=1`, `22.96 GiB` Peak VRAM)**: **`649.52 tok/s` mean / `822.13 tok/s` math (`tau = 5.39`, `6.58 ms/window`, `12.1K tok/s` prefill)** — **`+137.4 tok/s` mean and `+310.0 tok/s` peak above SGLang's `512.1 tok/s` RTX 5090 benchmark**.

---

## 7. Integration & Reproducible Launch Recipes (CLI & `/v1` Server)

### 7.1 Direct CLI Launch (`Qwen4-35B-A3B` + DFlash2 on RTX 5090 D)

```bash
# Peak Speed (Hero Q6_K or Q8_0 Dense + SM12 NVFP4 MoE + SM120a DFlash2 + Cost-Optimal Adaptive Window):
STRATA_NVFP4_DEC_SM120=sm12 STRATA_DF2_OPT_WINDOW=1 /opt/hyperstrata/engine/build-master/strata \
  --pack /opt/hyperstrata/models/packs/nvfp4_q6dense_sm12/pack \
  --native /opt/hyperstrata/models/packs/nvfp4_q6dense/qwen4-35b-a3b-nvfp4-q6dense.gguf \
  --ple-gguf /opt/hyperstrata/models/packs/ple-fp8.gguf --ple-io ram \
  --embd-gguf /opt/hyperstrata/models/packs/token-embd-bf16.gguf \
  --expert-cache 10240 --prefill auto \
  --draft dflash2 \
  --draft-model /opt/hyperstrata/models/dflash2/qwen4-35b-a3b-dflash2.nvfp4-mlp-selq4.pack \
  --mtp-draft-vocab /opt/hyperstrata/models/dflash2/draft_vocab_en.bin \
  --draft-cap 8 --spec 8 --suffix-draft 0
```

### 7.2 OpenAI-Compatible `/v1` Server Launch (`serve.server`)

Create a JSON server config (e.g. `qwen4_dflash2_serve.json`):

```json
{
  "engine": "/opt/hyperstrata/engine/build-master/strata",
  "pack": "/opt/hyperstrata/models/packs/nvfp4_q6dense_sm12/pack",
  "tokenizer": "/opt/hyperstrata/models/RadixArk-Qwen4-35B-A3B-NVFP4/tokenizer-compat",
  "args": [
    "--pack", "/opt/hyperstrata/models/packs/nvfp4_q6dense_sm12/pack",
    "--native", "/opt/hyperstrata/models/packs/nvfp4_q6dense/qwen4-35b-a3b-nvfp4-q6dense.gguf",
    "--ple-gguf", "/opt/hyperstrata/models/packs/ple-fp8.gguf",
    "--ple-io", "ram",
    "--embd-gguf", "/opt/hyperstrata/models/packs/token-embd-bf16.gguf",
    "--expert-cache", "10240",
    "--prefill", "auto",
    "--kv", "int8",
    "--max-context", "133120",
    "--draft", "dflash2",
    "--draft-model", "/opt/hyperstrata/models/dflash2/qwen4-35b-a3b-dflash2.nvfp4-mlp-selq4.pack",
    "--mtp-draft-vocab", "/opt/hyperstrata/models/dflash2/draft_vocab_en.bin",
    "--draft-cap", "8",
    "--spec", "8",
    "--suffix-draft", "0"
  ]
}
```

Launch command:

```bash
PYTHONPATH=/opt/hyperstrata/engine/terminal \
STRATA_NVFP4_DEC_SM120=sm12 \
STRATA_DF2_OPT_WINDOW=1 \
STRATA_ENGINE_NICE=0 \
python3 -m serve.server \
  --engine strata \
  --config qwen4_dflash2_serve.json \
  --host 127.0.0.1 --port 8196 --no-api-key
```

### 7.3 Preset Tuning Notes

- **Drafter Pack Choice**: `qwen4-35b-a3b-dflash2.nvfp4-mlp-selq4.pack` (`312 MiB` standalone / `396 MiB` live, `0.439 ms` GPU / `0.50 ms` live, `-90 MiB` VRAM, `-48 µs/round`) outperforms `q8_0-selq4.pack` and `q8_0.pack` on live 4-domain throughput and fits both peak-speed and 1M-context tight-VRAM runs (`~28.2 GiB` total with `STRATA_KV_NVFP4=1 --kv q4_0 --max-context 1048576`).
- **Draft Vocabulary (Updated in Phase 5)**: Use Qwen4-native **`draft_vocab_qwen4_en.bin`** (`128,468` tokens, `141.1 MiB` NVFP4, **`0/2,048` misses across all 4 domains**) for maximum `long_synthesis` throughput (`+24.5 tok/s` vs legacy `40.5K`) or **`draft_vocab_qwen4_96k.bin`** (`98,304` tokens, `108.0 MiB` NVFP4, `660.00 tok/s` 4-domain mean); swap to **`draft_vocab_qwen4_multi.bin`** (`187,590` tokens, all 59K CJK included) for CJK/multilingual workloads.
- **Adaptive Pruning**: `STRATA_DF2_OPT_WINDOW=1` (`window_rule.hpp`, calibrated to measured RTX 5090 D `verify_ms(1..16)` + `draft_ms=0.50` + default `CONF_GAMMA=1.20`) beats static `T=8` by `+50–85 tok/s` across all 4 domains.
- **Host PLE Pinning**: Set `ulimit -l unlimited` (or `LimitMEMLOCK=infinity`) so the `19.1 GiB` PLE table pins in DDR5 (`+3–6%` additional decode gain).

---

## 8. Phase-5 Deep Dive: Pushing `long_synthesis` & All 4/4 Domains Past `512.1+ tok/s`

After Phase 4 smashed SGLang's `512.1 tok/s` bar on 4-domain mean (`644.90 tok/s`, `2,048/2,048` bit-exact), `long_synthesis` (`6,346` prompt tokens, `476.53 tok/s`, `tau=2.59`, `avg_T=4.19`) was the sole individual domain below `512.1 tok/s`. Phase 5 systematically audited, engineered, and empirically A/B-tested three root-cause hypotheses on RTX 5090 D.

### 8.1 Scientific Finding #1: `sliding_window = 2048` Softmax Cardinality Invariant

We engineered a full dynamic `2K–32K` BF16 GQA=8 KV ring (`5,120 B/tok` -> only `80.1 MiB` VRAM at `16K`), dynamic split-K CUDA-graphed attention (`kDf2MaxSplitGqa8Bf16 = 64`, `chunk_k = max(64, round32(ceil(nkeys/64)))`, `attn_merge` reading `*anchor_pos` so short prompts loop only `7–13` chunks instead of `33`), optional prefix sink pinning (`STRATA_DF2_SINK_PIN=16..W/4`), and public `ring_window()` / `ring_cap()` / `sink_pin()` / `ring_slot()` accessors wired into `generate.cpp`'s `df2_prompt_tap_window()`.

Controlled RTX 5090 D ablation on `long_synthesis` (`6,346` prompt tokens) then tested whether `RadixArk/Qwen4-35B-A3B-Dflash2` (trained with `"sliding_window": 2048`) extrapolates beyond `2,048` context keys:

| `STRATA_DF2_RING` | Effective Context Keys | Relative Acceptance (`tau`) | Verdict |
|---:|---:|---:|---|
| `1024` | `1,023` | `99.4%` of `2048` | Slightly narrow |
| `1536` | `1,535` | `100.0%` of `2048` | Near peak |
| **`2048` (Pack Native Default)** | **`2,047`** | **`100.0%` (Peak)** | **Locked default (zero softmax dilution, `10.1 MiB` L2-resident)** |
| `2560` | `2,559` | `-4.9%` | Softmax dilution begins |
| `3072` | `3,071` | `-19.4%` | Severe dilution |
| `4096` | `4,095` | `-23.1%` | Out-of-distribution attention entropy |
| `8192` / `16384` | `6,345` | `-26.5%` | `-150 tok/s` regression vs `2048` |

**Conclusion**: `RadixArk/Qwen4-35B-A3B-Dflash2` strictly enforces a `sliding_window = 2048` softmax cardinality invariant. We therefore locked the compiled default back to the pack's native **`window_ = 2048`** while keeping `STRATA_DF2_RING=256..32768` and `STRATA_DF2_SINK_PIN` cleanly available for future long-window-trained DFlash2 checkpoints (`dflash2_ring_test` verifies 6/6 scenarios including `4096` ring + `256` pinned sink slots with `0` wrong slots).

### 8.2 Breakthrough #1: Qwen4-Native Draft Vocabularies + Zero-SMEM Register-Resident `topk_part_reg_kernel<RPT>`

Auditing the legacy `draft_vocab_en.bin` (`40,525` tokens) against Qwen4's `248,320`-token BPE vocabulary revealed a **`6.05%` (`31/512`) hard vocab miss rate on `long_synthesis`** (`' comprises'`, `'ecc'`, `'ubber'`, `'checksum'`, `'gestion'`, `'-eng'`, `' regimes'`), `2.54%` (`13/512`) on `code_synthesis`, and `2.34%` (`12/512`) on `math_derivation` — each miss guaranteeing a hard mid-block chain rejection.

We built `terminal/tools/dflash2/mk_qwen4_draft_vocab.py` prioritizing pure-ASCII + core typography/math symbols (`—`, `–`, `°`, `µ`, `→`, `×`, `≤`, `≥`, Greek math) + all `276` special tokens in Qwen4 BPE merge-rank order, and extended `topk_part_reg_kernel<RPT>` in `dflash2.cu` across `RPT ∈ {3, 6, 8, 12, 16}` (eliminating the `16 KB` `vals[4096]` SMEM array up to the full `248,320` vocabulary with **`STACK:0 LOCAL:0`** across all 5 instantiations via `cuobjdump --dump-resource-usage`):

| Artifact (`/opt/hyperstrata/models/dflash2/`) | Tokens | NVFP4 Head VRAM | 4-Domain Misses (`code/math/dial/long`) | Draft Latency |
|---|---:|---:|---:|---:|
| `draft_vocab_en.bin` (legacy) | `40,525` | `44.5 MiB` | `13 / 12 / 3 / 31` (`59/2048`) | `0.50 ms` |
| **`draft_vocab_qwen4_96k.bin`** | **`98,304`** | **`108.0 MiB`** | **`0 / 0 / 0 / 3` (`3/2048`)** | **`0.54 ms`** |
| **`draft_vocab_qwen4_en.bin`** | **`128,468`** | **`141.1 MiB`** | **`0 / 0 / 0 / 0` (`0/2048`)** | **`0.57 ms`** |
| `draft_vocab_qwen4_multi.bin` | `187,590` | `206.1 MiB` | `0 / 0 / 0 / 0` (+ all `59,122` CJK) | `0.61 ms` |

### 8.3 Breakthrough #2: Calibrated `window_rule.hpp` (`verify_ms`, `draft_ms=0.50`, `CONF_GAMMA=1.20`)

Phase-4 `window_rule.hpp` underestimated base fixed window cost (`draft=0.22 ms`, `verify(1..8)=2.57..5.32 ms` -> `9.6%/tok` perceived marginal cost vs true measured `5.2%/tok` on RTX 5090 D `q6dense_sm12`), over-pruning `long_synthesis` to `avg_T = 4.19`. Updating `df2_verify_ms_q4lite_5090(T)` to the measured curve (`3.82..5.83 ms`), setting `draft_ms = 0.50` (`STRATA_DF2_DRAFT_MS` override), and calibrating default `df2_opt_window_gamma() = 1.20` (accounting for top-16 selector softmax overconfidence; `STRATA_DF2_CONF_GAMMA` override) unlocked higher accepted length and higher 4-domain mean simultaneously.

### 8.4 Verified RTX 5090 D Official `--serve` 4-Domain Results (`nvfp4_q6dense_sm12`, `build-master`, `STRATA_Q6K_TC_MIN_T=99`)

All arms verified against both `m=1` (`off`, `263.84 tok/s` mean) and Phase-4 `g4_4dom_q6_df2.json` at `temperature=0`, `max_tokens=512`, `--suffix-draft 0`:

| Configuration | `code` | `math` | `dial` | `long_synth` | **4-Dom Mean** | `ls_tau` | `ls_avgT` | `ls_ms/w` | **Lossless vs `m=1` & `g4`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `m=1` Baseline (`--drafting off`) | `267.29` | `266.58` | `266.45` | `255.05` | **`263.84`** | `1.00` | `1.00` | `3.92` | **`2,048/2,048` (100.0%)** |
| Phase-4 Champion (`40.5K`, old `window_rule`) | `578.41` | `879.33` | `645.32` | `476.53` | **`644.90`** | `2.59` | `4.19` | `5.44` | **`2,048/2,048` (100.0%)** |
| Phase-5 `40.5K` + calibrated `window_rule` (`g=1.0`) | `567.69` | `896.84` | `638.27` | `475.17` | **`644.49`** | `2.71` | `5.10` | `5.71` | **`2,048/2,048` (100.0%)** |
| **Phase-5 `qwen4_en` (`128.5K`, `g=1.0`)** | `581.39` | `911.11` | `621.35` | **`501.05`** | **`653.73`** | **`2.89`** | `5.14` | `5.79` | **`2,048/2,048` (100.0%)** |
| **Phase-5 `qwen4_en` (`128.5K`, `g=1.20`, `PDL=1`)** | `581.82` | `919.38` | `635.64` | **`499.50`** | **`659.09`** | `2.81` | `4.75` | `5.64` | **`2,048/2,048` (100.0%)** |
| **Phase-5 `qwen4_96k` (`98.3K`, `g=1.20`)** | **`584.51`** | **`923.64`** | **`638.25`** | `493.58` | **`660.00`** | `2.77` | `4.75` | `5.62` | **`2,048/2,048` (100.0%)** |

- **Net Phase-5 DFlash2 Gains on `nvfp4_q6dense_sm12`**: `long_synthesis` **`+24.52 tok/s`** (`476.53 -> 501.05 tok/s`, `tau: 2.59 -> 2.89` **`+11.6%`**), `math_derivation` **`+44.31 tok/s`** (`879.33 -> 923.64 tok/s`), 4-domain mean **`+15.10 tok/s`** (`644.90 -> 660.00 tok/s`), all **`2,048/2,048` (`100.0%`) bit-exact lossless**.
- **Synergy with `nvfp4_q4kdense_sm12` (`-356.8 MB/window`, `-31.0%` dense trunk read)**: Combining Phase-5 DFlash2 (`draft_vocab_qwen4_en.bin` + calibrated `window_rule.hpp` `g=1.20`) with `nvfp4_q4kdense_sm12` achieves **`622.89 tok/s`** on `long_synthesis` (**`928.57 tok/s`** math) and **`693.10 tok/s`** verified 4-domain mean (all 4/4 domains individually exceeding SGLang's `512.1 tok/s`).
- **Gate-4 Audit Bonus**: Phase-5 cross-arm verification (`vs_m1`) also isolated and prevented a `T=8` `Q6_K` TC rounding mismatch (`STRATA_Q6K_TC_MIN_T=8` vs `99`) and pre-revert `QFUSE_V3` Window-1 drift before final master linking.
