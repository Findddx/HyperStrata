<h1 align="center">HyperStrata: SM120a Blackwell Inference Engine for Qwen4-35B-A3B</h1>

<p align="center">
  <b>693.1 tok/s Lossless 4-Domain Mean (928.6 tok/s Math, ALL 4/4 Domains &gt; 512.1) · 460.3 tok/s 8K&rarr;1K E2E (0.493 s TTFT) · 1,102.9 tok/s @ c=64 /v1 · 100% GPU-Resident Native 1M Context (337.5 tok/s, 18/18 NIAH) on a Single 32 GB RTX 5090</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Architecture-NVIDIA_Blackwell_SM120a-0F3557" alt="SM120a">
  <img src="https://img.shields.io/badge/CUDA-13.2-1F7A73" alt="CUDA 13.2">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B_(q4__lite)-1D5B8C" alt="Qwen4-35B-A3B">
  <img src="https://img.shields.io/badge/Context-Native_1%2C048%2C576_Tokens-0F3557" alt="1M Context">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-627D98" alt="MIT License"></a>
</p>

---

**HyperStrata** is a deeply hardware-co-designed C++20/CUDA 13.2 local inference engine and kernel suite for **`Qwen/Qwen4-35B-A3B`** (`35B` MoE+DeltaNet+QSA trunk + `20.48B` Per-Layer N-Gram Embedding [PLE] + `0.395B` DFlash2 block-diffusion drafter) on **32 GB NVIDIA Blackwell (`SM120a`) GPUs**, built on top of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.25`).

<p align="center">
  <img src="assets/benchmark_head_to_head.svg" width="100%" alt="HyperStrata vs Official SGLang Cookbook Benchmark">
</p>

---

## Key Verified Results (Single 32 GB RTX 5090, SM120a)

All benchmarks below were measured under strict single-GPU hardware mutual exclusion (`bench/with_gpu_lock.sh --strict-idle`), `--prompt-cache 0 --suffix-draft 0 --lookup-chain 0` (zero prompt-lookup or prefix-cache shortcuts), dual-clock OpenAI SSE client vs. engine timing cross-checks (`<= 0.48%` discrepancy), and `0` non-finite logits:

1. **Single-Stream Peak Decode (`c=1`, Lossless `T=0.0`, ALL 4/4 Non-Trivial Domains `> 512.1 tok/s`):**
   - **`693.10 tok/s` 4-domain mean** (**`928.57 tok/s` mathematical derivation**, **`677.39 tok/s` multi-turn technical dialogue**, **`622.89 tok/s` 6.3K document synthesis**, **`543.56 tok/s` code synthesis**) in **`22.60 GiB` VRAM** (`nvfp4_q4kdense_sm12` + Qwen4-native `98.3K` draft vocabulary + CUDA 13 PDL) — outperforming SGLang's official RTX 5090 `512.1 tok/s` peak by **`+181.0 tok/s` (`+35.3%`) on the 4-domain mean** and **`+416.5 tok/s` (`+81.3%`) on math**, with every single domain individually exceeding `512.1 tok/s`! (`nvfp4_q6dense_sm12` reaches **`660.07 tok/s` mean** / **`923.46 tok/s` math**.)
   - **Mathematically & Empirically Lossless Speculation:** **`2,048 / 2,048` (`100.0%`) exact token-ID identity** against non-speculative `m=1` decoding (`271.12 tok/s`) and **`7 / 7` bit-identical subsystem `STATE_HASH` digests** across `261` speculative rejections (`ExactTgtAcc = 43.62%`, `PPL = 43.25`).
2. **Sampled ShareGPT Decode (`c=1`, `T=0.6`):**
   - **`534.68 tok/s` (`q6`) / `534.60 tok/s` (`q4k`) 4-domain mean** (**`597.70 tok/s` peak**) — **`+214.4 tok/s` (`+66.9%`) faster** than SGLang on a 96 GB RTX PRO 6000 (`320.3 tok/s`), and faster at `T=0.6` than SGLang's `T=0.0` peak on RTX 5090.
3. **Official SGLang Cookbook §2.7 `8K In + 1K Out` End-to-End (`10` Requests):**
   - **`460.26 tok/s` E2E throughput (`+85.0%` vs. SGLang's `248.74 tok/s`)**, **`0.493 s` Time-to-First-Token (`16,968 tok/s` prefill — `2.80×` faster** than SGLang's `1.381 s`), **`1.620 ms` TPOT (`617.1 tok/s`)**, and **`4.51 GiB` lower VRAM** (`23.21 GiB` vs. `27.72 GiB`).
4. **High-Concurrency OpenAI `/v1` Serving (`c = 1..64`):**
   - **`1,084.44 tok/s` @ `c=32`** (`0.97 s` p50 TTFT, `26.63 GiB` VRAM) and **`1,102.85 tok/s` @ `c=64`** (`29.29 GiB` VRAM, `0` OOM) — **`16×` higher concurrency** than SGLang's `c=4` ceiling on 32 GB RTX 5090.
5. **100% GPU-Resident `128K` / `256K` / Native `1M` (`1,048,576`-Token) Context:**
   - **`18 / 18` Needle-in-a-Haystack (NIAH) passkey recall** (`5% / 50% / 95%` depths, zero cyclic repetition), sustaining **`463.86 tok/s` @ `128K`**, **`429.35 tok/s` @ `256K`**, and **`337.48 tok/s` steady-state decode @ `1,047,575` tokens** inside **`29.98 GiB` VRAM** (`+1.86 GiB` free, `0` PCIe KV swaps), where standard 32 GB deployments run out of memory above `32K`.

---

## System Architecture & Seven Core Engineering Pillars

<p align="center">
  <img src="assets/architecture_pipeline.svg" width="100%" alt="HyperStrata SM120a Execution and Memory-Hierarchy Architecture">
</p>

### Why Standard NVFP4 Engines Hit a ~512 tok/s Wall on `Qwen4-35B-A3B`

A byte-exact parameter audit of `Qwen/Qwen4-35B-A3B` (`40` layers = `10 × [3 × Gated DeltaNet + 1 × Qwen Sparse Attention]`, `256` routed experts `top-8` + `1` shared expert, `4`-stream Gated Hyper-Connections, `248,320` vocabulary) reveals a counter-intuitive bottleneck:
- Out of **`3.325B` active parameters per token**, only **`1.008B` (`30.3%`)** belong to the `8` routed experts (`40 × 8 × 3.15M`), while **`2.317B` (`69.7%`)** belong to **always-active dense weights** (`30` Gated DeltaNet blocks = `1.132B`, `10` QSA blocks = `0.330B`, `40` shared experts + routers = `0.146B`, `81` Hyper-Connection mixers = `0.201B`, and `lm_head` = `0.509B`).
- Leaving the `2.317B` dense trunk in BF16 streams **`4.63 GB` of dense weights on every verification step** (`~2.9 ms` on GDDR7 before running a single routed expert or draft step).

### Seven Hardware-Co-Designed Solutions

1. **Imatrix-Calibrated `Q4_K` / `Q6_K` / `Q8_0` Dense Trunk + Single-Pass `NTILES=1..8` INT8 Tensor Core GEMM + CUDA 13 PDL (`dense_i8_tc.cu`):**
   Compresses active trunk dense traffic from `4.63 GB` (BF16) down to **`0.80 GB` (`Q4_K` trunk + `Q6_K` QSA KV, `cos = 0.9977` vs. BF16, `ExactTgtAcc = 43.62%`)** or **`1.15 GB` (`Q6_K`)**, paired with epilogue tail-trigger CUDA 13 Programmatic Dependent Launch (`786` graph edges), next-chunk `prefetch.global.L2`, and single-pass `NTILES=1..8` INT8 Tensor Core GEMMs (`0` register spills) across `T = 9..64`.
2. **100% VRAM-Resident `"SM12"` Pre-Swizzled NVFP4 MoE (`nvfp4_decode_sm120.cu` + `moe_fp4_tc.cu`):**
   `tools/qwen4_mma_repack.py` losslessly permutes all `40 × 256 = 10,240` NVFP4 experts (`group_size=16`, E2M1 nibbles + UE4M3 scales) into warp-coalesced `LDG.E.128` Tensor Core tiles (`0x534D3132 = "SM12"`), fitting **100% of experts in `16.88 GiB` VRAM** (`all_resident_ = true`, `0` CPU doorbells). Dispatches low-row speculative windows (`T <= 8`) via hardware `cvt.rn.f16x2.e2m1x2` + `HMMA` (`sm12`, `48.9 µs/layer`) and wide batches (`c=8..64`) via Blackwell 5th-Gen block-scaled FP4 Tensor Cores (`OMMA.SF.16864` / `mxf4nvf4.block_scale`, `w4a4`).
3. **Zero-Copy 2 MiB THP Host-Pinned PLE (`ple-fp8.gguf`, `0 B` GPU VRAM):**
   Maps the `20.48B`-parameter (`19.07 GiB` FP8-E4M3) Layer-1 N-Gram embedding table into locked `2 MiB` Transparent Huge Pages (`MADV_HUGEPAGE` + `mlock` + `cudaHostRegisterMapped`) in host DDR5 RAM. GPU warps gather the `128` prime-hashed 3-gram heads (`16 KB`/token, `< 2 µs`) directly over PCIe with zero CPU synchronization, freeing `19.1 GiB` of GPU VRAM.
4. **Causal + Learned `attn_hc.mix` DFlash2 Speculative Drafter (`AL: 3.20 -> 5.413`, `0.54 ms/step` w/ `98.3K` Head):**
   Recovers two critical training invariants of `RadixArk/Qwen4-35B-A3B-Dflash2` (`sliding_window=2048`): (a) lower-triangular `is_causal=true` intra-block attention, and (b) tapping `layer[l+1].attn_hyper_connection.mix(R_after_l)` at `l+1 in {20,24,28,32,36}` via zero-compute `df2_tap_copy`, boosting GSM8K acceptance length by **`+69%` (`3.20 -> 5.413`, `43.5%` full `7/7` blocks)**. Paired with mixed-precision `nvfp4-mlp-selq4` (`312 MiB` VRAM) and Qwen4-native **`98.3K` (`108 MiB` NVFP4, `0.54 ms/step`, `3/2,048` misses) / `128.5K` (`141 MiB`, `0.57 ms/step`, `0/2,048` misses)** draft heads with register-resident `topk_part_reg_kernel<3..16>` (`0` spills), every domain exceeds `512.1 tok/s`.
5. **Zero-Spill Whole-Window CUDA-Graphed `30`-Layer Gated DeltaNet & `81×` 4-Stream Hyper-Connections (`fused_gr.cu`, `verify_kernels.cu`):**
   Eliminates `208 B/thread` local-memory spills in `GrMulti16` (`STACK = 0` across every SM120a kernel), fuses 4-stream grouped RMSNorm (`4 × 2048`) + dynamic low-rank gates + Q8_1 quantization, and maintains exact FP32 recurrent state $S_t \in \mathbb{R}^{128 \times 128}$ across all 30 DeltaNet layers (`-2.17 ms` per `T=8` window).
6. **Native `1M` (`1,048,576`-Token) Long-Context Stack (`mrope.cu`, `qsa_select.cu`, `qsa_decode_attn.cu`):**
   Combines IEEE-754 **FP64 exact M-RoPE** (`theta = 10,000,000`, `< 1 ULP` phase drift at `1M`), **2-CTA cooperative cluster streaming Top-`512`** QSA block selection (`262,144` compressed blocks in **`34.1 µs` vs. `984 µs` radix sort — `28.9×` faster**), and **QAT-calibrated NVFP4 KV cache** (`5.625 GiB` across 10 QSA layers at `1M`).
7. **Stage-3 `STRATA_WINDOW_MAX_T=64` Continuous Batching & Canonicalized Batched Speculation (`build-batch64`):**
   Unlocks `T = 17..64` single-pass batching across dense TC, `640`-entry `resident_plan`, `MQ=16` wave-tiled QSA scoring, `pre75_slots_on()` batched attention (`8×` fewer launches: `640 -> 80`/step), and uniform power-of-two DFlash2 wave canonicalization (`35×` fewer CUDA graph captures: `1,688 -> 48`).

<p align="center">
  <img src="assets/long_context_1m_scaling.svg" width="100%" alt="100% GPU-Resident Long-Context Scaling and 32 GB VRAM Budget">
</p>

---

## Verified Master Scorecards

### 1. Head-to-Head vs. Official SGLang Cookbook (`Qwen4-35B-A3B` §2.5–2.7)

| Benchmark Dimension | SGLang RTX 5090 32GB (Official) | SGLang RTX PRO 6000 96GB (Official) | **HyperStrata SM120a on RTX 5090 32GB (Verified)** | Delta vs. SGLang |
|---|---|---|---|---|
| **Peak Single-Stream `c=1` (`T=0.0`, 4 Domains `>= 512` tok)** | `512.1 tok/s` (peak) | — | **`693.10 tok/s` 4-dom mean** (**`928.6` math** / **`677.4` dial** / **`622.9` 6.3K synth** / **`543.6` code**; `q4k_sm12` + `98.3K` vocab + `PDL=1`, `22.60 GiB`, **2,048/2,048 bit-exact vs. `m=1`**)<br>`q6_sm12`: **`660.07` mean** (**`923.5` math**) | **`+181.0` mean (`+35.3%`) / `+416.5` peak (`+81.3%`); 4/4 domains `> 512.1`** |
| **Single-Stream `c=1` (`T=0.6`, ShareGPT 4 Domains `>= 512` tok)** | — | `320.3 tok/s` | **`534.68` (`q6`) / `534.60` (`q4k`) tok/s mean** (**`597.7` peak**, `22.55 GiB` VRAM) | **`+214.4 tok/s` (`+66.9%`)** vs. PRO 6000 96GB |
| **§2.7 `8K In + 1K Out` E2E (`10` reqs, `10/10 × 1,024` tok)** | `248.74 tok/s` E2E · `1.381 s` TTFT (`5,932` pp) · `2.25 ms` TPOT · `27.72 GiB` | — | **`q8_sm12`**: **`460.26 tok/s` E2E** · **`0.493 s` TTFT (`16,968` pp)** · **`1.620 ms` TPOT (`617.1`)** · **`23.21 GiB`**<br>**`q6_sm12`**: **`424.04 tok/s` E2E** · `0.580 s` TTFT · `1.741 ms` TPOT · `22.80 GiB` | **`+85.0%` E2E · `2.80×` faster TTFT · `-28.0%` TPOT · `-4.51 GiB` VRAM** |
| **§2.5/2.6 `/v1` Concurrency (`c = 1..64`, `temp=0.6`)** | Hard cap **`c=4`** (`27.9–29.6 GiB`); **OOM at `c >= 8`** | `320.3` (`c=1`) / `1,167.8` (`c=8`) / `1,757.2` (`c=32`) | **`Batch32 W4A4`**: `271.9` (`c=1`) / `616.1` (`c=4`) / **`859.8` (`c=8`)** / **`982.7` (`c=16`)** / **`1,084.4 tok/s` (`c=32`, `0.97s` TTFT)** @ `26.63 GiB`<br>**`Batch64 W4A4`**: **`1,102.85 tok/s` (`c=64`)** @ `29.29 GiB`<br>**`Batch16 + DFlash2` (`WIN_CAP=16`)**: **`468.8` per-req (`443.7` agg `c=1`)** &rarr; **`853.1 tok/s` (`c=32`)** @ `25.83 GiB` *(canon `MAX_T=64`: `501.7` per-req `c=1` &rarr; `777.8` `c=32`)* | **`16×` higher concurrency (`c=64` vs. `c=4`); broke `1,100+ tok/s` on single 32 GB GPU** |
| **Long Context — `128K` (`131,095` tok, `int8` KV)** | **OOM (`> 32K`)** | — | **`3/3` NIAH** · `13,649 tok/s` pp (`9.65 s`) · **`463.86 tok/s` decode** · `24.16 GiB` | **100% GPU-resident** |
| **Long Context — `256K` (`262,167` tok, `k8v4` NVFP4 KV)** | **OOM (`> 32K`)** | — | **`3/3` NIAH** · `11,579 tok/s` pp (`22.73 s`) · **`429.35 tok/s` decode** · `25.05 GiB` | **100% GPU-resident** |
| **Long Context — Native `1M` (`1,047,575` tok, `q4_0` NVFP4 KV)** | **OOM (`> 32K`)** | — | **`3/3` NIAH** · `6,991.5 tok/s` pp (`150.17 s`) · **`337.48 tok/s` decode** · **`29.98 GiB` (`+1.86 GiB` free)** | **100% GPU-resident (`18/18` total NIAH, `0` PCIe swaps)** |

---

## Quickstart: Build, Pack & Serve

### Prerequisites

- **GPU & Driver:** NVIDIA Blackwell GPU (`SM120` / `SM120a`, 32 GB GDDR7 recommended) with CUDA Toolkit `>= 13.2` and driver `>= 595.x`
- **Host Memory & Storage:** `>= 64 GiB` DDR5 RAM (`128 GiB` recommended to lock the `19.07 GiB` FP8 PLE table in `2 MiB` Transparent Huge Pages) + NVMe SSD
- **Build Tools:** `cmake >= 3.28`, `ninja`, GCC `>= 13`, Python `>= 3.11` (`numpy`, `safetensors`, `tokenizers`, `requests`, `psutil`)

### 1. Clone Upstream Strata & Apply the HyperStrata SM120a Patch

```bash
export HYPERSTRATA_ROOT=/opt/hyperstrata
mkdir -p "$HYPERSTRATA_ROOT"/{models,logs,cache}

git clone https://github.com/Niko1221/Strata.git "$HYPERSTRATA_ROOT/engine"
cd "$HYPERSTRATA_ROOT/engine"
git checkout 781d7d55
git apply /path/to/HyperStrata/patches/qwen4_sm120a_full.patch

# Build 1: Single-Stream Peak & Native 1M Long-Context Binary (MAX_T=16)
cmake -S engine -B build-master -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_WINDOW_MAX_T=16 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q6K_EXPERTS=ON
ninja -C build-master -j "$(nproc)" strata

# Build 2: High-Concurrency c=1..64 Batch Binary (MAX_T=64)
cmake -S engine -B build-batch64 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_WINDOW_MAX_T=64 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q6K_EXPERTS=ON
ninja -C build-batch64 -j "$(nproc)" strata
```

### 2. Convert & Pre-Swizzle Model Packs (`RadixArk/Qwen4-35B-A3B-NVFP4` + `Dflash2`)

Download [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) into `$HYPERSTRATA_ROOT/models/RadixArk-Qwen4-35B-A3B-NVFP4` and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) into `$HYPERSTRATA_ROOT/models/RadixArk-Qwen4-35B-A3B-Dflash2`, then assemble the `"SM12"` pre-swizzled NVFP4 packs:

```bash
cd "$HYPERSTRATA_ROOT/engine"

# 1. Pack Q6_K dense trunk + NVFP4 routed experts + FP8 PLE + BF16 host embeddings
python3 terminal/tools/qwen4_convert_pack.py \
  --model "$HYPERSTRATA_ROOT/models/RadixArk-Qwen4-35B-A3B-NVFP4" \
  --out-dir "$HYPERSTRATA_ROOT/models/packs/nvfp4_q6dense" \
  --dense-type q6_k --steps trunk,pack,ple

python3 terminal/tools/embd_bf16_pack.py \
  --model "$HYPERSTRATA_ROOT/models/RadixArk-Qwen4-35B-A3B-NVFP4" \
  --out "$HYPERSTRATA_ROOT/models/packs/token-embd-bf16.gguf"

# 2. Offline-permute all 10,240 NVFP4 experts into SM120a LDG.E.128 Tensor Core tiles ("SM12")
cp -r "$HYPERSTRATA_ROOT/models/packs/nvfp4_q6dense/pack" \
      "$HYPERSTRATA_ROOT/models/packs/nvfp4_q6dense_sm12/pack"
python3 terminal/tools/qwen4_mma_repack.py \
  --pack "$HYPERSTRATA_ROOT/models/packs/nvfp4_q6dense_sm12/pack" --in-place

# 3. Build imatrix-guided Q4_K + Q6_K_KV champion dense pack & Qwen4-native draft vocabularies (98.3K / 128.5K)
python3 /path/to/HyperStrata/tools/build_nvfp4_q4kdense_imatrix.py
mkdir -p "$HYPERSTRATA_ROOT/models/dflash2"
python3 terminal/tools/dflash2/mk_qwen4_draft_vocab.py \
  --tokenizer "$HYPERSTRATA_ROOT/models/RadixArk-Qwen4-35B-A3B-NVFP4/tokenizer.json" \
  --out-dir "$HYPERSTRATA_ROOT/models/dflash2"

# 4. Pack the mixed-precision W4A16 SM120a NVFP4-MLP + Q8_0 DFlash2 speculative drafter
python3 terminal/tools/dflash2_pack.py \
  --src "$HYPERSTRATA_ROOT/models/RadixArk-Qwen4-35B-A3B-Dflash2" \
  --out "$HYPERSTRATA_ROOT/models/dflash2/qwen4-35b-a3b-dflash2.nvfp4-mlp-selq4.pack" \
  --nvfp4-mlp --sel-q4
```

### 3. Launch Turnkey OpenAI `/v1` Servers

```bash
# Single-stream peak throughput (Port 8000: 693.1 tok/s mean, 928.6 tok/s math, 4/4 domains > 512.1)
HYPERSTRATA_ROOT=/opt/hyperstrata ./bin/serve_qwen4_turbo.sh

# Native 1,048,576-token 100% GPU-resident long-context server (Port 8001: 337.5 tok/s @ 1M)
HYPERSTRATA_ROOT=/opt/hyperstrata ./bin/serve_qwen4_1m.sh

# High-concurrency c=1..64 batch server (Port 8002: 1,084.4 tok/s @ c=32, 1,102.9 tok/s @ c=64)
HYPERSTRATA_ROOT=/opt/hyperstrata MODE=plain BATCH=32 ./bin/serve_qwen4_api_batch.sh
```

### 4. Run Reproducible Verification & Benchmark Suites

```bash
# 4-domain lossless throughput + STATE_HASH 3-state speculative rollback audit (693.10 tok/s mean)
./bench/with_gpu_lock.sh --strict-idle --tag c1-verify -- \
  python3 ./bench/phase3_sweep.py \
    --label c1_q4k_df2 --pack q4kdense_sm12 --drafting dflash2 --suite four --state-hash \
    --extra-args-json '["--draft","dflash2","--draft-model","/opt/hyperstrata/models/dflash2/qwen4-35b-a3b-dflash2.nvfp4-mlp-selq4.pack","--draft-fallback","none","--mtp-draft-vocab","/opt/hyperstrata/models/dflash2/draft_vocab_qwen4_96k.bin","--spec","8"]' \
    --extra-env-json '{"STRATA_NVFP4_DEC_SM120":"sm12","STRATA_DF2_OPT_WINDOW":"1","STRATA_DF_PDL":"1"}' \
    --out "$HYPERSTRATA_ROOT/logs/c1_q4k_df2.json"

# Genuine 128K / 256K / Native 1M 3x3 Needle-in-a-Haystack + throughput matrix
./bench/with_gpu_lock.sh --strict-idle --tag ctx-1m -- \
  python3 ./bench/run_context_matrix_strata_wrapper.py \
    --label ctx_1m_df2 --pack q6dense_sm12 --drafting dflash2 \
    --max-context 1048576 --kv q4_0 --prefill 2048 --tiers 1m \
    --extra-env-json '{"STRATA_KV_NVFP4":"1","STRATA_NVFP4_DEC_SM120":"sm12","STRATA_DF2_OPT_WINDOW":"1"}' \
    --out-json "$HYPERSTRATA_ROOT/logs/ctx_1m.json" --out-md "$HYPERSTRATA_ROOT/logs/ctx_1m.md"
```

---

## Repository Structure

```text
HyperStrata/
├── assets/                     # Publication-grade architecture, roofline & benchmark SVGs
├── patches/
│   └── qwen4_sm120a_full.patch # Complete unified patch against Niko1221/Strata v0.2.25 (781d7d55)
├── bin/                        # Turnkey OpenAI /v1 server launchers (c=1 turbo, native 1M, c=1..64 batch)
├── tools/                      # Qwen4 pack pipeline & lossless SM120a "SM12" NVFP4 tile repacker
├── bench/                      # Hardware-mutex benchmark suite, dual-clock SSE verifier & NIAH generator
├── kernels/                    # Standalone SM120a CUDA headers & PyTorch FP32 unit parity harnesses
│   ├── qsa_ctx/                # FP64 M-RoPE, 2-CTA Cluster Top-512 QSA, NVFP4 KV & chunked GDN
│   └── subsys/                 # Zero-spill fused GDN, 4-stream Hyper-Connections & THP zero-copy PLE
├── docs/                       # Deep-dive mathematical proofs, kernel assembly & verification ledgers
└── scripts/                    # Reproducible SVG figure generator & repository audit scripts
```

---

## Acknowledgments & License

Engineered and maintained by [**@Findddx**](https://github.com/Findddx), building directly upon the [`Strata`](https://github.com/Niko1221/Strata) local inference engine by **Niko1221** and contributors, [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), and [`RadixArk`](https://huggingface.co/RadixArk)'s ModelOpt NVFP4 and DFlash2 checkpoints. Released under the [MIT License](LICENSE).
