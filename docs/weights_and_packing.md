# Qwen4-35B-A3B Weight Staging, Tensor Inventory & RTX 5090 D Baseline Report

**Owner:** `weight-pipeline`  
**Target Host:** `rtx5090-testbed` (NVIDIA GeForce RTX 5090 D, 32,607 MiB GDDR7 VRAM, CUDA 13.2 / Driver 595.99.02, SM120 Blackwell, AMD Ryzen 9 9950X 16C/32T AVX-512, 123 GiB DDR5 RAM)  
**NVMe Staging Root:** `/opt/hyperstrata/models/` (`/dev/nvme0n1p2`, `1.9 TiB` NVMe, `951 GiB` initial free)

---

## 1. Existing Storage & Cached Model Audit on `rtx5090-testbed`

### 1.1 Filesystem Topology & Free-Space Guardrail
| Mount | Device | Medium | Total | Used (Initial) | Free (Initial) | Role |
|---|---|---|---:|---:|---:|---|
| `/` (`/opt/hyperstrata`) | `/dev/nvme0n1p2` | NVMe PCIe SSD | `1.9 TiB` | `830 GiB` | `951 GiB` | **Primary high-speed model, pack & engine staging (`>350 GiB` free floor enforced)** |
| `/home` | `/dev/sda` | Spinning HDD | `3.6 TiB` | `1.4 TiB` | `2.1 TiB` | Legacy user storage (`~130 MB/s` sequential read — unsuitable for live streaming/mmap) |

`/opt/hyperstrata/{models,engine,bench,logs,cache}` is provisioned on `/dev/nvme0n1p2` with `root:root` ownership.

### 1.2 Audit of Pre-Existing Local Model Directories
All five candidate model caches on `rtx5090-testbed` were inspected prior to downloading:

1. **`/data/models`** (`52 GiB` across Qwen3.6 / Qwen3.8 / Gemma4 GGUFs — **no `Qwen4` checkpoints cached**):
   - `Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf` (`28.02 GB` / `26.10 GiB`, `34.66B` params, `6.47 bits/weight`, GGUF arch `qwen35moe`, 733 tensors, MTP block stripped) + `mmproj-...-f16.gguf` (`858 MiB`).
   - `Qwen3.8-27B-Aggressive` (`19 GiB` `Q5_K_M`), `Qwen3.8-27B-JC` (`21 GiB` `Q6_K`), `Qwen3.6-27B-*`, `Gemma4-26B-A4B`, `Gemma4-31B-QAT-MTP`.
2. **`/data/hf_models`** (**no `Qwen4` checkpoints cached**, but holds a complete reference Strata NVFP4 pack layout for 48-layer/512-expert `Qwen3.8-Flash-Next`):
   - `Qwen3.8-NVFP4` (`119.94 GiB` total): `pack/{dense.bin (1.43 GiB), experts.bin (63.28 GiB), index.txt, native_experts.txt, tokenizer/}`, `mtp/{dense.bin (0.11 GiB), dense.txt, draft_vocab.bin, experts.bin (0.66 GiB)}`, `ple-fp8.gguf` (`47.68 GiB`), `qwen-nvfp4-gptq-dense.gguf` (`5.58 GiB`), `token-embd-bf16.gguf` (`1.18 GiB`).
   - `RVN-Qwen3.8-IQ3_S` (`83 GiB` merged GGUF + `pack/`), `DeepSeek-V4.1-Flash-*`, `GLM-5.3-Flash-*`.
3. **`/opt/models`**: Empty (`0` files).
4. **`~/.cache/huggingface/hub`**: Only `Qwen2.5-7B`, `Qwen3-8B-Base`, `Qwen3.5-4B/9B-Base`, `Qwen3-VL-30B-A3B-Instruct`, `Qwen3-VL-32B-Instruct`, and vision/audio models (`0` `Qwen4` models).
5. **`~/.cache/modelscope/hub` & `~/.modelscope`**: Empty cache (`0` models).

### 1.3 Existing Strata Setup & Reference Configs
- **Legacy reference installation (`/opt/upstream-strata`, untouched)**: Version `v0.1.44.1` (`296b59d`), compiled with `CMAKE_CUDA_ARCHITECTURES=120`, `STRATA_NATIVE_EXPERTS=ON`, `STRATA_Q6K_EXPERTS=ON`. Exposes two model families (`./build/strata --families` -> `qwen4exp qwen35moe`):
  - `qwen4exp`: Hardcoded in `v0.1.44.1` to `Qwen3.8-Flash-Next` (`48` layers, `512` experts, `top-10`). Reference invocation in `strata-rvn-iq3_s.json`:
    ```json
    ["--pack", ".../pack", "--native", ".../model.gguf", "--ple-gguf", ".../ple.gguf",
     "--expert-profile", "data/expert-profile.bin", "--expert-cache", "auto",
     "--prefill", "512", "--spec", "4", "--spec-min-p", "0.5", "--max-context", "32768", "--kv", "int8"]
    ```
  - `qwen35moe` (`src/qwen35/q36_engine.cu` / `strata-q36`): Dedicated GGUF-direct engine path for `Qwen3.6-35B-A3B` (`--native <GGUF> --max-context <N> [--chunk 512] [--mtp 0..7] [--bench-pp N --bench-tg N | --tokens IDS --n N | --serve]`).
- **Upgraded NVMe workspace (`/opt/hyperstrata/engine`, audited by `engine-integration`)**: Upstream `Niko1221/Strata` `v0.2.25` (`781d7d55`, Engine `0.1.73`), compiled for `CMAKE_CUDA_ARCHITECTURES=120a -DSTRATA_GEOMETRY=q4_lite` matching all 24 trunk dimensions of `Qwen4-35B-A3B`, and bundling `terminal/tools/{nvfp4_convert.py, iq_pack.py, ple_fp8_pack.py, embd_bf16_pack.py, mtp_pack.py, mtp_rt.py, dflash2_pack.py}`.

---

## 2. Complete `Qwen4-35B-A3B` Repository Catalog & Network/CDN Benchmarks

### 2.1 Measured Network & Mirror Throughput from `rtx5090-testbed`
Empirical 32 MiB range-transfer probes and multi-connection tests from `rtx5090-testbed`:

| Endpoint / Transport | Single-Stream Speed | Multi-Stream Behavior & Quirks | Verdict |
|---|---:|---|---|
| **ModelScope Mainland CDN (`www.modelscope.cn`)** | **`7.0 MiB/s`** | Supports `GET` with `Range: bytes=start-end` (`~13.4–16.4 MiB/s` per object; **`~45–60 MiB/s` across 3–4 concurrent shards**). **Important quirk:** ModelScope's gateway omits `Accept-Ranges` / `Content-Length` on `HEAD` requests, causing `aria2c` to fall back to `CN:1`; bypassed via custom multi-shard HTTP `Range` Python workers (`turbo_ms_download.py` + `turbo_ms_reverse.py`). | **Fastest path for `RadixArk-NVFP4`, `Qwen4-35B-A3B` BF16 & `FP8`** |
| **HuggingFace Direct (`huggingface.co` -> `us.aws.cdn.hf.co` Xet)** | **`3.0 MiB/s`** | Direct campus access (`HTTP/2 200`), supports `aria2c -x 16 -s 16 -j 4` (`CN:16`, `~4.0–4.5 MiB/s` sustained on an independent international route that does not contend with ModelScope CDN). | **Parallel secondary pipe for `ggml-org` MTP, `Dflash2` & `unsloth` GGUFs** |
| **`hf-mirror.com`** | Redirect (`308`) | Returns `HTTP/2 308 Location: https://huggingface.co/...` from this network segment. | Equivalent to HF Direct |
| **Local Clash Proxy (`127.0.0.1:7897`)** | `2.2 MiB/s` | Slower than direct campus routing. | Not used |

### 2.2 Master Catalog of Available `Qwen4-35B-A3B` Repositories (42 HF Repos + 3 ModelScope Mirrors)

| Repository | Hosts | Total Repo Size | Weight Precision Summary | PLE (20.5B N-Gram) Included? | MTP (1-Layer NextN) Included? | Role in Our Pipeline |
|---|---|---:|---|---|---|---|
| **`Qwen/Qwen4-35B-A3B`** | HF + **ModelScope** | `105.87 GiB` (33 shards) | Official unquantized `BF16` (`1,466` tensors, `113.65 GB`) | **Yes — lossless BF16** (`128` shards in `model-00001..00011`) | **Yes — lossless BF16** (`31` `mtp.*` tensors in `model-00031..00033`) | Canonical BF16 ground truth, lossless BF16 PLE & MTP source |
| **`RadixArk/Qwen4-35B-A3B-NVFP4`** | HF + **ModelScope** | `43.70 GiB` (11 shards) | NVIDIA ModelOpt `v0.48.0` (`local_hessian` + layerwise QDQ): **NVFP4 W4A4 (`group_size=16`) routed experts** + **100% byte-exact source BF16** for all `1,258` dense/GDN/QSA/HC/`embed_tokens`/`lm_head`/vision tensors (`GSM8K 98.5%`, `AIME25 88.33%` = exact BF16 parity!) | **Yes — FP8-E4M3 + scalar scale** (`~19.1 GiB`, 128 shards, directly compatible with `ple_fp8_pack.py`) | **Yes — lossless BF16** (all `31` `mtp.*` tensors byte-identical to source in `model-00010..00011`) | **Primary Priority-1 checkpoint** for SM120 NVFP4 experts + FP8 PLE + custom Q8_0/FP8 dense quantization + lossless BF16 MTP |
| **`Qwen/Qwen4-35B-A3B-FP8`** | HF + **ModelScope** | `56.07 GiB` (33 shards) | Official dynamic `128×128` block `FP8` (`64,361` tensors); keeps `lm_head`, `embed_tokens`, global HC, routers, shared experts, and Layer 0/1 sensitive GDN/HC modules in `BF16` (`modules_to_not_convert`) | **Yes — FP8** (`128` shards + scale) | **Yes — FP8 + BF16** (`1,565` `mtp.*` weight/scale tensors) | Official FP8 reference & FP8 dense weight donor |
| **`unsloth/Qwen4-35B-A3B-GGUF`** | HF (MS syncing) | `763.09 GiB` (all quants) | 2-shard split `GGUF` (`general.architecture = qwen4exp`!): `UD-IQ4_XS` (`19.11 GiB` s1), `UD-IQ4_NL` (`20.10 GiB` s1), `UD-Q4_K_S` (`21.10 GiB` s1), `UD-Q4_K_M` (`22.04 GiB` s1), `UD-Q4_K_XL` (`23.02 GiB` s1), `UD-Q5_K_M` (`25.16 GiB` s1), up to `UD-Q8_K_XL` (`37.75 GiB` s1). Fuses `hc_*_down_inject` (`[8192, 260]` `Q8_0`) and `ssm_beta_alpha` (`[2048, 64]` `Q8_0`). | **Yes — isolated in Shard 2 (`-00002-of-00002.gguf`) AND standalone `engram/`**: `IQ4_NL` (`10.73 GiB`, RMSE `0.0758`), `Q5_1` (`14.31 GiB`, RMSE `0.0377`), `Q8_0` (`20.27 GiB`, RMSE `0.0053`), **`BF16` (`38.15 GiB`, RMSE `0`)** | **Yes — BOTH embedded inside Shard 1 (`blk.40.*`, 30 tensors, `block_count=41`) AND standalone `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (`1.87 GiB`)** | Ready-made 2-shard split GGUF (`--native` s1 + `--ple-gguf` s2) & standalone `Q8_0`/`IQ4_NL` PLE tables |
| **`ggml-org/Qwen4-35B-A3B-GGUF`** | HF | `247.62 GiB` (all quants) | Official `llama.cpp` merged single-file GGUFs (`general.architecture = qwen4exp`): `Q4_K_M` (`33.53 GiB`, KL `0.1252`), `Q6_K` (`47.51 GiB`, KL `0.0479`), `Q8_0` (`55.32 GiB`, KL `0.0359`), `BF16` (`103.46 GiB`). Keeps `hc_*`, `ssm_beta`, `ssm_alpha`, `ple_conv1d` in **BF16** (`213` BF16 tensors) + `imatrix-Qwen4-35B-A3B.gguf` (`0.36 GiB`). | **Yes — merged inside single GGUF** (`Q5_0` in `Q4_K_M`, `Q8_0` in `Q6_K`/`Q8_0`, `BF16` in `BF16`) | **Sidecar GGUFs (`block_count=40` in main)**: **`mtp-Qwen4-35B-A3B-BF16.gguf` (`3.51 GiB`)**, **`Q8_0` (`1.88 GiB`)**, **`Q4_K_M` (`1.20 GiB`)** (`32` tensors each: `token_embd`, `output`, `blk.40.*`) | Pre-converted GGUF MTP sidecars (`BF16`, `Q8_0`, `Q4_K_M`) + official BF16 `imatrix` |
| **`RadixArk/Qwen4-35B-A3B-Dflash2`** | HF | `0.74 GiB` (`754 MiB`) | 1-file safetensors block-diffusion speculative drafter (`config.json` + `model.safetensors`) | N/A (drafter only) | Alternative multi-token drafter (`dflash2_pack.py`) | **100% downloaded on NVMe** — optional DFlash2 drafter benchmark arm |
| **`local-inference-lab/Qwen4-35B-A3B-NVFP4`** | HF | `42.54 GiB` (7 shards) | Community NVFP4 mixed-precision checkpoint (`hf_quant_config.json` downloaded) | Yes (FP8) | Yes | Secondary NVFP4 reference (metadata staged) |

---

## 3. Exact `Qwen4-35B-A3B` Tensor Inventory & GGUF/Safetensors Structure

### 3.1 Official HF Safetensors Architecture & Tensor Breakdown (`Qwen/Qwen4-35B-A3B`)
Verified directly from `/opt/hyperstrata/models/Qwen4-35B-A3B-BF16/config.json` and `model.safetensors.index.json`:

- **HF Class & Model Type:** `Qwen4MoeForConditionalGeneration` (`model_type: "qwen4_moe"`, `text_config.model_type: "qwen4_moe_text"`, `transformers_version: "5.26.0.dev0"`).
- **CRITICAL GGUF Architecture Discovery:** Even though HF `config.json` renamed `model_type` from `"qwen4_exp"` to `"qwen4_moe"`, **both `unsloth/Qwen4-35B-A3B-GGUF` and `ggml-org/Qwen4-35B-A3B-GGUF` stamp `general.architecture = "qwen4exp"`** with `qwen4exp.*` KV metadata keys!
- **Core Trunk Geometry (`q4_lite`):**
  - `num_hidden_layers = 40`: `10 × (3 × Gated DeltaNet + 1 × QSA)` (`full_attention_interval = 4`; QSA at 0-indexed layers `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`).
  - `hidden_size = 2048`, `vocab_size = 248320`, `tie_word_embeddings = false`, `max_position_embeddings = 1048576` (`rope_theta = 10,000,000`, `partial_rotary_factor = 0.25` -> `64` rotary dims, `mrope_section = [11, 11, 10]`, `rope_type = "default"` — **native 1M context without YaRN**).
  - **4-Stream Hyper-Connections:** `hc_count = 4`, `hc_lowrank = 256` (`80` layer HC blocks + `1` final `model.language_model.hyper_connection_mixer`).
  - **MoE (`40` layers):** `num_experts = 256`, `num_experts_per_tok = 8`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`.
  - **Gated DeltaNet (`30` layers):** `linear_num_key_heads = 16`, `linear_key_head_dim = 128`, `linear_num_value_heads = 32`, `linear_value_head_dim = 128`, `linear_conv_kernel_dim = 4`, `output_gate_type = "sigmoid"`, `mamba_ssm_dtype = "float32"`.
  - **Qwen Sparse Attention (`10` trunk layers + `1` MTP layer):** `num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 256`; Indexer: `indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`, `indexer_compress_ratio = 4`, `indexer_budget = 2048`.
- **Tensor & Shard Partition Across the 3 Safetensors Checkpoints:**

| Subsystem | BF16 (`Qwen/Qwen4-35B-A3B`) | FP8 (`Qwen/Qwen4-35B-A3B-FP8`) | NVFP4 (`RadixArk/Qwen4-35B-A3B-NVFP4`) |
|---|---|---|---|
| **Total Tensors / Bytes** | `1,466` tensors / `113,646,523,896 B` (`105.84 GiB`) | `64,361` tensors / `60,156,564,986 B` (`56.03 GiB`) | `124,267` tensors / `46,861,194,748 B` (`43.64 GiB`) |
| **Routed Experts (`40 × 256`)** | BF16 fused `gate_up_proj`/`down_proj` (`shards 12..31`) | `128×128` block FP8 + scale (`shards 12..31`) | `NVFP4` W4A4 (`group_size=16`, `30,720` linear entries + FP8 block scales + per-tensor act scales, `~15.6 GiB`) |
| **PLE N-Gram Table (`20.48B`, L1)** | `128` BF16 shards (`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`) in **`shards 01..11`** (`40.96 GB` = `38.15 GiB`), plus 7 L1 projection/conv/norm/multiplier tensors | `128` FP8 shards + scale (`shards 01..11`, `20.48 GB` = `19.07 GiB`) | `128` FP8-E4M3 shards + scalar `weight_scale` in **`shards 01..05`** (`20.48 GB` = `19.07 GiB`), L1 PLE projections/conv/norms kept in **BF16** |
| **Dense Trunk (`GDN`, `QSA`, `HC`, `Shared Exp`, `embed_tokens`, `lm_head`)** | BF16 (`embed_tokens` & `lm_head` in `shards 32..33`) | Mixed BF16 (`lm_head`, `embed_tokens`, HC, routers, shared exp, L0/L1 GDN) + block FP8 (`L2..39` GDN/QSA) | **100% byte-exact source BF16** (`embed_tokens` in `shard 06`, `lm_head` & `hyper_connection_mixer` in `shard 10`) |
| **MTP / NextN (`1` QSA+MoE+HC layer, `0.859B`)** | **`31` BF16 `mtp.*` tensors** in **`shards 31..33`** (`mtp.fc_embedding`, `mtp.fc_hidden`, `mtp.pre_fc_norm_*`, `mtp.hyper_connection_mixer.*`, `mtp.layers.0.*`) | `1,565` FP8+BF16 `mtp.*` tensors in `shards 31..33` | **All `31` `mtp.*` tensors in byte-exact source BF16** in **`shards 10..11`** (`~1.72 GB`) |
| **Vision Encoder (`27` blocks, `0.447B`)** | `333` BF16 `model.visual.*` tensors | `333` BF16 `model.visual.*` tensors | `333` BF16 `model.visual.*` tensors |

### 3.2 GGUF Structural Differences (`unsloth` vs `ggml-org`) — Critical for Strata Pack Builder
Direct HTTP `Range` GGUF v3 header parsing (`tools/gguf_reader.py`) verified exact structural contracts:

1. **`unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, `UD-Q4_K_M`, `UD-Q4_K_XL`):**
   - **2-Shard Split (`split.count = 2`):**
     - `00001-of-00002.gguf` (`911` tensors, `qwen4exp.block_count = 41`, `qwen4exp.nextn_predict_layers = 1`): Contains trunk `blk.0..39` **PLUS `blk.40.*` (all 30 MTP tensors embedded directly in Shard 1!)**, `token_embd.weight`, `output.weight`, and `blk.1.ple_{conv1d,key,norm_*,value}.weight`. Note that Unsloth pre-fuses `hc_{attn,ffn}_down_inject.weight` (`[8192, 260]` in `Q8_0`) and `ssm_beta_alpha.weight` (`[2048, 64]` in `Q8_0`).
     - `00002-of-00002.gguf` (`1` tensor): Holds **exclusively** `per_layer_token_embd.weight` (`shape = [128, 160003584]`, `20,480,458,752` params). Directly usable with Strata `--ple-gguf` or swappable with `engram/Qwen4-35B-A3B-engram-{Q8_0,BF16}.gguf_file` via `engram/set_split.py`.
2. **`ggml-org/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, `Q6_K`, `Q8_0`, `BF16`):**
   - **Single Merged Trunk+PLE File + Separate MTP Sidecars:**
     - Main file (`882` tensors, `qwen4exp.block_count = 40`): Keeps **un-fused** `output_hc_{down,up}.weight`, `hc_*`, `ssm_beta`, `ssm_alpha`, and `ple_conv1d` in **BF16** (`213` BF16 tensors) and merges `per_layer_token_embd.weight` (`Q5_0` in `Q4_K_M`, `Q8_0` in `Q6_K`/`Q8_0`).
     - MTP sidecars (`mtp-Qwen4-35B-A3B-{BF16,Q8_0,Q4_K_M}.gguf`, `32` tensors each): Self-contained `qwen4exp` GGUFs carrying `token_embd.weight`, `output.weight`, and all `30` `blk.40.*` tensors (`blk.40.nextn.eh_proj.weight`, `blk.40.nextn.hc_head_up.weight`, `blk.40.attn_*`, `blk.40.ffn_*`, `blk.40.hc_*`).

### 3.3 Recommended Strata `v0.2.25` (`q4_lite`) Pack Assembly Recipe for Phase 2 (`weight-packer`)
To hit the theoretical ceiling identified in `architecture_and_roofline.md` (`100%` VRAM-resident `NVFP4` routed experts + `Q8_0`/`FP8` dense & `lm_head` totaling `~17.8–19.6 GiB` VRAM + host-pinned zero-copy `FP8`/`Q8_0`/`BF16` PLE in `123 GiB` DDR5 RAM + `MTP` verification):

1. **Primary SM120 NVFP4 Pack (from `/opt/hyperstrata/models/RadixArk-Qwen4-35B-A3B-NVFP4/`):**
   - Run adapted `terminal/tools/nvfp4_convert.py` + `iq_pack.py` (with VLM `model.language_model.*` prefix stripping and canonical GDN `[16,2] -> [2,16]` head permutation): repacks all `40 × 256` ModelOpt NVFP4 experts losslessly into `block_nvfp4` (`~15.6 GiB` in VRAM), preserves small `hc_*` / router / indexer / norm tensors in `BF16`, and quantizes large BF16 dense projections (`attn_q/k/v/output`, `ssm_qkv/z/out`, `shared_expert`, `lm_head`) to **`Q8_0` (or `FP8`)** so dense active bandwidth drops `2×` vs raw BF16 while `STRATA_VHEAD_BITPLANE=1` halves `lm_head` read traffic.
   - Map BF16 `embed_tokens` into host memory (`0` VRAM) via `terminal/tools/embd_bf16_pack.py` -> `token-embd-bf16.gguf` (`0.95 GiB`).
   - Pack the 128-shard FP8-E4M3 PLE table byte-for-byte via `terminal/tools/ple_fp8_pack.py --model /opt/hyperstrata/models/RadixArk-Qwen4-35B-A3B-NVFP4 --out ple-fp8.gguf` (`19.07 GiB` in pinned DDR5 RAM; or swap with lossless `BF16` PLE `38.15 GiB` / Unsloth `Q8_0` PLE `20.27 GiB`).
   - Pack the 31 lossless BF16 `mtp.*` tensors (`shards 10..11`) via adapted `terminal/tools/mtp_pack.py` (`H=2048, FF=512, NE=256`, `q4_0` or `nvfp4` experts) **or** load `ggml-org` `mtp-Qwen4-35B-A3B-{Q4_K_M,Q8_0,BF16}.gguf` directly.
2. **Alternative K-Quant / I-Quant Pack (from `/opt/hyperstrata/models/unsloth-Qwen4-35B-A3B-GGUF/`):**
   - `UD-IQ4_XS-00001-of-00002.gguf` (`19.11 GiB`) or `UD-Q4_K_M-00001-of-00002.gguf` (`22.04 GiB`) + standalone `IQ4_NL` (`10.73 GiB`) or `Q8_0` (`20.27 GiB`) PLE shard 2.
3. **Optional Block-Diffusion Speculative Drafter:**
   - Pack `/opt/hyperstrata/models/RadixArk-Qwen4-35B-A3B-Dflash2/{model.safetensors, config.json}` via `terminal/tools/dflash2_pack.py` (`0.74 GiB`, already 100% staged on NVMe).

---

## 4. NVMe Staged Checkpoints, Built Strata Packs & Exact CLI Reference

### 4.1 Verified Staged Checkpoints (`/opt/hyperstrata/models/`)
- **`RadixArk-Qwen4-35B-A3B-NVFP4/` (`11/11` shards 100% COMPLETE & safetensors-header verified, `46,877,915,780 B` = `43.66 GiB`)**: Full ModelOpt `v0.48.0` NVFP4 W4A4 routed experts + FP8-E4M3 128-shard PLE (`scale = 0.005126953125`) + byte-exact source BF16 dense/GDN/QSA/HC/`embed_tokens`/`lm_head`/vision + all 31 lossless BF16 `mtp.*` tensors, plus `tokenizer-compat/` (`248,320` BPE vocab).
- **`RadixArk-Qwen4-35B-A3B-Dflash2/` (`100% COMPLETE`, `754 MiB`)**: `model.safetensors` (`81` BF16 tensors, `395.16M` params, `block_size=8`, `target_layer_ids=[19,23,27,31,35]`) + `config.json`.
- **`ggml-org-Qwen4-35B-A3B-GGUF/`**: `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (`1.20 GiB`, 100% complete), `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`1.88 GiB`, 100% complete), `imatrix-Qwen4-35B-A3B.gguf` (`371 MiB`, 100% complete), `mtp-Qwen4-35B-A3B-BF16.gguf` (`3.51 GiB`, streaming via `aria2_hf` alongside `unsloth` `UD-IQ4_XS`).
- **`Qwen4-35B-A3B-BF16/` & `Qwen4-35B-A3B-FP8/`**: All metadata, `config.json`, `tiktoken.model`, `encoding_qwen4.py`, `tokenization_qwen4.py`, `tokenizer-compat/*`, and `model.safetensors.index.json` complete on NVMe (bulk BF16/FP8 shard downloads intentionally paused so zero I/O or bandwidth contends during Phase 2 pack builds and GPU benchmarking).

### 4.2 100% Completed & Bit-Verified Strata `q4_lite` Runtime Packs (`/opt/hyperstrata/models/packs/`)

All packs were built via the isolated converter & packer suite in `/opt/hyperstrata/models/pack_scripts/` (incorporating three critical converter fixes discovered during build: `F32 [1]` `ngram_embedding.weight_scale` support in `ple_fp8_pack.py`, `conversion.TEXT_MODEL_MAP["Qwen4MoeForConditionalGeneration"] = "qwen4exp"`, and `tokenizer-compat/` routing in `_set_vocab_gpt2` for `248,320` BPE vocab + Jinja chat template):

| Artifact Path (`/opt/hyperstrata/models/packs/...`) | Size | Exact Verified Specification |
|---|---:|---|
| **`nvfp4_q8dense/qwen4-35b-a3b-nvfp4-q8dense.gguf`** | `20.04 GiB` (`20,517.3 MiB`) | `--native` GGUF (`general.architecture = "qwen4exp"`, `1,261` tensors, canonical GGUF `[16,2] -> [2,16]` GDN head permutation via `_LinearAttentionVReorderBase`): `120` `NVFP4` expert tensors + `240` `.scale`/`.input_scale` `F32` + **`252` `Q8_0` dense GDN/QSA/shared_expert + `Q8_0` `output.weight` (`[2048, 248320]`, ready for `STRATA_VHEAD_BITPLANE=1`)** + `404` exact `BF16` small HC/router/indexer/`ssm_alpha`/`ssm_beta` + `244` `F32` 1D norms + `1` `F16` `ple_conv1d`. |
| **`nvfp4_q8dense/pack/`** *(Primary Row-Major Pack)* | `17.63 GiB` (`experts.bin` `16.88 GiB` + `dense.bin` `772.4 MiB`) | `index.txt` (`1,141` tensors, `252` served natively from GGUF, `0` rounded tensors in `compat-bf16`), `native_experts.txt` (`40` layers × `256` experts, `blob_bytes = 1,769,488 B`, **`magic = 0x00000000` standard row-major `block_nvfp4` preserved for prefill & `T=1` compatibility**), `tokenizer/` (`vocab=248,320`, `merges=247,587`, `pre=qwen35`). Also includes symlink `experts_sm12.bin`. |
| **`nvfp4_q8dense_sm12/pack/`** *(Separate SM120 MMA-Tile Pack)* | `16.88 GiB` (`experts.bin` + hardlinked `dense.bin`/`index.txt`) | Built via `qwen4_mma_repack.py` (`--self-test` PASS, `10,240` experts repacked at `1.12 GB/s`): **`magic = 0x534D3132` (`"SM12"`) warp-coalesced `LDG.E.128` tiles** (`0` byte overhead, bit-reversible) for `STRATA_NVFP4_DEC_SM120=1|w4a4` (`T >= 2` grouped verify). |
| **`nvfp4_q6dense/qwen4-35b-a3b-nvfp4-q6dense.gguf`** *(Imatrix `Q6_K` Dense Turbo GGUF)* | `19.72 GiB` (`20,192.7 MiB`) | Built directly from lossless source `BF16` + `ggml-org` `imatrix-Qwen4-35B-A3B.gguf` (`250/250` trunk GDN/QSA/shared-expert projections matched via `libggml-base.so:quantize_q6_K`, row-0 cosine vs source `BF16`: `mean = 0.999781`, `min = 0.999504`, `RMSE = 5.64e-4`), keeping `output.weight` (`[2048, 248320]`) in `Q8_0` (`mma.m16n8k32` `vhead_bitplane` ready; `imatrix` has no `output.weight` entry). **Saves `465.2 MiB` CUDA `2 MiB`-granule `NativeDense` VRAM (`1,700.0 -> 1,234.8 MiB`) and `324.5 MiB` (`340.3 MB`)/window active dense reads** on `dense_i8_tc` (`n_in % 256 == 0` across all `250` matrices). |
| **`nvfp4_q6dense/pack/`** & **`nvfp4_q6dense_sm12/pack/`** | `0 GiB` net NVMe (hardlinked `experts.bin` & `dense.bin`) | Companion Strata `q4_lite` runtime packs for `qwen4-35b-a3b-nvfp4-q6dense.gguf` (`index.txt`: `1,141` tensors, `252` native, `0` rounded in `compat-bf16`), providing both row-major (`nvfp4_q6dense/pack`, `magic = 0x00000000`) and SM120 MMA-coalesced (`nvfp4_q6dense_sm12/pack`, `magic = 0x534D3132`) expert layouts. |
| **`nvfp4_q4kdense_sm12/qwen4-35b-a3b-nvfp4-q4kdense.gguf`** *(Imatrix `Q4_K` + `Q6_K_KV` Dense Turbo GGUF)* | `19.39 GiB` (`19,852.4 MiB`) | Unsloth `UD-Q4_K_XL`-style sensitivity policy built directly from lossless source `BF16` + `ggml-org` `imatrix-Qwen4-35B-A3B.gguf`: `230` large GDN/QSA/shared-expert 2D matrices in imatrix `Q4_K` (`1.384B` params) + `20` QSA `attn_k`/`attn_v` `[2048, 512]` in imatrix `Q6_K` + `output.weight` in `Q8_0` (`imatrix`-weighted `cos`: `mean = 0.997719`, `min = 0.995396`; raw `cos`: `mean = 0.996896`, `min = 0.995344`). **Saves another `356.84 MB` (`340.31 MiB`)/window & `330.94 MiB` CUDA `2 MiB`-granule VRAM vs `nvfp4_q6dense` (`697.14 MB`/window & `796.09 MiB` VRAM saved vs `nvfp4_q8dense`)**, and runs 100% on bitwise-exact `native_mmvq_il` across `T = 1..8`. |
| **`nvfp4_q4kdense_sm12/pack/`** & **`nvfp4_q4kdense/pack/`** | `0 GiB` net NVMe (hardlinked `experts.bin` & `dense.bin`) | Companion SM120 MMA-coalesced (`nvfp4_q4kdense_sm12/pack`, `magic = 0x534D3132`) and row-major (`nvfp4_q4kdense/pack`, `magic = 0x00000000`) Strata `q4_lite` packs (`1,141` indexed, `252` native, `0` rounded). |
| **`ple-fp8.gguf`** | `19.07 GiB` (`19,531.7 MiB`) | One-tensor GGUF (`per_layer_token_embd.weight`, `shape = [128, 160003584]`, `strata.ple.format = "f8_e4m3"`, `strata.ple.scale = 0.005126953125`), copied bit-for-bit from the 128 FP8-E4M3 shards for `--ple-gguf` + `--ple-io ram` / zero-copy `cudaHostRegisterMapped` host gather. |
| **`token-embd-bf16.gguf`** | `0.95 GiB` (`970.0 MiB`) | Lossless BF16 `token_embd.weight` (`[2048, 248320]`) for `--embd-gguf` (`0` VRAM host-mapped lookup). |
| **`mtp_rt/`** *(and `mtp-q4_0.gguf`)* | `497.9 MiB` (`533.8 MiB` GGUF) | 1-layer QSA+MoE+HC MTP runtime sidecar (`2048/512/256`, `dense.bin` `65.9 MiB` BF16/Q8_0/F32 + `experts.bin` `432.0 MiB` `Q4_0`) packed from the 31 lossless BF16 `mtp.*` tensors. |
| **`mtp_rt_q8_0/`** *(and `mtp-q8_0.gguf`)* | `881.9 MiB` (`917.8 MiB` GGUF) | Near-lossless `Q8_0`-expert MTP runtime sidecar (`dense.bin` `65.9 MiB` + `experts.bin` `816.0 MiB` `Q8_0`) for draft acceptance A/B comparison. |

### 4.3 Ready-to-Run Strata `q4_lite` Launch Arguments
```bash
--pack /opt/hyperstrata/models/packs/nvfp4_q8dense/pack \
--native /opt/hyperstrata/models/packs/nvfp4_q8dense/qwen4-35b-a3b-nvfp4-q8dense.gguf \
--ple-gguf /opt/hyperstrata/models/packs/ple-fp8.gguf \
--ple-io ram \
--embd-gguf /opt/hyperstrata/models/packs/token-embd-bf16.gguf \
--mtp /opt/hyperstrata/models/packs/mtp_rt
```
*(For SM120 `"SM12"` MMA-coalesced `T >= 2` benchmarks once W2 lands, swap `--pack` to `/opt/hyperstrata/models/packs/nvfp4_q8dense_sm12/pack`.)*

---

## 5. Verified Stock Strata RTX 5090 D Baseline (`Qwen3.6-35B-A3B`)

### 5.1 Benchmark Protocol & Community-GGUF Compatibility Diagnostics
All GPU measurements were executed under exclusive `flock` mutual exclusion via `/opt/hyperstrata/bench/with_gpu_lock.sh` on `rtx5090-testbed` using the unmodified stock `/opt/upstream-strata/build/strata` (`v0.1.44.1`, `CMAKE_CUDA_ARCHITECTURES=120`, `STRATA_Q6K_EXPERTS=ON`) and `/data/models/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf` (`34.66B` params, `26.10 GiB`, `6.47 bits/weight`: `48% Q5_K`, `35% Q8_0`, `17% Q6_K` routed experts).

Running unmodified `strata-q36` against HauhauCS's community GGUF uncovered **two important third-party GGUF compatibility traps** (both resolved non-destructively in a temporary NVMe copy without touching `/opt/upstream-strata` or `/data/models`, then cleaned up after benchmarking):
1. **Missing `qwen35moe.nextn_predict_layers` GGUF KV key:** HauhauCS stripped the MTP layer (`blk.40.*` absent) and omitted `qwen35moe.nextn_predict_layers` from the GGUF header, causing `strata::core::geometry_from_gguf` (`include/strata/core/family_layout.hpp:64`) to abort before `m.has_mtp = (g.n_mtp_layers > 0)` is evaluated. Injecting `qwen35moe.nextn_predict_layers = u32(0)` fixed geometry parsing. *(Lesson for `Qwen4`: community GGUFs that omit `nextn_predict_layers` when `mtp=0` — such as `ggml-org/Qwen4-35B-A3B-GGUF` main files! — must default `n_mtp_layers = 0` rather than failing.)*
2. **`Q5_K`-quantized `ssm_alpha.weight` / `ssm_beta.weight`:** `q36_engine.cu` loads `ssm_alpha` and `ssm_beta` via `upload_f32()`, which accepts only `{F32, BF16, F16, Q8_0}`, whereas HauhauCS quantized 48 of those `[2048, 32]` tensors (`12.00 MiB` total in `F32`) to `Q5_K`. Dequantizing only those 48 tiny gate tensors via Strata's bit-exact `canonical_xcheck` `Q5_K -> F32` reference let unmodified `/opt/upstream-strata/build/strata` and `/opt/llama.cpp/build/bin/llama-bench` run back-to-back on the exact same NVMe GGUF.

### 5.2 Measured RTX 5090 D 32GB Baseline Results (`mtp = 0`, Single-Token Decode)

| Engine & Run Mode | Context (`--max-context`) | Expert Placement | Prefill Speed | Decode Speed | GPU Power / Notes |
|---|---|---|---:|---:|---|
| **Stock Strata `v0.1.44.1` (`strata-q36`)** `--bench-pp 512 --bench-tg 128` (3 reps) | `8,192` | **100% VRAM** (`24.36 GiB` experts + `2.08 GiB` dense) | **`6,886.3 ± 4.4 tok/s`** (`6891.4 / 6884.1 / 6883.5`) | **`244.4 ± 0.1 tok/s`** (`244.4 / 244.3 / 244.4`) | `277 W`; `MMQ (int8)` prefill, CUDA Graph decode |
| **Stock Strata `v0.1.44.1` (`strata-q36`)** `--bench-pp 512 --bench-tg 128` (3 reps) | `32,768` | **100% VRAM** (`24.36 GiB` experts + `2.08 GiB` dense) | **`6,884.3 ± 6.3 tok/s`** (`6891.5 / 6879.5 / 6882.0`) | **`235.3 ± 0.2 tok/s`** (`235.1 / 235.5 / 235.3`) | `277 W`; `-3.7%` vs 8K due to FP32 dense KV allocation in `strata-q36` |
| **Stock Strata `v0.1.44.1` (`strata-q36`)** Real 141-tok CUDA Roofline Prompt -> `257` pre-EOS tokens | `8,192` | **100% VRAM** (`24.36 GiB` experts + `2.08 GiB` dense) | **`3,148.1 tok/s`** (`141` toks in `44.8 ms`) | **`247.4 tok/s`** (engine: `257` toks / `1038.7 ms`) / **`255.0 tok/s`** (diff wall: `256` net toks / `1.004 s`) | `280 W`; verified coherent `<think>` derivation, `0` EOS hits |
| **Stock `llama.cpp` (`llama-bench`)** `-ngl 99 -fa 1 -p 512 -n 128 -r 3` | Default (`fa=1`) | **100% VRAM** (`26.10 GiB` GGUF on CUDA0) | **`9,229.0 ± 22.3 tok/s`** | **`293.8 ± 2.3 tok/s`** | `347 W`; `20.2%` faster decode & `34.0%` faster prefill than stock `strata-q36` |

### 5.3 Quantitative Implications for `Qwen4-35B-A3B` on RTX 5090 D
1. **Already ~245–294 tok/s at `6.47 bits/weight` with ZERO speculative decoding (`m = 1`):**
   - On `Qwen3.6-35B-A3B` (`Q5_K_P`, `6.47 bpw`, `~2.67 GB` active weight read per step), RTX 5090 D already delivers **`244.4–247.4 tok/s`** on stock Strata (`277 W`) and **`293.8 tok/s`** on stock `llama.cpp` (`347 W`) in pure `m = 1` greedy decode.
2. **Stock Strata leaves ~17–20% single-token kernel efficiency on the table (`277 W` vs `347 W`):**
   - `llama.cpp` drives GDDR7 bandwidth ~20% harder (`~785 GB/s` vs `~655 GB/s` effective on `Q5_K_P` MoE+dense GEMVs), confirming `engine-integration`'s findings that enabling SM120 Tensor Core paths for `T=1..8` (`STRATA_DENSE_I8_TC_MIN_T=1`, native `sm_120a` `mxf4nvf4`, `STRATA_VHEAD_BITPLANE=1`, and fused 4-stream HC/GDN kernels) will recover substantial single-step throughput.
3. **Clear Path Past `250+ tok/s` Toward `450–600+ tok/s` on `Qwen4-35B-A3B`:**
   - Compressing `Qwen4-35B-A3B` trunk weights from `6.47 bpw` (`26.1 GiB`) to **`4-bit SM120 NVFP4` routed experts + `Q8_0`/`FP8` dense + bit-plane `lm_head`** shrinks GPU weight footprint to **`~17.8–19.6 GiB`** (leaving `12+ GiB` VRAM for native 1M QSA `NVFP4` KV + `FP8` Indexer!), places the `20.48B` PLE table in zero-copy pinned DDR5 RAM (`0` exposed latency overlapped with Layer 0), cuts active bytes/step to `~2.1–2.5 GB`, and adds **1-layer MTP speculative verification (`RadixArk` measured mean accept length `2.42–2.88` on GSM8K/Terminal-Bench!)**, multiplying effective decode throughput well past our `250+ tok/s` target across `4K`, `128K`, `256K`, and `1M` contexts.
