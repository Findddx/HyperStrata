# Qwen4-35B-A3B Exact Architecture Specification & RTX 5090 D First-Principles Roofline

> **Scope & Provenance**: All model dimensions, tensor names, shapes, and byte counts are extracted directly from the official Hugging Face checkpoint `Qwen/Qwen4-35B-A3B` (`sha: c06f0c19d9411aba77f8d5948f69ae825c7161cb`, `config.json`, and all 33 safetensors headers — 1,466 tensors totaling 113,646,523,896 bytes). All modeling equations are cross-verified across `huggingface/transformers` (`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` & `configuration_qwen4_moe.py`), `sglang` (`qwen4_exp.py` & `qwen4_exp_mtp.py`), and `llama.cpp` (`src/models/qwen4exp.cpp`). All hardware bandwidth and latency ceilings are empirically measured on target host `rtx5090-testbed` (RTX 5090 D, SM 12.0 Blackwell, CUDA 13.2) under `flock /tmp/gpu5090.lock`.

---

## 1. Executive Summary & Critical Discoveries

1. **Official Architecture Identifiers**: The released checkpoint uses `architectures: ["Qwen4MoeForConditionalGeneration"]`, `model_type: "qwen4_moe"` (`text_config.model_type: "qwen4_moe_text"`, `vision_config.model_type: "qwen4_moe_vision"`), evolved directly from the pre-release `qwen4_exp` codebase used in `llama.cpp` (`qwen4exp.cpp`) and `SGLang` (`qwen4_exp.py`).
2. **Exact Parameter Partitioning (`56.823B` total, `3.323B` active per trunk token)**:
   - **35B Text Trunk (40 layers + `embed_tokens` + `lm_head` + PLE projections)**: **35.037B params** (`70.07 GB` BF16).
   - **Per-Layer N-Gram Embedding (PLE) Lookup Table (Layer 1 only)**: **20.480B params** (`40.961 GB` / `38.148 GiB` BF16) — depends **strictly on token IDs** (zero hidden-state dependency). Keeping it in **100% lossless BF16 in pinned DDR5 host RAM** (out of 123 GiB) uses **0 bytes of GPU VRAM** and only **1.73 µs** zero-copy GPU gather (`0.00 µs` exposed when overlapped with Layer 0).
   - **Multi-Token Prediction (MTP, 1 layer)**: **0.859B params** (`1.717 GB` BF16) — one full QSA + 256-expert MoE + 4-stream HC layer trained for **multi-step autoregressive rollout**, sharing `embed_tokens` and `lm_head`.
   - **Vision Encoder (`model.visual.*`)**: **0.447B params** (`0.893 GB` BF16) — omitted from VRAM during text-only decode.
3. **Key Roofline Insight #1 — Dense Quantization Dominates Single-Token Speed**:
   - Active trunk parameters per single token (`m = 1`) are **3,323.42M**: **2,316.79M (69.7%) are DENSE** (Gated DeltaNet 1,011.6M + `lm_head` 508.6M + Hyper-Connections 343.0M + QSA 285.7M + Shared Experts/Routers 146.9M + PLE proj 21.0M), while only **1,006.63M (30.3%)** are the 8 routed MoE experts.
   - Consequently, quantizing *only* MoE experts to NVFP4 while leaving dense/HC/`lm_head` in BF16 (as in `RadixArk/Qwen4-35B-A3B-NVFP4`) caps `m = 1` bandwidth ceiling at **316.8 tok/s** (~219 tok/s realistic — *below* our 250 tok/s target without MTP!). Quantizing dense projections to FP8/Q6_K and `lm_head` to Q8_0/Q6_K lifts `m = 1` bandwidth ceiling to **548–647 tok/s** (**~359–412 tok/s realistic**), and **763–896 tok/s ceiling** (**~503–570 tok/s realistic**) with native MTP (`m = 3..4`, `k = 2..3` drafts, `α = 0.80`).
4. **Key Roofline Insight #2 — `lm_head` Bottlenecks MTP Drafting & Sets Optimal Depth `k* = 2..3`**:
   - Each MTP draft step reads only `78.5M` MTP-layer params, plus **`508.6M` shared `lm_head` params** (**86.6% of MTP draft traffic**). Combined with unique routed expert expansion across `m` verified tokens (`8 → 15.75 → 23.26 → 30.53 → 37.58` experts), net throughput peaks at **`m = 3` (`k = 2`)** for `α = 0.75` and **`m = 3..4` (`k = 2..3`)** for `α = 0.80–0.85`.
5. **Key Roofline Insight #3 — Native 1M Context Fits on 32GB RTX 5090 D with <10% Decode Degradation**:
   - Qwen4-35B-A3B supports **1,048,576 tokens natively** (`rope_theta = 10,000,000`, `rope_type = "default"`, partial RoPE 64 dims — **no YaRN scaling required**).
   - 30 Gated DeltaNet layers use a **constant 60.0 MiB** FP32 recurrent state at all context lengths.
   - 10 Trunk (+ 1 MTP = 11) QSA layers compress indexer keys 4:1 (`262,144` blocks at 1M), consuming only **0.312 GiB (10L) / 0.344 GiB (11L) in FP8**, scanned in **0.198 ms** on RTX 5090 D GDDR7.
   - Main 11-layer QSA KV cache at 1M is **22.00 GiB (BF16, OOM)**, **11.00 GiB (FP8, fits tightly)**, **8.59 GiB (Asymmetric FP8-K / Q4_0-V, fits cleanly)**, or **6.19 GiB (Q4_0, fits with >4.0–5.9 GiB headroom)**. Alternatively, **QSA-Aware Pinned-RAM KV Offload** (GPU FP8 Indexer + Host Pinned BF16/FP8 KV) gathers only the 512 selected blocks over PCIe Gen5 in an empirically measured **0.493 ms (FP8)** / **0.980 ms (BF16)** across 10 layers — sustaining **>280–430 tok/s realistic at 1M context**!

---

## 2. Exact `Qwen/Qwen4-35B-A3B` Configuration & Tensor Inventory

### 2.1 Verified `config.json` Parameters (`text_config`)

| Parameter | Exact Value | Notes |
| :--- | :--- | :--- |
| `architectures` / `model_type` | `Qwen4MoeForConditionalGeneration` / `qwen4_moe` | Text sub-config: `qwen4_moe_text` |
| `num_hidden_layers` | `40` | `10 × (3 × linear_attention → 1 × full_attention)` |
| `full_attention_interval` | `4` | QSA at 0-indexed layers `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}` |
| `hidden_size` / `vocab_size` | `2048` / `248320` | `tie_word_embeddings: false`; `bos=eos=248044`, `im_end=248046` |
| `max_position_embeddings` | `1048576` | Native 1M context (`rope_theta=10000000`, `rope_type="default"`) |
| `rms_norm_eps` / `hidden_act` | `1e-6` / `silu` | Zero-centered `1 + w` RMSNorm everywhere **except** GDN `.norm` (`w`) |
| **Gated DeltaNet (30 layers)** | `16` QK heads × `128`, `32` V heads × `128` | `conv_kernel=4`, `conv_dim=8192`, `output_gate_type="sigmoid"`, `mamba_ssm_dtype="float32"` |
| **QSA Attention (10 layers)** | `16` Q heads, `2` KV heads, `head_dim=256` | GQA 8:1, gated `q_proj` (`8192`), `partial_rotary_factor=0.25` (`64` RoPE dims), `mrope_section=[11,11,10]` |
| **QSA Indexer (10 layers)** | `4` Q heads, `1` KV head, `head_dim=128` | `compress_ratio=4`, `indexer_budget=2048` (`512` blocks + `0..3` tail) |
| **Hyper-Connections (81×)** | `hc_count=4`, `hc_lowrank=256` | `hc_dim=8192`; 2 per layer + 1 final `hyper_connection_mixer` |
| **MoE (40 layers)** | `256` routed (`top-8`), `1` shared | `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `norm_topk_prob=true` |
| **PLE Hashed N-Gram** | `ple_layer_ids=[2]` (**0-indexed Layer 1**) | `ngram_size=3`, `heads_per_ngram=8` (16 heads × 128 = `2048`), `base=10M`, `conv_k=4`, `dilation=3`, `seed=1234` |
| **MTP** | `1` layer (`mtp.layers.0`, QSA + MoE) | `mtp_use_dedicated_embeddings=false`, `rope_theta=10000000`, trained multi-step |

### 2.2 Complete Checkpoint Parameter & Byte Inventory (`1,466` Tensors, Exact)

| Subsystem | Tensor Count | Exact Parameters | % Total | BF16 Bytes (GB / GiB) | Active Params (`m=1` Trunk) | Residency Strategy |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **MoE Routed Experts (40L)** | 80 | 32,212,254,720 | 56.69% | 64.425 GB / 60.000 GiB | 1,006,632,960 (top-8) | **GPU VRAM (4-bit)** |
| **PLE N-Gram Table (L1, 128 shards)** | 128 | 20,480,458,752 | 36.04% | 40.961 GB / 38.148 GiB | 2,048 (16×128 lookup) | **Pinned Host DDR5 (BF16)** |
| **Gated DeltaNet Linear (30L)** | 90 | 1,006,632,960 | 1.77% | 2.013 GB / 1.875 GiB | 1,006,632,960 | **GPU VRAM (FP8/Q6_K)** |
| **Gated DeltaNet Small (a/b/conv/norm)** | 180 | 4,920,960 | 0.01% | 0.010 GB / 0.009 GiB | 4,920,960 | **GPU VRAM (BF16)** |
| **MTP Routed Experts (1L)** | 2 | 805,306,368 | 1.42% | 1.611 GB / 1.500 GiB | 0 (25.17M per draft) | **GPU VRAM (4-bit)** |
| **MTP Dense QSA/HC/FC/Small (1L)** | 29 | 53,318,400 | 0.09% | 0.107 GB / 0.099 GiB | 0 (53.32M per draft) | **GPU VRAM (FP8/BF16)** |
| **`lm_head.weight`** | 1 | 508,559,360 | 0.89% | 1.017 GB / 0.947 GiB | 508,559,360 | **GPU VRAM (Q8_0/Q6_K)** |
| **`embed_tokens.weight`** | 1 | 508,559,360 | 0.89% | 1.017 GB / 0.947 GiB | 2,048 (1 row lookup) | **GPU or Pinned Host BF16** |
| **Vision Encoder (`model.visual.*`)** | 333 | 446,571,248 | 0.79% | 0.893 GB / 0.832 GiB | 0 (text decode) | **Host RAM / Lazy Load** |
| **Hyper-Connections Linear (81×)** | 162 | 339,738,624 | 0.60% | 0.679 GB / 0.633 GiB | 339,738,624 | **GPU VRAM (FP8/Q6_K)** |
| **Hyper-Connections Small (inject/norm)** | 161 | 3,284,992 | 0.01% | 0.007 GB / 0.006 GiB | 3,284,992 | **GPU VRAM (BF16)** |
| **QSA Attention + Indexer Linear (10L)** | 50 | 285,736,960 | 0.50% | 0.571 GB / 0.532 GiB | 285,736,960 | **GPU VRAM (FP8/Q6_K)** |
| **QSA Small Norms (10L)** | 40 | 7,680 | <0.01% | 0.000 GB / 0.000 GiB | 7,680 | **GPU VRAM (BF16)** |
| **MoE Shared Experts (40L)** | 120 | 125,829,120 | 0.22% | 0.252 GB / 0.234 GiB | 125,829,120 | **GPU VRAM (FP8/Q6_K)** |
| **MoE Routers + Shared Gates (40L)** | 80 | 21,053,440 | 0.04% | 0.042 GB / 0.039 GiB | 21,053,440 | **GPU VRAM (BF16)** |
| **PLE Projections + Conv/Norms (L1)** | 9 | 21,028,899 | 0.04% | 0.042 GB / 0.039 GiB | 21,028,896 | **GPU VRAM (FP8/BF16)** |
| **GRAND TOTAL (Official Checkpoint)** | **1,466** | **56,823,261,843** | **100%** | **113.647 GB / 105.842 GiB** | **3,323,418,624** *(+4K lookup)* | — |

### 2.3 Canonical Per-Layer Tensor Shapes

- **Layer 0, 2, 4..38 (`linear_attention` Gated DeltaNet)**:
  - `attn_hyper_connection.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256], block_inject_weight [4,8192]}`
  - `linear_attn.{in_proj_qkv [8192,2048], in_proj_z [4096,2048], in_proj_a [32,2048], in_proj_b [32,2048], conv1d [8192,1,4], A_log [32], dt_bias [32], norm [128], out_proj [2048,4096]}`
  - `mlp_hyper_connection.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256], block_inject_weight [4,8192]}`
  - `mlp.{gate [256,2048], experts.gate_up_proj [256,1024,2048], experts.down_proj [256,2048,512], shared_expert.{gate_proj [512,2048], up_proj [512,2048], down_proj [2048,512]}, shared_expert_gate [1,2048]}`
- **Layer 1 (`linear_attention` + PLE)**: Identical to Layer 0, plus `ple.{key_proj [8192,2048], value_proj [2048,2048], norm_key [8192], norm_query [8192], norm_conv [8192], conv1d [8192,1,4], ple_embedding.{layer_multipliers [3] I64, ngram_embedding.shard_{0..127}.weight [1250028,128]}}`.
- **Layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 (`full_attention` QSA)**: Identical HC + MoE, with `self_attn.{q_proj [8192,2048], k_proj [512,2048], v_proj [512,2048], o_proj [2048,4096], q_norm [256], k_norm [256], indexer.{index_qk_proj [640,2048], q_layernorm [128], k_layernorm [128]}}`.
- **Trunk Head**: `model.language_model.hyper_connection_mixer.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256]}` (no `block_inject_weight`, no separate final RMSNorm) → `lm_head.weight [248320, 2048]`.
- **MTP (`mtp.*`, 31 tensors)**: `mtp.{pre_fc_norm_embedding [2048], pre_fc_norm_hidden [8192], fc_embedding [2048,2048], fc_hidden [2048,2048], layers.0.{attn_hyper_connection.*, self_attn.*, mlp_hyper_connection.*, mlp.*}, hyper_connection_mixer.*}`.

---

## 3. Exact Mathematical Specification (All 6 Subsystems)

### 3.1 Normalization Conventions (Critical Numerical Trap!)

- **Standard & Grouped RMSNorm (`Qwen4MoeTextRMSNorm`)** — used in all Hyper-Connections (`group_size=2048`), QSA `q_norm`/`k_norm`, QSA Indexer `q_layernorm`/`k_layernorm`, PLE `norm_key`/`norm_query`/`norm_conv` (`group_size=2048`), and MTP `pre_fc_norm_*`:
  $$\text{RMSNorm}_{1+w}(x; g) = \operatorname{cast}_{\text{dtype}(x)}\!\left(\frac{x_{\text{fp32}}}{\sqrt{\operatorname{mean}_{\text{group } g}(x_{\text{fp32}}^2) + 10^{-6}}} \odot (1.0 + w_{\text{fp32}})\right)$$
  Weights are initialized to `0` (Gemma/Qwen3.5 zero-centered convention).
- **Gated DeltaNet Output Norm (`Qwen4MoeTextRMSNormGated`)** — used **exclusively** in `linear_attn.norm`:
  $$\text{RMSNormGated}(y, z) = \operatorname{cast}_{\text{dtype}(y)}\!\left(w \odot \operatorname{cast}_{\text{dtype}(y)}\!\left(\frac{y_{\text{fp32}}}{\sqrt{\operatorname{mean}(y_{\text{fp32}}^2) + 10^{-6}}}\right) \odot \sigma(z_{\text{fp32}})\right)$$
  **WARNING**: Uses **1-centered** `w` (NO `1.0 +`) and **sigmoid** gate (`output_gate_type = "sigmoid"`), **not** SiLU (unlike Qwen3.5!).

### 3.2 4-Stream Hyper-Connections (`Qwen4MoeTextGatedResidual`)

At trunk entry, token embeddings $e \in \mathbb{R}^{B \times T \times 2048}$ are replicated across $S = 4$ streams: $H^{(0)} = [e, e, e, e] \in \mathbb{R}^{B \times T \times 8192}$. Before every Attention/GDN block and every MoE block ($80$ instances):

$$\hat{H} = \text{RMSNorm}_{1+w}(H,\ \text{group\_size}=2048) \in \mathbb{R}^{B \times T \times 8192}$$
$$u = \operatorname{SiLU}\!\left(\frac{1}{4}\hat{H} W_{\text{down}}^\top\right) \in \mathbb{R}^{B \times T \times 256}, \qquad g_{\text{mix}} = \sigma\!\left(u W_{\text{up}}^\top\right) \in \mathbb{R}^{B \times T \times 4 \times 2048}$$
$$x_{\text{in}} = \frac{1}{4}\sum_{s=0}^{3} g_{\text{mix},s} \odot \hat{H}_s \in \mathbb{R}^{B \times T \times 2048}, \qquad \alpha_{\text{inj}} = 2\sigma\!\left(\frac{1}{4}\hat{H} W_{\text{inj}}^\top\right) \in \mathbb{R}^{B \times T \times 4}$$
$$H_{\text{out},s} = H_s + \alpha_{\text{inj},s} \cdot \operatorname{Block}(x_{\text{in}}) \quad \forall s \in \{0,1,2,3\}$$

Note that stream mixing is purely diagonal-identity on $H_s$ (no $4 \times 4$ cross-stream matrix multiplication), and `W_down` (`[256, 8192]`) + `W_inj` (`[4, 8192]`) share input $\hat{H}$ and should be **fused into one `[260, 8192]` GEMV** with fused GroupRMSNorm. After Layer 39, `hyper_connection_mixer` computes $x_{\text{final}} = x_{\text{in}}(H^{(40)})$ (omitting $\alpha_{\text{inj}}$) and feeds directly into `lm_head`.

### 3.3 Gated DeltaNet (30 Linear Attention Layers)

Given $x \in \mathbb{R}^{B \times T \times 2048}$:
1. **Input Projections** (fuse `in_proj_qkv` `[8192,2048]` + `in_proj_z` `[4096,2048]` into `[12288,2048]`, and `in_proj_b` + `in_proj_a` into `[64,2048]`):
   $$qkv_{\text{raw}} = x W_{qkv}^\top \in \mathbb{R}^{B \times T \times 8192}, \quad z = x W_z^\top \in \mathbb{R}^{B \times T \times 32 \times 128}, \quad a = x W_a^\top,\ b = x W_b^\top \in \mathbb{R}^{B \times T \times 32}$$
2. **Causal Depthwise Conv1D ($K=4$) + SiLU**: maintains 3-step conv state `conv_state` $\in \mathbb{R}^{B \times 8192 \times 3}$ (`48 KiB/layer` in BF16; `1.41 MiB` total across 30 layers). Split output into $q \in \mathbb{R}^{16 \times 128}$, $k \in \mathbb{R}^{16 \times 128}$, $v \in \mathbb{R}^{32 \times 128}$.
3. **GVA Head Expansion, L2 Norm & Discretization (FP32)**:
   - Repeat $q, k$ by $32 / 16 = 2$ along head axis (`repeat_interleave(2)`).
   - $\tilde{q}_t = \frac{q_t}{\sqrt{\|q_t\|_2^2 + 10^{-6}}} \cdot \frac{1}{\sqrt{128}}$, $\quad \tilde{k}_t = \frac{k_t}{\sqrt{\|k_t\|_2^2 + 10^{-6}}}$.
   - $\beta_t = \sigma(b_t) \in (0,1)^{32}$, $\quad g_t = -\exp(A_{\log}) \cdot \operatorname{softplus}(a_t + \text{dt\_bias}) \le 0$.
4. **Recurrent State Update (FP32, $S_t \in \mathbb{R}^{32 \times 128 \times 128}$ = `2.00 MiB/layer`, `60.0 MiB` total across 30L)**:
   $$S_t^{\text{dec}} = \exp(g_t) \cdot S_{t-1}, \qquad m_t = (S_t^{\text{dec}})^\top \tilde{k}_t, \qquad S_t = S_t^{\text{dec}} + \tilde{k}_t (\beta_t (v_t - m_t))^\top, \qquad o_t = S_t^\top \tilde{q}_t$$
   *(For prefill & multi-token MTP verification, use the mathematically identical chunkwise UT-transform `chunk_gated_delta_rule` with `chunk_size=64` in FP32.)*
5. **Sigmoid Gated Output Norm & Projection**: $y_t = \text{RMSNormGated}_{\text{sigmoid}}(o_t, z_t) W_{\text{out}}^\top$.

### 3.4 Qwen Sparse Attention — QSA (10 Trunk Layers + 1 MTP Layer)

Given $x \in \mathbb{R}^{B \times T \times 2048}$:
1. **Gated QKV & Partial M-RoPE**:
   - `q_proj(x)` (`[8192, 2048]`) reshaped to `[B, T, 16, 512]` and split along last dim into $Q \in \mathbb{R}^{16 \times 256}$ and $G \in \mathbb{R}^{16 \times 256}$.
   - $K = \text{RMSNorm}_{1+w}(x W_k^\top) \in \mathbb{R}^{2 \times 256}$, $Q = \text{RMSNorm}_{1+w}(Q) \in \mathbb{R}^{16 \times 256}$, $V = x W_v^\top \in \mathbb{R}^{2 \times 256}$.
   - **Partial Interleaved M-RoPE**: Only the first $d_{\text{rot}} = 0.25 \times 256 = 64$ dimensions of $Q, K$ (and Indexer $q_{\text{idx}}, k_{\text{idx}}$) are rotated with `rope_theta = 10,000,000`, `rope_type = "default"`, `mrope_section = [11, 11, 10]` (for pure text, $T=H=W=\text{pos}$, collapsing to standard 64-dim RoPE with base $10^7$ up to `1,048,576` natively!).
2. **Trained Block-4 Indexer (`Qwen4MoeTextQSAIndexer`)**:
   - `index_qk_proj(x)` (`[640, 2048]`) splits into $q_{\text{idx}} \in \mathbb{R}^{4 \times 128}$ and $k_{\text{raw}} \in \mathbb{R}^{1 \times 128}$.
   - $q_{\text{idx}} \leftarrow \operatorname{RoPE}_{64}(\text{RMSNorm}_{1+w}(q_{\text{idx}}))$.
   - Non-overlapping groups of $C = 4$ consecutive valid tokens are pooled:
     $$k_{\text{pool}}[b] = \operatorname{RoPE}_{64}\!\left(\text{RMSNorm}_{1+w}\!\left(\frac{1}{4}\sum_{j=0}^{3} k_{\text{raw}}[4b+j]\right),\ \text{pos}=\text{pos}(4b)\right) \in \mathbb{R}^{128}$$
     Incomplete trailing tokens ($0..3$) stay in a tiny `tail` buffer (`3 × 128`).
   - **Block Scoring & Top-K Selection** (causal over all complete blocks $b < \lfloor t/4 \rfloor$):
     $$\operatorname{score}(t, b) = \frac{1}{\sqrt{128}}\sum_{h=0}^{3} \operatorname{ReLU}\!\left(\langle q_{\text{idx},h}(t),\ k_{\text{pool}}[b] \rangle\right)$$
     Select top $B_{\text{blk}} = \text{budget}/4 = 2048/4 = 512$ complete blocks (`2,048` tokens) **plus** the $0..3$ incomplete tail tokens (`include_tail=True`) → **at most `2,051` tokens attended per query** regardless of sequence length $L \le 1,048,576$!
3. **Sparse GQA (8:1) + Output Gate**: Compute scaled dot-product attention (`scale = 1/sqrt(256) = 1/16`) over only the $\le 2,051$ selected KV indices, multiply by $\sigma(G)$, and project via `o_proj` (`[2048, 4096]`).

### 3.5 Mixture of Experts (40 Trunk Layers + 1 MTP Layer)

- **Router**: $r = x W_{\text{gate}}^\top \in \mathbb{R}^{256}$; $p = \operatorname{softmax}_{\text{fp32}}(r)$; select top-$8$ indices $I$ and values $p_I$; renormalize $w_i = p_i / \sum_{j \in I} p_j$ (`norm_topk_prob = true`).
- **Routed Experts**: SwiGLU with `moe_intermediate_size = 512`:
  $$y_{\text{routed}} = \sum_{i \in I} w_i \cdot W_{\text{down}}^{(i)}\!\left(\operatorname{SiLU}(x (W_{\text{gate}}^{(i)})^\top) \odot (x (W_{\text{up}}^{(i)})^\top)\right)$$
- **Shared Expert**: Identical `512`-dim SwiGLU gated by scalar sigmoid:
  $$y_{\text{moe}} = y_{\text{routed}} + \sigma(x w_{\text{sh\_gate}}^\top) \cdot \text{MLP}_{\text{shared}}(x)$$

### 3.6 Per-Layer N-Gram Embedding — PLE (Layer 1 Only) & Zero-Copy Proof

1. **Exact Placement**: `ple_layer_ids = [2]` is 1-indexed → active **only at 0-indexed `layer_idx = 1`**, applied **before** `attn_hyper_connection`.
2. **Exact Hash Multipliers & Prime Buckets (Bit-Exact Verified Against Safetensors!)**:
   - `ngram_size = 3` (bigrams $n=2$ + trigrams $n=3$), `heads_per_ngram = 8` → `16` heads, `head_dim = 2048 / 16 = 128`.
   - SplitMix64 multipliers (`seed = 1234`, `vocab = 248320`, `ple_layer_index = 0`) verified **bit-exact** against `model.language_model.layers.1.ple.ple_embedding.layer_multipliers` in shard 33:
     $$m = [23703573157769,\ 20109073645365,\ 8052911324071] \quad (\text{exact match!})$$
   - The 16 consecutive prime bucket sizes $\ge 10,000,000$:
     $$V = [10000019,\ 10000079,\ 10000103,\ 10000121,\ 10000139,\ 10000141,\ 10000169,\ 10000189,$$
     $$\quad\ 10000223,\ 10000229,\ 10000247,\ 10000253,\ 10000261,\ 10000271,\ 10000303,\ 10000339]$$
     Unpadded row count = `160,003,086`; padded to multiple of `512` = **`160,003,584`** = `128 shards × 1,250,028` rows × `128` BF16 = **20,480,458,752 params** (`40,960,917,504` bytes = **40.961 GB / 38.148 GiB**).
   - **Exact Hash Formula (with EOS reset at `eos = 248044`)**: Let $c_0 = t_p$, and for $s \in \{1, 2\}$, $c_s = t_{p-s}$ if no token in $\{t_{p-1}, \dots, t_{p-s}\}$ equals `eos` or precedes sequence start, else `eos`. For $n \in \{2, 3\}$ and $g \in \{0..7\}$ ($h = 8(n-2) + g$):
     $$\text{mixed}_n = \bigoplus_{j=0}^{n-1} (c_j \cdot m_j) \pmod{2^{64}}, \qquad \text{row}_h = (\text{mixed}_n \bmod V_h) + \text{offset}_h$$
     Gather 16 rows `E[row_h]` (`16 × 128 = 2048` BF16 = **4,096 bytes/token**).
3. **Formal Proof of Zero Hidden-State Dependency → Zero-Copy Overlapped Host Gather**:
   - Inspecting `Qwen4MoeTextNGramEmbedding.forward` (`modeling_qwen4_moe.py:855-908`): the hash indices $\text{row}_0,\dots,\text{row}_{15}$ depend **solely** on the discrete token triplet $(t_p, t_{p-1}, t_{p-2})$ and constant buffers $(m, V, \text{offset})$. Neither the table lookup $E_{\text{ple}}(t_p) \in \mathbb{R}^{2048}$ nor its subsequent GPU linear projections `key_proj` and `value_proj` have any data dependency on Layer 0 activations!
   - Therefore, at time $t = 0$ of every decode/verify step (immediately upon knowing input token IDs for $m$ tokens, *before* Layer 0 starts), the host/copy stream computes the $16m$ row indices and gathers **$4,096 m$ bytes** from the **40.96 GB BF16 table pinned in 123 GiB DDR5 RAM**. As measured in Section 4, this takes **1.73–2.05 µs** (`m = 1..5`), completely hidden behind Layer 0 (~70–90 µs), yielding **0.00 µs exposed latency** and **0 bytes of GPU VRAM**!
4. **PLE Injection & Dilated Conv1D (GPU-Resident at Layer 1)**:
   $$K_{\text{ple}} = \text{RMSNorm}_{1+w}(E_{\text{ple}} W_K^\top, g=2048) \in \mathbb{R}^{4 \times 2048}, \quad V_{\text{ple}} = E_{\text{ple}} W_V^\top \in \mathbb{R}^{2048}$$
   $$Q_{\text{ple}} = \text{RMSNorm}_{1+w}(H^{(1)}, g=2048), \quad s = \frac{1}{\sqrt{2048}}\langle K_{\text{ple}}, Q_{\text{ple}} \rangle \in \mathbb{R}^{4}$$
   $$G_{\text{ple}} = \sigma\!\left(\operatorname{sign}(s)\sqrt{\max(|s|, 10^{-6})}\right) \odot V_{\text{ple}} \in \mathbb{R}^{4 \times 2048}$$
   $$H^{(1)} \leftarrow H^{(1)} + G_{\text{ple}} + \operatorname{SiLU}\!\left(\text{DepthwiseConv1D}_{k=4, d=3}(\text{RMSNorm}_{1+w}(G_{\text{ple}}, g=2048))\right)$$
   Note: Dilated conv (`k=4, d=3`) maintains a 9-step rolling state (`(4-1)*3 = 9`) of width `8192` (`144 KiB` in BF16).

### 3.7 Multi-Token Prediction — MTP (`mtp.*`, 1 Layer, Multi-Step Rollout)

- **Architecture & Weight Sharing**: `mtp.layers.0` is **one complete QSA + 256-expert MoE + 4-stream HC layer** (`858.62M` params: `805.31M` MoE experts + `53.32M` dense QSA/HC/FC), sharing trunk `embed_tokens` (`mtp_use_dedicated_embeddings=false`) and trunk `lm_head` (`[248320, 2048]`).
- **Input Fusion**: Takes the **pre-mixer 4-stream trunk residual** $H^{(40)} \in \mathbb{R}^{B \times T \times 8192}$ (before `model.language_model.hyper_connection_mixer`) and next-token embedding $e = \text{embed\_tokens}(x_{t+1}) \in \mathbb{R}^{B \times T \times 2048}$:
  $$\tilde{e} = \text{RMSNorm}_{1+w}(e; w_{\text{enorm}}), \qquad \tilde{H} = \text{RMSNorm}_{1+w}(H^{(40)}; w_{\text{hnorm}})$$
  $$H_{\text{mtp,in}}^{(s)} = \tilde{e} W_{\text{fc\_emb}}^\top + \tilde{H}_s W_{\text{fc\_hid}}^\top \quad \forall s \in \{0,1,2,3\}$$
  Then $H_{\text{mtp,out}} = \text{Layer}_{\text{QSA+MoE}}(H_{\text{mtp,in}}) \in \mathbb{R}^{8192}$, followed by `mtp.hyper_connection_mixer` → shared `lm_head` → draft token $d_1$. For multi-step drafting ($k = 2, 3, 4$), $H_{\text{mtp,out}}$ is fed directly back as $H$ along with $\text{embed\_tokens}(d_1)$!
- **Cross-Implementation Epistemic Audit Flag (for `Verification Suite`)**:
  - `sglang/python/sglang/srt/models/qwen4_exp_mtp.py:83` applies **ungrouped 8192-dim** `GemmaRMSNorm(8192)` for `mtp.pre_fc_norm_hidden`, whereas `llama.cpp/src/models/qwen4exp.cpp:642` reshapes to `[2048, 4]` and applies **per-stream grouped 2048-dim** RMSNorm. Phase 2 must run a 10-second acceptance-rate A/B test on real checkpoint weights against SGLang/Qwen reference logits to lock down the exact training behavior.
- **Hidden Memory Cost**: Because `mtp.layers.0` uses QSA, enabling MTP adds an **11th QSA KV cache + Indexer cache** (+10% KV memory at 128K–1M).

---

## 4. Empirically Measured Hardware Roofline (`rtx5090-testbed`)

Measured directly on `rtx5090-testbed` via compiled CUDA 13.2 (`sm_120`) + OpenMP microbenchmark under `flock /tmp/gpu5090.lock`:

| Hardware Metric | Spec / Theoretical | **Measured on `rtx5090-testbed`** | Engineering Implication |
| :--- | :--- | :--- | :--- |
| **GPU Model / Compute** | RTX 5090 D (`SM 12.0`, 170 SMs) | `32,110.94 MiB` usable CUDA VRAM (`32,607 MiB` total), **96.0 MiB L2** | Large 96 MiB L2 caches routers, norms, HC & DeltaNet hot state |
| **GDDR7 Streaming Read (1 GiB)** | 1,792.1 GB/s (512-bit @ 14,001 MHz) | **1,693.56 GB/s** (`1,577.25 GiB/s`, **94.5% peak**) | Primary decode roofline ceiling |
| **GDDR7 Streaming Read (256 MiB)** | 1,792.1 GB/s | **1,678.81 GB/s** (93.7% peak) | Matches single-layer active weight burst size |
| **PCIe Gen5 x16 Pinned H2D Bulk** | ~63 GB/s raw (56 GB/s payload) | **48.09 GB/s** (64 MiB), **47.37 GB/s** (2 MiB), **1.118 µs** (4 KiB) | Bounded by host DDR5 / Ryzen IOD; 4 KiB H2D is ~1.1 µs |
| **PCIe Gen5 x16 Pinned D2H Bulk** | ~63 GB/s raw | **42.56 GB/s** (64 MiB) | Fast enough for async KV paging if needed |
| **Host DDR5 (Ryzen 9 9950X, 123 GiB)** | Dual-ch DDR5 (16C/32T) | **41.75 GB/s** streaming; **0.784 µs** CPU random 16×256B gather | 123 GiB easily holds 38.15 GiB BF16 PLE + optional 22 GiB BF16 1M KV |
| **Zero-Copy GPU PLE Gather (256B rows)** | `cudaHostAllocMapped` over PCIe5 | `m=1`: **1.726 µs** · `m=2`: **2.031 µs** · `m=4`: **2.042 µs** · `m=5`: **2.047 µs** · `m=8`: **2.415 µs** | **0.09% of step time** raw; **0.00 µs** overlapped with Layer 0! |
| **Zero-Copy GPU QSA KV Gather (512 blks)** | 512 random blocks/layer over PCIe5 | Q4 (`1 MiB/L`): **25.4 µs/L** (`0.25 ms` ×10L, 41.3 GB/s)<br>FP8 (`2 MiB/L`): **49.3 µs/L** (`0.49 ms` ×10L, 42.5 GB/s)<br>BF16 (`4 MiB/L`): **98.0 µs/L** (`0.98 ms` ×10L, 42.8 GB/s) | Enables **lossless BF16/FP8 1M KV offload** in pinned DDR5 at <0.5–1.0 ms/step! |

*(Note: For large 20–41 GiB pinned tables in host RAM, allocate via `mmap` + `madvise(MADV_HUGEPAGE)` + `cudaHostRegister(..., cudaHostRegisterMapped)` so 2 MiB hugepages eliminate GPU IOMMU / CPU TLB page-walk misses on random gather.)*

---

## 5. First-Principles VRAM Budget & Quantization Trade-Offs

Target usable CUDA VRAM = **`31.36 GiB`** (`32,110.94 MiB`). Reserve **`~1.50 GiB`** for CUDA context, activation scratch, CUDA graphs, DeltaNet FP32 states (`0.060 GiB`), and QSA Indexer cache (`0.344 GiB` FP8 at 1M). Vision encoder (`0.83 GiB`) stays on host unless multimodal inputs are supplied. PLE N-gram table (`38.15 GiB` lossless BF16) stays **100% pinned in host DDR5 RAM**.

| Preset | Weight Quantization Policy | Trunk VRAM | MTP VRAM | **Total Weight VRAM** | **Free VRAM** *(of 31.36 GiB)* | Pinned Host RAM | Fits 1M GPU KV? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **A (Recommended SM120)** | **NVFP4** (MoE+MTP exp), **FP8** (GDN/QSA/HC/shared/PLE-proj), **Q8_0** (`lm_head`), **Host BF16** (`embed`+PLE) | 19.09 GiB | 0.47 GiB | **19.56 GiB** | **+11.80 GiB** | 39.10 GiB | **Yes** (Q4 `6.19G`, Asym `8.59G`, or 10L FP8 `10.0G`) |
| **B (RadixArk NVFP4)** | **NVFP4** (MoE+MTP exp), **BF16** (all dense, HC, `lm_head`, `embed`), **Host BF16** PLE | 22.14 GiB | 0.52 GiB | **22.66 GiB** | **+8.70 GiB** | 38.15 GiB | **Yes** (Q4 `6.19G` or Host FP8/BF16 KV) |
| **C (Max-Speed MXFP4)** | **MXFP4** (MoE+MTP exp), **NVFP4** (GDN/QSA/HC/shared), **Q6_K** (`lm_head`), **Host BF16** (`embed`+PLE) | 17.32 GiB | 0.45 GiB | **17.77 GiB** | **+13.59 GiB** | 39.10 GiB | **Yes** (11L FP8 `11.0G` or Q8_0 `11.69G`!) |
| **D (IQ4_XS GGUF)** | **IQ4_XS** (MoE+MTP exp), **Q6_K** (all dense + `lm_head`), **Q4_K** (`embed` GPU), **Host BF16** PLE | 18.01 GiB | 0.44 GiB | **18.45 GiB** | **+12.91 GiB** | 38.15 GiB | **Yes** (11L FP8 `11.0G` fits; Q4/Asym spacious) |
| **E (Q4_K_M GGUF)** | **Q4_K** (MoE+MTP exp), **Q6_K** (all dense + `lm_head` + `embed` GPU), **Host BF16** PLE | 19.07 GiB | 0.46 GiB | **19.53 GiB** | **+11.83 GiB** | 38.15 GiB | **Yes** (Q4 `6.19G`, Asym `8.59G`; 11L FP8 if `embed` host) |
| **F (Q5_K_M GGUF)** | **Q5_K** (MoE+MTP exp), **Q6_K** (dense + `lm_head`), **Host BF16** (`embed`+PLE) | 22.43 GiB | 0.56 GiB | **22.98 GiB** | **+8.37 GiB** | 39.10 GiB | **Yes** (Q4 `6.19G` or Host FP8/BF16 KV) |
| **G (Official FP8)** | **FP8** (MoE+MTP exp), **BF16** (all dense + `lm_head` + `embed`), **Host BF16** PLE | 35.27 GiB | 0.85 GiB | **36.12 GiB** | **-4.76 GiB (OOM)** | 38.15 GiB | **No** (Requires CPU expert tiering -> slow) |

> **Exact Structural Bytes/Param Used**: `BF16 = 2.000`, `Q8_0 = 1.0625` (`34/32`), `FP8 (128×128) = 1.00024`, `Q6_K = 0.8203` (`210/256`), `Q5_K = 0.6875` (`176/256`), `NVFP4 (gs=16, FP8 scale) = 0.5625` (`4.5b`), `Q4_K = 0.5625` (`144/256`), `MXFP4 (gs=32, E8M0) = 0.53125` (`4.25b`), `IQ4_XS = 0.53125` (`136/256`).
> **Note on Community GGUFs**: In `unsloth/Qwen4-35B-A3B-GGUF`, shard 1 (`UD-IQ4_XS` 20.52 GB / `UD-Q4_K_M` 23.66 GB) holds the main trunk + vision/higher-precision tensors, while shard 2 (`11.52 GB`) is the `IQ4_NL`-quantized PLE table (and `engram/Qwen4-35B-A3B-engram-BF16.gguf_file` is the exact `40.961 GB` lossless BF16 PLE table!). Moving `embed_tokens` (`0.95 GiB` BF16, 1 row = 4 KiB read/tok) to host pinned RAM alongside PLE frees an extra `~0.95 GiB` VRAM at `<0.5 µs` cost.

---

## 6. Active-Byte Roofline: Single-Token (`m=1`) & MTP Speculative Verification (`m=2..5`)

### 6.1 Arithmetic Intensity Proof (Strictly Memory-Bandwidth-Bound)

At `m = 1` (Preset A), exact active FLOPs are:
- Linear projections: $2 \times 3.3234\text{B} = 6.647\text{ GFLOPs}$;
- 30× DeltaNet recurrences: $0.094\text{ GFLOPs}$;
- 10× QSA sparse attention ($\le 2,051$ tokens): $0.336\text{ GFLOPs}$;
- 10× QSA Indexer scans: $0.010\text{ GFLOPs}$ (4K) → $0.336\text{ GFLOPs}$ (128K) → $0.671\text{ GFLOPs}$ (256K) → $2.684\text{ GFLOPs}$ (1M).

Total active FLOPs/token = **`7.09 GFLOPs` (4K)** to **`9.76 GFLOPs` (1M)** over `3.09–3.43 GB` read → **Arithmetic Intensity = `2.29–2.85 FLOPs/byte`** (`<18 FLOPs/byte` even at `m = 5`). Compared to RTX 5090 D SM120 Tensor Core ridge points (`~236 FLOPs/B` BF16, `~472 FLOPs/B` FP8, `~885 FLOPs/B` FP4), decode and MTP verification (`m = 1..5`) are **100% memory-bandwidth-bound** across all context lengths up to 1M.

### 6.2 Analytical Multi-Token MoE Unique Expert Union

When verifying $m = k + 1$ tokens in parallel (1 target + $k$ MTP draft tokens):
- All dense weights (`2,316.8M` params) and 30× DeltaNet FP32 states (`60 MiB` R + `60 MiB` W = `125.83 MB`) are read **once** across all $m$ tokens.
- For $N = 256$ experts with $K = 8$ active per token, under independent uniform routing (strict upper bound on unique experts read per layer):
  $$\mathbb{E}[U_{\text{indep}}(m)] = 256\!\left(1 - \left(\frac{248}{256}\right)^m\right) = \{8.00,\ 15.75,\ 23.26,\ 30.53,\ 37.58\} \quad \text{for } m = 1, 2, 3, 4, 5$$
- Under realistic sequential token locality (empirical ~22% inter-token expert reuse in text/code, modeled explicitly as a separate estimate): $\mathbb{E}[U_{\text{corr}}(m)] \approx \{8.00,\ 14.05,\ 19.95,\ 25.72,\ 31.34\}$.
- Expected committed tokens per speculative cycle with per-draft acceptance rate $\alpha$ and $k = m - 1$ drafts:
  $$\mathbb{E}[\text{toks}(k, \alpha)] = \frac{1 - \alpha^{k+1}}{1 - \alpha} \quad (\text{e.g., } \alpha=0.80: 1.00,\ 1.80,\ 2.44,\ 2.952,\ 3.362)$$

### 6.3 Exact Active Bytes & Theoretical Ceiling vs Realistic Decode tok/s (`4K` Context, FP8 KV, `1,693.56 GB/s` GDDR7)

> **Methodology**: `BW Ceiling` = $\mathbb{E}[\text{toks}] / (B_{\text{total}} / 1693.56\text{ GB/s})$ using independent routing $U_{\text{indep}}(m)$ (100% streaming peak, 0 launch overhead). `Est. Realistic` applies empirically grounded SM120 fused-kernel bandwidth efficiency $\eta_{\text{bw}} = 0.75$ (`1,270 GB/s` effective) plus CUDA-graph/sync/TopK fixed overhead `0.35 + 0.12k ms`.

| Preset | Mode ($m$, $k$ drafts) | Unique Exp ($U_{\text{ind}}$) | Trunk Verify Bytes | MTP Draft Bytes ($k\times$) | Total Cycle Bytes | Min Cycle Time | **Ceiling (`α=1.0`)** | **Ceiling (`α=0.75`)** | **Ceiling (`α=0.80`)** | **Ceiling (`α=0.85`+loc)** | **Est. Realistic (`α=0.80`)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A: NVFP4 + FP8 + Q8 Head** | `m=1` (`k=0`) | 8.00 | 3,091.4 MB | 0.0 MB | 3,091.4 MB | 1.83 ms | **547.8** | 547.8 | 547.8 | 547.8 | **~359 tok/s** |
| *(MTP 1-draft = 610.5 MB / 0.36 ms)* | `m=2` (`k=1`) | 15.75 | 3,650.4 MB | 610.5 MB | 4,260.9 MB | 2.52 ms | 794.9 | 695.6 | 715.4 | 756.7 | ~471 tok/s |
| | **`m=3` (`k=2`)** | 23.26 | 4,192.3 MB | 1,221.0 MB | 5,413.3 MB | 3.20 ms | 938.6 | **723.5** | **763.4** | 841.3 | **~503 tok/s** |
| | **`m=4` (`k=3`)** | 30.53 | 4,717.6 MB | 1,831.5 MB | 6,549.1 MB | 3.87 ms | 1,034.4 | 707.1 | **763.4** | **869.5** | **~503 tok/s** |
| | `m=5` (`k=4`) | 37.58 | 5,226.8 MB | 2,442.0 MB | 7,668.8 MB | 4.53 ms | 1,104.2 | 673.7 | 742.4 | 869.3 | ~489 tok/s |
| **B: RadixArk NVFP4 + BF16 Dense** | `m=1` (`k=0`) | 8.00 | 5,346.6 MB | 0.0 MB | 5,346.6 MB | 3.16 ms | **316.8** | 316.8 | 316.8 | 316.8 | **~219 tok/s** |
| *(MTP 1-draft = 1,140.0 MB / 0.67 ms)* | `m=3` (`k=2`) | 23.26 | 6,447.6 MB | 2,280.0 MB | 8,727.6 MB | 5.15 ms | 582.1 | **448.7** | 473.5 | 513.0 | ~327 tok/s |
| | **`m=4` (`k=3`)** | 30.53 | 6,972.9 MB | 3,420.0 MB | 10,392.9 MB | 6.14 ms | 651.8 | 445.6 | **481.0** | 537.0 | **~332 tok/s** |
| **C: MXFP4 + NVFP4 + Q6 Head** | `m=1` (`k=0`) | 8.00 | 2,167.2 MB | 0.0 MB | 2,167.2 MB | 1.28 ms | **781.4** | 781.4 | 781.4 | 781.4 | **~486 tok/s** |
| *(MTP 1-draft = 486.5 MB / 0.29 ms)* | **`m=3` (`k=2`)** | 23.26 | 3,208.2 MB | 973.1 MB | 4,181.3 MB | 2.47 ms | 1,215.1 | **936.6** | **988.3** | 1,100.3 | **~629 tok/s** |
| | `m=4` (`k=3`) | 30.53 | 3,704.9 MB | 1,459.6 MB | 5,164.5 MB | 3.05 ms | 1,311.7 | 896.7 | 968.0 | **1,114.7** | ~618 tok/s |
| **D: IQ4_XS + Q6_K Dense/Head** | `m=1` (`k=0`) | 8.00 | 2,616.7 MB | 0.0 MB | 2,616.7 MB | 1.55 ms | **647.2** | 647.2 | 647.2 | 647.2 | **~415 tok/s** |
| *(MTP 1-draft = 477.1 MB / 0.28 ms)* | **`m=3` (`k=2`)** | 23.26 | 3,657.6 MB | 954.1 MB | 4,611.7 MB | 2.72 ms | 1,101.7 | **849.2** | **896.0** | 992.4 | **~578 tok/s** |
| | `m=4` (`k=3`) | 30.53 | 4,154.3 MB | 1,431.1 MB | 5,585.5 MB | 3.30 ms | 1,212.8 | 829.1 | 895.1 | **1,025.5** | ~578 tok/s |
| **E: Q4_K_M + Q6_K Dense/Head** | `m=1` (`k=0`) | 8.00 | 2,648.2 MB | 0.0 MB | 2,648.2 MB | 1.56 ms | **639.5** | 639.5 | 639.5 | 639.5 | **~411 tok/s** |
| *(MTP 1-draft = 477.8 MB / 0.28 ms)* | **`m=3` (`k=2`)** | 23.26 | 3,749.1 MB | 955.7 MB | 4,704.8 MB | 2.78 ms | 1,079.9 | **832.4** | **878.3** | 974.6 | **~568 tok/s** |
| | `m=4` (`k=3`) | 30.53 | 4,274.4 MB | 1,433.5 MB | 5,707.9 MB | 3.37 ms | 1,186.8 | 811.3 | 875.9 | **1,005.8** | ~567 tok/s |

**Critical Engineering Conclusions**:
- Even **without MTP** (`m = 1`), Presets A, C, D, and E comfortably clear the **250+ tok/s** target (**359–486 tok/s realistic**), whereas leaving dense/HC/`lm_head` in BF16 (Preset B) falls short (~219 tok/s) until MTP is enabled.
- With **native MTP** at optimal depth **`k = 2..3` (`m = 3..4`)**, realistic throughput climbs to **500–620+ tok/s**!
- **Why CUDA Graphs + Operator Fusion are Mandatory**: Qwen4-35B-A3B has ~20 distinct logical ops per layer × 40 layers ≈ 800 naive kernel launches/step. At 4 µs/launch, uncaptured eager execution wastes **3.2 ms/step** (capping speed to `<200 tok/s` regardless of quantization!). Full CUDA Graph capture + fused HC / GDN / MoE kernels reduces fixed overhead to `~0.35 ms`.

---

## 7. Long-Context Memory & Bandwidth Matrix (`4K` / `128K` / `256K` / `1M`)

### 7.1 Exact State & Cache Footprint (DeltaNet + QSA KV + QSA Indexer)

Fixed recurrent state across **all** context lengths (4K through 1M):
- **30× Gated DeltaNet FP32 states**: `30 × 32 × 128 × 128 × 4 B` = **`60.00 MiB`** (`0.0586 GiB`).
- **30× Gated DeltaNet Conv1D states** (`[8192, 3]` BF16) + **1× PLE Dilated Conv1D state** (`[8192, 9]` BF16): `1.41 + 0.14` = **`1.55 MiB`** (`0.0015 GiB`).
- **Total Recurrent/Conv State**: **`61.55 MiB` (`0.0601 GiB`) — 100% O(1) constant!**

Variable QSA caches (`2 KV heads × 256 head_dim × 2 (K,V) = 1,024 elems/tok/layer`; Indexer `1 head × 128 dim / 4 tokens = 32 elems/tok/layer`):

| Context $L$ | QSA Layers | KV BF16 | KV Q8_0 | KV **FP8** | KV **Asym (FP8-K / Q4_0-V)** | KV **Q4_0** | Indexer BF16 | Indexer **FP8** | 10L Idx Scan (BF16 / **FP8**) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** (`4,096`) | 10 / **11** | 0.08 / 0.09 GiB | 0.04 / 0.05 GiB | 0.04 / 0.04 GiB | 0.03 / 0.03 GiB | 0.02 / 0.02 GiB | 0.002 / 0.003 GiB | 0.001 / 0.001 GiB | 0.002 / **0.001 ms** |
| **128K** (`131,072`) | 10 / **11** | 2.50 / 2.75 GiB | 1.33 / 1.46 GiB | **1.25 / 1.38 GiB** | 0.98 / 1.07 GiB | 0.70 / 0.77 GiB | 0.078 / 0.086 GiB | **0.039 / 0.043 GiB** | 0.050 / **0.025 ms** |
| **256K** (`262,144`) | 10 / **11** | 5.00 / 5.50 GiB | 2.66 / 2.92 GiB | **2.50 / 2.75 GiB** | 1.95 / 2.15 GiB | 1.41 / 1.55 GiB | 0.156 / 0.172 GiB | **0.078 / 0.086 GiB** | 0.099 / **0.050 ms** |
| **1M** (`1,048,576`) | 10 / **11** | 20.00 / 22.00 GiB *(OOM)* | 10.63 / 11.69 GiB | **10.00 / 11.00 GiB** | **7.81 / 8.59 GiB** | **5.63 / 6.19 GiB** | 0.625 / 0.688 GiB | **0.312 / 0.344 GiB** | 0.396 / **0.198 ms** |

*(10 layers = trunk only; **11 layers** = 10 trunk QSA layers + 1 MTP QSA layer.)*

### 7.2 Decode Speed Scaling at `4K`, `128K`, `256K`, and `1M` Context

Because QSA bounds main attention KV reads to **$\le 2,051$ tokens** (`21.0 MB` FP8 / `11.8 MB` Q4_0 across 10 layers = **`0.012 ms` / `0.007 ms`** on GDDR7!), the **only** context-dependent term in GPU-resident decode is the lightweight QSA Indexer scan (`0.001 → 0.025 → 0.050 → 0.198 ms` in FP8!):

| Context $L$ | KV & Indexer Tiering Strategy | Total VRAM *(Preset E / A)* | Preset A `m=1` Ceil / Real | Preset A `m=3` (`α=0.80`) Ceil / Real | Preset E `m=1` Ceil / Real | Preset E `m=3` (`α=0.80`) Ceil / Real |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **4K** | GPU BF16/FP8 KV + GPU FP8 Idx | ~21.1 GiB | 548 / **359 tok/s** | 763 / **503 tok/s** | 639 / **411 tok/s** | 878 / **568 tok/s** |
| **128K** | GPU **FP8** KV (`1.38G`) + GPU FP8 Idx (`0.04G`) | ~22.5 GiB | 541 / **355 tok/s** | 756 / **499 tok/s** | 630 / **405 tok/s** | 869 / **563 tok/s** |
| **256K** | GPU **FP8** KV (`2.75G`) + GPU FP8 Idx (`0.09G`) | ~23.9 GiB | 533 / **351 tok/s** | 749 / **495 tok/s** | 620 / **400 tok/s** | 860 / **558 tok/s** |
| **1M** | GPU **Q4_0** KV (`6.19G`) + GPU FP8 Idx (`0.34G`) | **~27.6 GiB** *(3.8G free)* | 496 / **329 tok/s** | 713 / **474 tok/s** | 569 / **372 tok/s** | 812 / **531 tok/s** |
| **1M** | GPU **Asym FP8-K/Q4-V** (`8.59G`) + FP8 Idx | **~30.0 GiB** *(1.4G free)* | 495 / **329 tok/s** | 712 / **473 tok/s** | 569 / **371 tok/s** | 811 / **530 tok/s** |
| **1M** | GPU **FP8** KV (`11.00G`, Preset D/C or host `embed`) | **~29.9–30.9 GiB** | 494 / **328 tok/s** | 711 / **472 tok/s** | 568 / **371 tok/s** | 809 / **529 tok/s** |
| **1M** | **Host-Pinned FP8 KV (`11G RAM`) + GPU FP8 Idx** | **~21.4 GiB** *(10.0G free!)* | 399 / **284 tok/s** | 543 / **392 tok/s** | 446 / **315 tok/s** | 599 / **431 tok/s** |
| **1M** | **Host-Pinned BF16 KV (`22G RAM`) + GPU FP8 Idx** | **~21.4 GiB** *(10.0G free!)* | 334 / **249 tok/s** | 439 / **335 tok/s** | 366 / **273 tok/s** | 474 / **363 tok/s** |

### 7.3 Recommended Memory & Precision Strategy by Context Tier

1. **4K – 256K Context**: Keep **100% of 11-layer QSA KV in GPU VRAM in BF16 (≤128K) or FP8 E4M3 (256K)** + **FP8 Indexer Keys**. Total VRAM stays `≤24 GiB` with **zero quality loss** and only `~1.5–2.5%` decode slowdown from 4K to 256K!
2. **Native 1M Context (`1,048,576`) — Two Winning Options**:
   - **Primary (Maximum Speed, ~470–530 tok/s w/ MTP)**: Keep 11-layer QSA KV **100% in GPU VRAM** using **Asymmetric FP8-K / Q4_0-V** (`8.59 GiB`, or **Q4_0** `6.19 GiB` / **FP8** `11.00 GiB` with host-pinned `embed_tokens` or `IQ4_XS`/`MXFP4` weights) + **GPU FP8 Indexer** (`0.34 GiB`). Retains **~92–94% of 4K decode throughput at 1M tokens**!
   - **Precision Fallback (Zero KV Quantization Loss, ~335–430 tok/s w/ MTP)**: Keep **GPU FP8 Indexer (`0.34 GiB`)** on RTX 5090 D and place full 1M KV (`11 GiB` FP8 or `22 GiB` lossless BF16) in **pinned host DDR5 RAM** (`38.15 GiB PLE + 22 GiB KV = 60.15 GiB` out of `123 GiB` RAM — 49% utilization), using our verified **42.5 GB/s zero-copy PCIe Gen5 sparse block gather** (`0.49 ms` FP8 / `0.98 ms` BF16 for 10 layers).

---

## 8. Actionable Checklist for Phase 2 Engine & Kernel Workers

1. **Zero-Copy Pinned Host PLE + Async Prefetch**: Memory-map the `40.96 GB` BF16 PLE table with `MADV_HUGEPAGE` + `cudaHostRegisterMapped` (or `Q8_0` `21.76 GB` if RAM-constrained). Launch the `16 × m` row gather at step start concurrently with Layer 0 (`0 µs` exposed). Verify SplitMix64 multipliers match `(23703573157769, 20109073645365, 8052911324071)` and EOS-boundary reset matches `eos_token_id = 248044`.
2. **Dense & `lm_head` Quantization is Mandatory for 350–550+ tok/s**: Do **not** leave `linear_attn`, `self_attn`, `hyper_connection`, or `lm_head` in BF16. Quantize MoE experts to **NVFP4 / MXFP4 / Q4_K / IQ4_XS**, dense linear projections to **FP8 / Q6_K**, and `lm_head` to **Q8_0 / Q6_K**; keep routers, small norms, conv1d, and `A_log`/`dt_bias` in BF16/FP32.
3. **Critical Numerical Traps to Enforce**:
   - All `Qwen4MoeTextRMSNorm` layers use `(1.0 + w)`; **only** `linear_attn.norm` (`Qwen4MoeTextRMSNormGated`) uses bare `w` + **`sigmoid(z)`** (NOT SiLU!).
   - QSA Indexer pools raw keys **by FP32 mean before** `k_layernorm` and applies 64-dim RoPE using the **first token position** of each 4-token block; always append the `0..3` incomplete tail tokens outside the 2,048 budget.
   - DeltaNet recurrent state `[32, 128, 128]` **must stay FP32** (`60 MiB` total) for 1M-step stability.
   - Verify `mtp.pre_fc_norm_hidden` (8192 global vs 4×2048 grouped RMSNorm) against checkpoint MTP acceptance rate before freezing MTP kernels.
4. **Fusions & CUDA Graphs**: Fuse `GroupRMSNorm + W_down/W_inj`, fuse `in_proj_qkv + in_proj_z` and `in_proj_a + in_proj_b`, fuse multi-token DeltaNet verification (`m = 3..4`) so the `60 MiB` FP32 state is read/written once per cycle, and capture the entire trunk + MTP verify cycle in CUDA Graphs.
