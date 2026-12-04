#!/usr/bin/env python3
"""Lightweight PyTorch ground-truth unit oracle for Qwen4-35B-A3B CUDA kernels.

Runs in python3 (`torch 2.15.0+cu132`, `transformers 5.21.1`)
in < 2 seconds and < 2 GiB VRAM (or pure CPU FP32 with --device cpu).

Covers all four Qwen4-35B-A3B architectural subsystems at production dimensions from config.json:
  (a) gdn : Gated DeltaNet (16K/32V x 128, conv_k=4, sigmoid output gate, FP32 chunk vs recurrent state)
  (b) qsa : QSA Indexer (4Q/1K x 128, block=4, top-512=2048 + tail) + Sparse Attention (16Q/2KV x 256)
            + RoPE (native 1M theta=1e7 + optional YaRN 256K->1M) evaluated at 4K/128K/256K/1M positions
  (c) gr  : 4-Stream Gated Residual / Hyper-Connections (hc=4, H=2048, lowrank=256, grouped RMSNorm)
  (d) ple : Hashed N-Gram PLE (exact production primes & SplitMix64 multipliers for base=10M + EOS reset
            + full Qwen4ExpTextPLELayer forward & incremental dilated conv parity)

Usage:
  # Generate golden vectors (.safetensors + summary .json) on GPU under lock:
  /opt/hyperstrata/bench/with_gpu_lock.sh --tag unit-oracle -- \\
      python3 ref_unit_oracle.py \\
      --device cuda --out-dir /opt/hyperstrata/cache/unit_oracle

  # Generate pure-CPU FP32 golden vectors (zero GPU lock needed):
  python3 ref_unit_oracle.py \\
      --device cpu --out-dir /opt/hyperstrata/cache/unit_oracle_cpu

  # Verify a candidate kernel dump against the oracle:
  python3 ref_unit_oracle.py \\
      --verify /path/to/candidate.safetensors --oracle /opt/hyperstrata/cache/unit_oracle/oracle_gdn.safetensors
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from transformers.models.qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextAttention,
    Qwen4ExpTextGatedDeltaNet,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextPLELayer,
    Qwen4ExpTextRotaryEmbedding,
    _build_layer_multipliers,
    _find_nth_prime_after,
    apply_rotary_pos_emb,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)

DEFAULT_CONFIG_JSON = Path("/opt/hyperstrata/models/Qwen4-35B-A3B-BF16-meta/config.json")


def load_prod_text_cfg(config_path: Path) -> dict[str, Any]:
    """Load exact Qwen4-35B-A3B text_config parameters (with exact verified fallbacks)."""
    defaults = {
        "vocab_size": 248320,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hc_count": 4,
        "hc_lowrank": 256,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "output_gate_type": "sigmoid",
        "mamba_ssm_dtype": "float32",
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 10000000,
        "make_ngram_vocab_size_divisible_by": 512,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "eos_token_id": 248044,
        "bos_token_id": 248044,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1048576,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "seed": 1234,
    }
    if config_path.is_file():
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        for k in list(defaults.keys()):
            if k in tc and tc[k] is not None:
                defaults[k] = tc[k]
    return defaults


def make_hf_config(tc: dict[str, Any], **overrides: Any) -> Qwen4ExpTextConfig:
    kw = dict(tc)
    kw.update(overrides)
    # Remove fields not accepted directly by Qwen4ExpTextConfig if any
    kw.pop("model_type", None)
    kw.pop("mtp", None)
    kw.pop("mtp_num_hidden_layers", None)
    kw.pop("mtp_use_dedicated_embeddings", None)
    return Qwen4ExpTextConfig(**kw)


def _cpu_save_dict(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}


class MinimalSingleLayerCache:
    """Minimal cache adapter matching Qwen4ExpTextModel cache API for single-layer unit tests."""

    def __init__(self, layer_idx: int):
        self.layer_idx = layer_idx
        self.conv_states: dict[tuple[int, int], torch.Tensor] = {}
        self.recurrent_states: dict[int, torch.Tensor] = {}
        self.key_cache: dict[int, torch.Tensor] = {}
        self.value_cache: dict[int, torch.Tensor] = {}
        self.indexer_keys: dict[int, torch.Tensor] = {}

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self.conv_states.get((layer_idx, state_idx))

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self.recurrent_states.get(layer_idx)

    def update_recurrent_state(self, new_state: torch.Tensor, layer_idx: int, state_idx: int = 0) -> torch.Tensor:
        self.recurrent_states[layer_idx] = new_state
        return new_state

    def is_recording_past(self, layer_idx: int) -> bool:
        return False

    def update_conv_state(
        self, new_state: torch.Tensor, layer_idx: int, state_idx: int = 0, conv_kernel_size: int = 4
    ) -> torch.Tensor:
        # Handle both 3D [B, C, L] (GDN/PLE conv) and 2D [B, L] (PLE token ID history)
        prev = self.conv_states.get((layer_idx, state_idx))
        if new_state.ndim == 2:
            cat = new_state if prev is None else torch.cat([prev, new_state], dim=-1)
            if cat.shape[-1] < conv_kernel_size:
                pad = torch.zeros(cat.shape[0], conv_kernel_size - cat.shape[-1], dtype=cat.dtype, device=cat.device)
                kept = torch.cat([pad, cat], dim=-1)
            else:
                kept = cat[:, -conv_kernel_size:]
            self.conv_states[(layer_idx, state_idx)] = kept.clone()
            return kept
        cat = new_state if prev is None else torch.cat([prev, new_state], dim=-1)
        if cat.shape[-1] < conv_kernel_size:
            pad = torch.zeros(cat.shape[0], cat.shape[1], conv_kernel_size - cat.shape[-1], dtype=cat.dtype, device=cat.device)
            kept = torch.cat([pad, cat], dim=-1)
        else:
            kept = cat[:, :, -conv_kernel_size:]
        self.conv_states[(layer_idx, state_idx)] = kept.clone()
        return cat if state_idx == 1 else new_state

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self.key_cache:
            k = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            v = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        else:
            k, v = key_states, value_states
        self.key_cache[layer_idx] = k
        self.value_cache[layer_idx] = v
        return k, v

    def update_indexer(self, raw_keys: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if layer_idx in self.indexer_keys:
            rk = torch.cat([self.indexer_keys[layer_idx], raw_keys], dim=1)
        else:
            rk = raw_keys
        self.indexer_keys[layer_idx] = rk
        return rk


@torch.no_grad()
def build_gdn_oracle(tc: dict[str, Any], device: torch.device, dtype: torch.dtype, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    cfg = make_hf_config(tc, num_hidden_layers=1, layer_types=["linear_attention"], ple_layer_ids=[])

    # 1) Pure kernel-level Gated DeltaNet chunk vs recurrent at exact production head dims (16K/32V x 128)
    B, L, Hk, Hv, D = 1, 128, cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
    q = torch.randn(B, L, Hk, D, device=device, dtype=dtype) * 0.5
    k = torch.randn(B, L, Hk, D, device=device, dtype=dtype) * 0.5
    v = torch.randn(B, L, Hv, D, device=device, dtype=dtype) * 0.5
    g = -torch.rand(B, L, Hv, device=device, dtype=torch.float32) * 0.08
    beta = torch.sigmoid(torch.randn(B, L, Hv, device=device, dtype=torch.float32))
    q_rep = q.repeat_interleave(Hv // Hk, dim=2)
    k_rep = k.repeat_interleave(Hv // Hk, dim=2)

    out_chunk, state_chunk = torch_chunk_gated_delta_rule(
        q_rep, k_rep, v, g, beta, chunk_size=64, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    out_rec, state_rec = torch_recurrent_gated_delta_rule(
        q_rep, k_rep, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    chunk_vs_rec_out = (out_chunk.float() - out_rec.float()).abs().max().item()
    chunk_vs_rec_state = (state_chunk.float() - state_rec.float()).abs().max().item()

    # 2) Full Qwen4ExpTextGatedDeltaNet module (incl. depthwise conv1d + bare-weight RMSNormGated(sigmoid))
    #    Verify full sequence (L=68) == prefill(64) + 4 single-token decode steps
    layer = Qwen4ExpTextGatedDeltaNet(cfg, layer_idx=0).to(device=device, dtype=dtype).eval()
    # Initialize weights deterministically with realistic non-trivial scale
    for p in layer.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
    layer.A_log.copy_(torch.linspace(-2.0, -0.2, Hv, device=device, dtype=layer.A_log.dtype))
    layer.dt_bias.copy_(torch.linspace(-1.0, 0.5, Hv, device=device, dtype=layer.dt_bias.dtype))
    layer.norm.weight.copy_(torch.linspace(0.8, 1.2, D, device=device, dtype=layer.norm.weight.dtype))

    x_full = torch.randn(1, 68, cfg.hidden_size, device=device, dtype=dtype) * 0.5
    # Reference full forward (uses chunked delta rule + causal_conv1d_fn)
    y_full = layer(x_full, cache_params=None)

    # Incremental prefill(64) + 4 decode steps with cache
    cache = MinimalSingleLayerCache(layer_idx=0)
    y_pref = layer(x_full[:, :64], cache_params=cache)
    state_at_64 = cache.recurrent_states[0].clone()
    conv_at_64 = cache.conv_states[(0, 0)].clone()
    y_steps = [y_pref]
    for s in range(64, 68):
        y_steps.append(layer(x_full[:, s : s + 1], cache_params=cache))
    y_inc = torch.cat(y_steps, dim=1)
    full_vs_inc_max = (y_full.float() - y_inc.float()).abs().max().item()
    full_vs_inc_dec_max = (y_full[:, 64:].float() - y_inc[:, 64:].float()).abs().max().item()

    tensors = _cpu_save_dict(
        {
            "kernel.q": q,
            "kernel.k": k,
            "kernel.v": v,
            "kernel.g": g,
            "kernel.beta": beta,
            "kernel.out_chunk": out_chunk,
            "kernel.out_recurrent": out_rec,
            "kernel.state_chunk_fp32": state_chunk.float(),
            "kernel.state_recurrent_fp32": state_rec.float(),
            "layer.x_full": x_full,
            "layer.y_full": y_full,
            "layer.y_incremental": y_inc,
            "layer.state_at_64_fp32": state_at_64.float(),
            "layer.conv_at_64": conv_at_64,
            "layer.state_at_68_fp32": cache.recurrent_states[0].float(),
            **{f"weight.{k}": v for k, v in layer.state_dict().items()},
        }
    )
    meta = {
        "subsystem": "gdn",
        "dims": {"Hk": Hk, "Hv": Hv, "D": D, "conv_k": cfg.linear_conv_kernel_dim, "output_gate": cfg.output_gate_type},
        "state_dtype": str(state_rec.dtype),
        "chunk_vs_recurrent_out_max_abs": chunk_vs_rec_out,
        "chunk_vs_recurrent_state_max_abs": chunk_vs_rec_state,
        "full_vs_inc_max_abs": full_vs_inc_max,
        "full_vs_inc_decode_max_abs": full_vs_inc_dec_max,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return tensors, meta


@torch.no_grad()
def build_qsa_oracle(tc: dict[str, Any], device: torch.device, dtype: torch.dtype, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed + 101)
    cfg = make_hf_config(tc, num_hidden_layers=1, layer_types=["full_attention"], ple_layer_ids=[])
    cfg._attn_implementation = "eager"

    # 1) Exact RoPE cos/sin golden vectors at 4K, 128K, 256K, and native 1M (both native default & YaRN 256K->1M)
    probe_positions = torch.tensor(
        [
            0, 1, 2, 3, 4, 7, 15,
            4092, 4093, 4094, 4095,
            131068, 131069, 131070, 131071,
            262140, 262141, 262142, 262143,
            1048572, 1048573, 1048574, 1048575,
        ],
        device=device,
        dtype=torch.long,
    ).unsqueeze(0)  # [1, P]

    rot_native = Qwen4ExpTextRotaryEmbedding(cfg).to(device=device)
    dummy_fp32 = torch.empty(1, probe_positions.shape[1], 1, device=device, dtype=torch.float32)
    cos_native, sin_native = rot_native(dummy_fp32, probe_positions)

    yarn_cfg = make_hf_config(
        tc,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        ple_layer_ids=[],
        max_position_embeddings=1048576,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
            "factor": 4.0,
            "original_max_position_embeddings": 262144,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 0.0,
        },
    )
    rot_yarn = Qwen4ExpTextRotaryEmbedding(yarn_cfg).to(device=device)
    cos_yarn, sin_yarn = rot_yarn(dummy_fp32, probe_positions)

    # 2) QSA Indexer + Sparse Attention at production budget=2048, compress_ratio=4, block_topk=512
    #    Use L_ctx = 2563 (= 640 complete blocks of 4 + 3 mandatory tail tokens) so top-512 sparsity ACTUALLY fires!
    attn = Qwen4ExpTextAttention(cfg, layer_idx=0).to(device=device, dtype=dtype).eval()
    for p in attn.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
    # Non-zero zero-centered RMSNorm weights (1 + w) to exercise exact zero-centered formula
    for norm_mod in (attn.q_norm, attn.k_norm, attn.indexer.q_layernorm, attn.indexer.k_layernorm):
        norm_mod.weight.copy_(torch.randn_like(norm_mod.weight) * 0.05)

    L_ctx = 2563  # 640 blocks * 4 + 3 tail tokens > 2048 budget
    all_pos = torch.arange(L_ctx, device=device, dtype=torch.long).unsqueeze(0)
    full_cos, full_sin = rot_native(torch.empty(1, L_ctx, 1, device=device, dtype=dtype), all_pos)

    # Populate KV + Indexer cache for positions 0..L_ctx-2 (2562 tokens), then run decode query at position 2562!
    x_ctx = torch.randn(1, L_ctx, cfg.hidden_size, device=device, dtype=dtype) * 0.5
    # Plant a sharp needle-like key signature at block 32 (5% depth = token 128..131) aligned with indexer Q(x_query)
    # Solve in weight space so W_k @ x_needle aligns with mean(W_q @ x_query) after RoPE!
    w_qk = attn.indexer.index_qk_proj.weight.float()
    w_q = w_qk[: cfg.indexer_n_heads * cfg.indexer_head_dim]  # [512, 2048]
    w_k = w_qk[cfg.indexer_n_heads * cfg.indexer_head_dim :]  # [128, 2048]
    q_dir = (w_q @ x_ctx[0, L_ctx - 1].float()).view(cfg.indexer_n_heads, cfg.indexer_head_dim).mean(dim=0)
    # Align non-rotary dimensions (64..128) so RoPE rotation never cancels alignment regardless of position!
    target_k = torch.zeros_like(q_dir)
    target_k[64:] = q_dir[64:]
    x_needle = torch.linalg.lstsq(w_k, target_k.unsqueeze(-1)).solution.squeeze(-1)
    x_needle = (x_needle / (x_needle.norm() + 1e-6) * 20.0).to(dtype)
    x_ctx[:, 128:132, :] = x_needle.view(1, 1, -1)

    # Pre-populate cache directly (same math as prefill, avoiding 2562x2562 O(L^2) Python loop in eager indexer)
    cache = MinimalSingleLayerCache(layer_idx=0)
    x_past = x_ctx[:, :-1, :]
    q_past_raw, _ = torch.chunk(attn.q_proj(x_past).view(1, L_ctx - 1, cfg.num_attention_heads, cfg.head_dim * 2), 2, dim=-1)
    k_past = attn.k_norm(attn.k_proj(x_past).view(1, L_ctx - 1, cfg.num_key_value_heads, cfg.head_dim)).transpose(1, 2)
    v_past = attn.v_proj(x_past).view(1, L_ctx - 1, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
    _, k_past = apply_rotary_pos_emb(
        q_past_raw.transpose(1, 2), k_past, full_cos[:, :-1, :], full_sin[:, :-1, :]
    )
    cache.update(k_past, v_past, layer_idx=0)

    qk_idx_past = attn.indexer.index_qk_proj(x_past)
    _, idx_k_past = torch.split(
        qk_idx_past,
        [cfg.indexer_n_heads * cfg.indexer_head_dim, cfg.indexer_kv_heads * cfg.indexer_head_dim],
        dim=-1,
    )
    cache.update_indexer(idx_k_past.view(1, L_ctx - 1, cfg.indexer_head_dim), layer_idx=0)

    # Now execute single-token decode query at position L_ctx - 1 through OFFICIAL Qwen4ExpTextAttention + QSAIndexer
    x_query = x_ctx[:, -1:, :]
    # 4D float causal mask of zeros (all L_ctx tokens visible to final query)
    attn_mask = torch.zeros(1, 1, 1, L_ctx, device=device, dtype=dtype)

    # Also compute explicit intermediate indexer scores & selected block IDs for granular CUDA kernel verification
    qk_q = attn.indexer.index_qk_proj(x_query)
    idx_q, idx_k_cur = torch.split(
        qk_q,
        [cfg.indexer_n_heads * cfg.indexer_head_dim, cfg.indexer_kv_heads * cfg.indexer_head_dim],
        dim=-1,
    )
    idx_q_norm = attn.indexer.q_layernorm(idx_q.view(1, 1, cfg.indexer_n_heads, cfg.indexer_head_dim))
    idx_q_rot = apply_rotary_pos_emb(idx_q_norm, cos=full_cos[:, -1:, :], sin=full_sin[:, -1:, :], unsqueeze_dim=2)

    all_raw_idx_k = torch.cat([cache.indexer_keys[0], idx_k_cur.view(1, 1, cfg.indexer_head_dim)], dim=1)
    n_blocks = L_ctx // cfg.indexer_compress_ratio  # 640
    pooled_raw = all_raw_idx_k[0, : n_blocks * cfg.indexer_compress_ratio].view(
        n_blocks, cfg.indexer_compress_ratio, cfg.indexer_head_dim
    )
    pooled_mean = pooled_raw.float().mean(dim=1).to(dtype)
    pooled_norm = attn.indexer.k_layernorm(pooled_mean)
    group_starts = torch.arange(0, n_blocks * cfg.indexer_compress_ratio, cfg.indexer_compress_ratio, device=device)
    block_keys_rot = apply_rotary_pos_emb(
        pooled_norm.unsqueeze(1),
        cos=full_cos[0].index_select(0, group_starts),
        sin=full_sin[0].index_select(0, group_starts),
    ).squeeze(1)
    block_scores = torch.matmul(idx_q_rot[0, 0].float(), block_keys_rot.float().transpose(-1, -2)).transpose(-1, -2)
    block_scores = torch.relu(block_scores).sum(dim=-1) / math.sqrt(cfg.indexer_head_dim)
    topk_vals, topk_blocks = block_scores.topk(cfg.indexer_budget // cfg.indexer_compress_ratio, dim=0)
    tail_indices = torch.arange(n_blocks * cfg.indexer_compress_ratio, L_ctx, device=device, dtype=torch.int64)

    # Execute official Qwen4ExpTextAttention forward on x_query with cache
    attn_out, attn_weights = attn(
        hidden_states=x_query,
        position_embeddings=(full_cos, full_sin),
        attention_mask=attn_mask,
        past_key_values=cache,
    )

    # Verify the official attention mask selected the exact same 512*4 + 3 = 2051 tokens
    selected_count = int((attn_weights[0, 0, 0] > 0).sum().item())
    needle_block_selected = bool((topk_blocks == 32).any().item())

    tensors = _cpu_save_dict(
        {
            "rope.probe_positions": probe_positions,
            "rope.native_1m_cos_fp32": cos_native,
            "rope.native_1m_sin_fp32": sin_native,
            "rope.yarn_1m_cos_fp32": cos_yarn,
            "rope.yarn_1m_sin_fp32": sin_yarn,
            "qsa.x_query": x_query,
            "qsa.k_cache_past": k_past,
            "qsa.v_cache_past": v_past,
            "qsa.indexer_raw_keys_all": all_raw_idx_k,
            "qsa.indexer_pooled_norm": pooled_norm,
            "qsa.indexer_block_keys_rot": block_keys_rot,
            "qsa.indexer_block_scores_fp32": block_scores,
            "qsa.indexer_topk_blocks": topk_blocks.to(torch.int64),
            "qsa.indexer_topk_scores_fp32": topk_vals,
            "qsa.indexer_tail_indices": tail_indices,
            "qsa.attn_out": attn_out,
            **{f"weight.{k}": v for k, v in attn.state_dict().items()},
        }
    )
    meta = {
        "subsystem": "qsa",
        "dims": {
            "num_q_heads": cfg.num_attention_heads,
            "num_kv_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "rotary_dim": int(cfg.head_dim * cfg.rope_parameters["partial_rotary_factor"]),
            "indexer_n_heads": cfg.indexer_n_heads,
            "indexer_kv_heads": cfg.indexer_kv_heads,
            "indexer_head_dim": cfg.indexer_head_dim,
            "indexer_budget": cfg.indexer_budget,
            "indexer_compress_ratio": cfg.indexer_compress_ratio,
            "block_topk": cfg.indexer_budget // cfg.indexer_compress_ratio,
        },
        "rope_native_attention_scaling": float(rot_native.attention_scaling),
        "rope_yarn_attention_scaling": float(rot_yarn.attention_scaling),
        "ctx_len": L_ctx,
        "complete_blocks": n_blocks,
        "tail_tokens": int(tail_indices.numel()),
        "nonzero_attn_positions": selected_count,
        "expected_sparse_positions": cfg.indexer_budget + int(tail_indices.numel()),
        "needle_block_32_in_topk": needle_block_selected,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return tensors, meta


@torch.no_grad()
def build_gr_oracle(tc: dict[str, Any], device: torch.device, dtype: torch.dtype, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed + 202)
    cfg = make_hf_config(tc, num_hidden_layers=1, layer_types=["linear_attention"], ple_layer_ids=[])

    gr_combine = Qwen4ExpTextGatedResidual(cfg, use_combine=True).to(device=device, dtype=dtype).eval()
    gr_final = Qwen4ExpTextGatedResidual(cfg, use_combine=False).to(device=device, dtype=dtype).eval()
    for mod in (gr_combine, gr_final):
        for p in mod.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
        mod.hc_norm.weight.copy_(torch.randn_like(mod.hc_norm.weight) * 0.05)

    # Deliberately give the 4 streams very different norms (1x, 4x, 0.25x, 8x) so grouped RMSNorm vs monolithic RMSNorm
    # diverges dramatically — catching any kernel that forgets group_size=hidden_size!
    B, L = 1, 8
    streams = torch.randn(B, L, cfg.hc_count, cfg.hidden_size, device=device, dtype=dtype)
    scales = torch.tensor([1.0, 4.0, 0.25, 8.0], device=device, dtype=dtype).view(1, 1, 4, 1)
    hyper_input = (streams * scales).reshape(B, L, cfg.hc_count * cfg.hidden_size)

    mixed_in, passthrough, inj_weights = gr_combine(hyper_input)
    final_mixed = gr_final(hyper_input)

    # Compute naive monolithic RMSNorm output solely to quantify the trap gap
    x_f = hyper_input.float()
    mono_normed = (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * (1.0 + gr_combine.hc_norm.weight.float())).to(dtype)
    grouped_normed = gr_combine.hc_norm(hyper_input)
    grouped_vs_mono_gap = (grouped_normed.float() - mono_normed.float()).abs().max().item()

    tensors = _cpu_save_dict(
        {
            "gr.hyper_input": hyper_input,
            "gr.grouped_normed": grouped_normed,
            "gr.combine_mixed_input": mixed_in,
            "gr.combine_injection_weights": inj_weights,
            "gr.final_mixed_input": final_mixed,
            **{f"combine.weight.{k}": v for k, v in gr_combine.state_dict().items()},
            **{f"final.weight.{k}": v for k, v in gr_final.state_dict().items()},
        }
    )
    meta = {
        "subsystem": "gr",
        "dims": {"hc_count": cfg.hc_count, "hidden_size": cfg.hidden_size, "hc_lowrank": cfg.hc_lowrank},
        "grouped_vs_monolithic_rmsnorm_max_abs_gap": grouped_vs_mono_gap,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return tensors, meta


@torch.no_grad()
def build_ple_oracle(tc: dict[str, Any], device: torch.device, dtype: torch.dtype, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed + 303)

    # 1) Exact PRODUCTION hashing oracle (ngram_vocab_size_base = 10,000,000, vocab = 248,320, eos = 248,044)
    ngram_size = int(tc["ngram_size"])
    heads_per_ngram = int(tc["heads_per_ngram"])
    ngram_heads = (ngram_size - 1) * heads_per_ngram  # 16
    base = int(tc["ngram_vocab_size_base"])  # 10,000,000
    eos_id = int(tc["eos_token_id"])  # 248,044
    divisor = int(tc["make_ngram_vocab_size_divisible_by"])  # 512
    ple_seed = int(tc.get("seed", 1234))

    primes = [_find_nth_prime_after(base - 1, h + 1) for h in range(ngram_heads)]
    offsets = []
    tot = 0
    for s in primes:
        offsets.append(tot)
        tot += s
    padded_vocab = math.ceil(tot / divisor) * divisor
    multipliers = _build_layer_multipliers(int(tc["vocab_size"]), ngram_size, ple_layer_index=0, seed=ple_seed)

    # Sequence deliberately includes EOS (248044) at positions 0, 7, 15 to verify _shift_right_ignore_eos
    test_ids = torch.tensor(
        [[eos_id, 9419, 1167, 16451, 19, 12, 18, eos_id, 24342, 286, 4879, 369, 716, 310, 1496, eos_id, 7734, 264, 12654, 709]],
        dtype=torch.long,
    )

    # Compute exact bucket IDs matching Qwen4ExpTextNGramEmbedding.forward
    context_len = ngram_size - 1
    prev_ctx = torch.full((1, context_len), eos_id, dtype=torch.long)
    tok_hist = torch.cat([prev_ctx, test_ids], dim=-1)

    def shift_right_ignore_eos(tids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return tids
        bs, sl = tids.shape
        pos = torch.arange(sl, dtype=torch.long)
        eos_pos = torch.where(tids == eos_id, pos, -1)
        prev_eos_inc = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([eos_pos.new_full((bs, 1), -1), prev_eos_inc[:, :-1]], dim=1)
        seg_start = prev_eos + 1
        pos_in_seg = pos.unsqueeze(0) - seg_start
        src_pos = pos - shift
        gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(bs, -1)
        shifted = tids.gather(dim=1, index=gather_pos)
        valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, tids.new_full((), eos_id))

    shifted = [shift_right_ignore_eos(tok_hist, sh) for sh in range(ngram_size)]
    head_sizes_t = torch.tensor(primes, dtype=torch.long)
    head_offsets_t = torch.tensor(offsets, dtype=torch.long)
    bucket_blocks = []
    for ng in range(2, ngram_size + 1):
        s_idx = (ng - 2) * heads_per_ngram
        e_idx = s_idx + heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for p_idx in range(1, ng):
            mixed = torch.bitwise_xor(mixed, shifted[p_idx] * multipliers[p_idx])
        mixed = mixed[:, context_len:]  # drop context prefix
        b_ids = torch.remainder(mixed.unsqueeze(-1), head_sizes_t[s_idx:e_idx]) + head_offsets_t[s_idx:e_idx]
        bucket_blocks.append(b_ids)
    prod_bucket_ids = torch.cat(bucket_blocks, dim=-1)  # [1, L, 16]

    # 2) Full Qwen4ExpTextPLELayer forward & incremental dilated conv parity (compact vocab base=4096, full H=2048)
    compact_cfg = make_hf_config(
        tc,
        num_hidden_layers=2,
        ple_layer_ids=[2],
        ngram_vocab_size_base=4096,
    )
    ple_layer = Qwen4ExpTextPLELayer(compact_cfg, layer_idx=1, ple_layer_index=0).to(device=device, dtype=dtype).eval()
    for p in ple_layer.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
    for nm in (ple_layer.norm_key, ple_layer.norm_query, ple_layer.norm_conv):
        nm.weight.copy_(torch.randn_like(nm.weight) * 0.05)

    x_hc = torch.randn(1, test_ids.shape[1], compact_cfg.hc_count * compact_cfg.hidden_size, device=device, dtype=dtype) * 0.5
    ids_dev = test_ids.to(device=device)
    y_full = ple_layer(x_hc, ids_dev, past_key_values=None)

    cache = MinimalSingleLayerCache(layer_idx=1)
    y_pref = ple_layer(x_hc[:, :16], ids_dev[:, :16], past_key_values=cache)
    y_steps = [y_pref]
    for step in range(16, test_ids.shape[1]):
        y_steps.append(ple_layer(x_hc[:, step : step + 1], ids_dev[:, step : step + 1], past_key_values=cache))
    y_inc = torch.cat(y_steps, dim=1)
    ple_full_vs_inc = (y_full.float() - y_inc.float()).abs().max().item()

    tensors = _cpu_save_dict(
        {
            "ple.prod_primes": head_sizes_t,
            "ple.prod_offsets": head_offsets_t,
            "ple.prod_multipliers": multipliers,
            "ple.test_input_ids": test_ids,
            "ple.prod_bucket_ids": prod_bucket_ids,
            "ple.compact_x_hc": x_hc,
            "ple.compact_y_full": y_full,
            "ple.compact_y_incremental": y_inc,
            **{f"compact.weight.{k}": v for k, v in ple_layer.state_dict().items() if "ngram_embedding.weight" not in k},
            "compact.gathered_embeddings": ple_layer.ple_embedding(ids_dev, past_key_values=None),
        }
    )
    meta = {
        "subsystem": "ple",
        "prod_primes": primes,
        "prod_multipliers": multipliers.tolist(),
        "prod_padded_vocab_size": padded_vocab,
        "eos_token_id": eos_id,
        "compact_full_vs_inc_max_abs": ple_full_vs_inc,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return tensors, meta


def verify_candidate(oracle_path: Path, cand_path: Path, tol_fp32: float, tol_bf16: float, min_jaccard: float) -> int:
    ref = load_file(str(oracle_path))
    cand = load_file(str(cand_path))
    checked = 0
    failed = 0
    for key, c_ten in sorted(cand.items()):
        if key not in ref:
            print(f"[SKIP] {key}: not present in oracle {oracle_path.name}")
            continue
        r_ten = ref[key]
        checked += 1
        if r_ten.shape != c_ten.shape:
            print(f"[FAIL] {key}: shape mismatch ref={tuple(r_ten.shape)} vs cand={tuple(c_ten.shape)}")
            failed += 1
            continue
        if key.endswith("topk_blocks"):
            s_ref = set(r_ten.flatten().tolist())
            s_cand = set(c_ten.flatten().tolist())
            jacc = len(s_ref & s_cand) / max(1, len(s_ref | s_cand))
            ok = jacc >= min_jaccard
            print(f"[{'PASS' if ok else 'FAIL'}] {key}: top-k Jaccard={jacc:.4f} (threshold>={min_jaccard:.4f})")
            failed += int(not ok)
        elif not r_ten.is_floating_point():
            exact = bool(torch.equal(r_ten, c_ten))
            print(f"[{'PASS' if exact else 'FAIL'}] {key}: exact_int_match={exact}")
            failed += int(not exact)
        else:
            diff = (r_ten.float() - c_ten.float()).abs()
            max_abs = diff.max().item()
            rmse = diff.pow(2).mean().sqrt().item()
            tol = tol_fp32 if ("fp32" in key or r_ten.dtype == torch.float32) else tol_bf16
            ok = math.isfinite(max_abs) and max_abs <= tol
            print(f"[{'PASS' if ok else 'FAIL'}] {key}: max_abs={max_abs:.3e} rmse={rmse:.3e} (tol<={tol:.1e})")
            failed += int(not ok)
    print(f"[verify] checked={checked} failed={failed}")
    return 0 if (checked > 0 and failed == 0) else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B unit-test reference oracle generator & verifier.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_JSON), help="Path to Qwen4-35B-A3B config.json.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cpu or cuda.")
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="Module weight/activation dtype (DeltaNet state & RoPE stay FP32).")
    ap.add_argument("--subsystems", default="gdn,qsa,gr,ple", help="Comma-separated list from gdn,qsa,gr,ple.")
    ap.add_argument("--seed", type=int, default=20261204, help="Deterministic RNG seed.")
    ap.add_argument("--out-dir", default="/opt/hyperstrata/cache/unit_oracle", help="Directory to write oracle_*.safetensors & summary.json.")
    ap.add_argument("--verify", default=None, help="Candidate .safetensors file to compare against --oracle.")
    ap.add_argument("--oracle", default=None, help="Oracle .safetensors file for --verify mode.")
    ap.add_argument("--tol-fp32", type=float, default=1e-4, help="Max abs tolerance for FP32 tensors.")
    ap.add_argument("--tol-bf16", type=float, default=5e-3, help="Max abs tolerance for BF16 tensors.")
    ap.add_argument("--min-jaccard", type=float, default=0.99, help="Min Top-K block Jaccard for QSA indexer.")
    args = ap.parse_args(argv)

    if args.verify:
        if not args.oracle:
            raise SystemExit("--verify requires --oracle <oracle_*.safetensors>")
        return verify_candidate(Path(args.oracle), Path(args.verify), args.tol_fp32, args.tol_bf16, args.min_jaccard)

    tc = load_prod_text_cfg(Path(args.config))
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    builders = {
        "gdn": build_gdn_oracle,
        "qsa": build_qsa_oracle,
        "gr": build_gr_oracle,
        "ple": build_ple_oracle,
    }
    wanted = [s.strip().lower() for s in args.subsystems.split(",") if s.strip()]
    summary: dict[str, Any] = {
        "schema": 1,
        "device": str(device),
        "dtype": args.dtype,
        "seed": args.seed,
        "config_source": str(args.config) if Path(args.config).is_file() else "built-in-fallback",
        "subsystems": {},
    }

    t_all = time.perf_counter()
    for name in wanted:
        if name not in builders:
            raise SystemExit(f"Unknown subsystem: {name}")
        tensors, meta = builders[name](tc, device, dtype, args.seed)
        out_file = out_dir / f"oracle_{name}.safetensors"
        save_file(tensors, str(out_file))
        meta["file"] = str(out_file)
        meta["num_tensors"] = len(tensors)
        meta["file_mib"] = round(out_file.stat().st_size / (1024 * 1024), 2)
        summary["subsystems"][name] = meta

    if device.type == "cuda":
        summary["peak_cuda_alloc_mib"] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    summary["total_elapsed_s"] = round(time.perf_counter() - t_all, 3)

    summary_path = out_dir / "oracle_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
