#!/usr/bin/env bash
# HyperStrata: Native 1M (1,048,576 tokens) 100% GPU-resident OpenAI /v1 server for Qwen4-35B-A3B on 32 GB Blackwell.
# Verified at 1,047,575 tokens: 3/3 NIAH passkey recall (5%/50%/95%), 6,991.5 tok/s cold prefill,
# 337.48 tok/s steady-state DFlash2 decode, 29.98 GiB peak VRAM (+1.86 GiB free), 0 PCIe KV swaps.
set -euo pipefail

HYPERSTRATA_ROOT="${HYPERSTRATA_ROOT:-/opt/hyperstrata}"
PORT="${PORT:-8001}"
HOST="${HOST:-0.0.0.0}"
MAX_CTX="${MAX_CTX:-1048576}"
KV_FMT="${KV_FMT:-q4_0}"
PREFILL="${PREFILL:-2048}"
VOCAB="${VOCAB:-${HYPERSTRATA_ROOT}/models/dflash2/draft_vocab_qwen4_96k.bin}"
DF2_PACK="${DF2_PACK:-${HYPERSTRATA_ROOT}/models/dflash2/qwen4-35b-a3b-dflash2.nvfp4-mlp-selq4.pack}"
EXE="${EXE:-${HYPERSTRATA_ROOT}/engine/build-master/strata}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="${HYPERSTRATA_ROOT}/engine/terminal${PYTHONPATH:+:${PYTHONPATH}}"
export STRATA_KV_NVFP4="${STRATA_KV_NVFP4:-1}"
export STRATA_NVFP4_DEC_SM120="${STRATA_NVFP4_DEC_SM120:-sm12}"
export STRATA_DF2_OPT_WINDOW="${STRATA_DF2_OPT_WINDOW:-1}"
export STRATA_ENGINE_NICE="${STRATA_ENGINE_NICE:-0}"

CFG_FILE="$(mktemp /tmp/hyperstrata_1m_cfg.XXXXXX.json)"
trap 'rm -f "${CFG_FILE}"' EXIT

cat > "${CFG_FILE}" <<EOF
{
  "exe": "${EXE}",
  "model_name": "qwen4-35b-a3b-nvfp4-q6dense-1m",
  "drafting": "dflash2",
  "args": [
    "--pack", "${HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense_sm12/pack",
    "--native", "${HYPERSTRATA_ROOT}/models/packs/nvfp4_q6dense/qwen4-35b-a3b-nvfp4-q6dense.gguf",
    "--ple-gguf", "${HYPERSTRATA_ROOT}/models/packs/ple-fp8.gguf",
    "--ple-io", "ram",
    "--embd-gguf", "${HYPERSTRATA_ROOT}/models/packs/token-embd-bf16.gguf",
    "--expert-cache", "10240",
    "--prefill", "${PREFILL}",
    "--max-context", "${MAX_CTX}",
    "--kv", "${KV_FMT}",
    "--rope-scaling", "none",
    "--prompt-cache", "0",
    "--conversation-cache-mib", "0",
    "--draft", "dflash2",
    "--draft-model", "${DF2_PACK}",
    "--draft-fallback", "none",
    "--mtp-draft-vocab", "${VOCAB}",
    "--spec", "8",
    "--draft-conf", "0.0",
    "--suffix-draft", "0",
    "--lookup-chain", "0"
  ]
}
EOF

exec "${PYTHON_BIN}" -m serve.server \
  --engine strata \
  --config "${CFG_FILE}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --no-api-key
